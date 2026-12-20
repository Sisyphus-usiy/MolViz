"""Finite-grid periodic PBE total DOS and atom-resolved symmetric Löwdin DOS.

The worker sends a stationary periodic model and AO matrices, never a
ready-made spectral curve. The frontend reconstructs the eigenproblem and
integrates a finite set of normalized Gaussian lines over explicit bins.
"""
from __future__ import annotations

import math
import os
from pathlib import Path
import sys

if __package__:
    from . import pbc_sampling as sampling
else:
    from importlib.util import module_from_spec, spec_from_file_location
    _loader = spec_from_file_location("_molviz_pbc_sampling",Path(__file__).with_name("pbc_sampling.py"))
    sampling = module_from_spec(_loader)
    _loader.loader.exec_module(sampling)

km = sampling.km
common = km.common
PBCError = common.PBCError
INPUT = "molviz.pbc-pbe-dos/1"
RESULT = "molviz.pbc-pbe-dos-result/1"
HA_TO_EV = 27.211386245988
# Use the same numerical gates as pbc-bands, not just a trace check.
MIN_OVERLAP = 1e-6
SOLVE_TOL = 5e-8
MESH_MATCH_TOL = 5e-6
DENSITY_TOL = 2e-6
_WIRE = "C-order little-endian complex128 hex [k,AO,AO]"


def _point(task):
    return sampling._normalize_point(dict(task["base"],schema=sampling._POINT,
                                          mesh=task["mesh"],kmesh=task["kmesh"]))


def _scope(n,nk):
    # Full dense complex F/S/D receipts: at most 86,400 hexadecimal digits.
    if not 1<n<=20 or not 1<=nk<=9 or nk*n*n>900:
        raise PBCError("E_USAGE","sampled DOS requires <=20 AO, <=9 k and Nk times AO squared <=900")


def normalize(raw):
    if (not isinstance(raw,dict) or set(raw) != {"schema","base","mesh","kmesh","sigma_ev","window_ev","bins"}
            or raw["schema"]!=INPUT or not isinstance(raw["base"],dict)
            or set(raw["base"]) != common._ARGB-{"schema","mesh","kpoint"}):
        raise PBCError("E_USAGE","expected "+INPUT+" with base, mesh, kmesh, sigma_ev, window_ev, bins")
    point = _point(raw)
    # AO sizes of the pinned spherical GTH-DZVP tables, also checked at run time.
    n = sum(5 if r["symbol"] in {"H","He"} else 13 for r in point["atoms"])
    _scope(n,math.prod(point["kmesh"]))
    sigma,edges,bins = raw["sigma_ev"],raw["window_ev"],raw["bins"]
    if (not common._finite(sigma) or not .05<=sigma<=2 or not common._numbers(edges,2)
            or not -200<=edges[0]<0<edges[1]<=250 or type(bins) is not int or not 8<=bins<=4096
            or not 1e-4 <= (edges[1]-edges[0])/bins <= sigma):
        raise PBCError("E_USAGE","sigma 0.05..2 eV, window -200 <= lo < 0 < hi <= 250 eV, "
                       "8..4096 bins of width 0.0001 eV to sigma required")
    return dict(schema=INPUT,base={k:point[k] for k in raw["base"]},mesh=point["mesh"],kmesh=point["kmesh"],
                sigma_ev=float(sigma),window_ev=[float(x) for x in edges],bins=bins)


def _pack(mat):
    import numpy as np
    return np.ascontiguousarray(mat,dtype="<c16").tobytes().hex()


def _unpack(raw,nk,n):
    import numpy as np
    if not isinstance(raw,str) or len(raw)!=32*nk*n*n:
        raise ValueError("incomplete complex AO matrix")
    m = np.frombuffer(bytes.fromhex(raw),dtype="<c16").reshape(nk,n,n)
    if not np.isfinite(m).all() or np.max(abs(m))>1e6 or np.max(abs(m-m.conj().transpose(0,2,1)))>1e-9:
        raise ValueError("nonfinite, out-of-scope or non-Hermitian AO matrix")
    return m


def _capture(spec,ref,cell,mf,dm,field):
    import numpy as np
    n,nk = ref["nao"],ref["nkpoints"]
    _scope(n,nk)
    checked = sampling._record(ref,cell,mf,dm,field)
    eps = np.asarray(mf.mo_energy).copy()
    f = np.asarray(mf.get_hcore()) + np.asarray(mf.get_veff(cell,dm))
    s = np.asarray(mf.get_ovlp())
    if (any(m.shape != (nk,n,n) for m in (f,s,dm)) or not np.array_equal(mf.mo_energy,eps)
            or not np.array_equal(dm,mf.make_rdm1())):
        raise ValueError("incomplete matrix set or changed reference")
    wire = dict(request_sha256=common._digest(spec),reference=checked,
                atom_ao_slices=cell.aoslice_by_atom()[:,2:4].tolist(),matrix_encoding=_WIRE,
                fock=_pack(f),overlap=_pack(s),density=_pack(dm),scf_eps_hartree=eps.tolist())
    wire["payload_sha256"] = common._digest(wire)
    return wire


def _solve(f,s,d,eps,nocc,slices):
    """Return levels and positive block traces in the symmetric AO metric."""
    import numpy as np
    w,u = np.linalg.eigh(s)
    if w.min()<MIN_OVERLAP:
        raise ValueError("rank-deficient or ill-conditioned AO overlap")
    x = (u/np.sqrt(w)) @ u.conj().T
    root = (u*np.sqrt(w)) @ u.conj().T
    # v = S^(1/2) C is the unitary coefficient matrix in the Löwdin basis.
    e,v = np.linalg.eigh(x @ f @ x)
    c = x @ v
    metric = float(np.max(abs(c.conj().T@s@c - np.eye(len(e)))))
    residual = float(np.max(abs(f@c - (s@c)*e)))
    mismatch = float(np.max(abs(e-eps)))
    target = v[:,:nocc] @ v[:,:nocc].conj().T
    p_err = float(np.linalg.norm(.5*root@d@root-target,ord=2))
    idem = float(np.max(abs(d@s@d-2*d)))
    if (not max(metric,residual)<=SOLVE_TOL or not mismatch<=MESH_MATCH_TOL
            or not max(p_err,idem)<=DENSITY_TOL):
        raise ValueError("KRKS spectrum, generalized residual, metric or occupied projector rejected")
    weights = np.stack([np.sum(abs(v[a:b])**2,axis=0) for a,b in slices])
    if (not np.allclose(weights.sum(axis=0),1.,rtol=0.,atol=1e-10)
            or not np.allclose(weights.sum(axis=1),[b-a for a,b in slices],rtol=0.,atol=1e-10)):
        raise ValueError("atom projections do not span the full orbital metric")
    return e,weights,dict(overlap_min=float(w.min()),metric_residual=metric,eigen_residual_hartree=residual,
                          scf_match_hartree=mismatch,occupied_projector_error=p_err,idempotence_error=idem)


def _masses(edges,center,sigma):
    # Gaussian bin masses, including tails; erfc avoids cancellation for two
    # positive large arguments. No finite-window area renormalization.
    z = [(x-center)/(math.sqrt(2)*sigma) for x in edges]
    yield .5*math.erfc(-z[0])
    for a,b in zip(z,z[1:]):
        if a>=0:
            yield .5*(math.erfc(a)-math.erfc(b))
        elif b<=0:
            yield .5*(math.erfc(-b)-math.erfc(-a))
        else:
            yield .5*(math.erf(b)-math.erf(a))
    yield .5*math.erfc(z[-1])


def _integrate(spec,levels,projected,nocc,slices):
    import numpy as np
    nk,n = levels.shape
    top = float(levels[:,nocc-1].max())
    if not levels[:,nocc].min() - top > km.MIN_GAP:
        raise ValueError("recomputed sampled global frontier guard failed")
    edges = np.linspace(*spec["window_ev"],spec["bins"]+1)
    bins = np.array([list(_masses(edges,(e-top)*HA_TO_EV,spec["sigma_ev"])) for e in levels.ravel()])
    if not np.all(bins>=0) or not np.allclose(bins.sum(axis=1),1.,rtol=0.,atol=1e-12):
        raise ValueError("incomplete Gaussian line normalization")
    scale = 2/nk
    projected = np.asarray(projected)
    parts = scale*projected.transpose(1,0,2).reshape(len(slices),-1) @ bins
    total = scale*bins.sum(axis=0)
    pop = scale*projected[:,:,:nocc].sum(axis=(0,2))
    if (not np.allclose(total,parts.sum(axis=0),rtol=0.,atol=1e-9)
            or not np.allclose(parts.sum(axis=1),[2*(b-a) for a,b in slices],rtol=0.,atol=1e-9)
            or not abs(total.sum()-2*n)<=1e-9 or not abs(pop.sum()-2*nocc)<=1e-9):
        raise ValueError("inconsistent projected bin, state or occupation count")

    def curve(masses):
        return dict(states_per_ev=(masses[1:-1]/np.diff(edges)).tolist(),
                    below_states=float(masses[0]),above_states=float(masses[-1]),
                    window_states=float(masses[1:-1].sum()),all_states=float(masses.sum()))

    atoms = [dict(atom_index=i+1,symbol=atom["symbol"],occupied_population_electrons=float(pop[i]),
                  **curve(parts[i])) for i,atom in enumerate(spec["base"]["atoms"])]
    return dict(origin_hartree=top,energy_edges_ev=edges.tolist(),total=curve(total),atoms=atoms)


def verify(spec,payload):
    """Rebuild, integrate and return only after all model and sum checks pass."""
    import numpy as np
    keys = {"request_sha256","reference","atom_ao_slices","matrix_encoding","fock","overlap",
            "density","scf_eps_hartree","payload_sha256"}
    if (not isinstance(payload,dict) or set(payload)!=keys or payload["request_sha256"]!=common._digest(spec)
            or payload["matrix_encoding"]!=_WIRE or payload["payload_sha256"]!=common._digest(
                {k:v for k,v in payload.items() if k!="payload_sha256"})):
        raise ValueError("mismatched DOS request or matrix evidence")
    ref = sampling._check(_point(spec),payload["reference"])
    nk,n,nocc = ref["nkpoints"],ref["nao"],ref["valence_electrons_per_cell"]//2
    _scope(n,nk)
    slices = []
    start = 0
    for sym in ref["atom_symbols"]:
        end = start + common._table_ao_count(ref["resolved_gth_tables"][sym]["basis_shells"])
        slices.append([start,end])
        start = end
    if start!=n or common._canonical(slices)!=common._canonical(payload["atom_ao_slices"]):
        raise ValueError("AO blocks differ from input atom order or resolved GTH shells")
    f,s,d = [_unpack(payload[key],nk,n) for key in ("fock","overlap","density")]
    partner = list(sampling._partners(spec["kmesh"]))
    if max(float(np.max(abs(m[partner]-m.conj()))) for m in (f,s,d))>1e-7:
        raise ValueError("missing conjugate Bloch AO partners")
    eps = payload["scf_eps_hartree"]
    if not isinstance(eps,list) or len(eps)!=nk or any(not common._numbers(e,n) for e in eps):
        raise ValueError("missing SCF spectral anchors")
    levels,weights,checks = [],[],[]
    for i,row in enumerate(ref["kpoint_checks"]):
        e = np.array(eps[i])
        if (e[nocc-1]!=row["occupied_frontier_hartree"] or e[nocc]!=row["virtual_frontier_hartree"]
                or np.min(np.diff(e)) < -1e-12 or abs(np.trace(d[i]@s[i])-2*nocc)>1e-6):
            raise ValueError("SCF frontier or charge provenance mismatch")
        values,w,check = _solve(f[i],s[i],d[i],e,nocc,slices)
        if not km._near(row["ao_overlap_min_eigenvalue"],check["overlap_min"],1e-9):
            raise ValueError("actual overlap differs from SCF overlap")
        levels.append(values)
        weights.append(w)
        checks.append(check)
    levels = np.asarray(levels)
    return dict(schema=RESULT,ok=True,request=spec,evidence=payload,eigen_checks=checks,
                eigenvalues_hartree=levels.tolist(),hartree_to_ev=HA_TO_EV,
                convention="2/Nk per orbital; Gaussian bin averages in states/eV/input cell; sigma is standard deviation",
                zero="highest occupied sampled re-diagonalized KS level, not vacuum or a fitted Fermi level",
                projection="atom blocks of symmetrically orthogonalized spherical AOs; input order, one-based atom indices",
                scope="finite explicit k mesh and basis; no continuum DOS, material gap or oxidation-state inference",
                **_integrate(spec,levels,weights,nocc,slices))


def run(task, *, pyscf_python=None, timeout=120):
    if not sys.platform.startswith(("linux", "win")) or not common._finite(timeout) or not 1<=timeout<=180:
        raise PBCError("E_USAGE","CPU periodic DOS requires 1..180 s backend timeout")
    try:
        spec = normalize(common._read_json(task) if isinstance(task,(str,os.PathLike)) else task)
    except PBCError:
        raise
    except (TypeError,OSError,ValueError,OverflowError,RecursionError) as exc:
        raise PBCError("E_INPUT","invalid DOS input: "+str(exc)[:240]) from exc
    try:
        return km._launch(spec,pyscf_python,timeout,__file__,verify)
    except PBCError:
        raise
    except (TypeError,OSError,ValueError,OverflowError) as exc:
        raise PBCError("E_COMPUTE","DOS worker or matrix verification failed") from exc


def _worker(source,result):
    try:
        spec = normalize(common._read_json(source))
        data = km._physical(_point(spec),after_grid=lambda *args:_capture(spec,*args),
                            result_schema=sampling._POINT_RESULT)
        reply = dict(ok=True,data=data)
    except ImportError:
        reply = dict(ok=False,error=dict(code="E_ENGINE_MISSING",message="KRKS dependencies unavailable"))
    except PBCError as exc:
        reply = dict(ok=False,error=dict(code=exc.code,message=str(exc)))
    except Exception as exc:
        reply = dict(ok=False,error=dict(code="E_COMPUTE",message=("DOS worker: "+str(exc))[:400]))
    payload = common._canonical(reply)
    if len(payload)>common.MAX_BYTES:
        reply = dict(ok=False,error=dict(code="E_COMPUTE",message="DOS matrix receipt exceeds limit"))
        payload = common._canonical(reply)
    Path(result).write_bytes(payload)
    return 0 if reply["ok"] else 1


if __name__=="__main__":
    if len(sys.argv)!=4 or sys.argv[1]!="--worker":
        raise SystemExit("internal DOS worker requires --worker INPUT OUTPUT")
    raise SystemExit(_worker(sys.argv[2],sys.argv[3]))
