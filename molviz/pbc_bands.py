"""Sample periodic PBE Kohn–Sham eigenvalues at a single frozen KRKS density."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

if __package__:
    from . import pbc_kmesh as ref
else:
    from importlib.util import spec_from_file_location,module_from_spec
    loader=spec_from_file_location("_molviz_pbc_kmesh",Path(__file__).with_name("pbc_kmesh.py"))
    ref=module_from_spec(loader)
    loader.loader.exec_module(ref)

common=ref.common
PBCError=common.PBCError
INPUT="molviz.pbc-pbe-fixed-density-bands/1"
RESULT="molviz.pbc-pbe-fixed-density-bands-result/1"
MAX_NAO=20
MAX_NK=4
MAX_PATH=12
MAX_GRID_EVAL=1_400_000
MAX_GRID_EVAL_AO=20_000_000
MAX_RESULT_BYTES=4*1024*1024
OVERLAP_MIN=1e-6
SOLVE_TOL=5e-8
MESH_MATCH_TOL=5e-6
# Same absolute numeric budget already used for the frozen-density charge,
# Hermiticity and idempotence, here applied in an orthonormal spectral basis.
DENSITY_PROOF_TOL=2e-6


def normalize(task):
    if not isinstance(task,dict) or set(task)!={"schema","reference","path"} or task.get("schema")!=INPUT:
        raise PBCError("E_USAGE","fixed-density band task requires schema, reference k-mesh task, and explicit path")
    model=ref.normalize(task["reference"])
    pts=task["path"]
    if not isinstance(pts,list) or not 2<=len(pts)<=MAX_PATH:
        raise PBCError("E_USAGE","path requires 2–12 explicit sampled k-points")
    clean=[]
    for row in pts:
        if (not isinstance(row,dict) or set(row)!={"label","scaled"} or not isinstance(row.get("label"),str)
              or not re.fullmatch(r"[A-Za-z0-9ΓΔΛΣ_+.' -]{1,16}",row["label"]) or not row["label"].strip()
              or not common._numbers(row.get("scaled"),3) or not all(-.5<=x<.5 for x in row["scaled"])):
            raise PBCError("E_USAGE","each path point requires a short label and scaled coordinates in [-1/2,1/2)")
        k=[0. if x==0 else float(x) for x in row["scaled"]]
        if clean and math.dist(k,clean[-1]["scaled"])<1e-10:
            raise PBCError("E_USAGE","consecutive k-points must be distinct")
        clean.append(dict(label=row["label"],scaled=k))
    result=dict(schema=INPUT,reference=model,path=clean)
    nk=math.prod(model["kmesh"]); nd=len(_samples(result)[0])
    if nk>MAX_NK or len(model["atoms"])>2 or math.prod(model["mesh"])*(nk+nd)>MAX_GRID_EVAL:
        raise PBCError("E_USAGE","band reference exceeds 2 atoms/4 k-points or aggregate FFT/XC size cap")
    return result


def _samples(spec):
    """Exact duplicate coordinate reuse; append all missing SCF anchors."""
    all_k=[]; lookup={}
    def add(k):
        t=tuple(k)
        if t not in lookup:
            lookup[t]=len(all_k); all_k.append(list(k))
        return lookup[t]
    samples=[add(r["scaled"]) for r in spec["path"]]
    anchors=[add(k) for k in ref.scaled_points(spec["reference"]["kmesh"])]
    return all_k,samples,anchors


def _cart(k,model):
    return [2*math.pi*common.BOHR_ANGSTROM*x/a for x,a in zip(k,model["cell_angstrom"])]


def _matrix(a):
    return dict(real=a.real.tolist(),imag=a.imag.tolist())


def _decode(x,n):
    import numpy as np
    if (not isinstance(x,dict) or set(x)!={"real","imag"} or
            any(not isinstance(v,list) or len(v)!=n or any(not common._numbers(r,n) for r in v)
                for v in x.values())):
        raise ValueError("invalid real/imaginary matrix receipt")
    return np.asarray(x["real"],dtype=float)+1j*np.asarray(x["imag"],dtype=float)


def _spectrum(H,S,C,eps):
    import numpy as np
    n=len(eps)
    if (any(m.shape!=(n,n) or not np.isfinite(m).all() for m in (H,S,C))
            or np.iscomplexobj(eps) or not np.isfinite(eps).all() or np.min(np.diff(eps))<-1e-12
            or max(float(np.max(abs(m-m.conj().T))) for m in (H,S))>1e-9):
        raise ValueError("non-Hermitian, partial, or unordered fixed-density eigenproblem")
    ss,U=np.linalg.eigh(S)
    if ss.min()<OVERLAP_MIN:
        raise ValueError("band overlap ill-conditioned or canonical AO rank deficient")
    res=float(np.max(abs(H@C-(S@C)*eps)))
    metric=float(np.max(abs(C.conj().T@S@C-np.eye(n))))
    # Separate symmetric orthogonalization/eigenvalues; no column-gauge
    # or degenerate-vector matching to the backend diagonalizer.
    X=(U*(1/np.sqrt(ss)))@U.conj().T
    check=np.linalg.eigvalsh(X@H@X)
    diff=float(np.max(abs(check-eps)))
    if max(res,metric,diff)>SOLVE_TOL:
        raise ValueError("fixed-density generalized eigenpair failed residual/metric/spectrum check")
    return dict(overlap_min=float(ss.min()),eigen_residual_max_hartree=res,
                metric_residual_max=metric,independent_diagonalization_max_hartree=diff)


def _near(a,b,tol=1e-9):
    return common._finite(a) and math.isclose(a,b,rel_tol=0.,abs_tol=tol)


def _check_cost(spec,nao):
    ks,_,_=_samples(spec); nk=math.prod(spec["reference"]["kmesh"])
    return 1<nao<=MAX_NAO and math.prod(spec["reference"]["mesh"])*(nk+len(ks))*nao<=MAX_GRID_EVAL_AO


def verify(spec,out):
    import numpy as np
    want=dict(ok=True,schema=RESULT,request=spec,request_sha256=common._digest(spec),
              solver="native-stock-KRKS.get_bands",pyscf_version=common.PYSCF_VERSION,
              eigenvalue_units="hartree",energy_reference="unshifted native PBE gauge",
              kpoint_units="scaled reciprocal lattice, cartesian inverse bohr",
              one_self_consistent_density=True,scf_at_path_points=False,
              path_occupations_provided=False,interpolation=False)
    if not isinstance(out,dict) or any(type(out.get(k)) is not type(v) or out[k]!=v for k,v in want.items()):
        raise ValueError("wrong fixed-density bands request or eigenvalue semantics")
    reference=ref.verify(spec["reference"],out.get("reference"))
    n=reference["nao"]; ne=reference["valence_electrons_per_cell"]
    if not _check_cost(spec,n):
        raise ValueError("fixed-density bands AO/evaluation cap exceeded")
    ks,pathmap,anchor=_samples(spec)
    matrices=out.get("sampled_points")
    if not isinstance(matrices,list) or len(matrices)!=len(ks):
        raise ValueError("missing complete explicit (path and reference) k-point list")
    for row,k in zip(matrices,ks):
        if (not isinstance(row,dict) or row.get("scaled")!=k or
            not ref._vec_equal(row.get("reciprocal_cartesian_inv_bohr"),_cart(k,spec["reference"]))
            or not common._numbers(row.get("eigenvalues_hartree"),n)):
            raise ValueError("wrong scaled/Cartesian k coordinates or missing full eigenvalues")
        checks=_spectrum(*[_decode(row.get(f),n) for f in ("hamiltonian_ao","overlap_ao","coefficients_ao")],
                         np.asarray(row["eigenvalues_hartree"]))
        if any(not _near(row.get(k),v,1e-11) for k,v in checks.items()):
            raise ValueError("reported band generalized eigenpair receipts do not reproduce")
    rho=out.get("reference_density_ao")
    anchored=out.get("reference_mesh_matches")
    if (not isinstance(rho,list) or len(rho)!=len(anchor) or out.get("reference_density_sha256")!=common._digest(rho)
            or not isinstance(anchored,list) or len(anchored)!=len(anchor)):
        raise ValueError("missing reference density fingerprint or SCF spectrum anchors")
    for i,(r,d,j) in enumerate(zip(anchored,rho,anchor)):
        base=reference["kpoint_checks"][i]; S=_decode(matrices[j]["overlap_ao"],n); D=_decode(d,n)
        C=_decode(matrices[j]["coefficients_ao"],n)
        charge=np.trace(D@S)
        projector=((S@C).conj().T@D@(S@C))/2
        expected=np.diag(np.r_[np.ones(ne//2),np.zeros(n-ne//2)])
        # C is the independently validated full S-orthonormal eigenbasis,
        # ordered from low to high. The reference has a verified nonzero
        # frontier gap. This test is invariant under phase and equal-energy
        # orbital rotations inside the occupied or empty spectral spaces.
        if float(np.linalg.norm(projector-expected,ord=2))>DENSITY_PROOF_TOL:
            raise ValueError("frozen KRKS reference density disagrees with the occupied SCF anchor space")
        if (max(abs(charge.real-ne),abs(charge.imag),float(np.max(abs(D-D.conj().T))),
                float(np.max(abs(D@S@D-2*D))))>DENSITY_PROOF_TOL
                or not isinstance(r,dict) or type(r.get("sample_index")) is not int or r["sample_index"]!=j
                or not common._numbers(r.get("scf_eigenvalues_hartree"),n)):
            raise ValueError("frozen reference density or SCF spectrum receipt failed")
        e=sorted(r["scf_eigenvalues_hartree"])
        if (not _near(e[ne//2-1],base["occupied_frontier_hartree"],MESH_MATCH_TOL)
                or not _near(e[ne//2],base["virtual_frontier_hartree"],MESH_MATCH_TOL)):
            raise ValueError("SCF mesh eigenvalue anchors mismatch old k-mesh result")
        diff=max(abs(a-b) for a,b in zip(e,matrices[j]["eigenvalues_hartree"]))
        if diff>MESH_MATCH_TOL or not _near(r.get("max_scf_eigenvalue_difference_hartree"),diff,1e-12):
            raise ValueError("fixed-density spectrum disagrees at an actual SCF mesh point")
    rows=out.get("path_points")
    if not isinstance(rows,list) or len(rows)!=len(pathmap):
        raise ValueError("missing complete ordered path")
    dist=0.
    for i,(r,j,p) in enumerate(zip(rows,pathmap,spec["path"])):
        k=matrices[j]["reciprocal_cartesian_inv_bohr"]
        if i:dist+=math.dist(k,matrices[pathmap[i-1]]["reciprocal_cartesian_inv_bohr"])
        if (not isinstance(r,dict) or type(r.get("sample_index")) is not int or r["sample_index"]!=j
                or r.get("label")!=p["label"] or r.get("scaled")!=p["scaled"]
                or r.get("eigenvalues_hartree")!=matrices[j]["eigenvalues_hartree"]
                or not _near(r.get("path_distance_inverse_bohr"),dist,1e-12)):
            raise ValueError("path order, labels, shared evidence or cumulative k-distance mismatch")
    return out


def _sample_reference(spec,reference,cell,mf,dm0):
    import numpy as np
    if not _check_cost(spec,reference["nao"]):
        raise PBCError("E_USAGE","fixed-density band AO/FFT×k×AO cap exceeded")
    ks,pathmap,anchor=_samples(spec)
    kpts=np.asarray(mf.kpts).copy()
    sampled=np.asarray(cell.get_abs_kpts(ks))
    if not np.allclose(sampled,[_cart(k,spec["reference"]) for k in ks],atol=1e-11,rtol=0):
        raise ValueError("native orthorhombic reciprocal coordinate transform mismatch")
    dm=np.asarray(dm0).copy()
    dm_wire=[_matrix(d) for d in dm]
    orbitals=np.asarray(mf.mo_energy).copy()
    reference_density_hash=common._digest(dm_wire)
    # One native post-SCF diagonalization batch. Probe k points never enter
    # the reference density sum, weight set, or occupations.
    eps,coef=mf.get_bands(sampled,cell=cell,dm_kpts=dm,kpts=kpts)
    eps=np.asarray(eps); coef=np.asarray(coef)
    # Rebuild H out of its physical terms, not an eigensolve-specific object
    # or a fit to the returned eigenvalues. Stock PBE has only XC plus J.
    kin=cell.pbc_intor("int1e_kin",hermi=1,kpts=sampled)
    pp=mf.with_df.get_pp(sampled)
    J=mf.with_df.get_jk(dm,hermi=1,kpts=kpts,kpts_band=sampled,
                       with_j=True,with_k=False)[0]
    _,_,Vxc=mf._numint.nr_rks(cell,mf.grids,mf.xc,dm,0,1,kpts,sampled,max_memory=mf.max_memory)
    H=np.asarray(kin)+np.asarray(pp)+np.asarray(J)+np.asarray(Vxc)
    S=np.asarray(mf.get_ovlp(cell,sampled))
    n=reference["nao"]; m=len(ks)
    if (eps.shape!=(m,n) or any(a.shape!=(m,n,n) for a in (coef,H,S))
            or common._digest([_matrix(d) for d in dm])!=reference_density_hash
            or not np.array_equal(dm,np.asarray(mf.make_rdm1()))
            or not np.array_equal(kpts,mf.kpts) or not np.array_equal(orbitals,mf.mo_energy)):
        raise ValueError("native band evaluation changed reference density or returned an incomplete basis")
    points=[]
    for i,k in enumerate(ks):
        evidence=_spectrum(H[i],S[i],coef[i],eps[i])
        points.append(dict(scaled=k,reciprocal_cartesian_inv_bohr=sampled[i].tolist(),
            eigenvalues_hartree=eps[i].tolist(),hamiltonian_ao=_matrix(H[i]),overlap_ao=_matrix(S[i]),
            coefficients_ao=_matrix(coef[i]),**evidence))
    rows=[]
    distance=0.
    for i,(p,j) in enumerate(zip(spec["path"],pathmap)):
        if i:distance+=math.dist(sampled[j],sampled[pathmap[i-1]])
        rows.append(dict(**p,sample_index=j,path_distance_inverse_bohr=distance,
                         eigenvalues_hartree=points[j]["eigenvalues_hartree"]))
    matches=[]
    for i,j in enumerate(anchor):
        e=np.sort(orbitals[i])
        matches.append(dict(sample_index=j,scf_eigenvalues_hartree=e.tolist(),
                            max_scf_eigenvalue_difference_hartree=float(np.max(abs(e-eps[j])))))
    return verify(spec,dict(ok=True,schema=RESULT,request=spec,request_sha256=common._digest(spec),
             solver="native-stock-KRKS.get_bands",pyscf_version=common.PYSCF_VERSION,
             eigenvalue_units="hartree",energy_reference="unshifted native PBE gauge",
             kpoint_units="scaled reciprocal lattice, cartesian inverse bohr",
             one_self_consistent_density=True,scf_at_path_points=False,
             path_occupations_provided=False,interpolation=False,reference=reference,
             reference_density_ao=dm_wire,reference_density_sha256=reference_density_hash,
             sampled_points=points,path_points=rows,reference_mesh_matches=matches))


def _worker(source,result):
    try:
        spec=normalize(common._read_json(source))
        data=ref._physical(spec["reference"],after_reference=lambda r,c,m,d:_sample_reference(spec,r,c,m,d))
        reply={"ok":True,"data":data}
    except ImportError:
        reply={"ok":False,"error":{"code":"E_ENGINE_MISSING","message":"selected Python lacks PySCF periodic dependencies"}}
    except PBCError as exc:
        reply={"ok":False,"error":{"code":exc.code,"message":str(exc)}}
    except Exception as exc:
        reply={"ok":False,"error":{"code":"E_COMPUTE","message":("fixed-density band worker: "+str(exc))[:500]}}
    payload=common._canonical(reply)
    if len(payload)>MAX_RESULT_BYTES:
        reply={"ok":False,"error":{"code":"E_COMPUTE","message":"band receipt exceeds 4 MiB"}}
        payload=common._canonical(reply)
    Path(result).write_bytes(payload)
    return 0 if reply["ok"] else 1


def run(task,*,pyscf_python=None,timeout=120):
    if not sys.platform.startswith(("linux", "win")) or not common._finite(timeout) or not 1<=timeout<=180:
        raise PBCError("E_USAGE","fixed-density bands require CPU and timeout 1..180 seconds")
    try:
        spec=normalize(common._read_json(task) if isinstance(task,(str,os.PathLike)) else task)
    except PBCError:
        raise
    except (OSError,UnicodeError,ValueError,TypeError) as exc:
        raise PBCError("E_INPUT",str(exc)) from None
    backend=os.path.abspath(os.path.expanduser(os.fspath(
        pyscf_python or os.environ.get("MOLVIZ_PYSCF_PYTHON") or sys.executable)))
    with tempfile.TemporaryDirectory(prefix="molviz-pbc-bands-") as wd:
        i,o,c=(Path(wd)/p for p in ("input.json","output.json","pyscf_config.py"))
        i.write_bytes(common._canonical(spec))
        c.write_text("# stock PySCF parameters\n",encoding="utf-8")
        env=dict(os.environ,PYSCF_CONFIG_FILE=str(c),PYSCF_TMPDIR=wd,TMPDIR=wd,
                 OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1")
        try:
            p=subprocess.run([backend,"-I","-B",str(Path(__file__).absolute()),"--worker",str(i),str(o)],
                             cwd=wd,env=env,timeout=timeout,capture_output=True,check=False)
        except subprocess.TimeoutExpired:
            raise PBCError("E_TIMEOUT","fixed-density band worker exceeded timeout") from None
        except OSError:
            raise PBCError("E_ENGINE_MISSING","cannot execute selected PySCF Python") from None
        try:
            with o.open("rb") as f:
                raw=f.read(MAX_RESULT_BYTES+1)
            if len(raw)>MAX_RESULT_BYTES:
                raise ValueError("band worker result exceeds receipt cap")
            reply=json.loads(raw,object_pairs_hook=common._unique_pairs)
            if (not isinstance(reply,dict) or type(reply.get("ok")) is not bool
                    or (p.returncode==0) is not reply["ok"]):
                raise ValueError("band worker status mismatch")
            if reply["ok"]:
                return verify(spec,reply.get("data"))
            e=reply.get("error")
            if not isinstance(e,dict) or not isinstance(e.get("message"),str):
                raise ValueError("invalid band worker error receipt")
            code=e.get("code")
            raise PBCError(code if code in {"E_USAGE","E_INPUT","E_ENGINE_MISSING","E_NOCONV","E_COMPUTE"}
                           else "E_COMPUTE",e["message"][:500])
        except PBCError:
            raise
        except (OSError,ValueError,TypeError,UnicodeError) as exc:
            raise PBCError("E_COMPUTE","fixed-density band receipt refused: "+str(exc)) from None


if __name__=="__main__":
    if len(sys.argv)!=4 or sys.argv[1]!="--worker":
        raise SystemExit("internal band worker requires --worker INPUT OUTPUT")
    raise SystemExit(_worker(sys.argv[2],sys.argv[3]))
