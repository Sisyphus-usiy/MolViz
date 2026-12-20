"""Numerical, real two-singlet SA-CASSCF Cartesian derivative coupling.

All four fixed nuclear stencils reoptimize the same weighted shared-orbital
functional.  Cross-geometry Slater overlaps include the moving AO basis and
the doubly occupied core.  This is a local electronic quantity, not an ETF
coupling and not a propagation algorithm.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

if __package__:
    from . import casscf_gradient as C, sa_casscf_gradient as G, sa_casscf as S
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import casscf_gradient as C, sa_casscf_gradient as G, sa_casscf as S


INPUT = "molviz.sa-casscf-derivative-coupling/1"
RESULT = "molviz.sa-casscf-derivative-coupling-result/1"
Error = C.Error
STEPS = (0.002, 0.001)
GAP = 2e-3
MIN_MO = 0.99
MIN_STATE = 0.98
MAX_OTHER = 0.15
FINAL_LIMIT = 2 * 1024 * 1024
PHASE = "center_largest_native_ci_coefficient_positive_then_positive_moving_ao_diagonal_overlap"


def normalize(t):
    C._need(type(t) is dict and t.get("schema") == INPUT,
            "requires explicit two-singlet SA-CASSCF derivative-coupling schema", "E_USAGE")
    out = G.normalize(dict(t, schema=G.INPUT))
    # Stay inside the old physical geometry scope at every displaced point.
    xyz = [a["xyz_angstrom"] for a in out["atoms"]]
    margin = max(STEPS) * C.BOHR
    C._need(all(.55 + margin < math.dist(a, b) < 6 - margin
                for i, a in enumerate(xyz) for b in xyz[:i]),
            "a Cartesian displacement would leave the molecular geometry scope", "E_USAGE")
    return dict(out, schema=INPUT)


def _read(path, limit):
    def invalid(_):
        raise ValueError("nonfinite JSON literal")
    def finite_float(s):
        x = float(s)
        if not math.isfinite(x):
            raise ValueError("nonfinite JSON numeric overflow")
        return x
    with open(path, "rb") as f:
        raw = f.read(limit + 1)
    if len(raw) > limit:
        raise ValueError("derivative-coupling JSON exceeds the byte limit")
    return json.loads(raw, object_pairs_hook=C._pairs, parse_constant=invalid, parse_float=finite_float)


def _phase(a):
    import numpy as np
    return a if a.flat[int(np.argmax(np.abs(a)))] >= 0 else -a


def _min_singular(a):
    import numpy as np
    if a.shape == (0, 0):
        return 1.
    return float(np.linalg.svd(a, compute_uv=False)[-1])


def _slater_block(B, nc, k):
    """One spin's determinant overlaps for all pairs core+one active."""
    import numpy as np
    D = np.empty((k, k))
    core = list(range(nc))
    for i in range(k):
        for j in range(k):
            D[i, j] = np.linalg.det(B[np.ix_(core + [nc+i], core + [nc+j])])
    return D


def _states_overlap(D, vl, vr):
    import numpy as np
    return np.array([[np.sum(a * (D @ b @ D.T)) for b in vr] for a in vl])


def _review_point(t, q, r, *, center):
    import numpy as np
    ne, n, c, k, p = C._dims(t)
    m = len(t["atoms"])
    fields = {"xyz_bohr", "ao_overlap", "rhf_coefficients", "seed_coefficients",
              "optimized_coefficients", "ci", "active_hamiltonian", "core_energy_hartree",
              "sa_reference", "ci_rediagonalization_overlap", "ci_rediagonalization_shift_hartree"}
    C._need(type(q) is dict and set(q) == fields, "incomplete displaced electronic-state witness")
    x = C._array(q["xyz_bohr"], (m, 3))
    a = C._array(q["ao_overlap"], (n, n))
    R, Y, M = (C._array(q[f], (n, n)) for f in
               ("rhf_coefficients", "seed_coefficients", "optimized_coefficients"))
    # Do not center each displaced geometry independently: that would erase
    # the physical electronic response to a rigid translation of the nuclei.
    ids = [j-1 for j in t["active_rhf_orbitals"]]
    rest = [j for j in range(n) if j not in ids]
    C._need(np.max(abs(x-r)) < 1e-11 and np.max(abs(a-a.T)) < 1e-10
            and np.linalg.eigvalsh(a)[0] > 1e-8
            and all(np.max(abs(A.T @ a @ A - np.eye(n))) < 1e-8 for A in (R,Y,M))
            and np.max(abs(Y - R[:, rest[:c] + ids + rest[c:]])) < 1e-10,
            "geometry, AO metric or ordered RHF active-space assignment disagrees")
    C._need(min(C._min_overlap(Y[:,c:c+k], a, M[:,c:c+k]),
                C._min_overlap(Y[:,:c], a, M[:,:c])) >= C.MIN_OVERLAP,
            "optimized point changes the declared RHF active/core branch", "E_NOCONV")
    z = q["sa_reference"]
    e = z["weighted_objective_hartree"]
    old = C._old_receipt(n,e,t["basis"])
    old["method"] = "SA-CASSCF"
    try:
        S.verify(z,G._opts(t),old)
    except (ValueError, TypeError, KeyError) as ex:
        raise Error("E_COMPUTE", "invalid SA-CASSCF reference: "+str(ex)) from ex
    ov = q["ci_rediagonalization_overlap"]
    delta = q["ci_rediagonalization_shift_hartree"]
    C._need(z["total_electrons"] == ne and z["weighted_orbital_gradient_norm"] <= G.NORM
            and C._num(ov) and .9999 <= ov <= 1+1e-9
            and C._num(delta) and 0 <= delta <= 1e-9,
            "orbital/CI branch does not satisfy the displaced stationarity tests", "E_NOCONV")
    ci = C._array(q["ci"], (2,k,k))
    V = ci.reshape(2,k*k)
    C._need(np.max(abs(ci - ci.transpose(0,2,1))) < 1e-9
            and np.max(abs(V @ V.T - np.eye(2))) < 1e-10
            and (not center or all(np.array_equal(u,_phase(u)) for u in ci)),
            "state witnesses are not orthonormal real singlets in the stated phase convention")
    H = C._array(q["active_hamiltonian"], (k*k,k*k))
    ec = q["core_energy_hartree"]
    C._need(C._num(ec) and np.max(abs(H-H.T)) < 1e-10, "invalid active Hamiltonian")
    T = C._singlet_basis(k)
    Hp = T.T @ H @ T
    E = np.linalg.eigvalsh(Hp) + ec
    roots = np.asarray([d["energy_hartree"] for d in z["roots"]])
    C._need(np.max(abs(H @ T - T @ Hp)) < 1e-9
            and np.max(abs(roots - E[:2])) < 1e-9
            and np.max(abs(V@H - (E[:2]-ec)[:,None]*V)) < 1e-8
            and abs(np.asarray(t["state_weights"]) @ roots - e) < 1e-9,
            "reported states are not the two lowest true singlets of the point's active Hamiltonian")
    gap = float(min(np.diff(E[:3])))
    C._need(gap >= GAP, "selected states are too close to each other or to the next singlet", "E_NOCONV")
    return a, M, ci, E[:3], gap, z["weighted_orbital_gradient_norm"]


def _review_curvature(t, q, E):
    import numpy as np
    _,_,_,_,p = C._dims(t)
    d = len(p)
    F = q["center_relaxed_orbital_curvature"]
    roots = C._array(F["lowest_three_singlet_energies_hartree"],(3,))
    e = q["center"]["sa_reference"]["weighted_objective_hartree"]
    C._need(F["pairs"] == [list(z) for z in p] and F["steps_rad"] == list(C.HESS_STEPS)
            and type(F["n_scalar"]) is int and F["n_scalar"] == 1+4*d*d
            and np.max(abs(roots-E)) < 1e-9
            and C._num(F["weighted_center_energy_hartree"])
            and abs(F["weighted_center_energy_hartree"]-e)<1e-9
            and C._num(F["smallest_singlet_probe_gap_hartree"])
            and G.GAP <= F["smallest_singlet_probe_gap_hartree"] <= min(np.diff(roots)),
            "center orbital-stability witness inconsistent with actual roots")
    h = C._array(F["hessian"],(2,d,d))
    g = C._array(F["gradient"],(2,d))
    if not d:
        return None
    delta = float(np.linalg.norm(h[0]-h[1],ord=2))
    bounds = [float(np.linalg.eigvalsh(a)[0]) for a in h]
    C._need(np.max(abs(h-h.transpose(0,2,1))) < 1e-10
            and np.max(np.linalg.norm(g,axis=1)) <= 5e-6
            and min(bounds) >= max(C.MIN_RELAXED_ORBITAL_CURVATURE,2*delta),
            "center shared-orbital optimum is unstable or unresolved: "+str(bounds), "E_NOCONV")
    return min(bounds)


def _summary(t, q):
    import numpy as np
    _,n,c,k,_ = C._dims(t)
    m = len(t["atoms"])
    C._need(type(q) is dict and set(q) == {"center","center_relaxed_orbital_curvature",
                                         "center_ao_bra_spatial_derivative","nodes"},
            "incorrect numerical-coupling evidence schema")
    r = np.asarray(C._center(t))
    a,M,ci,E,gap,g0 = _review_point(t,q["center"],r,center=True)
    lo = _review_curvature(t,q,E)
    nodes = q["nodes"]
    C._need(type(nodes) is list and len(nodes) == 4*3*m, "missing complete symmetric 2-step stencil")
    overlaps = np.zeros((2,m,3,2,2,2))
    signs = np.zeros((2,m,3,2,2), dtype=int)
    min_occ = min_cas = min_root = 1.
    max_off = 0.
    gaps = [gap]
    gmax = g0
    idx = 0
    for tstep, h in enumerate(STEPS):
        for i in range(m):
            for j in range(3):
                for u, s in enumerate((-1,1)):
                    node = nodes[idx]
                    idx += 1
                    C._need(type(node) is dict and set(node) == {"atom_index","cartesian_axis",
                        "displacement_bohr","point","cross_ao_overlap_center_bra"},
                        "missing node coordinates or cross-geometry AO block")
                    C._need(type(node["atom_index"]) is int and type(node["cartesian_axis"]) is int
                            and node["atom_index"] == i and node["cartesian_axis"] == j
                            and node["displacement_bohr"] == s*h,
                            "wrong, duplicate or reordered nuclear displacement")
                    v = r.copy()
                    v[i,j] += s*h
                    b,N,cj,_,g,gj = _review_point(t,node["point"],v,center=False)
                    gmax = max(gmax,gj)
                    gaps.append(g)
                    X = C._array(node["cross_ao_overlap_center_bra"],(n,n))
                    A = M.T @ X @ N
                    # The whitened full two-geometry overlap is a
                    # contraction. Audits shape/metric and gross receipt
                    # corruption, not authentication of external chemistry.
                    C._need(np.linalg.svd(A,compute_uv=False)[0] <= 1+1e-8,
                            "cross-AO block incompatible with the two orbital metrics")
                    core = _min_singular(A[:c,:c])
                    active = _min_singular(A[c:c+k,c:c+k])
                    min_occ = min(min_occ, core)
                    min_cas = min(min_cas, active)
                    C._need(min(core,active) >= MIN_MO,
                            "core or active subspace changes discontinuously across the stencil","E_NOCONV")
                    D = _slater_block(A,c,k)
                    w = _states_overlap(D,ci,cj)
                    d = np.abs(np.diag(w))
                    off = float(max(abs(w[1,0]),abs(w[0,1])))
                    min_root = min(min_root,float(min(d)))
                    max_off = max(max_off,off)
                    C._need(min(d) >= MIN_STATE and max(d) <= 1+1e-9 and off <= MAX_OTHER
                            and np.linalg.svd(w,compute_uv=False)[0] <= 1+1e-8,
                            "unable to track the same isolated states and their phases","E_NOCONV")
                    p = np.where(np.diag(w)>=0,1,-1)
                    signs[tstep,i,j,u,:] = p
                    overlaps[tstep,i,j,u,:,:] = w * p[None,:]
    f = (overlaps[...,1,:,:] - overlaps[...,0,:,:]) / (2*np.array(STEPS))[:,None,None,None,None]
    adj = (f[...,0,1] - f[...,1,0])/2
    extrap = (4*adj[1]-adj[0])/3
    magn = float(np.max(abs(extrap)))
    drift = float(np.max(abs(adj[1] - adj[0])))
    closure = float(np.max(abs(f + f.transpose(0,1,2,4,3))))
    # Reconstruct expected raw electronic response to moving all nuclei
    # together. For simultaneous translation of the ket basis,
    # <bra AO|d ket AO>=+<spatial derivative bra AO|ket AO>, i.e. ipovlp.
    op = C._array(q["center_ao_bra_spatial_derivative"],(3,n,n))
    C._need(np.max(abs(op+op.transpose(0,2,1))) < 1e-9,
            "spatial AO derivative is not antisymmetric")
    U = M[:,c:c+k]
    J = np.array([U.T @ z @ U for z in op])
    A,B = ci
    expected_translation = np.array([np.sum(A*(z @ B + B @ z.T)) for z in J])
    calc_translation = extrap.sum(axis=0)
    transerr = float(np.max(abs(calc_translation-expected_translation)))
    C._need(drift <= 2e-4*(1+magn) and closure <= 6e-4*(1+magn)
            and transerr <= 2e-4*(1+magn),
            "two steps, bra/ket derivative closure or explicit translation response disagree",
            "E_NOCONV")
    return {
        "method":"SA-CASSCF",
        "bra_root":1,
        "ket_root":2,
        "state_weights":t["state_weights"],
        "root_energies_hartree":E[:2].tolist(),
        "minimum_probed_singlet_gap_hartree":float(min(gaps)),
        "weighted_center_energy_hartree":q["center"]["sa_reference"]["weighted_objective_hartree"],
        "phase_convention":PHASE,
        "d12_bohr_inverse":extrap.tolist(),
        "d21_bohr_inverse":(-extrap).tolist(),
        "d12_norm_bohr_inverse":float(np.linalg.norm(extrap)),
        "steps_bohr":list(STEPS),
        "raw_overlap_derivatives_bohr_inverse":f.tolist(),
        "signed_adjacent_phase_factors":signs.tolist(),
        "minimum_inactive_subspace_overlap":min_occ,
        "minimum_active_subspace_overlap":min_cas,
        "minimum_same_state_overlap":min_root,
        "maximum_cross_state_overlap":max_off,
        "max_weighted_stationarity_norm":gmax,
        "center_relaxed_orbital_minimum_curvature_hartree_per_radian_squared":lo,
        "max_step_difference_bohr_inverse":drift,
        "max_raw_orthogonality_derivative_defect_bohr_inverse":closure,
        "rigid_nuclear_translation_coupling_bohr_inverse":calc_translation.tolist(),
        "independent_center_integral_translation_bohr_inverse":expected_translation.tolist(),
        "max_translation_identity_defect_bohr_inverse":transerr,
        "electronic_only":True,
        "electron_translation_factors":False,
        "core_determinants_included":True,
        "reoptimized_shared_orbitals_at_all_displacements":True,
        "analytic_derivative":False,
        "dynamics_or_conical_intersection_search":False
    }


def verify(t, ans):
    C._need(type(ans) is dict and set(ans) ==
            {"ok","schema","request","request_sha256","pyscf_version","native","summary"}
            and ans["ok"] is True and ans["schema"] == RESULT
            and ans["request"] == t and ans["request_sha256"] == C._digest(t)
            and ans["pyscf_version"] == C.PYSCF_VERSION,
            "derivative-coupling receipt does not bind its exact request or backend version")
    C._need(C._equivalent(_summary(t,ans["native"]), ans["summary"]),
            "derivative-coupling summary conflicts with its native cross-overlap evidence")
    return ans


def _compute(t):
    import numpy as np
    import pyscf
    from pyscf import gto
    from pyscf.fci import direct_spin1
    C._need(pyscf.__version__ == C.PYSCF_VERSION, "requires PySCF "+C.PYSCF_VERSION,"E_ENGINE_MISSING")
    pyscf.lib.num_threads(1)
    ne,n,c,k,p = C._dims(t)
    xyz = np.asarray(C._center(t))
    symbols = [a["symbol"] for a in t["atoms"]]
    w = t["state_weights"]

    def state(r, center):
        mol = gto.M(atom=list(zip(symbols,r)),unit="Bohr",basis=t["basis"],
                    charge=0,spin=0,cart=False,symmetry=False,verbose=0,max_memory=600,parse_arg=False)
        C._need(mol.nelectron == ne and mol.nao_nr() == n and not mol.ecp and not mol.cart,
                "unexpected worker AO model")
        ref,_,mf,mc,Y,M,ci,_,_,_,_,ov,delta = S.solve(mol,G._opts(t),gradient_state=True)
        vectors = np.asarray(ci)
        if center:
            vectors = np.stack([_phase(a) for a in vectors])
        h,ec = mc.get_h1eff(M)
        addr,H = direct_spin1.pspace(h,mc.get_h2eff(M), k,(1,1),np=k*k)
        C._need(np.array_equal(addr,np.arange(k*k)), "active determinant ordering mismatch")
        q = dict(xyz_bohr=mol.atom_coords().tolist(),ao_overlap=np.asarray(mf.get_ovlp()).tolist(),
                 rhf_coefficients=np.asarray(mf.mo_coeff).tolist(),seed_coefficients=np.asarray(Y).tolist(),
                 optimized_coefficients=M.tolist(),ci=vectors.tolist(),active_hamiltonian=H.tolist(),
                 core_energy_hartree=float(ec),sa_reference=ref,ci_rediagonalization_overlap=ov,
                 ci_rediagonalization_shift_hartree=delta)
        _review_point(t,q,r,center=center)
        return mol,M,q

    origin,M,q0 = state(xyz,True)
    H0 = G._weighted_hessian(origin,M,c,k,p,w)
    _,_,_,E,_,_ = _review_point(t,q0,xyz,center=True)
    raw = dict(center=q0,center_relaxed_orbital_curvature=H0,
               center_ao_bra_spatial_derivative=origin.intor("int1e_ipovlp",comp=3).tolist(),nodes=[])
    _review_curvature(t,raw,E)
    for h in STEPS:
        for i in range(len(symbols)):
            for j in range(3):
                for s in (-1,1):
                    r = xyz.copy()
                    r[i,j] += s*h
                    mol,_,q = state(r,False)
                    cross = gto.intor_cross("int1e_ovlp",origin,mol)
                    C._need(np.isrealobj(cross) and np.isfinite(cross).all(),
                            "invalid moving-basis AO overlap")
                    raw["nodes"].append(dict(atom_index=i,cartesian_axis=j,displacement_bohr=s*h,
                        point=q,cross_ao_overlap_center_bra=cross.tolist()))
    return dict(ok=True,schema=RESULT,request=t,request_sha256=C._digest(t),pyscf_version=C.PYSCF_VERSION,
                native=raw,summary=_summary(t,raw))


def _worker(inp,out):
    try:
        a = _compute(normalize(_read(inp,C.MAX_BYTES)))
    except Error as ex:
        a = dict(ok=False,error=dict(code=ex.code,message=str(ex)[:750]))
    except ImportError:
        a = dict(ok=False,error=dict(code="E_ENGINE_MISSING",message="selected worker lacks PySCF/SciPy"))
    except ArithmeticError as ex:
        a = dict(ok=False,error=dict(code="E_NOCONV",message=str(ex)[:750]))
    except Exception as ex:
        a = dict(ok=False,error=dict(code="E_COMPUTE",message=(type(ex).__name__+": "+str(ex))[:750]))
    Path(out).write_bytes(C._canonical(a))
    return int(not a["ok"])


def run(task,*,pyscf_python=None,timeout=240):
    C._need(sys.platform.startswith(("linux", "win")) and C._num(timeout) and 1 <= timeout <= 420,
            "SA-CASSCF derivative coupling supports Linux/Windows CPU and a 1–420 second worker timeout","E_USAGE")
    try:
        t = normalize(_read(task,C.MAX_BYTES) if isinstance(task,(str,os.PathLike)) else task)
    except Error:
        raise
    except (OSError,ValueError,TypeError,RecursionError) as e:
        raise Error("E_INPUT",str(e)) from e
    py = os.path.abspath(os.path.expanduser(os.fspath(pyscf_python or os.environ.get(
        "MOLVIZ_PYSCF_PYTHON") or sys.executable)))
    with tempfile.TemporaryDirectory(prefix="molviz-sa-casscf-coupling-") as d:
        inp,out,cfg = (Path(d)/f for f in ("task.json","result.json","config.py"))
        inp.write_bytes(C._canonical(t))
        cfg.write_text("# Stock PySCF settings.\n",encoding="utf-8")
        env = dict(os.environ,OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",
                   PYSCF_CONFIG_FILE=str(cfg),PYSCF_TMPDIR=d,TMPDIR=d)
        try:
            stat = subprocess.run([py,"-I","-B",str(Path(__file__).absolute()),"--worker",str(inp),str(out)],
                                  cwd=d,env=env,capture_output=True,check=False,timeout=timeout)
        except subprocess.TimeoutExpired as ex:
            raise Error("E_TIMEOUT","derivative-coupling worker timed out before a complete stencil") from ex
        except OSError as ex:
            raise Error("E_ENGINE_MISSING","could not execute PySCF backend") from ex
        try:
            a = _read(out,FINAL_LIMIT)
            C._need(type(a) is dict and type(a.get("ok")) is bool and a["ok"] is (stat.returncode==0),
                    "invalid derivative-coupling worker status")
            if a["ok"]:
                return verify(t,a)
            b = a["error"]
            C._need(set(a)=={"ok","error"} and type(b) is dict and set(b)=={"code","message"}
                    and type(b["message"]) is str
                    and b["code"] in {"E_USAGE","E_NOCONV","E_ENGINE_MISSING","E_COMPUTE"},
                    "invalid worker error receipt")
            raise Error(b["code"],b["message"])
        except Error:
            raise
        except (OSError,TypeError,ValueError,KeyError,RecursionError) as ex:
            raise Error("E_COMPUTE","invalid derivative-coupling receipt: "+str(ex)) from ex


if __name__ == "__main__":
    if len(sys.argv) != 4 or sys.argv[1] != "--worker":
        raise SystemExit("internal SA-CASSCF derivative coupling worker request required")
    raise SystemExit(_worker(sys.argv[2],sys.argv[3]))

