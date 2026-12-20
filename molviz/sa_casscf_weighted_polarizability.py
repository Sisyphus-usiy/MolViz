"""Static electronic polarizability of the fixed-weight SA-CASSCF objective.

The fixed-orbital pure-singlet response is analytic. The relaxed shared-
orbital correction uses a numerical two-angle Hessian and property gradient
at zero field. Neither individual-state nor all-analytic response is claimed.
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
    sys.path.insert(0,str(Path(__file__).resolve().parent))
    import casscf_gradient as C, sa_casscf_gradient as G, sa_casscf as S

INPUT="molviz.sa-casscf-weighted-static-polarizability/1"
RESULT="molviz.sa-casscf-weighted-static-polarizability-result/1"
Error=C.Error
GAP=2e-3
ORIGIN_SHIFT=(0.137,-0.249,0.397)
MIN_CURVATURE=1e-4
FINAL_LIMIT=2*1024*1024


def normalize(t):
    C._need(type(t) is dict and t.get("schema")==INPUT,
            "requires the explicit fixed-weight SA-CASSCF static polarizability schema","E_USAGE")
    return dict(G.normalize(dict(t,schema=G.INPUT)),schema=INPUT)


def _read(path, limit):
    def no_nonfinite(_):
        raise ValueError("nonfinite JSON literal")
    def finite_float(s):
        x=float(s)
        if not math.isfinite(x):
            raise ValueError("nonfinite JSON numeric overflow")
        return x
    with open(path,"rb") as f:
        raw=f.read(limit+1)
    if len(raw)>limit:
        raise ValueError("weighted SA polarizability JSON exceeds the byte limit")
    return json.loads(raw,object_pairs_hook=C._pairs,parse_constant=no_nonfinite,parse_float=finite_float)


def _one_particle_action(active):
    import numpy as np
    k=len(active)
    I=np.eye(k)
    return (np.einsum("pr,qs->pqrs",active,I)+np.einsum("pr,qs->pqrs",I,active)).reshape(k*k,k*k)


def _fixed_response(roots,w,M):
    import numpy as np
    R=np.zeros((3,3))
    for i in range(2):
        for j in range(i+1,len(roots)):
            wj=w[j] if j<2 else 0.
            if w[i]==wj:
                continue
            denom=roots[j]-roots[i]
            C._need(denom>=GAP,"selected weighted singlet has an unresolved excitation gap","E_NOCONV")
            R+=2*(w[i]-wj)*np.outer(M[:,i,j],M[:,i,j])/denom
    return R


def _singlet_system(h,z,nuc,c,k):
    import numpy as np
    act=slice(c,c+k)
    a=h[act,act].copy()
    e=float(nuc+2*np.trace(h[:c,:c]))
    for i in range(c):
        a+=2*z[act,act,i,i]-z[act,i,i,act]
        for j in range(c):
            e+=2*z[i,i,j,j]-z[i,j,j,i]
    T=C._singlet_basis(k)
    H=T.T@(_one_particle_action(a)+z[act,act,act,act].transpose(0,2,1,3).reshape(k*k,k*k))@T
    C._need(np.max(abs(H-H.T))<1e-10,"non-Hermitian active singlet Hamiltonian")
    val,V=np.linalg.eigh(H)
    roots=val+e
    gap=float(min(np.diff(roots[:3])))
    C._need(np.isfinite(roots).all() and gap>=GAP,
            "first two singlets or first excluded state have insufficient spectral separation","E_NOCONV")
    return H,float(e),V,roots,gap


def _field_matrix(O,dip_nucleus,c,k,T):
    # F enters the electron Hamiltonian as +F r, and the nucleus as -F ZR.
    import numpy as np
    out=[]
    for A,Z in zip(O,dip_nucleus):
        h=T.T@_one_particle_action(A[c:c+k,c:c+k])@T
        h+=(2*np.trace(A[:c,:c])-Z)*np.eye(T.shape[1])
        out.append(h)
    return np.asarray(out)


def _summary(t, q):
    import numpy as np
    ne,n,c,k,p=C._dims(t)
    d=len(p)
    m=len(t["atoms"])
    y=k*(k+1)//2
    fields={"center_xyz_bohr","sa_reference","ci_rediagonalization_overlap",
        "ci_rediagonalization_shift_hartree","center_ao_overlap","center_rhf_mos",
        "center_seed_mos","center_optimized_mos","origins_bohr","position_ao",
        "center_singlet_hamiltonian","core_energy_hartree","center_singlet_eigenvectors",
        "center_orbital_curvature","orbital_samples"}
    C._need(type(q) is dict and set(q)==fields,"incomplete weighted-response evidence")
    w=np.asarray(t["state_weights"])
    xyz=C._array(q["center_xyz_bohr"],(m,3))
    overlap=C._array(q["center_ao_overlap"],(n,n))
    R,Y,M=(C._array(q[f],(n,n)) for f in ("center_rhf_mos","center_seed_mos","center_optimized_mos"))
    ids=[i-1 for i in t["active_rhf_orbitals"]]
    rest=[i for i in range(n) if i not in ids]
    C._need(np.max(abs(xyz-C._center(t)))<1e-12 and np.max(abs(overlap-overlap.T))<1e-10
            and np.linalg.eigvalsh(overlap)[0]>1e-8
            and all(np.max(abs(x.T@overlap@x-np.eye(n)))<1e-8 for x in (R,Y,M))
            and np.max(abs(Y-R[:,rest[:c]+ids+rest[c:]]))<1e-10,
            "geometry, AO metric or selected canonical orbitals disagree")
    active=C._min_overlap(Y[:,c:c+k],overlap,M[:,c:c+k])
    inactive=C._min_overlap(Y[:,:c],overlap,M[:,:c])
    C._need(min(active,inactive)>=C.MIN_OVERLAP,
            "optimized common orbitals changed the declared active/core character","E_NOCONV")
    ref=q["sa_reference"]
    energy=ref["weighted_objective_hartree"]
    old=C._old_receipt(n,energy,t["basis"])
    old["method"]="SA-CASSCF"
    try:
        S.verify(ref,G._opts(t),old)
    except (TypeError,ValueError,KeyError) as ex:
        raise Error("E_COMPUTE","invalid state-average reference: "+str(ex)) from ex
    ov,shift=q["ci_rediagonalization_overlap"],q["ci_rediagonalization_shift_hartree"]
    C._need(ref["total_electrons"]==ne and ref["weighted_orbital_gradient_norm"]<=G.NORM
            and C._num(ov) and .9999<=ov<=1+1e-9
            and C._num(shift) and 0<=shift<=1e-9,
            "zero-field ordered shared-state orbital/CI stationary tests failed","E_NOCONV")
    org=C._array(q["origins_bohr"],(2,3))
    ops=C._array(q["position_ao"],(2,3,n,n))
    C._need(np.max(abs(org[0]-xyz.mean(axis=0)))<1e-12
            and np.max(abs(org[1]-org[0]-ORIGIN_SHIFT))<1e-12
            and np.max(abs(ops-ops.transpose(0,1,3,2)))<1e-10
            and np.max(abs(ops[1]-ops[0]+np.asarray(ORIGIN_SHIFT)[:,None,None]*overlap))<1e-9,
            "length-gauge spatial operator or origin identity failed")
    Hd=C._array(q["center_singlet_hamiltonian"],(y,y))
    V=C._array(q["center_singlet_eigenvectors"],(y,y))
    ec=q["core_energy_hartree"]
    C._need(C._num(ec) and np.max(abs(Hd-Hd.T))<1e-10 and
            np.max(abs(V.T@V-np.eye(y)))<1e-10,"invalid complete center singlet eigensystem")
    val=np.linalg.eigvalsh(Hd)
    roots=val+ec
    C._need(np.max(abs(Hd@V - V*val))<1e-9
            and np.max(abs(roots[:2]-[a["energy_hartree"] for a in ref["roots"]]))<1e-9
            and abs(w@roots[:2]-energy)<1e-9,
            "full active singlets do not reconstruct the stationary shared-orbital objective")
    gap=float(min(np.diff(roots[:3])))
    C._need(gap>=GAP,"first two or first excluded singlet too close","E_NOCONV")
    T=C._singlet_basis(k)
    charge=np.asarray([C.Z[a["symbol"]] for a in t["atoms"]])
    dip=np.einsum("pi,oapq,qj->oaij",M,ops,M)
    centered=np.asarray([xyz-s for s in org])
    nu=np.einsum("i,oia->oa",charge,centered)
    Fs=np.asarray([_field_matrix(A,Z,c,k,T) for A,Z in zip(dip,nu)])
    center_ops=np.asarray([V.T@x@V for x in Fs.reshape(6,y,y)]).reshape(2,3,y,y)
    weighted_field_grad=np.einsum("i,oaii->oa",w,center_ops[:,:,:2,:2])
    C._need(np.max(abs(Fs[1]-Fs[0]))<1e-8,
            "neutral molecular field operator must be origin invariant")
    fixed=np.asarray([_fixed_response(roots,w,X) for X in center_ops])

    F=q["center_orbital_curvature"]
    K=C._array(F["hessian"],(2,d,d))
    grad=C._array(F["gradient"],(2,d))
    curveroots=C._array(F["lowest_three_singlet_energies_hartree"],(3,))
    C._need(F["pairs"]==[list(a) for a in p] and F["steps_rad"]==list(C.HESS_STEPS)
            and type(F["n_scalar"]) is int and F["n_scalar"]==1+4*d*d
            and np.max(abs(curveroots-roots[:3]))<1e-9
            and C._num(F["weighted_center_energy_hartree"])
            and abs(F["weighted_center_energy_hartree"]-energy)<1e-9
            and C._num(F["smallest_singlet_probe_gap_hartree"])
            and G.GAP<=F["smallest_singlet_probe_gap_hartree"]<=min(np.diff(curveroots))
            and max(np.linalg.norm(grad,axis=1))<=5e-6,
            "center CI-relaxed orbital curvature not tied to the verified objective","E_NOCONV")
    if d:
        driftK=float(np.linalg.norm(K[0]-K[1],ord=2))
        eigs=np.linalg.eigvalsh(K)
        C._need(np.max(abs(K - K.transpose(0,2,1)))<1e-10 and
                min(eigs.ravel())>=max(MIN_CURVATURE,2*driftK) and
                np.max(eigs[:,-1]/eigs[:,0])<1e5,
                "shared-state orbital response is unstable or ill-conditioned","E_NOCONV")
    else:
        driftK=0.
        eigs=np.empty((2,0))
    B=np.zeros((2,2,d,3))
    gap=min(gap,float(F["smallest_singlet_probe_gap_hartree"]))
    samples=q["orbital_samples"]
    C._need(type(samples) is list and len(samples)==4*d,"incomplete two-step mixed response stencil")
    ix=0
    for qi,h in enumerate(C.HESS_STEPS):
        for j in range(d):
            for sign in (-1,1):
                r=samples[ix]
                ix+=1
                C._need(type(r) is dict and set(r)=={"step_rad","rotation_pair","sign",
                        "root_separation_hartree","field_derivative_by_origin_au"} and
                        r["step_rad"]==h and r["rotation_pair"]==list(p[j]) and
                        type(r["sign"]) is int and r["sign"]==sign and
                        C._num(r["root_separation_hartree"]) and r["root_separation_hartree"]>=GAP,
                        "invalid ordered shared-orbital mixed response displacement")
                gradF=C._array(r["field_derivative_by_origin_au"],(2,3))
                C._need(np.max(abs(gradF[0]-gradF[1]))<1e-8,
                        "neutral field derivative failed origin invariance")
                B[:,qi,j,:]+=sign*gradF/(2*h)
                gap=min(gap,r["root_separation_hartree"])
    rel=np.zeros((2,2,3,3))
    response=np.zeros((2,2,d,3))
    err=np.zeros((2,2))
    for o in range(2):
        for j in range(2):
            if d:
                response[o,j]=-np.linalg.solve(K[j],B[o,j])
                rel[o,j]=-B[o,j].T@response[o,j]
                err[o,j]=np.max(abs(K[j]@response[o,j]+B[o,j]))
    alpha=fixed[:,None,:,:]+rel
    dst=float(np.max(abs(alpha[0,1]-alpha[0,0])))
    orerr=float(np.max(abs(alpha[1]-alpha[0])))
    sym=float(np.max(abs(alpha-alpha.transpose(0,1,3,2))))
    C._need(dst<=5e-4*(1+np.max(abs(alpha))) and orerr<=2e-7 and sym<=1e-8
            and np.linalg.eigvalsh(fixed).min()>=-1e-10
            and np.linalg.eigvalsh(rel).min()>=-1e-10 and np.max(err)<=1e-9,
            "orbital stencil, origin/symmetry/positivity or linear-system closure failed",
            "E_NOCONV")
    A=alpha[0,1]
    return dict(method="SA-CASSCF",state_weights=w.tolist(),weighted_objective_hartree=energy,
                center_all_singlet_roots=roots.tolist(),
                electron_nuclear_length_gauge_dipole_au=(-weighted_field_grad[0]).tolist(),
                primary_fixed_ci_tensor_au=fixed[0].tolist(),
                primary_orbital_relaxation_tensor_au=rel[0,1].tolist(),
                weighted_objective_static_tensor_au=A.tolist(),isotropic_trace_over_three_au=float(np.trace(A)/3),
                primary_eigenvalues_au=np.linalg.eigvalsh(A).tolist(),
                center_orbital_hessian_spectrum=eigs.tolist(),
                center_orbital_stationarity=grad.tolist(),center_orbital_steps=list(C.HESS_STEPS),
                center_orbital_hessian_step_difference_hartree_per_radian_squared=driftK,
                active_alignment_min=float(active),inactive_alignment_min=float(inactive),
                field_response_source_by_origin_and_step=B.tolist(),
                field_response_solution_by_origin_and_step=response.tolist(),
                field_response_residual_max=float(np.max(err)),
                two_step_max_tensor_difference_au=dst,origin_max_tensor_difference_au=orerr,
                tested_origins_bohr=org.tolist(),all_probed_minimum_singlet_gap_hartree=gap,
                native_field_displaced_scf_count=0,hessian_numerical_orbital_angles=True,
                pure_singlet_fixed_orbital_response_analytic=True,
                is_single_state_response=False,clamped_nuclei=True,static_not_dynamic=True)


def verify(t,result):
    C._need(type(result) is dict and set(result)=={"ok","schema","request","request_sha256",
               "pyscf_version","native","summary"} and result["ok"] is True and result["schema"]==RESULT
            and result["request"]==t and result["request_sha256"]==C._digest(t)
            and result["pyscf_version"]==C.PYSCF_VERSION,
            "weighted SA static-response receipt has a mismatched exact request or backend")
    C._need(C._equivalent(_summary(t,result["native"]),result["summary"]),
            "weighted SA polarizability summary conflicts with its orbital/mixed response evidence")
    return result


def _compute(t):
    import numpy as np
    import pyscf
    from pyscf import gto,ao2mo
    from scipy.linalg import expm
    C._need(pyscf.__version__==C.PYSCF_VERSION,"requires exact PySCF "+C.PYSCF_VERSION,"E_ENGINE_MISSING")
    pyscf.lib.num_threads(1)
    ne,n,c,k,p=C._dims(t)
    xyz=np.asarray(C._center(t))
    w=np.asarray(t["state_weights"])
    d=len(p)
    mol=gto.M(atom=[(a["symbol"],x) for a,x in zip(t["atoms"],xyz)],unit="Bohr",basis=t["basis"],
              charge=0,spin=0,cart=False,symmetry=False,verbose=0,max_memory=600,parse_arg=False)
    C._need(mol.nelectron==ne and mol.nao_nr()==n and not mol.ecp and not mol.cart,"unexpected AO model")
    try:
        ref,_,mf,_,Y,M,_,_,_,_,_,ov,es=S.solve(mol,G._opts(t),gradient_state=True)
    except ArithmeticError as e:
        raise C.Error("E_NOCONV",str(e)) from e
    C._need(ref["weighted_orbital_gradient_norm"]<=G.NORM and ov>=.9999 and es<=1e-9,
            "weighted SA orbital or ordered CI solution is not resolved", "E_NOCONV")
    overlap=np.asarray(mf.get_ovlp())
    C._need(min(C._min_overlap(Y[:,:c],overlap,M[:,:c]),
                C._min_overlap(Y[:,c:c+k],overlap,M[:,c:c+k]))>=C.MIN_OVERLAP,
            "actual optimized branch changed the requested orbital selection", "E_NOCONV")
    h=M.T@(mol.intor_symmetric("int1e_kin")+mol.intor_symmetric("int1e_nuc"))@M
    z=np.asarray(ao2mo.kernel(mol,M,compact=False)).reshape((n,)*4)
    origin=xyz.mean(axis=0)
    orgs=[origin,origin+ORIGIN_SHIFT]
    dipAO=[]
    for q in orgs:
        with mol.with_common_orig(q):
            dipAO.append(mol.intor("int1e_r",comp=3,hermi=1))
    C._need(np.max(abs(dipAO[1]-dipAO[0]+np.asarray(ORIGIN_SHIFT)[:,None,None]*overlap))<1e-10,
            "position integral origin identity failed")
    dip=np.asarray([np.einsum("pi,apq,qj->aij",M,X,M) for X in dipAO])
    q_nuc=mol.atom_charges()
    nu=[q_nuc@(xyz-q) for q in orgs]
    E_nuc=float(mol.energy_nuc())
    i,j=zip(*p) if p else ([],[])
    orbit=[]

    T=C._singlet_basis(k)
    H,e,V,roots,gap=_singlet_system(h,z,E_nuc,c,k)
    stability=G._weighted_hessian(mol,M,c,k,p,w)
    # Emit exact nuclear/zero-field state evidence, then reconstruct the actual
    # response from the serialized origins, state operators and angle nodes.
    for step in C.HESS_STEPS:
        for j0 in range(d):
            x=np.zeros(d)
            for sign in (-1,1):
                x[j0]=sign*step
                X=np.zeros((n,n))
                X[i,j]=x
                X[j,i]=-x
                Q=expm(X)[:,:c+k]
                qq=Q.T@h@Q
                zg=np.einsum("pqrs,pi,qj,rk,sl->ijkl",z,Q,Q,Q,Q,optimize=True)
                _,_,W,rz,bg=_singlet_system(qq,zg,E_nuc,c,k)
                ops0=np.einsum("pi,oapq,qj->oaij",Q,dip,Q)
                deriv=[]
                for x0,nu0 in zip(ops0,nu):
                    F0=_field_matrix(x0,nu0,c,k,T)
                    FO=np.asarray([W.T@u@W for u in F0])
                    deriv.append(np.einsum("i,aii->a",w,FO[:,:2,:2]).tolist())
                orbit.append(dict(step_rad=step,rotation_pair=list(p[j0]),sign=sign,
                                   root_separation_hartree=bg,field_derivative_by_origin_au=deriv))

    raw=dict(center_xyz_bohr=mol.atom_coords().tolist(),sa_reference=ref,
        ci_rediagonalization_overlap=ov,ci_rediagonalization_shift_hartree=es,
        center_ao_overlap=overlap.tolist(),center_rhf_mos=np.asarray(mf.mo_coeff).tolist(),
        center_seed_mos=np.asarray(Y).tolist(),center_optimized_mos=M.tolist(),
        origins_bohr=[q.tolist() for q in orgs],position_ao=np.asarray(dipAO).tolist(),
        center_singlet_hamiltonian=H.tolist(),core_energy_hartree=e,center_singlet_eigenvectors=V.tolist(),
        center_orbital_curvature=stability,orbital_samples=orbit)
    return dict(ok=True,schema=RESULT,request=t,request_sha256=C._digest(t),pyscf_version=C.PYSCF_VERSION,
                native=raw,summary=_summary(t,raw))


def _worker(inp,out):
    try:
        a=_compute(normalize(_read(inp,C.MAX_BYTES)))
    except Error as ex:
        a=dict(ok=False,error=dict(code=ex.code,message=str(ex)[:750]))
    except ImportError:
        a=dict(ok=False,error=dict(code="E_ENGINE_MISSING",message="selected worker lacks PySCF/SciPy"))
    except ArithmeticError as ex:
        a=dict(ok=False,error=dict(code="E_NOCONV",message=str(ex)[:750]))
    except Exception as ex:
        a=dict(ok=False,error=dict(code="E_COMPUTE",message=(type(ex).__name__+": "+str(ex))[:750]))
    Path(out).write_bytes(C._canonical(a))
    return int(not a["ok"])


def run(task,*,pyscf_python=None,timeout=180):
    C._need(sys.platform.startswith(("linux", "win")) and C._num(timeout) and 1<=timeout<=240,
            "weighted SA static polarizability requires Linux/Windows CPU and a 1–240 second timeout","E_USAGE")
    try:
        t=normalize(_read(task,C.MAX_BYTES) if isinstance(task,(str,os.PathLike)) else task)
    except Error:
        raise
    except (OSError,ValueError,TypeError,RecursionError) as ex:
        raise Error("E_INPUT",str(ex)) from ex
    py=os.path.abspath(os.path.expanduser(os.fspath(pyscf_python or os.environ.get(
        "MOLVIZ_PYSCF_PYTHON") or sys.executable)))
    with tempfile.TemporaryDirectory(prefix="molviz-sa-casscf-weighted-alpha-") as root:
        i,o,cfg=(Path(root)/f for f in ("task.json","result.json","config.py"))
        i.write_bytes(C._canonical(t))
        cfg.write_text("# Stock PySCF settings.\n",encoding="utf-8")
        env=dict(os.environ,OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",
                 PYSCF_CONFIG_FILE=str(cfg),PYSCF_TMPDIR=root,TMPDIR=root)
        try:
            p=subprocess.run([py,"-I","-B",str(Path(__file__).absolute()),"--worker",str(i),str(o)],
                             cwd=root,capture_output=True,env=env,timeout=timeout,check=False)
        except subprocess.TimeoutExpired as ex:
            raise Error("E_TIMEOUT","weighted SA static polarizability worker timed out") from ex
        except OSError as ex:
            raise Error("E_ENGINE_MISSING","could not execute PySCF backend") from ex
        try:
            a=_read(o,FINAL_LIMIT)
            C._need(type(a) is dict and type(a.get("ok")) is bool and a["ok"] is (p.returncode==0),
                    "invalid weighted static-response worker status")
            if a["ok"]:
                return verify(t,a)
            b=a["error"]
            C._need(set(a)=={"ok","error"} and type(b) is dict and set(b)=={"code","message"}
                    and type(b["message"]) is str
                    and b["code"] in {"E_USAGE","E_NOCONV","E_ENGINE_MISSING","E_COMPUTE"},
                    "invalid worker error receipt")
            raise Error(b["code"],b["message"])
        except Error:
            raise
        except (OSError,ValueError,TypeError,KeyError,RecursionError) as ex:
            raise Error("E_COMPUTE","invalid weighted SA polarizability receipt: "+str(ex)) from ex


if __name__=="__main__":
    if len(sys.argv)!=4 or sys.argv[1]!="--worker":
        raise SystemExit("internal weighted SA-CASSCF static response worker request required")
    raise SystemExit(_worker(sys.argv[2],sys.argv[3]))
