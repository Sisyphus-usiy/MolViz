"""Analytic first clamped-nuclei static beta of a fixed-weight SA-CASSCF objective."""
from __future__ import annotations
from itertools import permutations
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

if __package__:
    from . import casscf_gradient as C, sa_casscf as S, sa_casscf_gradient as G, sa_casscf_rootwise_gradient as R
else:
    sys.path.insert(0,str(Path(__file__).resolve().parent))
    import casscf_gradient as C, sa_casscf as S, sa_casscf_gradient as G, sa_casscf_rootwise_gradient as R

INPUT="molviz.sa-casscf-weighted-static-hyperpolarizability/1"
RESULT="molviz.sa-casscf-weighted-static-hyperpolarizability-result/1"
Error=C.Error
ORIGIN_SHIFT=(.613,-.337,.523)
MAX_REPORT=8*1024*1024

def normalize(t):
    C._need(type(t) is dict and t.get("schema")==INPUT,
            "requires the explicit static fixed-weight SA-CASSCF hyperpolarizability schema","E_USAGE")
    return dict(G.normalize(dict(t,schema=G.INPUT)),schema=INPUT)

def _read(p,limit):
    def no(x): raise ValueError("nonfinite JSON number "+x)
    def f(q):
        x=float(q)
        if not math.isfinite(x): no("overflow")
        return x
    with open(p,"rb") as v: s=v.read(limit+1)
    if len(s)>limit: raise ValueError("static SA-CASSCF beta JSON exceeds byte limit")
    return json.loads(s,object_pairs_hook=C._pairs,parse_constant=no,parse_float=f)

def _cubic_tensor(directional):
    import numpy as np
    I=np.eye(3)
    A=np.empty((3,3,3))
    for i in range(3):
        A[i,i,i]=directional(I[i])
        for j in range(i):
            plus,minus=directional(I[i]+I[j]),directional(I[i]-I[j])
            for p in set(permutations((i,i,j))): A[p]=(plus-minus-2*A[j,j,j])/6.
            for p in set(permutations((i,j,j))): A[p]=(plus+minus-2*A[i,i,i])/6.
    triple=(directional(I.sum(axis=0))-sum(A[i,i,i] for i in range(3))-
            3*sum(A[i,i,j] for i in range(3) for j in range(3) if i!=j))/6.
    for p in set(permutations((0,1,2))): A[p]=triple
    u=np.array([.43,-.22,.64])
    C._need(abs(np.einsum("ijk,i,j,k",A,u,u,u)-directional(u))<2e-8,
            "inconsistent cubic directional reconstruction")
    return A

def _response(t,q):
    import numpy as np
    ne,n,c,k,p=C._dims(t); m=len(t["atoms"]);d=len(p)
    required={"center_xyz_bohr","center_ao_overlap","rhf_mos","seed_mos","optimized_shared_mos",
        "sa_reference","ci_rediagonalization_overlap","ci_rediagonalization_shift_hartree",
        "rotation_pairs","center_mo_hcore","center_mo_conventional_eri","nuclear_repulsion_hartree",
        "lab_origins_bohr","two_origins_position_operator_ao"}
    C._need(type(q) is dict and set(q)==required,"incomplete analytic static beta witness")
    xyz=C._array(q["center_xyz_bohr"],(m,3))
    O=C._array(q["center_ao_overlap"],(n,n))
    A,Y,M=(C._array(q[f],(n,n)) for f in ("rhf_mos","seed_mos","optimized_shared_mos"))
    fixed=[i-1 for i in t["active_rhf_orbitals"]]
    rest=[i for i in range(n) if i not in fixed]
    C._need(np.max(abs(xyz-C._center(t)))<1e-12 and np.max(abs(O-O.T))<1e-10 and np.linalg.eigvalsh(O)[0]>1e-8 and
            all(np.max(abs(U.T@O@U-np.eye(n)))<1e-8 for U in (A,Y,M)) and
            np.max(abs(Y-A[:,rest[:c]+fixed+rest[c:]]))<1e-10 and
            q["rotation_pairs"]==[list(x) for x in p],"center geometry or shared AO/MO partition mismatch")
    ac=float(C._min_overlap(Y[:,c:c+k],O,M[:,c:c+k]))
    ic=float(C._min_overlap(Y[:,:c],O,M[:,:c]))
    C._need(min(ac,ic)>=C.MIN_OVERLAP,"current shared SA branch lost requested active/core orbital character","E_NOCONV")
    ref=q["sa_reference"]
    E=ref["weighted_objective_hartree"]
    old=C._old_receipt(n,E,t["basis"]); old["method"]="SA-CASSCF"
    try: S.verify(ref,G._opts(t),old)
    except (TypeError,ValueError,KeyError) as ex: raise Error("E_COMPUTE","invalid averaged reference: "+str(ex)) from ex
    io,shift=q["ci_rediagonalization_overlap"],q["ci_rediagonalization_shift_hartree"]
    C._need(ref["total_electrons"]==ne and ref["weighted_orbital_gradient_norm"]<=G.NORM
            and C._num(io) and .9999<=io<=1+1e-9 and C._num(shift) and 0<=shift<=1e-9,
            "shared SA stationary wavefunction not resolved","E_NOCONV")
    org=C._array(q["lab_origins_bohr"],(2,3))
    D=C._array(q["two_origins_position_operator_ao"],(2,3,n,n))
    C._need(np.max(abs(org[0]-xyz.mean(axis=0)))<1e-12 and
            np.max(abs(org[1]-org[0]-ORIGIN_SHIFT))<1e-12 and
            np.max(abs(D-D.swapaxes(-1,-2)))<1e-10 and
            np.max(abs(D[1]-D[0]+np.asarray(ORIGIN_SHIFT)[:,None,None]*O))<1e-9,
            "electronic length-gauge origin witness failed")
    Z=np.asarray([C.Z[a["symbol"]] for a in t["atoms"]])
    nuc_field=np.asarray([-Z@(xyz-r0) for r0 in org])
    nuc=q["nuclear_repulsion_hartree"]
    known=sum(float(Z[i]*Z[j])/np.linalg.norm(xyz[i]-xyz[j]) for i in range(m) for j in range(i))
    C._need(C._num(nuc) and abs(nuc-known)<1e-9,"invalid nuclear repulsion reference")
    h=C._array(q["center_mo_hcore"],(n,n))
    g=C._array(q["center_mo_conventional_eri"],(n,n,n,n))
    C._need(np.max(abs(h-h.T))<1e-10 and np.max(abs(g-g.swapaxes(0,1)))<1e-10
            and np.max(abs(g-g.swapaxes(2,3)))<1e-10 and np.max(abs(g-g.transpose(2,3,0,1)))<1e-10,
            "invalid symmetric conventional MO integrals")
    T=C._singlet_basis(k)
    mat=lambda a,v=0.:R._linear_singlet_operator(*a,v,c,k,T)
    H=mat((h,g),nuc)
    roots,Q=np.linalg.eigh(H)
    gap=float(min(np.diff(roots[:3])))
    C._need(gap>=G.GAP,"two reported singlets or first excluded singlet too close for analytic third response","E_NOCONV")
    w=np.asarray(t["state_weights"])
    C._need(np.max(abs(roots[:2]-[v["energy_hartree"] for v in ref["roots"]]))<1e-9 and abs(w@roots[:2]-E)<1e-9,
            "field-free pure singlet roots do not reconstruct the actual averaged objective")
    center=lambda a:Q.T@a@Q
    first=[tuple(R._angle_slot_sum(j,a) for a in (h,g)) for j in p]
    fieldsa=np.einsum("pi,oapq,qj->oaij",M,D,M,optimize=True)
    Hangle=[center(mat(a)) for a in first]
    K=np.zeros((d,d))
    state_L=np.array([np.diag(a)[:2] for a in Hangle]).reshape(d,2)
    state_L_norm=float(np.linalg.norm(state_L@w))
    C._need(state_L_norm<=5e-7,"exact CI-weighted field-free orbital derivative is not stationary","E_NOCONV")
    def ci_second(A,B,AB):
        e=np.diag(AB).copy()[:2]
        for i in range(2):
            mask=np.arange(len(roots))!=i
            e[i]+=2*np.sum(A[mask,i]*B[mask,i]/(roots[i]-roots[mask]))
        return e
    for i,pa in enumerate(p):
        for j,pb in enumerate(p[:i+1]):
            u=tuple(.5*(R._angle_slot_sum(pa,Y)+R._angle_slot_sum(pb,X)) for X,Y in zip(first[i],first[j]))
            K[i,j]=K[j,i]=w@ci_second(Hangle[i],Hangle[j],center(mat(u)))
    hmin=float(np.linalg.eigvalsh(K).min()) if d else None
    C._need(not d or hmin>=C.MIN_RELAXED_ORBITAL_CURVATURE,
            "unstable analytic CI-relaxed angular Hessian: "+str(hmin),"E_NOCONV")
    z0=np.zeros_like(g)
    def fieldmat(A,v=0.): return mat((A,z0),v)
    def reconstruct(O,N):
        F=[center(fieldmat(x,v)) for x,v in zip(O,N)]
        B=np.zeros((d,3))
        for i,z in enumerate(p):
            for j in range(3):
                B[i,j]=w@ci_second(Hangle[i],F[j],center(fieldmat(R._angle_slot_sum(z,O[j]))))
        U=-np.linalg.solve(K,B) if d else np.zeros((0,3))
        residual=float(np.max(abs(K@U+B))) if d else 0.
        C._need(residual<1e-10,"field-angle response solve did not meet residual tolerance","E_NOCONV")
        c2=np.array([[w@ci_second(x,y,np.zeros_like(H)) for y in F] for x in F])
        alpha=-c2-B.T@U
        C._need(np.max(abs(alpha-alpha.T))<1e-10 and np.linalg.eigvalsh(alpha)[0]>=-1e-9,
                "weighted static response sign/symmetry check failed","E_NOCONV")
        for i,j in ((i,j) for i in range(d) for j in range(3)):
            C._need(abs(B[i,j])<1e3,"unresolved field-angle derivative","E_NOCONV")
        generators=np.zeros((d,n,n))
        for w_i,(a,b) in enumerate(p):
            generators[w_i,a,b]=1.; generators[w_i,b,a]=-1.
        def third(x,force):
            f=np.einsum("i,ijk->jk",force,O); nu=float(force@N)
            h1,g1=(R._dense_slot_sum(x,a) for a in (h,g))
            h2,g2=(R._dense_slot_sum(x,a) for a in (h1,g1))
            h3,g3=(R._dense_slot_sum(x,a) for a in (h2,g2))
            F1=R._dense_slot_sum(x,f); F2=R._dense_slot_sum(x,F1)
            J1=center(mat((h1,g1))+fieldmat(f,nu))
            J2=center(mat((h2,g2))+2*fieldmat(F1))
            J3=center(mat((h3,g3))+3*fieldmat(F2))
            zz=np.diag(J3).copy()[:2]
            for i in range(2):
                mask=np.arange(len(roots))!=i
                v=J1[mask,i]/(roots[i]-roots[mask])
                zz[i]+=6*(J2[mask,i]@v+v@J1[np.ix_(mask,mask)]@v-J1[i,i]*(v@v))
            return float(-w@zz)
        beta=_cubic_tensor(lambda u:third(np.einsum("i,ijk->jk",U@u,generators),u))
        fixed_beta=_cubic_tensor(lambda u:third(np.zeros((n,n)),u))
        full_dipole=np.array([-w@np.diag(x)[:2] for x in F])
        return alpha,beta,fixed_beta,full_dipole,residual
    a,b,f,mu,eps=reconstruct(fieldsa[0],nuc_field[0])
    ap,bp,fp,mup,_=reconstruct(fieldsa[1],nuc_field[1])
    gauge=max(float(np.max(abs(a-ap))),float(np.max(abs(b-bp))),float(np.max(abs(mu-mup))),float(np.max(abs(f-fp))))
    C._need(gauge<1e-8,"neutral molecular origin shift changed static response","E_NOCONV")
    return dict(fully_relaxed_weighted_beta_au=b.tolist(),fixed_shared_orbital_ci_beta_au=f.tolist(),
        shared_orbital_beta_increment_au=(b-f).tolist(),linear_alpha_check_au=a.tolist(),
        zero_field_total_dipole_check_au=mu.tolist(),minimum_orbital_curvature_hartree_per_rad2=hmin,
        minimum_singlet_gap_hartree=gap,analytic_stationarity_norm=state_L_norm,
        response_equation_residual=eps,maximum_origin_check_discrepancy_au=gauge,active_overlap_min=ac,inactive_overlap_min=ic,
        field_free_root_energies_hartree=roots[:2].tolist(),fixed_state_weights=w.tolist(),
        field_coupling="length_gauge_electron_plus_F_dot_r_nucleus_minus_F_dot_ZR",
        tensor_convention="beta_abc=-d3_fixed_weight_shared_orbital_objective_dFa_dFb_dFc",
        three_cartesian_axes=["x","y","z"],rank_symmetric_tensor=True,
        analytic_ci_reduced_orbital_hessian=True,analytic_mixed_orbital_field_block=True,
        analytic_cubic_response=True,clamped_nuclei=True,finite_angle_perturbations=0,field_displaced_electronic_calculations=0,
        static_zero_frequency=True,individual_root_property=False,dynamic_response=False)

def verify(t,b):
    C._need(type(b) is dict and set(b)=={"ok","schema","request","request_sha256","pyscf_version","native","summary"}
            and b["ok"] is True and b["schema"]==RESULT and b["request"]==t and b["request_sha256"]==C._digest(t)
            and b["pyscf_version"]==C.PYSCF_VERSION,
            "static beta receipt not bound to the exact fixed-weight request and backend")
    C._need(C._equivalent(_response(t,b["native"]),b["summary"]),
            "analytic static beta summary conflicts with the raw response and gauge witness")
    return b

def _compute(t):
    import numpy as np
    import pyscf
    from pyscf import gto
    C._need(pyscf.__version__==C.PYSCF_VERSION,"static beta requires PySCF "+C.PYSCF_VERSION,"E_ENGINE_MISSING")
    pyscf.lib.num_threads(1)
    ne,n,c,k,p=C._dims(t)
    xyz=np.asarray(C._center(t))
    mol=gto.M(atom=[(x["symbol"],v) for x,v in zip(t["atoms"],xyz)],unit="Bohr",
              basis=t["basis"],charge=0,spin=0,cart=False,symmetry=False,verbose=0,max_memory=600,parse_arg=False)
    C._need(mol.nelectron==ne and mol.nao_nr()==n and not mol.ecp and not mol.cart,"unexpected conventional molecular model")
    ref,_,mf,mc,Y,M,ci,d1,d2,D1,D2,ov,es=S.solve(mol,G._opts(t),gradient_state=True)
    org=np.stack([xyz.mean(axis=0),xyz.mean(axis=0)+ORIGIN_SHIFT])
    dip=[]
    for x in org:
        with mol.with_common_orig(x): dip.append(mol.intor("int1e_r",comp=3,hermi=1))
    h=R._in_mo(mol.intor_symmetric("int1e_kin")+mol.intor_symmetric("int1e_nuc"),M)
    g=R._in_mo(mol.intor("int2e",aosym="s1"),M)
    q=dict(center_xyz_bohr=xyz.tolist(),center_ao_overlap=np.asarray(mf.get_ovlp()).tolist(),
           rhf_mos=np.asarray(mf.mo_coeff).tolist(),seed_mos=Y.tolist(),optimized_shared_mos=M.tolist(),
           sa_reference=ref,ci_rediagonalization_overlap=ov,ci_rediagonalization_shift_hartree=es,
           rotation_pairs=[list(x) for x in p],center_mo_hcore=h.tolist(),center_mo_conventional_eri=g.tolist(),
           nuclear_repulsion_hartree=float(mol.energy_nuc()),lab_origins_bohr=org.tolist(),
           two_origins_position_operator_ao=np.asarray(dip).tolist())
    return dict(ok=True,schema=RESULT,request=t,request_sha256=C._digest(t),pyscf_version=C.PYSCF_VERSION,native=q,summary=_response(t,q))

def _worker(inp,out):
    try: b=_compute(normalize(_read(inp,C.MAX_BYTES)))
    except Error as e: b=dict(ok=False,error=dict(code=e.code,message=str(e)[:750]))
    except ImportError: b=dict(ok=False,error=dict(code="E_ENGINE_MISSING",message="selected worker lacks pinned scientific dependencies"))
    except ArithmeticError as e: b=dict(ok=False,error=dict(code="E_NOCONV",message=str(e)[:750]))
    except Exception as e: b=dict(ok=False,error=dict(code="E_COMPUTE",message=(type(e).__name__+": "+str(e))[:750]))
    Path(out).write_bytes(C._canonical(b))
    return int(not b["ok"])

def run(task,*,pyscf_python=None,timeout=180):
    C._need(sys.platform.startswith(("linux", "win")) and C._num(timeout) and 1<=timeout<=240,
            "static SA-CASSCF beta is available on Linux/Windows CPU with a 1–240 second timeout","E_USAGE")
    try: t=normalize(_read(task,C.MAX_BYTES) if isinstance(task,(str,os.PathLike)) else task)
    except Error: raise
    except (TypeError,ValueError,OSError,RecursionError) as e: raise Error("E_INPUT",str(e)) from e
    py=os.path.abspath(os.path.expanduser(os.fspath(pyscf_python or os.environ.get("MOLVIZ_PYSCF_PYTHON") or sys.executable)))
    with tempfile.TemporaryDirectory(prefix="molviz-sa-casscf-weighted-beta-") as here:
        i,o,cfg=(Path(here)/x for x in ("task.json","result.json","pyscf_config.py"))
        i.write_bytes(C._canonical(t))
        cfg.write_text("# pinned worker settings\n",encoding="utf-8")
        env=dict(os.environ,OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",
                 PYSCF_CONFIG_FILE=str(cfg),PYSCF_TMPDIR=here,TMPDIR=here)
        try:
            p=subprocess.run([py,"-I","-B",str(Path(__file__).absolute()),"--worker",str(i),str(o)],
                             cwd=here,capture_output=True,env=env,timeout=timeout,check=False)
        except subprocess.TimeoutExpired as e:
            raise Error("E_TIMEOUT","static beta worker timed out without a complete receipt") from e
        except OSError as e:
            raise Error("E_ENGINE_MISSING","could not execute the pinned worker") from e
        try:
            b=_read(o,MAX_REPORT)
            C._need(type(b) is dict and type(b.get("ok")) is bool and b["ok"] is (p.returncode==0),
                    "invalid static beta backend receipt status")
            if b["ok"]: return verify(t,b)
            x=b["error"]
            C._need(set(b)=={"ok","error"} and type(x) is dict and set(x)=={"code","message"}
                    and x["code"] in {"E_USAGE","E_NOCONV","E_ENGINE_MISSING","E_COMPUTE"} and type(x["message"]) is str,
                    "invalid weighted hyperpolarizability backend error")
            raise Error(x["code"],x["message"])
        except Error: raise
        except (OSError,TypeError,ValueError,KeyError,RecursionError) as e:
            raise Error("E_COMPUTE","invalid static weighted beta receipt: "+str(e)) from e

if __name__=="__main__":
    if len(sys.argv)!=4 or sys.argv[1]!="--worker":
        raise SystemExit("internal static weighted hyperpolarizability worker request required")
    raise SystemExit(_worker(sys.argv[2],sys.argv[3]))
