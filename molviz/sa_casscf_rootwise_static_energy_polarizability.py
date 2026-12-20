"""Per-root DC energy curvature along the common stationary fixed-weight SA-CASSCF branch."""
from __future__ import annotations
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

INPUT="molviz.sa-casscf-rootwise-static-energy-polarizability/1"
RESULT="molviz.sa-casscf-rootwise-static-energy-polarizability-result/1"
Error=C.Error
ORIGIN_SHIFT=(.613,-.337,.523)
MAX_REPORT=8*1024*1024

def normalize(t):
    C._need(type(t) is dict and t.get("schema")==INPUT,
            "requires the explicit per-root shared fixed-weight SA-CASSCF static energy-curvature schema","E_USAGE")
    return dict(G.normalize(dict(t,schema=G.INPUT)),schema=INPUT)

def _read(p,limit):
    def no(x): raise ValueError("nonfinite JSON number "+x)
    def f(q):
        x=float(q)
        if not math.isfinite(x): no("overflow")
        return x
    with open(p,"rb") as v: s=v.read(limit+1)
    if len(s)>limit: raise ValueError("per-root SA-CASSCF static energy curvature JSON exceeds byte limit")
    return json.loads(s,object_pairs_hook=C._pairs,parse_constant=no,parse_float=f)

def _response(t,q):
    import numpy as np
    ne,n,c,k,p=C._dims(t); m=len(t["atoms"]);d=len(p)
    required={"center_xyz_bohr","center_ao_overlap","rhf_mos","seed_mos","optimized_shared_mos",
        "sa_reference","ci_rediagonalization_overlap","ci_rediagonalization_shift_hartree",
        "rotation_pairs","center_mo_hcore","center_mo_conventional_eri","nuclear_repulsion_hartree",
        "lab_origins_bohr","two_origins_position_operator_ao"}
    C._need(type(q) is dict and set(q)==required,"incomplete analytic per-root energy curvature witness")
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
    C._need(gap>=G.GAP,"two reported singlets or first excluded singlet too close for analytic per-root curvature","E_NOCONV")
    w=np.asarray(t["state_weights"])
    C._need(np.max(abs(roots[:2]-[v["energy_hartree"] for v in ref["roots"]]))<1e-9 and abs(w@roots[:2]-E)<1e-9,
            "field-free pure singlet roots do not reconstruct the actual averaged objective")
    center=lambda a:Q.T@a@Q
    y=len(roots)
    first=[tuple(R._angle_slot_sum(j,a) for a in (h,g)) for j in p]
    Hangle=np.asarray([center(mat(a)) for a in first]).reshape(d,y,y)
    g_root=np.diagonal(Hangle,axis1=-2,axis2=-1)[:,:2]
    state_L_norm=float(np.linalg.norm(g_root@w))
    C._need(state_L_norm<=5e-7,"exact CI-weighted field-free orbital derivative is not stationary","E_NOCONV")
    def ci_second(A,B,AB):
        out=np.diag(AB).copy()[:2]
        for i in range(2):
            neq=np.arange(y)!=i
            out[i]+=2*np.sum(A[neq,i]*B[neq,i]/(roots[i]-roots[neq]))
        return out
    def ci_third(A,B,D):
        out=np.diag(D).copy()[:2]
        for i in range(2):
            neq=np.arange(y)!=i
            a=A[neq,i]/(roots[i]-roots[neq])
            out[i]+=6*(B[i,neq]@a+a@A[np.ix_(neq,neq)]@a-A[i,i]*(a@a))
        return out
    K=np.zeros((d,d))
    for i,pa in enumerate(p):
        for j,pb in enumerate(p[:i+1]):
            u=tuple(.5*(R._angle_slot_sum(pa,Y)+R._angle_slot_sum(pb,X))
                    for X,Y in zip(first[i],first[j]))
            K[i,j]=K[j,i]=w@ci_second(Hangle[i],Hangle[j],center(mat(u)))
    hmin=float(np.linalg.eigvalsh(K).min()) if d else None
    C._need(not d or hmin>=C.MIN_RELAXED_ORBITAL_CURVATURE,
            "unstable analytic CI-relaxed angular Hessian: "+str(hmin),"E_NOCONV")
    Z=np.linalg.solve(K,g_root) if d else np.zeros((0,2))
    adj_res=float(np.max(abs(K@Z-g_root))) if d else 0.
    C._need(adj_res<1e-10,"root response adjoint solve failed tolerance","E_NOCONV")
    fieldsa=np.einsum("pi,oapq,qj->oaij",M,D,M,optimize=True)
    z0=np.zeros_like(g); I=np.eye(3)
    generators=np.zeros((d,n,n))
    for l,(a,b) in enumerate(p):
        generators[l,a,b]=1.;generators[l,b,a]=-1.
    rotation=lambda v:np.einsum("i,ijk->jk",v,generators)
    def fieldmat(A,v=0.): return mat((A,z0),v)
    def reconstruct(O,N):
        Fs=np.asarray([center(fieldmat(x,v)) for x,v in zip(O,N)])
        cross=np.zeros((d,3))
        for i,z in enumerate(p):
            for a in range(3):
                cross[i,a]=w@ci_second(Hangle[i],Fs[a],center(fieldmat(R._angle_slot_sum(z,O[a]))))
        U=-np.linalg.solve(K,cross) if d else np.zeros((0,3))
        residual=float(np.max(abs(K@U+cross))) if d else 0.
        C._need(residual<1e-10,"first shared orbital response solve failed tolerance","E_NOCONV")
        X=[rotation(a) for a in U.T]
        first_by_direction=[]
        for l,(Y,f,nu) in enumerate(zip(X,O,N)):
            H1=tuple(R._dense_slot_sum(Y,a) for a in (h,g))
            first_by_direction.append(center(mat(H1)+fieldmat(f,nu)))
        root_partial_alpha=np.zeros((2,3,3))
        root_tangent_alpha=np.zeros((2,3,3))
        for a,Ya in enumerate(X):
            for b,Yb in enumerate(X[:a+1]):
                def mm(P):
                    return .5*(R._dense_slot_sum(Ya,R._dense_slot_sum(Yb,P))+
                               R._dense_slot_sum(Yb,R._dense_slot_sum(Ya,P)))
                uf=fieldmat(R._dense_slot_sum(Ya,O[b])+R._dense_slot_sum(Yb,O[a]))
                lab=center(mat((mm(h),mm(g)))+uf)
                root_tangent_alpha[:,a,b]=root_tangent_alpha[:,b,a]=-ci_second(first_by_direction[a],first_by_direction[b],lab)
                root_partial_alpha[:,a,b]=root_partial_alpha[:,b,a]=-ci_second(Fs[a],Fs[b],np.zeros_like(H))
        def cubic(v,f):
            X0=rotation(v)
            o=np.einsum("i,ijk->jk",f,O); nu=float(f@N)
            H1=tuple(R._dense_slot_sum(X0,a) for a in (h,g))
            H2=tuple(R._dense_slot_sum(X0,a) for a in H1)
            H3=tuple(R._dense_slot_sum(X0,a) for a in H2)
            c1=R._dense_slot_sum(X0,o)
            c2=R._dense_slot_sum(X0,c1)
            H_1=center(mat(H1)+fieldmat(o,nu))
            H_2=center(mat(H2)+2*fieldmat(c1))
            H_3=center(mat(H3)+3*fieldmat(c2))
            return float(w@ci_third(H_1,H_2,H_3))
        dirs=list(I)+[I[a]+I[b] for a,b in ((0,1),(0,2),(1,2))]
        V=np.zeros((2,3,3))
        for i in range(2):
            if not d:
                continue
            ai=Z[:,i]; base=cubic(ai,np.zeros(3))
            c=[]
            for f in dirs:
                s=U@f
                c.append((cubic(ai+s,f)+cubic(ai-s,-f)-2*base)/6.)
            V[i]=np.diag(c[:3])
            for j,(a,b) in enumerate(((0,1),(0,2),(1,2))):
                V[i,a,b]=V[i,b,a]=.5*(c[j+3]-c[a]-c[b])
        root=root_tangent_alpha+V
        win=np.einsum("i,iab->ab",w,root)
        condition=np.einsum("i,iab->ab",w,root_partial_alpha)-cross.T@U
        cancellation=float(np.max(abs(np.einsum("i,iab->ab",w,V))))
        agree=float(np.max(abs(win-condition)))
        # Test positivity only for the stationary weighted tensor.
        C._need(cancellation<5e-6 and agree<5e-6 and np.linalg.eigvalsh((win+win.T)*.5)[0]>-2e-7,
                "weighted stationary curvature identity or weighted sign check failed","E_NOCONV")
        bare=-np.asarray([np.diag(x)[:2] for x in Fs]).T
        whole=-np.asarray([np.diag(x)[:2] for x in first_by_direction]).T
        return root,root_tangent_alpha,root_partial_alpha,V,bare,whole,win,condition,cancellation,agree,residual
    ans=reconstruct(fieldsa[0],nuc_field[0]); translated=reconstruct(fieldsa[1],nuc_field[1])
    auge=max(float(np.max(abs(ans[i]-translated[i]))) for i in (0,3,4,5,6))
    C._need(auge<1e-8,"neutral molecular origin shift changed the individual static energy curvature","E_NOCONV")
    root_tensor,Gt,G0,V,mu0,mu,Amean,Alin,cancel,agree,res=ans
    return dict(per_root_static_energy_curvature_alpha_au=root_tensor.tolist(),
        per_root_tangent_only_alpha_au=Gt.tolist(),per_root_fixed_orbitals_ci_alpha_au=G0.tolist(),
        per_root_second_shared_orbital_response_alpha_au=V.tolist(),
        per_root_ordinary_electric_dipole_au=mu0.tolist(),per_root_energy_branch_moment_au=mu.tolist(),
        weighted_check_alpha_au=Amean.tolist(),stationary_weighted_schur_check_alpha_au=Alin.tolist(),
        weighted_curvature_correction_residual_au=cancel,weighted_response_identity_residual_au=agree,
        first_shared_orbital_response_residual=res,root_adjoint_linear_equation_residual=adj_res,
        finite_center_weighted_orbital_stationarity_norm=state_L_norm,
        minimum_common_orbital_curvature_hartree_per_rad2=hmin,minimum_root_gap_hartree=gap,
        maximum_origin_check_discrepancy_au=auge,active_overlap_min=ac,inactive_overlap_min=ic,
        root_polarizability_eigenvalues_au=np.linalg.eigvalsh(root_tensor).tolist(),
        root_energies_hartree=roots[:2].tolist(),fixed_weights=w.tolist(),three_cartesian_axes=["x","y","z"],
        field_coupling="length_gauge_electron_plus_F_dot_r_nucleus_minus_F_dot_ZR",
        convention="negative_root_energy_hessian_on_fixed_weight_shared_orbital_stationary_branch",
        not_ordinary_root_dipole_derivative=True,includes_second_shared_orbital_response_via_adjoint=True,
        finite_angles_and_field_production_evaluations=0,clamped_nuclei=True,static_zero_frequency=True,
        separately_state_optimized_orbitals=False,root_tensor_PSD_assumed=False,dynamic_response=False)

def verify(t,b):
    C._need(type(b) is dict and set(b)=={"ok","schema","request","request_sha256","pyscf_version","native","summary"}
            and b["ok"] is True and b["schema"]==RESULT and b["request"]==t and b["request_sha256"]==C._digest(t)
            and b["pyscf_version"]==C.PYSCF_VERSION,
            "per-root static energy curvature receipt not bound to the exact fixed-weight request and backend")
    C._need(C._equivalent(_response(t,b["native"]),b["summary"]),
            "analytic per-root energy curvature summary conflicts with the raw response and gauge witness")
    return b

def _compute(t):
    import numpy as np
    import pyscf
    from pyscf import gto
    C._need(pyscf.__version__==C.PYSCF_VERSION,"per-root static energy curvature requires PySCF "+C.PYSCF_VERSION,"E_ENGINE_MISSING")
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
            "per-root SA-CASSCF static energy curvature is available on Linux/Windows CPU with a 1–240 second timeout","E_USAGE")
    try: t=normalize(_read(task,C.MAX_BYTES) if isinstance(task,(str,os.PathLike)) else task)
    except Error: raise
    except (TypeError,ValueError,OSError,RecursionError) as e: raise Error("E_INPUT",str(e)) from e
    py=os.path.abspath(os.path.expanduser(os.fspath(pyscf_python or os.environ.get("MOLVIZ_PYSCF_PYTHON") or sys.executable)))
    with tempfile.TemporaryDirectory(prefix="molviz-sa-casscf-rootwise-energy-alpha-") as here:
        i,o,cfg=(Path(here)/x for x in ("task.json","result.json","pyscf_config.py"))
        i.write_bytes(C._canonical(t))
        cfg.write_text("# pinned worker settings\n",encoding="utf-8")
        env=dict(os.environ,OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",
                 PYSCF_CONFIG_FILE=str(cfg),PYSCF_TMPDIR=here,TMPDIR=here)
        try:
            p=subprocess.run([py,"-I","-B",str(Path(__file__).absolute()),"--worker",str(i),str(o)],
                             cwd=here,capture_output=True,env=env,timeout=timeout,check=False)
        except subprocess.TimeoutExpired as e:
            raise Error("E_TIMEOUT","per-root static energy curvature worker timed out without a complete receipt") from e
        except OSError as e:
            raise Error("E_ENGINE_MISSING","could not execute the pinned worker") from e
        try:
            b=_read(o,MAX_REPORT)
            C._need(type(b) is dict and type(b.get("ok")) is bool and b["ok"] is (p.returncode==0),
                    "invalid per-root static energy curvature backend receipt status")
            if b["ok"]: return verify(t,b)
            x=b["error"]
            C._need(set(b)=={"ok","error"} and type(x) is dict and set(x)=={"code","message"}
                    and x["code"] in {"E_USAGE","E_NOCONV","E_ENGINE_MISSING","E_COMPUTE"} and type(x["message"]) is str,
                    "invalid rootwise energy-curvature backend error")
            raise Error(x["code"],x["message"])
        except Error: raise
        except (OSError,TypeError,ValueError,KeyError,RecursionError) as e:
            raise Error("E_COMPUTE","invalid analytic per-root curvature receipt: "+str(e)) from e

if __name__=="__main__":
    if len(sys.argv)!=4 or sys.argv[1]!="--worker":
        raise SystemExit("internal static rootwise energy-curvature worker request required")
    raise SystemExit(_worker(sys.argv[2],sys.argv[3]))
