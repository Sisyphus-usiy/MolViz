"""Isolated analytic Cartesian root gradients on one fixed-weight SA-CASSCF branch."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

if __package__:
    from . import casscf_gradient as C, sa_casscf as S, sa_casscf_gradient as G
else:
    sys.path.insert(0,str(Path(__file__).resolve().parent))
    import casscf_gradient as C, sa_casscf as S, sa_casscf_gradient as G

INPUT="molviz.sa-casscf-rootwise-analytic-gradient/1"
RESULT="molviz.sa-casscf-rootwise-analytic-gradient-result/1"
Error=C.Error
MAX_REPORT=8*1024*1024

def normalize(t):
    C._need(type(t) is dict and t.get("schema")==INPUT,
            "requires the explicit analytic rootwise SA-CASSCF gradient schema","E_USAGE")
    return dict(G.normalize(dict(t,schema=G.INPUT)),schema=INPUT)

def _read(p,limit):
    def bad(q): raise ValueError("nonfinite JSON number "+q)
    def read_float(q):
        u=float(q)
        if not math.isfinite(u): bad("overflow")
        return u
    with open(p,"rb") as f: raw=f.read(limit+1)
    if len(raw)>limit: raise ValueError("analytic rootwise SA-CASSCF JSON exceeds byte limit")
    return json.loads(raw,object_pairs_hook=C._pairs,parse_constant=bad,parse_float=read_float)

def _axis(A,T,j):
    import numpy as np
    return np.moveaxis(np.tensordot(A.T,T,axes=(1,j)),0,j)

def _in_mo(T,M):
    for j in range(T.ndim):
        T=_axis(M,T,j)
    return T

def _dense_slot_sum(A,T):
    return sum(_axis(A,T,j) for j in range(T.ndim))

def _angle_slot_sum(pair,T):
    import numpy as np
    a,b=pair
    out=np.zeros_like(T)
    # X[a,b]=+1, X[b,a]=-1. The transformed slot uses the transpose X^T.
    for j in range(T.ndim):
        v=np.moveaxis(T,j,0)
        o=np.moveaxis(out,j,0)
        o[a]-=v[b]
        o[b]+=v[a]
    return out

def _linear_singlet_operator(h,g,nuc,c,k,T):
    import numpy as np
    act=slice(c,c+k)
    x=h[act,act].copy()
    e=nuc+2*np.trace(h[:c,:c])
    for i in range(c):
        x+=2*g[act,act,i,i]-g[act,i,i,act]
        for j in range(c): e+=2*g[i,i,j,j]-g[i,j,j,i]
    I=np.eye(k)
    H=(np.einsum("pr,qs->pqrs",x,I)+np.einsum("pr,qs->pqrs",I,x)
       +g[act,act,act,act].transpose(0,2,1,3)).reshape(k*k,k*k)
    H=T.T@H@T+e*np.eye(T.shape[1])
    C._need(np.isfinite(H).all() and np.max(abs(H-H.T))<1e-9,
            "invalid symmetric center/derivative singlet operator")
    return .5*(H+H.T)

def _response(t,q):
    import numpy as np
    ne,n,c,k,p=C._dims(t)
    m=len(t["atoms"])
    y=k*(k+1)//2; d=len(p)
    fields={"geometry_bohr","sa_reference","ci_rediagonalization_overlap","ci_rediagonalization_shift_hartree",
        "center_ao_overlap","rhf_mos","seed_mos","optimized_mos","rotation_pairs",
        "center_singlet_hamiltonian","nuclear_singlet_derivatives","orbital_singlet_derivatives",
        "orbital_singlet_second_derivatives_lower_triangle","orbital_nuclear_singlet_mixed_derivatives",
        "legacy_native_weighted_gradient_hartree_per_bohr"}
    C._need(type(q) is dict and set(q)==fields,"incomplete analytic rootwise response receipt")
    w=np.asarray(t["state_weights"])
    xyz=C._array(q["geometry_bohr"],(m,3))
    O=C._array(q["center_ao_overlap"],(n,n))
    R,Y,M=(C._array(q[f],(n,n)) for f in ("rhf_mos","seed_mos","optimized_mos"))
    ids=[i-1 for i in t["active_rhf_orbitals"]]
    rest=[i for i in range(n) if i not in ids]
    C._need(np.max(abs(xyz-C._center(t)))<1e-12 and np.max(abs(O-O.T))<1e-10
            and np.linalg.eigvalsh(O)[0]>1e-8
            and all(np.max(abs(x.T@O@x-np.eye(n)))<1e-8 for x in (R,Y,M))
            and np.max(abs(Y-R[:,rest[:c]+ids+rest[c:]]))<1e-10
            and q["rotation_pairs"]==[list(u) for u in p],
            "geometry, AO metric, requested orbital partition or rotations disagree")
    a=float(C._min_overlap(Y[:,c:c+k],O,M[:,c:c+k]))
    b=float(C._min_overlap(Y[:,:c],O,M[:,:c]))
    C._need(min(a,b)>=C.MIN_OVERLAP,"optimized SA orbitals changed the declared active/core branch","E_NOCONV")
    ref=q["sa_reference"]
    E=ref["weighted_objective_hartree"]
    old=C._old_receipt(n,E,t["basis"]); old["method"]="SA-CASSCF"
    try:
        S.verify(ref,G._opts(t),old)
    except (TypeError,ValueError,KeyError) as ex:
        raise Error("E_COMPUTE","invalid state-average reference: "+str(ex)) from ex
    ov,shift=q["ci_rediagonalization_overlap"],q["ci_rediagonalization_shift_hartree"]
    C._need(ref["total_electrons"]==ne and ref["weighted_orbital_gradient_norm"]<=G.NORM
            and C._num(ov) and .9999<=ov<=1+1e-9 and C._num(shift) and 0<=shift<=1e-9,
            "orbital or CI center is not stationary and resolved","E_NOCONV")
    H=C._array(q["center_singlet_hamiltonian"],(y,y))
    N=C._array(q["nuclear_singlet_derivatives"],(3*m,y,y))
    A=C._array(q["orbital_singlet_derivatives"],(d,y,y))
    AA=C._array(q["orbital_singlet_second_derivatives_lower_triangle"],(d*(d+1)//2,y,y))
    AN=C._array(q["orbital_nuclear_singlet_mixed_derivatives"],(d,3*m,y,y))
    C._need(all(x.size==0 or np.max(abs(x-np.swapaxes(x,-1,-2)))<1e-10 for x in (H,N,A,AA,AN)),
            "non-Hermitian singlet derivative receipt")
    en,V=np.linalg.eigh(H)
    C._need(np.max(abs(en[:2]-[z["energy_hartree"] for z in ref["roots"]]))<1e-9
            and abs(w@en[:2]-E)<1e-9,"center singlet spectrum disagrees with the fixed-weight stationary objective")
    gap=float(min(np.diff(en[:3])))
    C._need(gap>=G.GAP,"two lowest singlets not isolated from each other and the first excluded singlet","E_NOCONV")
    Hx,Ha,Haa,Han=(V.T@x@V for x in (N,A,AA,AN))
    dx=np.diagonal(Hx,axis1=-2,axis2=-1)[:,:2]
    da=np.diagonal(Ha,axis1=-2,axis2=-1)[:,:2]
    stationarity=float(np.linalg.norm(da@w))
    C._need(stationarity<=5e-7,"weighted reduced-space orbital derivative is not stationary","E_NOCONV")
    K=np.zeros((d,d)); B=np.zeros((d,3*m))
    def roots_mixed(X,Y,XY):
        out=np.diagonal(XY,axis1=-2,axis2=-1)[...,:2].copy()
        for i in (0,1):
            mask=np.arange(y)!=i
            D=en[i]-en[mask]
            out[...,i]+=2.*np.sum(X[...,mask,i]*Y[...,mask,i]/D,axis=-1)
        return out
    for i in range(d):
        lo=i*(i+1)//2
        K[i,:i+1]=K[:i+1,i]=roots_mixed(Ha[i],Ha[:i+1],Haa[lo:lo+i+1])@w
        B[i]=roots_mixed(Ha[i],Hx,Han[i])@w
    if d:
        hmin=float(np.linalg.eigvalsh(K)[0])
        C._need(hmin>=C.MIN_RELAXED_ORBITAL_CURVATURE,
                "unstable or unresolved CI-relaxed reduced orbital Hessian: "+str(hmin),"E_NOCONV")
        Z=np.linalg.solve(K,da)
        residue=float(np.max(abs(K@Z-da)))
        C._need(residue<1e-10,"inaccurate rootwise SA response solve","E_NOCONV")
        correction=B.T@Z
    else:
        Z=np.zeros((0,2)); correction=np.zeros((3*m,2)); hmin=None; residue=0.
    g=(dx-correction).T.reshape(2,m,3)
    wg=(w@g.reshape(2,3*m)).reshape(m,3)
    wh=C._array(q["legacy_native_weighted_gradient_hartree_per_bohr"],(m,3))
    avg=float(np.max(abs(wg-wh)))
    rigid=np.max(abs(g.sum(axis=1)))
    torque=np.max(abs(np.cross(xyz-xyz.mean(axis=0),g).sum(axis=1)))
    C._need(avg<=2e-7 and float(rigid)<=2e-7 and float(torque)<=2e-7,
            "rootwise weighted analytic identity or rigid-motion closure failed","E_NOCONV")
    return dict(two_singlet_energies_hartree=en[:2].tolist(),state_weights=w.tolist(),
        per_root_gradients_hartree_per_bohr=g.tolist(),per_root_forces_hartree_per_bohr=(-g).tolist(),
        weighted_gradient_hartree_per_bohr=wg.tolist(),fixed_symmetric_metric_partials_hartree_per_bohr=dx.T.reshape(2,m,3).tolist(),
        shared_orbital_gradient_correction_hartree_per_bohr=(-correction).T.reshape(2,m,3).tolist(),
        independently_implemented_weighted_kernel_agreement_hartree_per_bohr=avg,
        minimum_reduced_orbital_curvature_hartree_per_rad2=hmin,weighted_stationarity_norm=stationarity,
        physical_singlet_gap_hartree=gap,root_response_equation_residual=residue,
        max_rigid_translation_gradient_hartree_per_bohr=float(rigid),max_rigid_torque_hartree=float(torque),
        optimized_active_overlap_min=a,optimized_inactive_overlap_min=b,orbital_rotation_count=d,
        analytic_ao_nuclear_terms=True,analytic_orbital_and_mixed_response=True,
        convention="individual_adiabatic_energies_on_same_fixed_weight_shared_orbital_stationary_branch",
        state_specific_reoptimization=False,nuclear_displaced_evaluations=0,supports_crossings=False)

def verify(t,d):
    C._need(type(d) is dict and set(d)=={"ok","schema","request","request_sha256","pyscf_version","native","summary"}
            and d["ok"] is True and d["schema"]==RESULT and d["request"]==t and d["request_sha256"]==C._digest(t)
            and d["pyscf_version"]==C.PYSCF_VERSION,
            "rootwise gradient receipt does not bind the exact request and backend release")
    C._need(C._equivalent(_response(t,d["native"]),d["summary"]),
            "analytic rootwise response summary disagrees with raw derivative blocks")
    return d

def _compute(t):
    import numpy as np
    import pyscf
    from pyscf import gto
    from pyscf.grad import rhf,casscf
    C._need(pyscf.__version__==C.PYSCF_VERSION,"requires exact PySCF "+C.PYSCF_VERSION,"E_ENGINE_MISSING")
    pyscf.lib.num_threads(1)
    ne,n,c,k,p=C._dims(t)
    xyz=np.asarray(C._center(t)); T=C._singlet_basis(k)
    mol=gto.M(atom=[(a["symbol"],x) for a,x in zip(t["atoms"],xyz)],unit="Bohr",basis=t["basis"],
              charge=0,spin=0,cart=False,symmetry=False,verbose=0,max_memory=600,parse_arg=False)
    C._need(mol.nelectron==ne and mol.nao_nr()==n and not mol.ecp and not mol.cart,"unexpected analytic SA AO model")
    ref,_,mf,mc,Y,M,ci,d1,d2,D1,D2,ov,es=S.solve(mol,G._opts(t),gradient_state=True)
    O=np.asarray(mf.get_ovlp())
    C._need(ref["weighted_orbital_gradient_norm"]<=G.NORM and ov>=.9999 and es<=1e-9
            and min(C._min_overlap(Y[:,:c],O,M[:,:c]),
                    C._min_overlap(Y[:,c:c+k],O,M[:,c:c+k]))>=C.MIN_OVERLAP,
            "specified averaged electronic branch did not resolve","E_NOCONV")
    hAO=mol.intor_symmetric("int1e_kin")+mol.intor_symmetric("int1e_nuc")
    eriAO=mol.intor("int2e",aosym="s1")
    base=tuple(_in_mo(t0,M) for t0 in (hAO,eriAO))
    f=lambda z,v=0.:_linear_singlet_operator(*z,v,c,k,T)
    H=f(base,mol.energy_nuc())
    C._need(min(np.diff(np.linalg.eigvalsh(H)[:3]))>=G.GAP,
            "two lowest singlets not isolated from each other and the first excluded singlet","E_NOCONV")

    gr=rhf.Gradients(mf)
    s1=np.asarray(gr.get_ovlp(mol))
    h1=gr.hcore_generator(mol)
    eri_bra=-np.asarray(mol.intor("int2e_ip1",comp=3,aosym="s1"))
    nuc=np.asarray(rhf.grad_nuc(mol))
    dN=[]; HN=[]
    for atom,(_,_,p0,p1) in enumerate(mol.aoslice_by_atom()):
        hax=np.asarray(h1(atom))
        for a in range(3):
            bS=np.zeros((n,n)); bS[p0:p1]=s1[a,p0:p1]
            L=-.5*_in_mo(bS+bS.T,M)
            u=np.zeros((n,)*4); u[p0:p1]=eri_bra[a,p0:p1]
            dg=u+u.transpose(1,0,2,3)+u.transpose(2,3,0,1)+u.transpose(2,3,1,0)
            dd=tuple(_in_mo(F,M)+_dense_slot_sum(L,U) for F,U in zip((hax[a],dg),base))
            dN.append(dd); HN.append(f(dd,nuc[atom,a]))
    dp=[tuple(_angle_slot_sum(q,U) for U in base) for q in p]
    HA=[f(q) for q in dp]
    HAA=[f(tuple(.5*(_angle_slot_sum(x,Tv)+_angle_slot_sum(y,Uv)) for Uv,Tv in zip(dp[i],dp[j])))
         for i,x in enumerate(p) for j,y in enumerate(p[:i+1])]
    HAN=[[f(tuple(_angle_slot_sum(x,U) for U in q)) for q in dN] for x in p]
    wd1,wd2=mc.fcisolver.make_rdm12(ci,k,(1,1))
    C._need(np.array_equal(mc.fcisolver.weights,t["state_weights"]) and np.max(abs(wd1-D1))<=1e-10
            and np.max(abs(wd2-D2))<=1e-10,"independent weighted gradient has different native densities")
    wa=casscf.Gradients(mc).kernel(mo_coeff=M,ci=ci)
    raw=dict(geometry_bohr=xyz.tolist(),sa_reference=ref,ci_rediagonalization_overlap=ov,
        ci_rediagonalization_shift_hartree=es,center_ao_overlap=O.tolist(),rhf_mos=np.asarray(mf.mo_coeff).tolist(),
        seed_mos=np.asarray(Y).tolist(),optimized_mos=np.asarray(M).tolist(),rotation_pairs=[list(z) for z in p],
        center_singlet_hamiltonian=H.tolist(),nuclear_singlet_derivatives=np.asarray(HN).tolist(),
        orbital_singlet_derivatives=np.asarray(HA).tolist(),orbital_singlet_second_derivatives_lower_triangle=np.asarray(HAA).tolist(),
        orbital_nuclear_singlet_mixed_derivatives=np.asarray(HAN).tolist(),
        legacy_native_weighted_gradient_hartree_per_bohr=np.asarray(wa).tolist())
    return dict(ok=True,schema=RESULT,request=t,request_sha256=C._digest(t),pyscf_version=C.PYSCF_VERSION,
                native=raw,summary=_response(t,raw))

def _worker(inp,out):
    try: r=_compute(normalize(_read(inp,C.MAX_BYTES)))
    except Error as e: r=dict(ok=False,error=dict(code=e.code,message=str(e)[:750]))
    except ImportError: r=dict(ok=False,error=dict(code="E_ENGINE_MISSING",message="selected worker lacks the pinned scientific dependencies"))
    except ArithmeticError as e: r=dict(ok=False,error=dict(code="E_NOCONV",message=str(e)[:750]))
    except Exception as e: r=dict(ok=False,error=dict(code="E_COMPUTE",message=(type(e).__name__+": "+str(e))[:750]))
    Path(out).write_bytes(C._canonical(r))
    return int(not r["ok"])

def run(task,*,pyscf_python=None,timeout=180):
    C._need(sys.platform.startswith(("linux", "win")) and C._num(timeout) and 1<=timeout<=240,
            "analytic rootwise SA-CASSCF gradient requires Linux/Windows CPU and 1–240 seconds","E_USAGE")
    try:
        t=normalize(_read(task,C.MAX_BYTES) if isinstance(task,(str,os.PathLike)) else task)
    except Error: raise
    except (OSError,TypeError,ValueError,RecursionError) as e: raise Error("E_INPUT",str(e)) from e
    exe=os.path.abspath(os.path.expanduser(os.fspath(pyscf_python or os.environ.get(
        "MOLVIZ_PYSCF_PYTHON") or sys.executable)))
    with tempfile.TemporaryDirectory(prefix="molviz-sa-casscf-rootwise-grad-") as here:
        req,out,cfg=(Path(here)/p for p in ("task.json","result.json","config.py"))
        req.write_bytes(C._canonical(t))
        cfg.write_text("# pinned worker settings\n",encoding="utf-8")
        env=dict(os.environ,OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",
                 PYSCF_CONFIG_FILE=str(cfg),PYSCF_TMPDIR=here,TMPDIR=here)
        try:
            p=subprocess.run([exe,"-I","-B",str(Path(__file__).absolute()),"--worker",str(req),str(out)],
                             cwd=here,env=env,capture_output=True,timeout=timeout,check=False)
        except subprocess.TimeoutExpired as e:
            raise Error("E_TIMEOUT","analytic rootwise SA gradient timed out without a complete receipt") from e
        except OSError as e:
            raise Error("E_ENGINE_MISSING","could not execute the pinned scientific worker") from e
        try:
            r=_read(out,MAX_REPORT)
            C._need(type(r) is dict and type(r.get("ok")) is bool and r["ok"] is (p.returncode==0),
                    "rootwise gradient backend receipt status is invalid")
            if r["ok"]: return verify(t,r)
            x=r["error"]
            C._need(set(r)=={"ok","error"} and type(x) is dict and set(x)=={"code","message"}
                    and x["code"] in {"E_USAGE","E_NOCONV","E_ENGINE_MISSING","E_COMPUTE"} and type(x["message"]) is str,
                    "invalid rootwise SA worker error receipt")
            raise Error(x["code"],x["message"])
        except Error: raise
        except (TypeError,KeyError,ValueError,OSError,RecursionError) as e:
            raise Error("E_COMPUTE","invalid analytic rootwise gradient receipt: "+str(e)) from e

if __name__=="__main__":
    if len(sys.argv)!=4 or sys.argv[1]!="--worker":
        raise SystemExit("internal analytic rootwise gradient worker request required")
    raise SystemExit(_worker(sys.argv[2],sys.argv[3]))
