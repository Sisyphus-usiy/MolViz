"""Below-first-pole RHF/TDHF electric-dipole second-harmonic beta."""
from __future__ import annotations

import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

TASK="molviz.rhf-tdhf-second-harmonic-beta-task/1"
RESULT="molviz.rhf-tdhf-second-harmonic-beta-result/1"
CONVENTION="β(-2ω;ω,ω) conjugate Fourier pair, μ_i[2ω,+] = Σ_jk β_ijk E_j[ω,+] E_k[ω,+]/2"
PHYSICS="all-electron neutral real closed-shell RHF/TDHF molecular electric-dipole length gauge"
AXES=["output_dipole_2omega","input_electric_field_omega","input_electric_field_omega"]
_SPEC=importlib.util.spec_from_file_location("_shg_shared",Path(__file__).with_name("rhf_giao_shielding.py"))
_SHARED=importlib.util.module_from_spec(_SPEC);_SPEC.loader.exec_module(_SHARED)
SHGError=_SHARED.ShieldingError
fail=_SHARED.fail
sha=_SHARED._fingerprint

def normalize(t):
    if isinstance(t,(str,Path)):
        try:
            with Path(t).open("rb") as f:s=f.read(32769)
            if len(s)>32768:fail("second-harmonic task exceeds 32 KiB","E_INPUT")
            t=json.loads(s)
        except (ValueError,OSError,RecursionError) as e:raise SHGError("E_INPUT",f"invalid second-harmonic task: {e}") from None
    if not isinstance(t,dict) or t.get("schema")!=TASK or set(t)-{
        "schema","method","charge","multiplicity","units","basis","atoms","photon_energies_hartree","gauge"}:
        fail("invalid second-harmonic task fields/schema","E_INPUT")
    if t.get("method","RHF")!="RHF" or t.get("gauge","length_electric_dipole")!="length_electric_dipole":
        fail("only RHF/TDHF in electric-dipole length gauge is supported","E_USAGE")
    w=t.get("photon_energies_hartree")
    if type(w) is not list or not 1<=len(w)<=8 or any(type(x) not in (float,int) or not math.isfinite(x) for x in w):
        fail("give 1–8 finite positive fundamental photon energies in Hartree","E_INPUT")
    w=[float(x) for x in w]
    if len(set(w))!=len(w) or min(w)<=0. or max(w)>2.:
        fail("only distinct positive photon energies in (0,2] Hartree; not a static, resonant or damping request","E_USAGE")
    try:
        q=_SHARED._task(dict({a:b for a,b in t.items() if a not in ("photon_energies_hartree","gauge","schema")},schema=_SHARED.TASK))
    except SHGError as e:
        raise SHGError(e.code,str(e).replace("RHF shielding","RHF/TDHF harmonic response")) from None
    q.pop("nuclei");q.update(schema=TASK,photon_energies_hartree=w,gauge="length_electric_dipole")
    return q

def _m(np,x):return float(np.max(np.abs(x)))

def _ground(t,np,gto,scf):
    z=[a[0] for a in t["atoms"]];r=np.asarray([a[1:] for a in t["atoms"]])
    if t["units"]=="angstrom":r=r/_SHARED.BOHR_TO_ANG
    d=np.linalg.norm(r[:,None,:]-r[None,:,:],axis=2)
    if len(r)>1 and (d[np.triu_indices(len(r),1)].min()<.65 or d.max()>45.):
        fail("coincident centers or ultra-wide cluster outside stable molecular domain","E_INPUT")
    try:
        m=gto.M(atom=list(zip(z,r)),unit="bohr",basis=t["basis"],charge=0,spin=0,cart=False,symmetry=False,
                verbose=0,max_memory=240)
    except (TypeError,ValueError,RuntimeError) as e:raise SHGError("E_INPUT",f"invalid all-electron basis: {e}") from None
    na=m.nao_nr();no=m.nelectron//2
    if m.has_ecp() or m.cart or na>34 or no>=na or no*(na-no)>260:
        fail("response bound 34 spherical AOs/260 occupied-virtual variables and nonempty virtual space","E_USAGE")
    ev=np.linalg.eigvalsh(m.intor("int1e_ovlp"))
    if not np.isfinite(ev).all() or ev[0]<1.e-7 or ev[-1]/ev[0]>1.e7:fail("orbital overlap not reliably conditioned")
    q=scf.RHF(m);q.chkfile=None;q.max_cycle=100;q.conv_tol=4.e-14;q.conv_tol_grad=1.e-9
    e=float(q.kernel())
    if not q.converged or not math.isfinite(e) or np.iscomplexobj(q.mo_coeff) or not np.isfinite(q.mo_coeff).all():
        fail("real neutral RHF reference did not converge")
    if not (np.all(q.mo_occ[:no]==2) and np.all(q.mo_occ[no:]==0)):fail("not a closed-shell occupied projector")
    rr=float(np.linalg.norm(q.get_grad(q.mo_coeff,q.mo_occ)))
    if not math.isfinite(rr) or rr>7.e-8:fail("RHF stationary orbital gradient did not close")
    _,_,i,j=q.stability(internal=True,external=True,tol=1.e-8,return_status=True)
    if not i or not j:fail("actual RHF internal or external (including spin) stability failed")
    return m,q,e,rr,float(ev[0])

def _linear_context(np,m,q):
    from pyscf import ao2mo
    n=m.nao_nr();o=m.nelectron//2;v=n-o;d=o*v
    C=q.mo_coeff;e=q.mo_energy
    ov0=m.intor("int1e_ovlp")
    eri=ao2mo.restore(1,ao2mo.kernel(m,C,compact=False),n)
    # Per-spin occupied projector; linear RHF potential K(P) is valid for
    # every signed, non-Hermitian Fourier coefficient, never symmetrize it.
    def G(P):
        return 2*np.einsum("pqrs,rs->pq",eri,P,optimize=True)-np.einsum("prqs,rs->pq",eri,P,optimize=True)
    f0=np.diag(e);P0=np.diag(np.r_[np.ones(o),np.zeros(v)])
    L=C.T@q.get_hcore()@C+G(P0)
    initial=_m(np,L-f0)
    if not math.isfinite(initial) or initial>8.e-8:fail("canonical MO Fock baseline mismatch")
    delta=(e[o:,None]-e[None,:o]).ravel()
    if delta.min()<1.e-4 or not np.isfinite(delta).all():fail("closed occupied/virtual gap missing")
    C0=2.*eri[o:,:o,o:,:o].reshape(d,d)
    Kp=eri[o:,o:,:o,:o].transpose(0,2,1,3).reshape(d,d)
    Km=eri[o:,:o,o:,:o].transpose(0,3,2,1).reshape(d,d)
    A=np.diag(delta)+C0-Kp;B=C0-Km
    if max(_m(np,A-A.T),_m(np,B-B.T))>3.e-9:fail("doubled TDHF blocks are not symmetric")
    A=(A+A.T)*.5;B=(B+B.T)*.5
    l,u=np.linalg.eigh(A-B);rp=np.linalg.eigvalsh(A+B)
    if min(l[0],rp[0])<1.e-4 or not all(np.isfinite(z).all() for z in (l,rp)):fail("unqualified TDHF stability Hessian")
    S=(u*np.sqrt(l))@u.T
    ev=np.linalg.eigvalsh((S@(A+B)@S+S@(A+B).T@S)*.5)
    if ev[0]<=0. or not np.isfinite(ev).all():fail("no strictly positive full (not TDA) symplectic poles")
    p=float(np.sqrt(ev[0]))
    with m.with_common_origin((0.,0.,0.)):
        r=m.intor("int1e_r",comp=3)
    with m.with_common_origin((2.19,-1.73,.84)):
        rtest=m.intor("int1e_r",comp=3)
    R=np.einsum("xpq,pi,qj->xij",r,C,C,optimize=True)
    R1=np.einsum("xpq,pi,qj->xij",rtest,C,C,optimize=True)
    origin=float(_m(np,R1-R+np.asarray([2.19,-1.73,.84])[:,None,None]*np.eye(n)))
    if origin>1.e-9 or _m(np,C.T@ov0@C-np.eye(n))>2.e-9:fail("length-gauge origin/orthonormality audit failed")
    return P0,f0,A,B,G,R,dict(first_positive_pole_hartree=p,stable_A_minus_B_Ha=float(l[0]),
              stable_A_plus_B_Ha=float(rp[0]),
              minimum_mo_gap_Ha=float(delta.min()),MO_reference_recontracted_max=initial,origin_overlap_operator_max=origin)

def _solve_w(np,P0,F0,A,B,G,R,omega,first,*,verify_origin=True):
    from scipy.linalg import cho_factor,cho_solve
    n=P0.shape[0];o=int(np.trace(P0));v=n-o;d=o*v
    comm=lambda x,y:x@y-y@x
    I=np.eye(d)
    rhs=lambda s:np.concatenate((-s[o:,:o].ravel(),s[:o,o:].T.ravel()))
    def to_mat(Y):
        x=np.zeros((n,n));x[o:,:o]=Y[:d].reshape(v,o);x[:o,o:]=Y[d:].reshape(v,o).T
        return x
    def action(f):
        L=np.block([[A-f*I,B],[B,A+f*I]])
        e=np.linalg.eigvalsh(L)
        if not np.isfinite(e).all() or e[0]<1.e-4 or e[-1]/e[0]>1.e7:
            fail("fundamental or second-harmonic TDHF solve too close to a pole or ill conditioned")
        U=cho_factor(L,lower=True)
        return lambda W:to_mat(cho_solve(U,rhs(W))),float(e[0]),float(e[-1]/e[0])
    S1,g1,c1=action(omega);S2,g2,c2=action(2*omega)
    Sm1,_,_=action(-omega);Sm2,_,_=action(-2*omega)
    cert=dict(fundamental_min_hessian_Ha=g1,harmonic_min_hessian_Ha=g2,
              fundamental_condition=c1,harmonic_condition=c2,
              fundamental_margin_Ha=first-omega,second_harmonic_margin_Ha=first-2*omega)
    def route(Q):
        p=[];h=[];prim=idem=sec=trace=par=0.
        for r in Q:
            Y=S1(comm(r,P0));rp=Sm1(comm(r,P0))
            k=r+G(Y)
            prim=max(prim,_m(np,comm(F0,Y)+comm(k,P0)-omega*Y))
            par=max(par,_m(np,Y.T-rp));p.append(Y);h.append(k)
        beta=np.zeros((3,3,3));P2={}
        for a in range(3):
            for b in range(a,3):
                w=p[a]@p[b]+p[b]@p[a]
                D=np.zeros((n,n));D[:o,:o]=-w[:o,:o];D[o:,o:]=w[o:,o:]
                Z=comm(h[a],p[b])+comm(h[b],p[a])
                T=S2(Z+comm(G(D),P0))+D
                mD=D.T
                # -ω and -2ω physically correspond to transpose for real
                # orbitals; transpose of a commutator incurs a minus sign.
                t2=Sm2(-Z.T+comm(G(mD),P0))+mD
                par=max(par,_m(np,T.T-t2))
                sec=max(sec,_m(np,comm(F0,T)+comm(G(T),P0)+Z-2*omega*T))
                idem=max(idem,_m(np,P0@T+T@P0+w-T))
                trace=max(trace,abs(float(np.trace(T))))
                val=-2*np.einsum("xij,ji->x",Q,T,optimize=True)
                beta[:,a,b]=val;beta[:,b,a]=val;P2[a,b]=T
        return beta,dict(first_order_full_commutator_max=prim,second_order_full_commutator_max=sec,
                                 second_order_idempotency_max=idem,second_order_trace_max=trace,signed_frequency_transpose_max=par)
    beta,q=route(R)
    if verify_origin:
        b2,q2=route(R+np.asarray([1.5,-2.7,.6])[:,None,None]*np.eye(n))
        q["arbitrary_length_origin_beta_difference_max"]=_m(np,beta-b2)
    else:q["arbitrary_length_origin_beta_difference_max"]=0.
    if not np.isfinite(beta).all() or any(not math.isfinite(x) or x>1.5e-7 for x in q.values()):
        fail("second-order TDHF equation, projector, sign, trace or translation residual did not close")
    return dict(signed_convention=CONVENTION,fundamental_hartree=omega,emission_hartree=2*omega,
                beta_au=beta.tolist(),response_checks=dict(**cert,**q))

def solve(t,*,private_static=False):
    q=normalize(t);np,gto,scf,_,_= _SHARED._backend()
    m,k,E,r,s=_ground(q,np,gto,scf)
    *args,cert=_linear_context(np,m,k)
    p=cert["first_positive_pole_hartree"]
    w=[0.] if private_static else q["photon_energies_hartree"]
    if max(2*x for x in w)>0.80*p:
        fail("second harmonic rejected: 2ω must be at most 80% of the first full TDHF pole","E_USAGE")
    out=[_solve_w(np,*args,x,p) for x in w]
    return dict(ok=True,schema=RESULT,physics=PHYSICS,tensor_axes=AXES,atomic_units="e^3 a0^3 / Eh^2",basis=q["basis"],
       source_task_sha256=sha(q),reference=dict(engine="PySCF 2.15.1 CPU",nao=m.nao_nr(),nocc=m.nelectron//2,
             ground_E_Ha=E,ground_gradient_L2=r,ground_overlap_min=s,restricted_internal_and_external_stable=True,**cert),
       tensors=out)

def verify(t,r):
    def chk(c,d):
        if not c:fail(d,"E_COMPUTE")
    def f(x):return type(x) in (float,int) and math.isfinite(x)
    try:
        chk(type(r) is dict and r["ok"] is True and r["schema"]==RESULT and r["physics"]==PHYSICS
            and r["tensor_axes"]==AXES and r["atomic_units"]=="e^3 a0^3 / Eh^2" and r["basis"]==t["basis"]
            and r["source_task_sha256"]==sha(t),"wrong near-static frequency, model, basis, convention or axes")
        k=r["reference"];o=sum(_SHARED.ELEMENTS[a[0]] for a in t["atoms"])//2
        chk(k["engine"]=="PySCF 2.15.1 CPU" and k["nocc"]==o and type(k["nao"]) is int and o<k["nao"]<=34
            and k["restricted_internal_and_external_stable"] is True and f(k["ground_E_Ha"]) and k["ground_E_Ha"]<0.,
            "missing stable paired RHF reference")
        for a,b,c in (("ground_gradient_L2",0.,7.e-8),("ground_overlap_min",1.e-7,1.e3),
                      ("first_positive_pole_hartree",1.e-4,1.e3),("stable_A_minus_B_Ha",1.e-4,1.e3),
                      ("stable_A_plus_B_Ha",1.e-4,1.e3),("minimum_mo_gap_Ha",1.e-4,1.e3),
                      ("MO_reference_recontracted_max",0.,8.e-8),("origin_overlap_operator_max",0.,1.e-9)):
            chk(f(k[a]) and b<=k[a]<=c,"unverified overlap, gap, full TDHF pole or origin certificate")
        p=k["first_positive_pole_hartree"]
        W=r["tensors"];w=t["photon_energies_hartree"]
        chk(type(W) is list and len(W)==len(w),"invalid frequency result cardinality")
        for x,o in zip(W,w):
            chk(x["signed_convention"]==CONVENTION and x["fundamental_hartree"]==o and x["emission_hartree"]==2*o
                 and 0.<o and 2.*o<=.80*p,"unsafe frequency or wrong signed Fourier multipliers")
            z=x["beta_au"];q=x["response_checks"]
            chk(type(z) is list and len(z)==3 and all(type(a) is list and len(a)==3 and all(
                type(b) is list and len(b)==3 and all(f(c) and abs(c)<1.e7 for c in b) for b in a) for a in z),"wrong 3×3×3 tensor")
            chk(all(abs(z[i][j][k]-z[i][k][j])<=1.e-10 for i in range(3) for j in range(3) for k in range(3)),
                "input-axis symmetry missing")
            for name in ("first_order_full_commutator_max","second_order_full_commutator_max",
                "second_order_idempotency_max","second_order_trace_max","signed_frequency_transpose_max",
                "arbitrary_length_origin_beta_difference_max"):
                chk(f(q[name]) and 0.<=q[name]<=1.5e-7,"failed first/harmonic equation, charge, origin or idempotency certificate")
            for a,b in (("fundamental",o),("second_harmonic",2*o)):
                chk(f(q[a+"_margin_Ha"]) and abs(q[a+"_margin_Ha"]-(p-b))<2.e-12 and q[a+"_margin_Ha"]>0.,"wrong branch margin")
            for a in ("fundamental","harmonic"):
                chk(f(q[a+"_min_hessian_Ha"]) and q[a+"_min_hessian_Ha"]>=1.e-4 and
                    f(q[a+"_condition"]) and 1.<=q[a+"_condition"]<=1.e7,"fundamental or second harmonic solve uncertified")
    except (TypeError,ValueError,ArithmeticError,IndexError,KeyError):
        raise SHGError("E_COMPUTE","malformed second-harmonic beta receipt") from None
    return r

def _worker(inp,out):
    try:x=solve(inp);r=dict(ok=True,data=x)
    except SHGError as e:r=dict(ok=False,error=dict(code=e.code,message=str(e)[:400]))
    except (ValueError,RuntimeError,OSError,ArithmeticError,MemoryError,TypeError,IndexError):
        r=dict(ok=False,error=dict(code="E_COMPUTE",message="closed-shell SHG worker exception"))
    with Path(out).open("xb") as f:f.write(_SHARED._encode(r))
    return 0 if r["ok"] else 1

def run(task,*,pyscf_python=None,timeout=120):
    from .standalone_backend import pyscf_executable
    if not sys.platform.startswith("linux") or type(timeout) not in (int,float) or not math.isfinite(timeout) or not 1<=timeout<=300:
        fail("RHF second-harmonic beta is bounded to Linux CPU, timeout 1–300 seconds","E_USAGE")
    t=normalize(task)
    try:py=pyscf_executable(pyscf_python)
    except (ValueError,OSError,TypeError):
        raise SHGError("E_ENGINE_MISSING","cannot use selected numerical CPU backend") from None
    with tempfile.TemporaryDirectory(prefix="molviz-rhf-shg-") as d:
        P=Path(d);f=P/"request.json";r=P/"returned.json";c=P/"pyscf_config.py"
        f.write_bytes(_SHARED._encode(t));c.write_text("# stock pinned PySCF\n",encoding="ascii")
        ev=dict(PATH=os.environ.get("PATH",os.defpath),HOME=d,TMPDIR=d,PYSCF_TMPDIR=d,PYSCF_CONFIG_FILE=str(c),
              OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",NUMEXPR_NUM_THREADS="1")
        try:z=subprocess.run([py,"-IB",str(Path(__file__).resolve()),"_worker",str(f),str(r)],cwd=d,env=ev,capture_output=True,timeout=timeout)
        except (OSError,ValueError):raise SHGError("E_ENGINE_MISSING","cannot start selected CPU backend") from None
        except subprocess.TimeoutExpired:raise SHGError("E_TIMEOUT","closed-shell second-harmonic beta calculation timed out") from None
        if not r.exists() or r.stat().st_size>500000:fail("second-harmonic backend did not return a bounded receipt","E_COMPUTE")
        try:b=json.loads(r.read_bytes())
        except (ValueError,OSError):raise SHGError("E_COMPUTE","invalid second-harmonic worker envelope") from None
        if not isinstance(b,dict):fail("invalid second-harmonic worker packet","E_COMPUTE")
        if b.get("ok") is True and z.returncode==0:return verify(t,b.get("data"))
        q=b.get("error")
        if b.get("ok") is not False or z.returncode==0 or not isinstance(q,dict) or q.get("code") not in (
            "E_ENGINE_MISSING","E_NOCONV","E_USAGE","E_INPUT","E_COMPUTE") or not isinstance(q.get("message"),str):
            fail("invalid second-harmonic failure packet","E_COMPUTE")
        fail(q["message"],q["code"])

if __name__=="__main__":
    if len(sys.argv)!=4 or sys.argv[1]!="_worker":sys.exit(2)
    sys.exit(_worker(sys.argv[2],sys.argv[3]))
