"""Below-pole TDHF nondegenerate sum/difference-frequency first beta."""
from __future__ import annotations
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

TASK="molviz.rhf-tdhf-nondegenerate-frequency-mixing-beta-task/1"
RESULT="molviz.rhf-tdhf-nondegenerate-frequency-mixing-beta-result/1"
CONVENTION="exp(-i w t); mu[Omega]=beta(-Omega;w1,w2)[E1[w1],E2[w2]] for distinct labelled inputs, Omega=w1+w2"
AXES=["output_dipole_omega1_plus_omega2","input_electric_field_omega1","input_electric_field_omega2"]
GAP=1.e-4
PHYSICAL_LIMIT=.8
s=importlib.util.spec_from_file_location("_exact_rhf_shg_base",Path(__file__).with_name("rhf_shg.py"))
_BASE=importlib.util.module_from_spec(s);s.loader.exec_module(_BASE)
MixBetaError=_BASE.SHGError
fail=_BASE.fail
sha=_BASE.sha

def normalize(t):
    if isinstance(t,(str,Path)):
        try:
            with Path(t).open("rb") as f:b=f.read(32769)
            if len(b)>32768:fail("mixed-frequency task exceeds 32 KiB","E_INPUT")
            t=json.loads(b)
        except (ValueError,OSError,RecursionError) as e:
            raise MixBetaError("E_INPUT",f"invalid mixed-frequency JSON: {e}") from None
    if not isinstance(t,dict) or t.get("schema")!=TASK or set(t)-{
        "schema","method","charge","multiplicity","units","basis","atoms","frequency_pairs_hartree","gauge"}:
        fail("incorrect nondegenerate TDHF beta schema or unsupported task field","E_INPUT")
    p=t.get("frequency_pairs_hartree")
    if type(p) is not list or not 1<=len(p)<=8 or any(type(x) is not list or len(x)!=2 for x in p):
        fail("supply 1–8 ordered pairs of two signed photon energies","E_INPUT")
    if any(type(w) not in (float,int) or abs(w)>2. or not math.isfinite(w) for x in p for w in x):
        fail("signed photon energies must be finite and have magnitude at most 2 Hartree","E_INPUT")
    p=[list(map(float,x)) for x in p]
    if len(set(map(tuple,p)))!=len(p):fail("duplicate ordered frequency pair","E_USAGE")
    for x,y in p:
        if min(abs(x),abs(y),abs(x+y),abs(abs(x)-abs(y)))<GAP:
            fail("static, optical rectification, and equal/near-equal |frequency| are excluded; minimum separation 0.0001 Ha","E_USAGE")
    v=_BASE.normalize(dict({a:b for a,b in t.items() if a not in ("schema","frequency_pairs_hartree")},
                           schema=_BASE.TASK,photon_energies_hartree=[.1]))
    v.pop("photon_energies_hartree");v.update(schema=TASK,frequency_pairs_hartree=p)
    return v

def _context(np,P0,F0,A,B,G,R,pole):
    from scipy.linalg import cho_factor,cho_solve
    n=P0.shape[0];o=int(np.trace(P0));d=o*(n-o)
    I=np.eye(d);L={};one={}
    m=lambda x:float(np.max(np.abs(x)))
    def com(a,b):return a@b-b@a
    def ld(w):
        if w not in L:
            a=np.block([[A-w*I,B],[B,A+w*I]])
            e=np.linalg.eigvalsh(a)
            if not np.isfinite(e).all() or e[0]<1.e-4 or e[-1]/e[0]>1.e7:
                fail("one of the three signed full coupled solves is ill-conditioned")
            L[w]=(cho_factor(a,lower=True),float(e[0]),float(e[-1]/e[0]))
        return L[w]
    def sol(w,Z):
        v=np.concatenate((-Z[o:,:o].ravel(),Z[:o,o:].T.ravel()))
        k=cho_solve(ld(w)[0],v);Q=np.zeros((n,n))
        Q[o:,:o]=k[:d].reshape(n-o,o);Q[:o,o:]=k[d:].reshape(n-o,o).T
        return Q
    def first(w):
        if w not in one:
            X=[sol(w,com(k,P0)) for k in R]
            H=[G(x)+r for x,r in zip(X,R)]
            err=max(m(com(F0,x)+com(h,P0)-w*x) for x,h in zip(X,H))
            one[w]=(X,H,err)
        return one[w]
    def quadratic(out,U,V,A0,B0):
        w=U@V+V@U
        D=np.zeros((n,n));D[:o,:o]=-w[:o,:o];D[o:,o:]=w[o:,o:]
        Z=com(A0,V)+com(B0,U)
        Y=D+sol(out,Z+com(G(D),P0))
        dyn=m(com(F0,Y)+com(G(Y),P0)+Z-out*Y)
        idem=m(P0@Y+Y@P0+w-Y);tr=abs(float(np.trace(Y)))
        return Y,dyn,idem,tr
    def run(w1,w2):
        out=w1+w2
        X,A0,e1=first(w1);Y,B0,e2=first(w2)
        rX,rA,re1=first(-w1);rY,rB,re2=first(-w2)
        b=np.zeros((3,3,3))
        c=dict(first_order_commutator_max=max(e1,e2,re1,re2),output_commutator_max=0.,
            mixed_idempotency_max=0.,mixed_trace_max=0.,signed_response_transpose_max=0.,swapped_inputs_frequency_identity_max=0.,
            arbitrary_length_origin_difference_max=0.)
        c["signed_response_transpose_max"]=max(m(U.T-V) for U,V in zip(X+Y,rX+rY))
        for k in range(3):
            for l in range(3):
                U,dy,i0,tt=quadratic(out,X[k],Y[l],A0[k],B0[l])
                Ur,dr,ir,tr=quadratic(-out,rX[k],rY[l],rA[k],rB[l])
                Us,_,_,_=quadratic(out,Y[l],X[k],B0[l],A0[k])
                c["output_commutator_max"]=max(c["output_commutator_max"],dy,dr)
                c["mixed_idempotency_max"]=max(c["mixed_idempotency_max"],i0,ir)
                c["mixed_trace_max"]=max(c["mixed_trace_max"],tt,tr)
                c["signed_response_transpose_max"]=max(c["signed_response_transpose_max"],m(U.T-Ur))
                c["swapped_inputs_frequency_identity_max"]=max(c["swapped_inputs_frequency_identity_max"],m(U-Us))
                b[:,k,l]=-2.*np.einsum("aij,ji->a",R,U,optimize=True)
                # Shifting inputs by constants commutes with projector
                # and changes nothing; test actual output-origin trace.
                b2=-2.*np.einsum("aij,ji->a",R+np.asarray([2.1,-1.7,.8])[:,None,None]*np.eye(n),U,optimize=True)
                c["arbitrary_length_origin_difference_max"]=max(c["arbitrary_length_origin_difference_max"],m(b[:,k,l]-b2))
        if not np.isfinite(b).all() or any(not math.isfinite(x) or x>1.5e-7 for x in c.values()):
            fail("signed mixing dynamics, projector, charge, input exchange or length-gauge certificate failed")
        cert=[dict(signed_frequency_Ha=w,absolute_pole_margin_Ha=pole-abs(w),min_coupled_hessian_Ha=ld(w)[1],
                   coupled_condition=ld(w)[2]) for w in (w1,w2,out)]
        return dict(signed_input_frequencies_Ha=[w1,w2],signed_output_frequency_Ha=out,
             process="sum_frequency" if w1*w2>0. else "difference_frequency",
             beta_au=b.tolist(),signed_convention=CONVENTION,three_frequency_solves=cert,response_checks=c)
    return run

def solve(task):
    t=normalize(task)
    np,gto,scf,_,_=_BASE._SHARED._backend()
    M,k,E,r,S=_BASE._ground(t,np,gto,scf)
    *x,c=_BASE._linear_context(np,M,k)
    p=c["first_positive_pole_hartree"]
    for i,j in t["frequency_pairs_hartree"]:
        for w,n in ((i,"first input"),(j,"second input"),(i+j,"output")):
            if abs(w)>PHYSICAL_LIMIT*p:
                fail(f"{n} rejected: |frequency| must be at most 80% of the first full TDHF pole","E_USAGE")
    run=_context(np,*x,p)
    return dict(ok=True,schema=RESULT,physics=_BASE.PHYSICS,tensor_axes=AXES,atomic_units="e^3 a0^3 / Eh^2",basis=t["basis"],
       source_task_sha256=sha(t),guard_min_frequency_and_separation_Ha=GAP,guard_max_pole_fraction=PHYSICAL_LIMIT,
       reference=dict(engine="PySCF 2.15.1 CPU",nao=M.nao_nr(),nocc=M.nelectron//2,ground_E_Ha=E,
                     ground_gradient_L2=r,ground_overlap_min=S,restricted_internal_and_external_stable=True,**c),
       tensors=[run(i,j) for i,j in t["frequency_pairs_hartree"]])

def verify(t,r):
    def ck(q,m):
        if not q:fail(m,"E_COMPUTE")
    def f(x):return type(x) in (float,int) and math.isfinite(x)
    try:
        ck(type(r) is dict and r["ok"] is True and r["schema"]==RESULT and r["physics"]==_BASE.PHYSICS and r["basis"]==t["basis"]
           and r["tensor_axes"]==AXES and r["atomic_units"]=="e^3 a0^3 / Eh^2" and r["source_task_sha256"]==sha(t)
           and r["guard_min_frequency_and_separation_Ha"]==GAP and r["guard_max_pole_fraction"]==PHYSICAL_LIMIT,"wrong three-frequency scope, axes or model fingerprint")
        b=r["reference"];o=sum(_BASE._SHARED.ELEMENTS[a[0]] for a in t["atoms"])//2
        ck(b["engine"]=="PySCF 2.15.1 CPU" and b["restricted_internal_and_external_stable"] is True
           and b["nocc"]==o and type(b["nao"]) is int and o<b["nao"]<=34 and f(b["ground_E_Ha"]) and b["ground_E_Ha"]<0.,"unqualified stable RHF state")
        for n,lo,hi in (("ground_gradient_L2",0.,7.e-8),("ground_overlap_min",1.e-7,1.e3),("first_positive_pole_hartree",1.e-4,1.e3),
            ("stable_A_minus_B_Ha",1.e-4,1.e3),("stable_A_plus_B_Ha",1.e-4,1.e3),("minimum_mo_gap_Ha",1.e-4,1.e3),
            ("MO_reference_recontracted_max",0.,8.e-8),("origin_overlap_operator_max",0.,1.e-9)):
            ck(f(b[n]) and lo<=b[n]<=hi,"missing ground statics/full TDHF stability or gauge evidence")
        p=b["first_positive_pole_hartree"]
        T=r["tensors"];W=t["frequency_pairs_hartree"]
        ck(type(T) is list and len(T)==len(W),"missing signed frequency pair")
        for x,(w1,w2) in zip(T,W):
            w=w1+w2
            ck(x["signed_input_frequencies_Ha"]==[w1,w2] and x["signed_output_frequency_Ha"]==w and x["signed_convention"]==CONVENTION
               and x["process"]==("sum_frequency" if w1*w2>0. else "difference_frequency"),"wrong signed input/output matching or Fourier factors")
            ck(min(abs(w1),abs(w2),abs(w),abs(abs(w1)-abs(w2)))>=GAP and max(abs(w1),abs(w2),abs(w))<=PHYSICAL_LIMIT*p,
               "unsafe signed resonance or excluded frequency relation")
            a=x["beta_au"]
            ck(type(a) is list and len(a)==3 and all(type(z) is list and len(z)==3 and all(
               type(s) is list and len(s)==3 and all(f(q) and abs(q)<1.e7 for q in s) for s in z) for z in a),"invalid complete nondegenerate tensor")
            J=x["three_frequency_solves"]
            ck(type(J) is list and len(J)==3,"all three coupled solves require receipts")
            for j,k in zip(J,(w1,w2,w)):
                ck(j["signed_frequency_Ha"]==k and f(j["min_coupled_hessian_Ha"]) and j["min_coupled_hessian_Ha"]>=1.e-4
                   and f(j["coupled_condition"]) and 1.<=j["coupled_condition"]<=1.e7 and f(j["absolute_pole_margin_Ha"])
                   and 0.<j["absolute_pole_margin_Ha"] and abs(j["absolute_pole_margin_Ha"]-p+abs(k))<2.e-12,
                   "inconsistent per-frequency coupled Hessian or absolute detuning")
            c=x["response_checks"]
            for k in ("first_order_commutator_max","output_commutator_max","mixed_idempotency_max","mixed_trace_max",
                        "signed_response_transpose_max","swapped_inputs_frequency_identity_max","arbitrary_length_origin_difference_max"):
                ck(f(c[k]) and 0.<=c[k]<=1.5e-7,"quadratic projector, sign, trace or input exchange not verified")
    except (TypeError,ValueError,ArithmeticError,IndexError,KeyError):
        raise MixBetaError("E_COMPUTE","malformed nondegenerate TDHF beta receipt") from None
    return r

def _worker(inp,out):
    try:r=dict(ok=True,data=solve(inp))
    except MixBetaError as e:r=dict(ok=False,error=dict(code=e.code,message=str(e)[:450]))
    except (ValueError,RuntimeError,OSError,ArithmeticError,TypeError,IndexError,MemoryError):
        r=dict(ok=False,error=dict(code="E_COMPUTE",message="nondegenerate TDHF beta exception"))
    with Path(out).open("xb") as f:f.write(_BASE._SHARED._encode(r))
    return 0 if r["ok"] else 1

def run(task,*,pyscf_python=None,timeout=120):
    from .standalone_backend import pyscf_executable
    if not sys.platform.startswith("linux") or type(timeout) not in (int,float) or not 1<=timeout<=300:
        fail("nondegenerate RHF beta is Linux CPU and a 1–300 second timeout","E_USAGE")
    t=normalize(task)
    try:py=pyscf_executable(pyscf_python)
    except (ValueError,OSError,TypeError):raise MixBetaError("E_ENGINE_MISSING","cannot use selected pinned CPU backend") from None
    with tempfile.TemporaryDirectory(prefix="molviz-rhf-mixed-beta-") as d:
        P=Path(d);a=P/"input.json";b=P/"output.json";c=P/"pyscf_config.py"
        a.write_bytes(_BASE._SHARED._encode(t));c.write_text("# pinned PySCF\n",encoding="ascii")
        ev=dict(PATH=os.environ.get("PATH",os.defpath),HOME=d,TMPDIR=d,PYSCF_TMPDIR=d,PYSCF_CONFIG_FILE=str(c),
                OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",NUMEXPR_NUM_THREADS="1")
        try:z=subprocess.run([py,"-IB",str(Path(__file__).resolve()),"_worker",str(a),str(b)],cwd=d,env=ev,capture_output=True,timeout=timeout)
        except (ValueError,OSError):raise MixBetaError("E_ENGINE_MISSING","cannot start selected CPU backend") from None
        except subprocess.TimeoutExpired:raise MixBetaError("E_TIMEOUT","nondegenerate TDHF beta timed out") from None
        if not b.exists() or b.stat().st_size>500000:fail("no bounded nondegenerate beta result","E_COMPUTE")
        try:r=json.loads(b.read_bytes())
        except (OSError,ValueError):raise MixBetaError("E_COMPUTE","invalid mixed-beta backend result") from None
        if type(r) is not dict:fail("bad nondegenerate beta envelope","E_COMPUTE")
        if r.get("ok") is True and z.returncode==0:return verify(t,r.get("data"))
        e=r.get("error")
        if (r.get("ok") is not False or z.returncode==0 or not isinstance(e,dict) or e.get("code") not in
            ("E_INPUT","E_USAGE","E_NOCONV","E_COMPUTE","E_ENGINE_MISSING") or not isinstance(e.get("message"),str)):
            fail("invalid nondegenerate beta error envelope","E_COMPUTE")
        fail(e["message"],e["code"])

if __name__=="__main__":
    if len(sys.argv)!=4 or sys.argv[1]!="_worker":sys.exit(2)
    sys.exit(_worker(sys.argv[2],sys.argv[3]))
