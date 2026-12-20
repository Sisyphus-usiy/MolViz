"""Opt-in length-gauge absorption in the fixed spin-free MR-CISD Ritz space."""
from itertools import combinations,product
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

if __package__:
    from . import spinfree_mrcisd as C
    from .oniom_bridge import Error,_canonical,_digest,_equal,_number,_stop_job
else:
    sys.path.insert(0,str(Path(__file__).resolve().parent))
    import spinfree_mrcisd as C
    from oniom_bridge import Error,_canonical,_digest,_equal,_number,_stop_job

INPUT="molviz.spinfree-mrcisd-absorption/1"
RESULT="molviz.spinfree-mrcisd-absorption-result/1"
MAX_RESPONSE=16*1024*1024
GAP=1e-5
BOHR_TO_ANGSTROM=.52917721092


def need(ok,msg,code="E_COMPUTE"):
    if not ok:raise Error(code,msg)


def prior(t):
    k={"atoms","basis","charge","multiplicity","active_rhf_orbitals_one_based"}
    return dict({a:t[a] for a in k},schema=C.INPUT,root_count=1)


def normalize(t):
    f={"schema","atoms","basis","charge","multiplicity","active_rhf_orbitals_one_based",
       "upper_roots_one_based","length_gauge_origin_angstrom"}
    need(type(t) is dict and set(t)==f and t["schema"]==INPUT,
         "explicit spin-free MR-CISD absorption task and length-gauge origin required","E_USAGE")
    u=t["upper_roots_one_based"];o=t["length_gauge_origin_angstrom"]
    need(type(u) is list and 1<=len(u)<=3 and all(type(x) is int and 2<=x<=4 for x in u)
         and u==sorted(set(u)),"request distinct increasing one-based upper Ritz roots from {2,3,4}","E_USAGE")
    need(type(o) is list and len(o)==3 and all(_number(x) and abs(x)<20 for x in o),
         "explicit finite length-gauge origin in Angstrom required","E_USAGE")
    C.normalize(prior(t))
    return json.loads(_canonical(t))


def determinant_order(n,occ):
    strings=[sum(1<<p for p in s) for s in combinations(range(n),occ)]
    return tuple(a|(b<<n) for a,b in product(strings,repeat=2))


def moves(ds,index,p,q):
    """Rows/columns of a†p aq in exact α-then-β bit parity."""
    rb=1<<q;pb=1<<p;rs=[];cs=[];sg=[]
    for j,d in enumerate(ds):
        if not d&rb:continue
        t=d^rb
        if t&pb:continue
        v=index.get(t|pb)
        if v is not None:
            rs.append(v);cs.append(j)
            sg.append(1-2*((int(d&(rb-1)).bit_count()+int(t&(pb-1)).bit_count())%2))
    return rs,cs,sg


def physical_operators(n,occ,U,dipoles):
    """Apply three spin-free one-body operators without n_det^2 allocation."""
    import numpy as np
    ds=determinant_order(n,occ);pos={x:k for k,x in enumerate(ds)}
    DU=np.zeros((3,len(ds),U.shape[1]))
    for p,q in product(range(n),repeat=2):
        for offset in (0,n):
            r,c,s=moves(ds,pos,p+offset,q+offset)
            DU[:,r,:]+=dipoles[:,p,q,None,None]*(np.asarray(s)[None,:,None]*U[c,:][None,:,:])
    V=np.einsum("dr,adq->arq",U,DU,optimize=True)
    a=[sum(1<<p for p in s) for s in combinations(range(n),occ+1)]
    b=[sum(1<<p for p in s) for s in combinations(range(n),occ-1)]
    plus={v|(w<<n):i for i,(v,w) in enumerate(product(a,b))}
    raising=np.zeros((len(plus),U.shape[1]))
    for p in range(n):
        r,c,s=moves(ds,plus,p,p+n)
        raising[r,:]+=np.asarray(s)[:,None]*U[c,:]
    return V,float(np.max(abs(raising),initial=0.))


def energy_binding(n,occ,U,H,h,g,roots):
    """Selected Galerkin eigenpairs tied to the same determinant embedding as D."""
    import numpy as np
    ds=determinant_order(n,occ);pos={x:k for k,x in enumerate(ds)}
    levels,Y=np.linalg.eigh((H+H.T)*.5)
    idx=[0,*[r-1 for r in roots]]
    need(max(idx)<len(levels),"missing selected same-basis Ritz vector","E_NOCONV")
    Y=Y[:,idx];X=U@Y
    first=np.zeros((n*n,len(ds),len(idx)));steps=[]
    for a,(p,q) in enumerate(product(range(n),repeat=2)):
        block=[moves(ds,pos,p+offset,q+offset) for offset in (0,n)]
        steps.append(block)
        for r,c,sign in block:first[a,r,:]+=np.asarray(sign)[:,None]*X[c,:]
    ht=h-.5*np.einsum("pqqs->ps",g)
    middle=(.5*g.reshape(n*n,n*n)@first.reshape(n*n,-1)).reshape(first.shape)
    middle+=ht.reshape(n*n,1,1)*X
    action=np.zeros_like(X)
    for a,block in enumerate(steps):
        for r,c,sign in block:action[r,:]+=np.asarray(sign)[:,None]*middle[a,c,:]
    return float(np.max(abs(U.T@action-Y*levels[idx]),initial=0.))


def transition_rows(H,D,uu,origin,ne,nuclear):
    """Pure isolated root assignment, length-gauge dyadic and projected closure."""
    import numpy as np
    s,Y=np.linalg.eigh((H+H.T)*.5)
    d=np.einsum("ri,ars,sj->aij",Y,D,Y,optimize=True)
    origin=np.asarray(origin);rows=[]
    need(max(uu)<=len(s),"missing declared variational Ritz roots","E_NOCONV")
    neighbors=np.diff(s)
    need(neighbors.size and neighbors[0]>GAP,"unresolved ground SD root","E_NOCONV")
    for root in uu:
        j=root-1
        local=float(min(neighbors[max(j-1,0):min(j+1,len(neighbors))]))
        need(local>GAP,"unresolved declared upper SD root","E_NOCONV")
        gap=float(s[j]-s[0])
        need(gap>GAP,"nonpositive or unresolved absorption gap","E_NOCONV")
        x=d[:,0,j]
        # Nuclear dipole is a multiple of identity at fixed geometry; it vanishes
        # between distinct roots. The electronic origin shift does too.
        x1=x+ne*origin*float(Y[:,0]@Y[:,j])
        T=np.outer(x,x);f=(2./3.)*gap*float(np.trace(T))
        need(np.max(abs(np.outer(x1,x1)-T))<1e-10,"origin-shift identity failed")
        rows.append(dict(upper_ritz_root_one_based=root,upper_total_Ritz_energy_hartree=float(s[j]+nuclear),
            absorption_gap_hartree=gap,minimum_neighboring_Ritz_gap_hartree=local,
            phase_invariant_dipole_dyadic_length_au2=T.tolist(),oscillator_strength=f,
            strength_status=("below_numerical_reporting_floor" if f<1e-12 else "resolved_at_numerical_floor")))
    closure=[];y=Y[:,0]
    for a,X in enumerate(D):
        left=float(np.sum((s-s[0])*d[a,0,:]**2))
        HX=H@X-X@H
        right=float(.5*y@(X@HX-HX@X)@y)
        need(left>=-1e-10 and abs(left-right)<3e-9,"projected double-commutator closure failed")
        closure.append(dict(axis="xyz"[a],projected_energy_weighted_sum=left,projected_double_commutator_half=right))
    return rows,closure


def summary(t,b):
    import numpy as np
    fields={"qualified_legacy_native","projected_spinzero_sd_basis","AO_position_origin_zero_bohr",
            "projected_dipole_origin_zero_au","exact_spin_raising_max_abs","h_mo","eri_mo"}
    need(type(b) is dict and set(b)==fields,"incomplete MR-CISD optical witness")
    old=b["qualified_legacy_native"];r=old["analysis"]["reference"]
    p=C._summary(prior(t),old)
    n,ne,core,occ=C._dims(t);dim=p["dimensions"]["singlet_MRCISD"];m=p["dimensions"]["ms0_determinants"]
    W=C._shape(r["CASSCF_MOs"],(n,n));S=C._shape(old["ao_overlap"],(n,n))
    H=C._shape(old["projected_sd_electronic"],(dim,dim))
    Q=C._shape(b["projected_spinzero_sd_basis"],(m,dim))
    h=C._shape(b["h_mo"],(n,n));g=C._shape(b["eri_mo"],(n,n,n,n))
    need(max(np.max(abs(h-h.T)),np.max(abs(g-g.swapaxes(0,1))),np.max(abs(g-g.swapaxes(2,3))),
             np.max(abs(g-g.transpose(2,3,0,1))))<2e-9,"same fixed MO integrals lost real Hermiticity")
    selected_residual=energy_binding(n,occ,Q,H,h,g,t["upper_roots_one_based"])
    need(selected_residual<3e-9,"determinant dipole basis is not tied to the selected Ritz eigenpairs")
    R=C._shape(b["AO_position_origin_zero_bohr"],(3,n,n))
    D=C._shape(b["projected_dipole_origin_zero_au"],(3,dim,dim))
    need(np.max(abs(Q.T@Q-np.eye(dim)))<2e-9 and np.max(abs(R-R.swapaxes(1,2)))<1e-9 and
         np.max(abs(D-D.swapaxes(1,2)))<1e-8,"invalid SD basis, position or dipole witness")
    origin=np.asarray(t["length_gauge_origin_angstrom"])/BOHR_TO_ANGSTROM
    mo=-np.einsum("pr,apq,qs->ars",W,R,W,optimize=True)
    raw,spin=physical_operators(n,occ,Q,mo)
    need(np.max(abs(raw-D))<3e-9 and spin<1e-10 and _equal(spin,b["exact_spin_raising_max_abs"]),
         "reconstructed determinant dipole or singlet residual disagrees")
    shift=-np.einsum("pr,apq,qs->ars",W,R-origin[:,None,None]*S[None,:,:],W,optimize=True)
    need(np.max(abs((shift-mo)-origin[:,None,None]*np.eye(n)))<3e-9,
         "declared length-gauge origin does not transform as electron number")
    rows,closure=transition_rows(H,D,t["upper_roots_one_based"],origin,ne,r["nuclear_repulsion"])
    return dict(initial_ritz_root_one_based=1,
        assignment="ascending_isolated_Ritz_singlets_in_shared_fixed_ground_CASSCF_orbitals",
        initial_total_Ritz_energy_hartree=p["MRCISD_total_ground_energy_hartree"],
        two_electron_exact_same_basis_FCI_limit=p["two_electron_FCI_recovered"],
        finite_proper_SD_subspace=(dim<p["dimensions"]["full_singlet_FCI"]),
        length_gauge_only=True,no_sign_of_transition_moment_claim=True,
        no_gauge_equivalence_or_full_TRK_claim=True,no_orbital_relaxation_or_line_shape=True,
        no_target_state_tracking_or_vibrational_claim=True,selected_Galerkin_residual_max_hartree=selected_residual,
        transitions=rows,projected_closure_not_physical_TRK=closure)


def compute(t):
    from pyscf import gto,lib,__version__
    import numpy as np
    if __package__:
        from . import spinfree_mrcisd_kernel as K
    else:
        import spinfree_mrcisd_kernel as K
    need(__version__==C.PYSCF_VERSION,"requires pinned PySCF "+C.PYSCF_VERSION,"E_ENGINE_MISSING")
    lib.num_threads(1)
    q=C._task(prior(t));n,ne,core,occ=C._dims(t)
    try:analysis,z=K.run(q)
    except K.ElectronicReferenceError as e:raise Error("E_NOCONV",str(e)) from e
    m=gto.M(atom=q["atoms"],basis=q["basis"],charge=0,spin=0,unit="Angstrom",cart=False,
            symmetry=False,parse_arg=False,verbose=0)
    need(m.nao_nr()==n and m.nelectron==ne and np.max(abs(m.intor_symmetric("int1e_ovlp")-z["ao_overlap"]))<2e-10,
         "same-model character or AO metric changed")
    R=m.intor_symmetric("int1e_r",comp=3);W=z["orbital"];U=z["spacesinglet_SD"]
    need(tuple(map(int,z["determinants"]))==determinant_order(n,occ),"misordered full determinant basis")
    D,s=physical_operators(n,occ,U,-np.einsum("pr,apq,qs->ars",W,R,W,optimize=True))
    legacy={k:z[k].tolist() for k in ("ao_overlap","projected_cas_electronic",
                                     "projected_singles_electronic","projected_sd_electronic")}
    legacy.update(first_order_reference_image_leakage=z["first_order_reference_image_leakage"],analysis=analysis)
    N=dict(qualified_legacy_native=legacy,projected_spinzero_sd_basis=U.tolist(),AO_position_origin_zero_bohr=R.tolist(),
           projected_dipole_origin_zero_au=D.tolist(),exact_spin_raising_max_abs=s,h_mo=z["h1"].tolist(),eri_mo=z["g2"].tolist())
    return dict(ok=True,schema=RESULT,request=t,request_sha256=_digest(t),pyscf_version=C.PYSCF_VERSION,native=N,summary=summary(t,N))


def verify(t,b):
    t=normalize(t)
    need(type(b) is dict and set(b)=={"ok","schema","request","request_sha256","pyscf_version","native","summary"}
         and b["ok"] is True and b["schema"]==RESULT and b["request"]==t and b["request_sha256"]==_digest(t)
         and b["pyscf_version"]==C.PYSCF_VERSION,"invalid MR-CISD absorption identity")
    need(_equal(summary(t,b["native"]),b["summary"]),"optical summary does not reconstruct")
    return b


def worker(i,o):
    try:r=compute(normalize(C._read(i,C.MAX_REQUEST)))
    except Error as e:r=dict(ok=False,error=dict(code=e.code,message=str(e)[:750]))
    except ImportError:r=dict(ok=False,error=dict(code="E_ENGINE_MISSING",message="standalone optics worker lacks pinned PySCF or SciPy"))
    except Exception as e:r=dict(ok=False,error=dict(code="E_COMPUTE",message=(type(e).__name__+": "+str(e))[:750]))
    p=Path(o);s=p.with_suffix(".partial");s.write_bytes(_canonical(r));s.replace(p)
    return int(not r["ok"])


def run(task,*,pyscf_python=None,timeout=180):
    need(sys.platform.startswith(("linux", "win")) and _number(timeout) and 1<=timeout<=240,"Linux/Windows CPU and 1–240 s only","E_USAGE")
    try:t=normalize(C._read(task,C.MAX_REQUEST) if isinstance(task,(str,os.PathLike)) else task)
    except Error:raise
    except (OSError,TypeError,ValueError,RecursionError) as e:raise Error("E_INPUT",str(e)) from e
    try:py=os.path.abspath(os.path.expanduser(os.fspath(pyscf_python or os.getenv("MOLVIZ_PYSCF_PYTHON") or sys.executable)))
    except TypeError as e:raise Error("E_USAGE","invalid scientific interpreter path") from e
    with tempfile.TemporaryDirectory(prefix="molviz-spinfree-mrcisd-absorption-") as here:
        i,o,c=(Path(here)/p for p in ("request.json","result.json","pyscf_config.py"))
        i.write_bytes(_canonical(t));c.write_text("# pinned standalone optical worker\n")
        env=dict(os.environ,PYSCF_CONFIG_FILE=str(c),TMPDIR=here,PYSCF_TMPDIR=here,
                 OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1")
        try:p=subprocess.Popen([py,"-I","-B",str(Path(__file__).absolute()),"--worker",str(i),str(o)],
                  cwd=here,stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,env=env,start_new_session=(os.name != "nt"))
        except OSError as e:raise Error("E_ENGINE_MISSING","could not execute isolated optical worker") from e
        try:rc=p.wait(timeout=timeout)
        except subprocess.TimeoutExpired as e:
            _stop_job(p);raise Error("E_TIMEOUT","absorption exceeded worker allowance") from e
        except BaseException:
            _stop_job(p);raise
        try:
            b=C._read(o,MAX_RESPONSE)
            need(type(b) is dict and type(b.get("ok")) is bool and b["ok"] is (rc==0),"optical result status mismatch")
            if b["ok"]:return verify(t,b)
            x=b["error"]
            need(set(b)=={"ok","error"} and type(x) is dict and set(x)=={"code","message"} and
                 x["code"] in {"E_USAGE","E_NOCONV","E_ENGINE_MISSING","E_COMPUTE"} and type(x["message"]) is str,
                 "malformed optical worker error")
            raise Error(x["code"],x["message"])
        except Error:raise
        except (OSError,ValueError,KeyError,TypeError,RecursionError) as e:raise Error("E_COMPUTE","incomplete optical worker result: "+str(e)) from e


if __name__=="__main__":
    if len(sys.argv)!=4 or sys.argv[1]!="--worker":raise SystemExit("private absorption worker arguments required")
    raise SystemExit(worker(sys.argv[2],sys.argv[3]))
