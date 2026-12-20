"""Bounded fixed-geometry finite differences of analytic singlet RHF–TDA gradients."""
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

# The standalone -I worker runs outside the repository and the selected PySCF
# interpreter need not install MolViz. Load only our own adjacent package.
if not __package__:
    sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
    from molviz import td_relaxed_dipole as td, td_analytic_gradient as tg
else:
    from . import td_relaxed_dipole as td, td_analytic_gradient as tg

INPUT = "molviz.rhf-tda-cartesian-hessian/1"
RESULT = "molviz.rhf-tda-cartesian-hessian-result/1"
STEPS = (.0032,.0016)
REFINED_STEPS = STEPS + (.0008,.0004)
RESULT_BYTES = 1024*1024
TRUNCATION_RATIO = (.12,.39)  # approximately the expected 1/4
SMALL_STENCIL_NOISE = 8e-6
MAX_BYTES=512*1024
MAX_STENCIL_DELTA=3e-4
MAX_RIGID=8e-5
BOHR_A=td.BOHR_ANGSTROM


class HessianError(ValueError):
    def __init__(self, code, message):
        super().__init__(message)
        self.code=code


def _fail(msg,code="E_USAGE"):
    raise HessianError(code,msg)


def _num(x,cap=1e7):
    return type(x) in (int,float) and abs(x)<=cap


def _pairs(m):
    out={}
    for k,v in m:
        if k in out:
            raise ValueError("duplicate TDA Hessian JSON key: "+k)
        out[k]=v
    return out


def _read(path,cap=MAX_BYTES):
    with open(path,"rb") as f:
        payload=f.read(cap+1)
    if len(payload)>cap:
        raise ValueError("TDA Hessian JSON exceeds resource cap")
    return json.loads(payload,object_pairs_hook=_pairs)


def _json(x):
    return json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False).encode()


def normalize(task):
    if (not isinstance(task,dict) or set(task)!={"schema","basis","atoms"}
            or task["schema"]!=INPUT or not isinstance(task["basis"],str)
            or not isinstance(task["atoms"],list) or not 2<=len(task["atoms"])<=3):
        _fail("TDA Hessian requires schema, basis and two or three explicit atoms")
    atoms=[]
    for row in task["atoms"]:
        if (not isinstance(row,dict) or set(row)!={"symbol","position_angstrom"} or row["symbol"] not in ("H","O")
                or not isinstance(row["position_angstrom"],list) or len(row["position_angstrom"])!=3
                or not all(_num(x,25.) for x in row["position_angstrom"])):
            _fail("TDA Hessian supports only explicit H/O atoms with finite Angstrom coordinates")
        atoms.append(dict(symbol=row["symbol"],position_angstrom=list(map(float,row["position_angstrom"]))))
    basis=task["basis"].strip().upper()
    symbols=[a["symbol"] for a in atoms]
    xyz=[a["position_angstrom"] for a in atoms]
    if symbols==["H","H"] and basis=="6-31G":
        if not .55<=math.dist(*xyz)<=1.20:
            _fail("bounded H2/6-31G supports 0.55..1.20 Å")
    elif sorted(symbols)==["H","H","O"] and basis=="STO-3G":
        i=symbols.index("O")
        p,q=[r for j,r in enumerate(xyz) if j!=i]
        origin=xyz[i]; a=math.dist(origin,p); b=math.dist(origin,q); c=math.dist(p,q)
        if not .75<=min(a,b)<=max(a,b)<=1.25:
            _fail("bounded water/STO-3G requires both O-H lengths in 0.75..1.25 Å")
        dot=(a*a+b*b-c*c)/(2*a*b)
        if not math.cos(math.radians(135.))<=dot<=math.cos(math.radians(80.)):
            _fail("bounded water/STO-3G supports nonlinear 80..135 degree H-O-H")
    else:
        _fail("TDA Hessian supports only H2/6-31G or nonlinear H2O/STO-3G")
    return dict(schema=INPUT,basis=basis,atoms=atoms)


def _expected(spec,xyz):
    syms=[a["symbol"] for a in spec["atoms"]]
    return dict(basis=spec["basis"],angular_representation="cartesian" if spec["basis"]=="6-31G" else "spherical",
                atom_symbols=syms,geometry_angstrom=(xyz*BOHR_A).tolist(),electrons=sum(td.Z[s] for s in syms))


def _header(spec,*,refined=False):
    steps=REFINED_STEPS if refined else STEPS
    return dict(schema=RESULT,ok=True,request=spec,request_sha256=hashlib.sha256(_json(spec)).hexdigest(),
        method="conventional gas-phase restricted HF/Tamm-Dancoff singlet",
        device="cpu",pyscf_version=td.PYSCF,state=1,
        derivative_method="two centered Cartesian finite differences of native analytic gradients with Richardson",
        root_tracking="exact normalized spin-adapted determinant cross-geometry overlap against every dense root",
        fixed_geometry=True,geometry_optimized=False,harmonic_frequencies=False,
        analytic_hessian=False,cartesian_order="original atom order, then x/y/z",
        hessian_units="hartree/bohr^2",energy_units="hartree",steps_bohr=list(steps),
        displacement_count=6*len(steps)*len(spec["atoms"]))


def _receipt_matches(actual,expected):
    if isinstance(expected,dict):
        return isinstance(actual,dict) and set(actual)==set(expected) and all(
            _receipt_matches(actual[k],v) for k,v in expected.items())
    if isinstance(expected,list):
        return isinstance(actual,list) and len(actual)==len(expected) and all(
            _receipt_matches(a,b) for a,b in zip(actual,expected))
    if type(expected) in (str,bool):
        return type(actual) is type(expected) and actual==expected
    return _num(actual) and abs(actual-expected)<=3e-12


def _matrix(a,shape,name):
    import numpy as np
    x=np.asarray(a)
    if x.shape!=shape or x.dtype.kind not in "fi" or not np.isfinite(x).all():
        raise ValueError("malformed TDA Hessian "+name)
    return x


def _overlap(cross,no):
    """Exact singlet CIS overlap W indexed by same-position orbital replacements."""
    import numpy as np
    nv=len(cross)-no
    ref=list(range(no))
    exc=[ref[:i]+[no+a]+ref[i+1:] for i in range(no) for a in range(nv)]
    d=lambda a,b:float(np.linalg.det(cross[np.ix_(a,b)]))
    rr=d(ref,ref)
    left=np.array([d(p,ref) for p in exc])
    right=np.array([d(ref,q) for q in exc])
    return np.array([[rr*d(p,q) for q in exc] for p in exc])+left[:,None]*right[None,:]


def _tracking(cross,no,u0,u,native):
    import numpy as np
    w=_overlap(cross,no)
    o=np.abs(u0@w@u)
    target=abs(float(u0@w@native))
    occ=float(np.linalg.svd(cross[:no,:no],compute_uv=False)[-1])
    ortho=float(np.max(abs(u.T@u-np.eye(len(u)))))
    full=float(np.linalg.svd(cross,compute_uv=False)[0])
    if (np.max(o)>1+2e-8 or np.linalg.norm(o)>1+2e-8 or occ<.97 or full>1+2e-8
            or ortho>3e-8 or abs(np.linalg.norm(native)-1)>3e-8
            or abs(np.linalg.norm(u0)-1)>3e-8 or abs(float(native@u[:,0]))<1-3e-8
            or abs(float(o[0])-target)>1e-7 or target<.95 or target-float(max(o[1:]))<.20):
        raise ArithmeticError("same-root determinant overlap, SCF occupied continuity or native/dense identity rejected")
    return dict(target_overlap=target,largest_competing_overlap=float(max(o[1:])),
                occupied_min_singular_value=occ,all_dense_root_overlaps=o.tolist())


def _stencil(raw,centre,x,*,audit_raw_only_failure=False):
    import numpy as np
    n=3*len(x)
    coarse,fine=raw
    delta=float(np.max(abs(fine-coarse)))
    asym_raw=max(float(np.max(abs(v-v.T))) for v in raw)
    r=(4*fine-coarse)/3
    asym=float(np.max(abs(r-r.T)))
    # Symmetrization is not a repair: reject asymmetry before forming result.
    h=(r+r.T)/2
    tr=np.tile(np.eye(3),(len(x),1))
    g=centre.reshape(-1,3)
    offset=x-x.mean(axis=0)
    rot=np.column_stack([np.cross(u,offset).ravel() for u in np.eye(3)])
    spin=np.column_stack([np.cross(u,g).ravel() for u in np.eye(3)])
    transl=max(float(np.max(abs(u@tr))) for u in (r,h))
    rotate=max(float(np.max(abs(u@rot-spin))) for u in (r,h))
    if not (max(asym,transl,rotate)<=MAX_RIGID
            and (audit_raw_only_failure or (delta<=MAX_STENCIL_DELTA and asym_raw<=MAX_STENCIL_DELTA))):
        raise ArithmeticError("TDA Hessian stencils, mixed derivatives or rigid covariance do not agree")
    assert h.shape==(n,n)
    return dict(matrix_hartree_per_bohr2=h.tolist(),raw_centered_hessians_hartree_per_bohr2=raw.tolist(),
                stencil_difference_max=delta,raw_asymmetry_max=asym_raw,
                richardson_raw_asymmetry_max=asym,rigid_translation_residual_max=transl,
                nonstationary_rotation_covariance_residual_max=rotate)


STAGES=("excited_total","ground_total","excitation_difference")


def _raw(spec,points,centre,steps):
    import numpy as np
    x=np.array([a["position_angstrom"] for a in spec["atoms"]])/BOHR_A
    n=x.size
    ex=_expected(spec,x)
    cv=centre["gradient_evidence"]
    tg.verify(cv,ex,cv["ground_energy_hartree"])
    no=cv["nocc"];nao=cv["nao"];m=no*(nao-no)
    u0=_matrix(centre.get("actual_native_state_vector"),(m,),"central native state")
    if (float(abs(np.linalg.norm(u0)-1))>3e-8 or not _num(centre.get("scf_orbital_residual"))
            or not 0<=centre["scf_orbital_residual"]<=1e-7):
        raise ValueError("central TDA Hessian native state or SCF evidence invalid")
    if not isinstance(points,list) or len(points)!=2*len(steps)*n:
        raise ValueError("missing Cartesian TDA gradient points")
    raw={key:np.empty((len(steps),n,n)) for key in STAGES}
    q=0
    for s,h in enumerate(steps):
        for j in range(n):
            stages={}
            for sign in (-1,1):
                p=points[q];q+=1
                if (not isinstance(p,dict) or p.get("coordinate")!=j or p.get("step_bohr")!=h
                        or p.get("sign")!=sign):
                    raise ValueError("wrong Cartesian TDA Hessian stencil order")
                target=x.copy()
                target.flat[j]+=h*sign
                rec=p["gradient_evidence"]
                tg.verify(rec,_expected(spec,target),rec["ground_energy_hartree"])
                if (rec["nao"]!=nao or rec["nocc"]!=no or not _num(p.get("scf_orbital_residual"))
                        or not 0<=p["scf_orbital_residual"]<=1e-7):
                    raise ValueError("displaced TDA Hessian SCF or MO dimensions differ")
                C=_matrix(p.get("cross_mo_overlap"),(nao,nao),"cross-geometry MO overlap")
                U=_matrix(p.get("displaced_dense_eigenvectors"),(m,m),"competing eigensystem")
                u=_matrix(p.get("actual_native_state_vector"),(m,),"actual displaced state")
                match=_tracking(C,no,u0,U,u)
                if not _receipt_matches(p.get("overlap_audit"),match):
                    raise ValueError("TDA Hessian published overlap audit disagrees with raw wavefunctions")
                stages[sign]=rec
            for key in STAGES:
                g=lambda sign:np.asarray(stages[sign][key]["gradient_hartree_per_bohr"]).ravel()
                raw[key][s,:,j]=(g(1)-g(-1))/(2*h)
    return raw,cv,x


def _reduce(raw,cv,x,pair,*,audit_raw_only_failure=False):
    import numpy as np
    out={key:_stencil(raw[key][pair:pair+2],np.asarray(cv[key]["gradient_hartree_per_bohr"]),x,
                      audit_raw_only_failure=audit_raw_only_failure) for key in STAGES}
    H,G,D=[np.asarray(out[k]["matrix_hartree_per_bohr2"]) for k in STAGES]
    if np.max(abs(H-G-D))>5e-10:
        raise ValueError("TDA Hessian excited-ground decomposition differs")
    return out


def _assemble(spec,points,centre):
    return _reduce(*_raw(spec,points,centre,STEPS),0)


RAW_METRICS=("stencil_difference_max","raw_asymmetry_max")


def _triggers(initial):
    return {name:[metric for metric in RAW_METRICS if initial[name][metric]>MAX_STENCIL_DELTA]
            for name in STAGES}


def _eligible(spec,initial):
    trig=_triggers(initial)
    return spec["basis"]=="STO-3G" and any(trig.values())


def _refinement(spec,points,centre):
    import numpy as np
    raw,cv,x=_raw(spec,points,centre,REFINED_STEPS)
    rounds=[_reduce(raw,cv,x,j,audit_raw_only_failure=j<2) for j in range(3)]
    if not _eligible(spec,rounds[0]):
        raise ArithmeticError("TDA Hessian refinement was not triggered by raw-only water truncation")
    triggers=_triggers(rounds[0])
    evidence={}
    for stage in STAGES:
        q=[r[stage] for r in rounds]
        metrics={}
        for key in RAW_METRICS:
            vals=[r[key] for r in q]
            active=key in triggers[stage]
            a,b,c=vals
            if active:
                # The active error must contract quadratically in BOTH halvings.
                if not (TRUNCATION_RATIO[0]*a<=b<=TRUNCATION_RATIO[1]*a
                        and TRUNCATION_RATIO[0]*b<=c<=TRUNCATION_RATIO[1]*b):
                    raise ArithmeticError("TDA Hessian refinement failed quadratic raw contraction: "+stage+"/"+key)
            elif not (max(vals)<=MAX_STENCIL_DELTA
                      and b<=max(SMALL_STENCIL_NOISE,1.10*a)
                      and c<=max(SMALL_STENCIL_NOISE,1.10*b)):
                raise ArithmeticError("TDA Hessian refinement introduced a new unstable raw diagnostic: "+stage+"/"+key)
            metrics[key]=dict(trigger=active,values=vals)
        h=[np.asarray(r["matrix_hartree_per_bohr2"]) for r in q]
        rich_changes=[float(np.max(abs(h[i+1]-h[i]))) for i in range(2)]
        if max(rich_changes)>MAX_RIGID:
            raise ArithmeticError("TDA Hessian adjacent Richardson matrices do not agree: "+stage)
        evidence[stage]=dict(metrics=metrics,richardson_matrix_changes=rich_changes)
    audit=dict(algorithm="predetermined two water step halvings; no tolerance changes",
               initial_raw_gate_passed=False, initial_richardson_gates_passed=True,
               initial_rejection_reason="raw finite-difference truncation above original gate",
               original_rejected_curvatures=rounds[0], intermediate_curvatures=rounds[1],
               final_pair_steps_bohr=list(REFINED_STEPS[-2:]), gates_by_stage=evidence,
               active_ratio_interval=list(TRUNCATION_RATIO))
    return rounds[-1],audit


def verify(spec,data):
    refined=isinstance(data,dict) and "refinement" in data
    tag=_header(spec,refined=refined)
    fields={"central_point","displaced_points","curvatures"}
    if refined:
        fields.add("refinement")
    if (not isinstance(data,dict) or set(data)!=set(tag)|fields
            or any(type(data[k]) is not type(v) or data[k]!=v for k,v in tag.items())):
        raise ValueError("TDA Hessian scope, geometry or units receipt refused")
    try:
        if refined:
            out,audit=_refinement(spec,data["displaced_points"],data["central_point"])
            if not _receipt_matches(data["refinement"],audit):
                raise ValueError("TDA Hessian water refinement receipt disagrees with complete four-level data")
        else:
            out=_assemble(spec,data["displaced_points"],data["central_point"])
    except (KeyError,TypeError,AttributeError,IndexError,ArithmeticError) as exc:
        raise ValueError("invalid displaced TDA Hessian evidence: "+str(exc)) from exc
    if not _receipt_matches(data["curvatures"],out):
        raise ValueError("TDA Hessian readback does not reproduce the raw analytic-gradient stencils")
    return data


def _point(spec,x):
    import numpy as np
    from pyscf import gto,scf
    expected=_expected(spec,x)
    mol=gto.M(atom=list(zip(expected["atom_symbols"],x.tolist())),unit="Bohr",
              basis=spec["basis"],spin=0,charge=0,symmetry=False,
              cart=expected["angular_representation"]=="cartesian",
              max_memory=450,verbose=0,parse_arg=False)
    mf=scf.RHF(mol)
    mf.chkfile=None
    mf.conv_tol,mf.conv_tol_grad,mf.max_cycle=td.SCF_TOL,td.SCF_GRAD,150
    ene=mf.kernel()
    if not mf.converged or not np.isfinite(ene):
        _fail("displaced or central TDA reference RHF did not converge","E_NOCONV")
    residual=float(np.linalg.norm(mf.get_grad(mf.mo_coeff,mf.mo_occ)))
    if not 0<=residual<=1e-7:
        _fail("displaced or central TDA reference RHF is not stationary in its orbital space","E_NOCONV")
    solver=mf.TDA()
    solver.singlet=True
    solver.nstates=2
    solver.conv_tol=td.TDA_TOL
    solver.max_cycle=150
    solver.lindep=1e-16
    seeds,proof=td.seed(mf,solver,mol)
    solver.kernel(x0=seeds.copy())
    result=td.calculate(mf,solver,mol,expected,proof,full_gradient=True)[tg.FIELD]
    actual=np.sqrt(2)*np.asarray(solver.xy[0][0]).ravel()
    dense=np.linalg.eigh(proof[0])[1]
    if abs(float(actual@dense[:,0]))<1-3e-8:
        _fail("native TDA state does not equal the dense first root","E_NOCONV")
    return mol,mf.mo_coeff,actual,dense,dict(gradient_evidence=result,
        actual_native_state_vector=actual.tolist(),scf_orbital_residual=residual)


def _physical(spec):
    import numpy as np
    import pyscf
    from pyscf import gto
    if pyscf.__version__!=td.PYSCF:
        _fail("TDA Hessian requires pinned PySCF "+td.PYSCF,"E_ENGINE_MISSING")
    pyscf.lib.num_threads(1)
    x=np.array([a["position_angstrom"] for a in spec["atoms"]])/BOHR_A
    old,c0,u0,_,centre=_point(spec,x)
    no=centre["gradient_evidence"]["nocc"]
    points=[]
    def collect(steps):
        for h in steps:
            for j in range(x.size):
                for sign in (-1,1):
                    new=x.copy();new.flat[j]+=h*sign
                    newmol,c,u,U,p=_point(spec,new)
                    S=gto.intor_cross("int1e_ovlp",old,newmol)
                    C=c0.T@S@c
                    match=_tracking(C,no,u0,U,u)
                    p.update(step_bohr=h,coordinate=j,sign=sign,cross_mo_overlap=C.tolist(),
                             displaced_dense_eigenvectors=U.tolist(),overlap_audit=match)
                    points.append(p)
    collect(STEPS)
    raw,cv,coords=_raw(spec,points,centre,STEPS)
    initial=_reduce(raw,cv,coords,0,audit_raw_only_failure=spec["basis"]=="STO-3G")
    if _eligible(spec,initial):
        collect(REFINED_STEPS[2:])
        accepted,audit=_refinement(spec,points,centre)
        return verify(spec,dict(_header(spec,refined=True),central_point=centre,displaced_points=points,
                                curvatures=accepted,refinement=audit))
    return verify(spec,dict(_header(spec),central_point=centre,displaced_points=points,curvatures=initial))


def _worker(source,output):
    try:
        envelope=dict(ok=True,data=_physical(normalize(_read(source))))
    except ImportError:
        envelope=dict(ok=False,error=dict(code="E_ENGINE_MISSING",message="PySCF TDA Hessian backend unavailable"))
    except HessianError as e:
        envelope=dict(ok=False,error=dict(code=e.code,message=str(e)[:500]))
    except ArithmeticError as e:
        envelope=dict(ok=False,error=dict(code="E_NOCONV",message=str(e)[:500]))
    except Exception as e:
        envelope=dict(ok=False,error=dict(code="E_COMPUTE",message=(type(e).__name__+": "+str(e))[:500]))
    Path(output).write_bytes(_json(envelope))
    return 0 if envelope["ok"] else 1


def run(task,*,pyscf_python=None,timeout=120):
    if not sys.platform.startswith(("linux", "win")) or not _num(timeout) or not 1<=timeout<=180:
        _fail("TDA Hessian requires CPU and a shared 1..180 second timeout")
    try:
        spec=normalize(_read(task) if isinstance(task,(str,os.PathLike)) else task)
    except HessianError:
        raise
    except (OSError,ValueError,TypeError) as e:
        _fail(str(e),"E_INPUT")
    from .standalone_backend import pyscf_executable
    try:
        py = pyscf_executable(pyscf_python)
    except (OSError, ValueError, TypeError):
        _fail("cannot execute selected PySCF TDA Hessian interpreter","E_ENGINE_MISSING")
    with tempfile.TemporaryDirectory(prefix="molviz-tda-hessian-") as td_dir:
        directory=Path(td_dir)
        src,res,conf=[directory/n for n in ("request.json","result.json","pyscf_conf.py")]
        src.write_bytes(_json(spec))
        conf.write_text("# stock PySCF settings\n",encoding="ascii")
        env=dict(os.environ,OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",
                 PYSCF_CONFIG_FILE=str(conf),PYSCF_TMPDIR=td_dir,TMPDIR=td_dir)
        try:
            proc=subprocess.run([py,"-I","-B",str(Path(__file__).absolute()),"--worker",str(src),str(res)],
                                cwd=td_dir,env=env,capture_output=True,check=False,timeout=timeout)
        except subprocess.TimeoutExpired:
            _fail("TDA Hessian exceeded its execution budget","E_TIMEOUT")
        except OSError:
            _fail("cannot execute selected PySCF TDA Hessian interpreter","E_ENGINE_MISSING")
        try:
            receipt=_read(res,RESULT_BYTES)
            if not isinstance(receipt,dict) or type(receipt.get("ok")) is not bool or receipt["ok"]!=(proc.returncode==0):
                raise ValueError("conflicting TDA Hessian process and receipt status")
            if receipt["ok"]:
                return verify(spec,receipt.get("data"))
            error=receipt.get("error",{})
            if not isinstance(error,dict) or not isinstance(error.get("message"),str):
                raise ValueError("invalid TDA Hessian error receipt")
            code=error.get("code")
            _fail(error["message"][:500],code if code in
                  ("E_USAGE","E_INPUT","E_ENGINE_MISSING","E_NOCONV","E_COMPUTE") else "E_COMPUTE")
        except HessianError:
            raise
        except (OSError,ValueError,TypeError,ArithmeticError) as e:
            _fail("TDA Hessian worker receipt refused: "+str(e),"E_COMPUTE")


if __name__=="__main__":
    if len(sys.argv)!=4 or sys.argv[1]!="--worker":
        raise SystemExit("internal TDA Hessian worker requires --worker INPUT OUTPUT")
    raise SystemExit(_worker(sys.argv[2],sys.argv[3]))
