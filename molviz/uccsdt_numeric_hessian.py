"""Fixed Cartesian UCCSD(T) curvature from already audited native analytic gradients."""
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

if not __package__:
    sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
    from molviz import uccsdt_gradient as ug
else:
    from . import uccsdt_gradient as ug

INPUT="molviz.uccsdt-cartesian-hessian/1"
OUTPUT="molviz.uccsdt-cartesian-hessian-result/1"
BOHR_A=.52917721092
STEPS=(.002,.001)
Z={"H":1,"N":7}
RAW_LIMIT=3e-4
RIGID_LIMIT=8e-5
ENERGY_GRAD_SLOPE_LIMIT=5e-7
ENERGY_GRAD_RAW_DIAG_LIMIT=3e-4
ENERGY_GRAD_RICH_DIAG_LIMIT=3e-5
OCCUPIED_MIN=.998
VIRTUAL_MIN=.995
AMP_LIMIT=.05
MAX_RESULT_BYTES=2*1024*1024


class HessianError(ValueError):
    def __init__(self,code,msg):
        super().__init__(msg)
        self.code=code


def _fail(msg,code="E_USAGE"):
    raise HessianError(code,msg)


def _num(x,cap=1e7):
    return type(x) in (float,int) and abs(x)<=cap


def _pairs(items):
    out={}
    for k,v in items:
        if k in out:
            raise ValueError("duplicate UCCSD(T) Hessian JSON key")
        out[k]=v
    return out


def _read(path,cap=MAX_RESULT_BYTES,*,strict=False):
    with open(path,"rb") as f:
        data=f.read(cap+1)
    if len(data)>cap:
        raise ValueError("UCCSD(T) Hessian JSON exceeds scope/receipt cap")
    if not strict:
        return json.loads(data,object_pairs_hook=_pairs)
    def forbidden(name):
        raise ValueError("nonfinite selected UCCSD(T) JSON constant: "+name)
    def finite_float(text):
        x=float(text)
        if not math.isfinite(x):raise ValueError("selected UCCSD(T) number exceeds finite binary64")
        return x
    try:
        return json.loads(data,object_pairs_hook=_pairs,parse_constant=forbidden,parse_float=finite_float)
    except RecursionError as e:
        raise ValueError("selected UCCSD(T) JSON nesting exceeds readback bound") from e


def _json(obj):
    return json.dumps(obj,sort_keys=True,separators=(",",":"),allow_nan=False).encode()


def normalize(task):
    if (not isinstance(task,dict) or set(task)!={"schema","basis","atoms"} or task["schema"]!=INPUT
            or not isinstance(task["basis"],str) or not isinstance(task["atoms"],list) or len(task["atoms"])!=3):
        _fail("UCCSD(T) Hessian requires schema, basis and exactly three real atoms")
    basis=task["basis"].strip().lower()
    atoms=[]
    for a in task["atoms"]:
        if (not isinstance(a,dict) or set(a)!={"symbol","position_angstrom"}
                or not isinstance(a["symbol"],str) or a["symbol"] not in Z
                or not isinstance(a["position_angstrom"],list) or len(a["position_angstrom"])!=3
                or not all(_num(x,25.) for x in a["position_angstrom"])):
            _fail("each H or N requires three finite Angstrom coordinates")
        atoms.append(dict(symbol=a["symbol"],position_angstrom=list(map(float,a["position_angstrom"]))))
    sym=[a["symbol"] for a in atoms]
    x=[a["position_angstrom"] for a in atoms]
    if sym==["H"]*3 and basis=="6-31g":
        if not all(.65<=math.dist(x[i],x[j])<=1.85 for i,j in ((0,1),(0,2),(1,2))):
            _fail("scoped H3 pair distances must be 0.65..1.85 Angstrom")
        if any(_cos(x[i],x[j],x[k])>math.cos(math.radians(20.)) for i,j,k in [(0,1,2),(1,0,2),(2,0,1)]):
            _fail("scoped H3 must be nonlinear, with each internal angle ≥20 degrees")
    elif sorted(sym)==["H","H","N"] and basis=="sto-3g":
        i=sym.index("N")
        j,k=[a for a in range(3) if a!=i]
        if not all(.78<=math.dist(x[i],x[m])<=1.30 for m in (j,k)):
            _fail("scoped NH2 N-H lengths must be 0.78..1.30 Angstrom")
        if not math.cos(math.radians(140.))<=_cos(x[i],x[j],x[k])<=math.cos(math.radians(80.)):
            _fail("scoped nonlinear NH2 bond angle must be 80..140 degrees")
    else:
        _fail("numerical UCCSD(T) Hessian supports only NH2/STO-3G and H3/6-31G doublets")
    return dict(schema=INPUT,basis=basis,atoms=atoms)


def _cos(a,b,c):
    ab=math.dist(a,b);ac=math.dist(a,c);bc=math.dist(b,c)
    return (ab*ab+ac*ac-bc*bc)/(2*ab*ac)


def _header(spec):
    return dict(schema=OUTPUT,ok=True,request=spec,request_sha256=hashlib.sha256(_json(spec)).hexdigest(),
        method=ug.METHOD,model=ug.MODEL,pyscf_version=ug.VERSION,charge=0,multiplicity=2,
        scf_method="UHF",device="cpu",angular_representation="spherical",frozen_core=0,density_fitting=False,
        derivative_method="two centered Cartesian finite differences of the checked analytic UCCSD(T) gradient with Richardson",
        branch_check="spin-resolved occupied and virtual cross-geometry overlaps plus polar-transported right and triples Lambda amplitudes",
        fixed_geometry=True,analytic_gradient=True,analytic_hessian=False,geometry_optimized=False,
        harmonic_frequencies=False,better_energy_model_claim=False,steps_bohr=list(STEPS),displacement_count=36,
        energy_units="hartree",hessian_units="hartree/bohr^2",cartesian_order="original atom order, then x/y/z")


def _matrix(x,shape,why):
    import numpy as np
    v=np.asarray(x)
    if v.shape!=shape or v.dtype.kind not in "fi" or not np.isfinite(v).all():
        raise ValueError("invalid UCCSD(T) Hessian "+why)
    return v


def _pack(shapes,raw):
    if not isinstance(raw,list) or len(raw)!=2 or any(not isinstance(a,list) for a in raw):
        raise ValueError("missing canonical coupled-cluster state and full triples lambda blocks")
    if [len(x) for x in raw]!=[2,3]:
        raise ValueError("invalid unrestricted t1/t2 spin packing")
    t1=[_matrix(x,shape,"spin singles") for shape,x in zip(shapes[0],raw[0])]
    t2=[_matrix(x,shape,"spin doubles") for shape,x in zip(shapes[1],raw[1])]
    return t1,t2


def _data(spec,x,p,*,counts=None):
    import numpy as np
    g=p["gradient_evidence"]
    if counts is None:
        ne=sum(Z[a["symbol"]] for a in spec["atoms"])
        expected_nao=6 if spec["basis"]=="6-31g" else 7
    else:
        ne,expected_nao=counts
    old=dict(method=ug.METHOD,scf_method="UHF",gradient_method=ug.GRAD_METHOD,gradient_units="hartree/bohr",
             gradient=g["gradient"],energy=g["total_hartree"],scf_converged=True,ccsd_converged=True,
             spin_square=g["uhf_spin_square"],nao=g["nao"])
    ug.verify(g,x,ne,old)
    if (p.get("actual_geometry_bohr")!=x.tolist() or type(g["nao"]) is not int
            or g["nao"]!=expected_nao):
        raise ValueError("physical geometry or native AO count differs")
    n=g["nao"];a,b=g["population"]; u,v=n-a,n-b
    sizes=((a,u),(b,v)),((a,a,u,u),(a,b,u,v),(b,b,v,v))
    C=_matrix(p.get("orbital_coefficients"),(2,n,n),"UHF orbital gauge")
    S=_matrix(p.get("ao_overlap"),(n,n),"AO overlap")
    if (np.max(abs(S-S.T))>2e-10 or np.linalg.eigvalsh(S)[0]<1e-7
            or np.max(abs(C.transpose(0,2,1)@S@C-np.eye(n)))>1e-8):
        raise ValueError("UCCSD(T) Hessian UHF state not normalized in the actual AO metric")
    spin=.75+b-float(np.sum((C[0,:,:a].T@S@C[1,:,:b])**2))
    if abs(spin-g["uhf_spin_square"])>2e-9:
        raise ValueError("UCCSD(T) Hessian raw orbitals do not reproduce native spin")
    T=_pack(sizes,p.get("right_amplitudes"))
    L=_pack(sizes,p.get("triples_lambda_amplitudes"))
    for pack in (T,L):
        for d in (pack[1][0],pack[1][2]):
            if max(float(np.max(abs(d+d.swapaxes(i,j)))) for i,j in ((0,1),(2,3)))>2e-9:
                raise ValueError("same-spin unrestricted doubles lose fermionic antisymmetry")
    # Independently compress the two same-spin blocks; both antisymmetries make
    # their full double-index Frobenius squares four times the unique entries.
    l1,l2=L
    ln=math.sqrt(sum(float(np.sum(x*x)) for x in l1)+float(np.sum(l2[1]**2))
                 +.25*sum(float(np.sum(l2[i]**2)) for i in (0,2)))
    if abs(ln-g["triples_lambda_norm"])>3e-9:
        raise ValueError("raw triples Lambda does not reproduce the native compact norm")
    if max(float(np.linalg.norm(Y)) for pack in (T,L) for block in pack for Y in block)>20.:
        raise ValueError("UCCSD(T) Hessian canonical amplitude magnitude outside scope")
    return C,S,T,L,g


def _aligned(pack,Qo,Qv):
    import numpy as np
    one=[Qo[i]@pack[0][i]@Qv[i].T for i in (0,1)]
    two=[]
    for block,(i,j) in zip(pack[1],((0,0),(0,1),(1,1))):
        two.append(np.einsum("ik,jl,ac,bd,klcd->ijab",Qo[i],Qo[j],Qv[i],Qv[j],block,optimize=True))
    return one,two


def _match(base,current,cross):
    import numpy as np
    C0,_,T0,L0,g0=base
    C1,_,T1,L1,g1=current
    if g0["population"]!=g1["population"] or g0["nao"]!=g1["nao"]:
        raise ValueError("spin-resolved populations changed between UCCSD(T) geometries")
    n=g0["nao"]
    if np.max(abs(cross))>1+2e-9:
        raise ValueError("unphysical AO cross overlap in UCCSD(T) Hessian")
    qo=[];qv=[];amin=[];vmin=[]
    for spin,no in enumerate(g0["population"]):
        M=C0[spin].T@cross@C1[spin]
        if np.linalg.svd(M,compute_uv=False)[0]>1+2e-8 or M.shape!=(n,n):
            raise ValueError("unphysical complete UHF cross-geometry orbital overlap")
        for dest,vals,block in ((qo,amin,M[:no,:no]),(qv,vmin,M[no:,no:])):
            u,d,vh=np.linalg.svd(block,full_matrices=False)
            vals.append(float(d[-1]))
            dest.append(u@vh)
    if min(amin)<OCCUPIED_MIN or min(vmin)<VIRTUAL_MIN:
        raise ArithmeticError("UCCSD(T) displaced spin-resolved occupied/virtual reference not continuous")
    def change(old,new):
        translated=_aligned(new,qo,qv)
        return max(float(np.linalg.norm(o-t)) for ob,tb in zip(old,translated) for o,t in zip(ob,tb))
    right=change(T0,T1); lam=change(L0,L1)
    if not max(right,lam)<=AMP_LIMIT:
        raise ArithmeticError("UCCSD(T) right or triples Lambda state changed branch after polar transport")
    return dict(occupied_alpha_beta_min_singular_values=amin,virtual_alpha_beta_min_singular_values=vmin,
                right_amplitudes_max_block_frobenius_difference=right,
                triples_lambda_max_block_frobenius_difference=lam)


def _same(a,b,atol=5e-11):
    if isinstance(b,dict):
        return isinstance(a,dict) and set(a)==set(b) and all(_same(a[k],v,atol) for k,v in b.items())
    if isinstance(b,list):
        return isinstance(a,list) and len(a)==len(b) and all(_same(x,y,atol) for x,y in zip(a,b))
    return _num(a) and abs(a-b)<=atol


def _curvature(raw,x,g):
    import numpy as np
    a,b=raw
    delta=float(np.max(abs(b-a)))
    raw_asym=max(float(np.max(abs(A-A.T))) for A in (a,b))
    r=(4*b-a)/3
    H=(r+r.T)/2
    T=np.tile(np.eye(3),(len(x),1))
    X=x-x.mean(axis=0)
    W=np.column_stack([np.cross(axis,X).ravel() for axis in np.eye(3)])
    O=np.column_stack([np.cross(axis,g).ravel() for axis in np.eye(3)])
    asym=float(np.max(abs(r-r.T)))
    translation=max(float(np.max(abs(M@T))) for M in (r,H))
    rotation=max(float(np.max(abs(M@W-O))) for M in (r,H))
    if max(delta,raw_asym)>RAW_LIMIT or max(asym,translation,rotation)>RIGID_LIMIT:
        raise ArithmeticError("UCCSD(T) Hessian rejected: pair_delta=%.7g raw_asym=%.7g rich_asym=%.7g translation=%.7g rotation=%.7g"
                              %(delta,raw_asym,asym,translation,rotation))
    return dict(matrix_hartree_per_bohr2=H.tolist(),raw_centered_matrices_hartree_per_bohr2=raw.tolist(),
                step_difference_max=delta,raw_asymmetry_max=raw_asym,richardson_raw_asymmetry_max=asym,
                translation_max=translation,nonstationary_rotational_covariance_max=rotation)


def _energy_gradient_consistency(E,F,center_energy,center_gradient,raw):
    """Reduced scalar consistency diagnostics; not an approximation error bound."""
    import numpy as np
    n=center_gradient.size
    if (E.shape!=(2,n,2) or F.shape!=E.shape or raw.shape!=(2,n,n)
        or not np.isfinite(E).all() or not np.isfinite(F).all()
        or not np.isfinite(raw).all() or not np.isfinite(center_gradient).all()
        or not math.isfinite(center_energy)):
        raise ArithmeticError("invalid UCCSD(T) energy-gradient stencil data")
    even=np.zeros((2,n));odd=np.zeros((2,n));signed=np.zeros((n,2))
    for t,h in enumerate(STEPS):
        for i in range(n):
            em,ep=map(float,E[t,i])
            gm,gp=map(float,F[t,i])
            g0=float(center_gradient[i])
            even[t,i]=math.fsum((em,ep,-2*center_energy))/(h*h)
            # Central signed secant compared with the center/endpoint Simpson
            # mean of the gradient. Pure diagnostic, no additional native calculation.
            odd[t,i]=math.fsum((ep,-em))/(2*h)-math.fsum((gm,4*g0,gp))/6
    for i in range(n):
        for k,sgn in enumerate((-1,1)):
            # Independent signed half-line balance uses exact existing h/2 sample.
            g0=float(center_gradient[i])
            emid,gend=float(F[1,i,k]),float(F[0,i,k])
            de=math.fsum((float(E[0,i,k]),-center_energy))
            signed[i,k]=de/(sgn*STEPS[0])-math.fsum((g0,4*emid,gend))/6
    raw_delta=even-np.diagonal(raw,axis1=1,axis2=2)
    rich_delta=(4*raw_delta[1]-raw_delta[0])/3
    ml=lambda x:float(np.max(np.abs(x)))
    odd_max,signed_max,raw_max,rich_max=map(ml,(odd,signed,raw_delta,rich_delta))
    if (max(odd_max,signed_max)>ENERGY_GRAD_SLOPE_LIMIT or raw_max>ENERGY_GRAD_RAW_DIAG_LIMIT
        or rich_max>ENERGY_GRAD_RICH_DIAG_LIMIT):
        raise ArithmeticError("UCCSD(T) energy-gradient stencil rejected: central_secant=%.7g signed_secant=%.7g raw_diag=%.7g rich_diag=%.7g"
                              %(odd_max,signed_max,raw_max,rich_max))
    return dict(
        central_secant_minus_simpson_hartree_per_bohr=odd.tolist(),
        signed_secant_minus_simpson_hartree_per_bohr=signed.tolist(),
        centered_energy_diagonals_hartree_per_bohr2=even.tolist(),
        raw_energy_minus_gradient_diagonals_hartree_per_bohr2=raw_delta.tolist(),
        richardson_energy_minus_gradient_diagonal_hartree_per_bohr2=rich_delta.tolist(),
        max_central_secant_residual=odd_max,max_signed_secant_residual=signed_max,
        max_raw_diagonal_residual=raw_max,max_richardson_diagonal_residual=rich_max,
        signed_and_central_secant_limit_hartree_per_bohr=ENERGY_GRAD_SLOPE_LIMIT,
        raw_diagonal_limit_hartree_per_bohr2=ENERGY_GRAD_RAW_DIAG_LIMIT,
        richardson_diagonal_limit_hartree_per_bohr2=ENERGY_GRAD_RICH_DIAG_LIMIT)


def _assemble(spec,center,points):
    import numpy as np
    x=np.array([a["position_angstrom"] for a in spec["atoms"]])/BOHR_A
    n=x.size
    base=_data(spec,x,center)
    if not isinstance(points,list) or len(points)!=4*n:
        raise ValueError("all UCCSD(T) Hessian displacements are required")
    raw=np.zeros((2,n,n));index=0
    E=np.zeros((2,n,2));F=np.zeros_like(E)
    nao=base[-1]["nao"]
    for t,h in enumerate(STEPS):
        for i in range(n):
            G={}
            for k,sign in enumerate((-1,1)):
                p=points[index]; index+=1; u=x.copy(); u.flat[i]+=sign*h
                if (not isinstance(p,dict) or type(p.get("coordinate")) is not int or p["coordinate"]!=i
                        or type(p.get("sign")) is not int or p["sign"]!=sign or p.get("step_bohr")!=h):
                    raise ValueError("wrong UCCSD(T) Hessian Cartesian stencil labels")
                actual=_data(spec,u,p)
                cross=_matrix(p.get("center_to_displaced_ao_overlap"),(nao,nao),"cross-geometry AO overlap")
                if not _same(p.get("branch_evidence"),_match(base,actual,cross)):
                    raise ValueError("UCCSD(T) Hessian root-continuity receipt cannot be reconstructed")
                evidence=actual[-1]
                G[sign]=np.asarray(evidence["gradient"]).ravel()
                E[t,i,k]=float(evidence["total_hartree"])
                F[t,i,k]=G[sign][i]
            raw[t,:,i]=(G[1]-G[-1])/(2*h)
    g0=np.asarray(base[-1]["gradient"])
    independent=_energy_gradient_consistency(E,F,float(base[-1]["total_hartree"]),g0.ravel(),raw)
    curvature=_curvature(raw,x,g0)
    curvature["energy_gradient_consistency"]=independent
    return curvature


def verify(spec,receipt):
    tag=_header(spec)
    if (not isinstance(receipt,dict) or set(receipt)!=set(tag)|{"central_point","displaced_points","curvature"}
            or any(type(receipt[k]) is not type(v) or receipt[k]!=v for k,v in tag.items())):
        raise ValueError("UCCSD(T) Hessian model, geometry or units receipt differs")
    try:
        h=_assemble(spec,receipt["central_point"],receipt["displaced_points"])
    except (KeyError,TypeError,IndexError,AttributeError,ArithmeticError) as exc:
        raise ValueError("invalid UCCSD(T) Hessian displacement evidence: "+str(exc)) from exc
    if not _same(receipt["curvature"],h):
        raise ValueError("UCCSD(T) Hessian readback does not match the actual gradient sequence")
    return receipt


def _point(spec,x):
    from pyscf import gto
    symbols=[a["symbol"] for a in spec["atoms"]]
    mol=gto.M(atom=list(zip(symbols,x.tolist())),unit="Bohr",basis=spec["basis"],spin=1,charge=0,
              symmetry=False,cart=False,verbose=0,max_memory=256,parse_arg=False)
    if [mol.atom_pure_symbol(i) for i in range(mol.natm)]!=symbols or mol.atom_coords().tolist()!=x.tolist():
        _fail("actual molecular coordinates differ from the fixed Cartesian stencil","E_COMPUTE")
    gradient,state=ug.solve(mol,return_state=True)
    export=lambda two_groups:[[v.tolist() for v in group] for group in two_groups]
    point=dict(actual_geometry_bohr=x.tolist(),gradient_evidence=gradient,
              orbital_coefficients=state["orbital_coefficients"].tolist(),ao_overlap=state["ao_overlap"].tolist(),
              right_amplitudes=export(state["right"]),triples_lambda_amplitudes=export(state["triples_lambda"]))
    return mol,point


def _physical(spec):
    import numpy as np
    import pyscf
    from pyscf import gto
    if pyscf.__version__!=ug.VERSION:
        _fail("UCCSD(T) Hessian requires pinned PySCF "+ug.VERSION,"E_ENGINE_MISSING")
    pyscf.lib.num_threads(1)
    x=np.array([a["position_angstrom"] for a in spec["atoms"]])/BOHR_A
    mol,center=_point(spec,x);base=_data(spec,x,center)
    points=[]
    for h in STEPS:
        for j in range(x.size):
            for sign in (-1,1):
                u=x.copy();u.flat[j]+=sign*h
                m,p=_point(spec,u)
                cross=gto.intor_cross("int1e_ovlp",mol,m)
                match=_match(base,_data(spec,u,p),cross)
                p.update(coordinate=j,sign=sign,step_bohr=h,center_to_displaced_ao_overlap=cross.tolist(),
                         branch_evidence=match)
                points.append(p)
    return verify(spec,dict(_header(spec),central_point=center,displaced_points=points,
                             curvature=_assemble(spec,center,points)))


def _internal_route():
    if __package__:
        from . import uccsdt_internal_ward
    else:
        from molviz import uccsdt_internal_ward
    return uccsdt_internal_ward


def _worker(source,output,*,internal=False,general=False):
    try:
        if internal:
            from contextlib import redirect_stdout
            route=_internal_route()
            mod=sys.modules[__name__]
            raw=_read(source,16384,strict=True)
            route.finite_json(raw)
            solver=route.GENERAL if general else route.SOLVER
            task=route.request(mod,raw,solver)
            with redirect_stdout(sys.stderr):
                import pyscf
                if pyscf.__version__!=ug.VERSION:
                    _fail(solver+" requires pinned PySCF "+ug.VERSION,"E_ENGINE_MISSING")
                try:
                    value=route.actual(mod,task,solver=solver)
                except ValueError as e:
                    raise ArithmeticError(str(e)) from e
            envelope=dict(ok=True,data=value)
        else:
            envelope=dict(ok=True,data=_physical(normalize(_read(source,16384))))
    except ImportError:
        envelope=dict(ok=False,error=dict(code="E_ENGINE_MISSING",message="PySCF UCCSD(T) Hessian backend unavailable"))
    except HessianError as e:
        envelope=dict(ok=False,error=dict(code=e.code,message=str(e)[:500]))
    except ArithmeticError as e:
        envelope=dict(ok=False,error=dict(code="E_NOCONV",message=str(e)[:500]))
    except Exception as e:
        envelope=dict(ok=False,error=dict(code="E_COMPUTE",message=(type(e).__name__+": "+str(e))[:500]))
    data=_json(envelope)
    if internal and len(data)>MAX_RESULT_BYTES:
        envelope=dict(ok=False,error=dict(code="E_COMPUTE",message="internal Ward receipt exceeds bound"))
        data=_json(envelope)
    Path(output).write_bytes(data)
    return 0 if envelope["ok"] else 1


def run(task,*,pyscf_python=None,timeout=150,solver=None):
    if not sys.platform.startswith(("linux", "win")) or not _num(timeout) or not 1<=timeout<=180:
        _fail("UCCSD(T) Hessian requires CPU and one shared 1..180 second timeout")
    route=None
    if solver is not None:
        if type(solver) is not str or solver not in ("internal-ward-v1","internal-ward-general-v1"):
            _fail("Unsupported UCCSD(T) Hessian solver; omit solver for the original Cartesian path or select internal-ward-v1 or internal-ward-general-v1")
        route=_internal_route()
    try:
        if route is None:
            spec=normalize(_read(task,16384) if isinstance(task,(str,os.PathLike)) else task)
        else:
            raw=_read(task,16384,strict=True) if isinstance(task,(str,os.PathLike)) else task
            route.finite_json(raw)
            spec=route.request(sys.modules[__name__],raw,solver)
    except HessianError:
        raise
    except (OSError,ValueError,TypeError) as e:
        _fail(str(e),"E_INPUT")
    from .standalone_backend import pyscf_executable
    try:
        py = pyscf_executable(pyscf_python)
    except (OSError, ValueError, TypeError):
        _fail("cannot execute selected PySCF UCCSD(T) interpreter","E_ENGINE_MISSING")
    with tempfile.TemporaryDirectory(prefix="molviz-uccsdt-hessian-") as td:
        src,res,conf=[Path(td)/n for n in ("request.json","result.json","pyscf_config.py")]
        src.write_bytes(_json(spec)); conf.write_text("# stock pinned PySCF settings\n",encoding="ascii")
        env=dict(os.environ,OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",
                 PYSCF_CONFIG_FILE=str(conf),PYSCF_TMPDIR=td,TMPDIR=td)
        try:
            worker="--worker" if route is None else "--internal-ward-worker"
            if route is not None and solver==route.GENERAL:
                worker="--internal-ward-general-worker"
            proc=subprocess.run([py,"-I","-B",str(Path(__file__).absolute()),worker,str(src),str(res)],
                                cwd=td,env=env,capture_output=True,check=False,timeout=timeout)
        except subprocess.TimeoutExpired:
            _fail("UCCSD(T) Hessian time budget exceeded; no partial curvature","E_TIMEOUT")
        except OSError:
            _fail("cannot execute selected PySCF UCCSD(T) interpreter","E_ENGINE_MISSING")
        try:
            envelope=_read(res) if route is None else _read(res,strict=True)
            if route is not None:route.finite_json(envelope)
            if (not isinstance(envelope,dict) or type(envelope.get("ok")) is not bool
                    or envelope["ok"]!=(proc.returncode==0)):
                raise ValueError("UCCSD(T) Hessian exit status disagrees with receipt")
            if route is not None and set(envelope)!=({"ok","data"} if envelope["ok"] else {"ok","error"}):
                raise ValueError("malformed internal Ward worker envelope")
            if envelope["ok"]:
                if route is None:
                    return verify(spec,envelope.get("data"))
                try:
                    return route.verify(sys.modules[__name__],spec,envelope.get("data"),solver=solver)
                except (KeyError,IndexError,AttributeError,OverflowError) as e:
                    raise ValueError("malformed internal Ward point evidence") from e
            error=envelope.get("error")
            if (not isinstance(error,dict) or not isinstance(error.get("message"),str)
                or (route is not None and (set(error)!={"code","message"} or type(error.get("code")) is not str))):
                raise ValueError("malformed UCCSD(T) Hessian error")
            code=error.get("code")
            _fail(error["message"][:500],code if code in
                  ("E_USAGE","E_INPUT","E_ENGINE_MISSING","E_NOCONV","E_COMPUTE") else "E_COMPUTE")
        except HessianError:
            raise
        except (OSError,ValueError,TypeError,ArithmeticError) as e:
            _fail("UCCSD(T) Hessian worker receipt refused: "+str(e),"E_COMPUTE")


if __name__=="__main__":
    if len(sys.argv)!=4 or sys.argv[1] not in ("--worker","--internal-ward-worker","--internal-ward-general-worker"):
        raise SystemExit("internal UCCSD(T) Hessian worker requires a private worker flag and INPUT OUTPUT")
    if sys.argv[1]=="--worker":
        raise SystemExit(_worker(sys.argv[2],sys.argv[3]))
    raise SystemExit(_worker(sys.argv[2],sys.argv[3],internal=True,general=sys.argv[1]=="--internal-ward-general-worker"))
