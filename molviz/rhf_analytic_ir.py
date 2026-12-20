"""Scoped RHF analytic IR using the one native FREQ Hessian CPHF response."""
from __future__ import annotations
import hashlib
import json
import math
from pathlib import Path
import sys

try:
    from .pyscf_source_id import source_sha256
except ImportError:
    from pyscf_source_id import source_sha256

OPTION="ir_solver"
SOLVER="native-rhf-hessian-cphf-v1"
RECEIPT="analytic_ir_evidence"
CHECK="analytic_ir_verified"
SCHEMA="molviz.analytic-ir-native-rhf/1"
PIN="2.15.1"
AO_MAX=64
ATOM_MAX=12
METRIC_LIMIT=1e-8
CPHF_LIMIT=2e-8
ORIGIN_LIMIT=2e-8
TRANSLATION_LIMIT=2e-7
ROTATION_LIMIT=4e-7
INTENSITY_FACTOR=42.2561
PINS={
"hessian/rhf.py":"fd4cddda2453e8f12bbf5ef286baeaf8d03f5945a6eaeb4033129ab532f096b2",
"scf/cphf.py":"32e1e48fbb082c47344df21bf1f131ee8193831f1fe641be8c425134c57e636a",
"scf/hf.py":"2bd6632044aeb5a4dce289d98122a29eac6cb61f1960f3b799a28110a0c38738",
"scf/_response_functions.py":"e107dd58965fd1d182414339c95cd33f0e2d4e23d6e8e63aa08b0c301f395edb",
"lib/libcvhf.so":"adec4da74c46a936c0609194fa1abab18d18e3b4a59b6f562493524b47bc8570",
"lib/deps/lib/libcint.so":"a8e7c93c6297f436f79d22bc8434c765877561df7d1e7be9ee0a25b2de51bfd1",
}
if sys.platform=="win32":
    del PINS["lib/libcvhf.so"]
    del PINS["lib/deps/lib/libcint.so"]
    PINS["lib/libcvhf.dll"]="4a1f0b3a8ea9c4a6b086fb89f90c91189c3ae07150a21dc39df7c09d42fb76d7"
    PINS["lib/libcint.dll"]="21cccfada5d593d683c8b2dbf957290e43448e083d8635fac8f93322d316e14b"
_EXCLUSIVE=("hessian_solver","hess_cache_dir","hess_grid","raman_mode","raman_alpha_solver",
           "raman_all_modes","raman_depolarization","isotope_frequency","x2c","relativistic",
           "broken_symmetry","polarizability","hyperpolarizability")
def requested(raw,engine=None,job_type=None,method=None):
    if OPTION not in raw:return None
    value=raw[OPTION]
    if (type(value) is not str or value!=SOLVER or raw.get("ir") is not True
        or engine!="pyscf" or job_type!="freq"
        or str(method or "").strip().upper() not in ("HF","RHF")
        or str(raw.get("freq_method","analytic")).strip().lower()!="analytic"
        or raw.get("df") is not False or raw.get("allow_cpu_fallback",False) is not False
        or (raw.get("reference") is not None and str(raw.get("reference")).strip().upper() not in ("RHF","AUTO"))
        or any(k in raw and raw[k] not in (None,False,"") for k in _EXCLUSIVE)):
        raise ValueError(OPTION+" needs analytic PySCF HF/RHF FREQ, ir:true, df:false and no other response/cache solver")
    return value

def binds(basis,nproc,charge,mult,device,solvent,ecp,atoms,cache_env=None):
    if (not sys.platform.startswith(("linux", "win")) or type(nproc) is not int or nproc!=1
        or type(charge) is not int or charge!=0 or type(mult) is not int or mult!=1
        or device!="cpu" or solvent or ecp or cache_env or str(basis).strip().lower() in ("gen","genecp")
        or not isinstance(atoms,(list,tuple)) or not 2<=len(atoms)<=ATOM_MAX):
        raise ValueError(SOLVER+" requires uncached single-thread neutral gas all-electron singlet RHF")
    fixed=[]
    for row in atoms:
        if (not isinstance(row,(tuple,list)) or len(row)!=4 or type(row[0]) is not str
            or any(type(x) not in (int,float) or not math.isfinite(x) for x in row[1:])):
            raise ValueError("Invalid analytic IR coordinates")
        fixed.append([row[0],*map(float,row[1:])])
    return hashlib.sha256(json.dumps(fixed,ensure_ascii=True,separators=(",",":"),allow_nan=False).encode("ascii")).hexdigest()

def native_spec(spec,cache_env=None):
    raw=spec.get("options") or {}
    if requested(raw,"pyscf",spec.get("job_type"),spec.get("method")) is None:return None
    return binds(spec.get("basis"),spec.get("nproc"),spec.get("charge"),spec.get("mult"),
                 spec.get("device"),spec.get("solvent") or raw.get("solvent"),
                 spec.get("gen_ecp") or spec.get("ecp") or spec.get("gen_basis") or spec.get("pseudo"),
                 spec.get("atoms"),cache_env)

def bits(a):
    import numpy as np
    return hashlib.sha256(np.ascontiguousarray(a,dtype="<f8").tobytes()).hexdigest()

def _max(a):
    import numpy as np
    return float(np.max(np.abs(a)))

def _hash(x):
    return type(x) is str and len(x)==64 and all(c in "0123456789abcdef" for c in x)

def _small(x,b):
    return type(x) in (float,int) and math.isfinite(x) and 0<=x<=b

def _array(x,shape,name):
    import numpy as np
    a=np.asarray(x)
    if a.shape!=shape or a.dtype!=np.float64 or not np.isfinite(a).all():
        raise ArithmeticError("Bad native binary64 RHF array: "+name)
    return a

def ao_position_gradient(mol,origin):
    import numpy as np
    n=mol.nao_nr();N=mol.natm
    with mol.with_common_orig(origin):
        r=mol.intor_symmetric("int1e_r",comp=3)
        q=mol.intor("int1e_irp",comp=9,hermi=0).reshape(3,3,n,n)
    r=_array(r,(3,n,n),"dipole integrals")
    q=_array(q,(3,3,n,n),"dipole AO ket derivatives")
    grad=np.zeros((N,3,3,n,n))
    sl=mol.aoslice_by_atom()
    for A,(_,_,p0,p1) in enumerate(sl):
        part=np.zeros((3,3,n,n))
        part[:,:,:,p0:p1]=q[:,:,:,p0:p1]
        # axis order is [atom, displaced xyz, dipole xyz, AO bra, AO ket].
        grad[A]=-(part+part.transpose(0,1,3,2)).transpose(1,0,2,3)
    return r,grad

def _overlap_gradient(mol,S):
    import numpy as np
    n=mol.nao_nr();N=mol.natm
    x=-mol.intor("int1e_ipovlp",comp=3)
    a=np.zeros((N,3,n,n))
    for A,(_,_,p0,p1) in enumerate(mol.aoslice_by_atom()):
        z=np.zeros((3,n,n));z[:,p0:p1,:]=x[:,p0:p1,:]
        a[A]=z+z.transpose(0,2,1)
    return _array(a,(N,3,n,n),"overlap derivative")

def _native_backend(mol,mf):
    import pyscf
    from pyscf.scf.hf import RHF
    h=Path(pyscf.__file__).resolve().parent
    try:
        if pyscf.__version__!=PIN or any(source_sha256(h/k)!=v for k,v in PINS.items()):
            raise ValueError("Analytic IR native backend/source drifted")
    except OSError as exc:raise ValueError("Analytic IR cannot verify native backend") from exc
    if (type(mf) is not RHF or mf.mol is not mol or mf.converged is not True
        or not 2<=mol.natm<=ATOM_MAX or not 2<=mol.nao_nr()<=AO_MAX or mol.nelectron%2
        or not 2<=mol.nelectron<2*mol.nao_nr() or mol.has_ecp() or mol.pseudo
        or mol.symmetry or mol.spin or mol.charge or getattr(mf,"with_df",None) is not None
        or getattr(mf,"with_x2c",None) is not None or mf.do_disp() or mf.do_gcp()
        or pyscf.lib.num_threads()!=1):
        raise ValueError("Analytic IR requires converged conventional RHF in the native small-model scope")

class Capture:
    """Lease response from exactly one already-required native Hessian kernel."""
    def __init__(self,mf,mol,bind,atoms):
        import numpy as np
        _native_backend(mol,mf)
        actual=mol.atom_coords(unit="Angstrom")
        if (not _hash(bind) or len(atoms)!=mol.natm
            or [mol.atom_pure_symbol(i) for i in range(mol.natm)]!=[a[0] for a in atoms]
            or _max(actual-np.asarray([a[1:] for a in atoms],dtype=float))>1e-12):
            raise ValueError("Analytic IR native geometry does not match prepared centers")
        self.mol,self.mf,self.bind=mol,mf,bind
        self.data=None
        self.calls=0
        self.hess_sha=None
    def kernel(self,op):
        import numpy as np
        from pyscf.hessian import rhf
        if (type(op) is not rhf.Hessian or op.base is not self.mf or op.mol is not self.mol
            or "solve_mo1" in op.__dict__ or op.solve_mo1.__func__ is not rhf.Hessian.solve_mo1
            or op.hess_elec.__func__ is not rhf.hess_elec or op.level_shift!=0
            or tuple(op.atmlst)!=tuple(range(self.mol.natm)) or self.calls):
            raise ArithmeticError("Analytic IR requires one untouched native RHF Hessian")
        original=op.solve_mo1
        def observe(e,C,occ,h1ao,fx=None,atmlst=None,max_memory=4000,verbose=None):
            self.calls+=1
            if (self.calls!=1 or fx is not None or atmlst is None
                or tuple(atmlst)!=tuple(range(self.mol.natm))):
                raise ArithmeticError("Unsupported native analytic Hessian response invocation")
            solved=original(e,C,occ,h1ao,fx,atmlst,max_memory,verbose)
            self.data=(e,C,occ,h1ao,*solved)
            return solved  # same objects unmodified
        op.solve_mo1=observe
        try:H=op.kernel()
        finally:del op.solve_mo1
        if self.calls!=1 or self.data is None:
            raise ArithmeticError("Native Hessian failed to supply one complete occupied response")
        self.hess_sha=bits(_array(H,(self.mol.natm,self.mol.natm,3,3),"unchanged native Hessian"))
        return H
    def derivatives(self,hess):
        import numpy as np
        from pyscf import scf
        from pyscf.data import nist
        mol,mf=self.mol,self.mf
        if self.hess_sha!=bits(hess) or self.calls!=1 or self.data is None:
            raise ArithmeticError("Analytic IR Hessian and occupied response data do not match")
        e,C,occ,h1,mo1,e1=self.data
        N,n=mol.natm,mol.nao_nr();o=mol.nelectron//2
        e=_array(e,(n,),"orbital energies")
        C=_array(C,(n,n),"orbitals")
        occ=_array(occ,(n,),"occupations")
        if (not np.array_equal(occ,np.r_[np.full(o,2.),np.zeros(n-o)])
            or any(not np.array_equal(x,y) for x,y in ((C,mf.mo_coeff),(occ,mf.mo_occ),(e,mf.mo_energy)))
            or e[o:].min()-e[:o].max()<.06):
            raise ArithmeticError("Analytic IR requires the orthonormal gapped restricted branch")
        co,cv=C[:,:o],C[:,o:]
        S=_array(scf.hf.get_ovlp(mol),(n,n),"overlap")
        if _max(C.T@S@C-np.eye(n))>1e-9:
            raise ArithmeticError("Analytic IR reference MO metric failed")
        H1=_array(h1,(N,3,n,n),"complete nuclear H1 AO field")
        Q=_array(mo1,(N,3,n,o),"complete solved occupied derivatives")
        _array(e1,(N,3,o,o),"complete first-order occupied energies")
        S1=_overlap_gradient(mol,S)
        U=np.einsum("pi,pq,axqj->axij",co,S,Q,optimize=True)
        M=U+U.transpose(0,1,3,2)+np.einsum("pi,axpq,qj->axij",co,S1,co,optimize=True)
        D0=2*co@co.T
        half=np.einsum("axpi,qi->axpq",Q,co,optimize=True)
        D1=2*(half+half.transpose(0,1,3,2))
        count=np.einsum("axpq,pq->ax",D1,S)+np.einsum("pq,axpq->ax",D0,S1)
        errs={"occupied_metric_max":_max(M),"electron_count_derivative_max":_max(count)}
        # Independent response check: native solve used mf.gen_response while
        # this direct AO action reconstructs J[D']-K[D']/2 in one native batch.
        j,k=scf.hf.get_jk(mol,D1.reshape(-1,n,n),hermi=1)
        H1rel=H1+np.asarray(j).reshape(N,3,n,n)-.5*np.asarray(k).reshape(N,3,n,n)
        G=(e[o:,None]-e[None,:o])
        R=np.einsum("pa,pq,axqi->axai",cv,S,Q,optimize=True) if False else np.einsum("pv,pq,akqi->akvi",cv,S,Q,optimize=True)
        R*=G
        R+=np.einsum("pv,akpq,qi->akvi",cv,H1rel,co,optimize=True)
        R-=np.einsum("pv,akpq,qi,i->akvi",cv,S1,co,e[:o],optimize=True)
        errs["virtual_cphf_residual_max"]=_max(R)
        charges=np.asarray(mol.atom_charges(),dtype=float)
        nuc=charges[:,None,None]*np.eye(3)
        def dip(o0):
            r,r1=ao_position_gradient(mol,o0)
            grad=nuc-np.einsum("akpq,lpq->akl",D1,r,optimize=True)-np.einsum("pq,aklpq->akl",D0,r1,optimize=True)
            return grad,r
        grad,r=dip(np.zeros(3))
        d2,_=dip(np.asarray((.41,-.36,.67)))
        errs["origin_invariance_max_e"]=_max(grad-d2)
        errs["translation_sum_max_e"]=_max(grad.sum(axis=0))
        X=mol.atom_coords(unit="Bohr")
        mu=charges@X-np.einsum("pq,lpq->l",D0,r)
        rot=np.cross(np.eye(3)[:,None,:],X[None,:,:])
        rot_expected=np.cross(np.eye(3),mu[None,:])
        errs["rigid_rotation_max_au"]=_max(np.einsum("xak,akl->xl",rot,grad)-rot_expected)
        _validate_diag(errs)
        if not np.isfinite(grad).all():raise ArithmeticError("Nonfinite analytic IR derivative")
        self.data=None # release native matrices once contracted
        return grad.reshape(-1,3).T*(nist.AU2DEBYE/nist.BOHR),errs

def _validate_diag(e):
    limits={"occupied_metric_max":METRIC_LIMIT,"electron_count_derivative_max":METRIC_LIMIT,
            "virtual_cphf_residual_max":CPHF_LIMIT,"origin_invariance_max_e":ORIGIN_LIMIT,
            "translation_sum_max_e":TRANSLATION_LIMIT,"rigid_rotation_max_au":ROTATION_LIMIT}
    if type(e) is not dict or set(e)!=set(limits) or any(not _small(e[k],v) for k,v in limits.items()):
        raise ArithmeticError("Analytic IR native response or dipole Ward gate failed: "+str(e))

def result(capture,hess,result,analysis_module):
    import numpy as np
    derivative,diag=capture.derivatives(hess)
    mol=capture.mol
    z=analysis_module.analyze(mol,hess,dipole_derivs=derivative)
    freqs=np.asarray(z["frequencies"],dtype=np.float64)
    M=len(freqs)
    if (M!=len(result["frequencies"]) or M<1 or not np.isfinite(freqs).all()
        or _max(freqs-np.asarray(result["frequencies"]))>.02):
        raise ArithmeticError("IR modes do not correspond to published native harmonic frequencies")
    m=np.asarray(mol.atom_mass_list(isotope_avg=True),dtype=float)
    U=np.asarray(z["modes"][:,:M],dtype=float)
    cart=np.repeat(m**-.5,3)[:,None]*U
    expected=INTENSITY_FACTOR*np.sum((derivative@cart)**2,axis=0)
    intens=np.asarray(z["ir_intensity"],dtype=float)
    if not np.isfinite(intens).all() or _max(expected-intens)>1e-9:
        raise ArithmeticError("Native analysis/IR projection formula mismatch")
    return dict(schema=SCHEMA,solver=SOLVER,backend_version=PIN,geometry_sha256=capture.bind,
        hessian_sha256=capture.hess_sha,native_hessian_solves=1,additional_cphf_solves=0,
        displaced_scfs=0,derivative_units="Debye/Angstrom",intensity_units="km/mol",
        derivative=derivative.tolist(),mass_amu=m.tolist(),cartesian_modes=cart.tolist(),
        frequencies=freqs.tolist(),intensities=intens.tolist(),diagnostics=diag)

def verify(receipt,N,binding,native_freqs,ir_freqs,ir_intens):
    import numpy as np
    keys={"schema","solver","backend_version","geometry_sha256","hessian_sha256","native_hessian_solves",
          "additional_cphf_solves","displaced_scfs","derivative_units","intensity_units","derivative",
          "mass_amu","cartesian_modes","frequencies","intensities","diagnostics"}
    if (type(receipt) is not dict or set(receipt)!=keys or receipt["schema"]!=SCHEMA or receipt["solver"]!=SOLVER
        or receipt["backend_version"]!=PIN or not _hash(binding) or receipt["geometry_sha256"]!=binding
        or not _hash(receipt["hessian_sha256"]) or receipt["derivative_units"]!="Debye/Angstrom"
        or receipt["intensity_units"]!="km/mol" or type(N) is not int or not 2<=N<=ATOM_MAX):
        raise ValueError("Missing/malformed analytic IR native receipt")
    for k,n in (("native_hessian_solves",1),("additional_cphf_solves",0),("displaced_scfs",0)):
        if type(receipt[k]) is not int or receipt[k]!=n:
            raise ValueError("Incorrect analytic IR work counts")
    _validate_diag(receipt["diagnostics"])
    M=len(native_freqs)
    if not 1<=M<=3*N:raise ValueError("Invalid analytic IR mode count")
    m=_array(receipt["mass_amu"],(N,),"masses")
    d=_array(receipt["derivative"],(3,3*N),"dipole derivative")
    u=_array(receipt["cartesian_modes"],(3*N,M),"cartesian modes")
    w=_array(receipt["frequencies"],(M,),"IR frequencies")
    intens=_array(receipt["intensities"],(M,),"IR intensities")
    v=np.repeat(np.sqrt(m),3)[:,None]*u if np.all(m>0) else np.array([np.nan])
    if (not np.isfinite(v).all() or _max(v.T@v-np.eye(M))>2e-8
        or _max(w-_array(native_freqs,(M,),"native published modes"))>.02
        or _max(INTENSITY_FACTOR*np.sum((d@u)**2,axis=0)-intens)>1e-8
        or np.any(intens<0.)
        or [round(float(x),4) for x in w]!=ir_freqs or [round(float(x),4) for x in intens]!=ir_intens):
        raise ArithmeticError("Analytic IR arrays fail independent receipt reconstruction")
    return receipt

