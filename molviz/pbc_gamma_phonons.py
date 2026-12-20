"""Clamped-cell nuclear Gamma force constants and harmonic modes, PBE/GTH-SZV."""
from __future__ import annotations
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
if __package__:
    from . import pbc_sp as C
else:
    _s=importlib.util.spec_from_file_location("_pbc_shared",Path(__file__).with_name("pbc_sp.py"))
    C=importlib.util.module_from_spec(_s);_s.loader.exec_module(C)
PBCError=C.PBCError
TASK="molviz.pbc-pbe-gamma-force-constants/1"
RESULT="molviz.pbc-pbe-gamma-force-constants-result/1"
BASE="gth-szv"
METHOD="PBE/GTH-SZV/FFTDF UniformGrids; electronic Gamma; fixed-cell nuclear Gamma"
BOHR=C.BOHR_ANGSTROM
MASS_U=1822.888486209
AU_TO_CM=219474.63136320
H=.008
HF=.004
SE=.010
LIMITS=dict(ground_gradient=7e-8,occupied_overlap=.995,electron_trace=2e-7,grid_ne_relative=.002,
    gap=.025,stationarity=8e-5,reciprocity=2e-4,raw_translation=4e-4,force_step=2e-4,
    rks_optical=3e-4,refined_mesh=6e-4,origin_optical=4e-4,center_energy=3e-8,
    origin_center_energy=2e-5)
def ck(q,m,c="E_NOCONV"):
    if not q:raise PBCError(c,m)

def normalize(t):
    import numpy as np
    keys={"schema","method","dimension","charge","multiplicity","kpoint","cell_vectors_angstrom","atoms","mesh","refined_mesh","basis","pseudopotentials","mass_amu"}
    ck(type(t) is dict and set(t)==keys and t.get("schema")==TASK,"require exact fixed-cell Gamma force-constant task fields","E_USAGE")
    ck(t["method"]=="PBE" and type(t["dimension"]) is int and t["dimension"]==3 and type(t["charge"]) is int and t["charge"]==0 and
       type(t["multiplicity"]) is int and t["multiplicity"]==1 and C._numbers(t["kpoint"],3) and t["kpoint"]==[0,0,0],
       "only explicit neutral singlet 3D PBE with electronic and nuclear Gamma is supported","E_USAGE")
    X=t["cell_vectors_angstrom"];ck(type(X) is list and len(X)==3 and all(C._numbers(r,3) for r in X),"supply three row lattice vectors in angstroms","E_INPUT")
    a=np.asarray(X,dtype=float);S=np.linalg.svd(a,compute_uv=False)
    ck(float(np.linalg.det(a))>15 and S[-1]>1.6 and S[0]/S[-1]<5 and 2.65<=np.linalg.norm(a,axis=1).min()
         and np.linalg.norm(a,axis=1).max()<=8.,"cell must be small, right-handed, and well conditioned","E_USAGE")
    M=t["mesh"];R=t["refined_mesh"]
    ck(all(type(g) is list and len(g)==3 and all(type(x) is int and x%2==1 and 15<=x<=41 for x in g) and
           math.prod(g)<=55_000 for g in (M,R)) and all(x+2<=y<=x+10 for x,y in zip(M,R)),
         "supply two small odd explicit FFT/XC meshes with actual refinement on each axis","E_USAGE")
    ck(np.max(np.linalg.norm(a,axis=1)/M)<.32,"base FFT grid spacing exceeds primitive-cell guard","E_USAGE")
    p=t["atoms"];ck(type(p) is list and len(p)==2,"this bounded workflow accepts exactly two atoms per selected repeat","E_USAGE")
    s=[];r=[]
    for x in p:
        ck(type(x) is dict and set(x)=={"symbol","fractional"} and isinstance(x["symbol"],str) and x["symbol"] in C.CORE and
           C._numbers(x["fractional"],3) and all(0<=v<1 for v in x["fractional"]),"wrong explicit fractional atom entry","E_INPUT")
        s.append(x["symbol"]);r.append([float(y) for y in x["fractional"]])
    delta=np.asarray(r[1])-r[0]
    D=min(np.linalg.norm((delta+np.asarray((i,j,k)))@a) for i in (-1,0,1) for j in (-1,0,1) for k in (-1,0,1))
    ck(D>.65,"dangerously close minimum-image nuclei","E_USAGE")
    ck(sum(C.CORE[k] for k in s)%2==0,"odd valence electron count cannot be paired","E_USAGE")
    ck(t["basis"]=={k:BASE for k in s} and t["pseudopotentials"]=={k:f"gth-pbe-q{C.CORE[k]}" for k in s},
       "explicit per-species GTH-SZV and GTH-PBE valence table required; no DZVP fallback","E_USAGE")
    mass=t["mass_amu"]
    ck(C._numbers(mass,2) and all(.5<=v<=300. for v in mass),"supply each participating isotope/average mass in amu","E_INPUT")
    return dict(t,cell_vectors_angstrom=a.tolist(),atoms=[dict(symbol=k,fractional=v) for k,v in zip(s,r)],
            kpoint=[0.,0.,0.],mass_amu=[float(v) for v in mass],mesh=list(M),refined_mesh=list(R))

def _engine():
    import numpy as np
    import pyscf
    from pyscf.pbc import gto,dft,df
    from pyscf.pbc.dft.gen_grid import UniformGrids
    from pyscf.pbc.gto import basis,pseudo
    from pyscf.pbc.grad.krks import Gradients
    ck(pyscf.__version__==C.PYSCF_VERSION,"requires exact pinned PySCF 2.15.1","E_ENGINE_MISSING")
    pyscf.lib.num_threads(1)
    return np,gto,dft,df,UniformGrids,basis,pseudo,Gradients

class Engine:
    def __init__(self,t):
        np,gto,dft,df,UniformGrids,basis,pseudo,Gradients=_engine()
        self.np=np;self.gto=gto;self.dft=dft;self.df=df;self.grids=UniformGrids;self.grad=Gradients
        self.A=np.asarray(t["cell_vectors_angstrom"])/BOHR;self.Ainv=np.linalg.inv(self.A)
        self.s=[v["symbol"] for v in t["atoms"]]
        self.X=np.asarray([v["fractional"] for v in t["atoms"]])@self.A
        self.B={k:basis.load(t["basis"][k],k) for k in set(self.s)}
        self.P={k:pseudo.load(t["pseudopotentials"][k],k) for k in set(self.s)}
        self.ne=sum(C.CORE[k] for k in self.s)
        self.k=np.zeros((1,3))
        self.tables={k:dict(basis_name=t["basis"][k],pseudo_name=t["pseudopotentials"][k],
             basis_shells=C._plain(self.B[k]),pseudo_parameters=C._plain(self.P[k]),
             table_sha256=C._digest(C._plain([self.B[k],self.P[k]]))) for k in sorted(set(self.s))}
        ck(all(sum(self.P[k][0])==C.CORE[k] for k in set(self.s)),"wrong exact resolved GTH valence","E_COMPUTE")
    def cell(self,x,mesh):
        np=self.np
        f=(np.asarray(x)@self.Ainv)%1.
        g=self.gto.Cell()
        g.unit="bohr";g.a=self.A;g.atom=[(s,r.tolist()) for s,r in zip(self.s,f@self.A)];g.dimension=3
        g.charge=g.spin=0;g.symmetry=g.cart=False;g.basis=self.B;g.pseudo=self.P;g.mesh=np.asarray(mesh,dtype=int)
        g.exp_to_discard=None;g.precision=1e-8;g.max_memory=200;g.verbose=0;g.build()
        ck(g.nelectron==self.ne and 0<self.ne//2<g.nao_nr()<=24,"paired occupied and virtual bands in bounded spherical AO space required","E_USAGE")
        return g,f
    def point(self,x,mesh,native,ref=None):
        np=self.np;g,f=self.cell(x,mesh)
        k=self.dft.KRKS(g,kpts=self.k,xc="PBE",exxdiv=None) if native else self.dft.RKS(g,kpt=self.k[0],xc="PBE",exxdiv=None)
        k.with_df=self.df.FFTDF(g,kpts=self.k);k.with_df.mesh=g.mesh.copy()
        k.grids=self.grids(g);k.grids.mesh=g.mesh.copy();k.small_rho_cutoff=0.;k.nlc=""
        k.chkfile=None;k.conv_tol=5.e-14;k.conv_tol_grad=3.e-9;k.max_cycle=100
        k.init_guess="minao" if native else "1e"
        guess=None;q=None
        if ref is not None:
            g0,o0=ref
            S0=g.pbc_intor("int1e_ovlp",kpt=self.k[0])
            q=self.gto.intor_cross("int1e_ovlp",g0,g,kpt=self.k[0])
            u=np.linalg.solve(S0,q.T.conjugate()@o0)
            G=u.T.conjugate()@S0@u
            w,j=np.linalg.eigh(G);ck(w.min()>.95,"signed occupied transport lost rank")
            U=u@(j/np.sqrt(w))@j.T.conjugate()
            guess=(2*U@U.T.conjugate()).real
            if native:guess=guess[None,:,:]
        E=float(k.kernel(dm0=guess))
        ck(k.converged and math.isfinite(E) and all(np.array_equal(x,g.mesh) for x in (k.with_df.mesh,k.grids.mesh)),
           "unconverged PBE or finite FFT/XC mesh mismatch")
        occ=np.asarray(k.mo_occ).reshape(-1);e=np.asarray(k.mo_energy).reshape(-1)
        ck(np.isin(occ,[0,2]).all() and 2*np.sum(occ==2)==self.ne and np.isfinite(e).all(),"unpaired occupation or nonfinite Gamma band")
        occupied=occ==2;Q=np.asarray(k.mo_coeff);Q=Q[0] if native else Q;O=Q[:,occupied]
        ck(np.max(abs(Q.imag))<1.e-9,"nonreal Gamma orbitals outside bounded model")
        d=np.asarray(k.make_rdm1());d=d[0] if native else d
        s=np.asarray(k.get_ovlp());s=s[0] if native else s
        density=k.get_rho(dm=d[None,:,:] if native else d)
        grid=float(np.dot(density,k.grids.weights).real)
        trace=float(np.trace(d@s).real)
        gap=float(e[~occupied].min()-e[occupied].max())
        res=float(np.linalg.norm(k.get_grad(k.mo_coeff,k.mo_occ)))
        overlap=1. if ref is None else float(np.linalg.svd(ref[1].T.conjugate()@q@O,compute_uv=False)[-1])
        rec=dict(positions_fractional=f.tolist(),E_Ha=E,gap_Ha=gap,orbital_residual=res,occupied_overlap=overlap,
                 fft_xc_electrons=grid,ao_electrons=trace,nao=g.nao_nr())
        try:_record_quality(rec,self.ne)
        except PBCError as ex:
            raise PBCError(ex.code,f"{ex}: orbital residual={res:.12g}, occupied overlap={overlap:.12g}, Gamma gap Ha={gap:.12g}, charge drift={grid-self.ne:.12g}") from None
        if native:
            p=k.nuc_grad_method()
            ck(type(p) is self.grad and p.grid_response is False and p.grids is None,"wrong analytic fixed-grid KRKS gradient","E_COMPUTE")
            j=np.asarray(p.kernel())
            ck(j.shape==(2,3) and not np.iscomplexobj(j) and np.isfinite(j).all(),"nonfinite analytic periodic gradient")
            rec["gradient_Ha_per_bohr"]=j.ravel().tolist()
        return rec,(g,O)

def _record_quality(x,ne):
    ck(0.<=x["orbital_residual"]<=LIMITS["ground_gradient"] and LIMITS["occupied_overlap"]<=x["occupied_overlap"]<=1+1e-8
       and x["gap_Ha"]>=LIMITS["gap"] and abs(x["ao_electrons"]-ne)<LIMITS["electron_trace"]
       and abs(x["fft_xc_electrons"]-ne)<=LIMITS["grid_ne_relative"]*ne,"PBE signed reference failed stationary electronic/gap/mesh/transport gate")

def spec(t):
    import numpy as np
    A=np.asarray(t["cell_vectors_angstrom"])/BOHR
    X=np.asarray([a["fractional"] for a in t["atoms"]])@A
    eye=np.eye(3);T=np.vstack((eye,eye))/np.sqrt(2);V=np.vstack((-eye,eye))/np.sqrt(2)
    Y=np.column_stack((T,V));u=np.array([1,-2,3])/np.sqrt(14)
    shift=(np.array([.5,.37,.23])/t["mesh"])@A
    Xs=X+shift
    plan=[]
    def row(name,dx,mesh,native,center=""):
        plan.append((name, np.asarray(dx).reshape(2,3),mesh,native,center))
    b=t["mesh"];r=t["refined_mesh"]
    row("native0",X,b,True)
    for i in range(6):
        for s,c in ((-1,"m"),(1,"p")): row(f"f{i}{c}",X.ravel()+s*H*Y[:,i],b,True,"native0")
    for i in range(3):
        for s,c in ((-1,"m"),(1,"p")): row(f"h{i}{c}",X.ravel()+s*HF*V[:,i],b,True,"native0")
    row("native_shift",Xs,b,True,"shifted_native0")
    row("scalar0",X,b,False)
    for i in range(3):
        for s,c in ((-1,"m"),(1,"p")): row(f"e{i}{c}",X.ravel()+s*SE*V[:,i],b,False,"scalar0")
    for i,j in ((0,1),(0,2),(1,2)):
        for s,c in ((-1,"m"),(1,"p")): row(f"e{i}{j}{c}",X.ravel()+s*SE*(V[:,i]+V[:,j])/np.sqrt(2),b,False,"scalar0")
    row("refined0",X,r,False)
    for i in range(3):
        for s,c in ((-1,"m"),(1,"p")): row(f"r{i}{c}",X.ravel()+s*SE*V[:,i],r,False,"refined0")
    row("scalar_shift",Xs,b,False)
    for s,c in ((-1,"m"),(1,"p")): row(f"s{c}",Xs.ravel()+s*SE*(V@u),b,False,"scalar_shift")
    return A,T,V,Y,u,shift,plan


def _validate_record(q,t,point):
    import numpy as np
    n,x,mesh,g,_=point
    fields={"positions_fractional","E_Ha","gap_Ha","orbital_residual","occupied_overlap",
            "fft_xc_electrons","ao_electrons","nao"}
    if g:fields.add("gradient_Ha_per_bohr")
    ck(type(q) is dict and set(q)==fields and
       all(type(q[k]) in (int,float) and math.isfinite(q[k]) for k in
           fields-{"positions_fractional","gradient_Ha_per_bohr","nao"}) and
       type(q["nao"]) is int and 0<q["nao"]<=24 and
       type(q["positions_fractional"]) is list and len(q["positions_fractional"])==2 and
       all(C._numbers(a,3) and all(0<=h<1 for h in a) for a in q["positions_fractional"]) and
       (not g or C._numbers(q["gradient_Ha_per_bohr"],6)),"malformed signed point "+n,"E_COMPUTE")
    A=np.asarray(t["cell_vectors_angstrom"])/BOHR
    d=np.asarray(q["positions_fractional"])-x@np.linalg.inv(A)
    ck(np.max(abs(d-np.rint(d)))<3e-12,"signed point geometry mismatch "+n,"E_COMPUTE")
    ne=sum(C.CORE[p["symbol"]] for p in t["atoms"])
    ck(ne//2<q["nao"],"malformed paired bands","E_COMPUTE")
    _record_quality(q,ne)


def _modes(raw,mass_amu,checks):
    import numpy as np
    n=np.sqrt(np.asarray(mass_amu,dtype=float));den=np.linalg.norm(n)
    s=np.repeat(1/(n*np.sqrt(MASS_U)),3)
    eye=np.eye(3);Tm=np.vstack((n[0]*eye,n[1]*eye))/den
    Vm=np.vstack((-n[1]*eye,n[0]*eye))/den
    Dr=s[:,None]*raw*s[None,:]
    D=(Dr+Dr.T)/2
    opt=Vm.T@D@Vm
    lam,vec=np.linalg.eigh(opt)
    Q=Vm@vec
    mag=np.max(abs(Dr@Tm));nuc=max(abs(checks[k]) for k in ("raw_reciprocity_Ha_per_bohr2",
      "raw_translation_Ha_per_bohr2","step_column_change_Ha_per_bohr2",
      "independent_optical_Ha_per_bohr2","refined_axial_Ha_per_bohr2","shifted_optical_Ha_per_bohr2"))
    score=max(6*mag,6*s.max()**2*nuc)
    ck(min(lam)>max(5e-8,2*score),"optical subspace is soft/unstable relative to measured numerical controls")
    freq=AU_TO_CM*np.sqrt(lam)
    ck(np.linalg.norm(opt@vec-vec*lam,np.inf)<1e-14 and np.linalg.norm(Q.T@Tm,np.inf)<1e-12,
       "failed explicit internal projection eigenpair audit","E_COMPUTE")
    return {"mass_amu":list(mass_amu),"raw_mass_weighted_matrix_au":Dr.tolist(),
            "raw_mass_weighted_translation_max_au":float(mag),"raw_mass_weighted_acoustic_block_au":(Tm.T@Dr@Tm).tolist(),
            "raw_mass_weighted_acoustic_to_optical_au":(Tm.T@Dr@Vm).tolist(),
            "mass_weighted_translation_basis":Tm.tolist(),"projected_optical_matrix_au":opt.tolist(),
            "optical_eigenvalues_au":lam.tolist(),"frequencies_cm_inverse":freq.tolist(),
            "optical_mass_weighted_modes_as_rows":Q.T.tolist(),"cartesian_displacement_for_unit_normal_coordinate_as_rows":(Q*s[:,None]).T.tolist(),
            "unprojected_mode_translation_leakage_au":float(np.max(abs(Tm.T@D@Q))),
            "optical_diagnostic_margin_au":float(score)}


def derive(t,worker):
    import numpy as np
    ck(type(worker) is dict and set(worker)=={"points","tables","version","task_sha256"} and
       worker["version"]==C.PYSCF_VERSION and worker["task_sha256"]==C._digest(t),"bad backend identity","E_COMPUTE")
    A,T,V,Y,u,shift,plan=spec(t)
    P=worker["points"]
    symbols={x["symbol"] for x in t["atoms"]}
    ck(type(worker["tables"]) is dict and set(worker["tables"])==symbols,"missing exact resolved GTH tables","E_COMPUTE")
    for k,item in worker["tables"].items():
        ck(type(item) is dict and set(item)=={"basis_name","pseudo_name","basis_shells","pseudo_parameters","table_sha256"} and item["basis_name"]==t["basis"][k]
          and item["pseudo_name"]==t["pseudopotentials"][k] and type(item["table_sha256"]) is str and len(item["table_sha256"])==64
          and all(c in "0123456789abcdef" for c in item["table_sha256"])
          and item["table_sha256"]==C._digest([item["basis_shells"],item["pseudo_parameters"]])
          and sum(item["pseudo_parameters"][0])==C.CORE[k],"invalid GTH table identity","E_COMPUTE")
    ck(type(P) is dict and set(P)=={x[0] for x in plan},"incomplete signed derivative receipt","E_COMPUTE")
    for p in plan:_validate_record(P[p[0]],t,p)
    nt=sum(C._table_ao_count(worker["tables"][p["symbol"]]["basis_shells"]) for p in t["atoms"])
    ck(all(v["nao"]==nt for v in P.values()),"signed SCF basis changed","E_COMPUTE")
    def g(n):return np.asarray(P[n]["gradient_Ha_per_bohr"])
    def en(n):return P[n]["E_Ha"]
    def force(label,i,h):return (g(f"{label}{i}p")-g(f"{label}{i}m"))/(2*h)
    def curvature(key,center):return ((en(key+"p")-en(center))+(en(key+"m")-en(center)))/SE**2
    F=np.column_stack([force("f",i,H) for i in range(6)])
    H0=F@Y.T
    FH=np.column_stack([force("h",i,HF) for i in range(3)])
    opt=V.T@(H0+H0.T)/2@V
    scalar=np.diag([curvature(f"e{i}","scalar0") for i in range(3)])
    for i,j in ((0,1),(0,2),(1,2)):
        scalar[i,j]=scalar[j,i]=curvature(f"e{i}{j}","scalar0")-.5*(scalar[i,i]+scalar[j,j])
    refined=np.asarray([curvature(f"r{i}","refined0") for i in range(3)])
    shift_k=curvature("s","scalar_shift"); base_k=float(u@opt@u)
    a=lambda x:float(np.max(abs(x)))
    vals={"raw_reciprocity_Ha_per_bohr2":(a(H0-H0.T),"reciprocity"),
          "raw_translation_Ha_per_bohr2":(a(H0@T),"raw_translation"),
          "step_column_change_Ha_per_bohr2":(a(FH-F[:,3:]),"force_step"),
          "independent_optical_Ha_per_bohr2":(a(scalar-opt),"rks_optical"),
          "refined_axial_Ha_per_bohr2":(a(refined-opt.diagonal()),"refined_mesh"),
          "shifted_optical_Ha_per_bohr2":(abs(shift_k-base_k),"origin_optical"),
          "center_energy_Ha":(max(abs(en("native0")-en("scalar0")),abs(en("native_shift")-en("scalar_shift"))),"center_energy"),
          "shifted_center_energy_Ha":(abs(en("scalar0")-en("scalar_shift")),"origin_center_energy"),
          "native_stationarity_Ha_per_bohr":(max(a(g("native0")),a(g("native_shift"))),"stationarity")}
    checks={k:v for k,(v,name) in vals.items()}
    for k,(v,name) in vals.items():ck(v<=LIMITS[name],f"{k}={v:.12g} exceeds declared {LIMITS[name]:.12g}")
    return {"ok":True,"schema":RESULT,"task":t,"model":METHOD,"raw_force_constant_matrix_Ha_per_bohr2":H0.tolist(),
          "raw_translation_block_Ha_per_bohr2":(T.T@H0@T).tolist(),
          "raw_force_constant_columns_in_translation_relative_basis":F.tolist(),
          "three_half_step_optical_columns_Ha_per_bohr2":FH.tolist(),
          "scalar_RKS_optical_block_Ha_per_bohr2":scalar.tolist(),"refined_scalar_axial_curvatures_Ha_per_bohr2":refined.tolist(),
          "translated_direct_mixed_optical_curvature_Ha_per_bohr2":shift_k,"base_force_mixed_optical_curvature_Ha_per_bohr2":base_k,
          "off_grid_origin_shift_bohr":shift.tolist(),"optical_modes":_modes(H0,t["mass_amu"],checks),
          "controls":checks,"limits":dict(LIMITS),"native_gradient_step_bohr":H,"half_step_bohr":HF,"scalar_step_bohr":SE,
          "signed_backend_receipt":worker,"scope":{"fixed_lattice_vectors":True,"electronic_point":"Gamma only",
          "nuclear_q":"Gamma of the supplied two-atom repeat, folded if the supplied repeat is nonprimitive",
          "raw_acoustic_residual":"reported, not corrected","rotation_projection":"none: this is a fixed crystal, not a molecule",
          "limits":"finite Gamma-only model, not dispersion, LO-TO splitting, a full stability test, or an experimental frequency"}}


def solve(t,observe=None):
    import numpy as np
    t=normalize(t);e=Engine(t)
    *_,plan=spec(t)
    points={};roots={}
    for n,x,m,analytic,seed in plan:
        if seed=="shifted_native0":
            roots[seed]=(e.cell(x,m)[0],roots["native0"][1])
        try:p,q=e.point(x,m,analytic,roots[seed] if seed else None)
        except PBCError as ex:raise PBCError(ex.code,f"{n}: {ex}") from None
        points[n]=p
        if n in ("native0","scalar0","refined0","scalar_shift"):roots[n]=q
        if observe is not None:observe(n,p)
        if n in ("native0","native_shift"):
            gg=float(np.max(abs(np.asarray(p["gradient_Ha_per_bohr"]))))
            ck(gg<=LIMITS["stationarity"],f"{n} is not within fixed-cell stationary force guard: {gg:.12g}")
    return dict(points=points,tables=e.tables,version=C.PYSCF_VERSION,task_sha256=C._digest(t))


def _worker(inp,out):
    try:r=dict(ok=True,data=solve(C._read_json(inp)))
    except PBCError as e:r=dict(ok=False,error=dict(code=e.code,message=str(e)[:450]))
    except (ImportError,ModuleNotFoundError):r=dict(ok=False,error=dict(code="E_ENGINE_MISSING",message="required stock periodic PySCF gradient/backend unavailable"))
    except (ValueError,RuntimeError,OSError,ArithmeticError,TypeError,IndexError,MemoryError) as e:
        r=dict(ok=False,error=dict(code="E_COMPUTE",message=f"periodic Gamma derivative backend failed ({type(e).__name__})"))
    with Path(out).open("xb") as f:f.write(C._canonical(r))
    return 0 if r["ok"] else 1


def run(task,*,pyscf_python=None,timeout=650):
    from .standalone_backend import pyscf_executable
    ck(sys.platform.startswith("linux") and type(timeout) in (int,float) and 1<=timeout<=900,
       "Gamma phonons require Linux CPU and 1–900 second timeout","E_USAGE")
    try:t=normalize(C._read_json(task) if isinstance(task,(str,os.PathLike)) else task)
    except (OSError,ValueError,TypeError) as e:
        if isinstance(e,PBCError):raise
        raise PBCError("E_INPUT","cannot read bounded Gamma phonon task") from None
    try:py=pyscf_executable(pyscf_python)
    except (ValueError,OSError,TypeError):raise PBCError("E_ENGINE_MISSING","cannot use selected pinned CPU backend") from None
    with tempfile.TemporaryDirectory(prefix="molviz-gamma-phonon-") as d:
        P=Path(d);a=P/"input.json";b=P/"output.json";c=P/"pyscf_config.py"
        a.write_bytes(C._canonical(t));c.write_text("# pinned PySCF\n",encoding="ascii")
        ev=dict(PATH=os.environ.get("PATH",os.defpath),HOME=d,TMPDIR=d,PYSCF_TMPDIR=d,PYSCF_CONFIG_FILE=str(c),
                OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",NUMEXPR_NUM_THREADS="1")
        try:z=subprocess.run([py,"-IB",str(Path(__file__).resolve()),"_worker",str(a),str(b)],cwd=d,env=ev,capture_output=True,timeout=timeout)
        except (ValueError,OSError):raise PBCError("E_ENGINE_MISSING","cannot launch pinned periodic CPU backend") from None
        except subprocess.TimeoutExpired:raise PBCError("E_TIMEOUT","periodic Gamma derivative backend exceeded time limit") from None
        ck(b.exists() and b.stat().st_size<=C.MAX_BYTES,"missing/oversized Gamma derivative receipt","E_COMPUTE")
        try:r=C._read_json(b)
        except (OSError,ValueError):raise PBCError("E_COMPUTE","invalid signed derivative backend receipt") from None
        ck(type(r) is dict and (set(r) in ({"ok","data"},{"ok","error"})),"invalid signed derivative backend envelope","E_COMPUTE")
        if r.get("ok") is True and z.returncode==0:
            try:return derive(t,r["data"])
            except PBCError:raise
            except (ValueError,RuntimeError,ArithmeticError,TypeError,IndexError,KeyError):raise PBCError("E_COMPUTE","malformed signed derivative payload") from None
        e=r.get("error")
        ck(r.get("ok") is False and z.returncode!=0 and type(e) is dict and e.get("code") in
           ("E_INPUT","E_USAGE","E_NOCONV","E_COMPUTE","E_ENGINE_MISSING") and type(e.get("message")) is str,
           "invalid Gamma force-constant backend error","E_COMPUTE")
        raise PBCError(e["code"],e["message"])


if __name__=="__main__":
    if len(sys.argv)!=4 or sys.argv[1]!="_worker":sys.exit(2)
    sys.exit(_worker(sys.argv[2],sys.argv[3]))
