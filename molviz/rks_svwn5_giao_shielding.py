"""Stable density-only all-electron SVWN5 molecular London-orbital shielding."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

TASK="molviz.rks-svwn5-giao-shielding-task/1"
RESULT="molviz.rks-svwn5-giao-shielding-result/1"
FUNC="SVWN5"
XC="LDA_X,LDA_C_VWN"
GRID="Q75-L302"
ENGINE="PySCF 2.15.1 / LibXC 7.1.2"
GAP=1.e-4
FLOOR=1.e-7
GRID_DEFAULT=(75,302)
REFINE=(95,434)
SIGNS="matrix rows external B, columns nuclear moment; B_eff=(I-sigma^T)B"
PROTOCOL="density-only RKS odd magnetic channel with explicit London XC potential; no current functional"
# The finite-basis nuclear operator and input/parser/worker utilities are shared
# with RHF; no RHF SCF, Fock response, curvature or shield-result routine is used.
_SPEC=importlib.util.spec_from_file_location("_nuclear_giao_integrals",Path(__file__).with_name("rhf_giao_shielding.py"))
_SHARED=importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_SHARED)
ShieldingError=_SHARED.ShieldingError
fail=_SHARED.fail
sha=_SHARED._fingerprint

def _normalize(task):
    if isinstance(task,(str,Path)):
        try:
            with Path(task).open("rb") as f:d=f.read(32769)
            if len(d)>32768:fail("RKS shielding task exceeds 32 KiB","E_INPUT")
            task=json.loads(d)
        except (ValueError,OSError,RecursionError) as e:
            raise ShieldingError("E_INPUT",f"cannot read shielding task: {e}") from None
    if not isinstance(task,dict) or task.get("schema")!=TASK:
        fail("wrong density-only RKS shielding task schema", "E_INPUT")
    if task.get("method","RKS")!="RKS" or task.get("functional",FUNC)!=FUNC or task.get("grid",GRID)!=GRID or task.get("gauge","GIAO")!="GIAO":
        fail("only density-only RKS SVWN5 and Q75-L302 London/GIAO are supported","E_USAGE")
    q={a:b for a,b in task.items() if a not in ("functional","grid")}
    q.update(method="RHF",schema=_SHARED.TASK)
    v=_SHARED._task(q) # common atoms, basis, closed-shell charge and 1-based nucleus scope
    return dict(v,schema=TASK,method="RKS",functional=FUNC,grid=GRID)

def _api():
    np,gto,scf,lib,nist=_SHARED._backend()
    try:
        from pyscf import dft
        from pyscf.dft import radi,gen_grid,libxc
    except ImportError as e:
        fail(f"RKS density-functional backend unavailable: {e}","E_ENGINE_MISSING")
    if libxc.__version__!="7.1.2" or libxc.xc_type(XC)!="LDA" or tuple(libxc.parse_xc(XC)[1])!=((1,1.),(7,1.)):
        fail("installed LibXC does not match exact Slater + VWN V density-only functional","E_ENGINE_MISSING")
    return np,gto,dft,radi,gen_grid,nist

def _max(np,v):
    return float(np.max(np.abs(v)))

def _ks_and_grid(t,np,gto,dft,radi,gen_grid,grid,common_origin):
    z=[a[0] for a in t["atoms"]]
    X=np.asarray([a[1:] for a in t["atoms"]])
    if t["units"]=="angstrom":X=X/_SHARED.BOHR_TO_ANG
    ds=np.linalg.norm(X[:,None,:]-X[None,:,:],axis=2)
    if len(X)>1 and (np.min(ds[np.triu_indices(len(X),1)])<.45 or np.max(ds)>45.):
        fail("coincident/clashing nuclei or out-of-scope separated cluster","E_INPUT")
    try:
        mol=gto.M(atom=list(zip(z,X)),basis=t["basis"],unit="bohr",charge=0,spin=0,cart=False,
                  symmetry=False,max_memory=270,verbose=0)
    except (RuntimeError,ValueError,TypeError) as e:
        raise ShieldingError("E_INPUT",f"cannot build requested spherical all-electron basis: {e}") from None
    nb=mol.nao_nr()
    if mol.has_ecp() or mol.cart or nb>_SHARED.CAP_AO:
        fail("requested sphere/ECP/AO size outside supported density-only RKS scope","E_USAGE")
    if nb<=mol.nelectron//2:fail("empty occupied–virtual response basis","E_USAGE")
    if common_origin is not None:mol.set_common_origin(common_origin)
    S0=mol.intor("int1e_ovlp")
    se=np.linalg.eigvalsh(S0)
    if not np.isfinite(se).all() or se[0]<FLOOR or se[-1]/se[0]>1.e7:fail("overlap too ill-conditioned for RKS shielding")
    mf=dft.RKS(mol,xc=XC);mf.nlc=0;mf.small_rho_cutoff=0.;mf.chkfile=None
    mf.conv_tol=3.e-13;mf.conv_tol_grad=2.e-9;mf.max_cycle=120
    g=mf.grids;g.atom_grid=grid;g.prune=None
    g.radi_method=radi.treutler_ahlrichs;g.radii_adjust=radi.treutler_atomic_radii_adjust;g.becke_scheme=gen_grid.original_becke
    g.build(with_non0tab=True)
    fp=grid_hash(np,g)
    E=float(mf.kernel())
    if not mf.converged or not np.isfinite(E) or np.iscomplexobj(mf.mo_coeff) or grid_hash(np,g)!=fp:
        fail("fixed-grid real RKS has not converged or silently changed the grid")
    no=mol.nelectron//2;occ=mf.mo_occ
    if not np.all(occ[:no]==2) or not np.all(occ[no:]==0):
        fail("RKS occupations not strictly neutral closed shell")
    r=float(np.linalg.norm(mf.get_grad(mf.mo_coeff,occ)))
    if not np.isfinite(r) or r>8.e-8:fail("true RKS occupied–virtual stationarity residual too large")
    _,_,stable_i,stable_e=mf.stability(internal=True,external=True,return_status=True,tol=1.e-8)
    if not (stable_i and stable_e):fail("stock RKS real internal/external or imaginary orbital instability")
    return mol,mf,E,r,fp,float(se[0])

def grid_hash(np,g):
    return hashlib.sha256(np.asarray(g.coords,dtype="<f8").tobytes()+np.asarray(g.weights,dtype="<f8").tobytes()).hexdigest()

def _core(np,mol,D):
    # Explicit London phase derivatives of kinetic+nuclear one-electron
    # operators and two-electron Hartree, with no HF exchange term.
    S=-mol.intor("int1e_igovlp",comp=3)
    I=mol.intor("int2e_ig1",comp=3,aosym="s1")
    J=-np.einsum("xpqrs,sr->xpq",I,D,optimize=True)
    del I
    H=-.5*mol.intor("int1e_giao_irjxp",comp=3)
    H-=mol.intor("int1e_ignuc",comp=3)
    H-=mol.intor("int1e_igkin",comp=3)
    return H+J,S,_max(np,J)

def _xc_grid(np,mol,mf,D):
    n=mol.nao_nr()
    g=mf.grids;Z=g.coords;const=mol.atom_coords()[[j for j,*_ in mol.ao_labels(fmt=False)]]
    diff=const[None,:,:]-const[:,None,:] # bra index first; R_nu-R_mu
    Q=np.zeros((n,n,3));V0=np.zeros((n,n));fd=np.zeros((2,3,n,n))
    # Pair phases are unchanged by subtracting a common phase from all AOs.
    # Bound the signed test's maximum pair angular excursion in real space
    # before looking at any integral or result. Keep the same audit tolerances.
    centered=const-const.mean(axis=0)
    phase_span=.5*float(np.max(np.linalg.norm(diff,axis=2)))*float(np.max(np.linalg.norm(Z,axis=1)))
    step=min(.0008,.002/max(1.,phase_span))
    phase_cancel=0.
    for o in range(0,len(Z),2048):
        zz=Z[o:o+2048];wt=g.weights[o:o+2048]
        phi=mol.eval_gto("GTOval_sph",zz)
        dens=np.einsum("pi,ij,pj->p",phi,D,phi,optimize=True)
        if not np.isfinite(dens).all() or min(dens,default=0.) < -1.e-10:fail("negative or nonfinite closed-shell grid density")
        v=mf._numint.eval_xc(XC,np.maximum(dens,0),spin=0,deriv=1)[1][0]
        w=wt*v
        V0+=phi.T@(w[:,None]*phi)
        Q+=np.einsum("pi,pj,pk,p->ijk",phi,phi,zz,w,optimize=True)
        gam=-.5*np.cross(centered[None,:,:],zz[:,None,:]).transpose(2,0,1)
        dphase=gam*phi[None,:,:]
        nb=np.einsum("pi,ij,xpj->xp",phi,D,dphase,optimize=True)
        na=np.einsum("xpi,ij,pj->xp",dphase,D,phi,optimize=True)
        phase_cancel=max(phase_cancel,_max(np,nb-na))
        for j,h in enumerate((step,step/2.)):
            for b in range(3):
                A=phi*np.exp(1j*h*gam[b]); B=phi*np.exp(-1j*h*gam[b])
                fp=A.conj().T@(w[:,None]*A);fm=B.conj().T@(w[:,None]*B)
                fd[j,b]+=(fp-fm).imag/(2*h)
    # Product analytic kernel comes from independently assembled real
    # Cartesian moments; signed explicit complex London orbitals audit its sign.
    V=-.5*np.cross(diff,Q).transpose(2,0,1)
    rich=(4.*fd[1]-fd[0])/3.
    ext=_max(np,V-rich); fine=_max(np,V-fd[1])
    stock=mf.get_veff(dm=D)-mf.get_j(dm=D)
    ground=_max(np,stock-V0)
    if not np.isfinite(V).all() or ext>3.e-8 or fine>1.e-5 or not math.isfinite(ext) or not math.isfinite(fine):
        fail("signed complex London phase check failed for the explicit local XC term")
    if not math.isfinite(ground) or ground>2.e-8 or not math.isfinite(phase_cancel) or phase_cancel>2.e-9:
        fail("fixed-grid local XC operator or pointwise explicit magnetic density did not close")
    return V,phase_cancel,ext,fine,ground,step,phase_span*step

def solve(task,*,_grid=None,_omit_explicit_vxc=False,_common_origin=None):
    t=_normalize(task);np,gto,dft,radi,gen_grid,nist=_api()
    gg=GRID_DEFAULT if _grid is None else _grid
    if gg not in (GRID_DEFAULT,REFINE):fail("unqualified quadrature","E_USAGE")
    mol,k,E,g0,gridfp,omin=_ks_and_grid(t,np,gto,dft,radi,gen_grid,gg,_common_origin)
    D=k.make_rdm1();e=k.mo_energy;C=k.mo_coeff;no=mol.nelectron//2;O=C[:,:no];Q=C[:,no:]
    H,S,Jmax=_core(np,mol,D)
    with mol.with_common_origin((3.16,-1.8,.913)):
        Ho,So,_=_core(np,mol,D)
    origin=max(_max(np,Ho-H),_max(np,So-S))
    if not math.isfinite(origin) or origin>2.e-9:fail("raw London integrals depend on arbitrary same-geometry common-origin slot")
    V,ph,fg,fine,ground,step,span=_xc_grid(np,mol,k,D)
    ablated=bool(_omit_explicit_vxc)
    F=H if ablated else H+V
    ska=max(_max(np,F+F.transpose(0,2,1)),_max(np,S+S.transpose(0,2,1)))
    if not math.isfinite(ska) or ska>4.e-10:fail("raw real magnetic Fock/overlap representations not skew")
    s=np.einsum("xpq,pa,qi->xai",S,C,O,optimize=True)
    f=np.einsum("xpq,pa,qi->xai",F,C,O,optimize=True)
    gaps=e[no:,None]-e[None,:no]
    if not np.isfinite(gaps).all() or np.min(gaps)<=GAP or np.max(gaps)/np.min(gaps)>1.e7:
        fail("density-only RKS odd magnetic orbital gap/conditioning refusal")
    u=np.zeros_like(s)
    u[:,:no,:]=-.5*s[:,:no,:]
    u[:,no:,:]=-(f[:,no:,:]-s[:,no:,:]*e[:no])/gaps[None,:,:]
    L=2.*np.einsum("pa,xai,qi->xpq",C,u,O,optimize=True)
    D1=L-L.transpose(0,2,1)
    er=mol.intor("int2e",aosym="s1")
    J1=np.einsum("pqrs,xsr->xpq",er,D1,optimize=True)
    rho1=0.
    for i in range(0,len(k.grids.coords),2048):
        a=mol.eval_gto("GTOval_sph",k.grids.coords[i:i+2048])
        rho1=max(rho1,_max(np,np.einsum("pi,xij,pj->xp",a,D1,a,optimize=True)))
    sta=_max(np,np.einsum("xpq,pa,qi->xai",F+J1,Q,O,optimize=True)-s[:,no:,:]*e[:no]+gaps[None,:,:]*u[:,no:,:])
    orth=_max(np,u[:,:no,:]-u[:,:no,:].transpose(0,2,1)+s[:,:no,:])
    if any(not math.isfinite(a) for a in (rho1,sta,orth)) or rho1>2.e-9 or sta>2.e-9 or orth>4.e-10 or _max(np,J1)>2.e-9:
        fail("density-only odd magnetic channel, first-order metric or recontracted AO stationarity did not close")
    scale=float(nist.ALPHA**2*1e6)
    T=_SHARED.calculate_tensors(np,mol,D,D1,[a-1 for a in t["nuclei"]],scale)
    out=[]
    for a,A in zip(t["nuclei"],T):
        S0=(A+A.T)*.5
        out.append(dict(atom_index=a,element=t["atoms"][a-1][0],tensor_ppm=A.tolist(),
                        isotropic_ppm=float(np.trace(A)/3.),symmetric_principal_values_ppm=np.linalg.eigvalsh(S0).tolist(),
                        antisymmetric_frobenius_norm_ppm=float(np.linalg.norm((A-A.T)*.5))))
    return dict(schema=RESULT,ok=True,method="all-electron density-only RKS",functional=FUNC,libxc_ids=[1,7],gauge="GIAO",basis=t["basis"],
                basis_coordinates="real spherical",grid=(GRID if gg==GRID_DEFAULT else "PRIVATE_Q95-L434"),
                xc_response=(PROTOCOL if not ablated else "PRIVATE_EXPLICIT_XC_ABLATION"),tensor_axes=["external_magnetic_field","nuclear_magnetic_dipole"],
                tensor_axis_order="xyz",sign_convention=SIGNS,unit="ppm absolute shielding (not chemical shift)",source_task_sha256=sha(t),
                solution_frame="input Cartesian",conversion_ppm_per_au_program=scale,nuclei=out,
                reference=dict(engine=ENGINE,nao=int(mol.nao_nr()),nocc=int(no),nvir=int(mol.nao_nr()-no),
                    E_Ha=E,orbital_gradient_L2=g0,AO_min_overlap_eig=omin,grid_size=int(len(k.grids.weights)),grid_sha256=gridfp),
                certificate=dict(stock_RKS_internal_and_external_stable=True,minimum_gap_Ha=float(gaps.min()),
                    magnetic_condition=float(gaps.max()/gaps.min()),explicit_london_hartree_max=Jmax,
                    explicit_london_xc_max=_max(np,V),signed_London_grid_Richardson_max=fg,
                    signed_London_field_step_au=step,signed_London_phase_span_bound_rad=span,signed_fine_grid_derivative_max=fine,
                    static_xc_matrix_via_reference_quadrature_max=ground,AO_phase_pointwise_density_response_max=ph,
                    orbital_pointwise_density_response_max=rho1,induced_Hartree_recontracted_max=_max(np,J1),
                    odd_channel_stationarity_recontracted_max=sta,occupied_metric_response_max=orth,
                    raw_London_common_origin_slot_difference_max=origin,raw_magnetic_skew_residual_max=ska))


def verify(t,r):
    def chk(c,d):
        if not c:fail(d,"E_COMPUTE")
    def n(v):return type(v) in (int,float) and math.isfinite(v)
    def det(a):
        return (a[0][0]*(a[1][1]*a[2][2]-a[1][2]*a[2][1])-a[0][1]*(a[1][0]*a[2][2]-a[1][2]*a[2][0])
               +a[0][2]*(a[1][0]*a[2][1]-a[1][1]*a[2][0]))
    try:
        chk(type(r) is dict and r["ok"] is True and r["schema"]==RESULT and r["method"]=="all-electron density-only RKS"
            and r["functional"]==FUNC and r["libxc_ids"]==[1,7] and r["gauge"]=="GIAO"
            and r["basis"]==t["basis"] and r["basis_coordinates"]=="real spherical" and r["grid"]==GRID
            and r["xc_response"]==PROTOCOL and r["tensor_axes"]==["external_magnetic_field","nuclear_magnetic_dipole"]
            and r["tensor_axis_order"]=="xyz" and r["sign_convention"]==SIGNS and r["solution_frame"]=="input Cartesian"
            and r["source_task_sha256"]==sha(t) and r["unit"]=="ppm absolute shielding (not chemical shift)"
            and n(r["conversion_ppm_per_au_program"]) and abs(r["conversion_ppm_per_au_program"]-53.251354478344666)<1.e-9,
            "receipt did not prove exact density-only SVWN5 scope, GIAO gauge, field/nuclear axes and input coordinates")
        q=r["reference"];c=r["certificate"]
        chk(q["engine"]==ENGINE and type(q["nao"]) is int and 0<q["nao"]<=_SHARED.CAP_AO
            and type(q["nocc"]) is int and q["nocc"]==sum(_SHARED.ELEMENTS[a[0]] for a in t["atoms"])//2
            and type(q["nvir"]) is int and q["nvir"]>=1 and q["nocc"]+q["nvir"]==q["nao"]
            and type(q["grid_size"]) is int and 0<q["grid_size"]<=12*75*302+100
            and type(q["grid_sha256"]) is str and len(q["grid_sha256"])==64 and all(x in "0123456789abcdef" for x in q["grid_sha256"])
            and n(q["E_Ha"]) and q["E_Ha"]<0 and n(q["orbital_gradient_L2"]) and 0<=q["orbital_gradient_L2"]<=8.e-8
            and n(q["AO_min_overlap_eig"]) and FLOOR<=q["AO_min_overlap_eig"],
            "unverified RKS grid, orbital stationarity or backend")
        chk(c["stock_RKS_internal_and_external_stable"] is True and n(c["minimum_gap_Ha"]) and c["minimum_gap_Ha"]>GAP,
            "unverified RKS orbital stability or gap")
        caps={"magnetic_condition":1.e7,"explicit_london_hartree_max":1.e12,"explicit_london_xc_max":1.e12,
              "signed_London_grid_Richardson_max":3.e-8,"signed_London_field_step_au":8.e-4,
              "signed_London_phase_span_bound_rad":.002+3.e-15,"signed_fine_grid_derivative_max":1.e-5,
              "static_xc_matrix_via_reference_quadrature_max":2.e-8,"AO_phase_pointwise_density_response_max":2.e-9,
              "orbital_pointwise_density_response_max":2.e-9,"induced_Hartree_recontracted_max":2.e-9,
              "odd_channel_stationarity_recontracted_max":2.e-9,"occupied_metric_response_max":4.e-10,
              "raw_London_common_origin_slot_difference_max":2.e-9,"raw_magnetic_skew_residual_max":4.e-10}
        for x,cap in caps.items():chk(n(c[x]) and 0<=c[x]<=cap,"unverified signed XC, zero-density or magnetic stationarity receipt")
        chk(c["signed_London_field_step_au"]>0.,"signed London diagnostic has zero field")
        L=r["nuclei"]
        chk(type(L) is list and len(L)==len(t["nuclei"]),"invalid number of selected nuclei")
        for a,row in zip(t["nuclei"],L):
            chk(type(row["atom_index"]) is int and row["atom_index"]==a and row["element"]==t["atoms"][a-1][0],
                "nucleus order or identity not committed")
            y=row["tensor_ppm"];p=row["symmetric_principal_values_ppm"];i0=row["isotropic_ppm"];az=row["antisymmetric_frobenius_norm_ppm"]
            chk(type(y) is list and len(y)==3 and all(type(v) is list and len(v)==3 and all(n(z) and abs(z)<1.e6 for z in v) for v in y),
                "invalid full signed tensor")
            s=[[(y[i][j]+y[j][i])/2 for j in range(3)] for i in range(3)]
            tr=sum(y[i][i] for i in range(3))
            chk(n(i0) and abs(tr-3*i0)<1.e-8 and type(p) is list and len(p)==3 and all(n(u) for u in p) and p==sorted(p),
                "invalid isotropic or symmetric principal values")
            chk(math.isclose(tr,sum(p),rel_tol=1.e-10,abs_tol=1.e-8)
                and math.isclose(sum(x*x for u in s for x in u),sum(u*u for u in p),rel_tol=1.e-9,abs_tol=1.e-8)
                and math.isclose(det(s),math.prod(p),rel_tol=1.e-9,abs_tol=1.e-6),
                "reported principal values or trace disagree with symmetric tensor")
            chk(n(az) and abs(az-math.sqrt(sum(((y[i][j]-y[j][i])/2)**2 for i in range(3) for j in range(3))))<1.e-8,
                "nonphysical antisymmetric component receipt")
    except (TypeError,ValueError,ArithmeticError,IndexError,KeyError):
        raise ShieldingError("E_COMPUTE","malformed density-only shielding receipt") from None
    return r


def _worker(inp,out):
    try:
        x=solve(inp);r=dict(ok=True,data=x)
    except ShieldingError as e:
        r=dict(ok=False,error=dict(code=e.code,message=str(e)[:400]))
    except (ValueError,RuntimeError,OSError,ArithmeticError,MemoryError,TypeError,IndexError):
        r=dict(ok=False,error=dict(code="E_COMPUTE",message="density-only shielding worker exception"))
    with Path(out).open("xb") as f:f.write(_SHARED._encode(r))
    return 0 if r["ok"] else 1


def run(task,*,pyscf_python=None,timeout=120):
    from .standalone_backend import pyscf_executable
    if not sys.platform.startswith("linux") or type(timeout) not in (int,float) or not math.isfinite(timeout) or not 1<=timeout<=300:
        fail("RKS shielding is bounded to Linux CPU, timeout 1–300 s","E_USAGE")
    t=_normalize(task)
    try:py=pyscf_executable(pyscf_python)
    except (ValueError,OSError,TypeError):
        raise ShieldingError("E_ENGINE_MISSING","cannot use selected numerical CPU backend") from None
    with tempfile.TemporaryDirectory(prefix="molviz-rks-svwn5-giao-") as d:
        P=Path(d);f=P/"request.json";r=P/"returned.json";conf=P/"pyscf_config.py"
        f.write_bytes(_SHARED._encode(t));conf.write_text("# stock pinned PySCF\n",encoding="ascii")
        env=dict(PATH=os.environ.get("PATH",os.defpath),HOME=d,TMPDIR=d,PYSCF_TMPDIR=d,PYSCF_CONFIG_FILE=str(conf),
            OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",NUMEXPR_NUM_THREADS="1")
        try:
            p=subprocess.run([py,"-I","-B",str(Path(__file__).resolve()),"--worker",str(f),str(r)],
                             env=env,timeout=timeout,cwd=d,stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        except subprocess.TimeoutExpired:raise ShieldingError("E_TIMEOUT","density-only shielding backend timed out") from None
        except OSError:raise ShieldingError("E_ENGINE_MISSING","cannot launch numeric PySCF backend") from None
        try:
            with r.open("rb") as v:b=v.read(65537)
            if len(b)>65536:fail("oversized density-only shielding receipt","E_COMPUTE")
            x=json.loads(b)
            if p.returncode==0 and set(x)=={"ok","data"} and x["ok"] is True:return verify(t,x["data"])
            if p.returncode==1 and set(x)=={"ok","error"} and x["ok"] is False and set(x["error"])=={"code","message"}:
                a=x["error"]
                if a["code"] in ("E_USAGE","E_INPUT","E_ENGINE_MISSING","E_NOCONV","E_COMPUTE") and type(a["message"]) is str and 0<len(a["message"])<=400:
                    raise ShieldingError(a["code"],a["message"])
            fail("not a committed shielding result from the selected backend","E_COMPUTE")
        except (OSError,ValueError,TypeError,KeyError,RecursionError):
            raise ShieldingError("E_COMPUTE","malformed density-only shielding backend receipt") from None


if __name__=="__main__":
    if len(sys.argv)!=4 or sys.argv[1]!="--worker":raise SystemExit(2)
    raise SystemExit(_worker(sys.argv[2],sys.argv[3]))
