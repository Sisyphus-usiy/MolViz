"""Stable pure semilocal adiabatic UKS/TDDFT real below-first-pole electric response."""
from __future__ import annotations
import hashlib
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
if not __package__:
    sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from molviz import uks_static_alpha as STK, uhf_static_alpha as st
from molviz.dynamic_alpha import _read,_json,_keys,_finite,_vector,_digest,ERR_CODES

INPUT="molviz.uks-tdks-dynamic-polarizability-task/1"
OUTPUT="molviz.uks-tdks-dynamic-polarizability-result/1"
METHOD="real-collinear semilocal UKS / full spin-conserving adiabatic TDDFT"
MAX_RATIO=.75
XCS,GRID,UHFAlphaError,require,counts=STK.XCS,STK.GRID,STK.UHFAlphaError,STK.require,STK.counts
LIBXC_PIN,MODULE_PINS=STK.LIBXC_PIN,STK.MODULE_PINS
PIN,BOHR_A,MIN_EIG,MAX_COND=STK.PIN,STK.BOHR_A,STK.MIN_EIG,STK.MAX_COND

def static_task(t):
    return dict(schema=STK.INPUT,**{k:t[k] for k in ("atoms","basis","charge","multiplicity","xc","grid")})

def normalize(t):
    require(_keys(t,("schema","basis","charge","multiplicity","atoms","xc","grid","photon_energies_hartree"))
            and t["schema"]==INPUT,"expected spin-coupled semilocal dynamic UKS task","E_USAGE")
    z=t["photon_energies_hartree"]
    require(type(z) is list and 1<=len(z)<=8 and all(_finite(x) and 0<=x<=1 for x in z)
            and all(b>a for a,b in zip(z,z[1:])),"need 1–8 increasing real nonnegative energies capped at 1 Ha","E_USAGE")
    return dict(STK.normalize(static_task(t)),schema=INPUT,photon_energies_hartree=[float(x) if x else 0. for x in z])

def header(t):
    return dict(STK.header(static_task(t)),schema=OUTPUT,method=METHOD,task_sha256=_digest(t),
                max_fraction_of_first_pole=MAX_RATIO,
                response="real clamped-nuclei static-kernel TDDFT below first positive pole; no absorption")

def verify(t,v):
    h=header(t); d=h["rotations"]
    require(_keys(v,(*h,"same_reference_static","frequency_poles_ha","coupled_dipole_projections","static_spectral_max_error",
          "first_pole_hartree","mode_eigen_residual","dynamic_native_action_error","tensors","model_probe"))
          and all(_json(v[k])==_json(q) for k,q in h.items()),"invalid dynamic UKS model identifier")
    s=STK.verify(static_task(t),v["same_reference_static"]);a=s["orbital_bounds"]["Hartree_xc"];b=s["orbital_bounds"]["imag_semilocal"]
    p=v["frequency_poles_ha"]; R=v["coupled_dipole_projections"]
    near=lambda a,b:math.isclose(a,b,rel_tol=1e-9,abs_tol=1e-9)
    require(_vector(p,d) and p==sorted(p) and p[0]>=MIN_EIG*(1-1e-7) and _finite(v["first_pole_hartree"])
            and near(v["first_pole_hartree"],p[0])
            and p[0]>=math.sqrt(a[0]*b[0])*(1-1e-7) and p[-1]<=math.sqrt(a[1]*b[1])*(1+1e-7)
            and type(R) is list and len(R)==d and all(_vector(row,3) for row in R),"invalid complete real TDDFT poles")
    require(all(_finite(v[k]) and 0<=v[k]<=2e-7 for k in ("static_spectral_max_error","mode_eigen_residual","dynamic_native_action_error"))
            and v["static_spectral_max_error"]<=1e-8 and v["mode_eigen_residual"]<=1e-8,"TDDFT residue, eigen or native action closure failed")
    def mat(q):return type(q) is list and len(q)==3 and all(_vector(x,3) for x in q)
    def expr(w,i,j):
        return 2*math.fsum(x[i]*x[j]/((e-w)*(e+w)) for x,e in zip(R,p))
    require(all(near(s["coupled"]["alpha_au"][i][j],expr(0.,i,j)) for i in range(3) for j in range(3)),
            "spectral calculation does not reduce to static UKS")
    ws=t["photon_energies_hartree"]; rows=v["tensors"]
    require(type(rows) is list and len(rows)==len(ws),"invalid frequency response sample count")
    for w,z in zip(ws,rows):
        require(_keys(z,("photon_energy_hartree","alpha_au","isotropic_au","direct_solver_residual"))
                and _finite(z["photon_energy_hartree"]) and z["photon_energy_hartree"]==w and w<=MAX_RATIO*p[0]
                and mat(z["alpha_au"]) and _finite(z["isotropic_au"])
                and _finite(z["direct_solver_residual"]) and 0<=z["direct_solver_residual"]<=1e-8,
                "malformed or nonqualified dynamical sample")
        q=z["alpha_au"]
        for i in range(3):
            for j in range(3):require(near(q[i][j],expr(w,i,j)),"dynamic tensor not reconstructed from stable mode residues")
        require(near(z["isotropic_au"],math.fsum(q[i][i] for i in range(3))/3),"dynamic tensor trace mismatch")
    r=v["model_probe"]
    require(_keys(r,("energy_hartree","coupled_au","Hartree_only_au","TDA_au","alt_lowest_poles_ha")) and _vector(r["alt_lowest_poles_ha"],2)
            and _finite(r["energy_hartree"]) and 0<r["energy_hartree"]<=.5*min(p[0],*r["alt_lowest_poles_ha"])
            and all(mat(r[k]) for k in ("coupled_au","Hartree_only_au","TDA_au")),"unstable separate model control")
    require(all(near(r["coupled_au"][i][j],expr(r["energy_hartree"],i,j)) for i in range(3) for j in range(3)),"probe is not the full coupled response")
    return v

def solve(t):
    import numpy as np,pyscf
    from scipy import linalg
    from pyscf import dft,gto,lib,scf
    from pyscf.dft import numint,gen_grid,libxc,uks,radi
    from pyscf.scf import _response_functions
    ms=(libxc,numint,uks,gen_grid,_response_functions,scf.hf,scf.uhf)
    require(pyscf.__version__==PIN and libxc.__version__==LIBXC_PIN and all(hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest()==p for m,p in zip(ms,MODULE_PINS)),
            "requires pinned PySCF 2.15.1 stock UKS and LibXC 7.1.2 CPU sources","E_ENGINE_MISSING")
    lib.num_threads(1); n,ne,spin,a,b,d=counts(t);ab=[a,b];ds=[k*(n-k) for k in ab]
    xc,typ,nv=XCS[t["xc"]]
    mol=gto.M(atom=[(q["symbol"],np.asarray(q["position_angstrom"])/BOHR_A) for q in t["atoms"]],
              unit="Bohr",basis=t["basis"],charge=0,spin=spin,cart=False,symmetry=False,parse_arg=False,verbose=0,max_memory=330)
    require(mol.nao_nr()==n and mol.nelec==(a,b) and not mol.ecp and not mol.pseudo,"backend changed all-electron spin model")
    mf=uks.UKS(mol);mf.xc=xc;mf.nlc=0;mf.small_rho_cutoff=0.;mf._numint.libxc=libxc
    require(not libxc.is_hybrid_xc(mf.xc) and not mf.do_nlc() and libxc.xc_type(mf.xc)==typ,"not requested pure semilocal XC")
    grd=mf.grids;grd.atom_grid=GRID[t["grid"]];grd.prune=None;grd.radi_method=radi.treutler_ahlrichs
    grd.radii_adjust=radi.treutler_atomic_radii_adjust;grd.becke_scheme=gen_grid.original_becke;grd.build(with_non0tab=True)
    def stamp():return hashlib.sha256(np.asarray(grd.coords,dtype="<f8").tobytes()+np.asarray(grd.weights,dtype="<f8").tobytes()).hexdigest()
    gd=stamp();N=len(grd.weights)
    require(0<N<=36000 and np.isfinite(grd.coords).all() and np.isfinite(grd.weights).all(),"unsupported grid size or shape")
    mf.chkfile=None;mf.conv_tol=1e-13;mf.conv_tol_grad=1e-9;mf.max_cycle=140;mf.diis_space=12
    E=float(mf.kernel());require(mf.converged and stamp()==gd,"UKS SCF did not reach a fixed-grid stationary branch","E_NOCONV")
    C=np.asarray(mf.mo_coeff); occ=np.asarray(mf.mo_occ);e=np.asarray(mf.mo_energy)
    require(np.isrealobj(C) and C.shape==(2,n,n) and all(np.array_equal(u,np.arange(n)<k) for u,k in zip(occ,ab)),
            "not an integer real-Aufbau UKS branch","E_NOCONV")
    ma=lambda q:float(np.max(abs(q),initial=0))
    D=mf.make_rdm1();F=mf.get_fock(dm=D);S=mf.get_ovlp();lo=float(linalg.eigvalsh(S)[0])
    ro=max(max(ma(c.T@S@c-np.eye(n)),ma(c.T@f@c-np.diag(ee))) for c,f,ee in zip(C,F,e));ss=float(mf.spin_square()[0])
    require(lo>=1e-6 and ro<=1e-7 and -1e-6<=ss-spin*(spin+2)/4<=.2,"unqualified spin KS determinant","E_NOCONV")
    Co=[c[:,:k] for c,k in zip(C,ab)];Cv=[c[:,k:] for c,k in zip(C,ab)]
    gaps=np.concatenate([(ee[k:,None]-ee[None,:k]).ravel() for ee,k in zip(e,ab)])
    require(gaps.min()>=1e-5,"canonical KS gap too small","E_NOCONV")
    cen=mol.atom_coords().mean(axis=0)
    with mol.with_common_orig(cen): r=mol.intor("int1e_r",comp=3)
    with mol.with_common_orig(cen+np.array([-.4,.3,.2])):r2=mol.intor("int1e_r",comp=3)
    proj=lambda z:np.concatenate([np.einsum("pa,kpq,qi->aik",v,z,o,optimize=True).reshape(-1,3) for v,o in zip(Cv,Co)])
    B=proj(r);origin=ma(B-proj(r2));ni=mf._numint
    xcM=np.zeros((d,d));dens=np.zeros(2); Ex=0.; chunk=512
    for start in range(0,N,chunk):
        q=grd.coords[start:start+chunk]; w=grd.weights[start:start+chunk]
        ao=ni.eval_ao(mol,q,deriv=nv>1);ao0=ao if nv==1 else ao[0]
        p=np.array([ni.eval_rho(mol,ao,dm,xctype=typ,hermi=1) for dm in D])
        e0,_,f0,_=ni.eval_xc_eff(xc,p,deriv=2,xctype=typ,spin=1)
        require(f0.shape==(2,nv,2,nv,len(w)) and np.isfinite(f0).all(),"singular LibXC spin kernel grid block","E_NOCONV")
        rho=p if nv==1 else p[:,0,:];dens+=rho@w;Ex+=float(e0@(w*rho.sum(axis=0)))
        U=[]
        for v,o in zip(Cv,Co):
            V=ao0@v; O=ao0@o
            z=[(V[:,:,None]*O[:,None,:]).reshape(len(w),-1)]
            if nv>1:
                for dd in ao[1:4]:
                    z.append(((dd@v)[:,:,None]*O[:,None,:]+V[:,:,None]*(dd@o)[:,None,:]).reshape(len(w),-1))
            U.append(2*np.stack(z,axis=0))
        for i in range(2):
            s=slice(0,ds[0]) if i==0 else slice(ds[0],d)
            for j in range(2):
                ss0=slice(0,ds[0]) if j==0 else slice(ds[0],d)
                Z=np.einsum("xyp,ypb,p->xpb",f0[i,:,j,:,:],U[j],w,optimize=True)
                xcM[s,ss0]+=.5*(U[i].reshape(-1,ds[i]).T@Z.reshape(-1,ds[j]))
    ec=float(abs(Ex-mf.scf_summary["exc"]))
    require(ec<=1e-7 and ma(dens-ab)<.02,"XC energies or spin density counts disagree at locked grid")
    Eri=mol.intor("int2e",aosym="s1").reshape((n,)*4)
    pairs=[]; spns=[]
    jM=np.diag(gaps)
    for k in (0,1):
        for v in Cv[k].T:
            for o in Co[k].T:
                p0=np.outer(v,o); dm=p0+p0.T
                j=np.einsum("pqrs,rs->pq",Eri,dm)
                jM[:,len(pairs)]+=np.concatenate([(v.T@j@o).ravel() for v,o in zip(Cv,Co)])
                pairs.append(dm);spns.append(k)
    full=jM+xcM
    ax=max(ma(full-full.T),ma(xcM-xcM.T),ma(jM-jM.T))
    bounds={}
    for k,M in (("Hartree_xc",full),("Hartree_only",jM),("imag_semilocal",np.diag(gaps))):
        g=linalg.eigvalsh((M+M.T)/2); bounds[k]=g[[0,-1]].tolist()
        require(g[0]>=MIN_EIG and g[-1]<=MAX_COND*g[0],"unstable spin-conserving UKS Hessian: "+k,"E_NOCONV")
    def electric(M):
        X=linalg.solve((M+M.T)/2,B,assume_a="pos")
        z=2*B.T@X;rr=ma(M@X-B);require(rr<=1e-8,"unqualified coupled electric linear solve","E_NOCONV")
        return dict(alpha_au=z.tolist(),isotropic_au=float(np.trace(z)/3),orbital_response=X.tolist(),residual=rr)
    allx=electric(full);jonly=electric(jM);X=np.array(allx["orbital_response"])
    # A-B = diag(gaps): an imaginary antisymmetric transition density has
    # identically zero real-space density and gradient, hence no J or semilocal f_xc.
    g=np.sqrt(gaps); Mt=(full+full.T)/2
    G=g[:,None]*Mt*g[None,:]
    es,V=linalg.eigh((G+G.T)/2)
    require(es[0]>0 and es[0]>=MIN_EIG**2*(1-1e-7),"nonpositive or excessively soft semilocal TDDFT mode","E_NOCONV")
    poles=np.sqrt(es); R=V.T@(g[:,None]*B)
    eigen_error=ma(G@V-V*es);require(eigen_error<=1e-8,"positive mode eigenanalysis failed","E_NOCONV")
    def s_response(w):
        return 2*(R.T@(R/((poles-w)*(poles+w))[:,None]))
    static_error=ma(s_response(0.)-allx["alpha_au"])
    require(static_error<=1e-8,"dynamic spectral representation fails the UKS static limit","E_NOCONV")
    def direct(w,M):
        H=(M+M.T)/2-np.diag(w*w/gaps)
        y=linalg.solve(H,B,assume_a="pos");r=ma(H@y-B);return r,2*B.T@y,y
    Ts=[]
    for w in t["photon_energies_hartree"]:
        require(w<=MAX_RATIO*poles[0],"frequency %.8g Ha above 75%% of first stable TDDFT pole %.8g Ha"%(w,poles[0]),"E_USAGE")
        rr,z,_=direct(w,Mt)
        require(rr<=1e-8 and ma(z-s_response(w))<=1e-8,"direct and modal dynamic response disagree","E_NOCONV")
        Ts.append(dict(photon_energy_hartree=w,alpha_au=z.tolist(),isotropic_au=float(np.trace(z)/3),direct_solver_residual=rr))
    A=(Mt+np.diag(gaps))/2
    jlo=float(np.sqrt(linalg.eigvalsh(g[:,None]*((jM+jM.T)/2)*g[None,:])[0]))
    ta,U=linalg.eigh(A);q0=.45*min(poles[0],jlo,ta[0])
    require(q0>0,"nonpositive control frequency","E_NOCONV")
    _,Yc,Xp=direct(q0,Mt);_,Yj,_=direct(q0,jM)
    Btda=U.T@B
    Yt=2*(Btda.T@(Btda*(ta/(ta*ta-q0*q0))[:,None]))
    def action(Y):
        dp=np.zeros((2,3,n,n))
        for k,(i,Dm) in enumerate(zip(spns,pairs)):dp[i]+=Y[k,:,None,None]*Dm
        resp=mf.gen_response(hermi=1,with_j=True,with_nlc=False)(dp)
        pv=np.concatenate([np.einsum("pa,kpq,qi->aik",v,z,o,optimize=True).reshape(-1,3) for v,z,o in zip(Cv,resp,Co)])
        return ma(pv-(full-np.diag(gaps))@Y)
    residual=action(X); dyn_resid=action(Xp)
    require(ax<=1e-8 and origin<=1e-8 and max(residual,dyn_resid)<=2e-7 and stamp()==gd,"native UKS grid action disagrees with response","E_NOCONV")
    gridproof=dict(grid_sha256=gd,point_count=N,rho_integrals=dens.tolist(),xc_energy_hartree=Ex,xc_energy_closure=ec,
                   quadrature_gates="fixed membership and weights, no density pruning; all finite")
    pf=dict(xc_hessian_max=ma(xcM),opposite_spin_xc_max=ma(xcM[:ds[0],ds[0]:]),
            grid_field_response_residual=residual,origin_error=origin,max_asymmetry=ax)
    ss0=static_task(t)
    anchor=STK.verify(ss0,dict(STK.header(ss0),S2_KS=ss,energy_ha=E,ao_min_overlap=lo,minimum_gap_ha=float(gaps.min()),stationarity_residual=ro,
         grid_proof=gridproof,kernel_proof=pf,orbital_bounds=bounds,rhs_position_mo=B.tolist(),coupled=allx,
         Hartree_only_at_same_UKS_reference=jonly,xc_tensor_change_au=(np.asarray(allx["alpha_au"])-jonly["alpha_au"]).tolist()))
    return verify(t,dict(header(t),same_reference_static=anchor,frequency_poles_ha=poles.tolist(),coupled_dipole_projections=R.tolist(),
          static_spectral_max_error=static_error,first_pole_hartree=float(poles[0]),mode_eigen_residual=eigen_error,dynamic_native_action_error=dyn_resid,tensors=Ts,
          model_probe=dict(energy_hartree=float(q0),coupled_au=Yc.tolist(),Hartree_only_au=Yj.tolist(),TDA_au=Yt.tolist(),
                           alt_lowest_poles_ha=[jlo,float(ta[0])])))


def worker(ipath, opath):
    try:
        value = solve(normalize(_read(ipath, 32*1024)))
        env = dict(ok=True, data=value)
    except UHFAlphaError as exc:
        env = dict(ok=False, error=dict(code=exc.code, message=str(exc)[:450]))
    except ImportError:
        env = dict(ok=False, error=dict(code="E_ENGINE_MISSING", message="pinned numerical CPU backend unavailable"))
    except (ValueError, OSError, ArithmeticError, RuntimeError, IndexError, TypeError, MemoryError) as exc:
        env = dict(ok=False, error=dict(code="E_COMPUTE", message=("UHF worker refused: "+type(exc).__name__)[:450]))
    Path(opath).write_bytes(_json(env))
    return 0 if env["ok"] else 1


def run(task, *, pyscf_python=None, timeout=120):
    from .standalone_backend import pyscf_executable
    require(sys.platform.startswith("linux") and _finite(timeout) and 1 <= timeout <= 180,
            "UKS dynamic electric response is Linux CPU only, timeout 1–180 s", "E_USAGE")
    try:
        spec = normalize(_read(task, 32*1024) if isinstance(task, (str, os.PathLike)) else task)
    except UHFAlphaError:
        raise
    except (OSError, ValueError, TypeError, RecursionError) as exc:
        raise UHFAlphaError("E_INPUT", str(exc)[:450]) from None
    try:
        py = pyscf_executable(pyscf_python)
    except (OSError, TypeError, ValueError):
        raise UHFAlphaError("E_ENGINE_MISSING", "cannot execute selected PySCF backend") from None
    with tempfile.TemporaryDirectory(prefix="molviz-uks-dynamic-polarizability-") as work:
        root = Path(work)
        inp, out, conf = (root/x for x in ("request.json", "result.json", "pyscf_config.py"))
        inp.write_bytes(_json(spec))
        conf.write_text("# stock PySCF", encoding="ascii")
        env = dict(PATH=os.environ.get("PATH", os.defpath), HOME=work, TMPDIR=work, PYSCF_TMPDIR=work,
                   PYSCF_CONFIG_FILE=str(conf), OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                   MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")
        try:
            p = subprocess.run([py, "-I", "-B", str(Path(__file__).resolve()), "--worker",
                                str(inp), str(out)], env=env, cwd=work, timeout=timeout,
                               stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except subprocess.TimeoutExpired:
            raise UHFAlphaError("E_TIMEOUT", "UKS dynamic electric response worker timed out") from None
        except OSError:
            raise UHFAlphaError("E_ENGINE_MISSING", "cannot launch PySCF backend") from None
        try:
            r = _read(out, 128*1024, private=True)
            if p.returncode == 0 and _keys(r, ("ok", "data")) and r["ok"] is True:
                return verify(spec, r["data"])
            require(p.returncode == 1 and _keys(r, ("ok", "error")) and r["ok"] is False
                    and _keys(r["error"], ("code", "message")) and r["error"]["code"] in ERR_CODES
                    and type(r["error"]["message"]) is str and 0 < len(r["error"]["message"]) <= 450,
                    "uncommitted or malformed UHF result")
            raise UHFAlphaError(r["error"]["code"], r["error"]["message"])
        except UHFAlphaError:
            raise
        except (OSError, ValueError, TypeError, ArithmeticError, RecursionError, IndexError):
            raise UHFAlphaError("E_COMPUTE", "UKS response receipt failed validation") from None


if __name__ == "__main__":
    if len(sys.argv) != 4 or sys.argv[1] != "--worker":
        raise SystemExit("use the molviz uks-dynamic-polarizability command")
    raise SystemExit(worker(sys.argv[2], sys.argv[3]))
