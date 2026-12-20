"""Stable pure semilocal adiabatic UKS/TDDFT certified selected electric length-gauge transitions."""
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

INPUT="molviz.uks-tddft-isolated-transition-task/1"
OUTPUT="molviz.uks-tddft-isolated-transition-result/1"
METHOD="real-collinear semilocal UKS / full spin-conserving adiabatic TDDFT"
MIN_GAP_HA=2e-4
MIN_POLE=1e-4
XCS,GRID,UHFAlphaError,require,counts=STK.XCS,STK.GRID,STK.UHFAlphaError,STK.require,STK.counts
LIBXC_PIN,MODULE_PINS=STK.LIBXC_PIN,STK.MODULE_PINS
PIN,BOHR_A,MIN_EIG,MAX_COND=STK.PIN,STK.BOHR_A,STK.MIN_EIG,STK.MAX_COND

def normalize(t):
    require(_keys(t,("schema","basis","charge","multiplicity","atoms","xc","grid","roots")) and t["schema"]==INPUT,
            "expected selected isolated UKS/TDDFT transitions task","E_USAGE")
    s=STK.normalize(dict(schema=STK.INPUT,**{k:t[k] for k in ("atoms","basis","charge","multiplicity","xc","grid")}))
    k=t["roots"]; d=counts(s)[-1]
    require(type(k) is list and 1<=len(k)<=6 and all(type(i) is int and 1<=i<=min(12,d) for i in k)
            and k==sorted(set(k)),"need 1–6 increasing distinct 1-based roots within first 12 positive finite-space modes","E_USAGE")
    return dict(s,schema=INPUT,roots=k)

def header(t):
    return dict(STK.header(t),schema=OUTPUT,method=METHOD,task_sha256=_digest(t),
        units="energy in hartree; electronic transition dipoles in e a0; f dimensionless",
        gauge="electric length gauge",scope="isolated finite-model positive roots; no spin flip or continuous spectrum",
        root_order="ascending complete positive spectrum, including dark modes",
        pair_order="alpha then beta; virtual-major occupied-minor",min_neighbor_gap_ha=MIN_GAP_HA,
        transition_phase="arbitrary; largest |X| component chosen positive; dyad is phase independent")

def verify(t,o):
    h=header(t);d=h["rotations"]
    keys=("branch","quadrature","kernel","frequency_poles_ha","rpa_closure","pair_position_au","lines","subpole_closure")
    require(_keys(o,(*h,*keys)) and all(_json(o[k])==_json(v) for k,v in h.items()),"wrong transition task, model or gauge")
    br=o["branch"]; bk=("S2_KS","energy_ha","min_ao_overlap","min_ks_gap_ha","stationarity_residual")
    require(_keys(br,bk) and all(_finite(br[k]) for k in bk) and br["min_ao_overlap"]>=1e-6
            and br["min_ks_gap_ha"]>=1e-5 and 0<=br["stationarity_residual"]<=1e-7
            and -1e-6<=br["S2_KS"]-h["spin_target_s2"]<=.2,"unqualified stationary KS determinant")
    q=o["quadrature"]; gd=q.get("grid_sha256") if type(q) is dict else None
    require(_keys(q,("grid_sha256","point_count","spin_density_integrals","xc_energy_hartree","xc_quadrature_residual"))
            and type(gd) is str and len(gd)==64 and set(gd)<=set("0123456789abcdef")
            and type(q["point_count"]) is int and 0<q["point_count"]<=36000
            and _vector(q["spin_density_integrals"],2)
            and max(abs(a-b) for a,b in zip(q["spin_density_integrals"],h["spin_electrons"]))<.02
            and _finite(q["xc_energy_hartree"]) and _finite(q["xc_quadrature_residual"])
            and 0<=q["xc_quadrature_residual"]<=1e-7,"fixed atom grid or XC integral mismatch")
    k=o["kernel"]; kkeys=("hartree_xc_bounds_ha","imag_gap_bounds_ha","xc_max","opposite_spin_xc_max",
                            "hessian_asymmetry","imaginary_density_action_error")
    require(_keys(k,kkeys) and all(_vector(k[m],2) and MIN_EIG<=k[m][0]<=k[m][1]<=MAX_COND*k[m][0] for m in kkeys[:2])
            and all(_finite(k[m]) for m in kkeys[2:]) and 0<k["opposite_spin_xc_max"]<=k["xc_max"]
            and all(0<=k[m]<=1e-8 for m in kkeys[-2:]),"unstable or invalid spin-coupled KS response")
    f=o["frequency_poles_ha"]; a,b=k[kkeys[0]],k[kkeys[1]]
    require(_vector(f,d) and f==sorted(f) and f[0]>=MIN_POLE
            and f[0]>=math.sqrt(a[0]*b[0])*(1-1e-7) and f[-1]<=math.sqrt(a[1]*b[1])*(1+1e-7),
            "incomplete or invalid stable positive spectrum")
    close=o["rpa_closure"]; r=("symplectic_norm_error","symplectic_pairing_error","doubled_eigen_residual",
                                "squared_eigen_residual","origin_shift_error")
    require(_keys(close,r) and all(_finite(close[k]) and 0<=close[k]<=1e-8 for k in r),"symplectic mode or origin validation failed")
    B=o["pair_position_au"]; lines=o["lines"]
    require(type(B) is list and len(B)==d and all(_vector(v,3) for v in B)
            and type(lines) is list and len(lines)==len(t["roots"]),"invalid transition rows")
    near=lambda a,b:math.isclose(a,b,rel_tol=1e-9,abs_tol=1e-9)
    dot=lambda x,y: math.fsum(a*b for a,b in zip(x,y))
    for j,row in zip(t["roots"],lines):
        c=("root_index","excitation_energy_ha","gaps_to_neighbors_ha","X","Y","positive_norm",
           "transition_dipole_e_bohr","dipole_dyad_e2_bohr2","f_length")
        i=j-1
        require(_keys(row,c) and type(row[c[0]]) is int and row[c[0]]==j and _finite(row[c[1]]) and near(row[c[1]],f[i]),
                "mode ordinal or energy inconsistent")
        gaps=[f[i]-f[i-1] if i else None,f[i+1]-f[i] if i+1<d else None]
        out=row[c[2]]
        require(type(out) is list and len(out)==2 and all((u is None if v is None else _finite(u) and near(u,v) and v>=MIN_GAP_HA)
                for u,v in zip(out,gaps)),"returned individual mode must be isolated on both sides")
        X,Y,mu,dy=[row[v] for v in (c[3],c[4],c[6],c[7])]
        require(_vector(X,d) and _vector(Y,d) and _vector(mu,3) and type(dy) is list and len(dy)==3 and all(_vector(v,3) for v in dy)
                and _finite(row[c[5]]) and near(row[c[5]],1.) and near(dot(X,X)-dot(Y,Y),1.)
                and X[max(range(d),key=lambda i:abs(X[i]))]>0,"incorrect positive-metric normalization or phase convention")
        require(all(near(mu[i],-math.fsum(a[i]*(x+y) for a,x,y in zip(B,X,Y))) for i in range(3))
                and all(near(dy[i][j],mu[i]*mu[j]) for i in range(3) for j in range(3))
                and _finite(row[c[8]]) and row[c[8]]>=0 and near(row[c[8]],2./3.*f[i]*dot(mu,mu)),
                "the transition vector, phase-invariant dyad or oscillator strength does not reconstruct")
    for i,L in enumerate(lines):
        for j,M in enumerate(lines):
            require(near(dot(L["X"],M["X"])-dot(L["Y"],M["Y"]),float(i==j))
                    and near(dot(L["X"],M["Y"])-dot(L["Y"],M["X"]),0.),"selected modes not symplectically orthonormal")
    rs=o["subpole_closure"]; ex=(0.,.37*f[0],.63*f[0])
    require(type(rs) is list and len(rs)==len(ex),"missing full-mode dipole/resolvent cross-check")
    for w,row in zip(ex,rs):
        c=("photon_energy_ha","full_line_sum_error_au","doubled_solve_residual")
        require(_keys(row,c) and _finite(row[c[0]]) and near(w,row[c[0]])
                and all(_finite(row[k]) and 0<=row[k]<=1e-8 for k in c[1:]),"unverified dispersive/residue closure")
    return o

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
    # Whole finite rotation space, not a dipole-selected subspace. An individual
    # real rotation has δD=|v><o|+|o><v| in exactly one spin block.
    H=np.zeros((d,d));J=np.zeros_like(H)
    transitions=[(k,np.outer(v,o)) for k in range(2) for v in Cv[k].T for o in Co[k].T]
    def project(X):
        return np.concatenate([np.einsum("pa,kpq,qi->aik",v,x,o,optimize=True).reshape(-1,X.shape[1])
                               for v,x,o in zip(Cv,X,Co)])
    native=mf.gen_response(hermi=1,with_j=True,with_nlc=False)
    imaginary=mf.gen_response(hermi=2,with_j=True,with_nlc=False)
    imagerr=0.
    for start in range(0,d,8):
        b0=min(d,start+8); dp=np.zeros((2,b0-start,n,n));dq=dp.copy()
        for j,(k,vo) in enumerate(transitions[start:b0]):
            dp[k,j]=vo+vo.T;dq[k,j]=vo-vo.T
        H[:,start:b0]=project(native(dp))
        jv=mf.get_j(mol,dp.sum(axis=0),hermi=1)
        J[:,start:b0]=project(np.stack((jv,jv)))
        imagerr=max(imagerr,ma(imaginary(dq)))
    M=H+np.diag(gaps); dx=H-J
    asym=max(ma(M-M.T),ma(J-J.T),ma(dx-dx.T))
    require(np.isfinite(M).all() and max(asym,origin,imagerr)<=1e-8
            and ma(dx[:ds[0],ds[0]:])>0,"invalid spin-coupled real/imaginary kernel","E_NOCONV")
    M=(M+M.T)/2.; Q=np.diag(gaps)
    ep=linalg.eigvalsh(M);loq,hiq=float(gaps.min()),float(gaps.max())
    require(min(float(ep[0]),loq)>=MIN_EIG and max(float(ep[-1]/ep[0]),hiq/loq)<=MAX_COND,
            "singular or unstable real/imaginary spin-conserving UKS Hessian","E_NOCONV")
    # Eliminate the negative metric: D^(1/2) (A+B) D^(1/2) W = W Ω², D=A-B.
    g=np.sqrt(gaps)
    G=g[:,None]*M*g[None,:]
    lam,W=linalg.eigh((G+G.T)/2.)
    require(lam[0]>=MIN_POLE**2,"incomplete positive modes or soft/unstable UKS root","E_NOCONV")
    p=np.sqrt(lam)
    P=g[:,None]*W/np.sqrt(p); V=W*np.sqrt(p)/g[:,None]
    X=(P+V)/2.;Y=(P-V)/2.
    phase=np.where(X[np.argmax(abs(X),axis=0),np.arange(d)]>=0,1.,-1.)
    X=X*phase;Y=Y*phase
    A=(M+Q)/2.; C0=(M-Q)/2.
    L=np.block([[A,C0],[-C0,-A]])
    Z=np.vstack((X,Y))
    norm=ma(X.T@X-Y.T@Y-np.eye(d));sy=ma(X.T@Y-Y.T@X)
    dr=ma(L@Z-Z*p);sq=ma(G@W-W*lam)
    require(max(norm,sy,dr,sq)<=1e-8,"nonphysical symplectic norm, pairing or doubled eigenmode","E_NOCONV")
    mu=-(X+Y).T@B
    src=np.vstack((-B,B)); sub=[]
    for w in (0.,.37*p[0],.63*p[0]):
        M2=L-w*np.eye(2*d); x=linalg.solve(M2,src); e=ma(M2@x-src)
        direct=-B.T@(x[:d]+x[d:]); modal=2*mu.T@(mu*(p/((p-w)*(p+w)))[:,None])
        delta=ma(direct-modal)
        require(max(delta,e)<=1e-8,"full transition dyads do not close independent doubled electric solve","E_NOCONV")
        sub.append(dict(photon_energy_ha=float(w),full_line_sum_error_au=delta,doubled_solve_residual=e))
    dens=np.zeros(2);Ex=0.
    for s in range(0,N,512):
        w=grd.weights[s:s+512];ao=ni.eval_ao(mol,grd.coords[s:s+512],deriv=nv>1)
        den=np.array([ni.eval_rho(mol,ao,z,xctype=typ,hermi=1) for z in D])
        xc_energy=ni.eval_xc_eff(xc,den,deriv=0,xctype=typ,spin=1)[0]
        rho=den if nv==1 else den[:,0];dens+=rho@w;Ex+=float(xc_energy@(w*rho.sum(axis=0)))
    ec=abs(Ex-mf.scf_summary["exc"])
    require(ec<=1e-7 and ma(dens-ab)<.02 and stamp()==gd,"changed fixed grid or unverified XC spin quadrature","E_NOCONV")
    rows=[]
    for j in t["roots"]:
        i=j-1;gaps0=[float(p[i]-p[i-1]) if i else None,float(p[i+1]-p[i]) if i+1<d else None]
        require(all(g is None or g>=MIN_GAP_HA for g in gaps0),
                "root %d too near another positive TDDFT mode; individual dipole not defined robustly"%j,"E_NOCONV")
        dyad=np.outer(mu[i],mu[i])
        rows.append(dict(root_index=j,excitation_energy_ha=float(p[i]),gaps_to_neighbors_ha=gaps0,
                         X=X[:,i].tolist(),Y=Y[:,i].tolist(),positive_norm=float(X[:,i]@X[:,i]-Y[:,i]@Y[:,i]),
                         transition_dipole_e_bohr=mu[i].tolist(),dipole_dyad_e2_bohr2=dyad.tolist(),
                         f_length=float((2./3.)*p[i]*np.trace(dyad))))
    return verify(t,dict(header(t),branch=dict(S2_KS=ss,energy_ha=E,min_ao_overlap=lo,min_ks_gap_ha=loq,
                            stationarity_residual=ro),
        quadrature=dict(grid_sha256=gd,point_count=N,spin_density_integrals=dens.tolist(),
                        xc_energy_hartree=Ex,xc_quadrature_residual=float(ec)),
        kernel=dict(hartree_xc_bounds_ha=ep[[0,-1]].tolist(),imag_gap_bounds_ha=[loq,hiq],
                    xc_max=ma(dx),opposite_spin_xc_max=ma(dx[:ds[0],ds[0]:]),
                    hessian_asymmetry=asym,imaginary_density_action_error=imagerr),
        frequency_poles_ha=p.tolist(),pair_position_au=B.tolist(),lines=rows,subpole_closure=sub,
        rpa_closure=dict(symplectic_norm_error=norm,symplectic_pairing_error=sy,doubled_eigen_residual=dr,
                         squared_eigen_residual=sq,origin_shift_error=origin)))

def worker(ipath, opath):
    try:
        value = solve(normalize(_read(ipath, 32*1024)))
        env = dict(ok=True, data=value)
    except UHFAlphaError as exc:
        env = dict(ok=False, error=dict(code=exc.code, message=str(exc)[:450]))
    except ImportError:
        env = dict(ok=False, error=dict(code="E_ENGINE_MISSING", message="pinned numerical CPU backend unavailable"))
    except (ValueError, OSError, ArithmeticError, RuntimeError, IndexError, TypeError, MemoryError) as exc:
        env = dict(ok=False, error=dict(code="E_COMPUTE", message=("UKS/TDDFT transition worker refused: "+type(exc).__name__)[:450]))
    Path(opath).write_bytes(_json(env))
    return 0 if env["ok"] else 1


def run(task, *, pyscf_python=None, timeout=120):
    from .standalone_backend import pyscf_executable
    require(sys.platform.startswith("linux") and _finite(timeout) and 1 <= timeout <= 180,
            "UKS/TDDFT isolated transitions is Linux CPU only, timeout 1–180 s", "E_USAGE")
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
    with tempfile.TemporaryDirectory(prefix="molviz-uks-isolated-transitions-") as work:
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
            raise UHFAlphaError("E_TIMEOUT", "UKS/TDDFT isolated transitions worker timed out") from None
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
        raise SystemExit("use the molviz uks-isolated-transitions command")
    raise SystemExit(worker(sys.argv[2], sys.argv[3]))
