"""Static first electric hyperpolarizability of open-shell SVWN UKS with genuine spin kxc."""
from __future__ import annotations
import hashlib
import itertools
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

INPUT="molviz.uks-svwn-static-first-hyperpolarizability-task/1"
OUTPUT="molviz.uks-svwn-static-first-hyperpolarizability-result/1"
METHOD="real-collinear SVWN UKS / analytic static cubic energy via spin fxc and kxc"
XD_SHA="260a15764987548c07e5d2fe7933cc5eb949092f8bf7dd808162ba41dbde9da3"
XCS,GRID,UHFAlphaError,require,counts=STK.XCS,STK.GRID,STK.UHFAlphaError,STK.require,STK.counts
LIBXC_PIN,MODULE_PINS=STK.LIBXC_PIN,STK.MODULE_PINS
PIN,BOHR_A,MIN_EIG,MAX_COND=STK.PIN,STK.BOHR_A,STK.MIN_EIG,STK.MAX_COND
TERMS=("stationary_fock","hartree","external_field","xc_fxc","xc_kxc")
DIR=((1,0,0),(0,1,0),(0,0,1),(1,1,0),(1,-1,0),(1,0,1),(1,0,-1),(0,1,1),(0,1,-1),(1,1,1))

def static_task(t):
    return dict(schema=STK.INPUT,**{k:t[k] for k in ("atoms","basis","multiplicity","charge","xc","grid")})

def normalize(t):
    require(_keys(t,("schema","atoms","basis","multiplicity","charge","xc","grid")) and t["schema"]==INPUT
            and t["xc"]=="SVWN","only pure SVWN LDA with explicit verified spin third derivatives is supported","E_USAGE")
    return dict(STK.normalize(static_task(t)),schema=INPUT)

def header(t):
    return dict(STK.header(static_task(t)),schema=OUTPUT,method=METHOD,task_sha256=_digest(t),units="e^3 a0^3 / Eh^2",
                sign_convention="beta[i,j,k] = -d^3E/dF_i dF_j dF_k",third_order_backend_source_sha=XD_SHA)

def verify(t,o):
    h=header(t)
    k=("same_reference_static","beta_au","beta_contributions","opposite_spin_fxc_beta_au","mixed_spin_kxc_beta_au","directional_checks","native_order_proof")
    require(_keys(o,(*h,*k)) and all(_json(o[q])==_json(v) for q,v in h.items()),"wrong method/task/energy convention")
    STK.verify(static_task(t),o[k[0]])
    T=o[k[1]]; con=o[k[2]]
    def mat(x):
        return type(x) is list and len(x)==3 and all(type(q) is list and len(q)==3 and all(_vector(y,3) for y in q) for q in x)
    near=lambda a,b:math.isclose(a,b,rel_tol=2e-9,abs_tol=1e-8)
    require(_keys(con,TERMS) and all(mat(x) for x in (T,o[k[3]],o[k[4]],*con.values())),"malformed UKS cubic tensors")
    ind=list(itertools.product(range(3),repeat=3))
    def look(x,a):i,j,k=a; return x[i][j][k]
    for a in ind:
        i,j,l=a
        require(near(look(T,a),math.fsum(look(con[z],a) for z in TERMS)),"UKS beta does not sum its analytic contributions")
        for X in (T,o[k[3]],o[k[4]],*con.values()):
            require(near(X[i][j][l],X[j][i][l]) and near(X[i][j][l],X[i][l][j]),"cubic derivative violates stationary permutation symmetry")
        require(abs(look(con[TERMS[0]],a))<=1e-7*(1+sum(abs(look(con[z],a)) for z in TERMS[1:])),
                "nonstationary cubic Fock remainder")
    ds=o[k[5]]
    require(type(ds) is list and len(ds)==len(DIR),"need ten independent directional receipt samples")
    for n,r in zip(DIR,ds):
        require(_keys(r,("field_Q","total_beta_contraction","fxc_beta_contraction","kxc_beta_contraction"))
                and _json(r["field_Q"])==_json(list(n)),"invalid directional check")
        for z,X in zip(("total_beta_contraction","fxc_beta_contraction","kxc_beta_contraction"),(T,con["xc_fxc"],con["xc_kxc"])):
            require(_finite(r[z]) and near(r[z],math.fsum(look(X,a)*n[a[0]]*n[a[1]]*n[a[2]] for a in ind)),
                    "directional nonlinear spin-XC response disagrees")
    s=o[k[6]]
    require(_keys(s,("third_order_grid_blocks","second_derivative_consistency","kxc_permutation_residual","spin_channel_count","xc_hessian_max"))
            and type(s["third_order_grid_blocks"]) is int and s["third_order_grid_blocks"]>0 and s["spin_channel_count"]==2
            and _finite(s["second_derivative_consistency"]) and 0<=s["second_derivative_consistency"]<=1e-9
            and _finite(s["kxc_permutation_residual"]) and 0<=s["kxc_permutation_residual"]<=1e-9 and _finite(s["xc_hessian_max"]) and s["xc_hessian_max"]>0,
            "LibXC third-order evaluation not certified")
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
    dp=np.zeros((2,3,n,n))
    for k,(i,Dm) in enumerate(zip(spns,pairs)): dp[i]+=X[k,:,None,None]*Dm
    resp=mf.gen_response(hermi=1,with_j=True,with_nlc=False)(dp)
    pv=np.concatenate([np.einsum("pa,kpq,qi->aik",v,z,o,optimize=True).reshape(-1,3)
                       for v,z,o in zip(Cv,resp,Co)])
    residual=ma(pv-(full-np.diag(gaps))@X)
    require(ax<=1e-8 and origin<=1e-8 and residual<=2e-7 and stamp()==gd,"native UKS grid response action disagrees","E_NOCONV")
    gridproof=dict(grid_sha256=gd,point_count=N,rho_integrals=dens.tolist(),xc_energy_hartree=Ex,xc_energy_closure=ec,
                   quadrature_gates="fixed membership and weights, no density pruning; all finite")
    w=dict(xc_hessian_max=ma(xcM),opposite_spin_xc_max=ma(xcM[:ds[0],ds[0]:]),
           grid_field_response_residual=residual,origin_error=origin,max_asymmetry=ax)
    from pyscf.dft import xc_deriv
    require(hashlib.sha256(Path(xc_deriv.__file__).read_bytes()).hexdigest()==XD_SHA,"pinned third-order XC transformer required","E_ENGINE_MISSING")
    require(libxc.max_deriv_order(xc)>=3,"SVWN backend lacks a full third derivative","E_ENGINE_MISSING")
    ss0=static_task(t)
    anchor=STK.verify(ss0,dict(STK.header(ss0),S2_KS=ss,energy_ha=E,ao_min_overlap=lo,minimum_gap_ha=float(gaps.min()),stationarity_residual=ro,
              grid_proof=gridproof,kernel_proof=w,orbital_bounds=bounds,rhs_position_mo=B.tolist(),coupled=allx,
              Hartree_only_at_same_UKS_reference=jonly,xc_tensor_change_au=(np.asarray(allx["alpha_au"])-jonly["alpha_au"]).tolist()))
    # Static alpha produced the positive solve; physical field rotation has opposite sign.
    X=-np.asarray(allx["orbital_response"])
    K=np.zeros((3,2,n,n));idx=0
    for band,k in enumerate(ab):
        l=ds[band]; z=X[idx:idx+l].T.reshape(3,n-k,k)
        K[:,band,k:,:k]=z;K[:,band,:k,k:]=-z.transpose(0,2,1);idx+=l
    O0=np.asarray([np.diag(np.arange(n)<k).astype(float) for k in ab])
    def bracket(a,b):return a@b-b@a
    def to_ao(q):return C@q@C.transpose(0,2,1)
    X0=np.asarray([bracket(k,O0) for k in K])
    B1=np.asarray([to_ao(z) for z in X0])
    O2=np.asarray([[(bracket(K[i],X0[j])+bracket(K[j],X0[i]))/2 for j in range(3)] for i in range(3)])
    B2=np.asarray([[to_ao(z) for z in row] for row in O2])
    def tr(r,d):
        return float(np.einsum("sij,sji->",r,d)) if r.ndim==3 else float(np.einsum("ij,sji->",r,d))
    J2=np.asarray([[np.einsum("pqrs,rs->pq",Eri,y.sum(axis=0)) for y in z] for z in B2])
    arr={k:np.empty((3,3,3)) for k in TERMS}
    for i,j,k in itertools.combinations_with_replacement(range(3),3):
        inds=((i,j,k),(i,k,j),(j,i,k),(j,k,i),(k,i,j),(k,j,i))
        o3=sum(bracket(K[a],bracket(K[b],X0[c])) for a,b,c in inds)/6
        vals=[-tr(F,to_ao(o3)),-math.fsum((tr(J2[j,k],B1[i]),tr(J2[i,k],B1[j]),tr(J2[i,j],B1[k]))),
              -math.fsum((tr(r[i],B2[j,k]),tr(r[j],B2[i,k]),tr(r[k],B2[i,j])))]
        for a in set(inds):
            for term,v in zip(TERMS[:3],vals):arr[term][a]=v
    aF=np.zeros((3,3,3));aK=np.zeros((3,3,3));aFM=np.zeros((3,3,3));aKM=np.zeros((3,3,3))
    dcheck=np.zeros((len(DIR),2)); dd=np.asarray(DIR); drift=0.; perms=0.; nb=0
    for i in range(0,N,256):
        ge=grd.coords[i:i+256]; w0=grd.weights[i:i+256]; ao=ni.eval_ao(mol,ge,deriv=0); nb+=1
        rho=np.asarray([ni.eval_rho(mol,ao,z,xctype="LDA",hermi=1) for z in D])
        _,_,ff,kk=ni.eval_xc_eff(xc,rho,deriv=3,xctype="LDA",spin=1)
        ff2=ni.eval_xc_eff(xc,rho,deriv=2,xctype="LDA",spin=1)[2]
        require(ff.shape==(2,1,2,1,len(w0)) and kk.shape==(2,1,2,1,2,1,len(w0))
                and np.isfinite(ff).all() and np.isfinite(kk).all(),"nonfinite spin third-order XC derivative","E_NOCONV")
        ff=ff[:,0,:,0,:];kk=kk[:,0,:,0,:,0,:]
        drift=max(drift,ma(ff-ff2[:,0,:,0,:]))
        vmax=max(1.,ma(kk));perms=max(perms,ma(kk-kk.transpose(1,0,2,3))/vmax,ma(kk-kk.transpose(0,2,1,3))/vmax)
        rho1=np.einsum("pi,asij,pj->asp",ao,B1,ao,optimize=True)
        rho2=np.einsum("pi,absij,pj->absp",ao,B2,ao,optimize=True)
        fM=ff.copy(); fM[0,0]=0; fM[1,1]=0
        kM=kk.copy(); kM[0,0,0]=0; kM[1,1,1]=0
        def termf(f):return np.einsum("isp,stp,jktp,p->ijk",rho1,f,rho2,w0,optimize=True)
        def termk(k):return np.einsum("isp,jtp,kup,stup,p->ijk",rho1,rho1,rho1,k,w0,optimize=True)
        aF+=termf(ff);aFM+=termf(fM);aK+=termk(kk);aKM+=termk(kM)
        rho1d=np.einsum("qi,isp->qsp",dd,rho1);rho2d=np.einsum("qi,qj,ijsp->qsp",dd,dd,rho2)
        dcheck[:,0]-=3*np.einsum("qsp,stp,qtp,p->q",rho1d,ff,rho2d,w0,optimize=True)
        dcheck[:,1]-=np.einsum("qsp,qtp,qup,stup,p->q",rho1d,rho1d,rho1d,kk,w0,optimize=True)
    require(drift<=1e-9 and perms<=1e-9 and stamp()==gd,"third derivative inconsistent with same fixed spin grid","E_NOCONV")
    symf=lambda U:-(U+U.transpose(1,0,2)+U.transpose(1,2,0))
    def symk(U):
        return -sum(U.transpose(v) for v in itertools.permutations(range(3)))/6
    arr["xc_fxc"]=symf(aF);arr["xc_kxc"]=symk(aK);Beta=sum(arr.values())
    ev=[]
    for i,v in enumerate(DIR):
        check=np.einsum("x,y,z,xyz->",v,v,v,sum(arr[q] for q in TERMS[:3]))
        ev.append(dict(field_Q=list(v),total_beta_contraction=float(check+sum(dcheck[i])),
                       fxc_beta_contraction=float(dcheck[i,0]),kxc_beta_contraction=float(dcheck[i,1])))
    return verify(t,dict(header(t),same_reference_static=anchor,beta_au=Beta.tolist(),beta_contributions={k:x.tolist() for k,x in arr.items()},
                opposite_spin_fxc_beta_au=symf(aFM).tolist(),mixed_spin_kxc_beta_au=symk(aKM).tolist(),directional_checks=ev,
                native_order_proof=dict(third_order_grid_blocks=nb,second_derivative_consistency=drift,kxc_permutation_residual=perms,
                                        spin_channel_count=2,xc_hessian_max=ma(xcM))))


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
            "UKS static beta response is Linux CPU only, timeout 1–180 s", "E_USAGE")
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
    with tempfile.TemporaryDirectory(prefix="molviz-uks-static-hyperpolarizability-") as work:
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
            raise UHFAlphaError("E_TIMEOUT", "UKS static beta response worker timed out") from None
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
        raise SystemExit("use the molviz uks-static-hyperpolarizability command")
    raise SystemExit(worker(sys.argv[2], sys.argv[3]))
