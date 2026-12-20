"""Gas open-shell UKS static electric response with explicit semilocal spin XC Hessian."""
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
from molviz import uhf_static_alpha as st
from molviz.dynamic_alpha import _read,_json,_keys,_finite,_vector,_digest,ERR_CODES

INPUT="molviz.uks-semilocal-static-polarizability-task/1"
OUTPUT="molviz.uks-semilocal-static-polarizability-result/1"
METHOD="all-electron real-collinear spin UKS / analytic Hartree plus semilocal spin XC orbital response"
XCS={"SVWN":("lda,vwn","LDA",1),"PBE":("pbe,pbe","GGA",4)}
GRID={"R35-L110":(35,110),"R45-L194":(45,194)}
UHFAlphaError,require,counts=st.UHFAlphaError,st.require,st.counts
PIN,BOHR_A,MIN_EIG,MAX_COND=st.PIN,st.BOHR_A,st.MIN_EIG,st.MAX_COND
LIBXC_PIN="7.1.2"
MODULE_PINS=(
"2433cad151b6f10f0682a22c34476b9cb3a7e3747724b4f00cf647a9305629b1",
"495e90f0b88260bac1c2bd47601edd06d83fe3d1afb9d077488ce048839beb29",
"bd7c2c35bcc6ebf26b4e96b6651ba997ab57f56b9f0adda9e93ba594731f808f",
"98e2f5549e0d81529cd5001f08e4773aceaa67049848f9cde6208625dccd4d51",
"e107dd58965fd1d182414339c95cd33f0e2d4e23d6e8e63aa08b0c301f395edb",
st.HF_SHA,st.UHF_SHA)

def normalize(t):
    require(_keys(t,("schema","basis","charge","multiplicity","atoms","xc","grid")) and t["schema"]==INPUT
        and type(t["charge"]) is int and t["charge"]==0 and type(t["xc"]) is str and t["xc"] in XCS
        and type(t["grid"]) is str and t["grid"] in GRID,
        "expected neutral open-shell UKS SVWN or PBE and named fixed grid","E_USAGE")
    v=st.normalize(dict(schema=st.INPUT,**{n:t[n] for n in ("basis","charge","multiplicity","atoms")}))
    n,_,_,a,b,d=counts(v)
    require(len(v["atoms"])<=4 and 0<b<a<n,"requires both occupied and virtual orbitals in each spin, at most four centres","E_USAGE")
    return dict(v,schema=INPUT,xc=t["xc"],grid=t["grid"])

def header(t):
    xc,family,nvar=XCS[t["xc"]]
    return dict(st.header(t),schema=OUTPUT,method=METHOD,xc=t["xc"],libxc=LIBXC_PIN,explicit_functional=xc,xc_family=family,
                density_cartesian_variables_per_spin=nvar,grid=t["grid"],quadrature_profile=list(GRID[t["grid"]]),
                grid_definition="unpruned Treutler-Ahlrichs radial / Lebedev angular / original Becke / Treutler radii adjustment",
                spin_diagnostic="S2 of the Kohn-Sham determinant, not a correlated spin observable")

def verify(t,o):
    h=header(t);d=h["rotations"]
    ks=("S2_KS","energy_ha","ao_min_overlap","minimum_gap_ha","stationarity_residual","grid_proof","kernel_proof","orbital_bounds",
        "rhs_position_mo","coupled","Hartree_only_at_same_UKS_reference","xc_tensor_change_au")
    require(_keys(o,(*h,*ks)) and all(_json(o[k])==_json(v) for k,v in h.items()),"wrong UKS task/functional/grid")
    require(all(_finite(o[k]) for k in ks[:5]) and o["ao_min_overlap"]>=1e-6 and o["minimum_gap_ha"]>=1e-5
            and 0<=o["stationarity_residual"]<=1e-7 and -1e-6<=o["S2_KS"]-h["spin_target_s2"]<=.2,
            "nonregular canonical UKS branch")
    gp=o["grid_proof"];gkeys=("grid_sha256","point_count","rho_integrals","xc_energy_hartree","xc_energy_closure","quadrature_gates")
    require(_keys(gp,gkeys) and type(gp["grid_sha256"]) is str and len(gp["grid_sha256"])==64 and set(gp["grid_sha256"])<=set("0123456789abcdef")
            and type(gp["point_count"]) is int and 0<gp["point_count"]<=36000 and _vector(gp["rho_integrals"],2)
            and max(abs(i-j) for i,j in zip(gp["rho_integrals"],h["spin_electrons"]))<.02
            and _finite(gp["xc_energy_hartree"]) and _finite(gp["xc_energy_closure"]) and 0<=gp["xc_energy_closure"]<=1e-7
            and gp["quadrature_gates"]=="fixed membership and weights, no density pruning; all finite",
            "fixed UKS XC quadrature not evidenced")
    op=o["orbital_bounds"];require(_keys(op,("Hartree_xc","Hartree_only","imag_semilocal")) and all(_vector(w,2)
       and MIN_EIG<=w[0]<=w[1]<=MAX_COND*w[0] for w in op.values()),"unstable or singular spin-conserving orbitals")
    q=o["kernel_proof"]
    require(_keys(q,("xc_hessian_max","opposite_spin_xc_max","grid_field_response_residual","origin_error","max_asymmetry"))
            and all(_finite(v) and v>=0 for v in q.values()) and q["xc_hessian_max"]>=q["opposite_spin_xc_max"]>0
            and q["grid_field_response_residual"]<=2e-7 and max(q["origin_error"],q["max_asymmetry"])<=1e-8,
            "missing cross-spin XC, asymmetric or unverified response")
    B=o["rhs_position_mo"]
    matrix=lambda X,m:type(X) is list and len(X)==m and all(_vector(v,3) for v in X)
    require(matrix(B,d) and matrix(o[ks[-1]],3),"invalid spin-orbital response evidence")
    near=lambda a,b:math.isclose(a,b,rel_tol=1e-9,abs_tol=2e-9)
    for k in ks[9:11]:
        r=o[k]; require(_keys(r,("alpha_au","isotropic_au","orbital_response","residual")) and matrix(r["alpha_au"],3)
              and matrix(r["orbital_response"],d) and _finite(r["residual"]) and 0<=r["residual"]<=1e-8
              and _finite(r["isotropic_au"]),"malformed reported polarizability")
        A=r["alpha_au"]
        for i in range(3):
            for j in range(3):
                require(near(A[i][j],A[j][i]) and near(A[i][j],2*math.fsum(a[i]*b[j] for a,b in zip(B,r["orbital_response"]))),
                        "UKS electric response tensor does not reconstruct")
        require(near(r["isotropic_au"],math.fsum(A[i][i] for i in range(3))/3),"trace mismatch")
    require(all(near(o[ks[-1]][i][j],o[ks[9]]["alpha_au"][i][j]-o[ks[10]]["alpha_au"][i][j])
           for i in range(3) for j in range(3)),"XC effect is inconsistent")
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
    return verify(t,dict(header(t),S2_KS=ss,energy_ha=E,ao_min_overlap=lo,minimum_gap_ha=float(gaps.min()),stationarity_residual=ro,
           grid_proof=gridproof,kernel_proof=w,orbital_bounds=bounds,rhs_position_mo=B.tolist(),coupled=allx,
           Hartree_only_at_same_UKS_reference=jonly,xc_tensor_change_au=(np.asarray(allx["alpha_au"])-jonly["alpha_au"]).tolist()))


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
            "UKS static electric response is Linux CPU only, timeout 1–180 s", "E_USAGE")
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
    with tempfile.TemporaryDirectory(prefix="molviz-uks-static-polarizability-") as work:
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
            raise UHFAlphaError("E_TIMEOUT", "UKS static electric response worker timed out") from None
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
        raise SystemExit("use the molviz uks-static-polarizability command")
    raise SystemExit(worker(sys.argv[2], sys.argv[3]))
