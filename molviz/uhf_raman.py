"""Bounded neutral UHF double-harmonic static Placzek Raman activities."""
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

INPUT="molviz.uhf-static-nonresonant-raman-task/1"
OUTPUT="molviz.uhf-static-nonresonant-raman-result/1"
METHOD="real-collinear UHF analytic harmonic Hessian and static spin-coupled Placzek Raman"
ACT="Angstrom^4 / amu"
DER="Angstrom^2 / sqrt(amu)"
PIN,BOHR_A,MIN_EIG,MAX_COND=st.PIN,st.BOHR_A,st.MIN_EIG,st.MAX_COND
UHFAlphaError,require,counts=st.UHFAlphaError,st.require,st.counts
STEPS=(.04,.02)
FREQ_CONV=5140.487138493369 # sqrt(Eh/(amu*a0^2))/(2*pi*c) in cm^-1
GRAD_PIN="1b277545185d0b249ade3f606b16fdba115312df4f4358684b59a8a5abf6965c"
HESS_PIN="6a3f1c5fa76724335a668a824ea6a009234dafe6a2e088de6cdf15874bd5275f"
TD_PIN="a4e81d02ca5fda2f094f46412be3227a742154a50677d51634a04e7b41e6113a"

def normalize(t):
    require(_keys(t,("schema","basis","charge","multiplicity","atoms")) and t["schema"]==INPUT
            and type(t["charge"]) is int and t["charge"]==0 and type(t["atoms"]) is list and len(t["atoms"])==3,
            "expected gas-phase neutral UHF doublet/triplet bent triatomic Raman task","E_USAGE")
    b=st.normalize(dict(t,schema=st.INPUT))
    R=[q["position_angstrom"] for q in b["atoms"]]
    a=[R[1][i]-R[0][i] for i in range(3)]; b0=[R[2][i]-R[0][i] for i in range(3)]
    cross=[a[(i+1)%3]*b0[(i+2)%3]-a[(i+2)%3]*b0[(i+1)%3] for i in range(3)]
    r=math.sqrt(sum(q*q for q in cross))/math.sqrt(sum(q*q for q in a)*sum(q*q for q in b0))
    require(r>=.17,"linear or near-linear geometry outside vibrational scope","E_USAGE")
    return dict(b,schema=INPUT)

def header(t):
    return dict(st.header(t),schema=OUTPUT,method=METHOD,activity_units=ACT,derivative_units=DER,
                normal_coordinate="Bohr sqrt(amu), isotope-averaged natural masses, mode arbitrary overall sign",
                difference_steps_Q=list(STEPS))

def invariants(D):
    a=(D[0][0]+D[1][1]+D[2][2])/3
    gamma=.5*((D[0][0]-D[1][1])**2+(D[1][1]-D[2][2])**2+(D[2][2]-D[0][0])**2)+3*(D[0][1]**2+D[1][2]**2+D[2][0]**2)
    act=45*a*a+7*gamma
    rho=3*gamma/(45*a*a+4*gamma) if act>1e-12 else None
    return a,gamma,act,rho

def verify(t,o):
    h=header(t)
    extra=("gradient_max_ha_bohr","hessian_skew_ha_bohr2","external_hessian_leakage","ext_rank","masses_amu","modes","center_s2",
           "external_projector_residual","hessian_ha_bohr2")
    require(_keys(o,(*h,*extra)) and all(_json(o[k])==_json(v) for k,v in h.items()),"wrong Raman product or task identity")
    require(all(_finite(o[k]) for k in (*extra[:3],extra[6],extra[7])) and o["ext_rank"]==6
            and 0<=o["gradient_max_ha_bohr"]<=2e-5 and 0<=o["hessian_skew_ha_bohr2"]<=1e-6
            and 0<=o["external_hessian_leakage"]<=5e-5 and 0<=o["external_projector_residual"]<=2e-12
            and -1e-6<=o["center_s2"]-h["spin_target_s2"]<=.15
            and _vector(o["masses_amu"],3) and min(o["masses_amu"])>=.99,"unqualified minimum or spin reference")
    H=o["hessian_ha_bohr2"]; require(type(H) is list and len(H)==9 and all(_vector(r,9) for r in H),"invalid nuclear Hessian")
    require(max(abs(H[i][j]-H[j][i]) for i in range(9) for j in range(9))<=1e-6,"asymmetric Hessian receipt")
    ms=o["modes"]; require(type(ms) is list and len(ms)==3,"need all three non-linear vibrational modes")
    near=lambda a,b:math.isclose(a,b,abs_tol=1e-9,rel_tol=1e-9)
    mat=lambda x:type(x) is list and len(x)==3 and all(_vector(r,3) for r in x)
    prev=130.;V=[]
    for row in ms:
        req=("frequency_cm1","curvature_au_per_amu","normal_mode_cartesian_per_sqrt_amu","activity",
             "isotropic_derivative","anisotropy_squared","depolarization_90_polarized","alpha_derivative",
             "fine_step_change_au","points","projected_mode_residual")
        require(_keys(row,req) and all(_finite(row[k]) for k in (*req[:2],req[3],req[4],req[5],req[8],req[-1])),"invalid Raman mode")
        f=row["frequency_cm1"];lam=row["curvature_au_per_amu"]
        require(f-prev>=20 and lam>0 and math.isclose(f,FREQ_CONV*math.sqrt(lam),abs_tol=.003,rel_tol=2e-8)
                and 0<=row["projected_mode_residual"]<=1e-8,"unresolved or inconsistent vibrational mode")
        prev=f
        mode=row[req[2]]; require(mat(mode),"invalid normal-mode displacement vector")
        vec=[x*math.sqrt(o["masses_amu"][k]) for k,R in enumerate(mode) for x in R];V.append(vec)
        pts=row["points"];require(type(pts) is list and len(pts)==4 and mat(row["alpha_derivative"]),"incomplete response displacement data")
        for i,y in enumerate(pts):
            require(_keys(y,("q_bohr_sqrt_amu","alpha_au","min_spin_occupied_overlap","s2","stability_bounds","orbital_fock_residual","linear_response_residual"))
                    and y["q_bohr_sqrt_amu"]==STEPS[i//2]*(1 if i%2==0 else -1) and mat(y["alpha_au"])
                    and all(_finite(y[k]) for k in ("min_spin_occupied_overlap","s2","orbital_fock_residual","linear_response_residual"))
                    and .995<=y["min_spin_occupied_overlap"]<=1+1e-8 and -.000001<=y["s2"]-h["spin_target_s2"]<=.15
                    and abs(y["s2"]-o["center_s2"])<=.02 and 0<=y["orbital_fock_residual"]<=1e-7 and 0<=y["linear_response_residual"]<=1e-8
                    and _vector(y["stability_bounds"],4) and all(MIN_EIG<=y["stability_bounds"][j]<=y["stability_bounds"][j+1]<=MAX_COND*y["stability_bounds"][j] for j in (0,2)),
                    "unqualified displaced electronic branch")
        dif=lambda q,i,j:(pts[q*2]["alpha_au"][i][j]-pts[q*2+1]["alpha_au"][i][j])/(2*STEPS[q])
        err=max(abs(dif(1,i,j)-dif(0,i,j)) for i in range(3) for j in range(3))
        D=row["alpha_derivative"];vmax=max(abs(q) for r in D for q in r)/(BOHR_A**2)
        require(near(err,row["fine_step_change_au"]) and err<=.00025+.003*vmax,"unresolved nuclear finite-difference step")
        for i in range(3):
            for j in range(3):
                require(near(D[i][j],BOHR_A**2*(4*dif(1,i,j)-dif(0,i,j))/3)
                        and near(D[i][j],D[j][i]),"Raman tensor does not reconstruct")
        a,g,s,r=invariants(D)
        require(near(a,row["isotropic_derivative"]) and near(g,row["anisotropy_squared"]) and near(s,row["activity"])
                and (row["depolarization_90_polarized"] is None if r is None else _finite(row["depolarization_90_polarized"]) and near(row["depolarization_90_polarized"],r)),"incorrect Raman invariants")
    require(all(near(math.fsum(x*y for x,y in zip(v,w)),1. if i==j else 0.) for i,v in enumerate(V) for j,w in enumerate(V)),"bad mass-mode orthogonality")
    return o

def solve(t):
    import numpy as np,pyscf
    from scipy import linalg
    from pyscf import gto,scf,lib
    from pyscf.grad import uhf as grad
    from pyscf.hessian import uhf as hess
    from pyscf.tdscf import uhf as td
    require(pyscf.__version__==PIN and all(hashlib.sha256(Path(x.__file__).read_bytes()).hexdigest()==s for x,s in
       ((scf.uhf,st.UHF_SHA),(scf.hf,st.HF_SHA),(grad,GRAD_PIN),(hess,HESS_PIN),(td,TD_PIN))),"pinned UHF/gradient/Hessian/TD source required","E_ENGINE_MISSING")
    lib.num_threads(1); n,ne,spin,a,b,d=counts(t); ab=[a,b]; ds=[k*(n-k) for k in ab]
    symbols=[x["symbol"] for x in t["atoms"]];coords=np.asarray([x["position_angstrom"] for x in t["atoms"]])/BOHR_A
    ma=lambda x:float(np.max(abs(x),initial=0))
    s_target=spin*(spin+2)/4
    def electronic(xyz,center=None):
        mol=gto.M(atom=list(zip(symbols,xyz)),unit="Bohr",basis=t["basis"],charge=0,spin=spin,cart=False,parse_arg=False,
                  symmetry=False,verbose=0,max_memory=300)
        require(mol.nelec==(a,b) and mol.nao_nr()==n and not mol.ecp and not mol.pseudo,"backend model changed")
        mf=scf.uhf.UHF(mol);mf.chkfile=None;mf.conv_tol=1e-13;mf.conv_tol_grad=1e-9;mf.max_cycle=120
        dm0=None
        if center is not None:
            cf,C0=center
            X=np.asarray([scf.addons.project_mo_nr2nr(cf.mol,c,mol) for c in C0])
            dm0=mf.make_rdm1(X,cf.mo_occ)
        mf.kernel(dm0=dm0);require(mf.converged,"UHF did not converge at a displaced point","E_NOCONV")
        C=np.asarray(mf.mo_coeff);F=mf.get_fock(dm=mf.make_rdm1());so=mf.get_ovlp();occ=np.asarray(mf.mo_occ); eps=np.asarray(mf.mo_energy)
        require(C.shape==(2,n,n) and np.isrealobj(C) and all(np.array_equal(o,np.arange(n)<k) for o,k in zip(occ,ab)),"not real Aufbau UHF","E_NOCONV")
        gap=min(float((e[k:,None]-e[None,:k]).min()) for e,k in zip(eps,ab) if 0<k<n)
        ro=max(max(ma(c.T@so@c-np.eye(n)),ma(c.T@f@c-np.diag(e))) for c,f,e in zip(C,F,eps))
        spin2=float(mf.spin_square()[0])
        require(gap>=1e-5 and linalg.eigvalsh(so)[0]>=1e-6 and ro<=1e-7 and -1e-6<=spin2-s_target<=.15,"unqualified stationary electronic configuration","E_NOCONV")
        branch=1.
        if center is not None:
            sm=gto.intor_cross("int1e_ovlp",cf.mol,mol)
            branch=min(float(linalg.svdvals(old[:,:k].T@sm@new[:,:k])[-1]) for old,new,k in zip(C0,C,ab) if k>0)
            require(branch>=.995 and abs(spin2-float(cf.spin_square()[0]))<=.02,"displaced UHF root or spin branch changed","E_NOCONV")
        abvec=td.get_ab(mf)
        def expand(x):
            aa,abx,bb=x
            return np.block([[aa.reshape(ds[0],ds[0]),abx.reshape(*ds)],[abx.reshape(*ds).T,bb.reshape(ds[1],ds[1])]])
        A,B0=map(expand,abvec);p=A+B0;q=A-B0
        spec=[linalg.eigvalsh((M+M.T)/2) for M in (p,q)]
        require(max(ma(p-p.T),ma(q-q.T))<=1e-8 and all(E[0]>=MIN_EIG and E[-1]<=MAX_COND*E[0] for E in spec),
                "unstable real/imaginary spin-preserving electronic Hessian","E_NOCONV")
        with mol.with_common_orig(mol.atom_coords().mean(axis=0)): dip=mol.intor("int1e_r",comp=3)
        B=np.concatenate([np.einsum("pi,kpq,qa->iak",c[:,:k],dip,c[:,k:],optimize=True).reshape(-1,3) for c,k in zip(C,ab)])
        X=linalg.solve((p+p.T)/2,B,assume_a="pos"); Aelec=2*(B.T@X);rr=ma(p@X-B)
        require(rr<=1e-8 and ma(Aelec-Aelec.T)<=1e-8,"electronic CPHF response did not close","E_NOCONV")
        return mf,C,dict(alpha_au=Aelec.tolist(),min_spin_occupied_overlap=branch,s2=spin2,orbital_fock_residual=ro,
                         linear_response_residual=rr,stability_bounds=[float(x[i]) for x in spec for i in (0,-1)])
    mf,C,center=electronic(coords); g=grad.Gradients(mf).kernel();gmax=ma(g)
    require(gmax<=2e-5,"geometry not stationary under requested UHF/basis","E_NOCONV")
    hh=hess.Hessian(mf)
    T=hh.kernel().transpose(0,2,1,3).reshape(9,9); skew=ma(T-T.T)
    require(skew<=1e-6,"asymmetric analytic harmonic Hessian","E_NOCONV")
    mass=mf.mol.atom_mass_list(isotope_avg=True); root=np.repeat(np.sqrt(mass),3)
    x=coords-np.average(coords,axis=0,weights=mass)
    ext=np.stack([np.tile(u,(3,1)).ravel()*root for u in np.eye(3)]+[np.cross(u,x).ravel()*root for u in np.eye(3)],axis=1)
    u,s,v=linalg.svd(ext,full_matrices=True);require(s[-1]/s[0]>=.035,"mass external subspace nearly singular","E_NOCONV")
    E=u[:,:6];V=u[:,6:];proj=V@V.T
    resid=max(ma(E.T@V),ma(proj@proj-proj));W=(T+T.T)/(2*root[:,None]*root)
    extleak=ma(W@E)
    require(extleak<=5e-5 and resid<=2e-12,"external motion leaks from harmonic Hessian","E_NOCONV")
    H=V.T@W@V; lam,modes=linalg.eigh((H+H.T)/2); f=np.sqrt(np.maximum(lam,0))*FREQ_CONV
    require(f[0]>=150 and np.min(np.diff(f))>=20,"unstable soft or degenerate vibrational mode","E_NOCONV")
    out=[]
    for j in range(3):
        ml=V@modes[:,j]; ml*=1 if ml[np.argmax(abs(ml))]>=0 else -1; vec=(ml/root).reshape(3,3)
        mr=ma(proj@W@ml-lam[j]*ml); pts=[]
        for step in STEPS:
            for sign in (1,-1):
                d0=sign*step
                _,_,item=electronic(coords+d0*vec,(mf,C));item["q_bohr_sqrt_amu"]=d0;pts.append(item)
        co=(np.asarray(pts[0]["alpha_au"])-pts[1]["alpha_au"])/(2*STEPS[0]);fi=(np.asarray(pts[2]["alpha_au"])-pts[3]["alpha_au"])/(2*STEPS[1])
        ex=(4*fi-co)/3;err=ma(fi-co)
        require(err<=.00025+.003*ma(ex),"displaced UHF polarizability step failed to converge","E_NOCONV")
        D=(ex*BOHR_A**2).tolist();iso,ani,activity,rho=invariants(D)
        out.append(dict(frequency_cm1=float(f[j]),curvature_au_per_amu=float(lam[j]),normal_mode_cartesian_per_sqrt_amu=vec.tolist(),
                        activity=activity,isotropic_derivative=iso,anisotropy_squared=ani,depolarization_90_polarized=rho,
                        alpha_derivative=D,fine_step_change_au=err,points=pts,projected_mode_residual=mr))
    return verify(t,dict(header(t),gradient_max_ha_bohr=gmax,hessian_skew_ha_bohr2=skew,external_hessian_leakage=extleak,
                         ext_rank=6,masses_amu=mass.tolist(),modes=out,center_s2=center["s2"],external_projector_residual=resid,
                         hessian_ha_bohr2=T.tolist()))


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
            "UHF Raman response is Linux CPU only, timeout 1–180 s", "E_USAGE")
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
    with tempfile.TemporaryDirectory(prefix="molviz-uhf-raman-") as work:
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
            raise UHFAlphaError("E_TIMEOUT", "UHF Raman response worker timed out") from None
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
            raise UHFAlphaError("E_COMPUTE", "dynamic response receipt failed validation") from None


if __name__ == "__main__":
    if len(sys.argv) != 4 or sys.argv[1] != "--worker":
        raise SystemExit("use the molviz uhf-raman command")
    raise SystemExit(worker(sys.argv[2], sys.argv[3]))
