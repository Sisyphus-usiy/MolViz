"""Isolated positive UHF/TDHF discrete length-gauge electric absorption lines."""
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

INPUT="molviz.uhf-tdhf-isolated-absorption-task/1"
OUTPUT="molviz.uhf-tdhf-isolated-absorption-result/1"
METHOD="all-electron real-collinear UHF / spin-conserving full TDHF positive-norm transitions"
MIN_GAP_HA=2e-4
MIN_FREQ_HA=1e-4
UHFAlphaError,require,counts=st.UHFAlphaError,st.require,st.counts
PIN,BOHR_A,MIN_EIG,MAX_COND=st.PIN,st.BOHR_A,st.MIN_EIG,st.MAX_COND
HF_SHA,UHF_SHA=st.HF_SHA,st.UHF_SHA
def normalize(t):
    require(_keys(t,("schema","basis","charge","multiplicity","atoms","roots")) and t["schema"]==INPUT,
            "expected selected roots of discrete open-shell UHF/TDHF","E_USAGE")
    k=t["roots"]
    s=st.normalize(dict(schema=st.INPUT,**{q:t[q] for q in ("basis","charge","multiplicity","atoms")}))
    dim=counts(s)[-1]
    require(type(k) is list and 1<=len(k)<=6 and all(type(i) is int and 1<=i<=min(12,dim) for i in k)
            and k==sorted(set(k)),"need 1–6 increasing distinct one-based roots within the first 12 finite-space modes","E_USAGE")
    return dict(s,schema=INPUT,roots=k)

def header(t):
    return dict(st.header(t),schema=OUTPUT,method=METHOD,gauge="electric length gauge",
        units="energies in hartree; dipoles in e a0; oscillator strength dimensionless",
        oscillator_strength_units="dimensionless isotropic absorption",pair_order="alpha then beta; virtual-major occupied-minor",
        minimal_neighbor_gap_ha=MIN_GAP_HA,energy_units="hartree",dipole_units="e a0")

def verify(t,o):
    h=header(t);d=h["rotations"]
    ks=("orbital_residual","s2","energy_ha","ao_min_overlap","minimum_orbital_gap_ha","frequency_poles_ha","hessian_bounds_ha",
        "rpa_closure","pair_electronic_position_au","lines","residue_checks")
    require(_keys(o,(*h,*ks)) and all(_json(o[k])==_json(v) for k,v in h.items()),"wrong transition task/method/gauge")
    require(all(_finite(o[k]) for k in ks[:5]) and o["ao_min_overlap"]>=1e-6 and o["minimum_orbital_gap_ha"]>=1e-5
            and 0<=o["orbital_residual"]<=1e-7 and -1e-6<=o["s2"]-h["spin_target_s2"]<=.15,"irregular zero-field UHF branch")
    f=o[ks[5]];q=o[ks[6]]; require(_vector(f,d) and f==sorted(f) and f[0]>=MIN_FREQ_HA
            and _vector(q,4) and all(MIN_EIG<=q[i]<=q[i+1]<=MAX_COND*q[i] for i in (0,2)),"unqualified stable complete RPA pole set")
    require(math.sqrt(q[0]*q[2])*(1-1e-7)<=f[0] and f[-1]<=math.sqrt(q[1]*q[3])*(1+1e-7),"positive poles outside stable metric envelope")
    r=o["rpa_closure"]; rr=("symplectic_norm","symplectic_pairing","nonhermitian_eigen_residual","origin_shift_error","squared_mode_eigen_residual")
    require(_keys(r,rr) and all(_finite(r[k]) and 0<=r[k]<=1e-8 for k in rr),"symplectic/eigen/operator closure failed")
    B=o["pair_electronic_position_au"]; E=o["lines"]
    require(type(B) is list and len(B)==d and all(_vector(x,3) for x in B)
            and type(E) is list and len(E)==len(t["roots"]),"missing requested RPA lines")
    near=lambda a,b:math.isclose(a,b,rel_tol=1e-9,abs_tol=8e-10)
    def dot(x,y):return math.fsum(a*b for a,b in zip(x,y))
    for j,L in zip(t["roots"],E):
        k=j-1
        K=("root_index","excitation_energy_ha","gaps_to_neighbors_ha","X","Y","positive_norm","transition_dipole_e_bohr","dipole_dyad_e2_bohr2","f_length")
        require(_keys(L,K) and type(L["root_index"]) is int and L["root_index"]==j
                and _finite(L["excitation_energy_ha"]) and near(L["excitation_energy_ha"],f[k]),"bad root index/energy")
        ds=[f[k]-f[k-1] if k else None,f[k+1]-f[k] if k+1<d else None]; gaps=L[K[2]]
        require(type(gaps) is list and len(gaps)==2 and all((a is None if b is None else _finite(a) and near(a,b) and b>=MIN_GAP_HA)
            for a,b in zip(gaps,ds)),"individual root not isolated")
        X,Y=L["X"],L["Y"]; mu=L[K[6]]; dy=L[K[7]]
        require(_vector(X,d) and _vector(Y,d) and _vector(mu,3) and type(dy) is list and len(dy)==3 and all(_vector(v,3) for v in dy)
                and _finite(L["positive_norm"]) and near(L["positive_norm"],1.) and near(dot(X,X)-dot(Y,Y),1.),
                "wrong positive metric normalization")
        for i in range(3):
            require(near(mu[i],-math.fsum(b[i]*(x+y) for b,x,y in zip(B,X,Y))),"transition dipole does not match signed X+Y")
            for k2 in range(3):require(near(dy[i][k2],mu[i]*mu[k2]),"wrong phase-invariant dipole dyad")
        require(_finite(L["f_length"]) and L["f_length"]>=0 and near(L["f_length"],2/3*f[k]*dot(mu,mu)),"wrong oscillator-strength convention")
    for i,l in enumerate(E):
        for j,k in enumerate(E):
            require(near(dot(l["X"],k["X"])-dot(l["Y"],k["Y"]),float(i==j)) and near(dot(l["X"],k["Y"])-dot(l["Y"],k["X"]),0.),
                    "returned modes not symplectically orthonormal")
    checks=o["residue_checks"]; exp=(0.,.37*f[0],.63*f[0])
    require(type(checks) is list and len(checks)==len(exp),"missing independent resolvent closure marks")
    for w,p in zip(exp,checks):
        require(_keys(p,("photon_energy_ha","full_line_sum_max_error_au","doubled_resolvent_residual"))
                and _finite(p["photon_energy_ha"]) and near(w,p["photon_energy_ha"])
                and all(_finite(p[k]) and 0<=p[k]<=1e-8 for k in ("full_line_sum_max_error_au","doubled_resolvent_residual")),
                "dipole residue disagrees with direct doubled response")
    return o

def solve(t):
    import pyscf, numpy as np
    from pyscf import gto,scf,lib
    from scipy.linalg import eigh
    require(pyscf.__version__==PIN and all(hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()==sha for module,sha in ((scf.hf,HF_SHA),(scf.uhf,UHF_SHA))),"requires pinned PySCF "+PIN+" HF/UHF sources","E_ENGINE_MISSING")
    lib.num_threads(1)
    n,ne,s,a,b,d=counts(t); ab=[a,b]
    atoms=[(r["symbol"],(np.array(r["position_angstrom"])/BOHR_A).tolist()) for r in t["atoms"]]
    mol=gto.M(atom=atoms,basis=t["basis"],unit="Bohr",spin=s,charge=t["charge"],cart=False,symmetry=False,verbose=0,parse_arg=False,max_memory=300)
    require(mol.nao_nr()==n and mol.nelec==(a,b) and not mol.ecp and not mol.pseudo,"backend model mismatch")
    S=mol.intor_symmetric("int1e_ovlp"); lo=float(eigh(S,eigvals_only=True)[0]);require(lo>=1e-6,"nearly singular AO basis","E_NOCONV")
    # Direct UHF class also handles one-electron systems without changing spin conventions.
    mf=scf.uhf.UHF(mol)
    mf.verbose=0;mf.chkfile=None;mf.conv_tol=1e-13;mf.conv_tol_grad=1e-9;mf.max_cycle=120
    E=float(mf.kernel())
    require(mf.converged,"UHF did not converge","E_NOCONV")
    C=np.array(mf.mo_coeff); O=np.array(mf.mo_occ); e=np.array(mf.mo_energy)
    require(C.shape==(2,n,n) and np.isrealobj(C) and all(np.array_equal(O[j],np.arange(n)<k) for j,k in enumerate(ab)),"reference not real integer-occupation Aufbau UHF","E_NOCONV")
    F=mf.get_fock(dm=mf.make_rdm1())
    ma=lambda x:float(np.max(abs(x),initial=0))
    ro=max(max(ma(c.T@S@c-np.eye(n)),ma(c.T@f@c-np.diag(ee))) for c,f,ee in zip(C,F,e))
    s2=float(mf.spin_square()[0]); target=s*(s+2)/4
    require(ro<=1e-7 and -1e-6<=s2-target<=.15,"unqualified stationary determinant or excessive spin contamination","E_NOCONV")
    Co=[c[:,:k] for c,k in zip(C,ab)]; Cv=[c[:,k:] for c,k in zip(C,ab)]
    gaps=np.concatenate([(ee[k:,None]-ee[None,:k]).ravel() for ee,k in zip(e,ab)])
    require(float(gaps.min())>=1e-5,"orbital gap too small","E_NOCONV")
    charges=mol.atom_charges()
    with mol.with_common_orig(charges@mol.atom_coords()/charges.sum()): r=mol.intor("int1e_r",comp=3)
    B=np.concatenate([np.array([v.T@u@o for u in r]).reshape(3,-1).T for v,o in zip(Cv,Co)])
    eri=mol.intor("int2e",aosym="s1").reshape((n,)*4)
    # Conservative use of all spin-conserving poles, including dark roots.
    Mp=np.diag(gaps); Mm=np.diag(gaps); col=0
    for k in range(2):
        for v in Cv[k].T:
            for o in Co[k].T:
                vo=np.outer(v,o); real=vo+vo.T; imag=vo-vo.T
                j=np.einsum("pqrs,rs->pq",eri,real)
                xr=np.einsum("prqs,rs->pq",eri,real)
                xi=np.einsum("prqs,rs->pq",eri,imag)
                Mp[:,col]+=np.concatenate([(Cv[l].T@(j-xr if l==k else j)@Co[l]).ravel() for l in range(2)])
                Mm[:,col]+=np.concatenate([(-Cv[l].T@xi@Co[l]).ravel() if l==k else np.zeros(Cv[l].shape[1]*Co[l].shape[1]) for l in range(2)])
                col+=1
    skew=[ma(M-M.T) for M in (Mp,Mm)]
    require(max(skew)<=1e-8,"real or imaginary orbital Hessian violates reciprocity","E_NOCONV")
    Mp=(Mp+Mp.T)/2;Mm=(Mm+Mm.T)/2
    ep=eigh(Mp,eigvals_only=True);em,V=eigh(Mm)
    require(min(ep[0],em[0])>=MIN_EIG and max(ep[-1]/ep[0],em[-1]/em[0])<=MAX_COND,
            "singular or unstable real/imaginary spin-conserving orbital Hessian","E_NOCONV")
    gaps0=gaps.copy()
    P=(V*np.sqrt(em))@V.T
    G=P@Mp@P
    ev,W=eigh((G+G.T)/2)
    require(ev[0]>0 and ev[0]>=MIN_EIG**2*(1-1e-8),"nonpositive dynamical mode","E_NOCONV")
    poles=np.sqrt(ev);Y=W.T@P@B
    res=ma(G@W-W*ev); metric=ma(P@P-Mm)
    require(max(res,metric)<=1e-8,"mode or kinetic metric reconstruction failed","E_NOCONV")
    require(poles[0]>=MIN_FREQ_HA,"too-soft TDHF mode","E_NOCONV")
    P_inv=(V/np.sqrt(em))@V.T
    u=(P@W)/np.sqrt(poles);v=(P_inv@W)*np.sqrt(poles)
    X=(u+v)/2;Y=(u-v)/2
    piv=np.argmax(abs(X),axis=0);phase=np.where(X[piv,np.arange(d)]>=0,1.,-1.)
    X=X*phase;Y=Y*phase
    A=(Mp+Mm)/2; C0=(Mp-Mm)/2
    L=np.block([[A,C0],[-C0,-A]])
    Z=np.vstack([X,Y]); rpa=ma(L@Z-Z*poles)
    norm=ma(X.T@X-Y.T@Y-np.eye(d));pair=ma(X.T@Y-Y.T@X)
    with mol.with_common_orig(charges@mol.atom_coords()/charges.sum()+np.array([.19,-.37,.23])):
        r2=mol.intor("int1e_r",comp=3)
    B2=np.concatenate([np.array([v0.T@op@o0 for op in r2]).reshape(3,-1).T for v0,o0 in zip(Cv,Co)])
    origin=ma(B-B2);require(max(norm,pair,rpa,origin,res)<=1e-8,"symplectic norm, pairing, or Liouvillian residual failed","E_NOCONV")
    mu=-(X+Y).T@B
    reconstructed=[]
    source=np.vstack([-B,B])
    for w in (0.,.37*poles[0],.63*poles[0]):
        D=L-w*np.eye(2*d);Rsolve=np.linalg.solve(D,source)
        direct=-B.T@(Rsolve[:d]+Rsolve[d:])
        spec=2*(mu.T@(mu*(poles/((poles-w)*(poles+w)))[:,None]))
        err=ma(direct-spec);cl=ma(D@Rsolve-source)
        require(max(err,cl)<=1e-8,"electric line-residue closure failed","E_NOCONV")
        reconstructed.append(dict(photon_energy_ha=float(w),full_line_sum_max_error_au=err,doubled_resolvent_residual=cl))
    out=[]
    for idx in t["roots"]:
        k=idx-1; gaps=[float(poles[k]-poles[k-1]) if k else None,float(poles[k+1]-poles[k]) if k+1<d else None]
        require(all(x is None or x>=MIN_GAP_HA for x in gaps),
                "root %d too near another positive-frequency mode; no individual dipole"%idx,"E_NOCONV")
        w=float(poles[k]); dip=mu[k];dy=np.outer(dip,dip)
        out.append(dict(root_index=idx,excitation_energy_ha=w,gaps_to_neighbors_ha=gaps,X=X[:,k].tolist(),Y=Y[:,k].tolist(),
                       positive_norm=float(X[:,k]@X[:,k]-Y[:,k]@Y[:,k]),transition_dipole_e_bohr=dip.tolist(),
                       dipole_dyad_e2_bohr2=dy.tolist(),f_length=float(2/3*w*np.trace(dy))))
    return verify(t,dict(header(t),orbital_residual=ro,s2=s2,energy_ha=E,ao_min_overlap=lo,minimum_orbital_gap_ha=float(min(gaps0)),
                  frequency_poles_ha=poles.tolist(),hessian_bounds_ha=[float(q[i]) for q in (ep,em) for i in (0,-1)],
                  rpa_closure=dict(symplectic_norm=norm,symplectic_pairing=pair,nonhermitian_eigen_residual=rpa,origin_shift_error=origin,
                                   squared_mode_eigen_residual=res),pair_electronic_position_au=B.tolist(),lines=out,residue_checks=reconstructed))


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
            "UHF/TDHF isolated absorption response is Linux CPU only, timeout 1–180 s", "E_USAGE")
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
    with tempfile.TemporaryDirectory(prefix="molviz-uhf-tdhf-absorption-") as work:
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
            raise UHFAlphaError("E_TIMEOUT", "UHF/TDHF isolated absorption response worker timed out") from None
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
            raise UHFAlphaError("E_COMPUTE", "absorption response receipt failed validation") from None


if __name__ == "__main__":
    if len(sys.argv) != 4 or sys.argv[1] != "--worker":
        raise SystemExit("use the molviz uhf-tdhf-absorption command")
    raise SystemExit(worker(sys.argv[2], sys.argv[3]))
