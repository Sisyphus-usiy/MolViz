"""Spin-conserving, real below-pole electric response of open-shell UHF."""
from __future__ import annotations

import hashlib
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from molviz import uhf_static_alpha as st
from molviz.dynamic_alpha import _read, _json, _keys, _finite, _vector, _digest, ERR_CODES

INPUT = "molviz.uhf-tdhf-dynamic-polarizability-task/1"
OUTPUT = "molviz.uhf-tdhf-dynamic-polarizability-result/1"
METHOD = "all-electron collinear UHF / full spin-conserving TDHF electric response"
MAX_FRACTION = .75
UHFAlphaError, require, counts = st.UHFAlphaError, st.require, st.counts
PIN, BOHR_A, MIN_EIG, MAX_COND = st.PIN, st.BOHR_A, st.MIN_EIG, st.MAX_COND
HF_SHA, UHF_SHA = st.HF_SHA, st.UHF_SHA

def static_task(t):
    return dict(schema=st.INPUT, **{k:t[k] for k in ("atoms","basis","charge","multiplicity")})

def normalize(t):
    require(_keys(t,("schema","basis","charge","multiplicity","atoms","photon_energies_hartree"))
            and t["schema"]==INPUT, "expected UHF dynamic electric task", "E_USAGE")
    ws=t["photon_energies_hartree"]
    require(type(ws) is list and 1<=len(ws)<=8 and all(_finite(x) and 0<=x<=1 for x in ws)
            and all(b>a for a,b in zip(ws,ws[1:])), "need 1–8 strictly increasing energies within [0,1] Ha", "E_USAGE")
    base=st.normalize(static_task(t))
    return dict(base, schema=INPUT, photon_energies_hartree=[float(x) if x else 0. for x in ws])

def header(t):
    return dict(st.header(static_task(t)), schema=OUTPUT, task_sha256=_digest(t), method=METHOD, max_first_pole_fraction=MAX_FRACTION)

def verify(t,o):
    h=header(t);d=h["rotations"]
    extra=("hessian_real_eigenvalues_ha","hessian_imag_eigenvalues_ha","frequency_poles_ha","mode_dipole_projections",
           "hessian_skews","metric_residual","eigen_residual","s2","energy_ha","ao_min_overlap","orbital_residual",
           "min_orbital_gap_ha","tensors")
    require(_keys(o,(*h,*extra)) and all(_json(o[k])==_json(v) for k,v in h.items()), "task or method receipt mismatch")
    def positive(v):
        return _vector(v,d) and v==sorted(v) and v[0]>=MIN_EIG and v[-1]<=v[0]*MAX_COND
    require(positive(o[extra[0]]) and positive(o[extra[1]]), "nonpositive, ill-conditioned or malformed stability spectrum")
    poles=o[extra[2]]; Y=o[extra[3]]
    require(_vector(poles,d) and poles==sorted(poles)
            and poles[0]>=MIN_EIG*(1-1e-8) and type(Y) is list and len(Y)==d and all(_vector(y,3) for y in Y),
            "malformed normal-mode spectrum")
    for i in (0,-1):
        # Product of SPD operators is similar to a symmetric positive matrix.
        a,b=o[extra[0]],o[extra[1]]
        require(math.sqrt(a[0]*b[0])*(1-1e-7)<=poles[i]<=math.sqrt(a[-1]*b[-1])*(1+1e-7), "mode lies outside stable-product envelope")
    require(all(_finite(o[k]) for k in extra[5:12])
            and _vector(o["hessian_skews"],2) and all(0<=x<=1e-8 for x in o["hessian_skews"])
            and 0<=o["metric_residual"]<=1e-8 and 0<=o["eigen_residual"]<=1e-8
            and o["ao_min_overlap"]>=1e-6 and 0<=o["orbital_residual"]<=1e-7
            and o["min_orbital_gap_ha"]>=1e-5 and -1e-6<=o["s2"]-h["spin_target_s2"]<=.15,
            "receipt failed molecular or numerical checks")
    ts=o["tensors"];ws=t["photon_energies_hartree"]
    require(type(ts) is list and len(ts)==len(ws),"missing or extra tensor samples")
    for w,r in zip(ws,ts):
        require(_keys(r,("photon_energy_hartree","alpha_au","isotropic_alpha_au")) and _finite(r["photon_energy_hartree"]) and r["photon_energy_hartree"]==w
                and w<=MAX_FRACTION*poles[0] and _finite(r["isotropic_alpha_au"]), "frequency outside verified below-pole window")
        A=r["alpha_au"];require(type(A) is list and len(A)==3 and all(_vector(v,3) for v in A),"malformed tensor")
        near=lambda a,b:math.isclose(a,b,rel_tol=1e-9,abs_tol=8e-10)
        for j in range(3):
            for k in range(3):
                want=2*math.fsum(v[j]*v[k]/((p-w)*(p+w)) for p,v in zip(poles,Y))
                require(near(A[j][k],want),"tensor does not match spectral reconstruction")
        require(near(r["isotropic_alpha_au"],sum(A[i][i] for i in range(3))/3),"isotropic mismatch")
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
    P=(V*np.sqrt(em))@V.T
    G=P@Mp@P
    ev,W=eigh((G+G.T)/2)
    require(ev[0]>0 and ev[0]>=MIN_EIG**2*(1-1e-8),"nonpositive dynamical mode","E_NOCONV")
    poles=np.sqrt(ev);Y=W.T@P@B
    res=ma(G@W-W*ev); metric=ma(P@P-Mm)
    require(max(res,metric)<=1e-8,"mode or kinetic metric reconstruction failed","E_NOCONV")
    tensors=[]
    for w in t["photon_energies_hartree"]:
        require(w<=MAX_FRACTION*poles[0], "frequency %.8g Ha exceeds 75%% of first finite-basis TDHF pole %.8g Ha"%(w,poles[0]), "E_USAGE")
        T=2*(Y.T@(Y/((poles-w)*(poles+w))[:,None]))
        tensors.append(dict(photon_energy_hartree=w,alpha_au=T.tolist(),isotropic_alpha_au=float(np.trace(T)/3)))
    return verify(t,dict(header(t),energy_ha=E,s2=s2,ao_min_overlap=lo,orbital_residual=ro,min_orbital_gap_ha=float(min(gaps)),
                         hessian_real_eigenvalues_ha=ep.tolist(),hessian_imag_eigenvalues_ha=em.tolist(),
                         hessian_skews=skew,metric_residual=metric,eigen_residual=res,frequency_poles_ha=poles.tolist(),
                         mode_dipole_projections=Y.tolist(),tensors=tensors))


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
            "dynamic UHF response is Linux CPU only, timeout 1–180 s", "E_USAGE")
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
    with tempfile.TemporaryDirectory(prefix="molviz-uhf-dynamic-alpha-") as work:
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
            raise UHFAlphaError("E_TIMEOUT", "dynamic UHF response worker timed out") from None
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
        raise SystemExit("use the molviz uhf-dynamic-polarizability command")
    raise SystemExit(worker(sys.argv[2], sys.argv[3]))
