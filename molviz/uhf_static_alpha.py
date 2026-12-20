"""Static, clamped-nuclei real-collinear UHF electric polarizability."""
from __future__ import annotations
import hashlib, math, os, sys, subprocess, tempfile
from pathlib import Path
if __package__:
    from .dynamic_alpha import _read, _keys, _vector, _finite, _digest, _json, SIZES, Z, ERR_CODES
else:
    sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
    from molviz.dynamic_alpha import _read, _keys, _vector, _finite, _digest, _json, SIZES, Z, ERR_CODES
INPUT="molviz.uhf-static-polarizability-task/1"
OUTPUT="molviz.uhf-static-polarizability-result/1"
METHOD="all-electron real collinear UHF / analytic coupled orbital response"
UNITS="e^2 a0^2 / Eh"
PIN="2.15.1"
BOHR_A=.529177210903
HF_SHA="2bd6632044aeb5a4dce289d98122a29eac6cb61f1960f3b799a28110a0c38738"
UHF_SHA="c915f61e849ec9fa6b44e8e12ec9d22782b1ec6370eb6903477836fd3a238ce9"
MIN_EIG, MAX_COND=1e-5,1e7
class UHFAlphaError(ValueError):
    def __init__(self,code,message):
        self.code=code
        super().__init__(message)
def require(ok,msg,code="E_COMPUTE"):
    if not ok: raise UHFAlphaError(code,msg)
def counts(t):
    z=[Z[r["symbol"]] for r in t["atoms"]]
    n=sum(SIZES[t["basis"]][v-1] for v in z)
    ne=sum(z)-t["charge"]
    spin=t["multiplicity"]-1
    a=(ne+spin)//2; b=ne-a
    return n,ne,spin,a,b,a*(n-a)+b*(n-b)
def normalize(t):
    require(_keys(t,("schema","basis","charge","multiplicity","atoms")) and t["schema"]==INPUT
        and type(t["basis"]) is str and t["basis"].strip().lower() in SIZES
        and type(t["charge"]) is int and -1<=t["charge"]<=1
        and type(t["multiplicity"]) is int and t["multiplicity"] in (2,3)
        and type(t["atoms"]) is list and 1<=len(t["atoms"])<=8,"expected open-shell doublet/triplet, charge -1..1, 1..8 centres, supported spherical basis","E_USAGE")
    r=[]
    for row in t["atoms"]:
        require(_keys(row,("symbol","position_angstrom")) and type(row["symbol"]) is str
            and row["symbol"] in Z and Z[row["symbol"]]<=10 and _vector(row["position_angstrom"],3)
            and max(map(abs,row["position_angstrom"]))<=25,"invalid H–Ne atom or position","E_USAGE")
        p=list(map(float,row["position_angstrom"]))
        require(all(math.dist(p,old["position_angstrom"])>=.45 for old in r),"centres closer than 0.45 Å","E_USAGE")
        r.append(dict(symbol=row["symbol"],position_angstrom=p))
    t=dict(t,basis=t["basis"].strip().lower(),atoms=r)
    n,ne,s,a,b,d=counts(t)
    require(0<=b<a<=n<=24 and ne>=s and (ne-s)%2==0 and 0<d<=120,"inconsistent electron/spin count or exceeded 24 AOs / 120 rotations","E_USAGE")
    return t
def header(t):
    n,ne,s,a,b,d=counts(t)
    return dict(schema=OUTPUT,task_sha256=_digest(t),method=METHOD,units=UNITS,pyscf=PIN,
                ao_count=n,spin_electrons=[a,b],rotations=d,spin_target_s2=s*(s+2)/4)
def verify(t,o):
    h=header(t); d=h["rotations"]
    keys=("hessian_eigenvalues_ha","field_projections_au","alpha_au","isotropic_alpha_au","s2",
          "energy_ha","ao_min_overlap","orbital_residual","hessian_skew","response_residual","min_orbital_gap_ha")
    require(_keys(o,(*h,*keys)) and all(_json(o[k])==_json(v) for k,v in h.items()),"response method or task mismatch")
    lam=o[keys[0]]; B=o[keys[1]]; T=o["alpha_au"]
    require(_vector(lam,d) and lam==sorted(lam) and lam[0]>=MIN_EIG and lam[-1]<=lam[0]*MAX_COND
            and type(B) is list and len(B)==d and all(_vector(v,3) for v in B)
            and type(T) is list and len(T)==3 and all(_vector(v,3) for v in T)
            and all(_finite(o[k]) for k in keys[3:]),"ill-conditioned or malformed response receipt")
    require(o["ao_min_overlap"]>=1e-6 and o["min_orbital_gap_ha"]>=1e-5 and 0<=o["orbital_residual"]<=1e-7
            and 0<=o["hessian_skew"]<=1e-8 and 0<=o["response_residual"]<=1e-8
            and -.000001<=o["s2"]-h["spin_target_s2"]<=.15,"receipt did not pass regularity checks")
    def near(a,b):return math.isclose(a,b,rel_tol=1e-9,abs_tol=5e-10)
    for i in range(3):
        for j in range(3):
            require(near(T[i][j],2*math.fsum(v[i]*v[j]/e for v,e in zip(B,lam))),"tensor not reconstructed by coupled Hessian receipt")
    require(near(o["isotropic_alpha_au"],sum(T[i][i] for i in range(3))/3),"trace mismatch")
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
    # A unit spin-conserving occupied–virtual rotation changes D by voᵀ+ovᵀ.
    # Both spin blocks see J; exchange occurs only in the differentiated spin.
    M=np.diag(gaps); col=0
    for k in range(2):
        for v in Cv[k].T:
            for o in Co[k].T:
                dd=np.outer(v,o)+np.outer(o,v)
                j=np.einsum("pqrs,rs->pq",eri,dd); x=np.einsum("prqs,rs->pq",eri,dd)
                M[:,col]+=np.concatenate([(Cv[l].T@(j-x if l==k else j)@Co[l]).ravel() for l in range(2)])
                col+=1
    skew=ma(M-M.T); require(skew<=1e-8,"orbital Hessian violates reciprocity","E_NOCONV")
    lam,V=eigh((M+M.T)/2)
    require(lam[0]>=MIN_EIG and lam[-1]/lam[0]<=MAX_COND,"singular or unstable spin-preserving real orbital Hessian","E_NOCONV")
    P=V.T@B; X=V@(P/lam[:,None])
    residual=ma(M@X-B); require(residual<=1e-8,"response linear solve inaccurate","E_NOCONV")
    # h(F) = h(0) + F·r; κ = -M⁻¹ B. Both real orbital legs contribute.
    T=2*(B.T@X)
    return verify(t,dict(header(t),energy_ha=E,s2=s2,ao_min_overlap=lo,orbital_residual=ro,
                min_orbital_gap_ha=float(min(gaps)),hessian_skew=skew,response_residual=residual,
                hessian_eigenvalues_ha=lam.tolist(),field_projections_au=P.tolist(),alpha_au=T.tolist(),
                isotropic_alpha_au=float(np.trace(T)/3)))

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
            "static UHF response is Linux CPU only, timeout 1–180 s", "E_USAGE")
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
    with tempfile.TemporaryDirectory(prefix="molviz-uhf-static-alpha-") as work:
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
            raise UHFAlphaError("E_TIMEOUT", "static UHF response worker timed out") from None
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
        raise SystemExit("use the molviz uhf-static-polarizability command")
    raise SystemExit(worker(sys.argv[2], sys.argv[3]))
