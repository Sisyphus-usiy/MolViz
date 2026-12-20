"""Analytic static first electric hyperpolarizability of stable open-shell UHF."""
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
from molviz import uhf_static_alpha as st
from molviz.dynamic_alpha import _read,_json,_keys,_finite,_vector,_digest,ERR_CODES

INPUT="molviz.uhf-static-first-hyperpolarizability-task/1"
OUTPUT="molviz.uhf-static-first-hyperpolarizability-result/1"
METHOD="all-electron collinear UHF / analytic coupled orbital energy third derivative"
UNITS="e^3 a0^3 / Eh^2"
UHFAlphaError,require,counts=st.UHFAlphaError,st.require,st.counts
PIN,BOHR_A,MIN_EIG,MAX_COND=st.PIN,st.BOHR_A,st.MIN_EIG,st.MAX_COND
HF_SHA,UHF_SHA=st.HF_SHA,st.UHF_SHA
I=((1,0,0),(0,1,0),(0,0,1))
DIRECTIONS=(*I,*[tuple(I[i][a]+s*I[j][a] for a in range(3)) for i,j in itertools.combinations(range(3),2) for s in (1,-1)],(1,1,1))

def normalize(t):
    require(_keys(t,("schema","basis","charge","multiplicity","atoms")) and t["schema"]==INPUT,
            "expected static open-shell UHF beta task","E_USAGE")
    r=st.normalize(dict(t,schema=st.INPUT))
    return dict(r,schema=INPUT)

def header(t):
    return dict(st.header(t),schema=OUTPUT,method=METHOD,units=UNITS,
                sign_convention="beta[i,j,k] = -d^3E/dF_i dF_j dF_k")

def verify(t,o):
    h=header(t);d=h["rotations"]
    extra=("beta_au","directional_contractions","hessian_real_eigenvalues_ha","hessian_imag_eigenvalues_ha",
           "hessian_skews","s2","energy_ha","ao_min_overlap","orbital_residual","min_orbital_gap_ha","coupled_response_residual")
    require(_keys(o,(*h,*extra)) and all(_json(o[k])==_json(v) for k,v in h.items()),"task or beta method receipt mismatch")
    T=o["beta_au"]
    require(type(T) is list and len(T)==3 and all(type(q) is list and len(q)==3 and all(_vector(y,3) for y in q) for q in T),"expected real 3x3x3 tensor")
    near=lambda a,b:math.isclose(a,b,rel_tol=1e-9,abs_tol=1e-9)
    for i,j,k in itertools.product(range(3),repeat=3):
        require(near(T[i][j][k],T[j][i][k]) and near(T[i][j][k],T[i][k][j]),"static beta is not permutation symmetric")
    Q=o["directional_contractions"]
    require(type(Q) is list and len(Q)==len(DIRECTIONS),"directional receipt not complete")
    for v,q in zip(DIRECTIONS,Q):
        require(_keys(q,("field_direction","cubic_fock","cubic_density_interaction","cubic_explicit_field")) and _json(q["field_direction"])==_json(list(v)),"directional contraction mismatch")
        pieces=[q[k] for k in ("cubic_fock","cubic_density_interaction","cubic_explicit_field")]
        require(all(_finite(u) for u in pieces) and abs(pieces[0])<=1e-7*(1+sum(abs(u) for u in pieces[1:])), "stationary Fock cancellation not certified")
        wanted=math.fsum(T[i][j][k]*v[i]*v[j]*v[k] for i,j,k in itertools.product(range(3),repeat=3))
        require(near(wanted,-math.fsum(pieces)),"beta does not reconstruct from directional cubic response")
    for mode in ("real","imag"):
        p=o["hessian_"+mode+"_eigenvalues_ha"]
        require(_vector(p,d) and p==sorted(p) and MIN_EIG<=p[0] and p[-1]<=p[0]*MAX_COND,"ill-conditioned orbital stability receipt")
    require(all(_finite(o[k]) for k in extra[5:]) and _vector(o["hessian_skews"],2)
            and all(0<=u<=1e-8 for u in o["hessian_skews"])
            and o["ao_min_overlap"]>=1e-6 and 0<=o["orbital_residual"]<=1e-7
            and o["min_orbital_gap_ha"]>=1e-5 and 0<=o["coupled_response_residual"]<=1e-8
            and -1e-6<=o["s2"]-h["spin_target_s2"]<=.15,"numerical or spin gate failed")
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
    # Orbital generator induced by -Mplus^{-1}B. AO covariant operators
    # are only contracted against consistently transformed AO densities.
    X=np.linalg.solve(Mp,-B); rs=ma(Mp@X+B)
    require(rs<=1e-8,"coupled orbital solve failed","E_NOCONV")
    D0=np.asarray([np.diag(np.arange(n)<k).astype(float) for k in ab])
    K=np.zeros((3,2,n,n));start=0
    for band,k in enumerate(ab):
        dim=k*(n-k)
        part=X[start:start+dim].T.reshape(3,n-k,k)
        K[:,band,k:,:k]=part
        K[:,band,:k,k:]=-part.transpose(0,2,1)
        start+=dim
    ct=lambda k,d:k@d-d@k
    ao=lambda d:C@d@C.transpose(0,2,1)
    def G(d):
        j=np.einsum("pqrs,rs->pq",eri,d.sum(axis=0))
        return np.broadcast_to(j,(2,n,n))-np.einsum("prqs,trs->tpq",eri,d)
    def dot(a,b):
        return float(np.einsum("...ij,...ji->",a,b,optimize=True)) if a.ndim==b.ndim else float(np.einsum("ij,sji->",a,b))
    D1=np.asarray([ct(k,D0) for k in K]); A1=np.asarray([ao(x) for x in D1])
    D2=np.asarray([[(ct(K[i],D1[j])+ct(K[j],D1[i]))/2 for j in range(3)] for i in range(3)])
    A2=np.asarray([[ao(x) for x in pair] for pair in D2])
    G2=np.asarray([[G(x) for x in pair] for pair in A2])
    T=np.empty((3,3,3))
    for i,j,k in itertools.combinations_with_replacement(range(3),3):
        # Keep the exactly-zero-at-stationarity Fock cubic for numeric closure.
        indices=((i,j,k),(i,k,j),(j,i,k),(j,k,i),(k,i,j),(k,j,i))
        d3=sum(ct(K[u],ct(K[v],D1[w])) for u,v,w in indices)/6
        terms=[dot(np.asarray(F),ao(d3)),dot(A1[i],G2[j,k]),dot(A1[j],G2[i,k]),dot(A1[k],G2[i,j]),
               dot(r[i],A2[j,k]),dot(r[j],A2[i,k]),dot(r[k],A2[i,j])]
        v=-math.fsum(terms)
        for perm in set(itertools.permutations((i,j,k))):T[perm]=v
    EVID=[]
    for direction in DIRECTIONS:
        Q=np.einsum("i,isab->sab",direction,K)
        d1=ct(Q,D0);d2=ct(Q,d1);d3=ct(Q,d2)
        op=np.einsum("i,iab->ab",direction,r)
        EVID.append(dict(field_direction=list(direction),cubic_fock=dot(np.asarray(F),ao(d3)),
                         cubic_density_interaction=3*dot(ao(d1),G(ao(d2))),cubic_explicit_field=3*dot(op,ao(d2))))
    return verify(t,dict(header(t),beta_au=T.tolist(),directional_contractions=EVID,
                         hessian_real_eigenvalues_ha=ep.tolist(),hessian_imag_eigenvalues_ha=em.tolist(),
                         hessian_skews=skew,s2=s2,energy_ha=E,ao_min_overlap=lo,orbital_residual=ro,
                         min_orbital_gap_ha=float(min(gaps)),coupled_response_residual=rs))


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
            "UHF static beta response is Linux CPU only, timeout 1–180 s", "E_USAGE")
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
    with tempfile.TemporaryDirectory(prefix="molviz-uhf-static-beta-") as work:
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
            raise UHFAlphaError("E_TIMEOUT", "UHF static beta response worker timed out") from None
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
        raise SystemExit("use the molviz uhf-static-hyperpolarizability command")
    raise SystemExit(worker(sys.argv[2], sys.argv[3]))
