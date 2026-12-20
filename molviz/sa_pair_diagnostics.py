"""State-specific single-natural-orbital charge statistics in tiny singlet CAS."""
from __future__ import annotations
import math
if __package__:
    from . import sa_natural as natural
else:
    import sa_natural as natural

OPTION = "casscf_active_pair_diagnostics"
FIELD = "active_pair_diagnostics"
SCHEMA = "molviz.sa-casscf-active-pair-diagnostics/1"
MODEL = "isolated active natural orbital; singlet spin-resolved local probability entropy"
GAP = 1e-6
TOL = 1e-9


def requested(opt, method, job_type, engine):
    val = opt.get(OPTION, False)
    if (type(val) is not bool
            or OPTION in opt and (method != "SA-CASSCF" or job_type != "sp" or engine != "pyscf")):
        raise ValueError(OPTION+" must be boolean and requires a native SA-CASSCF single point")
    if val and opt.get(natural.OPTION) is not True:
        raise ValueError(OPTION+" requires casscf_natural_occupations=true")
    return val


def _pair(v, space, u):
    """Squared norm of alpha-then-beta pair-annihilation amplitude."""
    m = len(u)
    out = {}
    for det, c in zip(space, v):
        for i in range(m):
            if not det & (1 << i):
                continue
            a, sign = natural._remove(det,i)
            for j in range(m):
                if a & (1 << (m+j)):
                    b, sign2 = natural._remove(a,m+j)
                    out[b] = out.get(b,0.0)+c*u[i]*u[j]*sign*sign2
    return math.fsum(float(t)**2 for t in out.values())


def _pair_number(v, space, u, n):
    """Independent 1-body action: 2P2=||N_u psi||² - <N_u>."""
    import numpy as np
    m = len(u)
    lookup = {det:i for i,det in enumerate(space)}
    out = np.zeros(len(space))
    for det, c in zip(space, v):
        for offset in (0,m):
            for j in range(m):
                if not det & (1 << (offset+j)):
                    continue
                a,sgn = natural._remove(det,offset+j)
                for i in range(m):
                    if not a & (1 << (offset+i)):
                        b,sgn2 = natural._remove(a,offset+i)
                        out[lookup[b]] += c*u[i]*u[j]*sgn*sgn2
    mean = float(out@v)
    if not math.isfinite(mean) or abs(mean-n) > TOL:
        raise ValueError("Active natural-orbital number and occupation differ")
    return (float(out@out)-mean)*.5


def _probs(n, d):
    if not math.isfinite(n) or not math.isfinite(d) or not -TOL<=n<=2+TOL:
        raise ValueError("Nonphysical active natural orbital")
    # Repair at most numerical round-off on closed probability facets.
    n = min(2.0,max(0.0,n))
    lo,hi = max(0.0,n-1),n*.5
    if not lo-TOL<=d<=hi+TOL:
        raise ValueError("Nonphysical double occupation")
    d=min(hi,max(lo,d))
    p=[(1-n)+d,n*.5-d,n*.5-d,d]
    s=-math.fsum(x*math.log(x) for x in p if x>0.0)
    return p,s


def _rows(natural_proof, action):
    import numpy as np
    n,m = natural_proof["active_electrons"],natural_proof["active_orbitals"]
    space=natural._space(m,n)
    rows=[]
    for r in natural_proof["roots"]:
        D=np.asarray(r["active_1rdm"])
        val,U=np.linalg.eigh((D+D.T)*.5)
        val,U=val[::-1],U[:,::-1]
        ci=np.asarray(r["ci_coefficients"])
        if np.max(abs(val-r["occupations"]))>1e-10:
            raise ValueError("Inconsistent natural-orbital eigenvalue order")
        j=0
        diagnostics=[]
        while j<m:
            k=j+1
            while k<m and val[k-1]-val[k]<=GAP:
                k+=1
            if k>j+1:
                diagnostics.append(dict(status="degenerate_or_unresolved",
                                        ranks=list(range(j+1,k+1)),
                                        occupations=val[j:k].tolist()))
            else:
                occupation=float(val[j])
                d=action(ci,space,U[:,j],occupation)
                p,s=_probs(occupation,d)
                diagnostics.append(dict(status="isolated",rank=j+1,natural_occupation=occupation,
                    empty=p[0],single_spin_alpha=p[1],single_spin_beta=p[2],single_total=p[1]+p[2],
                    double=p[3],single_orbital_entropy_nats=s))
            j=k
        rows.append(dict(root=r["root"],energy_hartree=r["energy_hartree"],natural_orbitals=diagnostics))
    return dict(schema=SCHEMA,model=MODEL,occupation_isolation_gap=GAP,roots=rows)


def build(natural_proof):
    return _rows(natural_proof, lambda v,s,u,n:_pair(v,s,u))


def verify(record, enabled):
    if not enabled:
        if FIELD in record:
            raise ValueError("Unrequested active-space pair diagnostic")
        return
    if FIELD not in record or natural.FIELD not in record:
        raise ValueError("Missing active-space pair diagnostic or its CI witness")
    expected = _rows(record[natural.FIELD],_pair_number)
    def compare(a,b):
        if type(b) is dict:
            return type(a) is dict and set(a)==set(b) and all(compare(a[k],v) for k,v in b.items())
        if type(b) is list:
            return type(a) is list and len(a)==len(b) and all(compare(x,y) for x,y in zip(a,b))
        if type(b) is float:
            return type(a) in (int,float) and math.isfinite(a) and abs(a-b)<TOL
        return type(a) is type(b) and a==b
    if not compare(record[FIELD],expected):
        raise ValueError("Active-space pair probability or isolated orbital mismatch")
