"""Independent moving Cartesian s/p integrals and real-arithmetic two-jet majorants."""
from dataclasses import dataclass
from functools import lru_cache
from itertools import product
import math
import numpy as np

SHAPES={0:((0,0,0),),1:((1,0,0),(0,1,0),(0,0,1))}
NAMES=('overlap','kinetic','nuclear_attraction','electron_repulsion')
PAD=2.e-10

class SPError(ValueError):
    def __init__(self,code,message):
        super().__init__(message)
        self.code=code

@dataclass
class J:
    """Signed value+slope plus entrywise uniform bounds of orders 0, 1 and 2."""
    v: object
    d: object
    a: object
    b: object
    c: object
    def lift(self,k):
        return J(*[r[k] for r in (self.v,self.d,self.a,self.b,self.c)])
    def __add__(self,q):
        return J(self.v+q.v,self.d+q.d,self.a+q.a,self.b+q.b,self.c+q.c)
    def __mul__(self,q):
        return J(self.v*q.v,self.d*q.v+self.v*q.d,self.a*q.a,
                 self.a*q.b+self.b*q.a,self.a*q.c+2*self.b*q.b+self.c*q.a)
    def scale(self,w):
        return J(w*self.v,w*self.d,abs(w)*self.a,abs(w)*self.b,abs(w)*self.c)
    def integrate(self,w):
        return float(np.sum(w*self.v)),float(np.sum(w*self.d)),float(np.sum(abs(w)*self.c))

def constant(c):
    c=np.asarray(c,dtype=float);z=np.zeros_like(c)
    return J(c,z,abs(c),z,z)

def linear(m,d,w):
    m=np.asarray(m,dtype=float);d=np.asarray(d,dtype=float)
    return J(m,d,abs(m)+w*abs(d),abs(d),np.zeros_like(d))

def squared_r(m,d,w):
    s=np.sum(m*m,axis=-1);v=2*np.sum(m*d,axis=-1);k=np.sum(d*d,axis=-1)
    # Centering in the parameter matters: r squared is s+u v+u² k with k>=0.
    lo=np.maximum(0.,s-w*abs(v)-2.e-13*(1+s))
    return s,v,lo,abs(v)+2*w*k,2*k

def radial_exp(m,d,w,mu):
    s,v,l,a,b=squared_r(m,d,w);e=np.exp(-mu*s);L=np.exp(-mu*l)
    return J(e,-mu*v*e,L,mu*a*L,(mu**2*a*a+mu*b)*L)

def boys_orders(args,m):
    """Stable Kummer integral evaluation at zero through large positive arguments."""
    from scipy.special import hyp1f1,gammainc,gammaln
    a=np.asarray(args,dtype=float)
    if not np.all(np.isfinite(a)) or min(a.ravel())<0 or m>7:
        raise SPError('E_NOCONV','Invalid Boys function arguments in admitted Cartesian s/p range')
    # Small/moderate arguments use Kummer with no alternating upward recurrence.
    # Large-argument branch forms incomplete gamma in log domain, not x**(-s).
    out=[];mask=a<=32.;u=np.maximum(a,1.)
    for n in range(m+1):
        s=n+.5
        k=hyp1f1(s,s+1.,-np.minimum(a,32.))/(2*n+1)
        large=.5*np.exp(gammaln(s)-s*np.log(u))*gammainc(s,u)
        out.append(np.where(mask,k,large))
    return out

def positive_boys_upper(args,m,bounded=True):
    """Analytic positive left-sum and full half-line gamma upper bounds."""
    X=np.asarray(args)
    N=32
    base=np.arange(N)/N
    U=np.maximum(X,np.finfo(float).tiny)
    out=[]
    for n in range(m+1):
        a=n+.5
        if bounded:
            v=np.mean(np.exp(-X[...,None]*base**(1/a)),axis=-1)/(2*n+1)
            # The exact full-gamma constant is sqrt(pi) times a product of
            # positive half-integers; no incomplete gamma needed for bounds.
            c=.5*np.sqrt(np.pi)*math.prod(j+.5 for j in range(n))
            # At x<1 the full half-line upper is no stronger than the left sum
            # in the domain where it is non-finite; avoid floating overflow.
            g=np.where(X<1.e-40,np.inf,c/np.maximum(U,1.e-40)**a)
            v=np.minimum(v,g)
        else:
            v=np.full_like(X,1./(2*n+1.))
        out.append(v*(1+5.e-13)+np.finfo(float).tiny)
    return out

def coulomb(rho,m,d,w,degree):
    s,G,lo,g,h=squared_r(m,d,w)
    F=boys_orders(rho*s,degree+2)
    U=positive_boys_upper(rho*lo,degree+2,bool(w) or np.any(d))
    coord=[linear(m[...,a],d[...,a],w) for a in range(3)]
    @lru_cache(None)
    def R(t,u,v,n):
        if not(t or u or v):
            c=(-2*rho)**n
            a,b,z=U[n:n+3]
            return J(F[n],-rho*G*F[n+1],a,rho*g*b,rho**2*g*g*z+rho*h*b).scale(c)
        k=[t,u,v]
        c=next(i for i,a in enumerate(k) if a>0)
        k[c]-=1
        out=coord[c]*R(*k,n+1)
        if k[c]:
            p=k[c];k[c]-=1
            out=out+R(*k,n+1).scale(p)
        return out
    return R

class Pair:
    def __init__(self,A,B,x,d,w):
        i,j=A.site,B.site
        p,q=A.exp[:,None],B.exp[None,:]
        self.p=(p+q).ravel()
        p=np.broadcast_to(p,(len(A.exp),len(B.exp))).ravel()
        q=np.broadcast_to(q,(len(A.exp),len(B.exp))).ravel()
        aa,bb=p/self.p,q/self.p
        self.P=aa[:,None]*x[i]+bb[:,None]*x[j]
        self.D=aa[:,None]*d[i]+bb[:,None]*d[j]
        self.rad=radial_exp(x[i]-x[j],d[i]-d[j],w,(p*q)/self.p)
        cr=linear(x[i]-x[j],d[i]-d[j],w)
        self.W=(A.coef[:,None]*B.coef[None,:]).ravel()
        self.la,self.lb=A.ang,B.ang
        self.degree=sum(self.la)+sum(self.lb)
        zp=constant(np.zeros_like(self.p));one=constant(np.ones_like(self.p))
        V=1./(2.*self.p)
        X=[cr.lift(axis).scale(-bb) for axis in range(3)]
        Y=[cr.lift(axis).scale(aa) for axis in range(3)]
        @lru_cache(None)
        def E(k,i,j,n):
            if n<0 or n>i+j:return zp
            if i==0 and j==0:return one
            if i:
                p,q,c=i-1,j,X[k]
            else:
                p,q,c=i,j-1,Y[k]
            return E(k,p,q,n-1).scale(V)+c*E(k,p,q,n)+E(k,p,q,n+1).scale(n+1)
        self.E=E
        self.L=[(u,E(0,self.la[0],self.lb[0],u[0])*E(1,self.la[1],self.lb[1],u[1])*E(2,self.la[2],self.lb[2],u[2]))
                 for u in product(*(range(i+j+1) for i,j in zip(self.la,self.lb)))]
        self.right_exp=np.broadcast_to(B.exp[None,:],(len(A.exp),len(B.exp))).ravel()
    def overlap_j(self,lb):
        a=self.la
        return self.E(0,a[0],lb[0],0)*self.E(1,a[1],lb[1],0)*self.E(2,a[2],lb[2],0)
    def one(self,Z,x,d,w):
        b=self.right_exp
        S=self.overlap_j(self.lb)
        T=S.scale(b*(2*sum(self.lb)+3.))
        for k in range(3):
            l=list(self.lb);l[k]+=2
            T=T+self.overlap_j(l).scale(-2*b*b)
        mu=self.p;V=constant(np.zeros_like(mu))
        for i,zi in enumerate(Z):
            R=coulomb(mu,self.P-x[i],self.D-d[i],w,self.degree)
            W=constant(np.zeros_like(mu))
            for t,E in self.L:W=W+E*R(*t,0)
            V=V+W.scale(-zi*2.*np.pi/mu)
        coef=self.W*(np.pi/mu)**1.5
        return (self.rad*S).integrate(coef),(self.rad*T).integrate(coef),(self.rad*V).integrate(self.W)
    def eri(self,B,w):
        p=self.p[:,None];q=B.p[None,:]
        R=coulomb(p*q/(p+q),self.P[:,None,:]-B.P[None,:,:],self.D[:,None,:]-B.D[None,:,:],w,
                  self.degree+B.degree)
        P=self.rad;Q=B.rad;r=constant(np.zeros((p.size,q.size)))
        left=(slice(None),None);right=(None,slice(None))
        L=[(t,E.lift(left)) for t,E in self.L]
        M=[(t,E.lift(right).scale((-1)**sum(t))) for t,E in B.L]
        for a,A in L:
            for b,B1 in M:
                r=r+A*B1*R(*(i+j for i,j in zip(a,b)),0)
        r=r*P.lift(left)*Q.lift(right)
        W=(2.*np.pi**2.5)/(p*q*np.sqrt(p+q))
        return r.integrate(W*self.W[:,None]*B.W[None,:])

@dataclass
class AO:
    site:int
    shell:int
    contraction:int
    ang:tuple
    exp:np.ndarray
    coef:np.ndarray

class SPGaussian:
    """Reusable fixed contracted-shell model; does not call an external integral evaluator.

    AO coefficients use individually normalized Cartesian s / px / py / pz
    primitives, with basis-source primitive contractions as immutable inputs.
    """
    def __init__(self,Z,ao):
        self.Z=np.asarray(Z,dtype=float);self.ao=tuple(ao)
        if self.Z.ndim!=1 or not (2<=len(self.Z)<=4) or min(self.Z)<1 or max(self.Z)>10:
            raise SPError('E_USAGE','Need 2–4 all-electron point-charge nuclei with integer Z=1–10')
        if not np.all(np.isfinite(self.Z)) or not np.array_equal(self.Z,np.round(self.Z)):
            raise SPError('E_USAGE','Noninteger/invalid nuclear charge in sp model')
        if not (2<=len(ao)<=9):
            raise SPError('E_USAGE','Small Cartesian s/p primitive kernel admits 2–9 AOs')
        for z in ao:
            if z.ang not in SHAPES[0]+SHAPES[1] or not 0<=z.site<len(self.Z) or not 1<=len(z.exp)<=6:
                raise SPError('E_USAGE','Unsupported angular momentum, primitive depth, or site number')
            if z.exp.ndim!=1 or z.coef.shape!=z.exp.shape or not np.isfinite(z.exp).all() or not np.isfinite(z.coef).all() or (
                min(z.exp)<.008 or max(z.exp)>200. or max(abs(z.coef))>150.):
                raise SPError('E_USAGE','Primitive exponents/coefficients outside tested real contraction bounds')
    @classmethod
    def from_mol(cls,mol):
        if not mol.cart or getattr(mol,'_ecpbas',np.empty(0)).size or getattr(mol,'_pseudo',{}):
            raise SPError('E_USAGE','Real Cartesian all-electron s/p basis required: no ECP, pseudopotential or spherical aliases')
        rows=[]
        for s in range(mol.nbas):
            l=mol.bas_angular(s)
            if l not in SHAPES:raise SPError('E_USAGE','Cartesian d and higher shells are not supported')
            e=np.asarray(mol.bas_exp(s),dtype=float)
            coef=np.asarray(mol.bas_ctr_coeff(s),dtype=float)
            N=(2.*e/np.pi)**.75*(2.*np.sqrt(e) if l==1 else 1.)
            for k,c in enumerate(coef.T):
                for a in SHAPES[l]:
                    rows.append(AO(mol.bas_atom(s),s,k,a,e.copy(),c*N))
        if len(rows)!=mol.nao_nr():raise SPError('E_USAGE','Basis AO component ordering mismatch')
        return cls(mol.atom_charges(),rows)
    def evaluate(self,x,d=None,w=0.,order=None):
        n=len(self.ao);a=len(self.Z)
        x=np.asarray(x,dtype=float)
        d=np.zeros_like(x) if d is None else np.asarray(d,dtype=float)
        if x.shape!=(a,3) or d.shape!=(a,3) or not np.isfinite(x).all() or not np.isfinite(d).all() or (
              np.max(abs(x))>50. or np.max(abs(d))>4. or not 0<=w<=.25 or w*max(np.linalg.norm(d,axis=1))>.20):
            raise SPError('E_USAGE','Bounded Cartesian Bohr chart and signed segment displacement required')
        if order is None:order=tuple(range(n))
        if len(order)!=n or sorted(order)!=list(range(n)) or any(type(i) is not int and not isinstance(i,np.integer) for i in order):
            raise SPError('E_USAGE','AO output order must be a complete 0-based permutation')
        # Use one canonical contraction orientation even for the analytic majorants.
        # Reversing bra/ket or Coulomb pair order changes valid unsigned bounds.
        aoi=self.ao
        ij=[(i,j) for i in range(n) for j in range(i+1)]
        pairs=[Pair(aoi[i],aoi[j],x,d,w) for i,j in ij]
        arrays=[np.zeros((3,n,n),dtype=float) for _ in range(3)]+[np.zeros((3,n,n,n,n),dtype=float)]
        for v,(i,j) in zip(pairs,ij):
            for a,z in enumerate(v.one(self.Z,x,d,w)):
                arrays[a][:,i,j]=arrays[a][:,j,i]=z
        for k,(i,j) in enumerate(ij):
            for l in range(k+1):
                p,q=ij[l]
                v=pairs[k].eri(pairs[l],w)
                A=arrays[3]
                A[:,i,j,p,q]=A[:,j,i,p,q]=A[:,i,j,q,p]=A[:,j,i,q,p]=v
                A[:,p,q,i,j]=A[:,q,p,i,j]=A[:,p,q,j,i]=A[:,q,p,j,i]=v
        if not all(np.isfinite(y).all() and np.all(y[2]>=0.) for y in arrays):
            raise SPError('E_NOCONV','Cartesian contracted integrals or segment curvature bounds are not finite')
        if tuple(order)!=tuple(range(n)):
            for i,f in enumerate(arrays):
                for axis in range(1,f.ndim):f=np.take(f,order,axis=axis)
                arrays[i]=f
        return dict(zip(NAMES,arrays))
    def ao_names(self,order=None):
        if order is None:order=range(len(self.ao))
        return [dict(site=self.ao[i].site,shell=self.ao[i].shell,contraction=self.ao[i].contraction,
                     powers=list(self.ao[i].ang),basis_index=i) for i in order]
    def cartesian(self,x,order=None):
        x=np.asarray(x,dtype=float)
        # This is analytic differentiation, not finite differencing x.
        values=[self.evaluate(x,d,0.,order) for d in np.eye(x.size).reshape((x.size,)+x.shape)]
        return {k:np.asarray([v[k][1] for v in values]).reshape(x.shape+values[0][k].shape[1:]) for k in NAMES}
