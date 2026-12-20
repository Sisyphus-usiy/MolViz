"""Signed s-AO integral jets and lightweight interval algebra, four-electron proof."""
from dataclasses import dataclass
import math
import numpy as np
from .eom_two_electron_gaussian import Gaussian, Jet, boys, sq
from . import eom_cartesian as limits

SLACK=2.e-12

def ao_jets(self,xyz,delta,w=0.):
    a,b=self.a,self.b
    X=xyz[self.site];d=delta[self.site]
    u,v=self.u[:,:,None],self.v[:,:,None]
    x,g,lo,hi,d1,d2=sq(X[a,None,:]-X[b,None,:],d[a,None,:]-d[b,None,:],w)
    mu=self.mu
    g0=np.exp(-mu*x);L=np.exp(-mu*lo)
    D=Jet(g0,-mu*g0*g,[L,mu*L*d1,L*(mu*mu*d1*d1+mu*d2)])
    K=(3-2*mu*x)*g0
    m1=mu*np.maximum(abs(5-2*mu*lo),abs(5-2*mu*hi))*L
    m2=mu*mu*np.maximum(abs(7-2*mu*lo),abs(7-2*mu*hi))*L
    kin=Jet(K,mu*(2*mu*x-5)*g0*g,
            [np.maximum(abs(3-2*mu*lo),abs(3-2*mu*hi))*L,m1*d1,m2*d1*d1+m1*d2])
    sums=lambda z:z.sum(axis=-1)
    h=kin.scale(self.ws*mu).linear(sums)
    S=D.scale(self.ws).linear(sums)
    P=u*X[a,None,:]+v*X[b,None,:]
    dP=u*d[a,None,:]+v*d[b,None,:]
    for z,r,t in zip(self.Z,xyz,delta):
        J=boys(P-r,dP-t,w,self.P)
        h=h.add((D*J).scale(-z*self.wv).linear(sums))
    Rp=P.reshape(-1,3);V=dP.reshape(-1,3)
    R=boys(Rp[:,None,:]-Rp[None,:,:],V[:,None,:]-V[None,:,:],w,self.PQ)
    V=D.linear(lambda x:x.reshape(-1,1))*D.linear(lambda x:x.reshape(1,-1))
    def ERI(y):
        a=y.reshape(len(self.a),self.K,len(self.a),self.K).sum(axis=(1,3));z=self.ix
        return a[z[:,:,None,None],z[None,None,:,:]].transpose(0,2,1,3).reshape(self.n**2,self.n**2)
    rep=(V*R).scale(self.wr).linear(ERI)
    S=S.linear(lambda x:x[self.ix]);h=h.linear(lambda x:x[self.ix])
    rr=rep.linear(lambda x:x.reshape(self.n,self.n,self.n,self.n).transpose(0,2,1,3))
    return S,h,rr

@dataclass
class B:
    """Signed affine model m + u*d + error, |u|<=1, absolute error e."""
    m: np.ndarray
    e: np.ndarray
    d: np.ndarray
    __array_priority__=10000
    def __init__(self,m,r=0.,d=0.):
        self.m=np.asarray(m,dtype=float)
        self.e=np.broadcast_to(np.asarray(r,dtype=float),self.m.shape)
        self.d=np.broadcast_to(np.asarray(d,dtype=float),self.m.shape)
    @property
    def r(self):return abs(self.d)+self.e
    @property
    def a(self):return abs(self.m)+self.r
    @property
    def T(self):return B(self.m.T,self.e.T,self.d.T)
    def __add__(self,x):
        x=b(x)
        return B(self.m+x.m,self.e+x.e,self.d+x.d)
    __radd__=__add__
    def __neg__(self):return B(-self.m,self.e,-self.d)
    def __sub__(self,x):return self+-b(x)
    def __rsub__(self,x):return b(x)+-self
    def __mul__(self,x):
        x=b(x)
        return B(self.m*x.m,abs(self.d*x.d)+(abs(self.m)+abs(self.d))*x.e+self.e*x.a,
                 self.m*x.d+self.d*x.m)
    __rmul__=__mul__
    def __matmul__(self,x):
        x=b(x)
        return B(self.m@x.m,abs(self.d)@abs(x.d)+(abs(self.m)+abs(self.d))@x.e+self.e@x.a,
                 self.m@x.d+self.d@x.m)
    def __getitem__(self,i):return B(self.m[i],self.e[i],self.d[i])
    def transpose(self,*axes):return B(self.m.transpose(*axes),self.e.transpose(*axes),self.d.transpose(*axes))
    def sum(self,*args,**kwargs):return B(self.m.sum(*args,**kwargs),self.e.sum(*args,**kwargs),self.d.sum(*args,**kwargs))

def b(x):return x if isinstance(x,B) else B(x)
def inf(A):return float(np.linalg.norm(A,np.inf))
def norm2(A):return float(np.linalg.norm(A,2))

def ei(s,*args):
    args=list(map(b,args))
    m=np.einsum(s,*(v.m for v in args),optimize=False)
    d=np.zeros_like(m); E=np.zeros_like(m)
    if len(args)==1:
        o=args[0]
        return B(m,np.einsum(s,o.e),np.einsum(s,o.d))
    if not any(np.any(v.r) for v in args):return B(m)
    # Assign terms uniquely to either their first remainder or first two
    # signed degree-one variables. No subtraction of absolute coefficients.
    for i,v in enumerate(args):
        if np.any(v.d):
            d+=np.einsum(s,*[a.d if j==i else a.m for j,a in enumerate(args)],optimize=False)
        if np.any(v.e):
            E+=np.einsum(s,*[(abs(a.m)+abs(a.d)) if j<i else (v.e if j==i else a.a)
                           for j,a in enumerate(args)],optimize=False)
        for k in range(i+1,len(args)):
            if np.any(v.d) and np.any(args[k].d):
                E+=np.einsum(s,*[abs(a.d) if j==i or j==k else
                              (abs(a.m) if j<k else abs(a.m)+abs(a.d)) for j,a in enumerate(args)],optimize=False)
    return B(m,E,d)

def inv_center(M):
    """Matrix inverse Taylor expansion at the signed center."""
    P=np.linalg.inv(M.m)
    V=abs(P);N=V@M.r
    if inf(N)>=.95:return None
    remainder=V@M.e@V+np.linalg.solve(np.eye(len(P))-N,N@N@V)
    return B(P,remainder,-P@M.d@P)

def half_inv(M):
    # Matrix Stieltjes resolvent Taylor expansion at the signed midpoint.
    m,U=np.linalg.eigh((M.m+M.m.T)*.5)
    t=norm2(M.r)+SLACK
    lower=float(min(m)-t-SLACK)
    if lower<=.2:return None
    q=np.sqrt(m)
    A=abs(U)
    D=1./(q[:,None]*q[None,:]*(q[:,None]+q[None,:]))
    # Resolvent quadratic remainder: (2/pi) int_0^inf (a+x^2)^(-3) dx = 3/(8*a^2.5).
    return B((U/q)@U.T,A@(D*(A.T@M.e@A))@A.T+.375*t*t/lower**2.5+SLACK,
             -U@(D*(U.T@M.d@U))@U.T)

def mo_transform(h,g,U):
    v=U.T@h@U
    z=ei('pqrs,pa->aqrs',g,U)
    z=ei('aqrs,qb->abrs',z,U)
    z=ei('abrs,rc->abcs',z,U)
    z=ei('abcs,sd->abcd',z,U)
    return v,z

def polar_point(S):
    e,U=np.linalg.eigh(S)
    if min(e)<=.2 or not np.all(np.isfinite(e)):raise limits.EOMCartesianError('E_NOCONV','Moving AO metric is not well conditioned')
    return (U/np.sqrt(e))@U.T

def base_ao(model,x,d,w):
    Q=B(model.C0)
    A=ao_jets(model.gauss,x,d,w)
    raw=[B(a.v,.5*w*w*a.m[2]+SLACK,w*a.g) for a in A]
    S=Q.T@raw[0]@Q
    P=half_inv(S)
    if P is None:return None
    return mo_transform(raw[1],raw[2],Q@P)

def cayley(x):
    x=b(x)
    def lift(v,sign):
        out=np.zeros((4,4));out[2:,:2]=v.reshape(2,2);out[:2,2:]=sign*out[2:,:2].T
        return out
    K=B(lift(x.m,-1),lift(x.e,1),lift(x.d,-1))
    H=inv_center(np.eye(4)-K)
    if H is None:return None
    Q=H@K+H
    return K,H,Q

def fock(h,g):
    G=2.*ei('pqii->pq',g[:,:,:2,:2])-ei('piiq->pq',g[:,:2,:2,:])
    return (h+G)[2:,:2]

def fock_eval(h,g,x,diff=True):
    F=cayley(x)
    if F is None:return None
    K,L,Q=F
    a,z=mo_transform(h,g,Q)
    G=fock(a,z)
    if not diff:return G,a,z,Q
    ders=[]
    for k in range(4):
        X=np.zeros((4,4));u,v=divmod(k,2)
        X[2+u,v]=1.;X[v,2+u]=-1.
        O=Q.T@(2.*(L@X@L))
        # AO/MO orbital derivative in the current orthonormal frame.
        da=O.T@a+a@O
        dz=ei('pa,pbcd->abcd',O,z)+ei('pb,apcd->abcd',O,z)+ei('pc,abpd->abcd',O,z)+ei('pd,abcp->abcd',O,z)
        ders.append(fock(da,dz))
    J=B(*[np.array([getattr(v,k).ravel() for v in ders]).T for k in ("m","e","d")])
    return B(G.m.ravel(),G.e.ravel(),G.d.ravel()),J,a,z,Q
