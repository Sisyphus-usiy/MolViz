"""Banded-size signed affine sparse CCSD/EOM interval actions for a real 4e s/p chart."""
import numpy as np
from .eom_four_electron_interval import B,half_inv,ei,fock,mo_transform,inv_center,SLACK
from .sparse_four_electron_cc import FourElectronGraph
from .eom_four_electron_segment import Error
SPAD=1.e-12  # binary64 source-integral pad; independently audited for this small basis

def abs_sparse(A):
    return type(A)((abs(A.data),A.indices,A.indptr),shape=A.shape)

class S:
    """Signed affine CSR operator: M0 + u M1 + interval with nonnegative CSR bound."""
    def __init__(self,m,d,e):
        self.m,self.d,self.e=m,d,e
        self.ad=abs_sparse(d)
        self.am=abs_sparse(m)
        self.a=self.am+self.ad
    def apply(self,V):
        if not isinstance(V,B):V=B(V)
        return B(self.m@V.m,self.ad@abs(V.d)+self.a@V.e+self.e@V.a,
                 self.m@V.d+self.d@V.m)

def sparse_h(G,h,g,shift=True):
    from scipy.sparse import csr_matrix
    P=G.hg
    def fill(q):
        x=np.r_[getattr(h,q).ravel(),getattr(g,q).ravel()]
        return np.bincount(P.target,weights=(abs(P.signs) if q=='e' else P.signs)*x[P.source],minlength=len(P.cols))
    m,d,e=[fill(k) for k in ('m','d','e')]
    # Removing a single signed scalar times the identity leaves CC residual
    # and excitation Jacobians unchanged; the remainder stays untouched.
    if shift:
        pos=[]
        for i in range(P.dimension):
            j=P.ptr[i]+int(np.searchsorted(P.cols[P.ptr[i]:P.ptr[i+1]],i))
            pos.append(j)
        r=pos[G.i];m-=np.bincount(pos,weights=np.full(len(pos),m[r]),minlength=len(P.cols))
        d-=np.bincount(pos,weights=np.full(len(pos),d[r]),minlength=len(P.cols))
    return S(*[csr_matrix((x,P.cols,P.ptr),shape=(P.dimension,P.dimension)) for x in (m,d,e)])

def Tgraph(G,t):
    from scipy.sparse import csr_matrix
    def q(k):
        hold=getattr(t,k)
        field=(abs(G.U) if k=='e' else G.U)@hold
        weights=abs(G.sign) if k=='e' else G.sign
        data=(field[G.raw]*weights)[G.val_order]
        return csr_matrix((data,G.Xcol,G.ptr),shape=(G.nd,G.nd))
    return S(*[q(k) for k in ('m','d','e')])

def ex(T,x,sign):
    z=x if isinstance(x,B) else B(x);v=z
    for j in range(1,5):
        v=T.apply(v)*(sign/j);z=z+v
    return z

class Enclosure:
    def __init__(self,G,H,t):
        self.G,self.H=G,H
        self.T=Tgraph(G,t if isinstance(t,B) else B(t))
        self.r0=self.apply(G.e0)
    def apply(self,x):
        return ex(self.T,self.H.apply(ex(self.T,x,1.)),-1.)
    def drop(self,v):
        return B(self.G.U.T@v.m[self.G.sd],abs(self.G.U.T)@v.e[self.G.sd],self.G.U.T@v.d[self.G.sd])
    def residual(self):
        return self.drop(self.r0)
    def J(self,mode,identity_only=False):
        G=self.G;I=np.eye(G.size)
        cols=[]
        for k in range(0,G.size,6):
            Q=I[:,k:k+6]
            v=self.apply(G.lift(Q))
            if mode=='residual':
                xx=[]
                for q in Q.T:
                    M=G.K(q)
                    u=self.r0
                    xx.append(B(M@u.m,abs_sparse(M)@u.e,M@u.d))
                v=v-stack(xx)
            t=self.drop(v)
            if mode=='eom':t=t-self.r0[G.i]*Q
            cols.append(t)
        return B(np.hstack([x.m for x in cols]),np.hstack([x.e for x in cols]),np.hstack([x.d for x in cols]))

def stack(c):
    return B(*[np.column_stack([getattr(v,k) for v in c]) for k in ('m','e','d')])

def cayley(x,n):
    x=x if isinstance(x,B) else B(x)
    def form(v,sgn):
        K=np.zeros((n,n));K[2:,:2]=v.reshape(n-2,2);K[:2,2:]=sgn*K[2:,:2].T
        return K
    K=B(form(x.m,-1),form(x.e,1),form(x.d,-1))
    L=inv_center(np.eye(n)-K)
    if L is None:return None
    return L,L@K+L

def orb_response(a,z,x):
    n=len(a.m);Y=cayley(x,n)
    if Y is None:raise Error('E_NOCONV','Sparse s/p orbital Cayley chart could not be bounded')
    L,Q=Y;ret=[]
    for i in range(2*(n-2)):
        X=np.zeros((n,n));p,q=divmod(i,2);X[p+2,q]=1.;X[q,p+2]=-1.
        O=Q.T@(2.*L@X@L)
        hp=O.T@a+a@O
        gp=ei('pa,pbcd->abcd',O,z)+ei('pb,apcd->abcd',O,z)+ei('pc,abpd->abcd',O,z)+ei('pd,abcp->abcd',O,z)
        ret.append((hp,gp))
    return ret

def fock_eval(h,g,x):
    Y=cayley(x,len(h.m))
    if Y is None:return None
    L,Q=Y;a,z=mo_transform(h,g,Q)
    G=fock(a,z)
    s=lambda T:B(T.m.ravel(),T.e.ravel(),T.d.ravel())
    return s(G),stack([s(fock(i,j)) for i,j in orb_response(a,z,x)]),a,z,Q

def box_ao(model,raw,w):
    S,K,V,U=[B(q[0],.5*w*w*q[2]+SPAD,w*q[1]) for q in raw]
    C=B(model.C0)
    M=C.T@S@C;P=half_inv(M)
    if P is None:return None
    return mo_transform(K+V,U,C@P)

def stability_actions(G):
    """Small nuclear-orbital Hessian dual, built only on the first-column response."""
    from .sparse_four_electron_cc import action
    from scipy.sparse import csr_matrix
    idx={s:i for i,s in enumerate(G.D)}
    A=[]
    n=G.n
    for p in (0,n):
        for a in range(2,n):
            for i in (0,1):
                r=[];c=[];z=[]
                for j,v in enumerate(G.D):
                    q,k=action(v,[i+p],[a+p])
                    if k:r.append(idx[q]);c.append(j);z.append(k)
                A.append(csr_matrix((z,(r,c)),shape=(G.nd,G.nd)))
    U=np.column_stack([X@G.e0 for X in A])
    V=[]
    for z in (1,-1):
        K=[X-z*X.T for X in A]
        V.append(z*np.array([[.5*(a@U[:,j]+b@U[:,i]) for j,b in enumerate(K)] for i,a in enumerate(K)]))
    return U,V

def rhf_stability(model,H):
    U,C=model.orb
    v=H.apply(model.det.e0)
    B0=B(U.T)@H.apply(U)
    signs=[]
    for V in C:
        X=2.*(B0+B(np.einsum('abi,i->ab',V,v.m),np.einsum('abi,i->ab',abs(V),v.e),
                    np.einsum('abi,i->ab',V,v.d)))
        signs.append(float(np.linalg.eigvalsh((X.m+X.m.T)*.5)[0]-np.linalg.norm(X.r,np.inf)-SPAD))
    return signs

def root_box(J,C,root):
    """Independent nested Schur discs with a bounded search for tighter radii."""
    import math
    from .eom_four_electron_determinants import eigen_info
    info=eigen_info(C,root)
    if info is None:return None
    lam,Q,sep=info
    F=B(Q.T)@J@Q-lam*np.eye(len(J.m))
    D=F[1:,1:];iD=np.linalg.inv(D.m)
    norm=lambda P:float(np.linalg.norm(P,2))+2.e-12
    alpha=norm(iD);beta=norm(D.r);a=float(F.a[0,0])+2.e-12
    b,c=norm(F.a[0,1:]),norm(F.a[1:,0])
    largest=min(.55*sep,.50/alpha)
    def test(R):
        d=1.-alpha*(beta+R)
        if d<=0.:return math.inf,math.inf
        m=alpha/d
        return a+b*c*m,m
    for f in (1.,.85,.7,.55,.4,.25):
        R=f*largest
        T,_=test(R)
        if T>=R:continue
        r=max(1.e-9,1.12*test(0.)[0])
        for i in range(14):
            g,m=test(r)
            if g<r and r+.0005<R and lam-r>.015:
                lr=max(0.,1.-b*c*m*m)/math.hypot(1.,b*m)/math.hypot(1.,c*m)
                if lr<.12:break
                return dict(center=lam,radius=r,exclusion_radius=R,separated_by=R-r,
                            normalized_left_right_lower=lr,dc_inverse_upper=m)
            if g>=R or r+.0005>=R:break
            r=max(1.e-9,1.12*g)
    return None
