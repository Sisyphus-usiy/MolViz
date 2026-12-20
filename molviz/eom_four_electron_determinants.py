"""Exact four-electron closed-shell SD residual in a finite moving spin chart."""
import itertools
import math
import numpy as np
from .eom_four_electron_interval import B, b, inf, norm2, SLACK

I4=tuple(range(4))
I8=tuple(range(8))

def cons(q):
    return sum(1<<i for i in q)

def remove(s,i):
    if (s>>i)&1:
        return s^(1<<i),(-1)**((s&((1<<i)-1)).bit_count())
    return s,0

def add(s,i):
    if not (s>>i)&1:
        return s^(1<<i),(-1)**((s&((1<<i)-1)).bit_count())
    return s,0

def apply(s,src,dst):
    z=1
    for i in src:s,k=remove(s,i);z*=k
    for i in dst:s,k=add(s,i);z*=k
    return s,z

def strings(a=2,c=2):
    return [cons(i)|cons(j) for i in itertools.combinations(range(4),a) for j in itertools.combinations(range(4,8),c)]

def orb(n,src,dst,d,incoming):
    M=np.zeros((len(d),len(incoming)))
    for j,s in enumerate(incoming):
        s,v=apply(s,src,dst)
        if v:M[d[s],j]=v
    return M

class Determinants:
    def __init__(self):
        D=self.D=strings()
        ix={v:i for i,v in enumerate(D)}
        self.i=ix[cons([0,1,4,5])]
        E0=np.eye(len(D))[:,self.i]
        rank=np.array([(s & ~D[self.i]).bit_count() for s in D])
        self.rank=rank
        SD=np.flatnonzero((rank>=1)&(rank<=2))
        Splus=sum(orb(4,[j+4],[j],{x:i for i,x in enumerate(strings(3,1))},D) for j in I4)
        S2=self.S2=Splus.T@Splus
        val,U=np.linalg.eigh(S2[np.ix_(SD,SD)])
        U=U[:,val<1.e-9]
        W=self.W=np.zeros((len(D),U.shape[1])); W[SD,:]=U
        X=[]
        for j in SD:
            lost=[k for k in I8 if D[self.i]>>k&1 and not D[j]>>k&1]
            got=[k for k in I8 if D[j]>>k&1 and not D[self.i]>>k&1]
            Q=orb(4,lost,got,ix,D)
            X.append(Q*Q[j,self.i])
        self.G=np.einsum('jp,jab->pab',U,X)
        self.Gcol=self.G[:,:,self.i].T
        self.act=tuple(orb(4,[i+k],[a+k],ix,D) for k in (0,4) for a in (2,3) for i in (0,1))
        self.E={(a,i):self.act[(a-2)*2+i]+self.act[4+(a-2)*2+i] for a in (2,3) for i in (0,1)}
        Z=np.empty((len(W),len(W),16));V=np.zeros((len(W),len(W),256))
        A=list(itertools.product(I4,repeat=2))
        for k,(p,q) in enumerate(A):
            Z[:,:,k]=sum(orb(4,[q+s],[p+s],ix,D) for s in (0,4))
        for k,(p,q,r,s) in enumerate(itertools.product(I4,repeat=4)):
            for e,f in itertools.product((0,4),repeat=2):V[:,:,k]+=.5*orb(4,[q+e,s+f],[r+f,p+e],ix,D)
        self.Hlin=np.concatenate((Z,V),axis=-1).reshape(len(W)**2,-1)
        # Fock stationarity Hessians in real/imaginary collinear alpha,beta
        # nonorthogonality directions, from exact determinant second derivative.
        HG={}
        U=np.column_stack([a[:,self.i] for a in self.act])
        for z in (1,-1):
            K=[a-z*a.T for a in self.act]
            P=z*np.array([[.5*(a@V[:,j]+c@V[:,i]) for j,c in enumerate(K)] for i,a in enumerate(K) for V in (U,)])
            HG[z]=P
        self.hess0=U;self.hess2=HG
        assert (len(D),len(W[0]))==(36,14)
        assert np.max(abs(S2@W))<1.e-12 and np.max(abs(W.T@W-np.eye(14)))<1.e-12
        assert np.max(abs(self.Gcol-W))<1.e-12
        assert max(np.max(abs(G@S2-S2@G)) for G in self.G)<1.e-12
        assert max(np.max(abs(G@J-J@G)) for G in self.G for J in self.G)<1.e-12
    def H(self,h,g):
        M=self.Hlin
        v=np.r_[h.m.ravel(),g.m.ravel()]
        r=np.r_[h.e.ravel(),g.e.ravel()];d=np.r_[h.d.ravel(),g.d.ravel()]
        return B((M@v).reshape(36,36),(abs(M)@r).reshape(36,36),(M@d).reshape(36,36))
    def triplet_screen(self,H):
        U=self.hess0;j=self.i
        block=B(U.T)@H@U
        out=[]
        for p in (1,-1):
            V=self.hess2[p]
            matrix=2.*(block+B(np.einsum('abj,j->ab',V,H.m[:,j]),np.einsum('abj,j->ab',abs(V),H.e[:,j]),np.einsum('abj,j->ab',V,H.d[:,j])))
            e=np.linalg.eigvalsh((matrix.m+matrix.m.T)*.5)
            out.append(float(e[0]-inf(matrix.r)-SLACK))
        return out
    def shift(self,H):
        # Shift by scalar only, removing a large cancellation in exp(-T)Hexp(T).
        return H-float(H.m[self.i,self.i])*np.eye(len(H.m))
    def K(self,t):
        t=b(t)
        return B(np.einsum('p,pij->ij',t.m,self.G),np.einsum('p,pij->ij',t.e,abs(self.G)),np.einsum('p,pij->ij',t.d,self.G))
    def em(self,K):
        # E(T) is nilpotent at order five for four electrons, identically.
        I=np.eye(len(K.m))
        P=((K*.25+I)@K)*(1./3.)+I
        P=(P@K)*.5+I
        return P@K+I
    def state(self,H,t):
        K=self.K(t); A=self.em(-K)@H@self.em(K)
        return A
    def project(self,A,commutator=True):
        U=self.W;j=self.i
        v=A[:,j];f=B(U.T)@v
        J=B(U.T)@A@U-v[j]*np.eye(U.shape[1])
        if commutator:
            # subtract E_mu * similarity-transformed *reference* residual above/within Q;
            # reference scalar contribution was removed separately.
            B1=v-v[j]*np.eye(len(U))[:,j]
            z=np.einsum('ia,pij,j->ap',U,self.G,B1.m,optimize=True)
            r=np.einsum('ia,pij,j->ap',abs(U),abs(self.G),B1.e,optimize=True);d=np.einsum('ia,pij,j->ap',U,self.G,B1.d,optimize=True)
            return f,J-B(z,r,d)
        return J
    def eval(self,H,t):
        return self.project(self.state(H,t))
    def direction(self,H,H1,t,t1):
        A=self.state(H,t)
        K1=self.K(t1)
        # All pure excitation generators commute, so dA = exp(-T) H' exp(T)+[A,T'].
        A1=self.state(H1,t)+A@K1-K1@A
        return self.project(A1)[0],self.project(A1,False)
    def to_sd(self,t1,t2):
        X=np.zeros((len(self.D),len(self.D)))
        for a,i in self.E:
            X+=t1[i,a-2]*self.E[a,i]
            for d,j in self.E:X+=.5*t2[i,j,a-2,d-2]*(self.E[a,i]@self.E[d,j])
        return self.W.T@X[:,self.i]

def contract(center,f,J,inter):
    # X is the affine box around a common parametric center. Correct
    # approximate inversion, including possible solver inaccuracy.
    C=np.linalg.inv(J)
    q=inf((B(np.eye(len(C)))-B(C)@inter).a)+3.e-10
    eta=inf((B(C)@f).a.reshape(-1,1))+3.e-10
    return eta,q

def eigen_info(J,k):
    from scipy.linalg import eig,null_space
    vals,L,R=eig(J,left=True,right=True)
    vals=vals[np.lexsort((vals.imag,vals.real))]
    if max(abs(vals.imag))>1.e-9 or min(vals.real)<=.015: return None
    vals=vals.real
    lamb=float(vals[k])
    A=np.linalg.svd(J-lamb*np.eye(len(J)))[2][-1]
    Q=np.column_stack([A,null_space(A[None,:])])
    sep=float(min(abs(np.delete(vals,k)-lamb)))
    return lamb,Q,sep

def certify_root(J,C,k,L=None):
    X=eigen_info(C,k)
    if X is None:return None
    lam,Q,sep=X;n=len(J.m)
    F=B(Q.T)@J@Q
    F=F-lam*np.eye(n)
    D=F[1:,1:];N=np.linalg.inv(D.m)
    alpha=norm2(N)+SLACK; beta=norm2(D.r)+SLACK
    B0=norm2(F.a[0,1:])+SLACK;C0=norm2(F.a[1:,0])+SLACK
    a=float(F.a[0,0])+SLACK
    large=min(.55*sep,.50/alpha)
    def bound(R):
        den=1.-alpha*(beta+R)
        if den<=0.:return np.inf,np.inf
        w=alpha/den
        return a+B0*C0*w,w
    bigerr,_=bound(large)
    if bigerr>=large:return None
    small=max(1.e-9,1.05*bigerr)
    er,w=bound(small)
    if er>=small or small+.0005>=large or lam-small<=.015:return None
    lru=float(max(0.,1-B0*C0*w*w)/math.hypot(1.,B0*w)/math.hypot(1.,C0*w))
    if lru<.12:return None
    return dict(center=lam, radius=small, exclusion_radius=large, separated_by=large-small, normalized_left_right_lower=lru, dc_inverse_upper=w)
