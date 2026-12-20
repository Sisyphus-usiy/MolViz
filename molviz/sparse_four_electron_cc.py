"""Sparse fermionic Slater–Condon and exact finite CCSD/EOM residual actions.

Fixed four-electron M_s=0 sector. No excitation-generator by determinant-square
arrays, no dense Slater–Condon integrals design. A small amplitude-space dense
Jacobian can be assembled through bounded column streams when explicitly asked.
"""
from dataclasses import dataclass
from itertools import combinations
import numpy as np

class SparseCCError(ValueError):
    def __init__(self,code,message):
        super().__init__(message);self.code=code

def need(X,message,code='E_USAGE'):
    if not X:raise SparseCCError(code,message)

def mask(I):
    return sum(1<<i for i in I)

def sign_below(s,i):
    return (-1)**((s&((1<<i)-1)).bit_count())

def action(s,remove,add):
    c=1
    for p in remove:
        if not ((s>>p)&1):return s,0
        c*=sign_below(s,p);s^=1<<p
    for p in add:
        if ((s>>p)&1):return s,0
        c*=sign_below(s,p);s^=1<<p
    return s,c

def strings(n,a=2,b=2):
    return [mask(A)|mask(B) for A in combinations(range(n),a) for B in combinations(range(n,2*n),b)]

def supabs(M):
    return float(np.max(abs(M)))

def sparse_absmax(H):
    return float(np.max(abs(H.data))) if H.nnz else 0.

@dataclass
class HGraph:
    """Fixed CSR positions and signed integral coefficient references."""
    n:int
    dimension:int
    ptr:np.ndarray
    cols:np.ndarray
    target:np.ndarray
    source:np.ndarray
    signs:np.ndarray
    def form(self,h,g):
        from scipy.sparse import csr_matrix
        n=self.n
        h=np.asarray(h);g=np.asarray(g)
        need(h.shape==(n,n) and g.shape==(n,n,n,n) and not np.iscomplexobj(h) and not np.iscomplexobj(g)
             and np.isfinite(h).all() and np.isfinite(g).all(),'Expected finite real h and chemists ERI in the selected 4e orbital model')
        need(supabs(h-h.T)<=2.e-9 and supabs(g-g.swapaxes(0,1))<=2.e-9 and supabs(g-g.swapaxes(2,3))<=2.e-9
             and supabs(g-g.transpose(2,3,0,1))<=2.e-9,'Hermitian one-body or chemist ERI index symmetry failed')
        v=np.r_[h.ravel(),g.ravel()]
        d=np.bincount(self.target,weights=self.signs*v[self.source],minlength=len(self.cols))
        A=csr_matrix((d,self.cols,self.ptr),shape=(self.dimension,self.dimension))
        need(sparse_absmax(A-A.T)<=1.e-8,'Slater–Condon Hermiticity was not retained','E_NOCONV')
        return A

def hgraph(n,D,idx):
    """Slater–Condon signs in a single spin-orbital order, independently of CC."""
    nr=len(D);dn=n*n
    slots=[];terms=[]
    def v(p,q,r,s):
        return dn+(((p%n)*n+q%n)*n+r%n)*n+s%n
    def put(R,C,parts):
        K=len(slots);slots.append((R,C))
        terms.extend((K,I,s) for I,s in parts)
    for j,s in enumerate(D):
        o=[p for p in range(2*n) if s>>p&1]
        u=[p for p in range(2*n) if not s>>p&1]
        A=[((p%n)*n+p%n,1) for p in o]
        # Each distinct unordered occupied pair contributes once.
        for i,k in combinations(o,2):
            A.append((v(i,i,k,k),1))
            if i//n==k//n:A.append((v(i,k,k,i),-1))
        put(j,j,A)
        for i in o:
            for a in u:
                if i//n!=a//n:continue
                S,z=action(s,[i],[a])
                A=[((a%n)*n+i%n,z)]
                for k in o:
                    if k==i:continue
                    A.append((v(a,i,k,k),z))
                    if a//n==k//n:A.append((v(a,k,k,i),-z))
                put(idx[S],j,A)
        for i,k in combinations(o,2):
            for a,b in combinations(u,2):
                S,z=action(s,[i,k],[b,a])
                A=[]
                if a//n==i//n and b//n==k//n:A.append((v(a,i,b,k),z))
                if a//n==k//n and b//n==i//n:A.append((v(a,k,b,i),-z))
                if A:put(idx[S],j,A)
    p=np.array(slots,dtype=np.int32)
    ix=np.lexsort((p[:,1],p[:,0]))
    need(len(p)==len(np.unique(p[:,0]*nr+p[:,1])),'Repeated sparse Slater–Condon positions','E_NOCONV')
    select=np.empty(len(ix),np.int32);select[ix]=np.arange(len(ix),dtype=np.int32)
    t=np.array(terms,dtype=np.int32)
    ptr=np.r_[0,np.cumsum(np.bincount(p[ix,0],minlength=nr))].astype(np.int32)
    return HGraph(n,nr,ptr,p[ix,1],select[t[:,0]],t[:,1],t[:,2].astype(np.int8))

class FourElectronGraph:
    """Spin sector and pure-excitation coefficient graphs fixed by n orbitals."""
    def __init__(self,n):
        from scipy.sparse import csr_matrix
        need(type(n) is int and 4<=n<=7,'Sparse four-electron internal graph admits four to seven spatial orbitals')
        self.n=n
        D=self.D=strings(n);idx={v:i for i,v in enumerate(D)}
        ref=self.ref=mask((0,1,n,n+1));self.i=idx[ref];self.nd=len(D)
        self.rank=np.array([(s & ~ref).bit_count() for s in D])
        self.sd=np.flatnonzero((self.rank>=1)&(self.rank<=2))
        self.e0=np.zeros(self.nd);self.e0[self.i]=1.
        Dy=strings(n,3,1);idy={v:i for i,v in enumerate(Dy)}
        row=[];col=[];sign=[]
        for j,S in enumerate(D):
            for a in range(n):
                s,t=action(S,[a+n],[a])
                if t:row.append(idy[s]);col.append(j);sign.append(t)
        Splus=csr_matrix((sign,(row,col)),shape=(len(Dy),len(D)))
        self.S2=(Splus.T@Splus).tocsr()
        st=self.S2[self.sd,:][:,self.sd].toarray()
        s,U=np.linalg.eigh(st);self.U=U[:,s<1.e-9];self.size=self.U.shape[1]
        need(self.size==2*(n-2)+(2*(n-2))*(2*(n-2)+1)//2 and min(s)>-1.e-9 and supabs(st@self.U)<1.e-10,
             'Exact Ms=0 spin-sector block did not yield the expected singlet SD subspace','E_NOCONV')
        self.hg=hgraph(n,D,idx)
        row=[];col=[];raw=[];sign=[]
        for l,k in enumerate(self.sd):
            v=D[k];occ=[i for i in range(2*n) if (ref&~v)>>i&1];vir=[i for i in range(2*n) if (v&~ref)>>i&1]
            if len(occ)!=len(vir):raise AssertionError('true particle conserving excitation')
            S,z0=action(ref,occ,vir[::-1])
            assert S==v and z0 in (-1,1)
            for j,s in enumerate(D):
                S,z=action(s,occ,vir[::-1])
                if z:
                    a=idx[S]
                    assert self.rank[a]>self.rank[j]
                    row.append(a);col.append(j);raw.append(l);sign.append(z*z0)
        self.row=np.array(row,dtype=np.int32);self.col=np.array(col,dtype=np.int32)
        self.raw=np.array(raw,dtype=np.int32);self.sign=np.array(sign,dtype=np.int8)
        self.val_order=np.lexsort((self.col,self.row))
        c=self.row*self.nd+self.col
        assert len(np.unique(c))==len(c)
        self.ptr=np.r_[0,np.cumsum(np.bincount(self.row,minlength=self.nd))].astype(np.int32)
        self.Xcol=self.col[self.val_order].astype(np.int32,copy=True)
        self.oneops={}
        for a in range(2,n):
            for i in (0,1):
                r=[];c=[];d=[]
                for k in (0,n):
                    for j,s in enumerate(D):
                        S,z=action(s,[i+k],[a+k])
                        if z:r.append(idx[S]);c.append(j);d.append(z)
                self.oneops[a,i]=csr_matrix((d,(r,c)),shape=(self.nd,self.nd))
    def store_bytes(self):
        a=[self.rank,self.sd,self.U,self.e0,self.row,self.col,self.raw,self.sign,self.val_order,self.ptr,self.Xcol,
           self.hg.ptr,self.hg.cols,self.hg.target,self.hg.source,self.hg.signs]
        return sum(v.nbytes for v in a)+sum(v.data.nbytes+v.indices.nbytes+v.indptr.nbytes
                       for v in (self.S2,*self.oneops.values()))
    def hamiltonian(self,h,g):
        return self.hg.form(h,g)
    def K(self,t):
        from scipy.sparse import csr_matrix
        u=self.U@t
        data=(self.sign*u[self.raw])[self.val_order]
        return csr_matrix((data,self.Xcol,self.ptr),shape=(self.nd,self.nd))
    def lift(self,t):
        t=np.asarray(t)
        w=np.zeros((self.nd,)+t.shape[1:],dtype=t.dtype)
        w[self.sd]=self.U@t
        return w
    def drop(self,w):
        return self.U.T@w[self.sd]
    def dual_action(self,left,right):
        v=np.bincount(self.raw,weights=self.sign*left[self.row]*right[self.col],minlength=len(self.sd))
        return self.U.T@v
    def to_sd(self,t1,t2):
        # Spin-free T1 + 1/2 sum tij^ab E_ai E_bj, same reference
        # intermediate-normalization convention as stock restricted CC.
        r=np.zeros(self.nd)
        one={k:v@self.e0 for k,v in self.oneops.items()}
        for (a,i),P in self.oneops.items():
            r+=t1[i,a-2]*one[a,i]
            S=np.zeros(self.nd)
            for (b,j),w in one.items():S+=t2[i,j,a-2,b-2]*w
            r+=.5*(P@S)
        return self.drop(r)

def expo(T,x,sgn):
    y=x.copy();u=x
    for j in range(1,5):
        u=(sgn/j)*(T@u)
        y+=u
    return y

class State:
    """Fixed CC amplitudes and exact sparse actions in the full determinant sector."""
    def __init__(self,G,H,t):
        self.G,self.H=G,H
        self.t=np.asarray(t,dtype=float)
        need(self.t.shape==(G.size,) and np.isfinite(self.t).all(),'Invalid singlet CCSD amplitude vector')
        self.T=G.K(self.t)
        self.ref=self.apply(G.e0)
        self.residual=G.drop(self.ref)
        self.energy=float(self.ref[G.i])
    def apply(self,x,transpose=False):
        if transpose:return expo(self.T.T,self.H.T@expo(self.T.T,x,-1.),1.)
        return expo(self.T,self.H@expo(self.T,x,1.),-1.)
    def dapply(self,x,v):
        V=self.G.K(v)
        return self.apply(V@x)-V@self.apply(x)
    def jvp(self,v):
        u=self.G.K(v)
        return self.G.drop(self.apply(self.G.lift(v))-u@self.ref)
    def vjp(self,l):
        w=self.G.lift(l)
        return self.G.drop(self.apply(w,True))-self.G.dual_action(w,self.ref)
    def residual_bilinear(self,u,v):
        """Exact CC residual second variation at *fixed* one-/two-body integrals."""
        U=self.G.K(u);V=self.G.K(v);x=self.G.e0
        w=self.apply(V@(U@x))-V@self.apply(U@x)-U@self.apply(V@x)+U@(V@self.ref)
        return self.G.drop(w)
    def jac(self,mode='residual',batch=6):
        need(type(batch) is int and 1<=batch<=8 and mode in ('residual','eom'),'Column batches limited to 1–8, exact residual or off-shell EOM')
        p=self.G.size;J=np.empty((p,p));eye=np.eye(p)
        for k in range(0,p,batch):
            V=eye[:,k:k+batch]
            out=self.apply(self.G.lift(V))
            if mode=='residual':
                for j,v in enumerate(V.T):out[:,j]-=self.G.K(v)@self.ref
            J[:,k:k+batch]=self.G.drop(out)
        if mode=='eom':J-=self.energy*eye
        return J
    def pair(self,ordinal):
        from scipy.linalg import eig
        J=self.jac('eom')
        e,L,R=eig(J,left=True,right=True)
        i=np.lexsort((e.imag,e.real))[ordinal]
        r=R[:,i].real;l=L[:,i].real
        Q=abs(np.delete(e,i)-e[i]);q=float(min(Q))
        den=float(l@r)
        need(abs(e[i].imag)<1.e-9 and e[i].real>.015 and q>.0005 and abs(den)>.12 and
             supabs(J@r-e[i].real*r)<8.e-8 and supabs(J.T@l-e[i].real*l)<8.e-8,
             'Requested EOM singlet is not simple, positive and biorthogonal in this local chart','E_NOCONV')
        return J,float(e[i].real),l,r,den,q
    def eom_adjoint(self,l,r,den):
        # d(Ecc+omega)/dt: Ecc terms cancel exactly; derivative of A=[Hbar,X].
        w=self.G.lift(l/den);v=self.G.lift(r)
        partial=self.G.dual_action(self.apply(w,True),v)-self.G.dual_action(w,self.apply(v))
        M=self.jac()
        z=np.linalg.solve(M.T,partial)
        return z,partial
    def fixed_orbital_derivative(self,Hprime,l,r,den,z):
        # Differentiating exp(-T)Hexp(T) at fixed t and contracting the
        # true amplitude adjoint. No derivative of the orbital reference.
        G=self.G
        vp=expo(self.T,G.lift(r),1.);up=expo(self.T,G.e0,1.)
        w=expo(self.T.T,G.lift(l/den),-1.);x=expo(self.T.T,G.lift(z),-1.)
        return float(w@(Hprime@vp)-x@(Hprime@up))

def solve(G,H,seed=None):
    if seed is None:seed=np.zeros(G.size)
    t=np.asarray(seed,dtype=float)
    for k in range(26):
        W=State(G,H,t);e=float(np.linalg.norm(W.residual))
        if e<3.e-12:return W,k
        J=W.jac()
        dt=np.linalg.solve(J,-W.residual)
        if max(abs(dt))>.45:
            dt=dt*(.45/max(abs(dt)))
        for i in range(9):
            y=t+(.5**i)*dt
            if np.linalg.norm(State(G,H,y).residual)<(1.-1.e-4*.5**i)*e:
                t=y;break
        else:break
    raise SparseCCError('E_NOCONV','Sparse exact SD residual Newton solve did not converge; no other branch inferred')
