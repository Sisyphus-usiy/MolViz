"""Signed sparse closed-shell excitation algebra qualified at 6e/6 real orbitals."""
from itertools import combinations
import numpy as np
from scipy.sparse import csr_matrix
from .sparse_four_electron_cc import (FourElectronGraph,State,action,strings,mask,hgraph,
                                      need,supabs,SparseCCError)

class ClosedShellGraph(FourElectronGraph):
    """Occupation-rank generalization; four-electron graphs are parity controls."""
    def __init__(self,n,occ):
        need(type(n) is int and type(occ) is int and ((occ==3 and n==6) or (occ==2 and 4<=n<=7)),
             'Six-electron sparse scope is six spatial AOs; four-electron graphs are internal parity controls')
        self.n=n;self.occ=occ;self.degree=min(2*occ,2*(n-occ))
        D=self.D=strings(n,occ,occ);idx={s:i for i,s in enumerate(D)}
        ref=self.ref=mask([*range(occ),*range(n,n+occ)]);self.i=idx[ref];self.nd=len(D)
        self.rank=np.array([(s&~ref).bit_count() for s in D])
        self.sd=np.flatnonzero((self.rank>=1)&(self.rank<=2))
        self.e0=np.zeros(self.nd);self.e0[self.i]=1.
        next_D=strings(n,occ+1,occ-1);next_i={s:i for i,s in enumerate(next_D)}
        row=[];col=[];sgn=[]
        for j,s in enumerate(D):
            for a in range(n):
                u,sign=action(s,(a+n,),(a,))
                if sign:row.append(next_i[u]);col.append(j);sgn.append(sign)
        plus=csr_matrix((sgn,(row,col)),shape=(len(next_D),self.nd))
        self.S2=(plus.T@plus).tocsr()
        block=self.S2[self.sd,:][:,self.sd].toarray()
        root,U=np.linalg.eigh(block);self.U=U[:,root<1.e-9];self.size=self.U.shape[1]
        k=occ*(n-occ)
        need(self.size==k+k*(k+1)//2 and min(root)>-1.e-9 and supabs(block@self.U)<1.e-10 and
            supabs(self.U.T@self.U-np.eye(self.size))<1.e-10,'True spin-singlet restricted SD basis did not close','E_NOCONV')
        self.hg=hgraph(n,D,idx)
        row=[];col=[];raw=[];sgn=[]
        for p,q in enumerate(self.sd):
            dest=D[q]
            removed=tuple(i for i in range(2*n) if (ref&~dest)>>i&1)
            added=tuple(i for i in reversed(range(2*n)) if (dest&~ref)>>i&1)
            d,sign0=action(ref,removed,added)
            need(d==dest and sign0!=0,'Failed signed reference normalization','E_NOCONV')
            for j,s in enumerate(D):
                d,sign=action(s,removed,added)
                if sign:
                    a=idx[d]
                    need(self.rank[a]==self.rank[j]+len(removed),'Cluster is not strictly rank raising','E_NOCONV')
                    row.append(a);col.append(j);raw.append(p);sgn.append(sign*sign0)
        self.row=np.array(row,dtype=np.int32);self.col=np.array(col,dtype=np.int32)
        self.raw=np.array(raw,dtype=np.int32);self.sign=np.array(sgn,dtype=np.int8)
        self.val_order=np.lexsort((self.col,self.row))
        need(len(np.unique(self.row*self.nd+self.col))==len(self.row),
             'Excitation sparse positions are not uniquely signed','E_NOCONV')
        self.ptr=np.r_[0,np.cumsum(np.bincount(self.row,minlength=self.nd))].astype(np.int32)
        self.Xcol=self.col[self.val_order].astype(np.int32,copy=True)
        self.oneops={}
        for a in range(occ,n):
            for i in range(occ):
                row=[];col=[];sgn=[]
                for spin in (0,n):
                    for j,s in enumerate(D):
                        d,sign=action(s,(i+spin,),(a+spin,))
                        if sign:row.append(idx[d]);col.append(j);sgn.append(sign)
                self.oneops[a,i]=csr_matrix((sgn,(row,col)),shape=(self.nd,self.nd))
    def to_sd(self,t1,t2):
        r=np.zeros(self.nd)
        one={k:P@self.e0 for k,P in self.oneops.items()}
        for (a,i),P in self.oneops.items():
            r+=t1[i,a-self.occ]*one[a,i]
            s=np.zeros(self.nd)
            for (b,j),w in one.items():s+=t2[i,j,a-self.occ,b-self.occ]*w
            r+=.5*(P@s)
        return self.drop(r)

def exp_action(T,x,sgn,degree):
    # Rank guarantees exact zero at degree + 1, including for the transpose.
    y=x.copy();u=x
    for j in range(1,degree+1):
        u=(sgn/j)*(T@u);y+=u
    return y

class ClosedShellState(State):
    """Inherited SD commutators with the correct, count-derived exponential."""
    def apply(self,x,transpose=False):
        T=self.T.T if transpose else self.T;H=self.H.T if transpose else self.H
        d=self.G.degree
        if transpose:return exp_action(T,H@exp_action(T,x,-1.,d),1.,d)
        return exp_action(T,H@exp_action(T,x,1.,d),-1.,d)
    def fixed_orbital_derivative(self,Hprime,l,r,den,z):
        G=self.G;d=G.degree
        vp=exp_action(self.T,G.lift(r),1.,d);up=exp_action(self.T,G.e0,1.,d)
        w=exp_action(self.T.T,G.lift(l/den),-1.,d);u=exp_action(self.T.T,G.lift(z),-1.,d)
        return float(w@(Hprime@vp)-u@(Hprime@up))

def solve(G,H,seed=None):
    t=np.zeros(G.size) if seed is None else np.array(seed,dtype=float)
    for k in range(28):
        W=ClosedShellState(G,H,t);err=float(np.linalg.norm(W.residual))
        if err<3.e-12:return W,k
        J=W.jac();p=np.linalg.solve(J,-W.residual)
        if supabs(p)>.45:p*=.45/supabs(p)
        for j in range(9):
            f=.5**j;y=t+f*p
            if np.linalg.norm(ClosedShellState(G,H,y).residual)<(1.-1.e-4*f)*err:
                t=y;break
        else:break
    raise SparseCCError('E_NOCONV','Actual six-electron sparse SD residual failed bounded local Newton; no alternate branch inferred')
