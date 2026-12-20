"""7-AO six-electron signed-excitation graph; preserve exact predecessor source."""
from itertools import combinations
import numpy as np
from scipy.sparse import csr_matrix
from .sparse_four_electron_cc import action,strings,mask,hgraph,need,supabs
from .sparse_six_electron_cc import ClosedShellGraph
from .eom_six_electron_sp_bounds import local_singlet_basis

class SixSPGraph(ClosedShellGraph):
    """Explicit (7,3) counterpart of the exact previous signed graph constructor.

    Numeric graph assembly is the same electron-count-parametric Slater–Condon,
    S² and nilpotence code. Keep the old 6e/6AO module byte-identical, as it is
    one of the source bindings for already emitted s-only checkpoints.
    """
    def __init__(self):
        n,occ=7,3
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
        self.U=local_singlet_basis(self)
