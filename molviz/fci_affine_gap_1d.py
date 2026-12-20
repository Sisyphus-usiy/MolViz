"""Continuous signed affine-pencil/min-max isolation for actual 2e FCI chords."""
import math
import numpy as np
from . import fci_singlet_plane as core
from .fci_breath_cubic_guard import CubicCylinder

FLOOR=.001 # unchanged from the earlier three-side / endpoint FCI capability


class AffineJets(CubicCylinder):
    """Reuse the primitive product calculus with a single generic direction."""
    def __init__(self,S,R,d):
        from scipy.linalg import eigh
        self.S=S;self.eigh=eigh
        a,b=S.a,S.b
        l=S.u[:,:,None];r=S.v[:,:,None]
        P=l*R[a,None,:]+r*R[b,None,:]
        D=l*d[a,None,:]+r*d[b,None,:]
        self.D=(R[a,None,:]-R[b,None,:], d[a,None,:]-d[b,None,:])
        self.N=[(P-x,D-y) for x,y in zip(R,d)]
        p,d=P.reshape(-1,3),D.reshape(-1,3)
        self.C=(p[:,None,:]-p[None,:,:],d[:,None,:]-d[None,:,:])

    def dn(self,arr,q,w):
        X,D=arr
        t=X+q[0]*D
        d=np.sum(t*t,axis=-1);k=np.sum(D*D,axis=-1);g=2*np.sum(t*D,axis=-1)
        r=w[0]*abs(g)+w[0]**2*k+2.e-12
        return d,np.maximum(0.,d-r),d+r,g[None,...],(2*k)[None,None,...],abs(g)+2*w[0]*k,2*k

    def cell(self,s,w,adjacencies):
        A,B=self.integrals3(np.array([s]),np.array([w]))
        try:e,V=self.eigh(A.v,B.v,check_finite=False)
        except (ValueError,np.linalg.LinAlgError):core.stop("Unresolved metric in the signed affine electronic enclosure")
        Vp=abs(V)
        Am=V.T@A.v@V;Bm=V.T@B.v@V
        A1=V.T@A.g[0]@V;B1=V.T@B.g[0]@V
        rA=(Vp.T@A.b[2]@Vp)*(.5*w*w)+2.e-10
        rB=(Vp.T@B.b[2]@Vp)*(.5*w*w)+2.e-10
        dB=w*abs(B1)+rB
        metric=float(np.linalg.norm(Bm-np.eye(6),np.inf)+np.linalg.norm(dB,np.inf))
        if metric>=.5:return None
        ret={}
        for k in adjacencies:
            gap=e[k+1]-e[k]
            if gap<=FLOOR:core.stop("An actual midpoint electronic singlet gap is at most 0.001 Ha")
            # Common slope of the two adjacent roots. The shift alters neither
            # the electron eigenvectors nor their separation. Keep signs.
            slope=.5*((A1[k,k]-e[k]*B1[k,k])+(A1[k+1,k+1]-e[k+1]*B1[k+1,k+1]))
            c=.5*(e[k]+e[k+1]-FLOOR)
            def extreme(c,part,sign):
                Z=(Am-c*Bm)[part,part]
                L=(A1-c*B1-slope*Bm)[part,part]
                rem=(rA+abs(c)*rB+abs(slope)*w*dB)[part,part]
                end=[np.linalg.eigvalsh(sign*(Z+t*w*L))[0] for t in (-1.,1.)]
                return float(min(end)-np.linalg.norm(rem,np.inf))
            left=extreme(c,slice(0,k+1),-1.)
            right=extreme(c+FLOOR,slice(k+1,6),1.)
            if min(left,right)<=0:return None
            ret[k]=float(FLOOR+(left+right)/(1+metric))
        return ret

    def verify_1d(self,a,b,roots):
        links=sorted({k for r in roots for k in (r-1,r) if 0<=k<5})
        best={k:math.inf for k in links};count=0;leaves=0
        work=[(a,b,0)]
        while work:
            lo,hi,dep=work.pop()
            c=(lo+hi)*.5
            val=self.cell(c,(hi-lo)*.5,links);count+=1
            if count>16000 or dep>24:
                core.stop("Whole-coordinate signed affine-pencil electronic isolation budget exhausted")
            if val is None:
                work.extend([(lo,c,dep+1),(c,hi,dep+1)])
            else:
                leaves+=1
                for k,v in val.items():best[k]=min(best[k],v)
        gap=[min(best[k] for k in (r-1,r) if k in best) for r in roots]
        return gap,count,leaves
