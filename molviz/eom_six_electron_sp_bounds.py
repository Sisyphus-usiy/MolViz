"""Exact localized singlet codec and orthogonal-invariant nonnormal root bounds."""
import math
import numpy as np
from .eom_four_electron_interval import B
from .eom_four_electron_determinants import eigen_info
from .eom_four_electron_segment import Error

PAD=2.e-12
def num2(M):
    return float(np.linalg.norm(M,2))+PAD

def local_singlet_basis(G):
    """S² moves spin labels but preserves the occupation of every spatial orbital."""
    S=G.S2[G.sd,:][:,G.sd].toarray()
    group={}
    for j,k in enumerate(G.sd):
        w=G.D[k]
        key=tuple(((w>>a)&1)+((w>>(a+G.n))&1) for a in range(G.n))
        group.setdefault(key,[]).append(j)
    X=np.zeros(G.U.shape);start=0;tag=np.empty(len(G.sd),int)
    for q,(key,I) in enumerate(sorted(group.items())):
        if len(I)>6:
            raise Error('E_NOCONV','An actual fixed-occupation singles/doubles spin block exceeds the combinatorial size')
        tag[I]=q
        ss,U=np.linalg.eigh(S[np.ix_(I,I)]);V=U[:,ss<1.e-9]
        k=V.shape[1]
        X[np.ix_(I,range(start,start+k))]=V;start+=k
    if start!=G.size or np.max(abs(S[tag[:,None]!=tag[None,:]]))!=0. or max(np.max(abs(S@X)),
          np.max(abs(X.T@X-np.eye(G.size))),np.max(abs(X@X.T-G.U@G.U.T)))>1.e-10:
        raise Error('E_NOCONV','Localized exact-occupation spin codec does not reproduce the original full singlet projector')
    return X

def root_box(J,C,root):
    """Preserve the original Schur/Rouché criterion; avoid re-expanding a norm after a rotation."""
    L=eigen_info(C,root)
    if L is None:return None
    lam,Q,sep=L;n=len(J.m)
    Z=B(Q.T)@J@Q-lam*np.eye(n)
    Qloss=num2(Q.T@Q-np.eye(n))
    if Qloss>1.e-10:return None
    # Compare the computed similarity to the exact orthogonal polar factor.
    # The small cost is charged to every rectangle/row/column sub-block.
    polar_defect=Qloss/(1.+math.sqrt(1.-Qloss))
    polar_pad=(1.+math.sqrt(1.+Qloss))*polar_defect*(num2(J.m)+num2(J.d)+num2(J.e))+PAD
    residual_orbit_invariant=(1.+Qloss)*num2(J.e)+PAD
    M=np.linalg.inv(Z.m[1:,1:])
    alpha=num2(M)
    def rem(i,j):return min(num2(Z.e[i,j]),residual_orbit_invariant)
    ii=slice(1,None)
    # The componentwise rotated box and the invariant two-norm ball
    # are simultaneous enclosures; either bound is valid for each block.
    beta=min(num2(Z.r[ii,ii]),num2(Z.d[ii,ii])+rem(ii,ii))+PAD+polar_pad
    a=float(abs(Z.m[0,0])+abs(Z.d[0,0])+min(Z.e[0,0],residual_orbit_invariant))+PAD+polar_pad
    b=min(num2(Z.a[0,ii]),num2(Z.m[0,ii])+num2(Z.d[0,ii])+rem(0,ii))+PAD+polar_pad
    c=min(num2(Z.a[ii,0]),num2(Z.m[ii,0])+num2(Z.d[ii,0])+rem(ii,0))+PAD+polar_pad
    largest=min(.55*sep,.50/alpha)
    def test(r):
        den=1.-alpha*(beta+r)
        if den<=0.:return math.inf,math.inf
        fac=alpha/den
        return a+b*c*fac,fac
    for f in (1.,.85,.7,.55,.4,.25):
        R=f*largest
        if test(R)[0]>=R:continue
        r=max(1.e-9,1.12*test(0.)[0])
        for i in range(14):
            g,m=test(r)
            if g<r and r+.0005<R and lam-r>.015:
                lr=max(0.,1.-b*c*m*m)/math.hypot(1.,b*m)/math.hypot(1.,c*m)
                if lr<.12:break
                return dict(center=lam,radius=r,exclusion_radius=R,separated_by=R-r,normalized_left_right_lower=lr,dc_inverse_upper=m,
                    norm_invariant_schur=True,rotated_remainder_invariant_bound=residual_orbit_invariant,
                    complement_uncertainty_upper=beta,neumann_margin=float(1.-alpha*(beta+R)),
                    rouche_margin=float(R-test(R)[0]),unity_gauge_roundoff_bound=Qloss,polar_roundoff_compensation=polar_pad)
            if g>=R or r+.0005>=R:break
            r=max(1.e-9,1.12*g)
    return None
