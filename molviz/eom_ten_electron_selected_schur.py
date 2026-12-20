"""Target-only nonnormal Schur discs; imported as a new ten-electron continuation profile."""
import math
import numpy as np
from scipy.linalg import eig,null_space
from .eom_four_electron_interval import B
from .eom_six_electron_sp_bounds import PAD,num2

def selected_eigen(J,k):
    # The full numeric spectrum supplies a seed and budget scale only. In the
    # true real matrix family, the Schur/Rouche bound below controls the exact
    # eigenvalue count inside a real-centered circle independently of spectators.
    vals,L,R=eig(J,left=True,right=True)
    order=np.lexsort((vals.imag,vals.real));i=order[k];z=vals[i]
    rest=np.delete(vals,i)
    sep=float(min(abs(rest-z)))
    v=R[:,i].real;w=L[:,i].real
    if (abs(z.imag)>1.e-9 or z.real<=.015 or sep<=.0005 or abs(w@v)<=.12 or
        max(np.max(abs(J@v-z.real*v)),np.max(abs(J.T@w-z.real*w)))>=8.e-8):return None
    lam=float(z.real)
    A=np.linalg.svd(J-lam*np.eye(len(J)))[2][-1]
    Q=np.column_stack([A,null_space(A[None,:])])
    d=dict(count_nonreal_spectators=int(np.count_nonzero(abs(rest.imag)>1.e-9)),
           max_imaginary_spectator_magnitude_hartree=float(max(abs(rest.imag))),
           chosen_midpoint_numeric_target_gap_hartree=sep)
    return lam,Q,sep,d

def selected_root_box(J,C,root):
    """Preserve the original Schur/Rouché criterion; avoid re-expanding a norm after a rotation."""
    L=selected_eigen(C,root)
    if L is None:return None
    lam,Q,sep,spectator=L;n=len(J.m)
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
                    rouche_margin=float(R-test(R)[0]),unity_gauge_roundoff_bound=Qloss,polar_roundoff_compensation=polar_pad,spectator_numerical_diagnostics=spectator,
                    real_target_from_conjugation_and_unique_Rouche_count=True)
            if g>=R or r+.0005>=R:break
            r=max(1.e-9,1.12*g)
    return None
