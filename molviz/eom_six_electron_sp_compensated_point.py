"""Residual-corrected primal/dual bound using the unchanged local same-root box."""
import numpy as np
from .eom_six_electron_sp_stationary_bounds import transferT,dot_panel
from .eom_six_electron_path_core import Enclosure,orb_response,fock,ex,SPAD
from .eom_sparse_sp_affine import sparse_h,stack
from .eom_four_electron_interval import B,inv_center
from .eom_four_electron_adjoint import checked_solve,denominator_ratio,nuclear
from .eom_four_electron_determinants import eigen_info
from .eom_sparse_sp_diatomic_model import lift_bound
from .eom_four_electron_segment import Error

# Independent arithmetic allowances, paid at both directional residuals
# and at the final scalar; in addition to all existing local AO/metric/solve
# errors, not replacements for them. This is not formal directed rounding.
PAD=2.e-10
def flat(A):return B(A.m.ravel(),A.e.ravel(),A.d.ravel())
def vector(V):return B(*[np.array([getattr(v,k) for v in V]) for k in ('m','e','d')])

class Compensated:
    def __init__(self,M,P):
        C=P['cell'];G=M.det;self.M=M;self.G=G;self.x=M.p0
        X=self.X=B(C['x'],P['x_radius']);self.T=B(C['t'],P['t_radius'])
        h,g,*_=M.direct(0.,X,np.zeros_like(M.p0),boxed=True)
        self.orbs=orb_response(h,g,X)
        self.A=stack([flat(fock(p,q)) for p,q in self.orbs])
        H=sparse_h(G,h,g,True);E=Enclosure(G,H,self.T)
        J=E.J('eom')
        ss=eigen_info(C['J1'],M.root)
        if ss is None:raise Error('E_NOCONV','Missing simple local centered EOM eigenpair')
        _,U,_=ss;F=B(U.T)@J@U
        D=inv_center(F[1:,1:]-B(P['center'],P['radius'])*np.eye(G.size-1))
        if D is None:raise Error('E_NOCONV','Full isolated-root complement inverse is not bounded')
        addone=lambda x:B(np.r_[1.,x.m],np.r_[0.,x.e],np.r_[0.,x.d])
        u,v=addone(-(F[0,1:][None,:]@D)[0,:]),addone(-(D@F[1:,0]))
        self.N=u@v
        l,r=[lift_bound(G,B(U)@k) for k in (u,v)]
        QT=transferT(E.T);QH=transferT(H)
        a=ex(QT,QH.apply(ex(QT,l,-1.)),1.);b=E.apply(r)
        # The SD block of (Hbar-energy) kills the corresponding exact
        # left/right states, so those two SD contributions cancel exactly
        # in the amplitude commutator, not by subtracting interval radii.
        keep=(G.rank<1)|(G.rank>2)
        self.w=denominator_ratio(dot_panel(G,a*keep,r)-dot_panel(G,l,b*keep),self.N)
        self.K=E.J('residual')
        self.zt=checked_solve(self.K.T,self.w)
        self.l=ex(QT,l,-1.);self.r=ex(E.T,r,1.);self.v=ex(E.T,G.e0,1.)
        self.vt=ex(QT,lift_bound(G,self.zt),-1.)
        self.zx=checked_solve(self.A.T,vector([self.ccrelaxed(p,q) for p,q in self.orbs]))
        self.diag=dict(biorthogonal_denominator_abs_lower=float(abs(self.N.m)-self.N.r),
            left_complement_radius_l2=float(np.linalg.norm(u.r)),
            right_complement_radius_l2=float(np.linalg.norm(v.r)),
            cc_adjoint_radius_l2=float(np.linalg.norm(self.zt.r)),
            rhf_adjoint_radius_l2=float(np.linalg.norm(self.zx.r)))

    def matrix(self,h,g):
        # The shifted sparse operator subtracts only the central diagonal
        # scalar at this static point; we restore that exact arbitrary scalar
        # in the energy derivative. Independent integral uncertainty remains.
        return sparse_h(self.G,h,g,True),B(float(self.G.hamiltonian(h.m,g.m)[self.G.i,self.G.i]),SPAD)

    def objective(self,K,scalar):
        return denominator_ratio(self.l@K.apply(self.r),self.N)+scalar

    def ccrelaxed(self,h,g):
        K,scalar=self.matrix(h,g)
        return self.objective(K,scalar)-self.vt@K.apply(self.v)

    def bound(self,d):
        _,_,h,g=self.M.direct(0.,self.X,d,boxed=True)
        f=flat(fock(h,g))
        x=np.linalg.solve(self.A.m,-f.m)
        p=h+sum(u*y for (u,_),y in zip(self.orbs,x))
        q=g+sum(v*y for (_,v),y in zip(self.orbs,x))
        K,scalar=self.matrix(p,q)
        R=Enclosure(self.G,K,self.T).residual()
        t=np.linalg.solve(self.K.m,-R.m)
        # Correct both arbitrary constants using the full independent boxes.
        f0=f+self.A@x+B(np.zeros_like(x),PAD)
        r0=R+self.K@t+B(np.zeros_like(t),PAD)
        y=self.objective(K,scalar)+self.w@t-self.zt@r0-self.zx@f0
        g0=float(np.sum(nuclear(self.x,self.M.gauss.Z)[1]*d))
        value=y+B(g0,SPAD)
        return dict(direction=d.ravel().tolist(),center=float(value.m),radius=float(value.r)+PAD,
            rhf_predictor=x.tolist(),cc_predictor=t.tolist(),
            rhf_response_defect=dict(center=f0.m.tolist(),radius=f0.r.tolist()),
            cc_response_defect=dict(center=r0.m.tolist(),radius=r0.r.tolist()))
