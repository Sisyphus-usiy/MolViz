"""Certified localized-candidate bounds for exact six-electron p-AO trajectories."""
import numpy as np
from .eom_six_electron_path_core import Enclosure,orb_response,fock_eval,SPAD,fock,ex,endpoint
from .eom_six_electron_sp_bounds import root_box
from .eom_sparse_sp_affine import box_ao,sparse_h,S,stack
from .eom_four_electron_interval import B,inv_center
from .eom_four_electron_determinants import contract,eigen_info
from .eom_four_electron_adjoint import checked_solve,denominator_ratio,nuclear
from .eom_sparse_sp_diatomic_model import lift_bound
from .eom_four_electron_segment import Error

# For member t=t_center, mean-value enclosure in *orbital* chart.
# Defect F0 uses the full old bound on every underlying AO moment independently.
# Each partial orbit derivative is enclosed on the full X-box and finite CC residual
# transform (T fixed) before applying common signed preconditioner. No linear
# combination of independent errors ever cancels an absolute uncertainty.
def tight(M,old):
    q=old['cell'];cx,t=q['x'],q['t'];rx=old['x_radius'];G=M.det
    h,g=box_ao(M,q['raw'],0.)
    _,_,h0,g0,_=fock_eval(h,g,cx)
    _,_,H,G2,_=fock_eval(h,g,B(cx,rx))
    H0=sparse_h(G,h0,g0);HH=sparse_h(G,H,G2)
    C=np.linalg.inv(q['Jc'])
    r0=B(C)@Enclosure(G,H0,B(t)).residual()
    derivatives=[B(C)@Enclosure(G,sparse_h(G,a,z),B(t)).residual()
                 for a,z in orb_response(H,G2,B(cx,rx))]
    v=np.sum([i.a for i in derivatives],axis=0)
    eta=float(np.max(r0.a+rx*v)+3.e-10)
    for fac in (1.08,1.2,1.45,1.7,3.):
        rt=max(fac*eta,2.e-9)
        if rt>=old['t_radius']:return old,dict(tight=False,stage='CC radius not improved')
        E=Enclosure(G,HH,B(t,rt))
        _,qq=contract(t,B(np.zeros_like(t)),q['Jc'],E.J('residual'))
        if qq<.85 and eta+qq*rt<rt:break
    else:return old,dict(tight=False,stage='contraction not improved')
    bound=root_box(E.J('eom'),q['J1'],M.root)
    if bound is None:return old,dict(tight=False,stage='refined root not enclosed')
    P=dict(old,t_radius=rt,cc_eta=eta,cc_q=qq)
    P.update(bound)
    if abs(old['center']-P['center'])+P['radius']+2.e-12>=old['exclusion_radius']:
        raise Error('E_NOCONV','Refined root ball could not be linked to old unique exclusion disk')
    return P,dict(tight=True,full_parameter_box_radius=rx,preconditioned_orbital_coherent_derivative_sup=float(max(v)),
        base_value_preconditioned_residual_enclosure=float(max(r0.a)),
        old_cc_ball=old['t_radius'],new_cc_ball=rt,old_root_rad=old['radius'],new_root_rad=P['radius'],
        cc_q=qq,eta=eta)
def transferT(P):
    return S(*(getattr(P,k).T.tocsr() for k in ('m','d','e')))
def dot_panel(G,L,R):
    c=L[G.row]*R[G.col]
    def cf(v,sign):return np.bincount(G.raw,weights=sign*v,minlength=len(G.sd))
    return B(G.U.T@cf(c.m,G.sign),abs(G.U.T)@cf(c.e,abs(G.sign)),G.U.T@cf(c.d,G.sign))

def derivative(M,P,d,s=0.):
    D=P['cell'];X=M.p0+s*M.delta;rx=B(D['x'],P['x_radius']);T=B(D['t'],P['t_radius']);G=M.det
    a,z,h1,g1=M.direct(s,rx,d,boxed=True)
    H=sparse_h(G,a,z,True)
    E=Enclosure(G,H,T)
    # In both adjoint contractions use the excited *total* energy derivative,
    # as derivative of the full Hbar restricted on the SD excitation block.
    J=E.J('eom');_,V,_=eigen_info(D['J1'],M.root);A=B(V.T)@J@V
    L=inv_center(A[1:,1:]-B(P['center'],P['radius'])*np.eye(G.size-1))
    if L is None:raise Error('E_NOCONV','Unresolved tightened derivative Schur inverse')
    left=-(A[0,1:][None,:]@L)[0,:];right=-(L@A[1:,0])
    normalize=lambda z:B(np.r_[1.,z.m],np.r_[0.,z.r])
    u,v=normalize(left),normalize(right);p,q=[lift_bound(G,B(V)@k) for k in (u,v)]
    QT=transferT(E.T);QH=transferT(H)
    lt=ex(QT,QH.apply(ex(QT,p,-1.)),1.)
    Hr=E.apply(q)
    keep=(G.rank<1)|(G.rank>2)
    # In the exact model these vectors are spin singlets. The projected
    # SD eigensystem implies that the SD residual is an exact zero;
    # diag shift cancels identically in the common commutator. On its
    # complement p,q themselves already vanish.
    lt=lt*keep
    Hr=Hr*keep
    zeta=denominator_ratio(dot_panel(G,lt,q)-dot_panel(G,p,Hr),u@v)
    zt=checked_solve(E.J('residual').T,zeta)
    pn=ex(QT,p,-1.);qn=ex(E.T,q,1.);v0=ex(E.T,G.e0,1.)
    w=ex(QT,lift_bound(G,zt),-1.)
    def part(U,V):
        K=sparse_h(G,U,V,True)
        c=float(G.hamiltonian(U.m,V.m)[G.i,G.i])
        # An exact scalar shift changes the EOM bilinear derivative by
        # the scalar and leaves the response residual unchanged.
        x=denominator_ratio(pn@K.apply(qn),u@v) - w@K.apply(v0)+B(c,SPAD)
        return x,fock(U,V)
    r=[part(U,V) for U,V in orb_response(a,z,rx)]
    F=stack([B(v.m.ravel(),v.e.ravel(),v.d.ravel()) for _,v in r])
    rad=lambda xs:B(np.array([x.m for x in xs]),np.array([x.e for x in xs]),np.array([x.d for x in xs]))
    zx=checked_solve(F.T,rad([x for x,_ in r]))
    w,p1=part(h1,g1)
    grad=w-zx@B(p1.m.ravel(),p1.e.ravel(),p1.d.ravel())+B(float(np.sum(nuclear(X,M.gauss.Z)[1]*d)),SPAD)
    aux=dict(L_radius_norm=float(np.linalg.norm(u.r)),R_radius_norm=float(np.linalg.norm(v.r)),CC_adjoint_norm_radius=float(np.linalg.norm(zt.r)),
             RHF_adjoint_norm_radius=float(np.linalg.norm(zx.r)),zeta_radius_max=float(max(zeta.r)))
    return dict(direction=d.ravel().tolist(),center=float(grad.m),radius=float(grad.r)+SPAD,diagnostics=aux)
def total_energy(M,P,s=0.):
    """Reduce only the ground-energy orbital boxing, retaining target ball."""
    C=P['cell'];G=M.det
    H0,U0=box_ao(M,C['raw'],0.)
    x,t=C['x'],B(C['t'],P['t_radius']);b=P['x_radius']
    _,_,h0,g0,_=fock_eval(H0,U0,x)
    k=B(x,b);_,_,H,U,_=fock_eval(H0,U0,k)
    val=Enclosure(G,sparse_h(G,h0,g0,False),t).r0[G.i]
    O=orb_response(H,U,k)
    r=sum(Enclosure(G,sparse_h(G,p,q,False),t).r0[G.i].a for p,q in O)
    v=nuclear(M.p0+s*M.delta,M.gauss.Z)[0]
    tight=B(val.m,val.r+b*r+SPAD)+B(v,SPAD)+B(P['center'],P['radius'])
    old=endpoint(M,s,P)
    new=dict(energy_center_hartree=float(tight.m),energy_radius_hartree=float(tight.r)+SPAD)
    if abs(old['energy_center_hartree']-new['energy_center_hartree'])>1.e-10:
        raise Error('E_NOCONV','Signed CC reference energy and predecessor central endpoint disagree')
    return new if new['energy_radius_hartree']<old['energy_radius_hartree'] else old
