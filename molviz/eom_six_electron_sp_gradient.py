"""Analytic 9-component coupled Cartesian derivative in the carried 6e p chart."""
import numpy as np
from .sparse_six_electron_nuclear import dual,pairfield,mx
from . import sparse_six_electron_nuclear as N
from .eom_four_electron_segment import Error
from .eom_four_electron_adjoint import nuclear
from .eom_sparse_sp_triatomic_model import internal_basis
from .eom_six_electron_path_core import fock,orb_response,expo

def need(value,desc,code='E_NOCONV'):
    if not value:raise Error(code,desc)

def gradients(M,Q,s):
    """All nine relaxed Cartesian components in the same carried gauge."""
    P=Q['cell'];G=M.det;W=M.state(P);x=M.p0+s*M.delta
    J,w,l,r,den,gap=W.pair(M.root)
    # Pullback of Hbar eigenvalue plus CC adjoint through signed sparse H slots.
    zt,parts=W.eom_adjoint(l,r,den)
    a=expo(W.T.T,G.lift(l/den),-1.);b=expo(W.T,G.lift(r),1.)
    u=expo(W.T.T,G.lift(zt),-1.);v=expo(W.T,G.e0,1.)
    H=G.hg;rr=np.repeat(np.arange(G.nd),np.diff(H.ptr));cc=H.cols
    dual=N.dual(H,a[rr]*b[cc]-u[rr]*v[cc])
    h,g,_,_=M.direct(s,P['x'],raw=P['raw'])
    O=orb_response(h,g,P['x']);orb_H=[G.hamiltonian(a.m,b.m) for a,b in O]
    K=np.column_stack([fock(i,j).m.ravel() for i,j in O])
    rhs=np.array([dual@N.pairfield(i.m,j.m) for i,j in O])
    zk=np.linalg.solve(K.T,rhs)
    Adj=[];Prim=[];RP=[];CP=[]
    nuclear_E,dn=nuclear(x,M.gauss.Z)
    pair1,pair2=G.lift(l/den),G.lift(r)
    for d in np.eye(9).reshape(9,3,3):
        _,_,h1,g1=M.direct(s,P['x'],d)
        f1=fock(h1,g1).m.ravel()
        Adj.append(float(dual@N.pairfield(h1.m,g1.m)-zk@f1+np.sum(dn*d)))
        # Independently evaluate the forward response via sparse H' and [Hbar,T'].
        k1=np.linalg.solve(K,-f1);RP.append(N.mx(K@k1+f1))
        H1=G.hamiltonian(h1.m,g1.m)
        for q,Bop in zip(k1,orb_H):H1=H1+q*Bop
        def direct(y):return expo(W.T,H1@expo(W.T,y,1.),-1.)
        rc=G.drop(direct(G.e0));t1=np.linalg.solve(P['Jc'],-rc)
        CP.append(N.mx(P['Jc']@t1+rc))
        a1=direct(pair2)+W.dapply(pair2,t1)
        Prim.append(float(pair1@a1+np.sum(dn*d)))
    FR=np.array(Adj).reshape(3,3);TF=np.array(Prim).reshape(3,3);R,_=internal_basis(x)
    cross=float(N.mx(FR-TF))
    errors=dict(rhf_adjoint=float(N.mx(K.T@zk-rhs)),cc_adjoint=float(N.mx(W.vjp(zt)-parts)),
                rhf_forward=float(max(RP)),cc_forward=float(max(CP)))
    need(N.mx(P['J']-K)<1.e-9 and np.linalg.svd(P['Jc'],compute_uv=False)[-1]>1.e-3
       and N.mx(W.residual)<3.e-12 and N.mx(G.S2@pair2)<1.e-8 and gap>.0005 and abs(den)>.12
       and max(errors.values())<2.e-9 and cross<3.e-8 and N.mx(R.T@FR.ravel())<3.e-8,
       'Same-chart nine-component relaxed analytic gradient/rigid/residual/normalization gate failed','E_NOCONV')
    return dict(cartesian_gradient_hartree_per_bohr=FR.tolist(),forward_cartesian_gradient_hartree_per_bohr=TF.tolist(),
       adjoint_forward_errors=errors,native_gap_hartree=float(gap),native_normalized_left_right=float(abs(den)),
       spin_square_residual=float(N.mx(G.S2@pair2)),stationary_CCSD_residual=float(N.mx(W.residual)),
       nuclear_rigid_residual=float(N.mx(R.T@FR.ravel())),forward_agreement_hartree_per_bohr=cross,
       excited_total_hartree=float(W.energy+w+nuclear_E),excitation_hartree=float(w))

