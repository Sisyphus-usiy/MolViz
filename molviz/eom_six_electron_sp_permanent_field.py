"""Analytic derivative of total excited energy in a signed static uniform field."""
import numpy as np
from . import eom_six_electron_sp_optical as opt
from .eom_six_electron_path_core import fock,orb_response,expo
from .eom_four_electron_adjoint import differentiate_metric,nuclear
from .eom_four_electron_interval import B
from .sparse_six_electron_nuclear import dual,pairfield,mx
from .eom_four_electron_segment import Error

def need(x,s):
    if not x:raise Error('E_NOCONV',s)
V_SHIFT=np.array([-.379,.618,.151])

def field_derivative(M,Q,R):
    """Only the exact zero-field derivative, by two independent coupled linear solves."""
    P=Q['cell'];G=M.det;W=M.state(P);S=P['raw'][0][0]
    allZ=M.gauss.Z;charge=int(np.sum(allZ)-2*G.occ)
    need(np.sum(allZ)==2*G.occ and charge==0,'Neutral model required for origin-invariant permanent dipole')
    j,w,l,r,den,gap=W.pair(M.root)
    z_t,parts=W.eom_adjoint(l,r,den)
    L,R0=G.lift(l/den),G.lift(r)
    a=expo(W.T.T,L,-1.);b=expo(W.T,R0,1.)
    u=expo(W.T.T,G.lift(z_t),-1.);v=expo(W.T,G.e0,1.)
    H=G.hg;rows=np.repeat(np.arange(G.nd),np.diff(H.ptr));cols=H.cols
    weight=dual(H,a[rows]*b[cols]-u[rows]*v[cols])
    h,g,_,_=M.direct(0.,P['x'],raw=P['raw'])
    O=orb_response(h,g,P['x'])
    orbital_ops=[G.hamiltonian(x.m,y.m) for x,y in O]
    A=np.column_stack([fock(x,y).m.ravel() for x,y in O])
    y=np.array([weight@pairfield(x.m,y.m) for x,y in O])
    z_x=np.linalg.solve(A.T,y)
    C= P['Q']
    U,_=differentiate_metric(M.C0,B(S),B(np.zeros_like(S)),False)
    C=U.m@C;n=G.n
    origin=allZ@R/np.sum(allZ)
    shift=origin+V_SHIFT
    V=opt.ao_position(M.gauss,R,origin);V2=opt.ao_position(M.gauss,R,shift)
    S0=mx(C.T@S@C-np.eye(n))
    shift_ao=mx(V-V2-V_SHIFT[:,None,None]*S)
    zeros=np.zeros((n,n,n,n))
    ck=[mx(A.T@z_x-y),mx(W.vjp(z_t)-parts),mx(P['J']-A)]
    cond=[float(np.linalg.svd(k,compute_uv=False)[-1]) for k in (A,P['Jc'])]
    need(min(cond)>.001 and max(ck)<1.e-9 and S0<1.e-10 and shift_ao<2.e-10 and abs(den)>.12 and gap>.0005
          and mx(W.residual)<3.e-12 and mx(G.S2@R0)<1.e-8,
          'Unresolved local coupled RHF/CCSD/EOM field-response pivot, spin, or moving AO gauge')
    def both(v,o):
        nterm=allZ@(R-o)
        q=[]
        for i,r0 in enumerate(v):
            F=C.T@r0@C
            ds=G.hamiltonian(F,zeros)
            f1=F[3:,:3].ravel()
            e1=float(weight@pairfield(F,zeros))
            x_corr=float(z_x@f1)
            frozen=float(a@(ds@b))
            m_fixed=float(nterm[i]-frozen)
            m_CC=frozen-e1
            m_rel=float(nterm[i]-e1+x_corr)
            # Independent primal response: solve the orbital and CC
            # linearized stationary equations and differentiate the *total*
            # projected Hbar eigenvalue by the left/right pair.
            dx=np.linalg.solve(A,-f1)
            O1=ds+sum(q*x for q,x in zip(dx,orbital_ops))
            def direct(u):return expo(W.T,O1@expo(W.T,u,1.),-1.)
            r1=G.drop(direct(G.e0))
            dt=np.linalg.solve(P['Jc'],-r1)
            value=float(nterm[i]-L@(direct(R0)+W.dapply(R0,dt)))
            er=max(mx(A@dx+f1),mx(P['Jc']@dt+r1))
            q.append(dict(permanent_dipole_e_bohr=m_rel,forward_permanent_dipole_e_bohr=value,
                frozen_orbital_and_amplitude_projected_expectation_e_bohr=m_fixed,cc_amplitude_relaxation_e_bohr=m_CC,
                orbital_relaxation_e_bohr=x_corr,field_primal_linear_residual=er))
        return q
    out,extra=both(V,origin),both(V2,shift)
    D=lambda a,k:np.array([x[k] for x in a])
    f='permanent_dipole_e_bohr';g='forward_permanent_dipole_e_bohr'
    err=mx(D(out,f)-D(out,g));origin_err=max(mx(D(out,f)-D(extra,f)),mx(D(out,g)-D(extra,g)))
    need(err<2.e-9 and origin_err<3.e-9 and max(D(out,'field_primal_linear_residual'))<2.e-9 and
         max(D(extra,'field_primal_linear_residual'))<2.e-9 and np.all(np.isfinite(D(out,f))),
         'Signed field adjoint/independent primal or neutral-origin permanent dipole disagrees')
    return dict(field_derivatives=out,independent_origin_shift_field_derivatives=extra,charge=charge,
        central_origin_bohr=origin.tolist(),checked_distinct_origin_bohr=shift.tolist(),
        permanent_dipole_e_bohr=D(out,f).tolist(),forward_adjoint_max_abs_e_bohr=err,neutral_origin_covariance_max_e_bohr=origin_err,
        native_RHF_CC_response_min_singular_Ha=cond,field_adjoint_Jacobian_residuals=ck,
        spin_square_residual=mx(G.S2@R0),native_CC_stationary_residual=mx(W.residual),native_normalized_left_right=float(abs(den)),
        native_eom_gap_on_spectral_neighbors_Ha=float(gap),excited_total_energy_Ha=float(W.energy+w+nuclear(R,allZ)[0]),
        native_eom_gap_from_CC_ground_Ha=float(w),AO_electric_position_origin_translation_residual_bohr=shift_ao,
        actual_MO_metric_residual=S0)
