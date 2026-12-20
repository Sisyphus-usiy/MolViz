"""Analytic second field derivative for an authenticated fixed-direction singlet Stark line."""
import numpy as np
from . import eom_ten_electron_sp_singlet_stark as S
from .eom_ten_electron_sp_point import (B,O,ClosedShellState,exp_action,fock_eval,mx,need)

RESULT='molviz.ten-electron-singlet-directional-stark-curvature-result/1'
SCOPE=('Two-jet analytic second derivatives of the fixed-nuclei 10e/7 Cartesian STO-3G singlet EOM-EE-CCSD '
       'energies and excitation gap at authenticated interior points on one previously guarded signed field line. '
       'Orbital, singlet CCSD amplitude and non-Hermitian left/right root response included; nuclear field coupling '
       'is affine at fixed nuclei. Numeric analytic response, not a directed-rounded curvature enclosure, arbitrary 3D '
       'field derivative, polarizability tensor, optical intensity, emission, relaxed property, or Windows.')

def jet(x,d=None,e=None):
    return np.asarray(x),np.zeros_like(x) if d is None else d,np.zeros_like(x) if e is None else e

def bil(f,a,b):
    return (f(a[0],b[0]),f(a[1],b[0])+f(a[0],b[1]),
      f(a[2],b[0])+2.*f(a[1],b[1])+f(a[0],b[2]))

def contract2(s,a,b):
    return bil(lambda x,y:np.einsum(s,x,y,optimize=True),a,b)

def cayley2(q,d,e):
    def k(v):
        u=v.reshape(2,5)
        return np.block([[np.zeros((5,5)),-u.T],[u,np.zeros((2,2))]])
    K,K1,K2=map(k,(q,d,e));I=np.eye(7);L=np.linalg.inv(I-K)
    Q=L@(I+K);Q1=L@(K1@(I+Q));Q2=L@(K2@(I+Q)+2.*K1@Q1)
    return Q,Q1,Q2

def mo_deform(h,g,k,k1,k2):
    Q=cayley2(k,k1,k2)
    x=bil(np.matmul,tuple(z.T for z in Q),bil(np.matmul,h,Q))
    v=g
    for i in ('ap,abcd->pbcd','bq,pbcd->pqcd','cr,pqcd->pqrd','ds,pqrd->pqrs'):
        v=contract2(i,Q,v)
    return Q,x,v

def fock_deform(h,g):
    return tuple((a+2.*np.einsum('pqii->pq',b[:,:,:O,:O])-np.einsum('piiq->pq',b[:,:O,:O,:]))[O:,:O].ravel()
                 for a,b in zip(h,g))

def exp_j(T,X,sign,degree):
    # T and vectors are true derivative jets (not second Taylor coefficients).
    # All excitation-jet actions strictly increase reference occupation rank.
    A=tuple(x.copy() for x in X);P=X
    for j in range(1,degree+1):
        P=tuple((sign/j)*v for v in bil(lambda a,b:a@b,T,P))
        A=tuple(a+p for a,p in zip(A,P))
    return A

def sim_j(T,H,x,degree):
    return exp_j(T,bil(lambda a,b:a@b,H,exp_j(T,jet(x),1.,degree)),-1.,degree)

def projection(G,V):
    # First column is the reference, remaining columns are the singlet SD
    # change of basis; all three jets use the same exact spin chart.
    n=float(V[G.i,0]);B=G.drop(V[:,1:])-n*np.eye(G.size)
    return n,B

def norm_s(a):return float(np.linalg.svd(a,compute_uv=False)[-1])

def eig_curvature(A,B,C,z,L,R,den,scale=1.):
    # At the reference scalar field choose L0^T R(s)=1, enforce L^T R=1
    # as s varies; therefore L''^T R=-2 L'^T R' when L0^T R''=0.
    L=L/(den*scale);R=scale*R
    Y=A-z*np.eye(len(A))
    def border(A,r,l):return np.block([[A,-r[:,None]],[l[None,:],np.zeros((1,1))]])
    J,K=border(Y,R,L),border(Y.T,L,R)
    a=np.r_[-B@R,0.];b=np.r_[-B.T@L,0.]
    x=np.linalg.solve(J,a);y=np.linalg.solve(K,b);U,u=x[:-1],float(x[-1]);V,v=y[:-1],float(y[-1])
    h=float(L@(B@R));s=float(L@(C@R));r0=float(2.*L@(B@U));l0=float(2.*V@(B@R))
    g=s+r0
    p=np.r_[-C@R-2.*(B@U-u*U),0.]
    q=np.r_[-C.T@L-2.*(B.T@V-v*V),-2.*V@U]
    X=np.linalg.solve(J,p);Y0=np.linalg.solve(K,q)
    bnorm=min(norm_s(J),norm_s(K))
    sl=max(abs(h-u),abs(h-v));cv=max(abs(r0-l0),abs(g-X[-1]),abs(g-Y0[-1]))
    normalize=max(abs(L@R-1.),abs(L@U),abs(V@R),abs(L@X[:-1]),
                  abs(Y0[:-1]@R+2.*(V@U)+L@X[:-1]))
    residual=max(mx(J@x-a),mx(K@y-b),mx(J@X-p),mx(K@Y0-q))
    need(bnorm>1.e-4 and sl<2.e-9 and cv<2.e-7 and normalize<2.e-9 and residual<2.e-8 and abs(g)<1.e5,
         'Simple non-Hermitian left/right first/second derivative system is unresolved; no curvature returned')
    return (h,g,s,r0,l0),dict(bordered_min_singular=bnorm,left_right_tangent_and_curvature_residual_Ha=residual,
     dual_gauge_normalization_residual=float(normalize),independent_left_right_slope_difference=sl,
     independent_left_right_root_curvature_difference=float(cv),selected_left_first_response_norm=float(np.linalg.norm(V)),
     selected_right_first_response_norm=float(np.linalg.norm(U)),selected_left_second_response_norm=float(np.linalg.norm(Y0[:-1])),
     selected_right_second_response_norm=float(np.linalg.norm(X[:-1])))

def at_point(P,line,q,v,origin_shift):
    # Reconstruct exactly the accepted field point centers and stay in the
    # same original carried AO gauge, labeled by the authentic line disc.
    # An origin shift adds a scalar to H; its total nuclear counterpart is
    # included below and must not affect the excitation or curvature.
    G=P.G;F=np.array(q['energy_field_vector_au']);s=float(F@v)
    k=np.array(q['stationary_RHF_coordinates']);t=np.array(q['stationary_CCSD_coordinates'])
    o=P.o+origin_shift
    AO=S.ao_position(P.M.gauss,P.x,o)
    V=P.U.T@(np.einsum('x,xij->ij',v,AO,optimize=True))@P.U
    K,d0=P.h.m+s*V,P.g.m
    dN=float(-v@(P.Z@(P.x-o)))
    Kx,Gx=jet(K,V),jet(d0)
    f,J,h,g=fock_eval(B(K),B(d0),k)
    zero=np.zeros_like(k)
    _,Hf,Gf=mo_deform(Kx,Gx,k,zero,zero)
    X=-np.linalg.solve(J.m,fock_deform(Hf,Gf)[1])
    _,Hp,Gp=mo_deform(Kx,Gx,k,X,zero)
    XX=-np.linalg.solve(J.m,fock_deform(Hp,Gp)[2])
    U,H,G0=mo_deform(Kx,Gx,k,X,XX)
    RHF=fock_deform(H,G0)
    I=np.eye(7);q0,q1,q2=U
    unit=max(mx(q0.T@q0-I),mx(q1.T@q0+q0.T@q1),mx(q2.T@q0+2.*q1.T@q1+q0.T@q2))
    V0=tuple(G.hamiltonian(a,b) for a,b in zip(H,G0))
    W=ClosedShellState(G,V0[0],t);Jt=W.jac()
    work=tuple(G.K(v) for v in (t,np.zeros_like(t),np.zeros_like(t)))
    # CC derivative jets are kept sparse; no rank-expanded generator tensor.
    t1=-np.linalg.solve(Jt,G.drop(sim_j(work,V0,G.e0,G.degree)[1]))
    work=(work[0],G.K(t1),work[2])
    t2=-np.linalg.solve(Jt,G.drop(sim_j(work,V0,G.e0,G.degree)[2]))
    T0,T1,T2=work[0],work[1],G.K(t2)
    seeds=np.column_stack([G.e0,G.lift(np.eye(G.size))])
    JETS=sim_j((T0,T1,T2),V0,seeds,G.degree)
    # Independent commutator contraction of d(exp(-T)H exp(T)).
    # Pure occupied-to-virtual singlet excitation actions commute exactly.
    degree=G.degree
    def b(k,w):return exp_action(T0,V0[k]@exp_action(T0,w,1.,degree),-1.,degree)
    def c(k,T,w):return b(k,T@w)-T@b(k,w)
    def cc(w):return c(0,T1,T1@w)-T1@c(0,T1,w)
    comparison=(b(0,seeds),b(1,seeds)+c(0,T1,seeds),
                b(2,seeds)+2.*c(1,T1,seeds)+cc(seeds)+c(0,T2,seeds))
    agree=max(mx(a-b0) for a,b0 in zip(JETS,comparison))
    j0,j1,j2=[projection(G,K) for K in JETS]
    eig0,eig1,eig2=j0[1],j1[1],j2[1]
    D=line['selected_root'];ome,left,right,den,*z= S.one_root(eig0,(D['center'],D['radius']))
    base,R0=eig_curvature(eig0,eig1,eig2,ome,left,right,den)
    rescaled,R1=eig_curvature(eig0,eig1,eig2,ome,left,right,den,-1.79)
    scale=max(abs(a-b0) for a,b0 in zip(base,rescaled))
    # Decompose the genuinely new second-order orbital and amplitude responses
    # from the direct/mixed first-order jet terms and from eigenvector motion.
    C=left/den
    def proj_eval(X):return float(C@(projection(G,X)[1]@right))
    orbital=S.orbital_derivatives(h,g,k)
    o2=tuple(sum(z[i].m*q for q,z in zip(XX,orbital)) for i in (0,1))
    h2=G.hamiltonian(*o2)
    O2=exp_action(T0,h2@exp_action(T0,seeds,1.,degree),-1.,degree)
    A2=c(0,T2,seeds)
    original_direct=proj_eval(JETS[2]-O2-A2)
    orbit_second=proj_eval(O2);amplitude_second=proj_eval(A2)
    o1,o2a,curv_fixed,root_right,root_left=base
    er=o2a-(original_direct+orbit_second+amplitude_second+root_right)
    errf=max(mx(z) for z in RHF)
    errc=max(mx(G.drop(a[:,0])) for a in JETS)
    point_mat=max(mx(H[0]-h.m),mx(G0[0]-g.m),mx(eig0-W.jac('eom')))
    sig=[norm_s(J.m),norm_s(Jt)]
    residual0=max(float(mx(f.m)),float(mx(W.residual)))
    need(min(sig)>.001 and errf<1.e-9 and errc<2.e-8 and unit<2.e-9 and agree<2.e-8
         and point_mat<2.e-9 and residual0<1.e-10 and abs(er)<2.e-8 and scale<2.e-7,
         'Analytic response, full jet/commutator identity, polar orthogonality or gauge check unresolved')
    # Positive-direction signed coupling convention: nuclear + none at order 2.
    g0=float(W.energy+P.nE+s*dN);g1=float(j1[0]+dN);g2=float(j2[0]);exc=float(g0+ome)
    return dict(expansion_scalar_field_au=s,evaluation_field_vector_au=F.tolist(),
      field_position_BOHR=o.tolist(),nuclear_energy_field_derivative_Ha_per_au=dN,nuclear_energy_field_second_derivative=0.,
      ground_total_Ha=g0,excited_total_Ha=exc,positive_excitation_Ha=ome,
      ground_first_Ha_per_au=g1,excited_first_Ha_per_au=g1+o1,excitation_first_Ha_per_au=o1,
      ground_second_Ha_per_au2=g2,excited_second_Ha_per_au2=g2+o2a,excitation_second_Ha_per_au2=o2a,
      second_decomposition_Ha_per_au2=dict(explicit_and_mixed_first_order_path=original_direct,
        orbital_second_response=orbit_second,CCSD_amplitude_second_response=amplitude_second,
        right_EOM_vector_motion=root_right,left_EOM_vector_motion_equivalent=root_left,
        frozen_root_operator_second=curv_fixed,decomposition_roundoff_residual=float(abs(er))),
      analytic_stationary_response=dict(orbital_first_norm=float(np.linalg.norm(X)),orbital_second_norm=float(np.linalg.norm(XX)),
       CCSD_first_norm=float(np.linalg.norm(t1)),CCSD_second_norm=float(np.linalg.norm(t2)),RHF_CCSD_min_singular_values=sig,
       stationary_RHF_zero_first_second_max_Ha=float(errf),stationary_CCSD_zero_first_second_max_Ha=float(errc),
       orthogonal_Cayley_zeroth_first_second_max=float(unit),point_operator_reconstruction_max_Ha=float(point_mat),
       sparse_exponential_jet_vs_independent_commutator_max_Ha=float(agree),reciprocal_scale_test_error=float(scale)),
      non_Hermitian_root_response=R0,remote_nonreal_spectators=z[-1])
