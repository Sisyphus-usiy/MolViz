"""Cartesian permanent moments and same-root signed static-field cube at a vetted singlet knot."""
import numpy as np
from scipy.linalg import eig
from scipy.optimize import root
from . import eom_ten_electron_sp_singlet_optics as A
from .eom_ten_electron_sp_point import (B,NAMES,O,PAD,ClosedShellState,apply_closed,differentiate_metric,
     contract,exp_action,fock,fock_eval,full_fock,local_radii,mo_transform,mx,need,nuclear,orbital_derivatives,
     orbit_chart,rhf_stability,solve,sparse_h)
from .eom_ten_electron_selected_schur import selected_root_box
from .eom_six_electron_sp_optical import ao_position

old=A.old
PATH=A.PATH
SCOPE=('One authenticated 10e/7AO Cartesian s/p STO-3G singlet EOM-EE-CCSD path knot, clamped nuclei, stable singlet RHF/CCSD. '
       'Fully relaxed analytic first static-field derivatives of ground and selected excited total energies and their difference; '
       'one requested numerical signed finite-field point inside an entire guarded symmetric directional uniform-field segment. Binary64 analytic '
       'majorants with explicit slack, not outward-rounded intervals. No polarizability, transition moment, emission, spectrum, '
       'field ionization, nuclear relaxation, triplet properties or Windows.')
RESULT='molviz.ten-electron-singlet-static-stark-result/1'
SHIFTS=(np.array([.271,-.637,.123]),np.array([-.521,.333,.766]))
RANGE=(2.e-5,1.e-3)
ENERGY_FIELDS=('ground_CCSD_total_Ha','selected_excited_total_Ha','positive_selected_excitation_Ha')

def one_root(J,disc):
    w,L,R=eig(J,left=True,right=True)
    c,r=disc
    m=np.flatnonzero(abs(w-c)<r)
    need(len(m)==1,'No unique numerical singlet root in the authenticated/guarded disc; no ordinal fallback')
    j=int(m[0]);z=w[j];l=L[:,j].real;u=R[:,j].real;d=float(l@u)
    sep=float(min(abs(z-np.delete(w,j))))
    need(abs(z.imag)<1.e-9 and z.real>.015 and sep>.0005 and abs(d)>.12 and
          max(mx(J@u-z.real*u),mx(J.T@l-z.real*l))<8.e-8,'Selected physical singlet root became unresolved')
    ii=int(np.flatnonzero(np.lexsort((w.imag,w.real))==j)[0])
    return float(z.real),l,u,d,sep,ii,[[float(v.real),float(v.imag)] for k,v in enumerate(w) if k!=j and abs(v.imag)>1.e-9]

class Chart:
    def __init__(self,M,x,w):
        self.M=M;self.x=x;self.w=w
        self.G=G=M.det;self.k=np.array(w['rhf_state']);t=np.array(w['cc_state'])
        self.Z=M.gauss.Z;self.o=self.Z@x/np.sum(self.Z);self.charge=int(np.sum(self.Z)-2*O)
        self.nE=nuclear(x,self.Z)[0];self.zeros=np.zeros((G.n,)*4)
        raw=M.gauss.evaluate(x);S,K,V,eri=[raw[k][0] for k in NAMES]
        self.metric=S
        U,_=differentiate_metric(M.C0,B(S),B(np.zeros_like(S)),False)
        self.h,self.g=mo_transform(B(K+V),B(eri),U)
        self.U=U.m
        F,J,self.hm,self.gm=fock_eval(self.h,self.g,self.k)
        self.J=J.m
        self.C=self.U@orbit_chart(self.k)[1].m
        W=self.W=ClosedShellState(G,G.hamiltonian(self.hm.m,self.gm.m),t)
        self.start_pair=one_root(W.jac('eom'),(w['root_center'],w['root_radius']))
        self.AO=[ao_position(M.gauss,x,self.o+v) for v in (np.zeros(3),*SHIFTS)]
        self.v=np.einsum('xij,ip,jq->xpq',self.AO[0],self.U,self.U,optimize=True)
        self.residual=dict(RHF_max_Ha=float(mx(F.m)),CCSD_max_Ha=float(mx(W.residual)),
          orthogonality_max=float(mx(self.C.T@S@self.C-np.eye(G.n))),
          right_selected_spin_square_max=float(mx(G.S2@G.lift(self.start_pair[2]))),
          left_selected_spin_square_max=float(mx(G.S2@G.lift(self.start_pair[1]))),
          AO_position_origin_identity_max_bohr=max(float(mx(self.AO[0]-b-s[:,None,None]*S)) for b,s in zip(self.AO[1:],SHIFTS)))
        need(all(self.residual[k]<v for k,v in {'RHF_max_Ha':1.e-10,'CCSD_max_Ha':3.e-12,
             'orthogonality_max':1.e-10,'right_selected_spin_square_max':1.e-9,'left_selected_spin_square_max':1.e-9,
             'AO_position_origin_identity_max_bohr':2.e-10}.items()),
          'The original root and stationary MO/CC chart cannot be independently reconstructed at this knot')

    def line(self,a,v):
        # One shared signed affine field parameter u in [-1,1]. Keep
        # cancellation before absolute values; arbitrary independent xyz
        # field perturbations are NOT covered by this directional segment.
        H=np.einsum('x,xij->ij',v,self.v,optimize=True)
        g=B(self.g.m,PAD);base=B(self.h.m,PAD,a*H)
        G=self.G;k=self.k;W=self.W;t=W.t;J0=W.jac()
        D=self.C.T@np.einsum('x,xij->ij',v,self.AO[0],optimize=True)@self.C
        X=np.linalg.solve(self.J,-D[O:,:O].ravel())
        mat=G.hamiltonian(D,self.zeros)
        for dx,(h,b) in zip(X,orbital_derivatives(self.hm,self.gm,k)):
            mat+=dx*G.hamiltonian(h.m,b.m)
        df=exp_action(W.T,mat@exp_action(W.T,G.e0,1.,G.degree),-1.,G.degree)
        T=np.linalg.solve(J0,-G.drop(df))
        k1,t1=a*X,a*T
        def close(predictor,J,eta0,check,cap,factors,label,floor):
            eta,_=contract(predictor,eta0,J,J)
            for fac in factors:
                rho=max(2.e-9,floor,eta*fac)
                if rho>cap:break
                box,Jb=check(rho)
                _,q=contract(predictor,B(np.zeros_like(predictor)),J,Jb)
                if q<.85 and eta+q*rho<rho:return dict(radius=float(rho),eta=float(eta),q=float(q)),box
            raise A.Error('E_NOCONV',f'Signed field {label} contraction did not close')
        f0,_,h0,b0=fock_eval(base,g,B(k,0.,k1))
        def rhf(v):
            F,J,h,b=fock_eval(base,g,B(k,v,k1))
            return (h,b),J
        # The same old zero-field enclosure must fit from the start. For
        # a symmetry-suppressed signed residual the natural rounded Newton
        # radius can be no larger than the previous radius; test a bigger box,
        # not a weaker membership or contraction predicate.
        r,(h,b)=close(k,self.J,f0,rhf,.023,(1.03,1.2,1.7,3.),'RHF',self.w['rhf_radius']+4.e-11)
        F=full_fock(h,b);o,z=F[:O,:O],F[O:,O:]
        auf=float(np.linalg.eigvalsh((z.m+z.m.T)*.5)[0]-np.linalg.eigvalsh((o.m+o.m.T)*.5)[-1]
                  -np.linalg.norm(o.r,2)-np.linalg.norm(z.r,2)-2*PAD)
        stable=rhf_stability(self.M,sparse_h(G,h,b,False))
        need(min(stable)>.025 and auf>.015,'Whole signed field line lacks a stable Aufbau RHF reference')
        H=sparse_h(G,h,b);tp=B(t,0.,t1);C=B(np.linalg.inv(J0))
        f=(C@apply_closed(G,sparse_h(G,h0,b0),tp).residual()).a
        # Certified mean-value bound on independent off-predictor RHF error
        # before the absolute value of the preconditioned residual. This does
        # not assume RHF remainder and signed field shrink in the same way.
        pp=[(C@apply_closed(G,sparse_h(G,q,z),tp).residual()).a
            for q,z in orbital_derivatives(h,b,B(k,r['radius'],k1))]
        oterm=r['radius']*np.sum(pp,axis=0)
        eta=float(np.max(f+oterm)+3.e-10)
        def cc():
            for fac in (1.08,1.2,1.45,1.7,3.):
                rad=max(2.e-9,self.w['cc_radius']+4.e-11,fac*eta)
                if rad>.055:break
                D=apply_closed(G,H,B(t,rad,t1));K=D.J('residual')
                _,q=contract(t,B(np.zeros_like(t)),J0,K)
                if q<.85 and eta+q*rad<rad:return dict(radius=float(rad),eta=eta,q=float(q)),D
            raise A.Error('E_NOCONV','Whole signed field line coherent CCSD contraction did not close')
        C,D=cc()
        N=selected_root_box(D.J('eom'),W.jac('eom'),self.start_pair[5])
        need(N is not None,'Whole signed field line does not isolate the real simple authenticated target')
        w=self.w
        margins=dict(rhf_radius_margin=float(r['radius']-w['rhf_radius']-1.e-11),
            CCSD_radius_margin=float(C['radius']-w['cc_radius']-1.e-11),
            target_exclusion_margin_Ha=N['exclusion_radius']-(abs(N['center']-w['root_center'])+w['root_radius']+1.e-10))
        # Require containment, not overlap. Radius floors above have all
        # gone through the same contraction, stability and Schur checks.
        need(min(margins.values())>0.,'Original authenticated zero-field point does not glue to the field line')
        nuclear_interval=B(self.nE,PAD,-a*float(v@(self.Z@(self.x-self.o))))
        E0=apply_closed(G,sparse_h(G,h,b,False),B(t,C['radius'],t1)).r0[G.i]+nuclear_interval
        gap=B(N['center'],N['radius']);EE=E0+gap
        interval=lambda w:[float(w.m-w.r-PAD),float(w.m+w.r+PAD)]
        E=dict(zip(ENERGY_FIELDS,map(interval,(E0,EE,gap))))
        return dict(RHF=r,CCSD=C,selected_root=N,zero_field_witness_membership=margins,
          RHF_positive_Aufbau_lower_Ha=auf,RHF_real_and_imaginary_collinear_curvature_lower=stable,
          energy_intervals_Ha=E,field_halfwidth_au=a,unit_lab_field_direction=v.tolist(),
          certified_signed_complete_interval_not_a_3D_box=True,
          RHF_affine_prediction_halfstep=k1.tolist(),CCSD_affine_prediction_halfstep=t1.tolist(),
          CCSD_coherent_field_residual_bound_Ha=f.tolist(),CCSD_independent_orbital_remainder_bound_Ha=oterm.tolist(),
          CCSD_residual_pad_Ha=3.e-10)

    def derivatives(self):
        G=self.G;W=self.W;k=self.k
        om,l,r,den,*_=self.start_pair
        L=G.lift(l/den);R=G.lift(r)
        Z,P=W.eom_adjoint(l,r,den)
        J=W.jac()
        eta=G.drop(W.apply(G.e0,True));z_ground=np.linalg.solve(J.T,eta)
        orb=orbital_derivatives(self.hm,self.gm,k)
        J2=np.column_stack([fock(h,g).m.ravel() for h,g in orb])
        mats=[G.hamiltonian(h.m,g.m) for h,g in orb]
        ex=lambda x,d,trans=False:exp_action(W.T.T if trans else W.T,x,d,G.degree)
        def tb(H,v):return ex(H@ex(v,+1.),-1.)
        def ex_fixed(H):return W.fixed_orbital_derivative(H,l,r,den,Z)
        def gr_fixed(H):
            v=tb(H,G.e0)
            return float(v[G.i]-z_ground@G.drop(v))
        yg=np.array([gr_fixed(H) for H in mats]);ye=np.array([ex_fixed(H) for H in mats])
        zg=np.linalg.solve(J2.T,yg);ze=np.linalg.solve(J2.T,ye)
        sigma=[float(np.linalg.svd(k,compute_uv=False)[-1]) for k in (J2,J)]
        err=[float(v) for v in (mx(J2-self.J),mx(J.T@Z-P),mx(J.T@z_ground-eta),mx(J2.T@zg-yg),mx(J2.T@ze-ye))]
        need(min(sigma)>.001 and max(err)<2.e-9 and max(np.linalg.norm(v) for v in (Z,z_ground,zg,ze))<1.e3,
             'Coupled ground/excited static field adjoint conditioning or residual is unresolved')
        def at(AO,o):
            native=[];forward=[];response=[];E=[]
            for p,ns in zip(AO,self.Z@(self.x-o)):
                a=self.C.T@p@self.C
                U=G.hamiltonian(a,self.zeros);S=a[O:,:O].ravel()
                dx=np.linalg.solve(J2,-S)
                H=U+sum(q*z for q,z in zip(dx,mats))
                tg=-G.drop(tb(H,G.e0));dt=np.linalg.solve(J,tg)
                F0=tb(H,G.e0)+W.dapply(G.e0,dt)
                F1=tb(H,R)+W.dapply(R,dt)
                g=float(ns-gr_fixed(U)+zg@S);e=float(ns-ex_fixed(U)+ze@S)
                native.append([g,e,e-g])
                g1=float(ns-F0[G.i]);e1=float(ns-L@F1)
                forward.append([g1,e1,e1-g1])
                response.append([float(zg@S),float(ze@S),float(ze@S-zg@S)])
                E.extend([mx(J2@dx+S),mx(J@dt-tg)])
            return np.array(native).T,np.array(forward).T,np.array(response).T,float(max(E))
        centers=[self.o,self.o+SHIFTS[0],self.o+SHIFTS[1]]
        P=[at(a,b) for a,b in zip(self.AO,centers)]
        a,b,r,e=P[0]
        expected=lambda sh:np.array([-self.charge*sh,-self.charge*sh,np.zeros(3)])
        cov=max(float(mx(a0-a-expected(sh))) for (a0,_,_,_),sh in zip(P[1:],SHIFTS))
        dist=max(float(mx(a0-b0)) for a0,b0,_,_ in P)
        rhs=max(q[3] for q in P)
        need(cov<2.e-9 and dist<2.e-9 and rhs<2.e-9,
          'Independent linearized/static adjoint or signed charge-origin law disagrees')
        return dict(ground_permanent_e_bohr=a[0].tolist(),selected_excited_permanent_e_bohr=a[1].tolist(),
          excitation_difference_e_bohr=a[2].tolist(),analytic_forward_permanents_and_difference_e_bohr=b.tolist(),
          orbital_response_contributions_e_bohr=r.tolist(),alternate_origins_bohr=[v.tolist() for v in centers[1:]],
          alternate_origin_permanents_and_difference_e_bohr=[z[0].tolist() for z in P[1:]],
          signed_charge_origin_law_residual_e_bohr=cov,analytic_adjoint_forward_residual_e_bohr=dist,
          linearized_RHF_CCSD_residual_max=rhs,coupled_RHF_and_CCSD_min_singular_values_Ha=sigma,
          coupled_adjoint_and_jacobian_residual_max=max(err))

    def energies(self,u,box):
        k=self.k;W=self.W;G=self.G
        D=box['selected_root']; F=u*np.array(box['unit_lab_field_direction'])
        q0=u/box['field_halfwidth_au']
        h=B(self.h.m+np.einsum('x,xij->ij',F,self.v,optimize=True));g=self.g
        def fn(q):
            f,j,*_=fock_eval(h,g,q);return f.m,j.m
        if not any(F):q=k
        else:q=root(fn,k,jac=True,tol=6.e-13).x
        f,j,H,V=fock_eval(h,g,q)
        if not any(F):z=W
        else:z,_=solve(G,G.hamiltonian(H.m,V.m),W.t)
        w,*tail=one_root(z.jac('eom'),(D['center'],D['radius']))
        n=self.nE-F@(self.Z@(self.x-self.o))
        E=z.energy+n;vals={k:float(v) for k,v in zip(ENERGY_FIELDS,(E,E+w,w))}
        margins=[box['RHF']['radius']-float(mx(k+q0*np.array(box['RHF_affine_prediction_halfstep'])-q)),
                 box['CCSD']['radius']-float(mx(W.t+q0*np.array(box['CCSD_affine_prediction_halfstep'])-z.t)),
                 D['radius']-abs(D['center']-w)]
        need(min(margins)>0. and mx(f.m)<1.e-10 and mx(z.residual)<3.e-12 and all(
           box['energy_intervals_Ha'][k][0]<v<box['energy_intervals_Ha'][k][1] for k,v in vals.items()),
           'Signed numerical field solution does not match the whole-line stationary/selected-root enclosure')
        return dict(energies_Ha=vals,energy_field_vector_au=np.asarray(F).tolist(),stationary_and_target_membership_margins=margins,
         stationary_RHF_max_Ha=float(mx(f.m)),stationary_CCSD_max_Ha=float(mx(z.residual)),
         stationary_RHF_coordinates=q.tolist(),stationary_CCSD_coordinates=z.t.tolist(),
         numerical_nonreal_remote_spectators_Ha=tail[-1],nuclear_field_term_Ha=float(n-self.nE))

def at(M,x,w,a,v,u):
    P=Chart(M,x,w);B0=P.line(a,v);D=P.derivatives()
    q=P.energies(0.,B0);r=P.energies(u,B0)
    return dict(root_charge=P.charge,reference_center_of_nuclear_charge_bohr=P.o.tolist(),
      root_origin_field_identity='H_el=H_el(0)+F·sum_e(r_e-origin); E_nuc(F)=E_nuc(0)-F·sum_A Z_A(R_A-origin)',
      zero_field_reconstructed_residuals=P.residual,guarded_whole_signed_field_line=B0,signed_static_derivatives=D,
      zero_field=q,requested_signed_field=r,
      negative_and_positive_field_endpoints=[P.energies(-a,B0),P.energies(a,B0)],numerical_Stark_deltas_Ha={k:r['energies_Ha'][k]-q['energies_Ha'][k] for k in ENERGY_FIELDS})
