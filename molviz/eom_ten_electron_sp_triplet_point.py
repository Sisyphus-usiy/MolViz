"""Genuine S=1 M_s=0 ten-electron fixed-point EOM-EE-CCSD analytic nuclear gradient."""
from collections import defaultdict
import numpy as np
from scipy.sparse import csr_matrix
from scipy.linalg import eig
from .eom_ten_electron_sp_point import (Point,apply_closed,fock,fock_eval,full_fock,orbit_chart,orbital_derivatives,
    NAMES,N,O,V,PAD,need,nuclear,mo_direction,differentiate_metric,mx,solve,local_radii,
    B,box_ao,sparse_h,rhf_stability,exp_action,internal_basis,pairfield,dual)
from .eom_ten_electron_selected_schur import selected_eigen,selected_root_box
from .sparse_four_electron_cc import action,strings,hgraph
from .eom_four_electron_segment import Error

def ladder(D,F,n):
    idx={d:i for i,d in enumerate(F)}
    rr=[];cc=[];vv=[]
    for j,d in enumerate(D):
        for k in range(n):
            p,s=action(d,(k+n,),(k,))
            if s:rr.append(idx[p]);cc.append(j);vv.append(s)
    return csr_matrix((vv,(rr,cc)),shape=(len(F),len(D)))

class Triplet:
    def __init__(self,G):
        n=G.n
        S=G.S2[G.sd,:][:,G.sd].toarray()
        V=[];groups=defaultdict(list)
        K=[tuple(((G.D[j]>>a)&1)+((G.D[j]>>(a+n))&1) for a in range(n)) for j in G.sd]
        for i,k in enumerate(K):groups[k].append(i)
        T=np.zeros((len(K),65));o=0
        for k,I in sorted(groups.items()):
            f,U=np.linalg.eigh(S[np.ix_(I,I)])
            C=U[:,abs(f-2.)<1.e-9];e=C.shape[1]
            T[np.ix_(I,np.arange(o,o+e))]=C
            o+=e
        # Integer spin angular momentum: max S=2 in this SD rank area,
        # this polynomial has exactly the S=1 spectral projection.
        exact=(S@(6.*np.eye(len(S))-S))/8.
        residual=float(mx(S@T-2.*T));proj=float(mx(T@T.T-exact));ortho=float(mx(T.T@T-np.eye(65)))
        singlet=float(mx(G.U.T@T))
        need(o==65 and max(residual,proj,ortho,singlet)<1.e-10,
             'Spin-triplet SD codec failed its exact S²=2 polynomial or singlet-orthogonality gate')
        self.T=T;self.U=np.zeros((G.nd,65));self.U[G.sd]=T
        self.D1=strings(n,G.occ+1,G.occ-1)
        self.Sp=ladder(G.D,self.D1,n)
        self.next=ladder(self.D1,strings(n,G.occ+2,G.occ-2),n)
        self.U1=self.Sp@self.U/np.sqrt(2.)
        self.meta=dict(Ms0_SD_dimension=len(K),Ms0_determinants=G.nd,Ms1_determinants=len(self.D1),
            singlet_ground_SD_dimension=G.size,triplet_SD_dimension=T.shape[1],spin_square_target=2.,
            spin_square_codec_residual=residual,polynomial_projector_error=proj,orthonormal_codec_error=ortho,
            cross_singlet_triplet_norm_inf=singlet,Mplus1_codec_orthonormality_error=float(mx(self.U1.T@self.U1-np.eye(65))),
            Mplus1_second_raise_residual=float(mx(self.next@self.U1)))
        need(self.meta['Mplus1_codec_orthonormality_error']<1.e-10 and self.meta['Mplus1_second_raise_residual']<1.e-10,
             'S+ / sqrt(2) is not an isometry from M_s=0 triplet to M_s=1')
        r1=np.array([(v&~G.ref).bit_count() for v in self.D1]);s1=(r1<1)|(r1>2)
        need(mx(self.U1[s1])==0.,'Spin raising changed the reference excitation rank')
        self.idx={d:i for i,d in enumerate(self.D1)}

    def shifted_projected(self,W):
        return self.U.T@W.apply(self.U)-W.energy*np.eye(65)

    def shifted_interval(self,W):
        p=W.apply(self.U)
        a=B(self.U.T@p.m,abs(self.U.T)@p.e,self.U.T@p.d)
        return a-W.r0[W.G.i]*np.eye(65)

    def spin_check(self,G,W,h,g,J):
        # Independent Hilbert-space M_s=+1 determinant actions. The amplitude
        # tensor remains the exact unmodified S=0 CCSD reference.
        D=self.D1
        H1=hgraph(G.n,D,self.idx).form(h,g)
        field=G.U@W.t
        row=[];col=[];val=[]
        for p,q in enumerate(G.sd):
            if field[p]==0.:continue
            dest=G.D[q]
            removed=tuple(i for i in range(2*G.n) if (G.ref&~dest)>>i&1)
            added=tuple(i for i in reversed(range(2*G.n)) if (dest&~G.ref)>>i&1)
            b,s0=action(G.ref,removed,added)
            need(b==dest and bool(s0),'Bad reference amplitude normalization in M_s=+1 spin ladder check')
            for j,v in enumerate(D):
                a,s=action(v,removed,added)
                if s:row.append(self.idx[a]);col.append(j);val.append(s*s0*field[p])
        T1=csr_matrix((val,(row,col)),shape=(len(D),len(D)))
        Tscale=float(mx((T1@self.Sp-self.Sp@W.T).data)) if (T1@self.Sp-self.Sp@W.T).nnz else 0.
        Hcomm=H1@self.Sp-self.Sp@W.H
        Hscale=float(mx(Hcomm.data)) if Hcomm.nnz else 0.
        U=self.U1
        out=exp_action(T1,H1@exp_action(T1,U,1.,G.degree),-1.,G.degree)
        positive=U.T@out-W.energy*np.eye(65)
        sing=G.lift(np.eye(G.size))
        Wt=W.apply(self.U)
        SF=float(max(mx(sing.T@Wt),mx(self.U.T@W.apply(sing))))
        class_res=float(mx(G.S2@Wt-2.*Wt))
        z=float(mx(positive-J))
        need(max(Tscale,Hscale,SF,class_res,z)<2.e-9,'CCSD similarity failed independent M_s=+1 spin ladder or singlet leakage control')
        return dict(self.meta,Hamiltonian_raises_commutator_Ha=Hscale,singlet_cluster_raises_commutator=Tscale,
                opposite_singlet_triplet_similarity_blocks_Ha=SF,
                full_triplet_similarity_spin_square_residual_Ha=class_res,
                normalized_Mplus1_entire_65D_Jacobian_difference_Ha=z)

def pair(J,i):
    a=selected_eigen(J,i)
    need(a is not None,'Requested physical triplet is not a positive simple real well-conditioned root: no crossing inferred')
    w,L,R=eig(J,left=True,right=True)
    j=np.lexsort((w.imag,w.real))[i]
    l=L[:,j].real;r=R[:,j].real;den=float(l@r)
    return a[0],l,r,den,a[2],a[3]

class TripletPoint(Point):
    def certify(self):
        # Reuse exact stable all-electron native reference construction, not
        # the previous singlet EXCITED-state root gates/results.
        from scipy.optimize import root
        G=self.det;T=Triplet(G)
        sel=box_ao(self,[self.raw[n] for n in NAMES],0.)
        need(sel is not None,'Native triplet fixed point lacks a verified positive AO metric')
        h,g=sel;hh,gg=B(h.m),B(g.m)
        def f(x):
            R,J,*_=fock_eval(hh,gg,x);return R.m,J.m
        k=root(f,np.zeros(O*V),jac=True,tol=6.e-13).x
        R,J,a,b=fock_eval(hh,gg,k)
        need(mx(R.m)<1.e-10,'Ten-electron triplet reference restricted orbital equations are not resolved')
        W,_=solve(G,G.hamiltonian(a.m,b.m));jc=W.jac()
        E=T.shifted_projected(W)
        root_pair=pair(E,self.rank)
        def bi(x):
            F,K,p,q=fock_eval(h,g,x);return (p,q),K
        F,*_=fock_eval(h,g,B(k))
        rhf,(p,q)=local_radii(k,F,J.m,bi,.023,(1.03,1.2,1.7,3.),'triplet ancestral RHF')
        A=full_fock(p,q);o,v=A[:O,:O],A[O:,O:]
        auf=float(np.linalg.eigvalsh((v.m+v.m.T)*.5)[0]-np.linalg.eigvalsh((o.m+o.m.T)*.5)[-1]
                  -np.linalg.norm(o.r,2)-np.linalg.norm(v.r,2)-2*PAD)
        lower=rhf_stability(self,sparse_h(G,p,q,False))
        need(min(lower)>.025 and auf>.015,'Triplet initial restricted collinear RHF Hessian/Aufbau enclosure failed')
        H=sparse_h(G,p,q)
        t=W.t;defect=apply_closed(G,H,B(t)).residual()
        def ci(x):
            D=apply_closed(G,H,x);return D,D.J('residual')
        cc,X=local_radii(t,defect,jc,ci,.055,(1.08,1.2,1.45,1.7,3.),'triplet ancestral singlet CCSD')
        branch=selected_root_box(T.shifted_interval(X),E,self.rank)
        need(branch is not None,'Positive simple real physical triplet block Schur disc did not close')
        en,nf=nuclear(self.X,self.gauss.Z)
        ET=apply_closed(G,sparse_h(G,p,q,False),B(t,cc['radius'])).r0[G.i]+B(branch['center'],branch['radius'])+B(en,PAD)
        self.G=G;self.T=T;self.W=W;self.mo=(a,b);self.k=k;self.orb_J=J.m;self.cc_J=jc;self.target_pair=root_pair
        self.total=float(W.energy+root_pair[0]+en);self.ground=float(W.energy+en);self.nt=nf
        need(abs(self.total-ET.m)<ET.r,'Actual ten-electron triplet total does not bind the enclosed electronic root')
        return dict(rhf=rhf,singlet_ground_ccsd=cc,restricted_triplet=branch,
            aufbau_lower_hartree=auf,real_collinear_RHF_hessian_lower=lower[0],
            imaginary_collinear_RHF_hessian_lower=lower[1],
            excited_total_hartree_center=float(ET.m),excited_total_hartree_radius=float(ET.r),
            spin_sector_and_intertwiner=T.spin_check(G,W,a.m,b.m,E))

    def gradient(self):
        G,T,W=self.G,self.T,self.W
        J=self.cc_J;K=self.orb_J;x=self.X;k=self.k;h,g=self.mo
        om,l,r,den,sep,_=self.target_pair
        L=T.U@(l/den);R=T.U@r
        # Hellmann--Feynman in a biorthogonal EOM block only; true fraction
        # forms the electronic target derivative, whose singlet CC response
        # is adjointed by the ground-state residual Jacobian.
        y=G.dual_action(W.apply(L,True),R)-G.dual_action(L,W.apply(R))
        z=np.linalg.solve(J.T,y)
        fexp=lambda T,v,s:exp_action(T,v,s,G.degree)
        a=fexp(W.T.T,L,-1.);b=fexp(W.T,R,1.)
        u=fexp(W.T.T,G.lift(z),-1.);v=fexp(W.T,G.e0,1.)
        P=G.hg;rr=np.repeat(np.arange(G.nd),np.diff(P.ptr));cc=P.cols
        phi=dual(P,a[rr]*b[cc]-u[rr]*v[cc])
        orbs=orbital_derivatives(h,g,k)
        OR=[G.hamiltonian(a.m,b.m) for a,b in orbs]
        K1=np.column_stack([fock(p,q).m.ravel() for p,q in orbs])
        ox=np.array([phi@pairfield(p.m,q.m) for p,q in orbs])
        w=np.linalg.solve(K1.T,ox)
        adj=[];direct=[];ce=[];re=[];cc_resp=[];rhf_resp=[]
        C=orbit_chart(k)[1]
        for d in np.eye(9).reshape(9,3,3):
            s=self.gauss.evaluate(x,d)
            A=[B(s[q][0]) for q in NAMES];dA=[B(s[q][1]) for q in NAMES]
            D,dD=differentiate_metric(self.C0,A[0],dA[0],False)
            _,_,p,q=mo_direction(A[1]+A[2],A[3],D@C,dA[1]+dA[2],dA[3],dD@C)
            rhs=fock(p,q).m.ravel();nd=float(np.sum(self.nt*d))
            rhf_resp.append(float(-w@rhs));adj.append(float(phi@pairfield(p.m,q.m)-w@rhs+nd))
            k1=np.linalg.solve(K1,-rhs);re.append(float(mx(K1@k1+rhs)))
            H=G.hamiltonian(p.m,q.m)
            for a,b in zip(k1,OR):H=H+a*b
            def dH(v):return fexp(W.T,H@fexp(W.T,v,1.),-1.)
            f=G.drop(dH(G.e0));t1=np.linalg.solve(J,-f);cc_resp.append(float(-z@f));ce.append(float(mx(J@t1+f)))
            direct.append(float(L@(dH(R)+W.dapply(R,t1))+nd))
        D,P=[np.array(y).reshape(3,3) for y in (adj,direct)]
        U,_=internal_basis(x)
        res=dict(rhf_adjoint=float(mx(K1.T@w-ox)),singlet_CCSD_adjoint=float(mx(W.vjp(z)-y)),
                 rhf_forward=max(re),singlet_CCSD_forward=max(ce))
        ss=float(mx(G.S2@R-2.*R));rt=float(mx(G.S2@L-2.*L))
        opt=float(mx(D-P));rigid=float(mx(U.T@D.ravel()));sigma=float(np.linalg.svd(J,compute_uv=False)[-1])
        C=G.drop(R)
        need(sigma>1.e-3 and mx(K1-K)<1.e-9 and opt<3.e-8 and rigid<3.e-8 and
             max(max(res.values()),ss,rt,float(mx(C)))<2.e-9 and mx(W.residual)<3.e-12 and
             max(np.linalg.norm(w),np.linalg.norm(z))<1.e3,
             'Triplet spin, moving-basis RHF/ground CCSD adjoint or rigid-response check failed')
        return dict(cartesian_gradient_hartree_per_bohr=D.tolist(),forward_gradient_hartree_per_bohr=P.tolist(),
            selected_triplet_excitation_hartree=float(om),numerical_triplet_total_energy_hartree=self.total,
            numerical_singlet_CCSD_ground_total_energy_hartree=self.ground,physical_triplet_neighbor_gap_hartree=float(sep),
            native_biorthogonal_normalization=float(abs(den)),right_S2minus2_residual=ss,left_S2minus2_residual=rt,
            leakage_selected_right_into_singlet_SD=float(mx(C)),gradient_adjoint_forward_delta_Ha_per_bohr=opt,
            absolute_rigid_gradient_residual_Ha_per_bohr=rigid,numerical_response_errors=res,
            retained_singlet_CCSD_ground_residual_Ha=float(mx(W.residual)),singlet_ground_CCSD_jacobian_minimum_sigma=sigma,
            relaxed_RHF_response_components_Ha_per_bohr=rhf_resp,relaxed_singlet_CCSD_response_components_Ha_per_bohr=cc_resp)
