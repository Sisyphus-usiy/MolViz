"""Fixed-point all-electron 10e/7AO restricted EOM-EE-CCSD and analytic nuclear response."""
import numpy as np
from scipy.sparse import csr_matrix
from .sparse_four_electron_cc import action,strings,mask,hgraph,supabs as mx
from .sparse_six_electron_cc import ClosedShellGraph,ClosedShellState,solve,exp_action
from .eom_six_electron_sp_bounds import local_singlet_basis,root_box
from .eom_six_electron_path_core import stability_actions,rhf_stability
from .cartesian_sp_integrals import SPGaussian,NAMES
from .eom_four_electron_segment import Error
from .eom_four_electron_interval import B,ei,inv_center,mo_transform
from .eom_four_electron_determinants import contract
from .eom_four_electron_adjoint import differentiate_metric,mo_direction,nuclear
from .eom_sparse_sp_affine import box_ao,sparse_h,stack,Enclosure
from .sparse_six_electron_nuclear import dual,pairfield
from .eom_sparse_sp_triatomic_model import internal_basis

O,V,N=5,2,7
PAD=2.e-12
def need(c,msg,code='E_NOCONV'):
    if not c:raise Error(code,msg)

class TenGraph(ClosedShellGraph):
    """Exact M_s=0; excitation degree <= 2*min(5,2)=4."""
    def __init__(self):
        n,occ=self.n,self.occ=N,O
        self.degree=2*min(n-occ,occ)
        self.D=D=strings(n,occ,occ);idx={v:i for i,v in enumerate(D)}
        self.nd=len(D);self.ref=ref=mask([*range(occ),*range(n,n+occ)]);self.i=idx[ref]
        self.rank=np.array([(v&~ref).bit_count() for v in D])
        self.sd=np.flatnonzero((self.rank>0)&(self.rank<=2));self.e0=np.eye(1,self.nd,self.i).ravel()
        U=strings(n,occ+1,occ-1);up={v:i for i,v in enumerate(U)}
        row=[];col=[];v=[]
        for j,d in enumerate(D):
            for a in range(n):
                k,sign=action(d,(a+n,),(a,))
                if sign:row.append(up[k]);col.append(j);v.append(sign)
        S=csr_matrix((v,(row,col)),shape=(len(U),len(D)))
        self.S2=(S.T@S).tocsr()
        A=self.S2[self.sd,:][:,self.sd].toarray()
        e,U=np.linalg.eigh(A);self.U=U[:,e<1.e-9];self.size=self.U.shape[1]
        self.U=local_singlet_basis(self)
        need((self.nd,self.size,self.degree)==(441,65,4) and max(self.rank)==4 and mx(A@self.U)<1.e-10,
             'Ten-electron rank, spin and signed determinant graph did not close')
        self.hg=hgraph(n,D,idx)
        row=[];col=[];raw=[];sign=[]
        for j,b in enumerate(self.sd):
            rs=tuple(i for i in range(2*n) if (ref&~D[b])>>i&1)
            ad=tuple(i for i in reversed(range(2*n)) if (D[b]&~ref)>>i&1)
            k,s0=action(ref,rs,ad)
            need(k==D[b] and bool(s0),'Invalid exact reference-to-excitation normalization')
            for l,d in enumerate(D):
                k,s=action(d,rs,ad)
                if s:
                    a=idx[k];need(self.rank[a]==self.rank[l]+len(rs),'Actual T is not strictly rank raising')
                    row.append(a);col.append(l);raw.append(j);sign.append(s*s0)
        self.row=np.array(row,dtype=np.int32);self.col=np.array(col,dtype=np.int32)
        self.raw=np.array(raw,dtype=np.int32);self.sign=np.array(sign,dtype=np.int8)
        self.val_order=np.lexsort((self.col,self.row))
        need(len(np.unique(self.row*self.nd+self.col))==len(self.row),'Nonunique signed cluster-action slots')
        self.ptr=np.r_[0,np.cumsum(np.bincount(self.row,minlength=self.nd))].astype(np.int32)
        self.Xcol=self.col[self.val_order].astype(np.int32,copy=True)
        self.oneops={}
        for a in range(occ,n):
            for i in range(occ):
                row=[];col=[];sign=[]
                for p in (0,n):
                    for j,d in enumerate(D):
                        k,v=action(d,(i+p,),(a+p,))
                        if v:row.append(idx[k]);col.append(j);sign.append(v)
                self.oneops[a,i]=csr_matrix((sign,(row,col)),shape=(self.nd,self.nd))

def full_fock(h,g):
    return h+2.*ei('pqii->pq',g[:,:,:O,:O])-ei('piiq->pq',g[:,:O,:O,:])

def fock(h,g):
    return full_fock(h,g)[O:,:O]

def orbit_chart(x):
    x=x if isinstance(x,B) else B(x)
    def form(v,sgn):
        K=np.zeros((N,N));K[O:,:O]=v.reshape(V,O);K[:O,O:]=sgn*K[O:,:O].T
        return K
    K=B(form(x.m,-1),form(x.e,1),form(x.d,-1))
    L=inv_center(np.eye(N)-K)
    need(L is not None,'Ten-electron restricted Cayley chart is unresolved')
    return L,L@K+L

def orbital_derivatives(a,z,x):
    L,Q=orbit_chart(x)
    out=[]
    for p in range(O*V):
        R=np.zeros((N,N));v,o=divmod(p,O);R[v+O,o]=1.;R[o,v+O]=-1.
        C=Q.T@(2.*L@R@L)
        out.append((C.T@a+a@C,ei('pa,pbcd->abcd',C,z)+ei('pb,apcd->abcd',C,z)
             +ei('pc,abpd->abcd',C,z)+ei('pd,abcp->abcd',C,z)))
    return out

def fock_eval(h,g,x):
    _,Q=orbit_chart(x)
    a,z=mo_transform(h,g,Q)
    vec=lambda q:B(q.m.ravel(),q.e.ravel(),q.d.ravel())
    return vec(fock(a,z)),stack([vec(fock(i,j)) for i,j in orbital_derivatives(a,z,x)]),a,z

def apply_closed(G,H,t):
    need(G.degree==4,'Affine graph must truncate after degree four')
    return Enclosure(G,H,t)

def local_radii(mid,r0,R,check,limit,factors,label):
    eta,_=contract(mid,r0,R,R);q=None
    for factor in factors:
        radius=max(factor*eta,2.e-9)
        if radius>limit:break
        result,J=check(B(mid,radius))
        _,q=contract(mid,r0,R,J)
        if q<.85 and eta+q*radius<radius:
            return dict(radius=float(radius),eta=float(eta),q=float(q)),result
    raise Error('E_NOCONV',f'Ten-electron {label} contraction failed (eta={eta}, q={q}); no crossing inferred')

class Point:
    def __init__(self,labels,charge,X,rank):
        import pyscf
        from pyscf import gto,scf,ao2mo
        need(pyscf.__version__=='2.15.1','Exact independent PySCF basis/reference provider 2.15.1 required','E_ENGINE_MISSING')
        self.X=X;self.rank=rank-1
        self.mol=m=gto.M(atom=list(zip(labels,X)),charge=charge,spin=0,basis='STO-3G',unit='Bohr',
                         cart=True,verbose=0,symmetry=False,max_memory=180)
        need(m.nao_nr()==N and m.nelectron==2*O,'Require genuine seven Cartesian s/p AOs and ten all-electron electrons','E_USAGE')
        self.gauss=SPGaussian.from_mol(m)
        self.raw=self.gauss.evaluate(X)
        S,K,V,g=[self.raw[k][0] for k in NAMES]
        a=scf.RHF(m);a.chkfile=None;a.conv_tol=5.e-14;a.conv_tol_grad=1.e-9;a.max_cycle=145;a.diis_space=8
        a.get_ovlp=lambda *args:S.copy()
        a.get_hcore=lambda *args:K+V
        a._eri=ao2mo.restore(8,g,N)
        a.kernel()
        gap=float(a.mo_energy[O]-a.mo_energy[O-1])
        need(a.converged and gap>.015,'Actual native s/p restricted RHF failed convergence/Aufbau')
        *_,i,e=a.stability(internal=True,external=True,return_status=True)
        need(i and e,'Actual native s/p RHF is internally or externally unstable')
        self.reference_gap=gap
        self.C0=np.asarray(a.mo_coeff)
        self.det=TenGraph()
        self.orb=stability_actions(self.det)

    def certify(self):
        # Point residuals are solved in exactly the same centered metric/Cayley chart that is enclosed.
        from scipy.optimize import root
        G=self.det
        P=box_ao(self,[self.raw[k] for k in NAMES],0.)
        need(P is not None,'Ten-electron moving AO metric positive-definiteness could not be enclosed')
        h,g=P;hh,gg=B(h.m),B(g.m)
        def f(k):
            F,J,*_=fock_eval(hh,gg,k);return F.m,J.m
        k=root(f,np.zeros(O*V),jac=True,tol=6.e-13).x
        v,K,A,Z=fock_eval(hh,gg,k)
        need(mx(v.m)<1.e-10,'Ten-electron stationary restricted orbital equations did not close')
        W,_=solve(G,G.hamiltonian(A.m,Z.m))
        Jc=W.jac()
        J1,om,l,r,den,sep=W.pair(self.rank)
        t=W.t
        # No movement or inferred result outside this one geometry. A scalar interval around
        # amplitude/reference coordinates is not a bound over nuclear displacements.
        def rhf_in(kb):
            F,J,ha,ga=fock_eval(h,g,kb)
            return (ha,ga),J
        Fa,_,*_=fock_eval(h,g,B(k))
        rhf,(ha,ga)=local_radii(k,Fa,K.m,rhf_in,.023,(1.03,1.2,1.7,3.),'RHF')
        full=full_fock(ha,ga);x,y=full[:O,:O],full[O:,O:]
        auf=float(np.linalg.eigvalsh((y.m+y.m.T)*.5)[0]-np.linalg.eigvalsh((x.m+x.m.T)*.5)[-1]
                  -np.linalg.norm(x.r,2)-np.linalg.norm(y.r,2)-2*PAD)
        stable=rhf_stability(self,sparse_h(G,ha,ga,False))
        need(min(stable)>.025 and auf>.015,'Ten-electron local collinear RHF Hessian/Aufbau enclosure failed')
        H=sparse_h(G,ha,ga)
        def cc_in(tb):
            D=apply_closed(G,H,tb);return D,D.J('residual')
        res=apply_closed(G,H,B(t)).residual()
        ecc,D=local_radii(t,res,Jc,cc_in,.055,(1.08,1.2,1.45,1.7,3.),'CCSD')
        E=root_box(D.J('eom'),J1,self.rank)
        need(E is not None,'Ten-electron positive simple real singlet Schur disc did not close; no crossing inferred')
        T=B(t,ecc['radius']);E0=apply_closed(G,sparse_h(G,ha,ga,False),T).r0[G.i]
        en,_=nuclear(self.X,self.gauss.Z)
        box=E0+B(E['center'],E['radius'])+B(en,PAD)
        self.W=W;self.mo=(A,Z);self.k=k;self.orb_J=K.m;self.cc_J=Jc;self.pair=(om,l,r,den,sep)
        self.total=float(W.energy+om+en);self.ground=float(W.energy+en)
        need(abs(self.total-box.m)<box.r,'Native numerical total is not interior to its enclosed CCSD+EOM branch')
        return dict(rhf=rhf,ccsd=ecc,aufbau_lower_hartree=auf,real_collinear_RHF_hessian_lower=stable[0],
            imaginary_collinear_RHF_hessian_lower=stable[1],restricted_singlet=E,
            excited_total_hartree_center=float(box.m),excited_total_hartree_radius=float(box.r),
            geometry_domain='single supplied geometry only; binary64 analytic majorants with stated pads, not outward-rounded arithmetic')

    def gradient(self):
        G=self.det;W=self.W;x=self.X;k=self.k
        h,g=self.mo;K=self.orb_J;J=self.cc_J
        om,l,r,den,sep=self.pair
        zt,parts=W.eom_adjoint(l,r,den)
        fexp=lambda T,y,sign:exp_action(T,y,sign,G.degree)
        a=fexp(W.T.T,G.lift(l/den),-1.);b=fexp(W.T,G.lift(r),1.)
        u=fexp(W.T.T,G.lift(zt),-1.);v=fexp(W.T,G.e0,1.)
        P=G.hg;rows=np.repeat(np.arange(G.nd),np.diff(P.ptr));cols=P.cols
        contraction=dual(P,a[rows]*b[cols]-u[rows]*v[cols])
        orbit=orbital_derivatives(h,g,k)
        orbitH=[G.hamiltonian(i.m,j.m) for i,j in orbit]
        K1=np.column_stack([fock(i,j).m.ravel() for i,j in orbit])
        rhs=np.array([contraction@pairfield(i.m,j.m) for i,j in orbit])
        zk=np.linalg.solve(K1.T,rhs)
        rhf_err=[];cc_err=[];adj=[];primal=[];amp=[];orb=[]
        _,dn=nuclear(x,self.gauss.Z)
        L=G.lift(l/den);R=G.lift(r)
        C=orbit_chart(k)[1]
        for d in np.eye(9).reshape((9,3,3)):
            ep=self.gauss.evaluate(x,d)
            v=[B(ep[q][0]) for q in NAMES];v1=[B(ep[q][1]) for q in NAMES]
            U,Ud=differentiate_metric(self.C0,v[0],v1[0],False)
            _,_,hd,gd=mo_direction(v[1]+v[2],v[3],U@C,v1[1]+v1[2],v1[3],Ud@C)
            f=fock(hd,gd).m.ravel()
            Ad=G.hamiltonian(hd.m,gd.m)
            nd=float(np.sum(dn*d))
            adj.append(float(contraction@pairfield(hd.m,gd.m)-zk@f+nd))
            orb.append(float(-zk@f))
            kp=np.linalg.solve(K1,-f)
            rhf_err.append(mx(K1@kp+f))
            for dx,z in zip(kp,orbitH):Ad=Ad+dx*z
            def op(z):return fexp(W.T,Ad@fexp(W.T,z,1.),-1.)
            q=G.drop(op(G.e0));tp=np.linalg.solve(J,-q);cc_err.append(mx(J@tp+q))
            amp.append(float(-zt@q))
            primal.append(float(L@(op(R)+W.dapply(R,tp))+nd))
        A,B0=[np.array(a).reshape(3,3) for a in (adj,primal)]
        T,_=internal_basis(x)
        err=dict(rhf_adjoint=float(mx(K1.T@zk-rhs)),ccsd_adjoint=float(mx(W.vjp(zt)-parts)),
            rhf_forward=float(max(rhf_err)),ccsd_forward=float(max(cc_err)))
        q=float(np.linalg.svd(J,compute_uv=False)[-1])
        residual=float(mx(W.residual));spin=float(mx(G.S2@R));agree=float(mx(A-B0));rigid=float(mx(T.T@A.ravel()))
        d0=W.apply(G.e0).copy();d0[np.r_[G.i,G.sd]]=0.
        powers=[];e=G.e0
        for _ in range(6):
            powers.append(float(mx(e)));e=W.T@e
        need(powers[-1]==0. and q>1.e-3 and residual<3.e-12 and spin<1.e-8 and gap_both(self.pair) and 
             max(err.values())<2.e-9 and agree<3.e-8 and rigid<3.e-8 and mx(K1-K)<1.e-9 and
             max(np.linalg.norm(zk),np.linalg.norm(zt))<1.e3,'Ten-electron coupled analytic nuclear response / rank / rigid gate failed')
        return dict(cartesian_gradient_hartree_per_bohr=A.tolist(),forward_cartesian_gradient_hartree_per_bohr=B0.tolist(),
            exact_total_gradient_includes_nuclear_repulsion=True,included_RHF_response_components=orb,
            included_CCSD_amplitude_response_components=amp,shortest_CCSD_Jacobian_singular_value=q,
            numerical_state_and_adjoint_residuals=err,native_singlet_spin_square_residual=spin,
            native_converged_singlet_SD_residual_hartree=residual,omitted_higher_excitation_residual_hartree=float(mx(d0)),
            actual_excitation_power_maxima=powers,native_signed_gradient_agreement_hartree_per_bohr=agree,
            native_rigid_gradient_max_hartree_per_bohr=rigid,native_root_neighbor_separation_hartree=float(sep),
            native_root_normalized_LdotR=float(abs(den)),numerical_excitation_energy_hartree=float(om),
            numerical_CCSD_total_energy_hartree=self.ground,numerical_excited_total_energy_hartree=self.total,
            shape=dict(all_electrons=10,occupied_orbitals=5,virtual_orbitals=2,Cartesian_AOs=7,
                Ms0_determinants=G.nd,singlet_SD=G.size,independent_RHF_response=10,excitation_degree=G.degree,
                signed_excitation_slots=len(G.row),Hamiltonian_slots=len(G.hg.cols),Cartesian_nuclear=9,rigid=6,internal=3))

def gap_both(P):
    return P[0]>.015 and abs(P[3])>.12 and P[4]>.0005
