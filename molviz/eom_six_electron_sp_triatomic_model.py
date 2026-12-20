"""All-electron nonlinear 7 Cartesian s/p AO continuation in the true six-electron graph."""
import numpy as np
from . import eom_six_electron_path_core as Q
from .eom_four_electron_segment import Error
from .cartesian_sp_integrals import SPGaussian
from .eom_sparse_sp_triatomic_model import internal_basis
from .eom_six_electron_sp_graph import SixSPGraph
from .eom_sparse_sp_affine import sparse_h,box_ao
from .eom_six_electron_sp_bounds import root_box
from .eom_four_electron_interval import B
from .eom_four_electron_determinants import contract

class SixSP(Q.Model):
    def __init__(self,labels,charge,x,rank):
        import pyscf
        from pyscf import scf,ao2mo
        if pyscf.__version__!='2.15.1':
            raise Error('E_ENGINE_MISSING','Pinned PySCF 2.15.1 Cartesian basis/reference builder required')
        self.labels=labels;self.charge=charge;self.p0=x;self.p1=x;self.delta=np.zeros_like(x);self.root=rank-1
        internal_basis(x)
        self.mol=self.molecule(x);self.n=self.mol.nao_nr()
        if self.n!=7 or self.mol.nelectron!=6 or len(labels)!=3:
            raise Error('E_USAGE','Require genuine nonlinear seven Cartesian s/p orbitals and six all-electron electrons')
        self.gauss=SPGaussian.from_mol(self.mol)
        raw=self.raw(0.,0.)
        S,K,V,G=[q[0] for q in raw]
        a=scf.RHF(self.mol);a.conv_tol=5.e-14;a.conv_tol_grad=1.e-9;a.max_cycle=140;a.diis_space=8
        a.get_ovlp=lambda *a0:S.copy()
        a.get_hcore=lambda *a0:K+V
        a._eri=ao2mo.restore(8,G,self.n)
        a.kernel()
        if not a.converged or a.mo_energy[3]-a.mo_energy[2]<=.015:
            raise Error('E_NOCONV','Native s/p integral restricted reference did not pass initial convergence/Aufbau')
        _,_,i,e=a.stability(internal=True,external=True,return_status=True)
        if not i or not e:
            raise Error('E_NOCONV','Native s/p integral initial RHF is internally or externally unstable')
        self.C0=a.mo_coeff
        self.reference_gap=float(a.mo_energy[3]-a.mo_energy[2])
        self.reference_total=float(a.e_tot)
        self.det=SixSPGraph()
        if (self.det.nd,self.det.size,self.det.degree)!=(1225,90,6):
            raise Error('E_NOCONV','True 1225-determinant 90-singlet-SD six-electron graph did not close')
        self.orb=Q.stability_actions(self.det)
        self.cache={-1.:dict(x=np.zeros(12),t=np.zeros(90))}
        self.last_cell_failure=None
    def fail(self,k,**p):
        self.last_cell_failure=dict(stage=k,**p)
        return None
    def cell(self,a,b):
        self.last_cell_failure=None
        s=.5*(a+b);w=.5*(b-a)
        raw=self.raw(s,w) if s not in self.cache or w>0 else self.cache[s]['raw']
        P=self.point(s,raw)
        V=box_ao(self,raw,w)
        if V is None:return self.fail('orthonormal-moving-ao-metric')
        h,g=V;X,T=P['x'],P['t']
        u=self.derivative(s);xp,tp=u['xp']*w,u['tp']*w
        F=Q.fock_eval(h,g,B(X,0.,xp))
        if F is None:return self.fail('predictor-cayley-metric')
        eta,_=contract(X,F[0],P['J'],F[1])
        q=None
        for factor in (1.03,1.2,1.7,3.):
            rx=max(factor*eta,2.e-9)
            if rx>.023:return self.fail('rhf-radius-ceiling',eta=eta,q=q,radius=rx)
            C=Q.fock_eval(h,g,B(X,rx,xp))
            if C is None:return self.fail('rhf-cayley-with-radius',eta=eta,q=q,radius=rx)
            _,R,u,z,_=C
            _,q=contract(X,F[0],P['J'],R)
            if q<.85 and eta+q*rx<rx:break
        else:return self.fail('rhf-fixed-point-contraction',eta=eta,q=q,radius=rx)
        G=self.det;H0=sparse_h(G,u,z,False)
        lower=Q.rhf_stability(self,H0)
        aufbau=float(Q.min_aufbau(u,z))
        if min(lower)<=.025 or aufbau<=.015:return self.fail('rhf-stability-or-aufbau',lower=lower,aufbau=aufbau)
        H=sparse_h(G,u,z)
        L=Q.Enclosure(G,H,B(T,0.,tp)).residual()
        et,_=contract(T,L,P['Jc'],P['Jc']);qt=None
        for factor in (1.08,1.2,1.45,1.7,3.):
            rt=max(et*factor,2.e-9)
            if rt>.055:return self.fail('cc-radius-ceiling',eta=et,q=qt,radius=rt)
            V=Q.Enclosure(G,H,B(T,rt,tp))
            _,qt=contract(T,L,P['Jc'],V.J('residual'))
            if qt<.85 and et+qt*rt<rt:break
        else:return self.fail('cc-fixed-point-contraction',eta=et,q=qt,radius=rt)
        Ee=root_box(V.J('eom'),P['J1'],self.root)
        if Ee is None:return self.fail('nonnormal-root-schur',cc_radius=rt,central_gap=P['eigen'][2])
        return dict(t0=a,t1=b,x_radius=rx,t_radius=rt,hf_q=q,hf_eta=eta,cc_q=qt,cc_eta=et,
                    cell=P,x_pred=xp,t_pred=tp,real_collinear_orbital_hessian_min_lower=lower[0],
                    imag_collinear_orbital_hessian_min_lower=lower[1],aufbau_gap_lower_hartree=aufbau,**Ee)
