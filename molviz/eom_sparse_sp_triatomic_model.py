"""Stationary sparse four-electron p-bearing nonlinear three-center extension."""
import numpy as np
from .eom_sparse_sp_diatomic_model import Model,endpoint
from .eom_sparse_sp_affine import stability_actions
from .eom_four_electron_segment import Error
from .eom_four_electron_adjoint import nuclear
from .sparse_four_electron_cc import FourElectronGraph
from .cartesian_sp_integrals import SPGaussian

def internal_basis(x):
    x=np.asarray(x)
    if x.shape!=(3,3):raise Error('E_USAGE','Exactly three labeled nonlinear nuclei required')
    if min(np.linalg.norm(x[i]-x[j]) for i in range(3) for j in range(i))<=.80:
        raise Error('E_USAGE','Nuclei too close for separate nonlinear chart')
    c=x-x.mean(axis=0)
    R=np.column_stack((np.tile(np.eye(3),(3,1)),np.stack([np.cross(a,c).ravel() for a in np.eye(3)],axis=1)))
    U,s,_=np.linalg.svd(R,full_matrices=True)
    if s[-1]<=.06*s[0]:raise Error('E_USAGE','Genuinely nonlinear three-center six-rigid/three-internal frame required')
    return U[:,:6],U[:,6:]

class Nonlinear(Model):
    """Extends only nuclear geometry, orbital dimension, and direct adjoint contractions."""
    def __init__(self,labels,charge,x0,x1,root):
        import pyscf
        from pyscf import scf,ao2mo
        if pyscf.__version__!='2.15.1':raise Error('E_ENGINE_MISSING','Pinned PySCF 2.15.1 reference/basis parser required')
        self.labels=labels;self.charge=charge;self.p0=x0;self.p1=x1;self.delta=x1-x0;self.root=root-1
        mid=.5*(x0+x1)
        internal_basis(mid)
        self.mol=self.molecule(mid)
        self.n=self.mol.nao_nr()
        if self.n!=7 or self.mol.nelectron!=4:
            raise Error('E_USAGE','Separate nonlinear p chart requires seven real Cartesian s/p AOs and four electrons')
        self.gauss=SPGaussian.from_mol(self.mol)
        self.det=FourElectronGraph(self.n)
        self.orb=stability_actions(self.det)
        self.cache={-1.e300:dict(x=np.zeros(2*(self.n-2)),t=np.zeros(self.det.size))}
        raw=self.raw(.5,0.)
        S,K,V,G=[a[0] for a in raw]
        f=scf.RHF(self.mol);f.conv_tol=2.e-13;f.conv_tol_grad=1.e-9;f.max_cycle=140;f.diis_space=6
        f.get_ovlp=lambda *args:S.copy()
        f.get_hcore=lambda *args:K+V
        f._eri=ao2mo.restore(8,G,self.n)
        f.kernel()
        if not f.converged or f.mo_energy[2]-f.mo_energy[1]<=.015:
            raise Error('E_NOCONV','Native nonlinear s/p point RHF failed stability admission or Aufbau-gap guard')
        _,_,i,e=f.stability(internal=True,external=True,return_status=True)
        if not i or not e:raise Error('E_NOCONV','Actual nonlinear p RHF fails stock internal/external stability on native integrals')
        self.C0=f.mo_coeff;self.graph_center=f.mo_energy
    def gradient(self,s):
        from .eom_four_electron_interval import fock
        P=self.point(s);D=self.derivative(s)
        W=self.state(P);_,om,l,r,den,_=W.pair(self.root)
        X=self.p0+s*self.delta
        rigid,U=internal_basis(X)
        _,V=nuclear(X,self.gauss.Z)
        A=V.copy()
        for k,x in enumerate(np.eye(9).reshape((9,3,3))):
            _,_,u,g=self.direct(s,P['x'],d=x)
            H=self.det.hamiltonian(u.m,g.m)
            A.flat[k]+=W.fixed_orbital_derivative(H,l,r,den,D['z_t'])-D['z_k']@fock(u,g).m.ravel()
        err=float(np.max(abs(rigid.T@A.ravel())))
        translation=float(np.max(abs(A.sum(axis=0))))
        torque=float(np.max(abs(np.cross(X-X.mean(axis=0),A).sum(axis=0))))
        if max(err,translation,torque)>2.e-8:
            raise Error('E_NOCONV','Unprojected nonlinear p gradient refuses a broken rigid-mode identity')
        dot=float(np.sum(A*self.delta))
        if abs(dot-D['excited_total_derivative_hartree'])>2.e-8:
            raise Error('E_NOCONV','Full nonlinear Cartesian gradient and exact signed directional contraction disagree')
        return dict(**{k:v for k,v in D.items() if k not in ('z_t','z_k','xp','tp')},
              full_unprojected_gradient_hartree_per_bohr=A.tolist(),
              unprojected_six_rigid_null_residual_hartree_per_bohr=err,
              unprojected_translational_residual_hartree_per_bohr=translation,unprojected_torque_residual_hartree=torque,
              geometry_bohr=X.tolist(),cartesian_dimension=9,rigid_dimension=6,internal_dimension=3,
              internal_projected_gradient_norm=float(np.linalg.norm(U.T@A.ravel())),analytic_adjoint_system_dims=[10,65])
