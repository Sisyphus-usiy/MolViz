"""Determinant cross-AO overlap and reciprocal same-branch optical gauge."""
import itertools
import numpy as np
from . import eom_six_electron_sp_optical as o
from .eom_six_electron_path_core import expo
from .eom_four_electron_segment import Error

def need(v,s):
    if not v:raise Error('E_NOCONV',s)
def mx(X):return float(np.max(abs(X)))

class SpinSector:
    def __init__(self,G):
        self.n=G.n;self.occ=G.occ
        need(self.n==7 and self.occ==3 and G.nd==1225,'Wrong spin-sector determinant chart')
        I=tuple(itertools.combinations(range(self.n),self.occ))
        a={sum(1<<i for i in s):j for j,s in enumerate(I)}
        lim=(1<<self.n)-1
        self.A=np.array([a[v&lim] for v in G.D]);self.B=np.array([a[v>>self.n] for v in G.D])
        need(len(set(zip(self.A,self.B)))==G.nd,'Determinant alpha/beta occupation layout is incomplete')
        self.I=np.array(I);self.s=len(I)
    def minors(self,M):
        return np.linalg.det(M[self.I[:,None,:,None],self.I[None,:,None,:]])
    def state(self,q):
        Q=np.empty((self.s,self.s));Q[self.A,self.B]=q
        return Q
    @staticmethod
    def cross(a,b,S):
        # Fixed ascending alpha orbitals followed by ascending beta orbitals:
        # the spin-block Slater overlap is the product of the two minors.
        return float(np.sum(a*(S@b@S.T)))

def optical_point(M,P,X,C,section):
    from pyscf import gto
    p=P['cell'];G=M.det;W=M.state(p)
    v=o.optical(M,P,X)
    _,v0,_=o.physical_vectors(G,W,p,M.root)
    a,b,c,d=v0
    states=[expo(W.T,a,1.),expo(W.T.T,b,-1.),expo(W.T,c,1.),expo(W.T.T,d,-1.)]
    S=gto.intor_cross('int1e_ovlp_cart',C,C)
    U=np.array(v['orbital_frame'])
    need(mx(U.T@S@U-np.eye(G.n))<1.e-10,'Independent libcint Cartesian metric rejects transported orbital gauge')
    R=[section.state(t) for t in states]
    # Validate the spin-block codec at actual vectors with independent
    # contracted self overlaps; not an assertion that MO amplitudes compare.
    Q=section.minors(U.T@S@U)
    cross=lambda x,y:section.cross(x,y,Q)
    z=np.array([[cross(R[l],R[r]) for r in (0,2)] for l in (1,3)])
    need(mx(z-np.eye(2))<2.e-9,'Spin-block determinant physical overlaps lose biorthogonality')
    return v,dict(mol=C,U=U,R=R,self_overlap=z)

def scaling(a,b):
    need(np.isfinite(a) and np.isfinite(b) and max(abs(a),abs(b))<16. and a*b>.85**2,
         'Resolved transport requires nonzero same-sign L0R_q/L_qR0 and adequate physical overlap')
    return (1. if a>0. else -1.)*float(np.sqrt(abs(b/a)))

def moments_from_scales(m,a,b):
    c=b/a
    return np.array([m[0]*c,m[1]/c])

def transport(origin,other,section,record):
    from pyscf import gto
    S=gto.intor_cross('int1e_ovlp_cart',origin['mol'],other['mol'])
    B=origin['U'].T@S@other['U']
    A=section.minors(B)
    Bt=section.minors(other['U'].T@S.T@origin['U'])
    s_loss=mx(A.T-Bt)
    need(s_loss<2.e-12 and np.linalg.svd(B,compute_uv=False)[-1]>.98,
        'Whole state AO cross transfer is inconsistent or near singular')
    d=[]
    for u,v in [(0,1),(2,3)]:
        x=section.cross(origin['R'][v],other['R'][u],A)
        y=section.cross(other['R'][v],origin['R'][u],Bt)
        k=scaling(x,y)
        z=[x*k,y/k]
        need(z[0]>.85 and z[1]>.85 and abs(z[0]-z[1])<2.e-13,
             'Reciprocal same-state overlap balance failed')
        d.append(dict(original_left_with_current_right=x,current_left_with_original_right=y,
             reciprocal_right_scale=k,positive_balanced_cross_overlaps=z,
             actual_aligned_AO_cross_metric_min_singular_value=float(np.linalg.svd(B,compute_uv=False)[-1])))
    a,b=[q['reciprocal_right_scale'] for q in d]
    m=np.array(record['moments'])
    u=moments_from_scales(m,a,b)
    # Separate sign/scale for *both* states. L and R scale reciprocally, so
    # the balanced, anchored result is unchanged, as is its dyad.
    fa,fb=-1.741,2.303
    s0,s1=d
    q=scaling(s0['original_left_with_current_right']*fa,s0['current_left_with_original_right']/fa)
    t=scaling(s1['original_left_with_current_right']*fb,s1['current_left_with_original_right']/fb)
    pert=moments_from_scales(moments_from_scales(m,fa,fb),q,t)
    err=mx(pert-u)
    dyad=mx(np.outer(*u)-np.array(record['dyad']))
    need(err<2.e-12 and dyad<2.e-12,'Phase or reciprocal scale does not cancel in optical transport')
    return dict(ground_and_excited=d,aligned_moments=u.tolist(),symmetric_minors_opposite_direction_residual=s_loss,
         reciprocal_negative_scale_test_residual_e_bohr=err,transported_dyad_residual_e2_bohr2=dyad)
