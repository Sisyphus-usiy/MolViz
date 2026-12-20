"""Fixed-point chart Hessian construction and off-critical rigid covariance."""
import math
import numpy as np
from .eom_four_electron_segment import Error

# NIST isotopic neutral atomic masses (explicit vibration-model convention).
MASS={('H',1):1.00782503223,('H',2):2.01410177812,('He',3):3.0160293201,('He',4):4.00260325413,
      ('Li',6):6.0151228874,('Li',7):7.0160034366,('Be',9):9.012183065}
C_CM=29979245800.
E_J=4.3597447222060e-18
U_KG=1.66053906892e-27
BOHR_M=5.29177210544e-11
CM=math.sqrt(E_J/(U_KG*BOHR_M**2))/(2.*math.pi*C_CM)
H=.0015
SAMPLES=(.25,.5,1.)
NST=127
INITIAL_SUBINTERVALS=8
MIN_EMPIRICAL=5.e-7
HIGH_EMPIRICAL=2.e-4
RANK_MARGIN=1.e-10

def mx(x):return float(np.max(abs(x)))
def norm2(x):return float(np.linalg.norm(x,2))
def check(x,s,code='E_COMPUTE'):
    if not x:raise Error(code,s)
def mass_sets(a,labels):
    check(type(a) in (list,tuple) and 1<=len(a)<=3,'Explicitly select one to three ordered mass-number triples','E_USAGE')
    v=[]
    for b in a:
        check(type(b) in (list,tuple) and len(b)==3 and all(type(i) is int and (s,i) in MASS for s,i in zip(labels,b)),
              'Unsupported or missing ordered NIST isotope mass numbers for this exact geometry','E_USAGE')
        z=list(b);check(z not in v,'Repeated mass-number triple','E_USAGE');v.append(z)
    return v

def rigid_generators(x,g):
    Z=x-x.mean(axis=0)
    r=[np.cross(a,Z).ravel() for a in np.eye(3)]
    T=np.column_stack((np.tile(np.eye(3),(3,1)),np.stack(r,axis=1)))
    G=np.column_stack((np.zeros((9,3)),np.stack([np.cross(a,g).ravel() for a in np.eye(3)],axis=1)))
    return T,G

def cartesian(U,R,X,G,H0):
    T,Q=rigid_generators(X,G)
    A=np.linalg.lstsq(T,R,rcond=None)[0]
    K=Q@A
    chk=mx(T@A-R)
    Z=R.T@K
    err=mx(Z-Z.T)
    # Energy invariance gives H times rotation generator = generator
    # applied to g. This is NOT zero off stationarity.
    F=U@H0@U.T+K@R.T+R@K.T-R@((Z+Z.T)*.5)@R.T
    H=(F+F.T)*.5
    res=mx(H@T-Q)
    check(chk<1.e-10 and err<3.e-8 and res<3.e-8,'Off-critical Cartesian covariance completion unresolved','E_NOCONV')
    return H,dict(rigid_basis_reconstruction_max=chk,rigid_rhs_max=mx(Q),rigid_symmetry_defect_max=err,
        cartesian_hessian_times_rigid_generator_error=res)

def formulation(X,G,U,R,arms):
    ds=[]
    for l,h in enumerate(SAMPLES):
        M=np.column_stack([U.T@(np.array(arms[2*i]['samples'][l]['gradient']['cartesian_gradient_hartree_per_bohr']).ravel()
            -np.array(arms[2*i+1]['samples'][l]['gradient']['cartesian_gradient_hartree_per_bohr']).ravel())/(2.*h*H) for i in range(3)])
        ds.append(M)
    fine,mid,big=ds
    A=(4.*mid-big)/3.;B=(4.*fine-mid)/3.
    K=(B+B.T)*.5
    S=(B-B.T)*.5
    # Finite signed step movement verifies scaling, not a uniform analytic
    # fifth derivative. Compare adjacent 4th-order stencils and *retain*
    # antisymmetry and independent forward-vs-adjoint discrepancy.
    rich=norm2(B-A);skew=norm2(S)
    er=max(v['gradient']['forward_agreement_hartree_per_bohr'] for p in arms for v in p['samples'])
    div_err=4.*math.sqrt(27.)*er/(H*min(SAMPLES))
    empirical=max(MIN_EMPIRICAL,4.*rich,2.*skew,div_err)
    F,rig=cartesian(U,R,X,G,K)
    check(empirical<=HIGH_EMPIRICAL,'Signed curvature stencils do not meet the predeclared numerical sensitivity cap','E_NOCONV')
    return K,F,dict(central_restricted_matrices=[i.tolist() for i in ds],
       coarse_richardson=A.tolist(),raw_fine_richardson=B.tolist(),coarse_fine_richardson_norm2=rich,
       raw_fine_antisymmetric_norm2=skew,max_forward_adjoint_component_error=er,numerical_forward_amplification=div_err,
       empirical_cartesian_3D_matrix_sensitivity_hartree_per_bohr2=empirical,**rig)

def modes(H,X,U,labels,sets,energy_error):
    T,_=rigid_generators(X,np.zeros_like(X));ret=[]
    for s in sets:
        m=[MASS[k] for k in zip(labels,s)]
        v=np.sqrt(np.repeat(m,3))
        Q,z,_=np.linalg.svd(v[:,None]*T,full_matrices=True)
        check(z[-1]>RANK_MARGIN*z[0],'Mass-weighted rotational/translation separation unresolved','E_NOCONV')
        W=Q[:,6:];L=W/v[:,None]
        A=L.T@H@L
        A=(A+A.T)*.5
        vals=np.linalg.eigvalsh(A)
        eta=energy_error*norm2(U.T@L)**2+1.e-9
        check(mx(W.T@(v[:,None]*T))<1.e-10 and mx(W.T@W-np.eye(3))<1.e-10,
              'Mass-weighted internal frame does not separate all six rigid modes','E_NOCONV')
        check(float(min(vals))>eta,
              'No real harmonic estimate: positive projected curvature not separated from numerical sensitivity','E_NOCONV')
        ret.append(dict(isotope_mass_numbers=s,neutral_atom_mass_u=m,mass_weighted_orthonormal_internal_frame=W.tolist(),
           unweighted_cartesian_directions_per_sqrt_u=L.tolist(),projected_hessian_hartree_per_u_bohr2=A.tolist(),
           eigenvalues_hartree_per_u_bohr2=vals.tolist(),empirical_mass_weighted_spectral_sensitivity=eta,
           signed_eigenvalue_sensitivity_intervals=[[float(x-eta),float(x+eta)] for x in vals],
           modeled_harmonic_wavenumber_cm_minus1=(CM*np.sqrt(vals)).tolist(),
           wavenumber_empirical_sensitivity_band_cm_minus1=[[CM*math.sqrt(x-eta),CM*math.sqrt(x+eta)] for x in vals]))
    return ret
