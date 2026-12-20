"""Optional harmonic frequencies/ZPE for a qualified RHF/TDA endpoint only.

Use the two positive internal curvature matrices, their checked geometry and
nonstationary rigid Ward identity, with one explicitly defined mass model.
No electronic jobs, IR intensities, ground-state corrections or thermodynamics.
"""
from . import tdopt_curvature as C
import math

OPTION='tdopt_harmonic_modes'
FIELD='tdopt_endpoint_harmonic'
CHECK='tdopt_endpoint_harmonic_verified'
SCHEMA='molviz.tdopt-endpoint-harmonic/1'
MIN_FREQUENCY=100.
MAX_FREQ_DIFFERENCE=.1
MASS_MODEL='conventional-average-neutral-atomic-mass'

def requested(options,engine,kind,method):
    v=options.get(OPTION,False)
    C.need(type(v) is bool, OPTION+' requires a JSON boolean')
    if v:
        C.need(C.requested(options,engine,kind,method),OPTION+' requires explicit positive-curvature vertical-emission qualification')
    return v

def _ward_matrix(K,B,R,O):
    """Complete the unweighted Hessian by H T=0 and H(Ωx)=Ωg."""
    import numpy as np
    U,s,Vh=np.linalg.svd(R,full_matrices=False)
    rank=int(np.count_nonzero(s>1e-4*s[0]))
    C.need(rank in (2,3),'invalid rotation subspace for harmonic projection')
    Q=U[:,:rank]
    W=O@(Vh[:rank].T/s[:rank])
    C.need(C.mx(Q.T@W-W.T@Q)<=2e-6,'rotational Ward block not symmetric')
    cross=B@(B.T@W)@Q.T
    H=B@K@B.T+cross+cross.T+Q@((Q.T@W+W.T@Q)/2)@Q.T
    C.need(C.mx(H-H.T)<=2e-10 and C.mx(H@R-O)<=2e-6,'harmonic Ward completion failed')
    return (H+H.T)/2

def _projection(x,m,B,T,R,rigid):
    """Orthonormal vibrational complement in mass-weighted Cartesian space."""
    import numpy as np
    n=len(m)
    scale=np.repeat(np.sqrt(m),3)
    cm=(m[:,None]*x).sum(axis=0)/sum(m)
    # Center at the center of mass; weighting leaves both the translation
    # and rotational spaces represented, not an unweighted eigenvalue shortcut.
    Rm=np.column_stack([np.cross(a,x-cm).ravel() for a in np.eye(3)])
    rot=scale[:,None]*Rm
    tran=scale[:,None]*T
    nr=float(np.linalg.norm(rot))
    C.need(nr>0,'collapsed mass-weighted rotations')
    u,s,_=np.linalg.svd(np.column_stack((tran/np.linalg.norm(tran),rot/nr)),full_matrices=True)
    C.need(int((s>1e-8*s[0]).sum())==rigid,'mass-weighted and electronic rigid ranks differ')
    W=u[:,rigid:]
    C.need(W.shape==(3*n,B.shape[1]) and C.mx(W.T@W-np.eye(W.shape[1]))<=1e-10
           and C.mx(W.T@tran)<=1e-9 and C.mx(W.T@rot)<=1e-9,
           'mass-weighted vibrational projector failed rigid-mode checks')
    return W,scale,tran,rot

def _spectrum(native,scalar,Cm):
    import numpy as np
    a,z=np.linalg.eigh(native)
    b=np.linalg.eigvalsh(scalar)
    cutoff=(MIN_FREQUENCY/Cm)**2
    C.need(a[0]>cutoff and b[0]>cutoff,
           'numerically soft excited endpoint: both harmonic routes must exceed %.1f cm^-1'%MIN_FREQUENCY)
    f=Cm*np.sqrt(a);ind=Cm*np.sqrt(b)
    delta=C.mx(f-ind)
    C.need(delta<=MAX_FREQ_DIFFERENCE,'independent scalar and native harmonic frequencies disagree')
    return a,z,f,ind,delta

def _data(e,end,state,basis,cart,nao,nocc):
    import numpy as np
    from .vib_kernel import _MASS, CM, H as PLANCK, C as LIGHT, EH
    C.verify(e,end,state,basis,cart,nao,nocc)
    tags=[a[0] for a in end['xyz']]
    m=np.array([_MASS[s] for s in tags],dtype=float)
    x=C.arr(e['geometry_bohr'],(len(m),3))
    B,T,R,rank=C.frame(x,e['internal_basis'])
    d=B.shape[1]
    g=C.arr(e['center_native']['gradient'],x.shape)
    O=np.column_stack([np.cross(a,g).ravel() for a in np.eye(3)])
    V,scale,tran,rot=_projection(x,m,B,T,R,rank)
    matrices=[]
    for name in ('native','scalar'):
        k=C.arr(e['verification'][name+'_projected_hessian'],(d,d))
        Hess=_ward_matrix(k,B,R,O)
        C.need(C.mx(Hess@T)<=2e-7,'harmonic reconstructed Hessian violates translation Ward identity')
        weighted=Hess/(scale[:,None]*scale[None,:])
        L=V.T@weighted@V
        C.need(C.mx(L-L.T)<=1e-10,'mass-weighted harmonic matrix asymmetric')
        matrices.append((L+L.T)/2)
    a,z,f,ind,delta=_spectrum(matrices[0],matrices[1],CM)
    modes=V@z
    # Choose one signs convention for human readout; verify through invariant
    # subspace equations so degenerate coordinate gauges are not prescribed.
    i=np.argmax(abs(modes),axis=0)
    modes *= np.sign(modes[i,np.arange(d)])[None,:]
    cartm=modes/scale[:,None]
    meta=dict(schema=SCHEMA, mass_model=MASS_MODEL, source_curvature_sha256=C.signature(e),
              geometry_sha256=C.signature(end['xyz']), root=state, n_modes=d, rigid_rank=rank,
              atom_symbols=tags,masses_amu=m.tolist(),frequency_units='cm^-1',displacement_units='amu^-1/2',
              harmonic_estimate_only=True,no_0_0_or_line_shape=True,temperature_dependent_thermochemistry=False)
    summary=dict(frequencies_cm1=f.tolist(),independent_scalar_frequencies_cm1=ind.tolist(),
                 cross_check_max_frequency_error_cm1=delta,
                 excited_state_harmonic_zpe_hartree=.5*(PLANCK*LIGHT*100/EH)*float(f.sum()))
    proof=dict(cart_displacement_columns=cartm.tolist())
    return meta,summary,proof,(a,matrices[0],V,scale,tran,rot)

def compute(e,end,state,basis,cart,nao,nocc):
    meta,s,proof,_=_data(e,end,state,basis,cart,nao,nocc)
    return dict(meta,**s,**proof)

def verify(receipt,e,end,state,basis,cart,nao,nocc):
    import numpy as np
    meta,expected,_,(a,L,V,scale,T,R)=_data(e,end,state,basis,cart,nao,nocc)
    C.required_keys(receipt,(*meta,*expected,'cart_displacement_columns'))
    C.need(C.signature({k:receipt[k] for k in meta})==C.signature(meta),
           'excited-state harmonic result does not match endpoint, masses, model or scope')
    for k,v in expected.items():
        val=receipt[k]
        if isinstance(v,list):
            C.need(C.near(C.arr(val,(len(a),)),np.asarray(v),1e-7),'altered excited harmonic frequencies')
        else:
            C.need(C.finite(val) and abs(val-v)<=1e-8,'altered excited harmonic summary')
    Y=C.arr(receipt['cart_displacement_columns'],(len(scale),len(a)))*scale[:,None]
    Q=V.T@Y
    C.need(C.mx(Y.T@Y-np.eye(len(a)))<=1e-8 and C.mx(T.T@Y)<=1e-8 and C.mx(R.T@Y)<=1e-8
           and C.mx(Y-V@Q)<=1e-8 and C.mx(L@Q-Q*a[None,:])<=1e-9,
           'mode eigenvector, normalization, or rigid subspace does not reproduce')
    return receipt
