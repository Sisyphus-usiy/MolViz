"""Resolved isotope splitting in the fixed 2D anharmonic E plane."""
from functools import lru_cache
from pathlib import Path
import json,math
import numpy as np
from . import fci_singlet_triatomic as tri
from . import fci_singlet_harmonic_00 as ho
from . import fci_singlet_vertical_emission as ve
from . import fci_singlet_anharmonic_e as iso
from . import fci_singlet_plane as core

SCHEMA='molviz.fci-singlet-mixed-isotope-e/1'
Error=tri.Error
bad=tri.bad
stop=tri.stop
B=np.array([[[1.,0.],[0.,-1.]],[[0.,1.],[1.,0.]]])

def parse(t):
    if type(t) is not dict or set(t)!={'schema','optimizer_task','isotope_mass_numbers'} or t['schema']!=SCHEMA:
        bad('Expected mixed-isotope E-plane schema, original angle-free optimizer task and three isotope mass numbers')
    o=t['optimizer_task'];i=t['isotope_mass_numbers']
    if type(o) is not dict or o.get('schema')!=tri.SCHEMA:
        bad('Expected original excited angle-free optimizer inputs, not a receipt or constrained geometry')
    if o.get('symbols')!=['H','H','H']:
        bad('This qualified isotope extension is for the three-proton electronic H3+ model only')
    if type(o.get('singlet_ordinal')) is not int or o['singlet_ordinal']!=6:
        bad('The supported electronic branch is the highest singlet of the two-electron H3+ model')
    if type(i) is not list or len(i)!=3 or any(type(v) is not int or v not in (1,2) for v in i):
        bad('Supply one explicit protium or deuterium bare nuclear mass number for each atom')
    if len(set(i))==1:bad('Uniform isotopes keep the E pair degenerate; use the released uniform-isotope fci-singlet-anharmonic-e workflow')
    return o,i,np.array([ho.MASS_U['H',v] for v in i])/ho.ME_U

def mass_metric(R,U,m):
    center=(m@R)/m.sum()
    r=R-center
    V=U.reshape(2,9).T
    T=np.column_stack([np.broadcast_to(k,r.shape).ravel() for k in np.eye(3)]+[np.cross(k,r).ravel() for k in np.eye(3)])
    W=np.repeat(np.sqrt(m),3)[:,None]
    Q,s,_=np.linalg.svd(T*W,full_matrices=False)
    if len(s)!=6 or s[-1]/s[0]<1.e-8:stop('Rigid translation and rotation tangent spaces are not of full rank')
    K=V*W
    P=K-Q@(Q.T@K)
    G=P.T@P
    # Closed-form planar independent construction: after exact translation
    # elimination the metric is scalar; only the reference normal rotation
    # can couple to these two planar deformations.
    I=m@np.sum(r*r,axis=1);side=np.linalg.norm(R)
    N=np.array([-2*m@(r[:,0]*r[:,1]),m@(r[:,0]*r[:,0]-r[:,1]*r[:,1])])/side
    independent=np.eye(2)*(I/side**2)-np.outer(N,N)/I
    err=float(np.max(abs(G-independent)))
    coupling=float(np.linalg.norm(Q.T@P,np.inf))
    vals=np.linalg.eigvalsh(G)
    if vals[0]<=0 or vals[-1]/vals[0]>3. or err>2.e-9 or coupling>2.e-9:
        stop('Mass metric failed planar inertia formula, positive definiteness, or rigid tangent orthogonality')
    return G,dict(coordinate_mass_tensor_in_electron_masses=G.tolist(),coordinate_inverse_mass_tensor_per_electron_mass=np.linalg.inv(G).tolist(),
        principal_coordinate_masses_electron_masses=vals.tolist(),
        pure_translation_eliminated_scalar_mass_electron_masses=float(I/side**2),
        reference_normal_rotation_rank_one_correction_electron_masses=(np.outer(N,N)/I).tolist(),
        inertia_formula_max_abs_error_electron_masses=err,
        rigid_tangent_coupling_residual=coupling,rigid_tangent_count=6)

def lab_embedding(X,seed):
    # Equivariant proper orthogonal fit of all labelled nuclei, unlike a
    # first-bond orientation of a distorted seed. Rigid projection for the
    # kinetic model remains in the canonical body frame at its fixed reference.
    q=np.asarray(seed,dtype=float)
    q=q-q.mean(axis=0)
    a,z,bt=np.linalg.svd(X.T@q)
    sig=np.linalg.det(a@bt)
    F=a@np.diag([1.,1.,sig])@bt
    if z[1]<1.e-6 or np.linalg.det(F)<1-1.e-10 or np.linalg.norm(F.T@F-np.eye(3),np.inf)>1.e-10:
        stop('All-atom laboratory orientation could not be fixed with a proper rigid fit')
    return F

def reflection(R,i):
    minority=next(k for k,x in enumerate(i) if i.count(x)==1)
    v=R[minority,:2]/np.linalg.norm(R[minority,:2])
    O=2*np.outer(v,v)-np.eye(2)
    Q=np.array([[.5*np.trace(a@O@b@O) for b in B] for a in B])
    X=np.eye(3);X[:2,:2]=O
    return minority,O,Q,X

class Surface:
    def __init__(self):
        from scipy.linalg import eigh
        self.eng=core.Surface([1,1,1]);self.diag=eigh
    def eigen(self,A,B):
        if np.linalg.eigvalsh(B)[0]<1.e-8:stop('AO product metric is too ill-conditioned')
        return self.diag(A,B,check_finite=True)

@lru_cache(maxsize=12)
def fields(side,R,NR,NT):
    from scipy.special import roots_legendre
    X,U=iso.shape(side)
    S=Surface()
    e0=iso.electronic(S,X)[0]
    u,w=roots_legendre(NR);rad=.5*R*(u+1)
    theta=np.arange(NT)*2*math.pi/NT
    points=np.stack([rad[:,None]*np.cos(theta)[None,:],rad[:,None]*np.sin(theta)[None,:]],axis=2).reshape(-1,2)
    xyz=X[None,:,:]+np.einsum('pk,kij->pij',points,U)
    raw=[iso.electronic(S,r) for r in xyz]
    pot=np.array([q[0]-e0 for q in raw]);mu=np.array([q[1] for q in raw])
    gap=min(q[2] for q in raw)
    weights=np.repeat(.5*R*w*rad*2*math.pi/NT,NT)
    return rad,theta,points,xyz,pot,mu,gap,weights

@lru_cache(maxsize=10)
def basis(R,M,N,NR,NT):
    from scipy.special import jn_zeros,jv,jvp,roots_legendre
    t,w=roots_legendre(NR);r=(t+1)*R*.5
    th=np.arange(NT)*2*math.pi/NT
    weight=np.sqrt(np.repeat(r*w*R*math.pi/NT,NT))[:,None]
    x=np.cos(th)[None,:,None];y=np.sin(th)[None,:,None]
    vals=[];dx=[];dy=[];diagonal=[]
    for n in range(M+1):
        a=jn_zeros(n,N); ar=r[:,None]*a[None,:]/R
        norm=math.sqrt(2)/(R*abs(jv(n+1,a)))
        f=jv(n,ar)*norm
        d=jvp(n,ar)*norm*a/R
        funcs=[(np.ones(NT)/math.sqrt(2*math.pi),np.zeros(NT))] if n==0 else [
            (np.cos(n*th)/math.sqrt(math.pi),-n*np.sin(n*th)/math.sqrt(math.pi)),
            (np.sin(n*th)/math.sqrt(math.pi),n*np.cos(n*th)/math.sqrt(math.pi))]
        for b,bd in funcs:
            val=f[:,None,:]*b[None,:,None]
            dr=d[:,None,:]*b[None,:,None]
            dt=(f/r[:,None])[:,None,:]*bd[None,:,None]
            vals.append(val.reshape(-1,N));dx.append((x*dr-y*dt).reshape(-1,N));dy.append((y*dr+x*dt).reshape(-1,N))
            diagonal.extend((a/R)**2)
    v=weight*np.column_stack(vals);x=weight*np.column_stack(dx);y=weight*np.column_stack(dy)
    overlap=np.max(abs(v.T@v-np.eye(len(diagonal))))
    T0=x.T@x;T1=y.T@y;C=x.T@y
    mismatch=np.linalg.norm(T0+T1-np.diag(diagonal),np.inf)/max(diagonal)
    if overlap>2.e-8 or mismatch>2.e-8:stop('Independent circular-Laplacian/gradient normalization failed')
    return v,T0,T1,C+C.T,float(overlap),float(mismatch)

def quantum(side,R,mesh,m,G,frame,reflectors=None):
    from scipy.linalg import eigh
    M,N,NR,NT=mesh
    _,theta,p,xyz,pot,mu0,gap,_=fields(side,R,NR,NT)
    W,T0,T1,TC,err,et=basis(R,M,N,NR,NT)
    A=np.linalg.inv(G)
    H=.5*(A[0,0]*T0+A[1,1]*T1+A[0,1]*TC)+(W.T*pot)@W
    e,c=eigh((H+H.T)/2,subset_by_index=[0,5])
    psi=W@c
    # Each sample is translated to the same nuclear COM in the defined body
    # frame. The cation dipole translation correction uses +1 total charge.
    mu_shift=-np.einsum('i,pij->pj',m,xyz)/m.sum()
    mu=mu0+mu_shift
    left=psi[:,0]*mu.T;lab=frame.T@(left@psi[:,1:3])
    raw=frame.T@((psi[:,0]*mu0.T)@psi[:,1:3])
    origin=frame.T@((psi[:,0]*mu_shift.T)@psi[:,1:3])
    if np.max(abs(lab-raw-origin))>5.e-12:stop('Cation dipole origin correction failed its linear cross-check')
    lines=[]
    if reflectors is not None:
        _,_,Q,O=reflectors
        if np.linalg.norm(Q.T@G@Q-G,np.inf)>2.e-8:stop('Expected residual isotope-reflection symmetry is absent')
        q=np.column_stack([np.cos(theta),np.sin(theta)])@Q.T
        j=np.rint((np.arctan2(q[:,1],q[:,0])%(2*math.pi))*NT/(2*math.pi)).astype(int)%NT
        if len(set(j))!=NT or np.max(abs(q-np.column_stack([np.cos(theta[j]),np.sin(theta[j])])))>1.e-12:
            stop('The quadrature does not preserve the isotope reflection')
        Z=psi.reshape(NR,NT,6)
        phase=np.sum(Z*Z[:,j,:],axis=(0,1))
        off=psi[:,:3].T@Z[:,j,:3].reshape(-1,3)
        if abs(phase[0]-1)>2.e-8 or not phase[1]*phase[2]<-.9999999 or np.linalg.norm(off-np.diag(phase[:3]),ord=np.inf)>2.e-8:
            stop('The lowest nuclear transitions are not an even ground state and two well-resolved opposite isotope parities')
        Qlab=frame.T@O@frame
    else:
        phase=None
    outer=np.linalg.norm(p,axis=1)>=.85*R
    bnd=np.sum(psi[outer,:3]**2,axis=0)
    for j in (1,2):
        x=lab[:,j-1];y=raw[:,j-1];z=origin[:,j-1]
        delta=e[j]-e[0]
        line=dict(upper_vibrational_state_index_zero_based=j,energy_hartree=float(delta),wavenumber_cm_inverse=float(delta*ho.EH_CM),
          oscillator_strength=float(2*delta*(x@x)/3),dipole_strength_e2_bohr2=float(x@x),
          transition_dipole_dyad_e2_bohr2=np.outer(x,x).tolist(),
          unshifted_geometric_origin_comparator_strength_e2_bohr2=float(y@y),
          nuclear_COM_translation_correction_moment_norm_e_bohr=float(np.linalg.norm(z)))
        if phase is not None:
            parity=1 if phase[j]>0 else -1
            res=float(np.linalg.norm(Qlab@x-parity*x))
            if res>2.e-8:stop('Vibrational transition dipole violates isotope-reflection polarization')
            line.update(isotope_reflection_parity=parity,reflection_expectation=float(phase[j]),reflection_polarization_residual_e_bohr=res)
        lines.append(line)
    return {'radius_bohr':R,'angular_order_radial_count_radial_quadrature_angular_quadrature':list(mesh),
      'basis_metric_error_max':err,'discrete_circular_laplacian_relative_check':et,
      'state_energies_above_electronic_minimum_hartree':e.tolist(),'two_lowest_transitions':lines,
      'ground_and_two_excited_probabilities_in_outer_15pct_radius':bnd.tolist(),
      'quadrature_minimum_electronic_gap_hartree':gap,'splitting_hartree':float(e[2]-e[1]),
      'pair_dipole_dyad_e2_bohr2':(lab@lab.T).tolist(),
      'first_pair_separation_from_other_nuclear_levels_hartree':float(min(e[1]-e[0],e[3]-e[2]))}

def compare(a,b):
    l=a['two_lowest_transitions'];r=b['two_lowest_transitions']
    if [p['isotope_reflection_parity'] for p in l]!=[p['isotope_reflection_parity'] for p in r]:
        stop('Ordering of opposite isotope parities is not stable over radius/basis refinement')
    return dict(transition_energy_hartree=max(abs(p['energy_hartree']-q['energy_hartree']) for p,q in zip(l,r)),
      line_dyad_operator_norm_e2_bohr2=max(float(np.linalg.norm(np.array(p['transition_dipole_dyad_e2_bohr2'])-q['transition_dipole_dyad_e2_bohr2'],ord=2)) for p,q in zip(l,r)),
      splitting_hartree=abs(a['splitting_hartree']-b['splitting_hartree']),
      ground_energy_hartree=abs(a['state_energies_above_electronic_minimum_hartree'][0]-b['state_energies_above_electronic_minimum_hartree'][0]))

def run(task):
    if isinstance(task,(str,Path)):
        try:
            p=Path(task)
            if p.stat().st_size>131072:bad('Input too large')
            task=json.loads(p.read_text(encoding='utf-8'))
        except (OSError,UnicodeError,ValueError,RecursionError) as e:bad('Cannot read input: '+str(e))
    try:hash=ve.sha(task)
    except (ValueError,TypeError,RecursionError) as e:bad('Invalid finite JSON task: '+str(e))
    original,ids,m=parse(task)
    opt=tri.Optimize(original)
    geo=opt.search()
    # Electronic minimization is isotope-independent. Discard the uniform
    # vibrational outputs used internally by the inherited minimum check.
    X,E,vib,side=iso.minimum(opt,geo,float(m.mean()*ho.ME_U))
    guard=iso.continuous_certificate('H',side)
    G,metric=mass_metric(X,E,m)
    ref=reflection(X,ids)
    frame=lab_embedding(X,original["coordinates_bohr"])
    D=[quantum(side,R,iso.MESH_B,m,G,frame,ref) for R in iso.RADII]
    low=quantum(side,iso.RADII[-1],iso.MESH_A,m,G,frame,ref)
    result=D[-1];merr=compare(result,low);berr=compare(result,D[-2])
    for n,v in (('basis',merr),('disk radius',berr)):
        if max(v['transition_energy_hartree'],v['ground_energy_hartree'])>1.2e-5 or v['line_dyad_operator_norm_e2_bohr2']>.023:
            stop('Mixed-isotope lines cannot be resolved stably against '+n)
    if result['splitting_hartree']<=max(2.e-5,12*merr['splitting_hartree'],12*berr['splitting_hartree']) or result['first_pair_separation_from_other_nuclear_levels_hartree']<.001:
        stop('Mixed-isotope transitions are near-degenerate or unresolved against numerical checks')
    if max(result['ground_and_two_excited_probabilities_in_outer_15pct_radius'])>4.e-5:
        stop('Nuclear mixed-isotope state is too sensitive to the Dirichlet wall')
    return {'ok':True,'schema':SCHEMA,'method':'Mixed-isotope 2D anharmonic isotope splitting on the guarded H3+ singlet FCI/STO-3G surface',
      'symbols':original['symbols'],'charge':original['charge'],'selected_singlet_ordinal':6,'isotope_mass_numbers':ids,
      'bare_nuclear_masses_electron_masses':m.tolist(),'input_sha256':hash,
      'original_angle_free_minimum_receipt':geo,'equilateral_ray_side_bohr':side,
      'whole_disk_electronic_guard':guard,'kinetic_metric':metric,
      'minority_isotope_atom_index_zero_based':ref[0],'lab_frame_rows':frame.tolist(),
      'lab_embedding_convention':'Proper all-atom orthogonal fit of the centered equilateral shape to the centered labelled seed; fixed for all q and equivariant under proper rotations and relabeling.',
      'kinetic_definition':'Exact translation projection plus equilibrium linearized rigid-rotation Schur complement. Constant tensor and measure on the unchanged affine E shape chart; not a nonlinear Eckart or Watson kinetic metric.',
      'electric_origin_convention':'Each equal-charge shape is translated to fixed physical nuclear center of mass. The +1 charged dipole is corrected by minus COM(q). Fixed body orientation; no geometry-dependent rotational gauging.',
      'lab_equilateral_shape_coordinates_relative_geometric_center_bohr':(X@frame).tolist(),
      'lab_orthonormal_E_displacement_fields':(E@frame).tolist(),
      'final_disk_transition':result,'splitting_cm_inverse':float(result['splitting_hartree']*ho.EH_CM),
      'other_two_disk_radii':D[:-1],'smaller_basis_final_radius':low,
      'observed_basis_variation':merr,'observed_boundary_variation':berr,
      'limitations':'Two resolved opposite-reflection-parity transitions of a fixed affine, breathing-frozen and reference-rotation-reduced model only. Measured convergence, not a nuclear operator error bound; no experimental or full-dimensional rovibronic spectrum.'}
