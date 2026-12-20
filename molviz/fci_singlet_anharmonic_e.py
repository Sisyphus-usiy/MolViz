"""Breathing-frozen two-dimensional finite-amplitude FCI E-mode vibrational transition."""
from functools import lru_cache
from pathlib import Path
import json,math
import numpy as np
from . import fci_singlet_triatomic as tri
from . import fci_singlet_harmonic_00 as ho
from . import fci_singlet_vertical_emission as vert
from . import fci_e_disk_guard as dg

SCHEMA='molviz.fci-singlet-anharmonic-e/1'
Error=tri.Error
bad=tri.bad
stop=tri.stop
RADII=(.94,1.06,1.18)
MESH_A=(10,8,34,72)
MESH_B=(13,11,44,90)
# The basis is pinned because massive truncations can look stable in just two levels.
FRAME=np.array([[-.5,-math.sqrt(3)/6,0],[.5,-math.sqrt(3)/6,0],[0.,math.sqrt(3)/3,0]])

def parsed(task):
    if type(task) is not dict or set(task)!={'schema','optimizer_task','uniform_isotope_mass_number'} or task['schema']!=SCHEMA:
        bad('Expected anharmonic E-disk schema, original angle-free task and a common isotope mass number')
    obj=task['optimizer_task']
    if type(obj) is not dict or obj.get('schema')!=tri.SCHEMA:
        bad('Requires a fresh original three-coordinate FCI optimizer task, not an external result')
    s=obj.get('symbols');m=task['uniform_isotope_mass_number']
    if type(s) is not list or len(s)!=3 or any(type(x) is not str or x not in ('H','He') for x in s) or len(set(s))!=1:
        bad('Requires identical H/He nuclei with a common listed bare isotope, to preserve D3 symmetry')
    if type(m) is not int or (s[0],m) not in ho.MASS_U:
        bad('Unsupported common bare isotope')
    if type(obj.get('singlet_ordinal')) is not int or obj['singlet_ordinal']!=6:
        bad('Only the selected highest singlet of this six-dimensional two-electron model is supported')
    return obj,ho.MASS_U[s[0],m]

def shape(side):
    X=side*FRAME
    E=np.zeros((2,3,3))
    E[0,:,:2]=X[:,:2]@np.diag([1.,-1.]);E[1,:,:2]=X[:,:2]@np.array([[0.,1.],[1.,0.]])
    return X,E/np.linalg.norm(X)

def electronic(opt,R):
    A,B=opt.eng.ints(R,None)
    e,V=opt.eigen(A,B)
    if e[5]-e[4]<=dg.GAP_FLOOR:stop('A quadrature node violates the already enclosed electronic gap')
    u=V[:,5];dip=opt.eng.z@R+np.array([u@f@u for f in vert.dipole_operators(opt.eng,R)])
    if abs(u@B@u-1)>1.e-9 or not np.isfinite(dip).all():
        stop('Unable to normalize electronic dipole on the selected root')
    return float(e[5]+opt.eng.enuc(R)),dip,float(e[5]-e[4])

def minimum(opt,raw,mass):
    from scipy.optimize import brentq
    v=ho.vibrational_check(opt,raw,np.array([mass]*3))
    s=np.asarray(raw['final_lengths_bohr']);a=float(s.mean())
    if max(abs(s-a))>1.5e-5:stop('The qualified minimum is not equilateral within the allowed numerical rounding')
    # Recenter on the exact equilateral ray, independently of the Cartesian seed orientation.
    def derivative(r):
        step=.00024
        E=[]
        x,_=shape(r)
        for k in (-2,-1,1,2):
            u,_=shape(r+k*step)
            opt.gap(x,u,0)
            E.append(electronic(opt,u)[0])
        return (E[0]-8*E[1]+8*E[2]-E[3])/(12*step)
    try:b=brentq(derivative,a-.001,a+.001,xtol=1.e-12)
    except ValueError:stop('Could not confirm the isolated stationary equilateral ray near the verified minimum')
    if abs(b-a)>1.5e-5 or abs(derivative(b))>2.e-8:stop('Equilateral refinement disagrees with the independently relaxed geometry')
    X,E=shape(b);F=E.reshape(2,9)
    if np.linalg.norm(F@F.T-np.eye(2),np.inf)>1.e-12 or np.max(abs(F@X.ravel()))>1.e-12 or RADII[-1]/np.linalg.norm(X)>.32:
        stop('The normalized affine E-plane or allowed large-amplitude shape chart is not reliable')
    return X,E,v,b

@lru_cache(maxsize=4)
def continuous_certificate(sym,b):
    from scipy.linalg import eigh
    from . import fci_singlet_plane as core
    X,_=shape(b)
    S=core.Surface([1+(sym=='He')]*3)
    bound=dg.DiskGuard(S,eigh,X,5)
    return bound.guard(RADII[-1])

def disk_solve(opt,X,E,R,mesh,m,offset,frame):
    from scipy.linalg import eigh
    from scipy.special import jn_zeros,jv,roots_legendre
    M,N,NR,NT=mesh
    x,wr=roots_legendre(NR);r=.5*R*(x+1)
    th=2*math.pi/NT*np.arange(NT);rweights=.5*R*r*wr
    points=np.stack([r[:,None]*np.cos(th)[None,:],r[:,None]*np.sin(th)[None,:]],axis=2).reshape(-1,2)
    sample=[electronic(opt,X+u*E[0]+v*E[1]) for u,v in points]
    pot=np.array([a[0]-offset for a in sample]);mu=np.array([a[1] for a in sample])
    gap=min(a[2] for a in sample)
    columns=[];kin=[]
    for l in range(M+1):
        z=jn_zeros(l,N)
        u=jv(l,r[:,None]*z[None,:]/R)*math.sqrt(2)/(R*abs(jv(l+1,z)))
        ph=[np.ones(NT)/math.sqrt(2*math.pi)] if l==0 else [np.cos(l*th)/math.sqrt(math.pi),np.sin(l*th)/math.sqrt(math.pi)]
        for phi in ph:
            columns.append((u[:,None,:]*phi[None,:,None]).reshape(-1,N));kin.extend(z*z/(2*m*R**2))
    basis=np.column_stack(columns)
    W=basis*np.sqrt(np.repeat(rweights*2*math.pi/NT,NT))[:,None]
    gram=np.max(abs(W.T@W-np.eye(len(kin))))
    if gram>2.e-8:stop('Bessel angular/radial quadrature does not normalize the basis')
    H=(W.T*pot)@W+np.diag(kin)
    p,C=eigh((H+H.T)/2,subset_by_index=[0,5])
    if min(p[1]-p[0],p[3]-p[2])<.001 or abs(p[2]-p[1])>1.e-8:
        stop('The lowest bright nuclear transition is not a numerically isolated D3 E doublet')
    state=W@C
    # Rotation/reflection characters verify group membership without choosing
    # physically meaningful directions inside the degenerate pair.
    M0=state[:,0].reshape(NR,NT)
    D=state[:,1:3].reshape(NR,NT,2)
    rot=np.roll(D,NT//3,axis=1).reshape(-1,2)
    refl=D[:,(-np.arange(NT))%NT,:].reshape(-1,2)
    rotation=state[:,1:3].T@rot
    reflection=state[:,1:3].T@refl
    g0=float(np.sum(M0*np.roll(M0,NT//3,axis=1)))
    if abs(g0-1)>1.e-8 or abs(np.trace(rotation)+1)>1.e-8 or abs(np.trace(reflection))>1.e-8 or np.max(abs(rotation.T@rotation-np.eye(2)))>1.e-8:
        stop('Unexpected nuclear-state representation in the exact affine-D3 model')
    d0=(state[:,0]*mu.T)@state[:,1:3]
    d=frame.T@d0
    dyad=d@d.T
    delta=p[1:3]-p[0]
    f=(2/3)*np.sum(delta*np.sum(d*d,axis=0))
    mask=np.linalg.norm(points,axis=1)>=.85*R
    outer=state[mask,:3].T@state[mask,:3]
    b0,b1=outer[0,0],np.linalg.eigvalsh(outer[1:,1:])[-1]
    return {'radius_bohr':R,'basis_angular_order':M,'basis_radial_count_per_angular_function':N,
      'radial_quadrature_count':NR,'angular_quadrature_count':NT,'basis_gram_max_error':float(gram),
      'state_energies_above_electronic_minimum_hartree':p.tolist(),'transition_energies_hartree':delta.tolist(),
      'group_mean_transition_energy_hartree':float(delta.mean()),'mode_group_size':2,'group_dipole_dyad_e2_bohr2':dyad.tolist(),
      'summed_dipole_strength_e2_bohr2':float(np.trace(dyad)),'summed_dipole_oscillator_strength':float(f),
      'ground_D3_rotation_character':g0,'doublet_D3_rotation_character':float(np.trace(rotation)),
      'doublet_D3_reflection_character':float(np.trace(reflection)),
      'ground_outer15percent_radial_probability':float(b0),'max_E_group_outer15percent_radial_probability':float(b1),
      'minimum_at_quadrature_electronic_gap_hartree':gap,'potential_minimum_at_quadrature_minus_reference_hartree':float(pot.min())}

def harmonic(opt,X,E,frame,m,H):
    f=(E@frame).reshape(2,9);h=f@H@f.T
    v=np.linalg.eigvalsh(h)
    if v[0]<=0 or np.ptp(v)>2.e-5:stop('No confirmed positive harmonic E-mode degeneracy')
    w=np.sqrt(v.mean()/m)
    a=[]
    for d in E:
        Z=[X+k*.00016*d for k in (-2,-1,1,2)]
        for z in Z:opt.gap(X,z,0)
        u=[electronic(opt,z)[1] for z in Z]
        a.append((u[0]-8*u[1]+8*u[2]-u[3])/(12*.00016))
    D=frame.T@np.asarray(a).T/math.sqrt(2*m*w)
    return {'harmonic_gap_hartree':float(w),'same_slice_linear_dipole_summed_strength_e2_bohr2':float(np.sum(D*D)),
      'same_slice_linear_dipole_summed_oscillator_strength':float(2*w*np.sum(D*D)/3)}

def run(task):
    if isinstance(task,(str,Path)):
        try:
            p=Path(task)
            if p.stat().st_size>131072:bad('Input too large')
            task=json.loads(p.read_text(encoding='utf-8'))
        except (OSError,UnicodeError,ValueError,RecursionError) as e:bad('Cannot read input: '+str(e))
    try: hash=vert.sha(task)
    except (ValueError,TypeError,RecursionError) as e:bad('Invalid finite JSON task: '+str(e))
    original,mass=parsed(task)
    opt=tri.Optimize(original);geo=opt.search()
    X,E,vib,side=minimum(opt,geo,mass)
    cert=continuous_certificate(original['symbols'][0],side)
    frame=opt.frame;m=mass/ho.ME_U
    E0=electronic(opt,X)[0]
    # Progressive radius and basis, keeping all evaluation inside the same
    # certified largest disk on the single microscopic electronic sheet.
    radii=[disk_solve(opt,X,E,R,MESH_B,m,E0,frame) for R in RADII]
    low=disk_solve(opt,X,E,RADII[-1],MESH_A,m,E0,frame)
    final=radii[-1];previous=radii[-2]
    def diff(a,b):
        return {'gap_hartree':abs(a['group_mean_transition_energy_hartree']-b['group_mean_transition_energy_hartree']),
         'ground_energy_hartree':abs(a['state_energies_above_electronic_minimum_hartree'][0]-b['state_energies_above_electronic_minimum_hartree'][0]),
         'dipole_dyad_operator_norm_e2_bohr2':float(np.linalg.norm(np.asarray(a['group_dipole_dyad_e2_bohr2'])-b['group_dipole_dyad_e2_bohr2'],ord=2))}
    mesh_error=diff(final,low);edge_error=diff(final,previous)
    for reason,e in (('quadrature/quantum basis',mesh_error),('Dirichlet radius',edge_error)):
        if e['gap_hartree']>1.2e-5 or e['ground_energy_hartree']>1.2e-5 or e['dipole_dyad_operator_norm_e2_bohr2']>.023:
            stop('Insufficient reduced transition stability against '+reason)
    if final['max_E_group_outer15percent_radial_probability']>4.e-5 or final['ground_outer15percent_radial_probability']>4.e-5:
        stop('Nuclear modes retain too much outer-annulus density for the fixed disk')
    ref=harmonic(opt,X,E,frame,m,np.asarray(vib['cartesian_hessian_hartree_per_bohr2']))
    return {'ok':True,'schema':SCHEMA,'method':'2D affine E-plane electronic FCI/STO-3G scalar Born–Oppenheimer surface; Fourier-Bessel variational Dirichlet oscillator',
      'symbols':original['symbols'],'charge':original['charge'],'singlet_ordinal':6,
      'verified_angle_free_electronic_minimum':vib,'exact_equilateral_ray_refinement_side_bohr':side,
      'common_bare_nuclear_isotope_mass_number':task['uniform_isotope_mass_number'],'nuclear_mass_electron_masses':m,
      'energy_reference_equilateral_electronic_minimum_hartree':E0,'nuclear_coordinate_unit':'bohr of Euclidean 9-Cartesian displacement in two orthonormal equal-mass directions',
      'laboratory_mass_center_origin_bohr':np.mean(geo['final_coordinates_bohr'],axis=0).tolist(),
      'lab_frame_rows':frame.tolist(),'equilateral_coordinates_relative_center_in_lab_bohr':(X@frame).tolist(),'two_normalized_E_displacement_fields_in_lab':(E@frame).tolist(),
      'mass_metric':'Constant m times identity on the affine plane; kinetic -Delta/(2m), volume dx dy; fixed breathing projection and fixed rigid frame, not a full vibrational kinetic operator.',
      'input_sha256':hash,'continuous_electronic_root_guard':cert,'final_disk_transition':final,'other_disk_radii':radii[:-1],
      'smaller_quantum_basis_at_final_radius':low,'observed_finite_basis_differences':mesh_error,'observed_finite_radius_differences':edge_error,
      'group_energy_eV':final['group_mean_transition_energy_hartree']*ho.EH_EV,
      'group_wavenumber_cm_inverse':final['group_mean_transition_energy_hartree']*ho.EH_CM,
      'harmonic_same_slice_reference':ref,
      'limitations':'Single reduced two-dimensional finite-amplitude local vibrational transition. Convergence diagnostics are empirical, not operator error bounds. Frozen breathing and rigid rotation; no electronic nonadiabatic coupling, full-dimensional rotation/vibration, excited-state population, experimental intensity or spectrum.'}
