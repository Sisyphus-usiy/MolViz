"""Actually couple symmetric breathing to the anharmonic E transition (H3+)."""
from pathlib import Path
import hashlib,json,math
from importlib.resources import files
import numpy as np
from . import fci_singlet_triatomic as tri
from . import fci_singlet_harmonic_00 as ho
from . import fci_singlet_vertical_emission as ve
from . import fci_singlet_anharmonic_e as old
from . import fci_singlet_mixed_isotope_e as misc
from . import fci_breath_3d_guard as gd
from . import fci_breath_e_kernel as ker

SCHEMA='molviz.fci-singlet-breathing-e-3d/1'
Error=tri.Error
bad=tri.bad
stop=tri.stop
REFERENCE_SIDE=4.34013015
DOMAINS=((.97,(-1.01,1.10)),(1.04,(-1.16,1.21)),(1.10,(-1.30,1.31)))
COARSE=(8,6,11,25,48,30)
FINE=(11,8,15,35,60,39)

def parse(task):
    if type(task) is not dict or set(task)!={'schema','optimizer_task','uniform_isotope_mass_number'} or task['schema']!=SCHEMA:
        bad('Expected the coupled breathing schema, original angle-free task and the common protium isotope 1')
    spec=task['optimizer_task']
    if type(spec) is not dict or spec.get('schema')!=tri.SCHEMA or spec.get('symbols')!=['H','H','H']:
        bad('This certified extension requires the original angle-free H3+ optimizer task, not a receipt or different electronic model')
    if (type(task['uniform_isotope_mass_number']) is not int or task['uniform_isotope_mass_number']!=1 or
        type(spec.get('singlet_ordinal')) is not int or spec['singlet_ordinal']!=6):
        bad('Only uniform protium and the selected highest singlet are qualified in this coupled version')
    return spec

def certificate():
    # Evidence is generated only after the deterministic full-cylinder
    # enclosure has completed for this one fixed microscopic reference.
    try:from .fci_breath_fixed_certificate import CERTIFICATE
    except ImportError:stop('The fixed full-cylinder electronic proof is not installed')
    R,b=DOMAINS[-1]
    if (float.fromhex(CERTIFICATE['reference_side_binary64_hex'])!=REFERENCE_SIDE or
        not CERTIFICATE['entire_cylinder_C3v_sector_enclosure'] or
        CERTIFICATE['outer_E_radius_bohr']!=R or tuple(CERTIFICATE['breathing_interval_bohr'])!=b or
        CERTIFICATE['electronic_gap_lower_bound_hartree']<=gd.FLOOR or
        CERTIFICATE['electronic_certification_floor_hartree']!=gd.FLOOR or
        CERTIFICATE['domain_id']!='h3-plus-root6-sto3g-fixed-centred-c3v-cylinder-v1'):
        stop('Fixed full-cylinder proof does not match this exact numerical electronic model')
    for module,digest in CERTIFICATE['locked_runtime_source_sha256s'].items():
        if hashlib.sha256(files('molviz').joinpath(module).read_bytes()).hexdigest()!=digest:
            stop('Installed electronic source does not match the locked continuum proof')
    return dict(CERTIFICATE)

def solve(side,domain,mesh,m,frame,odd):
    r,t,b,Z,L,Q=ker.basis_set(*domain,mesh)
    V,D,E,g,gaps=ker.fields(side,r,t,b)
    if g<=gd.FLOOR:stop('Quadrature independently contradicts the continuous electronic gap bound')
    info=ker.nuclear(r,t,b,Z,L,Q,V,D,m,frame,domain,sinecheck=odd,gap_grid=gaps)
    info.update(e_radius_bohr=domain[0],breathing_interval_bohr=list(domain[1]),
      basis_ell_radial_sine_radialquadrature_angularquadrature_breathquadrature=list(mesh),
      minimum_sampled_electronic_gap_hartree=g,
      absolute_electronic_equilibrium_energy_hartree=E,
      symmetry_reduced_independent_field_nodes=len(r)*len(b)*(len(t)//6+1))
    return info

def diff(A,B):
    return {'transition_gap_hartree':abs(A['transition_hartree']-B['transition_hartree']),
      'ground_level_hartree':abs(A['ground_A1_levels_hartree'][0]-B['ground_A1_levels_hartree'][0]),
      'transition_dyad_operator_norm_e2_bohr2':float(np.linalg.norm(np.asarray(A['group_dipole_dyad_e2_bohr2'])-B['group_dipole_dyad_e2_bohr2'],ord=2))}

def run(task):
    if isinstance(task,(str,Path)):
        try:
            p=Path(task)
            if p.stat().st_size>131072:bad('Input too large')
            task=json.loads(p.read_text(encoding='utf-8'))
        except (OSError,UnicodeError,ValueError,RecursionError) as e:bad('Cannot read input: '+str(e))
    try:task_hash=ve.sha(task)
    except (ValueError,TypeError,RecursionError) as e:bad('Invalid finite JSON task: '+str(e))
    spec=parse(task)
    opt=tri.Optimize(spec)
    qualified=opt.search()
    mass=ho.MASS_U['H',1];m=mass/ho.ME_U
    _,_,vib,verified_side=old.minimum(opt,qualified,mass)
    if abs(verified_side-REFERENCE_SIDE)>2.e-7:
        stop('Fresh equilibrium verification does not apply to the exact locked H3+ reference')
    side=REFERENCE_SIDE
    X,U=old.shape(side)
    breath=X/np.linalg.norm(X)
    A=np.concatenate([U,breath[None,:,:]]).reshape(3,9)
    if np.linalg.norm(A@A.T-np.eye(3),np.inf)>1.e-11:
        stop('The affine three-mode chart lacks orthonormal equal-mass vibrational axes')
    R,b=DOMAINS[-1]
    if (np.linalg.norm(X)+b[0]-R)/np.linalg.norm(X)<.35:
        stop('A cell in the chosen affine plane may approach a collapsed shape')
    proof=certificate()
    lab=misc.lab_embedding(X,spec['coordinates_bohr'])
    refined=[solve(side,z,FINE,m,lab,j==len(DOMAINS)-1) for j,z in enumerate(DOMAINS)]
    low=solve(side,DOMAINS[-1],COARSE,m,lab,False)
    out=refined[-1]
    errors={n:diff(out,v) for n,v in [('basis',low),('wall',refined[-2])]}
    for k,x in errors.items():
        if x['transition_gap_hartree']>1.7e-5 or x['ground_level_hartree']>2.3e-5 or x['transition_dyad_operator_norm_e2_bohr2']>.032:
            stop('Coupled reduced mode is not stable against '+k+' refinement')
    for x in out['reduced_state_properties']:
        if (max(x['left_breathing_outer_probability'],x['right_breathing_outer_probability'],x['outer_disk_probability'])>1.5e-4 or
            x['quadrature_probability_at_local_gap_below_5e_minus_4_hartree']>.0005):
            stop('Coupled reduced modes place too much probability near a wall or in low electronic-gap quadrature nodes')
    S=ker.Surface()
    ref=old.disk_solve(opt,X,U,R,old.MESH_B,m,S.fields(X)[0],lab)
    q=.31*U[0]+.19*U[1];b0=.33*breath
    e,mu,_=S.fields(X+q+b0);u,mu_q,_=S.fields(X+q);v,mu_b,_=S.fields(X+b0);w,mu0,_=S.fields(X)
    mixing=e-u-v+w
    if abs(mixing)<2.e-6:stop('Expected finite-amplitude electronic breathing/E cross effect did not resolve')
    witness={'q1_q2_b_bohr':[.31,.19,.33],'nonseparability_energy_difference_hartree':float(mixing),
      'nonseparability_dipole_difference_norm_e_bohr':float(np.linalg.norm(mu-mu_q-mu_b+mu0)),
      'definition':'f(E,b)-f(E,0)-f(0,b)+f(0,0) on the actual same electronic singlet.'}
    return {'ok':True,'schema':SCHEMA,'method':'Three-coordinate affine FCI/STO-3G H3+ cylinder, product Dirichlet disk-Bessel and breathing-sine Galerkin',
      'symbols':['H','H','H'],'charge':1,'singlet_ordinal':6,'bare_nuclear_mass_electron_masses':m,
      'input_sha256':task_hash,'fresh_verified_equilibrium_side_bohr':verified_side,
      'exact_pre_certified_chart_side_bohr':REFERENCE_SIDE,'exact_chart_side_binary64_hex':REFERENCE_SIDE.hex(),
      'angle_free_original_optimizer_receipt':qualified,'electronic_equilibrium_derivative_receipt':vib,
      'full_three_vibrational_displacement_fields_lab':(A.reshape(3,3,3)@lab).tolist(),
      'constant_affine_vibrational_mass_metric':'m I3, kinetic -Delta3/(2m), fixed rigid frame and center; all three independent linear internal directions included, including the symmetric breathing displacement.',
      'whole_cylinder_electronic_guard':proof,'transition':out,'finite_amplitude_electronic_cross_effect':witness,
      'transition_wavenumber_cm_inverse':out['transition_hartree']*ho.EH_CM,'transition_energy_eV':out['transition_hartree']*ho.EH_EV,
      'smaller_trust_domains':refined[:-1],'smaller_quantum_basis_final_domain':low,
      'empirical_quantum_stability_differences':errors,'frozen_breathing_same_radius_baseline':ref,
      'boundaries_warning':'The fixed shape is pre-certified; this invocation reoptimizes its seed for applicability without re-running the global electronic proof. Probability near low-gap configurations is only measured on quantum quadrature nodes, not a rigorous nonadiabatic error. Boundary and basis sensitivity are empirical.',
      'limitations':'Scalar fixed-rigid-frame reduced vibrational E-group calculation on bounded affine internal coordinates, including breathing; not exact curvilinear kinetic or full rovibrational dynamics, nonadiabatic motion, experimental intensity, or a full spectrum.'}
