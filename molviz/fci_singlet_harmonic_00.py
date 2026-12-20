"""Two-minimum harmonic adiabatic 0-0 energy, two-electron H/He FCI/STO-3G."""
from pathlib import Path
import json
import numpy as np
from . import fci_singlet_triatomic as tri
from . import fci_singlet_vertical_emission as vert

SCHEMA='molviz.fci-singlet-harmonic-00/1'
Error=tri.Error
bad=tri.bad
stop=tri.stop
STEPS=(8.e-4,4.e-4,2.e-4)
# CODATA 2022 nuclear, not neutral atomic, masses in u.
MASS_U={('H',1):1.0072764665789, ('H',2):2.013553212544,
        ('He',3):3.014932246932, ('He',4):4.001506179129}
ME_U=5.485799090441e-4
EH_CM=219474.63136314
EH_EV=27.211386245981

def validate(task):
    if type(task) is not dict or set(task)!={'schema','symbols','charge','isotope_mass_numbers','lower','upper'} or task['schema']!=SCHEMA:
        bad('Expected harmonic 0-0 schema, common nuclei/charge/isotopes and original lower/upper optimization tasks')
    sym=task['symbols'];num=task['isotope_mass_numbers'];charge=task['charge']
    if type(sym) is not list or len(sym)!=3 or any(type(s) is not str or s not in ('H','He') for s in sym):
        bad('Exactly three H/He nuclei, same ordered labels on both electronic surfaces')
    if type(charge) is not int or charge!=sum(1+(s=='He') for s in sym)-2:
        bad('Harmonic 0-0 requires exactly two electrons')
    if type(num) is not list or len(num)!=3 or any(type(n) is not int or (s,n) not in MASS_U for s,n in zip(sym,num)):
        bad('Explicit supported nuclear isotopes are 1H, 2H, 3He and 4He in common atom order')
    both=[]
    for name in ('lower','upper'):
        obj=task[name]
        if type(obj) is not dict or set(obj)!={'singlet_ordinal','coordinates_bohr','distance_bounds_bohr'}:
            bad('Each surface needs its original ordinal/bohr seed/bohr distance bounds, not a receipt or fixed-angle result')
        if type(obj['singlet_ordinal']) is not int or obj['singlet_ordinal'] not in range(1,7):
            bad('Singlet ordinal must be 1..6')
        both.append(dict(obj,schema=tri.SCHEMA,symbols=sym,charge=charge))
    if both[0]['singlet_ordinal']>=both[1]['singlet_ordinal']:
        bad('Require strictly increasing lower and upper singlet ordinals')
    return both,np.array([MASS_U[(s,n)] for s,n in zip(sym,num)])

def rigid_basis(R,m):
    center=(m@R)/m.sum()
    v=R-center
    trans=[np.broadcast_to(k,v.shape) for k in np.eye(3)]
    rotations=[np.cross(k,v) for k in np.eye(3)]
    generators=np.column_stack([(d*np.sqrt(m)[:,None]).ravel() for d in trans+rotations])
    Q,sig,_=np.linalg.svd(generators,full_matrices=True)
    if sig[-1]/sig[0]<1.e-8:stop('Cannot separate six rigid translations/rotations from three vibrational modes')
    return Q[:,:6],Q[:,6:]

def cart_derivatives(R,g,K):
    J=np.zeros((3,9))
    C=np.zeros((9,9))
    for k,(a,b) in enumerate(tri.SIDES):
        r=R[a]-R[b]
        d=np.linalg.norm(r);u=r/d
        J[k,3*a:3*a+3]=u
        J[k,3*b:3*b+3]=-u
        B=(np.eye(3)-np.outer(u,u))*(g[k]/d)
        qa=slice(3*a,3*a+3);qb=slice(3*b,3*b+3)
        C[qa,qa]+=B;C[qb,qb]+=B;C[qa,qb]-=B;C[qb,qa]-=B
    return J.T@K@J,C

def vibrational_check(opt,result,m_u):
    x=np.asarray(result['final_lengths_bohr'])
    deriv=[opt.derivatives(x,h) for h in STEPS]
    rich=[tuple((4*b-a)/3 for a,b in zip(v,w)) for v,w in zip(deriv[:-1],deriv[1:])]
    g,K=rich[1]
    if (max(abs(g))>7.e-7 or max(abs(rich[0][0]-g))>6.e-8 or
        np.linalg.norm(rich[0][1]-K,np.inf)>6.e-6 or np.linalg.eigvalsh(K)[0]<5.e-4):
        stop('Full stationary three-coordinate derivatives did not pass the positive/stability qualification')
    R=np.asarray(result['final_coordinates_bohr']);m=m_u/ME_U
    T,U=rigid_basis(R,m);inv_mass=np.repeat(m**-.5,3)
    def mw(H):return H*inv_mass[None,:]*inv_mass[:,None]
    def omega(M):
        lamb=np.linalg.eigvalsh(U.T@mw(M)@U)
        if np.min(lamb)<=2.e-7:stop('No three well-separated positive vibrational curvatures above the numerical support floor')
        return np.sqrt(lamb)
    base,cor=cart_derivatives(R,g,K)
    base0,cor0=cart_derivatives(R,*rich[0])
    freq=omega(base+cor)
    finite_step=float(max(abs(freq-omega(base0+cor0)))*EH_CM)
    residual=float(max(abs(freq-omega(base)))*EH_CM)
    rigid=float(np.linalg.norm(mw(base)@T,np.inf))
    if not np.isfinite(freq).all() or finite_step>.035 or residual>.025 or rigid>2.e-11:
        stop('Projected harmonic spectrum failed the finite-step/stationarity or rigid-direction diagnostics')
    guards=result['whole_path']
    return {'singlet_ordinal':result['singlet_ordinal'],'minimum_total_energy_hartree':result['final_energy_hartree'],
      'coordinates_bohr':R.tolist(),'internal_gradient_hartree_per_bohr':g.tolist(),
      'internal_hessian_hartree_per_bohr2':K.tolist(),'cartesian_hessian_hartree_per_bohr2':(base+cor).tolist(),
      'mass_weighted_projected_eigenvalues_atomic':(freq**2).tolist(),
      'harmonic_wavenumbers_cm_inverse':(freq*EH_CM).tolist(),'ZPE_hartree':float(freq.sum()/2),
      'six_rigid_directions_removed':6,'rigid_residual_stationary_term_atomic':rigid,
      'finite_step_frequency_change_cm_inverse':finite_step,
      'residual_gradient_chain_rule_frequency_effect_cm_inverse':residual,
      'derivative_stencil_steps_bohr':list(STEPS),
      'optimizer_and_harmonic_stencil_gap_lower_hartree':opt.lowest,
      'optimizer_and_harmonic_stencil_accepted_subsegments':opt.leaves,
      'optimizer_result_sha256':vert.sha(result),'optimizer_result':result,
      'numerical_local_minimum_only':result['numerical_local_minimum_only'],
      'electronic_gap_precision':guards['precision']}

def run(task):
    if isinstance(task,(str,Path)):
        try:
            p=Path(task)
            if p.stat().st_size>131072:bad('Input too large')
            task=json.loads(p.read_text(encoding='utf-8'))
        except (OSError,UnicodeError,ValueError,RecursionError) as e:bad('Cannot read input: '+str(e))
    try: task_hash=vert.sha(task)
    except (ValueError,TypeError,RecursionError) as e:bad('Invalid finite JSON task: '+str(e))
    jobs,mass=validate(task)
    opts=[tri.Optimize(j,allow_ground=True) for j in jobs]
    results=[o.search() for o in opts]
    vib=[vibrational_check(o,r,mass) for o,r in zip(opts,results)]
    # Connect the two physical minima in the same canonical labeled gauge.
    # The two endpoints have independently different optimization search boxes;
    # this bridge checks an electronic branch, not an optimization step.
    A,B=[np.asarray(o.cart(np.asarray(r['final_lengths_bohr']))) for o,r in zip(opts,results)]
    intern=A[tri.SIDES[:,0]]-A[tri.SIDES[:,1]]
    d=(B-A)[tri.SIDES[:,0]]-(B-A)[tri.SIDES[:,1]]
    t=np.clip(-np.sum(intern*d,axis=1)/np.maximum(np.sum(d*d,axis=1),1.e-30),0,1)
    if np.min(np.linalg.norm(intern+t[:,None]*d,axis=1))<=.7:
        stop('Whole connector between the minima is outside the supported internuclear-distance domain')
    bridge=[tri.Optimize(j,allow_ground=True) for j in jobs]
    # A single straight nuclear chord, partitioned only for the electronic enclosure.
    gaps=[q.gap(A,B,0) for q in bridge]
    def e(G):
        a,b=opts[0].eng.ints(G,None)
        return opts[0].eigen(a,b)[0]+opts[0].eng.enuc(G)
    els=[e(A),e(B)]
    j,k=(o.i for o in opts)
    lower,upper=vib
    E0,E1=lower['minimum_total_energy_hartree'],upper['minimum_total_energy_hartree']
    if max(abs(els[0][j]-E0),abs(els[1][k]-E1))>2.e-11:stop('Endpoint electronic energy or state identity mismatch')
    ad=float(E1-E0)
    zd=upper['ZPE_hartree']-lower['ZPE_hartree']
    total=ad+zd
    if not np.isfinite(total) or total<=0 or ad<=0:stop('No positive ordered 0-0 energy for these qualified local minima')
    return {'ok':True,'schema':SCHEMA,'method':'Two-minimum harmonic Born–Oppenheimer 0-0 energy; two-electron all-electron singlet FCI/STO-3G',
      'symbols':task['symbols'],'charge':task['charge'],'isotope_mass_numbers':task['isotope_mass_numbers'],
      'bare_nuclear_masses_u':mass.tolist(),'nuclear_mass_convention':'CODATA 2022 bare nuclear masses, same isotope pattern on both clamped-nuclei surfaces',
      'input_sha256':task_hash,'lower':lower,'upper':upper,
      'direct_same_label_geometry_connector':{'whole_cartesian_chord_guarded_for_both_actual_singlet_ordinals':True,
         'singlet_gap_lower_hartree_by_lower_upper':gaps,'accepted_subsegments_by_lower_upper':[o.leaves for o in bridge],
         'precision':lower['electronic_gap_precision']},
      'vertical_gap_at_lower_geometry_hartree':float(els[0][k]-els[0][j]),
      'vertical_gap_at_upper_geometry_hartree':float(els[1][k]-els[1][j]),
      'adiabatic_electronic_difference_hartree':ad,'zero_point_energy_difference_hartree':zd,
      'harmonic_0_0_energy_hartree':total,'harmonic_0_0_energy_ev':total*EH_EV,
      'harmonic_0_0_wavenumber_cm_inverse':total*EH_CM,
      'interpretation':'Local harmonic level difference only; no intensity, spectrum, anharmonicity, global-minimum or experimental assignment. Numerical step diagnostics are not rigorous derivative error bounds.'}
