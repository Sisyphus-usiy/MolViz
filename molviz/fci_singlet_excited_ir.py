"""Harmonic IR derivatives in one isolated excited H/He triatomic FCI/STO-3G state."""
from pathlib import Path
import json,math
import numpy as np
from . import fci_singlet_triatomic as tri
from . import fci_singlet_vertical_emission as vert
from . import fci_singlet_harmonic_00 as ho

SCHEMA='molviz.fci-singlet-excited-ir/1'
Error=tri.Error
bad=tri.bad
stop=tri.stop
DIPOLE_STEPS=(4.e-4,2.e-4)
DARK_TOL=1.e-5

def task_data(task):
    if type(task) is not dict or set(task)!={'schema','optimizer_task','isotope_mass_numbers'} or task['schema']!=SCHEMA:
        bad('Expected excited harmonic IR schema, original three-coordinate optimizer task, and explicit nuclear isotope list')
    arg=task['optimizer_task']
    if type(arg) is not dict or arg.get('schema')!=tri.SCHEMA:
        bad('Only original angle-free excited FCI optimizer input is accepted, not receipts, ground roots or fixed-angle output')
    sym=arg.get('symbols')
    ids=task['isotope_mass_numbers']
    if (type(sym) is not list or len(sym)!=3 or
        any(type(s) is not str or s not in ('H','He') for s in sym) or type(ids) is not list or len(ids)!=3 or
        any(type(i) is not int or (s,i) not in ho.MASS_U for s,i in zip(sym,ids))):
        bad('The expected isotope mass numbers for the three ordered H/He labels are 1H, 2H, 3He or 4He')
    return arg,np.array([ho.MASS_U[s,i] for s,i in zip(sym,ids)])

def dipole(opt,R):
    A,B=opt.eng.ints(R,None)
    e,V=opt.eigen(A,B)
    j=opt.i
    gap=min(abs(e[j]-np.delete(e,j)))
    if gap<=.001:stop('Electronic dipole sample is not an isolated excited singlet')
    v=V[:,j]
    n=float(v@B@v)
    if abs(n-1)>1.e-9 or np.linalg.norm(A@v-B@v*e[j],np.inf)>1.e-9:
        stop('Electronic dipole eigenstate normalization or residual failed')
    D=vert.dipole_operators(opt.eng,R)
    nuc=np.array(opt.eng.z)@R
    mu=nuc+np.array([v@d@v for d in D])
    if not np.isfinite(mu).all():stop('Nonfinite permanent dipole')
    return mu

def displacement(opt,R,S):
    V=R[tri.SIDES[:,0]]-R[tri.SIDES[:,1]]
    W=S[tri.SIDES[:,0]]-S[tri.SIDES[:,1]]-V
    f=np.clip(-np.sum(V*W,axis=1)/np.maximum(np.sum(W*W,axis=1),1.e-30),0.,1.)
    if np.any(np.linalg.norm(V+f[:,None]*W,axis=1)<=opt.lim[:,0]) or np.any(np.linalg.norm(V+W,axis=1)>=opt.lim[:,1]):
        stop('A Cartesian dipole stencil leaves the qualified distance domain')
    return opt.gap(R,S,0)

def deriv(opt,R,q):
    marks=[];Js=[]
    for h in DIPOLE_STEPS:
        p=[]
        for step in np.eye(9)*h:
            x=step.reshape(3,3)
            for side in (R+x,R-x):marks.append(displacement(opt,R,side))
            p.append((dipole(opt,R+x)-dipole(opt,R-x))/(2*h))
        Js.append(np.asarray(p).T)
    J=(4*Js[1]-Js[0])/3
    raw=float(np.max(abs(Js[1]-J)))
    M=J.reshape(3,3,3).sum(axis=1)
    trans_err=float(np.max(abs(M-q*np.eye(3))))
    mu=dipole(opt,R)
    # Same charge covariance checked as an actual translated integral call.
    v=np.array([.251,-.433,.169]);shift=float(np.max(abs(dipole(opt,R-v)-mu+q*v)))
    rot=max(float(np.max(abs(J@np.cross(k,R).ravel()-np.cross(k,mu)))) for k in np.eye(3))
    if raw>.003 or trans_err>3.e-6 or rot>3.e-6 or shift>2.e-10:
        stop('Dipole derivative steps or total-charge/rigid-motion Ward identities failed')
    return J,Js[1],mu,dict(small_step_to_extrapolated_cartesian_derivative_change_e=raw,
        fixed_origin_translation_derivative_error_e=trans_err,rotation_derivative_error_e_bohr=rot,
        explicit_origin_shift_error_e_bohr=shift,dipole_displacement_gap_lower_hartree=min(marks),
        all_36_cartesian_dipole_stencil_segments_checked=True)

def classes(w,width):
    answer=[[0]]
    for i,gap in enumerate(np.diff(w),start=1):
        if gap <= width:answer[-1].append(i)
        elif gap >= 8*width:answer.append([i])
        else:stop('Vibrational mode separation is numerically ambiguous between the grouped and single-line reporting scales')
    return answer

def intensity_conversion():
    from scipy import constants as c
    unit=(math.pi/3)*c.N_A/(4*math.pi*c.epsilon_0*c.c**2)/1000
    factor=unit*c.elementary_charge**2/c.m_e
    Debye=1.e-21/c.c
    D=(c.elementary_charge*1.e-10/Debye)**2*c.atomic_mass/c.m_e
    if abs(unit*(Debye/1.e-10)**2/c.atomic_mass-42.25606)>.0002 or abs(factor/D-42.25606)>.0002:
        stop('Integrated harmonic infrared intensity unit conversion failed')
    return factor,D

def local_trust(opt,R,Q,w,g,minv,J,mu0):
    """Limited finite-direction locality probes, separate from accepted local derivatives."""
    V=Q[:,g]
    # Use the group projector and atom-labelled, geometry-covariant reference
    # axes, so this diagnostic never depends on an arbitrary degenerate eigensolver basis.
    P=V@V.T
    P0=P.copy()
    axes=np.kron(np.eye(3),opt.frame.T)
    W=(V*(0.5/w[g])[None,:])@V.T
    out=[];skip=0
    for a in range(len(g)):
        X=P0@axes
        v=X[:,np.argmax(np.linalg.norm(X,axis=0))]
        v/=np.linalg.norm(v)
        P0-=np.outer(v,v)
        d=minv*v
        rms=math.sqrt(float(v@W@v))
        amplit=rms*float(np.linalg.norm(d))
        lin=J@d
        if np.linalg.norm(lin)<DARK_TOL:
            skip+=1
            continue
        rows=[]
        for f in (.01,1.):
            move=(f*rms*d).reshape(3,3)
            try:
                bounds=[displacement(opt,R,R+sign*move) for sign in (-1,1)]
                err=max(np.linalg.norm(dipole(opt,R+sign*move)-mu0-sign*f*rms*lin)/(f*rms*np.linalg.norm(lin))
                        for sign in (-1,1))
                rows.append(dict(fraction_of_harmonic_modal_RMS=f,physical_displacement_euclidean_bohr=amplit*f,
                      relative_dipole_linearization_error=float(err),whole_probe_segment_gap_lower_hartree=min(bounds)))
            except Error as exc:
                rows.append(dict(fraction_of_harmonic_modal_RMS=f,physical_displacement_euclidean_bohr=amplit*f,
                      not_qualified_for_probe=True,reason=str(exc)))
        out.append(rows)
    rms=[r[1] for r in out]
    failed=any('not_qualified_for_probe' in q for q in rms)
    large=any(q.get('relative_dipole_linearization_error',0.)>.10 for q in rms)
    verdict=('no_resolved_direction_for_locality_test' if not out else
             'large_finite_amplitude_error_present' if large else 'finite_amplitude_not_qualified' if failed else
             'sampled_directions_only_not_a_uniform_bound')
    return {'finite_amplitude_diagnostic':verdict,'probe_directions_without_resolved_linear_dipole_signal':skip,
      'sampled_direction_results':out,'scope':'Not a bound on a vibrational wavefunction or all modal directions. Local derivatives remain independently qualified.'}

def run(task):
    if isinstance(task,(str,Path)):
        try:
            p=Path(task)
            if p.stat().st_size>131072:bad('Input too large')
            task=json.loads(p.read_text(encoding='utf-8'))
        except (OSError,UnicodeError,ValueError,RecursionError) as e:bad('Cannot read input: '+str(e))
    try: input_hash=vert.sha(task)
    except (ValueError,TypeError,RecursionError) as e:bad('Invalid finite JSON task: '+str(e))
    original,mu=task_data(task)
    opt=tri.Optimize(original);geometry=opt.search()
    vib=ho.vibrational_check(opt,geometry,mu)
    X=np.asarray(vib['coordinates_bohr']);m=mu/ho.ME_U
    origin=(m@X)/m.sum();R=X-origin
    rigid,U=ho.rigid_basis(R,m)
    minv=np.repeat(m**-.5,3)
    H=np.asarray(vib['cartesian_hessian_hartree_per_bohr2'])
    eval,V=np.linalg.eigh(U.T@(H*np.outer(minv,minv))@U)
    if min(eval)<=2.e-7:stop('Expected three strictly positive vibrational eigenvalues')
    w=np.sqrt(eval);f=w*ho.EH_CM
    if np.max(abs(f-np.asarray(vib['harmonic_wavenumbers_cm_inverse'])))>2.e-8:
        stop('Reconstructed vibrational eigenspace is inconsistent with the qualified minimum')
    eps=max(.008,4*vib['finite_step_frequency_change_cm_inverse'],4*vib['residual_gradient_chain_rule_frequency_effect_cm_inverse'])
    mode_groups=classes(f,eps)
    Q=U@V
    weights=float(np.linalg.norm(Q.T@Q-np.eye(3),np.inf))
    leak=float(np.linalg.norm(Q.T@rigid,np.inf))
    if max(weights,leak)>1.e-11:stop('Vibrational displacement modes do not have the expected mass normalization and rigid orthogonality')
    J,Jsmall,mu0,guards=deriv(opt,R,original['charge'])
    F,D_unit=intensity_conversion()
    probe=tri.Optimize(original)
    D=J@(minv[:,None]*Q);Dsmall=Jsmall@(minv[:,None]*Q)
    modes=[]
    for g in mode_groups:
        a=D[:,g];z=Dsmall[:,g];B=a@a.T;change=float(np.linalg.norm(B-z@z.T,ord=2))
        if change>max(2.e-8,3.e-4*float(np.linalg.norm(B,ord=2))):
            stop('Projected oscillator activity is not stable against the dipole derivative step change')
        T=(a*(.5/w[g])[None,:])@a.T
        activity=float(np.trace(B))
        part={'group_size':len(g),'wavenumbers_cm_inverse':f[g].tolist(),
          'derivative_activity_dyad_e2_per_electron_mass':B.tolist(),'derivative_activity_trace_e2_per_electron_mass':activity,
          'harmonic_0_to_1_transition_dipole_dyad_e2_bohr2':T.tolist(),
          'summed_IR_intensity_km_per_mol':activity*F,
          'activity_trace_Debye2_per_angstrom2_per_u':activity*D_unit,
          'activity_step_change_spectral_norm_e2_per_electron_mass':change,
          'numerically_below_dipole_derivative_threshold':math.sqrt(activity)<DARK_TOL,
          'finite_amplitude_locality_check':local_trust(probe,R,Q,w,g,minv,J,mu0)}
        if len(g)==1:
            part['signed_dipole_derivative_e_per_sqrt_electron_mass']=a[:,0].tolist()
            part['normal_mode_vector_sign_convention']='Arbitrary normal eigenvector sign; physical quantities here are dyads/traces.'
        modes.append(part)
    return {'ok':True,'schema':SCHEMA,'method':'Harmonic intrastate vibrational IR; isolated excited singlet two-electron all-electron FCI/STO-3G',
      'symbols':original['symbols'],'charge':original['charge'],'singlet_ordinal':geometry['singlet_ordinal'],
      'isotope_mass_numbers':task['isotope_mass_numbers'],'bare_nuclear_masses_u':mu.tolist(),
      'input_sha256':input_hash,'original_optimizer_task_sha256':vert.sha(original),
      'verified_minimum':vib,'equilibrium_fixed_origin_nuclear_COM_bohr':origin.tolist(),
      'equilibrium_permanent_dipole_e_bohr_at_fixed_origin':mu0.tolist(),
      'cartesian_total_dipole_derivative_fixed_origin_e':J.tolist(),
      'fixed_origin_convention':'Equilibrium nuclear centre of mass, held fixed (not recomputed) for all displaced points; includes all nuclei and both electrons.',
      'mode_groups':modes,'mode_group_joining_tolerance_cm_inverse':eps,
      'mode_group_separation_required_cm_inverse':8*eps,'numerical_dark_activity_sqrt_threshold_e_per_sqrt_electron_mass':DARK_TOL,
      'rigid_direction_count':6,'mode_orthogonality_inf_error':weights,'mode_to_rigid_coupling_inf_error':leak,
      'dipole_displacement_steps_bohr':list(DIPOLE_STEPS),'diagnostics':guards,
      'intensity_convention':'Orientationally averaged integrated natural-log absorption, Wilson-Decius-Cross convention; not a band shape or experimental line.',
      'interpretation':'Local double-harmonic derivative data only, conditional on the selected excited electronic surface. A stable derivative does not validate wavefunction-scale intensities; inspect each finite-amplitude flag. No electronic transition, thermal population, anharmonic dynamics, nonadiabatic effects, Franck-Condon profile, experimental line, or broader model support.'}
