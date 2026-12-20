"""Authenticated neutral excited EOM permanent dipole and local dipole derivatives."""
import hashlib,json,os,subprocess,sys
from pathlib import Path
from tempfile import TemporaryDirectory
from importlib.resources import files
import numpy as np
from . import eom_six_electron_sp_stationary_terminal as E
from . import eom_six_electron_sp_local_harmonic as H
from . import eom_six_electron_sp_local_curvature as cur
from . import eom_six_electron_sp_trajectory as tr
from . import eom_six_electron_sp_selection as sel
from . import eom_six_electron_sp_permanent_field as F
from .cartesian_sp_integrals import SPError
from .sparse_four_electron_cc import SparseCCError

Error=E.Error
need=E.need
SCHEMA='molviz.sparse-six-electron-sp-selected-local-permanent-ir/1'
METHOD='minus static electric field derivative of the total selected EOM-EE-CCSD excited energy, fully relaxed orbital/CC amplitudes'
FIELD='Atomic units and true electron charge sign: H(F)=H(0)+F dot sum_e(r_e−O)−F dot sum_N Z_N(R_N−O); μ=−dE_excited_total/dF'
LIMITS=('Exact neutral admitted six-electron nonlinear three-site, seven-Cartesian-AO H/He/Li/Be STO-3G model. '
        'Analytic relaxation at F=0 and numerical mixed field–geometry slopes on the authenticated nearly stationary point. '
        'No finite-field continuation claim in the production receiver, actual IR spectrum/intensity, relaxed emission, '
        'minimum/exact equilibrium or experimental assignment.')
MASS='Same isotope Eckart tangent as pinned harmonic proof; restore the neutral lab-frame rotational dipole response before mass projection. Mode sign largest absolute Cartesian displacement positive.'
FLOOR=6.e-8
MAX_ERROR=1.e-5

def fingerprint():
    d=files('molviz')
    return tr.digest(dict(harmonic=H.fingerprints(),files={n:hashlib.sha256(d.joinpath(n+'.py').read_bytes()).hexdigest()
        for n in ('eom_six_electron_sp_permanent_field','eom_six_electron_sp_local_permanent_ir','eom_six_electron_sp_optical')}))
def mx(x):return float(np.max(abs(x)))

def read(c,p,t,h,pc,pp,pt,ph):
    try:
        C=sel.load_certificate(c,pc)
        need(C['resolved_task']['charge']==0,'Only neutral authenticated permanent-dipole trajectories are admitted','E_USAGE')
        W,Q=E.read(h,ph)
        iso=[q['isotope_mass_numbers'] for q in Q['mass_projections']]
        C,R,Z,T0,T,m=H.byteset(c,p,t,pc,pp,pt,iso)
        H.verify(C,Z,T,m,pc,pp,pt,Q)
        return C,R,Z,T0,T,W,Q
    except Error:raise
    except (ValueError,TypeError,KeyError,IndexError,ArithmeticError,RecursionError) as e:
        raise Error('E_INPUT','Malformed neutral permanent-dipole ancestry: '+str(e)) from None
def signed_sample(p,Q,cell,t):
    u=2.*(t-cell['t0'])/(cell['t1']-cell['t0'])-1.
    g=tr.membership(p,cell,u)
    need(min(g.values())>0,'Fresh permanent dipole cannot be joined to the identical authenticated harmonic branch')
    return g
def compute(C,Z,T,Q):
    X,R,U,B=H.floor_start(C,Z,T)
    init=dict(rhf_state=[0.]*12,cc_state=[0.]*90)
    org=tr.localize(B,np.array(C['original_geometry_bohr']),init)
    need(tr.old._same(org,C['original_trajectory_landmark']),'Original selected electronic reference fails exact localization','E_INPUT')
    M=tr.model(B,X,X,T['fresh_point'])
    P=M.cell(0.,0.)
    need(P is not None and tr.old._same(tr.compact(P),T['fresh_point']),
         'Permanent dipole is not at the exact original terminal chart','E_INPUT')
    a=dict(geometry_bohr=X.tolist(),point=tr.compact(P),field=F.field_derivative(M,P,X))
    arms=[]
    for B0 in Q['full_chord_guarded_gradient_samples']:
        V=[]
        for w in B0['samples']:
            x=np.asarray(w['geometry_bohr']);s=w['parameter']
            K=tr.model(B,x,x,w['point'])
            L=K.cell(0.,0.)
            need(L is not None,'No fresh same-field optical localization at the exact archived point','E_NOCONV')
            p=tr.compact(L)
            m=signed_sample(p,w['point'],B0['rhf_ccsd_eom_cells'][w['cell_index']],s)
            V.append(dict(parameter=s,geometry_bohr=x.tolist(),point=p,field=F.field_derivative(K,L,x),
                linked_cell_membership=m,source_sample_point_sha256=tr.digest(w['point'])))
        arms.append(dict(direction_index=B0['direction_index'],sign=B0['sign'],samples=V))
    return a,arms
def field_check(f,p,g,X,sy):
    q=f['field_derivatives'];r=f['independent_origin_shift_field_derivatives']
    need(len(q)==len(r)==3 and f['charge']==0 and
         max(f['field_adjoint_Jacobian_residuals'])<1.e-9 and min(f['native_RHF_CC_response_min_singular_Ha'])>.001
         and f['native_CC_stationary_residual']<3.e-12 and f['spin_square_residual']<1.e-8
         and f['native_normalized_left_right']>.12 and f['native_eom_gap_on_spectral_neighbors_Ha']>.0005
         and f['AO_electric_position_origin_translation_residual_bohr']<2.e-10 and f['actual_MO_metric_residual']<1.e-10
         and abs(f['excited_total_energy_Ha']-g['excited_total_hartree'])<2.e-10
         and abs(f['native_eom_gap_from_CC_ground_Ha']-g['excitation_hartree'])<2.e-10
         and abs(f['native_eom_gap_from_CC_ground_Ha']-p['root_center'])<p['root_radius'],
         'Static electric property does not match stable same-state energy, nuclear geometry, RHF/CC pivots or EOM root')
    for z in q+r:
        need(all(tr.old._number(v) for v in z.values()) and 0.<=z['field_primal_linear_residual']<2.e-9 and
             abs(sum(z[k] for k in ('frozen_orbital_and_amplitude_projected_expectation_e_bohr','cc_amplitude_relaxation_e_bohr','orbital_relaxation_e_bohr'))
                 -z['permanent_dipole_e_bohr'])<2.e-10,'Field response decomposition lacks fully stationary orbital/CC contributions')
    k,l='permanent_dipole_e_bohr','forward_permanent_dipole_e_bohr'
    vec=lambda z,v:np.array([u[v] for u in z])
    err=mx(vec(q,k)-vec(q,l));orig=max(mx(vec(q,k)-vec(r,k)),mx(vec(q,l)-vec(r,l)))
    zn=np.array([{'H':1,'He':2,'Li':3,'Be':4}[i] for i in sy]);o=zn@X/zn.sum()
    need(np.array_equal(vec(q,k),f[k]) and err==f['forward_adjoint_max_abs_e_bohr']<2.e-9 and
         orig==f['neutral_origin_covariance_max_e_bohr']<3.e-9 and mx(o-np.asarray(f['central_origin_bohr']))<2.e-12
         and mx(o+F.V_SHIFT-np.asarray(f['checked_distinct_origin_bohr']))<2.e-12,
         'Central/shifted neutral static dipole or independent linear response mismatch')

def complete_dipole_jacobian(X,mu,U,R,directions):
    # Covariant vector, not rotation-invariant scalar. At a neutral point
    # Dmu[t]=0 and Dmu[A(X-origin)]=A mu. The latter need not vanish.
    T,_=cur.rigid_generators(X,np.zeros_like(X))
    right=np.column_stack((np.zeros((3,3)),np.cross(np.eye(3),mu).T))
    mix=np.linalg.lstsq(T,R,rcond=None)[0]
    K=right@mix
    J=U.shape[1]
    need(J==3 and directions.shape==(3,3),'Need three independent Cartesian dipole directions','E_COMPUTE')
    full=directions.T@U.T+K@R.T
    em=mx(T@mix-R);tr_err=mx(full@T[:,:3]);rot=mx(full@T[:,3:]-right[:,3:])
    need(em<1.e-11 and max(tr_err,rot)<3.e-10,'Resolved neutral translation or lab-frame rotational field derivative is inconsistent')
    return full,dict(translation_null_e=tr_err,rotational_covariance_residual_e_bohr=rot,
        nonzero_rotational_rhs_max_e_bohr=mx(right[:,3:]),rigid_basis_reconstruction_residual=em,
        dipole_jacobian_on_orthonormal_laboratory_rigid_frame_e=K.tolist(),
        rotational_generator_derivative_e_bohr=right[:,3:].tolist())

def condense(Q,a,center):
    out=[]
    U=np.array(Q['unweighted_internal_frame'])
    for i in range(3):
        p,m=a[2*i:2*i+2]
        k='permanent_dipole_e_bohr'
        A=[(np.array(q['field'][k])-np.array(r['field'][k]))/(2*s*cur.H) for q,r,s in
           zip(p['samples'],m['samples'],cur.SAMPLES)]
        b=(4*A[0]-A[1])/3;d=(4*A[1]-A[2])/3
        error=mx(b-d)
        z=max(w['field']['forward_adjoint_max_abs_e_bohr'] for ar in (p,m) for w in ar['samples'])
        budget=max(FLOOR,4*error,4*z/(min(cur.SAMPLES)*cur.H))
        need(b.shape==(3,) and np.isfinite(b).all() and budget<MAX_ERROR,'Local mixed field–geometry response not resolved across nested signed steps')
        out.append(dict(direction_bohr=U[:,i].tolist(),signed_richardson_partial_mu_e=b.tolist(),
             two_adjacent_richardson_estimate_max_e=error,linear_response_residual_indicator_e=z,
             empirical_derivative_sensitivity_e=budget))
    X=np.asarray(center['geometry_bohr']);mu=np.asarray(center['field']['permanent_dipole_e_bohr'])
    R,U0=tr.internal_basis(X)
    need(np.array_equal(U,U0),'Cartesian tangent changed since original harmonic proof')
    d=np.array([v['signed_richardson_partial_mu_e'] for v in out])
    full,rigid=complete_dipole_jacobian(X,mu,U,R,d)
    M=[]
    for r in Q['mass_projections']:
        m0=np.array(r['projected_hessian_hartree_per_u_bohr2']);l,A=np.linalg.eigh(m0)
        need(min(np.diff(l))>4.*r['empirical_mass_weighted_spectral_sensitivity'],
             'Nearly degenerate local harmonic modes have no individual signed IR slope')
        Z0=np.array(r['unweighted_cartesian_directions_per_sqrt_u'])@A
        Z0=Z0*np.sign(Z0[np.argmax(abs(Z0),axis=0),np.arange(3)])[None,:]
        q=U.T@Z0
        mass=np.diag(np.repeat(r['neutral_atom_mass_u'],3))
        err=mx(Z0.T@mass@Z0-np.eye(3))
        need(err<2.e-12,'Isotope mode mass metric or motion scaling failed')
        modes=[]
        for j,w in enumerate(q.T):
            D=full@Z0[:,j]
            plain=w@d
            rotational=D-plain
            modes.append(dict(wavenumber_cm_minus1=r['modeled_harmonic_wavenumber_cm_minus1'][j],
                 direction_bohr_per_sqrt_u=Z0[:,j].reshape(3,3).tolist(),internal_weights=w.tolist(),
                 signed_dipole_slope_e_per_sqrt_u=D.tolist(),dipole_slope_norm_e_per_sqrt_u=float(np.linalg.norm(D)),
                 internal_only_dipole_slope_e_per_sqrt_u=plain.tolist(),
                 restored_lab_rotational_dipole_slope_e_per_sqrt_u=rotational.tolist(),
                 empirical_component_sensitivity_e_per_sqrt_u=float(abs(w)@np.array([v['empirical_derivative_sensitivity_e'] for v in out]))+3.e-9*float(np.linalg.norm(R.T@Z0[:,j]))))
        M.append(dict(isotope_mass_numbers=r['isotope_mass_numbers'],metric_error=err,mode_dipole_slopes=modes))
    return out,M,dict(**rigid,cartesian_lab_dipole_jacobian_e=full.tolist())

def compose(C,Z,T,Q,pins,a,V):
    X=np.asarray(T['provenance']['final_geometry_bohr']);g=T['fresh_gradient'];sy=Z['ordered_atom_symbols']
    need(a['geometry_bohr']==X.tolist() and tr.old._same(a['point'],T['fresh_point']),
         'Fresh field center breaks exact terminal branch')
    field_check(a['field'],a['point'],g,X,sy)
    need(len(V)==6,'All six previously authenticated signed arms required')
    for B0,A in zip(Q['full_chord_guarded_gradient_samples'],V):
        need(A['direction_index']==B0['direction_index'] and A['sign']==B0['sign']
             and len(A['samples'])==len(B0['samples'])==3,'Field receipt omitted a complete signed branch')
        for q,s in zip(B0['samples'],A['samples']):
            C1=B0['rhf_ccsd_eom_cells'][q['cell_index']];g=s['point'];tr.check_point(g)
            need(s['geometry_bohr']==q['geometry_bohr'] and s['parameter']==q['parameter'] and
                 s['source_sample_point_sha256']==tr.digest(q['point']) and
                 s['linked_cell_membership']==signed_sample(g,q['point'],C1,q['parameter']),
                 'Permanent field derivative is not exactly bound to signed harmonic sample')
            field_check(s['field'],g,q['gradient'],np.asarray(q['geometry_bohr']),sy)
    D,M,rigid=condense(Q,V,a)
    return dict(ok=True,schema=SCHEMA,method=METHOD,field_convention=FIELD,limits=LIMITS,mass_mode_convention=MASS,
       source_sha256=fingerprint(),provenance=T['provenance'],
       input_pins=dict(zip(('original_selection','coherent_path','terminal','harmonic'),pins)),
       terminal_gradient_interval_hartree_per_bohr=T['final_norm_interval_hartree_per_bohr'],
       central_permanent_field=a,three_local_cartesian_dipole_derivatives=D,
       local_mass_weighted_IR_dipole_derivatives=M,source_signed_field_samples=V,lab_rotation_translation_dipole_completion=rigid,
       finite_nonzero_field_continuum_certified=False,experimental_spectrum=False,exact_equilibrium=False,
       reports_absolute_IR_intensity=False)
def verify(C,Z,T,Q,pins,q):
    try:
        r=compose(C,Z,T,Q,pins,q['central_permanent_field'],q['source_signed_field_samples'])
        need(tr.old._same(r,q),'Permanent dipole, field response, derivative or typed result changed','E_COMPUTE')
        return r
    except (Error,ValueError,TypeError,KeyError,IndexError,ArithmeticError,RecursionError) as exc:
        raise Error('E_COMPUTE','Invalid authenticated excited permanent-dipole result: '+str(exc)) from None
def worker(c,p,t,h,q,out):
    try:
        pins=json.loads(Path(q).read_bytes());C,_,Z,_,T,_,Q=read(c,p,t,h,*pins)
        a,V=compute(C,Z,T,Q);r=compose(C,Z,T,Q,pins,a,V)
    except ImportError:r=dict(ok=False,code='E_ENGINE_MISSING',message='Pinned permanent-dipole backend requires PySCF 2.15.1, numpy and scipy')
    except (Error,SPError,SparseCCError) as e:r=dict(ok=False,code=e.code,message=str(e))
    except (ValueError,ArithmeticError,RuntimeError,np.linalg.LinAlgError) as e:
        r=dict(ok=False,code='E_NOCONV',message='Local relaxed permanent dipole response did not qualify: '+str(e))
    Path(out).write_bytes(tr.old._canonical(r))
BOOT='import sys;sys.path.insert(0,sys.argv[1]);from molviz.eom_six_electron_sp_local_permanent_ir import worker;worker(*sys.argv[2:])'

def run(certificate,path,terminal,harmonic,*,certificate_sha256,path_sha256,terminal_sha256,harmonic_sha256,pyscf_python=None,timeout=480):
    pins=[certificate_sha256,path_sha256,terminal_sha256,harmonic_sha256]
    C,W,Z,V,T,M,Q=read(certificate,path,terminal,harmonic,*pins)
    need(type(timeout) is int and 5<=timeout<=900,'Permanent dipole timeout must be 5–900 s','E_USAGE')
    b=sys.executable if pyscf_python is None else os.fspath(pyscf_python)
    need(os.path.isabs(b) and Path(b).is_file(),'Use the absolute pinned same-root property backend','E_ENGINE_MISSING')
    with TemporaryDirectory(prefix='molviz-neutral-root-permanent-') as d:
        q=[Path(d)/f for f in ('selection','path','terminal','harmonic','request','result')]
        for p,v in zip(q,(tr.old._canonical(C),W,V,M,tr.old._canonical(pins))):p.write_bytes(v)
        env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',
                 PYTHONDONTWRITEBYTECODE='1',TMPDIR=d,PYSCF_TMPDIR=d)
        try:u=subprocess.run([b,'-I','-c',BOOT,str(Path(__file__).resolve().parents[1]),*map(str,q)],cwd=d,
                env=env,timeout=timeout,capture_output=True,stdin=subprocess.DEVNULL)
        except subprocess.TimeoutExpired:raise Error('E_TIMEOUT','No unchecked local permanent-dipole response returned on timeout') from None
        except (ValueError,OSError):raise Error('E_ENGINE_MISSING','Cannot start pinned field-response worker') from None
        g=q[-1];need(u.returncode==0 and g.is_file() and 0<g.stat().st_size<4*2**20,'Missing or excessive permanent-field worker receipt')
        try:r=json.loads(g.read_bytes(),object_pairs_hook=tr.old._pairs)
        except (ValueError,UnicodeError,RecursionError):raise Error('E_COMPUTE','Invalid neutral EOM field worker JSON') from None
    need(type(r) is dict and type(r.get('ok')) is bool,'Malformed permanent dipole result')
    if not r['ok']:raise Error(r['code'],r['message'])
    return verify(C,Z,T,Q,pins,r)
