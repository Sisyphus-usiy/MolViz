"""Same-upper-minimum electronic E1 sticks to complete S3 singlet eigenspaces."""
from itertools import permutations
from pathlib import Path
import json
import math
import numpy as np
from . import fci_singlet_triatomic as tri
from . import fci_singlet_vertical_emission as vert

SCHEMA = 'molviz.fci-relaxed-group-emission/1'
Error, bad, stop = tri.Error, tri.bad, tri.stop
MAX_BYTES = 500000
SYM_PROX = 2.e-6  # side-length eligibility, not root tolerance or a cluster definition
RADIAL_BRACKET = 2.e-5  # independent length fit, not an unequal-side projection allowance
GAP = .001
ATOL = 2.e-10
DARK = 1.e-8
GROUP_PASS = 1.e-9


def read(x):
    if isinstance(x, (str, Path)):
        try:
            p = Path(x)
            if p.stat().st_size > MAX_BYTES:
                bad('Emission task exceeds the input size limit')
            x = json.loads(p.read_text(encoding='utf-8'))
        except (ValueError, OSError, UnicodeError, RecursionError) as exc:
            bad('Cannot read finite emission task: '+str(exc))
    try:
        if len(vert.canonical(x)) > MAX_BYTES:
            bad('Emission task exceeds the input size limit')
    except (ValueError, TypeError, RecursionError) as exc:
        bad('Cannot canonicalize finite emission task: '+str(exc))
    if type(x) is not dict or set(x) != {'schema', 'source'} or x['schema'] != SCHEMA:
        bad('Expected a group emission source and the exact schema')
    return x


def load_source(source):
    if type(source) is not dict:
        bad('Specify original three-coordinate optimizer task, or exact task plus its pinned receipt')
    mode = source.get('mode')
    if mode == 'optimize':
        keys = {'mode', 'optimizer_task'}
    elif mode == 'replay-receipt':
        keys = {'mode', 'optimizer_task', 'optimizer_receipt', 'canonical_receipt_sha256'}
    else:
        bad('Explicit coordinates and constrained optimization are not relaxed group sources')
    if set(source) != keys:
        bad('Wrong group-emission source fields')
    t = source['optimizer_task']
    if type(t) is not dict or t.get('schema') != tri.SCHEMA:
        bad('Requires the exact angle-free three-coordinate optimizer schema')
    sym = t.get('symbols')
    if type(sym) is not list or len(sym) != 3 or sym[0] not in ('H','He') or any(s != sym[0] for s in sym):
        bad('Requires three identical H or He nuclei and two electrons; no grouping of accidental near degeneracies')
    if mode == 'replay-receipt':
        old, digest = source['optimizer_receipt'], source['canonical_receipt_sha256']
        if type(old) is not dict or type(digest) is not str or digest != vert.sha(old):
            bad('Canonical optimizer receipt SHA-256 mismatch')
    opt = tri.Optimize(t)
    accepted = opt.search()
    pin = vert.sha(accepted)
    if mode == 'replay-receipt' and vert.canonical(accepted) != vert.canonical(old):
        bad('Optimizer receipt differs from exact same-task scientific replay')
    return opt, accepted, pin


def _nmax(x):
    return float(np.max(np.abs(x)))


def relaxed_symmetric(opt, accepted):
    from scipy.optimize import brentq
    x = np.array(accepted['final_lengths_bohr'])
    mean = float(np.mean(x))
    if _nmax(x-mean) > SYM_PROX:
        stop('Relaxed upper geometry is not equilateral; not combining genuinely distinct final roots')
    # Independently locate the equilateral radial stationary root close to the
    # displacement-unconstrained optimizer point, then qualify all 3 directions.
    # S3 makes one scalar derivative sufficient for exact stationarity in the
    # ideal symmetric model; the numerical root still needs full-space checks.
    def length(a):
        return np.full(3, a)
    h = .00015
    def radial(a):
        return (opt.value(length(a+h))-opt.value(length(a-h)))/(2*h)
    s0, s1 = mean-RADIAL_BRACKET, mean+RADIAL_BRACKET
    for s in (s0-h,s1+h):
        if not opt.allowed(length(s)):
            stop('Symmetric radial stationarity witness reaches the geometry domain boundary')
    radial_cover = opt.interval(length(s0-h),length(s1+h))
    d0,d1 = radial(s0), radial(s1)
    if not d0 < -1.e-8 or not d1 > 1.e-8:
        stop('No checked negative-to-positive radial stationarity bracket near the relaxed point')
    side = float(brentq(radial,s0,s1,xtol=1.e-12,rtol=2.e-14))
    y = length(side)
    center = length(mean)
    snap = opt.interval(x,center)
    radial_join = opt.interval(center,y)
    bridge = min(snap,radial_join)
    if abs(side-mean) > RADIAL_BRACKET:
        stop('Equilateral stationary root would leave the original radial trust bracket')
    g0,H0 = opt.derivatives(y,tri.HSTEP[0])
    g1,H1 = opt.derivatives(y,tri.HSTEP[1])
    l0,l1 = np.linalg.eigvalsh(H0),np.linalg.eigvalsh(H1)
    if (_nmax(g0)>=4.e-7 or _nmax(g1)>6.e-7 or _nmax(g0-g1)>4.e-7
        or np.linalg.norm(H0-H1,np.inf)>1.e-4 or min(l0[0],l1[0])<.0005):
        stop('Equilateral point failed the existing unconstrained gradient and positive-curvature numerics')
    cert = {
        'status':'numerically_verified_local_upper_minimum_all_three_internal_coordinates',
        'not_formal_stationary_or_global_minimum_proof':True,
        'equilateral_family_exact_geometric_definition':['(0,0,0)','(s,0,0)','(s/2,s*sqrt(3)/2,0)'],
        'unequal_side_projection_max_bohr':_nmax(center-x),
        'radial_refinement_bohr':side-mean,
        'unconstrained_to_symmetric_max_side_change_bohr':_nmax(y-x),
        'unconstrained_to_symmetric_whole_chord_gap_lower_Ha':bridge,
        'radial_bracket_whole_chord_gap_lower_Ha':radial_cover,
        'radial_bracket_bohr':[s0,s1],
        'radial_bracket_numeric_gradient_Ha_per_Bohr':[d0,d1],
        'radial_derivative_difference_step_bohr':h,
        'equilateral_side_bohr':side,
        'all_three_internal_gradient_Ha_per_Bohr':g1.tolist(),
        'all_three_internal_Hessian_Ha_per_Bohr2':H1.tolist(),
        'all_three_internal_Hessian_eigenvalues_Ha_per_Bohr2':l1.tolist(),
        'all_three_dual_step_gradient_difference_Ha_per_Bohr':_nmax(g0-g1),
        'all_three_dual_step_Hessian_difference_inf_Ha_per_Bohr2':float(np.linalg.norm(H0-H1,np.inf)),
        'two_internal_difference_steps_bohr':list(tri.HSTEP),
        'total_upper_energy_Ha':opt.value(y),
        'endpoint_stencil_and_path_gap_lower_Ha':opt.lowest,
        'all_attested_subsegments_including_optimizer_and_new_stencils':opt.leaves,
        'roundoff_scope':accepted['whole_path']['precision'],
    }
    return side, cert


def electronic_groups(surface, X, i):
    from scipy.linalg import eigh
    from scipy import constants as C
    X = X - X.mean(axis=0)
    side = np.linalg.norm(X[tri.SIDES[:,0]]-X[tri.SIDES[:,1]],axis=1)
    if _nmax(side-np.mean(side)) > 2.e-13:
        stop('Non-equilateral geometry cannot use S3 final-group emission')
    if not all(int(z)==int(surface.z[0]) for z in surface.z):
        stop('S3 site operations would exchange unlike nuclei')
    A,B = surface.ints(X,None)
    e,V = eigh(A,B,check_finite=True)
    if np.linalg.eigvalsh(B)[0] < 1.e-8:
        stop('Singlet AO-product metric ill-conditioned')
    # AO products (aa) and (bc), b,c different from a, each transform as the
    # site permutation representation A1+E. Choose independent copies j=1,2.
    identity = np.eye(6)
    qid = surface.qid
    diag = identity[:,[qid[j,j] for j in range(3)]]
    opposite = identity[:,[qid[(j+1)%3,(j+2)%3] for j in range(3)]]
    U = np.array([[1,1,1],[1,-1,0],[1,1,-2]],dtype=float)
    U /= np.linalg.norm(U,axis=1)[:,None]
    Q = [np.column_stack((diag@r,opposite@r)) for r in U]
    W = np.hstack(Q)
    max_op = 0.
    Psum = np.zeros((6,6))
    for p in permutations(range(3)):
        P = identity[:,qid[np.array(p)[surface.a],np.array(p)[surface.b]]]
        Psum += P/6.
        max_op = max(max_op,_nmax(P.T@A@P-A),_nmax(P.T@B@P-B))
    def blocks(N):
        b = W.T@N@W
        allowed = np.zeros((6,6))
        allowed[:2,:2] = b[:2,:2]
        allowed[2:4,2:4] = allowed[4:6,4:6] = (b[2:4,2:4]+b[4:6,4:6])*.5
        return _nmax(b-allowed),allowed
    da,AA = blocks(A)
    db,BB = blocks(B)
    char_error = _nmax(Psum-Q[0]@Q[0].T)
    if max(max_op,da,db,char_error) > ATOL:
        stop('Hamiltonian/metric S3 projector and equivalent E blocks fail the exact-model symmetry check')
    roots=[]
    ia, va = eigh(AA[:2,:2],BB[:2,:2])
    ie, ve = eigh(AA[2:4,2:4],BB[2:4,2:4])
    for n in range(2):
        roots.append((float(ia[n]), 'A1_prime', (Q[0]@va[:,n])[:,None]))
        roots.append((float(ie[n]), 'E_prime', np.column_stack((Q[1]@ve[:,n],Q[2]@ve[:,n]))))
    roots.sort(key=lambda z:z[0])
    ranks=[int(Y.shape[1]) for _,_,Y in roots]
    ids=np.repeat(np.arange(4),ranks)
    a=np.array([z[0] for z in roots])
    sep=min(np.diff(a))
    F=np.hstack([Y for _,_,Y in roots])
    eerr=_nmax(e-a[ids])
    orth=_nmax(F.T@B@F-np.eye(6))
    residual=_nmax(A@F-(B@F)*a[ids])
    if sep <= GAP or max(orth,residual,eerr)>GROUP_PASS:
        stop('Some distinct S3 electronic levels are not individually resolvable as groups')
    j=ids[i]
    if ranks[j]!=1 or j==0:
        stop('Upper must be an excited isolated rank-one state; no incoherent upper multiplet averaging')
    u=roots[j][2][:,0]
    identity_overlap=abs(float(u@B@V[:,i]))
    if abs(1.-identity_overlap)>1.e-9:
        stop('Projected upper state is not the selected tracked electronic root')
    D = vert.dipole_operators(surface,X)
    shift = np.array([.31,-.27,.19])
    E = vert.dipole_operators(surface,X-shift)
    # Total dipole c-number for clamped nuclei included explicitly. Only the
    # off-diagonal block enters; charged origin law drops out by orthogonality.
    D+=np.einsum('a,ij->aij',surface.z@X,B)
    E+=np.einsum('a,ij->aij',surface.z@(X-shift),B)
    charge_law=_nmax(E-D+np.einsum('a,ij->aij',(int(sum(surface.z))-2)*shift,B))
    if charge_law > GROUP_PASS:
        stop('Physical total dipole fails the charged origin shift identity')
    groups=[]
    offset=0
    c72, s72 = math.cos(.72), math.sin(.72)
    U2=np.array([[c72,s72],[-s72,c72]])
    normal=np.cross(X[1]-X[0],X[2]-X[0]);normal/=np.linalg.norm(normal)
    for k,(eig,rep,L) in enumerate(roots[:j]):
        rank=ranks[k]
        dm = np.einsum('jp,ajk,k->ap',L,D,u)
        dm2 = np.einsum('jp,ajk,k->ap',L,E,u)
        dyad = dm@dm.T
        O = U2 if rank==2 else np.array([[-1.]])
        alt = np.einsum('jp,ajk,k->ap',L@O,D,-u)
        balance = _nmax(dyad-alt@alt.T)
        origin = _nmax(dm-dm2)
        normal_amp = _nmax(normal@dm)
        if max(balance,origin,normal_amp)>GROUP_PASS:
            stop('Final-group dipole gauge, origin or plane gate failed')
        osc = float(np.trace(dyad))
        if rep=='A1_prime' and math.sqrt(osc)>DARK:
            stop('Symmetry-forbidden A1-to-A1 electric dipole unexpectedly nonzero')
        # Nontrivial group is exactly isotropic in the molecular plane.
        if rep=='E_prime' and _nmax(dyad-osc*.5*(np.eye(3)-np.outer(normal,normal)))>GROUP_PASS:
            stop('Complete E doublet intensity fails threefold rotational covariance')
        de=float(a[j]-eig)
        if not de>GAP:
            stop('No strictly positive resolved selected group photon energy')
        eh=C.physical_constants['Hartree energy'][0]
        groups.append({
            'lower_singlet_ordinals':list(range(offset+1,offset+rank+1)),
            'lower_spatial_electronic_irrep':rep,'lower_rank':rank,'upper_rank':1,
            'lower_electronic_spin_S':0,'upper_electronic_spin_S':0,
            'analytic_degeneracy_from_S3_not_energy_tolerance':rank>1,
            'photon_gap_Ha':de,'photon_energy_eV':de*eh/C.elementary_charge,
            'vacuum_wavelength_nm':1.e9*C.h*C.c/(de*eh),
            'dipole_dyadic_e2_Bohr2':dyad.tolist(),
            'trace_dipole_strength_e2_Bohr2':osc,
            'electric_dipole_dark_at_model_tolerance':math.sqrt(osc)<=DARK,
            'rank_rotation_dyadic_error_e2_Bohr2':balance,
            'off_diagonal_origin_shift_error_e_Bohr':origin,
            'out_of_plane_amplitude_e_Bohr':normal_amp,
        })
        offset+=rank
    return {
        'upper_spatial_electronic_irrep':roots[j][1],'upper_electronic_rank':1,'upper_singlet_ordinal':i+1,
        'total_upper_Ha':float(a[j]+surface.enuc(X)),'selected_upper_metric_overlap_with_native_full_eigenvector':identity_overlap,
        'minimum_distinct_level_clearance_Ha':float(sep),
        'native_full_singlet_energy_match_max_Ha':eerr,
        'six_state_cartesian_symmetry_operation_max_A_B_delta':max_op,
        'S3_A1_projector_group_average_error':char_error,
        'S3_metric_and_Hamiltonian_Schur_block_error':max(da,db),
        'full_singlet_orthogonality_max':orth,
        'full_singlet_generalized_eigen_residual_max':residual,
        'total_dipole_charged_origin_law_max_e_Bohr':charge_law,
        'dipole_dark_tolerance_e_Bohr':DARK,
        'lines':groups,
    }


def run(task):
    t=read(task)
    opt, accepted, pin=load_source(t['source'])
    side, qualification=relaxed_symmetric(opt,accepted)
    # Exactly equilateral in the real model. Keep local arithmetic, then
    # contract the final sample in the input frame without origin amplification.
    local=tri.Optimize.cart(np.full(3,side))@opt.frame
    result=electronic_groups(opt.eng,local,opt.i)
    if abs(result['total_upper_Ha']-qualification['total_upper_energy_Ha'])>GROUP_PASS:
        stop('Relaxed radial root does not match the resolved upper optical state')
    return {
        'ok':True,'schema':SCHEMA,'method':'two-electron homonuclear H/He singlet FCI/STO-3G',
        'symbols':opt.info['symbols'],'charge':opt.info['charge'],
        'source_mode':t['source']['mode'],'canonical_original_task_sha256':vert.sha(opt.info),
        'canonical_optimizer_receipt_sha256':pin,'recomputed_unconstrained_optimizer':accepted,
        'qualification':qualification,'observation_coordinates_bohr':(local+opt.origin).tolist(),
        'output_scope':'single prepared rank-one upper electronic root at its numerically relaxed geometry; grouped vertical E1 sticks',
        'not':'not an adiabatic 0-0 gap, lower surface optimization, lifetime, vibronic spectrum, or experimental prediction',
        'group_strength_definition':'sum of squared length-gauge Cartesian transition amplitudes over the lower spectral subspace; no division by lower rank',
        'group_rank_definition':'number of spatial electronic states in the S3 irreducible eigenspace, all with total electronic spin S=0; not spin multiplicity',
        **result,
    }
