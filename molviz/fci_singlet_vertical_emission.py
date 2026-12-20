"""Same-geometry vertical singlet FCI emission in the two-electron H/He model."""
from pathlib import Path
import hashlib,json,math
import numpy as np
from . import fci_singlet_plane as plane

SCHEMA='molviz.fci-singlet-vertical-emission/1'
Error=plane.Error
bad=plane.bad
stop=plane.stop
GAP_FLOOR=.001
DARK_NUMERICAL_TOL=1.e-8
def canonical(value):
    return json.dumps(value,sort_keys=True,allow_nan=False,separators=(',',':')).encode()
def sha(value):return hashlib.sha256(canonical(value)).hexdigest()
def payload(task):
    if type(task) is not dict or set(task)!={'schema','lower_singlet_ordinal','source'} or task['schema']!=SCHEMA:
        bad('Expected vertical FCI emission schema, lower ordinal and a geometry source')
    if type(task['lower_singlet_ordinal']) is not int or not 1<=task['lower_singlet_ordinal']<=5:
        bad('Lower singlet ordinal must be 1..5')
    s=task['source']
    if type(s) is not dict or 'mode' not in s or type(s['mode']) is not str:
        bad('Specify explicit geometry, fixed-angle-optimize, or angle-free-optimize')
    mode=s['mode']
    if mode=='coordinates':
        if set(s)!={'mode','symbols','charge','upper_singlet_ordinal','coordinates_bohr'}:
            bad('Explicit geometry specification requires symbols, charge, upper ordinal and bohr coordinates, not a stale receipt')
        geometry=s['coordinates_bohr'];symbols=s['symbols'];charge=s['charge'];up=s['upper_singlet_ordinal']
        provenance={'mode':mode,'optimized_endpoint_recomputed':False,'input_sha256':sha(s)}
    elif mode in ('fixed-angle-optimize','angle-free-optimize'):
        if set(s)!={'mode','task'} or type(s['task']) is not dict:
            bad('Linked mode requires the original optimizer task mapping, not a provided result or path')
        raw=s['task'];expected=plane.SCHEMA
        if mode=='angle-free-optimize':
            from . import fci_singlet_triatomic as tri
            expected=tri.SCHEMA
        if raw.get('schema')!=expected:bad('Optimizer task schema does not match the requested linked mode')
        up=raw.get('singlet_ordinal')
        if type(up) is not int or not task['lower_singlet_ordinal']<up<=6:
            bad('A strict lower-energy ordinal must precede a valid excited upper ordinal')
        verified=(plane.run(raw) if mode=='fixed-angle-optimize' else tri.run(raw))
        geometry=verified['final_coordinates_bohr'];symbols=verified['symbols'];charge=verified['charge']
        provenance={'mode':mode,'optimized_endpoint_recomputed':True,'original_optimizer_task_sha256':sha(raw),
           'recomputed_optimizer_result_sha256':sha(verified),'optimizer_result':verified}
    else:bad('Unknown mode; no unsupported external geometry receipt is trusted')
    lo=task['lower_singlet_ordinal']
    if type(up) is not int or not lo<up<=6:
        bad('A strict lower-energy ordinal must precede a valid excited upper ordinal')
    if type(symbols) is not list or len(symbols)!=3 or any(type(a) is not str or a not in ('H','He') for a in symbols):
        bad('Exactly three H/He nuclei are required for this FCI emission model')
    Z=np.array([1+(a=='He') for a in symbols])
    if type(charge) is not int or charge!=int(np.sum(Z))-2:bad('This FCI emission model requires precisely two electrons')
    xyz=plane.matrix(geometry,(3,3))
    if np.max(abs(xyz))>1.e3:bad('Cartesian positions exceed the numerical input domain')
    r=xyz[1:]-xyz[0]; length=np.linalg.norm(xyz[[0,0,1]]-xyz[[1,2,2]],axis=1)
    if min(length)<.65 or max(length)>14.:
        bad('Internuclear distances outside supported [0.65,14] bohr domain')
    if np.linalg.norm(np.cross(r[0],r[1]))/np.prod(length[:2])<.08:
        bad('Requires a noncollinear triangle, away from the linear chart boundary')
    return xyz,symbols,Z,charge,lo,up,provenance
def dipole_operators(f,R):
    a,b=f.a,f.b
    squared=np.sum((R[a]-R[b])**2,axis=1)[:,None]
    s=f.ws*np.exp(-f.mu*squared)
    P=f.u[:,:,None]*R[a,None,:]+f.v[:,:,None]*R[b,None,:]
    q=np.einsum('lp,lpx->xl',s,P)
    o=s.sum(axis=1)[f.qid]
    q=q[:,f.qid];T=f.T
    # Physical dipole -r for each electron. Nuclear c-number contributes
    # exactly zero to a matrix element between the orthogonal singlets.
    return np.array([-T@(np.kron(q[k],o)+np.kron(o,q[k]))@T.T for k in range(3)])
def moments(xyz,Z,lo,up):
    try:from scipy.linalg import eigh
    except ImportError:raise Error('E_ENGINE_MISSING','Vertical electron-correlation and units need the optional SciPy backend') from None
    origin=(Z@xyz)/Z.sum()
    R=xyz-origin
    f=plane.Surface(Z)
    A,B=f.ints(R,None)
    if np.linalg.eigvalsh(B)[0]<1.e-8:stop('Singlet AO product Gram matrix is too ill-conditioned')
    try:e,V=eigh(A,B,check_finite=True)
    except (ValueError,np.linalg.LinAlgError) as e:stop('Generalized electronic eigensolver: '+str(e))
    i=lo-1;j=up-1
    def closest(k):return float(min(abs(e[k]-np.delete(e,k))))
    gl,gu=closest(i),closest(j)
    if gl<=GAP_FLOOR or gu<=GAP_FLOOR:stop('Lower or upper ordinal is not an individually isolated singlet (gap at most 0.001 Ha)')
    ortho=np.linalg.norm(V.T@B@V-np.eye(6),np.inf)
    eigres=np.linalg.norm(V.T@A@V-np.diag(e),np.inf)
    if ortho>1.e-9 or eigres>1.e-9:stop('Unresolved generalized eigenstate orthogonality or residual')
    # Fixed numerical phase choice within a frame. It is deliberately not
    # considered a physical sign convention under rotations/permutations.
    p=V[:,i].copy();q=V[:,j].copy()
    for v in (p,q):v*=np.copysign(1.,v[np.argmax(abs(v))])
    ops=dipole_operators(f,R)
    d=np.array([float(p@op@q) for op in ops])
    ds=dipole_operators(f,R-[.39,-.24,.17])
    oe=max(abs(d-np.array([float(p@op@q) for op in ds])))
    if not np.isfinite(d).all() or oe>1.e-9:stop('Origin/orthogonality safeguard failed')
    N=f.enuc(R);de=float(e[j]-e[i])
    if not math.isfinite(de) or de<=0:stop('No positive emitted photon energy for this state pair')
    return dict(origin_bohr=origin.tolist(),electronic_only_transition_dipole_e_bohr=d.tolist(),lower_singlet_gap_hartree=gl,upper_singlet_gap_hartree=gu,
        electronic_hartree=[float(e[i]),float(e[j])],total_hartree=[float(e[i]+N),float(e[j]+N)],
        all_singlet_total_hartree=(e+N).tolist(),positive_emission_energy_hartree=de,origin_shift_crosscheck_max_abs_e_bohr=float(oe),
        eigenvector_metric_orthogonality_inf_error=float(ortho),generalized_eigenstate_residual_inf_hartree=float(eigres))
def units(de,d2):
    from scipy import constants as c
    Eh=c.physical_constants['Hartree energy'][0]
    a0=c.physical_constants['Bohr radius'][0]
    energy=de*Eh;omega=energy/c.hbar
    S=(c.elementary_charge*a0)**2*d2
    A=omega**3*S/(3*math.pi*c.epsilon_0*c.hbar*c.c**3)
    # Equivalent dimensionless check; tests independent Hartree/time/dipole conventions.
    alpha=c.physical_constants['fine-structure constant'][0]
    time=c.physical_constants['atomic unit of time'][0]
    Au=(4/3)*(alpha**3)*(de**3)*d2/time
    if not math.isfinite(A) or abs(A-Au)>max(1e-300,abs(A))*5.e-9:
        stop('Vacuum radiative rate unit conversion cross-check failed')
    return {'energy_eV':energy/c.elementary_charge,'vacuum_wavelength_nm':1.e9*c.h*c.c/energy,
            'vacuum_spontaneous_einstein_A_s_inverse':A,'atomic_si_rate_crosscheck_absolute_s_inverse':abs(A-Au)}
def run(task):
    if isinstance(task,(str,Path)):
        try:
            p=Path(task)
            if p.stat().st_size>131072:bad('Input too large')
            task=json.loads(p.read_text(encoding='utf-8'))
        except (OSError,UnicodeError,ValueError,RecursionError) as e:bad('Cannot read input: '+str(e))
    try:canonical(task)
    except (ValueError,TypeError,RecursionError) as e:bad('Invalid finite JSON task: '+str(e))
    xyz,sym,Z,charge,lo,up,origin=payload(task)
    M=moments(xyz,Z,lo,up);d=np.array(M['electronic_only_transition_dipole_e_bohr']);D=np.outer(d,d)
    d2=float(np.trace(D));resp=units(M['positive_emission_energy_hartree'],d2)
    return {'ok':True,'schema':SCHEMA,'method':'Nonrelativistic two-electron all-electron singlet FCI/STO-3G vertical electric-dipole line', 'symbols':sym,
        'charge':charge,'lower_singlet_ordinal':lo,'upper_singlet_ordinal':up,'transition_coordinates_bohr':xyz.tolist(),'geometry_source':origin,
        'transition_dipole_tensor_e2_bohr2':D.tolist(),'dipole_norm_e_bohr':math.sqrt(d2),'dipole_strength_e2_bohr2':d2,
        'numerically_below_dipole_threshold':math.sqrt(d2)<DARK_NUMERICAL_TOL,'numerical_dipole_threshold_e_bohr':DARK_NUMERICAL_TOL,
        'vector_phase_convention':'largest-magnitude symmetric AO-product coefficient of each singlet set positive; dyadic is phase invariant',
        'interpretation':'Same-geometry single isolated electronic line in vacuum, no vibrational, relaxation, environmental or multiplicity averaging',
        **M,**resp}
