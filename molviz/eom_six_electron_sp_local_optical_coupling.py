"""Root-authenticated numerical local Herzberg--Teller-type response coefficients."""
import json,os,subprocess,sys
from tempfile import TemporaryDirectory
from pathlib import Path
from importlib.resources import files
from hashlib import sha256
import numpy as np
from . import eom_six_electron_sp_stationary_terminal as E
from . import eom_six_electron_sp_local_harmonic as H
from . import eom_six_electron_sp_local_curvature as cur
from . import eom_six_electron_sp_optical as o
from . import eom_six_electron_sp_optical_transport as v
from . import eom_six_electron_sp_trajectory as tr
from .cartesian_sp_integrals import SPError
from .sparse_four_electron_cc import SparseCCError

Error=E.Error
need=E.need
SCHEMA='molviz.sparse-six-electron-sp-selected-local-optical-coupling/1'
METHOD='nonnormal EOM length-gauge transition response along all authenticated local vibrational directions'
SCOPE=('Same isolated six-electron seven-Cartesian-AO H/He/Li/Be STO-3G model, same tolerance-qualified nonlinear triatomic endpoint. '
       'Local numerical dipole/dyad/gap slopes only, not a normal-coordinate vibronic intensity, complete spectrum, exact equilibrium, or relaxed emission.')
GAUGE=('Both states independently transported with L(0)R(q)=L(q)R(0)>0 in the physical moving-AO cross-determinant metric; '
       'anchored magnitudes remain relative to the exact center biorthogonal reference. Dyad and its derivative invariant even without this gauge.')
GROUP='No vibrational phase correspondence across isotope sets; each local mode sign is largest-magnitude Cartesian component positive.'
MAXD=2.e-5

def input(c,p,t,f,pc,pp,pt,pf):
    raw,q=E.read(f,pf)
    labels=q['provenance']['ordered_atom_symbols']
    isotope=cur.mass_sets([x['isotope_mass_numbers'] for x in q['mass_projections']],labels)
    C,W,Z,V,T,m=H.byteset(c,p,t,pc,pp,pt,isotope)
    H.verify(C,Z,T,m,pc,pp,pt,q)
    return C,W,Z,V,T,m,raw,q
def safe_input(c,p,t,f,pc,pp,pt,pf):
    try:return input(c,p,t,f,pc,pp,pt,pf)
    except Error:raise
    except (TypeError,ValueError,KeyError,ArithmeticError,IndexError,RecursionError) as er:
        raise Error('E_INPUT','Malformed pinned local optical coupling ancestry: '+str(er)) from None
def fingerprint():
    d=files('molviz')
    return tr.digest(dict(harmonic=H.fingerprints(),members={n:sha256(d.joinpath(n+'.py').read_bytes()).hexdigest() for n in
          ('eom_six_electron_sp_local_optical_coupling','eom_six_electron_sp_optical_transport','eom_six_electron_sp_optical')}))
def mx(a):return float(np.max(abs(a)))
def classify_point(M,P,Q,cell,s,raw):
    q=tr.compact(P)
    if s is None:
        need(tr.old._same(q,Q),'Fresh optical origin does not reproduce the original exact terminal point','E_INPUT')
        return q,None
    k=2.*(s-cell['t0'])/(cell['t1']-cell['t0'])-1.
    link=tr.membership(q,cell,k)
    need(min(link.values())>0.,'New local point does not join the same whole harmonic displacement branch','E_NOCONV')
    # Fresh electronic localization may use a different solver seed. Both
    # boxes lie in the exact already authenticated fixed-point/root cell.
    # These extra comparisons are conservative diagnostics, not substitutes
    # for the strict common-cell membership.
    need(abs(raw['gap']-Q['gradient']['excitation_hartree'])<2.e-10
         and abs(raw['gap']+raw['ground_total_hartree']-Q['gradient']['excited_total_hartree'])<2.e-10,
         'Same-point optical energies did not identify the pinned sample')
    return q,link

def recover(C,Z,T,Q,pc,pp):
    x,R,U,B=H.floor_start(C,Z,T)
    init=dict(rhf_state=[0.]*12,cc_state=[0.]*90)
    org=tr.localize(B,np.array(C['original_geometry_bohr']),init)
    need(tr.old._same(org,C['original_trajectory_landmark']),'Original selected electronic reference does not reproduce','E_INPUT')
    A=tr.model(B,x,x,T['fresh_point']);P=A.cell(0.,0.)
    need(P is not None,'No fresh terminal optical localization','E_NOCONV')
    S=v.SpinSector(A.det)
    r,anchor=v.optical_point(A,P,x,A.molecule(x),S)
    po,li=classify_point(A,P,T['fresh_point'],None,None,r)
    g_valid(r,po,T['fresh_gradient'],x,Z['ordered_atom_symbols'])
    # Terminal join and original selected ancestry are checked by H.byteset/H.verify.
    a=dict(geometry_bohr=x.tolist(),fresh_point=po,optical_integral_evidence=r,
        reciprocal_transport=v.transport(anchor,anchor,S,r))
    out=[]
    for g in Q['full_chord_guarded_gradient_samples']:
        d=np.array(g['displacement_bohr'])
        # Fix both exact trajectory endpoint bytes and the archived affine
        # displacement from the accepted harmonic arm.
        Y=x+d
        M=tr.model(B,x,Y,T['fresh_point'])
        need(np.array_equal(M.delta,d),'Optical displacement arithmetic differs from the harmonic chart','E_INPUT')
        item=[]
        for p in g['samples']:
            s=p['parameter'];X=x+s*d;ce=g['rhf_ccsd_eom_cells'][p['cell_index']]
            # Seed only; the current stationary residual and proof are
            # independently recomputed before transporting an optical state.
            K=tr.model(B,X,X,p['point']);L=K.cell(0.,0.)
            need(L is not None and X.tolist()==p['geometry_bohr'],'Cannot re-localize exact signed harmonic sample','E_NOCONV')
            z,b=v.optical_point(K,L,X,K.molecule(X),S)
            x0,link=classify_point(K,L,p,ce,s,z)
            g_valid(z,x0,p['gradient'],X,Z['ordered_atom_symbols'])
            b1=v.transport(anchor,b,S,z)
            item.append(dict(parameter=s,geometry_bohr=X.tolist(),fresh_point=x0,stationary_cell_membership=link,
                  source_sample_point_sha256=tr.digest(p['point']),optical_integral_evidence=z,reciprocal_transport=b1))
        out.append(dict(direction_index=g['direction_index'],sign=g['sign'],sample_optical=item))
    return a,out

def g_valid(t,p,g,X,sy):
    a=t['gap'];B=t['ground_total_hartree'];D=t['point_diagnostics']
    need(set(D)==set(o.DIAG)|o.OTHER_DIAG and all(tr.old._number(q) for q in D.values()) and
         all(0.<=D[k]<lim for k,lim in o.DIAG.items()) and D['projected_gap_matrix_min_singular_value_hartree']>.001
         and D['normalized_left_right']>.12 and .015<a and abs(a-p['root_center'])<p['root_radius']
         and abs(a-g['excitation_hartree'])<2.e-10 and abs(a+B-g['excited_total_hartree'])<2.e-10,
         'Optical stationary reference, Lambda, root, or origin-shift identity does not pass')
    zz=np.array([{'H':1,'He':2,'Li':3,'Be':4}[k] for k in sy])
    V=t['orbital_frame']
    need(tr.old._list(t['origin'],3) and mx(np.asarray(t['origin'])-zz@X/zz.sum())<1.e-12
         and type(V) is list and len(V)==7 and all(tr.old._list(u,7) for u in V)
         and 0<=D['ground_lambda_norm']<10. and abs(D['root_reference_component'])<10.,
         'Local optical origin, AO metric frame, or ground/excited normalization does not reproduce')
    n=o.raw_formula(t['moments'],t['dyad'],t['shifted_moments'])
    need(n==t['trace'] and o.contracted(a,n)[0]>=-o.RES,'Unresolved material signed optical contraction')
    return a
def t_valid(a,opt):
    q=np.array(a['aligned_moments'])
    w=a['ground_and_excited']
    need(len(w)==2 and q.shape==(2,3) and np.isfinite(q).all() and 0.<=a['symmetric_minors_opposite_direction_residual']<2.e-12
        and 0.<=a['reciprocal_negative_scale_test_residual_e_bohr']<2.e-12 and 0.<=a['transported_dyad_residual_e2_bohr2']<2.e-12,
        'Invalid carried reciprocal transition tensor')
    for v0 in w:
        x=v0['original_left_with_current_right'];y=v0['current_left_with_original_right']
        a0=v.scaling(x,y);z=[x*a0,y/a0]
        need(v0['reciprocal_right_scale']==a0 and v0['positive_balanced_cross_overlaps']==z and min(z)>.85
             and v0['actual_aligned_AO_cross_metric_min_singular_value']>.98,'Invalid positive balanced two-sided state uptake')
    need(np.array_equal(q,v.moments_from_scales(np.array(opt['moments']),w[0]['reciprocal_right_scale'],w[1]['reciprocal_right_scale']))
         and mx(np.outer(*q)-np.array(opt['dyad']))<2.e-12,'Transported signed moments lost their common physical dyad')
def diff(z):
    vals=[(z[2*i]-z[2*i+1])/(2*s*cur.H) for i,s in enumerate(cur.SAMPLES)]
    return (4*vals[0]-vals[1])/3,(4*vals[1]-vals[2])/3

def derivatives(a,arms,Q):
    U=np.array(Q['unweighted_internal_frame']);Y=np.array(a['reciprocal_transport']['aligned_moments'])
    D=np.array(a['optical_integral_evidence']['dyad']);gap=a['optical_integral_evidence']['gap']
    def channels(i,k):
        d=[j['sample_optical'] for j in arms[2*i:2*i+2]]
        if k=='m':return np.array([a['reciprocal_transport']['aligned_moments'] for it in zip(*d) for a in it])
        j='dyad' if k=='D' else 'gap'
        return np.array([a['optical_integral_evidence'][j] for it in zip(*d) for a in it])
    B=[];deltas=np.zeros(3)
    for i in range(3):
        f=[];err=[]
        for k in ('m','D','gap'):
            a1,a2=diff(channels(i,k));f.append(a1);err.append(mx(a1-a2))
        m,d,e=f
        exact=np.outer(m[0],Y[1])+np.outer(Y[0],m[1])
        chain=mx(d-exact)
        need(max(err)<MAXD and chain<MAXD,
             'Local optical signed derivative or independent dyad product rule changed across step sizes','E_NOCONV')
        deltas=np.maximum(deltas,np.array(err))
        fosc=2./3.*(float(e)*np.trace(D)+gap*np.trace(d))
        B.append(dict(internal_cartesian_dir=U[:,i].tolist(),dipole_derivative_e_aligned=m.tolist(),
           ordered_dyad_derivative_e2_bohr=d.tolist(),gap_slope_hartree_per_bohr=float(e),
           signed_oscillator_contraction_slope_per_bohr=float(fosc),empirical_adjacent_richardson_max=err,
           direct_vs_product_rule_dyad_slope_error_e2_bohr=chain))
    modes=[]
    for p in Q['mass_projections']:
        A=np.array(p['projected_hessian_hartree_per_u_bohr2'])
        l,V=np.linalg.eigh(A)
        er=p['empirical_mass_weighted_spectral_sensitivity'];L=np.asarray(p['unweighted_cartesian_directions_per_sqrt_u'])
        need(np.min(np.diff(l))>4*er,'Near-degenerate mass modes have no individual signed optical slope; refusing mode labels','E_NOCONV')
        M=L@V;sg=np.sign(M[np.argmax(abs(M),axis=0),np.arange(3)])
        M=M*sg[None,:]
        space=U.T@M
        v0=float(mx(M.T@np.diag(np.repeat(p['neutral_atom_mass_u'],3))@M-np.eye(3)))
        need(v0<2.e-12,'Mass-projected mode scaling or isotope ordering mismatched')
        result=[]
        for i,f in enumerate(p['modeled_harmonic_wavenumber_cm_minus1']):
            w=space[:,i]
            def value(k):return np.tensordot(w,np.asarray([p[k] for p in B]),axes=(0,0))
            result.append(dict(wavenumber_cm_minus1=f,unit_displacement_bohr_per_sqrt_u=M[:,i].reshape(3,3).tolist(),
                 internal_projection_weights=w.tolist(),aligned_dipole_slope_e_per_sqrt_u=value('dipole_derivative_e_aligned').tolist(),
                 gauge_invariant_ordered_dyad_slope_e2_bohr_per_sqrt_u=value('ordered_dyad_derivative_e2_bohr').tolist(),
                 optical_gap_slope_hartree_per_sqrt_u_bohr=float(value('gap_slope_hartree_per_bohr')),
                 signed_oscillator_contraction_slope_per_sqrt_u_bohr=float(value('signed_oscillator_contraction_slope_per_bohr'))))
        modes.append(dict(isotope_mass_numbers=p['isotope_mass_numbers'],mode_scaling_residual=v0,modes=result))
    return B,modes,deltas.tolist()

def compose(C,Z,T,Q,a,arms,pins):
    need(a['geometry_bohr']==T['provenance']['final_geometry_bohr'] and tr.old._same(a['fresh_point'],T['fresh_point']),
        'Optical central frame is not the exact positively tolerance-qualified endpoint','E_INPUT')
    X=np.array(a['geometry_bohr']);O0=a['optical_integral_evidence']
    g_valid(O0,a['fresh_point'],T['fresh_gradient'],X,Z['ordered_atom_symbols']);t_valid(a['reciprocal_transport'],O0)
    need(len(arms)==6,'Optical coupling needs all of the authenticated harmonic arms')
    for v0,w0 in zip(arms,Q['full_chord_guarded_gradient_samples']):
        S=v0['sample_optical'];V=w0['samples'];P=w0['rhf_ccsd_eom_cells']
        need(v0['direction_index']==w0['direction_index'] and v0['sign']==w0['sign'] and len(S)==len(V)==3,
             'Optical displacement receipt has missing signed nodes')
        for r0,q in zip(S,V):
            p0=r0['fresh_point'];g=r0['optical_integral_evidence'];tr.check_point(p0)
            s=q['parameter'];ce=P[q['cell_index']]
            l=2.*(s-ce['t0'])/(ce['t1']-ce['t0'])-1.;v1=tr.membership(p0,ce,l)
            need(r0['geometry_bohr']==q['geometry_bohr'] and r0['parameter']==s and r0['stationary_cell_membership']==v1
                 and min(v1.values())>0. and r0['source_sample_point_sha256']==tr.digest(q['point']),
                 'Optical response was not evaluated on an authenticated signed harmonic displacement')
            g_valid(g,p0,q['gradient'],np.asarray(r0['geometry_bohr']),Z['ordered_atom_symbols']);t_valid(r0['reciprocal_transport'],g)
    U,M,R=derivatives(a,arms,Q)
    return dict(ok=True,schema=SCHEMA,method=METHOD,scope=SCOPE,reciprocal_gauge=GAUGE,mode_convention=GROUP,
        evidence_sha256=dict(zip(('selection','coherent_path','terminal','harmonic'),pins)),source_sha256=fingerprint(),
        provenance=T['provenance'],terminal_gradient_interval_hartree_per_bohr=T['final_norm_interval_hartree_per_bohr'],
        numerical_center_vertical_optical=a,fixed_internal_cartesian_derivatives=U,mass_weighted_mode_derivatives=M,
        adjacent_richardson_max_per_property=R,accepted_state_optical_samples=arms,
        experimental_intensity=False,emission_spectrum=False,exact_critical_geometry=False)

def worker(cp,pp,tp,hp,request,output):
    try:
        p,q,r,s=json.loads(Path(request).read_bytes());C,_,Z,_,T,_,_,Q=safe_input(cp,pp,tp,hp,p,q,r,s)
        a,b=recover(C,Z,T,Q,p,q);answer=compose(C,Z,T,Q,a,b,[p,q,r,s])
    except ImportError:answer=dict(ok=False,code='E_ENGINE_MISSING',message='Pinned optical displacement backend requires PySCF 2.15.1, numpy and scipy')
    except (Error,SPError,SparseCCError) as exc:answer=dict(ok=False,code=exc.code,message=str(exc))
    except (ValueError,ArithmeticError,RuntimeError,np.linalg.LinAlgError) as exc:
        answer=dict(ok=False,code='E_NOCONV',message='Authentic local optical slopes could not be reconstructed: '+str(exc))
    Path(output).write_bytes(tr.old._canonical(answer))
BOOT='import sys;sys.path.insert(0,sys.argv[1]);from molviz.eom_six_electron_sp_local_optical_coupling import worker;worker(*sys.argv[2:])'

def verify(C,Z,T,Q,pins,r):
    try:
        a=compose(C,Z,T,Q,r['numerical_center_vertical_optical'],r['accepted_state_optical_samples'],pins)
        need(tr.old._same(a,r),'Output optical slopes or exact gauge/provenance do not reproduce','E_COMPUTE')
        return a
    except (Error,TypeError,ValueError,KeyError,ArithmeticError,IndexError,RecursionError) as er:
        raise Error('E_COMPUTE','Invalid authenticated optical slope receipt: '+str(er)) from None

def run(certificate,path,terminal,harmonic,*,certificate_sha256,path_sha256,terminal_sha256,harmonic_sha256,pyscf_python=None,timeout=480):
    p,q,r,s=certificate_sha256,path_sha256,terminal_sha256,harmonic_sha256
    C,W,Z,V,T,_,M,Q=safe_input(certificate,path,terminal,harmonic,p,q,r,s)
    need(type(timeout) is int and 5<=timeout<=900,'Optical slope timeout must be 5–900 s','E_USAGE')
    b=sys.executable if pyscf_python is None else os.fspath(pyscf_python)
    need(os.path.isabs(b) and Path(b).is_file(),'Point to absolute pinned PySCF optical backend','E_ENGINE_MISSING')
    with TemporaryDirectory(prefix='molviz-same-root-local-coupling-') as td:
        a,c,d,e,f,g=[Path(td)/k for k in ('selection','path','terminal','harmonic','request','result')]
        for l,j in zip((a,c,d,e,f),(tr.old._canonical(C),W,V,M,tr.old._canonical([p,q,r,s]))):l.write_bytes(j)
        env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',
                 PYTHONDONTWRITEBYTECODE='1',TMPDIR=td,PYSCF_TMPDIR=td)
        try:
            u=subprocess.run([b,'-I','-c',BOOT,str(Path(__file__).resolve().parents[1]),str(a),str(c),str(d),str(e),str(f),str(g)],cwd=td,
                 env=env,timeout=timeout,capture_output=True,stdin=subprocess.DEVNULL)
        except subprocess.TimeoutExpired:raise Error('E_TIMEOUT','No unchecked optical slope returned after bounded timeout') from None
        except (ValueError,OSError):raise Error('E_ENGINE_MISSING','Cannot start pinned optical slope worker') from None
        need(u.returncode==0 and g.is_file() and 0<g.stat().st_size<4*2**20,'Missing optical derivative receipt')
        try:k=json.loads(g.read_bytes(),object_pairs_hook=tr.old._pairs)
        except (ValueError,UnicodeError,RecursionError):raise Error('E_COMPUTE','Invalid local optical derivative receipt JSON') from None
    need(type(k) is dict and type(k.get('ok')) is bool,'Malformed optical derivative response')
    if not k['ok']:raise Error(k['code'],k['message'])
    return verify(C,Z,T,Q,[p,q,r,s],k)
