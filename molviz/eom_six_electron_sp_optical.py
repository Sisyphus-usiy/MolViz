"""P-determinant EOM-EE-CCSD optical readout in an authenticated carried geometry."""
import math
import numpy as np
from . import eom_six_electron_sp_trajectory as tr
from . import eom_six_electron_sp_selection as sel
from .eom_six_electron_path_core import expo
from .eom_four_electron_adjoint import differentiate_metric,nuclear
from .eom_four_electron_interval import B
from .cartesian_sp_integrals import Pair

ELECTRON_VOLT = 1.602176634e-19  # J, exact SI
H_PLANCK = 6.62607015e-34        # J s, exact SI
C_LIGHT = 299792458.           # m/s, exact SI
HARTREE_JOULE = 4.3597447222060e-18 # 2022 CODATA rounded
HA_EV=HARTREE_JOULE/ELECTRON_VOLT
HC_EV_NM=H_PLANCK*C_LIGHT/ELECTRON_VOLT*1.e9
ORIGIN_SHIFT=np.array([.271,-.637,.123])
RES=1.e-12
def mx(z):
    return float(np.max(abs(z)))
def needed(v,s,code='E_NOCONV'):
    tr.need(v,s,code)

def ao_position(gauss,x,origin):
    """Independent signed Cartesian Gaussian recurrence for <chi | r - origin | chi>."""
    n=len(gauss.ao)
    out=np.empty((3,n,n));z=np.zeros_like(x)
    for i,u in enumerate(gauss.ao):
        for j in range(i+1):
            v=gauss.ao[j]; p=Pair(u,v,x,z,0.)
            S=p.overlap_j(p.lb)
            K=p.W*(np.pi/p.p)**1.5
            for a in range(3):
                b=list(p.lb);b[a]+=1
                Z=p.overlap_j(b)+S.scale(x[v.site,a]-origin[a])
                out[a,i,j]=out[a,j,i]=(p.rad*Z).integrate(K)[0]
    return out

def physical_vectors(G,W,P,root):
    """Projected zero/target eigenequations and their finite sparse determinant lifts."""
    J,w,l,r,d,h=W.pair(root);ell=l/d
    eta=G.drop(W.apply(G.e0,transpose=True))
    # The reference row is the inhomogeneous term of the ground-left equations.
    sigma=float(np.linalg.svd(J,compute_uv=False)[-1])
    needed(sigma>.001 and mx(J-P['J1'])<2.e-10 and mx(W.residual)<3.e-12,
           'Selected ground Lambda linear problem has not been resolved in its own stationary chart')
    la=np.linalg.solve(J.T,-eta)
    r0=float(-la@r)
    delta=float(abs(w*r0-eta@r))
    avg=max(mx(J@r-w*r),mx(J.T@ell-w*ell))
    v=[G.e0,G.e0+G.lift(la),r0*G.e0+G.lift(r),G.lift(ell)]
    A,B0,C,D=v
    bi=mx(np.array([[B0@A,B0@C],[D@A,D@C]])-np.eye(2))
    spin=max(mx(G.S2@z) for z in v)
    lares=mx(J.T@la+eta)
    needed(w>.015 and h>.0005 and abs(d)>.12 and max(delta,avg,bi,spin,lares)<1.e-9,
        'Lifted ground/excited right/left equations, singlet spin or projected dual normalization failed')
    return w,v,dict(ground_lambda_residual_hartree=lares,ground_lambda_norm=float(np.linalg.norm(la)),
        projected_gap_matrix_min_singular_value_hartree=sigma,root_reference_component=r0,
        root_reference_equation_residual_hartree=delta,normalized_left_right=float(abs(d)),
        projected_root_residual_hartree=avg,projected_biorthogonality_residual=bi,
        spin_square_residual=spin,ccsd_residual_hartree=mx(W.residual))

def optical(M,Q,x):
    P=Q['cell'];G=M.det;W=M.state(P);n=G.n
    gap,v,diag=physical_vectors(G,W,P,M.root)
    S=P['raw'][0][0]
    U,_=differentiate_metric(M.C0,B(S),B(np.zeros_like(S)),False)
    C=U.m@P['Q']
    ortho=mx(C.T@S@C-np.eye(n))
    needed(ortho<1.e-10,'Endpoint transported AO orthogonality failed')
    O=M.gauss.Z@x/np.sum(M.gauss.Z)
    a,b,c,d=v
    def lift(a,b,c,d):
        return [expo(W.T,a,1.),expo(W.T.T,b,-1.),expo(W.T,c,1.),expo(W.T.T,d,-1.)]
    a,b,c,d=lift(a,b,c,d)
    g0=np.zeros((n,n,n,n))
    def mom(A,nuc,bra=b,ket=c,exbra=d):
        terms=np.einsum('xpq,pi,qj->xij',A,C,C)
        V=[G.hamiltonian(Z,g0) for Z in terms]
        # Electronic electric dipole in e bohr plus nuclear scalar*I,
        # kept explicitly here even for an ion. Analytically scalar
        # contributions vanish because the two states are biorthogonal.
        return np.array([[float(-bra@(F@ket)+zn*(bra@ket)),float(-exbra@(F@a)+zn*(exbra@a))] for F,zn in zip(V,nuc)]).T
    A0=ao_position(M.gauss,x,O);A1=ao_position(M.gauss,x,O+ORIGIN_SHIFT)
    u=M.gauss.Z@(x-O);v=M.gauss.Z@(x-O-ORIGIN_SHIFT)
    convention=mx(A0-A1-ORIGIN_SHIFT[:,None,None]*S)
    aa=mom(A0,u);ab=mom(A1,v)
    charge_errors=max(abs(b@c),abs(d@a))
    ne_G=G.hamiltonian(np.eye(n),g0)
    number_errors=max(abs(b@(ne_G@c)),abs(d@(ne_G@a)))
    scale=-1.867
    sa=np.outer(*mom(A0,u,ket=scale*c,exbra=d/scale))
    q=np.outer(*aa)
    needed(convention<2.e-10 and charge_errors<2.e-10 and number_errors<2.e-10 and mx(aa-ab)<2.e-10
           and mx(q-sa)<2.e-12 and np.isfinite(aa).all(),
        'Transition charge, whole electric origin, or reciprocal normalization check failed')
    ground=W.energy+nuclear(x,M.gauss.Z)[0]
    return dict(gap=gap,ground_total_hartree=float(ground),moments=aa.tolist(),shifted_moments=ab.tolist(),
      dyad=q.tolist(),origin=O.tolist(),trace=float(np.trace(q)),orbital_frame=C.tolist(),
      point_diagnostics=dict(**diag,ao_metric_residual=ortho,ao_origin_shift_residual_bohr=convention,
          transition_overlap_residual=float(charge_errors),transition_electron_number_residual=float(number_errors),
          moment_origin_shift_residual_e_bohr=mx(aa-ab),reciprocal_scale_dyad_residual=mx(q-sa)))

import json,os,subprocess,sys
from pathlib import Path
from tempfile import TemporaryDirectory
from .eom_six_electron_sp_triatomic_model import SixSP
from .cartesian_sp_integrals import SPError
from .sparse_four_electron_cc import SparseCCError

Error=tr.Error
SCHEMA='molviz.sparse-six-electron-sp-selected-optical/1'
POLICY='Land at the last exact accepted node of the pinned selected EOM prefix; do not reselect by its initial energy window.'
ATOMS='same-geometry ground CCSD reference to the pinned excited singlet; conventional all-electron nonlinear three-site 6e/7 Cartesian STO-3G EOM-EE-CCSD'
PROPERTY='Length-gauge biorthogonal EOM state transition product, not CC linear-response residue or squared right dipole'
LIMITS=('One vertical electronic gap and signed transition product at a verified trajectory point. '
        'Not a minimum, relaxed emission, a spectrum, a rate, a lifetime, or an experimental intensity. '
        'Gap enclosure uses the inherited numerical binary64 proof with slack; dipoles are numerical values, not interval-certified intensities.')
REQ=('selection_certificate_sha256','selected_checkpoint_sha256')
DIAG={'ground_lambda_residual_hartree':1.e-9,
      'root_reference_equation_residual_hartree':1.e-9,'projected_root_residual_hartree':1.e-9,
      'projected_biorthogonality_residual':1.e-9,'spin_square_residual':1.e-9,'ccsd_residual_hartree':3.e-12,
      'ao_metric_residual':1.e-10,'ao_origin_shift_residual_bohr':2.e-10,
      'transition_overlap_residual':2.e-10,'transition_electron_number_residual':2.e-10,
      'moment_origin_shift_residual_e_bohr':2.e-10,'reciprocal_scale_dyad_residual':2.e-12}
OTHER_DIAG={'ground_lambda_norm','projected_gap_matrix_min_singular_value_hartree','root_reference_component','normalized_left_right'}

def request(c,q,pin_c,pin_q):
    R=sel.load_certificate(c,pin_c)
    C=sel.read_pinned(q,pin_q)
    # The selected runner permits a 0–2 accepted-step override; it does not
    # change the resolved problem fingerprint. Validate the full supported prefix.
    bound=tr.task(dict(R['resolved_task'],accepted_step_limit=2))
    I=sel.bind(C,R,pin_c,bound,'E_INPUT')
    needed(len(I['steps'])>0,'Selected optical readout requires a genuinely accepted geometry step, not the origin alone','E_USAGE')
    return R,C,I

def linkage(R,C,I,pin_c,pin_q):
    t=R['resolved_task'];A=I['nodes'][-1]
    return dict(selection_certificate_sha256=pin_c,selected_checkpoint_sha256=pin_q,
       inner_trajectory_sha256=C['inner_sha256'],original_chart_sha256=I['chart_sha256'],
       accepted_prefix_steps=len(I['steps']),landed_link_sha256=I['links_sha256'][-1],
       selected_initial_singlet_rank=t['singlet_rank'],initial_excitation_window_hartree=R['request'][sel.WINDOW],
       geometry_bohr=A['geometry_bohr'],ordered_atom_symbols=[q['symbol'] for q in t['atoms']],charge=t['charge'],
       remaining_projected_excited_gradient_norm_interval_hartree_per_bohr=A['projected_norm_interval'],
       selection_window_reapplied=False)

def raw_formula(moment,q,shifted):
    a,x,Q=[np.asarray(z) for z in (moment,shifted,q)]
    needed(a.shape==x.shape==(2,3) and Q.shape==(3,3) and np.isrealobj(a) and np.isrealobj(x)
       and np.isrealobj(Q) and all(np.isfinite(v).all() for v in (a,x,Q)) and max(mx(a),mx(x))<1.e3,
       'Invalid real signed optical directions or product')
    needed(mx(a-x)<DIAG['moment_origin_shift_residual_e_bohr'] and np.array_equal(Q,np.outer(*a)),
           'Optical dyad or independent-shift contraction mismatch')
    return float(np.trace(Q))

def contracted(gap,slope):
    # A substantially negative signed EOM residue cannot be replaced by a
    # squared right moment or advertised as physical strength.
    strength=(2./3.)*gap*slope
    needed(math.isfinite(strength) and strength>=-RES,
           'Material negative or nonfinite isotropic EOM transition contraction')
    return strength,(strength if strength>RES else None),('resolved' if strength>RES else 'below_signed_contraction_resolution')

def compose(R,C,I,pin_c,pin_q,o):
    A=I['nodes'][-1];P=A['point'];g=A['gradient'];D=o['point_diagnostics'];x=np.array(A['geometry_bohr'])
    exact=set(o)=={'gap','ground_total_hartree','moments','shifted_moments','dyad','origin','trace','orbital_frame','point_diagnostics'}
    needed(exact and type(D) is dict and set(D)==set(DIAG)|OTHER_DIAG
        and all(tr.old._number(q) for q in D.values()) and all(0.<=D[k]<v for k,v in DIAG.items())
        and .001<D['projected_gap_matrix_min_singular_value_hartree'] and .12<D['normalized_left_right']<=1.+1.e-14
        and abs(D['root_reference_component'])<10. and 0.<=D['ground_lambda_norm']<10.,
        'Missing or nonpassing finite optical stationary, Lambda, singlet, normalization or origin evidence')
    a,b=o['gap'],o['ground_total_hartree'];V=o['orbital_frame']
    lo=P['root_center']-P['root_radius']-sel.PAD;hi=P['root_center']+P['root_radius']+sel.PAD
    Z={'H':1,'He':2,'Li':3,'Be':4,'B':5,'C':6,'N':7,'O':8,'F':9,'Ne':10}
    zz=np.array([Z[k] for k in linkage(R,C,I,pin_c,pin_q)['ordered_atom_symbols']])
    needed(tr.old._number(a) and tr.old._number(b) and .015<lo<a<hi and abs(a-g['excitation_hartree'])<2.e-10
       and abs(a+b-g['excited_total_hartree'])<2.e-10 and abs(a-P['root_center'])<P['root_radius']
       and tr.old._list(o['origin'],3) and mx(zz@x/zz.sum()-o['origin'])<1.e-12
       and type(V) is list and len(V)==7 and all(tr.old._list(v,7) for v in V),
       'Optical point is not bound to the same verified vertical gap, geometry, origin and transported MO frame')
    s=raw_formula(o['moments'],o['dyad'],o['shifted_moments'])
    needed(s==o['trace'],'Signed optical trace is not the reported direction contraction')
    strength,f,state=contracted(a,s)
    return dict(ok=True,schema=SCHEMA,selection_policy=POLICY,transition_model=ATOMS,property_convention=PROPERTY,limits=LIMITS,
       provenance=linkage(R,C,I,pin_c,pin_q),vertical=dict(positive_deexcitation_energy_hartree=a,
          numerical_gap_enclosure_hartree=[lo,hi],ground_CCSD_total_hartree=b,excited_EOM_total_hartree=a+b,
          photon_energy_ev=a*HA_EV,photon_energy_enclosure_ev=[lo*HA_EV,hi*HA_EV],vacuum_wavelength_nm=HC_EV_NM/(a*HA_EV),
          vacuum_wavelength_enclosure_nm=[HC_EV_NM/(hi*HA_EV),HC_EV_NM/(lo*HA_EV)],hartree_to_ev=HA_EV,hc_ev_nm=HC_EV_NM),
       optical=dict(dipole_ground_excited_e_bohr=o['moments'][0],dipole_excited_ground_e_bohr=o['moments'][1],
          dipole_ground_excited_shifted_e_bohr=o['shifted_moments'][0],dipole_excited_ground_shifted_e_bohr=o['shifted_moments'][1],
          ordered_biorthogonal_dipole_dyad_e2_bohr2=o['dyad'],signed_isotropic_dipole_trace_e2_bohr2=s,
          signed_dimensionless_contraction=strength,comparable_upward_length_gauge_oscillator_strength=f,
          strength_resolution=RES,strength_status=state,length_gauge_origin_bohr=o['origin'],checked_origin_shift_bohr=ORIGIN_SHIFT.tolist(),
          ordered_directions_use_one_reciprocal_root_scale=True),
       point_diagnostics=D,numerical_transported_MO_frame_bohr_basis=o['orbital_frame'],native_contraction_evidence=o)

def calculate(R,C,I,pin_c,pin_q):
    t=R['resolved_task'];z=linkage(R,C,I,pin_c,pin_q);A=I['nodes'][-1]
    x=tr.public.geometry(t);G=SixSP(z['ordered_atom_symbols'],t['charge'],x,t['singlet_rank'])
    needed(tr.chart(G)==I['chart_sha256'] and tr.old._same(G.C0.tolist(),I['initial_mo_frame']),
        'Original native reference chart or its installed scientific source bytes differ; no readout by new root rank','E_INPUT')
    initial=dict(rhf_state=[0.]*12,cc_state=[0.]*90)
    origin=tr.localize(G,x,initial)
    needed(tr.old._same(origin,R['original_trajectory_landmark']),'Recomputed exact initial proof landmark differs','E_INPUT')
    y=np.array(A['geometry_bohr']);q=I['steps'][-1]['retained_shared_witnesses'][-1]
    landed=tr.localize(G,y,q)
    needed(tr.old._same(landed,A),'Recomputed addressed endpoint differs from the pinned stationary geometry/root/gradient chart','E_INPUT')
    M=tr.model(G,y,y,q);Q=M.cell(0.,0.)
    needed(Q is not None and tr.old._same(tr.compact(Q),A['point']),
           'Optical equations do not lie at the same recomputed selected endpoint')
    return compose(R,C,I,pin_c,pin_q,optical(M,Q,y))

def worker(cin,qin,pin_c,pin_q,out):
    try:r=calculate(*request(cin,qin,pin_c,pin_q),pin_c,pin_q)
    except ImportError:r=dict(ok=False,code='E_ENGINE_MISSING',message='Pinned optical backend needs PySCF 2.15.1, NumPy and SciPy')
    except (Error,SPError,SparseCCError) as e:r=dict(ok=False,code=e.code,message=str(e))
    except (ValueError,ArithmeticError,KeyError,TypeError,RuntimeError,np.linalg.LinAlgError) as e:
        r=dict(ok=False,code='E_NOCONV',message='Selected-state optical readout not established: '+str(e))
    Path(out).write_bytes(tr.old._canonical(r))
BOOT='import sys;sys.path.insert(0,sys.argv[1]);from molviz.eom_six_electron_sp_optical import worker;worker(*sys.argv[2:])'

def verify(R,C,I,pin_c,pin_q,r):
    try:
        expected=compose(R,C,I,pin_c,pin_q,r['native_contraction_evidence'])
        needed(tr.old._same(r,expected),'Claimed vertical gap, optical product, provenance, or receipt metadata mismatched the checked values','E_COMPUTE')
    except (Error,KeyError,TypeError,ValueError,ArithmeticError,RecursionError) as e:
        raise Error('E_COMPUTE','Malformed numerical EOM optical receipt: '+str(e)) from None
    return expected

def run(certificate,checkpoint,*,certificate_sha256,checkpoint_sha256,pyscf_python=None,timeout=90):
    R,C,I=request(certificate,checkpoint,certificate_sha256,checkpoint_sha256)
    needed(type(timeout) is int and 1<=timeout<=360,'Optical timeout must be 1–360 seconds','E_USAGE')
    back=os.fspath(pyscf_python) if pyscf_python is not None else sys.executable
    needed(os.path.isabs(back) and Path(back).is_file(),'Use the absolute pinned backend interpreter','E_ENGINE_MISSING')
    base=Path(__file__).resolve().parents[1]
    with TemporaryDirectory(prefix='molviz-selected-optical-') as d:
        # The verified canonical documents (not their mutable external paths)
        # are staged in the private worker dir and reauthenticated there.
        c,q,o=[Path(d)/p for p in ('selected.json','checkpoint.json','optical.json')]
        c.write_bytes(tr.old._canonical(R));q.write_bytes(tr.old._canonical(C))
        en=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',
             PYTHONDONTWRITEBYTECODE='1',TMPDIR=d,PYSCF_TMPDIR=d)
        try:p=subprocess.run([back,'-I','-c',BOOT,str(base),str(c),str(q),certificate_sha256,checkpoint_sha256,str(o)],cwd=d,
                              env=en,stdin=subprocess.DEVNULL,capture_output=True,timeout=timeout)
        except subprocess.TimeoutExpired:raise Error('E_TIMEOUT','Selected optical calculation timed out; no result published') from None
        except (OSError,ValueError):raise Error('E_ENGINE_MISSING','Pinned optical backend unavailable') from None
        needed(p.returncode==0 and o.is_file() and 0<o.stat().st_size<131072,'Missing or excessive selected optical worker result','E_COMPUTE')
        try:r=json.loads(o.read_bytes(),object_pairs_hook=tr.old._pairs)
        except (ValueError,UnicodeError,RecursionError):raise Error('E_COMPUTE','Invalid selected optical worker JSON') from None
    needed(type(r) is dict and type(r.get('ok')) is bool,'Malformed optical worker envelope','E_COMPUTE')
    if not r['ok']:
        needed(type(r.get('code')) is str and type(r.get('message')) is str,'Malformed optical error envelope','E_COMPUTE')
        raise Error(r['code'],r['message'])
    return verify(R,C,I,certificate_sha256,checkpoint_sha256,r)
