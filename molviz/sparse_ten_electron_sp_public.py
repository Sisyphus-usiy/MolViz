"""Guarded fixed-geometry Linux EOM-EE-CCSD: 10 all-electron electrons / 7 Cartesian s/p AOs."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json,os,subprocess,sys
import numpy as np
from . import eom_cartesian as old
from .cartesian_sp_integrals import SPError
from .eom_four_electron_segment import Error
from .eom_sparse_sp_triatomic_model import internal_basis
from .sparse_four_electron_cc import SparseCCError

INPUT='molviz.sparse-ten-electron-sp-eom-nuclear/1'
RESULT='molviz.sparse-ten-electron-sp-eom-nuclear-result/1'
METHOD=old.METHOD
Z={s:i for i,s in enumerate(('', 'H','He','Li','Be','B','C','N','O','F')) if i}
SCHEMA={'schema','method','basis','charge','multiplicity','singlet_rank','atoms'}
SHAPE=dict(all_electrons=10,occupied_orbitals=5,virtual_orbitals=2,Cartesian_AOs=7,
           Ms0_determinants=441,singlet_SD=65,independent_RHF_response=10,excitation_degree=4,
           Cartesian_nuclear=9,rigid=6,internal=3)
SCOPE=('At a single admitted nonlinear triatomic geometry: all-electron 10e/7 real Cartesian s/p AOs, '
       'singlet EOM-EE-CCSD/STO-3G and numerical evaluation of its analytic Cartesian total-energy gradient '
       'with coupled stationary RHF and CCSD response, isolated simple real positive singlet. '
       'No nuclear step, optimization, continuum in nuclear geometry, exact rounding theorem, intensity, spectrum or Windows support.')
def need(ok,m,c='E_USAGE'):
    if not ok:raise Error(c,m)

def xyz(t):return np.array([a['xyz_bohr'] for a in t['atoms']])
def submit(t):
    if isinstance(t,(str,os.PathLike)):
        try:t=old._read(t)
        except (OSError,UnicodeError,ValueError,RecursionError):raise Error('E_INPUT','Cannot decode strict ten-electron point request') from None
    need(sys.platform.startswith('linux') and type(t) is dict and set(t)==SCHEMA and t['schema']==INPUT and t['method']==METHOD
         and t['basis']=='STO-3G' and type(t['charge']) is int and -2<=t['charge']<=2 and type(t['multiplicity']) is int
         and t['multiplicity']==1 and type(t['singlet_rank']) is int and 1<=t['singlet_rank']<=65,
         'Expected Linux 10e/7-AO EOM-EE-CCSD/STO-3G, explicitly selected singlet rank 1–65, charge −2 to +2')
    need(type(t['atoms']) is list and len(t['atoms'])==3,'Exactly three bounded nonlinear centers required')
    A=[]
    for a in t['atoms']:
        need(type(a) is dict and set(a)=={'symbol','xyz_bohr'} and type(a['symbol']) is str
             and a['symbol'] in Z and old._list(a['xyz_bohr'],3) and max(abs(x) for x in a['xyz_bohr'])<50.,
             'Use finite labeled H–F all-electron Bohr coordinates and a supported s/p basis')
        A.append(dict(symbol=a['symbol'],xyz_bohr=list(map(float,a['xyz_bohr']))))
    z=[Z[a['symbol']] for a in A]
    need(sum(z)-t['charge']==10 and sum(1 if i<=2 else 5 for i in z)==7,'Require ten electrons and seven Cartesian s/p orbitals without frozen core')
    t=dict(t,atoms=A)
    x=xyz(t);internal_basis(x)
    return t

def calculate(t):
    from .eom_ten_electron_sp_point import Point
    P=Point([a['symbol'] for a in t['atoms']],t['charge'],xyz(t),t['singlet_rank'])
    c=P.certify()
    f=P.gradient()
    return dict(ok=True,schema=RESULT,scope=SCOPE,request=t,request_sha256=old._digest(t),
        coordinates_bohr=xyz(t).tolist(),selected_singlet_rank=t['singlet_rank'],
        held_fixed_reference_frame=P.C0.tolist(),reference_RHF_gap_hartree=P.reference_gap,
        local_branch_admission=c,analytic_excited_total_cartesian_response=f)

def validate(t,v):
    def require(c,s):need(c,s,'E_COMPUTE')
    def finite(w):
        if type(w) is dict:return all(finite(x) for x in w.values())
        if type(w) is list:return all(finite(x) for x in w)
        return type(w) in (bool,str) or old._number(w)
    try:
        require(type(v) is dict and finite(v) and v['ok'] is True and v['schema']==RESULT and v['scope']==SCOPE
             and old._same(t,v['request']) and v['request_sha256']==old._digest(t) and v['coordinates_bohr']==xyz(t).tolist()
             and v['selected_singlet_rank']==t['singlet_rank'] and len(v['held_fixed_reference_frame'])==7
             and all(old._list(w,7) for w in v['held_fixed_reference_frame']) and v['reference_RHF_gap_hartree']>.015,
             'The native receipt does not match the exact ten-electron requested geometry/rank')
        c=v['local_branch_admission'];f=v['analytic_excited_total_cartesian_response'];r=c['restricted_singlet']
        for D in ('rhf','ccsd'):
            U=c[D]
            require(0.<=U['q']<.85 and 0.<U['eta'] and 0.<U['radius']<=(.023 if D=='rhf' else .055)
                 and U['eta']+U['q']*U['radius']<U['radius'],'Missing independent RHF or RCCSD local contraction')
        require(c['aufbau_lower_hartree']>.015 and min(c['real_collinear_RHF_hessian_lower'],c['imaginary_collinear_RHF_hessian_lower'])>.025
             and r['norm_invariant_schur'] is True and r['neumann_margin']>0. and r['rouche_margin']>0.
             and c['excited_total_hartree_radius']>2.e-12 and r['radius']>0. and r['center']-r['radius']>.015 and
             r['exclusion_radius']-r['radius']==r['separated_by'] and r['separated_by']>.0005 and r['normalized_left_right_lower']>=.12
             and abs(f['numerical_excited_total_energy_hartree']-c['excited_total_hartree_center'])<c['excited_total_hartree_radius']
             and abs(f['numerical_excitation_energy_hartree']-r['center'])<r['radius'],
             'Invalid positive isolated stationary-point EOM branch enclosure')
        shape=f['shape'];A,B=[np.array(f[k],dtype=float) for k in ('cartesian_gradient_hartree_per_bohr','forward_cartesian_gradient_hartree_per_bohr')]
        R,_=internal_basis(xyz(t))
        st=f['numerical_state_and_adjoint_residuals'];p=f['actual_excitation_power_maxima']
        require(all(shape[k]==j for k,j in SHAPE.items()) and 0<shape['signed_excitation_slots']<441**2 and 0<shape['Hamiltonian_slots']<=441**2
             and A.shape==B.shape==(3,3) and np.isfinite(A).all() and np.isfinite(B).all()
             and f['exact_total_gradient_includes_nuclear_repulsion'] is True and
             float(np.max(abs(A-B)))==f['native_signed_gradient_agreement_hartree_per_bohr']<3.e-8
             and float(np.max(abs(R.T@A.ravel())))==f['native_rigid_gradient_max_hartree_per_bohr']<3.e-8
             and f['shortest_CCSD_Jacobian_singular_value']>1.e-3 and
             set(st)=={'rhf_adjoint','ccsd_adjoint','rhf_forward','ccsd_forward'} and all(0.<=z<2.e-9 for z in st.values())
             and .12<f['native_root_normalized_LdotR']<=1.+1.e-14 and f['native_root_neighbor_separation_hartree']>.0005
             and 0.<=f['native_singlet_spin_square_residual']<1.e-8 and 0.<=f['native_converged_singlet_SD_residual_hartree']<3.e-12
             and p[0]==1. and len(p)==6 and min(p)>=0. and p[-1]==0.
             and old._list(f['included_RHF_response_components'],9) and old._list(f['included_CCSD_amplitude_response_components'],9)
             and f['omitted_higher_excitation_residual_hartree']>=0.,
             'Unverified full analytic gradient, true spin-singlet, count-derived truncation or coupled response')
        return v
    except (TypeError,KeyError,IndexError,ArithmeticError,ValueError) as e:
        raise Error('E_COMPUTE','Malformed or incomplete ten-electron local receiver proof: '+str(e)) from None

def worker(src,out):
    try:v=calculate(submit(src))
    except ImportError:v=dict(ok=False,code='E_ENGINE_MISSING',message='Pinned PySCF 2.15.1, NumPy and SciPy are required in the offline worker')
    except (Error,SPError,SparseCCError) as e:v=dict(ok=False,code=e.code,message=str(e))
    except (ValueError,ArithmeticError,RuntimeError) as e:v=dict(ok=False,code='E_NOCONV',message='Ten-electron local numerical gate failed: '+str(e))
    Path(out).write_bytes(old._canonical(v))

BOOT='import sys;sys.path.insert(0,sys.argv[1]);from molviz.sparse_ten_electron_sp_public import worker;worker(*sys.argv[2:])'
def run(t,*,pyscf_python=None,timeout=100):
    t=submit(t)
    need(type(timeout) is int and 5<=timeout<=750,'Use an integer 5–750 second backend timeout')
    back=os.fspath(pyscf_python) if pyscf_python is not None else sys.executable
    need(os.path.isabs(back) and Path(back).is_file(),'An absolute path to the pinned PySCF backend is required','E_ENGINE_MISSING')
    with TemporaryDirectory(prefix='molviz-ten-eom-sp-point-') as tmp:
        A,B=[Path(tmp)/n for n in ('in.json','out.json')]
        A.write_bytes(old._canonical(t))
        env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',
                 PYTHONDONTWRITEBYTECODE='1',TMPDIR=tmp,PYSCF_TMPDIR=tmp)
        try:p=subprocess.run([back,'-I','-c',BOOT,str(Path(__file__).resolve().parents[1]),str(A),str(B)],cwd=tmp,env=env,
                             stdin=subprocess.DEVNULL,capture_output=True,timeout=timeout)
        except subprocess.TimeoutExpired:raise Error('E_TIMEOUT','No verified ten-electron result within worker timeout') from None
        except (OSError,ValueError):raise Error('E_ENGINE_MISSING','Pinned offline tenant backend executable unavailable') from None
        need(p.returncode==0 and B.is_file() and 0<B.stat().st_size<=2**22,'Native worker did not produce a bounded ten-electron receipt','E_COMPUTE')
        try:q=json.loads(B.read_bytes(),object_pairs_hook=old._pairs)
        except (ValueError,UnicodeError,RecursionError):raise Error('E_COMPUTE','Cannot parse strict ten-electron receipt') from None
        if type(q) is dict and set(q)=={'ok','code','message'} and q['ok'] is False and type(q['code']) is type(q['message']) is str:
            raise Error(q['code'],q['message'])
        return validate(t,q)
