"""Guarded local all-electron six-electron noncollinear Cartesian s/p EOM-CCSD."""
import json, os, subprocess, sys
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from .eom_four_electron_segment import Error
from . import eom_cartesian as old
from .cartesian_sp_integrals import SPError
from .eom_six_electron_path_core import endpoint,SPAD
from .eom_six_electron_sp_triatomic_model import SixSP,internal_basis
from .eom_six_electron_sp_gradient import gradients
from . import eom_six_electron_sp_step as step
from .sparse_six_electron_trajectory import compact
from .sparse_four_electron_cc import SparseCCError

INPUT='molviz.sparse-six-electron-sp-eom-nuclear/1'
RESULT='molviz.sparse-six-electron-sp-eom-nuclear-result/1'
SCHEMA={'schema','method','basis','charge','multiplicity','singlet_rank','atoms','accepted_step_limit','max_cartesian_atom_step_bohr'}
Z={'H':1,'He':2,'Li':3,'Be':4}
SCOPE=('Zero or one guarded step, nonlinear three-center six-electron seven-Cartesian-AO STO-3G singlet EOM-EE-CCSD; '
       'all-electron; built-in s/px/py/pz integrals, no frozen core. No stationary minimum, full optimization or restart, '
       'other basis, p basis for a larger atom count, Windows or formally outward-rounded result.')
def need(ok,message,code='E_USAGE'):
    old._need(ok,message,code)

def geometry(t):
    return np.array([a['xyz_bohr'] for a in t['atoms']])

def task(v):
    if isinstance(v,(str,os.PathLike)):
        try:v=old._read(v)
        except (OSError,UnicodeError,ValueError,RecursionError):raise Error('E_INPUT','Cannot decode strict s/p six-electron input') from None
    need(sys.platform.startswith('linux') and type(v) is dict and set(v)==SCHEMA and v['schema']==INPUT
        and v['method']==old.METHOD and v['basis']=='STO-3G' and type(v['charge']) is int
        and type(v['multiplicity']) is int and v['multiplicity']==1
        and type(v['singlet_rank']) is int and 1<=v['singlet_rank']<=90,
        'Expected Linux nonlinear seven-AO all-electron singlet EOM-EE-CCSD/STO-3G point request')
    n=v['accepted_step_limit'];cap=v['max_cartesian_atom_step_bohr']
    need(type(n) is int and n in (0,1) and old._number(cap) and step.MIN<=cap<=step.MAX,
         'Use 0 or 1 explicitly requested steps and .002–.0025 Bohr maximum Cartesian atom displacement')
    A=v['atoms']
    need(type(A) is list and len(A)==3,'Exactly three bounded nonlinear centers required')
    out=[]
    for a in A:
        need(type(a) is dict and set(a)=={'symbol','xyz_bohr'} and type(a['symbol']) is str
             and a['symbol'] in Z and old._list(a['xyz_bohr'],3) and max(abs(x) for x in a['xyz_bohr'])<50.,
            'Use finite labeled H/He/Li/Be Bohr coordinates')
        out.append(dict(symbol=a['symbol'],xyz_bohr=list(map(float,a['xyz_bohr']))))
    need(sum(Z[q['symbol']] for q in out)-v['charge']==6 and sum(1+4*(q['symbol'] in ('Li','Be')) for q in out)==7,
         'Require exactly six all-electron electrons and seven Cartesian s/p AOs: no frozen core')
    v=dict(v,atoms=out,max_cartesian_atom_step_bohr=float(cap))
    internal_basis(geometry(v))
    return v

def calculate(t):
    x=geometry(t);e=SixSP([q['symbol'] for q in t['atoms']],t['charge'],x,t['singlet_rank'])
    Q=e.cell(0.,0.)
    if Q is None:raise Error('E_NOCONV','Point RHF/CCSD/singlet EOM interval did not close: '+str(e.last_cell_failure)+'; no crossing inferred')
    F=gradients(e,Q,0.)
    E=endpoint(e,0.,Q)
    P=e.point(0.);G=e.det;W=e.state(P)
    a=W.apply(G.e0);a[G.i]=0.;a[G.sd]=0.
    C=G.K(P['t']);active=0;rankzero=G.e0
    for k in range(7):
        if np.max(abs(rankzero))>1.e-14:active=k
        rankzero=C@rankzero
    need(np.max(abs(rankzero))<1.e-14,'The actual cluster graph did not truncate after rank six','E_NOCONV')
    r=dict(ok=True,schema=RESULT,request=t,request_sha256=old._digest(t),coordinates_bohr=x.tolist(),
        all_electron_count=6,cartesian_AO_count=7,ms0_determinants=1225,singlet_SD_count=90,nominal_nilpotence_degree=6,
        actual_nonzero_excitation_power_at_reference=active,cartesian_dimension=9,rigid_dimension=6,internal_dimension=3,
        RHF_stationary_response_dimension=12,CCSD_EOM_response_dimension=90,
        root_rank=t['singlet_rank'],admitted_point=compact(Q),excited_total_enclosure_hartree=E,
        held_fixed_reference_frame=e.C0.tolist(),reference_RHF_gap_hartree=e.reference_gap,
        simultaneous_full_gradient=F,accepted_steps=0,
        omitted_higher_excitation_residual_max_hartree=float(np.max(abs(a))),
        sparse_nonzero_signed_excitation_positions=len(G.row),sparse_nonzero_Hamiltonian_positions=len(G.hg.cols),
        scope=SCOPE)
    if t['accepted_step_limit']:
        r['step']=step.calculate(e,Q,F,t['max_cartesian_atom_step_bohr'])
        r['accepted_steps']=1
    return r

def verify(t,v):
    try:
        need(v['ok'] is True and v['schema']==RESULT and old._same(v['request'],t)
          and v['request_sha256']==old._digest(t) and v['coordinates_bohr']==geometry(t).tolist()
          and v['scope']==SCOPE and v['accepted_steps']==t['accepted_step_limit']
          and [v[k] for k in ('all_electron_count','cartesian_AO_count','ms0_determinants','singlet_SD_count','nominal_nilpotence_degree',
              'cartesian_dimension','rigid_dimension','internal_dimension','RHF_stationary_response_dimension','CCSD_EOM_response_dimension','root_rank')]
                   ==[6,7,1225,90,6,9,6,3,12,90,t['singlet_rank']],
          'Invalid fixed s/p six-electron point receipt','E_COMPUTE')
        # Generic check_point checks a 9/54 dimensional s-only chart. Reproduce
        # the shared inequalities here against the real 12/90 s/p coordinates.
        p=v['admitted_point'];e=v['excited_total_enclosure_hartree'];f=v['simultaneous_full_gradient']
        need(old._list(p['rhf_state'],12) and old._list(p['cc_state'],90) and 0.<p['rhf_radius']<=.023
          and 0.<p['cc_radius']<=.055 and p['root_radius']>0.
          and p['root_exclusion_radius']-p['root_radius']>=.0005
          and p['normalized_left_right_lower']>=.12 and p['aufbau_gap_lower_hartree']>.015
          and min(p['real_collinear_curvature_lower'],p['imag_collinear_curvature_lower'])>.025
          and e['energy_radius_hartree']>SPAD and abs(e['energy_center_hartree']-f['excited_total_hartree'])<e['energy_radius_hartree']
          and abs(p['root_center']-f['excitation_hartree'])<p['root_radius'] and v['reference_RHF_gap_hartree']>.015
          and 0<=v['omitted_higher_excitation_residual_max_hartree']<1000 and 0<=v['actual_nonzero_excitation_power_at_reference']<=6
          and len(v['held_fixed_reference_frame'])==7 and all(old._list(a,7) for a in v['held_fixed_reference_frame']),
          'Nonpassing physical local s/p RHF/CCSD/EOM root or energy enclosure','E_COMPUTE')
        for q,r,s in (('hf_q','hf_eta','rhf_radius'),('cc_q','cc_eta','cc_radius')):
            need(0.<=p[q]<.85 and 0.<p[r]+p[q]*p[s]<p[s],'Stationary local contraction proof differs','E_COMPUTE')
        A,B=[np.array(f[k]) for k in ('cartesian_gradient_hartree_per_bohr','forward_cartesian_gradient_hartree_per_bohr')]
        R,_=internal_basis(geometry(t))
        need(A.shape==B.shape==(3,3) and np.isfinite(A).all() and np.isfinite(B).all()
          and float(np.max(abs(A-B)))==f['forward_agreement_hartree_per_bohr']<3.e-8
          and float(np.max(abs(R.T@A.ravel())))==f['nuclear_rigid_residual']<3.e-8
          and set(f['adjoint_forward_errors'])=={'rhf_adjoint','cc_adjoint','rhf_forward','cc_forward'}
          and all(0.<=z<2.e-9 for z in f['adjoint_forward_errors'].values())
          and min(f['native_gap_hartree'],100)> .0005 and .12<f['native_normalized_left_right']<=1.+1.e-14
          and 0.<=f['spin_square_residual']<1.e-8 and 0.<=f['stationary_CCSD_residual']<3.e-12,
          'Analytic Cartesian response, spin, or rigid-mode validation failed','E_COMPUTE')
        if v['accepted_steps']:step.verify(t,v)
        return v
    except (TypeError,KeyError,IndexError,ValueError,ArithmeticError) as s:
        raise Error('E_COMPUTE','Malformed or incomplete s/p six-electron result: '+str(s)) from None

def worker(inp,out):
    try:r=calculate(task(inp))
    except ImportError:r=dict(ok=False,code='E_ENGINE_MISSING',message='Pinned point backend requires PySCF 2.15.1, NumPy and SciPy')
    except (Error,SPError,SparseCCError) as e:r=dict(ok=False,code=e.code,message=str(e))
    except (ValueError,ArithmeticError,RuntimeError,np.linalg.LinAlgError) as e:
        r=dict(ok=False,code='E_NOCONV',message='Sparse s/p six-electron numerical gate failed: '+str(e))
    Path(out).write_bytes(old._canonical(r))
BOOT='import sys;sys.path.insert(0,sys.argv[1]);from molviz.sparse_six_electron_sp_public import worker;worker(*sys.argv[2:])'
def run(t,*,pyscf_python=None,timeout=500):
    t=task(t);need(type(timeout) is int and 5<=timeout<=750,'Use a point worker timeout of 5–750 seconds')
    back=os.fspath(pyscf_python) if pyscf_python is not None else sys.executable
    need(os.path.isabs(back) and Path(back).is_file(),'Use the absolute pinned PySCF backend','E_ENGINE_MISSING')
    base=Path(__file__).resolve().parents[1]
    with TemporaryDirectory(prefix='molviz-six-eom-sp-nuc-') as tmp:
        I,O=[Path(tmp)/n for n in ('input.json','result.json')];I.write_bytes(old._canonical(t))
        env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',
                 PYTHONDONTWRITEBYTECODE='1',TMPDIR=tmp,PYSCF_TMPDIR=tmp)
        try:r=subprocess.run([back,'-I','-c',BOOT,str(base),str(I),str(O)],cwd=tmp,env=env,stdin=subprocess.DEVNULL,
                              capture_output=True,timeout=timeout)
        except subprocess.TimeoutExpired:raise Error('E_TIMEOUT','No verified six-electron s/p result before timeout') from None
        except (OSError,ValueError):raise Error('E_ENGINE_MISSING','Pinned backend executable unavailable') from None
        need(r.returncode==0 and O.is_file() and 0<O.stat().st_size<=2**22,'Unsuccessful or excessive s/p native receipt','E_COMPUTE')
        try:q=json.loads(O.read_bytes(),object_pairs_hook=old._pairs)
        except (ValueError,UnicodeError,RecursionError):raise Error('E_COMPUTE','Unparseable s/p native receipt') from None
    if not q.get('ok'):raise Error(q['code'],q['message'])
    return verify(t,q)
