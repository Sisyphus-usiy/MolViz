"""Verified short sparse LiH-like p EOM bond chart and analytic nuclear derivative."""
import copy,json,os,subprocess,sys
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from . import eom_cartesian as old
from .eom_four_electron_segment import Error
from .eom_four_electron_descent import path_rows,verify_chord,intercept,enter
from .sparse_four_electron_cc import SparseCCError
from .cartesian_sp_integrals import SPError
from .eom_sparse_sp_diatomic_model import Model,endpoint
from .eom_sparse_sp_affine import SPAD

INPUT='molviz.sparse-sp-four-electron-diatomic-eom/1'
RESULT='molviz.sparse-sp-four-electron-diatomic-eom-result/1'
KEYS={'schema','method','basis','atoms','charge','multiplicity','singlet_rank','accepted_bond_step_limit','trust_bond_bohr'}
Z={'H':1,'He':2,'Li':3,'Be':4}
ARM=1.e-4
need=old._need

def task(t):
    if isinstance(t,(str,os.PathLike)):
        try:t=old._read(t)
        except (OSError,UnicodeError,ValueError,RecursionError):raise Error('E_INPUT','Cannot decode strict sparse diatomic path input') from None
    need(sys.platform.startswith('linux') and type(t) is dict and set(t)==KEYS and t['schema']==INPUT and
         t['method']==old.METHOD and t['basis']=='STO-3G' and type(t['charge']) is int
         and type(t['multiplicity']) is int and t['multiplicity']==1
         and type(t['singlet_rank']) is int and 1<=t['singlet_rank']<=44
         and type(t['accepted_bond_step_limit']) is int and t['accepted_bond_step_limit'] in (0,1)
         and old._number(t['trust_bond_bohr']) and .008<=t['trust_bond_bohr']<=.014,
         'Expected Linux real p-bearing 4e diatomic EOM-EE-CCSD/STO-3G singlet, 0–1 bond steps, .008–.014 Bohr trust','E_USAGE')
    q=t['atoms'];a=[]
    need(type(q) is list and len(q)==2,'Separate diatomic branch needs exactly two specified nuclei','E_USAGE')
    for u in q:
        need(type(u) is dict and set(u)=={'symbol','xyz_bohr'} and type(u['symbol']) is str and u['symbol'] in Z
             and old._list(u['xyz_bohr'],3) and max(abs(d) for d in u['xyz_bohr'])<50.,
             'Diatomic input requires finite H/He/Li/Be Cartesian coordinates in Bohr','E_USAGE')
        a.append(dict(symbol=u['symbol'],xyz_bohr=list(map(float,u['xyz_bohr']))))
    need(sum(Z[u['symbol']] for u in a)-t['charge']==4 and sum(1+(u['symbol'] in ('Li','Be'))*4 for u in a)==6,
         'This separate diatomic route has exactly four electrons and six real p-bearing Cartesian AOs, no other chart','E_USAGE')
    xyz=np.array([v['xyz_bohr'] for v in a])
    need(np.linalg.norm(xyz[1]-xyz[0])>.90,'Diatomic nuclei too close to the chart admission floor','E_USAGE')
    return dict(t,atoms=a)

def geometry(t):
    return np.array([u['xyz_bohr'] for u in t['atoms']])

def compute(t):
    X=geometry(t);D=X[1]-X[0];R=np.linalg.norm(D);N=D/R
    Li=[u['symbol'] for u in t['atoms']]
    M=Model(Li,t['charge'],X,X,t['singlet_rank'])
    pivot=M.cell(0.,0.)
    if pivot is None:raise Error('E_NOCONV','Input has no bounded stationary p-bearing diatomic root; no crossing inferred')
    G=M.gradient(0.)
    G['localized_energy']=endpoint(M,0.,pivot)
    G['exact_chart_point_real_collinear_curvature_lower']=pivot['real_collinear_orbital_hessian_min_lower']
    G['exact_chart_point_imag_collinear_curvature_lower']=pivot['imag_collinear_orbital_hessian_min_lower']
    out=dict(ok=True,schema=RESULT,request=t,request_sha256=old._digest(t),
             all_electron_count=4,spatial_cartesian_AO_count=6,full_determinant_count=225,singlet_SD_count=44,
             initial_bond_bohr=float(R),unit_axis_atom0_to_atom1=N.tolist(),initial_center_bohr=X.mean(axis=0).tolist(),
             gradients=[G],accepted_steps=[],fixed_center_and_axis=True,rigid_dimension=5,internal_dimension=1,
             arithmetic='Real-arithmetic analytic jet, contraction and Schur criteria evaluated with conservative binary64 pads, not formally outward-rounded.',
             scope='One short linear 6-AO four-electron diatomic model; separate bond chart, no general p nuclear geometry optimization, no minimum claim.')
    if not t['accepted_bond_step_limit']:return out
    q=G['bond_gradient_hartree_per_bohr']
    if abs(q)<1.e-6:raise Error('E_NOCONV','Bond force too small to qualify a signed Armijo descent; no minimum asserted')
    r=-np.sign(q)*t['trust_bond_bohr']
    Q=np.outer(np.array([-.5,.5]),N)*r
    Y=X+Q
    need(R+r>.90,'Trial bond approaches exclusion region','E_NOCONV')
    C=copy.copy(M)
    C.p0=X;C.p1=Y;C.delta=Q
    C.cache={-1.e300:dict(x=pivot['cell']['x'],t=pivot['cell']['t'])}
    root=C.cell(0.,0.)
    lo=endpoint(C,0.,root,Q)
    s0=lo['directional_center_hartree']-lo['directional_radius_hartree']
    s1=lo['directional_center_hartree']+lo['directional_radius_hartree']
    if not s0<q*r<s1<0. or abs(q*r-C.derivative(0.)['forward_directional_derivative_hartree'])>2.e-8:
        raise Error('E_NOCONV','Separately enclosed initial analytic p-bearing bond slope does not verify descent')
    n,rows,links=C.whole(max_cells=383)
    inherited=enter(pivot,rows[0])
    last=C.cell(1.,1.)
    hi=endpoint(C,1.,last)
    m=intercept(lo,-1.)+ARM*s0-intercept(hi,1.)
    if m<=2.e-9:
        raise Error('E_NOCONV','Whole CCSD/EOM p-root path qualified, but strict interval Armijo inequality did not; no step admitted')
    W=C.gradient(1.)
    W['localized_energy']=hi
    W['exact_chart_point_real_collinear_curvature_lower']=last['real_collinear_orbital_hessian_min_lower']
    W['exact_chart_point_imag_collinear_curvature_lower']=last['imag_collinear_orbital_hessian_min_lower']
    step=dict(initial_geometry_bohr=X.tolist(),landed_geometry_bohr=Y.tolist(),displacement_bohr=Q.tolist(),
         initial_bond_bohr=float(R),new_bond_bohr=float(R+r),actual_bond_change_bohr=float(r),
         prior_origin_membership_margins=inherited,root_witnesses=links,path_cells_visited=n,path_cells_accepted=len(rows),
         rhf_ccsd_eom_cells=path_rows(rows),retained_shared_witnesses=links,
         all_stationary_RHF_true_CCSD_simple_singlet_EOM=True,isolated_initial_and_final_energy_analytic=True,
         interval_gap_lower_hartree=min(q['separated_by'] for q in rows),
         interval_normalized_left_right_lower=min(q['normalized_left_right_lower'] for q in rows),
         interval_RHF_real_collinear_hessian_lower=min(q['real_collinear_orbital_hessian_min_lower'] for q in rows),
         interval_RHF_imag_collinear_hessian_lower=min(q['imag_collinear_orbital_hessian_min_lower'] for q in rows),
         max_param_HF_contraction_q=max(q['hf_q'] for q in rows),max_param_CCSD_contraction_q=max(q['cc_q'] for q in rows),
         initial_energy_and_slope_interval=lo,final_energy_interval=hi,
         native_sampled_initial_adjoint_dot_step_hartree=float(q*r),armijo_c=ARM,
         whole_bond_Armijo_margin_lower_hartree=float(m),
         physical_excited_energy_center_delta_hartree=float(hi['energy_center_hartree']-lo['energy_center_hartree']))
    del step['root_witnesses']
    out['accepted_steps']=[step];out['gradients']=[G,W]
    return out

def verify(t,a):
    x=geometry(t);r=np.linalg.norm(x[1]-x[0])
    need(a['schema']==RESULT and a['ok'] is True and a['request']==t and a['request_sha256']==old._digest(t)
         and a['gradients'][0]['geometry_bohr']==x.tolist() and a['fixed_center_and_axis'] is True
         and a['full_determinant_count']==225 and a['singlet_SD_count']==44
         and a['rigid_dimension']==5 and a['internal_dimension']==1
         and a['initial_bond_bohr']==float(r)
         and len(a['accepted_steps'])==t['accepted_bond_step_limit'] and len(a['gradients'])==1+len(a['accepted_steps']),
         'Mismatched sparse diatomic admission report','E_COMPUTE')
    n=(x[1]-x[0])/r
    need(np.array_equal(np.array(a['unit_axis_atom0_to_atom1']),n),'Invalid diatomic bond frame','E_COMPUTE')
    for g in a['gradients']:
        F=np.array(g['full_unprojected_gradient_hartree_per_bohr'])
        en=g['localized_energy'];s=g['bond_gradient_hartree_per_bohr']
        need(F.shape==(2,3) and np.isfinite(F).all() and g['analytic_adjoint_system_dims']==[8,44]
             and g['cc_residual']<3.e-12 and g['native_gap']>.0005 and g['normalized_left_right']>.12
             and g['exact_chart_point_real_collinear_curvature_lower']>.025
             and g['exact_chart_point_imag_collinear_curvature_lower']>.025
             and np.max(abs(F-np.outer(np.array([-s,s]),n)))<2.e-8
             and intercept(en,-1.)<g['excited_total_hartree']<intercept(en,1.),
             'Incomplete or inconsistent analytic p-geometric gradient and stationary proof','E_COMPUTE')
    if a['accepted_steps']:
        b=a['accepted_steps'][0]
        verify_chord(b)
        for cell in b['rhf_ccsd_eom_cells']:
            need(len(cell['rho_center'])==len(cell['rho_slope'])==8 and len(cell['amp_center'])==len(cell['amp_slope'])==44,
                 'Wrong sparse point contraction dimensions','E_COMPUTE')
        p=a['gradients'][0]['bond_gradient_hartree_per_bohr'];d=-np.sign(p)*t['trust_bond_bohr']
        candidate=np.outer(np.array([-.5,.5]),n)*d
        lo=b['initial_energy_and_slope_interval'];hi=b['final_energy_interval']
        s0=lo['directional_center_hartree']-lo['directional_radius_hartree']
        s1=lo['directional_center_hartree']+lo['directional_radius_hartree']
        m=intercept(lo,-1.)+ARM*s0-intercept(hi,1.)
        need(m==b['whole_bond_Armijo_margin_lower_hartree'] and m>2.e-9 and s0<p*d<s1<0.
             and b['armijo_c']==ARM and b['actual_bond_change_bohr']==float(d)
             and all(v>0. for v in b['prior_origin_membership_margins'].values())
             and np.array_equal(np.array(b['displacement_bohr']),candidate)
             and np.array_equal(np.array(b['landed_geometry_bohr']),x+candidate)
             and a['gradients'][1]['geometry_bohr']==b['landed_geometry_bohr'],
             'Invalid fixed-axis bond step or interval Armijo acceptance','E_COMPUTE')
    return a

def worker(inp,out):
    try:r=compute(task(inp))
    except ImportError:r=dict(ok=False,code='E_ENGINE_MISSING',message='Pinned PySCF 2.15.1/NumPy/SciPy backend required')
    except (Error,SPError,SparseCCError) as e:r=dict(ok=False,code=e.code,message=str(e))
    except (ArithmeticError,ValueError,RuntimeError,np.linalg.LinAlgError) as e:
        r=dict(ok=False,code='E_NOCONV',message='Sparse p diatomic stationary or root gate failed: '+str(e))
    Path(out).write_text(json.dumps(r,allow_nan=False,separators=(',',':')),encoding='utf-8')

BOOT='import sys;sys.path.insert(0,sys.argv[1]);from molviz.eom_sparse_sp_diatomic import worker;worker(*sys.argv[2:])'

def run(t,*,pyscf_python=None,timeout=360):
    t=task(t)
    need(type(timeout) is int and 5<=timeout<=480,'Sparse p diatomic timeout must be 5–480 seconds','E_USAGE')
    backend=os.fspath(pyscf_python) if pyscf_python is not None else sys.executable
    need(os.path.isabs(backend) and Path(backend).is_file(),'Supply absolute pinned backend executable','E_ENGINE_MISSING')
    base=Path(__file__).resolve().parents[1]
    with TemporaryDirectory(prefix='molviz-sparse-p-diatomic-') as tmp:
        inp,out=[Path(tmp)/v for v in ('input.json','result.json')]
        inp.write_bytes(old._canonical(t))
        env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',
                 PYTHONDONTWRITEBYTECODE='1',TMPDIR=tmp,PYSCF_TMPDIR=tmp)
        try:P=subprocess.run([backend,'-I','-c',BOOT,str(base),str(inp),str(out)],cwd=tmp,env=env,
                             stdin=subprocess.DEVNULL,capture_output=True,timeout=timeout)
        except subprocess.TimeoutExpired:raise Error('E_TIMEOUT','Sparse diatomic worker did not qualify a complete result before timeout') from None
        except (OSError,ValueError):raise Error('E_ENGINE_MISSING','Pinned backend unavailable') from None
        need(P.returncode==0 and out.is_file() and out.stat().st_size<=2**23,'Invalid sparse diatomic worker output','E_COMPUTE')
        try:a=json.loads(out.read_text(encoding='utf-8'))
        except (UnicodeError,ValueError):raise Error('E_COMPUTE','Cannot decode bounded sparse diatomic result') from None
    if not a.get('ok'):raise Error(a['code'],a['message'])
    return verify(t,a)
