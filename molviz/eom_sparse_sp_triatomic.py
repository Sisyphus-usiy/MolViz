"""Sparse seven-AO four-electron nonlinear p gradient and guarded Cartesian step."""
import copy,json,os,subprocess,sys
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from . import eom_cartesian as old
from .eom_four_electron_segment import Error,chord
from .eom_four_electron_descent import path_rows,verify_chord,intercept,enter,path_request
from .sparse_four_electron_cc import SparseCCError
from .cartesian_sp_integrals import SPError
from .eom_sparse_sp_triatomic_model import Nonlinear,endpoint,internal_basis

INPUT='molviz.sparse-sp-four-electron-triatomic-eom/1'
RESULT='molviz.sparse-sp-four-electron-triatomic-eom-result/1'
KEYS={'schema','method','basis','atoms','charge','multiplicity','initial_singlet_rank','accepted_step_limit','max_cartesian_atom_step_bohr'}
Z={'H':1,'He':2,'Li':3,'Be':4}
ARM=1.e-4
need=old._need

def task(t):
    if isinstance(t,(str,os.PathLike)):
        try:t=old._read(t)
        except (OSError,UnicodeError,ValueError,RecursionError):raise Error('E_INPUT','Cannot decode strict sparse nonlinear p input') from None
    need(sys.platform.startswith('linux') and type(t) is dict and set(t)==KEYS and t['schema']==INPUT
         and t['method']==old.METHOD and t['basis']=='STO-3G' and type(t['charge']) is int
         and type(t['multiplicity']) is int and t['multiplicity']==1 and type(t['initial_singlet_rank']) is int
         and 1<=t['initial_singlet_rank']<=65 and type(t['accepted_step_limit']) is int and t['accepted_step_limit'] in (0,1)
         and old._number(t['max_cartesian_atom_step_bohr']) and .008<=t['max_cartesian_atom_step_bohr']<=.014,
         'Expected Linux nonlinear seven-AO four-electron STO-3G singlet, 0–1 Cartesian steps, .008–.014 Bohr per-atom trust','E_USAGE')
    a=t['atoms'];q=[]
    need(type(a) is list and len(a)==3,'Sparse p-bearing nonlinear root needs exactly three specified nuclei','E_USAGE')
    for u in a:
        need(type(u) is dict and set(u)=={'symbol','xyz_bohr'} and type(u['symbol']) is str and u['symbol'] in Z
            and old._list(u['xyz_bohr'],3) and max(abs(v) for v in u['xyz_bohr'])<50.,
            'Only bounded finite H/He/Li/Be Cartesian coordinates in Bohr are admitted','E_USAGE')
        q.append(dict(symbol=u['symbol'],xyz_bohr=list(map(float,u['xyz_bohr']))))
    need(sum(Z[u['symbol']] for u in q)-t['charge']==4 and sum(1+(u['symbol'] in ('Li','Be'))*4 for u in q)==7,
         'Exactly four electrons and seven real Cartesian s/p AOs required; no frozen core','E_USAGE')
    internal_basis(np.array([v['xyz_bohr'] for v in q]))
    return dict(t,atoms=q)

def gradient_record(g,Q,E,s):
    g['localized_energy']=endpoint(E,s,Q)
    g['exact_chart_point_real_collinear_RHF_curvature_lower']=Q['real_collinear_orbital_hessian_min_lower']
    g['exact_chart_point_imag_collinear_RHF_curvature_lower']=Q['imag_collinear_orbital_hessian_min_lower']
    return g

def calculate(t):
    x=np.array([u['xyz_bohr'] for u in t['atoms']])
    _,U=internal_basis(x)
    e=Nonlinear([v['symbol'] for v in t['atoms']],t['charge'],x,x,t['initial_singlet_rank'])
    prev=e.cell(0.,0.)
    need(prev is not None,'Native input lacks a bounded sparse stationary RHF/CCSD and simple EOM root; no crossing inferred','E_NOCONV')
    g=gradient_record(e.gradient(0.),prev,e,0.)
    out=dict(ok=True,schema=RESULT,request=t,request_sha256=old._digest(t),all_electron_count=4,
          real_cartesian_AO_count=7,full_ms0_determinants=441,singlet_SD_count=65,cartesian_dimension=9,rigid_dimension=6,internal_dimension=3,
          gradients=[g],accepted_steps=[],
          scope='Three genuinely nonlinear H/He/Li/Be centers in the stated seven-AO p-bearing 4e STO-3G singlet model, 0–1 state-continuous steps.',
          limits='No full optimized minimum, generalized many-electron p optimizer, diatomic replacement, or outward-rounded floating interval claim.',
          arithmetic='Analytic real-arithmetic signed affine sparse enclosures evaluated in binary64 with explicit conservative slack.')
    if not t['accepted_step_limit']:return out
    V=np.array(g['full_unprojected_gradient_hartree_per_bohr'])
    u=(U@(U.T@V.ravel())).reshape(3,3)
    need(np.linalg.norm(u)>1.e-6,'No projected three-internal-coordinate descent resolved; no minimum asserted','E_NOCONV')
    d=-u/max(np.linalg.norm(u,axis=1))*t['max_cartesian_atom_step_bohr']
    y=x+d
    t1={**t,'atoms':[dict(symbol=v['symbol'],xyz_angstrom=(np.array(v['xyz_bohr'])*old.BOHR_ANG).tolist()) for v in t['atoms']]}
    _,_,dmin,changes,triangle=chord(path_request(t1,x,y))
    # The certified nonlinear chart keeps all atoms free; old diatomic axis is not used.
    internal_basis(y)
    M=copy.copy(e);M.p0=x;M.p1=y;M.delta=d
    M.cache={-1.e300:dict(x=prev['cell']['x'],t=prev['cell']['t'])}
    P=M.cell(0.,0.)
    lo=endpoint(M,0.,P,d)
    s0=lo['directional_center_hartree']-lo['directional_radius_hartree']
    s1=lo['directional_center_hartree']+lo['directional_radius_hartree']
    dot=float(np.sum(V*d))
    need(s0<dot<s1<0. and abs(M.derivative(0.)['forward_directional_derivative_hartree']-dot)<3.e-8,
         'Actual sparse nonlinear p initial slope did not agree with both analytic responses and a negative interval','E_NOCONV')
    n,rows,links=M.whole(max_cells=383)
    prev_margins=enter(prev,rows[0])
    P1=M.cell(1.,1.)
    hi=endpoint(M,1.,P1)
    m=intercept(lo,-1.)+ARM*s0-intercept(hi,1.)
    need(m>2.e-9,'Same-root stationary nonlinear p interval passed but strict Armijo did not; no step qualified','E_NOCONV')
    J=gradient_record(M.gradient(1.),P1,M,1.)
    out['gradients'].append(J)
    out['accepted_steps']=[dict(old_geometry_bohr=x.tolist(),new_geometry_bohr=y.tolist(),displacement_bohr=d.tolist(),
        endpoint_pair_length_changes_bohr=changes,minimum_distance_lower_bohr=dmin,minimum_nonlinearity_chart_sine_lower=triangle,
        all_three_internal_directions_free=True,initial_gradient_dot_step_hartree=dot,
        whole_p_RHF_CCSD_EOM_analytic_bounds=True,path_cells_visited=n,path_cells_accepted=len(rows),
        retained_shared_witnesses=links,rhf_ccsd_eom_cells=path_rows(rows),
        previous_endpoint_membership_margins=prev_margins,
        interval_root_gap_lower_hartree=min(a['separated_by'] for a in rows),
        interval_normalized_left_right_lower=min(a['normalized_left_right_lower'] for a in rows),
        max_param_RHF_contraction_q=max(a['hf_q'] for a in rows),max_param_CCSD_contraction_q=max(a['cc_q'] for a in rows),
        interval_real_RHF_curvature_lower=min(a['real_collinear_orbital_hessian_min_lower'] for a in rows),
        interval_imag_RHF_curvature_lower=min(a['imag_collinear_orbital_hessian_min_lower'] for a in rows),
        initial_energy_and_slope_interval=lo,final_energy_interval=hi,armijo_c=ARM,interval_Armijo_margin_lower_hartree=float(m),
        native_excited_total_change_hartree=float(hi['energy_center_hartree']-lo['energy_center_hartree']))]
    return out

def verify(t,v):
    x=np.array([u['xyz_bohr'] for u in t['atoms']])
    g=v['gradients'];b=v['accepted_steps']
    need(v['schema']==RESULT and v['request']==t and v['request_sha256']==old._digest(t) and v['ok'] is True
         and v['full_ms0_determinants']==441 and v['singlet_SD_count']==65 and len(g)==1+len(b) and g[0]['geometry_bohr']==x.tolist()
         and len(b)==t['accepted_step_limit'],'Invalid sparse nonlinear p request/result binding','E_COMPUTE')
    for a in g:
        F=np.array(a['full_unprojected_gradient_hartree_per_bohr']);R,U=internal_basis(np.array(a['geometry_bohr']))
        e=a['localized_energy']
        need(F.shape==(3,3) and np.isfinite(F).all() and np.max(abs(R.T@F.ravel()))<2.e-8
             and a['analytic_adjoint_system_dims']==[10,65] and a['cartesian_dimension']==9 and a['internal_dimension']==3
             and a['cc_residual']<3.e-12 and a['spin_square_residual']<1.e-8 and a['native_gap']>.0005 and a['normalized_left_right']>.12
             and a['exact_chart_point_real_collinear_RHF_curvature_lower']>.025 and a['exact_chart_point_imag_collinear_RHF_curvature_lower']>.025
             and intercept(e,-1.)<a['excited_total_hartree']<intercept(e,1.),
             'Incomplete nuclear p gradient or stationary chart record','E_COMPUTE')
    if b:
        b=b[0]
        verify_chord(b)
        for a in b['rhf_ccsd_eom_cells']:
            need(len(a['rho_center'])==len(a['rho_slope'])==10 and len(a['amp_center'])==len(a['amp_slope'])==65,
                 'Whole nonlinear p interval does not bind actual response dimensions','E_COMPUTE')
        R,U=internal_basis(x);G=np.array(g[0]['full_unprojected_gradient_hartree_per_bohr'])
        q=(U@(U.T@G.ravel())).reshape(3,3);d=-q/max(np.linalg.norm(q,axis=1))*t['max_cartesian_atom_step_bohr']
        lo=b['initial_energy_and_slope_interval'];hi=b['final_energy_interval']
        s0=lo['directional_center_hartree']-lo['directional_radius_hartree']
        s1=lo['directional_center_hartree']+lo['directional_radius_hartree']
        a=intercept(lo,-1.)+ARM*s0-intercept(hi,1.)
        need(np.max(abs(d-np.array(b['displacement_bohr'])))<=2.e-12 and np.array_equal(np.array(b['new_geometry_bohr']),x+np.array(b['displacement_bohr']))
             and a==b['interval_Armijo_margin_lower_hartree'] and a>2.e-9 and s0<float(np.sum(G*d))<s1<0.
             and b['armijo_c']==ARM and all(y>0. for y in b['previous_endpoint_membership_margins'].values())
             and b['interval_root_gap_lower_hartree']==min(q['separated_by'] for q in b['rhf_ccsd_eom_cells'])>=.0005
             and b['interval_normalized_left_right_lower']==min(q['normalized_left_right_lower'] for q in b['rhf_ccsd_eom_cells'])>=.12
             and b['new_geometry_bohr']==g[1]['geometry_bohr'],
             'Invalid signed nonlinear Armijo or EOM receipt','E_COMPUTE')
    return v

def worker(inp,out):
    try:r=calculate(task(inp))
    except ImportError:r=dict(ok=False,code='E_ENGINE_MISSING',message='Pinned backend needs PySCF 2.15.1/NumPy/SciPy')
    except (Error,SPError,SparseCCError) as e:r=dict(ok=False,code=e.code,message=str(e))
    except (ArithmeticError,ValueError,RuntimeError,np.linalg.LinAlgError) as e:
        r=dict(ok=False,code='E_NOCONV',message='Sparse p nonlinear numerical/stationarity gate could not close: '+str(e))
    Path(out).write_text(json.dumps(r,allow_nan=False,separators=(',',':')),encoding='utf-8')

BOOT='import sys;sys.path.insert(0,sys.argv[1]);from molviz.eom_sparse_sp_triatomic import worker;worker(*sys.argv[2:])'

def run(t,*,pyscf_python=None,timeout=420):
    t=task(t)
    need(type(timeout) is int and 5<=timeout<=480,'Sparse nonlinear p timeout must be 5–480 seconds','E_USAGE')
    backend=os.fspath(pyscf_python) if pyscf_python is not None else sys.executable
    need(os.path.isabs(backend) and Path(backend).is_file(),'Use the absolute pinned backend interpreter','E_ENGINE_MISSING')
    base=Path(__file__).resolve().parents[1]
    with TemporaryDirectory(prefix='molviz-sparse-p-triatom-') as tmp:
        inp,out=[Path(tmp)/n for n in ('input.json','result.json')]
        inp.write_bytes(old._canonical(t))
        env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',
                 PYTHONDONTWRITEBYTECODE='1',TMPDIR=tmp,PYSCF_TMPDIR=tmp)
        try:P=subprocess.run([backend,'-I','-c',BOOT,str(base),str(inp),str(out)],cwd=tmp,env=env,
                             stdin=subprocess.DEVNULL,capture_output=True,timeout=timeout)
        except subprocess.TimeoutExpired:raise Error('E_TIMEOUT','Whole sparse nonlinear p result not verified by the bounded timeout') from None
        except (OSError,ValueError):raise Error('E_ENGINE_MISSING','Pinned basis/backend interpreter unavailable') from None
        need(P.returncode==0 and out.is_file() and out.stat().st_size<=2**23,'Missing, failed or excessive native nonlinear p receipt','E_COMPUTE')
        try:r=json.loads(out.read_text(encoding='utf-8'))
        except (UnicodeError,ValueError):raise Error('E_COMPUTE','Malformed native nonlinear p receipt') from None
    if not r.get('ok'):raise Error(r['code'],r['message'])
    return verify(t,r)
