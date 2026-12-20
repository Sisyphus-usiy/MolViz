"""Coherent affine covers for adaptive selected-root EOM stationary geometry."""
import hashlib,json,os,subprocess,sys,time
from importlib.resources import files
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from . import eom_six_electron_sp_stationary as old
from . import eom_six_electron_sp_selection as sel
from . import eom_six_electron_sp_trajectory as tr
from .eom_six_electron_sp_coherent_cells import WholeCoherent
from .sparse_four_electron_cc import SparseCCError
from .cartesian_sp_integrals import SPError

Error=old.Error
need=old.need
RESULT='molviz.sparse-six-electron-sp-selected-stationary-coherent/1'
POLICY='same-strict-gates-signed-orbital-remainder-on-whole-shared-cells/1'
LIMITS=('Stronger enclosure of each physical affine cell, not a larger node budget, new reference, or estimate based on endpoints. '
        'Same scoped selected full-internal stop and positive-gap/Armijo gates; no certified minimum, rate, spectrum, or relaxed-emission interpretation. '
        'All bounds retain independently bounded remainders and explicit binary64 slack, not formally outward-rounded arithmetic.')
UNO={'cell_attempt_count','local_passing_cell_count','final_cover_count','cell_logical_nodes'}
ELL={'base_preconditioned_radius_abs','whole_orbit_remainder_abs','shared_binary64_pad'}

def new_code():
    r=files('molviz')
    return tr.digest({n:hashlib.sha256(r.joinpath(n+'.py').read_bytes()).hexdigest()
       for n in ('eom_six_electron_sp_stationary_coherent','eom_six_electron_sp_coherent_cells',
                 'eom_six_electron_sp_stationary','eom_six_electron_sp_stationary_bounds')})

def qualify(B,A,p,delta):
    B._coherent_ledger=dict(attempt_count=0,passing_cells={})
    l,s=old.qualify(B,A,p,delta)
    ledger=B._coherent_ledger
    V=s['rhf_ccsd_eom_cells']
    need(set(ledger['passing_cells'])=={(v['t0'],v['t1']) for v in V},
       'Signed-affine cell receipts do not match exactly the passing physical cover')
    for v in V:
        r=ledger['passing_cells'][v['t0'],v['t1']]
        need(v['cc_eta']==r['cc_eta'],'Signed proof receipt is not the actual cell’s defect result')
        v['cc_coherent_bounds']=r['cc_coherent_bounds']
    return l,dict(s,certified_cell_arithmetic=POLICY,
        whole_work=dict(cell_attempt_count=ledger['attempt_count'],local_passing_cell_count=len(ledger['passing_cells']),
             final_cover_count=len(V),cell_logical_nodes=ledger['attempt_count']+tr.N0-1))

def compute(C,R):
    x=np.array(C['original_geometry_bohr']);q=C['resolved_task']
    B=WholeCoherent([u['symbol'] for u in q['atoms']],q['charge'],x,q['singlet_rank'])
    chart=tr.chart(B)
    need(chart==C['original_chart_sha256'] and tr.old._same(B.C0.tolist(),C['original_native_MO_frame']),
         'Original selected certificate no longer matches the exact gauged electronic chart','E_INPUT')
    init=dict(rhf_state=[0.]*12,cc_state=[0.]*90)
    base=tr.localize(B,x,init)
    need(tr.old._same(base,C['original_trajectory_landmark']),'Recomputed exact original electronic landmark differs','E_INPUT')
    A=old.at(B,x,init)
    need(tr.old._same(A['point'],base['point']),'Tight point differs from the admitted original selected root','E_INPUT')
    nodes=[A];steps=[];records=[];failure=None;trust=R['initial_trust_bohr']
    while old.finish(A,R,len(steps),False) is None:
        pred=old.predictor(B,A);history=[]
        for _ in range(4):
            before=time.perf_counter()
            try:
                Z,S=qualify(B,A,pred,trust)
                S['curvature_predictor']=pred;S['previous_refusals']=history
                entry=dict(trust=trust,success=True,wall_sec=time.perf_counter()-before,
                   evaluated_cells=S['whole_work']['cell_attempt_count'],passing_local_boxes=S['whole_work']['local_passing_cell_count'])
                records.append(entry)
                steps.append(S);nodes.append(Z);A=Z;trust=S['next_trust_bohr'];break
            except (Error,SparseCCError,SPError) as e:
                if e.code not in ('E_NOCONV','E_USAGE'):raise
                history.append(dict(radius_bohr=trust,code=e.code,reason=str(e)))
                k=B._coherent_ledger
                records.append(dict(trust=trust,success=False,wall_sec=time.perf_counter()-before,
                    evaluated_cells=k['attempt_count'],passing_local_boxes=len(k['passing_cells'])))
                w=max(old.MIN_CAP,.5*trust)
                if w>=trust:
                    failure=dict(predictor=pred,trial_refusals=history);break
                trust=w
        else:failure=dict(predictor=pred,trial_refusals=history)
        if failure is not None:break
    status=old.finish(A,R,len(steps),failure is not None)
    return dict(ok=True,schema=RESULT,policy=POLICY,limits=LIMITS,request=R,original_chart_sha256=chart,
        original_root_rank=q['singlet_rank'],initial_excitation_window_hartree=C['request'][sel.WINDOW],
        original_MO_frame=B.C0.tolist(),ordered_atom_symbols=[a['symbol'] for a in q['atoms']],charge=q['charge'],
        stationary_source_sha256=new_code(),accepted_steps=len(steps),steps=steps,nodes=nodes,
        original_window_reselected=False,stationary_gradient_status=status,remaining_unaccepted_trials=failure,
        final_verified_geometry_bohr=A['geometry_bohr'],final_verified_excited_energy_hartree=A['gradient']['excited_total_hartree'],
        final_three_direction_gradient_norm_interval_hartree_per_bohr=A['projected_norm_interval'],certified_minimum=False,
        coherent_trials_measured=records,original_logical_node_budget=255)

def verify(C,R,z):
    try:
        need(z['schema']==RESULT and z['policy']==POLICY and z['limits']==LIMITS and
             z['stationary_source_sha256']==new_code() and z['original_logical_node_budget']==255
             and z['ordered_atom_symbols']==[a['symbol'] for a in C['resolved_task']['atoms']]
             and z['charge']==C['resolved_task']['charge'],
             'Different coherent path build, policy or logical cell budget')
        copied=dict(z,schema=old.RESULT,policy=old.POLICY,limits=old.LIMITS,stationary_source_sha256=old.new_code())
        old.verify(C,R,copied)
        w=z['coherent_trials_measured'];expected=[]
        for s in z['steps']:
            expected.extend((a['radius_bohr'],False) for a in s['previous_refusals'])
            expected.append((s['attempt_trust_bohr'],True))
        if z['remaining_unaccepted_trials'] is not None:
            expected.extend((a['radius_bohr'],False) for a in z['remaining_unaccepted_trials']['trial_refusals'])
        need(type(w) is list and len(w)==len(expected),'Half-trust failures are missing raw evaluated-cell telemetry')
        accepted_it=iter(z['steps'])
        for u,(radius,flag) in zip(w,expected):
            need(set(u)=={'trust','success','wall_sec','evaluated_cells','passing_local_boxes'} and
                 u['trust']==radius and u['success'] is flag and tr.old._number(u['wall_sec']) and 0.<=u['wall_sec']
                 and type(u['evaluated_cells']) is int and type(u['passing_local_boxes']) is int
                 and 0<=u['passing_local_boxes']<=u['evaluated_cells'] and u['evaluated_cells']+tr.N0-1<=255,
                 'Telemetry mismatches accepted/adverse first-attempt observations')
            if not flag:continue
            s=next(accepted_it);a=s['whole_work'];cells=s['rhf_ccsd_eom_cells']
            need(s['certified_cell_arithmetic']==POLICY and set(a)==UNO and
                 a['cell_attempt_count']==s['path_cells_evaluated']==u['evaluated_cells']
                 and a['local_passing_cell_count']==a['final_cover_count']==u['passing_local_boxes']==len(cells)
                 and a['cell_logical_nodes']==a['cell_attempt_count']+tr.N0-1<=255,
                 'Verified path work does not equal the ordered old-budget full cover')
            for v in cells:
                b=v['cc_coherent_bounds']
                need(type(b) is dict and set(b)==ELL,'Signed full-cell remainder evidence omitted')
                h=b['base_preconditioned_radius_abs'];g=b['whole_orbit_remainder_abs'];k=b['shared_binary64_pad']
                need(tr.old._list(h,90) and tr.old._list(g,90) and min(h)>=0 and min(g)>=0 and k==3.e-10 and
                     float(np.max(np.array(h)+np.array(g))+k)==v['cc_eta'],
                     'Independent midpoint and all-orbit mean-value radii fail to bound the recorded coherent CC defect')
        return z
    except (Error,ValueError,TypeError,KeyError,ArithmeticError,RecursionError,IndexError) as e:
        raise Error('E_COMPUTE','Invalid stronger whole-cell receipt: '+str(e)) from None

def worker(cpath,req,out):
    try:
        R=json.loads(Path(req).read_bytes(),object_pairs_hook=tr.old._pairs)
        C=sel.load_certificate(cpath,R['selection_certificate_sha256'])
        r=verify(C,R,compute(C,R))
    except ImportError:r=dict(ok=False,code='E_ENGINE_MISSING',message='Pinned coherent proof backend needs PySCF 2.15.1/NumPy/SciPy')
    except (Error,SPError,SparseCCError) as e:r=dict(ok=False,code=e.code,message=str(e))
    except (ValueError,ArithmeticError,RuntimeError,np.linalg.LinAlgError) as e:r=dict(ok=False,code='E_NOCONV',message='Exact coherent affine cover not qualified: '+str(e))
    Path(out).write_bytes(tr.old._canonical(r))

BOOT='import sys;sys.path.insert(0,sys.argv[1]);from molviz.eom_six_electron_sp_stationary_coherent import worker;worker(*sys.argv[2:])'
def run(certificate,*,certificate_sha256,gradient_tolerance=1.5e-4,max_accepted_steps=3,initial_trust_bohr=old.DEFAULT_CAP,pyscf_python=None,timeout=480):
    R=old.request(certificate_sha256,gradient_tolerance,max_accepted_steps,initial_trust_bohr)
    C=sel.load_certificate(certificate,certificate_sha256)
    need(type(timeout) is int and 5<=timeout<=1200,'Use an explicit coherent worker timeout from 5 to 1200 seconds','E_USAGE')
    back=sys.executable if pyscf_python is None else os.fspath(pyscf_python)
    need(os.path.isabs(back) and Path(back).is_file(),'Use an absolute pinned PySCF backend interpreter','E_ENGINE_MISSING')
    base=Path(__file__).resolve().parents[1]
    with TemporaryDirectory(prefix='molviz-coherent-affine-') as tmp:
        p,q,o=[Path(tmp)/n for n in ('selection','request','result')]
        p.write_bytes(tr.old._canonical(C));q.write_bytes(tr.old._canonical(R))
        en=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',
                PYTHONDONTWRITEBYTECODE='1',TMPDIR=tmp,PYSCF_TMPDIR=tmp)
        try:
            s=subprocess.run([back,'-I','-c',BOOT,str(base),str(p),str(q),str(o)],cwd=tmp,env=en,
                               stdin=subprocess.DEVNULL,capture_output=True,timeout=timeout)
        except subprocess.TimeoutExpired:raise Error('E_TIMEOUT','Coherent affine calculation timed out; no unchecked geometry returned') from None
        except (OSError,ValueError):raise Error('E_ENGINE_MISSING','Pinned coherent proof backend unavailable') from None
        need(s.returncode==0 and o.is_file() and 0<o.stat().st_size<=8*2**20,'Missing or excessive coherent proof worker receipt')
        try:r=json.loads(o.read_bytes(),object_pairs_hook=tr.old._pairs)
        except (ValueError,UnicodeError,RecursionError):raise Error('E_COMPUTE','Invalid coherent proof worker JSON') from None
    need(type(r) is dict and type(r.get('ok')) is bool,'Malformed coherent proof worker envelope')
    if not r['ok']:raise Error(r['code'],r['message'])
    return verify(C,R,r)
