"""Strict fixed-origin spin/geometry proof chain for at most two p-AO 6e steps."""
import copy
import hashlib
from importlib.resources import files
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
import numpy as np
from . import sparse_six_electron_sp_public as public
from . import eom_six_electron_sp_step as one
from .sparse_six_electron_trajectory import compact,membership,save_checkpoint
from .eom_six_electron_sp_triatomic_model import SixSP,internal_basis
from .eom_six_electron_sp_gradient import gradients
from .eom_six_electron_path_core import endpoint,SPAD
from .eom_four_electron_descent import path_rows
from .sparse_four_electron_cc import SparseCCError
from .cartesian_sp_integrals import SPError

old,Error=public.old,public.Error
INPUT='molviz.sparse-six-electron-sp-eom-opt/1'
RESULT='molviz.sparse-six-electron-sp-eom-opt-result/1'
CHECK='molviz.sparse-six-electron-sp-eom-opt-checkpoint/1'
PROTO='six-electron-p-fixed-origin-occupation-Schur-chart/1'
TL='gradient_tolerance_hartree_per_bohr'
STA=('iteration_limit','gradient_tolerance_met','gradient_bound_unresolved','step_not_qualified')
CAP=8*2**20
DIGEST=re.compile(r'[0-9a-f]{64}\Z')
LIMITS=('0–2 exact-order short guarded steps in the nonlinear three-site all-electron six-electron seven-Cartesian-AO '
        'STO-3G singlet EOM-EE-CCSD model; accepted prefixes only. No stationary minimum, broad p-AO support, Windows, '
        'physical crossing inference from exhausted steps, or formally outward-rounded floating arithmetic.')
MODULES=('eom_six_electron_sp_trajectory','sparse_six_electron_sp_public','eom_six_electron_sp_step',
    'eom_six_electron_sp_triatomic_model','eom_six_electron_sp_graph','eom_six_electron_sp_gradient','eom_six_electron_sp_bounds',
    'sparse_six_electron_trajectory','eom_six_electron_path_core','sparse_six_electron_nuclear','sparse_six_electron_cc',
    'sparse_four_electron_cc','cartesian_sp_integrals','eom_sparse_sp_affine','eom_sparse_sp_triatomic_model',
    'eom_sparse_sp_diatomic_model','eom_four_electron_interval','eom_four_electron_determinants',
    'eom_four_electron_descent','eom_four_electron_adjoint','eom_four_electron_segment','eom_cartesian')

def need(v,s,code='E_COMPUTE'):
    old._need(bool(v),s,code)

def task(t):
    if isinstance(t,(str,os.PathLike)):
        try:t=old._read(t)
        except (OSError,ValueError,UnicodeError,RecursionError):raise Error('E_INPUT','Cannot resolve strict p-AO optimization input') from None
    need(type(t) is dict and set(t)==public.SCHEMA|{TL} and t.get('schema')==INPUT,
         'Expected strict six-electron p-AO optimization schema','E_USAGE')
    n,tol=t['accepted_step_limit'],t[TL]
    need(type(n) is int and 0<=n<=2 and old._number(tol) and 1.e-6<=tol<=1.,
         'Use 0–2 total accepted steps and a declared 1e-6–1 Ha/Bohr internal norm tolerance','E_USAGE')
    j=public.task(dict({k:t[k] for k in public.SCHEMA},schema=public.INPUT,accepted_step_limit=0))
    return dict(j,schema=INPUT,accepted_step_limit=n,**{TL:float(tol)})

def problem(t):
    return {k:v for k,v in t.items() if k!='accepted_step_limit'}

def digest(x):return old._digest(x)
def start_hash(t,c,H,n):return digest(dict(protocol=PROTO,problem=problem(t),origin_chart=c,exact_origin_frame=H,node=n))
def next_hash(old_link,S,N):return digest(dict(previous=old_link,step=S,node=N))

def chart(B):
    import scipy,pyscf
    root=files('molviz');mod={s:hashlib.sha256(root.joinpath(s+'.py').read_bytes()).hexdigest() for s in MODULES}
    return digest(dict(protocol=PROTO,labels=B.labels,charge=B.charge,origin_xyz=B.p0.tolist(),rank=B.root+1,
              coefficients=B.C0.tolist(),root_basis='complete localized spin-singlet 90 SD',versions=[sys.version.split()[0],
              np.__version__,scipy.__version__,pyscf.__version__],verified_scientific_sources=mod))

def model(base,x,y,seed):
    B=copy.copy(base);B.p0=x;B.p1=y;B.delta=y-x
    B.cache={-1.:dict(x=np.array(seed['rhf_state']),t=np.array(seed['cc_state']))}
    B.last_cell_failure=None
    return B

def norm_bounds(D):
    c=np.array([a['center'] for a in D]);z=np.array([a['radius'] for a in D])
    return [max(0.,float(np.linalg.norm(np.maximum(abs(c)-z,0.)))-1.e-11),float(np.linalg.norm(abs(c)+z))+1.e-11]

def localize(base,x,seed):
    B=model(base,x,x,seed);P=B.cell(0.,0.)
    need(P is not None,'No localized same-chart p-AO landmark: '+str(B.last_cell_failure),'E_NOCONV')
    g=gradients(B,P,0.);e=endpoint(B,0.,P);R,U=internal_basis(x)
    f=np.array(g['cartesian_gradient_hartree_per_bohr']).ravel()
    D=[]
    for V in U.T:
        E=endpoint(B,0.,P,V.reshape(3,3))
        a,w=E['directional_center_hartree'],E['directional_radius_hartree']+SPAD
        need(abs(float(V@f)-a)<w,'Local relaxed gradient leaves the same-root projected norm enclosure','E_NOCONV')
        D.append(dict(direction=V.tolist(),center=a,radius=w))
    return dict(geometry_bohr=x.tolist(),point=compact(P),gradient=g,energy=e,
                projected_norm=float(np.linalg.norm(U.T@f)),projected_norm_interval=norm_bounds(D),internal_directions=D)

N0=16
def whole(M):
    # Evaluating a coarse parent can only choose a split; it never proves a
    # child. Start with a deterministic dyadic cover to avoid repeatedly
    # spending work on predictably too-wide p boxes. Charge all untested
    # ancestors to the previous 255-node structural budget anyway.
    T=[(a/N0,(a+1)/N0,4) for a in reversed(range(N0))]
    cells=[];computed=0
    while T:
        a,b,d=T.pop();computed+=1
        need(d<=12 and computed+N0-1<=255,
             'Fixed p-AO whole-chord dyadic proof budget exhausted; no crossing inferred','E_NOCONV')
        p=M.cell(a,b)
        if p is None:
            c=.5*(a+b);T.extend([(c,b,d+1),(a,c,d+1)])
        else:cells.append(p)
    W=[M.witness(0.,[(cells[0],-1.)])]
    W.extend(M.witness(a['t1'],[(a,1.),(b,-1.)]) for a,b in zip(cells,cells[1:]))
    W.append(M.witness(1.,[(cells[-1],1.)]))
    need(all(k is not None for k in W),'Same-stationary-branch proof cells did not glue; no crossing inferred','E_NOCONV')
    return computed,cells,W

def make_step(t,base,A):
    x=np.array(A['geometry_bohr']);g=A['gradient'];cap=t['max_cartesian_atom_step_bohr']
    y,d,f,_=one.direction(x,g,cap);dist,pair,angle=one.geometry(x,y)
    M=model(base,x,y,A['point']);Q=M.cell(0.,0.)
    lo=endpoint(M,0.,Q,d);dl,dh=one.bounds(lo,'directional');dot=float(np.sum(f*d));imp=M.derivative(0.)['excited_total_derivative_hartree']
    need(dl<dot<dh<0. and abs(dot-imp)<3.e-8 and one.contains(lo,'energy',g['excited_total_hartree']),
         'New same-state slope interval is not strictly descending or fails the relaxed-gradient check','E_NOCONV')
    spent,C,W=whole(M);P=path_rows(C)
    A0=membership(A['point'],P[0],-1.);Q0=membership(compact(Q),P[0],-1.)
    need(min(*A0.values(),*Q0.values())>0.,'Previous localized point and new signed slope witness must bind the first cell','E_NOCONV')
    # Both uninterrupted and resumed execution use this identical direction-
    # independent landing. The previous direction's numerical derivative is not reused.
    L=localize(base,y,W[-1]);B0=membership(L['point'],P[-1],1.);hi=L['energy']
    need(min(B0.values())>0.,'Independently re-localized landed gradient is not in the last cell','E_NOCONV')
    m=one.bounds(lo,'energy')[0]+one.ARM*dl-one.bounds(hi,'energy')[1]
    need(m>one.MARGIN and one.contains(hi,'energy',L['gradient']['excited_total_hartree']),
         'Strict joined-chord Armijo enclosure did not close, or landed energy left its witness','E_NOCONV')
    return L,dict(ok=True,start_geometry_bohr=x.tolist(),landed_geometry_bohr=y.tolist(),displacement_bohr=d.tolist(),cap=cap,
       max_atom_displacement_bohr=float(np.max(np.linalg.norm(d,axis=1))),nuclear_clearance_lower_bohr=dist,
       largest_endpoint_pair_change_bohr=pair,whole_triangle_sine_lower=angle,path_cells_visited=spent,path_cells_accepted=len(P),
       initial_dyadic_prepartition=N0,logical_full_tree_count=spent+N0-1,
       rhf_ccsd_eom_cells=P,retained_shared_witnesses=W,old_local_in_first=A0,slope_local_in_first=Q0,landed_local_in_last=B0,
       initial_slope_point=compact(Q),landed_point=L['point'],initial_enclosure=lo,final_enclosure=hi,landed_gradient=L['gradient'],
       point_gradient_signed_slope=dot,independent_implicit_signed_slope=imp,armijo_c=one.ARM,strict_Armijo_margin=float(m),
       native_excited_energy_change_Ha=L['gradient']['excited_total_hartree']-g['excited_total_hartree'],
       whole_root_gap_lower_Ha=min(q['separated_by'] for q in P),
       whole_normalized_left_right_lower=min(q['normalized_left_right_lower'] for q in P),
       whole_aufbau_gap_lower=min(q['aufbau_gap_lower_hartree'] for q in P),native_reference_frame=base.C0.tolist())

def terminal(t,c):
    L=c['nodes'][-1];b=L['projected_norm_interval'][1]
    if b<=t[TL]:return 'gradient_tolerance_met'
    if L['projected_norm']<=t[TL]:return 'gradient_bound_unresolved'
    if len(c['steps'])>=t['accepted_step_limit']:return 'iteration_limit'
    return 'step_not_qualified'

def calculate(t,prior):
    x=public.geometry(t);base=SixSP([a['symbol'] for a in t['atoms']],t['charge'],x,t['singlet_rank'])
    ci=chart(base);C0=base.C0.tolist()
    orig=dict(rhf_state=[0.]*12,cc_state=[0.]*90)
    if prior is None:
        A=localize(base,x,orig)
        need(max(abs(k) for k in A['point']['rhf_state'])+1.e-11<A['point']['rhf_radius'],
             'Input stationary RHF does not bind the admitted exact initial fixed frame','E_NOCONV')
        c=dict(schema=CHECK,protocol=PROTO,problem=problem(t),chart_sha256=ci,initial_mo_frame=C0,
               nodes=[A],steps=[],links_sha256=[start_hash(t,ci,C0,A)])
    else:
        check_checkpoint(t,prior,'E_INPUT')
        need(prior['chart_sha256']==ci and old._same(prior['initial_mo_frame'],C0),
             'Restored solver or original exact MO gauge differs; no refit of the landed reference','E_INPUT')
        c=copy.deepcopy(prior);A=c['nodes'][-1]
        W=c['steps'][-1]['retained_shared_witnesses'][-1] if c['steps'] else orig
        L=localize(base,np.array(A['geometry_bohr']),W)
        need(old._same(A,L),'Recomputed landed p-AO stationarity, energy, eigenbranch or analytic gradient differs','E_INPUT')
    last_failure=None
    while terminal(t,c)=='step_not_qualified':
        try:L,S=make_step(t,base,c['nodes'][-1])
        except (Error,SPError,SparseCCError) as e:
            if e.code not in ('E_USAGE','E_NOCONV'):raise
            last_failure=dict(code=e.code,message=str(e));break
        c['links_sha256'].append(next_hash(c['links_sha256'][-1],S,L));c['nodes'].append(L);c['steps'].append(S)
    A=c['nodes'][-1]
    return dict(ok=True,schema=RESULT,request=t,request_sha256=digest(t),status=terminal(t,c),limits=LIMITS,
                checkpoint=c,checkpoint_sha256=digest(c),restart_prefix_steps=len(prior['steps']) if prior is not None else 0,
                accepted_steps=len(c['steps']),last_verified_geometry_bohr=A['geometry_bohr'],
                last_verified_excited_total_hartree=A['gradient']['excited_total_hartree'],next_step_refusal=last_failure)

def check_point(a):
    need(old._list(a['rhf_state'],12) and old._list(a['cc_state'],90)
         and 0.<a['rhf_radius']<=.023 and 0.<a['cc_radius']<=.055 and a['root_radius']>0.
         and a['root_exclusion_radius']-a['root_radius']>=.0005 and a['normalized_left_right_lower']>=.12
         and a['aufbau_gap_lower_hartree']>.015 and min(a['real_collinear_curvature_lower'],a['imag_collinear_curvature_lower'])>.025,
         'Nonpassing stored p-AO local 12/90 point bounds')
    for w,u,q in (('hf_eta','rhf_radius','hf_q'),('cc_eta','cc_radius','cc_q')):
        need(0.<=a[q]<.85 and 0.<a[w]+a[q]*a[u]<a[u],'Nonpassing stored localized stationary contraction')

def check_node(n):
    P=n['point'];check_point(P);x=np.array(n['geometry_bohr']);R,U=internal_basis(x);E=n['energy'];g=n['gradient']
    a,f=[np.array(g[k]) for k in ('cartesian_gradient_hartree_per_bohr','forward_cartesian_gradient_hartree_per_bohr')]
    v=abs(a-f);e=g['adjoint_forward_errors']
    need(a.shape==f.shape==(3,3) and np.isfinite(a).all() and np.isfinite(f).all()
        and E['energy_radius_hartree']>SPAD and one.contains(E,'energy',g['excited_total_hartree'])
        and abs(g['excitation_hartree']-P['root_center'])<P['root_radius']
        and float(np.max(v))==g['forward_agreement_hartree_per_bohr']<3.e-8
        and float(np.max(abs(R.T@a.ravel())))==g['nuclear_rigid_residual']<3.e-8
        and .12<g['native_normalized_left_right']<=1.+1.e-14 and g['native_gap_hartree']>.0005
        and 0.<=g['spin_square_residual']<1.e-8 and 0.<=g['stationary_CCSD_residual']<3.e-12
        and set(e)=={'rhf_adjoint','cc_adjoint','rhf_forward','cc_forward'} and all(0.<=k<2.e-9 for k in e.values()),
        'Stored analytic p-AO root response or rigid gradient failed')
    D=n['internal_directions']
    need(type(D) is list and len(D)==3 and all(old._list(k['direction'],9)
         and old._number(k['center']) and old._number(k['radius']) and k['radius']>SPAD for k in D),
         'Incomplete exactly three-direction rigid-free gradient proof')
    Z=np.column_stack([k['direction'] for k in D]);need(np.max(abs(Z.T@Z-np.eye(3)))<1.e-11
      and np.max(abs(R.T@Z))<1.e-11 and n['projected_norm']==float(np.linalg.norm(U.T@a.ravel()))
      and n['projected_norm_interval']==norm_bounds(D)
      and all(abs(float(w)-k['center'])<k['radius'] for w,k in zip(Z.T@a.ravel(),D)),
      'Projected gradient stopping bounds fail to span/contain the actual free subspace')

def check_checkpoint(t,c,code='E_COMPUTE'):
    try:
        need(type(c) is dict and set(c)=={'schema','protocol','problem','chart_sha256','initial_mo_frame','nodes','steps','links_sha256'}
             and c['schema']==CHECK and c['protocol']==PROTO and old._same(c['problem'],problem(t))
             and type(c['chart_sha256']) is str and DIGEST.fullmatch(c['chart_sha256']),
             'Checkpoint method/basis/ordered origin/tolerance/protocol or proof type differs')
        A,S,V=c['nodes'],c['steps'],c['links_sha256']
        H=c['initial_mo_frame']
        need(type(H) is list and len(H)==7 and all(old._list(q,7) for q in H) and type(A) is type(S) is type(V) is list
          and len(A)==len(V)==len(S)+1 and len(S)<=t['accepted_step_limit']
          and A[0]['geometry_bohr']==public.geometry(t).tolist(),
          'Checkpoint is not a complete prefix for the original ordered nuclear problem')
        for j,n in enumerate(A):
            check_node(n)
            if j==0:
                need(max(abs(k) for k in n['point']['rhf_state'])+1.e-11<n['point']['rhf_radius']
                     and V[0]==start_hash(t,c['chart_sha256'],H,n),'Origin reference or proof-chain hash differs')
            else:
                q=S[j-1];p=A[j-1]
                for a in (q['initial_slope_point'],q['landed_point']):check_point(a)
                need(q['initial_dyadic_prepartition']==N0 and q['path_cells_visited']==2*q['path_cells_accepted']-N0
                     and q['logical_full_tree_count']==q['path_cells_visited']+N0-1<=255,
                     'Actual cell evaluations or charged dyadic tree budget was misreported')
                # The exact predecessor verifier's count assumes a
                # traversal from one root. It consumes the logical count,
                # while the public trajectory records real evaluations.
                verify_step=dict(q,path_cells_visited=q['logical_full_tree_count'])
                one.verify(t,dict(step=verify_step,admitted_point=p['point'],simultaneous_full_gradient=p['gradient'],
                             coordinates_bohr=p['geometry_bohr'],held_fixed_reference_frame=H))
                need(q['landed_geometry_bohr']==n['geometry_bohr'] and old._same(q['landed_point'],n['point'])
                  and old._same(q['landed_gradient'],n['gradient']) and old._same(q['final_enclosure'],n['energy'])
                  and V[j]==next_hash(V[j-1],q,n),'Accepted step lands on a different point or invalid chain link')
    except (Error,KeyError,ArithmeticError,IndexError,ValueError,TypeError,RecursionError) as e:
        raise Error(code,'p-AO checkpoint validation failed: '+str(e)) from None
    return c

def verify(t,r,prior=None):
    try:
        need(type(r) is dict and r['ok'] is True and r['schema']==RESULT and old._same(r['request'],t)
             and r['request_sha256']==digest(t) and r['limits']==LIMITS,'Wrong p-AO trajectory request, method or status proof')
        c=check_checkpoint(t,r['checkpoint']);A=c['nodes'][-1];prefix=0 if prior is None else len(prior['steps'])
        need(r['checkpoint_sha256']==digest(c) and r['restart_prefix_steps']==prefix and r['accepted_steps']==len(c['steps'])
             and r['last_verified_geometry_bohr']==A['geometry_bohr'] and r['last_verified_excited_total_hartree']==A['gradient']['excited_total_hartree'],
             'Accepted prefix, count or exact landed geometry mismatch')
        if prior is not None:
            need(c['chart_sha256']==prior['chart_sha256'] and old._same(c['initial_mo_frame'],prior['initial_mo_frame'])
                 and old._same(c['nodes'][:prefix+1],prior['nodes']) and old._same(c['steps'][:prefix],prior['steps'])
                 and c['links_sha256'][:prefix+1]==prior['links_sha256'],'A resumed result mutated an already accepted prefix')
        status=terminal(t,c);f=r['next_step_refusal']
        need(status==r['status'] and (isinstance(f,dict) if status=='step_not_qualified' else f is None),
             'Stopping status differs from bounded norm, limit or attempted scientific refusal')
        if f is not None:
            need(set(f)=={'code','message'} and f['code'] in ('E_NOCONV','E_USAGE') and type(f['message']) is str and 0<len(f['message'])<=2000,
                 'Invalid local failure receipt')
        return r
    except (Error,KeyError,ArithmeticError,IndexError,ValueError,TypeError,RecursionError) as e:
        raise Error('E_COMPUTE','Malformed native p-AO trajectory: '+str(e)) from None

def load_checkpoint(t,path,pin):
    need(type(pin) is str and DIGEST.fullmatch(pin),'Use an exact caller-pinned lowercase checkpoint SHA-256','E_INPUT')
    try:
        with open(path,'rb') as f:b=f.read(CAP+1)
        if not 0<len(b)<=CAP or hashlib.sha256(b).hexdigest()!=pin:raise ValueError('exact checkpoint bytes differ from caller pin')
        c=json.loads(b,object_pairs_hook=old._pairs)
        if old._canonical(c)!=b:raise ValueError('checkpoint is not canonical raw bytes')
    except (OSError,UnicodeError,ValueError,TypeError,RecursionError) as e:
        raise Error('E_INPUT','Cannot bind p-AO checkpoint: '+str(e)) from None
    return check_checkpoint(t,c,'E_INPUT')

def worker(inp,out,checkpoint,pin):
    try:
        t=task(inp);r=calculate(t,load_checkpoint(t,checkpoint,pin) if checkpoint else None)
    except ImportError:r=dict(ok=False,code='E_ENGINE_MISSING',message='Pinned PySCF 2.15.1/NumPy/SciPy required')
    except (Error,SPError,SparseCCError) as e:r=dict(ok=False,code=e.code,message=str(e))
    except (ValueError,ArithmeticError,RuntimeError,np.linalg.LinAlgError) as e:
        r=dict(ok=False,code='E_NOCONV',message='p-AO same-branch continuation did not close: '+str(e))
    Path(out).write_bytes(old._canonical(r))
BOOT='import sys;sys.path.insert(0,sys.argv[1]);from molviz.eom_six_electron_sp_trajectory import worker;worker(*sys.argv[2:])'

def run(t,*,pyscf_python=None,timeout=600,checkpoint_in=None,checkpoint_sha256=None,checkpoint_out=None):
    t=task(t);need(type(timeout) is int and 5<=timeout<=840,'p-AO trajectory timeout must be 5–840 seconds','E_USAGE')
    need((checkpoint_in is None)==(checkpoint_sha256 is None),'Exact checkpoint input and external byte pin are required together','E_INPUT')
    prior=load_checkpoint(t,checkpoint_in,checkpoint_sha256) if checkpoint_in is not None else None
    if checkpoint_out is not None:
        try:p=Path(checkpoint_out);available=p.parent.is_dir() and not os.path.lexists(p)
        except (OSError,ValueError,TypeError):available=False
        need(available,'A new checkpoint output path in an existing directory is required','E_INPUT')
    back=os.fspath(pyscf_python) if pyscf_python is not None else sys.executable
    need(os.path.isabs(back) and Path(back).is_file(),'Use the exact absolute pinned PySCF backend path','E_ENGINE_MISSING')
    base=Path(__file__).resolve().parents[1]
    with TemporaryDirectory(prefix='molviz-six-sp-opt-') as tmp:
        I,O,C=[Path(tmp)/s for s in ('input.json','result.json','old.json')]
        I.write_bytes(old._canonical(t))
        if prior is not None:C.write_bytes(old._canonical(prior))
        env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',
                 PYTHONDONTWRITEBYTECODE='1',TMPDIR=tmp,PYSCF_TMPDIR=tmp)
        try:w=subprocess.run([back,'-I','-c',BOOT,str(base),str(I),str(O),str(C) if prior is not None else '',
                              checkpoint_sha256 or ''],cwd=tmp,env=env,stdin=subprocess.DEVNULL,capture_output=True,timeout=timeout)
        except subprocess.TimeoutExpired:raise Error('E_TIMEOUT','p-AO continuation exceeded limit; no unsealed prefix published') from None
        except (OSError,ValueError):raise Error('E_ENGINE_MISSING','Pinned backend unavailable') from None
        need(w.returncode==0 and O.is_file() and 0<O.stat().st_size<=CAP,'Missing or excessive p-AO trajectory receipt')
        try:r=json.loads(O.read_bytes(),object_pairs_hook=old._pairs)
        except (ValueError,TypeError,UnicodeError,RecursionError):raise Error('E_COMPUTE','Undecodable p-AO trajectory receipt') from None
    if not r.get('ok'):raise Error(r['code'],r['message'])
    r=verify(t,r,prior)
    if checkpoint_out is not None:save_checkpoint(r['checkpoint'],p)
    return r
