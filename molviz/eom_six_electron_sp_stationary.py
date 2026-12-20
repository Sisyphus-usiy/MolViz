"""Adaptive, provenance-bound all-internal-coordinate stationary EOM search."""
import hashlib,json,os,sys,subprocess
from importlib.resources import files
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from . import eom_six_electron_sp_trajectory as tr
from . import eom_six_electron_sp_selection as sel
from . import eom_six_electron_sp_stationary_bounds as bd
from .eom_six_electron_sp_triatomic_model import SixSP
from .eom_six_electron_sp_gradient import gradients
from .eom_six_electron_path_core import endpoint,SPAD
from .eom_four_electron_descent import path_rows,verify_chord
from .cartesian_sp_integrals import SPError
from .sparse_four_electron_cc import SparseCCError

RESULT='molviz.sparse-six-electron-sp-selected-stationary/1'
POLICY='full-3D-selected-root-adaptive-positive-definite-curvature-model/1'
LIMITS=('Finite all-three-internal-coordinate numerical stationarity test on the admitted six-electron '
        'nonlinear H/He/Li/Be Cartesian STO-3G singlet EOM-EE-CCSD root only. '
        'Numerical interval arithmetic with explicit slack, not formally outward rounded. '
        'Curvature matrices are predictors, not a proof of a minimum, and no relaxed emission is implied.')
H=.003
DLOW=.006
MIN_CAP=.001
MAX_CAP=.028
DEFAULT_CAP=.020
Error=tr.Error
need=tr.need
def mx(x):return float(np.max(abs(x)))
def g(A):return np.array(A['gradient']['cartesian_gradient_hartree_per_bohr'])
def xyz(A):return np.array(A['geometry_bohr'])

def request(rpin,tol,max_steps,initial_trust):
    need(type(rpin) is str and sel.PAT.fullmatch(rpin) and tr.old._number(tol) and 2.e-5<=tol<=2.e-4
      and type(max_steps) is int and 0<=max_steps<=4 and tr.old._number(initial_trust) and .006<=initial_trust<=.024,
      'Use a selected certificate pin, 0–4 accepted steps, a 2e-5–2e-4 Ha/Bohr full gradient tolerance and .006–.024 Bohr initial trust radius','E_USAGE')
    return dict(selection_certificate_sha256=rpin,gradient_tolerance_hartree_per_bohr=float(tol),
                max_accepted_steps=max_steps,initial_trust_bohr=float(initial_trust))

def new_code():
    d=files('molviz')
    return tr.digest({n:hashlib.sha256(d.joinpath(n+'.py').read_bytes()).hexdigest()
          for n in ('eom_six_electron_sp_stationary','eom_six_electron_sp_stationary_bounds')})

def at(base,x,seed):
    M=tr.model(base,x,x,seed);P=M.cell(0.,0.)
    need(P is not None,'Stationary optimizer did not obtain a local same-chart electronic contraction: '+str(M.last_cell_failure),'E_NOCONV')
    Q,who=bd.tight(M,P)
    F=gradients(M,P,0.)
    _,U=tr.internal_basis(x);a=U.T@np.array(F['cartesian_gradient_hartree_per_bohr']).ravel()
    V=[bd.derivative(M,Q,u.reshape(3,3)) for u in U.T]
    need(all(abs(k-z['center'])<z['radius'] for k,z in zip(a,V)),
          'Projected native Jacobian/adjoint checks lie outside the separate signed directional enclosure','E_NOCONV')
    E=bd.total_energy(M,Q)
    need(tr.one.contains(E,'energy',F['excited_total_hartree']),
          'Tight energy and analytic point do not identify the same excited state','E_NOCONV')
    return dict(geometry_bohr=x.tolist(),point=tr.compact(P),tight_point=tr.compact(Q),refinement=who,gradient=F,energy=E,
       internal_directions=V,projected_norm=float(np.linalg.norm(a)),projected_norm_interval=tr.norm_bounds(V))

def spectral_probe(base,A,v):
    x=xyz(A);P=A['point']
    M=tr.model(base,x+v,x+v,P);Q=M.cell(0.,0.)
    need(Q is not None and abs(Q['center']-P['root_center'])+Q['radius']+sel.PAD<P['root_exclusion_radius'],
         'Predictor stencil has no locally compatible isolated root; it is not an accepted step','E_NOCONV')
    return dict(displacement_bohr=v.tolist(),point=tr.compact(Q),
                cartesian_gradient_hartree_per_bohr=gradients(M,Q,0.)['cartesian_gradient_hartree_per_bohr'])

def predictor(base,A):
    R,U=tr.internal_basis(xyz(A));output=[]
    try:
        for u in U.T:
            v=H*u.reshape(3,3)
            output.append([spectral_probe(base,A,-v),spectral_probe(base,A,+v)])
    except (Error,SPError,SparseCCError) as e:
        if e.code!='E_NOCONV':raise
        return dict(method='scaled-identity-fallback',samples=[],failure=str(e),matrix=(.12*np.eye(3)).tolist())
    return dict(method='central-analytic-projected-gradient-predictor',
       samples=output,failure=None,matrix=prediction_matrix(A,output).tolist())

def prediction_matrix(A,samples):
    _,U=tr.internal_basis(xyz(A));M=np.column_stack([
         U.T@(np.array(b['cartesian_gradient_hartree_per_bohr'])-a['cartesian_gradient_hartree_per_bohr']).ravel()/(2*H)
         for a,b in samples])
    return .5*(M+M.T)

def direct(A,B,trust):
    R,U=tr.internal_basis(xyz(A));H0=np.array(B['matrix']);e,V=np.linalg.eigh(H0)
    gp=U.T@g(A).ravel()
    Z=(V*np.maximum(e,DLOW))@V.T
    w=-np.linalg.solve(Z,gp)
    d=U@w
    maximum=float(np.max(np.linalg.norm(d.reshape(3,3),axis=1)))
    need(maximum>1.e-10,'No resolvable finite curvature-guided displacement','E_NOCONV')
    factor=min(1.,trust/maximum);r=factor*w
    implied=float(-(gp@r+.5*r@Z@r))
    need(implied>0. and float(gp@r)<0.,'Regularized curvature predictor did not choose a strict descent direction','E_NOCONV')
    return np.array((U@r).reshape(3,3)),implied,e.tolist()

def trust_after(trust,ratio,near):
    if ratio<.25:return max(MIN_CAP,.5*trust)
    if ratio>.70 and near>.91*trust:return min(MAX_CAP,1.55*trust)
    return trust

def qualify(base,A,B,radius):
    x=xyz(A);v,pred,eig=direct(A,B,radius);y=x+v;d=y-x
    clear,pair,sine=tr.one.geometry(x,y);R,U=tr.internal_basis(x)
    need(mx(R.T@d.ravel())<tr.one.GPAD,'Curvature displacement contains a rigid Cartesian direction','E_NOCONV')
    M=tr.model(base,x,y,A['point'])
    a,b=M.cell(0.,0.),M.cell(1.,1.)
    need(a is not None and b is not None,'Trust trial endpoint lacks a resolvable same-chart RHF, CC or root box','E_NOCONV')
    Qa,_=bd.tight(M,a);Qb,_=bd.tight(M,b)
    lo=bd.total_energy(M,Qa,0.);hi=bd.total_energy(M,Qb,1.)
    S=bd.derivative(M,Qa,d)
    dl,dh=S['center']-S['radius'],S['center']+S['radius'];signed=float(np.sum(g(A)*d))
    implicit=M.derivative(0.)['excited_total_derivative_hartree']
    loose=tr.one.bounds(lo,'energy')[0]+tr.one.ARM*dl-tr.one.bounds(hi,'energy')[1]
    need(dl<signed<dh<0. and abs(implicit-signed)<3.e-8 and dl<implicit<dh and loose>tr.one.MARGIN,
        'Curvature proposal cannot enclose both a negative slope and quantitative decrease before whole-path qualification','E_NOCONV')
    count,cells,wit=tr.whole(M);C=path_rows(cells)
    near0=tr.membership(A['tight_point'],C[0],-1.)
    near1=tr.membership(tr.compact(Qa),C[0],-1.)
    L=at(base,y,wit[-1]); near2=tr.membership(L['tight_point'],C[-1],1.)
    real=tr.one.bounds(lo,'energy')[0]+tr.one.ARM*dl-tr.one.bounds(L['energy'],'energy')[1]
    need(min(*near0.values(),*near1.values(),*near2.values())>0. and real>tr.one.MARGIN,
       'Tight endpoint proofs do not join the same older whole root or signed Armijo failed (no move accepted)','E_NOCONV')
    delta=L['gradient']['excited_total_hartree']-A['gradient']['excited_total_hartree']
    ratio=-delta/pred;near=float(np.max(np.linalg.norm(d,axis=1)))
    row=dict(start_geometry_bohr=x.tolist(),landed_geometry_bohr=y.tolist(),displacement_bohr=d.tolist(),
        attempt_trust_bohr=radius,next_trust_bohr=trust_after(radius,ratio,near),prediction_approx_eigenvalues=eig,
        trial_prediction_hartree=pred,observed_over_predicted_ratio=ratio,raw_excited_decrease_hartree=delta,
        max_atom_displacement_bohr=near,clearance_lower_bohr=clear,meaningful_pair_change_bohr=pair,triangle_sine_lower=sine,
        path_cells_accepted=len(C),path_cells_evaluated=count,rhf_ccsd_eom_cells=C,retained_shared_witnesses=wit,
        whole_root_gap_hartree=min(k['separated_by'] for k in C),
        whole_left_right_lower=min(k['normalized_left_right_lower'] for k in C),
        linked_start=near0,linked_slope=near1,linked_landed=near2,
        slope_point=tr.compact(Qa),initial_energy=lo,final_energy=L['energy'],initial_signed_slope_enclosure=S,
        positive_strict_Armijo_margin_hartree=real,point_signed_slope_hartree=signed,
        independent_forward_signed_slope_hartree=float(implicit))
    return L,row

def finish(A,R,accepted,failed):
    tol=R['gradient_tolerance_hartree_per_bohr']
    if A['projected_norm_interval'][1]<=tol:return 'full_internal_gradient_tolerance_met'
    if A['projected_norm']<=tol:return 'numerical_gradient_below_tolerance_but_enclosure_unresolved'
    if failed:return 'no_qualified_adaptive_step'
    if accepted>=R['max_accepted_steps']:return 'accepted_step_budget_exhausted'
    return None

def calculate(C,R):
    X=np.array(C['original_geometry_bohr']);t=C['resolved_task']
    base=SixSP([k['symbol'] for k in t['atoms']],t['charge'],X,t['singlet_rank'])
    gauge=tr.chart(base)
    need(gauge==C['original_chart_sha256'] and tr.old._same(base.C0.tolist(),C['original_native_MO_frame']),
         'Initial selected certificate is not the original current native chart','E_INPUT')
    init=dict(rhf_state=[0.]*12,cc_state=[0.]*90)
    O=tr.localize(base,X,init)
    need(tr.old._same(O,C['original_trajectory_landmark']),'Original selected stationary electronic witness has changed','E_INPUT')
    A=at(base,X,init)
    need(tr.old._same(O['point'],A['point']),'Tight point differs from the original proven selected branch','E_INPUT')
    Q=[];nodes=[A];radius=R['initial_trust_bohr'];failure=None
    while finish(A,R,len(Q),False) is None:
        D=predictor(base,A);options=[]
        for _ in range(4):
            try:
                z,S=qualify(base,A,D,radius)
                S['curvature_predictor']=D;S['previous_refusals']=options
                Q.append(S);nodes.append(z);A=z;radius=S['next_trust_bohr'];break
            except (Error,SPError,SparseCCError) as e:
                if e.code not in ('E_NOCONV','E_USAGE'):raise
                options.append(dict(radius_bohr=radius,code=e.code,reason=str(e)))
                r=max(MIN_CAP,.5*radius)
                if r>=radius:
                    failure=dict(predictor=D,trial_refusals=options);break
                radius=r
        else:failure=dict(predictor=D,trial_refusals=options)
        if failure:break
    status=finish(A,R,len(Q),failure is not None)
    return dict(ok=True,schema=RESULT,policy=POLICY,limits=LIMITS,request=R,original_chart_sha256=gauge,
      original_root_rank=t['singlet_rank'],initial_excitation_window_hartree=C['request'][sel.WINDOW],
      original_MO_frame=base.C0.tolist(),stationary_source_sha256=new_code(),accepted_steps=len(Q),steps=Q,nodes=nodes,
      original_window_reselected=False,stationary_gradient_status=status,remaining_unaccepted_trials=failure,
      final_verified_geometry_bohr=A['geometry_bohr'],final_verified_excited_energy_hartree=A['gradient']['excited_total_hartree'],
      final_three_direction_gradient_norm_interval_hartree_per_bohr=A['projected_norm_interval'],certified_minimum=False)

def check_direction(D):
    need(type(D) is dict and set(D)=={'direction','center','radius','diagnostics'}
       and tr.old._list(D['direction'],9) and tr.old._number(D['center']) and tr.old._number(D['radius']) and D['radius']>SPAD,
       'Malformed signed stationary nuclear direction')
    aux=D['diagnostics']
    need(type(aux) is dict and set(aux)=={'L_radius_norm','R_radius_norm','CC_adjoint_norm_radius','RHF_adjoint_norm_radius','zeta_radius_max'}
         and all(tr.old._number(q) and 0.<=q<1.e4 for q in aux.values()),'Missing finite stationary derivative uncertainty diagnostics')

def check_node(A):
    P,Q=A['point'],A['tight_point']
    tr.check_point(P);tr.check_point(Q)
    x=xyz(A);R,U=tr.internal_basis(x)
    q=A['refinement']
    need(type(q) is dict and type(q.get('tight')) is bool,'Missing orbital-coherent CC contraction record')
    if q['tight']:
        need(P['rhf_radius']==Q['rhf_radius'] and P['rhf_state']==Q['rhf_state'] and P['cc_state']==Q['cc_state']
          and abs(P['root_center']-Q['root_center'])+Q['root_radius']+SPAD<P['root_exclusion_radius']
          and 0.<Q['cc_radius']<P['cc_radius'] and q['old_cc_ball']==P['cc_radius'] and q['new_cc_ball']==Q['cc_radius']
          and q['eta']==Q['cc_eta'] and q['cc_q']==Q['cc_q'] and q['old_root_rad']==P['root_radius'] and q['new_root_rad']==Q['root_radius'],
          'Tight contraction does not lie on the same original point/CC/root chart')
    else:need(tr.old._same(P,Q),'Reported nonrefinement changes the inherited point')
    G=A['gradient'];F=g(A)
    Z=np.array(G['forward_cartesian_gradient_hartree_per_bohr'])
    need(F.shape==Z.shape==(3,3) and np.isfinite(F).all() and np.isfinite(Z).all()
        and mx(F-Z)==G['forward_agreement_hartree_per_bohr']<3.e-8 and mx(R.T@F.ravel())==G['nuclear_rigid_residual']<3.e-8
        and .12<G['native_normalized_left_right']<=1.+1.e-14 and G['native_gap_hartree']>.0005
        and 0<=G['spin_square_residual']<1.e-8 and 0<=G['stationary_CCSD_residual']<3.e-12
        and all(0.<=q<2.e-9 for q in G['adjoint_forward_errors'].values())
        and abs(G['excitation_hartree']-Q['root_center'])<Q['root_radius']
        and tr.one.contains(A['energy'],'energy',G['excited_total_hartree']),
       'Stored analytic stationary-point gradient, energy or fractional electronic property outside validated ranges')
    D=A['internal_directions'];p=U.T@F.ravel()
    need(type(D) is list and len(D)==3,'Stopping condition did not span all three independent internal Cartesian directions')
    for j,v in enumerate(D):
        check_direction(v)
        need(v['direction']==U[:,j].tolist() and abs(p[j]-v['center'])<v['radius'],
            'Joint signed derivative proof does not span/contain the native projected internal norm')
    need(A['projected_norm']==float(np.linalg.norm(p)) and tr.norm_bounds(D)==A['projected_norm_interval'],
       'False gradient stopping interval')

def check_predictor(A,B):
    need(type(B) is dict and set(B)=={'method','samples','failure','matrix'},'Incomplete trust curvature predictor')
    r=B['samples'];_,U=tr.internal_basis(xyz(A))
    if B['method']=='central-analytic-projected-gradient-predictor':
        need(type(r) is list and len(r)==3 and B['failure'] is None,'Predictor omitted an internal direction')
        for u,(a,b) in zip(U.T,r):
            for v,k in ((a,-1.),(b,+1.)):
                p=v['point'];tr.check_point(p);q=A['point']
                need(v['displacement_bohr']==(k*H*u.reshape(3,3)).tolist() and np.array(v['cartesian_gradient_hartree_per_bohr']).shape==(3,3)
                   and np.isfinite(v['cartesian_gradient_hartree_per_bohr']).all()
                   and abs(p['root_center']-q['root_center'])+p['root_radius']+sel.PAD<q['root_exclusion_radius'],
                   'Predictor did not use the same separated spectral neighborhood')
        need(B['matrix']==prediction_matrix(A,r).tolist(),'Curvature predictor does not reproduce its three signed pairs')
    else:
        need(B['method']=='scaled-identity-fallback' and r==[] and type(B['failure']) is str and B['matrix']==(.12*np.eye(3)).tolist(),
            'Unverified curvature predictor or fallback')

def refusals(F,r):
    need(type(F) is list and len(F)<=4,'Invalid adaptive retry count')
    for q in F:
        need(type(q) is dict and set(q)=={'radius_bohr','code','reason'} and q['radius_bohr']==r
          and q['code'] in ('E_USAGE','E_NOCONV') and type(q['reason']) is str and len(q['reason'])>0,
          'Retry does not record genuine failed qualification at the prior allocated radius')
        r=max(MIN_CAP,.5*r)
    return r

def check_step(A,L,S,r):
    B=S['curvature_predictor'];check_predictor(A,B)
    u=refusals(S['previous_refusals'],r)
    x,y=xyz(A),xyz(L);v,p,e=direct(A,B,u);d=y-x;R,_=tr.internal_basis(x)
    C=S['rhf_ccsd_eom_cells']
    verify_chord(S)
    need(S['path_cells_evaluated']==2*len(C)-tr.N0 and S['path_cells_evaluated']+tr.N0-1<=255
         and all(q['norm_invariant_schur'] is True and q['neumann_margin']>0. and q['rouche_margin']>0.
             and q['aufbau_gap_lower_hartree']>.015 and all(tr.old._list(q[k],n) for k,n in
                 (('rho_center',12),('rho_slope',12),('amp_center',90),('amp_slope',90))) for q in C),
        'Adaptive step failed the original gap, RHF, CC, interval cover or logical budget')
    near=float(np.max(np.linalg.norm(d,axis=1)));clear,pair,sine=tr.one.geometry(x,y)
    need(u==S['attempt_trust_bohr'] and p==S['trial_prediction_hartree'] and e==S['prediction_approx_eigenvalues']
       and near==S['max_atom_displacement_bohr']<=u+tr.one.GPAD and mx(R.T@d.ravel())<tr.one.GPAD
       and y.tolist()==(x+v).tolist() and S['start_geometry_bohr']==x.tolist() and S['landed_geometry_bohr']==y.tolist()
       and d.tolist()==S['displacement_bohr'] and (clear,pair,sine)==(S['clearance_lower_bohr'],S['meaningful_pair_change_bohr'],S['triangle_sine_lower']),
       'Trajectory endpoint or predicted 3D trust step did not reproduce')
    tr.check_point(S['slope_point'])
    for P,Z,k,v0 in ((A['tight_point'],C[0],-1.,'linked_start'),(S['slope_point'],C[0],-1.,'linked_slope'),
                     (L['tight_point'],C[-1],1.,'linked_landed')):
        m=tr.membership(P,Z,k)
        need(m==S[v0] and min(m.values())>0.,'A localized electronic point did not glue to the same whole cell')
    H=S['initial_signed_slope_enclosure'];check_direction(H)
    lo,hi=S['initial_energy'],S['final_energy'];a,b=H['center']-H['radius'],H['center']+H['radius']
    f=float(np.sum(g(A)*d));old=A['gradient']['excited_total_hartree'];new=L['gradient']['excited_total_hartree']
    delta=new-old; ratio=-delta/p;tz=trust_after(u,ratio,near)
    bound=tr.one.bounds(lo,'energy')[0]+tr.one.ARM*a-tr.one.bounds(hi,'energy')[1]
    need(H['direction']==d.ravel().tolist() and a<f<b<0. and f==S['point_signed_slope_hartree']
       and abs(f-S['independent_forward_signed_slope_hartree'])<3.e-8 and a<S['independent_forward_signed_slope_hartree']<b
       and bound==S['positive_strict_Armijo_margin_hartree']>tr.one.MARGIN
       and tr.one.contains(lo,'energy',old) and tr.one.contains(hi,'energy',new) and hi==L['energy']
       and delta<0. and delta==S['raw_excited_decrease_hartree'] and ratio==S['observed_over_predicted_ratio'] and tz==S['next_trust_bohr']
       and S['whole_root_gap_hartree']==min(q['separated_by'] for q in C)
       and S['whole_left_right_lower']==min(q['normalized_left_right_lower'] for q in C),
       'Unverified signed same-state Armijo margin or altered atomic trust update')
    return tz

def verify(C,R,z):
    try:
        rows,nd=z['steps'],z['nodes'];m=len(rows);last=nd[-1];f=z['remaining_unaccepted_trials']
        need(z['ok'] is True and z['schema']==RESULT and z['policy']==POLICY and z['limits']==LIMITS
          and z['request']==R and sel.digest(C)==R['selection_certificate_sha256'] and z['stationary_source_sha256']==new_code()
          and z['original_chart_sha256']==C['original_chart_sha256'] and z['original_root_rank']==C['original_select_rank']
          and z['initial_excitation_window_hartree']==C['request'][sel.WINDOW]
          and z['original_MO_frame']==C['original_native_MO_frame']
          and z['certified_minimum'] is False and z['original_window_reselected'] is False
          and len(nd)==m+1 and m==z['accepted_steps']<=R['max_accepted_steps']
          and nd[0]['geometry_bohr']==C['original_geometry_bohr'] and tr.old._same(nd[0]['point'],C['original_trajectory_landmark']['point'])
          and z['final_verified_geometry_bohr']==last['geometry_bohr']
          and z['final_verified_excited_energy_hartree']==last['gradient']['excited_total_hartree']
          and z['final_three_direction_gradient_norm_interval_hartree_per_bohr']==last['projected_norm_interval']
          and z['stationary_gradient_status']==finish(last,R,m,f is not None) and z['stationary_gradient_status'] is not None,
          'Bad selected origin, incorrect stopping classification, or unsupported curvature claim')
        r=R['initial_trust_bohr']
        for i,A in enumerate(nd):
            check_node(A)
            if i<m:
                need(finish(A,R,i,False) is None,'Trajectory continues after a true stopping status')
                r=check_step(A,nd[i+1],rows[i],r)
        if f is not None:
            need(type(f) is dict and len(f['trial_refusals'])>0,'Missing exhausted real trust-proposal failures')
            check_predictor(last,f['predictor'])
            refusals(f['trial_refusals'],r)
        return z
    except (Error,TypeError,KeyError,ValueError,ArithmeticError,RecursionError,IndexError) as e:
        raise Error('E_COMPUTE','Invalid adaptive stationary receipt: '+str(e)) from None

def worker(cpath,req,out):
    try:
        v=json.loads(Path(req).read_bytes(),object_pairs_hook=tr.old._pairs)
        C=sel.load_certificate(cpath,v['selection_certificate_sha256'])
        r=verify(C,v,calculate(C,v))
    except ImportError:r=dict(ok=False,code='E_ENGINE_MISSING',message='Pinned stationary backend needs PySCF 2.15.1, NumPy and SciPy')
    except (Error,SPError,SparseCCError) as e:r=dict(ok=False,code=e.code,message=str(e))
    except (ValueError,ArithmeticError,RuntimeError,np.linalg.LinAlgError) as e:r=dict(ok=False,code='E_NOCONV',message='Adaptive stationary path did not qualify: '+str(e))
    Path(out).write_bytes(tr.old._canonical(r))
BOOT='import sys;sys.path.insert(0,sys.argv[1]);from molviz.eom_six_electron_sp_stationary import worker;worker(*sys.argv[2:])'

def run(certificate,*,certificate_sha256,gradient_tolerance=1.5e-4,max_accepted_steps=3,initial_trust_bohr=DEFAULT_CAP,pyscf_python=None,timeout=480):
    R=request(certificate_sha256,gradient_tolerance,max_accepted_steps,initial_trust_bohr)
    C=sel.load_certificate(certificate,certificate_sha256)
    need(type(timeout) is int and 5<=timeout<=1200,'Use an explicit stationary worker timeout from 5 to 1200 seconds','E_USAGE')
    back=sys.executable if pyscf_python is None else os.fspath(pyscf_python)
    need(os.path.isabs(back) and Path(back).is_file(),'Use an absolute pinned PySCF backend interpreter','E_ENGINE_MISSING')
    base=Path(__file__).resolve().parents[1]
    with TemporaryDirectory(prefix='molviz-selected-stationary-') as temp:
        c,p,o=[Path(temp)/n for n in ('selection','request','result')]
        c.write_bytes(tr.old._canonical(C));p.write_bytes(tr.old._canonical(R))
        en=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',
                PYTHONDONTWRITEBYTECODE='1',TMPDIR=temp,PYSCF_TMPDIR=temp)
        try:z=subprocess.run([back,'-I','-c',BOOT,str(base),str(c),str(p),str(o)],cwd=temp,env=en,
                             stdin=subprocess.DEVNULL,capture_output=True,timeout=timeout)
        except subprocess.TimeoutExpired:raise Error('E_TIMEOUT','Adaptive stationary calculation timed out; no unverified geometry returned') from None
        except (OSError,ValueError):raise Error('E_ENGINE_MISSING','Pinned stationary backend unavailable') from None
        need(z.returncode==0 and o.is_file() and 0<o.stat().st_size<=8*2**20,'Missing or excessive stationary worker result')
        try:r=json.loads(o.read_bytes(),object_pairs_hook=tr.old._pairs)
        except (ValueError,UnicodeError,RecursionError):raise Error('E_COMPUTE','Invalid stationary worker JSON') from None
    need(type(r) is dict and type(r.get('ok')) is bool,'Malformed stationary worker envelope')
    if not r['ok']:raise Error(r['code'],r['message'])
    return verify(C,R,r)
