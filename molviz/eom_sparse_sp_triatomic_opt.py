"""Small nonlinear four-electron sparse EOM optimizer with exact-hash restart."""
import copy,hashlib,json,math,os,re,subprocess,sys
from pathlib import Path
from tempfile import TemporaryDirectory,NamedTemporaryFile
import numpy as np
from . import eom_sparse_sp_triatomic as one
from .eom_four_electron_descent import enter,intercept,path_rows,verify_chord

old=one.old
Error=one.Error
need=one.need
ARM=one.ARM
INPUT='molviz.sparse-sp-four-electron-triatomic-opt/1'
RESULT='molviz.sparse-sp-four-electron-triatomic-opt-result/1'
CHECK='molviz.sparse-sp-four-electron-triatomic-opt-checkpoint/1'
PROTOCOL='fixed-real-carried-chart/proof-chain/1'
SHA=re.compile(r'[0-9a-f]{64}\Z')
CAP=12*1024*1024
MIN_STEP=.002
RETRIES=3
# Geometry/interval algebra binary64 pad; inherited electronic pads remain unchanged.
GPAD=1.e-11
STATUSES=('gradient_tolerance_met','gradient_bound_unresolved','iteration_limit','step_not_qualified')

def require(x,m,code='E_COMPUTE'):
    need(bool(x),m,code)

def task(t):
    if isinstance(t,(str,os.PathLike)):
        try:t=old._read(t)
        except (OSError,UnicodeError,ValueError,RecursionError):raise Error('E_INPUT','Cannot read strict nonlinear optimizer JSON') from None
    require(type(t) is dict and set(t)-{'pair_distance_trust_bohr'}==one.KEYS|{'gradient_tolerance_hartree_per_bohr'} and t['schema']==INPUT
        and type(t['accepted_step_limit']) is int and 0<=t['accepted_step_limit']<=3
        and old._number(t['gradient_tolerance_hartree_per_bohr']) and 1.e-6<=t['gradient_tolerance_hartree_per_bohr']<=1.,
        'Expected nonlinear optimizer schema, 0–3 total accepted steps and explicit 1e-6–1 Ha/bohr gradient tolerance','E_USAGE')
    pair=t.get('pair_distance_trust_bohr',.028)
    require(old._number(pair) and .00205<=pair<=.028,
            'Optional whole-chord labeled pair-distance trust must be .00205–.028 Bohr','E_USAGE')
    common={k:t[k] for k in one.KEYS}
    check=one.task(dict(common,schema=one.INPUT,accepted_step_limit=0))
    return dict(t,atoms=check['atoms'],max_cartesian_atom_step_bohr=float(t['max_cartesian_atom_step_bohr']),
                gradient_tolerance_hartree_per_bohr=float(t['gradient_tolerance_hartree_per_bohr']),pair_distance_trust_bohr=float(pair))

def problem(t):
    return {k:v for k,v in t.items() if k!='accepted_step_limit'}

def xyz(t):
    return np.array([a['xyz_bohr'] for a in t['atoms']])

def pose(source,target):
    # Stable labeled, unweighted proper Kabsch alignment. A nonlinear
    # triangle has rank two, so order its covariant signed normals.
    a=source-source.mean(axis=0);b=target-target.mean(axis=0)
    X,s,Y=np.linalg.svd(a.T@b)
    d=np.linalg.det(X@Y)
    R=X@np.diag([1.,1.,1. if d>0. else -1.])@Y
    na=np.cross(a[1]-a[0],a[2]-a[0]);na/=np.linalg.norm(na)
    nb=np.cross(b[1]-b[0],b[2]-b[0]);nb/=np.linalg.norm(nb)
    v=target.mean(axis=0)-source.mean(axis=0)@R
    require(s[1]>.0001*s[0] and np.linalg.det(R)>1.-GPAD
        and np.max(abs(R@R.T-np.eye(3)))<GPAD and (na@R)@nb>1.-GPAD,
        'No proper ordered nonlinear alignment; no silent atom permutation or reflection','E_NOCONV')
    return dict(rotation_row_vector=R.tolist(),translation_bohr=v.tolist(),
                rmsd_after_alignment_bohr=float(np.linalg.norm(source@R+v-target)/math.sqrt(3.)),
                principal_alignment_pair_singular_values=s[:2].tolist())

def geometry(x,d,pair_limit):
    # This is the actual affine Bohr path used by every electronic interval:
    # no Angstrom conversion or chord endpoint re-fit. The older .008 minimum
    # was an input-domain gate, not part of RHF/CCSD/EOM/Armijo mathematics.
    step=float(max(np.linalg.norm(d,axis=1)))
    require(MIN_STEP-GPAD<=step<=.014+GPAD,'Actual Bohr chord lies outside safeguarded trial lengths','E_USAGE')
    radii,changes,whole=[],[],[]
    for i in range(3):
        for j in range(i):
            r=x[i]-x[j];v=d[i]-d[j]
            s=float(np.clip(-r@v/max(1.e-60,v@v),0.,1.))
            z=float(np.linalg.norm(r+s*v));start=float(np.linalg.norm(r));end=float(np.linalg.norm(r+v))
            radii.append(z-2.e-11);changes.append(end-start)
            whole.append(max(abs(z-start),abs(end-start))+2.e-11)
    require(min(radii)>.80 and max(abs(q) for q in changes)>.002,
            'Actual short Bohr chord loses nuclear clearance or >.002 Bohr internal motion','E_USAGE')
    require(max(whole)<=pair_limit,
            'Actual whole chord exceeds the declared maximum change of an ordered internuclear distance','E_USAGE')
    m=x+.5*d;n=.5*d;angle=0.
    for i in range(3):
        for j in range(i):
            for k in range(j):
                a,b=m[j]-m[i],m[k]-m[i];u,v=n[j]-n[i],n[k]-n[i]
                lo=np.linalg.norm(np.cross(a,b))-np.linalg.norm(np.cross(a,v)+np.cross(u,b))-np.linalg.norm(np.cross(u,v))-2.e-11
                hi=(np.linalg.norm(a)+np.linalg.norm(u))*(np.linalg.norm(b)+np.linalg.norm(v))
                angle=max(angle,lo/hi)
    require(angle>.08,'Actual Bohr chord does not retain a resolved noncollinear triangle','E_USAGE')
    return min(radii),changes,float(angle),max(whole)

def compact(Q):
    return dict(rho=Q['cell']['x'].tolist(),amp=Q['cell']['t'].tolist(),rho_radius=Q['x_radius'],amp_radius=Q['t_radius'],
                root_center=Q['center'],root_radius=Q['radius'],root_exclusion_radius=Q['exclusion_radius'],
                href=[Q['hf_q'],Q['hf_eta']],ccref=[Q['cc_q'],Q['cc_eta']],
                stability=[Q['real_collinear_orbital_hessian_min_lower'],Q['imag_collinear_orbital_hessian_min_lower']],
                normalized_left_right_lower=Q['normalized_left_right_lower'])

def membership(P,C,sgn):
    q={}
    for k in ('rho','amp'):
        kind='x' if k=='rho' else 't'
        z=np.array(C[k+'_center'])+sgn*np.array(C[k+'_slope'])-np.array(P[k])
        q[k]=float(C[kind+'_radius']-(max(abs(z))+P[k+'_radius']+GPAD))
    q['root']=float(C['exclusion_radius']-(abs(C['center']-P['root_center'])+P['root_radius']+1.e-10))
    return q

def interval_norm(ds):
    center=np.array([a['center'] for a in ds]);radius=np.array([a['radius'] for a in ds])
    return [max(0.,float(np.linalg.norm(np.maximum(0.,abs(center)-radius)))-GPAD),
            float(np.linalg.norm(abs(center)+radius))+GPAD]

def localized(base,x,seed=None):
    e=copy.copy(base);e.p0=x;e.p1=x;e.delta=np.zeros(x.shape)
    if seed is None:
        e.cache={-1.e300:dict(x=np.zeros(10),t=np.zeros(65))}
    else:
        e.cache={-1.e300:dict(x=np.array(seed['rhf_state']),t=np.array(seed['cc_state']))}
    Q=e.cell(0.,0.)
    require(Q is not None,'Same-chart nonlinear RHF/CCSD/EOM point failed re-localization', 'E_NOCONV')
    g=one.gradient_record(e.gradient(0.),Q,e,0.)
    R,U=one.internal_basis(x);G=np.array(g['full_unprojected_gradient_hartree_per_bohr']).ravel()
    records=[]
    for u in U.T:
        d=one.endpoint(e,0.,Q,u.reshape(3,3))
        m=d['directional_center_hartree'];w=d['directional_radius_hartree']+GPAD
        require(m-w<float(u@G)<m+w,'Adjoint projection does not bind to the same localized derivative box','E_NOCONV')
        records.append(dict(unit_cartesian_direction=u.reshape(3,3).tolist(),center=m,radius=w))
    return e,Q,dict(gradient=g,point=compact(Q),internal_directions=records,projected_gradient_norm_bounds=interval_norm(records))

def trust(t,steps):
    return min(t['max_cartesian_atom_step_bohr'],1.25*steps[-1]['trial_trust_bohr']) if steps else t['max_cartesian_atom_step_bohr']

def attempt(t,base,prev,Q,step_lim):
    x=np.array(prev['gradient']['geometry_bohr'])
    G=np.array(prev['gradient']['full_unprojected_gradient_hartree_per_bohr'])
    R,U=one.internal_basis(x);p=(U@(U.T@G.ravel())).reshape(x.shape)
    failures=[]
    for k in range(RETRIES):
        size=step_lim*.5**k
        if size<MIN_STEP:break
        d=-p/max(np.linalg.norm(p,axis=1))*size;y=x+d
        try:
            dmin,changes,triangle,pair=geometry(x,d,t['pair_distance_trust_bohr'])
            one.internal_basis(y)
            W=copy.copy(base);W.p0=x;W.p1=y;W.delta=d
            W.cache={-1.e300:dict(x=Q['cell']['x'],t=Q['cell']['t'])}
            A=W.cell(0.,0.)
            lo=one.endpoint(W,0.,A,d)
            s0=lo['directional_center_hartree']-lo['directional_radius_hartree']
            s1=lo['directional_center_hartree']+lo['directional_radius_hartree']
            dot=float(np.sum(G*d))
            require(s0<dot<s1<0 and abs(W.derivative(0.)['forward_directional_derivative_hartree']-dot)<3.e-8,
                    'Negative exact initial slope did not agree with both analytic responses','E_NOCONV')
            n,cs,links=W.whole(max_cells=383)
            enter(Q,cs[0]);data=path_rows(cs)
            first=membership(prev['point'],data[0],-1.)
            start=membership(compact(A),data[0],-1.)
            # Use a direction-independent exact replay at the landed point.
            # No unchecked reuse of the earlier direction's cached derivative/J.
            E,Z,point=localized(base,y,links[-1])
            end=membership(point['point'],data[-1],1.)
            require(min(*first.values(),*start.values(),*end.values())>0.,
                    'Local endpoint failed a strict whole-path branch membership inequality','E_NOCONV')
            hi=point['gradient']['localized_energy']
            m=intercept(lo,-1.)+ARM*s0-intercept(hi,1.)
            require(m>2.e-9,'Endpoint energy/initial slope enclosures do not prove strict Armijo decrease','E_NOCONV')
            return Z,point,dict(old_geometry_bohr=x.tolist(),new_geometry_bohr=y.tolist(),displacement_bohr=d.tolist(),
                trial_trust_bohr=size,trust_trial_index=k,rejected_previous_trials=failures,
                stable_order_proper_alignment=pose(x,y),initial_gradient_dot_step_hartree=dot,
                path_cells_visited=n,path_cells_accepted=len(data),rhf_ccsd_eom_cells=data,retained_shared_witnesses=links,
                old_point_in_first=first,start_slope_point=compact(A),start_slope_point_in_first=start,landed_point_in_last=end,
                endpoint_pair_length_changes_bohr=changes,minimum_distance_lower_bohr=dmin,minimum_nonlinearity_chart_sine_lower=triangle,
                whole_labeled_pair_change_upper_bohr=pair,
                initial_energy_and_slope_interval=lo,final_energy_interval=hi,armijo_c=ARM,
                interval_Armijo_margin_lower_hartree=float(m),
                native_excited_total_change_hartree=float(hi['energy_center_hartree']-lo['energy_center_hartree']),
                interval_root_gap_lower_hartree=min(a['separated_by'] for a in cs),
                interval_normalized_left_right_lower=min(a['normalized_left_right_lower'] for a in cs)),failures
        except Error as e:
            if e.code not in ('E_USAGE','E_NOCONV'):raise
            failures.append(dict(trial_trust_bohr=size,reason=str(e),code=e.code))
    return None,None,None,failures

def chart_id(e):
    import scipy,pyscf
    from importlib.resources import files
    names=('eom_sparse_sp_triatomic_opt','eom_sparse_sp_triatomic','eom_sparse_sp_triatomic_model',
           'eom_sparse_sp_diatomic_model','eom_sparse_sp_affine','eom_four_electron_segment',
           'eom_four_electron_interval','eom_four_electron_determinants','eom_four_electron_adjoint',
           'eom_four_electron_descent','cartesian_sp_integrals','sparse_four_electron_cc')
    source=[hashlib.sha256(files('molviz').joinpath(k+'.py').read_bytes()).hexdigest() for k in names]
    return old._digest(dict(protocol=PROTOCOL,C0=e.C0.tolist(),labels=e.labels,charge=e.charge,
                           geometry=e.p0.tolist(),selected_center_rank=e.root+1,energy=e.graph_center.tolist(),
                           native_conventional_cartesian_STO3G=True,solver_source_sha256=source,numpy=np.__version__,
                           scipy=scipy.__version__,pyscf=pyscf.__version__))

def first_hash(p,chart,n):
    return old._digest(dict(protocol=PROTOCOL,problem=p,chart=chart,point=n))

def next_hash(previous,s,n):
    return old._digest(dict(parent=previous,step=s,point=n))

def sealed(t,chart,nodes,steps,hashes):
    return dict(schema=CHECK,protocol=PROTOCOL,problem=problem(t),chart_sha256=chart,nodes=nodes,steps=steps,
                links_sha256=hashes)

def calculate(t,prior):
    x=xyz(t);base=one.Nonlinear([u['symbol'] for u in t['atoms']],t['charge'],x,x,t['initial_singlet_rank'])
    chart=chart_id(base)
    if prior is None:
        E,Q,n=localized(base,x)
        nodes=[n];steps=[];hashes=[first_hash(problem(t),chart,n)]
    else:
        check_checkpoint(t,prior,code='E_INPUT')
        require(prior['chart_sha256']==chart,'Restart backend/reference gauge differs from checkpoint; no rebasing allowed','E_INPUT')
        nodes=list(prior['nodes']);steps=list(prior['steps']);hashes=list(prior['links_sha256'])
        y=np.array(nodes[-1]['gradient']['geometry_bohr'])
        E,Q,n=localized(base,y,steps[-1]['retained_shared_witnesses'][-1] if steps else None)
        require(old._same(n,nodes[-1]),
                'Recomputed restart endpoint, stability, adjoint or local enclosure disagrees with exact checkpoint','E_INPUT')
    failures=[]
    tol=t['gradient_tolerance_hartree_per_bohr']
    while True:
        last=nodes[-1];norm=last['gradient']['internal_projected_gradient_norm']
        low,high=last['projected_gradient_norm_bounds']
        if high<=tol:status='gradient_tolerance_met';break
        if norm<=tol:status='gradient_bound_unresolved';break
        if len(steps)==t['accepted_step_limit']:status='iteration_limit';break
        Z,point,S,failures=attempt(t,base,last,Q,trust(t,steps))
        if S is None:status='step_not_qualified';break
        Q=Z;nodes.append(point);steps.append(S);hashes.append(next_hash(hashes[-1],S,point))
        failures=[]
    c=sealed(t,chart,nodes,steps,hashes)
    return dict(ok=True,schema=RESULT,request=t,request_sha256=old._digest(t),
                status=status,checkpoint=c,checkpoint_sha256=old._digest(c),
                restart_prefix_steps=0 if prior is None else len(prior['steps']),
                final_rejected_trials=failures,
                final_proper_alignment=pose(x,np.array(nodes[-1]['gradient']['geometry_bohr'])),
                full_ms0_determinants=441,singlet_SD_count=65,rigid_dimension=6,internal_dimension=3,
                arithmetic='Conservative binary64 interval-algebra bounds with explicit pads, not outward-rounded formal intervals.',
                limits='0–3 same-chart whole-chord steps. A small gradient only meets the caller tolerance; no exact stationary point or minimum is certified. Checkpoint stores accepted points only and is not a mid-run/cross-build continuation.')

def check_point(P):
    require(type(P) is dict and len(P['rho'])==10 and len(P['amp'])==65
        and all(old._number(v) for v in P['rho']+P['amp'])
        and 0.<P['rho_radius']<.023 and 0.<P['amp_radius']<.055
        and .0005<=P['root_exclusion_radius']-P['root_radius'] and P['root_radius']>0.
        and P['normalized_left_right_lower']>=.12 and min(P['stability'])>.025,
        'Invalid stationary localized 10/65 amplitude/root proof')
    for f,k in (('href','rho'),('ccref','amp')):
        q,eta=P[f];radius=P[k+'_radius']
        require(0.<=q<.85 and 0.<eta+q*radius<radius,'Invalid localized contraction bound')

def check_node(n):
    check_point(n['point']);g=n['gradient'];F=np.array(g['full_unprojected_gradient_hartree_per_bohr'])
    x=np.array(g['geometry_bohr']);R,U=one.internal_basis(x);e=g['localized_energy']
    require(F.shape==(3,3) and np.isfinite(F).all() and np.max(abs(R.T@F.ravel()))<2.e-8
         and g['analytic_adjoint_system_dims']==[10,65] and g['cartesian_dimension']==9 and g['internal_dimension']==3
         and g['cc_residual']<3.e-12 and g['spin_square_residual']<1.e-8 and g['native_gap']>.0005
         and g['normalized_left_right']>.12 and g['exact_chart_point_real_collinear_RHF_curvature_lower']==n['point']['stability'][0]
         and g['exact_chart_point_imag_collinear_RHF_curvature_lower']==n['point']['stability'][1]
         and e['energy_radius_hartree']>0. and intercept(e,-1.)<g['excited_total_hartree']<intercept(e,1.),
         'Invalid nonlinear analytic/localized point receipt')
    D=n['internal_directions']
    require(len(D)==3,'No three-dimensional projected gradient bounds')
    X=np.column_stack([np.array(a['unit_cartesian_direction']).ravel() for a in D])
    require(X.shape==(9,3) and np.max(abs(X.T@X-np.eye(3)))<GPAD and np.max(abs(R.T@X))<GPAD,
            'Derivative enclosures do not span the full three-dimensional free subspace')
    for a,q in zip(D,X.T@F.ravel()):
        require(a['radius']>0. and abs(q-a['center'])<a['radius'],'Projected derivative not in localized interval')
    require(n['projected_gradient_norm_bounds']==interval_norm(D)
        and abs(g['internal_projected_gradient_norm']-np.linalg.norm(U.T@F.ravel()))<GPAD,
        'Invalid projected gradient norm bound')

def check_failures(f,limit,start):
    require(type(f) is list and len(f)<=RETRIES and all(
       i['trial_trust_bohr']==start*.5**j and i['trial_trust_bohr']>=MIN_STEP
       and i['code'] in ('E_USAGE','E_NOCONV') and type(i['reason']) is str and len(i['reason'])<=1000
       for j,i in enumerate(f)), 'Invalid bounded retry/trust history')
    if limit:require(len(f)==RETRIES or start*.5**len(f)<MIN_STEP,'No terminal failure after full allowed trials')

def check_step(t,i,s,n,m,steps):
    verify_chord(s)
    C=s['rhf_ccsd_eom_cells']
    require(len(C)<=s['path_cells_visited']<=383 and all(len(a['rho_center'])==len(a['rho_slope'])==10
           and len(a['amp_center'])==len(a['amp_slope'])==65 for a in C),
           'Wrong path dimensions or bounded resource count')
    check_point(s['start_slope_point'])
    for label,P,L,side in (('old_point_in_first',n['point'],C[0],-1.),('start_slope_point_in_first',s['start_slope_point'],C[0],-1.),
                           ('landed_point_in_last',m['point'],C[-1],1.)):
        a=membership(P,L,side)
        require(min(a.values())>0. and a==s[label],'An exact branch-chain endpoint is not inside its appropriate whole-chord cell')
    x=np.array(n['gradient']['geometry_bohr']);y=np.array(m['gradient']['geometry_bohr']);d=np.array(s['displacement_bohr'])
    R,U=one.internal_basis(x)
    F=np.array(n['gradient']['full_unprojected_gradient_hartree_per_bohr']);p=(U@(U.T@F.ravel())).reshape(3,3)
    trial=s['trust_trial_index'];start=trust(t,steps[:i]);lots=s['rejected_previous_trials']
    check_failures(lots,False,start)
    require(type(trial) is int and 0<=trial<RETRIES and trial==len(lots) and s['trial_trust_bohr']==start*.5**trial
        and s['trial_trust_bohr']>=MIN_STEP,'Wrong deterministic trust contraction in accepted step')
    wanted=-p/max(np.linalg.norm(p,axis=1))*s['trial_trust_bohr']
    require(s['old_geometry_bohr']==x.tolist() and s['new_geometry_bohr']==y.tolist()
        and d.shape==(3,3) and np.max(abs(wanted-d))<GPAD and np.array_equal(x+d,y)
        and np.max(abs(R.T@d.ravel()))<GPAD and np.max(abs(x.mean(axis=0)-y.mean(axis=0)))<GPAD,
        'All-coordinate rigid-projected geometry/descent continuity not preserved')
    dmin,changes,triangle,pair=geometry(x,d,t['pair_distance_trust_bohr'])
    require(dmin==s['minimum_distance_lower_bohr'] and changes==s['endpoint_pair_length_changes_bohr']
        and triangle==s['minimum_nonlinearity_chart_sine_lower'] and pair==s['whole_labeled_pair_change_upper_bohr'] and old._same(pose(x,y),s['stable_order_proper_alignment']),
        'Whole displacement geometry/ordered pose proof did not reproduce')
    lo=s['initial_energy_and_slope_interval'];hi=s['final_energy_interval']
    a=lo['directional_center_hartree']-lo['directional_radius_hartree']
    b=lo['directional_center_hartree']+lo['directional_radius_hartree']
    M=intercept(lo,-1.)+ARM*a-intercept(hi,1.);dot=float(np.sum(F*d))
    require(a<dot<b<0. and s['initial_gradient_dot_step_hartree']==dot and s['armijo_c']==ARM
        and M==s['interval_Armijo_margin_lower_hartree'] and M>2.e-9
        and old._same(hi,m['gradient']['localized_energy'])
        and s['native_excited_total_change_hartree']==hi['energy_center_hartree']-lo['energy_center_hartree']
        and intercept(lo,-1.)<n['gradient']['excited_total_hartree']<intercept(lo,1.)
        and s['interval_root_gap_lower_hartree']==min(z['separated_by'] for z in C)
        and s['interval_normalized_left_right_lower']==min(z['normalized_left_right_lower'] for z in C),
        'Unproven interval Armijo/ordered before-after root record')

def check_checkpoint(t,c,code='E_COMPUTE'):
    try:
        require(type(c) is dict and set(c)=={'schema','protocol','problem','chart_sha256','nodes','steps','links_sha256'}
            and c['schema']==CHECK and c['protocol']==PROTOCOL and old._same(c['problem'],problem(t))
            and type(c['chart_sha256']) is str and SHA.fullmatch(c['chart_sha256']),
            'Optimizer problem, labeled initial pose, theory, tolerance or protocol differs from checkpoint')
        N,S,H=c['nodes'],c['steps'],c['links_sha256']
        require(type(N) is list and type(S) is list and type(H) is list and len(N)==len(H)==len(S)+1
            and len(S)<=t['accepted_step_limit'] and N[0]['gradient']['geometry_bohr']==xyz(t).tolist(),
            'Checkpoint prefix exceeds total limit or is not at the original labeled geometry')
        for i,n in enumerate(N):
            check_node(n)
            if i:
                prev=N[i-1];check_step(t,i-1,S[i-1],prev,n,S)
                require(H[i]==next_hash(H[i-1],S[i-1],n),'Canonical accepted step chain hash differs')
            else:
                require(H[i]==first_hash(problem(t),c['chart_sha256'],n),'Canonical origin checkout hash differs')
    except (Error,ValueError,KeyError,TypeError,IndexError,OverflowError,RecursionError) as e:
        raise Error(code,'Checkpoint/proof validation failed: '+str(e)) from None

def verify(t,r,prior=None):
    try:
        require(r['ok'] is True and r['schema']==RESULT and old._same(r['request'],t) and r['request_sha256']==old._digest(t)
            and r['status'] in STATUSES
            and [r['full_ms0_determinants'],r['singlet_SD_count'],r['rigid_dimension'],r['internal_dimension']]==[441,65,6,3],
            'Invalid optimizer request/status/body binding')
        c=r['checkpoint'];check_checkpoint(t,c);N=c['nodes'];S=c['steps']
        require(r['checkpoint_sha256']==old._digest(c),'Returned checkpoint content digest differs')
        prefix=r['restart_prefix_steps']
        require(type(prefix) is int and prefix==(len(prior['steps']) if prior is not None else 0),'Missing restart prefix provenance')
        if prior is not None:
            require(c['chart_sha256']==prior['chart_sha256'] and old._same(S[:prefix],prior['steps'])
                and old._same(N[:prefix+1],prior['nodes']) and old._same(c['links_sha256'][:prefix+1],prior['links_sha256']),
                'Result rebased or mutated the accepted checkpoint prefix')
        require(old._same(r['final_proper_alignment'],pose(xyz(t),np.array(N[-1]['gradient']['geometry_bohr']))),
                'Invalid original-to-final proper pose')
        n=N[-1];grad=n['gradient']['internal_projected_gradient_norm'];b=n['projected_gradient_norm_bounds'][1]
        tol=t['gradient_tolerance_hartree_per_bohr'];f=r['final_rejected_trials']
        check_failures(f,r['status']=='step_not_qualified',trust(t,S))
        want=('gradient_tolerance_met' if b<=tol else 'gradient_bound_unresolved' if grad<=tol else
              'iteration_limit' if len(S)==t['accepted_step_limit'] else 'step_not_qualified')
        require(r['status']==want and (bool(f)==(want=='step_not_qualified')),'Stopping outcome did not match actual interval or exact attempted budget')
        return r
    except (Error,ValueError,KeyError,TypeError,IndexError,OverflowError,RecursionError) as e:
        raise Error('E_COMPUTE','Optimizer output proof validation failed: '+str(e)) from None

def load_checkpoint(t,path,digest):
    require(type(digest) is str and SHA.fullmatch(digest),'Supply an exact lowercase caller-pinned checkpoint SHA-256','E_INPUT')
    try:
        with open(path,'rb') as f:b=f.read(CAP+1)
        if len(b)>CAP or hashlib.sha256(b).hexdigest()!=digest:
            raise ValueError('checkpoint exceeds limit or exact byte SHA-256 disagrees')
        c=json.loads(b,object_pairs_hook=old._pairs)
        if old._canonical(c)!=b:raise ValueError('not the exact MolViz canonical checkpoint encoding')
    except (ValueError,TypeError,OSError,RecursionError,UnicodeError) as e:raise Error('E_INPUT','Cannot bind restart file: '+str(e)) from None
    check_checkpoint(t,c,code='E_INPUT')
    return c

def save_checkpoint(r,path):
    p=Path(path)
    temp=None
    try:
        with NamedTemporaryFile(mode='wb',prefix='.molviz-accepted-',dir=p.absolute().parent,delete=False) as f:
            temp=Path(f.name);f.write(old._canonical(r['checkpoint']));f.flush();os.fsync(f.fileno())
        # Atomic and never replace an existing caller file or dangling symlink.
        os.link(temp,p)
    except (OSError,TypeError,ValueError) as e:raise Error('E_INPUT','Checkpoint could not be saved to a new path: '+str(e)) from None
    finally:
        if temp is not None:temp.unlink(missing_ok=True)

def worker(inp,out,checkpoint,sha):
    try:
        t=task(inp)
        r=calculate(t,load_checkpoint(t,checkpoint,sha) if checkpoint else None)
    except ImportError:r=dict(ok=False,code='E_ENGINE_MISSING',message='Pinned worker requires PySCF 2.15.1/NumPy/SciPy')
    except (Error,one.SPError,one.SparseCCError) as e:r=dict(ok=False,code=e.code,message=str(e))
    except (ArithmeticError,ValueError,RuntimeError,np.linalg.LinAlgError) as e:
        r=dict(ok=False,code='E_NOCONV',message='Sparse p same-chart nonlinear numerical gate did not close: '+str(e))
    Path(out).write_bytes(old._canonical(r))

BOOT='import sys;sys.path.insert(0,sys.argv[1]);from molviz.eom_sparse_sp_triatomic_opt import worker;worker(*sys.argv[2:])'

def run(t,*,pyscf_python=None,timeout=1000,checkpoint_in=None,checkpoint_sha256=None,checkpoint_out=None):
    t=task(t)
    require(type(timeout) is int and 5<=timeout<=1800,'Sparse nonlinear optimizer timeout must be 5–1800 seconds','E_USAGE')
    require((checkpoint_in is None)==(checkpoint_sha256 is None),'Restart path and caller-pinned SHA must be provided together','E_INPUT')
    prior=load_checkpoint(t,checkpoint_in,checkpoint_sha256) if checkpoint_in is not None else None
    if checkpoint_out is not None:
        try:target=Path(checkpoint_out);avail=not os.path.lexists(target) and target.parent.is_dir()
        except (TypeError,OSError,ValueError):avail=False
        require(avail,'Use a new output checkpoint path in an existing directory','E_INPUT')
    backend=os.fspath(pyscf_python) if pyscf_python is not None else sys.executable
    require(os.path.isabs(backend) and Path(backend).is_file(),'Use the absolute pinned backend interpreter','E_ENGINE_MISSING')
    base=Path(__file__).resolve().parents[1]
    with TemporaryDirectory(prefix='molviz-sparse-p-triatom-opt-') as tmp:
        inp,out,ck=[Path(tmp)/n for n in ('input.json','result.json','checkpoint.json')]
        inp.write_bytes(old._canonical(t))
        if prior is not None:ck.write_bytes(old._canonical(prior))
        env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',
                 PYTHONDONTWRITEBYTECODE='1',TMPDIR=tmp,PYSCF_TMPDIR=tmp)
        try:P=subprocess.run([backend,'-I','-c',BOOT,str(base),str(inp),str(out),str(ck) if prior is not None else '',
                              checkpoint_sha256 or ''],cwd=tmp,env=env,stdin=subprocess.DEVNULL,capture_output=True,timeout=timeout)
        except subprocess.TimeoutExpired:raise Error('E_TIMEOUT','Optimizer invocation timed out; no unsealed prefix was published') from None
        except (OSError,ValueError):raise Error('E_ENGINE_MISSING','Pinned optimizer backend interpreter unavailable') from None
        require(P.returncode==0 and out.is_file() and out.stat().st_size<=CAP,'Missing, failed or excessive optimizer receipt')
        try:r=json.loads(out.read_bytes(),object_pairs_hook=old._pairs)
        except (ValueError,UnicodeError,RecursionError):raise Error('E_COMPUTE','Malformed native optimizer receipt') from None
    if not r.get('ok'):raise Error(r['code'],r['message'])
    r=verify(t,r,prior)
    if checkpoint_out is not None:save_checkpoint(r,checkpoint_out)
    return r
