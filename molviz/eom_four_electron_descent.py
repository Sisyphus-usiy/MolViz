"""Analytic four-electron Cartesian EOM gradient and guarded automatic descent."""
from pathlib import Path
from tempfile import TemporaryDirectory
import copy,json,os,subprocess,sys
import numpy as np
from . import eom_cartesian as old
from .eom_four_electron_segment import Model,Error,chord,INPUT as PATH_SCHEMA
from .eom_four_electron_adjoint import ccsd_left_gradient,endpoint

INPUT='molviz.rhf-eom-four-electron-cartesian/1'
RESULT='molviz.rhf-eom-four-electron-cartesian-result/1'
KEYS={'schema','method','basis','charge','multiplicity','atoms','initial_singlet_rank','accepted_step_limit','max_cartesian_atom_step_bohr'}
NEED=old._need
ARM=1.e-4

def refuse(text):
    raise Error('E_NOCONV',text)

def task(t):
    if isinstance(t,(str,os.PathLike)):
        try:t=old._read(t)
        except (OSError,UnicodeError,ValueError,RecursionError):raise Error('E_INPUT','Cannot read strict four-electron Cartesian request') from None
    NEED(sys.platform.startswith('linux') and type(t) is dict and set(t)==KEYS and t['schema']==INPUT
         and t['method']==old.METHOD and t['basis']=='STO-3G' and type(t['charge']) is int
         and type(t['multiplicity']) is int and t['multiplicity']==1
         and type(t['initial_singlet_rank']) is int and 1<=t['initial_singlet_rank']<=14
         and type(t['accepted_step_limit']) is int and 0<=t['accepted_step_limit']<=2
         and old._number(t['max_cartesian_atom_step_bohr']) and .012<=t['max_cartesian_atom_step_bohr']<=.055,
         'Expected Linux all-electron four-electron nonlinear RHF singlet/STO-3G request, 0–2 steps, atom trust .012–.055 bohr','E_USAGE')
    X=t['atoms']
    NEED(type(X) is list and len(X)==4,'Exactly four ordered single-s H/He centers required','E_USAGE')
    xyz=[]
    for x in X:
        NEED(type(x) is dict and set(x)=={'symbol','xyz_angstrom'} and type(x['symbol']) is str and x['symbol'] in ('H','He')
             and old._list(x['xyz_angstrom'],3) and max(abs(y) for y in x['xyz_angstrom'])<80.,
             'Expected H or He and explicit finite coordinates in Å','E_USAGE')
        xyz.append(dict(symbol=x['symbol'],xyz_angstrom=list(map(float,x['xyz_angstrom']))))
    NEED(sum(1+(x['symbol']=='He') for x in xyz)-t['charge']==4,'Always four total electrons; no frozen core or spin reinterpretation','E_USAGE')
    return dict(t,atoms=xyz)

def convert(t):
    return np.array([x['xyz_angstrom'] for x in t['atoms']])/old.BOHR_ANG

def geometry(x):
    P=x-x.mean(axis=0)
    L=np.array([np.linalg.norm(x[i]-x[j]) for i in range(len(x)) for j in range(i)])
    NEED(min(L)>.80,'Input centers too close for the admitted scope','E_USAGE')
    R=np.column_stack((np.tile(np.eye(3),(len(x),1)),np.stack([np.cross(a,P).ravel() for a in np.eye(3)],axis=1)))
    U,r,_=np.linalg.svd(R,full_matrices=True)
    NEED(r[-1]>.06*r[0],'Nonlinear six-rigid-direction Cartesian chart is not resolved','E_USAGE')
    return U[:,6:]

def path_request(t,a,b):
    keep={'method','basis','charge','multiplicity','initial_singlet_rank'}
    return dict({k:t[k] for k in keep},schema=PATH_SCHEMA,
       atoms=[dict(symbol=x['symbol'],start_xyz_angstrom=(a[i]*old.BOHR_ANG).tolist(),end_xyz_angstrom=(b[i]*old.BOHR_ANG).tolist())
              for i,x in enumerate(t['atoms'])])

def candidate(E,a,b,prev):
    W=copy.copy(E);W.p0=a;W.p1=b;W.delta=b-a
    # Same orthonormalization gauge origin and determinant frame; these previous
    # point values are only Newton seeds outside the physical parameter domain.
    W.cache={-1.e300:dict(x=prev['cell']['x'],t=prev['cell']['t'])}
    return W

def enter(prev,first):
    """Prior certified endpoint enclosure lies inside the successor first cell."""
    out={}
    for j in ('x','t'):
        pred=first['cell'][j]-first[j+'_pred']
        out[j]=float(first[j+'_radius']-(max(abs(pred-prev['cell'][j]))+prev[j+'_radius']+1.e-11))
    out['eom']=float(first['exclusion_radius']-(abs(first['center']-prev['center'])+prev['radius']+1.e-10))
    if min(out.values())<=0.:refuse('The prior endpoint was not shown to enter the new path chart')
    return out

def g_record(g,x):
    return dict(geometry_bohr=x.tolist(),excited_total_hartree=g['total_energy'],ccsd_total_hartree=g['CCSD_total_energy'],
        singlet_excitation_hartree=g['singlet_excitation_hartree'],analytic_cartesian_gradient_hartree_per_bohr=g['gradient'].tolist(),
        all_cartesian_components=12,internal_degrees_of_freedom=6,unprojected_net_force_torque_residual=g['rigid_residual'].tolist(),
        analysis_method='one block-triangular adjoint with 4 RHF and 14 genuine CCSD singlet coordinates',
        **{k:g[k] for k in ('adjoint_CCSD_transpose_residual','adjoint_RHF_transpose_residual',
             'left_right','max_abs_RHF_multiplier','max_abs_CCSD_multiplier','spin_square_error')})

def path_rows(rows):
    return [{**{k:w for k,w in r.items() if k not in ('cell','x_pred','t_pred')},
              'rho_center':r['cell']['x'].tolist(),'rho_slope':r['x_pred'].tolist(),
              'amp_center':r['cell']['t'].tolist(),'amp_slope':r['t_pred'].tolist()} for r in rows]

def intercept(e,lo_or_hi):
    return e['energy_center_hartree']+lo_or_hi*e['energy_radius_hartree']

def step(E,t,x,g,prev):
    U=geometry(x)
    z=(U@(U.T@g['gradient'].ravel())).reshape(x.shape)
    if np.linalg.norm(z)<=1.e-6:
        refuse('Initial internal gradient too small to qualify positive margin for descent; no minimum asserted')
    D=(-z/max(np.linalg.norm(z,axis=1)))*t['max_cartesian_atom_step_bohr']
    rejected=[]
    for k in range(4):
        direction=(.5**k)*D
        y=x+direction
        if max(np.linalg.norm(direction,axis=1))<.008:break
        try:
            _,_,dmin,dc,area=chord(path_request(t,x,y))
            W=candidate(E,x,y,prev)
            A=W.cell(0.,0.)
            B=endpoint(W,0.,A,direction)
            slo=B['directional_center_hartree']-B['directional_radius_hartree']
            shi=B['directional_center_hartree']+B['directional_radius_hartree']
            pred=float(np.sum(g['gradient']*direction))
            olddir=W.derivative(0.)['excited_total_derivative_hartree']
            if not slo<pred<shi or shi>=0. or abs(olddir-pred)>4.e-8:
                refuse('Certified initial direction, old scalar derivative and Cartesian adjoint do not agree on descent')
            visited,cells,links=W.whole()
            prior=enter(prev,cells[0]);Z=W.cell(1.,1.)
            C=endpoint(W,1.,Z)
            margin=intercept(B,-1.)+ARM*slo-intercept(C,1.)
            if margin<=2.e-9:refuse('Endpoint energy and initial slope bounds do not prove an Armijo decrease')
            out=dict(old_geometry_bohr=x.tolist(),new_geometry_bohr=y.tolist(),displacement_bohr=direction.tolist(),
                step_fraction=.5**k,rejected_previous_trials=rejected,max_displacement_bohr=float(max(np.linalg.norm(direction,axis=1))),
                projected_internal_gradient_norm=float(np.linalg.norm(z)),path_cells_visited=visited,path_cells_accepted=len(cells),
                retained_shared_witnesses=links,linked_prior_endpoint_inclusion_margins=prior,rhf_ccsd_eom_cells=path_rows(cells),
                target_separation_lower_hartree=float(min(a['separated_by'] for a in cells)),
                continuous_normalized_left_right_lower=float(min(a['normalized_left_right_lower'] for a in cells)),
                whole_RHF_real_collinear_curvature_lower=float(min(a['real_collinear_orbital_hessian_min_lower'] for a in cells)),
                whole_RHF_imag_collinear_curvature_lower=float(min(a['imag_collinear_orbital_hessian_min_lower'] for a in cells)),
                whole_exact_geometry_min_distance_lower_bohr=dmin,whole_nonlinear_sine_lower=area,end_pair_length_changes_bohr=dc,
                initial_energy_and_slope_enclosure=B,landed_energy_enclosure=C,armijo_c=ARM,
                simultaneous_exact_armijo_margin_lower_hartree=float(margin),adjoint_dot_segment_hartree=pred,
                old_implicit_directional_derivative_hartree=float(olddir),
                actual_center_excited_total_change_hartree=float(C['energy_center_hartree']-B['energy_center_hartree']))
            return out,W,Z
        except Error as e:
            if e.code not in ('E_NOCONV','E_USAGE'):raise
            rejected.append(dict(trust_fraction=.5**k,reason=str(e)))
    refuse('No whole-path Armijo descent step qualified in fixed trust limits: '+(rejected[-1]['reason'] if rejected else 'no chord reached the minimum trust'))

def calculate(t):
    x=convert(t);geometry(x)
    E=Model([a['symbol'] for a in t['atoms']],t['charge'],x,x,t['initial_singlet_rank'])
    prev=E.cell(0.,0.)
    if prev is None:refuse('No localized stationary RHF/CCSD/EOM chart qualified at the input')
    chart=0.
    gradients=[];steps=[]
    for i in range(t['accepted_step_limit']+1):
        g=ccsd_left_gradient(E,chart)
        bounded=endpoint(E,chart,prev)
        if not intercept(bounded,-1.)<g['total_energy']<intercept(bounded,1.):
            refuse('Adjoint and scalar root do not bind to the same local endpoint energy enclosure')
        gradients.append(dict(**g_record(g,x),localized_energy_enclosure=bounded,local_stationary_chart={
            k:prev[k] for k in ('hf_q','cc_q','separated_by','normalized_left_right_lower',
                'real_collinear_orbital_hessian_min_lower','imag_collinear_orbital_hessian_min_lower')}))
        if i==t['accepted_step_limit']:break
        z,E,prev=step(E,t,x,g,prev)
        steps.append(z);x=E.p1;chart=1.
    return dict(ok=True,schema=RESULT,request=t,request_sha256=old._digest(t),
        gradients=gradients,accepted_steps=steps,final_geometry_bohr=x.tolist(),
        final_excited_total_hartree=gradients[-1]['excited_total_hartree'],
        scope='Four-electron, four real H/He s orbitals, all-electron nonlinear STO-3G singlet, conventional stationary RHF and true CCSD/EOM. Analytic full Cartesian gradient and 0–2 generated steps.',
        limits='No unconstrained minimum, fully converged geometry optimization, LiH/p orbitals, general N-electron or Windows claim. No uniform sign of derivative along a chord.',
        arithmetic='Analytic whole-chord inequalities and endpoint Armijo energy/slope ranges with binary64 slack, not outward-rounded formal interval arithmetic.')

def verify_chord(z):
    lines=z['rhf_ccsd_eom_cells'];links=z['retained_shared_witnesses']
    NEED(len(lines)==z['path_cells_accepted'] and len(links)==len(lines)+1
         and lines[0]['t0']==0. and lines[-1]['t1']==1. and [w['s'] for w in links]==[0.]+[v['t1'] for v in lines]
         and all(a['t1']==b['t0'] for a,b in zip(lines,lines[1:])),
         'Broken exact stationary/CCSD/EOM chord cover','E_COMPUTE')
    for P in lines:
        NEED(P['t1']>P['t0'] and P['radius']>0. and P['separated_by']==P['exclusion_radius']-P['radius']
             and P['separated_by']>=old.MIN_EOM_SEPARATION and P['normalized_left_right_lower']>=old.MIN_LEFT_RIGHT
             and min(P['real_collinear_orbital_hessian_min_lower'],P['imag_collinear_orbital_hessian_min_lower'])>.025
             and all(0.<=P[a]<.85 and 0.<P[b]+P[a]*P[c]<P[c] for a,b,c in
                       (('hf_q','hf_eta','x_radius'),('cc_q','cc_eta','t_radius'))),
             'Nonpassing on-path spectral, RHF or CCSD gates','E_COMPUTE')
    for i,w in enumerate(links):
        neighbors=([(lines[i-1],1.)] if i else [])+([(lines[i],-1.)] if i<len(lines) else [])
        NEED(len(w['intersection_margins'])==len(neighbors)
             and all(0.<=w[a]<.85 and 0.<w[b]+w[a]*w[c]<w[c] for a,b,c in
                       (('hf_q','hf_eta','rhf_radius'),('cc_q','cc_eta','cc_radius'))),
             'Missing or nonpassing endpoint contraction witness','E_COMPUTE')
        for j,(c,k) in enumerate(neighbors):
            G=w['intersection_margins'][j]
            for q,tag,name in (('x','rho','rhf'),('t','amp','cc')):
                y=np.array(c[tag+'_center'])+k*np.array(c[tag+'_slope'])-np.array(w[name+'_state'])
                m=float(c[q+'_radius']-(max(abs(y))+w[name+'_radius']+1.e-11))
                NEED(m>0. and m==G[q],'CC/EOM predictor intersection not verified','E_COMPUTE')
            m=float(c['exclusion_radius']-(abs(c['center']-w['root_center'])+w['root_radius']+1.e-10))
            NEED(m>0. and m==G['eom'],'Adjacent charts do not retain the common root witness','E_COMPUTE')

def verify(t,r):
    q=r['gradients'];s=r['accepted_steps']
    NEED(r['schema']==RESULT and r['ok'] is True and r['request']==t and r['request_sha256']==old._digest(t)
         and len(s)==t['accepted_step_limit'] and len(q)==len(s)+1 and q[0]['geometry_bohr']==convert(t).tolist()
         and r['final_geometry_bohr']==q[-1]['geometry_bohr']
         and r['final_excited_total_hartree']==q[-1]['excited_total_hartree'],
         'Malformed or misbound four-electron Cartesian receipt','E_COMPUTE')
    for p in q:
        Y=p['analytic_cartesian_gradient_hartree_per_bohr']
        b=p['localized_energy_enclosure']
        NEED(type(Y) is list and len(Y)==4 and all(old._list(row,3) for row in Y) and p['all_cartesian_components']==12
             and p['internal_degrees_of_freedom']==6 and max(abs(np.array(p['unprojected_net_force_torque_residual'])))<1.e-7
             and max(p['adjoint_RHF_transpose_residual'],p['adjoint_CCSD_transpose_residual'])<=2.e-9
             and intercept(b,-1.)<p['excited_total_hartree']<intercept(b,1.),
             'Malformed Cartesian adjoint or failed endpoint local evidence','E_COMPUTE')
    for i,z in enumerate(s):
        verify_chord(z)
        lines=z['rhf_ccsd_eom_cells'];links=z['retained_shared_witnesses']
        lo=z['initial_energy_and_slope_enclosure'];hi=z['landed_energy_enclosure']
        w=np.array(z['displacement_bohr']);u=np.array(q[i]['analytic_cartesian_gradient_hartree_per_bohr'])
        elo=lo['directional_center_hartree']-lo['directional_radius_hartree']
        ehi=lo['directional_center_hartree']+lo['directional_radius_hartree']
        m=intercept(lo,-1.)+ARM*elo-intercept(hi,1.)
        U=geometry(np.array(z['old_geometry_bohr']))
        v=(U@(U.T@u.ravel())).reshape(u.shape)
        direction=-v/max(np.linalg.norm(v,axis=1))*t['max_cartesian_atom_step_bohr']*z['step_fraction']
        NEED(z['old_geometry_bohr']==q[i]['geometry_bohr'] and z['new_geometry_bohr']==q[i+1]['geometry_bohr']
             and max(np.linalg.norm(w,axis=1))<=t['max_cartesian_atom_step_bohr']+1.e-11
             and z['step_fraction'] in (1.,.5,.25,.125) and np.max(abs(w-direction))<2.e-11
             and intercept(lo,-1.)<q[i]['excited_total_hartree']<intercept(lo,1.)
             and intercept(hi,-1.)<q[i+1]['excited_total_hartree']<intercept(hi,1.)
             and np.max(abs(np.array(z['new_geometry_bohr'])-np.array(z['old_geometry_bohr'])-w))<1.e-11
             and elo<=float(np.sum(u*w))<=ehi<0. and abs(z['old_implicit_directional_derivative_hartree']-float(np.sum(u*w)))<4.e-8
             and z['armijo_c']==ARM and m>2.e-9 and z['simultaneous_exact_armijo_margin_lower_hartree']==m
             and len(lines)==z['path_cells_accepted'] and len(links)==len(lines)+1 and lines[0]['t0']==0. and lines[-1]['t1']==1.
             and all(x['s']==y['t0'] for x,y in zip(links,lines)) and links[-1]['s']==1.
             and min(z['linked_prior_endpoint_inclusion_margins'].values())>0.
             and z['target_separation_lower_hartree']==min(v['separated_by'] for v in lines)>=old.MIN_EOM_SEPARATION
             and z['continuous_normalized_left_right_lower']==min(v['normalized_left_right_lower'] for v in lines)>=old.MIN_LEFT_RIGHT
             and all(a['t1']==b['t0'] for a,b in zip(lines,lines[1:])),
             'Dirty path identity or non-passing signed Armijo/physical receipt','E_COMPUTE')
    return r

def worker(inp,out):
    try:r=calculate(task(inp))
    except ImportError:r=dict(ok=False,code='E_ENGINE_MISSING',message='Pinned backend needs PySCF 2.15.1 / NumPy / SciPy')
    except Error as e:r=dict(ok=False,code=e.code,message=str(e))
    except (ArithmeticError,ValueError,RuntimeError,np.linalg.LinAlgError) as e:
        r=dict(ok=False,code='E_NOCONV',message='Four-electron adjoint numerical gate failed: '+str(e))
    Path(out).write_text(json.dumps(r,allow_nan=False,separators=(',',':')),encoding='utf-8')

BOOT='import sys;sys.path.insert(0,sys.argv[1]);from molviz.eom_four_electron_descent import worker;worker(*sys.argv[2:])'

def run(t,*,pyscf_python=None,timeout=300):
    t=task(t);geometry(convert(t))
    NEED(type(timeout) is int and 5<=timeout<=480,'Worker timeout 5–480 seconds required','E_USAGE')
    backend=os.fspath(pyscf_python) if pyscf_python is not None else sys.executable
    NEED(os.path.isabs(backend) and Path(backend).is_file(),'Use absolute pinned PySCF executable','E_ENGINE_MISSING')
    base=Path(__file__).resolve().parents[1]
    with TemporaryDirectory(prefix='molviz-eom-4e-cart-') as tmp:
        inp,out=[Path(tmp)/p for p in ('input.json','result.json')];inp.write_bytes(old._canonical(t))
        env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',
                 PYTHONDONTWRITEBYTECODE='1',TMPDIR=tmp,PYSCF_TMPDIR=tmp)
        try:W=subprocess.run([backend,'-I','-c',BOOT,str(base),str(inp),str(out)],cwd=tmp,env=env,
                            stdin=subprocess.DEVNULL,capture_output=True,timeout=timeout)
        except subprocess.TimeoutExpired:raise Error('E_TIMEOUT','No complete verified four-electron Cartesian result before worker timeout') from None
        except (OSError,ValueError):raise Error('E_ENGINE_MISSING','Pinned backend unavailable') from None
        NEED(W.returncode==0 and out.is_file() and out.stat().st_size<=2**23,'No complete bounded Cartesian worker record','E_COMPUTE')
        try:r=json.loads(out.read_text(encoding='utf-8'))
        except (UnicodeError,ValueError):raise Error('E_COMPUTE','Invalid four-electron Cartesian worker data') from None
    if not r.get('ok'):raise Error(r['code'],r['message'])
    return verify(t,r)
