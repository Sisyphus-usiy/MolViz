"""Restartable guarded optimization steps in the small six-electron singlet model."""
import copy
import hashlib
import importlib.resources
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import NamedTemporaryFile, TemporaryDirectory
import numpy as np
from . import sparse_six_electron_descent as one
from .cartesian_sp_integrals import SPError
from .eom_four_electron_adjoint import nuclear
from .eom_four_electron_descent import path_rows, verify_chord
from .eom_six_electron_path_core import Model, endpoint, fock, orb_response, expo, SPAD

N,F,old,Error=one.N,one.F,one.old,one.Error
INPUT='molviz.sparse-six-electron-eom-opt/1'
RESULT='molviz.sparse-six-electron-eom-opt-result/1'
CHECK='molviz.sparse-six-electron-eom-opt-checkpoint/1'
PROTOCOL='six-electron-fixed-initial-MO-gauge-proof-chain/1'
CAP=8*2**20
MIN_STEP=.002
MAX_STEPS=2
SHA=re.compile(r'[0-9a-f]{64}\Z')
FIELDS={'accepted_step_limit','gradient_tolerance_hartree_per_bohr'}
STATUS=('iteration_limit','gradient_tolerance_met','gradient_bound_unresolved','step_not_qualified')
LIMITS=('0–2 accepted same-state nuclear steps in the nonlinear six-site six-electron H/He STO-3G s-only model. '
  'Gradient tolerance is not a proof of exact stationarity or a minimum. Numerical path/worker exhaustion is not a crossing. '
  'Checkpoints are completed accepted prefixes, not live worker state. No p-AOs, other basis, triplets, or Windows.')
SOURCE=('sparse_six_electron_trajectory','sparse_six_electron_descent','eom_six_electron_path_core',
        'sparse_six_electron_nuclear','sparse_six_electron_public','sparse_six_electron_cc','sparse_four_electron_cc',
        'eom_four_electron_segment','eom_four_electron_descent','eom_four_electron_determinants','eom_four_electron_interval',
        'eom_four_electron_adjoint','eom_sparse_sp_affine','eom_sparse_sp_diatomic_model','cartesian_sp_integrals','eom_cartesian')

def need(q,m,code='E_COMPUTE'):
    one.need(bool(q),m,code)

def task(t):
    if isinstance(t,(str,os.PathLike)):
        try:t=old._read(t)
        except (OSError,UnicodeError,ValueError,RecursionError):raise Error('E_INPUT','Cannot decode strict six-electron optimization input') from None
    need(type(t) is dict and set(t)==N.KEYS|{one.RADIUS}|FIELDS and t.get('schema')==INPUT,
         'Expected exact six-electron EOM optimization schema','E_USAGE')
    i=t['accepted_step_limit'];g=t['gradient_tolerance_hartree_per_bohr']
    need(type(i) is int and 0<=i<=MAX_STEPS and old._number(g) and 1.e-6<=g<=1.,
         'Use 0–2 total accepted steps and an explicit internal gradient norm tolerance of 1e-6–1 Ha/Bohr','E_USAGE')
    q=one.task(dict({k:t[k] for k in N.KEYS|{one.RADIUS}},schema=one.INPUT))
    return dict(q,schema=INPUT,accepted_step_limit=i,gradient_tolerance_hartree_per_bohr=float(g))

def problem(t):
    return {k:v for k,v in t.items() if k!='accepted_step_limit'}

def fingerprint(B):
    import scipy,pyscf
    root=importlib.resources.files('molviz')
    return old._digest(dict(protocol=PROTOCOL,labels=B.labels,charge=B.charge,initial_geometry_bohr=B.p0.tolist(),
       rank=B.root+1,reference_frame=B.C0.tolist(),reference_amplitudes=B.cache[-1.]['t'].tolist(),
       libraries=[sys.version.split()[0],np.__version__,scipy.__version__,pyscf.__version__],
       source={s:hashlib.sha256(root.joinpath(s+'.py').read_bytes()).hexdigest() for s in SOURCE}))

def make_model(base,x,y,seed):
    b=copy.copy(base);b.p0=x;b.p1=y;b.delta=y-x
    b.cache={-1.:dict(x=np.array(seed['rhf_state']),t=np.array(seed['cc_state']))}
    return b

def compact(Q):
    P=Q['cell']
    return dict(rhf_state=P['x'].tolist(),cc_state=P['t'].tolist(),rhf_radius=Q['x_radius'],cc_radius=Q['t_radius'],
       root_center=Q['center'],root_radius=Q['radius'],root_exclusion_radius=Q['exclusion_radius'],
       hf_q=Q['hf_q'],hf_eta=Q['hf_eta'],cc_q=Q['cc_q'],cc_eta=Q['cc_eta'],
       real_collinear_curvature_lower=Q['real_collinear_orbital_hessian_min_lower'],
       imag_collinear_curvature_lower=Q['imag_collinear_orbital_hessian_min_lower'],
       aufbau_gap_lower_hartree=Q['aufbau_gap_lower_hartree'],normalized_left_right_lower=Q['normalized_left_right_lower'])

def membership(P,C,side):
    out={}
    for k,tag,v in (('x','rho','rhf'),('t','amp','cc')):
        dt=np.array(C[tag+'_center'])+side*np.array(C[tag+'_slope'])-np.array(P[v+'_state'])
        out[k]=float(C[k+'_radius']-(max(abs(dt))+P[v+'_radius']+1.e-11))
    out['eom']=float(C['exclusion_radius']-(abs(C['center']-P['root_center'])+P['root_radius']+1.e-10))
    return out

def internal(x):
    R,_=N.rigid_basis(x)
    return R,np.linalg.svd(R.T,full_matrices=True)[2][6:,:].T

def gradients(M,Q):
    """All 18 relaxed Cartesian components in the same carried gauge."""
    s=0.;P=Q['cell'];G=M.det;W=M.state(P);x=M.p0
    J,w,l,r,den,gap=W.pair(M.root)
    # Pullback of Hbar eigenvalue plus CC adjoint through signed sparse H slots.
    zt,parts=W.eom_adjoint(l,r,den)
    a=expo(W.T.T,G.lift(l/den),-1.);b=expo(W.T,G.lift(r),1.)
    u=expo(W.T.T,G.lift(zt),-1.);v=expo(W.T,G.e0,1.)
    H=G.hg;rr=np.repeat(np.arange(G.nd),np.diff(H.ptr));cc=H.cols
    dual=N.dual(H,a[rr]*b[cc]-u[rr]*v[cc])
    h,g,_,_=M.direct(s,P['x'],raw=P['raw'])
    O=orb_response(h,g,P['x'])
    K=np.column_stack([fock(i,j).m.ravel() for i,j in O])
    rhs=np.array([dual@N.pairfield(i.m,j.m) for i,j in O])
    zk=np.linalg.solve(K.T,rhs)
    Adj=[];Prim=[];RP=[];CP=[]
    nuclear_E,dn=nuclear(x,M.gauss.Z)
    pair1,pair2=G.lift(l/den),G.lift(r)
    for d in np.eye(18).reshape(18,6,3):
        _,_,h1,g1=M.direct(s,P['x'],d)
        f1=fock(h1,g1).m.ravel()
        Adj.append(float(dual@N.pairfield(h1.m,g1.m)-zk@f1+np.sum(dn*d)))
        # Independently evaluate the forward response via sparse H' and [Hbar,T'].
        k1=np.linalg.solve(K,-f1);RP.append(N.mx(K@k1+f1))
        H1=G.hamiltonian(h1.m,g1.m)
        for q,(h2,g2) in zip(k1,O):H1=H1+q*G.hamiltonian(h2.m,g2.m)
        def direct(y):return expo(W.T,H1@expo(W.T,y,1.),-1.)
        rc=G.drop(direct(G.e0));t1=np.linalg.solve(P['Jc'],-rc)
        CP.append(N.mx(P['Jc']@t1+rc))
        a1=direct(pair2)+W.dapply(pair2,t1)
        Prim.append(float(pair1@a1+np.sum(dn*d)))
    FR=np.array(Adj).reshape(6,3);TF=np.array(Prim).reshape(6,3);R,_=internal(x)
    cross=float(N.mx(FR-TF))
    errors=dict(rhf_adjoint=float(N.mx(K.T@zk-rhs)),cc_adjoint=float(N.mx(W.vjp(zt)-parts)),
                rhf_forward=float(max(RP)),cc_forward=float(max(CP)))
    need(N.mx(P['J']-K)<1.e-9 and np.linalg.svd(P['Jc'],compute_uv=False)[-1]>1.e-3
       and N.mx(W.residual)<3.e-12 and N.mx(G.S2@pair2)<1.e-8 and gap>.0005 and abs(den)>.12
       and max(errors.values())<2.e-9 and cross<3.e-8 and N.mx(R.T@FR.ravel())<3.e-8,
       'Same-chart 18-component relaxed analytic gradient/rigid/residual/normalization gate failed','E_NOCONV')
    return dict(cartesian_gradient_hartree_per_bohr=FR.tolist(),forward_cartesian_gradient_hartree_per_bohr=TF.tolist(),
       adjoint_forward_errors=errors,native_gap_hartree=float(gap),native_normalized_left_right=float(abs(den)),
       spin_square_residual=float(N.mx(G.S2@pair2)),stationary_CCSD_residual=float(N.mx(W.residual)),
       nuclear_rigid_residual=float(N.mx(R.T@FR.ravel())),forward_agreement_hartree_per_bohr=cross,
       excited_total_hartree=float(W.energy+w+nuclear_E),excitation_hartree=float(w))

def interval_norm(D):
    v=np.array([d['center'] for d in D]);r=np.array([d['radius'] for d in D])
    return [max(0.,float(np.linalg.norm(np.maximum(0.,abs(v)-r)))-1.e-11),float(np.linalg.norm(abs(v)+r))+1.e-11]

def localized(base,x,seed):
    M=make_model(base,x,x,seed);P=M.cell(0.,0.)
    need(P is not None,'Landmark cannot be localized in the fixed same-state RHF/CCSD/EOM chart','E_NOCONV')
    g=gradients(M,P); en=endpoint(M,0.,P);R,U=internal(x)
    q=np.array(g['cartesian_gradient_hartree_per_bohr']).ravel()
    Ds=[]
    for d in U.T:
        H=endpoint(M,0.,P,d.reshape(6,3))
        c=H['directional_center_hartree'];w=H['directional_radius_hartree']+SPAD
        need(abs(d@q-c)<w,'Projected derivative not enclosed on the localized same root','E_NOCONV')
        Ds.append(dict(center=c,radius=w,direction=d.tolist()))
    return dict(geometry_bohr=x.tolist(),projected_norm=float(np.linalg.norm(q-R@(R.T@q))),
       projected_norm_interval=interval_norm(Ds),internal_derivative_bounds=Ds,
       point=compact(P),energy_enclosure=en,**g)

def trust(t,steps):
    return min(t[one.RADIUS],1.25*steps[-1]['trial_trust_bohr']) if steps else t[one.RADIUS]

def candidate(node,s):
    x=np.array(node['geometry_bohr']);R,_=internal(x)
    g=np.array(node['cartesian_gradient_hartree_per_bohr'])
    p=(g.ravel()-R@(R.T@g.ravel())).reshape(6,3)
    y=x-s*p/max(np.linalg.norm(p,axis=1))
    return x,y,y-x,g

def attempt(t,base,node,start):
    rejected=[]
    for i in range(3):
        cap=start*.5**i
        if cap<MIN_STEP:break
        x,y,d,g=candidate(node,cap)
        try:
            D,L,S=one.geometry(x,y)
            need(D>.80 and L>.0005 and S>.08,'Insufficient clearance/noncollinearity or meaningful internal displacement','E_NOCONV')
            M=make_model(base,x,y,node['point'])
            Q=M.cell(0.,0.)
            lo=endpoint(M,0.,Q,d); s0,s1=one.bounds(lo,'directional')
            dot=float(np.sum(g*d));k=M.derivative(0.)['excited_total_derivative_hartree']
            need(s0<dot<s1<0. and abs(dot-k)<3.e-8,'Same-state negative slope was not enclosed','E_NOCONV')
            visited,C,W=M.whole(max_cells=255)
            C=path_rows(C)
            oldin=membership(node['point'],C[0],-1.)
            atstart=compact(Q);q_in=membership(atstart,C[0],-1.)
            need(min(*oldin.values(),*q_in.values())>0.,'Prior landmark and current derivative witness fail common input cell','E_NOCONV')
            landed=localized(base,y,W[-1])
            atland=membership(landed['point'],C[-1],1.)
            need(min(atland.values())>0.,'Fresh backed-up gradient does not lie in final certified cell','E_NOCONV')
            hi=landed['energy_enclosure']
            m=one.bounds(lo,'energy')[0]+one.ARM*s0-one.bounds(hi,'energy')[1]
            need(m>one.MARGIN and one.contains(lo,'energy',node['excited_total_hartree'])
               and one.contains(hi,'energy',landed['excited_total_hartree']),'Enclosed energies and signed slope cannot prove strict Armijo','E_NOCONV')
            step=dict(old_geometry_bohr=x.tolist(),new_geometry_bohr=y.tolist(),displacement_bohr=d.tolist(),
               trial_trust_bohr=cap,trial_index=i,rejected_prior_trials=rejected,
               max_atom_step_bohr=float(np.max(np.linalg.norm(d,axis=1))),
               nuclear_clearance_lower_bohr=D,max_pair_distance_change_bohr=L,noncollinearity_sine_lower=S,
               path_cells_visited=visited,path_cells_accepted=len(C),rhf_ccsd_eom_cells=C,retained_shared_witnesses=W,
               old_point_in_first_cell=oldin,initial_slope_point=atstart,slope_point_in_first_cell=q_in,landed_point_in_last_cell=atland,
               initial_energy_and_slope_enclosure=lo,analytic_gradient_dot_chord_hartree=dot,separate_implicit_slope_hartree=k,
               landed_energy_enclosure=hi,enclosed_armijo_margin_lower_hartree=float(m),armijo_c=one.ARM,
               native_total_change_hartree=landed['excited_total_hartree']-node['excited_total_hartree'],
               root_gap_lower_hartree=min(q['separated_by'] for q in C),
               normalized_left_right_lower=min(q['normalized_left_right_lower'] for q in C),
               aufbau_gap_lower_hartree=min(q['aufbau_gap_lower_hartree'] for q in C))
            return step,landed,[]
        except (Error,SPError) as e:
            if e.code not in ('E_NOCONV','E_USAGE'):raise
            rejected.append(dict(trial_trust_bohr=cap,code=e.code,reason=str(e)))
    return None,None,rejected

def start_hash(t,c,a,n):
    return old._digest(dict(protocol=PROTOCOL,problem=problem(t),chart_sha256=c,anchor=a,node=n))

def link_hash(h,s,n):
    return old._digest(dict(prior=h,step=s,node=n))

def expected_status(t,c):
    n=c['nodes'][-1];g=t['gradient_tolerance_hartree_per_bohr']
    if n['projected_norm_interval'][1]<=g:return 'gradient_tolerance_met'
    if n['projected_norm']<=g:return 'gradient_bound_unresolved'
    if len(c['steps'])>=t['accepted_step_limit']:return 'iteration_limit'
    return 'step_not_qualified'

def calculate(t,prior):
    start=N.task(dict({k:t[k] for k in N.KEYS},schema=N.INPUT))
    fixed=F.task(dict(start,schema=F.INPUT,fixed_mo_one_body_probe=None));seed=F.verify(fixed,F.calculate(fixed))
    x=N.coordinates(t);B=Model([a['symbol'] for a in t['atoms']],t['charge'],x,x,t['singlet_rank'],seed)
    chart=fingerprint(B)
    orig=dict(rhf_state=[0.]*9,cc_state=seed['amplitudes_singlet_SD'])
    anchor=dict(rhf_mo_frame_coefficients=B.C0.tolist(),cc_state=orig['cc_state'],
                excitation_hartree=seed['singlet_root_hartree'],excited_total_hartree=seed['excited_total_hartree'])
    if prior is None:
        n=localized(B,x,orig);p=n['point']
        need(N.mx(np.array(p['rhf_state']))+1.e-11<p['rhf_radius']
           and N.mx(np.array(p['cc_state'])-orig['cc_state'])+1.e-11<p['cc_radius']
           and abs(p['root_center']-seed['singlet_root_hartree'])+1.e-11<p['root_radius']
           and one.contains(n['energy_enclosure'],'energy',seed['excited_total_hartree']),
           'Origin does not bind to admitted initial stable sparse root','E_NOCONV')
        c=dict(schema=CHECK,protocol=PROTOCOL,problem=problem(t),chart_sha256=chart,
               chart_anchor=anchor,nodes=[n],steps=[],links_sha256=[start_hash(t,chart,anchor,n)])
    else:
        check_checkpoint(t,prior,'E_INPUT')
        need(chart==prior['chart_sha256'] and old._same(anchor,prior['chart_anchor']),'Restart electronic chart, source or dependency identity changed','E_INPUT')
        c=copy.deepcopy(prior)
        n=c['nodes'][-1];seed2=c['steps'][-1]['retained_shared_witnesses'][-1] if c['steps'] else orig
        here=localized(B,np.array(n['geometry_bohr']),seed2)
        need(old._same(here,n),'Recomputed same-gauge landmark gradient/enclosures differ from checkpoint; no silent rebase','E_INPUT')
    fails=[]
    while expected_status(t,c)=='step_not_qualified':
        s,n,fails=attempt(t,B,c['nodes'][-1],trust(t,c['steps']))
        if s is None:break
        c['links_sha256'].append(link_hash(c['links_sha256'][-1],s,n))
        c['nodes'].append(n);c['steps'].append(s)
    final=c['nodes'][-1]
    return dict(ok=True,schema=RESULT,request=t,request_sha256=old._digest(t),status=expected_status(t,c),checkpoint=c,
       checkpoint_sha256=old._digest(c),restart_prefix_steps=0 if prior is None else len(prior['steps']),
       accepted_steps=len(c['steps']),last_verified_geometry_bohr=final['geometry_bohr'],
       last_verified_excited_total_hartree=final['excited_total_hartree'],final_rejected_trials=fails,
       limits=LIMITS,arithmetic=one.ARITHMETIC)

def vector(a,n):
    return type(a) is list and len(a)==n and all(old._number(z) for z in a)

def geom(a):
    need(type(a) is list and len(a)==6 and all(vector(q,3) for q in a),'Non-finite or wrong-sized ordered geometry/gradient')
    A=np.array(a)
    return A

def check_point(P):
    need(vector(P['rhf_state'],9) and vector(P['cc_state'],54)
       and 0.<P['rhf_radius']<=.023 and 0.<P['cc_radius']<=.055 and P['root_radius']>0.
       and P['root_exclusion_radius']-P['root_radius']>=.0005
       and P['normalized_left_right_lower']>=.12 and P['aufbau_gap_lower_hartree']>.015
       and min(P['real_collinear_curvature_lower'],P['imag_collinear_curvature_lower'])>.025
       and all(old._number(x) for x in (P['root_center'],P['root_exclusion_radius'],P['root_radius'])),
       'Wrong shape or nonpassing localized root, stability and Aufbau proof')
    for f,w,r in (('hf_q','hf_eta','rhf_radius'),('cc_q','cc_eta','cc_radius')):
        need(0.<=P[f]<.85 and 0.<P[w]+P[f]*P[r]<P[r],'Nonpassing localized contraction')

def check_node(n):
    P=n['point'];check_point(P)
    x=geom(n['geometry_bohr']);G=geom(n['cartesian_gradient_hartree_per_bohr']).ravel()
    F=geom(n['forward_cartesian_gradient_hartree_per_bohr']).ravel()
    R,U=internal(x);m=float(N.mx(R.T@G));e=n['energy_enclosure'];A=n['adjoint_forward_errors']
    need(set(A)=={'rhf_adjoint','cc_adjoint','rhf_forward','cc_forward'}
       and all(0.<=q<2.e-9 for q in A.values()) and e['energy_radius_hartree']>SPAD
       and one.contains(e,'energy',n['excited_total_hartree']) and abs(n['excitation_hartree']-P['root_center'])<P['root_radius']
       and n['native_gap_hartree']>.0005 and n['native_normalized_left_right']>.12
       and 0<=n['spin_square_residual']<1.e-8 and 0<=n['stationary_CCSD_residual']<3.e-12
       and n['nuclear_rigid_residual']==m<3.e-8
       and n['forward_agreement_hartree_per_bohr']==N.mx(F-G)<3.e-8
       and abs(n['projected_norm']-np.linalg.norm(U.T@G))<1.e-11,
       'Nonpassing localized analytic, rigid or forward full-gradient record')
    D=n['internal_derivative_bounds']
    need(type(D) is list and len(D)==12 and all(vector(q['direction'],18) and old._number(q['center'])
       and old._number(q['radius']) and q['radius']>SPAD for q in D),'Missing complete twelve-direction bound')
    V=np.column_stack([q['direction'] for q in D])
    need(N.mx(V.T@V-np.eye(12))<1.e-11 and N.mx(R.T@V)<1.e-11
       and all(abs(z-q['center'])<q['radius'] for z,q in zip(V.T@G,D))
       and n['projected_norm_interval']==interval_norm(D),
       'Internal derivative intervals must span the proper rigid-free complement')

def check_failures(f,cap,terminal):
    need(type(f) is list and len(f)<=3 and all(q['trial_trust_bohr']==cap*.5**i and q['trial_trust_bohr']>=MIN_STEP
      and q['code'] in ('E_USAGE','E_NOCONV') and type(q['reason']) is str and 0<len(q['reason'])<=2000
      for i,q in enumerate(f)),'Malformed bounded continuation refusal')
    if terminal:need(len(f)==3 or cap*.5**len(f)<MIN_STEP,'No stop before bounded retries or trust floor')

def check_step(t,c,i):
    S=c['steps'][i];A,B=c['nodes'][i:i+2]
    verify_chord(S)
    C=S['rhf_ccsd_eom_cells'];W=S['retained_shared_witnesses']
    need(type(C) is list and 1<=len(C)<=128 and S['path_cells_visited']==2*len(C)-1<=255
        and all(vector(q['rho_center'],9) and vector(q['rho_slope'],9) and vector(q['amp_center'],54)
          and vector(q['amp_slope'],54) and 0.<q['x_radius']<=.023 and 0.<q['t_radius']<=.055
          and q['aufbau_gap_lower_hartree']>.015 for q in C)
        and all(vector(q['rhf_state'],9) and vector(q['cc_state'],54)
          and 0.<q['rhf_radius']<=.023 and 0.<q['cc_radius']<=.055 and q['root_radius']>0. for q in W),
        'Invalid inherited sparse six-electron chord dimensions/stability or budget')
    start=S['initial_slope_point'];check_point(start)
    for P,row,u,k in ((A['point'],C[0],-1.,'old_point_in_first_cell'),
                      (start,C[0],-1.,'slope_point_in_first_cell'),
                      (B['point'],C[-1],1.,'landed_point_in_last_cell')):
        q=membership(P,row,u)
        need(q==S[k] and min(q.values())>0.,'Missing common landmark of adjoining RHF/CCSD/EOM enclosures')
    cap=trust(t,c['steps'][:i]);f=S['rejected_prior_trials'];check_failures(f,cap,False)
    j=S['trial_index']
    need(type(j) is int and 0<=j<3 and j==len(f) and S['trial_trust_bohr']==cap*.5**j>=MIN_STEP,
       'Invalid deterministic step trust or retry index')
    x,y,d,g=candidate(A,S['trial_trust_bohr']);R,_=internal(x)
    L,C0,Q=one.geometry(x,y)
    need(S['old_geometry_bohr']==A['geometry_bohr']==x.tolist() and S['new_geometry_bohr']==B['geometry_bohr']==y.tolist()
       and S['displacement_bohr']==d.tolist() and N.mx(R.T@d.ravel())<1.e-11
       and S['max_atom_step_bohr']==float(np.max(np.linalg.norm(d,axis=1)))<=S['trial_trust_bohr']+1.e-11
       and S['nuclear_clearance_lower_bohr']==L>.8 and S['max_pair_distance_change_bohr']==C0>.0005
       and S['noncollinearity_sine_lower']==Q>.08,
       'Ordered affine displacement or geometry guard not reproduced')
    lo,hi=S['initial_energy_and_slope_enclosure'],S['landed_energy_enclosure']
    a,b=one.bounds(lo,'directional');dot=float(np.sum(g*d))
    m=one.bounds(lo,'energy')[0]+one.ARM*a-one.bounds(hi,'energy')[1]
    need(min(lo['energy_radius_hartree'],lo['directional_radius_hartree'])>SPAD and old._same(hi,B['energy_enclosure'])
       and a<dot<b<0. and dot==S['analytic_gradient_dot_chord_hartree']
       and abs(dot-S['separate_implicit_slope_hartree'])<3.e-8 and S['armijo_c']==one.ARM
       and m==S['enclosed_armijo_margin_lower_hartree']>one.MARGIN
       and one.contains(lo,'energy',A['excited_total_hartree']) and one.contains(hi,'energy',B['excited_total_hartree'])
       and S['native_total_change_hartree']==B['excited_total_hartree']-A['excited_total_hartree']
       and S['root_gap_lower_hartree']==min(q['separated_by'] for q in C)
       and S['normalized_left_right_lower']==min(q['normalized_left_right_lower'] for q in C)
       and S['aufbau_gap_lower_hartree']==min(q['aufbau_gap_lower_hartree'] for q in C),
       'Failed same-state enclosed signed Armijo verification')

def check_checkpoint(t,c,code='E_COMPUTE'):
    try:
        need(type(c) is dict and set(c)=={'schema','protocol','problem','chart_sha256','chart_anchor','nodes','steps','links_sha256'}
            and c['schema']==CHECK and c['protocol']==PROTOCOL and SHA.fullmatch(c['chart_sha256'])
            and old._same(c['problem'],problem(t)),
            'Checkpoint physics, tolerances, ordered initial geometry or protocol changed')
        A,B,H=c['nodes'],c['steps'],c['links_sha256']
        need(type(A) is list and type(B) is list and type(H) is list and len(A)==len(H)==len(B)+1
           and len(B)<=t['accepted_step_limit'] and A[0]['geometry_bohr']==N.coordinates(t).tolist(),
           'Checkpoint is not a completed prefix for this requested total limit and original pose')
        o=c['chart_anchor'];p=A[0]['point']
        need(type(o['rhf_mo_frame_coefficients']) is list and len(o['rhf_mo_frame_coefficients'])==6
           and all(vector(q,6) for q in o['rhf_mo_frame_coefficients']) and vector(o['cc_state'],54)
           and old._number(o['excitation_hartree']) and old._number(o['excited_total_hartree'])
           and N.mx(np.array(p['rhf_state']))+1.e-11<p['rhf_radius']
           and N.mx(np.array(p['cc_state'])-o['cc_state'])+1.e-11<p['cc_radius']
           and abs(p['root_center']-o['excitation_hartree'])+1.e-11<p['root_radius']
           and one.contains(A[0]['energy_enclosure'],'energy',o['excited_total_hartree']),
           'Origin is not bound to the admitted numerical reference in its carried chart')
        for i,n in enumerate(A):
            check_node(n)
            if i:check_step(t,c,i-1)
            need(H[i]==(link_hash(H[i-1],B[i-1],n) if i else start_hash(t,c['chart_sha256'],o,n)),
                 'Checkpoint canonical proof-chain link differs')
    except (Error,ValueError,TypeError,KeyError,IndexError,ArithmeticError,RecursionError) as e:
        raise Error(code,'Six-electron checkpoint/proof validation failed: '+str(e)) from None

def verify(t,r,prior=None):
    try:
        need(type(r) is dict and r['ok'] is True and r['schema']==RESULT and old._same(t,r['request'])
          and r['request_sha256']==old._digest(t) and r['limits']==LIMITS and r['arithmetic']==one.ARITHMETIC,
          'Invalid output request binding or protocol')
        c=r['checkpoint'];check_checkpoint(t,c);S=c['steps'];n=c['nodes'][-1]
        prefix=len(prior['steps']) if prior is not None else 0
        need(r['checkpoint_sha256']==old._digest(c) and r['restart_prefix_steps']==prefix and r['accepted_steps']==len(S)
           and r['last_verified_geometry_bohr']==n['geometry_bohr']
           and r['last_verified_excited_total_hartree']==n['excited_total_hartree'],
           'Checkpoint count, final verified landmark, or prefix seal mismatch')
        if prior is not None:
            need(prior['chart_sha256']==c['chart_sha256'] and old._same(prior['chart_anchor'],c['chart_anchor'])
               and old._same(S[:prefix],prior['steps'])
               and old._same(c['nodes'][:prefix+1],prior['nodes'])
               and c['links_sha256'][:prefix+1]==prior['links_sha256'],'Returned proof chain rewrites a resumed input prefix')
        w=expected_status(t,c);f=r['final_rejected_trials'];check_failures(f,trust(t,S),w=='step_not_qualified')
        need(w==r['status'] and bool(f)==(w=='step_not_qualified'),'Stopping outcome does not follow interval/retry record')
        return r
    except (Error,ValueError,TypeError,KeyError,IndexError,ArithmeticError,RecursionError) as e:
        raise Error('E_COMPUTE','Invalid returned six-electron trajectory: '+str(e)) from None

def load_checkpoint(t,path,digest):
    need(type(digest) is str and SHA.fullmatch(digest),'Use caller-pinned lowercase checkpoint SHA-256','E_INPUT')
    try:
        with open(path,'rb') as f:b=f.read(CAP+1)
        if not 0<len(b)<=CAP or hashlib.sha256(b).hexdigest()!=digest:raise ValueError('Exact checkpoint bytes/size differ from caller pin')
        c=json.loads(b,object_pairs_hook=old._pairs)
        if b!=old._canonical(c):raise ValueError('Checkpoint bytes are not the canonical completed record')
    except (OSError,UnicodeError,ValueError,TypeError,RecursionError) as e:
        raise Error('E_INPUT','Cannot bind six-electron checkpoint: '+str(e)) from None
    check_checkpoint(t,c,'E_INPUT')
    return c

def save_checkpoint(c,path):
    p=Path(path);tmp=None
    try:
        with NamedTemporaryFile(mode='wb',prefix='.molviz-six-prefix-',dir=p.absolute().parent,delete=False) as f:
            tmp=Path(f.name);f.write(old._canonical(c));f.flush();os.fsync(f.fileno())
        os.link(tmp,p)  # Publish atomically on this filesystem, never overwrite.
    except (OSError,TypeError,ValueError) as e:
        raise Error('E_INPUT','Cannot publish checkpoint to a new path: '+str(e)) from None
    finally:
        if tmp is not None:tmp.unlink(missing_ok=True)

def worker(inp,out,checkpoint,digest):
    from .sparse_four_electron_cc import SparseCCError
    try:
        t=task(inp);r=calculate(t,load_checkpoint(t,checkpoint,digest) if checkpoint else None)
    except ImportError:r=dict(ok=False,code='E_ENGINE_MISSING',message='Pinned trajectory backend requires PySCF 2.15.1, NumPy and SciPy')
    except (Error,SPError,SparseCCError) as e:r=dict(ok=False,code=getattr(e,'code','E_NOCONV'),message=str(e))
    except (ArithmeticError,ValueError,RuntimeError,np.linalg.LinAlgError) as e:
        r=dict(ok=False,code='E_NOCONV',message='Same-chart six-electron continuation did not close: '+str(e))
    Path(out).write_bytes(old._canonical(r))

BOOT='import sys;sys.path.insert(0,sys.argv[1]);from molviz.sparse_six_electron_trajectory import worker;worker(*sys.argv[2:])'

def run(t,*,pyscf_python=None,timeout=500,checkpoint_in=None,checkpoint_sha256=None,checkpoint_out=None):
    t=task(t)
    need(type(timeout) is int and 5<=timeout<=750,'Six-electron trajectory timeout must be 5–750 seconds','E_USAGE')
    need((checkpoint_in is None)==(checkpoint_sha256 is None),'Checkpoint path and caller-pinned SHA are required together','E_INPUT')
    prior=load_checkpoint(t,checkpoint_in,checkpoint_sha256) if checkpoint_in is not None else None
    if checkpoint_out is not None:
        try:p=Path(checkpoint_out);available=p.parent.is_dir() and not os.path.lexists(p)
        except (OSError,TypeError,ValueError):available=False
        need(available,'Checkpoint output must be a new path in an existing directory','E_INPUT')
    backend=os.fspath(pyscf_python) if pyscf_python is not None else sys.executable
    need(os.path.isabs(backend) and Path(backend).is_file(),'Use the absolute pinned backend Python','E_ENGINE_MISSING')
    base=Path(__file__).resolve().parents[1]
    with TemporaryDirectory(prefix='molviz-six-eom-trajectory-') as tmp:
        I,O,P=[Path(tmp)/s for s in ('input.json','result.json','checkpoint.json')]
        I.write_bytes(old._canonical(t))
        if prior is not None:P.write_bytes(old._canonical(prior))
        env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',
                 PYTHONDONTWRITEBYTECODE='1',TMPDIR=tmp,PYSCF_TMPDIR=tmp)
        try:w=subprocess.run([backend,'-I','-c',BOOT,str(base),str(I),str(O),str(P) if prior is not None else '',
               checkpoint_sha256 or ''],cwd=tmp,env=env,stdin=subprocess.DEVNULL,capture_output=True,timeout=timeout)
        except subprocess.TimeoutExpired:raise Error('E_TIMEOUT','Six-electron trajectory timed out; no unsealed partial checkpoint published') from None
        except (OSError,ValueError):raise Error('E_ENGINE_MISSING','Pinned backend unavailable') from None
        need(w.returncode==0 and O.is_file() and 0<O.stat().st_size<=CAP,'Missing, failed or excessive trajectory output')
        try:r=json.loads(O.read_bytes(),object_pairs_hook=old._pairs)
        except (ValueError,TypeError,UnicodeError,RecursionError):raise Error('E_COMPUTE','Malformed trajectory worker output') from None
    if not r.get('ok'):raise Error(r['code'],r['message'])
    r=verify(t,r,prior)
    if checkpoint_out is not None:save_checkpoint(r['checkpoint'],p)
    return r
