"""One short all-coordinate accepted descent or a fail-closed true-domain refusal."""
import copy
import numpy as np
from .eom_four_electron_segment import Error
from .eom_four_electron_descent import path_rows,verify_chord
from .eom_six_electron_path_core import endpoint,SPAD
from .eom_sparse_sp_triatomic_model import internal_basis
from .eom_six_electron_sp_gradient import gradients
from .sparse_six_electron_trajectory import membership,compact
from .sparse_six_electron_descent import bounds,contains

GPAD=2.e-11
ARM=1.e-4
MARGIN=2.e-9
MIN=.002
MAX=.0025

def need(v,m,c='E_NOCONV'):
    if not v:raise Error(c,m)

def direction(x,w,cap):
    R,U=internal_basis(x)
    g=np.array(w['cartesian_gradient_hartree_per_bohr'])
    z=(U@(U.T@g.ravel())).reshape(3,3)
    need(np.linalg.norm(z)>1.e-6,'No resolvable internal descent; no minimum inferred')
    y=x-cap*z/np.max(np.linalg.norm(z,axis=1));return y,y-x,g,R

def geometry(x,y):
    internal_basis(y)
    d=y-x
    x0,x1=x[1:]-x[0];d0,d1=d[1:]-d[0]
    numerator=np.linalg.norm(np.cross(x0,x1))-np.linalg.norm(np.cross(d0,x1)+np.cross(x0,d1))-np.linalg.norm(np.cross(d0,d1))-GPAD
    upper=(max(np.linalg.norm(x0),np.linalg.norm(x0+d0))+GPAD)*(max(np.linalg.norm(x1),np.linalg.norm(x1+d1))+GPAD)
    area=float(numerator/upper)
    dist=[];chg=[]
    for i,j in ((1,0),(2,0),(2,1)):
        a=x[i]-x[j];v=d[i]-d[j];q=float(v@v);u=np.clip(-float(a@v)/q,0.,1.) if q>0. else 0.
        dist.append(float(np.linalg.norm(a+u*v)-GPAD))
        chg.append(float(np.linalg.norm(y[i]-y[j])-np.linalg.norm(a)))
    L,C=min(dist),max(abs(c) for c in chg)
    need(L>.8 and C>.0005 and area>.08,'Actual affine nuclear chord misses clearance, meaningful internal motion or triangle-area gate')
    return L,C,area

def calculate(base,A,grad,cap):
    x=base.p0;y,d,g,_=direction(x,grad,cap);L,C,S=geometry(x,y)
    M=copy.copy(base);M.p1=y;M.delta=d
    M.cache={-1.:dict(x=A['cell']['x'],t=A['cell']['t'])}
    P=M.cell(0.,0.)
    lo=endpoint(M,0.,P,d);lower,upper=bounds(lo,'directional')
    dot=float(np.sum(g*d));imp=M.derivative(0.)['excited_total_derivative_hartree']
    need(lower<dot<upper<0. and abs(dot-imp)<3.e-8 and contains(lo,'energy',grad['excited_total_hartree']),
      'Independent signed initial derivative/point energy cannot be bound to a negative same-state slope')
    n,c,w=M.whole(max_cells=255);pc=path_rows(c)
    old=membership(compact(A),pc[0],-1.);start=membership(compact(P),pc[0],-1.)
    need(min(*old.values(),*start.values())>0.,'Origin point or separately recalculated slope anchor does not bind first cell')
    B=M.cell(1.,1.);hi=endpoint(M,1.,B)
    landed=membership(compact(B),pc[-1],1.)
    margin=bounds(lo,'energy')[0]+ARM*lower-bounds(hi,'energy')[1]
    need(min(landed.values())>0. and margin>MARGIN,
         'Landed proof overlaps poorly or does not establish a strict enclosed Armijo decrease; no step accepted')
    end=gradients(M,B,1.)
    need(contains(hi,'energy',end['excited_total_hartree']),'Landed full gradient does not identify its same-state point energy')
    return dict(ok=True,start_geometry_bohr=x.tolist(),landed_geometry_bohr=y.tolist(),displacement_bohr=d.tolist(),cap=cap,
       max_atom_displacement_bohr=float(np.max(np.linalg.norm(d,axis=1))),nuclear_clearance_lower_bohr=L,
       largest_endpoint_pair_change_bohr=C,whole_triangle_sine_lower=S,path_cells_visited=n,path_cells_accepted=len(pc),
       rhf_ccsd_eom_cells=pc,retained_shared_witnesses=w,old_local_in_first=old,slope_local_in_first=start,landed_local_in_last=landed,
       initial_slope_point=compact(P),landed_point=compact(B),initial_enclosure=lo,final_enclosure=hi,landed_gradient=end,
       point_gradient_signed_slope=dot,independent_implicit_signed_slope=imp,armijo_c=ARM,strict_Armijo_margin=float(margin),
       native_excited_energy_change_Ha=end['excited_total_hartree']-grad['excited_total_hartree'],
       whole_root_gap_lower_Ha=min(q['separated_by'] for q in pc),
       whole_normalized_left_right_lower=min(q['normalized_left_right_lower'] for q in pc),
       whole_aufbau_gap_lower=min(q['aufbau_gap_lower_hartree'] for q in pc),native_reference_frame=base.C0.tolist())

def verify(t,r):
    s=r['step'];P=s['rhf_ccsd_eom_cells'];A=r['admitted_point'];G=r['simultaneous_full_gradient'];B=s['landed_gradient']
    verify_chord(s)
    vec=lambda z,n:type(z) is list and len(z)==n and all(type(q) in (float,int) and np.isfinite(q) for q in z)
    need(s['ok'] is True and s['path_cells_visited']==2*len(P)-1<=255 and all(
       all(vec(q[k],n) for k,n in (('rho_center',12),('rho_slope',12),('amp_center',90),('amp_slope',90)))
       and q['norm_invariant_schur'] is True and q['neumann_margin']>0 and q['rouche_margin']>0
       and q['aufbau_gap_lower_hartree']>.015 for q in P),
       'Missing certified 12/90 stationary/root cell or signed interval space','E_COMPUTE')
    # The public point validator covers the explicitly calculated local range.
    for o,p,u,k in ((A,P[0],-1.,'old_local_in_first'),(s['initial_slope_point'],P[0],-1.,'slope_local_in_first'),
                   (s['landed_point'],P[-1],1.,'landed_local_in_last')):
        j=membership(o,p,u)
        need(j==s[k] and min(j.values())>0.,'Missing link to a common stationary CCSD/EOM endpoint','E_COMPUTE')
    x=np.array(r['coordinates_bohr']);y,d,g,R=direction(x,G,t['max_cartesian_atom_step_bohr'])
    L,C,S=geometry(x,y);near=float(np.max(np.linalg.norm(d,axis=1)))
    need(s['start_geometry_bohr']==x.tolist() and s['landed_geometry_bohr']==y.tolist() and s['displacement_bohr']==d.tolist()
       and s['cap']==t['max_cartesian_atom_step_bohr'] and s['native_reference_frame']==r['held_fixed_reference_frame']
       and near==s['max_atom_displacement_bohr']<=s['cap']+GPAD and np.max(abs(R.T@d.ravel()))<GPAD
       and L==s['nuclear_clearance_lower_bohr'] and C==s['largest_endpoint_pair_change_bohr'] and S==s['whole_triangle_sine_lower'],
       'The claimed decision differs from the actual rigid-free affine nuclear chart','E_COMPUTE')
    lo,hi=s['initial_enclosure'],s['final_enclosure'];l,u=bounds(lo,'directional');dot=float(np.sum(g*d))
    m=bounds(lo,'energy')[0]+ARM*l-bounds(hi,'energy')[1]
    F,T=[np.array(B[k]) for k in ('cartesian_gradient_hartree_per_bohr','forward_cartesian_gradient_hartree_per_bohr')]
    R1,_=internal_basis(y)
    need(F.shape==T.shape==(3,3) and np.max(abs(F-T))<3.e-8 and np.max(abs(R1.T@F.ravel()))<3.e-8
       and min(lo['energy_radius_hartree'],lo['directional_radius_hartree'],hi['energy_radius_hartree'])>SPAD
       and l<dot<u<0. and s['point_gradient_signed_slope']==dot and abs(s['independent_implicit_signed_slope']-dot)<3.e-8
       and s['strict_Armijo_margin']==m>MARGIN and s['armijo_c']==ARM
       and contains(lo,'energy',G['excited_total_hartree']) and contains(hi,'energy',B['excited_total_hartree'])
       and s['native_excited_energy_change_Ha']==B['excited_total_hartree']-G['excited_total_hartree']
       and all(s[k]==min(v[w] for v in P) for k,w in (
           ('whole_root_gap_lower_Ha','separated_by'),('whole_normalized_left_right_lower','normalized_left_right_lower'),
           ('whole_aufbau_gap_lower','aufbau_gap_lower_hartree'))),
       'Unproven negative initial slope, landed root gradient or strict Armijo margin','E_COMPUTE')
