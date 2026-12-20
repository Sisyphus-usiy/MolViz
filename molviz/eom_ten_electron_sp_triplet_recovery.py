"""One additional whole physical S=1 triplet chord in the exact retained AO/MO gauge."""
import copy
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.linalg import eig
from . import sparse_ten_electron_sp_triplet_step_public as PATH
from .eom_four_electron_segment import Error
from .eom_ten_electron_sp_point import (B, NAMES, PAD, ClosedShellState, box_ao, fock_eval, mx, need, nuclear)
from .eom_ten_electron_sp_triplet_point import Triplet,pair
from .eom_ten_electron_sp_triplet_chord import (TripletChord,make_base,displacement,internals,geometry,limits,inside,
    ARM,MARGIN)
from .eom_four_electron_descent import path_rows,verify_chord
from .sparse_six_electron_trajectory import compact,membership

old=PATH.old
RESULT='molviz.sparse-ten-electron-sp-eom-triplet-two-chord-result/1'
STATUS='two_guarded_triplet_chords_accepted_no_geometry_convergence_test'
SCOPE=('Exactly two independently enclosed same-state S=1 moving-basis chords on an admitted 10-electron seven '
       'Cartesian s/p STO-3G all-electron nonlinear structure with a stable singlet RHF/CCSD reference. Same carried '
       'metric/Cayley chart, pre-existing isolated triplet disc and exact spin-free M_s partner. Each accepted chord '
       'has its own strict enclosed Armijo gate. No optimization convergence, minimum, optical transition, spin-orbit, '
       'general EOM spectrum or Windows. Conservative analytic majorants with binary64 slack, not outward-rounded arithmetic.')
POLICY=('Authenticate caller-pinned prior public bytes and fully rerun their exact scientific chord. The landed geometry, '
        'original AO/MO gauge, both stationary centers and the old triplet disc are used directly, without endpoint SCF '
        'reinitialization or ordinal root reselection. A numerical index is reconstructed only after unique membership '
        'of the old disc. The previous and newly enclosed anchor fit both neighboring whole cells. Any new failed step '
        'emits no new coordinates or purported convergence; the prior receipt remains untouched.')
EF='numerical_triplet_total_energy_hartree'
SP='selected_triplet_excitation_hartree'
K='cartesian_gradient_hartree_per_bohr'
SIX=('rhf_state','cc_state','rhf_radius','cc_radius','root_center','root_radius')

def sha(b):return hashlib.sha256(b).hexdigest()

def pretty(r):return (json.dumps(json.loads(old._canonical(r)),allow_nan=False,indent=2)+'\n').encode()

def parse_receipt(raw):
    try:
        need(type(raw) is bytes and 0<len(raw)<=2**23,'Expected bounded v35 one-chord prior receipt bytes','E_INPUT')
        r=json.loads(raw,object_pairs_hook=old._pairs)
        need(type(r) is dict and r.get('schema')==PATH.RESULT,'Only an accepted v35-format 10e triplet one-chord receipt can resume','E_INPUT')
        t=PATH.submit(r['request'])
        PATH.validate(t,r)
        return t,r
    except (Error,TypeError,KeyError,IndexError,ValueError,RecursionError) as e:
        raise Error('E_INPUT','Ineligible prior triplet chord: '+str(e)) from None

def replay(t,r):
    f=PATH.calculate(t)
    PATH.validate(t,f)
    need(old._same(f,r),'Prior triplet receipt fails exact regenerated stationary/chord science replay','E_INPUT')
    return f

def rehydrate(t,W):
    # Only initial geometry is supplied to old native RHF; nothing at the landed
    # geometry is initialized by an unconstrained eigensolver or new RHF guess.
    P=copy.copy(make_base(t,PATH.G.xyz(t)))
    need(np.array_equal(P.C0,W['initial_RHF_MO_frame']),
         'Original AO/MO frame cannot be reproduced','E_INPUT')
    P.X=x=np.array(W['landed_geometry_bohr']);P.raw=P.gauss.evaluate(x)
    Z=box_ao(P,[P.raw[n] for n in NAMES],0.)
    need(Z is not None,'Resumed exact chart does not have a positive AO metric')
    last=W['landed_point'];P.k=np.array(last['rhf_state']);u=np.array(last['cc_state'])
    F,J,h,g=fock_eval(*[B(a.m) for a in Z],P.k)
    P.G=G=P.det;P.T=T=Triplet(G)
    P.W=Q=ClosedShellState(G,G.hamiltonian(h.m,g.m),u)
    P.mo=h,g;P.orb_J=J.m;P.cc_J=Q.jac()
    M=T.shifted_projected(Q)
    e,L,R=eig(M,left=True,right=True)
    m=np.flatnonzero(abs(e-last['root_center'])<last['root_radius'])
    need(len(m)==1,'No unique physical triplet inside the previously certified root disc; no rank fallback')
    P.rank=int(np.flatnonzero(np.lexsort((e.imag,e.real))==m[0])[0])
    P.target_pair=pair(M,P.rank)
    E,P.nt=nuclear(x,P.gauss.Z);P.total=float(Q.energy+P.target_pair[0]+E);P.ground=float(Q.energy+E)
    F0=W['landed_full_gradient'];F1=P.gradient()
    diagnostics=dict(rhf_residual_Ha=float(mx(F.m)),ccsd_residual_Ha=float(mx(Q.residual)),
       maximum_cartesian_gradient_reconstruction_error_Ha_per_bohr=float(mx(np.asarray(F1[K])-np.asarray(F0[K]))),
       total_energy_reconstruction_error_Ha=abs(F1[EF]-F0[EF]),gap_reconstruction_error_Ha=abs(F1[SP]-F0[SP]))
    need(diagnostics['rhf_residual_Ha']<1.e-10 and diagnostics['ccsd_residual_Ha']<3.e-12
         and diagnostics['maximum_cartesian_gradient_reconstruction_error_Ha_per_bohr']<3.e-10
         and max(diagnostics['total_energy_reconstruction_error_Ha'],diagnostics['gap_reconstruction_error_Ha'])<3.e-11
         and inside(W['landed_enclosure'],'energy',F1[EF]) and abs(F1[SP]-last['root_center'])<last['root_radius'],
         'Reconstructed numerical gradient or stationary/selected-root residual fails the original landed knot')
    return P,F1,diagnostics

def margins(v,a,b):
    return dict(previous_last_cell=membership(v,a,1.),continued_first_cell=membership(v,b,-1.))

def second(t,r,c,n):
    W=r['accepted_chord'];P,F,D=rehydrate(t,W);x=P.X
    d,N=displacement(x,F[K],c)
    C=TripletChord(P,None,d);y=C.coords(1.)
    a,b,j=geometry(x,y);p=int(np.argmax(C.gauss.Z))
    U=C.cell(0.,0.)
    need(U is not None,'Resumed same-gauge point cannot be separately enclosed for new signed slope')
    A=C.endpoint(0.,U,True);l,u=limits(A,'directional')
    slope=float(np.sum(d*np.asarray(F[K])));q=C.predictor(0.,U['cell'])
    need(l<slope<u<0. and abs(q['adj']-slope)<3.e-8 and abs(q['primal']-slope)<3.e-8
         and inside(A,'energy',F[EF]),'Resumed signed negative initial slope/energy not independently enclosed')
    boxes,links=C.cover(n);lines=path_rows(boxes)
    old_cell=W['rhf_ccsd_eom_cells'][-1];new_cell=lines[0]
    start=compact(U);prior=W['landed_point']
    J=dict(previous_anchor=margins(prior,old_cell,new_cell),new_anchor=margins(start,old_cell,new_cell))
    need(min(i for zz in J.values() for z in zz.values() for i in z.values())>0.,
         'Two whole chords do not share a common contracted RHF/CCSD and unique physical triplet point at the join')
    V=C.cell(1.,1.);end=compact(V);land=membership(end,lines[-1],1.)
    B0=C.endpoint(1.,V,False);m=limits(A,'energy')[0]+ARM*l-limits(B0,'energy')[1]
    need(min(land.values())>0. and m>MARGIN,
         'Continued landed witness or strict endpoint Armijo energy bound not qualified; no new accepted step')
    H=C.final_grad(V);qf=V['cell']
    partner=C.triplet.spin_check(C.det,qf['W'],qf['h'].m,qf['g'].m,qf['J1'])
    need(inside(B0,'energy',H[EF]),'Continued final gradient does not bind its same-chart endpoint energy')
    return dict(start_geometry_bohr=x.tolist(),landed_geometry_bohr=y.tolist(),displacement_bohr=d.tolist(),
      central_atom_index=p,internal_radials_bohr_and_angle_rad_initial=internals(x,p),internal_radials_bohr_and_angle_rad_final=internals(y,p),
      actual_max_cartesian_atom_step_bohr=float(max(np.linalg.norm(d,axis=1))),rigid_projected_initial_gradient_norm_Ha_per_bohr=N,
      minimum_pair_clearance_lower_bohr=a,largest_pair_change_bohr=b,whole_triangle_sine_lower=j,
      original_RHF_MO_frame=P.C0.tolist(),numeric_midpoint_selector_rank=P.rank+1,
      anchor_selected_by_unique_old_landed_excitation_disc_not_requested_ordinal=True,
      original_landed_root_disc_selection_count=1,reconstructed_prior_landed_residuals=D,join_witness_membership=J,
      initial_full_gradient=F,landed_full_gradient=H,landed_spin_partner_check=partner,path_cells_visited=C.tries,
      path_cells_accepted=len(boxes),rhf_ccsd_eom_cells=lines,retained_shared_witnesses=links,rejected_parent_cells=C.fails,
      first_slope_point=start,landed_point=end,landed_point_margin=land,initial_enclosure=A,landed_enclosure=B0,
      whole_chord_S=1,whole_computed_Ms=0,exact_spin_free_ladder_Ms_plus_1=True,
      signed_point_gradient_slope_Ha=slope,signed_implicit_slope_Ha=q['adj'],signed_implicit_forward_slope_Ha=q['primal'],
      actual_native_energy_change_Ha=H[EF]-F[EF],armijo_c=ARM,strict_Armijo_margin_lower_Ha=float(m),
      whole_branch_clearance_lower_Ha=min(p['separated_by'] for p in boxes),
      whole_normalized_left_right_lower=min(p['normalized_left_right_lower'] for p in boxes),
      whole_RHF_Aufbau_gap_lower_Ha=min(p['aufbau_gap_lower_hartree'] for p in boxes))

def compose(t,r,p,c,n):
    W=r['accepted_chord'];S=second(t,r,c,n)
    return dict(ok=True,schema=RESULT,scope=SCOPE,checkpoint_policy=POLICY,termination=STATUS,
      accepted_steps=2,geometry_convergence_test_performed=False,initial_request=t,
      initial_request_sha256=old._digest(t),prior_receipt_sha256=p,prior_receipt_pretty_sha256=sha(pretty(r)),
      prior_canonical_receipt_scientifically_reproduced=True,next_max_atom_displacement_bohr=c,next_proof_node_budget=n,
      authenticated_prior_receipt=r,
      first_chord=dict(landed_geometry_bohr=W['landed_geometry_bohr'],accepted_armijo_margin_lower_Ha=W['strict_Armijo_margin_lower_Ha'],
          actual_native_energy_change_Ha=W['actual_native_energy_change_Ha'],path_cells_accepted=W['path_cells_accepted']),
      continued_chord=S,total_energy_change_both_chords_Ha=S['landed_full_gradient'][EF]-W['initial_full_gradient'][EF])
