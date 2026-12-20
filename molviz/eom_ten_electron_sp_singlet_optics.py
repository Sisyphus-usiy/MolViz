"""Authenticated 10e singlet vertical state-property contraction at an accepted path knot."""
import json
import hashlib
import re
from pathlib import Path
import numpy as np
from scipy.linalg import eig
from . import sparse_ten_electron_sp_step_public as PATH
from .eom_ten_electron_sp_chord import make_base
from .eom_ten_electron_sp_point import (B, NAMES, orbit_chart, differentiate_metric, mo_transform,
     fock_eval, nuclear, ClosedShellState, exp_action, mx, need)
from .eom_six_electron_sp_optical import ao_position,HA_EV,HC_EV_NM,RES
from .eom_four_electron_segment import Error

old=PATH.old
RESULT='molviz.ten-electron-singlet-guarded-path-vertical-optical-result/1'
POLICY=('Caller SHA-256 binds original v33-format positive singlet receipt bytes. The worker fully regenerates and '
        'validates that exact previously accepted receipt, then selects the isolated physical singlet by the '
        'addressed shared-knot disc in the original MO chart, not an excitation window, global spectrum policy, or '
        'new energy ordinal. Complex spectators outside the selected singlet disc are allowed.')
SCOPE=('10e/7 real Cartesian s/p STO-3G, stable closed-shell all-electron RCCSD and isolated positive real singlet '
       'EOM-EE-CCSD at an actual accepted one-step path knot, fixed same-geometry bidirectional biorthogonal '
       'length-gauge transition moments and signed oscillator contraction. No equilibrium/relaxed emission, '
       'transition rate, spectrum, lifetime, triplet intensity, spin-orbit coupling, or Windows. Numerical signed '
       'transition values are not interval-certified intensities. Electronic gap uses pinned binary64 enclosures with slack.')
HEX=re.compile(r'[0-9a-f]{64}\Z')
SHIFT=np.array([.271,-.637,.123])
SHIFT2=np.array([-.521,.333,.766])
TOL={
    'ground_left_lambda_residual_Ha':1.e-9,'reference_row_right_root_residual_Ha':1.e-9,'projected_right_residual_Ha':1.e-9,
    'projected_left_residual_Ha':1.e-9,'biorthogonality_before_similarity':1.e-9,'physical_state_pair_biorthogonality':1.e-9,
    'spin_square_both_untransformed_states_and_dual':1.e-9,'stationary_ground_SD_CCSD_max_residual_Ha':3.e-12,
    'stationary_RHF_orbital_residual_Ha':1.e-10,'transported_AO_orthogonality_residual':1.e-10,
    'AO_origin_translation_identity_max_bohr':2.e-10,'shifted_total_electric_moment_max_difference_e_bohr':2.e-10,
    'offdiagonal_electron_number_max_abs':2.e-10,'offdiagonal_physical_overlap_max_abs':2.e-10,
    'reciprocal_scale_invariant_dyad_residual_e2_bohr2':2.e-12
}
def H(b):return hashlib.sha256(b).hexdigest()
def pretty_cli(q):return (json.dumps(json.loads(old._canonical(q)),allow_nan=False,indent=2)+'\n').encode()
def load(path,pin,nodes):
    need(type(pin) is str and HEX.fullmatch(pin) is not None,'Explicit 64 lowercase hex SHA-256 of prior guarded singlet receipt required','E_INPUT')
    try:q=Path(path)
    except TypeError:raise Error('E_INPUT','Provide a path to an actual accepted singlet receipt') from None
    try:
        with q.open('rb') as f:raw=f.read(2**23+1)
    except OSError:raise Error('E_INPUT','Cannot read the caller-pinned singlet receipt') from None
    need(0<len(raw)<=2**23 and H(raw)==pin,'Caller SHA-256 does not bind exactly these prior singlet result bytes','E_INPUT')
    try:
        A=json.loads(raw,object_pairs_hook=old._pairs)
        need(type(A) is dict and A.get('schema')==PATH.RESULT,'Only a previously accepted 10e singlet path is admissible','E_INPUT')
        t=PATH.submit(A['request'])
        PATH.validate(t,A)
    except (Error,TypeError,ValueError,KeyError,IndexError,RecursionError) as e:
        raise Error('E_INPUT','Malformed, ineligible, or unwitnessed singlet pathway: '+str(e)) from None
    arr=A['accepted_chord']['retained_shared_witnesses']
    if nodes is None:q=(len(arr)-1,)
    else:
        need(type(nodes) in (tuple,list) and 1<=len(nodes)<=3 and all(type(v) is int for v in nodes) and
             len(set(nodes))==len(nodes),'Give 1–3 distinct integer shared-node indices or omit for landed knot','E_USAGE')
        q=tuple(nodes)
    need(all(0<=v<len(arr) for v in q),'Requested node is outside the complete accepted path index','E_USAGE')
    return raw,A,t,q

def loc_state(M,witness,x):
    G=M.det;C0=M.C0;k=np.array(witness['rhf_state']);t=np.array(witness['cc_state'])
    raw=M.gauss.evaluate(x)
    S,K,V,eri=[raw[v][0] for v in NAMES]
    U,_=differentiate_metric(C0,B(S),B(np.zeros_like(S)),False)
    O=orbit_chart(k)[1];C=U.m@O.m
    T,A=mo_transform(B(K+V),B(eri),B(C))
    F,_,*_=fock_eval(*mo_transform(B(K+V),B(eri),U),k)
    ortho=float(mx(C.T@S@C-np.eye(G.n)))
    W=ClosedShellState(G,G.hamiltonian(T.m,A.m),t)
    return G,W,C,S,float(mx(F.m)),ortho

def native_vectors(G,W,wit):
    J=W.jac('eom')
    all_e,L,R=eig(J,left=True,right=True)
    c,r=wit['root_center'],wit['root_radius']
    candidates=np.flatnonzero(abs(all_e-c)<r)
    need(len(candidates)==1,'Locked shared singlet disc does not reconstruct one numerical root; no ordinal fallback')
    j=int(candidates[0]);z=all_e[j];n=float(min(abs(z-np.delete(all_e,j))))
    l=L[:,j].real;w=R[:,j].real;d=float(l@w)
    need(abs(z.imag)<1.e-9 and z.real>.015 and n>.0005 and .12<abs(d)<=1.+1.e-14,
         'The uniquely witnessed selected state fails physical real/positive spectral or biorthogonal gate')
    om=float(z.real);l=l/d
    eta=G.drop(W.apply(G.e0,transpose=True))
    sigma=float(np.linalg.svd(J,compute_uv=False)[-1])
    need(sigma>.001,'Ground left Lambda constraint is ill-conditioned in the same stationary manifold')
    lam=np.linalg.solve(J.T,-eta);r0=float(-lam@w)
    Lg=G.e0+G.lift(lam);Rg=G.e0
    Le=G.lift(l);Re=r0*G.e0+G.lift(w)
    bi=mx(np.vstack([Lg,Le])@np.column_stack([Rg,Re])-np.eye(2))
    diag=dict(ground_left_lambda_residual_Ha=float(mx(J.T@lam+eta)),
        reference_row_right_root_residual_Ha=float(abs(om*r0-eta@w)),
        projected_right_residual_Ha=float(mx(J@w-om*w)),projected_left_residual_Ha=float(mx(J.T@l-om*l)),
        biorthogonality_before_similarity=float(bi),
        spin_square_both_untransformed_states_and_dual=max(float(mx(G.S2@v)) for v in (Lg,Rg,Le,Re)),
        stationary_ground_SD_CCSD_max_residual_Ha=float(mx(W.residual)),
        numerical_ungauged_normalized_left_right=float(abs(d)),root_reference_component=r0,
        ground_left_Lambda_norm=float(np.linalg.norm(lam)),ground_cross_projected_J_min_singular_value_Ha=sigma,
        minimum_numerical_spectator_distance_Ha=n,
        measured_remote_nonreal_spectators=[[float(x.real),float(x.imag)] for k,x in enumerate(all_e) if k!=j and abs(x.imag)>1.e-9])
    ex=lambda R,s,transpose=False:exp_action(W.T.T if transpose else W.T,R,s,G.degree)
    return om,(ex(Rg,1.),ex(Lg,-1.,True),ex(Re,1.),ex(Le,-1.,True)),diag

def optical(M,x,w):
    G,W,C,S,rhf,ortho=loc_state(M,w,x)
    om,(a,b,c,d),D=native_vectors(G,W,w)
    O=M.gauss.Z@x/np.sum(M.gauss.Z);shifts=[np.zeros(3),SHIFT,SHIFT2]
    A=[ao_position(M.gauss,x,O+k) for k in shifts]
    Z=np.zeros((G.n,)*4);q=[]
    for V,k in zip(A,shifts):
        e=np.einsum('xpq,pi,qj->xij',V,C,C)
        J=[G.hamiltonian(v,Z) for v in e]
        ns=M.gauss.Z@(x-O-k)
        q.append(np.array([[float(-b@(F@c)+v*(b@c)),float(-d@(F@a)+v*(d@a))] for F,v in zip(J,ns)]).T)
    bi=float(mx(np.vstack([b,d])@np.column_stack([a,c])-np.eye(2)))
    pop=G.hamiltonian(np.eye(G.n),Z)
    blank=float(max(abs(b@c),abs(d@a)))
    charge=float(max(abs(b@(pop@c)),abs(d@(pop@a))))
    eta=-1.867;d1=q[0].copy()
    # Re-evaluate with actually rescaled vectors, nuclear offdiagonal included,
    # rather than multiplying the already-produced dipole numbers.
    C0=np.einsum('xpq,pi,qj->xij',A[0],C,C);N=M.gauss.Z@(x-O);J=[G.hamiltonian(v,Z) for v in C0]
    p=np.array([[float(-b@(F@(eta*c))+v*(b@(eta*c))),float(-(d/eta)@(F@a)+v*((d/eta)@a))] for F,v in zip(J,N)]).T
    D.update(physical_state_pair_biorthogonality=bi,stationary_RHF_orbital_residual_Ha=rhf,
         transported_AO_orthogonality_residual=ortho,
         AO_origin_translation_identity_max_bohr=max(float(mx(A[0]-a0-k[:,None,None]*S)) for a0,k in zip(A,shifts)),
         shifted_total_electric_moment_max_difference_e_bohr=max(float(mx(q[0]-p0)) for p0 in q),
         offdiagonal_electron_number_max_abs=charge,offdiagonal_physical_overlap_max_abs=blank,
         reciprocal_scale_invariant_dyad_residual_e2_bohr2=float(mx(np.outer(*p)-np.outer(*d1))))
    g=W.energy+nuclear(x,M.gauss.Z)[0]
    return dict(gap_Ha=om,ground_CCSD_total_Ha=float(g),reference_center_of_charge_bohr=O.tolist(),
        numerical_transported_MO_frame=C.tolist(),moments_e_bohr=q[0].tolist(),
        shifted_moments_e_bohr=[p.tolist() for p in q[1:]],ordered_dyad_e2_bohr2=np.outer(*q[0]).tolist(),diagnostics=D)

def verify_optical(t,R,ind,o):
    W=R['accepted_chord'];s=W['retained_shared_witnesses'][ind]['s'];w=W['retained_shared_witnesses'][ind]
    x=np.array(W['start_geometry_bohr'])+s*np.array(W['displacement_bohr'])
    D=o['diagnostics'];extra={'numerical_ungauged_normalized_left_right','root_reference_component','ground_left_Lambda_norm',
         'ground_cross_projected_J_min_singular_value_Ha','minimum_numerical_spectator_distance_Ha','measured_remote_nonreal_spectators'}
    need(set(D)==set(TOL)|extra and all(old._number(D[k]) and 0.<=D[k]<a for k,a in TOL.items())
         and .12<D['numerical_ungauged_normalized_left_right']<=1.+1.e-14 and
         old._number(D['root_reference_component']) and abs(D['root_reference_component'])<10. and
         0.<=D['ground_left_Lambda_norm']<10. and D['ground_cross_projected_J_min_singular_value_Ha']>.001 and
         D['minimum_numerical_spectator_distance_Ha']>.0005 and
         all(old._list(v,2) and abs(v[1])>1.e-9 for v in D['measured_remote_nonreal_spectators']),
         'Unverified ground Lambda, r0, spin, selected-root, covariance or origin controls','E_COMPUTE')
    gap=o['gap_Ha'];Er=o['ground_CCSD_total_Ha']
    atom_Z=np.array([PATH.P.Z[k['symbol']] for k in t['atoms']])
    lo=w['root_center']-w['root_radius'];hi=w['root_center']+w['root_radius']
    need(old._number(gap) and old._number(Er) and .015<lo<gap<hi and old._list(o['reference_center_of_charge_bohr'],3)
         and mx(atom_Z@x/atom_Z.sum()-np.array(o['reference_center_of_charge_bohr']))<1.e-12
         and len(o['numerical_transported_MO_frame'])==7 and all(old._list(row,7) for row in o['numerical_transported_MO_frame']),
         'Optical result fails matched knot state, geometry, origin or positive pinned gap','E_COMPUTE')
    if ind in (0,len(W['retained_shared_witnesses'])-1):
        g=W['initial_full_gradient'] if ind==0 else W['landed_full_gradient']
        need(abs(gap-g['numerical_excitation_energy_hartree'])<2.e-9 and
             abs(gap+Er-g['numerical_excited_total_energy_hartree'])<2.e-9,
             'Vertical gap or total energy differs from the exact endpoint gradient landmark','E_COMPUTE')
    A=np.array(o['moments_e_bohr']);S=np.array(o['shifted_moments_e_bohr']);T=np.array(o['ordered_dyad_e2_bohr2'])
    need(A.shape==(2,3) and S.shape==(2,2,3) and T.shape==(3,3) and all(np.isrealobj(v) and np.isfinite(v).all() for v in (A,S,T))
         and max(mx(A),mx(S))<1.e3 and np.array_equal(T,np.outer(*A)) and mx(A-S)<2.e-10,
         'Neither signed optical direction, reciprocity dyad or shifted electric moment matches','E_COMPUTE')
    tr=float(np.trace(T));g=(2./3.)*gap*tr
    need(np.isfinite(g) and g>=-RES,'Material negative/nonfinite signed EOM transition product','E_NOCONV')
    e=gap*HA_EV
    return dict(shared_knot_index=ind,path_parameter=s,geometry_bohr=x.tolist(),selected_ordinal_reapplied=False,
        same_verified_root_disc_center_radius_Ha=[w['root_center'],w['root_radius']],
        provenance_knot_sha256=old._digest(w),
        energy=dict(positive_vertical_gap_Ha=gap,strict_positive_gap_interval_Ha=[lo,hi],ground_CCSD_total_Ha=Er,
            numerical_EOM_excited_total_Ha=Er+gap,vertical_photon_gap_eV=e,photon_gap_interval_eV=[lo*HA_EV,hi*HA_EV],
            corresponding_vacuum_wavelength_nm=HC_EV_NM/e,wavelength_interval_nm=[HC_EV_NM/(hi*HA_EV),HC_EV_NM/(lo*HA_EV)],
            hartree_to_eV=HA_EV,hc_eV_nm=HC_EV_NM),
        optical=dict(ground_bra_excited_ket_e_bohr=A[0].tolist(),excited_bra_ground_ket_e_bohr=A[1].tolist(),
            ordered_biorthogonal_dipole_dyad_e2_bohr2=T.tolist(),signed_isotropic_electric_trace_e2_bohr2=tr,
            signed_upward_length_gauge_oscillator_contraction=g,
            resolved_upward_dimensionless_oscillator_strength=(g if g>RES else None),resolution=RES,
            oscillator_status=('resolved' if g>RES else 'below_signed_product_resolution'),
            alternate_origin_shifts_bohr=[SHIFT.tolist(),SHIFT2.tolist()]),
        native_contraction_evidence=o)

def compose(proof,t,indices,pin,p_replayed,values):
    pretty=pretty_cli(proof)
    need(type(values) is list and len(values)==len(indices) and p_replayed==H(pretty),
         'The scientific replay did not generate the identical original CLI result','E_COMPUTE')
    return dict(ok=True,schema=RESULT,provenance_policy=POLICY,scope=SCOPE,
        accepted_previous_receipt_sha256=pin,independently_regenerated_predecessor_CLI_pretty_sha256=p_replayed,
        caller_bytes_equal_canonical_previous_CLI_output=(pin==p_replayed),
        same_exact_receipt_tree_regenerated_in_native_backend=True,full_accepted_singlet_path_replayed=True,
        exact_original_path_request_sha256=proof['request_sha256'],footprint_accepted_steps=1,
        total_shared_knots=len(proof['accepted_chord']['retained_shared_witnesses']),
        requested_indices=list(indices),ordered_atom_symbols=[a['symbol'] for a in t['atoms']],total_charge=t['charge'],
        optical_descriptor='positive model gap and upward length-gauge signed EOM state transition contraction, not a linear response residue',
        readouts=[verify_optical(t,proof,j,v) for j,v in zip(indices,values)])

def calculate(A,t,indices,pin):
    # SHA only binds identity. Scientific replay and exact receipt equality
    # reject rehashed fabricated claims. Do not give optical credit for a
    # structurally valid receipt that does not regenerate under locked code.
    R=PATH.calculate(t)
    PATH.validate(t,R)
    need(old._same(A,R),'Prior singlet path does not regenerate exactly from its real input and active proof code','E_INPUT')
    Q=R['accepted_chord'];x=PATH.P.xyz(t)
    M=make_base(t,x)
    need(old._same(M.C0.tolist(),Q['initial_RHF_MO_frame']),'Unchanged source must reproduce the canonical original carried orbital frame','E_INPUT')
    d=np.array(Q['displacement_bohr']);W=Q['retained_shared_witnesses']
    readouts=[optical(M,x+W[j]['s']*d,W[j]) for j in indices]
    T=H(pretty_cli(R))
    return compose(A,t,indices,pin,T,readouts)
