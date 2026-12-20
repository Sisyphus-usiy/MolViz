"""Public Linux entry for the physical triplet whole-chord guarded step."""
import json,os,subprocess,sys
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from . import sparse_ten_electron_sp_triplet_public as P
from . import sparse_ten_electron_sp_public as G
from .eom_four_electron_segment import Error
from .eom_four_electron_descent import verify_chord
from .sparse_six_electron_trajectory import membership
from .eom_ten_electron_sp_triplet_chord import (calculate as run_proof,displacement,internals,geometry,inside,limits,
    ARM,MARGIN,MAX_PROOF_NODES,MIN_CAP,MAX_CAP,mx)
from .eom_sparse_sp_triatomic_model import internal_basis
from .cartesian_sp_integrals import SPError
from .sparse_four_electron_cc import SparseCCError

old=P.old
INPUT='molviz.sparse-ten-electron-sp-eom-triplet-step/1'
RESULT='molviz.sparse-ten-electron-sp-eom-triplet-step-result/1'
SCOPE=('Exactly one S=1, M_s=0 physical-triplet same-state descent, inherited nonlinear all-electron 10e/7 '
       'Cartesian s/p STO-3G, stable closed-shell singlet RHF/CCSD reference and fully relaxed analytic derivative. '
       'Whole moving-basis RHF/singlet CCSD/isolated triplet root continuation, exact spin-ladder degeneracy and '
       'strict enclosed Armijo. No nuclear convergence test, minimum, spectrum, intensity, spin-orbit or Windows. '
       'Conservative analytic majorants with binary64 slack, not outward-rounded formal arithmetic.')
STATUS='one_guarded_triplet_step_accepted_no_geometry_convergence_test'
KEYS=P.KEYS|{'max_atom_displacement_bohr','proof_node_budget'}
need=P.need

def point_task(t):
    return P.submit(dict({k:t[k] for k in P.KEYS},schema=P.INPUT))

def submit(t):
    if isinstance(t,(str,os.PathLike)):
        try:t=old._read(t)
        except (OSError,UnicodeError,ValueError,RecursionError):
            raise Error('E_INPUT','Cannot decode strict ten-electron single-step request') from None
    need(type(t) is dict and set(t)==KEYS and t['schema']==INPUT,'Expected exact ten-electron guarded single-step schema')
    c,n=t['max_atom_displacement_bohr'],t['proof_node_budget']
    need(old._number(c) and MIN_CAP<=c<=MAX_CAP and type(n) is int and 1<=n<=MAX_PROOF_NODES,
         'Use the bounded .002–.010 Bohr atom displacement and explicit 1–255 logical proof nodes, not a geometry tolerance')
    return dict(point_task(t),schema=INPUT,max_atom_displacement_bohr=float(c),proof_node_budget=n)

def calculate(t):
    return dict(ok=True,schema=RESULT,scope=SCOPE,termination=STATUS,accepted_steps=1,
                geometry_convergence_test_performed=False,request=t,request_sha256=old._digest(t),accepted_chord=run_proof(t,G.xyz(t)))

def validate(t,r):
    try:
        def ck(v,s):need(v,s,'E_COMPUTE')
        def finite(v):
            if type(v) is dict:return all(finite(x) for x in v.values())
            if type(v) is list:return all(finite(x) for x in v)
            return type(v) in (bool,str) or old._number(v)
        ck(type(r) is dict and finite(r) and r['schema']==RESULT and r['ok'] is True and r['accepted_steps']==1
           and old._same(r['request'],t) and r['request_sha256']==old._digest(t)
           and r['termination']==STATUS and r['scope']==SCOPE and r['geometry_convergence_test_performed'] is False,
           'The actual whole-chord receiver was not explicitly one accepted local step in this exact request')
        W=r['accepted_chord'];K=point_task(t)
        F=W['initial_full_gradient'];G0=W['landed_full_gradient'];J=W['initial_receipt']
        x=G.xyz(t)
        P.validate(K,dict(ok=True,schema=P.RESULT,scope=P.SCOPE,request=K,request_sha256=old._digest(K),
            coordinates_bohr=x.tolist(),chosen_triplet_rank=K['triplet_rank'],physical_S=1,computed_Ms=0,held_fixed_reference_frame=W['initial_RHF_MO_frame'],
            reference_gap_hartree=W['initial_native_RHF_Aufbau_hartree'],triplet_fixed_point_branch=J,triplet_analytic_cartesian_response=F))
        d,z=displacement(x,F['cartesian_gradient_hartree_per_bohr'],t['max_atom_displacement_bohr']);y=x+d
        a,b,c=geometry(x,y);T,_=internal_basis(x)
        p=W['central_atom_index']
        ck(type(p) is int and 0<=p<3 and G.Z[K['atoms'][p]['symbol']]>2 and
           W['start_geometry_bohr']==x.tolist() and W['landed_geometry_bohr']==y.tolist() and W['displacement_bohr']==d.tolist()
           and W['internal_radials_bohr_and_angle_rad_initial']==internals(x,p)
           and W['internal_radials_bohr_and_angle_rad_final']==internals(y,p)
           and W['actual_max_cartesian_atom_step_bohr']==float(max(np.linalg.norm(d,axis=1)))<=t['max_atom_displacement_bohr']+2.e-11
           and mx(T.T@d.ravel())<2.e-11 and W['rigid_projected_initial_gradient_norm_Ha_per_bohr']==z
           and W['minimum_pair_clearance_lower_bohr']==a and W['largest_pair_change_bohr']==b and W['whole_triangle_sine_lower']==c,
           'Reconstructed projected whole chord does not match requested physical input and first negative direction')
        verify_chord(W)
        L=W['rhf_ccsd_eom_cells'];Q=W['retained_shared_witnesses']
        ck(W['path_cells_visited']==2*len(L)-1<=t['proof_node_budget'] and len(W['rejected_parent_cells'])==len(L)-1
           and all(v['norm_invariant_schur'] is True and min(v['neumann_margin'],v['rouche_margin'])>0.
               and v['real_target_from_conjugation_and_unique_Rouche_count'] is True
               and v['center']-v['radius']>.015 and v['aufbau_gap_lower_hartree']>.015
               and all(old._list(v[k],n) for k,n in (('rho_center',10),('rho_slope',10),('amp_center',65),('amp_slope',65))) for v in L)
           and all(old._list(q['rhf_state'],10) and old._list(q['cc_state'],65) and q['root_radius']>0. and
                   q['rhf_radius']>0. and q['cc_radius']>0. for q in Q),
           'Wrong 10e whole-cell stationary dimensions, proof budget, Aufbau or root isolation')
        ck(W['whole_chord_S']==1 and W['whole_computed_Ms']==0 and W['exact_spin_free_ladder_Ms_plus_1'] is True,
           'Landed/continuous target is not explicitly the same physical M_s=0 triplet and exact spin partner')
        sp=W['landed_spin_partner_check']
        ck(set(sp)==set(P.SPIN_DIMS)|P.SPIN_ERRORS and all(sp[k]==v for k,v in P.SPIN_DIMS.items())
           and all(0.<=sp[k]<2.e-9 for k in P.SPIN_ERRORS), 'Landed physical triplet spin/partner action failed')
        for c0 in L:
            ck(c0['target_S']==1 and c0['target_Ms']==0 and c0['spin_partner_same_energy_by_exact_Splus'] is True,
               'A retained cell lost the exact physical triplet and M_s=+1 spin mapping convention')
            C=c0['coherent_CCSD_residual'];D=c0['spectator_numerical_diagnostics']
            a0=C['preconditioned_coherent_predicted_radius'];b0=C['preconditioned_unknown_orbital_mean_value_radius']
            ck(old._list(a0,65) and old._list(b0,65) and min(a0)>=0 and min(b0)>=0 and C['roundoff_padding']==3.e-10
               and c0['cc_eta']==float(np.max(np.array(a0)+np.array(b0))+C['roundoff_padding'])
               and type(D['count_nonreal_spectators']) is int and 0<=D['count_nonreal_spectators']<=64
               and D['max_imaginary_spectator_magnitude_hartree']>=0 and D['chosen_midpoint_numeric_target_gap_hartree']>.0005,
               'Shared coherent CC defect or target-specific spectator diagnostic changed')
        for key,P0,C,side in (('first_point_margin','first_point',L[0],-1.),
              ('first_slope_point_margin','first_slope_point',L[0],-1.),('landed_point_margin','landed_point',L[-1],1.)):
            q=W[P0];A=membership(q,C,side)
            ck(old._list(q['rhf_state'],10) and old._list(q['cc_state'],65) and min(A.values())>0. and A==W[key],
               'Endpoint does not belong to original or landed carried RHF/CCSD/EOM physical chart')
        for q,w in ((W['first_slope_point'],Q[0]),(W['landed_point'],Q[-1])):
            ck(all(q[k]==w[k] for k in ('rhf_state','cc_state','rhf_radius','cc_radius','root_center','root_radius')),
               'Signed initial/landed endpoint does not reproduce its canonical shared point')
        A,H=W['initial_enclosure'],W['landed_enclosure'];l,u=limits(A,'directional')
        ef='numerical_triplet_total_energy_hartree'
        J0=np.array(F['cartesian_gradient_hartree_per_bohr']);J1=np.array(G0['cartesian_gradient_hartree_per_bohr'])
        JL=np.array(G0['forward_gradient_hartree_per_bohr']);U,_=internal_basis(y)
        dot=float(np.sum(J0*d));margin=limits(A,'energy')[0]+ARM*l-limits(H,'energy')[1]
        nr=G0['numerical_response_errors'];T0=W['landed_point']
        ck(J1.shape==JL.shape==(3,3) and np.isfinite(J1).all() and np.isfinite(JL).all() and
           mx(JL-J1)==G0['gradient_adjoint_forward_delta_Ha_per_bohr']<3.e-8 and
           mx(U.T@J1.ravel())==G0['absolute_rigid_gradient_residual_Ha_per_bohr']<3.e-8 and
           set(nr)=={'rhf_adjoint','singlet_CCSD_adjoint','rhf_forward','singlet_CCSD_forward'} and
           all(0.<=z<2.e-9 for z in nr.values()) and
           all(0.<=G0[k]<2.e-9 for k in ('right_S2minus2_residual','left_S2minus2_residual','leakage_selected_right_into_singlet_SD')) and
           G0['singlet_ground_CCSD_jacobian_minimum_sigma']>1.e-3 and
           0.<=G0['retained_singlet_CCSD_ground_residual_Ha']<3.e-12 and
           G0['physical_triplet_neighbor_gap_hartree']>.0005 and .12<G0['native_biorthogonal_normalization']<=1.+1.e-14 and
           abs(G0['selected_triplet_excitation_hartree']-T0['root_center'])<T0['root_radius'] and
           min(A['energy_radius_hartree'],H['energy_radius_hartree'],A['directional_radius_hartree'])>2.e-12
           and l<dot<u<0. and dot==W['signed_point_gradient_slope_Ha'] and
           max(abs(dot-W[k]) for k in ('signed_implicit_slope_Ha','signed_implicit_forward_slope_Ha'))<3.e-8
           and inside(A,'energy',F[ef]) and inside(H,'energy',G0[ef]) and W['armijo_c']==ARM
           and W['strict_Armijo_margin_lower_Ha']==margin>MARGIN and W['actual_native_energy_change_Ha']==G0[ef]-F[ef]<0.
           and all(W[k]==min(a[b] for a in L) for k,b in (
               ('whole_branch_clearance_lower_Ha','separated_by'),('whole_normalized_left_right_lower','normalized_left_right_lower'),
               ('whole_RHF_Aufbau_gap_lower_Ha','aufbau_gap_lower_hartree'))),
           'Same-triplet signed derivatives, physical endpoint, or strict Armijo failed')
        return r
    except (TypeError,KeyError,IndexError,ValueError,ArithmeticError) as e:
        raise Error('E_COMPUTE','Malformed or incomplete ten-electron chord receipt: '+str(e)) from None

def worker(i,o):
    try:r=calculate(submit(i))
    except ImportError:r=dict(ok=False,code='E_ENGINE_MISSING',message='Pinned PySCF 2.15.1 offline backend required')
    except (Error,SPError,SparseCCError) as ex:r=dict(ok=False,code=ex.code,message=str(ex))
    except (ValueError,ArithmeticError,RuntimeError) as ex:r=dict(ok=False,code='E_NOCONV',message='Ten-electron guarded numerical proof failed: '+str(ex))
    Path(o).write_bytes(old._canonical(r))

BOOT='import sys;sys.path.insert(0,sys.argv[1]);from molviz.sparse_ten_electron_sp_triplet_step_public import worker;worker(*sys.argv[2:])'
def run(t,*,pyscf_python=None,timeout=420):
    t=submit(t)
    need(type(timeout) is int and 5<=timeout<=750,'Use an integer 5–750 second worker timeout')
    back=os.fspath(pyscf_python) if pyscf_python is not None else sys.executable
    need(os.path.isabs(back) and Path(back).is_file(),'An absolute path to the pinned PySCF backend is required','E_ENGINE_MISSING')
    with TemporaryDirectory(prefix='molviz-ten-eom-sp-triplet-chord-') as tmp:
        I,O=[Path(tmp)/n for n in ('in.json','out.json')]
        I.write_bytes(old._canonical(t))
        env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',
                 PYTHONDONTWRITEBYTECODE='1',TMPDIR=tmp,PYSCF_TMPDIR=tmp)
        try:v=subprocess.run([back,'-I','-c',BOOT,str(Path(__file__).resolve().parents[1]),str(I),str(O)],cwd=tmp,env=env,
                             stdin=subprocess.DEVNULL,capture_output=True,timeout=timeout)
        except subprocess.TimeoutExpired:raise Error('E_TIMEOUT','Whole-chord worker wall clock budget expired; no accepted step') from None
        except (OSError,ValueError):raise Error('E_ENGINE_MISSING','Pinned offline backend executable unavailable') from None
        need(v.returncode==0 and O.is_file() and 0<O.stat().st_size<=2**23,'Native worker lacked a bounded whole-chord proof','E_COMPUTE')
        try:r=json.loads(O.read_bytes(),object_pairs_hook=old._pairs)
        except (ValueError,UnicodeError,RecursionError):raise Error('E_COMPUTE','Cannot parse strict ten-electron chord receipt') from None
        if type(r) is dict and set(r)=={'ok','code','message'} and r['ok'] is False and type(r['code']) is type(r['message']) is str:
            raise Error(r['code'],r['message'])
        return validate(t,r)
