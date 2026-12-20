"""Installed frontend for fresh or exact-resumed two-chord physical triplet continuation."""
import json,os,re,subprocess,sys
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from . import sparse_ten_electron_sp_triplet_step_public as PATH
from . import sparse_ten_electron_sp_triplet_public as P
from .eom_four_electron_segment import Error
from .eom_four_electron_descent import verify_chord
from .eom_ten_electron_sp_triplet_recovery import (old,pretty,sha,parse_receipt,replay,compose,margins,SIX,
    EF,SP,K,RESULT,STATUS,SCOPE,POLICY,ARM,MARGIN,displacement,internals,geometry,limits,inside,mx,membership)
from .eom_sparse_sp_triatomic_model import internal_basis
from .cartesian_sp_integrals import SPError
from .sparse_four_electron_cc import SparseCCError

HEX=re.compile(r'[0-9a-f]{64}\Z')
need=P.need
MAX_JSON=2**24

def settings(c,n):
    need(old._number(c) and PATH.MIN_CAP<=c<=PATH.MAX_CAP and type(n) is int and 1<=n<=PATH.MAX_PROOF_NODES,
         'Use a continued .002–.010-Bohr atom cap and explicit 1–255 logical whole-chord proof nodes')
    return float(c),n

def pin(src,key):
    need(type(key) is str and HEX.fullmatch(key) is not None,
         'Caller must specify the exact 64-character lowercase SHA-256 of accepted prior v35 bytes','E_INPUT')
    try:
        with Path(src).open('rb') as f:b=f.read(2**23+1)
    except (OSError,ValueError,TypeError):
        raise Error('E_INPUT','Cannot read the prior path at the supplied file') from None
    need(0<len(b)<=2**23 and sha(b)==key,'Caller SHA-256 does not bind the exact prior bytes','E_INPUT')
    parse_receipt(b)
    return b

def validate(t,c,n,h,q,r):
    try:
        def ck(v,s):need(v,s,'E_COMPUTE')
        def f(v):
            if type(v) is dict:return all(f(x) for x in v.values())
            if type(v) is list:return all(f(x) for x in v)
            return type(v) in (bool,str) or old._number(v)
        ck(type(r) is dict and f(r) and r['ok'] is True and r['schema']==RESULT and
           r['scope']==SCOPE and r['checkpoint_policy']==POLICY and r['termination']==STATUS and
           type(r['accepted_steps']) is int and r['accepted_steps']==2 and r['geometry_convergence_test_performed'] is False
           and r['prior_canonical_receipt_scientifically_reproduced'] is True and r['next_proof_node_budget']==n
           and r['next_max_atom_displacement_bohr']==c and old._same(r['initial_request'],t)
           and r['initial_request_sha256']==old._digest(t), 'Malformed continued 10e physical triplet envelope')
        pr=PATH.validate(t,r['authenticated_prior_receipt'])
        ck(r['prior_receipt_pretty_sha256']==sha(pretty(pr)) and r['prior_receipt_sha256']==(sha(pretty(pr)) if h is None else h)
           and (q is None or old._same(q,pr)), 'Returned predecessor is not the supplied proven one-chord receipt')
        W=pr['accepted_chord'];S=r['continued_chord'];summary=r['first_chord']
        ck(summary==dict(landed_geometry_bohr=W['landed_geometry_bohr'],accepted_armijo_margin_lower_Ha=W['strict_Armijo_margin_lower_Ha'],
              actual_native_energy_change_Ha=W['actual_native_energy_change_Ha'],path_cells_accepted=W['path_cells_accepted'])
           and S['original_RHF_MO_frame']==W['initial_RHF_MO_frame'] and S['start_geometry_bohr']==W['landed_geometry_bohr']
           and S['central_atom_index']==W['central_atom_index'] and
           S['anchor_selected_by_unique_old_landed_excitation_disc_not_requested_ordinal'] is True and
           S['original_landed_root_disc_selection_count']==1 and type(S['numeric_midpoint_selector_rank']) is int
           and 1<=S['numeric_midpoint_selector_rank']<=65 and
           S['whole_chord_S']==1 and S['whole_computed_Ms']==0 and S['exact_spin_free_ladder_Ms_plus_1'] is True,
           'Chart, join coordinates, spin or unique witnessed root do not match the pinned prior chord')
        x=np.array(S['start_geometry_bohr'])
        F,H=S['initial_full_gradient'],S['landed_full_gradient']
        d,gn=displacement(x,F[K],c);y=x+d;a,b,j=geometry(x,y);p=S['central_atom_index']
        ck(S['landed_geometry_bohr']==y.tolist() and S['displacement_bohr']==d.tolist()
           and S['actual_max_cartesian_atom_step_bohr']==float(max(np.linalg.norm(d,axis=1)))<=c+2.e-11
           and S['rigid_projected_initial_gradient_norm_Ha_per_bohr']==gn and
           S['minimum_pair_clearance_lower_bohr']==a and S['largest_pair_change_bohr']==b and S['whole_triangle_sine_lower']==j and
           S['internal_radials_bohr_and_angle_rad_initial']==internals(x,p) and
           S['internal_radials_bohr_and_angle_rad_final']==internals(y,p),
           'Reconstructed nuclear-coordinate chord does not match the continued modeled move')
        verify_chord(S)
        L=S['rhf_ccsd_eom_cells'];Q=S['retained_shared_witnesses']
        ck(S['path_cells_visited']==2*len(L)-1<=n and len(S['rejected_parent_cells'])==len(L)-1 and min(np.linalg.norm(d),gn)>1.e-6
           and all(v['target_S']==1 and v['target_Ms']==0 and v['spin_partner_same_energy_by_exact_Splus'] is True
               and v['norm_invariant_schur'] is True and min(v['neumann_margin'],v['rouche_margin'])>0.
               and v['real_target_from_conjugation_and_unique_Rouche_count'] is True and v['center']-v['radius']>.015
               and v['aufbau_gap_lower_hartree']>.015
               and all(old._list(v[k],m) for k,m in (('rho_center',10),('rho_slope',10),('amp_center',65),('amp_slope',65))) for v in L)
           and all(old._list(v['rhf_state'],10) and old._list(v['cc_state'],65) and
                   min(v[k] for k in ('root_radius','rhf_radius','cc_radius'))>0. for v in Q),
           'Continued whole nodes, stationary dimensions, Aufbau or physical-triplet spectral gate failed')
        for v in L:
            z=v['coherent_CCSD_residual'];a0=z['preconditioned_coherent_predicted_radius'];b0=z['preconditioned_unknown_orbital_mean_value_radius']
            ck(old._list(a0,65) and old._list(b0,65) and min(a0)>=0 and min(b0)>=0 and z['roundoff_padding']==3.e-10
               and v['cc_eta']==float(np.max(np.array(a0)+np.array(b0))+z['roundoff_padding']),
               'On-chord coherent CCSD means do not reproduce the retained rescaled residual bound')
        prev,new=W['landed_point'],S['first_slope_point'];land=S['landed_point']
        J=dict(previous_anchor=margins(prev,W['rhf_ccsd_eom_cells'][-1],L[0]),
               new_anchor=margins(new,W['rhf_ccsd_eom_cells'][-1],L[0]))
        ck(J==S['join_witness_membership'] and min(v for zz in J.values() for z in zz.values() for v in z.values())>0.
           and S['landed_point_margin']==membership(land,L[-1],1.) and min(S['landed_point_margin'].values())>0.
           and all(v[k]==u[k] for v,u in ((new,Q[0]),(land,Q[-1])) for k in SIX),
           'Shared contracted RHF/CCSD and physical triplet root do not glue the prior and continued proof cells')
        D=S['reconstructed_prior_landed_residuals'];O=W['landed_full_gradient']
        ck(0<=D['rhf_residual_Ha']<1.e-10 and 0<=D['ccsd_residual_Ha']<3.e-12
           and D['maximum_cartesian_gradient_reconstruction_error_Ha_per_bohr']==float(mx(np.asarray(F[K])-np.asarray(O[K])))<3.e-10
           and D['total_energy_reconstruction_error_Ha']==abs(F[EF]-O[EF])<3.e-11
           and D['gap_reconstruction_error_Ha']==abs(F[SP]-O[SP])<3.e-11
           and abs(F[SP]-prev['root_center'])<prev['root_radius'] and inside(W['landed_enclosure'],'energy',F[EF]),
           'Numerically reconstructed prior terminal state, gradient, or disc is not matched')
        for Z,X,V in ((F,x,new),(H,y,land)):
            A,B=np.asarray(Z[K]),np.asarray(Z['forward_gradient_hartree_per_bohr']);R,_=internal_basis(X)
            E=Z['numerical_response_errors']
            ck(A.shape==B.shape==(3,3) and mx(B-A)==Z['gradient_adjoint_forward_delta_Ha_per_bohr']<3.e-8
              and mx(R.T@A.ravel())==Z['absolute_rigid_gradient_residual_Ha_per_bohr']<3.e-8
              and set(E)=={'rhf_adjoint','singlet_CCSD_adjoint','rhf_forward','singlet_CCSD_forward'}
              and all(0.<=z<2.e-9 for z in E.values()) and all(0.<=Z[k]<2.e-9 for k in
                      ('right_S2minus2_residual','left_S2minus2_residual','leakage_selected_right_into_singlet_SD'))
              and Z['singlet_ground_CCSD_jacobian_minimum_sigma']>1.e-3
              and 0.<=Z['retained_singlet_CCSD_ground_residual_Ha']<3.e-12 and Z['physical_triplet_neighbor_gap_hartree']>.0005
              and .12<Z['native_biorthogonal_normalization']<=1.+1.e-14 and abs(Z[SP]-V['root_center'])<V['root_radius'],
              'Continued endpoint derivative, physical spin/residual, or numeric root within disc failed')
        sp=S['landed_spin_partner_check']
        ck(set(sp)==set(P.SPIN_DIMS)|P.SPIN_ERRORS and all(sp[k]==v for k,v in P.SPIN_DIMS.items())
           and all(0.<=sp[k]<2.e-9 for k in P.SPIN_ERRORS),'Continued endpoint exact physical spin partner proof failed')
        A,B=S['initial_enclosure'],S['landed_enclosure'];l,u=limits(A,'directional')
        slope=float(np.sum(d*np.asarray(F[K])));margin=limits(A,'energy')[0]+ARM*l-limits(B,'energy')[1]
        ck(min(A['energy_radius_hartree'],A['directional_radius_hartree'],B['energy_radius_hartree'])>2.e-12
           and l<slope<u<0. and S['signed_point_gradient_slope_Ha']==slope
           and max(abs(slope-S[k]) for k in ('signed_implicit_forward_slope_Ha','signed_implicit_slope_Ha'))<3.e-8
           and S['armijo_c']==ARM and S['strict_Armijo_margin_lower_Ha']==margin>MARGIN
           and inside(A,'energy',F[EF]) and inside(B,'energy',H[EF]) and S['actual_native_energy_change_Ha']==H[EF]-F[EF]<0.
           and r['total_energy_change_both_chords_Ha']==H[EF]-W['initial_full_gradient'][EF]<0.
           and all(S[k]==min(v[b] for v in L) for k,b in (
                 ('whole_branch_clearance_lower_Ha','separated_by'),('whole_normalized_left_right_lower','normalized_left_right_lower'),
                 ('whole_RHF_Aufbau_gap_lower_Ha','aufbau_gap_lower_hartree'))),
           'Resumed negative initial signed slope, same-state energy, strict Armijo or count failed')
        return r
    except (TypeError,KeyError,IndexError,ValueError,ArithmeticError,RecursionError) as e:
        raise Error('E_COMPUTE','Malformed continued triplet native result: '+str(e)) from None

def worker(i,j,o):
    try:
        z=json.loads(Path(i).read_bytes(),object_pairs_hook=old._pairs)
        c,n=settings(z['c'],z['n'])
        if z['pin'] is None:
            t=PATH.submit(z['t']);q=PATH.validate(t,PATH.calculate(t))
            h=sha(pretty(q))
        else:
            b=Path(j).read_bytes();h=z['pin']
            need(sha(b)==h,'Staged checkpoint SHA was not the exact caller pin','E_INPUT')
            t,q=parse_receipt(b)
            q=replay(t,q)
        r=compose(t,q,h,c,n)
    except ImportError:r=dict(ok=False,code='E_ENGINE_MISSING',message='Pinned PySCF 2.15.1 offline backend required')
    except (Error,SPError,SparseCCError) as e:r=dict(ok=False,code=e.code,message=str(e))
    except (ValueError,TypeError,KeyError,ArithmeticError,RuntimeError) as e:r=dict(ok=False,code='E_NOCONV',message='Continued triplet proof failed: '+str(e))
    Path(o).write_bytes(old._canonical(r))

BOOT='import sys;sys.path.insert(0,sys.argv[1]);from molviz.sparse_ten_electron_sp_triplet_recovery_public import worker;worker(*sys.argv[2:])'

def run(source,*,prior_sha256=None,from_fresh_task=False,next_max_atom_displacement_bohr=.003,next_proof_node_budget=255,pyscf_python=None,timeout=540):
    need(type(from_fresh_task) is bool and (from_fresh_task==(prior_sha256 is None)),
         'Specify only one of an initial task in fresh mode or a prior exact receipt with explicit SHA-256','E_INPUT')
    need(type(timeout) is int and 5<=timeout<=900,'Use integer 5–900 second wall timeout')
    c,n=settings(next_max_atom_displacement_bohr,next_proof_node_budget)
    b=None;q=None
    if from_fresh_task:t=PATH.submit(source)
    else:
        b=pin(source,prior_sha256);t,q=parse_receipt(b)
    back=os.fspath(pyscf_python) if pyscf_python is not None else sys.executable
    need(os.path.isabs(back) and Path(back).is_file(),'An absolute path to the pinned PySCF executable is required','E_ENGINE_MISSING')
    with TemporaryDirectory(prefix='molviz-triplet-recovery-') as tmp:
        I,J,O=[Path(tmp)/f for f in ('request.json','prior.json','result.json')]
        I.write_bytes(old._canonical(dict(t=t,c=c,n=n,pin=prior_sha256)))
        if b is not None:J.write_bytes(b)
        env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',
                 PYTHONDONTWRITEBYTECODE='1',TMPDIR=tmp,PYSCF_TMPDIR=tmp)
        try:
            z=subprocess.run([back,'-I','-c',BOOT,str(Path(__file__).resolve().parents[1]),str(I),str(J),str(O)],
               cwd=tmp,env=env,stdin=subprocess.DEVNULL,capture_output=True,timeout=timeout)
        except subprocess.TimeoutExpired:
            raise Error('E_TIMEOUT','Triplet continued proof budget timed out; no additional step returned') from None
        except (OSError,ValueError):raise Error('E_ENGINE_MISSING','Pinned offline backend executable unavailable') from None
        need(z.returncode==0 and O.is_file() and 0<O.stat().st_size<=MAX_JSON,'Native worker lacked a bounded triplet continuation result','E_COMPUTE')
        try:r=json.loads(O.read_bytes(),object_pairs_hook=old._pairs)
        except (ValueError,UnicodeError,RecursionError):raise Error('E_COMPUTE','Cannot parse strict continued native result') from None
        if type(r) is dict and set(r)=={'ok','code','message'} and r['ok'] is False and type(r['code']) is type(r['message']) is str:
            raise Error(r['code'],r['message'])
        return validate(t,c,n,prior_sha256,q,r)
