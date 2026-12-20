"""Public fixed-geometry Linux triplet EOM-EE-CCSD at a stable closed-shell reference."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json,os,subprocess,sys
import numpy as np
from . import sparse_ten_electron_sp_public as P
from .eom_sparse_sp_triatomic_model import internal_basis
from .eom_four_electron_segment import Error
from .cartesian_sp_integrals import SPError
from .sparse_four_electron_cc import SparseCCError

old=P.old
need=P.need
INPUT='molviz.sparse-ten-electron-sp-eom-triplet-nuclear/1'
RESULT='molviz.sparse-ten-electron-sp-eom-triplet-nuclear-result/1'
KEYS=set(P.SCHEMA)-{'multiplicity','singlet_rank'}|{'reference_multiplicity','target_multiplicity','spin_projection_ms','triplet_rank'}
SCOPE=('Fixed geometry nonlinear all-electron 10e/7 real Cartesian s/p orbitals/STO-3G. Stable closed-shell singlet RHF/CCSD reference, '
       'physical triplet S=1, explicitly M_s=0 (same nonrelativistic spin-free energy as the other spin projections), '
       'positive simple real isolated triplet root and analytic Cartesian derivative of CCSD+EOM+nuclear energy with coupled '
       'closed-shell orbital and singlet amplitude relaxation. Target-only within physical triplets; no open-shell reference, '
       'transition dipole/intensity, spin-orbit, relaxation, trajectory, optical spectrum, exact interval rounding or Windows.')
SPIN_DIMS=dict(Ms0_SD_dimension=140,Ms0_determinants=441,Ms1_determinants=245,
               singlet_ground_SD_dimension=65,triplet_SD_dimension=65,spin_square_target=2.)
SPIN_ERRORS={'spin_square_codec_residual','polynomial_projector_error','orthonormal_codec_error','cross_singlet_triplet_norm_inf',
             'Mplus1_codec_orthonormality_error','Mplus1_second_raise_residual','Hamiltonian_raises_commutator_Ha',
             'singlet_cluster_raises_commutator','opposite_singlet_triplet_similarity_blocks_Ha',
             'full_triplet_similarity_spin_square_residual_Ha','normalized_Mplus1_entire_65D_Jacobian_difference_Ha'}
def submit(q):
    if isinstance(q,(str,os.PathLike)):
        try:q=old._read(q)
        except (OSError,UnicodeError,ValueError,RecursionError):raise Error('E_INPUT','Cannot decode strict ten-electron triplet point request') from None
    need(type(q) is dict and set(q)==KEYS and q['schema']==INPUT and type(q['triplet_rank']) is int
         and 1<=q['triplet_rank']<=65 and
         all(type(q[k]) is int and q[k]==v for k,v in [('reference_multiplicity',1),('target_multiplicity',3),('spin_projection_ms',0)]),
         'Use a closed-shell reference, true triplet target in M_s=0, and explicitly rank 1–65 in the physical triplet block')
    base=P.submit(dict({k:q[k] for k in ('method','basis','charge','atoms')},schema=P.INPUT,multiplicity=1,singlet_rank=q['triplet_rank']))
    return dict(q,atoms=base['atoms'])

def compute(t):
    from .eom_ten_electron_sp_triplet_point import TripletPoint
    x=P.xyz(t);S=TripletPoint([a['symbol'] for a in t['atoms']],t['charge'],x,t['triplet_rank'])
    k=S.certify();g=S.gradient()
    return dict(ok=True,schema=RESULT,scope=SCOPE,request=t,request_sha256=old._digest(t),coordinates_bohr=x.tolist(),
        chosen_triplet_rank=t['triplet_rank'],physical_S=1,computed_Ms=0,
        reference_gap_hartree=S.reference_gap,held_fixed_reference_frame=S.C0.tolist(),
        triplet_fixed_point_branch=k,triplet_analytic_cartesian_response=g)

def validate(t,z):
    def ck(ok,s):need(ok,s,'E_COMPUTE')
    def finite(v):
        if type(v) is dict:return all(finite(u) for u in v.values())
        if type(v) is list:return all(finite(u) for u in v)
        return type(v) in (str,bool) or old._number(v)
    try:
        ck(type(z) is dict and finite(z) and z['ok'] is True and z['schema']==RESULT and z['scope']==SCOPE and
           old._same(z['request'],t) and z['request_sha256']==old._digest(t) and z['coordinates_bohr']==P.xyz(t).tolist() and
           z['physical_S']==1 and z['computed_Ms']==0 and z['chosen_triplet_rank']==t['triplet_rank'] and
           z['reference_gap_hartree']>.015 and len(z['held_fixed_reference_frame'])==7 and
           all(old._list(q,7) for q in z['held_fixed_reference_frame']),
           'Different ten-electron triplet point identity, spin component or request')
        F=z['triplet_fixed_point_branch'];R=F['restricted_triplet'];G=z['triplet_analytic_cartesian_response']
        for k in ('rhf','singlet_ground_ccsd'):
            v=F[k]
            ck(0<=v['q']<.85 and 0<v['radius']<=(.023 if k=='rhf' else .055) and 0<v['eta'] and
               v['eta']+v['q']*v['radius']<v['radius'],'Missing or invalid restricted reference or singlet ground CCSD contraction')
        S=F['spin_sector_and_intertwiner']
        ck(set(S)==set(SPIN_DIMS)|SPIN_ERRORS and all(S[k]==v for k,v in SPIN_DIMS.items()) and
           all(0.<=S[k]<2.e-9 for k in SPIN_ERRORS),'The exact 65D spin-triplet projector or independent M_s+1 lifting checks failed')
        ck(F['aufbau_lower_hartree']>.015 and min(F['real_collinear_RHF_hessian_lower'],F['imaginary_collinear_RHF_hessian_lower'])>.025
           and R['real_target_from_conjugation_and_unique_Rouche_count'] is True and R['norm_invariant_schur'] is True
           and min(R['neumann_margin'],R['rouche_margin'],R['radius'])>0 and R['center']-R['radius']>.015 and
           R['separated_by']==R['exclusion_radius']-R['radius']>.0005 and R['normalized_left_right_lower']>=.12 and
           abs(G['selected_triplet_excitation_hartree']-R['center'])<R['radius'] and
           abs(G['numerical_triplet_total_energy_hartree']-F['excited_total_hartree_center'])<F['excited_total_hartree_radius']
           and abs(G['numerical_triplet_total_energy_hartree']-
                   (G['numerical_singlet_CCSD_ground_total_energy_hartree']+G['selected_triplet_excitation_hartree']))<1.e-11,
           'Full restricted stability or positive simple physical triplet energy enclosure failed')
        A=np.asarray(G['cartesian_gradient_hartree_per_bohr']);B=np.asarray(G['forward_gradient_hartree_per_bohr'])
        U,_=internal_basis(P.xyz(t));nt=G['numerical_response_errors']
        ck(A.shape==B.shape==(3,3) and np.isfinite(A).all() and np.isfinite(B).all() and
           float(np.max(abs(A-B)))==G['gradient_adjoint_forward_delta_Ha_per_bohr']<3.e-8 and
           float(np.max(abs(U.T@A.ravel())))==G['absolute_rigid_gradient_residual_Ha_per_bohr']<3.e-8 and
           set(nt)=={'rhf_adjoint','singlet_CCSD_adjoint','rhf_forward','singlet_CCSD_forward'}
           and all(0.<=v<2.e-9 for v in nt.values()) and
           max(G['right_S2minus2_residual'],G['left_S2minus2_residual'],G['leakage_selected_right_into_singlet_SD'])<2.e-9 and
           0<=G['retained_singlet_CCSD_ground_residual_Ha']<3.e-12 and G['singlet_ground_CCSD_jacobian_minimum_sigma']>1.e-3
           and .12<G['native_biorthogonal_normalization']<=1.+1.e-14 and G['physical_triplet_neighbor_gap_hartree']>.0005 and
           old._list(G['relaxed_RHF_response_components_Ha_per_bohr'],9) and
           old._list(G['relaxed_singlet_CCSD_response_components_Ha_per_bohr'],9),
           'Full coupled triplet gradient, stationary singlet reference or physical spin checks did not close')
        return z
    except (TypeError,KeyError,IndexError,ValueError,ArithmeticError) as ex:
        raise Error('E_COMPUTE','Malformed/inconsistent ten-electron triplet proof: '+str(ex)) from None

def worker(i,o):
    try:r=compute(submit(i))
    except ImportError:r=dict(ok=False,code='E_ENGINE_MISSING',message='Pinned PySCF 2.15.1 backend needed for ten-electron triplet calculations')
    except (Error,SPError,SparseCCError) as e:r=dict(ok=False,code=e.code,message=str(e))
    except (ValueError,ArithmeticError,RuntimeError) as e:r=dict(ok=False,code='E_NOCONV',message='Ten-electron triplet numerical proof failed: '+str(e))
    Path(o).write_bytes(old._canonical(r))

BOOT='import sys;sys.path.insert(0,sys.argv[1]);from molviz.sparse_ten_electron_sp_triplet_public import worker;worker(*sys.argv[2:])'
def run(t,*,pyscf_python=None,timeout=100):
    t=submit(t)
    need(type(timeout) is int and 5<=timeout<=750,'Use an integer 5–750 second backend deadline')
    back=os.fspath(pyscf_python) if pyscf_python is not None else sys.executable
    need(os.path.isabs(back) and Path(back).is_file(),'An absolute path to the pinned PySCF backend is required','E_ENGINE_MISSING')
    with TemporaryDirectory(prefix='molviz-ten-eom-sp-triplet-point-') as tmp:
        I,O=[Path(tmp)/n for n in ('in.json','out.json')]
        I.write_bytes(old._canonical(t))
        env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',
                 PYTHONDONTWRITEBYTECODE='1',TMPDIR=tmp,PYSCF_TMPDIR=tmp)
        try:s=subprocess.run([back,'-I','-c',BOOT,str(Path(__file__).resolve().parents[1]),str(I),str(O)],cwd=tmp,env=env,
                             stdin=subprocess.DEVNULL,capture_output=True,timeout=timeout)
        except subprocess.TimeoutExpired:raise Error('E_TIMEOUT','No verified triplet within the backend time limit') from None
        except (OSError,ValueError):raise Error('E_ENGINE_MISSING','Pinned backend executable unavailable') from None
        need(s.returncode==0 and O.is_file() and 0<O.stat().st_size<=2**22,'Native worker did not produce a bounded verified triplet receipt','E_COMPUTE')
        try:r=json.loads(O.read_bytes(),object_pairs_hook=old._pairs)
        except (ValueError,UnicodeError,RecursionError):raise Error('E_COMPUTE','Cannot parse a strict triplet proof receipt') from None
        if type(r) is dict and set(r)=={'ok','code','message'} and r['ok'] is False and type(r['code']) is type(r['message']) is str:
            raise Error(r['code'],r['message'])
        return validate(t,r)
