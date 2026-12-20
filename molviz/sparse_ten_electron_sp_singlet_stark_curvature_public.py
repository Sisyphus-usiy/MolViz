"""Exact two-receipt continuation into analytic signed singlet field curvature."""
import json,os,subprocess,sys
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from .cartesian_sp_integrals import SPError
from .sparse_four_electron_cc import SparseCCError
from .eom_four_electron_segment import Error
from . import sparse_ten_electron_sp_singlet_stark_public as P
from .eom_ten_electron_sp_singlet_stark_curvature import S,RESULT,SCOPE,at_point,mx,need

old=S.old;A=S.A;PATH=S.PATH
SHIFT=np.array([.241,-.376,.521])
POLICY=('Pin both prior public input byte streams, freshly regenerate the complete old no-field scientific path and '
        'the old full signed Stark result, check canonical equality, and only then evaluate the analytic response '
        'at zero field and the original strictly interior signed sample. No new field, direction, root ordinal, '
        'quantum state, or geometry is selected by the curvature request.')
E=('ground_total_Ha','excited_total_Ha','positive_excitation_Ha')
C=('ground_second_Ha_per_au2','excited_second_Ha_per_au2','excitation_second_Ha_per_au2')
F=('ground_first_Ha_per_au','excited_first_Ha_per_au','excitation_first_Ha_per_au')

def load(path,h,stark,k):
    try:
        need(type(k) is str and A.HEX.fullmatch(k) is not None,'Expected caller-pinned lowercase exact previous Stark SHA-256','E_INPUT')
        with Path(stark).open('rb') as f:s=f.read(2**20+1)
        need(0<len(s)<=2**20 and A.H(s)==k,'The previous Stark SHA-256 does not bind exact supplied bytes','E_INPUT')
        r=json.loads(s,object_pairs_hook=old._pairs)
        need(type(r) is dict and r.get('schema')==S.RESULT and r.get('accepted_prior_receipt_sha256')==h,
             'Expected exact signed singlet Stark result naming precisely the supplied base path hash','E_INPUT')
        b,P0,t,(i,)=A.load(path,h,[r['node_index']])
        a,u,v=r['field_halfwidth_au'],r['requested_scalar_sample_au'],r['direction_unit_lab']
        P.settings(a,u,v)
        P.verify(P0,t,i,h,a,u,v,r)
    except (OSError,Error,ValueError,KeyError,TypeError,RecursionError) as e:
        raise Error('E_INPUT','Ineligible parent raw receipt pair: '+str(e)) from None
    # Exact analysis at a strictly interior point of the existing guard. A
    # newly requested one-sided endpoint derivative is outside this API.
    need(abs(u)<a and a-abs(u)>=1.e-5,
         'The authenticated signed sample must lie inside the original guard with at least 0.00001 a.u. to each endpoint','E_USAGE')
    return b,s,P0,t,r

def selected(R):
    p=R['static_stark']
    K=[('zero_field',0.,p['zero_field'])]
    if R['requested_scalar_sample_au']!=0.:K.append(('requested_signed_field',R['requested_scalar_sample_au'],p['requested_signed_field']))
    return K

def row(q,s,kind,ref,out,shift,charge,v):
    ds=float(charge*(v@SHIFT))
    m=max(abs(shift[k]-out[k]) for k in C)
    c=max(abs(shift[k]-out[k]-j*s*ds) for k,j in zip(E,(1.,1.,0.)))
    d=max(abs(shift[k]-out[k]-j*ds) for k,j in zip(F,(1.,1.,0.)))
    return dict(role=kind,field_scalar_au=s,authentic_point_proof_sha256=old._digest(ref),native_analytic_curvature=out,
        distinct_origin_curvature=shift,origin_displacement_bohr=SHIFT.tolist(),charge_field_energy_derivative_shift=ds,
        signed_origin_energy_law_residual_Ha=c,signed_origin_first_derivative_law_residual=d,
        charged_and_neutral_origin_curvature_invariance_residual=m)

def compose(path,h,r,k,z):
    return dict(ok=True,schema=RESULT,scope=SCOPE,provenance_policy=POLICY,exact_prior_path_sha256=h,
       exact_prior_stark_sha256=k,exact_prior_stark_replayed_pretty_sha256=A.H(A.pretty_cli(r)),
       same_full_path_and_field_receipts_scientifically_regenerated=True,
       numerical_analytic_second_not_finite_difference=True,geometry_bohr=r['geometry_bohr'],atoms=r['atoms'],charge=r['charge'],
       prior_path_request_sha256=path['request_sha256'],node_index=r['node_index'],
       original_certified_halfwidth_au=r['field_halfwidth_au'],original_unit_field_direction=r['direction_unit_lab'],
       original_selected_root_line_disc_Ha=[r['static_stark']['guarded_whole_signed_field_line']['selected_root'][n] for n in ('center','radius')],
       points=z)

def verify(path,h,r,k,out):
    try:
        def ck(p,z):need(p,z,'E_COMPUTE')
        ck(P.rich_finite(out) and type(out) is dict and old._same(compose(path,h,r,k,out['points']),out),
           'Altered exact field, method, geometry, prior replay or analytic receipt metadata')
        q=r['static_stark'];v=np.array(r['direction_unit_lab']);H=q['guarded_whole_signed_field_line']
        source=selected(r);points=out['points']
        ck(len(points)==len(source),'Expected one or two authenticated interior expansion points')
        for (name,s,ref),t in zip(source,points):
            N=t['native_analytic_curvature'];O=t['distinct_origin_curvature'];D=H['selected_root']
            ck(old._same(row(q,s,name,ref,N,O,r['charge'],v),t) and
                t['signed_origin_energy_law_residual_Ha']<3.e-10 and
                t['signed_origin_first_derivative_law_residual']<2.e-9 and
                t['charged_and_neutral_origin_curvature_invariance_residual']<2.e-7,
               'Exact admitted expansion point or signed charge/origin law altered')
            for j,shift in ((N,np.zeros(3)),(O,SHIFT)):
                origin=np.asarray(q['reference_center_of_nuclear_charge_bohr'])+shift
                ck(j['evaluation_field_vector_au']==ref['energy_field_vector_au'] and abs(j['expansion_scalar_field_au']-s)<2.e-14
                   and mx(origin-j['field_position_BOHR'])<2.e-12 and j['nuclear_energy_field_second_derivative']==0.
                   and abs(j['nuclear_energy_field_derivative_Ha_per_au']+
                       v@(np.array([PATH.P.Z[i] for i in r['atoms']])@(np.asarray(r['geometry_bohr'])-origin)))<2.e-12 and
                   abs(j['positive_excitation_Ha']-D['center'])<D['radius'] and j['positive_excitation_Ha']>.015
                   and all(abs(j[e0]+j[e2]-j[e1])<2.e-10 for e0,e1,e2 in (E,F,C)),
                   'Curvature must differentiate the same fixed nuclei, centered field and uniquely isolated singlet')
                B0=j['analytic_stationary_response'];R0=j['non_Hermitian_root_response'];B1=j['second_decomposition_Ha_per_au2']
                ck(old._list(B0['RHF_CCSD_min_singular_values'],2) and min(B0['RHF_CCSD_min_singular_values'])>.001 and
                   all(0.<=B0[g]<b for g,b in {
                      'stationary_RHF_zero_first_second_max_Ha':1.e-9,'stationary_CCSD_zero_first_second_max_Ha':2.e-8,
                      'orthogonal_Cayley_zeroth_first_second_max':2.e-9,'point_operator_reconstruction_max_Ha':2.e-9,
                      'sparse_exponential_jet_vs_independent_commutator_max_Ha':2.e-8,'reciprocal_scale_test_error':2.e-7}.items())
                   and all(0.<=B0[g]<1.e5 for g in ('orbital_first_norm','orbital_second_norm','CCSD_first_norm','CCSD_second_norm'))
                   and R0['bordered_min_singular']>1.e-4 and all(0.<=R0[g]<b for g,b in {
                      'left_right_tangent_and_curvature_residual_Ha':2.e-8,'dual_gauge_normalization_residual':2.e-9,
                      'independent_left_right_slope_difference':2.e-9,'independent_left_right_root_curvature_difference':2.e-7}.items())
                   and all(0.<=R0[g]<1.e6 for g in ('selected_left_first_response_norm','selected_right_first_response_norm',
                       'selected_left_second_response_norm','selected_right_second_response_norm')),
                   'Stationary orbital/CC curvature, non-Hermitian root response or alternate algebra not verified')
                z=B1['explicit_and_mixed_first_order_path']+B1['orbital_second_response']+B1['CCSD_amplitude_second_response']+B1['right_EOM_vector_motion']
                ck(abs(z-j[C[2]])==B1['decomposition_roundoff_residual']<2.e-8 and
                   abs(B1['left_EOM_vector_motion_equivalent']-B1['right_EOM_vector_motion'])<2.e-7 and
                   abs(B1['frozen_root_operator_second']+B1['right_EOM_vector_motion']-j[C[2]])<2.e-8
                   and all(old._list(c,2) and abs(c[1])>1.e-9 for c in j['remote_nonreal_spectators']),
                   'Curvature decomposition, differentiated left/right root motion, or remote spectator record is inconsistent')
            ck(all(abs(N[g]-ref['energies_Ha'][k0])<2.e-9 for g,k0 in zip(E,S.ENERGY_FIELDS)),
               'Reconstructed model energies differ from earlier scientific point')
            if not s:
                m=q['signed_static_derivatives']
                ck(all(abs(N[n]+v@np.array(m[p]))<2.e-9 for n,p in zip(F,(
                   'ground_permanent_e_bohr','selected_excited_permanent_e_bohr','excitation_difference_e_bohr'))),
                   'Analytic slope no longer matches predecessor field sign and actual permanent dipoles')
        return out
    except (TypeError,KeyError,ValueError,IndexError,ArithmeticError,RecursionError) as e:
        raise Error('E_COMPUTE','Malformed authenticated analytic directional curvature receipt: '+str(e)) from None

def calculate(R,t,r,h,k):
    i=r['node_index'];a=r['field_halfwidth_au'];v=np.array(r['direction_unit_lab']);u=r['requested_scalar_sample_au']
    Q=PATH.validate(t,PATH.calculate(t))
    need(old._same(Q,R),'Prior base singlet path does not reproduce exactly','E_INPUT')
    W=Q['accepted_chord'];w=W['retained_shared_witnesses'][i];x=PATH.P.xyz(t);M=A.make_base(t,x)
    need(old._same(M.C0.tolist(),W['initial_RHF_MO_frame']),'Original carried exact electronic chart does not regenerate','E_INPUT')
    x=x+w['s']*np.array(W['displacement_bohr'])
    G=S.at(M,x,w,a,v,u);prior=P.compose(Q,t,i,h,a,u,v.tolist(),G)
    need(old._same(prior,r),'Earlier complete Stark path does not reproduce exactly; no analytic curvature','E_INPUT')
    Y=S.Chart(M,x,w);z=[]
    for name,s,ref in selected(prior):
        a=at_point(Y,G['guarded_whole_signed_field_line'],ref,v,np.zeros(3))
        b=at_point(Y,G['guarded_whole_signed_field_line'],ref,v,SHIFT)
        z.append(row(G,s,name,ref,a,b,t['charge'],v))
    return verify(Q,h,r,k,compose(Q,h,r,k,z))

def worker(path,h,stark,k,o):
    try:
        _,_,P0,t,r=load(path,h,stark,k)
        d=calculate(P0,t,r,h,k)
    except ImportError:d=dict(ok=False,code='E_ENGINE_MISSING',message='Pinned PySCF 2.15.1 scientific backend required')
    except (Error,SPError,SparseCCError) as e:d=dict(ok=False,code=e.code,message=str(e))
    except (ValueError,ArithmeticError,RuntimeError) as e:d=dict(ok=False,code='E_NOCONV',message='Analytic directional curvature did not qualify: '+str(e))
    Path(o).write_bytes(old._canonical(d))

BOOT='import sys;sys.path.insert(0,sys.argv[1]);from molviz.sparse_ten_electron_sp_singlet_stark_curvature_public import worker;worker(*sys.argv[2:])'

def run(path,stark,*,path_sha256,stark_sha256,pyscf_python=None,timeout=420):
    need(sys.platform.startswith('linux'),'This signed directional analytic curvature is Linux-only','E_USAGE')
    b,s,P0,t,R=load(path,path_sha256,stark,stark_sha256)
    need(type(timeout) is int and 5<=timeout<=900,'Use integer 5–900 seconds for exact parent replay and analytic response','E_USAGE')
    e=os.fspath(pyscf_python) if pyscf_python is not None else sys.executable
    need(os.path.isabs(e) and Path(e).is_file(),'Use the absolute pinned Linux scientific Python','E_ENGINE_MISSING')
    with TemporaryDirectory(prefix='molviz-ten-electron-stark-analytic-curvature-') as tmp:
        A0,A1,O=[Path(tmp)/p for p in ('path.json','stark.json','result.json')]
        A0.write_bytes(b);A1.write_bytes(s)
        env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',
                 PYTHONDONTWRITEBYTECODE='1',TMPDIR=tmp,PYSCF_TMPDIR=tmp)
        try:r=subprocess.run([e,'-I','-c',BOOT,str(Path(__file__).resolve().parents[1]),str(A0),path_sha256,str(A1),stark_sha256,str(O)],
                cwd=tmp,env=env,stdin=subprocess.DEVNULL,capture_output=True,timeout=timeout)
        except subprocess.TimeoutExpired:raise Error('E_TIMEOUT','No analytic response after authentic prior path replay wall timeout') from None
        except (OSError,ValueError):raise Error('E_ENGINE_MISSING','Pinned scientific backend unavailable') from None
        need(r.returncode==0 and O.is_file() and 0<O.stat().st_size<=2**20,'Native backend missing bounded analytic curvature receipt','E_COMPUTE')
        try:z=json.loads(O.read_bytes(),object_pairs_hook=old._pairs)
        except (ValueError,UnicodeError,RecursionError):raise Error('E_COMPUTE','Cannot decode strict analytic curvature native response') from None
        if type(z) is dict and set(z)=={'ok','code','message'} and z['ok'] is False and type(z['code']) is type(z['message']) is str:
            raise Error(z['code'],z['message'])
        return verify(P0,path_sha256,R,stark_sha256,z)
