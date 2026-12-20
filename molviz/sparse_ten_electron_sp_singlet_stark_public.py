"""Pinned standalone Linux 10e singlet static electric field with one certified direction."""
import json,os,subprocess,sys
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from .cartesian_sp_integrals import SPError
from .sparse_four_electron_cc import SparseCCError
from .eom_four_electron_segment import Error
from .eom_ten_electron_sp_singlet_stark import A,PATH,old,at,mx,need,SCOPE,RESULT,SHIFTS,RANGE,ENERGY_FIELDS

POLICY=('Exact caller input bytes are pinned and the complete admitted no-field parent path is scientifically reproduced. '
       'At the selected shared knot one stable stationary CCSD plus real simple singlet is continued along the entire '
       'fixed-nuclei directional field segment. Remote complex spectators are not a global EOM acceptance. No new root ordinal.')

def settings(a,u,n):
    need(old._number(a) and RANGE[0]<=a<=RANGE[1] and old._number(u) and abs(u)<=a,
         'Choose halfwidth 0.00002–0.001 a.u. and signed sample strength inside that exact range','E_USAGE')
    need(type(n) in (list,tuple) and len(n)==3 and all(old._number(k) and abs(k)<1.e3 for k in n),
         'A bounded nonzero Cartesian field direction with three finite components is required','E_USAGE')
    n=np.array(n,dtype=float);z=float(np.linalg.norm(n))
    need(z>1.e-10,'The field direction cannot vanish or be numerically unresolved','E_USAGE')
    return float(a),float(u),(n/z).tolist()

def compose(R,t,j,rawsha,a,u,v,p):
    W=R['accepted_chord'];w=W['retained_shared_witnesses'][j];s=w['s']
    X=np.array(W['start_geometry_bohr'])+s*np.array(W['displacement_bohr'])
    return dict(ok=True,schema=RESULT,scope=SCOPE,provenance_policy=POLICY,accepted_prior_receipt_sha256=rawsha,
        exact_parent_path_regenerated_and_equality_checked=True,parent_replay_pretty_sha256=A.H(A.pretty_cli(R)),
        exact_parent_request_sha256=R['request_sha256'],no_new_ordinal_or_root_window=True,
        target_spin_S=0,atoms=[i['symbol'] for i in t['atoms']],charge=t['charge'],
        node_index=j,node_coordinate_parameter=s,node_witness_sha256=old._digest(w),
        geometry_bohr=X.tolist(),field_halfwidth_au=a,requested_scalar_sample_au=u,direction_unit_lab=v,
        static_stark=p)

def rich_finite(q):
    if type(q) is dict:return all(rich_finite(x) for x in q.values())
    if type(q) is list:return all(rich_finite(x) for x in q)
    return type(q) in (str,bool) or old._number(q)

def verify(R,t,j,pin,a,u,v,r):
    try:
        def ck(x,m):need(x,m,'E_COMPUTE')
        ck(type(r) is dict and rich_finite(r),'Missing, malformed or non-finite native signed Stark receiver')
        p=r['static_stark']
        ck(old._same(compose(R,t,j,pin,a,u,v,p),r),'The root, charge, direction, geometry or exact parent replay metadata changed')
        W=R['accepted_chord'];w=W['retained_shared_witnesses'][j];X=np.array(r['geometry_bohr'])
        z=np.array([PATH.P.Z[i['symbol']] for i in t['atoms']]);o=z@X/z.sum()
        ck(p['root_charge']==t['charge'] and mx(o-p['reference_center_of_nuclear_charge_bohr'])<2.e-12
           and p['root_origin_field_identity']=='H_el=H_el(0)+F·sum_e(r_e-origin); E_nuc(F)=E_nuc(0)-F·sum_A Z_A(R_A-origin)',
           'Nuclear charge, scalar field convention or origin is not the predeclared convention')
        M=p['zero_field_reconstructed_residuals'];target={'RHF_max_Ha':1.e-10,'CCSD_max_Ha':3.e-12,
              'orthogonality_max':1.e-10,'right_selected_spin_square_max':1.e-9,'left_selected_spin_square_max':1.e-9,
              'AO_position_origin_identity_max_bohr':2.e-10}
        ck(set(M)==set(target) and all(0.<=M[k]<a1 for k,a1 in target.items()),'Unresolved starting spin or stationary orbital/CCSD reconstruction')
        C=p['guarded_whole_signed_field_line'];D=C['selected_root']
        rho,tau=C['RHF'],C['CCSD']
        y=C['CCSD_coherent_field_residual_bound_Ha'];z1=C['CCSD_independent_orbital_remainder_bound_Ha'];pad=C['CCSD_residual_pad_Ha']
        ck(C['certified_signed_complete_interval_not_a_3D_box'] is True and C['field_halfwidth_au']==a
           and C['unit_lab_field_direction']==v and abs(np.linalg.norm(v)-1.)<2.e-14
           and all(0<=m['q']<.85 and 0<m['eta']+m['q']*m['radius']<m['radius'] for m in (rho,tau))
           and 0.<rho['radius']<=.023 and 0.<tau['radius']<=.055 and all(old._list(C[k],d) for k,d in (
               ('RHF_affine_prediction_halfstep',10),('CCSD_affine_prediction_halfstep',65)))
           and old._list(y,65) and old._list(z1,65) and min(y)>=0 and min(z1)>=0 and pad==3.e-10 and
           tau['eta']==float(np.max(np.array(y)+np.array(z1))+pad) and
           C['RHF_positive_Aufbau_lower_Ha']>.015 and old._list(C['RHF_real_and_imaginary_collinear_curvature_lower'],2)
           and min(C['RHF_real_and_imaginary_collinear_curvature_lower'])>.025,
           'Whole signed line does not retain the unchanged relaxed RHF/singlet-CCSD contraction and stability gates')
        ck(D['norm_invariant_schur'] is True and D['real_target_from_conjugation_and_unique_Rouche_count'] is True
           and D['center']-D['radius']>.015 and 0.<D['radius']<D['exclusion_radius']
           and D['separated_by']==D['exclusion_radius']-D['radius']>.0005 and D['normalized_left_right_lower']>.12
           and min(D['neumann_margin'],D['rouche_margin'])>0.,
           'Field-line positive simple real target is not isolated from all spectators')
        J=C['zero_field_witness_membership']
        ck(J==dict(rhf_radius_margin=rho['radius']-w['rhf_radius']-1.e-11,
           CCSD_radius_margin=tau['radius']-w['cc_radius']-1.e-11,
           target_exclusion_margin_Ha=D['exclusion_radius']-(abs(D['center']-w['root_center'])+w['root_radius']+1.e-10)) and min(J.values())>0.,
           'This line does not algebraically retain the original exact stationary/selected-root witness')
        E=C['energy_intervals_Ha'];q0=p['zero_field'];q1=p['requested_signed_field'];n,z2=p['negative_and_positive_field_endpoints']
        ck(set(E)==set(ENERGY_FIELDS) and all(old._list(s,2) and s[0]<s[1] for s in E.values())
           and .015<E[ENERGY_FIELDS[2]][0], 'Invalid energy enclosures for the whole field line')
        for q,f in ((q0,0.),(q1,u),(n,-a),(z2,a)):
            G=q['energies_Ha'];k=np.array(q['stationary_RHF_coordinates']);T=np.array(q['stationary_CCSD_coordinates'])
            b=f/a
            kerr=rho['radius']-float(mx(np.array(w['rhf_state'])+b*np.array(C['RHF_affine_prediction_halfstep'])-k))
            terr=tau['radius']-float(mx(np.array(w['cc_state'])+b*np.array(C['CCSD_affine_prediction_halfstep'])-T))
            xerr=D['radius']-abs(D['center']-G[ENERGY_FIELDS[2]])
            ck(q['energy_field_vector_au']==(f*np.array(v)).tolist() and min(kerr,terr,xerr)>0 and
               q['stationary_and_target_membership_margins']==[kerr,terr,xerr] and
               0.<=q['stationary_RHF_max_Ha']<1.e-10 and 0.<=q['stationary_CCSD_max_Ha']<3.e-12 and
               set(G)==set(ENERGY_FIELDS) and all(E[k0][0]<x0<E[k0][1] for k0,x0 in G.items()) and
               abs(G[ENERGY_FIELDS[1]]-G[ENERGY_FIELDS[0]]-G[ENERGY_FIELDS[2]])<2.e-12 and
               all(old._list(x0,2) and abs(x0[1])>1.e-9 for x0 in q['numerical_nonreal_remote_spectators_Ha']) and
               abs(q['nuclear_field_term_Ha']+(f*np.array(v))@(z@(X-o)))<2.e-12,
               'Reconstructed actual signed field solution does not lie inside its own guarded branch/energy enclosure')
        ck(q0['stationary_RHF_coordinates']==w['rhf_state'] and q0['stationary_CCSD_coordinates']==w['cc_state']
           and abs(q0['energies_Ha'][ENERGY_FIELDS[2]]-w['root_center'])<w['root_radius'],
           'Zero-field numeric state does not reconstruct its authentic parent shared witness exactly')
        if j in (0,len(W['retained_shared_witnesses'])-1):
            F=W['initial_full_gradient'] if j==0 else W['landed_full_gradient']
            ck(abs(F['numerical_excited_total_energy_hartree']-q0['energies_Ha'][ENERGY_FIELDS[1]])<2.e-9 and
               abs(F['numerical_excitation_energy_hartree']-q0['energies_Ha'][ENERGY_FIELDS[2]])<2.e-9,
               'Energy differs from authenticated endpoint landmark')
        ck(p['numerical_Stark_deltas_Ha']=={k:q1['energies_Ha'][k]-q0['energies_Ha'][k] for k in ENERGY_FIELDS},
           'Reported signed shift does not match the actual modeled field solutions')
        Q=p['signed_static_derivatives']
        M=np.array([Q[k] for k in ('ground_permanent_e_bohr','selected_excited_permanent_e_bohr','excitation_difference_e_bohr')])
        F=np.array(Q['analytic_forward_permanents_and_difference_e_bohr'])
        O=np.array(Q['orbital_response_contributions_e_bohr'])
        A0=np.array(Q['alternate_origin_permanents_and_difference_e_bohr']);h=p['root_charge']
        c=max(float(mx(A1-M-np.array([-h*s1,-h*s1,np.zeros(3)]))) for A1,s1 in zip(A0,SHIFTS))
        ck(M.shape==F.shape==O.shape==(3,3) and A0.shape==(2,3,3) and max(mx(M),mx(F),mx(O))<1000 and
            np.array_equal(M[2],M[1]-M[0]) and np.array_equal(F[2],F[1]-F[0]) and
            mx(O[2]-(O[1]-O[0]))<2.e-12 and c==Q['signed_charge_origin_law_residual_e_bohr']<2.e-9 and
            mx(F-M)<=Q['analytic_adjoint_forward_residual_e_bohr']<2.e-9 and
            mx(np.array(Q['alternate_origins_bohr'])-np.array([o+s for s in SHIFTS]))<2.e-12 and
            min(Q['coupled_RHF_and_CCSD_min_singular_values_Ha'])>.001 and
            max(Q['coupled_adjoint_and_jacobian_residual_max'],Q['linearized_RHF_CCSD_residual_max'])<2.e-9,
            'Signed Cartesian permanent, relaxed response, analytic adjoint/primal, or charged origin control changed')
        return r
    except (TypeError,KeyError,ValueError,IndexError,ArithmeticError,RecursionError) as e:
        raise Error('E_COMPUTE','Malformed bounded signed Stark receiver: '+str(e)) from None

def worker(p,h,i,o):
    try:
        u=json.loads(Path(i).read_bytes(),object_pairs_hook=old._pairs)
        _,R,t,(j,)=A.load(p,h,None if u['node'] is None else [u['node']])
        a,f,v=u['a'],u['f'],u['v'];N=PATH.validate(t,PATH.calculate(t))
        need(old._same(N,R),'Prior singlet path fails exact whole scientific replay; no Stark result','E_INPUT')
        W=N['accepted_chord'];w=W['retained_shared_witnesses'][j]
        k=PATH.P.xyz(t);M=A.make_base(t,k)
        need(old._same(M.C0.tolist(),W['initial_RHF_MO_frame']),'Exact carried orbital chart cannot be regenerated','E_INPUT')
        x=k+w['s']*np.array(W['displacement_bohr'])
        out=compose(R,t,j,h,a,f,v,at(M,x,w,a,np.array(v),f))
        out=verify(R,t,j,h,a,f,v,out)
    except ImportError:out=dict(ok=False,code='E_ENGINE_MISSING',message='Pinned Linux PySCF 2.15.1 backend required')
    except (Error,SPError,SparseCCError) as e:out=dict(ok=False,code=e.code,message=str(e))
    except (ValueError,ArithmeticError,RuntimeError) as e:out=dict(ok=False,code='E_NOCONV',message='Field continuation did not qualify: '+str(e))
    Path(o).write_bytes(old._canonical(out))

BOOT='import sys;sys.path.insert(0,sys.argv[1]);from molviz.sparse_ten_electron_sp_singlet_stark_public import worker;worker(*sys.argv[2:])'

def run(path,*,path_sha256,node_index=None,field_direction=(1.,0.,0.),field_halfwidth_au=.0008,sample_field_au=0.,
        pyscf_python=None,timeout=420):
    need(sys.platform.startswith('linux'),'This authenticated signed singlet field route is Linux-only','E_USAGE')
    b,R,t,(j,)=A.load(path,path_sha256,None if node_index is None else [node_index])
    a,f,v=settings(field_halfwidth_au,sample_field_au,field_direction)
    need(type(timeout) is int and 5<=timeout<=900,'Use integer 5–900 seconds for the accepted parent replay and static line','E_USAGE')
    exe=os.fspath(pyscf_python) if pyscf_python is not None else sys.executable
    need(os.path.isabs(exe) and Path(exe).is_file(),'An absolute pinned PySCF executable is required','E_ENGINE_MISSING')
    with TemporaryDirectory(prefix='molviz-ten-electron-singlet-stark-') as tmp:
        C,I,O=[Path(tmp)/x for x in ('parent.json','field.json','result.json')]
        C.write_bytes(b);I.write_bytes(old._canonical(dict(node=node_index,a=a,f=f,v=v)))
        env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',
             PYTHONDONTWRITEBYTECODE='1',TMPDIR=tmp,PYSCF_TMPDIR=tmp)
        try:r=subprocess.run([exe,'-I','-c',BOOT,str(Path(__file__).resolve().parents[1]),str(C),path_sha256,str(I),str(O)],
              cwd=tmp,env=env,stdin=subprocess.DEVNULL,capture_output=True,timeout=timeout)
        except subprocess.TimeoutExpired:raise Error('E_TIMEOUT','No Stark output before the full authenticated path and signed field proof timeout') from None
        except (OSError,ValueError):raise Error('E_ENGINE_MISSING','Pinned Linux scientific backend unavailable') from None
        need(r.returncode==0 and O.is_file() and 0<O.stat().st_size<=2**20,'Missing bounded native Stark result','E_COMPUTE')
        try:q=json.loads(O.read_bytes(),object_pairs_hook=old._pairs)
        except (ValueError,UnicodeError,RecursionError):raise Error('E_COMPUTE','Cannot decode native signed Stark output') from None
        if type(q) is dict and set(q)=={'ok','code','message'} and q['ok'] is False and type(q['code']) is type(q['message']) is str:
            raise Error(q['code'],q['message'])
        return verify(R,t,j,path_sha256,a,f,v,q)
