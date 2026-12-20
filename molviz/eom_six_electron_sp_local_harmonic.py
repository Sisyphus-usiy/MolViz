"""Root-authenticated local excited-state numerical Hessian in a finite selected model."""
from hashlib import sha256
from importlib.resources import files
import json,os,subprocess,sys
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from . import eom_six_electron_sp_stationary_terminal as E
from . import eom_six_electron_sp_stationary_coherent as co
from . import eom_six_electron_sp_selection as sel
from . import eom_six_electron_sp_trajectory as tr
from . import eom_six_electron_sp_local_curvature as h
from .eom_six_electron_sp_gradient import gradients
from .eom_four_electron_descent import path_rows,verify_chord
from .cartesian_sp_integrals import SPError
from .sparse_four_electron_cc import SparseCCError

SCHEMA='molviz.sparse-six-electron-sp-selected-local-harmonic/1'
POLICY='three-rigid-projected-richardson-gradient-stencils-with-six-joined-branches/1'
LIMITS=('Local numerical harmonic estimates at the pinned tolerance-qualified geometry, not an exact critical point, '
        'not a uniform Hessian enclosure, stationary minimum, spectrum, or observed or relaxed emission. '
        'Electronic whole-branch validation uses binary64 with the existing explicit slack, not formally outward rounding.')
MASS_POLICY='NIST isotopic neutral-atom masses in u; no separate electron or adiabatic mass correction'
Error=E.Error
need=E.need

def byteset(cpath,zpath,tpath,p,z,t,sets):
    C=sel.load_certificate(cpath,p);raw,Z=E.read(zpath,z);rt,T=E.read(tpath,t)
    E.verify(C,Z,p,z,T)
    need(T['status']==E.PASSED and T['certified_zero_gradient'] is False,
         'Harmonic calculation refused: original same-root terminal full internal tolerance was not met','E_NOCONV')
    m=h.mass_sets(sets,Z['ordered_atom_symbols'])
    return C,raw,Z,rt,T,m
def fingerprints():
    src=files('molviz')
    d={n:sha256(src.joinpath(n+'.py').read_bytes()).hexdigest() for n in
       ('eom_six_electron_sp_local_harmonic','eom_six_electron_sp_local_curvature')}
    return tr.digest(dict(geometry=E.code(),extra=d))

def floor_start(C,Z,T):
    x=np.array(T['provenance']['final_geometry_bohr']);R,U=tr.internal_basis(x)
    B=co.WholeCoherent(Z['ordered_atom_symbols'],Z['charge'],np.array(C['original_geometry_bohr']),Z['original_root_rank'])
    need(tr.chart(B)==C['original_chart_sha256'] and tr.old._same(B.C0.tolist(),Z['original_MO_frame']),
         'Recovered original chart differs from pinned selected-root path','E_INPUT')
    return x,R,U,B

def cover(M):
    n=h.INITIAL_SUBINTERVALS
    stack=[(a/n,(a+1)/n,3) for a in reversed(range(n))]
    rows=[];count=0
    while stack:
        a,b,k=stack.pop()
        count+=1
        need(count+n-1<=h.NST and k<=12,
             'Local same-state chord proof budget exhausted; does not prove a crossing','E_NOCONV')
        P=M.cell(a,b)
        if P is not None:rows.append(P);continue
        c=.5*(a+b);stack.extend([(c,b,k+1),(a,c,k+1)])
    w=[M.witness(0.,[(rows[0],-1.)])]
    w.extend(M.witness(a['t1'],[(a,1.),(b,-1.)]) for a,b in zip(rows,rows[1:]))
    w.append(M.witness(1.,[(rows[-1],1.)]))
    need(all(x is not None for x in w),'Local harmonic chord failed to share a same-root electronic witness','E_NOCONV')
    return count,rows,w

def chord(B,x,u,i,sign,T):
    t=sign*h.H*u.reshape(3,3);y=x+t
    M=tr.model(B,x,y,T['fresh_point']);d=M.delta
    need(float(np.max(abs(d-t)))<=3.e-15,'Signed Cartesian stencil cannot be represented in this exact input pose','E_NOCONV')
    geo=tr.one.geometry(x,y)
    count,S,W=cover(M)
    P=path_rows(S)
    anchor=tr.membership(T['fresh_tight_point'],P[0],-1.)
    need(min(anchor.values())>0.,'Localized derivative path does not join the original terminal electronic root','E_NOCONV')
    A=[]
    for s in h.SAMPLES:
        Q=M.cell(s,s);need(Q is not None,'No stable localized RHF/CC/EOM sample','E_NOCONV')
        w=tr.compact(Q); k=next(i for i,v in enumerate(P) if v['t0']<=s<=v['t1']);v=P[k]
        side=2.*(s-v['t0'])/(v['t1']-v['t0'])-1.
        link=tr.membership(w,v,side)
        need(min(link.values())>0.,'Signed analytic gradient sample did not join its entire stationary branch','E_NOCONV')
        f=gradients(M,Q,s)
        A.append(dict(parameter=s,geometry_bohr=(x+s*d).tolist(),point=w,cell_index=k,link=link,gradient=f))
    return dict(direction_index=i,sign=sign,displacement_bohr=d.tolist(),geometric_clearance_pair_sine=list(geo),
       lineage_start_link=anchor,path_cells_accepted=len(P),path_cells_evaluated=count,
       logical_path_cells_charged=count+h.INITIAL_SUBINTERVALS-1,
       rhf_ccsd_eom_cells=P,retained_shared_witnesses=W,samples=A)

def compute(C,Z,T,sets,cpin,zpin,tpin):
    # Pins identify caller bytes, while this solver reconstructs the terminal
    # proof from original root/geometry before admitting same-root stencils.
    fresh=E.verify(C,Z,cpin,zpin,E.compute(C,Z,cpin,zpin))
    need(tr.old._same(fresh,T),'Supplied stationary-terminal report differs from fully re-evaluated gradient proof','E_INPUT')
    x,R,U,B=floor_start(C,Z,T)
    arms=[chord(B,x,u,i,s,T) for i,u in enumerate(U.T) for s in (1,-1)]
    G=np.asarray(T['fresh_gradient']['cartesian_gradient_hartree_per_bohr'])
    K,F,sens=h.formulation(x,G,U,R,arms)
    mass=h.modes(F,x,U,Z['ordered_atom_symbols'],sets,sens['empirical_cartesian_3D_matrix_sensitivity_hartree_per_bohr2'])
    return dict(ok=True,schema=SCHEMA,policy=POLICY,limits=LIMITS,source_sha256=fingerprints(),
       selection_certificate_sha256=cpin,coherent_path_sha256=zpin,terminal_proof_sha256=tpin,
       provenance=T['provenance'],stationary_tolerance_status=T['status'],final_geometry_moved=False,
       exact_zero_gradient_claim=False,local_minimum_claim=False,mass_convention=MASS_POLICY,
       unweighted_internal_frame=U.tolist(),terminal_cartesian_gradient_hartree_per_bohr=G.tolist(),
       terminal_gradient_interval_hartree_per_bohr=T['final_norm_interval_hartree_per_bohr'],
       cartesian_internal_hessian_hartree_per_bohr2=K.tolist(),
       reconstructed_cartesian_hessian_hartree_per_bohr2=F.tolist(),curvature_numerical_indicators=sens,
       full_chord_guarded_gradient_samples=arms,mass_projections=mass,numerical_curvature_positive=True,
       bounded_stencil_policy=dict(displacement_scale_bohr=h.H,positive_fraction=list(h.SAMPLES),cell_limit_each=h.NST,initial_subintervals=h.INITIAL_SUBINTERVALS))

def audit_gradient(f,P):
    G=np.asarray(f['cartesian_gradient_hartree_per_bohr']);N=np.asarray(f['forward_cartesian_gradient_hartree_per_bohr'])
    need(G.shape==N.shape==(3,3) and np.isfinite(G).all() and np.isfinite(N).all()
         and h.mx(G-N)==f['forward_agreement_hartree_per_bohr']<3.e-8
         and 0.<=f['nuclear_rigid_residual']<3.e-8 and f['native_gap_hartree']>.0005
         and .12<f['native_normalized_left_right']<=1.+1.e-14 and 0.<=f['spin_square_residual']<1.e-8
         and 0.<=f['stationary_CCSD_residual']<3.e-12 and all(0.<=q<2.e-9 for q in f['adjoint_forward_errors'].values())
         and tr.old._number(f['excited_total_hartree']) and abs(f['excitation_hartree']-P['root_center'])<P['root_radius'],
         'Signed full analytic gradient not verified at the admitted root')

def audit_arm(a,i,s,x,u,T):
    v=s*h.H*u.reshape(3,3)
    d=x+v-x
    P=a['rhf_ccsd_eom_cells'];V=a['samples']
    need(a['direction_index']==i and a['sign']==s and d.tolist()==a['displacement_bohr']
         and h.mx(d-v)<=3.e-15 and a['geometric_clearance_pair_sine']==list(tr.one.geometry(x,x+v)),
         'Invalid original internal stencil, actual affine geometry, or geometric bound')
    n=a['path_cells_evaluated']
    need(1<=n and n+h.INITIAL_SUBINTERVALS-1==2*len(P)-1==a['logical_path_cells_charged']<=h.NST and a['path_cells_accepted']==len(P),
         'Invalid exact physically covered cell count')
    verify_chord(a)
    for m in P:
        b=m['cc_coherent_bounds'];q=b['base_preconditioned_radius_abs'];k=b['whole_orbit_remainder_abs']
        need(m['aufbau_gap_lower_hartree']>.015 and m['norm_invariant_schur'] is True and m['neumann_margin']>0.
             and m['rouche_margin']>0. and tr.old._list(q,90) and tr.old._list(k,90) and min(q)>=0 and min(k)>=0
             and b['shared_binary64_pad']==3.e-10 and float(max(np.asarray(q)+np.asarray(k))+3.e-10)==m['cc_eta'],
             'Nonpassing signed whole-cell stability or root guard')
    q=tr.membership(T['fresh_tight_point'],P[0],-1.)
    need(a['lineage_start_link']==q and min(q.values())>0.,'Signed branch anchor differs from original terminal root')
    need(type(V) is list and [v['parameter'] for v in V]==list(h.SAMPLES),'Missing signed nested gradient fractions')
    for o in V:
        x1=o['parameter'];Q=o['point'];i=next(i for i,C in enumerate(P) if C['t0']<=x1<=C['t1'])
        C=P[i];s=2.*(x1-C['t0'])/(C['t1']-C['t0'])-1.
        sym=tr.membership(Q,C,s)
        need(o['geometry_bohr']==(x+x1*d).tolist() and o['cell_index']==i and o['link']==sym and min(sym.values())>0,
             'Gradient sample does not lie on proved same-root nuclear arc')
        tr.check_point(Q);audit_gradient(o['gradient'],Q)

def verify(C,Z,T,sets,p,z,t,q):
    try:
        need(q['ok'] is True and q['schema']==SCHEMA and q['policy']==POLICY and q['limits']==LIMITS 
             and q['mass_convention']==MASS_POLICY and q['source_sha256']==fingerprints()
             and q['selection_certificate_sha256']==p and q['coherent_path_sha256']==z and q['terminal_proof_sha256']==t
             and q['final_geometry_moved'] is False and q['exact_zero_gradient_claim'] is False and q['local_minimum_claim'] is False
             and q['stationary_tolerance_status']==T['status']==E.PASSED and q['numerical_curvature_positive'] is True
             and tr.old._same(q['provenance'],T['provenance'])
             and q['terminal_gradient_interval_hartree_per_bohr']==T['final_norm_interval_hartree_per_bohr']
             and q['bounded_stencil_policy']==dict(displacement_scale_bohr=h.H,positive_fraction=list(h.SAMPLES),cell_limit_each=h.NST,initial_subintervals=h.INITIAL_SUBINTERVALS),
             'Untied numerical harmonic result or unsupported minimum/stationarity claim')
        X=np.asarray(T['provenance']['final_geometry_bohr']);R,U=tr.internal_basis(X)
        G=np.asarray(T['fresh_gradient']['cartesian_gradient_hartree_per_bohr'])
        need(U.tolist()==q['unweighted_internal_frame'] and G.tolist()==q['terminal_cartesian_gradient_hartree_per_bohr'],
             'Original terminal response gradient/internal Cartesian frame differs')
        V=q['full_chord_guarded_gradient_samples'];need(type(V) is list and len(V)==6,'Requires all six signed guarded displacement chords')
        for i,u in enumerate(U.T):
            for j,s in enumerate((1,-1)):audit_arm(V[2*i+j],i,s,X,u,T)
        K,F,a=h.formulation(X,G,U,R,V)
        need(tr.old._same(a,q['curvature_numerical_indicators']) and K.tolist()==q['cartesian_internal_hessian_hartree_per_bohr2']
             and F.tolist()==q['reconstructed_cartesian_hessian_hartree_per_bohr2'],
             'Physical relaxed signed Hessian does not reproduce')
        D=h.modes(F,X,U,Z['ordered_atom_symbols'],sets,a['empirical_cartesian_3D_matrix_sensitivity_hartree_per_bohr2'])
        need(tr.old._same(D,q['mass_projections']),'Mass-weighted Hessian, isotope geometry modes or uncertainty band mismatches')
        return q
    except (Error,ValueError,TypeError,KeyError,ArithmeticError,IndexError,RecursionError,StopIteration) as e:
        raise Error('E_COMPUTE','Invalid root-authenticated local harmonic receipt: '+str(e)) from None

def worker(cp,zp,tp,req,out):
    try:
        p,z,t,sets=json.loads(Path(req).read_bytes())
        C,_,Z,_,T,m=byteset(cp,zp,tp,p,z,t,sets)
        r=verify(C,Z,T,m,p,z,t,compute(C,Z,T,m,p,z,t))
    except ImportError:r=dict(ok=False,code='E_ENGINE_MISSING',message='Pinned harmonic worker requires PySCF 2.15.1/NumPy/SciPy')
    except (Error,SparseCCError,SPError) as e:r=dict(ok=False,code=e.code,message=str(e))
    except (ValueError,ArithmeticError,RuntimeError,np.linalg.LinAlgError) as e:r=dict(ok=False,code='E_NOCONV',message='Same-root local harmonic proof did not close: '+str(e))
    Path(out).write_bytes(tr.old._canonical(r))
BOOT='import sys;sys.path.insert(0,sys.argv[1]);from molviz.eom_six_electron_sp_local_harmonic import worker;worker(*sys.argv[2:])'
def run(certificate,path,terminal,*,certificate_sha256,path_sha256,terminal_sha256,isotope_sets,pyscf_python=None,timeout=540):
    p,z,t=certificate_sha256,path_sha256,terminal_sha256
    C,W,Z,V,T,m=byteset(certificate,path,terminal,p,z,t,isotope_sets)
    need(type(timeout) is int and 5<=timeout<=1200,'Use explicit harmonic worker timeout 5 to 1200 s','E_USAGE')
    b=sys.executable if pyscf_python is None else os.fspath(pyscf_python)
    need(os.path.isabs(b) and Path(b).is_file(),'Point to the absolute pinned separate PySCF backend','E_ENGINE_MISSING')
    with TemporaryDirectory(prefix='molviz-selected-local-harmonic-') as td:
        a,c,d,e,f=[Path(td)/s for s in ('certificate','path','terminal','request','result')]
        for i,j in zip((a,c,d,e),(tr.old._canonical(C),W,V,tr.old._canonical([p,z,t,m]))):i.write_bytes(j)
        env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',
                 PYTHONDONTWRITEBYTECODE='1',TMPDIR=td,PYSCF_TMPDIR=td)
        try:
            u=subprocess.run([b,'-I','-c',BOOT,str(Path(__file__).resolve().parents[1]),str(a),str(c),str(d),str(e),str(f)],
                 cwd=td,env=env,timeout=timeout,capture_output=True,stdin=subprocess.DEVNULL)
        except subprocess.TimeoutExpired:raise Error('E_TIMEOUT','Same-root local harmonic calculation timed out; no unchecked frequencies') from None
        except (OSError,ValueError):raise Error('E_ENGINE_MISSING','Cannot start pinned harmonic backend') from None
        need(u.returncode==0 and f.is_file() and 0<f.stat().st_size<8*2**20,'No admissible harmonic result from proof worker')
        try:r=json.loads(f.read_bytes(),object_pairs_hook=tr.old._pairs)
        except (ValueError,UnicodeError,RecursionError):raise Error('E_COMPUTE','Invalid harmonic worker JSON') from None
    need(type(r) is dict and type(r.get('ok')) is bool,'Malformed harmonic worker envelope')
    if not r['ok']:raise Error(r['code'],r['message'])
    return verify(C,Z,T,m,p,z,t,r)
