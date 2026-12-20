"""Tighten a double-pinned coherent trajectory's original full-internal stop."""
from hashlib import sha256
from importlib.resources import files
import json,math,os,subprocess,sys
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from . import eom_six_electron_sp_stationary_coherent as coh
from . import eom_six_electron_sp_stationary as old
from . import eom_six_electron_sp_trajectory as tr
from . import eom_six_electron_sp_selection as sel
from .eom_six_electron_sp_stationary_bounds import tight
from .eom_six_electron_sp_compensated_point import Compensated,PAD
from .eom_six_electron_sp_gradient import gradients
from .sparse_four_electron_cc import SparseCCError
from .cartesian_sp_integrals import SPError

Error=old.Error
need=old.need
SCHEMA='molviz.sparse-six-electron-sp-selected-stationary-terminal/1'
PROTO='double-pinned-terminal-residual-compensated-primal-dual-gradient/1'
PASSED='full_internal_gradient_tolerance_met'
LIMITS=('Same coherent path, geometry, and root; stopping precision only, not another move, rebase, or new window. '
        'Verified on the original finite six-electron three-site singlet CCSD/EOM chart with binary64 slack, not '
        'formally outward rounded. Gradient tolerance does not prove a zero gradient, a minimum, or relaxed emission.')
keys={'direction','center','radius','rhf_predictor','cc_predictor','rhf_response_defect','cc_response_defect'}
def digest(b):return sha256(b).hexdigest()
def code():
    d=files('molviz')
    r={k:digest(d.joinpath(k+'.py').read_bytes()) for k in
       ('eom_six_electron_sp_stationary_terminal','eom_six_electron_sp_compensated_point')}
    return tr.digest(dict(predecessor=coh.new_code(),files=r))
def finite_value(v):
    if type(v) is float and not math.isfinite(v):raise ValueError('Non-finite path value')
    if type(v) is list:
        for k in v:finite_value(k)
    if type(v) is dict:
        for k in v.values():finite_value(k)
def read(path,pin):
    need(type(pin) is str and sel.PAT.fullmatch(pin),'Supply exact coherent path SHA-256','E_INPUT')
    try:
        with Path(path).open('rb') as f:data=f.read(8*2**20+1)
        need(0<len(data)<=8*2**20 and digest(data)==pin,'Wrong size or exact coherent path digest','E_INPUT')
        def invalid(s):raise ValueError('Non-finite path constant: '+s)
        z=json.loads(data,object_pairs_hook=tr.old._pairs,parse_constant=invalid)
        finite_value(z)
        need(type(z) is dict,'Expected coherent path object','E_INPUT')
        return data,z
    except (ValueError,UnicodeError,TypeError,OSError,RecursionError):
        raise Error('E_INPUT','Cannot read an exact pinned coherent path JSON') from None

def admit(C,Z,cpin):
    try:
        R=Z['request']
        need(R==old.request(cpin,R['gradient_tolerance_hartree_per_bohr'],
             R['max_accepted_steps'],R['initial_trust_bohr']),'Changed original request, non-normalized tolerance or selection pin','E_INPUT')
        coh.verify(C,R,Z)
        need(Z['accepted_steps']>=1,'A terminal refinement requires a nonempty verified coherent path, not a newly selected point','E_INPUT')
        return Z['nodes'][-1]
    except (Error,KeyError,IndexError,TypeError,ValueError,RecursionError) as e:
        raise Error('E_INPUT','Coherent prefix is not admitted as the exact selected trajectory: '+str(e)) from None

def make_anchor(C,Z,A,cpin,zpin):
    S=Z['steps'][-1]
    return dict(selection_certificate_sha256=cpin,coherent_path_sha256=zpin,coherent_scientific_source_sha256=Z['stationary_source_sha256'],
        original_chart_sha256=C['original_chart_sha256'],original_root_rank=Z['original_root_rank'],
        ordered_atom_symbols=Z['ordered_atom_symbols'],charge=Z['charge'],accepted_steps=Z['accepted_steps'],
        final_geometry_bohr=A['geometry_bohr'],final_geometry_schema_sha256=tr.digest(A['geometry_bohr']),
        spin_projected_terminal_point_sha256=tr.digest(A['tight_point']),last_cell_sha256=tr.digest(S['rhf_ccsd_eom_cells'][-1]),
        last_whole_cell_membership=S['linked_landed'],inherited_armijo_margin_hartree=S['positive_strict_Armijo_margin_hartree'],
        inherited_whole_root_gap_lower_hartree=S['whole_root_gap_hartree'],
        old_status=Z['stationary_gradient_status'],old_norm_interval=A['projected_norm_interval'],
        tolerance_hartree_per_bohr=Z['request']['gradient_tolerance_hartree_per_bohr'])

def decision(interval,tol):
    return PASSED if interval[1]<=tol else 'above_full_internal_gradient_tolerance' if interval[0]>tol else 'full_internal_gradient_enclosure_unresolved'

def compute(C,Z,cpin,zpin):
    A=admit(C,Z,cpin)
    B=coh.WholeCoherent(Z['ordered_atom_symbols'],Z['charge'],np.array(C['original_geometry_bohr']),Z['original_root_rank'])
    need(tr.chart(B)==Z['original_chart_sha256'] and tr.old._same(B.C0.tolist(),C['original_native_MO_frame']),
         'Reconstructed origin chart does not agree with pinned frame and root','E_INPUT')
    origin=tr.localize(B,np.array(C['original_geometry_bohr']),dict(rhf_state=[0.]*12,cc_state=[0.]*90))
    need(tr.old._same(origin,C['original_trajectory_landmark']),'Pinned original same-state electronic landmark does not reproduce','E_INPUT')
    S=Z['steps'][-1];x=np.array(A['geometry_bohr'])
    M=tr.model(B,x,x,A['point']);P=M.cell(0.,0.)
    need(P is not None,'No independent exact-geometry terminal localization','E_NOCONV')
    Q,_=tight(M,P)
    p,q=tr.compact(P),tr.compact(Q)
    need(tr.old._same(p,A['point']) and tr.old._same(q,A['tight_point']),
         'Fresh terminal state does not exactly reproduce the pinned RHF/CC/EOM point/ball','E_INPUT')
    join=tr.membership(q,S['rhf_ccsd_eom_cells'][-1],1.)
    need(join==S['linked_landed'] and min(join.values())>0.,'Fresh terminal state did not attach to the full final chord','E_NOCONV')
    G=gradients(M,P,0.)
    need(tr.old._same(G,A['gradient']),'Recomputed terminal CCSD/EOM full Cartesian gradient differs','E_INPUT')
    _,U=tr.internal_basis(x)
    need(float(np.max(abs(U.T@U-np.eye(3))))<=1.e-12,'Terminal full internal orthonormal chart unresolved','E_NOCONV')
    test=Compensated(M,Q);V=[test.bound(u.reshape(3,3)) for u in U.T]
    D=tr.norm_bounds(V)
    # Intersection of two simultaneous norm enclosures at exactly the same state.
    I=[max(D[0],A['projected_norm_interval'][0]),min(D[1],A['projected_norm_interval'][1])]
    pin=make_anchor(C,Z,A,cpin,zpin)
    return dict(ok=True,schema=SCHEMA,policy=PROTO,limits=LIMITS,terminal_source_sha256=code(),provenance=pin,
        fresh_point=p,fresh_tight_point=q,fresh_gradient=G,adjoint_same_root_diagnostics=test.diag,
        compensated_internal_directions=V,compensated_norm_interval_hartree_per_bohr=D,
        final_norm_interval_hartree_per_bohr=I,status=decision(I,pin['tolerance_hartree_per_bohr']),
        no_new_geometry_move=True,root_reselected=False,certified_zero_gradient=False,certified_minimum=False,
        numeric_directional_arithmetic_pad=PAD)

def verify(C,Z,cpin,zpin,r):
    A=admit(C,Z,cpin)
    try:
        a=make_anchor(C,Z,A,cpin,zpin)
        need(r['ok'] is True and r['schema']==SCHEMA and r['policy']==PROTO and r['limits']==LIMITS
             and r['terminal_source_sha256']==code() and tr.old._same(r['provenance'],a)
             and r['no_new_geometry_move'] is True and r['root_reselected'] is False and r['certified_zero_gradient'] is False
             and r['certified_minimum'] is False and r['numeric_directional_arithmetic_pad']==PAD,
             'Invalid terminal proof version, same-state provenance, or unsupported claim')
        p,q=r['fresh_point'],r['fresh_tight_point']
        need(tr.old._same(p,A['point']) and tr.old._same(q,A['tight_point']) and tr.old._same(r['fresh_gradient'],A['gradient'])
             and tr.membership(q,Z['steps'][-1]['rhf_ccsd_eom_cells'][-1],1.)==a['last_whole_cell_membership'],
             'Terminal localized witness or Cartesian gradient is not the accepted one')
        _,U=tr.internal_basis(old.xyz(A));g=U.T@old.g(A).ravel()
        V=r['compensated_internal_directions']
        need(type(V) is list and len(V)==3,'All three independent internal directions required')
        for i,v in enumerate(V):
            need(set(v)==keys and v['direction']==U[:,i].tolist() and tr.old._number(v['center'])
                and tr.old._number(v['radius']) and v['radius']>PAD and abs(g[i]-v['center'])<v['radius'],
                'Compensated signed direction not valid for fresh same-state gradient')
            for n,d in ((12,'rhf'),(90,'cc')):
                f=v[d+'_response_defect']
                need(tr.old._list(v[d+'_predictor'],n) and set(f)=={'center','radius'}
                     and all(tr.old._list(f[k],n) for k in f) and min(f['radius'])>=PAD,
                     'Missing full directional response-defect boxes')
        k=r['adjoint_same_root_diagnostics']
        need(set(k)=={'biorthogonal_denominator_abs_lower','left_complement_radius_l2','right_complement_radius_l2',
                    'cc_adjoint_radius_l2','rhf_adjoint_radius_l2'} and all(tr.old._number(v) and 0<=v<1.e4 for v in k.values())
             and k['biorthogonal_denominator_abs_lower']>.12,'Unresolved same-root biorthogonal denominator')
        D=tr.norm_bounds(V)
        I=[max(D[0],a['old_norm_interval'][0]),min(D[1],a['old_norm_interval'][1])]
        need(D==r['compensated_norm_interval_hartree_per_bohr'] and I==r['final_norm_interval_hartree_per_bohr']
             and I[0]<=float(np.linalg.norm(g))<=I[1] and r['status']==decision(I,a['tolerance_hartree_per_bohr']),
             'Incorrect full gradient bound, source tolerance or terminal status')
        return r
    except (Error,ValueError,TypeError,KeyError,ArithmeticError,IndexError,RecursionError) as e:
        raise Error('E_COMPUTE','Invalid terminal refinement response: '+str(e)) from None

def worker(cp,zp,cpin,zpin,out):
    try:
        C=sel.load_certificate(cp,cpin);_,Z=read(zp,zpin)
        r=verify(C,Z,cpin,zpin,compute(C,Z,cpin,zpin))
    except ImportError:r=dict(ok=False,code='E_ENGINE_MISSING',message='Pinned terminal proof backend requires PySCF 2.15.1/NumPy/SciPy')
    except (Error,SparseCCError,SPError) as e:r=dict(ok=False,code=e.code,message=str(e))
    except (ValueError,ArithmeticError,RuntimeError,np.linalg.LinAlgError) as e:r=dict(ok=False,code='E_NOCONV',message='Compensated terminal-point enclosure did not close: '+str(e))
    Path(out).write_bytes(tr.old._canonical(r))
BOOT='import sys;sys.path.insert(0,sys.argv[1]);from molviz.eom_six_electron_sp_stationary_terminal import worker;worker(*sys.argv[2:])'
def run(certificate,path,*,certificate_sha256,path_sha256,pyscf_python=None,timeout=240):
    p=certificate_sha256;z=path_sha256
    C=sel.load_certificate(certificate,p);raw,Z=read(path,z);admit(C,Z,p)
    need(type(timeout) is int and 5<=timeout<=600,'Use a terminal proof timeout from 5 to 600 s','E_USAGE')
    back=sys.executable if pyscf_python is None else os.fspath(pyscf_python)
    need(os.path.isabs(back) and Path(back).is_file(),'Supply absolute pinned PySCF backend interpreter','E_ENGINE_MISSING')
    with TemporaryDirectory(prefix='molviz-coherent-terminal-') as tmp:
        cp,zp,o=[Path(tmp)/n for n in ('selection','path','result')]
        cp.write_bytes(tr.old._canonical(C));zp.write_bytes(raw)
        en=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',
                PYTHONDONTWRITEBYTECODE='1',TMPDIR=tmp,PYSCF_TMPDIR=tmp)
        base=Path(__file__).resolve().parents[1]
        try:
            pr=subprocess.run([back,'-I','-c',BOOT,str(base),str(cp),str(zp),p,z,str(o)],cwd=tmp,env=en,
                       stdin=subprocess.DEVNULL,capture_output=True,timeout=timeout)
        except subprocess.TimeoutExpired:raise Error('E_TIMEOUT','Terminal same-state refinement timed out without unchecked success') from None
        except (OSError,ValueError):raise Error('E_ENGINE_MISSING','Pinned terminal PySCF backend unavailable') from None
        need(pr.returncode==0 and o.is_file() and 0<o.stat().st_size<1*2**20,'Missing or invalid terminal worker receipt')
        try:r=json.loads(o.read_bytes(),object_pairs_hook=tr.old._pairs)
        except (ValueError,UnicodeError,RecursionError):raise Error('E_COMPUTE','Malformed terminal worker JSON') from None
    need(type(r) is dict and type(r.get('ok')) is bool,'Malformed terminal worker envelope')
    if not r['ok']:raise Error(r['code'],r['message'])
    return verify(C,Z,p,z,r)
