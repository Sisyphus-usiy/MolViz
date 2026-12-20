"""Fail-closed initial excitation window and authenticated selected p-AO restart."""
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
import numpy as np
from . import eom_six_electron_sp_trajectory as trajectory
from .eom_six_electron_sp_triatomic_model import SixSP
from .eom_six_electron_path_core import fock_eval
from .eom_four_electron_interval import B
from .eom_sparse_sp_affine import box_ao
from .sparse_six_electron_cc import solve
from .sparse_six_electron_trajectory import save_checkpoint
from .cartesian_sp_integrals import SPError
from .sparse_four_electron_cc import SparseCCError

old,Error=trajectory.old,trajectory.Error
INPUT='molviz.sparse-six-electron-sp-eom-window/1'
RESULT='molviz.sparse-six-electron-sp-eom-window-result/1'
SELECT='molviz.sparse-six-electron-sp-eom-selected-run/1'
CHECK='molviz.sparse-six-electron-sp-eom-selected-checkpoint/1'
WINDOW='initial_excitation_window_hartree'
POLICY='initial-hartree-window-two-strict-native-disk-containments/1'
FIELDS=(trajectory.public.SCHEMA-{'singlet_rank'})|{trajectory.TL,WINDOW}
PAT=re.compile(r'[0-9a-f]{64}\Z')
PAD=2.e-11
CAP=8*2**20
LIMITS=('Exact original energy-window selection only. The trajectory does not reselect a root, refit the original '
        'chart at a new geometry, or constrain later energies to the window. Caller-pinned digests bind trusted '
        'bytes but are not a signature. Same six-electron seven-Cartesian-AO model and all original interval gates.')

def need(x,reason,code='E_COMPUTE'):
    old._need(bool(x),reason,code)
digest=old._digest

def task(t):
    if isinstance(t,(str,os.PathLike)):
        try:t=old._read(t)
        except (OSError,UnicodeError,ValueError,RecursionError):raise Error('E_INPUT','Cannot decode strict p-AO initial window input') from None
    need(type(t) is dict and set(t)==FIELDS and t.get('schema')==INPUT and old._list(t[WINDOW],2),
      'Use the exact initial-window schema with explicitly named initial_excitation_window_hartree endpoints','E_USAGE')
    a,b=map(float,t[WINDOW])
    need(.015<=a<b<=20. and b-a>2.*PAD,'Use a nonzero ordered open initial excitation window in Hartree, between .015 and 20 Ha','E_USAGE')
    q=trajectory.task(dict({k:t[k] for k in FIELDS-{WINDOW,'schema'}},schema=trajectory.INPUT,singlet_rank=1))
    q.pop('singlet_rank')
    return dict(q,schema=INPUT,**{WINDOW:[a,b]})

def resolve_request(t,rank):
    return trajectory.task(dict({k:v for k,v in t.items() if k not in ('schema',WINDOW)},schema=trajectory.INPUT,singlet_rank=rank))

def sorted_native_spectrum(M):
    """Calculate actual native 90D excitation spectrum; never claim a full spectral enclosure."""
    from scipy.optimize import root
    from scipy.linalg import eigvals
    p=box_ao(M,M.raw(0.,0.),0.)
    need(p is not None,'Cannot enclose the stationary original p-AO metric','E_NOCONV')
    h,g=[B(u.m) for u in p]
    def f(x):
        a,b,*_=fock_eval(h,g,x);return a.m,b.m
    x=root(f,np.zeros(12),jac=True,tol=6.e-13).x
    F,J,A,G,Q=fock_eval(h,g,x)
    need(np.max(abs(F.m))<1.e-10,'Initial spectrum predictor failed native RHF stationarity','E_NOCONV')
    D=M.det;W,_=solve(D,D.hamiltonian(A.m,G.m))
    vals=eigvals(W.jac('eom'))
    v=vals[np.lexsort((vals.imag,vals.real))]
    imag=float(max(abs(v.imag)));lower=float(min(v.real))
    need(imag<=1.e-9 and lower>.015,
         'Existing all-root real/positive center gate refused: max |Im ω|=%.12g Ha, min Re ω=%.12g Ha; no crossing inferred'%(imag,lower),'E_NOCONV')
    return v.real.tolist(),x,W.t,imag

def contain(point,w):
    x=point['root_center'];r=point['root_radius'];R=point['root_exclusion_radius'];l,h=w
    return dict(small_disk_from_lower_window=float((x-r)-l-PAD),
                small_disk_from_upper_window=float(h-(x+r)-PAD),
                window_from_lower_exclusion=float(l-(x-R)-PAD),
                window_from_upper_exclusion=float((x+R)-h-PAD))

def calculate(t):
    x=trajectory.public.geometry(t)
    M=SixSP([a['symbol'] for a in t['atoms']],t['charge'],x,1)
    v,_,_,imag=sorted_native_spectrum(M);w=t[WINDOW];l,h=w
    eig=[(j+1,o) for j,o in enumerate(v) if l<o<h]
    need(len(eig)==1,'The numerical 90D initial spectrum has %d centers inside the requested open Hartree window; exactly one native target is required'%len(eig),'E_NOCONV')
    rank,nominal=eig[0]
    M.root=rank-1
    # Repeat the exact direction-independent original landmark that the
    # standard trajectory itself uses. Pin its complete accepted state,
    # not merely a nearby root center or an orbital gauge label.
    O=trajectory.localize(M,x,dict(rhf_state=[0.]*12,cc_state=[0.]*90))
    P=O['point']
    A=contain(P,w)
    need(min(A.values())>0. and abs(nominal-P['root_center'])+PAD<P['root_radius'],
         'Initial Hartree window cannot be bound between the entire small isolated-root disk and the interior of the larger exclusion disk','E_NOCONV')
    resolved=resolve_request(t,rank);C0=M.C0.tolist()
    return dict(ok=True,schema=RESULT,policy=POLICY,request=t,request_sha256=digest(t),resolved_task=resolved,
                resolved_task_sha256=digest(resolved),resolved_problem_sha256=digest(trajectory.problem(resolved)),
                original_chart_sha256=trajectory.chart(M),original_native_MO_frame=C0,original_MO_frame_sha256=digest(C0),
                original_geometry_bohr=x.tolist(),original_select_rank=rank,local_stationary_electronic_witness=P,
                original_trajectory_landmark=O,original_trajectory_landmark_sha256=digest(O),
                numerical_sorted_excitation_centers_hartree=v,center_maximum_imaginary_residual_hartree=imag,
                two_containment_margins_hartree=A,strict_numerical_containment_pad_hartree=PAD,
                unique_native_root_in_original_window=True,respect_window_only_at_initial_geometry=True,
                variance_note='The 90 numerical centers are not each certified; only the selected root is enclosed and uniquely counted here.',
                limits=LIMITS)

def validate(t,r,code='E_COMPUTE'):
    try:
        need(type(r) is dict and r['ok'] is True and r['schema']==RESULT and r['policy']==POLICY and r['limits']==LIMITS
          and old._same(t,r['request']) and r['request_sha256']==digest(t) and r['strict_numerical_containment_pad_hartree']==PAD
          and r['unique_native_root_in_original_window'] is True and r['respect_window_only_at_initial_geometry'] is True,
          'Initial excitation-window receipt does not bind the submitted problem or exact policy')
        w=t[WINDOW];rank=r['original_select_rank'];v=r['numerical_sorted_excitation_centers_hartree'];q=r['local_stationary_electronic_witness']
        F=r['original_native_MO_frame']
        need(old._list(v,90) and v==sorted(v) and min(v)>.015
          and 0.<=r['center_maximum_imaginary_residual_hartree']<=1.e-9 and type(rank) is int and 1<=rank<=90
          and [j+1 for j,p in enumerate(v) if w[0]<p<w[1]]==[rank]
          and abs(v[rank-1]-q['root_center'])+PAD<q['root_radius']
          and type(F) is list and len(F)==7 and all(old._list(a,7) for a in F)
          and r['original_MO_frame_sha256']==digest(F)
          and type(r['original_chart_sha256']) is str and PAT.fullmatch(r['original_chart_sha256']),
          'Invalid native target rank, numerical spectrum, geometry gauge or root enclosure')
        O=r['original_trajectory_landmark']
        trajectory.check_node(O)
        need(old._same(O['point'],q) and O['geometry_bohr']==r['original_geometry_bohr']
             and r['original_trajectory_landmark_sha256']==digest(O),
             'Selection receipt does not bind the exact original native stationary/CCSD/root landmark')
        m=contain(q,w)
        need(m==r['two_containment_margins_hartree'] and min(m.values())>0.,
             'Initial window lacks both strict native root-disk containments')
        z=resolve_request(t,rank)
        need(old._same(z,r['resolved_task']) and r['resolved_task_sha256']==digest(z)
          and r['resolved_problem_sha256']==digest(trajectory.problem(z))
          and r['original_geometry_bohr']==trajectory.public.geometry(z).tolist(),
          'Resolved trajectory task changes the window-selected problem')
        return r
    except (Error,TypeError,KeyError,IndexError,ValueError,ArithmeticError,RecursionError) as e:
        raise Error(code,'Invalid initial root-selection receipt: '+str(e)) from None

def _path(target):
    if target is None:return None
    try:p=Path(target);correct=p.parent.is_dir() and not os.path.lexists(p)
    except (OSError,ValueError,TypeError):correct=False
    need(correct,'Use a new output path in an existing directory, not an existing file or symlink','E_INPUT')
    return p

def read_pinned(path,pin,cap=CAP):
    need(type(pin) is str and PAT.fullmatch(pin),'An exact lowercase SHA-256 of the authorized canonical file bytes is required','E_INPUT')
    try:
        with open(path,'rb') as f:b=f.read(cap+1)
        if not 0<len(b)<=cap or hashlib.sha256(b).hexdigest()!=pin:raise ValueError('File bytes do not match the explicitly pinned digest')
        r=json.loads(b,object_pairs_hook=old._pairs)
        if old._canonical(r)!=b:raise ValueError('File is not the exact MolViz canonical JSON encoding')
    except (OSError,ValueError,TypeError,UnicodeError,RecursionError) as e:
        raise Error('E_INPUT','Cannot bind the selected-root file: '+str(e)) from None
    return r

def load_certificate(path,pin):
    r=read_pinned(path,pin,512*1024)
    try:return validate(task(r['request']),r,'E_INPUT')
    except (Error,KeyError,TypeError) as e:raise Error('E_INPUT','Invalid pinned selection certificate: '+str(e)) from None

def worker(inp,out):
    try:r=calculate(task(inp))
    except ImportError:r=dict(ok=False,code='E_ENGINE_MISSING',message='Pinned selection backend needs PySCF 2.15.1/NumPy/SciPy')
    except (Error,SPError,SparseCCError) as e:r=dict(ok=False,code=e.code,message=str(e))
    except (ValueError,ArithmeticError,RuntimeError,np.linalg.LinAlgError) as e:
        r=dict(ok=False,code='E_NOCONV',message='Initial selection electronic gate remains unverified: '+str(e))
    Path(out).write_bytes(old._canonical(r))
BOOT='import sys;sys.path.insert(0,sys.argv[1]);from molviz.eom_six_electron_sp_selection import worker;worker(*sys.argv[2:])'

def resolve(t,*,pyscf_python=None,timeout=150,certificate_out=None):
    t=task(t);out=_path(certificate_out)
    need(type(timeout) is int and 5<=timeout<=360,'Selection timeout must be 5–360 seconds','E_USAGE')
    back=os.fspath(pyscf_python) if pyscf_python is not None else sys.executable
    need(os.path.isabs(back) and Path(back).is_file(),'Use the absolute pinned backend interpreter','E_ENGINE_MISSING')
    base=Path(__file__).resolve().parents[1]
    with TemporaryDirectory(prefix='molviz-six-p-window-') as d:
        I,O=[Path(d)/n for n in ('input.json','result.json')];I.write_bytes(old._canonical(t))
        en=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',
             PYTHONDONTWRITEBYTECODE='1',TMPDIR=d,PYSCF_TMPDIR=d)
        try:p=subprocess.run([back,'-I','-c',BOOT,str(base),str(I),str(O)],cwd=d,env=en,stdin=subprocess.DEVNULL,
                              capture_output=True,timeout=timeout)
        except subprocess.TimeoutExpired:raise Error('E_TIMEOUT','Initial selection timed out; no certificate published') from None
        except (OSError,ValueError):raise Error('E_ENGINE_MISSING','Pinned backend unavailable') from None
        need(p.returncode==0 and O.is_file() and 0<O.stat().st_size<=512*1024,'Missing or excessive native selection result')
        try:r=json.loads(O.read_bytes(),object_pairs_hook=old._pairs)
        except (ValueError,UnicodeError,RecursionError):raise Error('E_COMPUTE','Invalid native selection result JSON') from None
    if not r.get('ok'):raise Error(r['code'],r['message'])
    r=validate(t,r)
    if out is not None:save_checkpoint(r,out)
    return r

def bind(c,r,pin,t,code='E_COMPUTE'):
    try:
        need(type(c) is dict and set(c)=={'schema','policy','selection_certificate_sha256','resolved_problem_sha256','inner_sha256','inner'}
          and c['schema']==CHECK and c['policy']==POLICY and c['selection_certificate_sha256']==pin
          and c['resolved_problem_sha256']==r['resolved_problem_sha256'],
          'Selected checkpoint and explicitly pinned original window receipt are not the same provenance')
        inner=trajectory.check_checkpoint(t,c['inner'],code)
        need(c['inner_sha256']==digest(inner) and inner['chart_sha256']==r['original_chart_sha256']
           and old._same(inner['initial_mo_frame'],r['original_native_MO_frame'])
           and inner['nodes'][0]['geometry_bohr']==r['original_geometry_bohr']
           and old._same(inner['nodes'][0],r['original_trajectory_landmark'])
           and digest(inner['nodes'][0])==r['original_trajectory_landmark_sha256'],
           'The same exact original native gauge and stationary RHF/CCSD/EOM landmark did not produce this trajectory')
        p0=inner['nodes'][0]['point']
        P=r['local_stationary_electronic_witness'];m=contain(P,r['request'][WINDOW])
        # At the one physical initial geometry, require the trajectory's
        # numerical target disk to fit inside the exact same unique outer
        # disk whose strict relation to the selected window is pinned.
        need(abs(p0['root_center']-P['root_center'])+p0['root_radius']+PAD<P['root_exclusion_radius']
           and min(m.values())>0.,'Trajectory initial localized root is not in the pinned initial exclusion disk')
        return inner
    except (KeyError,TypeError,ValueError,ArithmeticError,RecursionError,Error) as e:
        raise Error(code,'Invalid selected p-AO checkpoint: '+str(e)) from None

def selected_run(certificate,*,certificate_sha256,pyscf_python=None,timeout=600,accepted_step_limit=None,
                 checkpoint_in=None,checkpoint_sha256=None,checkpoint_out=None):
    R=load_certificate(certificate,certificate_sha256)
    t=R['resolved_task']
    if accepted_step_limit is not None:t=trajectory.task(dict(t,accepted_step_limit=accepted_step_limit))
    need((checkpoint_in is None)==(checkpoint_sha256 is None),'Exact selected checkpoint path and its own external byte pin are required together','E_INPUT')
    out=_path(checkpoint_out)
    prior=None
    if checkpoint_in is not None:
        E=read_pinned(checkpoint_in,checkpoint_sha256);prior=bind(E,R,certificate_sha256,t,'E_INPUT')
    # Pass original resolved rank and problem unchanged, never call selection
    # again after resolution. The normal trajectory checks its real electronic
    # C0 and re-localizes the prior accepted endpoint in that same chart.
    if prior is None:
        v=trajectory.run(t,pyscf_python=pyscf_python,timeout=timeout)
    else:
        with TemporaryDirectory(prefix='molviz-six-p-selected-') as d:
            f=Path(d)/'native-inner.json';f.write_bytes(old._canonical(prior))
            v=trajectory.run(t,pyscf_python=pyscf_python,timeout=timeout,checkpoint_in=f,checkpoint_sha256=digest(prior))
    w=dict(schema=CHECK,policy=POLICY,selection_certificate_sha256=certificate_sha256,
           resolved_problem_sha256=R['resolved_problem_sha256'],inner_sha256=v['checkpoint_sha256'],inner=v['checkpoint'])
    bind(w,R,certificate_sha256,t)
    if out is not None:save_checkpoint(w,out)
    return dict(ok=True,schema=SELECT,policy=POLICY,selection_certificate_sha256=certificate_sha256,
                original_chart_sha256=R['original_chart_sha256'],initial_excitation_window_hartree=R['request'][WINDOW],
                initial_selected_singlet_rank=R['original_select_rank'],trajectory=v,status=v['status'],
                accepted_steps=v['accepted_steps'],restart_prefix_steps=v['restart_prefix_steps'],
                checkpoint_sha256=digest(w),initial_selection_recomputed_on_restart=False,limits=LIMITS)
