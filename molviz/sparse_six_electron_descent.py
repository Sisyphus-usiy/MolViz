"""One guarded nuclear descent step in the noncollinear six-electron s-only model."""
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import numpy as np
from . import sparse_six_electron_nuclear as N
from . import sparse_six_electron_public as F
from .eom_four_electron_descent import verify_chord, path_rows
from .eom_four_electron_segment import Error as SegmentError
from .eom_six_electron_path_core import Model, endpoint, SPAD
from .cartesian_sp_integrals import SPError

old,Error,need=N.old,N.Error,N.need
INPUT='molviz.sparse-six-electron-eom-descent/1'
RESULT='molviz.sparse-six-electron-eom-descent-result/1'
RADIUS='max_cartesian_atom_step_bohr'
ARM=1.e-4
MARGIN=2.e-9
LIMITS=('Noncollinear stable closed-shell six-electron / six H or He contracted STO-3G s orbitals; one isolated singlet EOM-EE-CCSD branch '
        'and at most one accepted Cartesian step. Not a geometry minimum, multidirectional robustness proof, multiplet or triplet result, '
        'full optimization, p-orbital workflow, experiment or Windows verification.')
ARITHMETIC=('Analytic interval inequalities on the whole chord evaluated with tracked binary64 slack; not outward-rounded formal '
            'arithmetic. Numerical stock samples are independent controls, not the reason for the whole-path bounds.')

def task(t):
    if isinstance(t,(str,os.PathLike)):
        try:t=old._read(t)
        except (OSError,UnicodeError,ValueError,RecursionError):
            raise Error('E_INPUT','Cannot decode exact six-electron nuclear descent input') from None
    need(type(t) is dict and set(t)==N.KEYS|{RADIUS} and t.get('schema')==INPUT,
         'Expected exact six-electron nuclear descent schema')
    u=N.task(dict({k:t[k] for k in N.KEYS},schema=N.INPUT))
    w=t[RADIUS]
    need(type(w) in (int,float) and .002<=w<=.006,'Six-electron Cartesian step cap must be between 0.002 and 0.006 bohr')
    return dict(u,schema=INPUT,max_cartesian_atom_step_bohr=float(w))

def geometry(x,y):
    """Exact affine distance minima and conservative cross-product angle bound."""
    d=y-x
    L=[];changes=[];areas=[]
    for i in range(6):
        for j in range(i):
            a=x[i]-x[j];b=d[i]-d[j]
            z=float(b@b)
            p=np.clip(-float(a@b)/z,0.,1.) if z>0. else 0.
            lo=float(np.linalg.norm(a+p*b))-1.e-11
            L.append(lo)
            changes.append(abs(float(np.linalg.norm(y[i]-y[j])-np.linalg.norm(a))))
            for k in range(j):
                c=x[k]-x[j];e=d[k]-d[j]
                area0=np.linalg.norm(np.cross(a,c))
                reduce=np.linalg.norm(np.cross(b,c)+np.cross(a,e))+np.linalg.norm(np.cross(b,e))+1.e-11
                aa=max(np.linalg.norm(a),np.linalg.norm(a+b))+1.e-11
                cc=max(np.linalg.norm(c),np.linalg.norm(c+e))+1.e-11
                areas.append(float((area0-reduce)/(aa*cc)))
    return min(L),max(changes),max(areas)

def bounds(x,key):
    a=x[key+'_center_hartree'];r=x[key+'_radius_hartree']
    return a-r,a+r

def contains(box,key,value):
    lo,hi=bounds(box,key)
    return lo<value<hi

def start_inclusion(A,seed):
    C=A['cell']
    return dict(rhf=float(A['x_radius']-max(abs(C['x']))-1.e-11),
        cc=float(A['t_radius']-max(abs(C['t']-seed['amplitudes_singlet_SD']))-1.e-11),
        eom=float(A['radius']-abs(A['center']-seed['singlet_root_hartree'])-1.e-11))

def calculate(t):
    start=N.task(dict({k:t[k] for k in N.KEYS},schema=N.INPUT))
    fixed=F.task(dict(start,schema=F.INPUT,fixed_mo_one_body_probe=None))
    seed=F.verify(fixed,F.calculate(fixed))
    grad=N.verify(start,N.calculate(start))
    x=N.coordinates(start);R,_=N.rigid_basis(x)
    f=np.array(grad['gradient_hartree_per_bohr'])
    z=(f.ravel()-R@(R.T@f.ravel())).reshape(x.shape)
    zn=float(np.linalg.norm(z))
    need(zn>1.e-6,'No resolvable internal direction of descent; a minimum has not been tested','E_NOCONV')
    drive=-z/np.max(np.linalg.norm(z,axis=1))
    rejected=[]
    for attempt,frac in enumerate((1.,.5,.25)):
        cap=t[RADIUS]*frac
        if cap<.002:break
        y=x+cap*drive
        d=y-x
        distances,change,sin_min=geometry(x,y)
        try:
            need(distances>.80 and change>.0005 and sin_min>.08,
                 'Exact affine chord is too close, too small in internal distances, or nearly collinear','E_NOCONV')
            C=Model([a['symbol'] for a in t['atoms']],t['charge'],x,y,t['singlet_rank'],seed)
            A=C.cell(0.,0.)
            need(A is not None,'No localized stable RHF/CCSD/EOM start interval','E_NOCONV')
            bind=start_inclusion(A,seed)
            need(min(bind.values())>0.,'Initial fixed stable numerical branch does not fall in the localized moving chart','E_NOCONV')
            E0=endpoint(C,0.,A,d)
            dlow,dhigh=bounds(E0,'directional')
            dot=float(np.sum(f*d))
            implicit=C.derivative(0.)['excited_total_derivative_hartree']
            need(dlow<dot<dhigh<0. and contains(E0,'energy',grad['excited_total_hartree'])
                and contains(E0,'energy',seed['excited_total_hartree']) and abs(implicit-dot)<3.e-8,
                'Enclosed initial signed slope, local total energy and Cartesian adjoint are not the same descending branch','E_NOCONV')
            visited,cells,links=C.whole(max_cells=255)
            Z=C.cell(1.,1.)
            E1=endpoint(C,1.,Z)
            margin=float(bounds(E0,'energy')[0]+ARM*dlow-bounds(E1,'energy')[1])
            need(margin>MARGIN, 'Endpoint energy and slope bounds do not prove a strict Armijo decrease','E_NOCONV')
            final=C.derivative(1.)
            need(contains(E1,'energy',final['excited_total_hartree']),'Final independently evaluated point leaves its same-root range','E_NOCONV')
            rows=path_rows(cells)
            return dict(ok=True,schema=RESULT,request=t,request_sha256=old._digest(t),
                electron_count=6,cartesian_AO_dimension=6,determinant_dimension_ms0=400,singlet_SD_dimension=54,
                rigid_dimension=6,internal_dimension=12,excitation_exponential_degree=6,native_six_electron_truncated_CCSD=True,
                start_geometry_bohr=x.tolist(),landed_geometry_bohr=y.tolist(),displacement_bohr=d.tolist(),
                exact_start_gradient=grad,internal_projected_gradient_hartree_per_bohr=z.tolist(),
                projected_internal_gradient_norm=zn,attempt_index=attempt,step_fraction=frac,accepted_steps=1,
                rejected_prior_trials=rejected,max_atom_displacement_bohr=float(np.max(np.linalg.norm(d,axis=1))),
                whole_nuclear_distance_lower_bohr=distances,largest_end_pair_distance_change_bohr=change,
                whole_noncollinearity_witness_sine_lower=sin_min,
                initial_fixed_chart_coefficients=seed['rhf_mo_frame_coefficients'],
                initial_fixed_chart_amplitudes=seed['amplitudes_singlet_SD'],
                initial_fixed_chart_excitation_hartree=seed['singlet_root_hartree'],
                initial_numerical_anchor_inclusion_margins=bind,
                initial_energy_and_slope_enclosure=E0,landed_energy_enclosure=E1,
                landed_total_hartree=final['excited_total_hartree'],landed_excitation_hartree=final['excitation_hartree'],
                analytic_gradient_dot_chord_hartree=dot,separate_implicit_derivative_hartree=implicit,armijo_c=ARM,
                enclosed_armijo_margin_lower_hartree=margin,
                actual_center_excited_total_change_hartree=final['excited_total_hartree']-grad['excited_total_hartree'],
                path_cells_visited=visited,path_cells_accepted=len(cells),retained_shared_witnesses=links,rhf_ccsd_eom_cells=rows,
                whole_RHF_real_collinear_curvature_lower=float(min(a['real_collinear_orbital_hessian_min_lower'] for a in rows)),
                whole_RHF_imag_collinear_curvature_lower=float(min(a['imag_collinear_orbital_hessian_min_lower'] for a in rows)),
                whole_RHF_aufbau_gap_lower_hartree=float(min(a['aufbau_gap_lower_hartree'] for a in rows)),
                continuous_normalized_left_right_lower=float(min(a['normalized_left_right_lower'] for a in rows)),
                target_separation_lower_hartree=float(min(a['separated_by'] for a in rows)),
                limits=LIMITS,arithmetic=ARITHMETIC)
        except (Error,SegmentError,SPError) as e:
            if e.code not in ('E_NOCONV','E_USAGE'):raise
            rejected.append(dict(step_fraction=frac,message=str(e)))
    raise Error('E_NOCONV','No verified six-electron step within fixed trust; neither a crossing nor a minimum follows. '
                +(rejected[-1]['message'] if rejected else 'No admissible trial.'))

def verify(t,r):
    need(type(r) is dict and r.get('ok') is True and r.get('schema')==RESULT
         and old._same(r.get('request'),t) and r.get('request_sha256')==old._digest(t)
         and r['native_six_electron_truncated_CCSD'] is True
         and [r[k] for k in ('electron_count','cartesian_AO_dimension','determinant_dimension_ms0','singlet_SD_dimension',
                              'rigid_dimension','internal_dimension','excitation_exponential_degree','accepted_steps')]==[6,6,400,54,6,12,6,1],
         'Invalid six-electron descent receipt identity','E_COMPUTE')
    start=N.task(dict({k:t[k] for k in N.KEYS},schema=N.INPUT))
    grad=N.verify(start,r['exact_start_gradient'])
    x=N.coordinates(t);y=np.array(r['landed_geometry_bohr']);D=y-x
    R,_=N.rigid_basis(x)
    f=np.array(grad['gradient_hartree_per_bohr'])
    z=(f.ravel()-R@(R.T@f.ravel())).reshape(x.shape)
    j=r['attempt_index'];frac=r['step_fraction']
    cap=t[RADIUS]*frac
    check=x-cap*z/np.max(np.linalg.norm(z,axis=1))
    need(type(j) is int and 0<=j<=2 and frac==.5**j and cap>=.002 and
         len(r['rejected_prior_trials'])==j and [a['step_fraction'] for a in r['rejected_prior_trials']]==[.5**i for i in range(j)]
         and y.shape==D.shape==(6,3) and np.isfinite(y).all()
         and r['start_geometry_bohr']==x.tolist() and r['displacement_bohr']==D.tolist()
         and N.mx(check-y)<2.e-14 and N.mx(R.T@D.ravel())<2.e-14
         and N.mx(z-np.array(r['internal_projected_gradient_hartree_per_bohr']))<2.e-14
         and abs(r['projected_internal_gradient_norm']-float(np.linalg.norm(z)))<2.e-14
         and abs(r['max_atom_displacement_bohr']-np.max(np.linalg.norm(D,axis=1)))<2.e-14,
         'Landed displacement does not follow from the exact projected gradient and requested Bohr step','E_COMPUTE')
    L,C,S=geometry(x,y)
    need(L>.80 and C>.0005 and S>.08 and max(abs(L-r['whole_nuclear_distance_lower_bohr']),
         abs(C-r['largest_end_pair_distance_change_bohr']),abs(S-r['whole_noncollinearity_witness_sine_lower']))<2.e-14,
         'Invalid whole-chord nuclear geometry gate','E_COMPUTE')
    verify_chord(r)
    rows=r['rhf_ccsd_eom_cells']
    summaries={'target_separation_lower_hartree':'separated_by',
        'whole_RHF_real_collinear_curvature_lower':'real_collinear_orbital_hessian_min_lower',
        'whole_RHF_imag_collinear_curvature_lower':'imag_collinear_orbital_hessian_min_lower',
        'whole_RHF_aufbau_gap_lower_hartree':'aufbau_gap_lower_hartree',
        'continuous_normalized_left_right_lower':'normalized_left_right_lower'}
    A=r['retained_shared_witnesses'][0];Z=r['retained_shared_witnesses'][-1]
    E0,E1=r['initial_energy_and_slope_enclosure'],r['landed_energy_enclosure']
    slope=float(np.sum(f*D));dl,dh=bounds(E0,'directional')
    m=bounds(E0,'energy')[0]+ARM*dl-bounds(E1,'energy')[1]
    coeff=np.array(r['initial_fixed_chart_coefficients']);amp=np.array(r['initial_fixed_chart_amplitudes'])
    em=r['initial_fixed_chart_excitation_hartree']
    anchor={'rhf':A['rhf_radius']-max(abs(np.array(A['rhf_state'])))-1.e-11,
            'cc':A['cc_radius']-max(abs(np.array(A['cc_state'])-amp))-1.e-11,
            'eom':A['root_radius']-abs(A['root_center']-em)-1.e-11}
    need(r['limits']==LIMITS and r['arithmetic']==ARITHMETIC and
         r['path_cells_visited']==2*len(rows)-1<=255 and all(r[k]==min(a[v] for a in rows) for k,v in summaries.items())
         and all(len(a['rho_center'])==len(a['rho_slope'])==9 and len(a['amp_center'])==len(a['amp_slope'])==54 for a in rows)
         and r['whole_RHF_aufbau_gap_lower_hartree']>.015
         and coeff.shape==(6,6) and amp.shape==(54,) and np.isfinite(coeff).all() and np.isfinite(amp).all()
         and min(anchor.values())>0. and all(abs(anchor[k]-r['initial_numerical_anchor_inclusion_margins'][k])<2.e-14 for k in anchor)
         and dl<slope<dh<0. and abs(slope-r['analytic_gradient_dot_chord_hartree'])<2.e-14
         and abs(slope-r['separate_implicit_derivative_hartree'])<3.e-8
         and min(E0['energy_radius_hartree'],E0['directional_radius_hartree'],E1['energy_radius_hartree'])>SPAD
         and contains(E0,'energy',grad['excited_total_hartree']) and contains(E1,'energy',r['landed_total_hartree'])
         and abs(r['landed_excitation_hartree']-Z['root_center'])<Z['root_radius']
         and r['armijo_c']==ARM and m>MARGIN and m==r['enclosed_armijo_margin_lower_hartree']
         and r['actual_center_excited_total_change_hartree']==r['landed_total_hartree']-grad['excited_total_hartree'],
         'Invalid whole-path bounds, initialized root anchor, or strict incumbent/landed energy decrease','E_COMPUTE')
    return r

def worker(inp,out):
    try:r=calculate(task(inp))
    except ImportError:r=dict(ok=False,code='E_ENGINE_MISSING',message='Pinned six-electron path backend requires PySCF 2.15.1, NumPy and SciPy')
    except (Error,SegmentError,SPError) as e:r=dict(ok=False,code=e.code,message=str(e))
    except (ArithmeticError,ValueError,RuntimeError,np.linalg.LinAlgError) as e:
        r=dict(ok=False,code='E_NOCONV',message='Six-electron stationary/root verification did not close: '+str(e))
    Path(out).write_bytes(old._canonical(r))

BOOT='import sys;sys.path.insert(0,sys.argv[1]);from molviz.sparse_six_electron_descent import worker;worker(*sys.argv[2:])'

def run(t,*,pyscf_python=None,timeout=220):
    t=task(t)
    need(type(timeout) is int and 5<=timeout<=360,'Six-electron descent worker timeout must be 5–360 seconds')
    backend=os.fspath(pyscf_python) if pyscf_python is not None else sys.executable
    need(os.path.isabs(backend) and Path(backend).is_file(),'Use the absolute pinned backend Python executable','E_ENGINE_MISSING')
    base=Path(__file__).resolve().parents[1]
    with TemporaryDirectory(prefix='molviz-six-eom-path-') as tmp:
        inp,out=[Path(tmp)/p for p in ('input.json','result.json')]
        inp.write_bytes(old._canonical(t))
        env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',
                 PYTHONDONTWRITEBYTECODE='1',TMPDIR=tmp,PYSCF_TMPDIR=tmp)
        try:p=subprocess.run([backend,'-I','-c',BOOT,str(base),str(inp),str(out)],cwd=tmp,stdin=subprocess.DEVNULL,
                             env=env,capture_output=True,timeout=timeout)
        except subprocess.TimeoutExpired:raise Error('E_TIMEOUT','Six-electron descent worker exceeded its budget') from None
        except (OSError,ValueError):raise Error('E_ENGINE_MISSING','Pinned backend unavailable') from None
        need(p.returncode==0 and out.is_file() and 0<out.stat().st_size<=2**21,'Missing or excessive six-electron path receipt','E_COMPUTE')
        try:r=json.loads(out.read_bytes(),object_pairs_hook=old._pairs)
        except (ValueError,UnicodeError,RecursionError):raise Error('E_COMPUTE','Malformed six-electron path receipt') from None
    if not r.get('ok'):raise Error(r['code'],r['message'])
    try:return verify(t,r)
    except (SegmentError,KeyError,ValueError,TypeError,IndexError,ArithmeticError) as e:
        raise Error('E_COMPUTE','Incomplete or invalid six-electron path receipt: '+str(e)) from None
