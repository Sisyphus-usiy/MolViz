"""Installed Linux CLI/SDK for compact Cartesian s/p AO tensors and signed segment bounds."""
import json,os,subprocess,sys
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from . import eom_cartesian as old
from .cartesian_sp_integrals import SPGaussian,SPError as Error,NAMES,PAD

INPUT='molviz.cartesian-sp-ao-integrals/1'
RESULT='molviz.cartesian-sp-ao-integrals-result/1'
Z={'H':1,'He':2,'Li':3,'Be':4}
KEYS={'schema','basis','atoms','ao_output_order','segment_direction_bohr','halfwidth','full_cartesian_first_derivatives'}

def need(ok,t,code='E_USAGE'):
    if not ok:raise Error(code,t)

def task(t):
    if isinstance(t,(str,os.PathLike)):
        try:t=old._read(t)
        except (OSError,UnicodeError,ValueError,RecursionError):raise Error('E_INPUT','Cannot decode strict Cartesian s/p input') from None
    need(sys.platform.startswith('linux') and type(t) is dict and set(t)==KEYS and t['schema']==INPUT and t['basis']=='STO-3G'
         and type(t['full_cartesian_first_derivatives']) is bool and old._number(t['halfwidth']) and 0.<=t['halfwidth']<=.25,
         'Expected Linux Cartesian s/p all-electron STO-3G input, normalized signed segment halfwidth 0–.25')
    A=t['atoms'];D=t['segment_direction_bohr'];O=t['ao_output_order']
    need(type(A) is list and 2<=len(A)<=4 and type(D) is list and len(D)==len(A)
         and all(old._list(u,3) and max(abs(x) for x in u)<=4. for u in D),
         'Supply 2–4 ordered atom coordinates and finite signed direction vectors in Bohr')
    need(O is None or (type(O) is list and 2<=len(O)<=9 and all(type(x) is int for x in O) and sorted(O)==list(range(len(O)))),
         'AO order must be null or one complete 0-based permutation')
    B=[]
    for a in A:
        need(type(a) is dict and set(a)=={'symbol','xyz_bohr'} and type(a['symbol']) is str and a['symbol'] in Z
             and old._list(a['xyz_bohr'],3) and max(abs(v) for v in a['xyz_bohr'])<50.,
             'Public scope supports explicit H/He/Li/Be and bounded three Cartesian numbers in Bohr')
        B.append(dict(symbol=a['symbol'],xyz_bohr=list(map(float,a['xyz_bohr']))))
    xyz=np.array([a['xyz_bohr'] for a in B]);ddd=np.array(D);w=float(t['halfwidth'])
    need(w*max(np.linalg.norm(ddd,axis=1))<=.20,'Segment half displacement must be ≤.20 Bohr per nucleus')
    n=sum(1 if a['symbol'] in ('H','He') else 5 for a in B)
    need(n<=9,'This small-molecule AO engine admits at most nine Cartesian basis functions')
    need(O is None or len(O)==n,'AO output permutation length must equal the actual AO dimension')
    for i in range(len(B)):
        for j in range(i):
            s=xyz[i]-xyz[j];v=ddd[i]-ddd[j]
            t0=float(np.clip(-s@v/max(1.e-60,v@v),-w,w))
            need(np.linalg.norm(s+t0*v)>.40,'Nuclei must stay separated on the entire symmetric segment')
    return dict(t,atoms=B,segment_direction_bohr=[list(map(float,d)) for d in D],halfwidth=w)

def calculate(t):
    import pyscf
    from pyscf import gto
    need(pyscf.__version__==old.PYSCF_VERSION,'Pinned 2.15.1 PySCF basis parser required','E_ENGINE_MISSING')
    X=np.array([v['xyz_bohr'] for v in t['atoms']]);D=np.array(t['segment_direction_bohr']);w=t['halfwidth'];O=t['ao_output_order']
    M=gto.M(atom=[(a['symbol'],a['xyz_bohr']) for a in t['atoms']],cart=True,unit='Bohr',basis='STO-3G',
            spin=sum(Z[a['symbol']] for a in t['atoms'])%2,verbose=0,symmetry=False,max_memory=256)
    # The parser supplies immutable basis parameters; none of M.intor or
    # PySCF's electronic-state solvers is called by this route.
    G=SPGaussian.from_mol(M)
    V=G.evaluate(X,D,w,O)
    dt=G.cartesian(X,O) if t['full_cartesian_first_derivatives'] else None
    arrays={}
    for k,q in V.items():
        a,b,c=q
        pad=PAD*(1.+abs(a)+w*abs(b))
        v=dict(value=a.tolist(),signed_path_derivative=b.tolist(),path_second_absolute_upper=c.tolist(),
               whole_segment_linear_remainder_upper=(.5*w*w*c+pad).tolist())
        if dt is not None:
            dn=np.einsum('ij,ij...->...',D,dt[k])
            need(np.max(abs(dn-b))<5.e-9,'Signed derivative does not agree with the full analytic Cartesian contraction','E_NOCONV')
            v['cartesian_first_derivative_atom_xyz_then_ao']=dt[k].tolist()
        arrays[k]=v
    H=np.asarray(arrays['kinetic']['value'])+np.asarray(arrays['nuclear_attraction']['value'])
    e=np.linalg.eigvalsh(np.asarray(arrays['overlap']['value']))
    need(min(e)>1.e-10 and np.isfinite(e).all(),'Ill-conditioned or nonpositive AO Gram matrix at chart origin','E_NOCONV')
    return dict(ok=True,schema=RESULT,request=t,request_sha256=old._digest(t),ao_order=G.ao_names(O),
                tensors=arrays,core_one_body_hartree=H.tolist(),center_min_overlap_eigenvalue=float(min(e)),
                two_electron_index_convention='chemist (pq|rs), Cartesian s / px / py / pz',
                segment_model='R_i(u)=start_i+u*d_i, −halfwidth≤u≤halfwidth; unsigned second bound with signed first coefficient',
                engine='Native McMurchie–Davidson Cartesian recurrences; PySCF 2.15.1 immutable basis parameters only',
                bounds_arithmetic='Real-arithmetic Hermite majorants and positive analytic Boys upper sums, evaluated in binary64 with explicit conservative padding; not outward-rounded interval arithmetic.',
                limits='AO primitive tensors only; neither SCF, CCSD/EOM, an electronic energy/gradient, nor general p-bearing path certification. No relativistic/ECP, higher angular shells or periodic support.')

def verify(t,r):
    need(type(r) is dict and r.get('ok') is True and r.get('schema')==RESULT and r.get('request')==t
         and r.get('request_sha256')==old._digest(t),'Returned Cartesian primitive record does not bind to the supplied task','E_COMPUTE')
    n=sum(1 if a['symbol'] in ('H','He') else 5 for a in t['atoms'])
    w=t['halfwidth'];E=r['ao_order'];P=t['ao_output_order'] or list(range(n))
    need(2<=n<=9 and len(E)==n and [b['basis_index'] for b in E]==P and set(r['tensors'])==set(NAMES)
           and r['center_min_overlap_eigenvalue']>1.e-10,'Wrong or unbound AO component order','E_COMPUTE')
    fields=('value','signed_path_derivative','path_second_absolute_upper','whole_segment_linear_remainder_upper')
    for k in NAMES:
        s=r['tensors'][k]
        A,B,C,D=[np.array(s[u]) for u in fields];m=4 if k==NAMES[-1] else 2
        need(all(p.shape==(n,)*m and np.isfinite(p).all() for p in (A,B,C,D)) and np.min(C)>=0.
             and np.array_equal(D,.5*w*w*C+PAD*(1.+abs(A)+w*abs(B))),
             'Inconsistent signed Cartesian tensor or segment remainder record','E_COMPUTE')
        for p in (A,B,C):
            need(np.array_equal(p,p.swapaxes(0,1)) and (m==2 or (
                 np.array_equal(p,p.swapaxes(2,3)) and np.array_equal(p,p.transpose(2,3,0,1)))),
                 'Missing real chemists-tensor index symmetry','E_COMPUTE')
        if t['full_cartesian_first_derivatives']:
            p=np.array(s['cartesian_first_derivative_atom_xyz_then_ao'])
            need(p.shape==(len(t['atoms']),3)+(n,)*m and np.isfinite(p).all()
                 and np.max(abs(np.einsum('ij,ij...->...',t['segment_direction_bohr'],p)-B))<5.e-9,
                 'Incomplete Cartesian gradient index shape or directional identity','E_COMPUTE')
        else:
            need('cartesian_first_derivative_atom_xyz_then_ao' not in s,'Unrequested derivative block','E_COMPUTE')
    H=np.array(r['tensors']['kinetic']['value'])+np.array(r['tensors']['nuclear_attraction']['value'])
    need(np.array_equal(H,np.array(r['core_one_body_hartree'])),'Core one-body tensor is not the sum of requested terms','E_COMPUTE')
    return r

def worker(inp,out):
    try:r=calculate(task(inp))
    except ImportError:r=dict(ok=False,code='E_ENGINE_MISSING',message='Pinned basis backend needs PySCF 2.15.1/NumPy/SciPy')
    except Error as e:r=dict(ok=False,code=e.code,message=str(e))
    except (ArithmeticError,ValueError,RuntimeError,np.linalg.LinAlgError) as e:
        r=dict(ok=False,code='E_NOCONV',message='Native Cartesian integral evaluation did not resolve: '+str(e))
    Path(out).write_text(json.dumps(r,allow_nan=False,separators=(',',':')),encoding='utf-8')

BOOT='import sys;sys.path.insert(0,sys.argv[1]);from molviz.cartesian_sp_integrals_public import worker;worker(*sys.argv[2:])'

def run(t,*,pyscf_python=None,timeout=180):
    t=task(t)
    need(type(timeout) is int and 5<=timeout<=300,'Cartesian s/p worker timeout must be 5–300 seconds')
    backend=os.fspath(pyscf_python) if pyscf_python is not None else sys.executable
    need(os.path.isabs(backend) and Path(backend).is_file(),'Supply an absolute pinned backend Python path','E_ENGINE_MISSING')
    base=Path(__file__).resolve().parents[1]
    with TemporaryDirectory(prefix='molviz-sp-ao-') as tmp:
        inp,out=[Path(tmp)/v for v in ('input.json','result.json')]
        inp.write_bytes(old._canonical(t))
        env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',
                 PYTHONDONTWRITEBYTECODE='1',TMPDIR=tmp,PYSCF_TMPDIR=tmp)
        try:W=subprocess.run([backend,'-I','-c',BOOT,str(base),str(inp),str(out)],cwd=tmp,env=env,
                             stdin=subprocess.DEVNULL,capture_output=True,timeout=timeout)
        except subprocess.TimeoutExpired:raise Error('E_TIMEOUT','No complete native Cartesian tensor record within worker timeout') from None
        except (OSError,ValueError):raise Error('E_ENGINE_MISSING','Pinned PySCF basis parser unavailable') from None
        need(W.returncode==0 and out.is_file() and out.stat().st_size<=2**24,'Native Cartesian tensor return missing or unbounded','E_COMPUTE')
        try:r=json.loads(out.read_text(encoding='utf-8'))
        except (UnicodeError,ValueError):raise Error('E_COMPUTE','Invalid Cartesian tensor result') from None
    if not r.get('ok'):raise Error(r['code'],r['message'])
    return verify(t,r)
