"""Linux public authentic vertical optic attached to an exact 10e singlet path."""
import json,os,subprocess,sys
from pathlib import Path
from tempfile import TemporaryDirectory
from .eom_four_electron_segment import Error
from .cartesian_sp_integrals import SPError
from .sparse_four_electron_cc import SparseCCError
from .eom_ten_electron_sp_singlet_optics import old,need,load,calculate,compose

def worker(p,pin,i,o):
    try:
        v=json.loads(Path(i).read_bytes(),object_pairs_hook=old._pairs)
        _,A,t,indices=load(p,pin,v)
        r=calculate(A,t,indices,pin)
    except ImportError:r=dict(ok=False,code='E_ENGINE_MISSING',message='Exact vertical optical backend needs pinned PySCF 2.15.1')
    except (Error,SPError,SparseCCError) as e:r=dict(ok=False,code=e.code,message=str(e))
    except (ValueError,ArithmeticError,KeyError,TypeError,RuntimeError) as e:
        r=dict(ok=False,code='E_NOCONV',message='Same-root vertical optical calculation did not qualify: '+str(e))
    Path(o).write_bytes(old._canonical(r))
BOOT='import sys;sys.path.insert(0,sys.argv[1]);from molviz.sparse_ten_electron_sp_singlet_optical_public import worker;worker(*sys.argv[2:])'

def verify(A,t,indices,pin,r):
    try:
        need(type(r) is dict and r['ok'] is True and len(r['readouts'])==len(indices),'Wrong number of verified optical knot results','E_COMPUTE')
        B=compose(A,t,indices,pin,r['independently_regenerated_predecessor_CLI_pretty_sha256'],
            [z['native_contraction_evidence'] for z in r['readouts']])
        need(old._same(B,r),'Optical directions, signed invariant, source landmark or byte replay provenance were altered','E_COMPUTE')
    except (Error,KeyError,ValueError,TypeError,IndexError,ArithmeticError,RecursionError) as e:
        raise Error('E_COMPUTE','Malformed or mismatched pinned singlet optic receipt: '+str(e)) from None
    return B

def run(path,*,path_sha256,node_indices=None,pyscf_python=None,timeout=420):
    need(sys.platform.startswith('linux'),'Faithful optics on this guarded singlet branch is Linux-only','E_USAGE')
    raw,A,t,indices=load(path,path_sha256,node_indices)
    need(type(timeout) is int and 5<=timeout<=900,'Use 5–900 seconds for one complete validated prior path replay','E_USAGE')
    b=os.fspath(pyscf_python) if pyscf_python is not None else sys.executable
    need(os.path.isabs(b) and Path(b).is_file(),'Use an absolute pinned PySCF backend executable','E_ENGINE_MISSING')
    with TemporaryDirectory(prefix='molviz-ten-electron-pinned-singlet-optic-') as tmp:
        C,I,O=[Path(tmp)/k for k in ('receipt','indices','result')]
        C.write_bytes(raw);I.write_bytes(old._canonical(list(indices)))
        env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',
                 PYTHONDONTWRITEBYTECODE='1',TMPDIR=tmp,PYSCF_TMPDIR=tmp)
        try:w=subprocess.run([b,'-I','-c',BOOT,str(Path(__file__).resolve().parents[1]),str(C),path_sha256,str(I),str(O)],
                             cwd=tmp,env=env,stdin=subprocess.DEVNULL,capture_output=True,timeout=timeout)
        except subprocess.TimeoutExpired:raise Error('E_TIMEOUT','No optical readout before full previously accepted singlet-path replay deadline') from None
        except (OSError,ValueError):raise Error('E_ENGINE_MISSING','Pinned vertical optical executable unavailable') from None
        need(w.returncode==0 and O.is_file() and 0<O.stat().st_size<=2**21,'Native optics worker did not produce a bounded proof receipt','E_COMPUTE')
        try:r=json.loads(O.read_bytes(),object_pairs_hook=old._pairs)
        except (ValueError,UnicodeError,RecursionError):raise Error('E_COMPUTE','Cannot parse the numerical vertical optic receiver output') from None
        if type(r) is dict and set(r)=={'ok','code','message'} and r['ok'] is False and type(r['code']) is type(r['message']) is str:
            raise Error(r['code'],r['message'])
        return verify(A,t,indices,path_sha256,r)
