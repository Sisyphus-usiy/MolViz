"""Linux/Windows CPU molecular subtractive QM:QM single C-C bridge workflow, opt-in."""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile

if __package__:
    from . import oniom_bridge_analytic as K
else:
    sys.path.insert(0,str(Path(__file__).resolve().parent))
    import oniom_bridge_analytic as K

INPUT="molviz.qmqm-oniom-bridge/1"
RESULT="molviz.qmqm-oniom-bridge-result/1"
PYSCF_VERSION="2.15.1"
MAX_REQUEST=256*1024
MAX_REPORT=4*1024*1024
DEFAULT_SOLVER={"scf_max_cycles":120,"minimum_rhf_gap_hartree":.05}
DEFAULT_TIMEOUT=120
_ALLOWED_WORKER_CODES={"E_ENGINE_MISSING","E_NOCONV","E_COMPUTE","E_USAGE"}


class Error(ValueError):
    def __init__(self,code,message):
        super().__init__(message)
        self.code=code


def _need(ok,message,code="E_COMPUTE"):
    if not ok:
        raise Error(code,message)


def _number(x):
    return type(x) in (int,float) and abs(x)<1e8


def _canonical(x):
    return json.dumps(x,sort_keys=True,allow_nan=False,separators=(",",":"),ensure_ascii=True).encode("ascii")


def _digest(t):
    return hashlib.sha256(_canonical(t)).hexdigest()


def _read(path,limit):
    def pairs(rows):
        q={}
        for k,v in rows:
            if k in q:
                raise ValueError("duplicate JSON key "+k)
            q[k]=v
        return q
    def invalid(a):
        raise ValueError("invalid nonfinite JSON number "+a)
    def numeric(a):
        q=float(a)
        return q if math.isfinite(q) else invalid(a)
    def integer(a):
        if len(a)>30:
            raise ValueError("out-of-scope JSON integer")
        return int(a)
    with open(path,"rb") as f:
        raw=f.read(limit+1)
    if len(raw)>limit:
        raise ValueError("single-bridge ONIOM JSON exceeds the byte limit")
    return json.loads(raw,object_pairs_hook=pairs,parse_constant=invalid,parse_float=numeric,parse_int=integer)


def _pure(t):
    return {k:(K.REQUEST if k=="schema" else v) for k,v in t.items() if k!="solver"}


def normalize(t):
    _need(type(t) is dict and t.get("schema")==INPUT,
          "requires an explicit molviz.qmqm-oniom-bridge/1 request","E_USAGE")
    try:
        K.normalize(_pure(t))
    except (ValueError,TypeError,OverflowError) as e:
        raise Error("E_USAGE",str(e)) from e
    solver=t.get("solver",DEFAULT_SOLVER)
    _need(type(solver) is dict and set(solver)==set(DEFAULT_SOLVER)
          and type(solver["scf_max_cycles"]) is int and 1<=solver["scf_max_cycles"]<=120
          and _number(solver["minimum_rhf_gap_hartree"]) and .05<=solver["minimum_rhf_gap_hartree"]<=4.,
          "solver requires scf_max_cycles in 1–120 and minimum_rhf_gap_hartree in 0.05–4.0","E_USAGE")
    # Canonical native values only. A caller's dict is neither mutated nor
    # reused after issuing the exact-request digest.
    return json.loads(_canonical(dict(t,solver=solver)))


def _shape(v,s):
    import numpy as np
    def rec(a,d):
        if not d:
            _need(_number(a),"nonfinite or nonnumeric scalar in single-bridge ONIOM receipt")
            return a
        _need(type(a) is list and len(a)==d[0],"wrong array shape in single-bridge ONIOM receipt")
        return [rec(b,d[1:]) for b in a]
    return np.asarray(rec(v,s),dtype=float).reshape(s)


def _equal(a,b):
    if type(a) is float:
        return _number(b) and abs(a-b)<2e-11
    if type(a) is list:
        return type(b) is list and len(a)==len(b) and all(_equal(x,y) for x,y in zip(a,b))
    if type(a) is dict:
        return type(b) is dict and set(a)==set(b) and all(_equal(v,b[k]) for k,v in a.items())
    return type(a) is type(b) and a==b


def _approx_abs(x):
    return max(abs(x).flat,default=0.)


def _component(raw,sy,X,lv,solver):
    import numpy as np
    req={"energy","scf_energy","correlation","gradient","occupied_mos","basis","method","nao","electrons",
         "orbital_gradient_norm","rhf_gap_hartree","mp2_denominator_gap_hartree","internal_stability",
         "external_stability","dense_MP2_CPHF_response","scf_cycles","overlap_ao"}
    _need(type(raw) is dict and set(raw)==req,"incomplete native electronic component")
    tag,basis=lv
    split=basis=="6-31G"
    n=sum(((2 if s=="H" else 9) if split else (1 if s=="H" else 5)) for s in sy)
    ne=sum(K.ELEMENTS[s][0] for s in sy)
    no=ne//2
    _need(raw["method"]==tag and raw["basis"]==basis and type(raw["nao"]) is int and raw["nao"]==n
          and type(raw["electrons"]) is int and raw["electrons"]==ne and 0<no<n<=44
          and raw["internal_stability"] is True and raw["external_stability"] is True
          and type(raw["scf_cycles"]) is int and 1<=raw["scf_cycles"]<=solver["scf_max_cycles"],
          "native electronic reference does not match fixed basis/electron/stability domain")
    O=_shape(raw["overlap_ao"],(n,n)); Y=_shape(raw["occupied_mos"],(n,no))
    _need(_approx_abs(O-O.T)<1e-10 and np.linalg.eigvalsh(O)[0]>1e-8
          and _approx_abs(Y.T@O@Y-np.eye(no))<1e-8,"native occupied AO metric witness inconsistent")
    scal=("energy","scf_energy","correlation","orbital_gradient_norm","rhf_gap_hartree")
    _need(all(_number(raw[k]) for k in scal),"native electronic energy or stationarity metric has wrong type")
    E=raw["energy"];Ec=raw["correlation"];gap=raw["rhf_gap_hartree"]
    _need(abs(E-raw["scf_energy"]-Ec)<1e-10 and 0<=raw["orbital_gradient_norm"]<=1e-7
          and gap>solver["minimum_rhf_gap_hartree"],"native reference energy/scf/gap witness failed")
    c=raw["dense_MP2_CPHF_response"]
    if tag=="RHF":
        _need(Ec==0. and c==[] and raw["mp2_denominator_gap_hartree"] is None,
              "uncorrelated RHF component unexpectedly reports MP2 correlation or response")
    else:
        d=raw["mp2_denominator_gap_hartree"]
        _need(-5.<Ec<=1e-10 and _number(d) and d>.1 and abs(d-2*gap)<1e-12 and type(c) is list and len(c)==1,
              "conventional-unfrozen MP2 correlation or denominator witness failed")
        q=c[0]
        fields={"dimension","minimum_eigenvalue_hartree","condition","hermiticity_error",
                "matched_AO_potential_max_error","linear_residual"}
        _need(type(q) is dict and set(q)==fields and all(_number(v) for v in q.values())
              and type(q["dimension"]) is int and q["dimension"]==no*(n-no)<=400
              and q["minimum_eigenvalue_hartree"]>1e-5 and 1<=q["condition"]<=1e7
              and 0<=q["hermiticity_error"]<=2e-10 and 0<=q["matched_AO_potential_max_error"]<1e-9
              and 0<=q["linear_residual"]<1e-11,"native dense conventional MP2 response witness failed")
    g=_shape(raw["gradient"],X.shape)
    _need(_approx_abs(g.sum(axis=0))<2e-7 and _approx_abs(np.cross(X-X.mean(axis=0),g).sum(axis=0))<2e-7,
          "native raw force or torque closure failed")
    return E,g


def _summary(t,q):
    import numpy as np
    fields={"real_low","model_high","model_low","model_symbols","model_positions_bohr"}
    _need(type(q) is dict and set(q)==fields,"incomplete native three-energy analytic gradient receipt")
    R,sy,k,ms,a,b,p,hi=K.normalize(_pure(t))
    # Deliberately reconstruct the affine coordinate differently from the native worker.
    cap=R[a]+p*(R[b]-R[a])
    X=_shape(q["model_positions_bohr"],(len(ms),3))
    _need(q["model_symbols"]==list(ms) and _approx_abs(X-np.vstack((R[list(k)],cap)))<2e-13,
          "native capping sites, order, or proportional link disagree with the real bound request")
    Er,gr=_component(q["real_low"],sy,R,K.LOW,t["solver"])
    Em,gm=_component(q["model_low"],ms,X,K.LOW,t["solver"])
    Eh,gh=_component(q["model_high"],ms,X,hi,t["solver"])
    corr=Eh-Em
    delta=gh-gm
    # Independent front reconstruction of the request-specific Jacobian.
    J=np.zeros((len(ms),len(sy)))
    for x,j in enumerate(k):
        J[x,j]=1.
    J[-1,a]=1.-p
    J[-1,b]=p
    dr=J.T@delta
    net=gr+dr
    nm=float(_approx_abs(net.sum(axis=0)))
    tau=float(_approx_abs(np.cross(R-R.mean(axis=0),net).sum(axis=0)))
    _need(nm<4e-7 and tau<4e-7,"reconstructed real gradient violates raw rigid closure")
    if hi==K.LOW:
        _need(Eh==Em and np.array_equal(gh,gm),"equal model levels did not cancel exactly")
    return dict(requested_real_atom_count=len(sy),retained_atom_indices_zero_based=list(k),
        cut_carbon_indices_kept_then_exterior_zero_based=[a,b],
        fixed_proportional_link_hydrogen_bohr=cap.tolist(),fixed_link_proportion=p,
        total_energy_hartree=Er+corr,real_low_energy_hartree=Er,
        model_high_energy_hartree=Eh,model_low_energy_hartree=Em,
        subtractive_energy_correction_hartree=corr,whole_real_gradient_hartree_per_bohr=net.tolist(),
        whole_real_force_hartree_per_bohr=(-net).tolist(),
        subtractive_exterior_carbon_gradient_hartree_per_bohr=dr[b].tolist(),
        synthetic_cap_model_gradient_difference_hartree_per_bohr=delta[-1].tolist(),
        translation_gradient_defect_hartree_per_bohr=nm,rotation_gradient_defect_hartree=tau,
        analytic_nuclear_gradient=True,gas_phase_fixed_atom_partition=True,
        components="real_low_plus_model_high_minus_model_low",explicit_nonring_C_C_bridge_only=True,
        capping_hydrogen_is_not_a_real_force_row=True,no_mechanics_or_embedding=True,
        full_real_high_level_result=False,geometry_optimization_or_dynamics=False,linux_cpu_only=sys.platform.startswith("linux"))


def verify(t,b):
    t=normalize(t)
    _need(type(b) is dict and set(b)=={"ok","schema","request","request_sha256","pyscf_version","native","summary"}
          and b["ok"] is True and b["schema"]==RESULT and b["request"]==t and b["request_sha256"]==_digest(t)
          and b["pyscf_version"]==PYSCF_VERSION,"single-bridge ONIOM receipt not bound to task/version")
    _need(_equal(_summary(t,b["native"]),b["summary"]),
          "single-bridge ONIOM receipt does not reconstruct the three energies, cap pullback, or signed real force")
    return b


def _compute(t):
    import pyscf
    _need(pyscf.__version__==PYSCF_VERSION,"requires PySCF "+PYSCF_VERSION,"E_ENGINE_MISSING")
    pyscf.lib.num_threads(1)
    exact=K.evaluate(_pure(t),t["solver"])
    raw={k:exact[k] for k in ("real_low","model_high","model_low","model_symbols","model_positions_bohr")}
    sm=_summary(t,raw)
    target=(("total_energy_hartree","total_energy_hartree"),("whole_real_gradient_hartree_per_bohr","whole_real_gradient_ha_bohr"),
            ("whole_real_force_hartree_per_bohr","whole_real_force_ha_bohr"),
            ("subtractive_exterior_carbon_gradient_hartree_per_bohr","true_active_boundary_exterior_correction_ha_bohr"))
    _need(all(_equal(sm[a],exact[b]) for a,b in target),"independent request-derived and native link pullbacks disagree")
    return dict(ok=True,schema=RESULT,request=t,request_sha256=_digest(t),pyscf_version=PYSCF_VERSION,native=raw,summary=sm)


def _worker(inp,out):
    try:
        r=_compute(normalize(_read(inp,MAX_REQUEST)))
    except Error as e:
        r=dict(ok=False,error=dict(code=e.code,message=str(e)[:750]))
    except K.ScientificError as e:
        r=dict(ok=False,error=dict(code="E_NOCONV",message=str(e)[:750]))
    except ImportError:
        r=dict(ok=False,error=dict(code="E_ENGINE_MISSING",message="selected worker lacks pinned PySCF scientific dependencies"))
    except Exception as e:
        r=dict(ok=False,error=dict(code="E_COMPUTE",message=(type(e).__name__+": "+str(e))[:750]))
    p=Path(out)
    q=p.with_suffix(".part")
    q.write_bytes(_canonical(r))
    q.replace(p)
    return int(not r["ok"])


def _stop_job(p):
    if os.name == "nt":
        if p.poll() is None:
            p.kill()
        p.wait()
        return
    try:
        os.killpg(p.pid,signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        p.wait(timeout=.75)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(p.pid,signal.SIGKILL)
        except ProcessLookupError:
            pass
        p.wait()
    # Also reap descendants in a noncooperative worker group that lost its leader.
    try:
        os.killpg(p.pid,signal.SIGKILL)
    except ProcessLookupError:
        pass


def run(task,*,pyscf_python=None,timeout=DEFAULT_TIMEOUT):
    _need(sys.platform.startswith(("linux", "win")) and _number(timeout) and 1<=timeout<=240,
          "single-bridge ONIOM is available on Linux/Windows CPU with a 1–240 second worker timeout","E_USAGE")
    try:
        t=normalize(_read(task,MAX_REQUEST) if isinstance(task,(str,os.PathLike)) else task)
    except Error:
        raise
    except (TypeError,ValueError,OSError,RecursionError) as e:
        raise Error("E_INPUT",str(e)) from e
    try:
        py=os.path.abspath(os.path.expanduser(os.fspath(pyscf_python or os.environ.get("MOLVIZ_PYSCF_PYTHON") or sys.executable)))
    except TypeError as e:
        raise Error("E_USAGE","invalid PySCF interpreter path") from e
    with tempfile.TemporaryDirectory(prefix="molviz-qmqm-oniom-bridge-") as here:
        i,o,cfg=(Path(here)/n for n in ("task.json","result.json","pyscf_config.py"))
        i.write_bytes(_canonical(t))
        cfg.write_text("# isolated pinned worker settings\n",encoding="utf-8")
        env=dict(os.environ,OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",
                 PYSCF_CONFIG_FILE=str(cfg),PYSCF_TMPDIR=here,TMPDIR=here)
        try:
            p=subprocess.Popen([py,"-I","-B",str(Path(__file__).absolute()),"--worker",str(i),str(o)],
                               cwd=here,stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,
                               env=env,start_new_session=(os.name != "nt"))
        except OSError as e:
            raise Error("E_ENGINE_MISSING","could not execute the isolated PySCF worker") from e
        try:
            rc=p.wait(timeout=timeout)
        except subprocess.TimeoutExpired as e:
            _stop_job(p)
            raise Error("E_TIMEOUT","single-bridge ONIOM worker timed out without a complete receipt") from e
        except BaseException:
            _stop_job(p)
            raise
        try:
            b=_read(o,MAX_REPORT)
            _need(type(b) is dict and type(b.get("ok")) is bool and b["ok"] is (rc==0),
                  "invalid single-bridge ONIOM backend status")
            if b["ok"]:
                return verify(t,b)
            x=b["error"]
            _need(set(b)=={"ok","error"} and type(x) is dict and set(x)=={"code","message"}
                  and x["code"] in _ALLOWED_WORKER_CODES and type(x["message"]) is str,
                  "invalid single-bridge ONIOM backend error")
            raise Error(x["code"],x["message"])
        except Error:
            raise
        except (OSError,TypeError,ValueError,KeyError,RecursionError) as e:
            raise Error("E_COMPUTE","invalid single-bridge ONIOM backend receipt: "+str(e)) from e


if __name__=="__main__":
    if len(sys.argv)!=4 or sys.argv[1]!="--worker":
        raise SystemExit("internal isolated single-bridge ONIOM worker arguments required")
    raise SystemExit(_worker(sys.argv[2],sys.argv[3]))
