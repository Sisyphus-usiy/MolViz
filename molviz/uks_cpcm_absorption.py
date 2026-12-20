"""Isolated solute electric absorption sticks of the fixed-SWIG optical UKS/TDDFT model."""
from __future__ import annotations

import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

if not __package__:
    sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from molviz import uks_cpcm_dynamic_alpha as medium
from molviz.dynamic_alpha import _read,_json,_keys,_finite,_vector,_digest,ERR_CODES

INPUT="molviz.uks-cpcm-noneq-isolated-absorption-task/1"
OUTPUT="molviz.uks-cpcm-noneq-isolated-absorption-result/1"
MODEL="equilibrium-static semilocal UKS / fast-only fixed-SWIG C-PCM full spin-conserving TDHF absorption sticks"
MIN_GAP=2e-4
MIN_ENERGY=1e-4
DARK_NORM=1e-9
UHFAlphaError,require,counts=medium.UHFAlphaError,medium.require,medium.counts
FIELDS=(*medium._FIN,*medium._CAV,"epsilon_static","epsilon_optical")

def alpha_task(t):
    return dict(schema=medium.INPUT,photon_energies_hartree=[0.],**{k:t[k] for k in FIELDS})

def normalize(t):
    require(_keys(t,("schema",*FIELDS,"roots")) and t["schema"]==INPUT,
            "expected explicit fixed-cavity optical model and isolated UKS/TDDFT root ordinals", "E_USAGE")
    try:
        a=medium.normalize(alpha_task(t))
    except UHFAlphaError as exc:
        raise UHFAlphaError(exc.code,str(exc).replace("C-PCM UHF","C-PCM UKS")) from None
    n=counts(a)[-1];r=t["roots"]
    require(type(r) is list and 1<=len(r)<=6 and all(type(k) is int and 1<=k<=min(12,n) for k in r)
            and r==sorted(set(r)), "need 1–6 increasing distinct one-based ordinals within the first 12 finite-space positive modes",
            "E_USAGE")
    return dict(schema=INPUT,roots=r,**{k:a[k] for k in FIELDS})

def header(t):
    return dict(schema=OUTPUT,task_sha256=_digest(t),method=MODEL,
        epsilon_static=t["epsilon_static"],epsilon_optical=t["epsilon_optical"],
        xc=t["xc"], grid=t["grid"],
        spin_xc_kernel="explicit semilocal full density and, for PBE, three Cartesian spin-density-gradient derivatives; no exact exchange",
        reference_convention="slow apparent charges frozen at equilibrium-static ground state; optical PCM contributes only the fast linear induced reaction field",
        field_coupling=medium.FIELD,gauge="solute electronic electric length gauge",
        observable="selected isolated undamped discrete solute absorption sticks; no broadening, nuclear, apparent-charge dipole or external-medium field",
        units="energies in hartree; dipoles in e a0; oscillator strengths dimensionless",
        ordinal="one-based complete ascending positive spin-conserving finite-basis poles (dark modes count)",
        pair_order="alpha before beta; virtual-major occupied-minor",
        phase="largest magnitude component of X nonnegative; dyad/f only phase invariant",
        minimum_individual_gap_ha=MIN_GAP,minimum_positive_pole_ha=MIN_ENERGY,
        numerically_dark_dipole_norm_e_bohr=DARK_NORM)

def verify(t,o):
    h=header(t); out=("optical_reference", "pair_electronic_position_au","rpa_closure","projected_zero_to_subpole_checks","lines")
    require(_keys(o,(*h,*out)) and all(_json(o[k])==_json(v) for k,v in h.items()),
            "optical absorption task/method, gauge or reference metadata mismatch")
    base=medium.verify(alpha_task(t),o["optical_reference"]);d=base["rotations"];p=base["frequency_poles_ha"]
    require(p[0]>=MIN_ENERGY,"near-zero or nonpositive optical pole cannot qualify")
    r=o["rpa_closure"]
    keys=("right_max_residual","left_max_residual","positive_negative_pairing_error","biorthogonal_completeness_error",
          "positive_metric_orthonormality_error","negative_metric_orthonormality_error",
          "origin_shift_error","normalized_vs_squared_dipole_max")
    require(_keys(r,keys) and all(_finite(r[k]) and 0<=r[k]<=1e-8 for k in keys),
            "full biorthogonal RPA branch did not qualify")
    B=o["pair_electronic_position_au"]
    require(type(B) is list and len(B)==d and all(_vector(x,3) for x in B),"missing physical Cartesian dipole projection")
    C=o["projected_zero_to_subpole_checks"]
    near=lambda a,b:math.isclose(a,b,rel_tol=1e-9,abs_tol=8e-10)
    require(type(C) is list and len(C)==3,"missing doubled resolvent checks")
    for x,w in zip(C,(0.,.31*p[0],.63*p[0])):
        ks=("photon_energy_ha","pole_sum_vs_direct_error_au","linear_residual")
        require(_keys(x,ks) and _finite(x[ks[0]]) and near(x[ks[0]],w)
                and all(_finite(x[k]) and 0<=x[k]<=1e-8 for k in ks[1:]),"doubled electric pole-residue closure failed")
    L=o["lines"]; require(type(L) is list and len(L)==len(t["roots"]),"requested ordinal coverage mismatch")
    dot=lambda x,y:math.fsum(a*b for a,b in zip(x,y))
    for row,idx in zip(L,t["roots"]):
        k=idx-1
        keys=("root_index","energy_hartree","neighbor_gaps_ha","X","Y","left_X","left_Y","positive_rpa_norm",
              "transition_dipole_e_bohr","dipole_dyad_e2_bohr2","oscillator_strength_length","numerically_dark")
        require(_keys(row,keys) and type(row[keys[0]]) is int and row[keys[0]]==idx
                and _finite(row[keys[1]]) and near(row[keys[1]],p[k]),"uncertified optical root energy or ordering")
        gaps=[p[k]-p[k-1] if k else None,p[k+1]-p[k] if k+1<d else None]
        q=row[keys[2]];require(type(q) is list and len(q)==2 and all(a is None if b is None else
            _finite(a) and near(a,b) and b>=MIN_GAP for a,b in zip(q,gaps)),"individual root is not isolated")
        X,Y,LX,LY=[row[j] for j in keys[3:7]]; norm=row[keys[7]]
        require(all(_vector(v,d) for v in (X,Y,LX,LY)) and _finite(norm) and near(norm,1.)
            and near(dot(X,X)-dot(Y,Y),1.) and LX==X and LY==[-x for x in Y]
            and X[max(range(d),key=lambda i:abs(X[i]))]>=0,"invalid positive right mode or signed left metric dual")
        dip=row[keys[8]];dy=row[keys[9]];fs=row[keys[10]]
        require(_vector(dip,3) and type(dy) is list and len(dy)==3 and all(_vector(y,3) for y in dy)
            and _finite(fs) and fs>=0 and near(fs,2/3*p[k]*dot(dip,dip))
            and type(row[keys[11]]) is bool and row[keys[11]]==(math.sqrt(dot(dip,dip))<=DARK_NORM),"bad optical dipole units or intensity")
        for i in range(3):
            require(near(dip[i],-math.fsum((x+y)*b[i] for x,y,b in zip(X,Y,B)))
                and abs(abs(dip[i])-abs(base["mode_dipole_projections"][k][i]/math.sqrt(p[k])))<=1e-8,
                "signed optical transition dipole does not close")
            for j in range(3):
                require(near(dy[i][j],dip[i]*dip[j]) 
                    and near(dy[i][j],(base["mode_dipole_projections"][k][i]*
                                       base["mode_dipole_projections"][k][j])/p[k]),
                    "wrong phase-invariant electric dipole dyad")
    for i,u in enumerate(L):
        for j,v in enumerate(L):
            require(near(dot(u["left_X"],v["X"])+dot(u["left_Y"],v["Y"]),float(i==j))
                and near(dot(u["X"],v["Y"])-dot(u["Y"],v["X"]),0.),"selected optical eigenmodes not biorthogonal")
    return o

def solve(t):
    import numpy as np
    from scipy import linalg
    base,blocks=medium.solve(alpha_task(t),_return_stable_mode_primitives=True)
    Mp,Mm,P,Pi,V,B,origin=blocks
    p=np.array(base["frequency_poles_ha"]);d=len(p)
    require(p[0]>=MIN_ENERGY,"first optical mode too soft for certified lines","E_NOCONV")
    for j in t["roots"]:
        k=j-1;gaps=[p[k]-p[k-1] if k else None,p[k+1]-p[k] if k+1<d else None]
        require(all(x is None or x>=MIN_GAP for x in gaps),
                "optical root %d falls in a finite-space pole cluster; individual stick not defined by this route"%j,"E_NOCONV")
    u=(P@V)/np.sqrt(p);v=(Pi@V)*np.sqrt(p)
    X=(u+v)*.5;Y=(u-v)*.5
    xb=np.argmax(abs(X),axis=0);phase=np.where(X[xb,np.arange(d)]>=0,1.,-1.)
    X=X*phase;Y=Y*phase
    Z=np.block([[X,Y],[Y,X]])
    # If M+/M- positive, paired ± modes form a full RPA basis. Negative
    # mode rows use -eta, so all rows satisfy left_i right_j=delta_ij.
    metric=np.r_[np.ones(d),-np.ones(d)];left=metric[:,None]*(Z.T*metric)
    A=(Mp+Mm)*.5;C=(Mp-Mm)*.5
    R=np.block([[A,C],[-C,-A]]);freq=np.r_[p,-p]
    eye=np.eye(2*d);ma=lambda x:float(np.max(abs(x),initial=0.))
    mu=-(X+Y).T@B
    direct_check=dict(right_max_residual=ma(R@Z-Z*freq),
        left_max_residual=ma(left@R-freq[:,None]*left),
        positive_negative_pairing_error=ma(left[:d]@Z[:,d:]),
        biorthogonal_completeness_error=ma(Z@left-eye),
        positive_metric_orthonormality_error=ma(X.T@X-Y.T@Y-np.eye(d)),
        negative_metric_orthonormality_error=ma(left[d:]@Z[:,d:]-np.eye(d)),
        origin_shift_error=origin,
        normalized_vs_squared_dipole_max=ma(mu+phase[:,None]*np.array(base["mode_dipole_projections"])/np.sqrt(p)[:,None]))
    require(max(direct_check.values())<=1e-8,"optical RPA normalization, signed closure or origin invariant failed","E_NOCONV")
    proj=np.vstack((B,B));src=np.vstack((B,-B));checks=[]
    # Never ask the sound alpha route for a near-resonant frequency. These
    # generic drives compare the complete spectrum at strictly sub-pole w.
    for w in (0.,.31*p[0],.63*p[0]):
        matrix=R-w*eye;sol=linalg.solve(matrix,src)
        direct=proj.T@sol; spectral=2*mu.T@(mu*(p/((p-w)*(p+w)))[:,None])
        a=ma(direct-spectral);b=ma(matrix@sol-src)
        require(max(a,b)<=1e-8,"screened electric pole residues did not close against full driven system","E_NOCONV")
        checks.append(dict(photon_energy_ha=float(w),pole_sum_vs_direct_error_au=a,linear_residual=b))
    E=[]
    for j in t["roots"]:
        k=j-1;dip=mu[k];dy=np.outer(dip,dip);l=math.sqrt(math.fsum(float(x)**2 for x in dip))
        E.append(dict(root_index=j,energy_hartree=float(p[k]),
          neighbor_gaps_ha=[float(p[k]-p[k-1]) if k else None,float(p[k+1]-p[k]) if k+1<d else None],
          X=X[:,k].tolist(),Y=Y[:,k].tolist(),left_X=left[k,:d].tolist(),left_Y=left[k,d:].tolist(),
          positive_rpa_norm=float(left[k]@Z[:,k]),transition_dipole_e_bohr=dip.tolist(),
          dipole_dyad_e2_bohr2=dy.tolist(),oscillator_strength_length=float(2/3*p[k]*np.trace(dy)),
          numerically_dark=bool(l<=DARK_NORM)))
    return verify(t,dict(header(t),optical_reference=base,pair_electronic_position_au=B.tolist(),
        rpa_closure=direct_check,projected_zero_to_subpole_checks=checks,lines=E))


def worker(ipath, opath):
    try:
        value = solve(normalize(_read(ipath, 32*1024)))
        env = dict(ok=True, data=value)
    except UHFAlphaError as exc:
        env = dict(ok=False, error=dict(code=exc.code, message=str(exc)[:450]))
    except ImportError:
        env = dict(ok=False, error=dict(code="E_ENGINE_MISSING", message="pinned numerical CPU backend unavailable"))
    except (ValueError, OSError, ArithmeticError, RuntimeError, IndexError, TypeError, MemoryError) as exc:
        env = dict(ok=False, error=dict(code="E_COMPUTE", message=("UHF worker refused: "+type(exc).__name__)[:450]))
    Path(opath).write_bytes(_json(env))
    return 0 if env["ok"] else 1


def run(task, *, pyscf_python=None, timeout=120):
    from .standalone_backend import pyscf_executable
    require(sys.platform.startswith("linux") and _finite(timeout) and 1 <= timeout <= 180,
            "optical UKS/PCM absorption-sticks response is Linux CPU only, timeout 1–180 s", "E_USAGE")
    try:
        spec = normalize(_read(task, 32*1024) if isinstance(task, (str, os.PathLike)) else task)
    except UHFAlphaError:
        raise
    except (OSError, ValueError, TypeError, RecursionError) as exc:
        raise UHFAlphaError("E_INPUT", str(exc)[:450]) from None
    try:
        py = pyscf_executable(pyscf_python)
    except (OSError, TypeError, ValueError):
        raise UHFAlphaError("E_ENGINE_MISSING", "cannot execute selected PySCF backend") from None
    with tempfile.TemporaryDirectory(prefix="molviz-uks-cpcm-absorption-") as work:
        root = Path(work)
        inp, out, conf = (root/x for x in ("request.json", "result.json", "pyscf_config.py"))
        inp.write_bytes(_json(spec))
        conf.write_text("# stock PySCF", encoding="ascii")
        env = dict(PATH=os.environ.get("PATH", os.defpath), HOME=work, TMPDIR=work, PYSCF_TMPDIR=work,
                   PYSCF_CONFIG_FILE=str(conf), OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                   MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")
        try:
            p = subprocess.run([py, "-I", "-B", str(Path(__file__).resolve()), "--worker",
                                str(inp), str(out)], env=env, cwd=work, timeout=timeout,
                               stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except subprocess.TimeoutExpired:
            raise UHFAlphaError("E_TIMEOUT", "optical UKS/PCM absorption-sticks response worker timed out") from None
        except OSError:
            raise UHFAlphaError("E_ENGINE_MISSING", "cannot launch PySCF backend") from None
        try:
            r = _read(out, 384*1024, private=True)
            if p.returncode == 0 and _keys(r, ("ok", "data")) and r["ok"] is True:
                return verify(spec, r["data"])
            require(p.returncode == 1 and _keys(r, ("ok", "error")) and r["ok"] is False
                    and _keys(r["error"], ("code", "message")) and r["error"]["code"] in ERR_CODES
                    and type(r["error"]["message"]) is str and 0 < len(r["error"]["message"]) <= 450,
                    "uncommitted or malformed UHF result")
            raise UHFAlphaError(r["error"]["code"], r["error"]["message"])
        except UHFAlphaError:
            raise
        except (OSError, ValueError, TypeError, ArithmeticError, RecursionError, IndexError):
            raise UHFAlphaError("E_COMPUTE", "dynamic response receipt failed validation") from None


if __name__ == "__main__":
    if len(sys.argv) != 4 or sys.argv[1] != "--worker":
        raise SystemExit("use the molviz uks-cpcm-absorption command")
    raise SystemExit(worker(sys.argv[2], sys.argv[3]))
