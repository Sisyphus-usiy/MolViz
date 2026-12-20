"""Linux/Windows CPU complete-reference spin-free uncontracted tiny MR-CISD."""
from __future__ import annotations

from itertools import combinations,product
from math import comb,isfinite
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

if __package__:
    from .oniom_bridge import Error,_canonical,_digest,_equal,_number,_stop_job
else:
    sys.path.insert(0,str(Path(__file__).resolve().parent))
    from oniom_bridge import Error,_canonical,_digest,_equal,_number,_stop_job

INPUT="molviz.spinfree-mrcisd/1"
RESULT="molviz.spinfree-mrcisd-result/1"
PYSCF_VERSION="2.15.1"
MAX_REQUEST=100_000
MAX_RESPONSE=10*1024*1024
Z={"H":1,"Li":3,"Be":4}
ROOT_GAUGE="ascending_ritz_values_no_excited_state_root_tracking"


def _need(ok,msg,code="E_COMPUTE"):
    if not ok:
        raise Error(code,msg)


def _read(p,limit):
    def no(x):
        raise ValueError("invalid nonfinite spin-free MRCISD JSON number "+x)
    def floats(x):
        v=float(x)
        return v if isfinite(v) else no(x)
    def ints(x):
        if len(x)>30:raise ValueError("integer outside bounded spin-free MRCISD JSON")
        return int(x)
    def pairs(rows):
        q={}
        for k,v in rows:
            if k in q:raise ValueError("duplicate spin-free MRCISD JSON key "+k)
            q[k]=v
        return q
    with open(p,"rb") as o:
        b=o.read(limit+1)
    if len(b)>limit:raise ValueError("spin-free MRCISD JSON exceeds byte limit")
    return json.loads(b,object_pairs_hook=pairs,parse_constant=no,parse_float=floats,parse_int=ints)


def _task(t):
    return dict(atoms=[[o["symbol"],o["xyz_angstrom"]] for o in t["atoms"]],basis=t["basis"],
                cas_electrons=2,active_seed_one_based=t["active_rhf_orbitals_one_based"])


def _dims(t):
    symbols=[i["symbol"] for i in t["atoms"]]
    b=t["basis"]
    n=sum((1 if h=="H" else 5) if b=="STO-3G" else (2 if h=="H" else 9) for h in symbols)
    ne=sum(Z[s] for s in symbols)
    c=(ne-2)//2
    occ=ne//2
    return n,ne,c,occ


def normalize(t):
    import numpy as np
    keys={"schema","charge","multiplicity","atoms","basis","active_rhf_orbitals_one_based"}
    _need(type(t) is dict and set(t) in (keys,keys|{"root_count"}) and t.get("schema")==INPUT,
          "explicit molviz.spinfree-mrcisd/1 task required","E_USAGE")
    N=t.get("root_count",1)
    _need(type(t["charge"]) is int and type(t["multiplicity"]) is int and t["charge"]==0 and t["multiplicity"]==1
          and type(N) is int and 1<=N<=3 and t["basis"] in ("STO-3G","6-31G"),
          "neutral singlet CAS(2,2), 1–3 energy-ordered Ritz roots and conventional STO-3G or 6-31G only","E_USAGE")
    atoms=t["atoms"]
    _need(type(atoms) is list and 2<=len(atoms)<=6 and all(type(o) is dict and set(o)=={"symbol","xyz_angstrom"} and
          type(o["symbol"]) is str and o["symbol"] in Z and type(o["xyz_angstrom"]) is list and len(o["xyz_angstrom"])==3 and
          all(_number(x) and abs(x)<10 for x in o["xyz_angstrom"]) for o in atoms),
          "2–6 explicit real H/Li/Be atoms and finite angstrom coordinates required","E_USAGE")
    X=np.asarray([x["xyz_angstrom"] for x in atoms])
    _need(min(np.linalg.norm(X[i]-X[j]) for i,j in combinations(range(len(X)),2))>.5,
          "close/overlapping atoms outside validated domain","E_USAGE")
    n,ne,c,occ=_dims(t)
    _need(ne in (2,4,6) and 3<=n<=8 and occ<n and comb(n,occ)**2<=1225,
          "only 2/4/6 electrons, 3–8 spatial orbitals and at most 1225 Ms=0 determinants","E_USAGE")
    idx=t["active_rhf_orbitals_one_based"]
    _need(type(idx) is list and len(idx)==2 and all(type(k) is int and c<k<=n for k in idx) and idx[0]!=idx[1],
          "declare two distinct one-based active RHF seed labels above the actual inactive pairs","E_USAGE")
    return json.loads(_canonical(dict(t,root_count=N)))


def _shape(x,s):
    import numpy as np
    def outer(x,s):
        if not s:
            _need(_number(x),"nonfinite spin-free MRCISD witness")
            return x
        _need(type(x) is list and len(x)==s[0],"spin-free MRCISD witness shape mismatch")
        return [outer(q,s[1:]) for q in x]
    return np.asarray(outer(x,s),dtype=float).reshape(s)


def _raw_selection(n,c,occ):
    hi=((1<<n)-1)^((1<<(c+2))-1)
    lo=(1<<c)-1
    ss=[sum(1<<i for i in s) for s in combinations(range(n),occ)]
    dist={a:max(c-(a&lo).bit_count(),(a&hi).bit_count()) for a in ss}
    return {a|(b<<n) for a,b in product(ss,repeat=2) if dist[a]+dist[b]<=2}


def _raising(D,n):
    # Independent signed evaluation for a declared raw-spin leakage certificate:
    # sign = parity of occupied orbitals strictly between the moving endpoints.
    out={}
    for i in range(n):
        a,b=(1<<i),(1<<(i+n))
        if D&b and not D&a:
            number=(D&((b-1)^((a<<1)-1))).bit_count()
            out[D^a^b]=1-2*(number%2)
    return out


def _summary(t,w):
    import numpy as np
    fields={"analysis","ao_overlap","projected_cas_electronic","projected_singles_electronic",
            "projected_sd_electronic","first_order_reference_image_leakage"}
    _need(type(w) is dict and set(w)==fields,"incomplete fixed-orbital spin-free MRCISD receipt")
    u=w["analysis"]
    req={"request","reference","dimensions","space_construction","raw_determinant_union","state_energies",
         "MRCISD_minus_FCI_ground_energy_hartree","CASSCF_minus_MRCISD_ground_energy_hartree",
         "spin_raising_MRCISD_max_abs","sd_orthonormality_max_abs","residual_full_space_ground_hartree",
         "residual_inside_SD_space_ground_hartree","max_inherited_reference_projection_error"}
    _need(type(u) is dict and set(u)==req and u["request"]==_task(t),"spin-free native solver result does not bind the normalized physical model")
    n,ne,c,occ=_dims(t)
    r=u["reference"]
    rkeys={"orbital_solver_route","electrons","spatial_orbitals","inactive_pairs","converged","total_energy",
           "initial_RHF_energy","seed_active_min_overlap","seed_inactive_min_overlap","orbital_gradient_norm",
           "reference_spin_squared","nuclear_repulsion","CASSCF_MOs"}
    _need(type(r) is dict and set(r)==rkeys and r["converged"] is True and r["electrons"]==ne
          and r["spatial_orbitals"]==n and r["inactive_pairs"]==c
          and r["orbital_solver_route"] in ("conventional-one-step","conventional-one-step-then-native-newton-refinement"),
          "native real fixed orbital provenance mismatch")
    f=("total_energy","initial_RHF_energy","seed_active_min_overlap","seed_inactive_min_overlap",
       "orbital_gradient_norm","reference_spin_squared","nuclear_repulsion")
    _need(all(_number(r[x]) for x in f) and 0<=r["orbital_gradient_norm"]<3e-7 and abs(r["reference_spin_squared"])<1e-9
          and .72<r["seed_active_min_overlap"]<=1.+1e-10 and .72<r["seed_inactive_min_overlap"]<=1.+1e-10,
          "unresolved CASSCF electronic reference or lost active/inactive orbitals")
    S=_shape(w["ao_overlap"],(n,n));C=_shape(r["CASSCF_MOs"],(n,n))
    _need(np.max(abs(S-S.T))<1e-10 and np.linalg.eigvalsh(S).min()>1e-8 and np.max(abs(C.T@S@C-np.eye(n)))<1e-8,
          "invalid fixed real CASSCF MO AO-metric witness")
    # Pinned PySCF physical length constant; use the same angstrom-to-bohr conversion for nuclear repulsion only.
    pos=np.asarray([a["xyz_angstrom"] for a in t["atoms"]])/0.52917721092
    zz=[Z[a["symbol"]] for a in t["atoms"]]
    nr=sum(zz[i]*zz[j]/np.linalg.norm(pos[i]-pos[j]) for i,j in combinations(range(len(pos)),2))
    _need(abs(nr-r["nuclear_repulsion"])<1e-8,"native nuclear repulsion disagrees with declared geometry and charge")
    d=u["dimensions"]; dk=("ms0_determinants","singlet_CAS","singlet_MRCIS","singlet_MRCISD","full_singlet_FCI")
    _need(type(d) is dict and set(d)==set(dk) and all(type(d[i]) is int and d[i]>0 for i in dk)
          and d["ms0_determinants"]==comb(n,occ)**2 and d["full_singlet_FCI"]==comb(n,occ)**2-comb(n,occ-1)*comb(n,occ+1)
          and d["singlet_CAS"]==3 and 3<=d["singlet_MRCIS"]<=d["singlet_MRCISD"]<=d["full_singlet_FCI"],
          "integer singlet/Ritz dimension ledger differs from actual electron or orbital count")
    q=u["space_construction"]
    _need(type(q) is dict and set(q)=={"singles","doubles","reference_integer_kernel"} and q["reference_integer_kernel"] is True,
          "missing exact integer spin/rank provenance")
    for a,dim in (("singles",d["singlet_MRCIS"]),("doubles",d["singlet_MRCISD"])):
        s=q[a]
        _need(type(s) is dict and set(s)=={"nonzero_min_singular_value","discarded_max_singular_value",
              "preorthogonalization_columns","exact_integer_rank"} and all(_number(v) for v in s.values())
              and type(s["exact_integer_rank"]) is int and s["exact_integer_rank"]==dim
              and type(s["preorthogonalization_columns"]) is int and s["preorthogonalization_columns"]>=dim
              and s["nonzero_min_singular_value"]>1e-5 and 0<=s["discarded_max_singular_value"]<5e-10,
              "exact integer spin-free rank or numerical gap inconsistent")
    raw=u["raw_determinant_union"]
    canonical_D=_raw_selection(n,c,occ)
    needed={"raw_determinant_union_dimension","spin_squared_leakage_entries","spin_squared_leakage_max_abs","raw_not_full"}
    _need(type(raw) is dict and set(raw) in (needed,needed|{"exhibited_spin_leakage"})
          and raw["raw_determinant_union_dimension"]==len(canonical_D) and raw["raw_not_full"] is (len(canonical_D)<d["ms0_determinants"])
          and type(raw["spin_squared_leakage_entries"]) is int and raw["spin_squared_leakage_entries"]>=0
          and type(raw["spin_squared_leakage_max_abs"]) in (int,float)
          and raw["spin_squared_leakage_max_abs"]==(1. if raw["spin_squared_leakage_entries"] else 0.)
          and ("exhibited_spin_leakage" in raw)==(raw["spin_squared_leakage_entries"]>0),
          "raw determinant union enumeration/witness inconsistent")
    if raw["spin_squared_leakage_entries"]:
        x=raw["exhibited_spin_leakage"]
        ey={"inside_bits","outside_bits","inside_spatial_occupation","outside_spatial_occupation","s2_integer_element"}
        _need(type(x) is dict and set(x)==ey and all(type(x[i]) is int for i in ("inside_bits","outside_bits","s2_integer_element")),
              "raw spin exchange witness schema")
        p,b=x["inside_bits"],x["outside_bits"]
        mask=(1<<n)-1
        _need(p in canonical_D and b not in canonical_D and 0<=b<(1<<(2*n)) and
              (b&mask).bit_count()==occ and (b>>n).bit_count()==occ,"raw singlet counterexample did not leave the raw determinant span")
        A,B=_raising(p,n),_raising(b,n)
        inj=lambda k:[bool(k&(1<<i))+bool(k&(1<<(i+n))) for i in range(n)]
        _need(inj(p)==inj(b)==x["inside_spatial_occupation"]==x["outside_spatial_occupation"] and
              sum(A[j]*B[j] for j in set(A)&set(B))==x["s2_integer_element"] in (-1,1),
              "invalid exact signed raw determinant S² exchange")
    scalar=("spin_raising_MRCISD_max_abs","sd_orthonormality_max_abs","residual_full_space_ground_hartree",
            "residual_inside_SD_space_ground_hartree","max_inherited_reference_projection_error")
    _need(all(_number(u[x]) and 0<=u[x] for x in scalar)
          and max(u["spin_raising_MRCISD_max_abs"],u["sd_orthonormality_max_abs"])<1e-10
          and max(u["residual_inside_SD_space_ground_hartree"],u["max_inherited_reference_projection_error"])<5e-10
          and _number(w["first_order_reference_image_leakage"]) and 0<=w["first_order_reference_image_leakage"]<5e-10,
          "unresolved spin closure, orthogonality, CAS image, or spin-free projected eigenvalue residual")
    ener=u["state_energies"]
    stages=(("reference","singlet_CAS","projected_cas_electronic"),("singles","singlet_MRCIS","projected_singles_electronic"),
           ("sd","singlet_MRCISD","projected_sd_electronic"),("full_singlet","full_singlet_FCI",None))
    _need(type(ener) is dict and set(ener)=={k for k,_,_ in stages},"invalid variational Ritz stages")
    E={}
    nuc=r["nuclear_repulsion"]
    for k,dim,field in stages:
        wdim=d[dim]
        v=_shape(ener[k],(min(6,wdim),))
        _need(min(np.diff(v),default=0.)>=-1e-10,"energy-ordered stationary Ritz values expected")
        if field:
            M=_shape(w[field],(wdim,wdim))
            _need(np.max(abs(M-M.T))<1e-9 and np.max(abs(np.linalg.eigvalsh((M+M.T)*.5)[:len(v)]+nuc-v))<5e-9,
                  "reported energies do not diagonalize the actual raw projected CI Hamiltonian")
        E[k]=v
    pairs=(("reference","singles"),("singles","sd"),("sd","full_singlet"))
    for hi,lo in pairs:
        q=E[hi];p=E[lo]
        _need(np.min(q-p[:len(q)])>-5e-9,"finite-basis ordered Ritz variational nesting failed")
    ev=float(E["sd"][0]-E["full_singlet"][0]);shift=float(E["reference"][0]-E["sd"][0])
    _need(abs(float(E["reference"][0])-r["total_energy"])<5e-9 and
          _equal(ev,u["MRCISD_minus_FCI_ground_energy_hartree"]) and
          _equal(shift,u["CASSCF_minus_MRCISD_ground_energy_hartree"]),
          "ground electronic reference or finite-basis variational energy difference inconsistent")
    if ne==2:
        _need(d["singlet_MRCISD"]==d["full_singlet_FCI"] and np.max(abs(E["sd"]-E["full_singlet"]))<5e-9,
              "two-electron spin-free exact FCI limit failed")
    root=[dict(one_based_rank=i+1,CASSCF_fixed_orbitals_CASCI_hartree=float(E["reference"][i]),
               singly_excited_Ritz_hartree=float(E["singles"][i]),MRCISD_Ritz_hartree=float(E["sd"][i]),
               same_finite_basis_singlet_FCI_hartree=float(E["full_singlet"][i])) for i in range(t["root_count"])]
    return dict(orbital_source="stationary_closed_shell_CASSCF_2e_2o_ground_reference_frozen_during_CI",
        precise_space="complete_reference_singlet_span_of_spin_free_single_and_double_generator_products",
        root_convention=ROOT_GAUGE,roots=root,dimensions=d,represented_electrons=ne,
        all_electron_inactive_pairs_may_excite=True,fixed_orbital_shapes=True,exact_integer_spin_free_span=True,
        spin_raising_residual=u["spin_raising_MRCISD_max_abs"],MRCISD_total_ground_energy_hartree=float(E["sd"][0]),
        MRCISD_ground_energy_minus_same_basis_FCI_hartree=ev,
        finite_basis_variational_order_checked=True,two_electron_FCI_recovered=(ne==2),
        not_internally_contracted=True,no_Davidson_correction=True,no_gradients=True,
        no_size_consistency_claim=True,no_global_CASSCF_orbital_minimum_claim=True,linux_CPU_only=sys.platform.startswith("linux"))


def verify(t,b):
    t=normalize(t)
    _need(type(b) is dict and set(b)=={"ok","schema","request","request_sha256","pyscf_version","native","summary"}
          and b["ok"] is True and b["schema"]==RESULT and b["request"]==t and b["request_sha256"]==_digest(t)
          and b["pyscf_version"]==PYSCF_VERSION,"spin-free MRCISD receipt identity mismatch")
    _need(_equal(_summary(t,b["native"]),b["summary"]),"summary does not reconstruct spin-free variational energies and scope")
    return b


def _compute(t):
    import pyscf
    if __package__:
        from . import spinfree_mrcisd_kernel as K
    else:
        import spinfree_mrcisd_kernel as K
    _need(pyscf.__version__==PYSCF_VERSION,"requires PySCF "+PYSCF_VERSION,"E_ENGINE_MISSING")
    pyscf.lib.num_threads(1)
    try:
        outcome,q=K.run(_task(t))
    except K.ElectronicReferenceError as e:
        raise Error("E_NOCONV",str(e)) from e
    names=("ao_overlap","projected_cas_electronic","projected_singles_electronic","projected_sd_electronic")
    z={k:q[k].tolist() for k in names}
    z.update(first_order_reference_image_leakage=q["first_order_reference_image_leakage"],analysis=outcome)
    return dict(ok=True,schema=RESULT,request=t,request_sha256=_digest(t),pyscf_version=PYSCF_VERSION,native=z,summary=_summary(t,z))


def _worker(inp,out):
    try:
        r=_compute(normalize(_read(inp,MAX_REQUEST)))
    except Error as e:
        r=dict(ok=False,error=dict(code=e.code,message=str(e)[:750]))
    except ImportError:
        r=dict(ok=False,error=dict(code="E_ENGINE_MISSING",message="selected worker lacks pinned PySCF/SciPy dependencies"))
    except Exception as e:
        r=dict(ok=False,error=dict(code="E_COMPUTE",message=(type(e).__name__+": "+str(e))[:750]))
    o=Path(out); p=o.with_suffix(".partial")
    p.write_bytes(_canonical(r));p.replace(o)
    return int(not r["ok"])


def run(task,*,pyscf_python=None,timeout=120):
    _need(sys.platform.startswith(("linux", "win")) and _number(timeout) and 1<=timeout<=240,
          "spin-free MRCISD available on Linux/Windows CPU with 1–240 s isolated worker limit","E_USAGE")
    try: t=normalize(_read(task,MAX_REQUEST) if isinstance(task,(str,os.PathLike)) else task)
    except Error: raise
    except (OSError,ValueError,TypeError,RecursionError) as e: raise Error("E_INPUT",str(e)) from e
    try:
        py=os.path.abspath(os.path.expanduser(os.fspath(pyscf_python or os.environ.get("MOLVIZ_PYSCF_PYTHON") or sys.executable)))
    except TypeError as e:
        raise Error("E_USAGE","invalid PySCF interpreter path") from e
    with tempfile.TemporaryDirectory(prefix="molviz-spinfree-mrcisd-") as here:
        i,o,c=(Path(here)/p for p in ("request.json","result.json","pyscf_config.py"))
        i.write_bytes(_canonical(t));c.write_text("# isolated pinned scientific worker\n")
        env=dict(os.environ,PYSCF_CONFIG_FILE=str(c),TMPDIR=here,PYSCF_TMPDIR=here,
                 OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1")
        try:
            p=subprocess.Popen([py,"-I","-B",str(Path(__file__).absolute()),"--worker",str(i),str(o)],
                               cwd=here,stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,
                               env=env,start_new_session=(os.name != "nt"))
        except OSError as e:
            raise Error("E_ENGINE_MISSING","could not execute standalone spin-free MRCISD worker") from e
        try:
            rc=p.wait(timeout=timeout)
        except subprocess.TimeoutExpired as e:
            _stop_job(p)
            raise Error("E_TIMEOUT","spin-free MRCISD did not return a complete receipt before timeout") from e
        except BaseException:
            _stop_job(p)
            raise
        try:
            b=_read(o,MAX_RESPONSE)
            _need(type(b) is dict and type(b.get("ok")) is bool and b["ok"] is (rc==0),
                  "spin-free MRCISD backend receipt status inconsistent")
            if b["ok"]:
                return verify(t,b)
            x=b["error"]
            _need(set(b)=={"ok","error"} and type(x) is dict and set(x)=={"code","message"} and
                  x["code"] in {"E_USAGE","E_NOCONV","E_ENGINE_MISSING","E_COMPUTE"} and type(x["message"]) is str,
                  "invalid spin-free MRCISD native error receipt")
            raise Error(x["code"],x["message"])
        except Error: raise
        except (OSError,TypeError,ValueError,KeyError,RecursionError) as e:
            raise Error("E_COMPUTE","malformed or incomplete spin-free MRCISD result: "+str(e)) from e


if __name__=="__main__":
    if len(sys.argv)!=4 or sys.argv[1]!="--worker":
        raise SystemExit("private spin-free MRCISD worker arguments required")
    raise SystemExit(_worker(sys.argv[2],sys.argv[3]))
