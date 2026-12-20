"""Opt-in tiny 4/6-electron fixed-ground-reference Dyall SC-NEVPT2."""
from __future__ import annotations

from itertools import combinations,product
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

if __package__:
    from . import spinfree_mrcisd as C
    from .oniom_bridge import Error,_canonical,_digest,_equal,_number,_stop_job
else:
    sys.path.insert(0,str(Path(__file__).resolve().parent))
    import spinfree_mrcisd as C
    from oniom_bridge import Error,_canonical,_digest,_equal,_number,_stop_job

INPUT="molviz.dyall-sc-nevpt2/1"
RESULT="molviz.dyall-sc-nevpt2-result/1"
VERSION="2.15.1"
NORM_ZERO=1e-14
DENOM_FLOOR=1e-6
MAX_OUT=12*1024*1024
CLASSES={(0,1):"Sr",(1,0):"Si",(2,2):"Sijrs",(2,1):"Sijr",
       (1,2):"Srsi",(0,2):"Srs",(2,0):"Sij",(1,1):"Sir"}


def _need(ok,text,code="E_COMPUTE"):
    if not ok:
        raise Error(code,text)


def normalize(t):
    keys={"schema","basis","atoms","charge","multiplicity","active_rhf_orbitals_one_based"}
    _need(type(t) is dict and set(t)==keys and t.get("schema")==INPUT,
          "requires an explicit molviz.dyall-sc-nevpt2/1 fixed ground-singlet request","E_USAGE")
    _need(t["basis"]=="STO-3G", "four/six-electron Dyall SC-NEVPT2 is qualified for STO-3G only", "E_USAGE")
    p=C.normalize(dict(t,schema=C.INPUT))
    n,ne,c,o=C._dims(p)
    _need(ne in (4,6) and c in (1,2),
          "four or six electrons with actual filled inactive pairs required; existing H2 option is unchanged","E_USAGE")
    return json.loads(_canonical(t))


def _signature(n,occ,c):
    strings=[sum(1<<i for i in q) for q in combinations(range(n),occ)]
    target={}
    forbidden=0
    for a,b in product(strings,repeat=2):
        def v(i):return bool(a&(1<<i))+bool(b&(1<<i))
        h=tuple(i+1 for i in range(c) for _ in range(2-v(i)))
        x=tuple(i+1 for i in range(c+2,n) for _ in range(v(i)))
        if not (h or x):
            continue
        k=(len(h),len(x))
        if k not in CLASSES:
            forbidden+=1
            continue
        ckey=CLASSES[k]
        d=target.setdefault(ckey,{})
        f=(h,x)
        d[f]=d.get(f,0)+1
    return target,forbidden


def _num_fields(d,fields):
    return type(d) is dict and all(k in d and _number(d[k]) for k in fields)


def _summary(t,b):
    import numpy as np
    _need(type(b) is dict and set(b)=={"reference","canonical_and_native","derivation","ao_overlap"},
          "incomplete SC-NEVPT2 exact ground reference and Dyall evidence")
    n,ne,c,occ=C._dims(t)
    r,q,v=(b[k] for k in ("reference","canonical_and_native","derivation"))
    need_r=("total_energy","initial_RHF_energy","orbital_gradient_norm","reference_spin_squared",
            "seed_active_min_overlap","seed_inactive_min_overlap","nuclear_repulsion")
    _need(_num_fields(r,need_r) and r["converged"] is True and (r["electrons"],r["inactive_pairs"],r["spatial_orbitals"])==(ne,c,n)
          and r["orbital_solver_route"] in ("conventional-one-step","conventional-one-step-then-native-newton-refinement")
          and abs(r["reference_spin_squared"])<1e-9 and 0<=r["orbital_gradient_norm"]<3e-7
          and .72<r["seed_active_min_overlap"]<=1.+1e-10 and .72<r["seed_inactive_min_overlap"]<=1.+1e-10,
          "native CASSCF reference is not a resolved fixed ground singlet with tracked active/inactive orbitals")
    O=C._shape(b["ao_overlap"],(n,n))
    M=C._shape(r["CASSCF_MOs"],(n,n)); Q=C._shape(q["orbitals"],(n,n)); y=C._shape(q["native_canonical_CI"],(2,2))
    eps=C._shape(q["orbital_energies_hartree"],(n,))
    u=M.T@O@Q
    blocks=np.array([0 if i<c else 1 if i<c+2 else 2 for i in range(n)])
    _need(np.max(abs(O-O.T))<1e-10 and np.linalg.eigvalsh(O).min()>1e-8 and
          max(np.max(abs(X.T@O@X-np.eye(n))) for X in (M,Q))<2e-8 and
          np.max(abs(u[blocks[:,None]!=blocks[None,:]]),initial=0)<2e-8 and
          abs(np.linalg.norm(y)-1.)<2e-9 and np.max(abs(y-y.T))<2e-9,
          "native semicanonicalization altered a tracked orbital block or the singlet CI gauge")
    for d in (eps[:c],eps[c+2:]):
        _need(np.min(np.diff(d),initial=0.)>=-1e-10,"native inactive/exterior energies are not semicanonically ordered")
    _need(_num_fields(q,("native_cas_energy_hartree","native_SC_NEVPT2_correction_hartree",
                          "canonicalization_active_state_and_blocks_defect","canonicalization_overlap"))
          and abs(q["native_cas_energy_hartree"]-r["total_energy"])<3e-9
          and abs(q["canonicalization_overlap"]-1.)<2e-8 and 0<=q["canonicalization_active_state_and_blocks_defect"]<2e-8,
          "native fixed canonical parent energy or retained state identity inconsistent")
    coords=np.asarray([a["xyz_angstrom"] for a in t["atoms"]])/0.52917721092
    charges=[C.Z[a["symbol"]] for a in t["atoms"]]
    nuc=sum(charges[i]*charges[j]/np.linalg.norm(coords[i]-coords[j]) for i,j in combinations(range(len(coords)),2))
    _need(abs(nuc-r["nuclear_repulsion"])<1e-8,"native nuclear repulsion does not match declared molecule")
    scal=("independent_total_hartree","independent_pseudocanonical_block_error","independent_dyall_on_cas_residual",
          "positive_dyall_floor_all_enumerated_perturber_patterns_hartree","summed_discarded_class_correction_absolute_upper_bound_hartree",
          "independent_explicit_numerical_forbidden_class_weight","dyall_external_class_block_offdiagonal",
          "CASSCF_fixed_electronic_energy_hartree","isolated_reference_gap_hartree","min_dyall_denominator_hartree")
    _need(_num_fields(v,scal) and v["all_contributions_nonpositive"] is True and
          v["isolated_reference_gap_hartree"]>1e-7 and
          abs(v["CASSCF_fixed_electronic_energy_hartree"]+nuc-r["total_energy"])<3e-9 and
          0<=v["independent_pseudocanonical_block_error"]<2e-9 and 0<=v["independent_dyall_on_cas_residual"]<2e-9 and
          0<=v["dyall_external_class_block_offdiagonal"]<1e-10 and 0<=v["independent_explicit_numerical_forbidden_class_weight"]<1e-20,
          "explicit CAS, semicanonical energy, forbidden-pattern weight or Dyall block closure does not pass")
    from math import fsum,comb
    _need(v["determinant_FCI_sector_dimension"]==comb(n,occ)**2<=1225,"unsupported explicit determinant dimension")
    labels,forbidden=_signature(n,occ,c)
    A,B,D=(v["independent_perturbers"],v["independent_classes"],q["actual_native_classes"])
    cs=set(CLASSES.values())
    _need(all(type(x) is dict and set(x)==cs for x in (A,B,D)),"eight exact SC-NEVPT2 classes required")
    rows=[];floors=[];active=[];discarded=[]
    mint={"holes_one_based","virtuals_one_based","active_electrons_at_target","determinants","norm_squared_hartree2",
         "dyall_block_min_denominator_hartree","rayleigh_denominator_hartree","correction_hartree",
         "centered_dyall_block","signed_projected_coupling_hartree"}
    for cls in sorted(cs):
        exact=labels.get(cls,{})
        _need(type(A[cls]) is list and len(A[cls])==len(exact),"incomplete external multi-orbital patterns under the fixed space")
        seen=set();norm=[];en=[];minimum=[]
        for p in A[cls]:
            _need(type(p) is dict and set(p)==mint and
                  all(type(p[y]) is list and all(type(j) is int for j in p[y]) for y in ("holes_one_based","virtuals_one_based")),
                  "incomplete signed Dyall block witness")
            h=tuple(p["holes_one_based"]);s=tuple(p["virtuals_one_based"]);k=(h,s)
            _need(k in exact and k not in seen and p["active_electrons_at_target"]==2+len(h)-len(s)
                  and p["determinants"]==exact[k],"duplicate/impossible SC-NEVPT2 orbital signature or electron count")
            seen.add(k);dim=exact[k]
            w=C._shape(p["signed_projected_coupling_hartree"],(dim,))
            G=C._shape(p["centered_dyall_block"],(dim,dim))
            _need(np.max(abs(G-G.T))<1e-10,"non-Hermitian SC-NEVPT2 denominator block")
            dmin=float(np.linalg.eigvalsh((G+G.T)*.5)[0])
            W=float(w@w)
            _need(dmin>DENOM_FLOOR and _equal(W,p["norm_squared_hartree2"]) and _equal(dmin,p["dyall_block_min_denominator_hartree"]),
                  "nonpositive/unresolved Dyall operator, or signed coupling norm disagreement")
            if W>NORM_ZERO:
                lam=float(w@G@w/W)
                _need(lam>=dmin-1e-10 and lam>DENOM_FLOOR and _equal(lam,p["rayleigh_denominator_hartree"]),
                      "unsafe/non-reproducible strongly contracted Dyall Rayleigh denominator")
                v0=-W/lam
                active.append(dmin);minimum.append(dmin)
            else:
                _need(p["rayleigh_denominator_hartree"] is None,"negligible perturber must not manufacture a denominator")
                discarded.append(W/dmin)
                v0=0.
            _need(_equal(v0,p["correction_hartree"]),"Dyall perturber energy must be signed negative norm/denominator")
            norm.append(W);en.append(v0);floors.append(dmin)
        r0=dict(norbital_patterns=len(exact),nonzero_perturbers=len(minimum),coupling_norm_squared_hartree2=fsum(norm),
                correction_hartree=fsum(en),min_active_block_denominator_hartree=min(minimum,default=None))
        _need(_equal(r0,B[cls]) and _num_fields(D[cls],("correction_hartree","coupling_norm_squared_hartree2"))
              and abs(D[cls]["correction_hartree"]-r0["correction_hartree"])<4e-9
              and abs(D[cls]["coupling_norm_squared_hartree2"]-r0["coupling_norm_squared_hartree2"])<4e-9,
              "native RDM and independently reconstructed Dyall class disagree")
        rows.append(dict(label=cls,**r0))
    _need(active and floors and _equal(min(active),v["min_dyall_denominator_hartree"]) and
          _equal(min(floors),v["positive_dyall_floor_all_enumerated_perturber_patterns_hartree"]) and
          _equal(fsum(discarded),v["summed_discarded_class_correction_absolute_upper_bound_hartree"]),
          "positive Dyall separation or omitted tiny-perturber correction bound inconsistent")
    e=fsum(x["correction_hartree"] for x in rows)
    _need(e<=0 and _equal(e,v["independent_total_hartree"]) and abs(e-q["native_SC_NEVPT2_correction_hartree"])<4e-9
          and abs(fsum(x["correction_hartree"] for x in D.values())-q["native_SC_NEVPT2_correction_hartree"])<2e-12,
          "native or reconstructed signed SC-NEVPT2 total disagrees with the eight class energies")
    return dict(dyall_SC_NEVPT2_fixed_ground_singlet=True,description="strongly_contracted_Dyall_perturbation_on_fixed_CASSCF_2e_2o_reference",
        active_electrons=2,active_orbitals=2,all_electrons=ne,inactive_pairs=c,external_orbitals=n-c-2,
        reference_CASSCF_total_energy_hartree=r["total_energy"],SC_NEVPT2_correction_hartree=e,
        corrected_total_energy_hartree=r["total_energy"]+e,native_correction_hartree=q["native_SC_NEVPT2_correction_hartree"],
        eight_orthogonal_external_classes=rows,positive_Dyall_floor_all_patterns_hartree=min(floors),
        discarded_small_norm_correction_bound_hartree=fsum(discarded),number_structurally_forbidden_outside_S_D=forbidden,
        fixed_after_CASSCF_no_orbital_reoptimization=True,no_gradients_or_excited_state_tracking=True,
        no_FCI_variational_bound_claim=True,no_CASPT2_or_Davidson_correction=True,linux_CPU_only=sys.platform.startswith("linux"))


def verify(t,b):
    t=normalize(t)
    _need(type(b) is dict and set(b)=={"ok","schema","request","request_sha256","pyscf_version","native","summary"}
          and b["ok"] is True and b["schema"]==RESULT and b["request"]==t and
          b["request_sha256"]==_digest(t) and b["pyscf_version"]==VERSION,
          "SC-NEVPT2 result not bound to declared CAS ground-state task and native version")
    _need(_equal(_summary(t,b["native"]),b["summary"]),"SC-NEVPT2 summary inconsistent with reconstructed Dyall class witnesses")
    return b


def _compute(t):
    import pyscf
    if __package__:
        from . import dyall_sc_nevpt2_kernel as K
        from . import spinfree_mrcisd_kernel as W
    else:
        import dyall_sc_nevpt2_kernel as K
        import spinfree_mrcisd_kernel as W
    _need(pyscf.__version__==VERSION,"requires PySCF "+VERSION,"E_ENGINE_MISSING")
    pyscf.lib.num_threads(1)
    try:
        n=K.compute(C._task(t))
    except W.ElectronicReferenceError as e:
        raise Error("E_NOCONV",str(e)) from e
    return dict(ok=True,schema=RESULT,request=t,request_sha256=_digest(t),pyscf_version=VERSION,native=n,summary=_summary(t,n))


def _worker(inp,out):
    try: b=_compute(normalize(C._read(inp,C.MAX_REQUEST)))
    except Error as e: b=dict(ok=False,error=dict(code=e.code,message=str(e)[:750]))
    except ImportError: b=dict(ok=False,error=dict(code="E_ENGINE_MISSING",message="isolated SC-NEVPT2 worker lacks the pinned scientific backend"))
    except Exception as e: b=dict(ok=False,error=dict(code="E_COMPUTE",message=(type(e).__name__+": "+str(e))[:750]))
    p=Path(out);q=p.with_suffix(".partial")
    q.write_bytes(_canonical(b));q.replace(p)
    return int(not b["ok"])


def run(task,*,pyscf_python=None,timeout=120):
    _need(sys.platform.startswith(("linux", "win")) and _number(timeout) and 1<=timeout<=240,
          "fixed ground-singlet SC-NEVPT2 available on Linux/Windows CPU with a 1–240 s worker limit","E_USAGE")
    try: t=normalize(C._read(task,C.MAX_REQUEST) if isinstance(task,(str,os.PathLike)) else task)
    except Error: raise
    except (OSError,ValueError,TypeError,RecursionError) as e: raise Error("E_INPUT",str(e)) from e
    try: py=os.path.abspath(os.path.expanduser(os.fspath(pyscf_python or os.environ.get("MOLVIZ_PYSCF_PYTHON") or sys.executable)))
    except TypeError as e: raise Error("E_USAGE","invalid PySCF Python interpreter path") from e
    with tempfile.TemporaryDirectory(prefix="molviz-dyall-sc-nevpt2-") as here:
        i,out,c=(Path(here)/n for n in ("input.json","result.json","pyscf_config.py"))
        i.write_bytes(_canonical(t));c.write_text("# isolated pinned scientific worker\n")
        e=dict(os.environ,OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",PYSCF_CONFIG_FILE=str(c),PYSCF_TMPDIR=here,TMPDIR=here)
        try:
            p=subprocess.Popen([py,"-I","-B",str(Path(__file__).absolute()),"--worker",str(i),str(out)],cwd=here,env=e,
                               stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,start_new_session=(os.name != "nt"))
        except OSError as e: raise Error("E_ENGINE_MISSING","could not execute the standalone Dyall SC-NEVPT2 worker") from e
        try:
            rc=p.wait(timeout=timeout)
        except subprocess.TimeoutExpired as e:
            _stop_job(p)
            raise Error("E_TIMEOUT","ground-singlet Dyall SC-NEVPT2 did not produce a complete receipt before worker timeout") from e
        except BaseException:
            _stop_job(p)
            raise
        try:
            b=C._read(out,MAX_OUT)
            _need(type(b) is dict and type(b.get("ok")) is bool and b["ok"] is (rc==0),
                  "invalid Dyall SC-NEVPT2 worker status")
            if b["ok"]: return verify(t,b)
            x=b["error"]
            _need(set(b)=={"ok","error"} and type(x) is dict and set(x)=={"code","message"} and
                  x["code"] in {"E_USAGE","E_NOCONV","E_COMPUTE","E_ENGINE_MISSING"} and type(x["message"]) is str,
                  "invalid Dyall SC-NEVPT2 error receipt")
            raise Error(x["code"],x["message"])
        except Error: raise
        except (OSError,TypeError,ValueError,KeyError,RecursionError) as e:
            raise Error("E_COMPUTE","missing or malformed Dyall SC-NEVPT2 result: "+str(e)) from e


if __name__=="__main__":
    if len(sys.argv)!=4 or sys.argv[1]!="--worker":
        raise SystemExit("private Dyall SC-NEVPT2 worker arguments required")
    raise SystemExit(_worker(sys.argv[2],sys.argv[3]))
