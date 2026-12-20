"""Observation-only FFT/XC mesh sweep over the verified periodic Gamma PBE API."""
from __future__ import annotations
import copy
import math
import os
import sys
import time

from . import pbc_sp

INPUT_SCHEMA = "molviz.pbc-pbe-mesh-sweep/1"
RESULT_SCHEMA = "molviz.pbc-pbe-mesh-sweep-result/1"
MAX_TOTAL_POINTS = 360_000
_INPUT_KEYS = {"schema","base","meshes"}
_MODEL_KEYS = (
    "pyscf_version","device","solver","xc","df","xc_grid",
    "cell_dimension","cell_charge","cell_spin","kpoint_scaled",
    "cell_precision","scf_conv_tol","nao","valence_electrons",
    "ionic_valence_charges","cell_vectors_angstrom","atom_positions_angstrom",
    "atom_symbols","resolved_gth_tables",
)
_CODES = {"E_USAGE","E_INPUT","E_ENGINE_MISSING","E_NOCONV","E_COMPUTE","E_TIMEOUT"}

def _plan(task):
    if (type(task) is not dict or set(task) != _INPUT_KEYS or task["schema"] != INPUT_SCHEMA
            or type(task["base"]) is not dict or "mesh" in task["base"]
            or type(task["meshes"]) is not list or not 2 <= len(task["meshes"]) <= 4):
        raise pbc_sp.PBCError("E_USAGE", "Sweep requires one explicit PBC SP base without mesh and 2–4 explicit meshes")
    specs = [pbc_sp.normalize(dict(task["base"],mesh=mesh)) for mesh in task["meshes"]]
    dims = [tuple(s["mesh"]) for s in specs]
    if len(set(dims)) != len(dims):
        raise pbc_sp.PBCError("E_USAGE","Sweep meshes must be distinct")
    cost = sum(math.prod(d) for d in dims)
    if cost > MAX_TOTAL_POINTS:
        raise pbc_sp.PBCError("E_USAGE","Sweep exceeds 360000 aggregate FFT/XC points")
    return specs,cost

def _evaluate_rows(specs, interpreter, total_timeout, mesh_timeout, evaluate, clock):
    deadline = clock() + total_timeout
    rows = []
    unavailable = False
    for i,spec in enumerate(specs,1):
        row = {"index":i,"mesh":spec["mesh"].copy(),
               "grid_points":math.prod(spec["mesh"]),
               "delta_from_first_hartree_per_cell":None}
        rows.append(row)
        remaining = deadline - clock()
        if unavailable or remaining < 1:
            code,message = (("E_ENGINE_MISSING","not run after the selected backend was unavailable")
                            if unavailable else ("E_TIMEOUT","not run: insufficient aggregate time budget"))
            row.update(state="skipped",error={"code":code,"message":message})
            continue
        try:
            # A fresh process, no reused density, and no mutable request state
            # given to an injected evaluator.
            payload = evaluate(copy.deepcopy(spec),pyscf_python=interpreter,
                               timeout=min(mesh_timeout,remaining))
            # Enforce the exact mesh and same validated native receipt as SP.
            evidence = pbc_sp.verify(spec,payload)
            signature = pbc_sp._digest({k:evidence[k] for k in _MODEL_KEYS})
            row.update(state="done",energy_hartree_per_cell=evidence["energy_hartree_per_cell"],
                       verified_model_sha256=signature, result=copy.deepcopy(evidence))
        except pbc_sp.PBCError as exc:
            code = exc.code if exc.code in _CODES else "E_COMPUTE"
            unavailable = code == "E_ENGINE_MISSING"
            row.update(state="failed",error={"code":code,"message":str(exc)[:500]})
        except (OSError, ValueError, TypeError, KeyError, OverflowError) as exc:
            row.update(state="failed",error={"code":"E_COMPUTE",
                       "message":("invalid mesh evaluation: "+str(exc))[:500]})
    return rows

def run(task, *, pyscf_python=None, timeout=120, mesh_timeout=60):
    """Run a serial explicit sweep, keeping failed/skipped as well as valid rows.

    The first requested mesh is the comparison reference only if accepted.
    No claim of convergence or equal SCF branches is made.
    """
    if not sys.platform.startswith(("linux", "win")):
        raise pbc_sp.PBCError("E_USAGE","Periodic mesh sweep is CPU only")
    if (not pbc_sp._finite(timeout) or not 2 <= timeout <= 180
            or not pbc_sp._finite(mesh_timeout) or not 1 <= mesh_timeout <= 180):
        raise pbc_sp.PBCError("E_USAGE","Sweep timeout must be 2..180 seconds total and 1..180 seconds per mesh")
    if isinstance(task,(str,os.PathLike)):
        try:
            task = pbc_sp._read_json(task)
        except (OSError, UnicodeError, ValueError) as exc:
            raise pbc_sp.PBCError("E_INPUT",str(exc)) from exc
    specs,cost = _plan(task)
    try:
        interpreter = os.path.abspath(os.path.expanduser(os.fspath(
            pyscf_python or os.environ.get("MOLVIZ_PYSCF_PYTHON") or sys.executable)))
    except (TypeError, ValueError) as exc:
        raise pbc_sp.PBCError("E_USAGE","Invalid PySCF Python interpreter path") from exc
    rows = _evaluate_rows(specs,interpreter,timeout,mesh_timeout,pbc_sp.run,time.monotonic)
    hits = [r for r in rows if r["state"] == "done"]
    models = {r["verified_model_sha256"] for r in hits}
    if len(models) > 1:
        comparison = "inconsistent_actual_model"
    elif rows[0]["state"] != "done":
        comparison = "first_mesh_unavailable"
    elif len(hits) < 2:
        comparison = "need_second_verified_mesh"
    else:
        comparison = "matched_model_against_first_mesh"
        e0 = rows[0]["energy_hartree_per_cell"]
        for r in hits:
            r["delta_from_first_hartree_per_cell"] = r["energy_hartree_per_cell"] - e0
    done = len(hits) == len(rows) and comparison == "matched_model_against_first_mesh"
    base = {k:v for k,v in specs[0].items() if k != "mesh"}
    return dict(schema=RESULT_SCHEMA,ok=done,state="done" if done else "partial" if hits else "failed",
                mesh_convergence_certified=False,scope="explicit mesh-sensitivity observations only",
                independent_scf_per_mesh=True, single_cpu_thread_per_mesh=True,
                base=base,base_sha256=pbc_sp._digest(base),planned_total_grid_points=cost,
                total_timeout_seconds=timeout,per_mesh_timeout_seconds=mesh_timeout,
                comparison=comparison,reference_index=1,reference_mesh=rows[0]["mesh"].copy(),
                points=rows)
