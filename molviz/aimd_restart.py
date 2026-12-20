"""Digest-pinned, fail-closed restart of a completed conventional RHF NVE trace."""
from __future__ import annotations

import hashlib
import hmac
import json
import math
import os
import re
import stat
import sys

from . import aimd

RESULT = "molviz.hf-bomd-restart-result/1"
MAX_BYTES = 2 * 1024 * 1024
MAX_TOTAL_STEPS = 80
START_ENERGY_ATOL = 2e-10
START_GRADIENT_ATOL = 2e-9
START_GAP_ATOL = 2e-9
START_OVERLAP_ATOL = 2e-9
START_ORBITAL_RESIDUAL_ATOL = aimd.GRAD_TOL
HEX = re.compile(r"[0-9a-fA-F]{64}\Z")
EXTRAS = {"schema", "ok", "parent_file_sha256", "parent_schema",
          "previously_completed_steps", "steps_added", "trajectory", "join"}
JOIN_LIMITS = {
    "fresh_endpoint_energy_difference_hartree":START_ENERGY_ATOL,
    "fresh_endpoint_max_gradient_difference_hartree_per_bohr":START_GRADIENT_ATOL,
    "fresh_penultimate_energy_difference_hartree":START_ENERGY_ATOL,
    "fresh_penultimate_max_gradient_difference_hartree_per_bohr":START_GRADIENT_ATOL,
    "fresh_max_orbital_gap_difference_hartree":START_GAP_ATOL,
    "fresh_max_orbital_residual_difference":START_ORBITAL_RESIDUAL_ATOL,
    "fresh_adjacent_occupied_overlap_difference":START_OVERLAP_ATOL,
}
JOIN = set(JOIN_LIMITS) | {"exact_atomic_unit_endpoint", "predecessor_provenance",
                           "fresh_adjacent_occupied_overlap_min"}

FRAME_FIELDS = {
    "scf_converged","potential_energy_hartree","orbital_gradient_norm","homo_lumo_gap_hartree",
    "adjacent_occupied_space_overlap_min","analytic_gradient_hartree_per_bohr",
    "forces_hartree_per_bohr","step","time_fs","positions_bohr","velocities_bohr_per_atomic_time",
    "kinetic_energy_hartree","total_energy_hartree","energy_change_hartree",
}

def _finite_float(text):
    value=float(text)
    if not math.isfinite(value):
        raise ValueError("AIMD predecessor JSON must contain finite numbers")
    return value


def _err(code, message):
    return aimd.AIMDError(code, message)


def _load(path, expected):
    if not isinstance(expected,str) or not HEX.fullmatch(expected):
        raise _err("E_USAGE","provide a trusted 64-hex SHA-256 of the exact predecessor file")
    try:
        from .portable_input import open_regular
        with open_regular(path) as f:
            info=os.fstat(f.fileno())
            if not stat.S_ISREG(info.st_mode) or info.st_size>MAX_BYTES:
                raise ValueError("AIMD predecessor must be a regular file no larger than 2 MiB")
            raw=f.read(MAX_BYTES+1)
        if len(raw)>MAX_BYTES:
            raise ValueError("AIMD predecessor exceeds 2 MiB")
        actual=hashlib.sha256(raw).hexdigest()
        if not hmac.compare_digest(actual,expected.lower()):
            raise ValueError("AIMD predecessor SHA-256 mismatch")
        receipt=json.loads(raw,object_pairs_hook=aimd._pairs,parse_constant=_finite_float,parse_float=_finite_float)
        return receipt,actual
    except (OSError, ValueError, TypeError, RecursionError) as exc:
        raise _err("E_INPUT",str(exc)) from None


def _gas_trace(data, *, total_bound):
    if not isinstance(data,dict) or data.get("schema")!=aimd.RESULT or "exact_restart_anchor" in data:
        raise ValueError("not a complete AIMD trajectory receipt")
    spec=data.get("request")
    if (not isinstance(spec,dict) or aimd.FIXED_FIELD in spec
            or type(spec.get("steps")) is not int or not 1<=spec["steps"]<=total_bound):
        raise ValueError("restart is restricted to complete gas-phase conventional RHF receipts")
    checked=aimd.normalize(dict(spec,steps=min(spec["steps"],20)))
    if dict(checked,steps=spec["steps"])!=spec:
        raise ValueError("AIMD request model or numeric representation is not normalized")
    result=aimd.verify(spec,data)
    if (set(result)!=set(aimd._trace_receipt(spec,result["frames"],result["ao_count"]))
            or any(set(frame)!=FRAME_FIELDS for frame in result["frames"])):
        raise ValueError("AIMD predecessor has unknown or missing receipt fields")
    return result


def _verify_predecessor(receipt):
    if not isinstance(receipt,dict):
        raise ValueError("AIMD predecessor is not a complete receipt")
    if receipt.get("schema")==aimd.RESULT:
        return _gas_trace(receipt,total_bound=20)
    if set(receipt)!=EXTRAS or receipt.get("schema")!=RESULT or receipt.get("ok") is not True:
        raise ValueError("AIMD restart predecessor has incomplete lineage fields")
    prev,n,sha,join=(receipt.get(k) for k in
        ("previously_completed_steps","steps_added","parent_file_sha256","join"))
    if (type(prev) is not int or type(n) is not int or not 1<=n<=20 or prev<1
            or not isinstance(sha,str) or not HEX.fullmatch(sha)
            or receipt.get("parent_schema") not in (aimd.RESULT,RESULT)
            or (receipt["parent_schema"]==aimd.RESULT and prev>20)
            or not isinstance(join,dict) or set(join)!=JOIN
            or join.get("exact_atomic_unit_endpoint") is not True
            or join.get("predecessor_provenance")!="caller-pinned-sha256-not-a-signature"
            or any(not aimd._number(join.get(k),lim) or join[k]<0 for k,lim in JOIN_LIMITS.items())
            or not aimd._number(join.get("fresh_adjacent_occupied_overlap_min"))
            or not .95<=join["fresh_adjacent_occupied_overlap_min"]<=1+1e-10):
        raise ValueError("AIMD restart predecessor lineage/join fields failed validation")
    trajectory=_gas_trace(receipt["trajectory"],total_bound=MAX_TOTAL_STEPS)
    if len(trajectory["frames"])!=prev+n+1:
        raise ValueError("AIMD predecessor accumulated frame count does not match lineage")
    return trajectory


def run(previous, *, expected_sha256, steps, pyscf_python=None, timeout=120):
    """Append 1–20 accepted steps to a digest-pinned complete gas trace, max 80 total.

    No coordinates, model, timestep, masses, or clock origin can be overridden.
    The original prefix is verified structurally/mechanically, not rerun physically.
    The predecessor digest must come from a trusted copy. It is not a signature.
    The endpoint is re-evaluated with pinned PySCF before combining the trace.
    """
    if not sys.platform.startswith(("linux", "win")):
        raise _err("E_USAGE","AIMD restart is Linux/Windows CPU only")
    if type(steps) is not int or not 1<=steps<=20:
        raise _err("E_USAGE","AIMD restart adds 1..20 steps")
    receipt,digest=_load(previous,expected_sha256)
    try:
        original=_verify_predecessor(receipt)
    except (aimd.AIMDError, ValueError, TypeError, KeyError, IndexError, RecursionError) as exc:
        raise _err("E_INPUT","AIMD predecessor rejected: "+str(exc)) from None
    spec=original["request"]
    count=spec["steps"]
    if count+steps>MAX_TOTAL_STEPS:
        raise _err("E_USAGE","AIMD cumulative trajectory cannot exceed 80 steps")
    penultimate,boundary=original["frames"][-2:]
    xyz=boundary["positions_bohr"]
    velocity=boundary["velocities_bohr_per_atomic_time"]
    atoms=[dict(symbol=a["symbol"],position_angstrom=[x*aimd.BOHR_A for x in row],
                velocity_angstrom_per_fs=[v*aimd.BOHR_A/aimd.AU_TIME_FS for v in vel])
           for a,row,vel in zip(spec["atoms"],xyz,velocity)]
    # No Å round-trip is used by the worker's actual integrator.
    continuation=aimd._run(dict(spec,atoms=atoms,steps=steps),pyscf_python=pyscf_python,
                           timeout=timeout,initial=[xyz,velocity],anchor=penultimate["positions_bohr"])
    fresh=continuation["frames"][0]
    try:
        witness=continuation["exact_restart_anchor"]
        fresh_penultimate=witness["previous"]
        overlap=witness["fresh_join_occupied_overlap_min"]
        def diff(lhs,rhs,key):
            return abs(lhs[key]-rhs[key])
        def grad_delta(lhs,rhs):
            a=lhs["analytic_gradient_hartree_per_bohr"]
            b=rhs["analytic_gradient_hartree_per_bohr"]
            if not (aimd._arr(a,len(xyz),100.) and aimd._arr(b,len(xyz),100.)):
                raise ValueError("bad penultimate or endpoint gradient shape")
            return max(abs(x-y) for v,w in zip(a,b) for x,y in zip(v,w))
        checks={
            "fresh_endpoint_energy_difference_hartree":diff(boundary,fresh,"potential_energy_hartree"),
            "fresh_endpoint_max_gradient_difference_hartree_per_bohr":grad_delta(boundary,fresh),
            "fresh_penultimate_energy_difference_hartree":diff(penultimate,fresh_penultimate,"potential_energy_hartree"),
            "fresh_penultimate_max_gradient_difference_hartree_per_bohr":grad_delta(penultimate,fresh_penultimate),
            "fresh_max_orbital_gap_difference_hartree":max(diff(boundary,fresh,"homo_lumo_gap_hartree"),
                          diff(penultimate,fresh_penultimate,"homo_lumo_gap_hartree")),
            "fresh_max_orbital_residual_difference":max(diff(boundary,fresh,"orbital_gradient_norm"),
                          diff(penultimate,fresh_penultimate,"orbital_gradient_norm")),
            "fresh_adjacent_occupied_overlap_difference":abs(overlap-boundary["adjacent_occupied_space_overlap_min"]),
        }
        if (continuation["ao_count"]!=original["ao_count"] or fresh["positions_bohr"]!=xyz or
                fresh["velocities_bohr_per_atomic_time"]!=velocity or
                fresh_penultimate["scf_converged"] is not True or not .95<=overlap<=1+1e-10 or
                any(not aimd._number(v,JOIN_LIMITS[k]) for k,v in checks.items())):
            raise ValueError("fresh occupied-space link or force/energy differs")
    except (KeyError,ValueError,TypeError,IndexError) as exc:
        raise _err("E_NOCONV","fresh AIMD boundary disagrees with the pinned predecessor: "+str(exc)) from None
    initial_energy=original["frames"][0]["total_energy_hartree"]
    appended=[]
    for i,frame in enumerate(continuation["frames"][1:],count+1):
        delta=frame["total_energy_hartree"]-initial_energy
        if not aimd._number(delta,aimd.MAX_ABS_DRIFT_HA):
            raise _err("E_NOCONV","AIMD cumulative energy drift gate exceeded; no trajectory published")
        appended.append(dict(frame,step=i,time_fs=i*spec["timestep_fs"],energy_change_hartree=delta))
    spec=dict(spec,steps=count+steps)
    trajectory=aimd._trace_receipt(spec,original["frames"]+appended,original["ao_count"])
    try:
        aimd.verify(spec,trajectory)
    except (TypeError, ValueError, KeyError) as exc:
        raise _err("E_NOCONV","AIMD combined Verlet trace rejected: "+str(exc)) from None
    return dict(schema=RESULT,ok=True,parent_file_sha256=digest,parent_schema=receipt["schema"],
                previously_completed_steps=count,steps_added=steps,trajectory=trajectory,
                join=dict(checks,fresh_adjacent_occupied_overlap_min=overlap,exact_atomic_unit_endpoint=True,
                          predecessor_provenance="caller-pinned-sha256-not-a-signature"))
