"""Opt-in Linux native relaxed-scan checkpoint protocol (not a signed receipt)."""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import stat
import sys
import tempfile

import numpy as np


ENABLE = "scan_checkpoint"
RESUME = "scan_resume_file"
PAUSE = "scan_pause_after"
CONTROLS = frozenset((ENABLE, RESUME, PAUSE))
NAME = "scan_checkpoint.json"
SCHEMA = "molviz.relaxed-scan-checkpoint/1"
REPLAY = "molviz.relaxed-scan-replay/1"
MAX_BYTES = 512 * 1024
ENERGY_TOL = 5e-8  # Ha; same-model fresh SCF, not approximate-method accuracy
TANGENT_RMS_TOL = 3e-4  # Ha/bohr, Cartesian components
TANGENT_MAX_TOL = 4.5e-4  # Ha/bohr, maximum per-atom vector norm
SYMBOLS = frozenset("H He Li Be B C N O F Ne".lower().split())
BASES = frozenset(("sto-3g", "6-31g", "6-31g(d)", "6-31g*"))


def options(raw, total):
    if not CONTROLS.intersection(raw):
        return {}
    enabled = raw.get(ENABLE, False)
    if type(enabled) is not bool:
        raise ValueError(f"options.{ENABLE} must be boolean")
    if not enabled:
        if RESUME in raw or PAUSE in raw:
            raise ValueError(f"options.{RESUME}/{PAUSE} requires {ENABLE}=true")
        return {}
    cleaned = {ENABLE: True}
    if RESUME in raw:
        value = raw[RESUME]
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"options.{RESUME} must identify a checkpoint file")
        p = os.path.abspath(value)
        if not os.path.isfile(p):
            raise ValueError(f"options.{RESUME} is not a readable regular file")
        cleaned[RESUME] = p
    if PAUSE in raw:
        value = raw[PAUSE]
        if type(value) is not int or not 1 <= value < total:
            raise ValueError(f"options.{PAUSE} must be an integer from 1 to {total - 1}")
        cleaned[PAUSE] = value
    return cleaned


def require_scope(*, native, method, basis, mult, charge, symbols, kind,
                  optimize, solvent, custom_basis=False):
    if (not sys.platform.startswith(("linux", "win")) or not native or not optimize
            or kind not in ("bond", "angle", "dihedral") or solvent or custom_basis
            or str(method).upper() not in ("HF", "RHF", "B3LYP")
            or str(basis).lower() not in BASES or mult != 1 or charge != 0
            or not 2 <= len(symbols) <= 8
            or not all(str(s).lower() in SYMBOLS for s in symbols)):
        raise ValueError("scan_checkpoint requires CPU, neutral singlet closed-shell HF/B3LYP "
                         "relaxed bond/angle/dihedral scan, 2..8 H-Ne atoms, built-in all-electron "
                         "STO-3G/6-31G/6-31G(d), gas phase")


def _canon(value):
    return json.dumps(value, ensure_ascii=True, allow_nan=False, sort_keys=True,
                      separators=(",", ":")).encode("ascii")


def _digest(payload):
    return hashlib.sha256(_canon(payload)).hexdigest()


def identity(spec, scan_mod):
    import geometric
    import pyscf

    model = dict(spec)
    model["options"] = {k: v for k, v in spec["options"].items() if k not in CONTROLS}
    return _digest({"spec": model, "pyscf": pyscf.__version__,
                    "geometric": geometric.__version__, "numpy": np.__version__,
                    "scan_source": hashlib.sha256(Path(scan_mod.__file__).read_bytes()).hexdigest(),
                    "policy_source": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()})


def _reject_duplicates(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate checkpoint key")
        result[key] = value
    return result


def _json_constant(word):
    raise ValueError("non-finite checkpoint value: " + word)


def load(path, identity_tag):
    # Recheck the file type after opening; a replaced FIFO must not block the worker.
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NONBLOCK", 0))
    with os.fdopen(fd, "rb") as stream:
        if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
            raise ValueError("checkpoint must be a regular file")
        raw = stream.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise ValueError("checkpoint exceeds the file size limit")
    doc = json.loads(raw, object_pairs_hook=_reject_duplicates, parse_constant=_json_constant)
    if type(doc) is not dict or set(doc) != {"schema", "model", "rows", "sha256"}:
        raise ValueError("invalid checkpoint fields")
    checksum = doc.pop("sha256")
    if not isinstance(checksum, str) or checksum != _digest(doc):
        raise ValueError("checkpoint checksum mismatch")
    if doc["schema"] != SCHEMA or doc["model"] != identity_tag:
        raise ValueError("checkpoint model, geometry, ordered targets, or solver version changed")
    if not isinstance(doc["rows"], list) or not doc["rows"]:
        raise ValueError("checkpoint has no completed prefix")
    return doc["rows"]


def save(path, identity_tag, rows):
    payload = {"schema": SCHEMA, "model": identity_tag, "rows": rows}
    data = _canon(dict(payload, sha256=_digest(payload))) + b"\n"
    if len(data) > MAX_BYTES:
        raise ValueError("checkpoint exceeds the file size limit")
    temp = None
    try:
        # Pathname replacement is atomic; a killed job leaves the previous prefix.
        with tempfile.NamedTemporaryFile(mode="wb", dir=os.path.dirname(path),
                                         prefix=".scan-checkpoint-", delete=False) as stream:
            temp = stream.name
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
        temp = None
    finally:
        if temp is not None:
            os.unlink(temp)


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def valid_receipt(receipt, total):
    limits = {"max_energy_difference_ha": ENERGY_TOL,
              "max_tangent_rms_ha_per_bohr": TANGENT_RMS_TOL,
              "max_tangent_atom_norm_ha_per_bohr": TANGENT_MAX_TOL}
    return (type(receipt) is dict
            and set(receipt) == set(limits) | {"schema", "rechecked_prefix_points"}
            and receipt["schema"] == REPLAY
            and type(receipt["rechecked_prefix_points"]) is int
            and 1 <= receipt["rechecked_prefix_points"] <= total
            and all(_number(receipt[key]) and 0 <= receipt[key] <= limit
                    for key, limit in limits.items()))


def compact(point):
    return {key: point[key] for key in ("target", "energy", "geometry", "cycles", "seconds")}


def constraint_normal(coords, kind, indices):
    """Cartesian normal to the constrained level set; direction only matters."""
    normal = np.zeros_like(coords)
    if kind == "bond":
        a, b = indices
        d = coords[a] - coords[b]
        length = float(np.linalg.norm(d))
        if length < 0.4:
            raise ValueError("degenerate replay bond")
        normal[a], normal[b] = d / length, -d / length
    elif kind == "angle":
        a, b, c = indices
        u, v = coords[a] - coords[b], coords[c] - coords[b]
        la, lc = float(np.linalg.norm(u)), float(np.linalg.norm(v))
        if min(la, lc) < 0.4:
            raise ValueError("degenerate replay angle arms")
        u, v = u/la, v/lc
        cosine = float(np.dot(u, v))
        sine = float(np.linalg.norm(np.cross(u, v)))
        if sine < 1e-6:
            raise ValueError("degenerate replay angle")
        normal[a] = -(v - cosine*u)/(la*sine)
        normal[c] = -(u - cosine*v)/(lc*sine)
        normal[b] = -normal[a] - normal[c]
    elif kind == "dihedral":
        # Local differential of atan2(y,x), not differentiation of its
        # discontinuous principal representation. This remains well-defined
        # across ±pi when both planes are nondegenerate.
        p, q, r, s = indices
        a = coords[q] - coords[p]
        b = coords[r] - coords[q]
        c = coords[s] - coords[r]
        la, lb, lc = (float(np.linalg.norm(v)) for v in (a, b, c))
        if min(la, lb, lc) < 0.4:
            raise ValueError("degenerate replay dihedral bond")
        n1, n2 = np.cross(a, b), np.cross(b, c)
        if (np.linalg.norm(n1) <= 1e-6*la*lb
                or np.linalg.norm(n2) <= 1e-6*lb*lc):
            raise ValueError("degenerate replay dihedral plane")
        dot_a_n2 = float(np.dot(a, n2))
        x = float(np.dot(n1, n2))
        y = dot_a_n2*lb
        den = x*x+y*y
        if not math.isfinite(den) or den <= 1e-24:
            raise ValueError("degenerate angular denominator")
        origins = np.eye(4)
        for i, row in enumerate((p, q, r, s)):
            coeff_a, coeff_b, coeff_c = np.diff(origins[:, i])
            for axis, e in enumerate(np.eye(3)):
                da, db, dc = coeff_a*e, coeff_b*e, coeff_c*e
                dn1 = np.cross(da, b)+np.cross(a, db)
                dn2 = np.cross(db, c)+np.cross(b, dc)
                dx = np.dot(dn1,n2)+np.dot(n1,dn2)
                dy = (np.dot(da,n2)+np.dot(a,dn2))*lb + dot_a_n2*np.dot(b,db)/lb
                normal[row,axis] = (x*dy-y*dx)/den
    else:
        raise ValueError("unsupported replay constraint")
    return normal / np.linalg.norm(normal)


def verify(rows, *, mol, scan_mod, kind, indices, points, method, basis, nproc, scf):
    """Recompute SCF and constrained first-order stationarity before prefix reuse."""
    atom_model = scan_mod._spec_from(mol)
    targets = scan_mod._normalise_points(points, kind)
    if len(rows) > len(targets):
        raise ValueError("checkpoint exceeds requested scan length")
    cart = scan_mod._needs_cart(basis)
    scan_mod._set_threads(nproc)
    accepted, max_energy, max_rms, max_grad = [], 0., 0., 0.
    for index, (target, row) in enumerate(zip(targets, rows), 1):
        try:
            if type(row) is not dict or set(row) != {"target", "energy", "geometry", "cycles", "seconds"}:
                raise ValueError("malformed row")
            if (not _number(row["target"]) or float(row["target"]) != float(target)
                    or not _number(row["energy"]) or not _number(row["seconds"])
                    or not 0 <= row["seconds"] or type(row["cycles"]) is not int
                    or not 0 <= row["cycles"]):
                raise ValueError("invalid target, energy, or provenance fields")
            coords = row["geometry"]
            if (type(coords) is not list or len(coords) != atom_model.n_atoms
                    or any(type(x) is not list or len(x) != 3 or not all(map(_number, x))
                           or max(map(abs, x)) > 1e4 for x in coords)):
                raise ValueError("invalid Cartesian geometry")
            xyz = np.asarray(coords, dtype=float)
            if any(np.linalg.norm(xyz[i]-xyz[j]) < 0.4
                   for i in range(len(xyz)) for j in range(i)):
                raise ValueError("overlapping checkpoint atoms")
            value, deviation, ok, _ = scan_mod._constraint_report(xyz, kind, indices, target)
            if not ok:
                raise ValueError("saved geometry violates the requested constraint")
            normal = constraint_normal(xyz, kind, indices)
            fresh_mol = scan_mod._make_mol(atom_model, xyz, basis, cart)
            mf = scan_mod._build_mf(fresh_mol, method, **scf)
            energy = float(mf.kernel())
            error = abs(energy-row["energy"])
            if not mf.converged or not math.isfinite(error) or error > ENERGY_TOL:
                raise ValueError("fresh SCF disagrees with saved energy")
            gradient = np.asarray(mf.nuc_grad_method().kernel(), dtype=float)
            if gradient.shape != xyz.shape or not np.isfinite(gradient).all():
                raise ValueError("fresh nuclear gradient is invalid")
            tangent = gradient - np.sum(gradient*normal)*normal
            RMS = float(np.sqrt(np.mean(tangent**2)))
            maximum = float(np.max(np.linalg.norm(tangent, axis=1)))
            if RMS > TANGENT_RMS_TOL or maximum > TANGENT_MAX_TOL:
                raise ValueError(f"saved geometry is not constrained-stationary (RMS {RMS:.3g}, max {maximum:.3g} Ha/bohr)")
            max_energy = max(max_energy, error)
            max_rms = max(max_rms, RMS)
            max_grad = max(max_grad, maximum)
            accepted.append(dict(row, energy=energy, value=value, deviation=deviation,
                                 constraint_ok=True, converged=True, scf_converged=True))
        except (ValueError, TypeError, ArithmeticError, RuntimeError) as exc:
            raise ValueError(f"checkpoint point {index}: {exc}") from exc
    return accepted, {"schema": REPLAY, "rechecked_prefix_points": len(accepted),
                      "max_energy_difference_ha": max_energy,
                      "max_tangent_rms_ha_per_bohr": max_rms,
                      "max_tangent_atom_norm_ha_per_bohr": max_grad}
