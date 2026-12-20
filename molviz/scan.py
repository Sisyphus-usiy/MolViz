# -*- coding: utf-8 -*-
"""Potential energy surface (PES) scan with a constrained internal coordinate.

One internal coordinate -- a bond length, a valence angle or a dihedral -- is
held fixed at a series of target values while every other coordinate is
relaxed.  The relaxation is done by geomeTRIC through PySCF's
pyscf.geomopt.geometric_solver: geomeTRIC works in redundant internal
coordinates (TRIC) and treats the scanned coordinate as a hard constraint.

Units
-----
* geometry : Angstrom, shape (n_atoms, 3)
* energy   : Hartree
* value    : Angstrom for kind="bond", degree for angle / dihedral

The dihedral is measured with geomeTRIC's own convention
(geometric.internal.Dihedral), not with the textbook IUPAC sign, so that
"value" and the constraint handed to the optimizer always agree.

Acceptance
----------
Every point is checked against the tolerance in _DEV_TOL (2e-3 Angstrom for a
bond, 5e-2 degree for an angle or a dihedral) on the geometry it actually
returned, never on a number reported by the optimizer.  A point outside the
tolerance keeps its energy, geometry and deviation as diagnostics, but reports
constraint_ok=False and converged=False, and is not used as the starting
geometry of the next point.

Typical use
-----------
>>> from molviz.structure import Molecule
>>> from molviz.scan import scan
>>> result = scan(water, "bond", [0, 1], [0.8, 0.9, 1.0, 1.1])
>>> result["barrier_kcal"], result["min_index"]

Only closed-shell molecules (mult == 1) are supported.
"""

import logging
import math
import operator
import os
import shutil
import tempfile
import warnings
import time
from pathlib import Path

import numpy as np

try:  # 包内 import（正常路径）和脚本/测试直跑都要能用
    from .validation import (InputError, electron_count, exact_int,
                             probe_ecp, validate_charge_mult)
except ImportError:
    from validation import (InputError, electron_count, exact_int,
                            probe_ecp, validate_charge_mult)

#: Hartree -> kcal/mol (CODATA 2018).
HARTREE2KCAL = 627.5094740631

#: kind -> number of atom indices.
_KIND_SIZE = {"bond": 2, "angle": 3, "dihedral": 4}

#: accepted aliases for "kind".
_KIND_ALIASES = {
    "bond": "bond", "bonds": "bond", "distance": "bond", "stretch": "bond",
    "angle": "angle", "bend": "angle",
    "dihedral": "dihedral", "torsion": "dihedral", "tors": "dihedral",
}

#: unit label reported in result["units"]["value"].
_VALUE_UNIT = {"bond": "angstrom", "angle": "degree", "dihedral": "degree"}

#: Acceptance tolerance for the constraint (Angstrom for bonds, degree
#: otherwise): geomeTRIC converges the redundant internals, not the constraint
#: itself, so a converged constraint lands within ~1e-2 of the target (degrees)
#: in practice.  The tolerance is measured on the actual geometry and is a hard
#: acceptance criterion: a point outside it reports constraint_ok = False and
#: converged = False, keeps its energy/geometry/deviation as diagnostics, and is
#: never used as the starting geometry of the next point.
_DEV_TOL = {"bond": 2e-3, "angle": 5e-2, "dihedral": 5e-2}

#: Pople basis sets that Gaussian uses in 6D cartesian form once polarised.
_POPLE_CART = ("6-31g", "6-311g", "3-21g")

#: Mirrors molviz.pyscf_worker._BASIS (kept local so that importing this module
#: does not drag in PySCF / the worker module).
_BASIS = {
    "6-31g": "6-31g",
    "6-31g(d)": "6-31g*", "6-31g*": "6-31g*",
    "6-31g(d,p)": "6-31g**", "6-31g**": "6-31g**",
    "6-31+g(d)": "6-31+g*", "6-31+g*": "6-31+g*",
    "6-31+g(d,p)": "6-31+g**", "6-31+g**": "6-31+g**",
    "6-311g(d)": "6-311g*", "6-311g*": "6-311g*",
    "6-311g(d,p)": "6-311g**", "6-311g**": "6-311g**",
    "6-311+g(d,p)": "6-311+g**", "6-311+g**": "6-311+g**",
    "def2-svp": "def2-svp", "def2-sv(p)": "def2-svp", "def2-svpd": "def2-svpd",
    "def2-tzvp": "def2-tzvp", "def2-tzvpp": "def2-tzvpp", "def2-qzvpp": "def2-qzvpp",
    "cc-pvdz": "cc-pvdz", "cc-pvtz": "cc-pvtz", "cc-pvqz": "cc-pvqz",
    "sto-3g": "sto-3g", "3-21g": "3-21g",
}

#: Mirrors molviz.pyscf_worker._XC.
_XC = {
    "B3LYP": "b3lyp",
    "B3LYP5": "b3lyp5",
    "PBE0": "pbe0",
    "PBE": "pbe",
    "M06-2X": "m06-2x",
    "M06-L": "m06-l",
    "WB97XD": "wb97x-d",
    "WB97X-D": "wb97x-d",
    "CAM-B3LYP": "cam-b3lyp",
    "TPSSH": "tpssh",
}

#: geomeTRIC logs through logging.config.fileConfig(); a FileHandler keeps the
#: scan from flooding stderr and keeps the log next to the scratch files.
_LOG_INI = """[loggers]
keys=root

[handlers]
keys=fileHandler

[formatters]
keys=simpleFormatter

[logger_root]
level=INFO
handlers=fileHandler

[handler_fileHandler]
class=FileHandler
level=INFO
formatter=simpleFormatter
args=('%(logfilename)s','w')

[formatter_simpleFormatter]
format=%(asctime)s %(message)s
datefmt=
"""

__all__ = ["scan", "HARTREE2KCAL"]


# --------------------------------------------------------------------------- input
class _Spec(object):
    """Normalised molecule: symbols, Angstrom coordinates, charge, multiplicity."""

    __slots__ = ("symbols", "coords", "charge", "mult")

    def __init__(self, symbols, coords, charge=0, mult=1):
        self.symbols = [str(s) for s in symbols]
        self.coords = np.asarray(coords, dtype=float)
        if self.coords.ndim == 1:
            self.coords = self.coords.reshape(-1, 3)
        if self.coords.shape != (len(self.symbols), 3):
            raise ValueError("coordinates must have shape (%d, 3), got %r"
                             % (len(self.symbols), self.coords.shape))
        if not self.symbols:
            raise ValueError("molecule has no atoms")
        if not np.isfinite(self.coords).all():
            raise ValueError("coordinates contain NaN or infinity")
        # P1-7：不能用 int(charge or 0) / int(mult or 1)。后者会把 mult=0
        # 静默变成 1、把 0.5 截断成 0，扫描和单点会按不同的电子态计算。
        try:
            self.charge = exact_int(charge, "charge")
            self.mult = exact_int(mult, "mult")
        except InputError as exc:
            raise ValueError(str(exc)) from None
        if self.mult < 1:
            raise ValueError("multiplicity must be >= 1, got %d" % self.mult)

    @property
    def n_atoms(self):
        return len(self.symbols)


def _spec_from(mol):
    """Accept a molviz Molecule, a PySCF Mole, a dict or [(symbol, xyz), ...]."""
    if isinstance(mol, _Spec):
        return mol
    if isinstance(mol, dict):
        symbols = mol.get("symbols", mol.get("elements", mol.get("atoms")))
        coords = mol.get("coords", mol.get("xyz"))
        if symbols is None or coords is None:
            raise ValueError("dict molecule needs 'symbols' and 'coords' keys")
        return _Spec(symbols, coords, mol.get("charge", 0), mol.get("mult", 1))
    # PySCF gto.Mole
    if hasattr(mol, "atom_pure_symbol") and hasattr(mol, "atom_coords"):
        symbols = [mol.atom_pure_symbol(i) for i in range(int(mol.natm))]
        coords = np.asarray(mol.atom_coords(unit="Angstrom"), dtype=float)
        return _Spec(symbols, coords, getattr(mol, "charge", 0),
                     int(getattr(mol, "spin", 0)) + 1)
    # molviz.structure.Molecule
    atoms = getattr(mol, "atoms", None)
    if atoms is not None and len(atoms):
        symbols = []
        coords = []
        for atom in atoms:
            symbol = getattr(atom, "sym", None) or getattr(atom, "symbol", None)
            xyz = getattr(atom, "xyz", None)
            if symbol is None or xyz is None:
                raise ValueError("atom objects must expose .sym and .xyz")
            symbols.append(symbol)
            coords.append(tuple(float(v) for v in xyz))
        return _Spec(symbols, coords, getattr(mol, "charge", 0),
                     getattr(mol, "mult", 1))
    if isinstance(mol, (list, tuple)) and mol:
        symbols = [row[0] for row in mol]
        coords = [tuple(row[1]) for row in mol]
        return _Spec(symbols, coords)
    raise ValueError("mol must be a molviz Molecule, a PySCF Mole, a dict with "
                     "'symbols'/'coords', or [(symbol, (x, y, z)), ...]")


def _normalise_kind(kind):
    if not isinstance(kind, str):
        raise ValueError("kind must be a string: bond, angle or dihedral")
    key = kind.strip().lower()
    if key not in _KIND_ALIASES:
        raise ValueError("kind must be bond, angle or dihedral, got %r" % (kind,))
    value = _KIND_ALIASES[key]
    return value, _KIND_SIZE[value]


def _normalise_indices(indices, size, n_atoms):
    if isinstance(indices, (str, bytes)) or indices is None:
        raise ValueError("indices must be a sequence of %d atom numbers" % size)
    try:
        raw = list(indices)
    except TypeError:
        raise ValueError("indices must be a sequence of %d atom numbers, got %r"
                         % (size, indices)) from None
    if len(raw) != size:
        raise ValueError("kind needs %d atom indices, got %d" % (size, len(raw)))
    out = []
    for position, value in enumerate(raw):
        if isinstance(value, bool):
            raise ValueError("indices[%d] must be an integer, got %r" % (position, value))
        try:
            number = operator.index(value)
        except TypeError:
            raise ValueError("indices[%d] must be an integer, got %r"
                             % (position, value)) from None
        if not 0 <= number < n_atoms:
            raise ValueError("indices[%d] = %d is out of range for a %d atom molecule "
                             "(0-based)" % (position, number, n_atoms))
        out.append(number)
    if len(set(out)) != len(out):
        raise ValueError("indices must be distinct, got %r" % (list(out),))
    return tuple(out)


def _wrap_degree(value):
    wrapped = (float(value) + 180.0) % 360.0 - 180.0
    return 180.0 if wrapped == -180.0 else wrapped


def _matches_angular_target(kind, expected, reported):
    """Match the submitted target, not the geometry convergence tolerance."""
    if type(reported) not in (float, int):
        return False
    try:
        reported = float(reported)
    except OverflowError:
        return False
    if not math.isfinite(reported):
        return False
    if kind != "dihedral":
        return reported == expected
    delta = _wrap_degree(_wrap_degree(reported) - expected)
    # Only cover rounding in a periodic representation (e.g. adding 360 degrees).
    return abs(delta) <= 1e-9


def _normalise_points(points, kind):
    if isinstance(points, (str, bytes)) or points is None:
        raise ValueError("points must be a non-empty sequence of numbers")
    try:
        raw = list(points)
    except TypeError:
        raise ValueError("points must be a non-empty sequence of numbers, got %r"
                         % (points,)) from None
    if not raw:
        raise ValueError("points must not be empty")
    out = []
    for index, value in enumerate(raw):
        if isinstance(value, bool):
            raise ValueError("points[%d] must be a number, got %r" % (index, value))
        try:
            number = float(value)
        except (TypeError, ValueError):
            raise ValueError("points[%d] must be a number, got %r"
                             % (index, value)) from None
        if not math.isfinite(number):
            raise ValueError("points[%d] is not finite: %r" % (index, value))
        out.append(number)
    if kind == "bond":
        for index, number in enumerate(out):
            if number <= 0.0:
                raise ValueError("bond lengths must be > 0 Angstrom, points[%d] = %r"
                                 % (index, number))
    elif kind == "angle":
        for index, number in enumerate(out):
            if not 0.0 < number < 180.0:
                raise ValueError("angles must be in (0, 180) degree, points[%d] = %r"
                                 % (index, number))
    else:
        out = [_wrap_degree(number) for number in out]
    return out


def _positive_int(value, name):
    if isinstance(value, bool):
        raise ValueError("%s must be a positive integer, got %r" % (name, value))
    try:
        number = operator.index(value)
    except TypeError:
        raise ValueError("%s must be a positive integer, got %r" % (name, value)) from None
    if number < 1:
        raise ValueError("%s must be >= 1, got %d" % (name, number))
    return number


def _grid_level(value):
    """DFT grid level 0..9; bool is rejected because True would pass as 1."""
    if isinstance(value, bool):
        raise ValueError("grid must be an integer 0..9, got %r" % (value,))
    try:
        level = operator.index(value)
    except TypeError:
        raise ValueError("grid must be an integer 0..9, got %r" % (value,)) from None
    if not 0 <= level <= 9:
        raise ValueError("grid must be 0..9, got %d" % (level,))
    return level


def _positive_float(value, name):
    if isinstance(value, bool):
        raise ValueError("%s must be a positive number, got %r" % (name, value))
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError("%s must be a positive number, got %r"
                         % (name, value)) from None
    if not math.isfinite(number) or number <= 0:
        raise ValueError("%s must be a finite positive number, got %r"
                         % (name, value))
    return number


def _as_bool(value):
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and value in (0, 1):
        return bool(value)
    text = str(value).strip().lower()
    if text in ("1", "true", "yes", "on"):
        return True
    if text in ("0", "false", "no", "off", ""):
        return False
    raise ValueError("df must be a boolean, got %r" % (value,))


def _basis_name(name):
    key = str(name or "6-31G(d)").strip().lower().replace(" ", "")
    return _BASIS.get(key, key)


def _needs_cart(name):
    """6D Cartesian for polarised Pople sets, 5D for everything else."""
    basis = _basis_name(name)
    # 6-31+G* / 6-311++G** 的加号会让 startswith 失败；先去掉加号再判族。
    return basis.replace("+", "").startswith(_POPLE_CART) and ("*" in basis or "(" in basis)


def _ecp_for_basis(basis, symbols, with_core=False):
    """按元素探测基组自带的 ECP（def2/LANL2DZ/SDD 等）。

    PySCF 不会从 basis 自动挂 ECP；没有 ECP 的元素不能放进字典，否则会告警。
    旧版把"ECP 库加载失败"也当成没有 ECP，会静默按全电子算；现在交给
    validation.probe_ecp 区分"确实无 ECP"和"基组不可用"，后者抛 InputError。
    """
    name = _basis_name(basis)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ecp, core = probe_ecp(name, symbols)
    return (ecp, core) if with_core else ecp


def _xc_name(method):
    label = str(method or "B3LYP").strip()
    return _XC.get(label, _XC.get(label.upper(), label.lower()))


# --------------------------------------------------------------------------- geometry
def _angle_rad(coords, a, b, c):
    """Valence angle a-b-c in radians (geomeTRIC's definition)."""
    v1 = coords[a] - coords[b]
    v2 = coords[c] - coords[b]
    n1 = float(np.linalg.norm(v1))
    n2 = float(np.linalg.norm(v2))
    if n1 < 1e-12 or n2 < 1e-12:
        return float("nan")
    cosine = float(np.dot(v1, v2)) / (n1 * n2)
    return float(math.acos(max(-1.0, min(1.0, cosine))))


def _dihedral_rad(coords, a, b, c, d):
    """Dihedral a-b-c-d in radians using geomeTRIC's sign convention.

    geometric/internal.py Dihedral.value builds the same three vectors and
    uses atan2(dot(vec1, cross1) * |vec2|, dot(cross1, cross2)); the textbook
    formula has the opposite sign, so the measurement is copied verbatim here.
    """
    vec1 = coords[b] - coords[a]
    vec2 = coords[c] - coords[b]
    vec3 = coords[d] - coords[c]
    cross1 = np.cross(vec2, vec3)
    cross2 = np.cross(vec1, vec2)
    arg1 = float(np.dot(vec1, cross1)) * float(np.linalg.norm(vec2))
    arg2 = float(np.dot(cross1, cross2))
    if abs(arg1) < 1e-14 and abs(arg2) < 1e-14:
        return float("nan")
    return float(math.atan2(arg1, arg2))


def _internal_value(coords, kind, indices):
    """Measured internal coordinate: Angstrom for bonds, degree otherwise."""
    xyz = np.asarray(coords, dtype=float)
    if kind == "bond":
        return float(np.linalg.norm(xyz[indices[0]] - xyz[indices[1]]))
    if kind == "angle":
        return float(math.degrees(_angle_rad(xyz, *indices)))
    return float(math.degrees(_dihedral_rad(xyz, *indices)))


def _constraint_report(coords, kind, indices, target):
    """Measure the constraint on coords: (value, deviation, ok, tolerance).

    The deviation is recomputed from the geometry, never taken from the
    optimiser, so a point whose optimiser lied about its constraint is still
    caught.  A degenerate geometry (nan measurement) yields value/deviation
    None and ok False.
    """
    tolerance = _DEV_TOL[kind]
    value = _internal_value(coords, kind, indices)
    if not math.isfinite(value):
        return None, None, False, tolerance
    if kind == "dihedral":
        deviation = _wrap_degree(value - target)
        value = float(target) + deviation
    else:
        deviation = value - target
    deviation = float(deviation)
    return float(value), deviation, bool(abs(deviation) <= tolerance), tolerance


def _rotate_atom(coords, index, origin, axis, theta):
    """Copy of coords with atom index rotated by theta about origin/axis."""
    out = np.array(coords, dtype=float, copy=True)
    vector = out[index] - origin
    cosine = math.cos(theta)
    sine = math.sin(theta)
    out[index] = (origin + vector * cosine
                  + np.cross(axis, vector) * sine
                  + axis * float(np.dot(axis, vector)) * (1.0 - cosine))
    return out


def _place(start, kind, indices, target):
    """Rigidly move the scanned coordinate to target before optimising.

    Only the terminal atom of the coordinate is moved, so the rest of the
    molecule keeps its shape; the optimizer then relaxes everything else.
    Returns (coords, ok); ok is False when the geometry is degenerate and the
    coordinate cannot be set (the caller falls back to the starting geometry).
    """
    coords = np.array(start, dtype=float, copy=True)
    if kind == "bond":
        first, second = indices
        vector = coords[second] - coords[first]
        length = float(np.linalg.norm(vector))
        if length < 1e-9:
            return coords, False
        coords[second] = coords[first] + vector * (float(target) / length)
        return coords, True
    if kind == "angle":
        first, vertex, third = indices
        v1 = coords[first] - coords[vertex]
        v2 = coords[third] - coords[vertex]
        n1 = float(np.linalg.norm(v1))
        n2 = float(np.linalg.norm(v2))
        if n1 < 1e-9 or n2 < 1e-9:
            return coords, False
        direction = v1 / n1
        normal = v2 - float(np.dot(v2, direction)) * direction
        span = float(np.linalg.norm(normal))
        if span < 1e-7:            # a-b-c collinear: the plane is undefined
            return coords, False
        normal = normal / span
        angle = math.radians(float(target))
        coords[third] = (coords[vertex]
                         + n2 * (math.cos(angle) * direction + math.sin(angle) * normal))
        return coords, True
    first, second, third, fourth = indices
    axis = coords[third] - coords[second]
    length = float(np.linalg.norm(axis))
    if length < 1e-9:
        return coords, False
    axis = axis / length
    current = _dihedral_rad(coords, first, second, third, fourth)
    if not math.isfinite(current):
        return coords, False
    # Numerically calibrate d(dihedral)/d(theta): the sign depends on the
    # orientation of the b-c axis and on geomeTRIC's convention.
    probe = _rotate_atom(coords, fourth, coords[third], axis, 1e-4)
    probe_angle = _dihedral_rad(probe, first, second, third, fourth)
    if not math.isfinite(probe_angle):
        return coords, False
    # Near ±pi the principal angles can differ by a full turn although
    # the geometry barely moves; calibrate and place using circular deltas.
    slope = math.remainder(probe_angle - current, 2.0*math.pi) / 1e-4
    if abs(slope) < 0.5:
        return coords, False
    theta = math.remainder(math.radians(float(target)) - current, 2.0*math.pi) / slope
    return _rotate_atom(coords, fourth, coords[third], axis, theta), True


# --------------------------------------------------------------------------- PySCF
def _make_mol(spec, coords, basis, cart):
    from pyscf import gto

    xyz = np.asarray(coords, dtype=float).reshape(-1, 3)
    atom = [(symbol, (float(row[0]), float(row[1]), float(row[2])))
            for symbol, row in zip(spec.symbols, xyz)]
    try:
        ecp, core = _ecp_for_basis(basis, spec.symbols, with_core=True)
        nelec = electron_count(spec.symbols, core, spec.charge)
        validate_charge_mult(spec.charge, spec.mult, nelec)
    except InputError as exc:
        raise ValueError(str(exc)) from exc
    return gto.M(atom=atom, basis=basis, unit="Angstrom", cart=bool(cart),
                 ecp=ecp, charge=spec.charge, spin=spec.mult - 1, verbose=0)


def _build_mf(mol, method, *, grid=3, conv_tol=1e-9, max_cycle=100, df=False):
    """RHF for HF/RHF/SCF, RKS otherwise (mirrors molviz.pyscf_worker).

    grid / conv_tol / max_cycle / df must match the single-point settings of the
    caller: silently using different ones made a scan look like a successful
    curve while the requested method (DF, grid level, tolerances) was ignored.
    """
    from pyscf import dft, scf

    label = str(method or "B3LYP").strip().upper()
    if label in ("HF", "RHF", "SCF"):
        mean_field = scf.RHF(mol)
    else:
        mean_field = dft.RKS(mol)
        mean_field.xc = _xc_name(method)
        mean_field.grids.level = int(grid)
    if df:
        mean_field = mean_field.density_fit()
    mean_field.conv_tol = float(conv_tol)
    mean_field.max_cycle = int(max_cycle)
    mean_field.chkfile = None
    mean_field.verbose = 0
    return mean_field


def _single_point(spec, coords, method, basis, cart, scf_options=None):
    """One SCF at a fixed geometry; returns (energy, converged)."""
    mol = _make_mol(spec, coords, basis, cart)
    mean_field = _build_mf(mol, method, **(scf_options or {}))
    energy = mean_field.kernel()
    return float(energy), bool(mean_field.converged)


def _write_constraint(path, kind, indices, target):
    """geomeTRIC constraint file: a $set block plus one 1-based directive."""
    keyword = {"bond": "distance", "angle": "angle", "dihedral": "dihedral"}[kind]
    atoms = " ".join(str(int(i) + 1) for i in indices)
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write("$set\n")
        handle.write("%s %s %.8f\n" % (keyword, atoms, float(target)))


def _posix(path):
    """geomeTRIC evals its log path, so Windows separators must not survive."""
    return Path(str(path)).as_posix()


def _prepare_scratch():
    """Scratch directory (honours MOLVIZ_SCAN_TMPDIR) plus geomeTRIC log config."""
    root = os.environ.get("MOLVIZ_SCAN_TMPDIR") or None
    if root:
        os.makedirs(root, exist_ok=True)
    directory = tempfile.mkdtemp(prefix="molviz_scan_", dir=root)
    log_ini = os.path.join(directory, "geometric_log.ini")
    with open(log_ini, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(_LOG_INI)
    return directory, log_ini


def _release_handlers(directory):
    """Close the FileHandler that geomeTRIC installed so the scratch dir can go."""
    root = logging.getLogger()
    for handler in list(root.handlers):
        name = getattr(handler, "baseFilename", None)
        if not name:
            continue
        try:
            inside = os.path.abspath(name).startswith(os.path.abspath(directory))
        except (OSError, ValueError):
            inside = False
        if inside:
            root.removeHandler(handler)
            try:
                handler.close()
            except Exception:
                pass


def _optimise_point(spec, start, kind, indices, target, *, method, basis, cart,
                    maxsteps, directory, tag, log_ini, scf_options=None, _constraint_writer=None,
                    _optimizer_tolerances=None):
    """Constrained optimisation of one point.

    Returns {"geometry", "converged", "cycles", "scf_ok", "error"}; a failure
    never raises, the last evaluated geometry is returned instead.
    """
    from pyscf import lib
    from pyscf.geomopt import geometric_solver

    constraint = os.path.join(directory, "constraint_%s.txt" % tag)
    if _constraint_writer is None:
        _write_constraint(constraint, kind, indices, target)
    else:
        _constraint_writer(constraint)

    mol = _make_mol(spec, start, basis, cart)
    mean_field = _build_mf(mol, method, **(scf_options or {}))
    scanner = mean_field.nuc_grad_method().as_scanner()

    record = {"coords": None, "energy": None, "cycles": 0, "scf_ok": None}

    def _on_step(step):
        record["cycles"] += 1
        try:
            energy = step.get("energy")
            if energy is not None:
                record["energy"] = float(energy)
            geom = step.get("mol")
            if geom is not None:
                record["coords"] = np.asarray(geom.atom_coords(unit="Angstrom"),
                                              dtype=float)
            else:
                coords = step.get("coords")
                if coords is not None:
                    record["coords"] = (np.asarray(coords, dtype=float).reshape(-1, 3)
                                        * lib.param.BOHR)
            gradient_scanner = step.get("g_scanner")
            if gradient_scanner is not None:
                converged = getattr(gradient_scanner, "converged", None)
                if converged is not None and not converged:
                    record["scf_ok"] = False
        except Exception:            # bookkeeping must never break the optimizer
            pass

    # A unique prefix per point: geomeTRIC moves the previous log aside, and the
    # FileHandler of that log is still open (WinError 32 on Windows otherwise).
    prefix = _posix(os.path.join(directory, "point_%s" % tag))
    converged = False
    error = ""
    try:
        converged, final_mol = geometric_solver.kernel(
            scanner, constraints=constraint, maxsteps=int(maxsteps), prefix=prefix,
            callback=_on_step, verbose=0, assert_convergence=False, logIni=log_ini,
            **(_optimizer_tolerances or {}))
        geometry = np.asarray(final_mol.atom_coords(unit="Angstrom"), dtype=float)
    except Exception as exc:
        converged = False
        error = "%s: %s" % (type(exc).__name__, exc)
        geometry = record["coords"] if record["coords"] is not None else np.asarray(
            start, dtype=float)
    return {"geometry": geometry, "converged": bool(converged),
            "cycles": record["cycles"], "scf_ok": record["scf_ok"], "error": error}


def _set_threads(nproc):
    count = _positive_int(nproc, "nproc")
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[name] = str(count)
    from pyscf import lib

    lib.num_threads(count)
    return count


# --------------------------------------------------------------------------- API
def scan(mol, kind, indices, points, *, optimize=True, method="B3LYP",
         basis="6-31G(d)", maxsteps=50, nproc=4, callback=None,
         grid=3, conv_tol=1e-9, max_cycle=100, df=False, _verified_prefix=None):
    """Scan one internal coordinate, relaxing the rest of the molecule.

    Parameters
    ----------
    mol : molviz.structure.Molecule or pyscf.gto.Mole or dict or sequence
        Closed-shell molecule (mult == 1).  The input is never modified.
    kind : str
        "bond" (Angstrom), "angle" (degree) or "dihedral" (degree).
    indices : sequence of int
        0-based atom numbers: 2 for a bond, 3 for an angle, 4 for a dihedral.
    points : sequence of float
        Target values of the coordinate, in the unit of kind.
    optimize : bool
        True (default) relaxes every other coordinate at each point.
        False performs a rigid scan: only the scanned coordinate is set,
        all other coordinates stay as given (a warning is added to the result).
    method : str
        "B3LYP", "PBE0", "M06-2X", "HF", ... (case insensitive).
    basis : str
        PySCF basis name, e.g. "6-31G(d)" or "def2-TZVP".
    maxsteps : int
        Maximum geometry optimisation steps per point (>= 1).
    nproc : int
        Number of CPU threads used by PySCF / BLAS.
    grid : int
        DFT grid level 0..9 (ignored for HF).  The same level is used for the
        constrained optimisations and for the final single points.
    conv_tol : float
        SCF energy convergence tolerance at every point.
    max_cycle : int
        Maximum SCF cycles at every point.
    df : bool
        Use density fitting (RI) for the SCF, matching options.df of the job.
        Standalone callers keep the old exact-integral default (False); the
        PySCF adapter always passes its resolved value.
    callback : callable, optional
        callback(index, point) is called after every finished point, where
        point is the dict stored in result["points"][index].

    Returns
    -------
    dict
        {"kind", "indices", "points", "barrier_kcal", "min_index", "units",
        "warnings", "meta"}.

        Every element of "points" is a dict with

        value (measured coordinate), energy (Hartree), converged (bool),
        constraint_ok (bool), geometry (list of [x, y, z] in Angstrom), seconds
        (wall clock), plus target, deviation (value - target) and scf_converged.

        constraint_ok is measured on the returned geometry, not taken from the
        optimiser: abs(deviation) <= _DEV_TOL[kind].  converged is True only
        when the optimiser converged, the final SCF converged, value and energy
        are available and constraint_ok holds.

        barrier_kcal is (max energy - min energy) * 627.5095 over the points
        with a finite energy, min_index the index of the lowest point, units a
        dict of unit labels, warnings a list of human-readable strings and meta
        the run settings and wall time (meta["constraint_tol"] repeats the
        tolerance used for this kind).

    Notes
    -----
    Points are computed sequentially and each one starts from the previous
    converged geometry (rigidly placed on the new target first).  A point that
    fails to converge keeps its last energy and geometry, is flagged with
    converged=False and does not abort the scan.  A point whose measured
    constraint deviates by more than the tolerance is rejected the same way: it
    keeps its energy, geometry and deviation for diagnostics, but is flagged
    converged=False and is not used as the starting geometry of the next point.
    """
    spec = _spec_from(mol)
    if spec.mult != 1:
        raise ValueError("PES scan supports closed-shell molecules only "
                         "(mult == 1), got mult=%d" % spec.mult)
    gaps = [float(np.linalg.norm(spec.coords[i] - spec.coords[j]))
            for i in range(spec.n_atoms) for j in range(i + 1, spec.n_atoms)]
    if gaps and min(gaps) < 0.4:
        raise ValueError("the starting geometry has two atoms only %.3f Angstrom "
                         "apart; check the coordinates" % min(gaps))
    kind, size = _normalise_kind(kind)
    if spec.n_atoms < size:
        raise ValueError("kind=%s needs %d atoms, the molecule has %d"
                         % (kind, size, spec.n_atoms))
    indices = _normalise_indices(indices, size, spec.n_atoms)
    targets = _normalise_points(points, kind)
    maxsteps = _positive_int(maxsteps, "maxsteps")
    grid = _grid_level(grid)
    conv_tol = _positive_float(conv_tol, "conv_tol")
    max_cycle = _positive_int(max_cycle, "max_cycle")
    df = _as_bool(df)
    scf_options = {"grid": grid, "conv_tol": conv_tol, "max_cycle": max_cycle,
                   "df": df}
    optimize = bool(optimize)
    if callback is not None and not callable(callback):
        raise ValueError("callback must be callable or None")
    basis = _basis_name(basis)
    cart = _needs_cart(basis)
    threads = _set_threads(nproc)

    initial = _internal_value(spec.coords, kind, indices)
    if not math.isfinite(initial):
        raise ValueError("the starting geometry is degenerate: cannot evaluate "
                         "a %s for indices %r" % (kind, list(indices)))

    warnings = []
    tolerance = _DEV_TOL[kind]
    if not optimize:
        warnings.append("optimize=False: rigid scan, only the scanned coordinate is "
                        "set and every other coordinate stays at the input geometry")

    base = np.array(spec.coords, dtype=float, copy=True)
    chain = np.array(spec.coords, dtype=float, copy=True)
    # Internal worker-only argument: the worker independently rechecks every
    # supplied prefix energy, constraint and projected gradient.
    result_points = list(_verified_prefix or ())
    if result_points and optimize:
        chain = np.array(result_points[-1]["geometry"], dtype=float, copy=True)
    if len(result_points) > len(targets):
        raise ValueError("verified scan prefix exceeds target count")
    directory, log_ini = _prepare_scratch()
    started = time.perf_counter()
    try:
        for index in range(len(result_points), len(targets)):
            target = targets[index]
            point_started = time.perf_counter()
            warning_start = len(warnings)
            origin = chain if optimize else base
            placed, placed_ok = _place(origin, kind, indices, target)
            if not placed_ok:
                warnings.append(
                    "point %d (target %.4f): rigid placement failed (degenerate "
                    "geometry); starting from the previous geometry" % (index, target))
            tag = "%03d" % index
            if optimize:
                outcome = _optimise_point(
                    spec, placed, kind, indices, target, method=method, basis=basis,
                    cart=cart, maxsteps=maxsteps, directory=directory, tag=tag,
                    log_ini=log_ini, scf_options=scf_options)
                geometry = np.asarray(outcome["geometry"], dtype=float)
                converged = bool(outcome["converged"])
                if outcome["error"]:
                    warnings.append("point %d (target %.4f): optimizer raised %s"
                                    % (index, target, outcome["error"]))
                if not converged:
                    warnings.append(
                        "point %d (target %.4f): constrained optimisation did not "
                        "converge in %d steps; last energy and geometry kept"
                        % (index, target, maxsteps))
                step_scf = outcome["scf_ok"]
            else:
                geometry = placed
                converged = bool(placed_ok)
                step_scf = None
            if not np.isfinite(geometry).all():
                warnings.append("point %d (target %.4f): non-finite geometry, the "
                                "previous geometry is used instead" % (index, target))
                geometry = np.array(origin, dtype=float, copy=True)
                converged = False
            try:
                energy, scf_converged = _single_point(
                    spec, geometry, method, basis, cart, scf_options=scf_options)
            except Exception as exc:
                energy, scf_converged = None, False
                warnings.append("point %d (target %.4f): final SCF failed with %s: %s"
                                % (index, target, type(exc).__name__, exc))
            if step_scf is False:
                warnings.append("point %d (target %.4f): an intermediate SCF step did "
                                "not converge" % (index, target))
            if not scf_converged:
                warnings.append("point %d (target %.4f): SCF did not converge, the "
                                "energy is unreliable" % (index, target))

            # -180 and +180 are the same conformation: _constraint_report keeps
            # the measured dihedral on the branch nearest to the target so that a
            # scan through 180 degree does not flip the sign of the deviation.
            value, deviation, constraint_ok, _ = _constraint_report(
                geometry, kind, indices, target)
            if value is None:
                warnings.append("point %d (target %.4f): the optimised geometry is "
                                "degenerate, the %s cannot be measured"
                                % (index, target, kind))
            elif not constraint_ok:
                warnings.append(
                    "point %d (target %.4f): constraint deviation %.4f %s exceeds "
                    "the tolerance %.4f %s; the point is rejected (converged=False) "
                    "and is not used as the starting geometry of the next point"
                    % (index, target, deviation, _VALUE_UNIT[kind],
                       tolerance, _VALUE_UNIT[kind]))

            point = {
                "value": None if value is None else float(value),
                "energy": None if energy is None else float(energy),
                "converged": bool(converged and energy is not None and scf_converged
                                  and value is not None and constraint_ok),
                "constraint_ok": bool(constraint_ok),
                "geometry": np.asarray(geometry, dtype=float).tolist(),
                "seconds": round(time.perf_counter() - point_started, 3),
                "target": float(target),
                "deviation": None if deviation is None else float(deviation),
                "scf_converged": bool(scf_converged),
                "cycles": int(outcome["cycles"]) if optimize else 0,
            }
            result_points.append(point)
            if optimize and point["converged"]:
                chain = np.asarray(geometry, dtype=float).copy()
            if callback is not None:
                if _verified_prefix is None:
                    callback(index, point)
                else:
                    callback(index, point, warnings[warning_start:])
    finally:
        _release_handlers(directory)
        shutil.rmtree(directory, ignore_errors=True)

    usable = [(position, point["energy"]) for position, point in enumerate(result_points)
              if point["energy"] is not None and math.isfinite(point["energy"])]
    min_index = min(usable, key=lambda item: item[1])[0] if usable else None
    # The range of an incomplete or unconverged scan is not the range of
    # the requested curve. Keep the diagnostic points/minimum unchanged.
    barrier = None
    if usable and len(usable) == len(result_points) and all(
            p["converged"] and p["scf_converged"] for p in result_points):
        lo = min(energy for _, energy in usable)
        hi = max(energy for _, energy in usable)
        barrier = (hi - lo) * HARTREE2KCAL

    return {
        "kind": kind,
        "indices": list(indices),
        "points": result_points,
        "barrier_kcal": barrier,
        "min_index": min_index,
        "units": {"value": _VALUE_UNIT[kind], "energy": "hartree",
                  "geometry": "angstrom"},
        "warnings": warnings,
        "meta": {
            "method": str(method),
            "basis": basis,
            "optimize": optimize,
            "cart": cart,
            "charge": spec.charge,
            "mult": spec.mult,
            "n_atoms": spec.n_atoms,
            "nproc": threads,
            "maxsteps": maxsteps,
            "grid": grid,
            "conv_tol": conv_tol,
            "max_cycle": max_cycle,
            "df": df,
            "constraint_tol": tolerance,
            "elapsed_seconds": round(time.perf_counter() - started, 3),
        },
    }
