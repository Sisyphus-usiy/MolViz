"""Molden structures and harmonic vibrations."""
from pathlib import Path
import hashlib
import json
import math
import re

from . import elements
from .fchk import BOHR
from .structure import Molecule

_SECTION = re.compile(r"^\s*\[([^\]]+)\]\s*(.*)$")


def _numbers(parts):
    values = [float(value.replace("D", "E").replace("d", "e")) for value in parts]
    if not all(map(math.isfinite, values)):
        raise ValueError("nonfinite number")
    return values


def _unit(raw):
    name = raw.strip("() ").casefold()
    if name in {"angs", "ang", "angstrom", "angstroms"}:
        return 1.0
    if name in {"au", "a.u.", "bohr", ""}:
        return BOHR
    raise ValueError(f"unsupported atom unit {raw!r}")


_ANGULAR = re.compile(r"(?:\d+[dfghik])+")


def _block_digest(mol):
    data = mol.calculation_data
    geometry = [(a.sym, a.xyz.tolist()) for a in mol.atoms]
    state = (geometry, data.get("basis_lines"), data.get("orbitals"), data.get("molden_blocks"))
    return hashlib.sha256(json.dumps(state, allow_nan=False).encode()).hexdigest()


def _checked_blocks(mol):
    data = mol.calculation_data
    if not any(data.get(k) is not None for k in
               ("basis_lines", "orbitals", "molden_blocks", "molden_digest")):
        return ()
    if not data.get("molden_blocks") or data.get("molden_digest") != _block_digest(mol):
        raise ValueError("Molden geometry or GTO/MO data changed or missing, cannot preserve blocks")
    return data["molden_blocks"]


def parse_text(text):
    mol = Molecule()
    modes = []
    frequencies = []
    sections = {"gto": [], "mo": []}
    blocks = []
    capture = False
    conventions = {}
    geometries = {"atoms": [], "fr-coord": []}
    headers = {}
    section = None
    atom_unit = BOHR
    mode = None
    for n, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith(("#", "!")):
            if capture:
                blocks.append(raw)
            continue
        try:
            match = _SECTION.fullmatch(line)
            if match:
                section, option = match.groups()
                section = section.casefold().strip()
                marker = section.replace(" ", "")
                capture = section in sections or bool(_ANGULAR.fullmatch(marker))
                if capture:
                    blocks.append(raw)
                    for count, shell in re.findall(r"(\d+)([dfghik])", marker):
                        if conventions.setdefault(shell, count) != count:
                            raise ValueError(f"conflicting Molden angular conventions for {shell}")
                if section in geometries or section in sections:
                    if section in headers:
                        raise ValueError(f"duplicate [{section}], first at line {headers[section]}")
                    headers[section] = n
                if section == "atoms":
                    atom_unit = _unit(option)
                continue
            if capture:
                blocks.append(raw)
            cols = line.split()
            if section in {"atoms", "fr-coord"}:
                symbol = re.sub(r"\d+$", "", cols[0])
                if len(cols) not in (4, 6) or not elements.is_element(symbol):
                    raise ValueError("expected element and three coordinates")
                unit = BOHR if section == "fr-coord" else atom_unit
                coords = [value * unit for value in _numbers(cols[-3:])]
                rows = geometries[section]
                if len(cols) == 6:
                    if int(cols[1]) != len(rows) + 1:
                        raise ValueError(f"expected atom index {len(rows) + 1}")
                    if int(cols[2]) != elements.znum(symbol):
                        raise ValueError(f"atomic number {cols[2]} conflicts with {symbol}")
                rows.append((symbol, coords, n))
            elif section == "freq":
                frequencies.extend(_numbers(cols))
            elif section == "fr-norm-coord":
                if cols[0].lower() == "vibration":
                    mode = []
                    modes.append(mode)
                elif mode is None or len(cols) != 3:
                    raise ValueError("expected vibration header or three displacements")
                else:
                    mode.append(_numbers(cols))
            elif section in sections:
                sections[section].append(line)
        except ValueError as exc:
            raise ValueError(f"Molden line {n}: {exc}") from exc
    atoms = geometries["atoms"]
    frame = geometries["fr-coord"]
    for key, rows in sections.items():
        if key in headers and not rows:
            raise ValueError(f"Molden line {headers[key]}: empty [{key}]")
    if "atoms" in headers and "fr-coord" in headers:
        if len(atoms) != len(frame):
            raise ValueError(f"Molden line {headers['fr-coord']}: FR-COORD count {len(frame)} "
                             f"differs from Atoms count {len(atoms)} at line {headers['atoms']}")
        for (sym, xyz, row), (other, position, fr_row) in zip(atoms, frame):
            # Allow rounding to six decimal places after Bohr conversion.
            if sym.casefold() != other.casefold() or any(
                    abs(a - b) > 1e-6 for a, b in zip(xyz, position)):
                raise ValueError(f"Molden line {fr_row}: FR-COORD element or position "
                                 f"conflicts with Atoms line {row}")
    for symbol, coords, _ in atoms or frame:
        mol.add_atom(symbol, coords)
    if not mol.atoms:
        raise ValueError("Molden geometry missing")
    if modes and (len(modes) != len(frequencies) or any(len(mode) != len(mol.atoms) for mode in modes)):
        raise ValueError("Molden normal mode count or dimensions do not match geometry and frequencies")
    mol.calculation_data = dict(frequencies=frequencies or None, normal_modes=modes or None,
                                basis_lines=sections["gto"] or None, orbitals=sections["mo"] or None)
    if blocks:
        mol.calculation_data["molden_blocks"] = tuple(blocks)
        mol.calculation_data["molden_digest"] = _block_digest(mol)
    return mol


def read(path):
    return parse_text(Path(path).read_text(encoding="utf-8-sig"))


def format_frequencies(mol, frequencies, modes=None):
    frequencies = _numbers([str(value) for value in frequencies])
    lines = ["[Molden Format]", "[Atoms] Angs"]
    for i, atom in enumerate(mol.atoms, 1):
        x, y, z = atom.xyz
        lines.append(f"{atom.sym} {i} {elements.znum(atom.sym)} {x:.17g} {y:.17g} {z:.17g}")
    lines.extend(_checked_blocks(mol))
    lines.extend(["[FREQ]", *(f"{f:.12g}" for f in frequencies), "[FR-COORD]"])
    for atom in mol.atoms:
        x, y, z = atom.xyz / BOHR
        lines.append(f"{atom.sym} {x:.17g} {y:.17g} {z:.17g}")
    if modes is not None:
        if len(modes) != len(frequencies):
            raise ValueError("Molden mode and frequency counts differ")
        lines.append("[FR-NORM-COORD]")
        for i, mode in enumerate(modes, 1):
            if len(mode) != len(mol.atoms) or any(len(row) != 3 for row in mode):
                raise ValueError("Molden normal mode must have shape (natoms, 3)")
            lines.append(f"vibration {i}")
            for row in mode:
                lines.append(" ".join(f"{num:.12g}" for num in _numbers([str(v) for v in row])))
    return "\n".join(lines) + "\n"


def write_frequencies(mol, path, frequencies, modes=None):
    Path(path).write_text(format_frequencies(mol, frequencies, modes), encoding="utf-8")
