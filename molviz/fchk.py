"""Read Gaussian formatted checkpoint sections without a Gaussian runtime."""
from pathlib import Path
import math
import re

from . import elements
from .structure import Molecule

BOHR = 0.52917721092
_SYMS = {elements.znum(symbol): symbol for symbol in elements.symbols()}
_FIELD = re.compile(r"^(.+?)\s+([IRCLH])\s+(?:(N)\s*=\s*(\d+)|(.*))$")
_WIDTH = {"I": 12, "R": 16, "C": 12, "L": 1, "H": 8}


def _value(text, kind):
    value = text.strip()
    if kind == "I":
        return int(value)
    if kind == "R":
        number = float(value.replace("D", "E").replace("d", "e"))
        if not math.isfinite(number):
            raise ValueError("nonfinite value")
        return number
    if kind == "L" and value not in {"T", "F"}:
        raise ValueError("expected logical T/F")
    return value


def _row(line, kind):
    if kind in {"I", "R", "L"}:
        try:
            return [_value(value, kind) for value in line.split()]
        except ValueError:
            pass
    width = _WIDTH[kind]
    if len(line) % width:
        raise ValueError("bad fixed-width field")
    return [_value(line[i:i+width], kind) for i in range(0, len(line), width)]


def parse_text(text):
    lines = text.splitlines()
    if len(lines) < 2:
        raise ValueError("fchk line 1: missing title and method header")
    sections = {}
    positions = {}
    i = 2
    while i < len(lines):
        line = lines[i]
        i += 1
        if not line.strip():
            continue
        field = _FIELD.fullmatch(line)
        if field is None:
            raise ValueError(f"fchk line {i}: malformed field header")
        label, kind, array, count, scalar = field.groups()
        label = label.strip().casefold()
        # No repeatable labels in the supported single-record schema.
        # Arrays span data rows under a single header.
        if label in positions:
            raise ValueError(f"fchk line {i}: duplicate {label}, first at line {positions[label]}")
        positions[label] = i
        try:
            if array:
                n = int(count)
                data = []
                while len(data) < n:
                    if i >= len(lines):
                        raise ValueError("truncated array")
                    row = lines[i]
                    i += 1
                    data.extend(_row(row, kind))
                if len(data) != n:
                    raise ValueError(f"expected {n} values, got {len(data)}")
            else:
                data = _value(scalar, kind)
        except ValueError as exc:
            raise ValueError(f"fchk line {i} ({label}): {exc}") from exc
        sections[label] = data

    numbers = sections.get("atomic numbers")
    natoms = sections.get("number of atoms")
    if natoms is None and isinstance(numbers, list):
        natoms = len(numbers)
    xyz = sections.get("current cartesian coordinates")
    for name, data, expected in (("atomic numbers", numbers, natoms),
                                  ("current cartesian coordinates", xyz,
                                   None if natoms is None else 3 * natoms)):
        if data is not None and (not isinstance(data, list) or
                                 (expected is not None and len(data) != expected)):
            raise ValueError(f"fchk line {positions[name]}: {name} count mismatch")
    if xyz is not None and len(xyz) % 3:
        raise ValueError(f"fchk line {positions['current cartesian coordinates']}: incomplete coordinate")
    energy = sections.get("total energy", sections.get("scf energy"))
    orbital_energies = {spin: sections[f"{spin} orbital energies"]
                        for spin in ("alpha", "beta") if f"{spin} orbital energies" in sections}
    basis = _basis(sections)
    return dict(title=lines[0].strip(), natoms=natoms, atomic_numbers=numbers,
                coords=None if xyz is None else [[v * BOHR for v in xyz[i:i+3]]
                                                 for i in range(0, len(xyz), 3)],
                charge=sections.get("charge"), multiplicity=sections.get("multiplicity"),
                energy=energy, mulliken_charges=sections.get("mulliken charges"),
                orbital_energies=orbital_energies or None, basis=basis)


def _basis(fields):
    names = ("shell types", "number of primitives per shell", "shell to atom map",
             "primitive exponents", "contraction coefficients", "p(s=p) contraction coefficients")
    if not any(name in fields for name in names):
        return None
    result = {name.replace(" ", "_"): fields.get(name) for name in names}
    types, counts, centers = (fields.get(name) for name in names[:3])
    if all(isinstance(data, list) for data in (types, counts, centers)) and len(types) == len(counts) == len(centers):
        shells = []
        offset = 0
        for kind, count, center in zip(types, counts, centers):
            shell = dict(type=kind, angular_momentum=[0, 1] if kind == -1 else abs(kind), center=center)
            for name, key in zip(names[3:], ("exponents", "coefficients", "p_coefficients")):
                values = fields.get(name)
                shell[key] = values[offset:offset+count] if isinstance(values, list) else None
            offset += count
            shells.append(shell)
        result["shells"] = shells
    return result


def parse(path):
    return parse_text(Path(path).read_text(encoding="utf-8-sig"))


def molecule(data):
    result = Molecule()
    result.title = data["title"]
    if data["atomic_numbers"] is None or data["coords"] is None or not data["coords"]:
        raise ValueError("fchk geometry requires atomic numbers and Cartesian coordinates")
    for number, xyz in zip(data["atomic_numbers"], data["coords"], strict=True):
        if number not in _SYMS:
            raise ValueError(f"Unsupported fchk atomic number {number}")
        result.add_atom(_SYMS[number], xyz)
    if data["charge"] is not None:
        result.charge = data["charge"]
    if data["multiplicity"] is not None:
        result.mult = data["multiplicity"]
    result.calculation_data = data
    return result
