"""Export structures and recorded calculation data."""
from collections import Counter
import csv
import io
import json
import math
import sys
from pathlib import Path

from . import bonds, elements, molden, orca, parsers
from .structure import Molecule


# SDF V2000 的 counts 行是 3 位字段，超过 999 就会把后面所有列挤错位；PDB 的
# serial 字段本身是 5 位，这里沿用同一个上限，让两种结构化格式的行为一致。
# 超限直接报错退出，绝不截断、也不写出字段错行的坏文件。
V2000_LIMIT = 999


class ExportLimitError(ValueError):
    """结构化格式放不下这份分子（原子/键数或坐标超出字段宽度）。"""


class ChargeMismatchError(ExportLimitError):
    """SDF 只能记录逐原子形式电荷，总电荷和逐原子电荷对不上时拒绝导出。"""


def _limit(name, label, count):
    if count > V2000_LIMIT:
        raise ExportLimitError(
            "%s 最多支持 %d 个%s，当前有 %d 个；请改用 xyz/json 导出"
            % (name, V2000_LIMIT, label, count))


def _bond_rows(mol):
    """返回 [(i, j, order)]（0 基）。键级优先取 mol.bond_orders，其次三元组，缺省 1。"""
    orders = getattr(mol, "bond_orders", None) or {}
    rows = []
    for bond in mol.bonds:
        i, j = int(bond[0]), int(bond[1])
        order = int(bond[2]) if len(bond) > 2 else 1
        order = int(orders.get((min(i, j), max(i, j)), orders.get((i, j), order)))
        rows.append((i, j, order if 1 <= order <= 4 else 1))
    return rows


def _title(mol):
    for text in (mol.title, mol.comment):
        first = str(text or "").strip().splitlines()
        if first:
            return first[0]
    return "MolViz export"


def _pdb_name(symbol):
    """PDB 原子名：单字母元素右移一列（" O  "），双字母左对齐（"CL  "）。"""
    symbol = symbol.upper()
    if len(symbol) == 1:
        return (" " + symbol).ljust(4)
    return symbol.ljust(4)[:4]


def _pdb_coord(value):
    text = "%8.3f" % value
    if len(text) != 8:
        raise ExportLimitError(
            "PDB 坐标超出 ±9999.999 Å 的字段宽度：%r" % (value,))
    return text


def format_pdb(mol, *, declared_charge=None):
    """单帧标准 PDB：HETATM（resName=MOL、链 A、残基 1）+ CONECT + END。

    坐标保留 3 位小数；CONECT 用 1-based 序号，每行最多 4 个邻居（PDB 定长
    字段），邻居数超过 4 的原子会拆成多行、每行重复该原子序号。不写 MODEL/
    ENDMDL 多帧。键级不在 PDB 里编码（CONECT 只表示连接关系）。
    本导出只写空的电荷列；已知带电结构不能当作中性坐标导出。
    """
    atoms = mol.atoms
    if declared_charge is not None and type(declared_charge) is not int:
        raise ValueError("Result geometry requires an integer charge")
    if declared_charge or mol.charge or any(atom.charge for atom in atoms):
        raise ExportLimitError(
            "PDB 导出不保留总电荷或逐原子形式电荷；已知带电结构不能导出为 PDB。"
            "请保留原始带电结构；仅当形式电荷齐全且总和一致时，才可改用 SDF。")
    bonds = _bond_rows(mol)
    _limit("PDB", "原子", len(atoms))
    _limit("PDB", "化学键", len(bonds))
    lines = []
    for serial, atom in enumerate(atoms, 1):
        lines.append("HETATM%5d %s MOL A%4d    %s%s%s%6.2f%6.2f          %2s  "
                     % (serial, _pdb_name(atom.sym), 1,
                        _pdb_coord(float(atom.xyz[0])),
                        _pdb_coord(float(atom.xyz[1])),
                        _pdb_coord(float(atom.xyz[2])), 1.0, 0.0,
                        elements.norm(atom.sym).upper()))
    neighbours = {}
    for i, j, _order in bonds:
        neighbours.setdefault(i, []).append(j)
        neighbours.setdefault(j, []).append(i)
    for i in range(len(atoms)):
        partners = sorted(set(neighbours.get(i, ())))
        for start in range(0, len(partners), 4):
            lines.append("CONECT%5d%s" % (
                i + 1, "".join("%5d" % (j + 1) for j in partners[start:start + 4])))
    lines.append("END")
    return "\n".join(lines) + "\n"


def _sdf_coord(value):
    text = "%10.4f" % value
    if len(text) != 10:
        raise ExportLimitError(
            "SDF 坐标超出 ±999999.9999 Å 的字段宽度：%r" % (value,))
    return text


def format_sdf(mol):
    """单帧 SDF V2000：标题/程序名/注释 + counts + 原子块 + 键块 + M  CHG +
    M  END + $$$$。

    键块 1-based，键级优先取 mol.bond_orders（其次键三元组），缺省 1。
    逐原子形式电荷写进 M  CHG（每行最多 8 对，索引 1 基）；全中性时不写，
    保持没有电荷信息的文件仍是原来的 7 行结构。总电荷 mol.charge 和逐原子
    电荷之和对不上时直接拒绝：SDF 没有单独的总电荷字段，静默写出去就等于
    把电荷丢了。
    """
    unsupported = getattr(mol, "_sdf_unsupported_bond_types", ())
    if unsupported:
        raise ExportLimitError(
            "SDF 含不支持无损导出的键型：%s（可改为仅导出 XYZ 坐标）"
            % ", ".join(map(str, unsupported)))
    atoms = mol.atoms
    bonds = _bond_rows(mol)
    _limit("SDF", "原子", len(atoms))
    _limit("SDF", "化学键", len(bonds))
    charges = [int(getattr(atom, "charge", 0) or 0) for atom in atoms]
    declared = int(getattr(mol, "charge", 0) or 0)
    total = sum(charges)
    if total != declared:
        raise ChargeMismatchError(
            "SDF 只能记录逐原子形式电荷：这份分子的总电荷是 %+d，逐原子形式电荷"
            "合计 %+d。请先给每个原子指定形式电荷（或把总电荷改成一致），"
            "否则导出会丢掉电荷信息。" % (declared, total))
    lines = [_title(mol), "MolViz", ""]
    counts = (len(atoms), len(bonds), 0, 0, 0, 0, 0, 0, 0, 0, 999)
    lines.append("".join("%3d" % value for value in counts) + " V2000")
    for atom in atoms:
        lines.append("%s%s%s %-3s%2d%s" % (
            _sdf_coord(float(atom.xyz[0])), _sdf_coord(float(atom.xyz[1])),
            _sdf_coord(float(atom.xyz[2])), elements.norm(atom.sym), 0,
            "".join("%3d" % 0 for _ in range(11))))
    for i, j, order in bonds:
        lines.append("%3d%3d%3d%3d%3d%3d%3d" % (i + 1, j + 1, order, 0, 0, 0, 0))
    charged = [(index, charge) for index, charge in enumerate(charges, 1) if charge]
    for start in range(0, len(charged), 8):
        chunk = charged[start:start + 8]
        lines.append("M  CHG%3d%s" % (
            len(chunk), "".join("%4d%4d" % pair for pair in chunk)))
    lines.append("M  END")
    lines.append("$$$$")
    return "\n".join(lines) + "\n"


def embedded_geometry(data):
    """Read an export --format json snapshot without dereferencing old job paths.

    A malformed snapshot is not an invitation to load a similarly named file
    next to it. Legacy job results without inline coordinates still use final.
    """
    if "coordinate_unit" not in data and not ("symbols" in data and "coords" in data):
        return None
    if data.get("coordinate_unit") != "angstrom":
        raise ValueError("Embedded geometry requires coordinate_unit=angstrom")
    symbols, coords = data.get("symbols"), data.get("coords")
    if (not isinstance(symbols, list) or not symbols or not isinstance(coords, list)
            or len(symbols) != len(coords)):
        raise ValueError("Embedded geometry requires matching symbols and coords")
    mol = Molecule()
    mol.fmt = "JSON"
    for symbol, xyz in zip(symbols, coords):
        if not isinstance(symbol, str) or not elements.is_element(symbol):
            raise ValueError("Invalid element in embedded geometry")
        if (not isinstance(xyz, list) or len(xyz) != 3
                or not all(type(v) in (int, float) and math.isfinite(v) for v in xyz)):
            raise ValueError("Embedded geometry requires three finite numbers per atom")
        mol.add_atom(symbol, xyz)
    if data.get("charge") is not None:
        if type(data["charge"]) is not int:
            raise ValueError("Embedded geometry requires an integer charge")
        mol.charge = data["charge"]
    return mol


def _load(source, needs_geometry):
    if source.is_dir():
        source = source / "result.json"
    suffix = source.suffix.lower()
    if suffix == ".json":
        data = json.loads(source.read_text(encoding="utf-8-sig"))
        if not isinstance(data, dict):
            raise ValueError("Expected a result JSON object")
        mol = None
        if needs_geometry:
            mol = embedded_geometry(data)
            if mol is not None:
                return source, mol, data
            final = (data.get("geometry") or {}).get("final")
            if not final:
                raise ValueError("Result has no final geometry")
            geometry = (source.parent / str(final).replace("\\", "/")).resolve()
            if not geometry.is_relative_to(source.parent.resolve()):
                raise ValueError("Result geometry path escapes the job directory")
            mol = parsers.read(geometry)
        return source, mol, data
    if not needs_geometry and suffix in {".out", ".log", ".orca"}:
        from . import gout
        text = source.read_text(encoding="utf-8", errors="replace")
        if suffix != ".orca" and "Gaussian" in text and "SCF Done:" in text:
            return source, None, gout.parse_text(text)
        if suffix == ".orca" or orca.looks_like(text):
            return source, None, orca.parse_text(text)
    mol = parsers.read(source)
    return source, mol, mol.calculation_data


def imaginary_values(data, frequencies):
    """An accepted empty list is meaningful. Infer only for legacy records."""
    for key in ("imaginary", "imaginary_frequencies"):
        values = data.get(key)
        if isinstance(values, (list, tuple)):
            return values
    reaction = data.get("job_type") in ("ts", "irc") or data.get("saddle_order") is not None
    threshold = 0.0 if reaction else -1.0
    return [v for v in frequencies if v < threshold]


def imaginary_indices(frequencies, accepted):
    """Match raw mode values before formatting, preserving multiplicity."""
    pending = Counter(v for v in accepted if type(v) in (int, float))
    indices = set()
    for i, value in enumerate(frequencies, 1):
        if pending[value] > 0:
            indices.add(i)
            pending[value] -= 1
    return frozenset(indices)


def _csv(source, data):
    frequencies = data.get("frequencies") or []
    error = data.get("error")
    timing = data.get("timing") or {}
    stream = io.StringIO(newline="")
    writer = csv.writer(stream)
    writer.writerow(("source", "energy", "converged", "imaginary_count",
                     "frequency_count", "seconds", "error_code"))
    writer.writerow((str(source), data.get("energy"),
                     data.get("converged", data.get("optimization_completed")),
                     len(imaginary_values(data, frequencies)) if frequencies else None,
                     len(frequencies) if frequencies else None,
                     timing.get("wall_s", timing.get("elapsed_s")),
                     error.get("code") if isinstance(error, dict) else None))
    return stream.getvalue()


def diagnostic_pyscf_geometry(data):
    """Known rejected native outcome; preserve coordinates, not solver comments."""
    return data.get("engine") == "pyscf" and (
        data.get("state") in ("failed", "cancelled") or data.get("ok") is False
    )


def cmd_export(args):
    source, mol, data = _load(Path(args.input), args.format != "csv")
    target = Path(args.output)
    diagnostic = False
    if args.format == "csv":
        output = _csv(source, data)
    elif args.format == "molden":
        if data is not mol.calculation_data and any(
                data.get(key) is not None for key in ("basis_lines", "orbitals", "molden_blocks")):
            raise ValueError("Molden GTO/MO cannot be verified against separate result geometry")
        output = molden.format_frequencies(mol, data.get("frequencies") or [],
                                          data.get("normal_modes"))
    elif args.format == "xyz":
        atoms = [f"{atom.sym} " + " ".join(f"{v:.12g}" for v in atom.xyz) for atom in mol.atoms]
        diagnostic = diagnostic_pyscf_geometry(data)
        title = "MolViz trial geometry (not accepted; diagnostic only)" if diagnostic else mol.title
        output = "\n".join([str(mol.n_atoms()), title, *atoms]) + "\n"
    elif args.format in ("pdb", "sdf"):
        # Linked XYZ carries no total charge. Apply explicit result metadata
        # before the SDF writer checks it against atom-level formal charges.
        if args.format == "sdf" and source.suffix.lower() == ".json" and mol.fmt != "JSON":
            declared_charge = data.get("charge")
            if declared_charge is not None:
                if type(declared_charge) is not int:
                    raise ValueError("Result geometry requires an integer charge")
                if declared_charge:
                    mol.charge = declared_charge
        try:
            if mol.fmt == "JSON":
                _limit(args.format.upper(), "原子", mol.n_atoms())
                bonds.apply(mol)
            if args.format == "pdb":
                # A linked XYZ has no charge field of its own. Treat known
                # result charge as a guard, not as a charge to assign.
                recorded_charge = data.get("charge") if source.suffix.lower() == ".json" else None
                output = format_pdb(mol, declared_charge=recorded_charge)
            else:
                output = format_sdf(mol)
        except ExportLimitError as exc:
            print("错误：" + str(exc), file=sys.stderr)
            return 1
    else:
        if getattr(mol, "_sdf_unsupported_bond_types", ()):
            print("警告：便携 JSON 只保留坐标，不保留原始 SDF 键型；"
                  "再次导出 SDF 时只能推断连接。", file=sys.stderr)
        record = dict(data, symbols=[atom.sym for atom in mol.atoms],
                      coords=mol.coords().tolist(), coordinate_unit="angstrom")
        if mol.fmt in ("GJF", "COM", "INP"):
            record.update(charge=mol.charge, mult=mol.mult)
        output = json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    try:
        with target.open("w" if args.force else "x", encoding="utf-8", newline="") as out:
            out.write(output)
    except FileExistsError:
        print(f"Destination exists: {target}; use --force to overwrite.")
        return 4
    receipt = {"output": str(target)}
    if diagnostic:
        receipt["diagnostic_only"] = True
        print("注意：仅导出未通过验收的试探坐标，不代表已优化结构。", file=sys.stderr)
    print(json.dumps(receipt, ensure_ascii=False) if args.json else str(target))
    return 0
