# -*- coding: utf-8 -*-
"""结构文件解析：.gjf/.com、.xyz、.pdb、.mol/.sdf。"""

import math
import os
import re

from . import bonds as bonds_mod
from . import basis, elements
from .structure import Molecule


# ---------------------------------------------------------------- 入口
def read(path):
    ext = os.path.splitext(path)[1].lower()
    gaussian = ext in (".gjf", ".com", ".inp")
    with open(path, "r", encoding="utf-8", errors="replace",
              newline="" if gaussian else None) as fh:
        text = fh.read()

    if gaussian:
        mol = parse_gjf(text)
    elif ext in (".fchk", ".fch"):
        from . import fchk
        mol = fchk.molecule(fchk.parse_text(text.lstrip("\ufeff")))
    elif ext in (".molden", ".molde"):
        from . import molden
        mol = molden.parse_text(text.lstrip("\ufeff"))
    elif ext == ".orca":
        from . import orca
        mol = orca.molecule(orca.parse_text(text))
    elif ext in (".out", ".log"):
        from . import orca
        gaussian = "Gaussian" in text and ("SCF Done:" in text or "orientation:" in text)
        mol = _gaussian_output(text) if gaussian else (
            orca.molecule(orca.parse_text(text)) if orca.looks_like(text) else _try_all(text))
    elif ext == ".xyz":
        mol = parse_xyz(text)
    elif ext == ".pdb":
        mol = parse_pdb(text)
    elif ext in (".mol", ".sdf"):
        mol = parse_sdf(text)
    else:
        mol = _try_all(text)

    mol.path = path
    mol.fmt = ext.lstrip(".").upper() or "?"
    if not mol.bonds:
        bonds_mod.apply(mol)
    return mol


def _gaussian_output(text):
    import re

    from . import gout
    from .fchk import _SYMS

    frames = re.findall(r"(?:Standard|Input) orientation:\s*\n"
                        r"\s*-+\s*\n[^\n]*\n[^\n]*\n\s*-+\s*\n"
                        r"(.*?)\n\s*-+", text, re.S)
    if not frames:
        raise ValueError("Gaussian output has no orientation table")
    mol = Molecule()
    for line in frames[-1].splitlines():
        center, number, atom_type, *xyz = line.split()
        if len(xyz) != 3:
            raise ValueError("Malformed Gaussian orientation table")
        mol.add_atom(_SYMS[int(number)], [float(value) for value in xyz])
    mol.calculation_data = gout.parse_text(text)
    return mol


def _try_all(text):
    for fn in (parse_gjf, parse_xyz, parse_pdb, parse_sdf):
        try:
            m = fn(text)
            if m.n_atoms():
                return m
        except Exception:
            pass
    raise ValueError("无法识别的结构文件")


# ---------------------------------------------------------------- Gaussian 输入
def parse_gjf(text):
    lines = text.splitlines()
    n = len(lines)
    i = 0
    mol = Molecule()

    while i < n and (lines[i].lstrip().startswith(("%", "!"))):
        mol.header.append(lines[i].strip())
        i += 1

    route = []
    while i < n and lines[i].strip():
        route.append(lines[i].strip())
        i += 1
    mol.route = " ".join(route)

    while i < n and not lines[i].strip():
        i += 1
    if i < n:
        mol.title = lines[i].strip()
        i += 1

    while i < n and not lines[i].strip():
        i += 1
    if i < n:
        head = lines[i].replace(",", " ").split()
        if len(head) < 2:
            raise ValueError("GJF 第 %d 行是电荷/多重度行，需要两个整数，实际是 %r"
                             % (i + 1, lines[i].strip()))
        try:
            mol.charge, mol.mult = int(head[0]), int(head[1])
        except ValueError as exc:
            raise ValueError("GJF 第 %d 行的电荷/多重度不是整数：%r"
                             % (i + 1, lines[i].strip())) from exc
        if mol.mult < 1:
            raise ValueError("GJF 第 %d 行的多重度必须 >= 1，实际是 %d"
                             % (i + 1, mol.mult))
        i += 1

    while i < n and not lines[i].strip():
        i += 1
    # 坐标块逐行严格校验：坏行必须报出行号并整份拒绝，不能跳过坏行后
    # 返回"部分分子"——少一个原子的结构和原文件根本不是同一个体系。
    coord_start = i
    while i < n and lines[i].strip():
        number = i + 1
        p = lines[i].split()
        if len(p) < 4:
            raise ValueError("GJF 第 %d 行的坐标字段不足 4 列（元素 x y z）：%r"
                             % (number, lines[i].strip()))
        if not elements.is_element(p[0]):
            raise ValueError("GJF 第 %d 行的元素符号无法识别：%r"
                             % (number, p[0]))
        xyz = tuple(_finite(value, "GJF 第 %d 行的坐标" % number)
                    for value in p[1:4])
        frozen = len(p) > 4 and p[4].startswith("-1")
        mol.add_atom(p[0], xyz, frozen)
        i += 1
    if i == coord_start:
        raise ValueError("GJF 第 %d 行起是坐标块，但一个原子都没读到"
                         % (coord_start + 1))

    # 坐标之后的所有内容都是"附加段"：Gen/GenECP 基组、连接表、
    # ModRedundant、Link1 等。原样保留，重新生成时不能丢。
    tail = lines[i:]
    while tail and not tail[0].strip():
        tail.pop(0)
    while tail and not tail[-1].strip():
        tail.pop()
    if tail:
        mol.gjf_tail = list(tail)
        # 只有 route 明确要求连接表时才把附加段当键表解析；否则 Gen 基组、
        # ModRedundant 的数字行会被误认成键。
        route_text = (mol.route or "").lower()
        if "connectivity" in route_text or "geom=connect" in route_text:
            parsed = _parse_connectivity(tail)
            if parsed:
                mol.bonds = parsed
                mol.bonds_from_file = True

    gen = re.search(r"(?<![\w-])(genecp|gen)(?![\w-])", mol.route, re.I)
    if gen:
        with_ecp = gen[1].lower() == "genecp" or re.search(
            r"\b(?:pseudo|pseudopotential)\s*=\s*read\b", mol.route, re.I)
        start = i
        if re.search(r"geom\s*=\s*connect", mol.route, re.I):
            while start < n and not lines[start].strip():
                start += 1
            while start < n and lines[start].strip():
                start += 1
        _read_gen(lines, start, mol, with_ecp)
        mol._gen_raw_tail = "".join(text.splitlines(keepends=True)[i:])

    # 冻结标记不属于结构签名：改冻结不应让 Gen/连接表附加段失效。
    mol.gjf_atom_signature = tuple(a.sym for a in mol.atoms)
    mol.comment = mol.title
    return mol


def _read_gen(lines, i, mol, with_ecp):
    """Read element-based Gaussian94 cards into PySCF native shell lists."""
    present = {a.sym for a in mol.atoms}
    required_cores = {}

    def fail(msg, at=None):
        raise ValueError(f"Gen 第 {(i if at is None else at) + 1} 行：{msg}")

    def peek():
        return lines[i].strip() if i < len(lines) else ""

    def take():
        nonlocal i
        if not peek():
            fail("意外的空行或文件结束")
        fields = peek().split()
        i += 1
        return fields

    def blanks():
        nonlocal i
        while i < len(lines) and not peek():
            i += 1

    def number(token):
        try:
            value = float(token.upper().replace("D", "E"))
        except ValueError:
            fail("无效数值 " + token, i - 1)
        if not math.isfinite(value):
            fail("数值必须有限", i - 1)
        return value

    def integer(token):
        if not re.fullmatch(r"[+-]?\d+", token):
            fail("需要整数 " + token, i - 1)
        return int(token)

    def centers(mapping):
        fields = take()
        syms = [v.capitalize() for v in fields[:-1]]
        if not syms or fields[-1] != "0":
            fail("需要以 0 结尾的元素列表", i - 1)
        for sym in syms:
            if sym not in present or sym in mapping or syms.count(sym) > 1:
                fail("分子中没有该元素或重复定义 " + sym, i - 1)
        return syms

    blanks()
    while peek():
        if with_ecp and present == mol.gen_basis.keys():
            fail("Gen 基组与 ECP 段之间需要空行")
        syms = centers(mol.gen_basis)
        shells = []
        while peek() != "****":
            fields = take()
            label = fields[0].upper()
            if len(fields) == 1 and not shells and peek() == "****":
                try:
                    entry = basis.require(fields[0], syms)
                    shells = entry.name
                    for sym in syms:
                        if sym in entry.core:
                            required_cores[sym] = (entry.core[sym], i - 1)
                except ValueError as exc:
                    fail(str(exc), i - 1)
                break
            if len(fields) != 3 or label not in (*"SPDFGHI", "SP"):
                fail("无效壳层头 " + " ".join(fields), i - 1)
            count, scale = integer(fields[1]), number(fields[2])
            if count < 1 or scale <= 0:
                fail("原函数数目和缩放因子必须为正", i - 1)
            rows = []
            for _ in range(count):
                values = list(map(number, take()))
                if len(values) != (3 if label == "SP" else 2):
                    fail("壳层系数列数错误", i - 1)
                values[0] *= scale * scale
                if values[0] <= 0 or not math.isfinite(values[0]):
                    fail("指数必须是有限正数", i - 1)
                if min(values[1:]) < 0:
                    fail("此 Gen 子集不支持负收缩系数", i - 1)
                rows.append(values)
            for column, letter in enumerate(label, 1):
                if not any(row[column] for row in rows):
                    fail("壳层收缩系数不能全为零", i - 1)
                shells.append(["SPDFGHI".index(letter)] +
                              [[row[0], row[column]] for row in rows])
        if not shells:
            fail("每个元素至少需要一个壳层")
        i += 1
        mol.gen_basis.update(dict.fromkeys(syms, shells))
    if present != mol.gen_basis.keys():
        fail("缺少基组 " + ", ".join(sorted(present - mol.gen_basis.keys())))
    if with_ecp:
        blanks()
    if with_ecp and not peek() and not required_cores:
        fail("缺少 ECP 段")
    while with_ecp and peek():
        syms = centers(mol.gen_ecp)
        fields = take()
        if len(fields) == 1:
            entry = basis.lookup(fields[0])
            if entry is None or any(sym not in entry.core for sym in syms):
                fail("未找到配套 ECP 芯电子数 " + fields[0], i - 1)
            potential = entry.name
            mol.gen_ecp_core.update({sym: entry.core[sym] for sym in syms})
        elif len(fields) == 3:
            highest, core = map(integer, fields[1:])
            if not 0 <= highest <= 6 or not 0 < core < min(map(elements.znum, syms)):
                fail("ECP 角动量或芯电子数无效", i - 1)
            channels = []
            for l in range(-1, highest):
                title = take()
                expected = "spdfghi"[highest if l == -1 else l]
                if title[0].lower().split("-")[0] != expected and not (
                        l == -1 and title[0].lower() in ("local", "ul")):
                    fail("ECP 势通道顺序无效", i - 1)
                counts = take()
                if len(counts) != 1 or integer(counts[0]) < 1:
                    fail("ECP 项数无效", i - 1)
                powers = [[] for _ in range(7)]
                for _ in range(int(counts[0])):
                    term = take()
                    if len(term) != 3:
                        fail("需要径向幂、指数和系数", i - 1)
                    power = integer(term[0])
                    exponent, coefficient = map(number, term[1:])
                    if not 0 <= power < len(powers) or exponent < 0:
                        fail("ECP 径向幂或指数无效", i - 1)
                    powers[power].append([exponent, coefficient])
                channels.append([l, powers])
            potential = [core, channels]
            mol.gen_ecp_core.update(dict.fromkeys(syms, core))
        else:
            fail("ECP 头缺少芯电子数", i - 1)
        mol.gen_ecp.update(dict.fromkeys(syms, potential))
        blanks()
    for sym, (required, line) in required_cores.items():
        if mol.gen_ecp_core.get(sym) != required:
            fail(f"{sym} 的价电子基组需要 {required} 芯电子 ECP", line)


def _parse_connectivity(conn_lines):
    """Gaussian 连接表：每行是 "原子i 邻居j1 键级1 邻居j2 键级2 …"。

    只有单独一个数字的行表示该原子没有更多邻居（它的键已在别的行写过）。
    """
    out = []
    for ln in conn_lines:
        p = ln.split()
        if len(p) < 2:
            continue
        try:
            i = int(p[0])
        except ValueError:
            continue
        k = 1
        while k < len(p):
            try:
                j = int(p[k])
            except ValueError:
                break
            if i > 0 and j > 0:
                out.append((i - 1, j - 1))
            # 若下一个 token 是键级（浮点），跳过它
            if k + 1 < len(p):
                try:
                    float(p[k + 1])
                except ValueError:
                    k += 1
                    continue
                k += 2
            else:
                k += 1
    return out


def _finite(value, where):
    """把坐标字段转成浮点；非数值或 NaN/Inf 都报错，绝不静默放过。"""
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError("%s不是数值：%r" % (where, value)) from None
    if not math.isfinite(number):
        raise ValueError("%s不是有限数值：%r" % (where, value))
    return number


# ---------------------------------------------------------------- XYZ
def parse_xyz(text):
    lines = text.splitlines()
    mol = Molecule()
    if not lines:
        raise ValueError("XYZ 文件是空的：缺少原子数行")
    try:
        n = int(lines[0].split()[0])
    except (ValueError, IndexError):
        raise ValueError("XYZ 首行不是原子数：%r" % (lines[0].strip(),))
    if n < 0:
        raise ValueError("XYZ 首行的原子数不能为负：%r" % (lines[0].strip(),))
    # 声明几个原子就必须恰好有几行坐标：少了是坏文件，多了是声明错了。
    # 老代码按声明数切片，少行时静默返回"部分分子"。
    if len(lines) < 2 + n:
        raise ValueError("XYZ 首行声明 %d 个原子，但后面只有 %d 行坐标"
                         % (n, max(0, len(lines) - 2)))
    if len(lines) > 1:
        mol.title = lines[1].strip()
    for offset in range(n):
        number = offset + 3          # 1 基行号
        ln = lines[2 + offset]
        p = ln.split()
        if len(p) < 4:
            raise ValueError("XYZ 第 %d 行的字段不足 4 列（元素 x y z）：%r"
                             % (number, ln.strip()))
        if not elements.is_element(p[0]):
            raise ValueError("XYZ 第 %d 行的元素符号无法识别：%r"
                             % (number, p[0]))
        xyz = tuple(_finite(value, "XYZ 第 %d 行的坐标" % number)
                    for value in p[1:4])
        mol.add_atom(p[0], xyz)
    for index in range(2 + n, len(lines)):
        if lines[index].strip():
            raise ValueError("XYZ 首行声明 %d 个原子，但第 %d 行还有多余的坐标：%r"
                             % (n, index + 1, lines[index].strip()))
    return mol


# ---------------------------------------------------------------- PDB
def _pdb_element(line, name, number):
    """按 PDB 的列对齐规则判断元素，元素列缺失时也不把 Cα 当成钙。

    PDB 里原子名的第 13 列（索引 12）是不是空格决定列对齐：
    - 第 13 列是空格 → 名字从第 14 列开始，元素是单字母。蛋白的 " CA "
      （Cα）就是这种布局，元素只能是 C。
    - 第 13 列是字母 → 才可能是两字母元素（Ca/Cl/Na/Fe 等），也兼容
      "HD11" 这种首字母单元素、后面是编号的名字。
    元素列（77-78）优先；非空但无效时拒绝，仅空列可按旧格式推断。
    """
    elem = line[76:78].strip()
    if elem:
        if not elements.is_element(elem):
            raise ValueError("PDB 第 %d 行的元素列（77-78）无效：%r；请修正后再导入"
                             % (number, elem))
        return elements.norm(elem)
    letters = "".join(ch for ch in name if ch.isalpha())
    if not letters:
        return ""
    if line[12:13].strip():
        candidates = (letters[:2], letters[:1])
    else:
        candidates = (letters[:1],)
    for candidate in candidates:
        if elements.is_element(candidate):
            return elements.norm(candidate)
    return ""


def parse_pdb(text):
    mol = Molecule()
    model_seen = in_model = unwrapped_atoms = False
    sites = {}
    for number, ln in enumerate(text.splitlines(), 1):
        record = ln[:6].strip()
        if record == "MODEL":
            if model_seen:
                raise ValueError("PDB 包含多个 MODEL；请先另存单个模型再导入（第 %d 行）" % number)
            if unwrapped_atoms:
                raise ValueError("PDB 单个 MODEL 不能与块外原子混用（第 %d 行）" % number)
            model_seen = in_model = True
            continue
        if record == "ENDMDL":
            if not in_model:
                raise ValueError("PDB 第 %d 行的 ENDMDL 没有匹配的 MODEL" % number)
            in_model = False
            continue
        if record not in ("ATOM", "HETATM"):
            continue
        if not in_model:
            if model_seen:
                raise ValueError("PDB MODEL 之外有原子记录（第 %d 行）" % number)
            unwrapped_atoms = True
        # PDB fields: atom name (13-16), altLoc (17), resName (18-20),
        # chainID (22), resSeq (23-26), iCode (27). The atom-name alignment
        # matters and none of the residue identifiers may be dropped.
        atom_name = ln[12:16]
        site = (atom_name, ln[17:20], ln[21:22], ln[22:26], ln[26:27])
        altloc = ln[16:17].strip()
        previous = sites.get(site)
        if previous is not None and (altloc or previous[0]):
            raise ValueError(
                "PDB 同一原子位点有歧义的 altLoc（第 %d 行与第 %d 行）；"
                "请先另存只含一个选定构象的结构再导入" % (previous[1], number))
        if previous is None:
            sites[site] = (altloc, number)
        name = atom_name.strip()
        elem = _pdb_element(ln, name, number)
        xyz = []
        for axis, start in zip("xyz", (30, 38, 46)):
            field = ln[start:start + 8]
            where = "PDB 第 %d 行的 %s 坐标（第 %d–%d 列）" % (number, axis, start + 1, start + 8)
            if len(field) != 8:
                raise ValueError("%s字段被截断：%r" % (where, field))
            xyz.append(_finite(field, where))
        # Per-atom PDB charge is optional and need not specify the total
        # molecular charge. Do not silently discard unsupported state.
        charge_field = ln[78:80]
        if charge_field.strip() not in ("", "0", "0+", "0-"):
            raise ValueError(
                "PDB 第 %d 行的原子电荷（第 79–80 列）%r 非零或无效，暂不支持；"
                "请转为注明总电荷和多重度的 GJF，或核对后用纯坐标文件并在任务中明确指定电子态"
                % (number, charge_field))
        if not elem:
            continue
        idx = mol.add_atom(elem, xyz)
        mol.atoms[idx].label = name
    if in_model:
        raise ValueError("PDB MODEL 缺少匹配的 ENDMDL")
    mol.title = "PDB"
    return mol


# ---------------------------------------------------------------- MOL / SDF
# V2000 原子行的电荷码（37–39 列，1 基）：0 中性、1..3 正电荷、4 双线态自由基、
# 5..7 负电荷。自由基没法用形式电荷表示，解析时明确拒绝而不是悄悄当 0。
_SDF_CHARGE_CODE = {0: 0, 1: 3, 2: 2, 3: 1, 5: -1, 6: -2, 7: -3}
_SDF_RADICAL_CODE = 4
_SDF_MAX_ABS_CHARGE = 15


def _check_v2000_counts_boundary(lines, counts, na, nb):
    """Reject recognizable rows immediately beyond the declared simple blocks.

    Optional atom-list / Stext blocks and property continuations are separate
    grammars. Do not interpret arbitrary metadata or a subsequent SD record.
    """
    if (not counts.rstrip().endswith(" V2000") or
            any(counts[start:start + 3].strip() not in ("", "0", "00", "000")
                for start in (6, 15))):
        return
    for index in range(4 + na + nb, len(lines)):
        if lines[index].strip():
            break
    else:
        return
    row = lines[index]
    kind = None
    if (len(row) >= 34 and row[30] == " " and elements.is_element(row[31:34])
            and all(re.fullmatch(r" *[+-]?[0-9]+\.[0-9]{4}", row[start:start + 10])
                    for start in (0, 10, 20))):
        kind = "原子"
    else:
        bond = row.rstrip(" ")
        if (len(bond) in (9, 12, 15, 18, 21)
                and all(re.fullmatch(r" *[0-9]+", bond[start:start + 3])
                        and int(bond[start:start + 3]) > 0 for start in (0, 3))
                and bond[6:9].strip() in ("1", "2", "3", "4", "5", "6", "7", "8")
                and all(re.fullmatch(r" *(?:-?[0-9]+)?", bond[start:start + 3])
                        for start in range(9, len(bond), 3))):
            kind = "键"
    if not kind:
        return  # includes M  END and every property prefix; no continuation scan
    for trailing in lines[index + 1:]:
        if trailing.strip() == "$$$$":
            return
        if trailing.rstrip() == "M  END":
            raise ValueError("SDF 第 %d 行：超过 V2000 声明数量的%s记录（%d 个原子、%d 根键）"
                             % (index + 1, kind, na, nb))


def _sdf_ctab_properties(lines, counts, na, nb, explicit_v2000):
    """Own property lines of just the initial CTAB, not their payload text."""
    try:
        lists, texts = (int(counts[start:start + 3].strip() or "0") for start in (6, 15))
        old_count = 0 if explicit_v2000 else int(counts[30:33].strip() or "0")
        if lists < 0 or texts < 0 or old_count < 0:
            raise ValueError
    except ValueError:
        raise ValueError("SDF 第 4 行的旧式附加块或属性行计数无效") from None
    end = next((i for i in range(4, len(lines)) if lines[i].strip() == "$$$$"), len(lines))
    index = 4 + na + nb + lists + 2 * texts
    if index > end:
        raise ValueError("SDF 声明的原子、键或旧式附加块超出本条记录")
    if not explicit_v2000 and old_count not in (0, 999):
        # Unstamped legacy CTAB may declare a bounded number of property
        # lines. Without such a count, stop at the first record boundary.
        end = min(end, index + old_count)

    properties = []
    while index < end:
        row = lines[index]
        if row.rstrip() == "M  END":
            return properties
        if row.lstrip().startswith(">"):
            break  # SD data, not a molecular property
        if row.startswith(("A  ", "G  ")):
            if not re.fullmatch(r" *[0-9]+", row[3:6]) or index + 1 >= end:
                raise ValueError("SDF 第 %d 行的 A/G 属性续行无效或缺失" % (index + 1))
            index += 2
            continue
        if row.startswith("S  SKP"):
            skip = row[6:9].strip()
            if not re.fullmatch(r"[0-9]+", skip) or index + 1 + int(skip) > end:
                raise ValueError("SDF 第 %d 行的 S  SKP 跳过范围无效" % (index + 1))
            index += 1 + int(skip)
            continue
        if row.startswith("M  "):
            properties.append((index + 1, row))
        index += 1
    if explicit_v2000:
        raise ValueError("SDF 首条 V2000 结构缺少 M  END，无法核对属性边界")
    return properties


def _check_v2000_model_properties(properties):
    """Refuse unsupported molecular state only on owned property lines."""
    for number, row in properties:
        field = row[:6]
        if field in ("M  ISO", "M  RAD") and (len(row) == 6 or row[6] == " "):
            state = "同位素质量" if field == "M  ISO" else "原子局部自由基态"
            raise ValueError(
                "SDF 第 %d 行的 %s（%s）在当前版本不支持；"
                "请使用能保留并验证该信息的输入或计算流程" % (number, field, state))


def parse_sdf(text):
    lines = text.splitlines()
    mol = Molecule()
    if len(lines) < 4:
        raise ValueError("SDF 太短：至少要有 3 行标题和 1 行 counts")
    counts = lines[3]
    v3000_line = 4 if counts.rstrip().endswith(" V3000") else None
    if v3000_line is None:
        # A mislabeled V30 CTAB begins here, before any V2000 atom block.
        # Look only at the first nonblank line; aliases and SD text are not
        # part of this format boundary.
        for number, row in enumerate(lines[4:], 5):
            if row.strip():
                if re.fullmatch(r"M  V30[ \t]+BEGIN[ \t]+CTAB", row.rstrip()):
                    v3000_line = number
                break
    if v3000_line is not None:
        raise ValueError("SDF 第 %d 行：当前不支持 V3000；请先将目标结构另存为 V2000 再导入"
                         % v3000_line)
    try:
        na = int(counts[0:3])
        nb = int(counts[3:6])
    except ValueError:
        raise ValueError("SDF 第 4 行的 counts 解析失败：%r" % (counts,)) from None
    if na < 0 or nb < 0:
        raise ValueError("SDF 第 4 行的原子数/键数不能为负：%r" % (counts,))
    if len(lines) < 4 + na + nb:
        raise ValueError("SDF 第 4 行声明 %d 个原子、%d 根键，但文件只有 %d 行"
                         % (na, nb, max(0, len(lines) - 4)))
    explicit_v2000 = counts.rstrip().endswith(" V2000")
    properties = _sdf_ctab_properties(lines, counts, na, nb, explicit_v2000)
    if explicit_v2000:
        _check_v2000_model_properties(properties)
    block_charges = []
    for offset in range(na):
        number = offset + 5
        ln = lines[4 + offset]
        if len(ln) < 34:
            raise ValueError("SDF 第 %d 行的原子行太短：%r" % (number, ln))
        sym = ln[31:34].strip()
        if not elements.is_element(sym):
            fields = ln.split()
            sym = fields[3] if len(fields) > 3 else ""
        if not elements.is_element(sym):
            raise ValueError("SDF 第 %d 行的元素符号无法识别：%r" % (number, sym))
        xyz = tuple(_finite(ln[start:start + 10], "SDF 第 %d 行的坐标" % number)
                    for start in (0, 10, 20))
        # The atom-block mass difference is a different field from charge.
        # Reject explicit unsupported isotope data instead of using standard
        # masses. Retain existing compatibility for a missing/zero field.
        if explicit_v2000 and len(ln) >= 36:
            mass = ln[34:36]
            if mass.strip() not in ("", "0", "00", "+0", "-0"):
                raise ValueError(
                    "SDF 第 %d 行的原子质量差字段（35–36 列）非零或无效：%r；"
                    "当前版本不支持导入同位素质量，请使用能保留并验证质量的计算流程"
                    % (number, mass))
        code = 0
        if len(ln) >= 39:
            code_text = ln[36:39].strip()
            if code_text:
                try:
                    code = int(code_text)
                except ValueError:
                    raise ValueError("SDF 第 %d 行的电荷码不是整数：%r"
                                     % (number, code_text)) from None
        if code == _SDF_RADICAL_CODE:
            raise ValueError(
                "SDF 第 %d 行的电荷码 4 表示双线态自由基；当前版本不支持从 SDF "
                "导入原子局部自由基态（含 M  RAD），请使用能保留并验证该状态的流程" % number)
        if code not in _SDF_CHARGE_CODE:
            raise ValueError("SDF 第 %d 行的电荷码必须在 0-7 之间，实际是 %d"
                             % (number, code))
        block_charges.append(_SDF_CHARGE_CODE[code])
        idx = mol.add_atom(sym, xyz)
        mol.atoms[idx].charge = block_charges[-1]
    bond_types = {}
    for offset in range(nb):
        number = 5 + na + offset
        ln = lines[4 + na + offset]
        try:
            begin, end, bond_type = int(ln[0:3]), int(ln[3:6]), int(ln[6:9])
        except ValueError:
            raise ValueError("SDF 第 %d 行的键块解析失败：%r"
                             % (number, ln)) from None
        if not (1 <= begin <= na and 1 <= end <= na):
            raise ValueError("SDF 第 %d 行的键引用了不存在的原子：%d-%d（共 %d 个原子）"
                             % (number, begin, end, na))
        if begin == end or bond_type < 1:
            raise ValueError("SDF 第 %d 行的键定义无效：%r" % (number, ln))
        key = tuple(sorted((begin - 1, end - 1)))
        old_type = bond_types.get(key)
        if old_type is not None and old_type != bond_type:
            raise ValueError("SDF 第 %d 行的同一原子对含冲突的键型" % number)
        bond_types[key] = bond_type
        mol.add_bond(*key)
    _check_v2000_counts_boundary(lines, counts, na, nb)
    if mol.bonds:
        mol.bonds_from_file = True
    # V2000 type 4 is aromatic, not a quadruple bond; query and other
    # types also cannot be represented as numeric bond orders here.
    mol.bond_orders = {pair: t for pair, t in bond_types.items() if t in (2, 3)}
    mol._sdf_unsupported_bond_types = tuple(sorted({t for t in bond_types.values() if t > 3}))
    # M  CHG 可以有多行，每行最多 8 对；索引 1 基，覆盖原子块电荷码。
    mchg = {}
    has_mchg = False
    for number, ln in properties:
        if not ln.startswith("M  CHG") or (len(ln) > 6 and ln[6] != " "):
            continue
        has_mchg = True
        fields = ln.split()
        if len(fields) < 3:
            raise ValueError("SDF 第 %d 行的 M  CHG 缺少数量：%r" % (number, ln))
        try:
            count = int(fields[2])
        except ValueError:
            raise ValueError("SDF 第 %d 行的 M  CHG 数量不是整数：%r"
                             % (number, ln)) from None
        pairs = fields[3:]
        if count < 0 or len(pairs) != 2 * count:
            raise ValueError("SDF 第 %d 行的 M  CHG 声明 %d 对，实际有 %d 个字段"
                             % (number, count, len(pairs)))
        seen = set()
        for k in range(count):
            try:
                index = int(pairs[2 * k])
                charge = int(pairs[2 * k + 1])
            except ValueError:
                raise ValueError("SDF 第 %d 行的 M  CHG 第 %d 对不是整数：%r"
                                 % (number, k + 1, ln)) from None
            if not 1 <= index <= na:
                raise ValueError("SDF 第 %d 行的 M  CHG 索引 %d 超出 1..%d"
                                 % (number, index, na))
            if index in seen:
                raise ValueError("SDF 第 %d 行的 M  CHG 重复指定原子 %d"
                                 % (number, index))
            if abs(charge) > _SDF_MAX_ABS_CHARGE:
                raise ValueError("SDF 第 %d 行的 M  CHG 电荷 %+d 超出 ±%d"
                                 % (number, charge, _SDF_MAX_ABS_CHARGE))
            seen.add(index)
            mchg[index - 1] = charge
    if has_mchg:
        # 两种写法同时出现时以 M  CHG 为准（V2000 规范），但两边的总电荷必须
        # 对得上；对不上说明文件被改坏了，不能猜一个。
        if any(block_charges) and sum(block_charges) != sum(mchg.values()):
            raise ValueError(
                "SDF 的原子块电荷码合计 %+d，与 M  CHG 合计 %+d 不一致"
                % (sum(block_charges), sum(mchg.values())))
        for index, charge in mchg.items():
            mol.atoms[index].charge = charge
    # SDF 没有单独的总电荷字段：总电荷就是逐原子形式电荷之和。
    mol.charge = mol.total_formal_charge()
    mol.title = lines[0].strip() if lines else "SDF"
    return mol
