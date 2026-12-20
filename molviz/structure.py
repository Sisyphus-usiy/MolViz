# -*- coding: utf-8 -*-
"""分子/原子数据结构。"""

import numpy as np

from . import elements


def formal_charge(value):
    """逐原子形式电荷：必须是整数（布尔/浮点/字符串都先归一）。

    负电荷和正电荷都在这里表示；自由基（SDF 电荷码 4）没有对应的形式电荷，
    解析时由调用方明确拒绝，而不是悄悄当成 0。
    """
    if isinstance(value, bool):
        raise ValueError("形式电荷不能是布尔值：%r" % (value,))
    if isinstance(value, str):
        try:
            value = int(value.strip())
        except ValueError:
            raise ValueError("形式电荷必须是整数：%r" % (value,)) from None
    elif isinstance(value, float):
        if not value.is_integer():
            raise ValueError("形式电荷必须是整数：%r" % (value,))
        value = int(value)
    if not isinstance(value, int):
        raise ValueError("形式电荷必须是整数：%r" % (value,))
    return value


class Atom:
    __slots__ = ("sym", "xyz", "frozen", "label", "charge")

    def __init__(self, sym: str, xyz, frozen: bool = False, charge: int = 0):
        self.sym = elements.norm(sym)
        self.xyz = np.asarray(xyz, dtype=float)
        self.frozen = bool(frozen)
        self.label = ""
        # 形式电荷（SDF 的逐原子电荷）。与 Molecule.charge（计算输入里的总电荷）
        # 是两件事：GJF 只有总电荷，SDF 才逐原子记录。
        self.charge = formal_charge(charge)

    def __repr__(self):
        return f"Atom({self.sym}, {self.xyz[0]:.4f}, {self.xyz[1]:.4f}, {self.xyz[2]:.4f})"


class Molecule:
    """一份结构：原子、键、以及从输入文件里读到的元信息。"""

    def __init__(self):
        self.atoms = []
        self.bonds = []           # [(i, j), ...] 0 基
        self.title = ""
        self.route = ""           # 原样保留的 route 行（老方法不算丢）
        self.header = []          # %chk / %mem / %nproc 等原始头
        self.charge = 0
        self.mult = 1
        self.comment = ""
        self.path = None
        self.fmt = ""
        self.bonds_from_file = False
        # Gaussian 输入在坐标之后还可能跟 Gen/GenECP 基组、连接表、ModRedundant、
        # Link1 等附加段。原样保留，重新生成时不能只写坐标，否则会静默丢计算定义。
        self.gjf_tail = []
        self.gen_basis = {}
        self.gen_ecp = {}
        self.gen_ecp_core = {}
        self._gen_raw_tail = None
        self.gjf_atom_signature = None
        self.calculation_data = {}  # Imported frequencies, modes, energy and format-specific fields.

    # ---------- 基本操作 ----------
    def add_atom(self, sym, xyz, frozen=False, charge=0):
        self.atoms.append(Atom(sym, xyz, frozen, charge))
        return len(self.atoms) - 1

    def add_bond(self, i, j):
        i, j = int(i), int(j)
        if i == j:
            return
        key = (min(i, j), max(i, j))
        if key not in set(map(lambda b: (min(b[0], b[1]), max(b[0], b[1])), self.bonds)):
            self.bonds.append(key)

    def coords(self):
        if not self.atoms:
            return np.zeros((0, 3))
        return np.array([a.xyz for a in self.atoms], dtype=float)

    def n_atoms(self):
        return len(self.atoms)

    def total_formal_charge(self):
        """逐原子形式电荷之和；SDF 导出前用它和 self.charge 对账。"""
        return sum(int(getattr(atom, "charge", 0) or 0) for atom in self.atoms)

    def centroid(self):
        c = self.coords()
        return c.mean(axis=0) if len(c) else np.zeros(3)

    def radius(self):
        c = self.coords()
        if not len(c):
            return 1.0
        d = c - c.mean(axis=0)
        return float(np.sqrt((d ** 2).sum(axis=1).max()))

    def distance(self, i, j):
        return float(np.linalg.norm(self.atoms[i].xyz - self.atoms[j].xyz))

    def counts(self):
        out = {}
        for a in self.atoms:
            out[a.sym] = out.get(a.sym, 0) + 1
        return out

    def formula(self):
        """Hill 顺序：C 先，H 次之，其余按字母序。"""
        c = self.counts()
        parts = []
        for s in ("C", "H"):
            if c.get(s):
                parts.append(s + ("" if c[s] == 1 else str(c[s])))
        for s in sorted(k for k in c if k not in ("C", "H")):
            parts.append(s + ("" if c[s] == 1 else str(c[s])))
        return "".join(parts)

    # ---------- 导出（给后续"生成输入"留的口子） ----------
    def hbonds(self, maxd=2.5, min_angle=110.0):
        """氢键 X–H···O：H 已与别的原子成键，O···H 距离在 1.3–maxd，
        且 X–H···O 夹角 ≥ min_angle。返回 [(O, H, d)]，按距离排序。"""
        nb = {}
        for (i, j) in self.bonds:
            nb.setdefault(i, set()).add(j)
            nb.setdefault(j, set()).add(i)
        c = self.coords()
        out = []
        for o in range(len(self.atoms)):
            if self.atoms[o].sym != "O":
                continue
            bonded = nb.get(o, set())
            for h in range(len(self.atoms)):
                if self.atoms[h].sym != "H" or h in bonded:
                    continue
                d = float(np.linalg.norm(c[o] - c[h]))
                if not (1.3 <= d <= maxd):
                    continue
                ok = False
                for dn in nb.get(h, ()):
                    v1 = c[dn] - c[h]
                    v2 = c[o] - c[h]
                    n1 = float(np.linalg.norm(v1))
                    n2 = float(np.linalg.norm(v2))
                    if n1 < 1e-6 or n2 < 1e-6:
                        continue
                    cosang = float(np.dot(v1, v2) / (n1 * n2))
                    ang = float(np.degrees(np.arccos(max(-1.0, min(1.0, cosang)))))
                    if ang >= min_angle:
                        ok = True
                        break
                if ok:
                    out.append((o, h, d))
        out.sort(key=lambda t: t[2])
        return out

    def to_xyz(self, comment=""):
        lines = [str(self.n_atoms()), comment or self.title or "MolViz export"]
        for a in self.atoms:
            lines.append(f"{a.sym:<3s} {a.xyz[0]:15.8f} {a.xyz[1]:15.8f} {a.xyz[2]:15.8f}")
        return "\n".join(lines) + "\n"

    def to_gjf(self, route=None, header=None, charge=None, mult=None):
        """按 Gaussian 输入格式导出。route 传 None 就用文件里原来的那条。

        坐标之后的附加段（Gen/GenECP 基组、连接表、ModRedundant、Link1）原样
        保留。原子种类或顺序变了就拒绝重建：这种时候旧段里的索引/基组可能已经
        对不上，静默写出去比报错更危险。
        """
        hdr = list(header if header is not None else self.header)
        if not hdr:
            hdr = ["%chk=out.chk", "%Mem=2GB", "%NProcShared=8"]
        rt = route if route is not None else (self.route or "#p B3LYP/6-31G(d) Opt")
        q = self.charge if charge is None else charge
        m = self.mult if mult is None else mult
        tail = list(getattr(self, "gjf_tail", []) or [])
        if tail:
            original = getattr(self, "gjf_atom_signature", None)
            # 只比较元素与顺序；frozen 只是坐标行末尾的 -1，不影响附加段索引。
            current = tuple(a.sym for a in self.atoms)
            if original is not None and current != tuple(original):
                raise ValueError(
                    "这份 Gaussian 输入在坐标之后还有附加段（Gen/ECP/连接表/"
                    "ModRedundant/Link1）。当前已增删原子或改变原子顺序，"
                    "旧附加段里的索引/基组无法安全对应；请先把附加段同步到新结构，"
                    "或另存为新文件后手动编辑。")
            old_route = (self.route or "").lower()
            new_route = str(rt or "").lower()
            if self.gen_ecp and "genecp" in old_route and "genecp" not in new_route:
                raise ValueError("原始 GenECP 附加段需要 GenECP route")
            # 连接表是结构的一部分：新 route 没写 Geom 时自动补回，写了别的
            # Geom 才拒绝（否则连接表会变成无效输入）。
            has_conn = ("geom=connectivity" in old_route
                        or "geom=connect" in old_route)
            if has_conn and "connectivity" not in new_route:
                if "geom=" in new_route:
                    raise ValueError(
                        "原始 route 用 Geom=Connectivity 带连接表，但新的 route "
                        "指定了另一个 Geom= 选项；连接表会变成无效输入。请保留"
                        "连接表，或手动编辑附加段。")
                rt = str(rt).rstrip() + " Geom=Connectivity"
                new_route = rt.lower()
            for keyword in ("gen", "geom=connectivity", "geom=connect",
                            "modredundant"):
                if keyword in old_route and keyword not in new_route:
                    raise ValueError(
                        "原始 route 含有 %r，但新的 route 去掉了它；保留坐标后的"
                        "附加段会变成无效输入。请恢复该关键词，或手动编辑附加段。"
                        % keyword)
        out = list(hdr) + [rt, "", self.title or "MolViz export", "", f" {q} {m}"]
        for a in self.atoms:
            frozen = " -1" if a.frozen else ""
            out.append(f" {a.sym:<2s} {a.xyz[0]:14.8f} {a.xyz[1]:14.8f} {a.xyz[2]:14.8f}{frozen}")
        out.append("")
        if tail and self._gen_raw_tail is not None:
            raw_lines = self._gen_raw_tail.splitlines()
            begin, end = 0, len(raw_lines)
            while begin < end and not raw_lines[begin].strip():
                begin += 1
            while end > begin and not raw_lines[end - 1].strip():
                end -= 1
            if raw_lines[begin:end] == tail:
                return "\n".join(out[:-1]) + "\n" + self._gen_raw_tail
        if tail:
            out.extend(tail)
        return "\n".join(out) + "\n"
