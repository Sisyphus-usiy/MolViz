# -*- coding: utf-8 -*-
"""可撤销的结构编辑（不依赖 GUI，可单独测试）。

设计要点：
- *快照式* 撤销：每次编辑前后各存一份完整状态。66 原子约几 KB，200 步封顶，
  比逐条反向操作可靠得多（加/删原子会重排索引，反向操作最容易错）。
- 只操作 Molecule 的 atoms / bonds，不改 parsers / render。
- 键级存在 mol.bond_orders（{ (i,j): order }），没有就按 1 处理；
  Molecule 原本只有 (i,j) 二元组，这样不改动已有文件格式。

用法::

    stack = EditStack(mol)
    with stack.edit("拖原子"):
        edit.move_atom(mol, 3, (0.0, 0.0, 1.5))
    stack.undo()
"""

import copy

import numpy as np

from . import elements
from .structure import Atom, Molecule

__all__ = [
    "EditError", "EditStack", "snapshot", "restore", "clone",
    "move_atom", "translate", "add_atom", "insert_fragment", "delete_atoms",
    "set_element", "set_frozen", "frozen_atoms",
    "add_bond", "remove_bond", "set_bond_order", "clear_bonds",
    "set_charge_mult", "apply_geometry", "bonds_of", "neighbors",
]


class EditError(Exception):
    """编辑参数不合法。"""


# ---------------------------------------------------------------- 快照
def snapshot(mol):
    """把分子状态压成可比较、可复制的纯 Python 结构。"""
    data = {
        "atoms": [(a.sym, (float(a.xyz[0]), float(a.xyz[1]), float(a.xyz[2])),
                   bool(a.frozen), str(a.label or ""), int(a.charge))
                  for a in mol.atoms],
        "bonds": [tuple(int(v) for v in b[:2]) for b in mol.bonds],
        "orders": dict(getattr(mol, "bond_orders", {}) or {}),
        "charge": int(mol.charge),
        "mult": int(mol.mult),
    }
    unsupported = getattr(mol, "_sdf_unsupported_bond_types", ())
    if unsupported:
        data["sdf_unsupported_bond_types"] = tuple(unsupported)
    return data


def restore(mol, snap):
    """把快照写回同一个 Molecule 对象（调用方持有的引用不变）。"""
    mol.atoms = [Atom(sym, xyz, frozen, charge)
                 for (sym, xyz, frozen, label, charge) in snap["atoms"]]
    for atom, item in zip(mol.atoms, snap["atoms"]):
        atom.label = item[3]
    mol.bonds = [(int(i), int(j)) for (i, j) in snap["bonds"]]
    mol.bond_orders = {tuple(int(v) for v in k): o
                       for k, o in snap.get("orders", {}).items()}
    mol.charge = int(snap["charge"])
    mol.mult = int(snap["mult"])
    mol._sdf_unsupported_bond_types = tuple(snap.get("sdf_unsupported_bond_types", ()))
    # 编辑后的结构已经不再等于原文件
    mol.bonds_from_file = False


def clone(mol):
    """深拷贝一份 Molecule（用于"另存为"或对比）。"""
    out = Molecule()
    out.atoms = [Atom(a.sym, a.xyz.copy(), a.frozen, a.charge) for a in mol.atoms]
    for src, dst in zip(mol.atoms, out.atoms):
        dst.label = src.label
    out.bonds = [tuple(b) for b in mol.bonds]
    out.bond_orders = dict(getattr(mol, "bond_orders", {}) or {})
    out._sdf_unsupported_bond_types = tuple(getattr(mol, "_sdf_unsupported_bond_types", ()))
    for name in ("title", "route", "charge", "mult", "comment", "path", "fmt",
                 "bonds_from_file"):
        setattr(out, name, copy.deepcopy(getattr(mol, name, None)))
    out.header = list(getattr(mol, "header", []) or [])
    out.gjf_tail = list(getattr(mol, "gjf_tail", []) or [])
    out.gjf_atom_signature = copy.deepcopy(
        getattr(mol, "gjf_atom_signature", None))
    return out


class EditStack:
    """撤销/重做栈。edit() 是上下文管理器，块内抛异常不会留下半截状态。"""

    def __init__(self, mol, limit=200):
        self.mol = mol
        self.limit = max(1, int(limit))
        self._undo = []          # [(label, before, after)]
        self._redo = []
        self._pending = None     # (label, before)
        self.on_change = None    # func(mol, label)
        self._silent = 0         # >0 时 on_change 不触发（撤销内部用）

    # ---------- 查询 ----------
    def can_undo(self):
        return bool(self._undo)

    def can_redo(self):
        return bool(self._redo)

    def undo_label(self):
        return self._undo[-1][0] if self._undo else ""

    def redo_label(self):
        return self._redo[-1][0] if self._redo else ""

    def labels(self):
        return [item[0] for item in self._undo]

    def depth(self):
        return len(self._undo)

    def clear(self):
        self._undo = []
        self._redo = []
        self._pending = None

    # ---------- 编辑 ----------
    def edit(self, label="编辑"):
        stack = self

        class _Ctx:
            def __enter__(self):
                stack._pending = (str(label), snapshot(stack.mol))
                return stack.mol

            def __exit__(self, exc_type, exc, tb):
                pending = stack._pending
                stack._pending = None
                if exc_type is not None:
                    if pending is not None:      # 回滚到进入前的状态
                        stack._silent += 1
                        try:
                            restore(stack.mol, pending[1])
                        finally:
                            stack._silent -= 1
                    return False
                if pending is not None:
                    stack._commit(pending[0], pending[1])
                return False

        return _Ctx()

    def _commit(self, label, before):
        after = snapshot(self.mol)
        if before == after:
            return
        self._undo.append((label, before, after))
        if len(self._undo) > self.limit:
            self._undo.pop(0)
        self._redo = []
        self._notify(label)

    def undo(self):
        if not self._undo:
            return False
        label, before, after = self._undo.pop()
        self._silent += 1
        try:
            restore(self.mol, before)
        finally:
            self._silent -= 1
        self._redo.append((label, before, after))
        self._notify("撤销：" + label)
        return True

    def redo(self):
        if not self._redo:
            return False
        label, before, after = self._redo.pop()
        self._silent += 1
        try:
            restore(self.mol, after)
        finally:
            self._silent -= 1
        self._undo.append((label, before, after))
        self._notify("重做：" + label)
        return True

    def _notify(self, label):
        if self.on_change is not None and not self._silent:
            self.on_change(self.mol, label)


# ---------------------------------------------------------------- 基本操作
def _check_index(mol, i):
    i = int(i)
    if not 0 <= i < len(mol.atoms):
        raise EditError("原子序号越界：%d（共 %d 个原子）" % (i, len(mol.atoms)))
    return i


def _norm_pair(mol, i, j):
    i, j = _check_index(mol, i), _check_index(mol, j)
    if i == j:
        raise EditError("原子不能和自己成键")
    return (min(i, j), max(i, j))


def bonds_of(mol, i):
    """返回与原子 i 相连的邻居序号列表。"""
    i = _check_index(mol, i)
    return sorted({b[1] if b[0] == i else b[0]
                   for b in mol.bonds if i in (b[0], b[1])})


def neighbors(mol, i):
    return bonds_of(mol, i)


def move_atom(mol, i, xyz):
    """把第 i 个原子移到 xyz（埃）。"""
    i = _check_index(mol, i)
    xyz = np.asarray(xyz, dtype=float).reshape(3)
    if not np.all(np.isfinite(xyz)):
        raise EditError("坐标必须是有限数值")
    mol.atoms[i].xyz = xyz
    return i


def translate(mol, indices, delta):
    """整体平移一组原子（拖动/键盘微调用）。"""
    delta = np.asarray(delta, dtype=float).reshape(3)
    if not np.all(np.isfinite(delta)):
        raise EditError("位移必须是有限数值")
    idx = [_check_index(mol, i) for i in indices]
    if not idx:
        raise EditError("没有选中原子")
    for i in idx:
        mol.atoms[i].xyz = mol.atoms[i].xyz + delta
    return idx


def add_atom(mol, sym, xyz, bonds=()):
    """加一个原子，可同时连到已有原子上。返回新原子序号。"""
    sym = elements.norm(sym)
    if not elements.is_element(sym):
        raise EditError("不是合法元素：%r" % (sym,))
    xyz = np.asarray(xyz, dtype=float).reshape(3)
    if not np.all(np.isfinite(xyz)):
        raise EditError("坐标必须是有限数值")
    idx = mol.add_atom(sym, xyz)
    for item in bonds:
        if isinstance(item, (list, tuple)):
            partner, order = int(item[0]), int(item[1])
        else:
            partner, order = int(item), 1
        add_bond(mol, idx, partner, order)
    return idx


def insert_fragment(mol, frag, origin, bond_to=None, bond_order=1):
    """把片段插到 origin（anchor 原子所在位置），可选接到 bond_to。

    返回新原子的序号列表（按片段内顺序）。片段自身的中性/电荷会累加到
    mol.charge；多重度非 1 的片段暂不允许，避免把总电子奇偶弄坏。
    """
    if int(getattr(frag, "mult", 1)) != 1:
        raise EditError("暂不支持插入多重度不为 1 的片段")
    origin = np.asarray(origin, dtype=float).reshape(3)
    if not np.all(np.isfinite(origin)):
        raise EditError("插入位置必须是有限数值")
    if bond_to is not None:
        bond_to = _check_index(mol, bond_to)
    anchor_xyz = np.asarray(frag.coords[frag.anchor], dtype=float)
    shift = origin - anchor_xyz
    start = len(mol.atoms)
    for sym, xyz in zip(frag.symbols, frag.coords):
        mol.add_atom(sym, np.asarray(xyz, dtype=float) + shift)
    for i, j, order in frag.bonds:
        add_bond(mol, start + i, start + j, order)
    if bond_to is not None:
        add_bond(mol, start + frag.anchor, bond_to, bond_order)
    if int(getattr(frag, "charge", 0)):
        mol.charge = int(mol.charge) + int(frag.charge)
    mol.bonds_from_file = False
    return list(range(start, start + len(frag.symbols)))


def delete_atoms(mol, indices, *, allow_empty=False):
    """删原子并修掉相关键，其余原子序号顺序前移。返回删除的个数。"""
    idx = sorted({_check_index(mol, i) for i in indices})
    if not idx:
        raise EditError("没有选中原子")
    if not allow_empty and len(idx) >= len(mol.atoms):
        raise EditError("不能把原子全删光")
    removed = set(idx)
    keep = [i for i in range(len(mol.atoms)) if i not in removed]
    remap = {old: new for new, old in enumerate(keep)}
    mol.atoms = [mol.atoms[i] for i in keep]
    orders = getattr(mol, "bond_orders", {}) or {}
    new_bonds, new_orders = [], {}
    for b in mol.bonds:
        i, j = b[0], b[1]
        if i in remap and j in remap:
            key = (min(remap[i], remap[j]), max(remap[i], remap[j]))
            new_bonds.append(key)
            old_key = (min(i, j), max(i, j))
            if old_key in orders:
                new_orders[key] = int(orders[old_key])
    mol.bonds = sorted(set(new_bonds))
    mol.bond_orders = new_orders
    mol.bonds_from_file = False
    return len(idx)


def set_element(mol, i, sym):
    """改元素符号（错点成 H 的碳之类）。"""
    i = _check_index(mol, i)
    sym = elements.norm(sym)
    if not elements.is_element(sym):
        raise EditError("不是合法元素：%r" % (sym,))
    mol.atoms[i].sym = sym
    mol.bonds_from_file = False
    return i


def set_frozen(mol, idxs, frozen=True):
    """设置原子的冻结标记（写回 GJF 时就是坐标行末尾的 -1）。返回改动个数。"""
    value = bool(frozen)
    changed = 0
    for i in idxs:
        i = _check_index(mol, i)
        if bool(mol.atoms[i].frozen) != value:
            mol.atoms[i].frozen = value
            changed += 1
    return changed


def frozen_atoms(mol):
    """当前所有冻结原子的序号（升序）。"""
    return [i for i, a in enumerate(mol.atoms) if bool(getattr(a, "frozen", False))]


def add_bond(mol, i, j, order=1):
    """加键；已存在则只更新键级。"""
    key = _norm_pair(mol, i, j)
    mol.add_bond(*key)
    orders = getattr(mol, "bond_orders", None)
    if orders is None:
        orders = {}
        mol.bond_orders = orders
    if int(order) != 1:
        orders[key] = int(order)
    else:
        orders.pop(key, None)
    mol.bonds_from_file = False
    return key


def remove_bond(mol, i, j):
    """删键。返回是否真的删掉了。"""
    key = _norm_pair(mol, i, j)
    before = len(mol.bonds)
    mol.bonds = [b for b in mol.bonds
                 if (min(b[0], b[1]), max(b[0], b[1])) != key]
    orders = getattr(mol, "bond_orders", {}) or {}
    orders.pop(key, None)
    mol.bond_orders = orders
    mol.bonds_from_file = False
    return len(mol.bonds) != before


def set_bond_order(mol, i, j, order):
    """改键级（1/2/3）；设 0 等价于删键。"""
    key = _norm_pair(mol, i, j)
    order = int(order)
    if order <= 0:
        return remove_bond(mol, i, j)
    if key not in {(min(b[0], b[1]), max(b[0], b[1])) for b in mol.bonds}:
        mol.add_bond(*key)
    orders = getattr(mol, "bond_orders", None)
    if orders is None:
        orders = {}
        mol.bond_orders = orders
    if order == 1:
        orders.pop(key, None)
    else:
        orders[key] = order
    mol.bonds_from_file = False
    return True


def clear_bonds(mol):
    mol.bonds = []
    mol.bond_orders = {}
    mol.bonds_from_file = False


def set_charge_mult(mol, charge, mult):
    """改电荷/自旋；自旋奇偶性与电子数不符时抛错（离线体检用）。"""
    charge, mult = int(charge), int(mult)
    if mult < 1:
        raise EditError("自旋多重度必须 >= 1")
    n_elec = sum(elements.znum(a.sym) for a in mol.atoms) - charge
    if n_elec < 0:
        raise EditError("电荷太大：电子数为负")
    if (n_elec % 2) != ((mult - 1) % 2):
        raise EditError("自旋多重度与电子数奇偶不符：电子数 %d，多重度 %d"
                        % (n_elec, mult))
    mol.charge = charge
    mol.mult = mult
    return charge, mult


def apply_geometry(mol, symbols=None, coords=None):
    """整批替换几何（UFF 预优化、轨迹回放用）；不改变原子数与成键。"""
    if coords is None:
        raise EditError("缺少坐标")
    coords = np.asarray(coords, dtype=float)
    if coords.shape != (len(mol.atoms), 3):
        raise EditError("坐标形状不对：%r，应为 (%d, 3)"
                        % (tuple(coords.shape), len(mol.atoms)))
    if not np.all(np.isfinite(coords)):
        raise EditError("坐标里有非有限数值")
    if symbols is not None and len(symbols) != len(mol.atoms):
        raise EditError("元素个数与原子数不一致")
    for i, atom in enumerate(mol.atoms):
        if symbols is not None:
            atom.sym = elements.norm(symbols[i])
        atom.xyz = coords[i].astype(float).copy()
    mol.bonds_from_file = False
