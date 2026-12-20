# -*- coding: utf-8 -*-
"""价键补氢 / 删氢（纯算法，不依赖 GUI）。

思路：
- 用价键表 + 键级（mol.bond_orders，缺省单键）算出每个重原子还缺几个 H；
- 再按已有邻居的数目与方向选局部几何：
  * 0 个邻居：元素特征几何（C/Si 四面体、N/P 三角锥 107°、O/S 弯曲 104.5°、
    B 平面三角 120°，其余按 k 个方向在球面上尽量分开）；
  * 1 个邻居：绕键轴按四面体角 109.47° 均匀张开（双键按 sp2 120°，三键按直线 180°）；
  * 2 个邻居：现有键角 >= 114° 按平面三角补第三个方向，否则按四面体补；
  * >= 3 个邻居：第四个方向 = -(单位向量和) 归一化，和退化时取垂直方向；
- 落点前避碰：与任一已有原子的距离 < 0.75×(共价半径和) 就换候选（43 个方向），
  理想方向不碰撞时优先保理想几何，否则取最小距离最大的候选；
- 键长用 BOND_LENGTHS，未列出的元素用「中心共价半径 + H 共价半径」兜底。

只读写 Molecule 的 atoms / bonds / bond_orders，不改 structure.py / edit.py /
elements.py 的实现。

用法::

    from molviz import valence
    print(valence.implicit_hydrogens(mol))   # {0: 3, 1: 1}
    added = valence.add_hydrogens(mol)       # 返回新 H 的序号列表
    removed = valence.remove_hydrogens(mol)  # 删掉只连一个重原子的 H
"""

import numpy as np

from . import edit, elements

__all__ = [
    "VALENCE", "BOND_LENGTHS", "bond_order", "used_valence", "missing_valence",
    "implicit_hydrogens", "add_hydrogens", "remove_hydrogens",
]

# 常见元素的价键数（H 之外的重原子按这个补氢）
VALENCE = {
    "H": 1, "C": 4, "N": 3, "O": 2, "F": 1, "Cl": 1, "Br": 1, "I": 1,
    "S": 2, "P": 3, "B": 3, "Si": 4,
}

# 重原子–H 的键长（Å）
BOND_LENGTHS = {
    "C": 1.09, "N": 1.01, "O": 0.96, "S": 1.34,
    "P": 1.42, "B": 1.19, "Si": 1.48,
}

TETRA = 109.4712206          # 四面体键角
PLANAR = 120.0               # 平面三角键角
BENT_ANGLE = 104.5           # 水型弯曲
PYRAMID_ANGLE = 107.0        # 氨型三角锥
PLANAR_MIN = 114.0           # 两邻居键角 >= 这个值就当 sp2 平面三角
CLASH = 0.75                 # 避碰阈值 = CLASH * (共价半径和)

_TETRA_DIRS = np.array([
    [1.0, 1.0, 1.0],
    [1.0, -1.0, -1.0],
    [-1.0, 1.0, -1.0],
    [-1.0, -1.0, 1.0],
], dtype=float) / np.sqrt(3.0)


# ---------------------------------------------------------------- 小工具
def _unit(v):
    v = np.asarray(v, dtype=float)
    n = float(np.linalg.norm(v))
    if n < 1e-9:
        return None
    return v / n


def _basis(v):
    """与 v 垂直的两个正交单位向量；v 反号时 e1 反号、e2 不变。"""
    v = _unit(v)
    if v is None:
        return np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])
    ref = np.array([1.0, 0.0, 0.0])
    if abs(float(v[0])) > 0.9:
        ref = np.array([0.0, 1.0, 0.0])
    e1 = _unit(np.cross(v, ref))
    e2 = _unit(np.cross(v, e1))
    return e1, e2


def _key(i, j):
    i, j = int(i), int(j)
    return (i, j) if i <= j else (j, i)


def _orders(mol):
    return getattr(mol, "bond_orders", None) or {}


def _ensure_orders(mol):
    orders = getattr(mol, "bond_orders", None)
    if orders is None:
        orders = {}
        mol.bond_orders = orders
    return orders


def _neighbors(mol, i):
    out = set()
    for b in mol.bonds:
        if b[0] == i:
            out.add(int(b[1]))
        elif b[1] == i:
            out.add(int(b[0]))
    return sorted(out)


def _bond_length(sym):
    if sym in BOND_LENGTHS:
        return float(BOND_LENGTHS[sym])
    return float(elements.cov(sym) + elements.cov("H"))


def _arms(axis, polar_deg, count, step_deg=120.0, start_deg=0.0):
    """绕 axis 张开 count 个方向：与 axis 夹角 polar_deg，方位角按 step 均分。"""
    axis = _unit(axis)
    if axis is None:
        axis = np.array([0.0, 0.0, 1.0])
    e1, e2 = _basis(axis)
    p = np.radians(float(polar_deg))
    out = []
    for m in range(int(count)):
        phi = np.radians(float(start_deg) + float(step_deg) * m)
        out.append(np.cos(p) * axis
                   + np.sin(p) * (np.cos(phi) * e1 + np.sin(phi) * e2))
    return out


def _bent_dirs(count):
    """弯曲型（水）：两个方向夹角 BENT_ANGLE，绕 +z 对称。"""
    z = np.array([0.0, 0.0, 1.0])
    return _arms(z, BENT_ANGLE / 2.0, count, step_deg=180.0)


def _pyramid_dirs(count):
    """三角锥型（氨）：三个方向两两夹角 PYRAMID_ANGLE，绕 +z 对称。"""
    z = np.array([0.0, 0.0, 1.0])
    c = float(np.cos(np.radians(PYRAMID_ANGLE)))
    polar = 180.0 - np.degrees(np.arccos(np.sqrt(max(0.0, (c + 0.5) / 1.5))))
    return _arms(z, polar, count, step_deg=120.0)


def _generic_dirs(count):
    """兜底：k 个方向在球面上按特征角分开。"""
    z = np.array([0.0, 0.0, 1.0])
    if count <= 0:
        return []
    if count == 1:
        return [z]
    if count == 2:
        return _bent_dirs(2)
    if count == 3:
        return _pyramid_dirs(3)
    if count == 4:
        return [v.copy() for v in _TETRA_DIRS]
    # 价键不会超过 4；万一有，就绕 z 均分
    return _arms(z, TETRA, count, step_deg=360.0 / count)


def _seed_directions(sym, count):
    """没有邻居时的起始方向。"""
    if count <= 0:
        return []
    if sym in ("C", "Si") and count == 4:
        return [v.copy() for v in _TETRA_DIRS]
    if sym == "B" and count == 3:
        return _arms(np.array([0.0, 0.0, 1.0]), 90.0, 3, step_deg=120.0)
    if sym in ("N", "P") and count == 3:
        return _pyramid_dirs(3)
    if sym in ("O", "S") and count == 2:
        return _bent_dirs(2)
    return _generic_dirs(count)


def _pad(dirs, count):
    """把方向列表补齐到 count 个（退化情况兜底）。"""
    dirs = [d for d in dirs if d is not None]
    while len(dirs) < count:
        if dirs:
            e1, _ = _basis(dirs[-1])
            dirs.append(e1)
        else:
            dirs.append(np.array([0.0, 0.0, 1.0]))
    return dirs[:count]


# ---------------------------------------------------------------- 价键
def bond_order(mol, i, j):
    """键级：查 mol.bond_orders，没有记录按 1 处理。"""
    return int(_orders(mol).get(_key(i, j), 1))


def used_valence(mol, i):
    """原子 i 已用的价键数 = 所有键级之和。"""
    i = int(i)
    return sum(bond_order(mol, i, j) for j in _neighbors(mol, i))


def missing_valence(mol, i):
    """还缺几个 H（不小于 0；H 自己返回 0；未知元素返回 0）。"""
    i = int(i)
    sym = mol.atoms[i].sym
    if sym == "H":
        return 0
    v = VALENCE.get(sym)
    if not v:
        return 0
    return max(0, int(v) - used_valence(mol, i))


def implicit_hydrogens(mol):
    """{原子序号: 隐含 H 数}，只列缺 H 的重原子。"""
    out = {}
    for i, atom in enumerate(mol.atoms):
        if atom.sym == "H":
            continue
        n = missing_valence(mol, i)
        if n > 0:
            out[i] = n
    return out


# ---------------------------------------------------------------- 几何
def _plan_directions(mol, i, count):
    """给出中心 i 上 count 个 H 的理想单位方向（不含避碰）。"""
    atom = mol.atoms[i]
    center = atom.xyz
    pairs = []
    for j in _neighbors(mol, i):
        u = _unit(mol.atoms[j].xyz - center)
        if u is not None:
            pairs.append((j, u))
    n = len(pairs)

    if n == 0:
        return _pad(_seed_directions(atom.sym, count), count)

    if n == 1:
        j, u = pairs[0]
        order = bond_order(mol, i, j)
        if order >= 3:
            # sp：直线
            return _pad([-u], count)
        if order == 2:
            # sp2：在含键轴的平面里按 120° 张开（乙烯型）
            e1, _ = _basis(u)
            p = np.radians(PLANAR)
            out = []
            for m in range(count):
                phi = 0.0 if m % 2 == 0 else np.pi
                out.append(np.cos(p) * u
                           + np.sin(p) * (np.cos(phi) * e1))
            return _pad(out, count)
        # 单键：绕键轴按四面体角均匀张开
        return _pad(_arms(u, TETRA, count, step_deg=120.0), count)

    if n == 2:
        u1, u2 = pairs[0][1], pairs[1][1]
        cosang = float(np.clip(np.dot(u1, u2), -1.0, 1.0))
        theta = float(np.degrees(np.arccos(cosang)))
        if theta >= PLANAR_MIN:
            if theta <= 150.0:
                bis = _unit(u1 + u2)
                if bis is None:
                    bis = u1
                out = [-bis]
                if count > 1:
                    nrm = _unit(np.cross(u1, u2))
                    out.append(nrm if nrm is not None else _basis(out[0])[0])
                return _pad(out, count)
            # 两个邻居接近共线（>150°）：在垂直平面里按 109.5° 补
            e1, e2 = _basis(u1)
            if count == 1:
                return [e1]
            half = np.radians(TETRA / 2.0)
            return _pad([np.cos(half) * e1 + np.sin(half) * e2,
                         np.cos(half) * e1 - np.sin(half) * e2], count)
        # 四面体补全
        bis = _unit(u1 + u2)
        nrm = _unit(np.cross(u1, u2))
        if bis is None or nrm is None:
            # 两个邻居共线：在垂直平面里取两个夹角 104.5° 的方向
            e1, e2 = _basis(u1)
            if count == 1:
                return [e1]
            p = np.radians(BENT_ANGLE / 2.0)
            return _pad([np.cos(p) * e1 + np.sin(p) * e2,
                         np.cos(p) * e1 - np.sin(p) * e2], count)
        half = np.radians(theta / 2.0)
        denom = float(np.cos(half))
        if abs(denom) < 1e-6:
            e1, _ = _basis(u1)
            return _pad([e1], count)
        a = float(np.cos(np.radians(TETRA))) / denom
        a = float(np.clip(a, -1.0, 1.0))
        b = float(np.sqrt(max(0.0, 1.0 - a * a)))
        w1 = a * bis + b * nrm
        w2 = a * bis - b * nrm
        if count == 1:
            return [w1]
        return _pad([w1, w2], count)

    # n >= 3：补最后一个方向
    total = np.zeros(3)
    for _, u in pairs:
        total = total + u
    if float(np.linalg.norm(total)) < 1e-3:
        nrm = _unit(np.cross(pairs[0][1], pairs[1][1]))
        if nrm is None:
            nrm = _basis(pairs[0][1])[0]
        out = [nrm]
    else:
        out = [-_unit(total)]
    return _pad(out, count)


def _candidates(ideal):
    """避碰候选：理想方向 + 绕它的锥面旋转（43 个）。"""
    ideal = _unit(ideal)
    if ideal is None:
        ideal = np.array([0.0, 0.0, 1.0])
    e1, e2 = _basis(ideal)
    out = [ideal]
    for tilt in (12.0, 24.0, 36.0, 48.0, 60.0, 75.0, 90.0):
        t = np.radians(tilt)
        ct, st = np.cos(t), np.sin(t)
        for az in (0.0, 60.0, 120.0, 180.0, 240.0, 300.0):
            a = np.radians(az)
            out.append(ct * ideal + st * (np.cos(a) * e1 + np.sin(a) * e2))
    return out


def _choose_direction(mol, i, ideal):
    """避碰：理想方向可行就用它，否则在候选里取最小距离最大的。"""
    center = mol.atoms[i].xyz
    length = _bond_length(mol.atoms[i].sym)
    coords = np.array([a.xyz for a in mol.atoms], dtype=float)
    limits = CLASH * (elements.cov("H")
                      + np.array([elements.cov(a.sym) for a in mol.atoms]))

    def probe(v):
        pos = center + length * v
        d = np.linalg.norm(coords - pos, axis=1)
        return float(d.min()), bool(np.all(d >= limits))

    ideal = _unit(ideal)
    if ideal is None:
        ideal = np.array([0.0, 0.0, 1.0])
    dmin, ok = probe(ideal)
    if ok:
        return ideal
    best_v, best_d, best_ok = ideal, dmin, False
    for v in _candidates(ideal):
        d, ok = probe(v)
        if ok:
            if not best_ok or d > best_d:
                best_v, best_d, best_ok = v, d, True
        elif not best_ok and d > best_d:
            best_v, best_d = v, d
    return best_v


# ---------------------------------------------------------------- 加 / 删
def add_hydrogens(mol, indices=None, max_total=None):
    """按价键补氢，返回新加的 H 序号。

    indices : 要补的重原子序号；None = 所有重原子。
    max_total : 本次最多加几个 H；None = 不限。
    """
    if max_total is not None:
        max_total = int(max_total)
        if max_total <= 0:
            return []
    if indices is None:
        todo = [i for i in range(len(mol.atoms)) if mol.atoms[i].sym != "H"]
    elif isinstance(indices, (int, np.integer)):
        todo = [int(indices)]
    else:
        todo = [int(i) for i in indices]

    order = []
    seen = set()
    for i in todo:
        if not 0 <= i < len(mol.atoms):
            raise IndexError("原子序号越界：%d（共 %d 个原子）" % (i, len(mol.atoms)))
        if i not in seen:
            seen.add(i)
            order.append(i)

    added = []
    for i in order:
        if mol.atoms[i].sym == "H":
            continue
        k = missing_valence(mol, i)
        if k <= 0:
            continue
        if max_total is not None:
            k = min(k, max_total - len(added))
            if k <= 0:
                break
        ideals = _plan_directions(mol, i, k)
        length = _bond_length(mol.atoms[i].sym)
        for m in range(k):
            v = _choose_direction(mol, i, ideals[m])
            pos = mol.atoms[i].xyz + length * v
            idx = mol.add_atom("H", pos)
            mol.add_bond(i, idx)
            _ensure_orders(mol)[_key(i, idx)] = 1
            added.append(idx)
        mol.bonds_from_file = False
    return added


def remove_hydrogens(mol):
    """删掉只连一个重原子的 H（用 edit.delete_atoms 重映射键表），返回删除数。"""
    victims = []
    for i, atom in enumerate(mol.atoms):
        if atom.sym != "H":
            continue
        nb = _neighbors(mol, i)
        if len(nb) == 1 and mol.atoms[nb[0]].sym != "H":
            victims.append(i)
    if not victims:
        return 0
    return int(edit.delete_atoms(mol, victims))
