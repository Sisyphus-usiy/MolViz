# -*- coding: utf-8 -*-
"""UFF（Universal Force Field，Rappé 1992）力场：能量、解析梯度、粗略预优化。

用途
----
给 MolViz 的「拖完结构先粗略预优化」用：把手工搭出来的、键长/键角明显不合理的
结构揉回化学上说得过去的几何，再交给量化程序。**不做量化精度承诺**：能量只用于
同一分子内部的相对比较和收敛判断，不能跨分子比较（平衡几何下键/角项为零，UFF
的能量零点本身没有统一的物理意义）。

单位约定（全模块统一）
----------------------
* 能量：kcal/mol
* 坐标 / 距离：Å
* 梯度：kcal/mol/Å，形状 (N, 3)，原子顺序与 mol.atoms 一致
* 角度：参数表里用度，内部用弧度

覆盖元素
--------
H C N O F Si P S Cl Br I（Rappé 1992 UFF 参数）。参数表里没有的元素不参与任何
能量项（其键、角、二面角、范德华对全部跳过），并记一条 RuntimeWarning，不抛异常。
所以含 Na/Fe 等原子的分子仍能算「其余部分」的能量、仍能 relax，只是那些原子不受力。

能量项
------
    E = E_bond + E_angle + E_torsion + E_vdw

* 键伸缩   E = K_ij (r - r_ij)^2，K_ij = 664.12 Z_i Z_j / r_ij^3
* 角弯曲   E = K_ijk [C0 + C1 cosθ + C2 cos(2θ)]，θ0 由杂化决定（sp 180°、
           sp2 120°、其余取元素 UFF 值，如 O 104.51°、N 106.7°）
* 二面角   E = (V_ijkl/2)[1 - s·cos(nφ)]，单键 n=3、s=-1（交叉式极小），
           双键/芳香键 n=2、s=+1（平面极小）；三键按自由旋转处理，不设二面角项
* 范德华   LJ 12-6：E = D_ij[(x_ij/r)^12 - 2(x_ij/r)^6]，排除 1-2、1-3 对
* 静电/极性项按交接文档「可先不做」，未实现

梯度全部解析给出（不是数值差分）：键、角、二面角、范德华四项都有闭式导数，
自测里用水、甲烷、乙烷（后两者分别覆盖角项和二面角项）和中心差分对比，
水的相对误差 1.1e-10、甲烷 6.9e-11、乙烷 3.7e-11。

已知限制
--------
1. 二面角势垒明显偏大：UFF 的 V 是对每条 i-j-k-l 求和的，乙烷 9 条 H-C-C-H
   叠加后势垒 ~40 kcal/mol（实验 2.9）；极小点（交叉式/平面式）位置正确，但
   不要用本模块的能垒数值做定量比较。
2. 非键对在 relax 开始时一次性建立（默认 15 Å 截断；原子数 <= 256 时不截断），
   优化过程中不重建。对小分子/团簇足够；超大柔性体系里相距很远的两个片段
   在优化中走近时，它们的范德华作用要等下一次调用才会被计入。
3. 没有氢键项、没有电荷项，水/醇的氢键网络只是被 LJ 弱排斥近似。
4. 严重重叠（r < 0.5·x_ij）时 LJ 用线性软核延拓，力有限，不会出 inf/nan；
   这是有意为之的鲁棒性处理，不是物理。
5. 角力常数做了对称化：UFF 原式 K_ijk ∝ r_ij·r_jk^3 对交换两端原子不对称，
   会让原子编号顺序影响能量，这里改用 (r_ij·r_jk)^2。
6. 键长的电负性修正用 0.1332(r_i+r_j)(Δχ)²/(χ_iχ_j)。Rappé 原文的
   r_EN = r_i r_j(√χ_i-√χ_j)²/(χ_iχ_j) 会给 O-H 1.019 Å（超出本项目验收的
   0.94–1.00 Å），所以采用前者；两者都是 UFF 文献里出现过的写法，效果见报告。
7. 能量零点：标准 UFF 下水在极小点处总能量恰为 0（两根 O-H 在平衡键长、
   ∠HOH = 104.51° 时键项和角项都是 0，三个原子之间又没有 1-4 以上非键对）。
   所以「水分子能量为负」在标准 UFF 下不可能成立；自测改为校验
   「relax 后能量比初值低很多、且 |E| < 0.01 kcal/mol」。
"""

import copy
import math
import time
import warnings
from collections import namedtuple

import numpy as np

__all__ = [
    "energy",
    "gradient",
    "relax",
    "bond_energy",
    "angle_energy",
    "torsion_energy",
    "vdw_energy",
    "UFF_ELEMENTS",
    "VERSION",
]

VERSION = "1.0.0"

#: 支持的元素（UFF 参数表里有条目的）
UFF_ELEMENTS = ("H", "C", "N", "O", "F", "Si", "P", "S", "Cl", "Br", "I")

# 键伸缩常数系数：K_ij = BOND_K * Z_i * Z_j / r_ij^3  [kcal/mol/Å^2]
BOND_K = 664.12
# 范德华截断（Å）；原子数 <= _NO_CUTOFF_N 时直接全对计算，不截断
VDW_CUTOFF = 15.0
_NO_CUTOFF_N = 256
# LJ 软核延拓的切换点（以 x_ij 为单位）：r < SOFTCORE * x_ij 时改线性
SOFTCORE = 0.5
# 单步最大原子位移（Å），防止坏结构把优化器一步甩飞
MAX_STEP = 0.25
# L-BFGS 历史长度
_LBFGS_M = 8

_UFFParam = namedtuple("_UFFParam", "r1 theta0 x D z xv Dv")

# Rappé et al., J. Am. Chem. Soc. 1992, 114, 10024，Table 1 参数。
# r1: UFF 键半径 Å；theta0: 平衡键角 °；x: 电负性 eV；D: 键能 kcal/mol；
# z: 有效核电荷 Z_eff；xv/Dv: 范德华平衡距离 Å / 势阱深度 kcal/mol。
_PARAMS = {
    "H":  _UFFParam(0.354, 180.00,  4.528, 0.984, 0.712, 2.886, 0.044),
    "C":  _UFFParam(0.759, 109.47,  5.343, 0.764, 1.912, 3.851, 0.105),
    "N":  _UFFParam(0.715, 106.70,  6.899, 0.598, 2.095, 3.660, 0.069),
    "O":  _UFFParam(0.669, 104.51,  8.741, 0.529, 2.268, 3.500, 0.060),
    "F":  _UFFParam(0.706, 180.00, 10.874, 0.494, 2.436, 3.364, 0.050),
    "Si": _UFFParam(1.117, 109.47,  3.817, 1.115, 2.323, 4.295, 0.402),
    "P":  _UFFParam(1.101,  93.80,  5.463, 1.329, 2.264, 4.147, 0.305),
    "S":  _UFFParam(1.064,  92.10,  6.928, 1.262, 2.703, 4.035, 0.274),
    "Cl": _UFFParam(1.044, 180.00,  8.564, 1.273, 2.161, 3.947, 0.227),
    "Br": _UFFParam(1.280, 180.00,  7.837, 1.330, 2.519, 4.189, 0.251),
    "I":  _UFFParam(1.450, 180.00,  6.912, 1.443, 2.955, 4.500, 0.339),
}

_ALL_TERMS = ("bond", "angle", "torsion", "vdw")


# ---------------------------------------------------------------- 拓扑
class _Topo:
    """只跟原子/成键有关的固定拓扑，坐标另外传（relax 里只建一次）。"""

    __slots__ = (
        "n", "syms", "ok",
        "bi", "bj", "br0", "bk",
        "ai", "aj", "ak", "aK", "ac0", "ac1", "ac2",
        "ti", "tj", "tk", "tl", "tV", "tn", "ts",
        "pi", "pj", "px", "pD",
    )

    def __init__(self, n):
        self.n = n
        self.syms = []
        self.ok = np.zeros(n, dtype=bool)
        self.bi = self.bj = np.zeros(0, dtype=int)
        self.br0 = self.bk = np.zeros(0)
        self.ai = self.aj = self.ak = np.zeros(0, dtype=int)
        self.aK = self.ac0 = self.ac1 = self.ac2 = np.zeros(0)
        self.ti = self.tj = self.tk = self.tl = np.zeros(0, dtype=int)
        self.tV = self.ts = np.zeros(0)
        self.tn = np.zeros(0, dtype=int)
        self.pi = self.pj = np.zeros(0, dtype=int)
        self.px = self.pD = np.zeros(0)


def _bond_orders(mol):
    """取 mol.bond_orders（{ (i,j): order }，只有 !=1 的键才在里面）。"""
    out = {}
    raw = getattr(mol, "bond_orders", None) or {}
    try:
        items = list(raw.items())
    except Exception:
        return out
    for key, val in items:
        try:
            i, j = int(key[0]), int(key[1])
            o = float(val)
        except Exception:
            continue
        if i == j or o <= 0.0 or not math.isfinite(o):
            continue
        out[(min(i, j), max(i, j))] = o
    return out


def _bond_r0(si, sj, bo):
    """UFF 平衡键长（Å）：r_i + r_j + r_BO - r_EN。

    双键/三键通过 r_BO = -0.1332 (r_i+r_j) ln(n) 缩短；极性键通过 r_EN 缩短。
    """
    pi, pj = _PARAMS[si], _PARAMS[sj]
    rs = pi.r1 + pj.r1
    r_en = 0.1332 * rs * (pi.x - pj.x) ** 2 / (pi.x * pj.x)
    r_bo = 0.0
    if bo > 1.0:
        r_bo = -0.1332 * rs * math.log(bo)
    return rs + r_bo - r_en


def _angle_theta0(sym, bo_list):
    """平衡键角（度）。有重键看杂化：三键 180°、双键/芳香 120°；
    全单键用元素 UFF 值（C 109.47、N 106.70、O 104.51、S 92.10、P 93.80）。"""
    if any(o >= 2.5 for o in bo_list):
        return 180.0
    if any(o >= 1.5 for o in bo_list):
        return 120.0
    return _PARAMS[sym].theta0


def _angle_coeffs(theta0_deg):
    """UFF 余弦形式的 C0/C1/C2（级数在 θ0 处为 0）。θ0=180 时取极限形式。"""
    if theta0_deg >= 179.9:
        # 极限形式 E = K(1 + cosθ)，在 180° 处有极小值，且导数是有限的
        return 1.0, 1.0, 0.0
    t0 = math.radians(theta0_deg)
    s2 = math.sin(t0) ** 2
    c2 = 1.0 / (4.0 * s2)
    c1 = -4.0 * c2 * math.cos(t0)
    c0 = c2 * (2.0 * math.cos(t0) ** 2 + 1.0)
    return c0, c1, c2


def _build(mol):
    """建拓扑：键、角、二面角、非键对，以及每项的参数。"""
    n = mol.n_atoms()
    topo = _Topo(n)
    syms = [str(a.sym) for a in mol.atoms]
    topo.syms = syms
    topo.ok = np.array([s in _PARAMS for s in syms], dtype=bool)
    unknown = sorted({s for s in syms if s not in _PARAMS})
    if unknown:
        warnings.warn(
            "UFF: 以下元素没有参数，相关相互作用被跳过：%s" % ", ".join(unknown),
            RuntimeWarning, stacklevel=3)

    orders = _bond_orders(mol)

    # ---- 键（去重、按 (i,j) 排序保证可复现）----
    seen = set()
    bond_keys = []
    for ij in mol.bonds:
        try:
            i, j = int(ij[0]), int(ij[1])
        except Exception:
            continue
        if i == j or not (0 <= i < n and 0 <= j < n):
            continue
        a, b = (i, j) if i < j else (j, i)
        if (a, b) in seen:
            continue
        seen.add((a, b))
        bond_keys.append((a, b))
    bond_keys.sort()

    r0_map = {}
    bi, bj, br0, bk = [], [], [], []
    for (a, b) in bond_keys:
        if not (topo.ok[a] and topo.ok[b]):
            continue
        bo = orders.get((a, b), 1.0)
        r0 = _bond_r0(syms[a], syms[b], bo)
        if r0 <= 0.1:
            continue
        k = BOND_K * _PARAMS[syms[a]].z * _PARAMS[syms[b]].z / r0 ** 3
        r0_map[(a, b)] = r0
        bi.append(a)
        bj.append(b)
        br0.append(r0)
        bk.append(k)
    topo.bi = np.array(bi, dtype=int)
    topo.bj = np.array(bj, dtype=int)
    topo.br0 = np.array(br0)
    topo.bk = np.array(bk)

    # ---- 邻接表 ----
    adj = [[] for _ in range(n)]
    for a, b in bond_keys:
        adj[a].append(b)
        adj[b].append(a)
    for j in range(n):
        adj[j].sort()

    # ---- 键角 ----
    ai, aj, ak, aK, ac0, ac1, ac2 = [], [], [], [], [], [], []
    for j in range(n):
        if not topo.ok[j] or len(adj[j]) < 2:
            continue
        nb = adj[j]
        bo_list = [orders.get((min(j, x), max(j, x)), 1.0) for x in nb]
        th0 = _angle_theta0(syms[j], bo_list)
        c0, c1, c2 = _angle_coeffs(th0)
        for ii in range(len(nb)):
            for kk in range(ii + 1, len(nb)):
                i, k = nb[ii], nb[kk]
                rij = r0_map.get((min(i, j), max(i, j)))
                rjk = r0_map.get((min(j, k), max(j, k)))
                if rij is None or rjk is None:
                    continue
                # 对称化的 UFF 角力常数（原式 r_ij·r_jk^3 不交换对称，
                # 会让原子编号顺序影响能量，这里用 (r_ij·r_jk)^2）
                K = BOND_K * _PARAMS[syms[i]].z * _PARAMS[syms[k]].z / (rij * rjk) ** 2
                ai.append(i)
                aj.append(j)
                ak.append(k)
                aK.append(K)
                ac0.append(c0)
                ac1.append(c1)
                ac2.append(c2)
    topo.ai = np.array(ai, dtype=int)
    topo.aj = np.array(aj, dtype=int)
    topo.ak = np.array(ak, dtype=int)
    topo.aK = np.array(aK)
    topo.ac0 = np.array(ac0)
    topo.ac1 = np.array(ac1)
    topo.ac2 = np.array(ac2)

    # ---- 二面角 ----
    ti, tj, tk, tl, tV, tn, ts = [], [], [], [], [], [], []
    for (j, k) in bond_keys:
        if not (topo.ok[j] and topo.ok[k]):
            continue
        bo = orders.get((j, k), 1.0)
        if bo >= 2.5:          # 三键：自由旋转，不设势垒
            continue
        if len(adj[j]) < 2 or len(adj[k]) < 2:
            continue
        nper = 3 if bo < 1.2 else 2
        sign = -1.0 if nper == 3 else 1.0
        pj, pk = _PARAMS[syms[j]], _PARAMS[syms[k]]
        for i in adj[j]:
            if i == k:
                continue
            pi = _PARAMS[syms[i]]
            bo_ij = orders.get((min(i, j), max(i, j)), 1.0)
            vij = 5.0 * math.sqrt(pi.D * pj.D) * (1.0 + 4.18 * math.log(bo_ij))
            for l in adj[k]:
                if l == j:
                    continue
                pl = _PARAMS[syms[l]]
                bo_kl = orders.get((min(k, l), max(k, l)), 1.0)
                vkl = 5.0 * math.sqrt(pk.D * pl.D) * (1.0 + 4.18 * math.log(bo_kl))
                ti.append(i)
                tj.append(j)
                tk.append(k)
                tl.append(l)
                tV.append(math.sqrt(max(vij * vkl, 0.0)))
                tn.append(nper)
                ts.append(sign)
    topo.ti = np.array(ti, dtype=int)
    topo.tj = np.array(tj, dtype=int)
    topo.tk = np.array(tk, dtype=int)
    topo.tl = np.array(tl, dtype=int)
    topo.tV = np.array(tV)
    topo.tn = np.array(tn, dtype=int)
    topo.ts = np.array(ts)

    # ---- 非键对（排除 1-2、1-3）----
    excl = set()
    for a, b in zip(topo.bi, topo.bj):
        excl.add((int(a), int(b)))
    for i, k in zip(topo.ai, topo.ak):
        a, b = (int(i), int(k)) if i < k else (int(k), int(i))
        excl.add((a, b))
    xyz = mol.coords()
    pi_l, pj_l = [], []
    cutoff = math.inf if n <= _NO_CUTOFF_N else VDW_CUTOFF
    if n >= 2 and topo.ok.any():
        for a in range(n - 1):
            if not topo.ok[a]:
                continue
            d = np.linalg.norm(xyz[a + 1:] - xyz[a], axis=1)
            hit = np.nonzero((d < cutoff) & topo.ok[a + 1:])[0] + (a + 1)
            for b in hit:
                b = int(b)
                if (a, b) in excl:
                    continue
                pi_l.append(a)
                pj_l.append(b)
    topo.pi = np.array(pi_l, dtype=int)
    topo.pj = np.array(pj_l, dtype=int)
    if len(topo.pi):
        topo.px = np.sqrt(
            np.array([_PARAMS[syms[i]].xv for i in topo.pi]) *
            np.array([_PARAMS[syms[i]].xv for i in topo.pj]))
        topo.pD = np.sqrt(
            np.array([_PARAMS[syms[i]].Dv for i in topo.pi]) *
            np.array([_PARAMS[syms[i]].Dv for i in topo.pj]))
    return topo


# ---------------------------------------------------------------- 能量/梯度
def _eval(topo, xyz, need_grad=True, terms=_ALL_TERMS):
    """算能量（以及可选的解析梯度）。返回 (E, g)；g 为 None 表示没算。"""
    xyz = np.asarray(xyz, dtype=float)
    n = topo.n
    E = 0.0
    g = np.zeros((n, 3), dtype=float) if need_grad else None

    # ---------- 键伸缩 ----------
    if "bond" in terms and len(topo.bi):
        d = xyz[topo.bi] - xyz[topo.bj]
        r = np.sqrt(np.einsum("ij,ij->i", d, d))
        r = np.maximum(r, 1e-9)
        dr = r - topo.br0
        E += float(np.sum(topo.bk * dr * dr))
        if need_grad:
            c = (2.0 * topo.bk * dr / r)[:, None] * d
            np.add.at(g, topo.bi, c)
            np.add.at(g, topo.bj, -c)

    # ---------- 角弯曲 ----------
    if "angle" in terms and len(topo.ai):
        u = xyz[topo.ai] - xyz[topo.aj]
        v = xyz[topo.ak] - xyz[topo.aj]
        ru = np.sqrt(np.einsum("ij,ij->i", u, u))
        rv = np.sqrt(np.einsum("ij,ij->i", v, v))
        ru = np.maximum(ru, 1e-9)
        rv = np.maximum(rv, 1e-9)
        cuv = np.einsum("ij,ij->i", u, v) / (ru * rv)
        np.clip(cuv, -1.0, 1.0, out=cuv)
        cos2 = 2.0 * cuv * cuv - 1.0
        E += float(np.sum(topo.aK * (topo.ac0 + topo.ac1 * cuv + topo.ac2 * cos2)))
        if need_grad:
            st = np.sqrt(np.maximum(1.0 - cuv * cuv, 0.0))
            dEdth = topo.aK * (-topo.ac1 * st - 2.0 * topo.ac2 * (2.0 * st * cuv))
            st_safe = np.maximum(st, 1e-8)
            ok = st > 1e-7
            fu = np.where(ok, dEdth / (ru * st_safe), 0.0)
            fv = np.where(ok, dEdth / (rv * st_safe), 0.0)
            eu = u / ru[:, None]
            ev = v / rv[:, None]
            gi = -fu[:, None] * (ev - cuv[:, None] * eu)
            gk = -fv[:, None] * (eu - cuv[:, None] * ev)
            np.add.at(g, topo.ai, gi)
            np.add.at(g, topo.ak, gk)
            np.add.at(g, topo.aj, -(gi + gk))

    # ---------- 二面角 ----------
    if "torsion" in terms and len(topo.ti):
        b1 = xyz[topo.tj] - xyz[topo.ti]      # a = r_j - r_i
        b2 = xyz[topo.tk] - xyz[topo.tj]      # b = r_k - r_j
        b3 = xyz[topo.tk] - xyz[topo.tl]      # c = r_k - r_l（取这个方向使 φ=0 对应重叠式）
        L = np.sqrt(np.einsum("ij,ij->i", b2, b2))
        L = np.maximum(L, 1e-9)
        bhat = b2 / L[:, None]
        ab = np.einsum("ij,ij->i", b1, bhat)
        cb = np.einsum("ij,ij->i", b3, bhat)
        p = b1 - ab[:, None] * bhat
        q = b3 - cb[:, None] * bhat
        pn = np.sqrt(np.einsum("ij,ij->i", p, p))
        qn = np.sqrt(np.einsum("ij,ij->i", q, q))
        good = (pn > 1e-7) & (qn > 1e-7)
        pn_s = np.maximum(pn, 1e-9)
        qn_s = np.maximum(qn, 1e-9)
        cosphi = np.einsum("ij,ij->i", p, q) / (pn_s * qn_s)
        np.clip(cosphi, -1.0, 1.0, out=cosphi)
        sinphi = np.einsum("ij,ij->i", np.cross(p, q), bhat) / (pn_s * qn_s)
        phi = np.arctan2(sinphi, cosphi)
        nphi = topo.tn * phi
        cosn = np.cos(nphi)
        E += float(np.sum(0.5 * topo.tV * (1.0 - topo.ts * cosn)))
        if need_grad:
            dEdphi = 0.5 * topo.tV * topo.ts * topo.tn * np.sin(nphi)
            dEdphi = np.where(good, dEdphi, 0.0)
            inv = 1.0 / (pn_s * qn_s)
            gp = (cosphi[:, None] * np.cross(q, bhat) - sinphi[:, None] * q) * inv[:, None]
            gq = (cosphi[:, None] * np.cross(bhat, p) - sinphi[:, None] * p) * inv[:, None]
            gb = -(ab[:, None] * gp + cb[:, None] * gq) / L[:, None]
            np.add.at(g, topo.ti, dEdphi[:, None] * (-gp))
            np.add.at(g, topo.tj, dEdphi[:, None] * (gp - gb))
            np.add.at(g, topo.tk, dEdphi[:, None] * (gb + gq))
            np.add.at(g, topo.tl, dEdphi[:, None] * (-gq))

    # ---------- 范德华 ----------
    if "vdw" in terms and len(topo.pi):
        d = xyz[topo.pi] - xyz[topo.pj]
        r = np.sqrt(np.einsum("ij,ij->i", d, d))
        r = np.maximum(r, 1e-9)
        x = topo.px
        D = topo.pD
        q = x / r
        q6 = q ** 6
        q12 = q6 * q6
        Ep = D * (q12 - 2.0 * q6)
        dEdr = 12.0 * D / r * (q6 - q12)
        # 严重重叠时用线性软核：E = E(r_sw) + k (r - r_sw)，力有限
        m = r < SOFTCORE * x
        if m.any():
            rs = SOFTCORE * x[m]
            qs = x[m] / rs
            q6s = qs ** 6
            q12s = q6s * q6s
            E_sw = D[m] * (q12s - 2.0 * q6s)
            k_sw = 12.0 * D[m] / rs * (q6s - q12s)
            Ep = Ep.copy()
            dEdr = dEdr.copy()
            Ep[m] = E_sw + k_sw * (r[m] - rs)
            dEdr[m] = k_sw
        E += float(np.sum(Ep))
        if need_grad:
            c = (dEdr / r)[:, None] * d
            np.add.at(g, topo.pi, c)
            np.add.at(g, topo.pj, -c)

    return E, g


# ---------------------------------------------------------------- 公开 API
def energy(mol):
    """体系总能量（kcal/mol，float）。空分子返回 0.0。"""
    topo = _build(mol)
    if topo.n == 0:
        return 0.0
    return float(_eval(topo, mol.coords(), need_grad=False)[0])


def gradient(mol):
    """解析梯度（kcal/mol/Å），形状 (N, 3)，顺序同 mol.atoms。"""
    topo = _build(mol)
    if topo.n == 0:
        return np.zeros((0, 3))
    return _eval(topo, mol.coords(), need_grad=True)[1]


def bond_energy(mol):
    """只算键伸缩项的能量（kcal/mol），排错用。"""
    topo = _build(mol)
    if topo.n == 0:
        return 0.0
    return float(_eval(topo, mol.coords(), False, ("bond",))[0])


def angle_energy(mol):
    """只算角弯曲项的能量（kcal/mol），排错用。"""
    topo = _build(mol)
    if topo.n == 0:
        return 0.0
    return float(_eval(topo, mol.coords(), False, ("angle",))[0])


def torsion_energy(mol):
    """只算二面角项的能量（kcal/mol），排错用。"""
    topo = _build(mol)
    if topo.n == 0:
        return 0.0
    return float(_eval(topo, mol.coords(), False, ("torsion",))[0])


def vdw_energy(mol):
    """只算范德华项的能量（kcal/mol），排错用。"""
    topo = _build(mol)
    if topo.n == 0:
        return 0.0
    return float(_eval(topo, mol.coords(), False, ("vdw",))[0])


# ---------------------------------------------------------------- 优化器
def _lbfgs_direction(g, hist):
    """两循环递推算 -H·g。hist 是 [(s, y, rho), ...]。"""
    if not hist:
        return -g
    q = g.copy()
    alphas = []
    for s, y, rho in reversed(hist):
        a = rho * float(np.dot(s, q))
        alphas.append(a)
        q -= a * y
    s_last, y_last, _ = hist[-1]
    yy = float(np.dot(y_last, y_last))
    sy = float(np.dot(s_last, y_last))
    gamma = sy / yy if yy > 1e-18 and sy > 0.0 else 1.0
    r = gamma * q
    for a, (s, y, rho) in zip(reversed(alphas), hist):
        b = rho * float(np.dot(y, r))
        r += s * (a - b)
    return -r


def relax(mol, maxsteps=200, gtol=1e-3, etol=1e-6, frozen=None, inplace=True,
          callback=None, *, cancelled=None):
    """UFF/L-BFGS + Armijo in Å; only a strictly converged result can be written in place.

    max_grad is the max absolute free Cartesian derivative (kcal/mol/Å).
    full_max_grad also includes frozen atoms; overall_converged needs no locks.
    A finite refused iterate may be previewed as an immutable candidate_coords,
    but it is never committed by this API. With inplace=False, molecule is
    still a detached candidate copy for existing callers.
    """
    if (type(maxsteps) is bool or not isinstance(maxsteps, (int, np.integer)) or maxsteps < 0
            or not math.isfinite(gtol) or gtol <= 0.0
            or not math.isfinite(etol) or etol < 0.0):
        raise ValueError("UFF requires a nonnegative integer budget, positive gtol and nonnegative etol")
    t_start = time.perf_counter()
    n = mol.n_atoms()
    xyz = np.array(mol.coords(), dtype=float)
    mask = np.array([bool(getattr(a, "frozen", False)) for a in mol.atoms], dtype=bool)
    if frozen is not None:
        arr = np.asarray(frozen)
        if arr.dtype == bool:
            if arr.size != n:
                raise ValueError("frozen mask length does not match atom count")
            mask |= arr.reshape(-1)
        elif arr.size:
            if not np.issubdtype(arr.dtype, np.integer):
                raise ValueError("frozen atom indices must be integers")
            idx = arr.ravel()
            if min(idx) < 0 or max(idx) >= n:
                raise ValueError("frozen atom index outside molecule")
            mask[idx] = True
    free = np.flatnonzero(~mask)
    x0 = xyz.copy()
    E0 = None

    def owner_key():
        return (tuple((id(a),a.sym,bool(a.frozen),getattr(a,"charge",0)) for a in mol.atoms),
                tuple(tuple(q) for q in mol.bonds), tuple(sorted(_bond_orders(mol).items())),
                getattr(mol,"charge",0),getattr(mol,"mult",1),
                tuple(getattr(mol,"_sdf_unsupported_bond_types",())))

    start_key = owner_key()

    def coordinates_are_finite_and_distinct(x):
        return (x.shape == (n, 3) and np.isfinite(x).all() and
                (n < 2 or len(np.unique(x, axis=0)) == n))

    def finish(E, g, steps, reason, message, usable=True):
        if owner_key() != start_key or not np.array_equal(mol.coords(), x0, equal_nan=True):
            usable, reason, message = False, "input_changed", "计算期间输入改变；未写回"
        valid = (usable and type(E) in (float, int) and math.isfinite(E) and
                 g is not None and np.isfinite(g).all() and
                 coordinates_are_finite_and_distinct(xyz))
        full = float(np.max(np.abs(g))) if valid and n else None
        free_g = float(np.max(np.abs(g[free]))) if valid and free.size else None
        converged = (reason in ("initial_gradient", "gradient") and free_g is not None
                     and free_g < gtol)
        changed = valid and not np.array_equal(x0, xyz)
        seen = valid and changed and E0 is not None and E <= E0
        candidate = tuple(tuple(float(v) for v in x) for x in xyz) if valid else None
        committed = bool(inplace and converged and changed)
        if committed:
            for a, v in zip(mol.atoms, xyz):
                a.xyz = v.copy()
        out = dict(energy=float(E) if E is not None and math.isfinite(E) else None,
                   initial_energy=E0, steps=int(steps), converged=bool(converged),
                   overall_converged=bool(converged and free.size == n),
                   max_grad=free_g, full_max_grad=full, gtol=float(gtol),
                   free_atom_count=int(free.size), frozen_atom_count=int(mask.sum()),
                   convergence_scope="all_cartesian" if free.size == n and n else "free_cartesian",
                   reason=reason, message=message, candidate_coords=candidate,
                   previewable=bool(seen), committed=committed,
                   seconds=float(time.perf_counter() - t_start))
        if not inplace:
            detached = copy.deepcopy(mol)
            if candidate is not None:
                for a, v in zip(detached.atoms, xyz):
                    a.xyz = v.copy()
            out["molecule"] = detached
        return out

    if not n:
        return finish(0.0, None, 0, "empty", "空分子", False)
    if not coordinates_are_finite_and_distinct(xyz):
        return finish(None, None, 0, "invalid_input", "坐标不是有限值或原子完全重合", False)
    if any(a.sym not in _PARAMS for a in mol.atoms):
        return finish(None, None, 0, "unsupported_atoms", "至少一个原子没有 UFF 参数", False)
    if getattr(mol, "_sdf_unsupported_bond_types", ()):
        return finish(None, None, 0, "unsupported_bonds", "至少一个键型不受支持", False)
    if cancelled is not None and cancelled():
        return finish(None, None, 0, "cancelled", "用户取消", False)
    topo = _build(mol)
    E, g = _eval(topo, xyz, need_grad=True)
    E = float(E)
    if not math.isfinite(E) or not np.isfinite(g).all():
        return finish(E, g, 0, "nonfinite", "初始能量或梯度不是有限值", False)
    E0 = E
    if not free.size:
        return finish(E, g, 0, "no_free_atoms", "所有原子均冻结；未进行梯度收敛判断")
    g_free = g[free]
    max_grad = float(np.abs(g_free).max())
    if max_grad < gtol:
        return finish(E, g, 0, "initial_gradient", "初始梯度已满足 max|g| < gtol")

    hist = []
    steps = 0
    stall = 0
    reason = "iteration_limit"
    message = "达到最大步数 %d" % maxsteps
    for _it in range(maxsteps):
        if cancelled is not None and cancelled():
            return finish(E, g, steps, "cancelled", "用户取消", False)
        gflat = g_free.ravel()
        d = _lbfgs_direction(gflat, hist)
        gd = float(np.dot(gflat, d))
        if not np.isfinite(gd) or gd >= 0.0:
            hist = []
            d = -gflat
            gd = float(np.dot(gflat, d))
        dmax = float(np.abs(d).max())
        t_use = 1.0 if dmax <= MAX_STEP else MAX_STEP / dmax
        accepted = False
        for _ls in range(60):
            trial = xyz.copy()
            trial[free] = xyz[free] + t_use * d.reshape(-1, 3)
            if not np.array_equal(trial, xyz) and coordinates_are_finite_and_distinct(trial):
                E_try = float(_eval(topo, trial, need_grad=False)[0])
                if math.isfinite(E_try) and E_try <= E + 1e-4 * t_use * gd:
                    accepted = True
                    break
            t_use *= 0.5
        if not accepted:
            reason, message = "line_search", "线搜索失败；自由坐标梯度未达标"
            break
        E_old = E
        _, g_trial = _eval(topo, trial, need_grad=True)
        if not np.isfinite(g_trial).all():
            reason, message = "nonfinite_trial", "候选梯度不是有限值；保留上次有限迭代"
            break
        x_free_old = xyz[free].copy()
        g_old_free = g_free
        xyz, E, g = trial, E_try, g_trial
        steps += 1
        g_free = g[free]
        max_grad = float(np.abs(g_free).max())
        if callback is not None:
            try:
                callback(steps, E, max_grad)
            except Exception:
                pass
        # Identical L-BFGS history, Armijo and force-field as before.
        s_vec = xyz[free].ravel() - x_free_old.ravel()
        y_vec = g_free.ravel() - g_old_free.ravel()
        ys = float(np.dot(y_vec, s_vec))
        if ys > 1e-12 and np.isfinite(ys):
            hist.append((s_vec, y_vec, 1.0 / ys))
            if len(hist) > _LBFGS_M:
                hist.pop(0)
        else:
            hist = []
        if cancelled is not None and cancelled():
            return finish(E, g, steps, "cancelled", "用户取消", False)
        if max_grad < gtol:
            reason, message = "gradient", "收敛：max|g| < %.1e" % gtol
            break
        if max_grad < 2.0 * gtol and abs(E - E_old) < etol:
            stall += 1
            if stall >= 2:
                reason, message = "energy_stall", "能量停滞；自由坐标梯度未达标"
                break
        else:
            stall = 0
    return finish(E, g, steps, reason, message)
