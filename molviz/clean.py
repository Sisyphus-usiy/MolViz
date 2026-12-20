# -*- coding: utf-8 -*-
"""结构清理（Clean）：轻量几何预优化。

手工搭出来的结构常见两类毛病：键长离谱、原子重叠。直接丢给 Gaussian 优化，
重叠的原子对会让第一步解析梯度爆掉——11 甲醇团簇那次 FormBX 崩掉，
最小 H···H 只有 0.56 Å（范德华半径和的 0.23 倍），就是这个问题。

这里的做法是"先把它揉回能算的样子"，不是真做力场优化：

* 力场是**简化**版本（键伸缩 + 键角弯曲 + 纯排斥），不是 UFF/MMFF。没有静电、
  没有二面角、没有色散吸引。它是"救几何"的工具，不是能量模型，别拿它的能量
  去比较构象。
* 排斥项只对拓扑距离 > 2 的原子对生效（成键对、共享邻居的 1-3 对交给键长/键角
  项），并且**只有排斥、没有吸引**，所以不会把分子压塌；代价是会主动推开
  氢键（O–H···O 1.8 Å 在 0.92×(vdw+vdw) 判据下也算"重叠"），重度清理之后
  要重新检查氢键网络。
* 优化器是最速下降 + 每步限幅 + 简单回溯，不做共轭梯度/Hessian。目标是几百步
  内把重叠消到 0，几秒内结束，够用即可。

公开接口见 __all__：find_clashes / stats / relax。
"""

import numpy as np

from . import elements

__all__ = ["find_clashes", "stats", "relax", "CLASH_TOL", "REP_SCALE"]

# 判定"重叠"的阈值：d < tol * (vdw_i + vdw_j)
CLASH_TOL = 0.8
# 排斥力开始生效的接触距离：d < REP_SCALE * (vdw_i + vdw_j)
REP_SCALE = 0.92
# 两个原子几乎重合时方向没有定义，给一个固定的分离方向（沿 +x）
_COINCIDENT_DIR = np.array([1.0, 0.0, 0.0])
# 优化器里**单个原子**受力上限（kcal/mol/Å）。两个原子几乎重合时排斥力能到 1e8，
# 按原子等比封顶后方向仍是下降方向（每原子只是乘了一个正系数），且不会出现
# "一个原子每秒飞 0.15 Å、它的邻居纹丝不动"把键扯断的情况。
# 注意：必须是**按原子**封顶。按原子对封顶会打乱同一原子上多个力的相对权重，
# 得到的合力不再是下降方向（实测 dot(g, g_num) < 0，回溯永远失败）。
_ATOM_FMAX = 200.0
# 拓扑距离 > 2 才算是"非键"；1-3 对受键角约束，不按重叠处理。
_NONBOND = 2


# ---------------------------------------------------------------- 力场常数
def _theta0(sym, cn):
    """中心原子 j 的理想键角（度），按配位数 cc。

    配位数 2 在表里是 180°（sp 线性，如炔碳），但 **O/N 的 2 配位是弯曲的**
    （水 104.5°、甲醇 C–O–H 108.5°），套 180° 会把 C–O–H 拉成直线、
    把甲醇拆坏，所以对 O/N 特判成 109.47°。这条偏离是有意的。
    """
    if cn <= 2:
        if sym in ("O", "N"):
            return 109.47
        return 180.0
    if cn == 3:
        return 120.0
    return 109.47


# ---------------------------------------------------------------- 拓扑
def _topo_matrix(n, adj, maxd=_NONBOND + 1):
    """拓扑距离矩阵：成键 = 1，共享邻居 = 2，>2 或不在同一分子 = 99。

    只 BFS 到 maxd 层，够用（我们只关心 <=2 和 >2）。
    """
    topo = np.full((n, n), 99, dtype=np.int8)
    np.fill_diagonal(topo, 0)
    for s in range(n):
        seen = np.zeros(n, dtype=bool)
        seen[s] = True
        front = [s]
        for d in range(1, maxd + 1):
            nxt = []
            for u in front:
                for v in adj[u]:
                    if not seen[v]:
                        seen[v] = True
                        topo[s, v] = d
                        nxt.append(v)
            if not nxt:
                break
            front = nxt
    return topo


def _model(mol):
    """把 Molecule 的拓扑摊平成 numpy 数组（一次成型，供 find_clashes/relax 复用）。

    不改动 mol，也不重新判定成键——清理过程绝不改键，只挪坐标。
    返回 None 表示空分子。
    """
    n = len(mol.atoms)
    if n == 0:
        return None

    syms = [a.sym for a in mol.atoms]
    cov = np.array([elements.cov(s) for s in syms], dtype=float)
    vdw = np.array([elements.vdw(s) for s in syms], dtype=float)

    bonds = []
    for item in mol.bonds:
        i, j = int(item[0]), int(item[1])
        if 0 <= i < n and 0 <= j < n and i != j:
            bonds.append((min(i, j), max(i, j)))
    bonds = sorted(set(bonds))

    adj = [[] for _ in range(n)]
    for i, j in bonds:
        adj[i].append(j)
        adj[j].append(i)

    topo = _topo_matrix(n, adj)

    # 成键项
    if bonds:
        bi = np.array([b[0] for b in bonds], dtype=np.intp)
        bj = np.array([b[1] for b in bonds], dtype=np.intp)
        r0 = cov[bi] + cov[bj]
    else:
        bi = bj = np.zeros(0, dtype=np.intp)
        r0 = np.zeros(0)

    # 键角项：每个中心原子的每一对邻居
    ang_j, ang_i, ang_k, ang_t0 = [], [], [], []
    for j in range(n):
        nb = sorted(set(adj[j]))
        cn = len(nb)
        if cn < 2:
            continue
        t0 = np.radians(_theta0(syms[j], cn))
        for a in range(cn):
            for b in range(a + 1, cn):
                ang_j.append(j)
                ang_i.append(nb[a])
                ang_k.append(nb[b])
                ang_t0.append(t0)
    if ang_j:
        aj = np.array(ang_j, dtype=np.intp)
        ai = np.array(ang_i, dtype=np.intp)
        ak = np.array(ang_k, dtype=np.intp)
        at0 = np.array(ang_t0, dtype=float)
    else:
        aj = ai = ak = np.zeros(0, dtype=np.intp)
        at0 = np.zeros(0)

    # 排斥项：拓扑距离 > 2 的全部原子对
    iu, ju = np.triu_indices(n, 1)
    keep = topo[iu, ju] > _NONBOND
    pi, qi = iu[keep], ju[keep]
    dmin = REP_SCALE * (vdw[pi] + vdw[qi])

    return {
        "n": n, "syms": syms, "cov": cov, "vdw": vdw, "adj": adj, "topo": topo,
        "bonds": bonds,
        "bi": bi, "bj": bj, "r0": r0,
        "aj": aj, "ai": ai, "ak": ak, "at0": at0,
        "pi": pi, "qi": qi, "dmin": dmin,
    }


def _pairs_dist(x, m):
    """当前坐标下所有非键对的距离。"""
    if m["pi"].size == 0:
        return np.zeros(0)
    return np.linalg.norm(x[m["pi"]] - x[m["qi"]], axis=1)


# ---------------------------------------------------------------- 查询
def find_clashes(mol, tol=CLASH_TOL):
    """返回 [(i, j, d)]：非成键原子对距离 < tol*(vdw_i+vdw_j)，按 d 升序。

    "非成键"按拓扑距离 > 2 算：直接成键的对不查，共享一个邻居的 1-3 对也不查
    （它们由键角约束，H–C–H 的 1.8 Å 不是重叠）。这样和 relax() 的排斥项口径
    一致，relax 之后才能真的把这批对消干净。
    """
    m = _model(mol)
    if m is None or m["pi"].size == 0:
        return []
    x = np.asarray(mol.coords(), dtype=float)
    d = _pairs_dist(x, m)
    thr = float(tol) * (m["vdw"][m["pi"]] + m["vdw"][m["qi"]])
    hit = np.nonzero(d < thr)[0]
    out = [(int(m["pi"][k]), int(m["qi"][k]), float(d[k])) for k in hit]
    out.sort(key=lambda t: t[2])
    return out


def stats(mol):
    """返回 dict：n_atoms, n_bonds, min_nonbonded（非成键最近距离，Å）,
    clashes（find_clashes 长度）, bond_rms（相对共价半径和的键长偏差 RMS，Å）。
    """
    n = len(mol.atoms)
    if n == 0:
        return {"n_atoms": 0, "n_bonds": 0, "min_nonbonded": float("inf"),
                "clashes": 0, "bond_rms": 0.0}
    m = _model(mol)
    x = np.asarray(mol.coords(), dtype=float)

    d = _pairs_dist(x, m)
    min_nb = float(d.min()) if d.size else float("inf")
    thr = CLASH_TOL * (m["vdw"][m["pi"]] + m["vdw"][m["qi"]])
    n_clash = int(np.count_nonzero(d < thr)) if d.size else 0

    if m["bi"].size:
        r = np.linalg.norm(x[m["bi"]] - x[m["bj"]], axis=1)
        dev = r - m["r0"]
        bond_rms = float(np.sqrt(np.mean(dev ** 2)))
    else:
        bond_rms = 0.0

    return {"n_atoms": int(n), "n_bonds": len(m["bonds"]),
            "min_nonbonded": min_nb, "clashes": n_clash,
            "bond_rms": bond_rms}


# ---------------------------------------------------------------- 能量与力
def _energy(x, m, k_bond, k_angle, k_rep, want_grad=True):
    """能量（kcal/mol）与梯度。

    梯度 g = dE/dx；力 F = -g。三项目标都是"够用的简谐近似"：
      键：  0.5*k_bond*(d-r0)^2，r0 = cov_i + cov_j
      角：  0.5*k_angle*(theta-theta0)^2
      排斥：k_rep*(dmin/d)^12，只在 d < dmin 时加，没有吸引项
    """
    n = m["n"]
    e = 0.0
    g = np.zeros((n, 3), dtype=float)

    # --- 键伸缩 ---
    if m["bi"].size:
        bi, bj = m["bi"], m["bj"]
        vec = x[bi] - x[bj]
        r = np.linalg.norm(vec, axis=1)
        r = np.maximum(r, 1e-9)
        u = vec / r[:, None]
        dr = r - m["r0"]
        e += 0.5 * k_bond * float(np.dot(dr, dr))
        if want_grad:
            f = -k_bond * dr[:, None] * u          # 作用在 i 上的力
            np.add.at(g, bi, -f)
            np.add.at(g, bj, f)

    # --- 键角弯曲 ---
    if m["aj"].size:
        aj, ai, ak = m["aj"], m["ai"], m["ak"]
        v1 = x[ai] - x[aj]
        v2 = x[ak] - x[aj]
        r1 = np.maximum(np.linalg.norm(v1, axis=1), 1e-9)
        r2 = np.maximum(np.linalg.norm(v2, axis=1), 1e-9)
        u1 = v1 / r1[:, None]
        u2 = v2 / r2[:, None]
        cs = np.clip(np.einsum("ij,ij->i", u1, u2), -1.0, 1.0)
        th = np.arccos(cs)
        dth = th - m["at0"]
        e += 0.5 * k_angle * float(np.dot(dth, dth))
        if want_grad:
            sn = np.sqrt(np.maximum(1.0 - cs * cs, 0.0))
            good = sn > 1e-6                    # 近乎直线的角跳过（梯度奇异）
            if np.any(good):
                c = np.zeros_like(th)
                c[good] = k_angle * dth[good] / sn[good]
                gi = c[:, None] * (cs[:, None] * u1 - u2) / r1[:, None]
                gk = c[:, None] * (cs[:, None] * u2 - u1) / r2[:, None]
                np.add.at(g, ai[good], gi[good])
                np.add.at(g, ak[good], gk[good])
                np.add.at(g, aj[good], -(gi[good] + gk[good]))

    # --- 排斥（只对拓扑距离 >2 的对，只有排斥没有吸引）---
    if m["pi"].size:
        pi, qi, dmin = m["pi"], m["qi"], m["dmin"]
        vec = x[pi] - x[qi]
        r = np.linalg.norm(vec, axis=1)
        rc = np.maximum(r, 1e-6)
        near = rc < dmin
        if np.any(near):
            kk = np.nonzero(near)[0]
            ratio = dmin[kk] / rc[kk]
            e += k_rep * float(np.sum(ratio ** 12))
            if want_grad:
                # 单位方向 u = (r_i-r_j)/d；完全重合时 u 无定义，用固定方向兜底，
                # 否则两个重合原子的力恰好是零向量，永远分不开。
                u = vec[kk] / rc[kk, None]
                flat = r[kk] < 1e-6
                if np.any(flat):
                    u[flat] = _COINCIDENT_DIR
                # dE/dd < 0，力沿 u 把两个原子推开
                coef = 12.0 * k_rep * (dmin[kk] ** 12) / (rc[kk] ** 13)
                f = coef[:, None] * u
                np.add.at(g, pi[kk], -f)
                np.add.at(g, qi[kk], f)

    return e, g


def _expand_2hops(active, adj, rounds=2):
    """把 active 里的原子往外扩 n 跳邻居（"参与重叠的原子及其 2 跳邻居"）。"""
    for _ in range(int(rounds)):
        new = active.copy()
        for i in np.nonzero(active)[0]:
            for v in adj[int(i)]:
                new[v] = True
        if np.array_equal(new, active):
            break
        active = new
    return active


def _cap_atom_forces(g, cap=None):
    """把每个原子所受合力按比例缩到 cap 以内（方向不变，仍是下降方向）。

    cap=None 用模块常量 _ATOM_FMAX；cap<=0 表示不封顶（测试/对比用）。
    """
    if cap is None:
        cap = _ATOM_FMAX
    if cap is None or cap <= 0:
        return g
    mag = np.linalg.norm(g, axis=1)
    over = mag > cap
    if not np.any(over):
        return g
    g = g.copy()
    g[over] *= (cap / mag[over])[:, None]
    return g


# ---------------------------------------------------------------- 松弛
def relax(mol, steps=400, max_step=0.15, k_bond=300.0, k_angle=40.0,
          k_rep=0.6, only_clashes=True, freeze=()):
    """原地松弛几何（不改成键、不改元素）。返回 dict：
    steps_done, max_disp（任一原子最大位移 Å）, rms_disp, clashes_before,
    clashes_after, min_dist_before, min_dist_after, converged(bool)。

    参数：
      steps      最多迭代步数，0 表示只统计不动手
      max_step   单步单原子最大位移（Å），防止一步跳飞
      k_bond/k_angle/k_rep  三项力常数（kcal/mol 体系）
      only_clashes  True 时只让"参与重叠的原子 + 其 2 跳邻居"动，其余原子原地不动，
                    避免把本来挺好的结构整体揉变形；False 则全分子松弛
      freeze     原子序号集合，这些原子全程固定（Atom.frozen 也自动被尊重）
    """
    n = len(mol.atoms)
    x0 = np.array([a.xyz for a in mol.atoms], dtype=float) if n else np.zeros((0, 3))

    m = _model(mol)
    before = find_clashes(mol) if m is not None else []
    clash_before = len(before)
    d_before = _pairs_dist(x0, m) if m is not None else np.zeros(0)
    min_before = float(d_before.min()) if d_before.size else float("inf")

    res = {"steps_done": 0, "max_disp": 0.0, "rms_disp": 0.0,
           "clashes_before": clash_before, "clashes_after": clash_before,
           "min_dist_before": min_before, "min_dist_after": min_before,
           "converged": False}

    if m is None or steps <= 0:
        res["converged"] = (clash_before == 0)
        return res

    # 谁可以动
    frozen = np.zeros(n, dtype=bool)
    for i in freeze:
        if 0 <= int(i) < n:
            frozen[int(i)] = True
    for i, a in enumerate(mol.atoms):
        if getattr(a, "frozen", False):
            frozen[i] = True

    active = np.ones(n, dtype=bool)
    if only_clashes:
        active = np.zeros(n, dtype=bool)
        for (i, j, _d) in before:
            active[i] = True
            active[j] = True
        if not active.any():
            res["converged"] = True          # 没有重叠，什么都不用做
            return res
        active = _expand_2hops(active, m["adj"], 2)

    movable = active & ~frozen
    if not movable.any():
        res["converged"] = (clash_before == 0)
        return res

    x = x0.copy()
    energy, grad = _energy(x, m, k_bond, k_angle, k_rep)
    grad[~movable] = 0.0
    grad = _cap_atom_forces(grad, _ATOM_FMAX)

    step_len = float(max_step)       # 当前信任步长（会被回溯砍小、成功后再放大）
    converged = False
    steps_done = 0

    for _it in range(int(steps)):
        gmax = float(np.abs(grad).max())
        if gmax < 1e-10:
            converged = True
            break
        scale = step_len / gmax
        dx = None
        ok = False
        for _back in range(8):
            trial = -grad * scale        # 力 F = -g，沿 -g 下降
            e2, _ = _energy(x + trial, m, k_bond, k_angle, k_rep, want_grad=False)
            if e2 <= energy + 1e-12:
                dx = trial
                energy = e2
                ok = True
                break
            scale *= 0.5
            step_len *= 0.5
        if not ok:
            converged = True             # 再小的步也降不下去，认为到底了
            break

        x = x + dx
        steps_done += 1
        if float(np.abs(dx).max()) < 1e-4:
            converged = True
            break
        step_len = min(float(max_step), step_len * 1.2)
        energy, grad = _energy(x, m, k_bond, k_angle, k_rep)
        grad[~movable] = 0.0
        grad = _cap_atom_forces(grad, _ATOM_FMAX)

    # 写回坐标（只改 xyz，原子顺序、元素、成键都不动）
    for i, atom in enumerate(mol.atoms):
        atom.xyz = x[i].copy()

    disp = np.linalg.norm(x - x0, axis=1)
    d_after = _pairs_dist(x, m)
    thr = CLASH_TOL * (m["vdw"][m["pi"]] + m["vdw"][m["qi"]])
    clash_after = int(np.count_nonzero(d_after < thr)) if d_after.size else 0

    res.update({
        "steps_done": int(steps_done),
        "max_disp": float(disp.max()) if n else 0.0,
        "rms_disp": float(np.sqrt(np.mean(disp ** 2))) if n else 0.0,
        "clashes_after": clash_after,
        "min_dist_after": float(d_after.min()) if d_after.size else float("inf"),
        "converged": bool(converged),
    })
    return res
