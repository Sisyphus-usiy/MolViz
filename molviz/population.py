# -*- coding: utf-8 -*-
"""原子布居 / 电荷分析：Mulliken、Löwdin、Hirshfeld。

只从已有的平均场对象（闭壳层 RHF/RKS）读密度矩阵，不改 mf 状态、不写文件。

用法::

    from molviz import population

    q = population.mulliken(mf)          # {"charges": [...], "pop": [...], ...}
    ql = population.lowdin(mf)
    qh = population.hirshfeld(mf)        # PySCF 没有实现时返回 None
    allq = population.summary(mf)        # 三种方法合在一起 + symbols/汇总

返回的 dict 只含 Python 标量 / list，可以直接 json.dumps。

方法定义（D 是总密度矩阵，S 是 AO 重叠矩阵，Z_A 是核电荷）::

    Mulliken  q_A = Z_A - sum_{mu in A} (D S)_{mu mu}
    Löwdin    q_A = Z_A - sum_{mu in A} (S^{1/2} D S^{1/2})_{mu mu}
    Hirshfeld q_A = Z_A - int [rho_A^0(r) / sum_B rho_B^0(r)] rho(r) dr
              （rho^0 是 PySCF 自由原子 HF 密度，数值积分）

限制：
- 只支持闭壳层：mol.spin == 0 且密度矩阵是单个 2D 矩阵。UHF/UKS/ROHF/GHF
  一律抛 ValueError，不静默给出来路不明的自旋布居。
- SCF 未收敛（mf.converged 为 False 或 None）默认抛 ValueError；
  传 require_converged=False 可以强行分析（结果标 converged=False）。
- Mulliken 电荷强烈依赖基组；弥散函数多的大基组可能出现负的 AO 布居，
  这是方法本身的问题，不是实现错误（见 _research/population-report.md）。
"""

import numpy as np

__all__ = [
    "METHODS",
    "hirshfeld_available",
    "mulliken",
    "lowdin",
    "hirshfeld",
    "summary",
]

#: 本模块提供的方法名（顺序即 summary 的首选顺序）
METHODS = ("Mulliken", "Löwdin", "Hirshfeld")


# ------------------------------------------------------------------ 校验
def _require_mf(mf):
    """确认 mf 是 PySCF 平均场对象，返回它的 mol。"""
    if mf is None:
        raise TypeError("population: 需要 PySCF 平均场对象（RHF/RKS），收到 None")
    mol = getattr(mf, "mol", None)
    if mol is None:
        raise TypeError("population: %s 没有 mol 属性，不是 PySCF 平均场对象"
                        % type(mf).__name__)
    if not callable(getattr(mf, "make_rdm1", None)):
        raise TypeError("population: %s 没有 make_rdm1()，不是 PySCF 平均场对象"
                        % type(mf).__name__)
    if not hasattr(mol, "natm") or not hasattr(mol, "nao_nr"):
        raise TypeError("population: mf.mol 不像 PySCF 的 Mole（缺 natm/nao_nr）")
    return mol


def _open_shell_reason(mf, mol):
    """闭壳层返回空串；开壳层返回一句人话原因。"""
    spin = int(getattr(mol, "spin", 0) or 0)
    if spin:
        return "mol.spin = %d（自旋多重度 %d）" % (spin, spin + 1)
    try:
        from pyscf import scf
        if isinstance(mf, scf.uhf.UHF):
            return "方法对象是 UHF/UKS（alpha/beta 密度分开）"
        if isinstance(mf, scf.rohf.ROHF):
            return "方法对象是 ROHF（双占据/单占据轨道分开）"
        if isinstance(mf, scf.ghf.GHF):
            return "方法对象是 GHF"
    except Exception:
        # 没有 pyscf 时只能靠 mol.spin + 密度矩阵形状判断
        pass
    return ""


def _require_closed_shell(mf, mol):
    reason = _open_shell_reason(mf, mol)
    if reason:
        raise ValueError(
            "population: 只支持闭壳层（RHF/RKS，mol.spin = 0）；当前 %s，"
            "开壳层布居暂不支持" % reason)


def _check_converged(mf, require_converged):
    if not require_converged or not hasattr(mf, "converged"):
        return
    conv = getattr(mf, "converged")
    if conv is None:
        raise ValueError("population: mf.converged 是 None（SCF 还没跑过），"
                         "没有密度矩阵可分析")
    if not bool(conv):
        raise ValueError("population: SCF 未收敛（mf.converged = False），"
                         "布居/电荷不可信；请先收敛，或传 require_converged=False")


def _converged_value(mf):
    conv = getattr(mf, "converged", None)
    return None if conv is None else bool(conv)


def _as_real_square(mat, name, mol):
    """把密度/重叠矩阵整理成有限、实数、(nao, nao) 的 ndarray。"""
    arr = np.asarray(mat)
    nao = int(mol.nao_nr())
    if arr.ndim != 2 or arr.shape != (nao, nao):
        raise ValueError("population: %s 形状 %r 不是 (%d, %d)；开壳层的多矩阵"
                         "密度暂不支持" % (name, np.shape(mat), nao, nao))
    if np.iscomplexobj(arr):
        max_imag = float(np.abs(arr.imag).max()) if arr.size else 0.0
        if max_imag > 1e-10:
            raise ValueError("population: %s 有明显虚部（max|Im| = %.3e），"
                             "暂不支持复矩阵" % (name, max_imag))
        arr = arr.real
    arr = np.asarray(arr, dtype=float)
    if not np.isfinite(arr).all():
        raise ValueError("population: %s 含 NaN/Inf" % name)
    return arr


def _density(mf, mol):
    dm = mf.make_rdm1()
    return _as_real_square(dm, "密度矩阵", mol)


def _overlap(mf, mol):
    getter = getattr(mf, "get_ovlp", None)
    s = getter() if callable(getter) else mol.intor_symmetric("int1e_ovlp")
    arr = _as_real_square(s, "重叠矩阵", mol)
    if arr.size and float(np.abs(arr - arr.T).max()) > 1e-10:
        raise ValueError("population: 重叠矩阵不对称（max|S-S^T| = %.3e）"
                         % float(np.abs(arr - arr.T).max()))
    return arr


def _charges_from_pop(pop, mol):
    """按原子累加 AO 布居，返回核电荷减布居。

    累加顺序与 PySCF 的 scf.hf.mulliken_pop 完全一致，保证 Mulliken 结果逐位相同。
    """
    acc = np.zeros(int(mol.natm))
    for i, lab in enumerate(mol.ao_labels(fmt=None)):
        acc[int(lab[0])] += float(pop[i])
    return np.asarray(mol.atom_charges(), dtype=float) - acc


def _result(method, mf, mol, charges, pop=None, electron_count=None, extra=None):
    charges = np.asarray(charges, dtype=float)
    natm = int(mol.natm)
    out = {
        "method": method,
        "natm": natm,
        "nao": int(mol.nao_nr()),
        "charges": [float(x) for x in charges],
        # 闭壳层 alpha/beta 密度相同，自旋布居恒为 0（定义如此，不是积分近似）
        "spin": [0.0] * natm,
        "pop": None if pop is None else [float(x) for x in np.asarray(pop, dtype=float)],
        "electron_count": None if electron_count is None else float(electron_count),
        "charge_sum": float(np.sum(charges)),
        "converged": _converged_value(mf),
    }
    if extra:
        out.update(extra)
    return out


# ------------------------------------------------------------------ 三种方法
def mulliken(mf, *, require_converged=True):
    """Mulliken 原子电荷（与 PySCF 的 mf.mulliken_pop 逐位一致）。

    Args:
        mf: 闭壳层 RHF/RKS 平均场对象。

    Kwargs:
        require_converged: mf.converged 为 False/None 时是否报错。

    Returns:
        dict: method / natm / nao / charges / spin / pop / electron_count /
        charge_sum / converged。

    Raises:
        TypeError: mf 不是 PySCF 平均场对象。
        ValueError: 开壳层、未收敛、密度矩阵形状或数值异常。
    """
    mol = _require_mf(mf)
    _require_closed_shell(mf, mol)
    _check_converged(mf, require_converged)
    dm = _density(mf, mol)
    s = _overlap(mf, mol)
    pop = np.einsum("ij,ji->i", dm, s).real
    charges = _charges_from_pop(pop, mol)
    return _result("Mulliken", mf, mol, charges, pop=pop,
                   electron_count=float(np.sum(pop)))


def lowdin(mf, *, require_converged=True):
    """Löwdin（对称正交化）原子电荷。

    自己算 S^{1/2}（eigh 分解）再做 S^{1/2} D S^{1/2}，取对角元按原子累加；
    不用 PySCF 的 meta-Löwdin（那是另一套按壳层分组的正交化，结果不同）。

    Args:
        mf: 闭壳层 RHF/RKS 平均场对象。

    Kwargs:
        require_converged: mf.converged 为 False/None 时是否报错。

    Returns:
        dict: 同 mulliken（pop 是正交基下的 AO 布居）。

    Raises:
        TypeError: mf 不是 PySCF 平均场对象。
        ValueError: 开壳层、未收敛、S 非正定、形状或数值异常。
    """
    mol = _require_mf(mf)
    _require_closed_shell(mf, mol)
    _check_converged(mf, require_converged)
    dm = _density(mf, mol)
    s = _overlap(mf, mol)

    w, v = np.linalg.eigh(s)
    if not np.isfinite(w).all() or w[0] <= 0.0:
        raise ValueError(
            "population: 重叠矩阵 S 不是正定（最小特征值 %.3e），Löwdin 正交化"
            "失败；基组可能近似线性相关" % float(w[0]))
    if float(w[0]) < 1e-12 * float(w[-1]):
        raise ValueError(
            "population: 重叠矩阵 S 近似奇异（min/max 特征值 = %.3e / %.3e），"
            "Löwdin 布居数值不稳定" % (float(w[0]), float(w[-1])))
    s12 = (v * np.sqrt(w)) @ v.T
    s12 = 0.5 * (s12 + s12.T)
    orth_dm = np.linalg.multi_dot([s12, dm, s12])
    pop = np.diagonal(orth_dm).copy().real
    charges = _charges_from_pop(pop, mol)
    return _result("Löwdin", mf, mol, charges, pop=pop,
                   electron_count=float(np.sum(pop)))


def hirshfeld_available():
    """PySCF 是否带 Hirshfeld 实现（pyscf.scf.hirshfeld.hirshfeld_charges）。"""
    try:
        from pyscf.scf import hirshfeld as _h
    except Exception:
        return False
    return callable(getattr(_h, "hirshfeld_charges", None))


def hirshfeld(mf, *, grids=None, grid_level=3, require_converged=True):
    """Hirshfeld 原子电荷（直接接 PySCF 的 pyscf.scf.hirshfeld）。

    自由原子密度用 PySCF 的 hf.init_guess_by_atom（球平均原子 HF 密度），
    在 DFT 数值积分网格上做权重积分。

    Args:
        mf: 闭壳层 RHF/RKS 平均场对象。

    Kwargs:
        grids: 已有的 pyscf.dft.gen_grid.Grids 对象；None 时按 grid_level 新建。
        grid_level: 新建网格的等级（PySCF 默认 3）。
        require_converged: mf.converged 为 False/None 时是否报错。

    Returns:
        dict 或 None: PySCF 没有 Hirshfeld 实现时返回 None（不自己造近似）。
        有实现时返回的 dict 里 pop 为 None（Hirshfeld 没有 AO 布居）。

    Raises:
        TypeError: mf 不是 PySCF 平均场对象。
        ValueError: 开壳层、未收敛、形状或数值异常。
        RuntimeError: PySCF 的积分过程本身报错。
    """
    mol = _require_mf(mf)
    _require_closed_shell(mf, mol)
    _check_converged(mf, require_converged)
    dm = _density(mf, mol)

    if not hirshfeld_available():
        return None
    from pyscf.scf import hirshfeld as _hirshfeld
    from pyscf.dft import gen_grid

    if grids is None:
        grids = gen_grid.Grids(mol)
        grids.level = int(grid_level)
    try:
        chg = np.asarray(
            _hirshfeld.hirshfeld_charges(mol, dm, grids=grids, verbose=0),
            dtype=float)
    except Exception as exc:
        raise RuntimeError("population: Hirshfeld 电荷计算失败（%s: %s）"
                           % (type(exc).__name__, exc)) from exc
    if chg.shape != (int(mol.natm),):
        raise RuntimeError("population: Hirshfeld 返回的电荷形状 %r 不是 (%d,)"
                           % (chg.shape, int(mol.natm)))
    if not np.isfinite(chg).all():
        raise RuntimeError("population: Hirshfeld 返回了 NaN/Inf")

    level = getattr(grids, "level", None)
    return _result("Hirshfeld", mf, mol, chg, pop=None,
                   extra={"grid_level": None if level is None else int(level)})


# ------------------------------------------------------------------ 汇总
def summary(mf, *, require_converged=True, grid_level=3):
    """把可用的布居方法合在一起，给 UI/报告一个入口。

    单个方法失败不会拖垮整体：失败原因写进 errors（键同 methods），
    其余方法照常返回。首选方法按 Mulliken > Löwdin > Hirshfeld 的顺序取第一个
    成功的，顶层的 charges/charge_sum/max_abs_* 都来自首选方法。

    Args:
        mf: 闭壳层 RHF/RKS 平均场对象。

    Kwargs:
        require_converged: 传给各方法的同名参数。
        grid_level: Hirshfeld 新建网格的等级。

    Returns:
        dict:
        - symbols / natm / nao / mol_charge
        - method：首选方法名；charges / spin：首选方法的原子电荷/自旋
        - charge_sum / max_abs_charge / max_abs_index / max_abs_symbol
        - methods：{mulliken/lowdin/hirshfeld: 各自的完整 dict}
        - errors：{方法键: "错误类型: 说明"}（只含失败的方法）
        - converged

    Raises:
        TypeError: mf 不是 PySCF 平均场对象。
        ValueError: 开壳层、未收敛、形状或数值异常。
        RuntimeError: 三种方法全部失败。
    """
    mol = _require_mf(mf)
    _require_closed_shell(mf, mol)
    _check_converged(mf, require_converged)

    calls = (
        ("mulliken", "Mulliken", lambda: mulliken(mf, require_converged=False)),
        ("lowdin", "Löwdin", lambda: lowdin(mf, require_converged=False)),
        ("hirshfeld", "Hirshfeld",
         lambda: hirshfeld(mf, grid_level=grid_level, require_converged=False)),
    )
    methods = {}
    errors = {}
    for key, label, call in calls:
        try:
            res = call()
        except Exception as exc:                      # 单方法失败不拖垮汇总
            errors[key] = "%s: %s" % (type(exc).__name__, exc)
            continue
        if res is None:
            errors[key] = "PySCF 没有 %s 实现（pyscf.scf.hirshfeld 不可用）" % label
            continue
        methods[key] = res

    if not methods:
        raise RuntimeError("population: 所有布居方法都失败：%s"
                           % "; ".join("%s=%s" % kv for kv in errors.items()))

    preferred = next(key for key, _label, _call in calls if key in methods)
    top = methods[preferred]
    charges = np.asarray(top["charges"], dtype=float)
    symbols = [mol.atom_symbol(i) for i in range(int(mol.natm))]
    idx = int(np.argmax(np.abs(charges))) if charges.size else 0
    return {
        "symbols": symbols,
        "natm": int(mol.natm),
        "nao": int(top["nao"]),
        "mol_charge": int(round(float(getattr(mol, "charge", 0) or 0))),
        "method": top["method"],
        "charges": list(top["charges"]),
        "spin": list(top["spin"]),
        "charge_sum": float(np.sum(charges)),
        "max_abs_charge": float(np.max(np.abs(charges))) if charges.size else 0.0,
        "max_abs_index": idx,
        "max_abs_symbol": symbols[idx] if symbols else "",
        "methods": methods,
        "errors": errors,
        "converged": _converged_value(mf),
    }
