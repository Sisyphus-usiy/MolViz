# -*- coding: utf-8 -*-
"""输入模型校验：整数、电子数/自旋相容性、ECP 逐元素芯电子。

这里不 import PySCF，只有 probe_ecp 在调用时才取 gto；因此 GUI/CLI 的输入
校验和独立运行的 pyscf_worker 可以共用同一套规则。
"""

from __future__ import annotations

import math
from numbers import Real
import operator


def triples_gradient_problem(data, requested, mode):
    """After the adapter verifies shape, units, energy and finite components."""
    peak = data.get("max_grad")
    if any(type(x) not in (float, int) for row in data["gradient"] for x in row):
        return "Invalid analytic gradient component"
    actual = max(abs(x) for row in data["gradient"] for x in row)
    if type(peak) not in (int, float) or peak != actual or data.get("gradient_max") != peak:
        return "CCSD(T) maximum gradient mismatch"
    if isinstance(requested, str):
        requested = requested.strip().lower()
    if data.get("frozen_core") != requested:
        return "CCSD(T) frozen core mismatch"
    if mode == "analytic":
        if (data.get("triples_lambda_converged") is not True or data.get("derivative_points")
                or type(data.get("gradient_n_frozen")) is not int
                or data["gradient_n_frozen"] != data["n_frozen"] or data.get("ecp")):
            return "CCSD(T) analytic response evidence missing or inconsistent"
    return None


class InputError(ValueError):
    """用户输入不构成一个合法的电子态。"""


def native_scf_conv_tol(value):
    """Normalize an explicitly supplied ordinary native CPU SCF tolerance."""
    message = "options.conv_tol 必须为有限正数（不能是布尔值）"
    if isinstance(value, bool) or not isinstance(value, (Real, str)):
        raise InputError(message)
    try:
        tol = float(value)
    except (TypeError, ValueError, OverflowError):
        raise InputError(message) from None
    if not math.isfinite(tol) or tol <= 0:
        raise InputError(message)
    return tol


def native_scf_max_cycle(value):
    """Normalize the positive integer limit for ordinary native CPU SCF."""
    message = "options.max_cycle 必须为正整数（不能是布尔值）"
    if isinstance(value, bool) or not isinstance(value, (Real, str)):
        raise InputError(message)
    try:
        cycles = int(value)
    except (TypeError, ValueError, OverflowError):
        raise InputError(message) from None
    if cycles < 1 or (not isinstance(value, str) and value != cycles):
        raise InputError(message)
    return cycles


def native_scf_df(value, *, direct=False):
    """Validate explicit density fitting without changing legacy unambiguous values."""
    if value is None:
        return True
    if isinstance(value, bool):
        return value
    if isinstance(value, Real) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        text = value.strip().lower()
        if text in ("1", "true", "yes", "on", "y", "t" if direct else "是"):
            return True
        if text in ("0", "false", "no", "off", "n", "f", "否"):
            return False
    raise InputError("options.df 必须明确指定启用或禁用密度拟合（建议使用 true 或 false）")


CCSD_STOPPING_RANGES = {
    "ccsd_energy_tol_hartree": (1e-14, 1e-7),
    "ccsd_amplitude_tol": (1e-11, 1e-5),
}


def validate_ccsd_stopping(options, *, energy_only):
    """Optional explicit tightening for plain CPU CCSD energy single points."""
    supplied = [key for key in CCSD_STOPPING_RANGES if key in options]
    if not supplied:
        return {}
    if not energy_only:
        raise InputError("CCSD stopping controls require gas-phase CPU CCSD sp without gradient")
    if len(supplied) != len(CCSD_STOPPING_RANGES):
        raise InputError("Specify ccsd_energy_tol_hartree and ccsd_amplitude_tol together")
    controls = {}
    for key, (low, high) in CCSD_STOPPING_RANGES.items():
        value = options[key]
        if type(value) not in (int, float) or not low <= value <= high:
            raise InputError("options.%s must be a real number in [%g, %g]" % (key, low, high))
        controls[key] = float(value)
    return controls


def validate_hf_reference(method, mult):
    """Explicit PySCF references must agree with the supported spin branch.

    HF/SCF retain automatic selection. A singlet UHF calculation is physically
    possible, but this worker does not implement that unrestricted pathway.
    Match the worker's alias normalization, including embedded spaces.
    """
    label = str(method or "").strip().upper().replace(" ", "")
    if label not in ("RHF", "UHF"):
        return
    mult = exact_int(mult, "mult")
    if label == "RHF" and mult != 1:
        raise InputError("RHF 要求 mult=1，收到 mult=%d；开壳层请显式选择 UHF 或使用 HF 自动选择" % mult)
    if label == "UHF" and mult == 1:
        raise InputError("此 PySCF 后端尚不支持 UHF 单重态（mult=1）；"
                         "若需要闭壳层计算，请显式选择 RHF 或 HF")


def exact_int(value, name):
    """只接受真正的 int；bool、浮点（即使 0.0）和字符串都拒绝。

    以前 int(0.5) 会静默变成 0、mult=0 会被 or 1 吞掉，脚本直跑和 GUI
    因此得到不同的电子态。这里 fail-closed。
    """
    if isinstance(value, bool):
        raise InputError("%s 必须是整数，收到 %r（bool）" % (name, value))
    try:
        return operator.index(value)
    except TypeError:
        raise InputError("%s 必须是整数，收到 %r（%s）"
                         % (name, value, type(value).__name__)) from None


def validate_charge_mult(charge, mult, nelec):
    """校验电荷/多重度与有效电子数是否相容。

    nelec 必须是已经扣掉 ECP 芯电子后的电子数。规则：
    - mult >= 1；
    - 未成对电子数 mult-1 不能大于总电子数；
    - 总电子数与未成对电子数必须同奇偶（N_alpha - N_beta = mult-1）。
    """
    charge = exact_int(charge, "charge")
    mult = exact_int(mult, "mult")
    nelec = exact_int(nelec, "nelec")
    if mult < 1:
        raise InputError("mult（自旋多重度）必须 >= 1，收到 %d" % mult)
    if nelec < 0:
        raise InputError("电荷 %+d 让有效电子数变成负数（%d）；检查 charge 与 ECP"
                         % (charge, nelec))
    unpaired = mult - 1
    if unpaired > nelec:
        raise InputError("mult=%d 需要 %d 个未成对电子，但体系只有 %d 个电子"
                         % (mult, unpaired, nelec))
    if (nelec - unpaired) % 2:
        raise InputError("mult=%d 与电子数 %d 奇偶不相容："
                         "N_alpha-N_beta=%d，但总电子数是 %d"
                         % (mult, nelec, unpaired, nelec))
    return charge, mult


def electron_count(symbols, core, charge, nuclear_charge=None):
    """按元素芯电子表计算有效电子数：sum(Z - core) - charge。"""
    if nuclear_charge is None:
        from pyscf.data import elements
        nuclear_charge = elements.charge
    total = 0
    for symbol in symbols:
        try:
            z = int(nuclear_charge(symbol))
        except Exception as exc:
            raise InputError("未知元素 %r：%s" % (symbol, exc)) from exc
        try:
            ncore = int(core.get(symbol, 0))
        except (TypeError, ValueError):
            raise InputError("元素 %s 的 ECP 芯电子数不是整数：%r"
                             % (symbol, core.get(symbol))) from None
        if ncore < 0 or ncore > z:
            raise InputError("元素 %s 的 ECP 芯电子数 %d 不在 0..%d"
                             % (symbol, ncore, z))
        total += z - ncore
    return total - exact_int(charge, "charge")


def probe_ecp(basis, symbols, *, load_ecp=None, load_basis=None,
              nuclear_charge=None):
    """逐元素探测基组自带 ECP，返回 (ecp 字典或 None, {元素: 芯电子数})。

    关键区别（P1-7）：
    - load_ecp 返回空列表 -> 该元素没有 ECP，芯电子数 0；
    - load_ecp 抛异常但轨道基组本身存在 -> 该元素是全电子基组，芯电子数 0；
    - 轨道基组也加载失败 -> 不能当作"没有 ECP"继续算，必须报输入错误。

    这样不会把"基组/ECP 库坏了"静默降级成全电子计算。
    """
    from pyscf import gto

    if load_ecp is None:
        load_ecp = gto.basis.load_ecp
    if load_basis is None:
        load_basis = gto.basis.load
    if nuclear_charge is None:
        from pyscf.data import elements
        nuclear_charge = elements.charge

    name = str(basis or "").strip().lower()
    ecp = {}
    core = {}
    for symbol in sorted(set(str(s) for s in symbols)):
        try:
            z = int(nuclear_charge(symbol))
        except Exception as exc:
            raise InputError("未知元素 %r：%s" % (symbol, exc)) from exc
        try:
            data = load_ecp(name, symbol)
        except Exception as ecp_exc:
            # 没有 ECP 的全电子基组也会抛异常；再用轨道基组确认一次。
            try:
                orbital = load_basis(name, symbol)
            except Exception as basis_exc:
                raise InputError(
                    "基组 %r 对元素 %s 不可用，无法判断 ECP：%s；轨道基组错误：%s"
                    % (name, symbol, ecp_exc, basis_exc)) from basis_exc
            if not orbital:
                raise InputError(
                    "基组 %r 对元素 %s 返回空数据，无法判断 ECP：%s"
                    % (name, symbol, ecp_exc)) from ecp_exc
            core[symbol] = 0
            continue
        if not data:
            core[symbol] = 0
            continue
        try:
            ncore = int(data[0])
        except (IndexError, TypeError, ValueError):
            raise InputError("元素 %s 的 ECP 芯电子数无法解析：%r"
                             % (symbol, data[:2])) from None
        if ncore < 0 or ncore > z:
            raise InputError("元素 %s 的 ECP 芯电子数 %d 不在 0..%d"
                             % (symbol, ncore, z))
        ecp[symbol] = name
        core[symbol] = ncore
    return (ecp or None), core


def linear_geometry(coords):
    """用最远原子对连线判断分子是否线型。True/False，判不准时 None。"""
    count = len(coords)
    try:
        points = [(float(row[0]), float(row[1]), float(row[2])) for row in coords]
    except (TypeError, ValueError, IndexError):
        return None
    if not all(math.isfinite(v) for point in points for v in point):
        return None
    if count <= 2:
        return True
    best = -1.0
    first = second = None
    for i in range(count):
        xi, yi, zi = points[i]
        for j in range(i + 1, count):
            xj, yj, zj = points[j]
            distance = (xj - xi) ** 2 + (yj - yi) ** 2 + (zj - zi) ** 2
            if distance > best:
                best = distance
                first, second = points[i], points[j]
    if best <= 0.0:
        return None
    ax, ay, az = first
    dx, dy, dz = second[0] - ax, second[1] - ay, second[2] - az
    max_deviation = 0.0
    for px, py, pz in points:
        ux, uy, uz = px - ax, py - ay, pz - az
        # |u x d| / |d|：点到直线的距离
        cx = uy * dz - uz * dy
        cy = uz * dx - ux * dz
        cz = ux * dy - uy * dx
        deviation = math.sqrt((cx * cx + cy * cy + cz * cz) / best)
        if deviation > max_deviation:
            max_deviation = deviation
    return max_deviation <= 1e-6  # Absolute perpendicular deviation in angstrom.


TD_MS_VERIFIED = "unrestricted_spin_diagonal_xy"
TD_MS_UNVERIFIED = "unverified"

TD_SPIN_FIELDS = (
    "td_spin_conserving", "td_ms", "td_mult", "td_spin",
    "td_roots_requested", "td_roots_returned", "td_root_converged",
)


def td_spectrum_problem(data, mult, root_count, expected_requested=None, *, protocol_version=2):
    """Validate the additive TD metadata against the job and the spectrum."""
    if (type(protocol_version) is not int or protocol_version not in (1, 2)
            or type(data.get("td_protocol")) is not int or data["td_protocol"] != protocol_version):
        return "E_INTERNAL", "missing or mismatched TD protocol"
    if protocol_version == 1 and mult == 1 and not any(name in data for name in TD_SPIN_FIELDS):
        return None  # Legacy closed-shell result.
    required = [name for name in TD_SPIN_FIELDS if mult > 1 or name != "td_ms"]
    required.append("nstates")
    if mult > 1:
        required.append("mult")
    missing = [name for name in required if name not in data]
    if missing:
        return "E_INTERNAL", "TD 结果缺少字段：" + ", ".join(missing)
    for field, expected in (("mult", mult), ("td_mult", mult), ("td_spin", mult - 1)):
        if field in data and (type(data[field]) is not int or data[field] != expected):
            return "E_COMPUTE", f"{field} 与请求自旋不一致（期望 {expected}）"
    verification = data.get("td_ms_verification")
    conserving = data["td_spin_conserving"]
    if mult > 1 and verification == TD_MS_UNVERIFIED:
        if conserving is not None:
            return "E_COMPUTE", "未验证的 TD 自旋投影必须标为未知（null）"
    elif (verification not in (None, TD_MS_VERIFIED) or conserving is not True):
        return "E_COMPUTE", "TD 自旋投影声明与验收状态不一致"
    if mult > 1:
        for root in data.get("excitations", ()):
            if not isinstance(root, dict) or "diagnostic_only" not in root:
                continue
            reason = root.get("diagnostic_reason")
            if type(root["diagnostic_only"]) is not bool or (
                    root["diagnostic_only"] and (not isinstance(reason, str) or not reason.strip())):
                return "E_COMPUTE", "TD 诊断根标记或原因不合法"
    if "td_ms" in data:
        ms = data["td_ms"]
        if type(ms) not in (int, float) or ms != (mult - 1) / 2 or not math.isfinite(ms):
            return "E_COMPUTE", "td_ms 非有限或与请求多重度不一致"

    requested, returned = data["td_roots_requested"], data["td_roots_returned"]
    if (type(requested) is not int or type(returned) is not int
            or not 0 < returned <= requested or returned != root_count
            or (expected_requested is not None and requested != expected_requested)):
        return "E_COMPUTE", "TD 请求/返回根数与任务或激发谱条数不一致"
    if (type(data["nstates"]) is not int or data["nstates"] != returned):
        return "E_COMPUTE", "TD nstates 与返回根数不一致"
    flags = data["td_root_converged"]
    if (not isinstance(flags, (list, tuple)) or len(flags) != returned
            or any(type(flag) is not bool for flag in flags)):
        return "E_COMPUTE", "TD 逐根收敛记录格式或条数不一致"
    for index, flag in enumerate(flags, 1):
        if not flag:
            return "E_NOCONV", f"TD 第 {index} 根未收敛"
    if returned < requested:
        return "E_COMPUTE", f"TD missing roots: requested {requested}, returned {returned}"
    return None
