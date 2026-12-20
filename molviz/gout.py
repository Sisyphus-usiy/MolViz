# -*- coding: utf-8 -*-
"""Gaussian 09/16 输出文件（.out / .log）的解析。

只做"人最常看、脚本最常判断"的那部分：
正常/异常终止、最终能量、SCF 是否收敛、优化步数与是否找到驻点、
频率与虚频、热力学更正、CPU 时间、失败定位（Bend failed / FormBX 等）。
"""

import os
import re

_SCF_RE = re.compile(r"SCF Done:\s+E\(([^)]+)\)\s*=\s*(-?\d+\.\d+)")
_EUMP2_RE = re.compile(r"EUMP2\s*=\s*(-?\d+\.\d+)")
_FREQ_RE = re.compile(r"Frequencies --\s+(.+)")
_STEP_RE = re.compile(r"Step number\s+(\d+)")
_CPU_RE = re.compile(r"Job cpu time:\s*(.+)")
_NATOMS_RE = re.compile(r"NAtoms=\s*(\d+)")
_GAUSSIAN_BANNERS = ("Gaussian 09:", "Gaussian 16:")
_NORMAL_END = "Normal termination of Gaussian"
_ERROR_END = "Error termination"

_ERR_PATTERNS = (
    "Error termination",
    "failed for angle",
    "failed for dihedral",
    "FormBX had a problem",
    "Convergence failure",
    "Inv3 failed",
    "NTrRot",
    "Linear angle",
    "Problem with the distance matrix",
)


def parse(path, natoms=None, linear=None):
    """解析一个 Gaussian 输出文件，返回 dict（纯数据，不抛异常以外的东西）。

    natoms / linear 只用于判断频率任务是否算完；不给就从输出里的 NAtoms=
    读，linear 默认按非线性处理。"""
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        text = fh.read()
    return parse_text(text, path=path, natoms=natoms, linear=linear)


def _route_start(line):
    return line.startswith("#") and "/" in line


def _active_record(lines):
    """Recognize a new independent job only after an earlier terminal record.

    A known banner and a new route must appear before the new calculation.
    A later SCF without those boundary markers can remain a diagnostic but
    cannot borrow completion from the old job. No Link1 inference.
    """
    start, terminal, banner, ambiguous = 0, False, None, False
    for i, raw in enumerate(lines):
        line = raw.strip()
        if line.startswith((_NORMAL_END, _ERROR_END)):
            terminal, banner = True, None
        elif terminal:
            if line.startswith(_GAUSSIAN_BANNERS):
                banner = i
            elif banner is not None and _route_start(line):
                start, terminal, banner, ambiguous = banner, False, None, False
            elif _SCF_RE.search(line):
                if not ambiguous:
                    start = i
                banner, ambiguous = None, True
    return (lines[start:] if start else lines), ambiguous


def parse_text(text, path=None, natoms=None, linear=None):
    lines, ambiguous = _active_record(text.splitlines())
    info = {
        "file": path,
        "version": None,
        "route": None,
        "normal_termination": False,
        "error": None,
        "problems": [],
        "scf_done": False,
        "energy": None,
        "energy_label": None,
        "mp2_energy": None,
        "opt_steps": 0,
        "optimization_completed": False,
        "stationary_point": False,
        "frequencies": [],
        "imaginary": [],
        "zero_point": None,
        "e_zpve": None,
        "e_thermal_free": None,
        "cpu_time": None,
        "n_scf_cycles": 0,
        "natoms": None,
    }

    for i, raw in enumerate(lines):
        line = raw.rstrip()
        s = line.strip()
        if info["version"] is None and s.startswith(_GAUSSIAN_BANNERS):
            info["version"] = s
        elif info["route"] is None and _route_start(s):
            # route 是硬折行（可能把 UltraFine 断成 Ultra + Fine），续行只多一个缩进空格，
            # 所以按原样拼接、不额外加空格。
            first = raw[1:] if raw.startswith(" ") else raw
            parts = [first.rstrip()]
            j = i + 1
            while j < len(lines):
                nxt = lines[j].strip()
                if not nxt or set(nxt) <= set("-"):
                    break
                nxt_raw = lines[j]
                parts.append(nxt_raw[1:] if nxt_raw.startswith(" ") else nxt_raw)
                j += 1
            info["route"] = "".join(parts).strip()
        if s.startswith(_NORMAL_END):
            info["normal_termination"] = True
        if s.startswith(_ERROR_END):
            info["error"] = s
        for pat in _ERR_PATTERNS:
            if pat in s and s not in info["problems"]:
                info["problems"].append(s)
        m = _SCF_RE.search(s)
        if m:
            info["scf_done"] = True
            info["energy_label"] = m.group(1)
            info["energy"] = float(m.group(2))
            info["n_scf_cycles"] += 1
        m = _EUMP2_RE.search(s)
        if m:
            info["mp2_energy"] = float(m.group(1))
        if s.startswith("Optimization completed"):
            info["optimization_completed"] = True
        if "Stationary point found" in s:
            info["stationary_point"] = True
        m = _STEP_RE.search(s)
        if m:
            info["opt_steps"] = max(info["opt_steps"], int(m.group(1)))
        m = _FREQ_RE.search(s)
        if m:
            vals = [float(v) for v in m.group(1).split()]
            info["frequencies"].extend(vals)
        if s.startswith("Zero-point correction="):
            info["zero_point"] = _num(s)
        elif s.startswith("Sum of electronic and zero-point Energies="):
            info["e_zpve"] = _num(s)
        elif s.startswith("Sum of electronic and thermal Free Energies="):
            info["e_thermal_free"] = _num(s)
        m = _CPU_RE.search(s)
        if m:
            info["cpu_time"] = m.group(1).strip()
        if info["natoms"] is None:
            m = _NATOMS_RE.search(s)
            if m:
                info["natoms"] = int(m.group(1))

    if ambiguous:
        reason = ("已终止作业后仍有 SCF 能量，缺少明确的新 Gaussian 版本头和 route；"
                  "后段能量仅供诊断")
        info["problems"].append(reason)
        info["error"] = info["error"] or reason
        info.update(normal_termination=False, optimization_completed=False, stationary_point=False)

    if info["natoms"] is None and natoms is not None:
        info["natoms"] = int(natoms)
    info["linear"] = bool(linear) if linear is not None else False
    info["imaginary"] = [f for f in info["frequencies"] if f < 0]
    info["requested"] = _requested(info["route"] or "")
    info["converged"] = bool(info["stationary_point"] or info["optimization_completed"])
    info["expected_modes"] = _expected_modes(info, info["natoms"], info["linear"])
    info["missing"] = _missing_stages(info)
    info["ok"] = bool(info["normal_termination"] and not info["error"]
                      and not info["missing"])
    return info


def _num(line):
    tail = line.split("=", 1)[-1]
    try:
        return float(tail.split()[0])
    except (ValueError, IndexError):
        return None


def _requested(route):
    """从 route 里猜用户要做什么，便于判断"算完了没"。"""
    r = route.lower()
    return {
        "opt": ("opt" in r) or ("opt=" in r),
        "freq": "freq" in r,
        "td": "td" in r,
        "mp2": "mp2" in r,
    }


def _expected_modes(info, natoms, linear):
    """频率任务应有的振动模数：3N-6（非线性）或 3N-5（线性）。"""
    if not info["requested"]["freq"] or not natoms:
        return None
    if natoms <= 1:
        return 0
    return max(0, 3 * int(natoms) - (5 if linear else 6))


def _missing_stages(info):
    """按 route 请求的阶段检查产物是否齐全；返回人话列表。"""
    req = info["requested"]
    missing = []
    if req["opt"] and not info["converged"]:
        missing.append("优化未收敛（没有 Optimization completed / Stationary point found）")
    if (req["opt"] or req["freq"]) and info["energy"] is None:
        missing.append("缺少最终 SCF 能量")
    if req["freq"]:
        expected = info.get("expected_modes")
        if expected is not None and len(info["frequencies"]) < expected:
            missing.append("频率未算完（%d/%d 个振动模）"
                           % (len(info["frequencies"]), expected))
    if req["td"] and not info["scf_done"]:
        missing.append("激发态任务没有完成基态 SCF")
    if not any(req.values()) and info["energy"] is None:
        missing.append("缺少能量（输出里没有 SCF Done）")
    return missing


def exit_code(info):
    """给 CLI 用的退出码：0 正常，2 报错终止，3 没收敛/阶段产物不全。"""
    if info["error"]:
        return 2
    if not info["normal_termination"]:
        return 2
    if info.get("missing"):
        return 3
    if info["requested"]["opt"] and not info["converged"]:
        return 3
    return 0


def summary(info):
    """给人看的一小段摘要（CLI 非 JSON 模式下打印）。"""
    out = []
    out.append("文件      : " + os.path.basename(info["file"] or "?"))
    if info["version"]:
        out.append("版本      : " + info["version"])
    if info["route"]:
        out.append("route     : " + info["route"])
    state = "正常结束" if info["normal_termination"] else "未正常结束"
    if info["error"]:
        state = "报错终止"
    out.append("状态      : " + state)
    if info["error"]:
        out.append("错误      : " + info["error"])
    for p in info["problems"][:5]:
        if p != info["error"]:
            out.append("线索      : " + p)
    if info["energy"] is not None:
        out.append("最后能量  : %.8f a.u.  (%s)" % (info["energy"], info["energy_label"]))
    if info["mp2_energy"] is not None:
        out.append("MP2 能量  : %.8f a.u." % info["mp2_energy"])
    if info["requested"]["opt"]:
        out.append("优化步数  : %d%s" % (info["opt_steps"],
                                       "（已收敛）" if info["converged"] else "（未收敛）"))
    if info["frequencies"]:
        expected = info.get("expected_modes")
        count = "%d 个" % len(info["frequencies"])
        if expected is not None:
            count += "（应有 %d 个）" % expected
        out.append("频率      : %s，虚频 %d 个%s" % (
            count, len(info["imaginary"]),
            ("：" + ", ".join("%.1f" % f for f in info["imaginary"][:6])
             if info["imaginary"] else "")))
    for item in info.get("missing") or ():
        out.append("未完成    : " + item)
    if info["e_zpve"] is not None:
        out.append("ZPE 更正后: %.8f a.u." % info["e_zpve"])
    if info["e_thermal_free"] is not None:
        out.append("自由能    : %.8f a.u." % info["e_thermal_free"])
    if info["cpu_time"]:
        out.append("CPU 时间  : " + info["cpu_time"])
    return "\n".join(out)
