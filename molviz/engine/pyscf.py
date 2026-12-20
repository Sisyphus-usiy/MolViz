# -*- coding: utf-8 -*-
r"""PySCF 适配器（MolViz 自己的后端）。

把协议 Task 翻译成 pyscf_worker.py 的 job.json，用 PySCF 环境跑，再把 result.json
翻译回协议 Result。PySCF 的 Python API 不在主进程里碰，所以：

- MolViz 主程序需要 NumPy，量化后端可在独立环境中安装；
- 计算环境可以单独升级、单独换 GPU 版（gpu4pyscf），主程序不用动；
- 崩溃只影响子进程，注册表拿到的是退出码 + result.json。

两种运行模式（config["mode"]，或环境变量 MOLVIZ_PYSCF_MODE）：

    gpu（Windows 默认）  wsl.exe -e bash -lc 启动 WSL 里的 /opt/gpuenv/bin/python
                 （cupy + gpu4pyscf），job.json 里 device="gpu"；
                 注入 CUDA_LAUNCH_BLOCKING=1 / OMP_NUM_THREADS=1 / MKL_NUM_THREADS=1。
                 GPU 同一时刻只跑一个 PySCF 作业（模块级锁串行化）。
    cpu（Linux 默认）默认使用当前解释器，可用 MOLVIZ_PYSCF_PYTHON 指定；
                 nproc 上限 8（再高 PySCF 申请内存会 malloc 失败）。

只有任务显式允许时才回退到本机 CPU，回退原因写进
meta["fallback_reason"] 与 result.extra，控制台日志第一行也会说明。

支持的任务类型：sp / opt / freq / td；opt 可带 options["freq"]=True 做 Opt→Freq
接力；td 是 TD-DFT/TDA 垂直激发（UV-Vis），options.nstates 选态数（1..50，默认 10）、
options.tda=True 走 TDA。

可配置项（构造参数 config，或环境变量）：

    mode / MOLVIZ_PYSCF_MODE        gpu（Windows 默认）/ cpu（Linux 默认）
    python / MOLVIZ_PYSCF_PYTHON    CPU 模式的 python
    wsl_python                      默认 /opt/gpuenv/bin/python
    wsl_exe / MOLVIZ_WSL            默认 PATH 里的 wsl.exe
    wsl_distro                      可选，wsl.exe -d <发行版>
    worker                          worker 脚本路径（默认与本包同级的 pyscf_worker.py）
    memory_mb                       默认内存（MI 里给 memory_mb 优先）
    nproc                           默认核数（上限 8）
    timeout_s                       默认超时（秒，0 = 不限）
    options                         覆盖默认的 options（df/grid/conv_tol/max_cycle）
    env                             额外环境变量 dict
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import re
import select
import shutil
import subprocess
import sys
import threading
import time
from contextlib import contextmanager

from .. import basis as basis_library
from .. import qst, hessian_experiment, raman_analytic, packed_static_alpha, rks_analytic_alpha, alpha_solver_route, ccsdt_ecp
from .. import uccsdt_gradient, rhf_analytic_ir, shared_numeric_ir
from .. import eom_bond_derivative
from .. import elements, static_beta_tensor, analytic_beta, raman_depolarization, rks_static_alpha, static_alpha, static_beta, static_raman, td_emission, validation, casscf_sp, eom_ee, sa_casscf
from .. import ccsd_t_alpha, pcm_fixed_cavity, td_relaxed_dipole, td_analytic_gradient, raman_all_modes, isotope_harmonics, rccsd_late_diis
from .. import solvent as solvent_mod
from ..scf_provenance import clean_integral_model
from ..validation import (TD_MS_UNVERIFIED, TD_MS_VERIFIED, TD_SPIN_FIELDS,
                          td_spectrum_problem)
from . import protocol
from .solver_diagnostics import krylov_diagnostics
from .base import Engine, PreparedJob, as_bool
from .protocol import Result, Timing, error_result, ok_result, utcnow

__all__ = ["PySCFEngine", "DEFAULT_PYTHON", "DEFAULT_WSL_PYTHON",
           "CPU_MAX_NPROC", "win_to_wsl", "wsl_to_win"]

DEFAULT_PYTHON = sys.executable
DEFAULT_WSL_PYTHON = "/opt/gpuenv/bin/python"
_CPU_LABEL = "CPU" if sys.platform.startswith("linux") else "Windows CPU"

#: Windows CPU 侧线程上限。实测 24 线程申请 1.6 GB 会 malloc 失败。
CPU_MAX_NPROC = 8

#: scan 固定用的线程数（与 molviz/scan.py 的 scan(nproc=4) 默认值一致）。
SCAN_NPROC = 4

#: PySCF 后端支持的任务类型。
_JOB_TYPES = ("sp", "opt", "freq", "td", "orb", "scan", "ts", "irc", "tdopt")
_REACTION_JOBS = ("ts", "irc")

#: TD-DFT 激发态数：默认与上限（与 pyscf_worker.py 的 TD_* 常量保持一致）
TD_DEFAULT_STATES = 10
TD_MAX_STATES = 50

#: orb：cube 三轴采样点数与轨道数上限（与 pyscf_worker.py 的 ORB_* 常量保持一致）
ORB_DEFAULT_GRID = 80
ORB_MIN_GRID = 40
ORB_MAX_GRID = 120
ORB_MAX_MOS = 8

_DRIVE_RE = re.compile(r"^([A-Za-z]):[\\/]+(.*)$")
_MNT_RE = re.compile(r"^/mnt/([A-Za-z])(?:/(.*))?$")
# worker 的进度行："OPT step 3 ..."、"FREQ-num 2/6 ..."（见 pyscf_worker.py）
_STEP_RE = re.compile(r"^\s*(?:OPT[\s_-]+)?(?:STEP|OPT_STEP)\s*[:=]?\s*(\d+)",
                      re.IGNORECASE | re.MULTILINE)
_HESS_RE = re.compile(r"^\s*(?:FREQ-?NUM|HESS|HESSIAN|FREQ)\s*[:=]?\s*(\d+)\s*/\s*(\d+)",
                      re.IGNORECASE | re.MULTILINE)
_IR_RE = re.compile(r"^\s*IR\s+(\d+)\s*/\s*(\d+)\s+原子分量", re.MULTILINE)
# scan 的进度行："SCAN 点 3/5  键长(Å)=1.1000 ..."（见 pyscf_worker.py 的 _run_scan）
_SCAN_RE = re.compile(r"^\s*SCAN\s+点\s*(\d+)\s*/\s*(\d+)", re.MULTILINE)
_SAFE_ARG_RE = re.compile(r"^[A-Za-z0-9_./:=+,@%^-]+$")

#: GPU 作业串行化：同一时刻只让一个 PySCF 作业上 GPU（用户可能还在跑高斯）。
_GPU_LOCK = threading.Lock()

_METHODS = ["B3LYP", "B3LYP5", "PBE0", "PBE", "M06-2X", "M06-L",
            "WB97XD", "CAM-B3LYP", "TPSSh", "HF", "MP2", "RI-MP2", "CCSD", "CCSD(T)", "CASSCF", "EOM-EE-CCSD", "SA-CASSCF", "UCCSD(T)"]
_MP2_METHODS = {"MP2", "RI-MP2"}
_CCSD_METHODS = {"CCSD", "CCSD(T)"}
CCSD_RESULT_FIELDS = (
    "scf_energy", "ccsd_energy", "ccsd_correlation_energy", "ccsd_t_correction",
    "total_energy", "ccsd_converged", "ccsd_iterations", "ccsd_t", "frozen_core",
    "n_frozen", "gradient", "gradient_method", "gradient_units", "hessian_kind",
    "max_grad", "triples_lambda_converged", "gradient_n_frozen",
    "ccsd_stopping_controls", "ccsd_t_ecp",
    "opt_converged", "max_memory", "derivative_points", "derivative_delta_bohr",
)
MP2_RESULT_FIELDS = (
    "scf_energy", "mp2_energy", "correlation_energy", "total_energy",
    "mp2_converged", "frozen_core", "n_frozen", "ri", "auxbasis",
    "ri_error_hartree", "gradient", "gradient_method", "gradient_units",
    "hessian_kind", "opt_converged",
)

# ---------------------------------------------------------------- 路径换算
def win_to_wsl(path):
    """Windows 路径 -> WSL 路径（D:\\example\\a -> /mnt/d/example/a）。

    已经是 /... 形式的原样返回（只统一分隔符）。
    """
    text = str(path or "").strip()
    if not text:
        raise ValueError("空路径不能换算成 WSL 路径")
    text = text.replace("\\", "/")
    if text.startswith("/"):
        return re.sub(r"/{2,}", "/", text)
    match = _DRIVE_RE.match(text)
    if not match:
        raise ValueError("不是带盘符的 Windows 路径：%r" % (path,))
    drive = match.group(1).lower()
    rest = re.sub(r"/{2,}", "/", match.group(2)).strip("/")
    return "/mnt/%s/%s" % (drive, rest) if rest else "/mnt/%s" % drive


def wsl_to_win(path):
    """WSL 路径 -> Windows 路径（/mnt/d/example -> D:\\example）。"""
    text = str(path or "").strip().replace("\\", "/")
    match = _MNT_RE.match(text)
    if not match:
        raise ValueError("不是 /mnt/<盘符>/... 形式的 WSL 路径：%r" % (path,))
    drive = match.group(1).upper()
    rest = (match.group(2) or "").strip("/")
    return "%s:\\%s" % (drive, rest.replace("/", "\\")) if rest else "%s:\\" % drive


def _shell_quote(text):
    """给 bash 的一个参数加引号；只含安全字符时不加。"""
    text = str(text)
    if not text:
        return "''"
    if _SAFE_ARG_RE.match(text):
        return text
    return "'" + text.replace("'", "'\\''") + "'"


def _first_line(text, limit=300):
    text = " ".join(str(text or "").split())
    return text if len(text) <= limit else text[:limit] + "..."


def _number_list(values):
    out = []
    for value in values or ():
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(number):
            out.append(number)
    return out


def _excitation_list(values, preserve_diagnostics=False):
    """Normalize spectrum rows and optionally preserve diagnostic annotations."""
    out = []
    for item in values or ():
        if not isinstance(item, dict):
            continue
        try:
            ev = float(item.get("ev"))
            nm = float(item.get("nm"))
        except (TypeError, ValueError):
            continue
        if not (math.isfinite(ev) and math.isfinite(nm)):
            continue
        try:
            osc = float(item.get("f") or 0.0)
        except (TypeError, ValueError):
            osc = 0.0
        if not math.isfinite(osc):
            osc = 0.0
        try:
            index = int(item.get("index"))
        except (TypeError, ValueError):
            index = len(out) + 1
        root = {"index": index, "ev": ev, "nm": nm, "f": osc}
        if preserve_diagnostics and item.get("diagnostic_only") is True:
            root.update(diagnostic_only=True, diagnostic_reason=item.get("diagnostic_reason"))
        out.append(root)
    return out


# ---------------------------------------------------------------------------
# P1-6：适配器产物验收辅助（严格解析，不信任 worker 自报的布尔/类型/阶段）

_CUBE_MAX_VALUES = 64 * 1024 * 1024
_CUBE_MAX_NATOMS = 100000
_CUBE_AXIS_COS_TOL = 1e-3    # 三条网格轴两两正交（夹角余弦容差）
_CUBE_MIN_VOLUME = 1e-9      # 归一化后的格子体积下限（退化拒绝）
_XYZ_MAX_ATOMS = 1000000     # 终点 xyz 的安全上限


def _strict_bool(value, field, default=None):
    """严格布尔：只认 true/false（大小写不敏感）。返回 (bool|None, 问题描述|None)。

    0/1、"yes"、1.0 等“差不多”的写法一律拒绝并给出清楚的原因，避免
    bool("false") 这类静默错误把未收敛当成收敛。
    """
    if value is None:
        return default, None
    if isinstance(value, bool):
        return value, None
    if isinstance(value, str):
        text = value.strip().lower()
        if text == "true":
            return True, None
        if text == "false":
            return False, None
        return None, "%s 的字符串值 %r 不是 true/false" % (field, value)
    if isinstance(value, int):
        return None, ("%s 是整数 %r；0/1 不认作布尔，请显式写 true/false"
                      % (field, value))
    if isinstance(value, float):
        return None, "%s 是浮点数 %r；请显式写 true/false" % (field, value)
    return None, "%s 的类型是 %s，不是布尔" % (field, type(value).__name__)


def _strict_number_list(values, field):
    """严格数值数组：返回 (list|None, 问题描述|None)。None 表示字段缺失。"""
    if values is None:
        return None, None
    if not isinstance(values, (list, tuple)):
        return None, "%s 不是数组（实际是 %s）" % (field, type(values).__name__)
    cleaned = []
    for index, value in enumerate(values):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None, "%s[%d]=%r 不是数值" % (field, index, value)
        number = float(value)
        if not math.isfinite(number):
            return None, "%s[%d]=%r 不是有限数值" % (field, index, value)
        cleaned.append(number)
    return cleaned, None


def _strict_int(value, field, minimum=None):
    """严格整数：只认 int 或值为整数的有限 float；返回 (int|None, 问题|None)。"""
    if value is None:
        return None, None
    if isinstance(value, bool):
        return None, "%s 是布尔值，不是整数" % field
    if isinstance(value, int):
        number = value
    elif isinstance(value, float) and math.isfinite(value) and value.is_integer():
        number = int(value)
    else:
        return None, "%s 不是整数：%r" % (field, value)
    if minimum is not None and number < minimum:
        return None, "%s=%d 小于 %d" % (field, number, minimum)
    return number, None


def _json_safe(value, _depth=0):
    """把 worker 自报结构清洗成严格 JSON 可序列化的值。

    worker 的 json.dump 默认会写出 NaN/Infinity；这些值如果原样进入
    result.extra，后续 allow_nan=False 落盘会失败，GUI 也可能读出非数。
    这里把非有限浮点转 None、未知对象丢弃，并与 worker 的嵌套结构解耦。
    """
    if _depth > 32:
        return None
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, (list, tuple)):
        return [_json_safe(item, _depth + 1) for item in value]
    if isinstance(value, dict):
        return {str(key): _json_safe(item, _depth + 1) for key, item in value.items()}
    return None


def _ccsd_method(value):
    name = str(value or "").strip().upper()
    return "CCSD(T)" if name == "CCSD-T" else name


def _finite_number(value):
    """单个有限数值（拒绝 bool/字符串/NaN/Inf），用于能量外的自报标量。"""
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _reaction_geometry(rows, symbols):
    return (isinstance(rows, list) and len(rows) == len(symbols)
            and all(isinstance(row, list) and len(row) == 4 and row[0] == symbol
                    and all(type(v) in (float, int) and math.isfinite(v) for v in row[1:])
                    for row, symbol in zip(rows, symbols)))


def _validate_xyz(path, expected_natoms=None, expected_symbols=None):
    """严格解析终点 xyz：返回 {path,natoms,symbols,coords,comment,bytes}。

    只接受单帧 XYZ：首行原子数、第二行注释、随后恰好 N 行
    “元素 x y z”（四个字段、坐标有限）。声明数之后出现任何非空行
    （多帧/多原子/尾随垃圾）都拒绝，避免把截断或拼接的文件当终点。
    任何问题抛 ValueError，由调用方转成 E_COMPUTE。
    """
    try:
        size = os.path.getsize(path)
    except OSError as exc:
        raise ValueError("无法读取 xyz 文件：%s" % exc)
    if size <= 0:
        raise ValueError("xyz 文件是空的")

    from .. import elements  # 懒导入：只读、无重依赖

    try:
        handle = open(path, "r", encoding="utf-8-sig", errors="replace",
                      newline=None)
    except OSError as exc:
        raise ValueError("无法读取 xyz 文件：%s" % exc)

    with handle:
        header = handle.readline()
        if not header:
            raise ValueError("xyz 文件缺少首行原子数")
        text = header.strip()
        try:
            natoms = int(text)
        except (TypeError, ValueError):
            raise ValueError("xyz 首行原子数不是整数：%r" % _first_line(text, 40))
        if natoms < 0:
            raise ValueError("xyz 首行原子数为负：%d" % natoms)
        if natoms > _XYZ_MAX_ATOMS:
            raise ValueError("xyz 声明的原子数异常：%d" % natoms)
        if expected_natoms is not None and natoms != int(expected_natoms):
            raise ValueError("xyz 声明 %d 个原子，与请求的 %d 个不符"
                             % (natoms, int(expected_natoms)))

        comment = handle.readline()
        if not comment:
            raise ValueError("xyz 缺少第二行注释（只有首行原子数）")
        comment = comment.rstrip("\r\n")

        wanted = None
        if expected_symbols is not None:
            wanted = [elements.norm(item) for item in expected_symbols]
            if len(wanted) != natoms:
                wanted = None

        symbols, coords = [], []
        for index in range(natoms):
            line = handle.readline()
            if not line:
                raise ValueError("xyz 只给了 %d 行原子，首行声明 %d 个"
                                 % (index, natoms))
            text = line.strip()
            if not text:
                raise ValueError("xyz 第 %d 个原子行是空的" % (index + 1))
            tokens = text.split()
            if len(tokens) != 4:
                raise ValueError("xyz 第 %d 个原子行应有 4 个字段（元素 x y z），"
                                 "实际 %d 个" % (index + 1, len(tokens)))
            symbol = elements.norm(tokens[0])
            if symbol not in ("D", "T") and not elements.is_element(tokens[0]):
                raise ValueError("xyz 第 %d 个原子行元素符号 %r 不是已知元素"
                                 % (index + 1, tokens[0]))
            if wanted is not None and symbol != wanted[index]:
                raise ValueError("xyz 第 %d 个原子是 %s，与请求的 %s 不符"
                                 % (index + 1, symbol, wanted[index]))
            values = []
            for axis, token in enumerate(tokens[1:]):
                try:
                    value = float(token)
                except ValueError:
                    raise ValueError("xyz 第 %d 个原子的 %s 坐标不是数值：%r"
                                     % (index + 1, "xyz"[axis], token[:24]))
                if not math.isfinite(value):
                    raise ValueError("xyz 第 %d 个原子的 %s 坐标不是有限数值：%r"
                                     % (index + 1, "xyz"[axis], value))
                values.append(value)
            symbols.append(symbol)
            coords.append(tuple(values))

        for line_number, line in enumerate(handle, start=natoms + 3):
            if line.strip():
                raise ValueError("xyz 声明 %d 个原子后仍有多余内容（第 %d 行：%r）；"
                                 "只接受单帧几何"
                                 % (natoms, line_number, line.strip()[:40]))

    return {"path": path, "natoms": natoms, "symbols": symbols,
            "coords": coords, "comment": comment, "bytes": size}


def _linearity(symbols, coords):
    return validation.linear_geometry(coords)


def _expected_modes(natoms, linear):
    """3N-6（非线性）/3N-5（线性）；单原子 0 个振动模式。"""
    if natoms <= 1:
        return 0
    if linear:
        return 3 * natoms - 5
    return 3 * natoms - 6


def _expectations(prepared, task):
    """从 prepare 记录的期望验收字段；旧任务没有记录时按请求推导。"""
    meta = prepared.meta or {}
    job_type = str(meta.get("expected_job_type")
                   or getattr(task, "job_type", "") or "").strip().lower()
    stages = meta.get("expected_stages")
    if not isinstance(stages, (list, tuple)) or not stages:
        if job_type == "opt":
            stages = ["opt"]
        elif job_type == "freq":
            stages = ["freq"]
        elif job_type in ("td", "orb", "scan", "ts", "irc", "tdopt"):
            stages = [job_type]
        else:
            stages = []
    stages = [str(stage).lower() for stage in stages]

    natoms = meta.get("expected_natoms")
    if not isinstance(natoms, int) or isinstance(natoms, bool) or natoms < 0:
        natoms = len(getattr(task.molecule, "atoms", []) or [])

    symbols = meta.get("expected_symbols")
    if (not isinstance(symbols, (list, tuple)) or len(symbols) != natoms
            or not all(isinstance(item, str) and item.strip() for item in symbols)):
        symbols = None
    if symbols is None and natoms:
        atoms = getattr(getattr(task, "molecule", None), "atoms", []) or []
        if len(atoms) == natoms:
            derived = [str(item.get("symbol") or "") if isinstance(item, dict) else ""
                       for item in atoms]
            if all(derived):
                symbols = derived

    linear = meta.get("expected_linear")
    if not isinstance(linear, bool):
        linear = None

    modes = meta.get("expected_modes")
    if not isinstance(modes, int) or isinstance(modes, bool) or modes < 0:
        modes = None
    if modes is None and "freq" in stages:
        modes = _expected_modes(natoms, linear)

    modes_alt = None
    if "freq" in stages and modes is not None and linear is None and natoms > 1:
        modes_alt = 3 * natoms - 5
        if modes_alt == modes:
            modes_alt = 3 * natoms - 6

    charge = meta.get("expected_charge")
    if isinstance(charge, bool) or not isinstance(charge, int):
        charge = None
    if charge is None:
        try:
            charge = int(getattr(getattr(task, "molecule", None), "charge", 0) or 0)
        except (TypeError, ValueError):
            charge = 0
    mult = meta.get("expected_mult")
    if isinstance(mult, bool) or not isinstance(mult, int):
        mult = None
    if mult is None:
        try:
            mult = int(getattr(getattr(task, "molecule", None), "mult", 1) or 1)
        except (TypeError, ValueError):
            mult = 1

    return {"job_type": job_type, "natoms": natoms, "stages": stages,
            "linear": linear, "modes": modes, "modes_alt": modes_alt,
            "symbols": list(symbols) if symbols else None,
            "charge": charge, "mult": mult}


def _validate_cube(path, expected_shape=None):
    """解析并校验 Gaussian cube 产物（头/维度/点数/有限性/截断）。

    任何结构问题都抛 ValueError，由调用方转成 E_COMPUTE；成功返回统计信息。
    """
    try:
        size = os.path.getsize(path)
    except OSError as exc:
        raise ValueError("无法读取 cube 文件：%s" % exc)
    if size <= 0:
        raise ValueError("cube 文件是空的")

    try:
        handle = open(path, "r", encoding="utf-8-sig", errors="replace",
                      newline=None)
    except OSError as exc:
        raise ValueError("无法读取 cube 文件：%s" % exc)

    with handle:
        def read_line(allow_blank=False):
            while True:
                line = handle.readline()
                if not line:
                    raise ValueError("cube 文件意外结束（头部不完整）")
                text = line.strip()
                if text or allow_blank:
                    return text

        def read_float(token, label):
            try:
                value = float(token)
            except ValueError:
                raise ValueError("%s 不是数值：%r" % (label, token[:24]))
            if not math.isfinite(value):
                raise ValueError("%s 不是有限数值：%r" % (label, token[:24]))
            return value

        read_line(allow_blank=True)          # 注释 1
        read_line(allow_blank=True)          # 注释 2
        head = read_line().split()
        if len(head) not in (4, 5):
            raise ValueError("cube 第三行应有 4 或 5 个字段，实际 %d 个" % len(head))
        try:
            natoms = int(head[0])
        except ValueError:
            raise ValueError("cube 的原子数不是整数：%r" % head[0])
        if abs(natoms) > _CUBE_MAX_NATOMS:
            raise ValueError("cube 原子数异常：%d" % natoms)
        origin = tuple(read_float(head[i], "cube 原点坐标") for i in (1, 2, 3))
        channels = 1
        if len(head) == 5:
            try:
                channels = int(head[4])
            except ValueError:
                raise ValueError("cube 的 NVAL 不是整数：%r" % head[4])
        if channels < 1 or channels > 64:
            raise ValueError("cube 声明了离谱的数据通道数 NVAL=%d" % channels)

        axes = []
        counts = []
        vectors = []
        for index in range(3):
            tokens = read_line().split()
            if len(tokens) != 4:
                raise ValueError("cube 第 %d 条轴应有 4 个字段，实际 %d 个"
                                 % (index + 1, len(tokens)))
            try:
                count = int(tokens[0])
            except ValueError:
                raise ValueError("cube 轴 %d 的点数不是整数：%r" % (index + 1, tokens[0]))
            if abs(count) < 2:
                raise ValueError("cube 轴 %d 的点数太少：%d" % (index + 1, count))
            vector = tuple(read_float(tokens[i], "cube 轴 %d 的步长" % (index + 1))
                           for i in (1, 2, 3))
            if not any(vector):
                raise ValueError("cube 轴 %d 的步长全为 0" % (index + 1))
            if expected_shape is not None and abs(count) != expected_shape[index]:
                raise ValueError("cube 轴 %d 有 %d 个点，请求网格是 %d"
                                 % (index + 1, abs(count), expected_shape[index]))
            axes.append(abs(count))
            counts.append(count)
            vectors.append(vector)

        # orbital.py 用 count 的符号决定单位（负=Å、正=Bohr），三轴混号
        # 会让适配器放行、查看器读出错误单位，必须在入口拒绝。
        if len({1 if item > 0 else -1 for item in counts}) != 1:
            raise ValueError("cube 三条轴的网格点数符号不一致（%s）；正数表示 Bohr、"
                             "负数表示 Å，混用无法确定单位"
                             % ", ".join(str(item) for item in counts))

        lengths = [math.hypot(*vec) for vec in vectors]
        if not all(lengths):
            raise ValueError("cube 有轴的长度为 0，格子向量不合法")
        for left, right in ((0, 1), (0, 2), (1, 2)):
            dot = sum(vectors[left][axis] * vectors[right][axis]
                      for axis in range(3))
            cosine = abs(dot) / (lengths[left] * lengths[right])
            if cosine > _CUBE_AXIS_COS_TOL:
                raise ValueError("cube 轴 %d 与轴 %d 不正交（夹角余弦 %.6g，容差 %g）"
                                 % (left + 1, right + 1, cosine,
                                    _CUBE_AXIS_COS_TOL))
        determinant = (
            vectors[0][0] * (vectors[1][1] * vectors[2][2]
                             - vectors[1][2] * vectors[2][1])
            - vectors[0][1] * (vectors[1][0] * vectors[2][2]
                               - vectors[1][2] * vectors[2][0])
            + vectors[0][2] * (vectors[1][0] * vectors[2][1]
                               - vectors[1][1] * vectors[2][0]))
        scale = lengths[0] * lengths[1] * lengths[2]
        if (not math.isfinite(determinant)
                or abs(determinant) <= _CUBE_MIN_VOLUME * scale):
            raise ValueError("cube 格子体积退化（归一化行列式 %.6g，下限 %g）"
                             % (abs(determinant) / scale, _CUBE_MIN_VOLUME))

        for _ in range(abs(natoms)):
            tokens = read_line().split()
            # 两种写法都真实存在：Gaussian cubegen 是 4 列（Z x y z），
            # PySCF cubegen 多一个占位 0.0（Z 0.0 x y z）；都取最后三列作坐标。
            if len(tokens) not in (4, 5):
                raise ValueError("cube 原子行应有 4 或 5 个字段，实际 %d 个"
                                 % len(tokens))
            try:
                charge = int(tokens[0])
            except ValueError:
                raise ValueError("cube 原子序数不是整数：%r" % tokens[0])
            if charge < 0:
                raise ValueError("cube 原子序数为负：%d" % charge)
            if len(tokens) == 5:
                read_float(tokens[1], "cube 原子行的占位字段")
            for i in range(len(tokens) - 3, len(tokens)):
                read_float(tokens[i], "cube 原子坐标")

        if natoms < 0:
            while True:
                tokens = read_line().split()
                if not tokens:
                    continue
                try:
                    [int(token) for token in tokens]
                except ValueError:
                    raise ValueError("cube 数据集编号行不是整数")
                break

        total = axes[0] * axes[1] * axes[2]
        if total > _CUBE_MAX_VALUES:
            raise ValueError("cube 网格点过多：%d" % total)

        count = 0
        for line in handle:
            text = line.strip()
            if not text:
                continue
            if "\x00" in text:
                raise ValueError("cube 数据区含 NUL 字节（文件已损坏）")
            for token in text.split():
                try:
                    value = float(token)
                except ValueError:
                    raise ValueError("cube 数据区第 %d 个值不是数字：%r"
                                     % (count + 1, token[:24]))
                if not math.isfinite(value):
                    raise ValueError("cube 数据区第 %d 个值非有限：%r"
                                     % (count + 1, value))
                count += 1
        if not count:
            raise ValueError("cube 数据区为空")
        if count % total:
            raise ValueError("cube 数据个数 %d 不是网格点 %d 的整数倍（文件截断？）"
                             % (count, total))
        actual_channels = count // total
        if actual_channels != channels:
            raise ValueError("cube 数据通道数 %d 与头部声明 NVAL=%d 不符"
                             % (actual_channels, channels))

    return {"path": path, "shape": tuple(axes), "channels": actual_channels,
            "natoms": abs(natoms), "points": count, "bytes": size,
            "units": "angstrom" if counts[0] < 0 else "bohr"}


@contextmanager
def _worker_exit_wait(proc, use_pidfd):
    """Wake on the Linux worker's exit without changing the monitor cadence."""
    pid = getattr(proc, "pid", None)
    if not use_pidfd or not hasattr(os, "pidfd_open") or type(pid) is not int or pid <= 0:
        # Process adapters and test doubles without a native PID can still use
        # the portable loop; they must not fail before termination/cleanup.
        yield time.sleep
        return
    try:
        fd = os.pidfd_open(pid)
    except OSError:
        # Old kernel, sandbox, file-descriptor exhaustion, or an already
        # reaped child: retain the portable monitor.
        yield time.sleep
        return
    try:
        watcher = select.poll()
        watcher.register(fd, select.POLLIN)
        yield lambda seconds: watcher.poll(round(seconds * 1000))
    finally:
        os.close(fd)


def _terminate_process(proc, meta=None):
    """先 terminate 再 kill；WSL 启动的作业再按 job.json 精确 pkill 一遍。"""
    try:
        proc.terminate()
        proc.wait(timeout=5)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass
        try:
            proc.wait(timeout=5)
        except Exception:
            pass
    if meta and str(meta.get("mode") or "") == "gpu":
        _pkill_wsl(meta)


def _job_handles(meta):
    """每个作业自己的进程句柄容器。

    取消只允许看该作业的容器（由 prepare() 创建、CPU 回退沿用同一个），
    绝不回退到引擎级共享句柄，否则取消 B 会误杀同一引擎上运行的 A。
    """
    handles = meta.get("_handles")
    if not isinstance(handles, dict):
        handles = {"proc": None, "meta": None}
        meta["_handles"] = handles
    return handles


def _pkill_wsl(meta):
    """兜底杀掉 WSL 里这个作业的 worker（按 worker 路径 + job.json 路径精确匹配）。"""
    worker = str(meta.get("wsl_worker") or "")
    job = str(meta.get("wsl_job") or "")
    if not worker or not job:
        return
    # re.escape 会把 . 写成 \.，pkill 自己的命令行里带的是转义后的字面量，
    # 因此不会匹配到 pkill/bash 自己，只匹配真正的 python worker。
    pattern = re.escape("%s %s" % (worker, job))
    argv = _wsl_argv_of(meta, "pkill -f %s" % _shell_quote(pattern))
    if not argv:
        return
    env = dict(os.environ)
    env["WSL_UTF8"] = "1"
    try:
        subprocess.run(argv, capture_output=True, timeout=20, env=env,
                       encoding="utf-8", errors="replace")
    except Exception:
        pass


def _wsl_argv_of(meta, shell):
    """按 meta 里的 wsl 配置拼一条 wsl.exe -e bash -lc 命令行。"""
    wsl_exe = str(meta.get("wsl_exe") or "")
    if not wsl_exe:
        return []
    argv = [wsl_exe]
    distro = str(meta.get("wsl_distro") or "")
    if distro:
        argv += ["-d", distro]
    argv += ["-e", "bash", "-lc", shell]
    return argv


class PySCFEngine(Engine):
    """用本机 PySCF 环境计算：sp / opt / freq，Linux 默认 CPU，Windows 默认 WSL + GPU。"""

    name = "pyscf"
    protocol_version = protocol.PROTOCOL_VERSION

    def __init__(self, config=None):
        super().__init__(config)
        cfg = self.config
        self.mode = self._normalize_mode(cfg.get("mode") or os.environ.get("MOLVIZ_PYSCF_MODE"))
        configured_python = cfg.get("python") or os.environ.get("MOLVIZ_PYSCF_PYTHON")
        self.python = str(configured_python or DEFAULT_PYTHON)
        if (sys.platform.startswith("linux") and configured_python
                and "/" in self.python and not os.path.isabs(self.python)):
            # Probe from the caller, but launch from the job run directory.
            # Keep the venv invocation path (do not resolve its executable symlink).
            self.python = os.path.abspath(os.path.expanduser(self.python))
        self.wsl_python = str(cfg.get("wsl_python")
                              or os.environ.get("MOLVIZ_PYSCF_WSL_PYTHON")
                              or DEFAULT_WSL_PYTHON)
        self.wsl_exe = str(cfg.get("wsl_exe") or os.environ.get("MOLVIZ_WSL")
                           or shutil.which("wsl.exe")
                           or r"C:\Windows\System32\wsl.exe")
        self.wsl_distro = str(cfg.get("wsl_distro")
                              or os.environ.get("MOLVIZ_PYSCF_WSL_DISTRO") or "").strip()
        self._gpu_status = None
        here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.worker = str(cfg.get("worker") or os.path.join(here, "pyscf_worker.py"))
        self.default_memory_mb = int(cfg.get("memory_mb") or 8000)
        self.default_nproc = int(cfg.get("nproc") or 8)
        self.default_timeout_s = int(cfg.get("timeout_s") or 0)
        self.default_options = {"df": True, "grid": 4, "conv_tol": 1e-9,
                                "max_cycle": 100, "maxsteps": 50,
                                "freq": False, "freq_method": "analytic"}
        self.default_options.update(cfg.get("options") or {})
        self.extra_env = dict(cfg.get("env") or {})
        self._health_cache = None
        self._probe_cache = {}

    @staticmethod
    def _normalize_mode(value):
        text = str(value or "").strip().lower()
        if not text and sys.platform.startswith("linux"):
            return "cpu"
        if text in ("cpu", "local", "windows", "win"):
            return "cpu"
        return "gpu"

    def cpu_readiness(self):
        from ..pyscf_probe import inspect_cpu
        return inspect_cpu(self.python, self.worker, self.extra_env)

    # ---------------------------------------------------------------- 能力
    def capabilities(self):
        return {
            "name": self.name,
            "protocol_version": self.protocol_version,
            "job_types": list(_JOB_TYPES),
            "methods": list(_METHODS),
            "bases": [entry.name for entry in basis_library.BASES] + ["Gen", "GenECP"],
            "basis_library": [
                {"name": entry.name, "aliases": list(entry.aliases), "family": entry.family,
                 "elements": sorted(entry.elements, key=elements.znum),
                 "spherical": entry.spherical, "ecp": entry.ecp, "ecp_core": entry.core,
                 "auxbasis": entry.auxbasis, "notes": entry.notes}
                for entry in basis_library.BASES
            ],
            "modes": ["gpu", "cpu"],
            "mode": self.mode,
            "options": {
                "device": {"type": "enum", "values": ["cpu", "gpu"], "default": self.mode},
                "allow_cpu_fallback": {"type": "bool", "default": False},
                "raman_depolarization": {"type": "bool", "default": False,
                    "note": "Optional polarized 90-degree Placzek ratio for raman_mode; "
                            "isotropic random orientations; not a spectrum or intensity"},
                "raman_alpha_solver": {"type": "enum", "values": list(raman_analytic.SOLVERS),
                    "note": "Experimental analytic CPHF alpha at the four Raman Q displacements. "
                            "Requires raman_mode; omit for the conventional finite-field sample response."},
                "raman_mode": {"type": "int",
                    "note": "CPU neutral conventional RHF freq: one 1-based isolated real "
                            "mode; static nonresonant Raman activity, fixed-nuclei polarizability"},
                "tdopt_dense_anchor": {"type": "bool", "default": False,
                    "note": "Small exact gas-phase CPU RHF/TDA singlet TDOPT, <=24 AOs, "
                            "<=64 excitations; explicit dense spectral and CIS-overlap check"},
                "tdopt_polyatomic_fc": {"type": "bool", "default": False,
                    "description": "Native 3–4 atom two-minimum RHF/TDA linked harmonic Condon sticks"},
                "tdopt_fc_progression": {"type": "bool", "default": False,
                    "note": "Optional spatially localized 1D harmonic Condon sticks from verified "
                            "diatomic 0-0 endpoints and a nonzero tracked-state dipole"},
                "tdopt_harmonic_00": {"type": "bool", "default": False,
                    "note": "Estimate harmonic 0-0 from a separately optimized/checked RHF minimum "
                            "and a checked tracked RHF/CIS singlet minimum; needs tdopt_harmonic_modes"},
                "tdopt_harmonic_modes": {"type": "bool", "default": False,
                    "note": "Optional sampled RHF/TDA endpoint harmonic frequencies and absolute excited-state "
                            "ZPE with qualified curvature; never a 0-0 shift or a spectrum"},
                "vertical_emission_require_positive_curvature": {"type": "bool", "default": False,
                    "note": "Require a separate numerical endpoint curvature check for a dense-anchored "
                            "RHF/TDA vertical line; not a mathematical minimum certificate"},
                "vertical_emission": {"type": "bool", "default": False,
                    "note": "CPU singlet TDOPT: one electronic vertical line to S0, "
                            "at the converged excited-state geometry (not a spectrum)"},
                "hyperpolarizability_tensor_solver": {"type":"enum","values":[analytic_beta.SOLVER],
                    "note":"Optional stationary RHF 2n+1 analytic beta. Requires the full tensor and ordinary finite-field alpha; no fallback."},
                "hyperpolarizability_tensor": {"type":"bool","default":False,
                    "note":"CPU conventional RHF sp; symmetric static first beta tensor; "
                           "requires polarizability=true and the ordinary finite-field solver"},
                "hyperpolarizability": {"type": "bool", "default": False,
                    "note": "CPU conventional RHF sp; static beta xxx/yyy/zzz only; "
                            "requires polarizability=true and reuses the same field points"},
                "polarizability_solver": {"type": "enum", "values": list(alpha_solver_route.SOLVERS),
                    "note": "Experimental model-specific RHF packed CPHF or frozen-grid B3LYP CPKS; "
                            "omit for finite field, no fallback."},
                "polarizability": {"type": "bool", "default": False,
                    "note": "CPU gas-phase neutral conventional RHF or B3LYP RKS singlet sp; "
                            "fixed nuclei, all-electron, <=80 AO; RHF <=12, B3LYP <=8 atoms"},
                "df": {"type": "bool", "default": True,
                       "note": "密度拟合（RI）；关掉变成精确四中心积分，慢很多"},
                "grid": {"type": "int", "default": 4,
                         "note": "DFT 网格等级 0-9；4 约等于 Gaussian 的 UltraFine。"
                                 "orb 作业里 grid 是 cube 三轴采样点数 40-120（默认 80）"},
                "conv_tol": {"type": "float", "default": 1e-9},
                "max_cycle": {"type": "int", "default": 100},
                "frozen_core": {"type": "auto/int", "default": "auto"},
                "auxbasis": {"type": "str", "default": "auto", "note": "RI-MP2"},
                "mp2_conv_tol": {"type": "float", "default": None},
                "ri_compare": {"type": "bool", "default": False,
                               "note": "额外计算常规 MP2，记录 RI 能量误差"},
                "gradient_method": {"type": "str", "note": "CCSD(T) analytic / numeric"},
                "gradient": {"type": "bool", "default": False,
                             "note": "MP2 或 CCSD 单点同时输出解析梯度"},
                "allow_large": {"type": "bool", "default": False,
                                "note": "允许较大体系的后 HF 导数任务"},
                "max_memory": {"type": "float", "default": None,
                               "note": "CCSD/CCSD(T) 的 PySCF 内存上限（MB）"},
                "maxsteps": {"type": "int", "default": 50,
                             "note": "opt 最大优化步数"},
                "freq": {"type": "bool", "default": False,
                         "note": "opt 收敛后在同一几何/密度上接频率（Opt→Freq 接力）"},
                "freq_method": {"type": "enum", "values": ["analytic", "numeric"],
                                "default": "analytic"},
                "hessian_solver": {"type": "enum", "values": [hessian_experiment.SOLVER],
                                   "note": "Explicit experimental CPU FREQ opt-in; "
                                           "omit for the ordinary analytic path. No fallback."},
                "hess_grid": {"type": "int", "default": None,
                              "note": "频率段 Hessian 的 XC 网格等级 0-6；"
                                      "不传 = 沿用 options.grid（SCF 的网格）。"
                                      "实测（45 原子五乙醇 B3LYP/6-31G* + IEF-PCM）："
                                      "降 1 级省约 15-20% 总时间，但 <200 cm^-1 的软模"
                                      "漂移 3-30 cm^-1，只适合先粗看，定稿频率别用"},
                "convergence": {"type": "object", "default": {},
                                "note": "普通 opt 的 geomeTRIC 收敛判据，展开成关键字参数传给 kernel；"
                                        "松弛 scan 不支持自定义几何收敛判据"},
                "nstates": {"type": "int", "default": TD_DEFAULT_STATES,
                            "note": "td 激发态个数，1..%d" % TD_MAX_STATES},
                "tda": {"type": "bool", "default": False,
                        "note": "td 用 TDA（快、近似）而不是完整 TD-DFT"},
                "mo": {"type": "list", "default": ["homo", "lumo"],
                       "note": "orb 导出哪些轨道：1 起算的序号或 homo/lumo，最多 %d 个"
                               % ORB_MAX_MOS},
                "density": {"type": "bool", "default": False,
                            "note": "orb 额外导出电子密度 cube（density.cube）"},
                "kind": {"type": "enum", "values": ["bond", "angle", "dihedral"],
                         "note": "scan 扫哪种内坐标；键长单位 Å，键角/二面角单位度"},
                "indices": {"type": "list", "default": [],
                            "note": "scan 扫的原子序号，**1 起算**（与界面里的原子编号一致），"
                                    "bond 两个、angle 三个、dihedral 四个"},
                "points": {"type": "list", "default": [],
                           "note": "scan 的目标值数组（Å 或度），1..200 个点"},
                "optimize": {"type": "bool", "default": True,
                             "note": "scan 每点是否松弛其余自由度；false 是刚性扫描"},
                "scan_grid": {"type": "object", "default": None,
                              "note": "opt-in simultaneous relaxed bond+angle Cartesian map; ≤9 cells"},
                "scan_checkpoint": {"type": "bool", "default": False,
                                    "note": "CPU relaxed bond/angle/dihedral point-boundary checkpoint"},
                "scan_pause_after": {"type": "int", "default": None,
                                     "note": "cancel deliberately after this absolute accepted prefix length"},
                "scan_resume_file": {"type": "str", "default": None,
                                     "note": "previous scan_checkpoint.json to recheck and resume"},
                "solvent": {"type": "object", "default": None,
                            "note": "隐式溶剂 {model, solvent, eps?, eps_optical?}。"
                                    "model=PCM（即 IEF-PCM），也可写 IEF-PCM / C-PCM / "
                                    "COSMO / SMD；只给溶剂名时按内置表取 eps。SMD 还需"
                                    "后端有 libsolvent（ENABLE_SMD），缺了会以 E_USAGE "
                                    "拒绝，不会退回 PCM 或气相。orb/scan 不支持溶剂"},
                "solvent_equilibrium": {"type": "bool", "default": None,
                                        "note": "td 的溶剂响应：false/缺省=非平衡"
                                                "（用光学介电常数），true=平衡（静态 eps）。"
                                                "只对 td + 溶剂有效；非平衡所需 eps_optical "
                                                "缺省时按 PySCF MNSOL 折射率 n² 解析，"
                                                "查不到直接 E_USAGE，不会用水值凑"},
            },
            "features": {"trajectory": True, "frequencies": True, "cancel": True,
                         "progress": True, "checkpoint": False, "excitations": True,
                         "orbitals": True, "scan": True},
            "resources": {"nproc": {"min": 1, "max": CPU_MAX_NPROC},
                          "memory_mb": {"min": 500},
                          "timeout_s": True},
            "notes": "Linux 默认本机 CPU；Windows 默认 WSL GPU（%s + gpu4pyscf，需要 CUDA_LAUNCH_BLOCKING=1）；"
                     "mode=cpu 走本机 PySCF（nproc<=%d）。支持 sp/opt/freq/td，"
                     "opt 可带 freq=true 做 Opt→Freq 接力；td 支持闭壳层与开壳层 CPU"
                     "（UHF→TDHF/TDA，UKS→TDDFT；开壳层 TD 不走 GPU）；"
                     "IEF-PCM/C-PCM/COSMO 溶剂可用于 sp/opt/freq/td，"
                     "solvent_equilibrium 控制 td 的平衡/非平衡响应；SMD 需要后端"
                     "编译 libsolvent（ENABLE_SMD），缺了直接 E_USAGE，不会降级；"
                     "orb 导出 HOMO/LUMO/指定轨道的 cube（可带电子密度，"
                     "只支持闭壳层单重态）；scan 扫一个键长/键角/二面角（其余自由度"
                     "逐点用 geomeTRIC 松弛），强制本机 CPU、固定 4 线程，"
                     "原子序号 1 起算；orb/scan 不支持溶剂模型。"
                     "CCSD 和 CCSD(T) 仅支持气相闭壳层 CPU；CCSD(T) 导数要求精确积分。"
                     "TS/IRC 仅支持气相 CPU 闭壳层单重态；可用检查点续算，TS 支持多初猜。"
                     % (DEFAULT_WSL_PYTHON, CPU_MAX_NPROC),
        }

    # ---------------------------------------------------------------- 健康检查
    def health(self):
        if self._health_cache is not None:
            return self._health_cache
        if self.mode == "cpu":
            ok, detail = self._probe("cpu")
            self._health_cache = {"available": bool(ok), "detail": detail}
            return self._health_cache

        ok_gpu, detail_gpu = self._probe("gpu")
        if ok_gpu:
            self._health_cache = {"available": True, "detail": detail_gpu}
            return self._health_cache
        ok_cpu, detail_cpu = self._probe("cpu")
        if ok_cpu:
            self._health_cache = {
                "available": True,
                "detail": "%s；GPU 不可用（%s），可提交 device=cpu 或显式允许回退的作业"
                          % (detail_cpu, detail_gpu)}
        else:
            self._health_cache = {
                "available": False,
                "detail": "GPU 不可用：%s；CPU 也不可用：%s" % (detail_gpu, detail_cpu)}
        return self._health_cache

    def _probe(self, mode):
        if mode not in self._probe_cache:
            self._probe_cache[mode] = (self._probe_gpu() if mode == "gpu"
                                       else self._probe_cpu())
        return self._probe_cache[mode]

    def _probe_cpu(self):
        problems = []
        if not os.path.isfile(self.python):
            problems.append("找不到 PySCF 的 python：%s" % self.python)
        if not os.path.isfile(self.worker):
            problems.append("找不到 worker 脚本：%s" % self.worker)
        if problems:
            return False, "；".join(problems)
        code = ("import pyscf, importlib.util as u; "
                "print('MOLVIZ_PROBE', pyscf.__version__, "
                "'geometric=%s' % bool(u.find_spec('geometric')))")
        env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
                   MKL_NUM_THREADS="1")
        try:
            proc = subprocess.run([self.python, "-c", code], capture_output=True,
                                  text=True, encoding="utf-8", errors="replace",
                                  timeout=120, env=env)
        except Exception as exc:
            return False, "调用 PySCF 的 python 失败：%s" % exc
        if proc.returncode != 0:
            return False, "import pyscf 失败：%s" % _first_line(
                proc.stderr or proc.stdout or "退出码 %s" % proc.returncode, 300)
        words = self._probe_words(proc.stdout)
        if not words:
            return False, "PySCF 探测没有输出（退出码 %s）：%s" % (
                proc.returncode, _first_line(proc.stderr, 300))
        version = words[1] if len(words) > 1 else "?"
        extra = words[2] if len(words) > 2 else ""
        return True, "PySCF %s @ %s（%s，nproc<=%d%s）" % (
            version, self.python, _CPU_LABEL, CPU_MAX_NPROC,
            "，" + extra if extra else "")

    def gpu_status(self):
        from ..gpu import gpu_status

        if self._gpu_status is None:
            def argv(code):
                shell = "exec %s -B -c %s" % (
                    _shell_quote(self.wsl_python), _shell_quote(code))
                return self._wsl_argv(shell)

            env = dict(os.environ)
            env.update(self.extra_env)
            env["WSL_UTF8"] = "1"
            self._gpu_status = gpu_status(argv, env=env)
        return dict(self._gpu_status)

    def _probe_gpu(self):
        status = self.gpu_status()
        if not status["available"]:
            return False, status["reason"]
        return True, "gpu4pyscf %s / CuPy %s（WSL GPU %s）" % (
            status["gpu4pyscf_version"], status["cupy_version"], status["device_name"])

    @staticmethod
    def _probe_words(stdout):
        words = []
        for line in str(stdout or "").splitlines():
            if "MOLVIZ_PROBE" in line:
                words = line.split()
        return words

    def _wsl_argv(self, shell):
        argv = [self.wsl_exe]
        if self.wsl_distro:
            argv += ["-d", self.wsl_distro]
        argv += ["-e", "bash", "-lc", shell]
        return argv

    # ---------------------------------------------------------------- prepare
    def freeze_queue_model(self, task):
        """Resolve source once before the first dispatch, including inherited state."""
        molecule, symbols, route, gen_data, *_ = self._model(
            task, str(task.basis or "6-31G(d)"), task.job_type.lower())
        raw = task.molecule
        raw.atoms = [dict(symbol=s, xyz=list(x)) for s, x in zip(symbols, molecule.coords)]
        raw.charge, raw.mult = int(molecule.charge), int(molecule.mult)
        task.meta["queue_model"] = {"route": route, "gen_data": gen_data}
        task.check()

    def _model(self, task, basis_name, job_type):
        route = ""
        gen_data = {}
        try:
            raw = task.molecule
            is_gjf = (not raw.atoms and raw.source_file
                      and os.path.splitext(raw.source_file)[1].lower() in {".gjf", ".com", ".inp"})
            source = None
            if "queue_model" in task.meta:
                frozen = task.meta["queue_model"]
                if not raw.atoms or not isinstance(frozen, dict):
                    raise ValueError("invalid queued model")
                route = frozen.get("route")
                gen_data = frozen.get("gen_data")
                if not isinstance(route, str) or not isinstance(gen_data, dict) or (
                        gen_data.keys() - {"gen_basis", "gen_ecp"}):
                    raise ValueError("invalid queued basis")
            elif is_gjf:
                from .. import parsers

                source = parsers.read(os.path.abspath(raw.source_file))
                route = source.route or ""
                match = re.search(r"(?<![\w-])(genecp|gen)(?![\w-])", route, re.I)
                source_basis = match[1].lower() if match else None
                if source_basis:
                    if basis_library.key(basis_name) != source_basis:
                        raise ValueError("结构文件声明 %s，Task.basis 必须匹配" % source_basis)
                    gen_data = {"gen_basis": source.gen_basis, "gen_ecp": source.gen_ecp or {}}

            # 电子态只解析一次：未指定时继承结构文件（.gjf/.com/.inp 算声明），
            # 显式值与文件声明冲突直接 E_USAGE，不再用 0/1 当“未指定”的哨兵。
            molecule = raw.resolve(source=source)
            charge, mult = int(molecule.charge), int(molecule.mult)

            basis_library.validate_route(route, task.method, basis_name)
            if not molecule.symbols:
                raise ValueError("结构文件里没有原子")
            symbols = [elements.norm(symbol) for symbol in molecule.symbols]
            _, spherical, core = basis_library.resolve(
                basis_name, symbols, route, gen_data, job_type)
            nelec = validation.electron_count(symbols, core, charge, elements.znum)
            validation.validate_charge_mult(charge, mult, nelec)
        except protocol.ProtocolError:
            raise
        except (OSError, ValueError, TypeError) as exc:
            raise self._error("E_USAGE", "电子态或基组不合法：%s" % exc) from exc

        try:
            validation.validate_hf_reference(task.method, mult)
        except validation.InputError as exc:
            raise protocol.ProtocolError(str(exc), path="method") from exc
        return molecule, symbols, route, gen_data, spherical, core, nelec

    def prepare(self, task, workdir):
        job_type = str(task.job_type or "").strip().lower()
        if job_type not in _JOB_TYPES:
            raise self._error("E_USAGE",
                              "PySCF 后端支持 sp/opt/freq/td/orb/scan/ts/irc/tdopt，收到 %r" % task.job_type)

        basis_name = str(task.basis or "6-31G(d)")
        molecule, symbols, route, gen_data, spherical, core, nelec = self._model(task, basis_name, job_type)
        charge, mult = int(molecule.charge), int(molecule.mult)

        workdir = os.path.abspath(workdir)
        input_dir = os.path.join(workdir, "input")
        output_dir = os.path.join(workdir, "output")
        run_dir = os.path.join(workdir, "run")

        raw_options = task.options or {}
        from .. import rhf_opt_freq as split_rhf
        try:
            split = split_rhf.selected(raw_options)
            split_rhf.intent(raw_options, job_type)
            if split:
                if task.molecule.source_file or task.molecule.charge != 0 or task.molecule.mult != 1:
                    raise ValueError("linked OPT/FREQ requires ordered inline atoms and charge=0, mult=1")
        except (ValueError, TypeError) as exc:
            raise self._error("E_USAGE", str(exc)) from None
        from .. import scan_grid, scan_restart
        if job_type != "scan" and scan_grid.OPTION in raw_options:
            raise self._error("E_USAGE", "scan_grid requires a scan job")
        if job_type != "scan" and scan_restart.CONTROLS.intersection(raw_options):
            raise self._error("E_USAGE", "scan checkpoint controls require a scan job")
        is_casscf = casscf_sp.requested(task.method)
        is_sa_casscf = sa_casscf.requested(task.method)
        is_eom = eom_ee.requested(task.method)
        eom_bond_root=None
        eom_bond_xyz=None
        if eom_bond_derivative.OPTION in raw_options:
            try:
                eom_bond_root=eom_bond_derivative.requested(raw_options)
                eom_bond_derivative.scope(job_type,task.method,charge,mult,
                    str(raw_options.get("device","cpu")).strip().lower(),
                    raw_options.get("solvent"),gen_data.get("gen_ecp") or any(core.values()),
                    basis_name,symbols)
                if gen_data or nelec!=2:
                    raise ValueError("H2 EOM numerical bond derivative requires the built-in all-electron basis")
                eom_bond_xyz=[[float(v)/0.52917721092 for v in row] for row in molecule.coords]
                eom_bond_derivative._coords(eom_bond_xyz)
            except (ValueError,TypeError,OverflowError) as exc:
                raise self._error("E_USAGE",str(exc)) from None
        is_uccsdt_gradient=uccsdt_gradient.requested(task.method)
        solvent = self._solvent_spec(raw_options.get("solvent"))
        if is_casscf:
            try:
                options = casscf_sp.settings(raw_options, nelec)
                casscf_sp.scope(job_type, charge, mult, "cpu", solvent,
                                gen_data.get("gen_ecp") or any(core.values()), basis_name, len(symbols))
                if options.get(casscf_sp.nevpt.OPTION):
                    casscf_sp.nevpt.check_scope([[symbol,*xyz] for symbol,xyz in zip(symbols,molecule.coords)],
                      basis_name,options[casscf_sp.KEYS[0]],options[casscf_sp.KEYS[1]])
            except ValueError as exc:
                raise self._error("E_USAGE", str(exc)) from None
        elif is_sa_casscf:
            try:
                options = sa_casscf.settings(raw_options,nelec)
                sa_casscf.scope(job_type,charge,mult,"cpu",solvent,
                                gen_data.get("gen_ecp") or any(core.values()),basis_name,len(symbols))
            except (ValueError,TypeError) as exc:
                raise self._error("E_USAGE",str(exc)) from None
        elif is_eom:
            try:
                bare=raw_options if eom_bond_root is None else {
                    k:v for k,v in raw_options.items() if k!=eom_bond_derivative.OPTION}
                options = eom_ee.settings(bare)
                if eom_bond_root is not None:
                    options[eom_bond_derivative.OPTION]=eom_bond_root
                eom_ee.scope(job_type, charge, mult, "cpu", solvent,
                                gen_data.get("gen_ecp") or any(core.values()), basis_name, len(symbols))
            except ValueError as exc:
                raise self._error("E_USAGE", str(exc)) from None
        elif is_uccsdt_gradient:
            try:
                options=uccsdt_gradient.settings(raw_options)
                uccsdt_gradient.scope(sys.platform,job_type,charge,mult,"cpu",solvent,
                     gen_data.get("gen_ecp") or any(core.values()),basis_name,len(symbols))
                if gen_data or nelec>uccsdt_gradient.MAX_ELECTRONS:
                    raise ValueError("UCCSD(T) gradient requires small built-in all-electron model")
            except (ValueError,TypeError) as exc:
                raise self._error("E_USAGE",str(exc)) from None
        else:
            options = self._options_for(task, job_type)
        try:
            pcm_cavity = pcm_fixed_cavity.request(raw_options, task.engine, job_type, task.method)
            want_relaxed_td_dipole = td_relaxed_dipole.requested(raw_options, task.engine, job_type, task.method)
            want_td_analytic_gradient = td_analytic_gradient.requested(raw_options, task.engine, job_type, task.method)
            lab_solver = hessian_experiment.requested(raw_options, task.engine, job_type)
            ir_shared=shared_numeric_ir.requested(raw_options,task.engine,job_type,task.method)
            ir_analytic=(None if ir_shared is not None else
                         rhf_analytic_ir.requested(raw_options,task.engine,job_type,task.method))
            packed_alpha_solver,cpks_solver = alpha_solver_route.requested(raw_options,task.engine,job_type,task.method)
            want_alpha = static_alpha.requested(raw_options)
            want_beta = static_beta.requested(raw_options, task.engine, job_type, task.method)
            want_full_beta = static_beta_tensor.requested(raw_options,task.engine,job_type,task.method)
            beta_solver=analytic_beta.required(raw_options)
            want_emission = td_emission.requested(raw_options, task.engine, job_type)
            from .. import tdopt_anchor, tdopt_curvature, tdopt_harmonic, tdopt_harmonic_00, tdopt_fc_progression
            from .. import tdopt_polyatomic_fc
            want_00 = tdopt_harmonic_00.requested(raw_options, task.engine, job_type, task.method)
            want_poly_fc = tdopt_polyatomic_fc.requested(raw_options, task.engine, job_type, task.method)
            if want_poly_fc and not 3 <= len(symbols) <= 4:
                raise ValueError("Linked nonlinear harmonic FC needs 3 or 4 atoms")
            want_fc = tdopt_fc_progression.requested(raw_options, task.engine, job_type, task.method)
            if want_fc and len(symbols)!=2:
                raise ValueError("harmonic FC accepts exactly two atoms")
            want_endpoint_harmonic = tdopt_harmonic.requested(raw_options, task.engine, job_type, task.method)
            want_curvature = tdopt_curvature.requested(raw_options, task.engine, job_type, task.method)
            want_anchor = tdopt_anchor.requested(raw_options, task.engine, job_type, task.method)
            raman_solver = raman_analytic.requested(raw_options, task.engine, job_type)
            raman_mode = static_raman.requested(raw_options, task.engine, job_type)
            want_all_raman = raman_all_modes.requested(raw_options,task.engine,job_type,task.method)
            isotope_setting = isotope_harmonics.requested(raw_options,task.engine,job_type,task.method)
            want_depolarization = raman_depolarization.requested(raw_options, task.engine, job_type)
            if raman_mode is not None and not sys.platform.startswith(("linux", "win")):
                raise ValueError("Raman is supported on CPU only")
            if want_emission and not sys.platform.startswith(("linux", "win")):
                raise ValueError("vertical emission is supported on TDOPT only")
        except ValueError as exc:
            raise self._error("E_USAGE", str(exc)) from None
        # The route is a record of the source structure, not the job's
        # Gaussian input. No SCRF defaults or suboptions are translated.
        scrf_note = None
        if re.search(r"(?<![\w-])SCRF(?=\s|[=(]|$)", route, re.I):
            scrf_note = (
                "源结构的 SCRF 未执行；本次 PySCF 的溶剂设置仅采用任务的 options.solvent。"
                if solvent is not None else
                "源结构的 SCRF 未执行；本次任务未设置溶剂，按气相设置运行。"
                "若需溶剂，请显式设置 options.solvent。"
            )
        if eom_bond_root is not None and scrf_note:
            raise self._error("E_USAGE","H2 EOM numerical bond derivative does not use source SCRF")
        if is_uccsdt_gradient and scrf_note:
            raise self._error("E_USAGE","UCCSD(T) gradient does not use source SCRF")
        method = str(task.method or "B3LYP")
        if is_uccsdt_gradient:
            method=uccsdt_gradient.METHOD
        basis = basis_name
        ccsd_method = _ccsd_method(method)
        is_ccsd = ccsd_method in _CCSD_METHODS
        if is_ccsd:
            method = ccsd_method
        if is_casscf:
            method = "CASSCF"
        if is_sa_casscf:
            method = sa_casscf.METHOD
        if is_eom:
            method = "EOM-EE-CCSD"
        is_mp2 = method.strip().upper() in _MP2_METHODS
        if is_mp2:
            method = method.strip().upper()
            self._mp2_options(method, basis, job_type, mult, molecule.symbols,
                              solvent, raw_options, options)
        requested_device = raw_options.get("device", "cpu" if (
            ir_shared is not None or ir_analytic is not None or want_td_analytic_gradient or want_relaxed_td_dipole or pcm_cavity is not None or want_alpha or raman_mode is not None or want_all_raman or isotope_setting is not None or is_ccsd or is_casscf or is_sa_casscf or is_eom or is_uccsdt_gradient
            or job_type in (*_REACTION_JOBS, "tdopt")) else self.mode)
        if not isinstance(requested_device, str) or requested_device.strip().lower() not in ("cpu", "gpu"):
            raise self._error("E_USAGE", "options.device 必须是 cpu 或 gpu")
        requested_device = requested_device.strip().lower()
        ir_geometry=None
        if ir_shared is not None or ir_analytic is not None:
            try:
                if gen_data or scrf_note:
                    raise ValueError("Requested IR requires built-in all-electron basis without SCRF")
                ir_geometry=rhf_analytic_ir.binds(basis_name,task.resources.nproc,charge,mult,
                    requested_device,solvent,any(core.values()),[[sym,*map(float,xyz)]
                    for sym,xyz in zip(symbols,molecule.coords)],
                    self.extra_env.get("MOLVIZ_HESS_CACHE",os.environ.get("MOLVIZ_HESS_CACHE")))
                options[rhf_analytic_ir.OPTION]=ir_shared if ir_shared is not None else ir_analytic
            except (TypeError,ValueError) as exc:
                raise self._error("E_USAGE",str(exc)) from None
        else:
            options.pop(rhf_analytic_ir.OPTION,None)
        expected_relaxed_td_dipole = None
        expected_td_analytic_gradient = None
        if want_relaxed_td_dipole or want_td_analytic_gradient:
            try:
                if gen_data or any(core.values()) or scrf_note:
                    raise ValueError("audited TDA response requires a built-in all-electron basis without source SCRF")
                joint = td_relaxed_dipole.scope(raw_options, sys.platform,
                    requested_device,solvent,basis,charge,mult,[[s,*xyz] for s,xyz in zip(symbols,molecule.coords)])
                if want_td_analytic_gradient:
                    td_analytic_gradient.scope(joint)
                    expected_td_analytic_gradient=joint
                if want_relaxed_td_dipole:
                    expected_relaxed_td_dipole=joint
                options = td_relaxed_dipole.native(dipole=want_relaxed_td_dipole,full_gradient=want_td_analytic_gradient)
            except ValueError as exc:
                raise self._error("E_USAGE",str(exc)) from None
        else:
            options.pop(td_relaxed_dipole.OPTION,None)
            options.pop(td_analytic_gradient.OPTION,None)
        expected_pcm = None
        if pcm_cavity is not None:
            try:
                if gen_data or any(core.values()) or scrf_note or not spherical:
                    raise ValueError("fixed-cavity C-PCM requires a supported spherical built-in basis without source SCRF")
                expected_pcm = pcm_fixed_cavity.scope(raw_options, pcm_cavity, solvent, sys.platform,
                    requested_device, basis, charge, mult, [[s,*xyz] for s,xyz in zip(symbols,molecule.coords)])
                options = pcm_fixed_cavity.native(pcm_cavity)
            except ValueError as exc:
                raise self._error("E_USAGE", str(exc)) from None
        else:
            options.pop(pcm_fixed_cavity.OPTION,None)
        if lab_solver is not None:
            try:
                hessian_experiment.scope(raw_options, platform=sys.platform, method=method,
                    device=requested_device, charge=charge, mult=mult, natm=len(symbols),
                    solvent=solvent, ecp=gen_data.get("gen_ecp") or any(core.values()),
                    cache_env=self.extra_env.get("MOLVIZ_HESS_CACHE", os.environ.get("MOLVIZ_HESS_CACHE")))
            except ValueError as exc:
                raise self._error("E_USAGE", str(exc)) from None
            options[hessian_experiment.OPTION] = lab_solver
        else:
            # An engine-default or config override is not an explicit user request.
            options.pop(hessian_experiment.OPTION, None)
        expected_isotope=None
        if isotope_setting is not None:
            try:
                if gen_data or any(core.values()) or scrf_note:
                    raise ValueError("isotope frequency requires built-in all-electron basis without source SCRF")
                expected_isotope=isotope_harmonics.scope(raw_options,isotope_setting,sys.platform,requested_device,
                    solvent,False,basis,charge,mult,[[s,*xyz] for s,xyz in zip(symbols,molecule.coords)],
                    self.extra_env.get("MOLVIZ_HESS_CACHE",os.environ.get("MOLVIZ_HESS_CACHE")))
                options=isotope_harmonics.native(isotope_setting,min(isotope_harmonics.SCF_TOL,
                    validation.native_scf_conv_tol(raw_options.get("conv_tol",isotope_harmonics.SCF_TOL))),
                    validation.native_scf_max_cycle(raw_options.get("max_cycle",100)))
            except (ValueError,validation.InputError) as exc:
                raise self._error("E_USAGE",str(exc)) from None
        else:
            options.pop(isotope_harmonics.OPTION,None)
        expected_all_raman=None
        if want_all_raman:
            try:
                if gen_data or any(core.values()) or scrf_note:
                    raise ValueError("Raman table requires built-in all-electron basis without source SCRF")
                expected_all_raman=raman_all_modes.scope(raw_options,sys.platform,requested_device,
                    solvent,False,basis,charge,mult,[[s,*xyz] for s,xyz in zip(symbols,molecule.coords)],
                    self.extra_env.get("MOLVIZ_HESS_CACHE",os.environ.get("MOLVIZ_HESS_CACHE")))
                if nelec!=expected_all_raman["nelec"]:
                    raise ValueError("Raman table model electron count mismatch")
                options=raman_all_modes.native(min(static_alpha.SCF_TOL,validation.native_scf_conv_tol(
                        raw_options.get("conv_tol",static_alpha.SCF_TOL))),
                        validation.native_scf_max_cycle(raw_options.get("max_cycle",100)))
            except (ValueError,validation.InputError) as exc:
                raise self._error("E_USAGE",str(exc)) from None
        else:
            options.pop(raman_all_modes.OPTION,None)
        if raman_mode is not None:
            try:
                raman_analytic.request_settings(raw_options, raman_solver)
                if raman_solver is not None and self.extra_env.get(
                        "MOLVIZ_HESS_CACHE", os.environ.get("MOLVIZ_HESS_CACHE")):
                    raise ValueError("Raman CPHF requires a fresh analytic Hessian, not a cache")
                static_raman.scope(job_type, method, charge, mult, requested_device, solvent,
                                   gen_data.get("gen_ecp") or any(core.values()), len(symbols))
                options = dict(raman_mode=raman_mode, df=False, freq_method="analytic", ir=False,
                               grad_max_tol=static_raman.GRAD_MAX, grad_rms_tol=static_raman.GRAD_MAX,
                               conv_tol=min(static_alpha.SCF_TOL, validation.native_scf_conv_tol(
                                   raw_options.get("conv_tol", static_alpha.SCF_TOL))),
                               max_cycle=validation.native_scf_max_cycle(raw_options.get("max_cycle", 100)))
                if raman_solver is not None:
                    options[raman_analytic.OPTION] = raman_solver
            except ValueError as exc:
                raise self._error("E_USAGE", str(exc)) from None
        if raman_solver is None:
            options.pop(raman_analytic.OPTION, None)
        if want_alpha:
            try:
                if not sys.platform.startswith(("linux", "win")):
                    raise ValueError("polarizability is supported on CPU only")
                beta_origin=None
                if want_full_beta:
                    beta_origin=[math.fsum(r[k] for r in molecule.coords)/(len(symbols)*0.52917721092) for k in range(3)]
                    static_beta_tensor.scope([list(r) for r in molecule.coords],symbols,bool(gen_data),beta_origin)
                b3lyp_alpha = rks_static_alpha.applies(method)
                alpha_contract = rks_static_alpha if b3lyp_alpha else static_alpha
                if cpks_solver is not None:
                    alpha_level = rks_analytic_alpha.request_settings(raw_options)
                elif packed_alpha_solver is None:
                    alpha_level = alpha_contract.request_settings(
                        {k:v for k,v in raw_options.items()
                         if k not in (static_beta_tensor.KEY,analytic_beta.OPTION) and (want_beta or k!="hyperpolarizability")})
                else:
                    packed_static_alpha.request_settings(raw_options)
                    alpha_level = None
                alpha_contract.scope(job_type, method, charge, mult, requested_device, solvent,
                                     gen_data.get("gen_ecp") or any(core.values()), len(symbols))
                # Use only explicit options; no silent engine-config ansatz overrides.
                options = dict(polarizability=True, df=False,
                               conv_tol=min(static_alpha.SCF_TOL, validation.native_scf_conv_tol(
                                   raw_options.get("conv_tol", static_alpha.SCF_TOL))),
                               max_cycle=validation.native_scf_max_cycle(raw_options.get("max_cycle", 100)))
                if b3lyp_alpha:
                    options["grid"] = alpha_level
                if want_beta:
                    options["hyperpolarizability"] = True
                    options["conv_tol"] = min(options["conv_tol"], static_beta.SCF_TOL)
                if want_full_beta:
                    options[static_beta_tensor.KEY]=True
                    options["conv_tol"]=min(options["conv_tol"],static_beta_tensor.SCF_TOL)
                    if beta_solver is not None:
                        options[analytic_beta.OPTION]=beta_solver
                if packed_alpha_solver is not None:
                    options[packed_static_alpha.OPTION] = packed_alpha_solver
                elif cpks_solver is not None:
                    options[rks_analytic_alpha.OPTION] = cpks_solver
            except (ValueError, validation.InputError) as exc:
                raise self._error("E_USAGE", str(exc)) from None
        if packed_alpha_solver is None and cpks_solver is None:
            options.pop(alpha_solver_route.OPTION,None)
        allow_fallback = raw_options.get("allow_cpu_fallback", False)
        if type(allow_fallback) is not bool:
            raise self._error("E_USAGE", "options.allow_cpu_fallback 必须是布尔值")
        try:
            ccsd_stopping = validation.validate_ccsd_stopping(
                raw_options, energy_only=method == "CCSD" and job_type == "sp"
                and requested_device == "cpu" and mult == 1 and not solvent
                and raw_options.get("gradient", False) is False
                and raw_options.get("freq", False) is False)
        except validation.InputError as exc:
            raise self._error("E_USAGE", str(exc)) from exc
        for key in validation.CCSD_STOPPING_RANGES:
            options.pop(key, None)  # only an explicit task pair can enable this
        options.update(ccsd_stopping)
        try:
            want_ccsdt_ecp = ccsdt_ecp.requested(raw_options, task.engine, job_type, method)
            want_ct_alpha=ccsd_t_alpha.requested(raw_options,job_type,method,task.engine)
            late_geometry=None
            if rccsd_late_diis.requested(raw_options) is not None:
                if gen_data or scrf_note:
                    raise ValueError("Late native DIIS requires the canonical all-electron H4/STO-3G model")
                late_geometry=rccsd_late_diis.model(basis_name,spherical,task.resources.nproc,
                    [[sym,*map(float,xyz)] for sym,xyz in zip(symbols,molecule.coords)])
            if want_ccsdt_ecp and want_ct_alpha:
                raise ValueError("audited ECP and all-electron CCSD(T) polarizability are mutually exclusive")
            expected_ccsdt_ecp = None
            if want_ccsdt_ecp:
                if gen_data or scrf_note:
                    raise ValueError("audited CCSD(T)/LANL2DZ does not support Gen/GenECP or a source SCRF route")
                expected_ccsdt_ecp = ccsdt_ecp.expect(raw_options, sys.platform, requested_device,
                    solvent, charge, mult, basis, [[s,*xyz] for s, xyz in zip(symbols, molecule.coords)])
                if nelec != 2 or not spherical:
                    raise ValueError("audited CCSD(T)/LANL2DZ requires two valence electrons and spherical AOs")
                options = ccsdt_ecp.native_options()
            if want_ct_alpha:
                ccsd_t_alpha.scope(job_type,method,charge,mult,requested_device,solvent,
                    gen_data.get("gen_ecp") or any(core.values()),basis_name,len(symbols),nelec)
                # Replace defaults only for this strict opt-in model.
                options=dict(ccsd_t_alpha.task_settings(raw_options),gradient=False,allow_large=False)
        except ValueError as exc:
            raise self._error("E_USAGE",str(exc)) from None
        if not want_ccsdt_ecp:
            options.pop(ccsdt_ecp.OPTION,None)
        if is_ccsd and not (want_ct_alpha or want_ccsdt_ecp):
            self._ccsd_options(method, job_type, mult, len(symbols), nelec, solvent,
                               requested_device, raw_options, options)
            if options.get("gradient_method") and any(core.values()):
                raise self._error("E_USAGE", "CCSD(T) gradients do not support ECP")
        if job_type == "tdopt":
            if (mult != 1 or solvent or requested_device != "cpu" or is_mp2 or is_ccsd
                    or method.strip().upper() in {"UHF", "UKS", "ROHF", "ROKS"}
                    or raw_options.get("broken_symmetry")
                    or raw_options.get("df", False) is not False
                    or raw_options.get("td_singlet", True) is not True):
                raise self._error("E_USAGE", "tdopt requires a gas-phase CPU closed-shell singlet with exact integrals")
            state = raw_options.get("td_state", 1)
            solver = raw_options.get("td_solver", "tddft")
            maxsteps = raw_options.get("maxsteps", 10)
            if (type(state) is not int or state < 1 or solver not in ("tddft", "tda")
                    or type(maxsteps) is not int or not 1 <= maxsteps <= 1000):
                raise self._error("E_USAGE", "Invalid td_state, td_solver or maxsteps")
            options.update(df=False, td_state=state, td_solver=solver,
                           td_singlet=True, maxsteps=maxsteps)
            if want_anchor:
                options[tdopt_anchor.OPTION] = True
            if want_emission:
                options["vertical_emission"] = True
            if want_curvature:
                try:
                    tdopt_curvature.scope(task.basis, symbols, charge)
                    if gen_data or any(core.values()) or task.resources.nproc != 1:
                        raise ValueError("curvature requires built-in all-electron basis and one CPU thread")
                except (ValueError, TypeError) as exc:
                    raise self._error("E_USAGE", str(exc)) from None
                options[tdopt_curvature.OPTION] = True
            if want_00:
                if scrf_note:
                    raise self._error("E_USAGE", "harmonic 0-0 does not accept a source SCRF route")
                options = {k:v for k,v in options.items() if k in tdopt_harmonic_00.SUPPORTED_OPTIONS}
                options[tdopt_harmonic_00.OPTION] = options[tdopt_harmonic.OPTION] = True
                if want_fc:
                    options[tdopt_fc_progression.OPTION] = True
                if want_poly_fc:
                    options[tdopt_polyatomic_fc.OPTION] = True
        if "solvent_equilibrium" in raw_options:
            equilibrium = raw_options.get("solvent_equilibrium")
            if equilibrium is None:
                pass
            elif not isinstance(equilibrium, bool):
                raise self._error("E_USAGE",
                                  "options.solvent_equilibrium 必须是 true/false，"
                                  "收到 %r" % (equilibrium,))
            elif not solvent:
                raise self._error("E_USAGE",
                                  "solvent_equilibrium 只对带溶剂的任务有意义；"
                                  "当前任务没有溶剂设置")
            elif job_type != "td":
                raise self._error("E_USAGE",
                                  "solvent_equilibrium 只对 td 任务有意义"
                                  "（job_type=%s）" % job_type)
            else:
                options["solvent_equilibrium"] = equilibrium
        if job_type == "scan" and solvent:
            # scan.py 的 SCF 没接 PCM/SMD；降级成气相会发布一条方法与请求
            # 不符的“成功”曲线，所以在建目录/写输入之前就拒绝。
            raise self._error("E_USAGE",
                              "扫描暂不支持溶剂模型（PCM/SMD）；请改用 sp / opt，"
                              "或删掉溶剂设置")
        if job_type in _REACTION_JOBS:
            if solvent or mult != 1 or requested_device != "cpu":
                raise self._error("E_USAGE", "TS/IRC requires a gas-phase CPU closed-shell singlet")
            if (method.strip().upper() in {"UHF", "UKS", "ROHF", "ROKS"}
                    or raw_options.get("broken_symmetry")):
                raise self._error("E_USAGE", "TS/IRC requires a closed-shell reference")
            try:
                qst.verify_order(options, symbols)
            except ValueError as exc:
                raise self._error("E_USAGE", str(exc)) from exc
            guess_rows = [guess["geometry"] for guess in options.get("ts_guesses", [])]
            if "product_geometry" in options:
                guess_rows.append(options["product_geometry"])
            if any(not _reaction_geometry(rows, symbols) for rows in guess_rows):
                raise self._error("E_USAGE", "TS guess geometries must match the molecule's atom order")
        for path in (input_dir, output_dir, run_dir):
            os.makedirs(path, exist_ok=True)
        memory_mb = int(task.resources.memory_mb or self.default_memory_mb)
        if expected_pcm is not None and memory_mb < 128:
            raise self._error("E_USAGE", "fixed-cavity C-PCM requires at least 128 MB configured backend memory")
        if is_ccsd:
            mode, fallback_reason = "cpu", ""
            nproc = self._effective_nproc(task)
            memory_mb = options.setdefault("max_memory", memory_mb)
            if memory_mb < 32:
                raise self._error("E_USAGE", "CCSD 至少需要 32 MB 内存")
        elif is_mp2:
            mode = "cpu"
            fallback_reason = "" if self.mode == "cpu" else "MP2 / RI-MP2 使用 CPU"
            nproc = self._effective_nproc(task)
        elif job_type == "scan":
            # 扫描走 scan.py 自己的 geomeTRIC + PySCF，只在 Windows CPU 上验证过；
            # GPU 路径（WSL + gpu4pyscf + geomeTRIC）没测过，固定 CPU、4 线程。
            if raw_options.get("device", "").strip().lower() == "gpu":
                raise self._error("E_USAGE", "scan 仅支持 device=cpu")
            if scan_grid.OPTION in options:
                try:
                    scan_grid.scope(native=True, method=method, basis=basis_name, mult=mult,
                                    charge=charge, symbols=symbols, model=options[scan_grid.OPTION],
                                    solvent=solvent, custom_basis=bool(gen_data))
                except ValueError as exc:
                    raise self._error("E_USAGE", str(exc)) from exc
            if options.get(scan_restart.ENABLE):
                try:
                    scan_restart.require_scope(
                        native=True, method=method, basis=basis_name, mult=mult,
                        charge=charge, symbols=symbols, kind=options["kind"],
                        optimize=options["optimize"], solvent=solvent,
                        custom_basis=bool(gen_data))
                except ValueError as exc:
                    raise self._error("E_USAGE", str(exc)) from exc
            mode, fallback_reason = "cpu", ""
            ready, detail = self._probe("cpu")
            if not ready:
                raise self._error("E_ENGINE_MISSING",
                                  "scan 需要本机 CPU 版 PySCF，探测失败：%s" % detail)
            nproc = SCAN_NPROC
        elif job_type in _REACTION_JOBS:
            mode, fallback_reason = "cpu", ""
            ready, detail = self._probe("cpu")
            if not ready:
                raise self._error("E_ENGINE_MISSING", "TS/IRC requires CPU PySCF: %s" % detail)
            nproc = self._effective_nproc(task)
        else:
            mode, fallback_reason = self._job_mode(requested_device, allow_fallback)
            nproc = self._effective_nproc(task)

        timeout_s = int(task.resources.timeout_s or self.default_timeout_s or 0)
        if eom_bond_root is not None:
            if mode!="cpu" or fallback_reason or memory_mb<64:
                raise self._error("E_USAGE","H2 EOM bond derivative requires native CPU and at least 64 MB")
            nproc=1
            memory_mb=min(memory_mb,256)
            timeout_s=min(timeout_s or 80,80)
        if is_uccsdt_gradient:
            if mode!="cpu" or fallback_reason or memory_mb<64:
                raise self._error("E_USAGE","UCCSD(T) gradient requires native CPU and at least 64 MB")
            nproc=1
            memory_mb=min(memory_mb,256)
            timeout_s=min(timeout_s or 85,85)
        if want_ct_alpha:
            timeout_s=min(timeout_s or 115,115)
            nproc=1
        if method == "CCSD(T)" and (job_type != "sp" or options.get("gradient")):
            timeout_s = min(timeout_s or 590, 590)
            options["ccsd_t_time_limit_s"] = max(.1, min(580, timeout_s - 2))
        has_frequency = job_type == "freq" or (job_type == "opt" and options.get("freq"))
        reference = (raw_options.get("gpu_reference")
                     if requested_device == "gpu" and job_type == "freq" else None)
        if reference is not None:
            if not isinstance(reference, dict) or _finite_number(reference.get("energy")) is None:
                raise self._error("E_USAGE", "options.gpu_reference must contain a finite energy")
            values = reference.get("frequencies")
            if (not isinstance(values, list) or not values
                    or any(_finite_number(value) is None for value in values)):
                raise self._error("E_USAGE", "options.gpu_reference must contain finite frequencies")
        if requested_device == "gpu" and has_frequency:
            # Respect the task's resources.timeout_s (the GUI/submission layer caps it).
            pass
            for key, default, maximum in (("gpu_memory_limit_mb", 11000, 11000),
                                          ("gpu_batch", None, 1000000)):
                value = raw_options.get(key, default)
                if key == "gpu_batch" and value is None:
                    continue
                if type(value) is not int or not 1 <= value <= maximum:
                    raise self._error("E_USAGE", "options.%s must be an integer in 1..%d"
                                      % (key, maximum))
                options[key] = value
        if job_type in _REACTION_JOBS:
            timeout_s = min(float(task.resources.timeout_s or self.default_timeout_s or 590),
                            590.0)
            options["time_limit_s"] = min(options.get("time_limit_s", 590.0),
                                          max(0.1, timeout_s - 5))
        spec = {
            "atoms": [[sym, float(x), float(y), float(z)]
                      for sym, (x, y, z) in zip(symbols, molecule.coords)],
            "charge": charge,
            "mult": mult,
            "method": method,
            "basis": basis_name,
            "route": route,
            "spherical": spherical,
            **gen_data,
            "job_type": job_type,
            "options": options,
            "nproc": nproc,
            "memory_mb": memory_mb,
            "device": "gpu" if mode == "gpu" else "cpu",
        }
        if solvent:
            spec["solvent"] = solvent
        split_payload = None
        if split:
            try:
                from .registry import JobRegistry
                k = split.opt if job_type == "opt" else split.source
                options[k] = raw_options[k]
                if split_rhf.b3lyp_linked_ir.selected(raw_options):
                    options[split_rhf.b3lyp_linked_ir.OPTION] = True
                if split is split_rhf.B3LYP and job_type == "opt":
                    # OPT has no Hessian. Keep the prepared schema explicit
                    # without inheriting the ordinary FREQ default.
                    options["freq_method"] = "numeric"
                split_rhf.scope(spec)
                split_rhf.generation_layout(workdir)
                if requested_device != "cpu" or self.extra_env.get("MOLVIZ_HESS_CACHE", os.environ.get("MOLVIZ_HESS_CACHE")):
                    raise ValueError("linked OPT/FREQ does not support GPU fallback or Hessian-cache override")
                if k == split.source:
                    root, current = split_rhf.generation_layout(workdir)
                    if raw_options[k]["job_id"] == task.id:
                        raise ValueError("source and target job IDs must differ")
                    split_payload = split_rhf.load_source(root, raw_options[k], spec, JobRegistry)
            except (ValueError, TypeError, OSError, KeyError, RuntimeError, protocol.ProtocolError) as exc:
                raise self._error("E_USAGE", "linked OPT/FREQ refused: %s" % exc) from None
        job_json = os.path.join(input_dir, "job.json")
        with open(job_json, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(spec, fh, ensure_ascii=False, indent=2, sort_keys=True)
        task.save(os.path.join(input_dir, "task_snapshot.json"))

        result_json = os.path.join(output_dir, "result.json")
        env = dict(os.environ)
        env.update(self.extra_env)
        if (ir_geometry is not None or is_ccsd or is_mp2 or is_casscf or is_sa_casscf or is_eom
                or is_uccsdt_gradient or job_type == "tdopt" or split is split_rhf.B3LYP):
            # Limit BLAS startup before the worker imports NumPy/PySCF.
            for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
                env[name] = str(nproc)
        expected_stages = []
        if job_type == "opt":
            expected_stages.append("opt")
        if job_type == "freq" or (job_type == "opt" and bool(options.get("freq"))):
            expected_stages.append("freq")
        if job_type in ("td", "orb", "scan", "ts", "irc", "tdopt"):
            expected_stages.append(job_type)
        molecule_linear = _linearity(molecule.symbols, molecule.coords)
        expected_modes = (_expected_modes(molecule.n_atoms(), molecule_linear)
                          if "freq" in expected_stages else None)
        expected_grid = None
        if job_type == "orb":
            try:
                expected_grid = int(options.get("grid"))
            except (TypeError, ValueError):
                expected_grid = None

        meta = {
            "kind": "pyscf",
            "mode": mode,
            "device": spec["device"],
            "requested_device": requested_device,
            "gpu_status": self.gpu_status() if requested_device == "gpu" and job_type != "scan" else None,
            "gpu_reference": reference,
            "expected_gpu_hessian": options.get("freq_method") if mode == "gpu" and has_frequency else None,
            "allow_cpu_fallback": allow_fallback,
            "python": self.python,
            "worker": self.worker,
            "spec": "input/job.json",
            "result": "output/result.json",
            "nproc": nproc,
            "memory_mb": memory_mb,
            "maxsteps": options.get("maxsteps"),
            "freq": bool(options.get("freq")),
            "ir": bool(options.get("ir")),
            "cwd": "run",
            "timeout_s": timeout_s,
            "expected_job_type": job_type,
            "expected_charge": charge,
            "expected_mult": mult,
            "expected_natoms": molecule.n_atoms(),
            "expected_solvent": dict(solvent) if solvent is not None else None,
            "expected_symbols": list(molecule.symbols),
            "expected_stages": expected_stages,
            "expected_linear": molecule_linear,
            "expected_modes": expected_modes,
            "expected_grid": expected_grid,
            "state_provenance": getattr(molecule, "state", None),
            "source_scrf_note": scrf_note,
        }
        if ir_geometry is not None:
            if ir_shared is None:
                meta["expected_analytic_ir_geometry"]=ir_geometry
            else:
                meta["expected_shared_numeric_ir_geometry"]=ir_geometry
                meta["expected_shared_numeric_ir_coords"]=[list(map(float,row)) for row in molecule.coords]
                meta["expected_shared_numeric_ir_grid"]=raw_options["grid"]
                meta["expected_shared_numeric_ir_scf_tol"]=shared_numeric_ir.strict_tol(raw_options)
        if lab_solver is not None:
            meta["expected_hessian_solver"] = lab_solver
            meta["expected_hessian_solver_grid"] = options["grid"]
        if want_alpha:
            meta["expected_polarizability_scf_tol"] = options["conv_tol"]
            if cpks_solver is not None:
                meta["expected_cpks_solver"] = cpks_solver
                meta["expected_cpks_nelec"] = nelec
            if packed_alpha_solver is not None:
                meta["expected_packed_alpha_solver"] = packed_alpha_solver
                meta["expected_packed_alpha_nelec"] = nelec
                meta["expected_packed_alpha_origin_bohr"] = [
                    math.fsum(row[k] for row in molecule.coords)/(len(symbols)*0.52917721092)
                    for k in range(3)]
            if want_full_beta:
                meta["expected_full_beta_origin"]=beta_origin
                if beta_solver is not None:
                    meta["expected_full_beta_solver"]=beta_solver
                    meta["expected_full_beta_nelec"]=nelec
            if want_beta:
                meta["expected_diagonal_hyperpolarizability"] = True
            if b3lyp_alpha:
                meta["expected_alpha_b3lyp_grid_level"] = alpha_level
                meta["expected_alpha_b3lyp_origin_bohr"] = [
                    math.fsum(row[axis] for row in molecule.coords) / (len(symbols)*0.52917721092)
                    for axis in range(3)]
        if want_anchor:
            meta["expected_tdopt_anchor_nocc"] = nelec // 2
        if want_curvature:
            meta["expected_tdopt_positive_curvature"] = True
        if want_endpoint_harmonic:
            meta["expected_tdopt_endpoint_harmonic"] = True
        if want_00:
            meta["expected_tdopt_harmonic_00"] = True
        if want_fc:
            meta["expected_tdopt_fc_progression"] = True
        if want_poly_fc:
            meta["expected_tdopt_polyatomic_fc"] = True
        if want_emission:
            meta["expected_vertical_emission_solver"] = td_emission.solver_label(options["td_solver"], method)
        if expected_isotope is not None:
            meta["expected_isotope_frequency"] = expected_isotope
        if expected_all_raman is not None:
            meta["expected_all_raman"] = expected_all_raman
            meta["expected_all_raman_scf_tol"] = options["conv_tol"]
        if raman_mode is not None:
            meta["expected_raman_mode"] = raman_mode
            if want_depolarization:
                meta["expected_raman_depolarization"] = True
            meta["expected_raman_scf_tol"] = options["conv_tol"]
            if raman_solver is not None:
                meta["expected_raman_alpha_solver"] = raman_solver
                meta["expected_raman_nelec"] = nelec
            meta["expected_raman_center_angstrom"] = [list(map(float, row)) for row in molecule.coords]
        if is_casscf:
            meta["expected_casscf"] = {"options": options.copy(), "nelec": nelec,
                                       "label": casscf_sp.label(options, basis_name)}
        if is_sa_casscf:
            meta["expected_sa_casscf"] = {"options": options.copy(), "nelec": nelec,
                                          "label": sa_casscf.label(options,basis_name)}
        if is_eom:
            normal_options=options.copy()
            if eom_bond_root is not None:
                normal_options.pop(eom_bond_derivative.OPTION)
                meta["expected_eom_bond_gradient"]={"options":options.copy(),
                    "geometry_bohr":eom_bond_xyz,"basis":basis_name}
            meta["expected_eom"] = {"options": normal_options, "nelec": nelec,
                                       "label": eom_ee.label(basis_name)}
        if split:
            meta["split_rhf_checkpoint"] = job_type == "opt"
            meta["_split_rhf_input"] = spec
            if split_payload is not None:
                meta["_split_rhf_payload"] = split_payload
        if is_uccsdt_gradient:
            meta["expected_uccsdt_gradient"] = {
                "nelec":nelec,"label":uccsdt_gradient.label(basis_name),
                "geometry_bohr":[[float(v)/0.52917721092 for v in row] for row in molecule.coords]}
        # 该作业唯一的进程句柄容器；run/_run_locked 与 CPU 回退都只写这里。
        meta["_handles"] = {"proc": None, "meta": None}
        if expected_relaxed_td_dipole is not None:
            meta["expected_relaxed_td_dipole"] = expected_relaxed_td_dipole
        if expected_td_analytic_gradient is not None:
            meta["expected_td_analytic_gradient"] = expected_td_analytic_gradient
        if expected_pcm is not None:
            meta["expected_pcm_fixed_cavity"] = expected_pcm
        if expected_ccsdt_ecp is not None:
            meta["expected_ccsd_t_ecp"] = expected_ccsdt_ecp
        if want_ct_alpha:
            bohr=ccsd_t_alpha.BOHR_ANGSTROM
            origin=[math.fsum(row[k] for row in molecule.coords)/(len(symbols)*bohr) for k in range(3)]
            ndip=[math.fsum(elements.znum(s)*(p[k]/bohr-origin[k])
                            for s,p in zip(symbols,molecule.coords)) for k in range(3)]
            meta["expected_ccsd_t_alpha"]={"nelec":nelec,"origin_bohr":origin,"nuclear_dipole":ndip}
            if late_geometry is not None:
                meta["expected_ccsd_t_alpha_solver_geometry"]=late_geometry
        if is_ccsd:
            meta["ccsd_gradient_method"] = options.get("gradient_method")
            meta["expected_ccsd_gradient"] = job_type in ("opt", "freq") or options["gradient"]
            if ccsd_stopping:
                meta["expected_ccsd_stopping"] = ccsd_stopping
        if is_mp2:
            meta["expected_mp2_gradient"] = job_type == "opt" or options.get("gradient", False)
        if job_type == "td":
            meta["expected_td_mult"] = spec["mult"]
            meta["td_protocol"] = 2
            meta["expected_td_nstates"] = options["nstates"]
        if job_type == "scan" and scan_grid.OPTION in options:
            # Runtime-only snapshot detached from both mutable request and worker JSON.
            model = json.loads(json.dumps(options[scan_grid.OPTION]))
            meta["_scan_grid_model"] = model
            meta["scan_points"] = len(scan_grid.ordered_targets(model))
            meta["optimize"] = True
        elif job_type == "scan":
            meta["scan_kind"] = options.get("kind")
            meta["scan_indices"] = list(options.get("indices") or [])
            meta["scan_points"] = len(options.get("points") or [])
            meta["optimize"] = bool(options.get("optimize", True))
            if options.get(scan_restart.ENABLE):
                meta["_scan_checkpoint"] = True
                from ..scan import _normalise_points
                meta["_scan_checkpoint_targets"] = tuple(
                    _normalise_points(options["points"], options["kind"]))
                meta["_scan_checkpoint_resuming"] = bool(options.get(scan_restart.RESUME))
            if (sys.platform.startswith(("linux", "win")) and mode == "cpu" and meta["optimize"]
                    and meta["scan_kind"] in ("angle", "dihedral")):
                # Runtime-only copy, independent of mutable task and worker files.
                meta["_scan_angular_targets"] = tuple(options["points"])
        if fallback_reason:
            meta["fallback_reason"] = fallback_reason

        command = [self.python, self.worker, job_json, result_json]
        if mode == "gpu":
            # worker 在 WSL 里看到的是 /mnt/d/...，适配器负责换算。
            wsl_job = win_to_wsl(job_json)
            wsl_result = win_to_wsl(result_json)
            wsl_worker = win_to_wsl(self.worker)
            wsl_tmp = win_to_wsl(os.path.join(run_dir, "tmp"))
            wsl_cwd = win_to_wsl(output_dir)
            shell = self._gpu_shell(wsl_worker, wsl_job, wsl_result, wsl_tmp, wsl_cwd)
            command = self._wsl_argv(shell)
            env["WSL_UTF8"] = "1"
            meta.update({
                "python": self.wsl_python,
                "cwd": "output",
                "wsl_exe": self.wsl_exe,
                "wsl_distro": self.wsl_distro,
                "wsl_job": wsl_job,
                "wsl_result": wsl_result,
                "wsl_worker": wsl_worker,
                "wsl_tmp": wsl_tmp,
                "shell": shell,
            })
        else:
            tmp_dir = os.path.join(run_dir, "tmp")
            os.makedirs(tmp_dir, exist_ok=True)
            env.setdefault("TMPDIR", tmp_dir)
            env.setdefault("TEMP", env["TMPDIR"])
            env.setdefault("TMP", env["TMPDIR"])

        return PreparedJob(task=task, workdir=workdir, command=command, env=env, meta=meta)

    def _job_mode(self, requested_device, allow_fallback):
        if requested_device == "cpu":
            return "cpu", ""
        ready, detail = self._probe("gpu")
        if ready:
            return "gpu", ""
        if allow_fallback:
            ready_cpu, _ = self._probe("cpu")
            if ready_cpu:
                return "cpu", detail
        raise self._error("E_ENGINE_MISSING", "PySCF GPU 环境不可用：%s" % detail)

    def _gpu_shell(self, wsl_worker, wsl_job, wsl_result, wsl_tmp, wsl_cwd):
        """WSL 里的启动命令：注入环境 -> 建 tmp -> 切 cwd -> exec worker。"""
        quote = _shell_quote
        return "; ".join((
            "export CUDA_LAUNCH_BLOCKING=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TMPDIR=%s"
            % quote(wsl_tmp),
            "mkdir -p %s" % quote(wsl_tmp),
            "cd %s" % quote(wsl_cwd),
            "exec %s -B -X faulthandler %s %s %s" % (quote(self.wsl_python), quote(wsl_worker),
                                  quote(wsl_job), quote(wsl_result)),
        ))

    def _orb_grid(self, value):
        """orb 的 options.grid：cube 三轴采样点数，40..120。"""
        if isinstance(value, bool):
            raise self._error("E_USAGE", "options.grid 必须是 %d..%d 的整数，收到 %r"
                              % (ORB_MIN_GRID, ORB_MAX_GRID, value))
        try:
            grid = int(value)
        except (TypeError, ValueError):
            raise self._error("E_USAGE", "options.grid 必须是 %d..%d 的整数，收到 %r"
                              % (ORB_MIN_GRID, ORB_MAX_GRID, value)) from None
        if not ORB_MIN_GRID <= grid <= ORB_MAX_GRID:
            raise self._error("E_USAGE",
                              "options.grid 是 cube 三轴采样点数，应在 %d..%d，收到 %d"
                              % (ORB_MIN_GRID, ORB_MAX_GRID, grid))
        return grid

    def _orb_mo(self, value):
        """orb 的 options.mo：1 起算的序号或 "homo"/"lumo"，最多 8 个。"""
        if value is None:
            return ["homo", "lumo"]
        if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)):
            raise self._error("E_USAGE",
                              "options.mo 必须是列表，元素是 1 起算的轨道序号或 "
                              "\"homo\"/\"lumo\"，收到 %r" % (value,))
        if not value:
            raise self._error("E_USAGE",
                              "options.mo 不能是空列表；默认 [\"homo\", \"lumo\"]")
        if len(value) > ORB_MAX_MOS:
            raise self._error("E_USAGE", "options.mo 最多 %d 个轨道，收到 %d 个"
                              % (ORB_MAX_MOS, len(value)))
        cleaned = []
        for item in value:
            if isinstance(item, bool):
                raise self._error("E_USAGE",
                                  "options.mo 的元素必须是轨道序号或 \"homo\"/\"lumo\"，"
                                  "收到 %r" % (item,))
            if isinstance(item, str):
                key = item.strip().lower()
                if key in ("homo", "lumo"):
                    cleaned.append(key)
                    continue
                if key.isdigit():
                    cleaned.append(int(key))
                    continue
                raise self._error("E_USAGE",
                                  "options.mo 的字符串元素只认 \"homo\" / \"lumo\" "
                                  "或整数序号，收到 %r" % (item,))
            if isinstance(item, int):
                if item < 1:
                    raise self._error("E_USAGE",
                                      "options.mo 的轨道序号从 1 起算，收到 %d" % item)
                cleaned.append(item)
                continue
            raise self._error("E_USAGE",
                              "options.mo 的元素必须是整数轨道序号或 \"homo\"/\"lumo\"，"
                              "收到 %r" % (item,))
        return cleaned

    def _ccsd_options(self, method, job_type, mult, natoms, nelec, solvent,
                      device, raw, options):
        if mult != 1 or solvent or device != "cpu":
            raise self._error("E_USAGE", "CCSD / CCSD(T) 仅支持气相闭壳层 CPU")
        if job_type not in ("sp", "opt", "freq"):
            raise self._error("E_USAGE", "%s 不支持 %s 作业" % (method, job_type))
        if raw.get("constraints") or raw.get("constraint") or raw.get("ir") or options.get("ir"):
            raise self._error("E_USAGE", "CCSD 暂不支持几何约束或 IR 强度")

        frozen = raw.get("frozen_core", "auto")
        if isinstance(frozen, str) and frozen.strip().lower() == "auto":
            frozen = "auto"
        elif type(frozen) is not int or not 0 <= frozen < nelec // 2:
            raise self._error("E_USAGE", "frozen_core 必须为 auto 或保留至少一个占据轨道的非负整数")
        options["frozen_core"] = frozen

        for key in ("gradient", "allow_large"):
            value = raw.get(key, False)
            if type(value) is not bool:
                raise self._error("E_USAGE", "options.%s 必须是布尔值" % key)
            options[key] = value
        if options["gradient"] and job_type != "sp":
            raise self._error("E_USAGE", "options.gradient 只适用于单点作业")
        eligible = (method == "CCSD(T)" and (job_type == "opt" or options["gradient"])
                    and not options.get("freq"))
        if "gradient_method" in raw and not eligible:
            raise self._error("E_USAGE", "gradient_method requires CCSD(T) gradient or opt without freq")
        if eligible:
            mode = raw.get("gradient_method", "analytic")
            if mode not in ("analytic", "numeric"):
                raise self._error("E_USAGE", "gradient_method must be analytic or numeric")
            if any(raw.get(k) for k in ("ecp", "x2c", "relativistic")):
                raise self._error("E_USAGE", "CCSD(T) requires all-electron nonrelativistic RHF")
            options["gradient_method"] = mode
        if method == "CCSD(T)":
            if (("df" in raw and as_bool(raw["df"], True)) or raw.get("auxbasis")
                    or raw.get("broken_symmetry")
                    or str(raw.get("reference", "RHF")).strip().upper() != "RHF"):
                raise self._error("E_USAGE", "CCSD(T) 要求气相 RHF 和精确积分（df=false）")
            options["df"] = False
            if (job_type == "freq" or options.get("freq")) and natoms > 3:
                raise self._error("E_USAGE", "CCSD(T) 频率最多支持 3 个原子")
            if (job_type != "sp" or options["gradient"]) and (
                    natoms > 6 or (natoms > 4 and not options["allow_large"])):
                raise self._error("E_USAGE", "CCSD(T) 导数超过 4 原子须 allow_large，硬上限 6")
            if job_type == "opt":
                steps = raw.get("maxsteps", 8)
                if type(steps) is not int or not 1 <= steps <= 1000:
                    raise self._error("E_USAGE", "CCSD(T) 优化 maxsteps 必须为 1..1000")
                options["maxsteps"] = steps
        elif job_type in ("opt", "freq") and natoms > 8 and not options["allow_large"]:
            raise self._error("E_USAGE", "超过 8 个原子的 CCSD 优化或频率需要 allow_large=true")
        if job_type == "sp" and raw.get("freq"):
            raise self._error("E_USAGE", "options.freq 需要 CCSD 优化或频率作业")
        if job_type == "freq" or options.get("freq"):
            if str(raw.get("freq_method", "numeric")).strip().lower() != "numeric":
                raise self._error("E_USAGE", "CCSD 频率只支持数值 Hessian")
            options["freq_method"] = "numeric"

        if "max_memory" in raw:
            memory = _finite_number(raw["max_memory"])
            if memory is None or memory < 32:
                raise self._error("E_USAGE", "options.max_memory 必须是至少 32 MB 的有限数值")
            options["max_memory"] = memory

    def _mp2_options(self, method, basis, job_type, mult, symbols, solvent, raw, options):
        if mult != 1:
            raise self._error("E_USAGE", "MP2 / RI-MP2 仅支持闭壳层单重态")
        if raw.get("constraints") or raw.get("constraint"):
            raise self._error("E_USAGE", "MP2 暂不支持几何约束")
        if job_type not in ("sp", "opt", "freq") or solvent:
            raise self._error("E_USAGE", "MP2 / RI-MP2 仅支持气相 sp / opt / freq")

        frozen = raw.get("frozen_core", "auto")
        if isinstance(frozen, str) and frozen.strip().lower() == "auto":
            frozen = "auto"
        elif type(frozen) is not int or frozen < 0:
            raise self._error("E_USAGE", "options.frozen_core 必须是 auto 或非负整数")
        options["frozen_core"] = frozen

        for key in ("gradient", "ri_compare", "allow_large"):
            value = raw.get(key, False)
            if type(value) is not bool:
                raise self._error("E_USAGE", "options.%s 必须是布尔值" % key)
            options[key] = value
        if options["gradient"] and job_type != "sp":
            raise self._error("E_USAGE", "options.gradient 只用于 MP2 单点作业")
        if method == "MP2" and ("auxbasis" in raw or options["ri_compare"]):
            raise self._error("E_USAGE", "options.auxbasis / ri_compare 只用于 RI-MP2")

        aux = raw.get("auxbasis", "auto")
        if not isinstance(aux, str):
            raise self._error("E_USAGE", "options.auxbasis 必须是基组名称或 auto")
        aux = aux.strip()
        for key, value in (("basis", basis), ("auxbasis", aux)):
            if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_+*,(). -]*", value):
                raise self._error("E_USAGE", "%s 必须是本地 PySCF 基组名称" % key)
        if method == "RI-MP2":
            options["auxbasis"] = "auto" if aux.lower() == "auto" else aux

        for key in ("conv_tol", "mp2_conv_tol"):
            if key == "mp2_conv_tol" and key not in raw:
                continue
            value = _finite_number(raw.get(key, options.get(key)))
            if value is None or value <= 0:
                raise self._error("E_USAGE", "options.%s 必须是有限正数" % key)
            options[key] = value

        if job_type == "freq" or options.get("freq"):
            if str(raw.get("freq_method", "numeric")).strip().lower() != "numeric":
                raise self._error("E_USAGE", "MP2 频率仅支持 numeric Hessian")
            if len(symbols) > 12 and not options["allow_large"]:
                raise self._error("E_USAGE", "超过 12 原子的 MP2 频率需要 options.allow_large=true")
            options["freq_method"] = "numeric"

        # 基组库位于独立 PySCF 环境。逐元素验证轨道基组和显式辅助基组。
        if not os.path.isfile(self.python):
            raise self._error("E_ENGINE_MISSING", "找不到 PySCF 的 python：%s" % self.python)
        code = (
            "import json, sys; from pyscf import gto; "
            "from molviz.pyscf_worker import basis_name; "
            "basis, aux, symbols = json.loads(sys.argv[1]); "
            "names = [basis_name(basis)] + ([] if aux.lower() == 'auto' else [aux]); "
            "sys.exit(0 if all(gto.basis.load(name, sym) for name in names for sym in symbols) else 1)"
        )
        try:
            check = subprocess.run(
                [self.python, "-c", code, json.dumps([basis, aux, sorted(set(symbols))])],
                cwd=os.path.dirname(os.path.dirname(self.worker)),
                capture_output=True, encoding="utf-8", errors="replace", timeout=30)
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise self._error("E_ENGINE_MISSING", "无法验证 PySCF 基组：%s" % exc) from exc
        if check.returncode:
            if "ModuleNotFoundError" in check.stderr or "ImportError" in check.stderr:
                raise self._error("E_ENGINE_MISSING", "无法载入 PySCF 基组库")
            raise self._error("E_USAGE", "PySCF 基组无法用于指定元素：%s / %s"
                              % (basis, aux))

    def _options_for(self, task, job_type):
        raw = dict(task.options or {})
        options = dict(self.default_options)
        # hess_grid 是频率段（freq / opt+freq）的加速选项，sp/td/orb 等不往下传
        for key in ("df", "grid", "conv_tol", "max_cycle", "hess_grid"):
            if key in raw:
                options[key] = raw[key]
        requested_device = raw.get("device", self.mode)
        method = _ccsd_method(task.method)
        check_scf_tol = (sys.platform.startswith(("linux", "win")) and job_type in ("sp", "freq")
                         and isinstance(requested_device, str)
                         and requested_device.strip().lower() == "cpu"
                         and method not in _MP2_METHODS and method not in _CCSD_METHODS)
        if check_scf_tol:
            try:
                options["df"] = validation.native_scf_df(options.get("df"))
                options["conv_tol"] = validation.native_scf_conv_tol(options.get("conv_tol", 1e-9))
                options["max_cycle"] = validation.native_scf_max_cycle(options.get("max_cycle", 100))
            except validation.InputError as exc:
                raise self._error("E_USAGE", str(exc)) from None
        else:
            options["df"] = as_bool(options.get("df"), True)
        try:
            # orb 的 grid 是 cube 采样点数，不是 DFT 网格等级，不能套 0..9 clamp
            if job_type == "orb":
                options["grid"] = self._orb_grid(raw.get("grid", ORB_DEFAULT_GRID))
            else:
                raw_grid = options.get("grid", 4)
                if isinstance(raw_grid, bool):
                    raise ValueError(raw_grid)
                if isinstance(raw_grid, float) and not raw_grid.is_integer():
                    raise ValueError(raw_grid)
                grid = int(raw_grid)
                if not 0 <= grid <= 9:
                    raise ValueError(raw_grid)
                options["grid"] = grid
            if not check_scf_tol:
                options["max_cycle"] = max(1, int(options.get("max_cycle", 100)))
                options["conv_tol"] = float(options.get("conv_tol", 1e-9))
        except (TypeError, ValueError):
            raise self._error("E_USAGE",
                              "options 里的 grid/max_cycle/conv_tol 不是数值") from None

        # Hessian 加速选项：默认不传 = 完全沿用 PySCF 默认（老作业逐位不变）
        raw_hess_grid = options.get("hess_grid")
        if raw_hess_grid is None:
            options.pop("hess_grid", None)
        else:
            from numbers import Real

            try:
                if isinstance(raw_hess_grid, bool) or not isinstance(raw_hess_grid, (Real, str)):
                    raise ValueError(raw_hess_grid)
                level = int(raw_hess_grid)
                if not isinstance(raw_hess_grid, str) and raw_hess_grid != level:
                    raise ValueError(raw_hess_grid)
                if not 0 <= level <= 6:
                    raise ValueError(raw_hess_grid)
            except (TypeError, ValueError, OverflowError):
                raise self._error("E_USAGE",
                                  "options.hess_grid 必须是 0..6 的整数，收到 %r"
                                  % (raw_hess_grid,)) from None
            options["hess_grid"] = level
        if job_type not in ("opt", "freq"):
            options.pop("hess_grid", None)

        # Hessian 缓存目录：只在频率类任务里往下传；目录由 worker 创建，适配器只校验类型。
        cache_dir = raw.get("hess_cache_dir")
        if cache_dir is not None:
            if not isinstance(cache_dir, str) or not cache_dir.strip():
                raise self._error("E_USAGE",
                                  "options.hess_cache_dir 必须是非空路径字符串：%r"
                                  % (cache_dir,))
            options["hess_cache_dir"] = os.path.expanduser(cache_dir.strip())
        if job_type not in ("opt", "freq"):
            options.pop("hess_cache_dir", None)

        if job_type == "orb":
            options["mo"] = self._orb_mo(raw.get("mo"))
            options["density"] = as_bool(raw.get("density"), False)
        else:
            options.pop("mo", None)
            options.pop("density", None)

        if job_type in ("opt", "freq"):
            method = str(raw.get("freq_method")
                         or self.default_options.get("freq_method")
                         or "analytic").strip().lower()
            if method not in ("analytic", "numeric"):
                raise self._error("E_USAGE",
                                  "options.freq_method 只能是 analytic / numeric，收到 %r"
                                  % method)
            options["freq_method"] = method
            options["ir"] = as_bool(raw.get("ir"),
                                    as_bool(self.default_options.get("ir"), False))

        if job_type == "opt":
            try:
                maxsteps = int(raw.get("maxsteps",
                                       self.default_options.get("maxsteps", 50)))
            except (TypeError, ValueError):
                raise self._error("E_USAGE", "options.maxsteps 必须是整数") from None
            if not 1 <= maxsteps <= 1000:
                raise self._error("E_USAGE",
                                  "options.maxsteps 应在 1..1000，收到 %r" % maxsteps)
            options["maxsteps"] = maxsteps
            options["freq"] = as_bool(raw.get("freq"),
                                      as_bool(self.default_options.get("freq"), False))
            convergence = raw.get("convergence", self.default_options.get("convergence"))
            if convergence is not None:
                if not isinstance(convergence, dict):
                    raise self._error("E_USAGE",
                                      "options.convergence 必须是对象（展开成 geomeTRIC "
                                      "关键字参数）")
                cleaned = {}
                for key, value in convergence.items():
                    if not re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", str(key)):
                        raise self._error("E_USAGE",
                                          "options.convergence 的键必须是关键字参数名：%r"
                                          % (key,))
                    try:
                        cleaned[str(key)] = float(value)
                    except (TypeError, ValueError):
                        raise self._error("E_USAGE",
                                          "options.convergence[%r] 不是数值" % (key,)) from None
                if cleaned:
                    options["convergence"] = cleaned
        elif job_type != "scan":
            options.pop("maxsteps", None)
            options.pop("freq", None)
            options.pop("convergence", None)

        if job_type == "scan" and "scan_grid" in raw:
            from .. import scan_grid
            try:
                options[scan_grid.OPTION] = scan_grid.request(raw)
            except (ValueError, ArithmeticError) as exc:
                raise self._error("E_USAGE", str(exc)) from exc
            options["maxsteps"] = raw.get("maxsteps", scan_grid.DEFAULT_MAXSTEPS)
            options["df"] = False
            options["optimize"] = True
            for name in ("kind", "indices", "points", "freq", "freq_method", "convergence",
                         "scan_checkpoint", "scan_resume_file", "scan_pause_after"):
                options.pop(name, None)
        elif job_type == "scan":
            # 扫描自己的参数；maxsteps 是"每个点"的优化步数上限
            (kind, indices, points, optimize,
             maxsteps) = self._scan_params(raw)
            convergence = raw.get("convergence")
            if optimize and convergence is not None and (
                    not isinstance(convergence, dict) or convergence):
                raise self._error(
                    "E_USAGE", "PySCF 松弛扫描不支持 options.convergence；"
                    "请移除此设置以使用默认几何收敛判据。options.conv_tol 仅控制 SCF。")
            from .. import scan_restart
            for name in scan_restart.CONTROLS:
                options.pop(name, None)
            try:
                options.update(scan_restart.options(raw, len(points)))
            except (OSError, ValueError) as exc:
                raise self._error("E_USAGE", str(exc)) from exc
            options["kind"] = kind
            options["indices"] = indices
            options["points"] = points
            options["optimize"] = optimize
            options["maxsteps"] = maxsteps
            options.pop("freq", None)
            options.pop("freq_method", None)
            options.pop("convergence", None)

        if job_type == "td":
            try:
                nstates = int(raw.get("nstates", TD_DEFAULT_STATES))
            except (TypeError, ValueError):
                raise self._error("E_USAGE",
                                  "options.nstates 必须是整数，收到 %r"
                                  % (raw.get("nstates"),)) from None
            if not 1 <= nstates <= TD_MAX_STATES:
                raise self._error("E_USAGE", "options.nstates 应在 1..%d，收到 %r"
                                  % (TD_MAX_STATES, nstates))
            options["nstates"] = nstates
            options["tda"] = as_bool(raw.get("tda"),
                                     as_bool(self.default_options.get("tda"), False))
        else:
            options.pop("nstates", None)
            options.pop("tda", None)
        if job_type in _REACTION_JOBS:
            options.update(self._reaction_options(raw, job_type))
        return options

    def _reaction_options(self, raw, job_type):
        def integer(key, default, low, high):
            value = raw.get(key, default)
            if type(value) is not int or not low <= value <= high:
                raise self._error("E_USAGE", "options.%s must be an integer in %d..%d"
                                  % (key, low, high))
            return value

        def positive(key, default):
            value = raw.get(key, default)
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise self._error("E_USAGE", "options.%s must be finite and positive" % key)
            return value

        try:
            qst_options = qst.options(raw)
        except ValueError as exc:
            raise self._error("E_USAGE", str(exc)) from exc
        if "time_limit_s" in raw:
            qst_options["time_limit_s"] = positive("time_limit_s", None)
        restart = raw.get("restart", False)
        restart_file = raw.get("restart_file")
        if type(restart) is not bool:
            raise self._error("E_USAGE", "options.restart must be boolean")
        resume = {}
        if restart:
            if not isinstance(restart_file, str) or not restart_file.strip() or not os.path.isfile(restart_file):
                raise self._error("E_USAGE", "options.restart_file must identify an existing checkpoint")
            resume.update(restart=True, restart_file=os.path.abspath(restart_file))
        elif "restart_file" in raw:
            raise self._error("E_USAGE", "options.restart_file requires restart=true")

        if job_type == "irc":
            if "ts_guesses" in raw:
                raise self._error("E_USAGE", "options.ts_guesses is a TS option")
            direction = raw.get("direction", "both")
            if direction not in ("both", "forward", "reverse"):
                raise self._error("E_USAGE", "options.direction must be both, forward or reverse")
            if qst_options.get("ts_method") and direction != "both":
                raise self._error("E_USAGE", "QST IRC requires both directions")
            return dict(direction=direction, step_size=positive("step_size", 0.10),
                        max_steps=integer("max_steps", 20, 1, 1000),
                        mode_index=integer("mode_index", 0, 0, 0), **resume, **qst_options)

        hessian = raw.get("initial_hessian", "calc")
        if hessian not in ("none", "calc", "file"):
            raise self._error("E_USAGE", "options.initial_hessian must be none, calc or file")
        result = dict(initial_hessian=hessian, max_cycles=integer("max_cycles", 50, 1, 1000),
                      imaginary_mode=integer("imaginary_mode", 0, 0, 0), **resume, **qst_options)
        if "trust" in raw:
            result["trust"] = positive("trust", None)
        if "product_geometry" in raw:
            result["product_geometry"] = raw["product_geometry"]
        if "ts_guesses" in raw:
            guesses = raw["ts_guesses"]
            if not isinstance(guesses, list) or not 1 <= len(guesses) <= 64:
                raise self._error("E_USAGE", "options.ts_guesses must contain 1..64 guesses")
            if "product_geometry" in raw:
                raise self._error("E_USAGE", "options.ts_guesses cannot be combined with product_geometry")
            labels, cleaned = set(), []
            for guess in guesses:
                label = guess.get("label") if isinstance(guess, dict) else None
                if not isinstance(label, str) or not label.strip() or label.strip() in labels:
                    raise self._error("E_USAGE", "TS guess labels must be non-empty and unique")
                label = label.strip()
                labels.add(label)
                cleaned.append({"label": label, "geometry": guess.get("geometry")})
            result["ts_guesses"] = cleaned
        if hessian == "file":
            path = raw.get("hessian_file")
            if not isinstance(path, str) or not path.strip() or not os.path.isfile(path):
                raise self._error("E_USAGE", "options.hessian_file must identify an existing file")
            result["hessian_file"] = os.path.abspath(path)
        return result

    #: scan 的内坐标 -> 需要的原子数
    _SCAN_SIZES = {"bond": 2, "angle": 3, "dihedral": 4}
    _SCAN_ALIASES = {"bonds": "bond", "distance": "bond", "stretch": "bond",
                     "bend": "angle", "torsion": "dihedral", "tors": "dihedral"}
    SCAN_MAX_POINTS = 200

    def _scan_params(self, raw):
        """options 里的 kind/indices/points/optimize/maxsteps -> 校验过的五元组。"""
        kind = str(raw.get("kind") or "").strip().lower()
        kind = self._SCAN_ALIASES.get(kind, kind)
        if kind not in self._SCAN_SIZES:
            raise self._error("E_USAGE",
                              "options.kind 只能是 bond / angle / dihedral，收到 %r"
                              % (raw.get("kind"),))
        size = self._SCAN_SIZES[kind]

        indices = raw.get("indices")
        if isinstance(indices, (str, bytes)) or not isinstance(indices, (list, tuple)) \
                or not indices:
            raise self._error("E_USAGE",
                              "options.indices 必须是原子序号数组（1 起算），收到 %r"
                              % (indices,))
        if len(indices) != size:
            raise self._error("E_USAGE", "kind=%s 需要 %d 个原子序号（1 起算），收到 %d 个"
                              % (kind, size, len(indices)))
        cleaned = []
        for item in indices:
            if isinstance(item, bool):
                raise self._error("E_USAGE",
                                  "options.indices 的元素必须是整数原子序号，收到 %r" % (item,))
            try:
                number = int(item)
            except (TypeError, ValueError):
                raise self._error("E_USAGE",
                                  "options.indices 的元素必须是整数原子序号，收到 %r"
                                  % (item,)) from None
            if number < 1:
                raise self._error("E_USAGE",
                                  "options.indices 的原子序号从 1 起算（与界面一致），收到 %d"
                                  % number)
            cleaned.append(number)
        if len(set(cleaned)) != len(cleaned):
            raise self._error("E_USAGE", "options.indices 里有重复原子：%r" % (list(cleaned),))

        points = raw.get("points")
        if isinstance(points, (str, bytes)) or not isinstance(points, (list, tuple)) \
                or not points:
            raise self._error("E_USAGE", "options.points 必须是目标值数组，收到 %r" % (points,))
        if len(points) > self.SCAN_MAX_POINTS:
            raise self._error("E_USAGE", "options.points 最多 %d 个点，收到 %d 个"
                              % (self.SCAN_MAX_POINTS, len(points)))
        values = []
        for item in points:
            if isinstance(item, bool):
                raise self._error("E_USAGE", "options.points 里有非数值：%r" % (item,))
            try:
                value = float(item)
            except (TypeError, ValueError):
                raise self._error("E_USAGE",
                                  "options.points 里有非数值：%r" % (item,)) from None
            if not math.isfinite(value):
                raise self._error("E_USAGE", "options.points 里有非有限数值：%r" % (item,))
            values.append(value)
        if kind == "bond" and any(value <= 0 for value in values):
            raise self._error("E_USAGE", "键长扫描的点必须 > 0 Å，收到 %r" % (values,))
        if kind == "angle" and any(not 0 < value < 180 for value in values):
            raise self._error("E_USAGE", "键角扫描的点必须 0 < 角度 < 180 度，收到 %r" % (values,))

        optimize = as_bool(raw.get("optimize"), True)
        try:
            maxsteps = int(raw.get("maxsteps", 50))
        except (TypeError, ValueError):
            raise self._error("E_USAGE", "options.maxsteps 必须是整数") from None
        if not 1 <= maxsteps <= 1000:
            raise self._error("E_USAGE", "options.maxsteps 应在 1..1000，收到 %r" % maxsteps)
        return kind, cleaned, values, optimize, maxsteps

    def _solvent_spec(self, value):
        """task.options["solvent"] -> job.json 的 solvent 段；None = 气相。"""
        if value is None or value == "":
            return None
        if isinstance(value, str):
            name = value.strip()
            return {"model": "IEF-PCM", "solvent": name} if name else None
        if not isinstance(value, dict):
            raise self._error("E_USAGE",
                              "options.solvent 必须是对象（{model, solvent, eps}）")
        try:
            model = solvent_mod.resolve_model(value.get("model") or "PCM")
        except ValueError as exc:
            raise self._error("E_USAGE",
                              "options.solvent.model 不合法：%s" % exc) from None
        solvent = str(value.get("solvent") or "").strip()
        eps = value.get("eps")
        if eps is not None:
            try:
                eps = float(eps)
            except (TypeError, ValueError):
                raise self._error("E_USAGE",
                                  "options.solvent.eps 不是数值：%r" % (eps,)) from None
            if not math.isfinite(eps) or eps < 1.0:
                raise self._error("E_USAGE",
                                  "options.solvent.eps 必须是 >=1 的有限数：%r" % (eps,))
        eps_optical = value.get("eps_optical")
        if eps_optical is not None:
            if model == "SMD":
                raise self._error("E_USAGE",
                                  "SMD 不支持 eps_optical：SMD 的 TD 响应只用 "
                                  "MNSOL 折射率，且这是另一套物理")
            try:
                eps_optical = float(eps_optical)
            except (TypeError, ValueError):
                raise self._error(
                    "E_USAGE",
                    "options.solvent.eps_optical 不是数值：%r" % (eps_optical,)) from None
            if not math.isfinite(eps_optical) or eps_optical < 1.0:
                raise self._error(
                    "E_USAGE",
                    "options.solvent.eps_optical 必须是 >=1 的有限数：%r"
                    % (eps_optical,))
            known_eps = eps
            if known_eps is None and solvent:
                found = solvent_mod.lookup(solvent)
                if found and found.get("eps") is not None:
                    known_eps = float(found["eps"])
            if known_eps is not None and eps_optical - known_eps > 1e-9:
                raise self._error(
                    "E_USAGE",
                    "options.solvent.eps_optical=%.4f 大于静态 eps=%.4f；"
                    "光学介电常数不应超过静态值" % (eps_optical, known_eps))
        if not solvent and eps is None:
            raise self._error("E_USAGE",
                              "options.solvent 只有 model，缺少 solvent 或 eps；"
                              "气相请直接不传 solvent")
        if model == "SMD" and not solvent:
            raise self._error("E_USAGE",
                              "SMD 需要 solvent 名称（MNSOL 描述符表按名称查），"
                              "不能只给 eps")
        # 主程序进程通常没装 PySCF，不能在这里（错误的解释器里）断定 SMD 不可用；
        # 只有当前进程确实能 import pyscf 时才做后端预检，否则交给 worker 权威判定。
        if model == "SMD" and solvent_mod.available() and not solvent_mod.smd_available():
            ok, reason = solvent_mod.smd_status()
            raise self._error(
                "E_USAGE",
                "SMD 不受支持：%s。当前后端缺少 libsolvent（ENABLE_SMD），"
                "SMD 不会降级成 IEF-PCM；请改用 model='IEF-PCM'" % reason)
        out = {"model": model}
        if solvent:
            out["solvent"] = solvent
        if eps is not None:
            out["eps"] = eps
        if eps_optical is not None:
            out["eps_optical"] = eps_optical
        return out

    def _effective_nproc(self, task):
        try:
            requested = int(task.resources.nproc or self.default_nproc)
        except (TypeError, ValueError):
            requested = self.default_nproc
        return max(1, min(requested, CPU_MAX_NPROC))

    @staticmethod
    def _error(code, message):
        from .base import EngineError
        return EngineError(message, code=code)

    # ---------------------------------------------------------------- run
    def run(self, prepared, on_progress=None):
        meta = prepared.meta
        task = prepared.task
        mode = str(meta.get("mode") or self.mode)
        started_at = utcnow()
        t0 = time.perf_counter()
        timeout_s = float(meta.get("timeout_s") or 0)
        label = "WSL GPU" if mode == "gpu" else _CPU_LABEL
        if meta.get("fallback_reason"):
            label += "（GPU 回退）"
        self._emit(on_progress, phase="run", fraction=0.0, message="启动 PySCF（%s）" % label)

        problem = self._launch_problem(meta, mode)
        if problem:
            timing = Timing(started_at=started_at, finished_at=utcnow(),
                            wall_s=time.perf_counter() - t0)
            return self._process_failure(prepared, "E_ENGINE_MISSING", problem, mode,
                                         timing, process={"phase": "launch"})

        if mode == "gpu":
            while not _GPU_LOCK.acquire(timeout=0.25):
                if prepared.cancel.is_set():
                    timing = Timing(started_at=started_at, finished_at=utcnow(),
                                    wall_s=time.perf_counter() - t0)
                    return self._process_failure(
                        prepared, "E_CANCELLED", "作业在等待 GPU 空闲时被取消",
                        mode, timing, process={"phase": "wait_gpu",
                                               "cancelled": True})
                if timeout_s > 0 and (time.perf_counter() - t0) > timeout_s:
                    timing = Timing(started_at=started_at, finished_at=utcnow(),
                                    wall_s=time.perf_counter() - t0)
                    return self._process_failure(
                        prepared, "E_TIMEOUT",
                        "作业超过 %d 秒超时（等待 GPU 空闲）" % timeout_s,
                        mode, timing, process={"phase": "wait_gpu",
                                               "timed_out": True,
                                               "timeout_s": timeout_s})
                self._emit(on_progress, phase="run", fraction=0.0,
                           message="等待 GPU 空闲（同一时刻只跑一个 PySCF 作业）")
            try:
                result = self._run_locked(prepared, on_progress, mode, started_at, t0,
                                          timeout_s)
            finally:
                _GPU_LOCK.release()
            if (meta.get("allow_cpu_fallback") and result.error
                    and "cpu_gpu_comparison" not in result.extra.get("acceptance", {})
                    and result.error.code in {"E_ENGINE_CRASH", "E_ENGINE_MISSING", "E_COMPUTE"}
                    and not prepared.cancelled()
                    and (not timeout_s or time.perf_counter() - t0 < timeout_s)):
                return self._retry_cpu(prepared, on_progress, result, started_at, t0, timeout_s)
            return result
        return self._run_locked(prepared, on_progress, mode, started_at, t0, timeout_s)

    def _retry_cpu(self, prepared, on_progress, gpu_result, started_at, t0, timeout_s):
        ready, _ = self._probe("cpu")
        if (not ready or prepared.cancelled()
                or (timeout_s and time.perf_counter() - t0 >= timeout_s)):
            return gpu_result
        reason = "%s: %s" % (gpu_result.error.code, gpu_result.error.message)
        gpu_run = prepared.abspath("run/gpu_attempt")
        retry_spec = prepared.abspath("input/job.cpu.json")
        log = None
        try:
            # Use the submitted coordinates even when task.molecule references a mutable file.
            with open(prepared.abspath(prepared.meta["spec"]), encoding="utf-8") as handle:
                spec = json.load(handle)
            spec["device"] = "cpu"
            with open(retry_spec, "x", encoding="utf-8") as handle:
                json.dump(spec, handle, ensure_ascii=False)
            os.makedirs(gpu_run)
            if gpu_result.log_path:
                log = os.path.join(gpu_run, "pyscf_console.log")
                shutil.copyfile(prepared.abspath(gpu_result.log_path), log)
            os.replace(prepared.output_dir, os.path.join(gpu_run, "output"))
            os.makedirs(prepared.output_dir)
        except (OSError, ValueError) as exc:
            gpu_result.extra["cpu_retry_error"] = str(exc)
            return gpu_result
        result_path = prepared.abspath(prepared.meta["result"])
        tmp = prepared.abspath("run/tmp")
        os.makedirs(tmp, exist_ok=True)
        env = dict(prepared.env, TMPDIR=tmp, TMP=tmp, TEMP=tmp)
        meta = dict(prepared.meta, mode="cpu", device="cpu", cwd="run", python=self.python,
                    spec=prepared.relpath(retry_spec), fallback_reason=reason)
        # GPU 尝试和 CPU 回退是同一个作业：沿用同一个句柄容器，取消仍然只命中它。
        meta["_handles"] = _job_handles(prepared.meta)
        cpu = PreparedJob(prepared.task, prepared.workdir, [self.python, self.worker,
                          retry_spec, result_path], env, meta, prepared.cancel)
        self._emit(on_progress, phase="run", message="GPU 作业失败，按显式设置改用 CPU：" + reason)
        result = self._run_locked(cpu, on_progress, "cpu", started_at, t0, timeout_s)
        result.extra["gpu_failure"] = {
            "code": gpu_result.error.code,
            "message": gpu_result.error.message,
            "detail": gpu_result.error.detail,
            "process": gpu_result.extra.get("acceptance", {}).get("process", {}),
        }
        if log:
            result.artifacts.append({"role": "log", "path": prepared.relpath(log)})
        return result

    def _launch_problem(self, meta, mode):
        if mode == "gpu":
            if not os.path.isfile(str(meta.get("wsl_exe") or "")):
                return "找不到 wsl.exe：%r" % meta.get("wsl_exe")
            if not os.path.isfile(self.worker):
                return "找不到 worker 脚本：%r" % self.worker
            return ""
        python = str(meta.get("python") or "")
        worker = str(meta.get("worker") or "")
        if not os.path.isfile(python) or not os.path.isfile(worker):
            return "PySCF 环境不完整：python=%r worker=%r" % (python, worker)
        return ""

    def _run_locked(self, prepared, on_progress, mode, started_at, t0, timeout_s):
        meta = prepared.meta
        task = prepared.task
        run_dir = prepared.run_dir
        os.makedirs(run_dir, exist_ok=True)
        result_path = prepared.abspath(meta.get("result", "output/result.json"))
        log_dir = os.path.join(run_dir, "logs")
        os.makedirs(log_dir, exist_ok=True)
        console_path = os.path.join(log_dir, "pyscf_console.log")
        cwd = prepared.abspath(meta.get("cwd") or "run")
        os.makedirs(cwd, exist_ok=True)
        log_rel = self._rel(console_path, prepared)

        # P0-7：作业目录可复用。上一次运行留下的 result.json 若不先删掉，
        # 本次进程崩溃/被杀时会被当成本次成功结果读回来。
        for stale in (result_path, result_path + ".part"):
            try:
                os.remove(stale)
            except FileNotFoundError:
                pass
            except OSError as exc:
                timing = Timing(started_at=started_at, finished_at=utcnow(),
                                wall_s=time.perf_counter() - t0)
                return self._process_failure(
                    prepared, "E_INTERNAL",
                    "无法清理上一次的 result.json：%s" % exc, mode, timing,
                    log_rel=log_rel, process={"phase": "cleanup"})

        console = open(console_path, "w", encoding="utf-8", errors="replace", newline="\n")
        if meta.get("fallback_reason"):
            console.write("# mode=%s（GPU 不可用：%s），已回退本机 CPU\n"
                          % (mode, meta["fallback_reason"]))
        console.flush()
        try:
            proc = subprocess.Popen(prepared.command, cwd=cwd, env=prepared.env,
                                    stdout=console, stderr=subprocess.STDOUT,
                                    encoding="utf-8", errors="replace")
        except OSError as exc:
            native_linux = mode == "cpu" and sys.platform.startswith("linux")
            if native_linux:
                # A failed launch may leave only an empty job-owned console.
                # Do not advertise it and mask the typed launch error.
                try:
                    written = os.fstat(console.fileno())
                    if written.st_size <= 0 or not os.path.samestat(
                            written, os.stat(console_path, follow_symlinks=False)):
                        log_rel = None
                except OSError:
                    log_rel = None
            try:
                console.close()
            except OSError:
                if not native_linux:
                    raise
                log_rel = None
            timing = Timing(started_at=started_at, finished_at=utcnow(),
                            wall_s=time.perf_counter() - t0)
            return self._process_failure(prepared, "E_ENGINE_MISSING",
                                         "启动 PySCF 失败：%s" % exc, mode, timing,
                                         log_rel=log_rel,
                                         process={"phase": "launch"})
        handles = _job_handles(meta)
        handles["proc"] = proc
        handles["meta"] = meta

        cancelled = False
        timed_out = False
        last_scan = 0.0
        with _worker_exit_wait(proc, mode == "cpu" and sys.platform.startswith("linux")) as wait_for_exit:
            while True:
                if prepared.cancel.is_set():
                    cancelled = True
                    _terminate_process(proc, meta)
                    break
                if timeout_s > 0 and (time.perf_counter() - t0) > timeout_s:
                    timed_out = True
                    _terminate_process(proc, meta)
                    break
                if proc.poll() is not None:
                    break
                now = time.perf_counter()
                if now - last_scan >= 0.8:
                    last_scan = now
                    step, fraction, message = self._scan_console(console_path, task.job_type,
                                                                 meta)
                    if message or fraction >= 0:
                        if message:
                            message = "%s（%.0fs）" % (message, now - t0)
                        self._emit(on_progress, phase="run", fraction=fraction, step=step,
                                   message=message)
                wait_for_exit(0.2)
        try:
            proc.wait(timeout=10)
        except Exception:
            pass
        # The launcher opens this console before the worker can emit a byte.
        # Record the adapter's observed cancellation, not fake worker output.
        # Keep the registry's nonempty-artifact check for every other outcome.
        if cancelled and proc.returncode is not None:
            try:
                if os.fstat(console.fileno()).st_size == 0:
                    console.write("# MolViz: 作业已取消；PySCF 进程退出前无输出。\n")
            except OSError:
                pass  # The registry will still check artifact integrity.
        try:
            console.close()
        except Exception:
            pass
        handles["proc"] = None
        handles["meta"] = None
        elapsed = time.perf_counter() - t0
        timing = Timing(started_at=started_at, finished_at=utcnow(), wall_s=elapsed)

        # This attempt owns the console opened with "w" above. Never read a log
        # supplied by the worker JSON, or a prior run after a failed launch.
        result = self._collect_worker_result(
            prepared, on_progress, mode, timing, result_path, console_path,
            returncode=proc.returncode, cancelled=cancelled, timed_out=timed_out,
            timeout_s=timeout_s)
        summary, messages = krylov_diagnostics(console_path)
        if summary:
            result.extra["krylov_diagnostics"] = summary
        if messages:
            result.extra.setdefault("warnings", []).extend(messages)
            result.extra["acceptance"].setdefault("warnings", []).extend(messages)
        return result

    def _collect_worker_result(self, prepared, on_progress, mode, timing,
                               result_path, console_path, *, returncode,
                               cancelled, timed_out, timeout_s):
        task = prepared.task
        log_rel = self._rel(console_path, prepared)
        if (cancelled or timed_out) and task.job_type in _REACTION_JOBS:
            code = "E_CANCELLED" if cancelled else "E_NOCONV"
            message = ("作业被取消（已终止 PySCF 进程）" if cancelled else
                       "作业超过 %g 秒超时，已终止 PySCF 进程" % timeout_s)
            try:
                with open(result_path, encoding="utf-8") as handle:
                    partial = json.load(handle)
            except (OSError, ValueError):
                partial = {}
            if not isinstance(partial, dict):
                partial = {}
            partial.update(ok=False, job_type=task.job_type, reason=message,
                           ts_converged=False, irc_complete=False,
                           error={"code": code, "message": message})
            return self._result_from_json(
                task, prepared, partial, result_path, timing, log_rel,
                mode, returncode=returncode)
        if cancelled:
            return self._process_failure(
                prepared, "E_CANCELLED", "作业被取消（已终止 PySCF 进程）",
                mode, timing, log_rel=log_rel,
                process={"phase": "run", "cancelled": True,
                         "returncode": returncode})
        if timed_out:
            message = "作业超过 %g 秒超时，已终止 PySCF 进程" % timeout_s
            return self._process_failure(
                prepared, ("E_USAGE" if _ccsd_method(task.method) == "CCSD(T)"
                           and prepared.meta.get("expected_ccsd_gradient") else "E_TIMEOUT"), message,
                mode, timing, log_rel=log_rel,
                process={"phase": "run", "timed_out": True,
                         "timeout_s": timeout_s, "returncode": returncode})
        if (returncode is None or not os.path.isfile(result_path)
                or (mode == "gpu" and (returncode < 0 or returncode >= 128))):
            process = {"phase": "run", "returncode": returncode}
            if returncode is not None and returncode < 0:
                process["signal"] = -returncode
            elif mode == "gpu" and returncode is not None and 128 < returncode <= 192:
                process["signal"] = returncode - 128
            tail = self._tail(console_path)
            if mode == "gpu" and "Wsl/E_ACCESSDENIED" in tail.replace(chr(0), ""):
                process.update(phase="wsl_launch", diagnostic_code="Wsl/E_ACCESSDENIED")
                return self._process_failure(
                    prepared, "E_ENGINE_MISSING", "WSL 启动被拒绝（Wsl/E_ACCESSDENIED）",
                    mode, timing, log_rel=log_rel, detail=tail, process=process)
            return self._process_failure(
                prepared, "E_ENGINE_CRASH",
                "PySCF 计算子进程异常退出（退出码 %s）" % returncode,
                mode, timing, log_rel=log_rel, detail=tail, process=process)
        try:
            with open(result_path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
        except Exception as exc:
            return self._process_failure(
                prepared, "E_INTERNAL", "读 result.json 失败：%s" % exc,
                mode, timing, log_rel=log_rel, detail=repr(exc),
                process={"phase": "read_result", "returncode": returncode})
        if not isinstance(data, dict):
            return self._process_failure(
                prepared, "E_INTERNAL", "result.json 顶层不是对象",
                mode, timing, log_rel=log_rel,
                process={"phase": "read_result", "returncode": returncode})

        self._emit(on_progress, phase="finalize", fraction=1.0, message="整理结果")
        return self._result_from_json(task, prepared, data, result_path, timing, log_rel,
                                      mode, returncode=returncode)

    def _process_failure(self, prepared, code, message, mode, timing,
                         log_rel=None, detail="", process=None):
        """进程级失败也带一份同构 acceptance，GUI/AI 不会遇到“有时没有摘要”。

        这类失败没有 result.json，reported 为 null、checks 为空是事实；
        但仍记录请求、阶段和进程状态，避免把“崩溃/取消”误当成“未验收”。
        """
        task = prepared.task
        try:
            expected = _expectations(prepared, task)
        except Exception:
            expected = {"job_type": str(getattr(task, "job_type", "") or ""),
                        "natoms": 0, "stages": [], "linear": None,
                        "modes": None, "modes_alt": None, "symbols": None}
        result = error_result(
            task, code, message, detail=detail, timing=timing, log_path=log_rel,
            converged=False if expected["job_type"] == "opt" else None,
            ts_converged=False if expected["job_type"] == "ts" else None,
            irc_complete=False if expected["job_type"] == "irc" else None)
        process_info = _json_safe(process or {})
        payload = {
            "acceptance_schema": "molviz.pyscf.acceptance",
            "acceptance_version": 1,
            "engine": "pyscf",
            "mode": mode,
            "outcome": "cancelled" if code == "E_CANCELLED" else "failed",
            "requested": {
                "job_type": expected["job_type"],
                "stages": list(expected["stages"]),
                "natoms": expected["natoms"],
                "modes": expected["modes"],
                "modes_alt": expected["modes_alt"],
            },
            "reported": {"job_type": None, "natoms": None},
            "checks": [],
            "process": process_info,
            "error": {"code": code, "message": _first_line(message, 300)},
        }
        try:
            json.dumps(payload, ensure_ascii=False, allow_nan=False)
        except (TypeError, ValueError) as exc:
            payload = {
                "acceptance_schema": "molviz.pyscf.acceptance",
                "acceptance_version": 1,
                "engine": "pyscf",
                "mode": mode,
                "outcome": "cancelled" if code == "E_CANCELLED" else "failed",
                "serialization_error": _first_line(str(exc), 200),
            }
        result.extra["acceptance"] = payload
        result.extra["device"] = mode
        result.extra["gpu_status"] = _json_safe(prepared.meta.get("gpu_status"))
        result.extra["fallback_reason"] = prepared.meta.get("fallback_reason")
        if prepared.meta.get("_scan_checkpoint"):
            checkpoint = prepared.abspath("output/scan_checkpoint.json")
            if os.path.isfile(checkpoint) and os.path.getsize(checkpoint) > 0:
                result.artifacts.append({"path": "output/scan_checkpoint.json", "role": "checkpoint"})
        return result

    @staticmethod
    def _validate_electronic_state(data, expected, acceptance):
        """验收 result.json 的 charge/mult，以及开壳层必须自证的自旋字段。

        返回 None 或 (错误码, 消息)；不改 result。中性闭壳层的旧 worker 结果
        没有 charge/mult，按兼容放行（回归测试里的历史 fixture 依赖这一点）。
        """
        exp_charge = int(expected.get("charge") or 0)
        exp_mult = int(expected.get("mult") or 1)

        def strict_field(key):
            if key not in data:
                return None, None, True
            value, problem = _strict_int(data.get(key), key)
            if problem:
                return None, "%s 字段不合法：%s" % (key, problem), False
            if value is None:
                return None, "%s 字段是 null，不是整数" % key, False
            return value, None, False

        charge, charge_problem, missing_charge = strict_field("charge")
        mult, mult_problem, missing_mult = strict_field("mult")
        if charge_problem:
            return ("E_COMPUTE", charge_problem)
        if mult_problem:
            return ("E_COMPUTE", mult_problem)
        if missing_charge or missing_mult:
            if exp_charge == 0 and exp_mult == 1 and missing_charge and missing_mult:
                acceptance["electronic_state_legacy"] = True
                return None
            return ("E_INTERNAL", "result.json 缺少 charge/mult，无法确认电子态")
        if charge != exp_charge:
            return ("E_COMPUTE",
                    "结果自报 charge=%d，与请求的 %d 不符" % (charge, exp_charge))
        if mult != exp_mult:
            return ("E_COMPUTE",
                    "结果自报 mult=%d，与请求的 %d 不符" % (mult, exp_mult))
        acceptance["reported_electronic_state"] = {"charge": charge, "mult": mult}
        acceptance["electronic_state_match"] = True

        if "spin" in data:
            spin, spin_problem = _strict_int(data.get("spin"), "spin", minimum=0)
            if spin_problem:
                return ("E_COMPUTE", "spin 字段不合法：%s" % spin_problem)
            if spin is None:
                return ("E_COMPUTE", "spin 字段是 null，不是整数")
        else:
            spin = None

        if exp_mult > 1:
            if spin is None:
                return ("E_COMPUTE", "开壳层结果缺少 spin 字段，无法确认自旋多重度")
            wanted = exp_mult - 1
            if spin != wanted:
                return ("E_COMPUTE",
                        "结果自报 spin=%d，与多重度 %d 要求的 %d 不符"
                        % (spin, exp_mult, wanted))
            method = data.get("scf_method")
            if not isinstance(method, str) or method.strip().upper() not in ("UHF", "UKS"):
                return ("E_COMPUTE",
                        "开壳层结果缺少有效的 scf_method（UHF/UKS），收到 %r"
                        % (method,))
            square = data.get("spin_square")
            if isinstance(square, bool) or not isinstance(square, (int, float)):
                return ("E_COMPUTE",
                        "开壳层结果的 spin_square 不是数值：%r" % (square,))
            square = float(square)
            if not math.isfinite(square):
                return ("E_COMPUTE",
                        "开壳层结果的 spin_square 不是有限数值：%r" % (square,))
            acceptance["reported_spin"] = spin
            acceptance["reported_spin_square"] = square
        elif spin is not None and spin != 0:
            return ("E_COMPUTE",
                    "闭壳层结果自报 spin=%d，应为 0（体系不是开壳层）" % spin)
        return None

    @staticmethod
    def _validate_solvent_state(data, task, acceptance, prepared_solvent=...):
        """溶剂闭环验收：请求了溶剂就必须证明真的用上了，不能悄悄按气相发布。

        这是“不许警告后按气相算”的最后一道闸。worker 现在总会写
        solvent_state（气相也写 applied=false），因此：
        - 没请求溶剂却自报 applied=true：产物归属不对；
        - 请求了溶剂却没有 solvent_state / applied=false：疑似静默退回气相。
        td 还要求 equilibrium 与请求一致；非平衡必须给出光学介电常数，
        否则发布的激发能是拿静态介电常数算的，物理含义不对。
        """
        options = getattr(task, "options", None) or {}
        wanted = options.get("solvent") if prepared_solvent is ... else prepared_solvent
        if isinstance(wanted, str):
            wanted = {"model": "IEF-PCM", "solvent": wanted.strip()} if wanted.strip() else None
        state = data.get("solvent_state")
        if not wanted:
            if isinstance(state, dict) and state.get("applied") is True:
                return ("E_COMPUTE",
                        "任务没请求溶剂，结果却自报 solvent_state.applied=true")
            return None
        if not isinstance(state, dict):
            return ("E_COMPUTE",
                    "任务请求了溶剂，但 result.json 没有 solvent_state；"
                    "无法确认溶剂化真的生效，拒绝发布")
        if state.get("applied") is not True:
            return ("E_COMPUTE",
                    "任务请求了溶剂，但结果自报 solvent_state.applied=false；"
                    "疑似静默退回气相，拒绝发布")
        model = state.get("model")
        if not isinstance(model, str) or not model.strip():
            return ("E_COMPUTE",
                    "solvent_state.model 缺失或不是字符串：%r" % (model,))
        eps = _finite_number(state.get("eps"))
        if eps is None or eps < 1.0:
            return ("E_COMPUTE",
                    "solvent_state.eps 必须是 >=1 的有限数值：%r"
                    % (state.get("eps"),))
        label = state.get("label")
        if not isinstance(label, str) or not label.strip():
            return ("E_COMPUTE",
                    "solvent_state.label 缺失，无法向界面说明溶剂模型")
        job_type = str(getattr(task, "job_type", "") or "").strip().lower()
        reported = {"model": model, "eps": eps,
                    "solvent": state.get("solvent"),
                    "solvent_key": state.get("solvent_key"),
                    "equilibrium": state.get("equilibrium")}
        # Compare the intended model, not the source document's Gaussian route.
        # This validates the worker's record, not its underlying physical solver.
        want_model = solvent_mod.resolve_model(wanted.get("model") or "PCM")
        try:
            got_model = solvent_mod.resolve_model(model)
        except ValueError:
            got_model = None
        solvent_name = wanted.get("solvent")
        name_key = solvent_mod.normalize(solvent_name) if isinstance(solvent_name, str) else None
        found_keys = {
            solvent_mod.normalize(val) for val in (state.get("solvent"), state.get("solvent_key"))
            if isinstance(val, str) and val.strip()
        } - {None}
        wanted_eps = wanted.get("eps")
        eps_origin = "explicit" if wanted_eps is not None else None
        if wanted_eps is None and name_key is not None and want_model != "SMD":
            wanted_eps = solvent_mod.lookup(name_key)["eps"]
            eps_origin = "solvent_table"
        expected = {"model": want_model, "solvent": solvent_name, "solvent_key": name_key,
                    "eps": wanted_eps, "eps_source": eps_origin}
        acceptance["expected_solvent"] = expected
        acceptance["reported_solvent"] = reported

        def conflict(field):
            acceptance["solvent_model_conflict"] = field
            return ("E_COMPUTE", "结果的溶剂模型与已准备的任务不一致：%s；拒绝发布数值结果" % field)

        if got_model != want_model:
            return conflict("model")
        if name_key is not None and found_keys and found_keys != {name_key}:
            return conflict("solvent")
        if wanted_eps is not None and not math.isclose(
                float(wanted_eps), eps, rel_tol=0, abs_tol=1e-9):
            return conflict("eps")
        if job_type == "td":
            wanted_raw = options.get("solvent_equilibrium")
            wanted_equilibrium = False if wanted_raw is None else bool(wanted_raw)
            got = state.get("equilibrium")
            if not isinstance(got, bool) or got != wanted_equilibrium:
                return ("E_COMPUTE",
                        "solvent_state.equilibrium=%r，与请求的 %r 不一致"
                        % (got, wanted_equilibrium))
            if not wanted_equilibrium:
                optical = _finite_number(state.get("eps_optical"))
                if optical is None or optical < 1.0:
                    return ("E_COMPUTE",
                            "非平衡 TD 结果的 solvent_state.eps_optical "
                            "不是 >=1 的有限数值：%r"
                            % (state.get("eps_optical"),))
                if state.get("td_response") != "non-equilibrium":
                    return ("E_COMPUTE",
                            "非平衡 TD 结果的 td_response=%r，应为 "
                            "'non-equilibrium'" % (state.get("td_response"),))
                reported["eps_optical"] = optical
                explicit_optical = wanted.get("eps_optical")
                if explicit_optical is not None:
                    expected["eps_optical"] = explicit_optical
                    if not math.isclose(float(explicit_optical), optical, rel_tol=0, abs_tol=1e-9):
                        return conflict("eps_optical")
        acceptance["solvent_applied"] = True
        return None

    # ---------------------------------------------------------------- 结果翻译
    def _result_from_json(self, task, prepared, data, result_path, timing, log_rel, mode,
                          returncode=None):
        """P1-6：按 prepare 记录的期望验收产物，不再相信结果自报的类型/布尔/阶段。

        验收顺序：returncode+ok 相容性 -> 期望 job_type/原子数 -> 能量/SCF ->
        各阶段必须产物（opt/freq/td/orb/scan）-> 频率个数 -> 收敛结论。
        任何一项不成立都只发布失败结果，不发布部分产物。
        """
        from .. import rhf_opt_freq as split_rhf
        split_checkpoint = prepared.meta.get("split_rhf_checkpoint") is True
        split_binding = prepared.meta.get("_split_rhf_payload")
        split_spec = prepared.meta.get("_split_rhf_input")
        split = split_rhf.selected(split_spec["options"]) if split_spec else None
        expected = _expectations(prepared, task)
        expected_type = expected["job_type"]
        expected_stages = list(expected["stages"])
        expected_natoms = int(expected["natoms"] or 0)
        expected_modes = expected["modes"]
        modes_alt = expected["modes_alt"]
        td_mult = prepared.meta.get("expected_td_mult", getattr(task.molecule, "mult", 1))
        td_nstates = prepared.meta.get("expected_td_nstates")
        ir_checked=None
        shared_ir_checked=None
        expected_hessian_solver = prepared.meta.get("expected_hessian_solver")
        hessian_solver = None
        ct_late_verified = None
        expected_pcm = prepared.meta.get("expected_pcm_fixed_cavity")
        pcm_verified = None
        expected_all_raman = prepared.meta.get("expected_all_raman")
        all_raman_verified = None
        expected_isotope = prepared.meta.get("expected_isotope_frequency")
        isotope_verified = None
        expected_relaxed_td_dipole = prepared.meta.get("expected_relaxed_td_dipole")
        relaxed_td_dipole = None
        expected_td_analytic_gradient = prepared.meta.get("expected_td_analytic_gradient")
        native_td_gradient = None
        grid_model = prepared.meta.get("_scan_grid_model")
        verified_grid = None

        acceptance = {
            "acceptance_schema": "molviz.pyscf.acceptance",
            "acceptance_version": 1,
            "engine": "pyscf",
            "mode": mode,
            "outcome": None,
            "requested_job_type": expected_type,
            "requested_stages": expected_stages,
            "expected_natoms": expected_natoms,
            "requested": {
                "job_type": expected_type,
                "stages": list(expected_stages),
                "natoms": expected_natoms,
                "modes": expected_modes,
                "modes_alt": modes_alt,
            },
            "reported": {"job_type": None, "natoms": None},
            "checks": [],
        }
        if expected_modes is not None:
            acceptance["expected_modes"] = expected_modes
        if modes_alt is not None:
            acceptance["expected_modes_alt"] = modes_alt
        if returncode is not None:
            acceptance["returncode"] = int(returncode)
        acceptance["expected_electronic_state"] = {"charge": expected["charge"],
                                                   "mult": expected["mult"]}
        warnings = []
        checks = []
        reported_natoms = None

        reported_raw = data.get("job_type")
        reported = None
        if reported_raw is not None:
            reported = str(reported_raw).strip().lower()
            acceptance["reported_job_type"] = reported

        energy = data.get("energy")
        try:
            energy = float(energy) if energy is not None else None
        except (TypeError, ValueError):
            energy = None
        if energy is not None and not math.isfinite(energy):
            energy = None

        geometry = self._geometry_from_files(prepared, data)
        frequencies = _number_list(data.get("frequencies"))
        # 旧 worker 可能没有 imaginary 字段；只有缺字段时才回退。
        # 如果 worker 明确给了空列表，说明阈值过滤后没有虚频，不能再用
        # “任何负值”重新填满（否则 -0.5 cm^-1 的数值噪声会被当成虚频）。
        if "imaginary" in data:
            imaginary = _number_list(data.get("imaginary"))
        else:
            imaginary = [value for value in frequencies if value < -1.0]
        thermo = self._clean_thermo(data.get("thermo"))
        try:
            opt_steps = max(0, int(data.get("opt_steps") or 0))
        except (TypeError, ValueError):
            opt_steps = 0
        label = str(data.get("energy_label") or "%s/%s"
                    % (str(task.method or "B3LYP").upper(), task.basis or ""))

        artifacts = [{"path": log_rel, "role": "log"}]
        if expected_type not in _REACTION_JOBS or os.path.isfile(result_path):
            artifacts.append({"path": self._rel(result_path, prepared), "role": "result"})
        if expected_type in _REACTION_JOBS or (expected_type == "scan" and prepared.meta.get("_scan_checkpoint")):
            name = "scan_checkpoint.json" if expected_type == "scan" else "reaction_checkpoint.json"
            checkpoint = os.path.join(os.path.dirname(result_path), name)
            if os.path.isfile(checkpoint):
                artifacts.append({"path": self._rel(checkpoint, prepared), "role": "checkpoint"})
        if geometry.get("final"):
            artifacts.append({"path": geometry["final"], "role": "geometry"})
        if geometry.get("trajectory"):
            artifacts.append({"path": geometry["trajectory"], "role": "trajectory"})

        # 区分“字段缺失”和“字段存在但为 null”：前者是旧协议缺口（E_INTERNAL），
        # 后者是明确的坏值（E_COMPUTE），不能悄悄当成没给。
        scf_present = ("scf_converged" in data) or ("converged" in data)
        if "scf_converged" in data:
            scf_raw = data.get("scf_converged")
        else:
            scf_raw = data.get("converged")      # 兼容旧 worker 的字段名
        scf_conv, scf_problem = (None, None)
        if scf_raw is not None:
            scf_conv, scf_problem = _strict_bool(scf_raw, "scf_converged")
        # 失败作业通常没有 scf 信息，别在 extra 里谎报 true；只有确认过的布尔才发布。
        extra_scf = scf_conv
        scan = data.get("scan") if isinstance(data.get("scan"), dict) else None
        angular_targets = None
        target_problem = None
        submitted = prepared.meta.get("_scan_angular_targets")
        if mode == "cpu" and expected_type == "scan" and submitted is not None:
            from ..scan import _matches_angular_target, _normalise_points
            scan_kind = prepared.meta["scan_kind"]
            angular_targets = _normalise_points(submitted, scan_kind)
            if "scan" in data:
                rows = scan.get("points") if scan is not None else None
                if not isinstance(rows, list) or len(rows) > len(angular_targets):
                    target_problem = "松弛角度扫描返回的点数组不符合任务"
                elif (data.get("ok") is True and data.get("scan_converged") is True
                        and len(rows) != len(angular_targets)):
                    target_problem = "松弛角度扫描声称已完成，但返回的点数与任务不符"
                else:
                    for index, row in enumerate(rows):
                        expected_target = angular_targets[index]
                        if (not isinstance(row, dict) or not _matches_angular_target(
                                scan_kind, expected_target, row.get("target"))):
                            target_problem = (
                                "松弛角度扫描第 %d 个点的 target 不符合请求的 %.10g 度"
                                % (index + 1, expected_target))
                            break

        common = dict(energy=energy, energy_label=label, frequencies=frequencies,
                      imaginary=imaginary, opt_steps=opt_steps, geometry=geometry,
                      artifacts=artifacts, thermo=thermo, timing=timing, log_path=log_rel)
        fallback_reason = str(prepared.meta.get("fallback_reason") or "")

        def finish(result):
            if expected_type in _REACTION_JOBS:
                result.extra.update({name: _json_safe(data[name]) for name in qst.FIELDS if name in data})
                order = data.get("saddle_order")
                if type(order) is int and order >= 0:
                    result.saddle_order = order
                if isinstance(data.get("imaginary_frequencies"), list):
                    result.imaginary_frequencies = _number_list(data["imaginary_frequencies"])
                count = data.get("restart_count")
                if type(count) is int and count >= 0:
                    result.restart_count = count
                if expected_type == "ts":
                    result.ts_converged = result.ok
                    tried = data.get("ts_guesses_tried")
                    if type(tried) is int and tried >= 0:
                        result.ts_guesses_tried = tried
                    if isinstance(data.get("ts_selected_guess"), str):
                        result.ts_selected_guess = data["ts_selected_guess"]
                    if isinstance(data.get("ts_guesses"), list):
                        result.ts_guesses = _json_safe(data["ts_guesses"])
                else:
                    result.irc_complete = result.ok
                    for name in ("irc_path", "irc_endpoints"):
                        if isinstance(data.get(name), dict):
                            setattr(result, name, _json_safe(data[name]))
                    if isinstance(data.get("reason"), str):
                        result.extra["irc_reason"] = data["reason"]
            acceptance["outcome"] = "ok" if result.ok else "failed"
            acceptance["requested"] = {
                "job_type": expected_type,
                "stages": list(expected_stages),
                "natoms": expected_natoms,
                "modes": expected_modes,
                "modes_alt": modes_alt,
                "charge": expected["charge"],
                "mult": expected["mult"],
            }
            acceptance["reported"] = {"job_type": reported,
                                      "natoms": reported_natoms}
            if result.ok and split and split.opt_check in checks:
                result.extra[split.opt] = _json_safe(data[split.opt])
            if result.ok and split and split.freq_check in checks:
                result.extra[split.match] = _json_safe(data[split.match])
            acceptance["checks"] = list(checks)
            self._attach_extras(result, data, mode, fallback_reason, extra_scf,
                                prepared, imaginary,
                                publish_td=result.ok or not ("td" in expected_stages and td_mult > 1))
            if target_problem:
                # Keep the raw worker result/log, not a public curve/minimum for a different scan.
                result.extra.pop("scan", None)
                result.energy = None
                result.geometry = {"final": None, "trajectory": None}
                result.artifacts = [entry for entry in result.artifacts
                                    if entry["role"] not in ("geometry", "trajectory")]
                acceptance["scan_target_problem"] = target_problem
            if (result.ok and result.frequencies and mode == "cpu"
                    and prepared.meta.get("requested_device") == "cpu" and not fallback_reason
                    and expected_stages in (["freq"], ["opt", "freq"]) and data.get("modes_file")):
                from .. import mode_integrity

                try:
                    if not result.extra.get("modes_path"):
                        raise mode_integrity.ModeIntegrityError("No readable declared mode file")
                    acceptance["modes_integrity"] = mode_integrity.record(
                        prepared.workdir, data["modes_file"], expected_natoms, len(result.frequencies))
                except mode_integrity.ModeIntegrityError:
                    result.extra.pop("modes_path", None)
                    notice = "无法记录本次振动动画文件的完整性；频率结果保留，动画不可用。"
                    warnings.append(notice)
                    result.extra.setdefault("warnings", []).append(notice)
            if grid_model is not None:
                result.extra.pop("scan", None)
                if result.ok and verified_grid is not None:
                    result.extra["scan_grid"] = _json_safe(verified_grid)
                else:
                    result.extra.pop("scan_grid", None)
                    result.energy = None
                    result.geometry = {"final": None, "trajectory": None}
                    result.artifacts = [entry for entry in result.artifacts
                                        if entry["role"] not in ("geometry", "trajectory")]
            if prepared.meta.get("_scan_checkpoint") and not result.ok:
                result.extra.pop("scan", None)
                result.energy = None
                result.geometry = {"final": None, "trajectory": None}
                result.artifacts = [entry for entry in result.artifacts
                                    if entry["role"] not in ("geometry", "trajectory")]
                if result.state == "cancelled":
                    acceptance["outcome"] = "cancelled"
            if expected_type == "tdopt" and not result.ok:
                result.energy = None
                result.geometry = {"final": None, "trajectory": None}
                result.artifacts = [entry for entry in result.artifacts
                                    if entry["role"] not in ("geometry", "trajectory")]
            if casscf_sp.requested(task.method):
                if result.ok and "casscf_verified" in checks:
                    result.extra["casscf"] = _json_safe(data["casscf"])
                if not result.ok:
                    result.energy = None
            if sa_casscf.requested(task.method):
                if result.ok and "sa_casscf_verified" in checks:
                    result.extra["sa_casscf"] = _json_safe(sa_receipt)
                elif not result.ok:
                    result.energy = None
            if eom_ee.requested(task.method):
                if result.ok and "eom_ee_verified" in checks:
                    result.extra["eom_ee"] = _json_safe(receipt)
                    if "eom_bond_derivative_verified" in checks:
                        result.extra[eom_bond_derivative.FIELD]=_json_safe(eom_bond_proof)
                if not result.ok:
                    result.energy = None
                    result.extra.pop("excitations", None)
                    result.extra.pop("td_all_excitations", None)
            if uccsdt_gradient.requested(task.method):
                if result.ok and "uccsdt_gradient_verified" in checks:
                    result.extra[uccsdt_gradient.FIELD]=_json_safe(uccsdt_proof)
                    for name in ("gradient","gradient_method","gradient_units"):
                        result.extra[name]=_json_safe(data[name])
                else:
                    result.energy=None
                    for name in (uccsdt_gradient.FIELD,"gradient","gradient_method","gradient_units"):
                        result.extra.pop(name,None)
            if result.ok and "polarizability_verified" in checks:
                result.extra["polarizability"] = _json_safe(alpha)
            if result.ok and "hyperpolarizability_tensor_verified" in checks:
                result.extra[static_beta_tensor.KEY]=_json_safe(full_beta_value)
            if result.ok and "diagonal_hyperpolarizability_verified" in checks:
                result.extra["hyperpolarizability"] = _json_safe(beta)
            if result.ok and "tdopt_dense_anchor_verified" in checks:
                result.extra["endpoint_minimum_status"] = data["endpoint_minimum_status"]
                if "vertical_emission_verified" in checks:
                    emission_line["endpoint_minimum_status"] = data["endpoint_minimum_status"]
                if prepared.meta.get("expected_tdopt_positive_curvature") is True:
                    from .. import tdopt_curvature
                    result.extra[tdopt_curvature.FIELD] = _json_safe(data[tdopt_curvature.FIELD])
                if prepared.meta.get("expected_tdopt_endpoint_harmonic") is True:
                    from .. import tdopt_harmonic
                    result.extra[tdopt_harmonic.FIELD] = _json_safe(endpoint_harmonic)
                if prepared.meta.get("expected_tdopt_harmonic_00") is True:
                    from .. import tdopt_harmonic_00
                    if tdopt_harmonic_00.CHECK in checks:
                        result.extra[tdopt_harmonic_00.FIELD] = _json_safe(harmonic_00)
                if prepared.meta.get("expected_tdopt_fc_progression") is True:
                    from .. import tdopt_fc_progression
                    if tdopt_fc_progression.CHECK in checks:
                        result.extra[tdopt_fc_progression.FIELD] = _json_safe(fc_progression)
            if result.ok and "tdopt_linked_polyatomic_condon_verified" in checks:
                from .. import tdopt_polyatomic_fc
                result.extra[tdopt_polyatomic_fc.FIELD] = _json_safe(linked_poly_fc)
            if result.ok and "vertical_emission_verified" in checks:
                result.extra["vertical_emission_line"] = _json_safe(emission_line)
            if result.ok and hessian_solver is not None:
                result.extra["hessian_solver"] = hessian_solver
            if result.ok and isotope_verified is not None:
                result.extra[isotope_harmonics.FIELD] = _json_safe(isotope_verified)
            if result.ok and all_raman_verified is not None:
                result.extra[raman_all_modes.FIELD] = _json_safe(all_raman_verified)
            if result.ok and "static_raman_verified" in checks:
                result.extra["raman"] = _json_safe(raman)
            if result.ok and ir_checked is not None and rhf_analytic_ir.CHECK in checks:
                result.extra[rhf_analytic_ir.RECEIPT]=_json_safe(ir_checked)
            if result.ok and shared_ir_checked is not None and shared_numeric_ir.CHECK in checks:
                result.extra[shared_numeric_ir.RECEIPT]=_json_safe(shared_ir_checked)
            if result.ok and split_rhf.b3lyp_linked_ir.CHECK in checks:
                k = split_rhf.b3lyp_linked_ir.FIELD
                result.extra[k] = _json_safe(data[k])
            if result.ok and "raman_depolarization_verified" in checks:
                result.extra["raman_depolarization"] = _json_safe(depolarization)
            if result.ok and expected_type == "tdopt":
                for field in ("tdopt_converged", "td_state", "td_solver",
                              "td_excitation_energy_ev", "td_oscillator_strength",
                              "td_final_excitation_energy_ev", "td_final_oscillator_strength",
                              "td_gradient_max", "td_opt_steps", "td_state_consistent",
                              "td_trajectory", "scf_energy"):
                    result.extra[field] = _json_safe(data[field])
            payload = {}
            for key, value in acceptance.items():
                # 结构键即使为空也保留：失败结果也必须是同构的 acceptance。
                if (key in ("requested", "reported", "checks")
                        or (value is not None and value != [] and value != {})):
                    payload[key] = value
            if warnings:
                payload["warnings"] = list(warnings)
            payload = _json_safe(payload)
            try:
                json.dumps(payload, ensure_ascii=False, allow_nan=False)
            except (TypeError, ValueError) as exc:
                # 兜底：验收摘要本身绝不能让整个结果不可序列化。
                payload = {
                    "acceptance_schema": "molviz.pyscf.acceptance",
                    "acceptance_version": 1,
                    "engine": "pyscf",
                    "mode": mode,
                    "outcome": "ok" if result.ok else "failed",
                    "serialization_error": _first_line(str(exc), 200),
                }
            if (expected_type == "opt" and str(task.method or "").strip().upper() in _MP2_METHODS
                    and data.get("opt_converged") is False):
                result.extra["opt_converged"] = False
            if (task.options or {}).get(ccsd_t_alpha.OPTION) is True:
                if result.ok and "ccsd_t_polarizability_verified" in checks:
                    result.extra["ccsd_t_polarizability"] = _json_safe(ct_alpha_verified)
                    if ct_late_verified is not None and rccsd_late_diis.CHECK in checks:
                        result.extra[rccsd_late_diis.RECEIPT]=_json_safe(ct_late_verified)
                elif not result.ok:
                    result.energy=None
            if _ccsd_method(task.method) in _CCSD_METHODS:
                if result.ok:
                    result.extra.update({key: _json_safe(data[key])
                                         for key in CCSD_RESULT_FIELDS if key in data
                                         and (key != "ccsd_stopping_controls"
                                              or prepared.meta.get("expected_ccsd_stopping"))})
                elif expected_type == "opt":
                    result.extra["opt_converged"] = False
            if result.ok and native_td_gradient is not None:
                result.extra[td_analytic_gradient.FIELD] = _json_safe(native_td_gradient)
            if result.ok and relaxed_td_dipole is not None:
                result.extra[td_relaxed_dipole.FIELD] = _json_safe(relaxed_td_dipole)
            if result.ok and pcm_verified is not None:
                result.extra[pcm_fixed_cavity.FIELD] = _json_safe(pcm_verified)
            if not result.ok and (prepared.meta.get("expected_analytic_ir_geometry") is not None
                    or rhf_analytic_ir.OPTION in (task.options or {}) or rhf_analytic_ir.RECEIPT in data
                    or shared_numeric_ir.RECEIPT in data or split_rhf.b3lyp_linked_ir.FIELD in data
                    or split_rhf.b3lyp_linked_ir.selected(task.options or {})):
                # Diagnostic native logs remain; an unaccepted quantum result does not.
                result.energy=None
                result.frequencies=[]
                result.imaginary=[]
                result.imaginary_frequencies=[]
                result.thermo={}
                result.geometry={"final":None,"trajectory":None}
                result.artifacts=[entry for entry in result.artifacts if entry["role"]=="log"]
                for key in (rhf_analytic_ir.RECEIPT,shared_numeric_ir.RECEIPT,
                            "ir_frequencies","ir_intensities","ir_status","ir_reason",
                            "ir_model","ir_method","ir_units","modes_path","modes_count","hessian","hessian_kind",
                            "freq_model","thermo_valid","thermo_reason","stationary_point","ir_solver",
                            "gradient_max","gradient_rms","gradient_ok","gradient_units","geometry_source",
                            "curvature","n_imaginary","stationarity_gradient","frequency_seconds"):
                    result.extra.pop(key,None)
                if isinstance(payload.get("checks"),list):
                    payload["checks"]=[tag for tag in payload["checks"] if tag not in (rhf_analytic_ir.CHECK,shared_numeric_ir.CHECK)]
            result.extra["acceptance"] = payload
            return result

        def failed(code, message, detail=""):
            if (prepared.meta.get("expected_ccsd_t_ecp") is not None or expected_pcm is not None
                    or expected_relaxed_td_dipole is not None or expected_td_analytic_gradient is not None):
                common.update(energy=None)
            # E_RESOURCE is an engine-specific error with the standard failure exit code.
            result = error_result(task, "E_COMPUTE" if code == "E_RESOURCE" else code,
                                  message, detail=detail,
                                  converged=False if expected_type == "opt" else None,
                                  **common)
            if code == "E_RESOURCE":
                result.error.code = code
            return finish(result)

        # ---- 1) JSON ok 与进程退出码必须相容 ----
        ok_flag, ok_problem = _strict_bool(data.get("ok"), "result.ok")
        if ok_problem:
            return failed("E_COMPUTE", "result.json 的 ok 字段不合法：%s" % ok_problem)
        if ok_flag is None:
            return failed("E_COMPUTE", "result.json 缺少 ok 字段，无法确认计算成功")
        if ok_flag and returncode is not None and int(returncode) != 0:
            conflict = "result.json 自报 ok=true，但引擎进程退出码=%s" % returncode
            acceptance["returncode_conflict"] = conflict
            return failed("E_COMPUTE", "产物自相矛盾：%s（拒绝发布）" % conflict,
                          detail="worker 退出码非 0 时，result.json 里的 ok=true 不可信")
        if not ok_flag and returncode is not None and int(returncode) == 0:
            acceptance["returncode_conflict"] = (
                "result.json 自报 ok=false，但引擎进程退出码=0（仍按失败处理）")

        checks.append("process_returncode")
        actual_device = data.get("device", "cpu" if mode == "cpu" else None)
        if ok_flag and actual_device != mode:
            return failed("E_COMPUTE", "worker 缺少匹配的实际设备证据")
        if ok_flag and mode == "gpu" and "freq" in expected_stages:
            hessian = data.get("hessian")
            if (not isinstance(hessian, dict) or hessian.get("device") != "gpu"
                    or data.get("hessian_kind") not in ("analytic_gpu", "numeric_gpu")):
                return failed("E_COMPUTE", "GPU Hessian 缺少匹配的设备或算法证据")
            requested = prepared.meta.get("expected_gpu_hessian")
            if requested and data["hessian_kind"] != requested + "_gpu":
                return failed("E_COMPUTE", "GPU Hessian 未完成请求的算法")
        if target_problem:
            return failed("E_COMPUTE", target_problem)
        if not ok_flag:
            err = data.get("error") if isinstance(data.get("error"), dict) else {}
            code = str(err.get("code") or "E_COMPUTE")
            if code not in protocol.ERROR_CODES and not (code == "E_RESOURCE" and mode == "gpu"):
                code = "E_COMPUTE"
            message = str(err.get("message") or "PySCF 计算失败")
            return failed(code, message, detail=str(err.get("detail") or "")[-4000:])

        if "scf_converged" in data and "converged" in data:
            scf_new, _ = _strict_bool(data.get("scf_converged"), "scf_converged")
            scf_old, _ = _strict_bool(data.get("converged"), "converged")
            if (scf_new is not None and scf_old is not None
                    and scf_new != scf_old):
                return failed("E_COMPUTE",
                              "scf_converged=%r 与旧字段 converged=%r 矛盾"
                              % (scf_new, scf_old))

        # ---- 2) 结果归属：自报 job_type / 原子数必须与本次请求一致 ----
        if reported is None:
            warnings.append("result.json 未声明 job_type，按请求 %r 验收" % expected_type)
        elif not reported:
            return failed("E_COMPUTE", "result.json 的 job_type 是空字符串")
        elif reported not in _JOB_TYPES:
            return failed("E_COMPUTE", "result.json 自报 job_type=%r，不是已知任务类型"
                                      % (reported_raw,))
        elif reported != expected_type:
            return failed("E_COMPUTE",
                          "结果自报 job_type=%r，与请求的 %r 不符（产物归属不对）"
                          % (reported, expected_type))
        else:
            acceptance["job_type_match"] = True
        checks.append("reported_job_type")

        reported_natm = data.get("natm")
        if reported_natm is None:
            if expected_natoms:
                warnings.append("result.json 未声明 natm，按请求的 %d 个原子验收"
                                % expected_natoms)
        else:
            try:
                if isinstance(reported_natm, bool):
                    raise ValueError
                natm_number = float(reported_natm)
                if not natm_number.is_integer():
                    raise ValueError
                natm = int(natm_number)
            except (TypeError, ValueError):
                return failed("E_COMPUTE",
                              "result.json 的 natm 不是整数：%r" % (reported_natm,))
            if expected_natoms and natm != expected_natoms:
                return failed("E_COMPUTE", "结果声明 natm=%d，与请求分子 %d 个原子不符"
                                          % (natm, expected_natoms))
            acceptance["natoms_match"] = True
            reported_natoms = natm
        checks.append("reported_natoms")

        # ---- 3) 必须产物：SCF 字段 / 能量 ----
        if not scf_present:
            return failed("E_INTERNAL",
                          "result.json 缺少 scf_converged 字段，无法确认 SCF 是否收敛")
        if scf_raw is None:
            return failed("E_COMPUTE",
                          "scf_converged/converged 字段是 null，不是布尔值")
        if scf_problem:
            return failed("E_COMPUTE", "scf_converged 字段不合法：%s" % scf_problem)
        if energy is None:
            raw_energy = data.get("energy")
            if raw_energy is None:
                return failed("E_INTERNAL", "result.json 缺少有限的总能量")
            return failed("E_COMPUTE", "result.json 的总能量不是有限数值：%r"
                                      % (raw_energy,))
        acceptance["reported_scf_converged"] = scf_conv
        checks.append("scf_energy")

        method = str(task.method or "").strip().upper()
        ccsd_method = _ccsd_method(method)
        expected_ccsdt_ecp = prepared.meta.get("expected_ccsd_t_ecp")
        if expected_ccsdt_ecp is not None or ccsdt_ecp.FIELD in data:
            try:
                if expected_ccsdt_ecp is None:
                    raise ValueError("unrequested CCSD(T)/LANL2DZ audit evidence")
                if mode != "cpu" or fallback_reason or expected_stages:
                    raise ValueError("audited CCSD(T)/LANL2DZ requires the native CPU energy-only path")
                ccsdt_ecp.verify(data.get(ccsdt_ecp.FIELD), expected_ccsdt_ecp, data)
            except ValueError as exc:
                common.update(energy=None)
                return failed("E_COMPUTE", str(exc))
            checks.append("ccsd_t_ecp_verified")
        if ccsd_method in _CCSD_METHODS:
            if scf_conv is not True:
                return failed("E_NOCONV", "CCSD 的 RHF 参考未收敛")
            problem = self._ccsd_result_problem(ccsd_method, data, energy, reported_natoms,
                                                prepared, expected_stages)
            if problem:
                if expected_ccsdt_ecp is not None:
                    common.update(energy=None)
                return failed("E_COMPUTE", problem)
            checks.append("ccsd")
        if (task.options or {}).get(ccsd_t_alpha.OPTION) is True:
            try:
                expected_field=prepared.meta.get("expected_ccsd_t_alpha")
                if (type(expected_field) is not dict or mode!="cpu" or fallback_reason
                        or data.get("ecp")!={} or data.get("ecp_core")!={}
                        or type(data.get("n_frozen")) is not int or data["n_frozen"]!=0
                        or clean_integral_model(data.get("scf_integral_model"))!={"kind":"conventional"}):
                    raise ValueError("Unverified field SCF model")
                ct_alpha_verified=ccsd_t_alpha.verify(data.get("ccsd_t_polarizability"),energy,data.get("nao"),
                    expected_field["nelec"],expected_field["origin_bohr"],expected_field["nuclear_dipole"])
                zero=ct_alpha_verified["zero_field"]
                if any(data.get(k)!=zero[key] for k,key in (("scf_energy","rhf_total_hartree"),
                                ("ccsd_correlation_energy","ccsd_corr_hartree"),("ccsd_t_correction","triples_hartree"))):
                    raise ValueError("Zero-field energy breakdown mismatch")
            except (TypeError,ValueError,KeyError,OverflowError) as exc:
                return failed("E_COMPUTE","CCSD(T) polarizability not accepted: %s" % exc)
            checks.append("ccsd_t_polarizability_verified")
        late_geometry=prepared.meta.get("expected_ccsd_t_alpha_solver_geometry")
        if late_geometry is not None:
            try:
                if (rccsd_late_diis.requested(task.options or {})!=rccsd_late_diis.TOKEN
                        or "ccsd_t_polarizability_verified" not in checks or prepared.meta.get("nproc")!=1):
                    raise ValueError("Prepared late-DIIS request disagrees with native acceptance")
                ct_late_verified=rccsd_late_diis.verify(data.get(rccsd_late_diis.RECEIPT),
                                                      ct_alpha_verified,late_geometry)
            except (TypeError,ValueError,KeyError,OverflowError) as exc:
                return failed("E_COMPUTE","CCSD(T) explicit late-DIIS solver not accepted: %s" % exc)
            checks.append(rccsd_late_diis.CHECK)
        elif rccsd_late_diis.OPTION in (task.options or {}) or rccsd_late_diis.RECEIPT in data:
            return failed("E_COMPUTE","Unexpected or unbound late-DIIS solver result")
        if method in _MP2_METHODS:
            if scf_conv is not True:
                return failed("E_NOCONV", "MP2 的 RHF 参考未收敛")
            if data.get("mp2_converged") is not True or data.get("method") != method:
                return failed("E_COMPUTE", "MP2 收敛或实际方法无法确认")
            scf_energy = _finite_number(data.get("scf_energy"))
            corr = _finite_number(data.get("correlation_energy"))
            if (scf_energy is None or corr is None
                    or not math.isclose(scf_energy + corr, energy, rel_tol=0, abs_tol=1e-9)
                    or _finite_number(data.get("mp2_energy")) != energy
                    or _finite_number(data.get("total_energy")) != energy):
                return failed("E_COMPUTE", "MP2 的 SCF、相关和总能量字段缺失或不一致")
            frozen = data.get("n_frozen")
            requested_frozen = (task.options or {}).get("frozen_core", "auto")
            if (type(frozen) is not int or frozen < 0
                    or (type(requested_frozen) is int and frozen != requested_frozen)):
                return failed("E_COMPUTE", "MP2 冻结核心证据缺失或与请求不一致")
            if (data.get("ri") is not (method == "RI-MP2")
                    or (method == "RI-MP2" and not data.get("auxbasis"))):
                return failed("E_COMPUTE", "RI-MP2 实际方法或辅助基组无法确认")
            if (method == "RI-MP2" and (task.options or {}).get("ri_compare")
                    and _finite_number(data.get("ri_error_hartree")) is None):
                return failed("E_COMPUTE", "RI-MP2 缺少请求的常规 MP2 对照误差")
            if prepared.meta.get("expected_mp2_gradient") and (
                    data.get("gradient_method") != "analytic"
                    or data.get("gradient_units") != "hartree/bohr"
                    or not isinstance(data.get("gradient"), list)
                    or len(data["gradient"]) != reported_natoms
                    or any(not isinstance(row, list) or len(row) != 3
                           or any(_finite_number(value) is None for value in row)
                           for row in data["gradient"])):
                return failed("E_COMPUTE", "MP2 缺少解析梯度证据")
            if ("freq" in expected_stages and data.get("opt_converged") is not False
                    and data.get("hessian_kind") != "numeric"):
                return failed("E_COMPUTE", "MP2 缺少数值 Hessian 证据")
            checks.append("mp2")

        # ---- 3.5) 电子态：charge/mult 一致；开壳层还要自证自旋 ----
        state_error = self._validate_electronic_state(data, expected, acceptance)
        if state_error is not None:
            code, message = state_error
            return failed(code, message)
        checks.append("electronic_state")
        uccsdt_expected=prepared.meta.get("expected_uccsdt_gradient")
        if uccsdt_expected is not None or uccsdt_gradient.FIELD in data:
            try:
                if (type(uccsdt_expected) is not dict or mode!="cpu" or fallback_reason
                        or expected_stages or data.get("energy_label")!=uccsdt_expected["label"]
                        or data.get("ecp_core")!={} or data.get("ecp")!={} or data.get("cart") is not False
                        or data.get("scf_integral_model")!={"kind":"conventional"}):
                    raise ValueError("unrequested or inconsistent analytic UCCSD(T) model")
                geom=data.get("uccsdt_geometry_bohr")
                target=uccsdt_expected["geometry_bohr"]
                if (not isinstance(geom,list) or len(geom)!=len(target)
                        or any(type(row) is not list or len(row)!=3 or any(
                            _finite_number(a) is None or abs(a-b)>2e-9 for a,b in zip(row,ref))
                            for row,ref in zip(geom,target))):
                    raise ValueError("UCCSD(T) retained nuclear coordinates differ from the prepared geometry")
                uccsdt_proof=uccsdt_gradient.verify(data.get(uccsdt_gradient.FIELD),
                    target,uccsdt_expected["nelec"],data)
            except (ValueError,TypeError,ArithmeticError) as exc:
                common.update(energy=None)
                return failed("E_COMPUTE",str(exc))
            checks.append("uccsdt_gradient_verified")

        # ---- 3.6) 溶剂闭环：请求了溶剂就必须真的用上，不能静默按气相发布 ----
        solvent_error = self._validate_solvent_state(
            data, task, acceptance, prepared.meta.get("expected_solvent", ...))
        if solvent_error is not None:
            code, message = solvent_error
            if not acceptance.get("solvent_model_conflict"):
                return failed(code, message)
            # A positive model contradiction is not a partially converged
            # result of the requested problem. Keep the raw result/log on disk.
            common.update(
                energy=None, frequencies=[], imaginary=[], thermo={}, opt_steps=0,
                geometry={"final": None, "trajectory": None},
                artifacts=[entry for entry in artifacts if entry["role"] in ("log", "result")])
            rejected = failed(code, message)
            for key in ("stationary_point", "curvature", "gradient_max", "gradient_rms",
                        "gradient_ok", "gradient_units", "n_imaginary",
                        "thermo_valid", "thermo_reason", "hessian", "hessian_kind",
                        "modes_path", "modes_count", "ir_frequencies", "ir_intensities",
                        "ir_method", "ir_model", "excitations", "nstates", "td_all_excitations"):
                rejected.extra.pop(key, None)
            return rejected
        checks.append("solvent_state")
        if expected_pcm is not None or pcm_fixed_cavity.FIELD in data:
            try:
                if (expected_pcm is None or mode != "cpu" or fallback_reason or expected_stages
                        or data.get("basis_name") != expected_pcm.get("basis","STO-3G") or data.get("basis_source") != "builtin"
                        or data.get("cart") is not False or data.get("ecp") != {}
                        or data.get("ecp_core") != {} or data.get("scf_method") != "RHF"
                        or data.get("nao") != expected_pcm["nao"] or scf_conv is not True):
                    raise ValueError("unexpected or mismatched native fixed-cavity C-PCM result")
                candidate = data.get(pcm_fixed_cavity.FIELD)
                pcm_fixed_cavity.verify(candidate, expected_pcm, energy)
                pcm_verified = candidate
            except ValueError as exc:
                common.update(energy=None)
                return failed("E_COMPUTE",str(exc))
            checks.append("pcm_fixed_cavity_verified")

        if expected_type in _REACTION_JOBS:
            problem = self._reaction_problem(task, prepared, data, expected, energy, geometry)
            if problem:
                return failed("E_NOCONV", problem)
            checks.append(expected_type + "_verified")

        # ---- 4) 按 prepare 记录的阶段逐个验收 ----
        if casscf_sp.requested(task.method):
            try:
                expectation = prepared.meta.get("expected_casscf")
                if (type(expectation) is not dict or mode != "cpu" or fallback_reason
                        or data.get("energy_label") != expectation["label"]):
                    raise ValueError("missing prepared CASSCF scope or energy label")
                receipt = casscf_sp.verify(data.get("casscf"), expectation["options"], data)
                if receipt["total_electrons"] != expectation["nelec"]:
                    raise ValueError("CASSCF electron count does not match preparation")
            except (KeyError, ValueError, TypeError) as exc:
                return failed("E_COMPUTE", "CASSCF result not accepted: %s" % exc)
            checks.append("casscf_verified")
            if expectation["options"].get(casscf_sp.nevpt.OPTION):
                checks.append("casscf_sc_nevpt2_verified")
        if sa_casscf.requested(task.method):
            try:
                expectation = prepared.meta.get("expected_sa_casscf")
                if (type(expectation) is not dict or mode!="cpu" or fallback_reason
                        or data.get("energy_label") != expectation["label"]):
                    raise ValueError("missing prepared SA-CASSCF scope or weighted-energy label")
                sa_receipt = sa_casscf.verify(data.get("sa_casscf"),expectation["options"],data)
                if sa_receipt["total_electrons"] != expectation["nelec"]:
                    raise ValueError("SA-CASSCF electron count does not match preparation")
            except (KeyError,ValueError,TypeError,OverflowError) as exc:
                return failed("E_COMPUTE","SA-CASSCF result not accepted: %s" % exc)
            checks.append("sa_casscf_verified")
            if expectation["options"].get(sa_casscf.sa_natural.OPTION):
                checks.append("sa_casscf_active_occupations_verified")
            if expectation["options"].get(sa_casscf.pair.OPTION):
                checks.append("sa_casscf_active_pair_diagnostics_verified")
        if eom_ee.requested(task.method):
            try:
                expectation = prepared.meta.get("expected_eom")
                if (type(expectation) is not dict or mode != "cpu" or fallback_reason
                        or data.get("energy_label") != expectation["label"]):
                    raise ValueError("missing prepared EOM-EE-CCSD scope or energy label")
                receipt = eom_ee.verify(data.get("eom_ee"), expectation["options"], data)
                if receipt["total_electrons"] != expectation["nelec"]:
                    raise ValueError("EOM-EE-CCSD electron count does not match preparation")
            except (KeyError, ValueError, TypeError) as exc:
                return failed("E_COMPUTE", "EOM-EE-CCSD result not accepted: %s" % exc)
            checks.append("eom_ee_verified")
            if receipt["oscillator_strengths_computed"]:
                checks.append("eom_ee_length_gauge_verified")
        expected_bond=prepared.meta.get("expected_eom_bond_gradient")
        if expected_bond is not None or eom_bond_derivative.FIELD in data:
            try:
                if (type(expected_bond) is not dict or not eom_ee.requested(task.method)
                        or mode!="cpu" or fallback_reason or expected_stages
                        or "eom_ee_verified" not in checks or receipt.get("oscillator_strengths_computed") is not False
                        or data.get("cart") is not False or data.get("spherical") is not True
                        or any(data.get(k) is not None for k in ("gradient","gradient_method","gradient_units",
                                                               "derivative_points","hessian_kind"))):
                    raise ValueError("unrequested or noncanonical H2 EOM numerical bond derivative")
                basis=str(expected_bond["basis"]).strip().lower()
                if (str(data.get("basis","")).strip().lower()!=basis
                        or data.get("nao")!={"sto-3g":2,"6-31g":4}.get(basis)):
                    raise ValueError("H2 EOM numerical derivative actual basis differs from preparation")
                raw=data.get(eom_bond_derivative.FIELD)
                exact=raw.get("center_geometry_bohr") if type(raw) is dict else None
                prepared_bond_geometry=expected_bond["geometry_bohr"]
                if (type(exact) is not list or len(exact)!=2 or any(type(row) is not list or len(row)!=3
                        or any(_finite_number(a) is None or abs(a-b)>2e-9
                               for a,b in zip(row,ref)) for row,ref in zip(exact,prepared_bond_geometry))):
                    raise ValueError("H2 EOM numerical derivative geometry differs from the prepared task")
                eom_bond_proof=eom_bond_derivative.verify(raw,expected_bond["options"],receipt,exact)
                if any(len(row["full_singlet_energies_ha"])!=1+receipt["jacobian_dimension"]
                       for row in eom_bond_proof["stencil_points"]):
                    raise ValueError("native EOM and full-singlet tracker dimensions do not match")
            except (KeyError,ValueError,TypeError,ArithmeticError,IndexError) as exc:
                common.update(energy=None)
                return failed("E_COMPUTE","H2 EOM bond derivative not accepted: %s" % exc)
            checks.append("eom_bond_derivative_verified")
        alpha_tol = prepared.meta.get("expected_polarizability_scf_tol")
        if alpha_tol is not None:
            try:
                if (mode != "cpu" or fallback_reason or data.get("ecp_core") != {}
                        or data.get("scf_converged") is not True):
                    raise ValueError("unverified conventional CPU field model")
                b3lyp_level = prepared.meta.get("expected_alpha_b3lyp_grid_level")
                packed_alpha_solver = prepared.meta.get("expected_packed_alpha_solver")
                cpks_solver = prepared.meta.get("expected_cpks_solver")
                if cpks_solver is not None:
                    if (cpks_solver != rks_analytic_alpha.SOLVER or packed_alpha_solver is not None
                            or type(b3lyp_level) is not int
                            or prepared.meta.get("expected_diagonal_hyperpolarizability") is True
                            or data.get("hyperpolarizability") is not None or data.get("ecp") != {}
                            or data.get("method") != "b3lyp" or data.get("scf_method") != "RKS"
                            or data.get("scf_grid") != b3lyp_level):
                        raise ValueError("unverified frozen-grid conventional restricted B3LYP response")
                    cpks_origin=prepared.meta.get("expected_alpha_b3lyp_origin_bohr")
                    cpks_nelec=prepared.meta.get("expected_cpks_nelec")
                    alpha = rks_analytic_alpha.verify(data.get("polarizability"),energy,
                        scf_tol=alpha_tol,natoms=expected_natoms,nao=data.get("nao"),
                        nelec=cpks_nelec,origin=cpks_origin,level=b3lyp_level)
                elif packed_alpha_solver is not None:
                    if (packed_alpha_solver != packed_static_alpha.SOLVER or b3lyp_level is not None
                            or prepared.meta.get("expected_diagonal_hyperpolarizability") is True
                            or data.get("hyperpolarizability") is not None or data.get("method") != "hf"
                            or data.get("scf_method") != "RHF" or data.get("ecp") != {}
                            or clean_integral_model(data.get("scf_integral_model")) != {"kind": "conventional"}):
                        raise ValueError("unverified standalone conventional RHF packed response")
                    expected_orig=prepared.meta.get("expected_packed_alpha_origin_bohr")
                    expected_elec=prepared.meta.get("expected_packed_alpha_nelec")
                    alpha = packed_static_alpha.verify(data.get("polarizability"),energy,
                        scf_tol=alpha_tol,natoms=expected_natoms,nao=data.get("nao"),
                        nelec=expected_elec,origin=expected_orig)
                elif b3lyp_level is None:
                    if (data.get("method") != "hf"
                            or clean_integral_model(data.get("scf_integral_model")) != {"kind": "conventional"}):
                        raise ValueError("unverified conventional CPU RHF field model")
                    alpha = static_alpha.verify(data.get("polarizability"), energy)
                else:
                    if data.get("method") != "b3lyp" or data.get("scf_grid") != b3lyp_level:
                        raise ValueError("unverified B3LYP RKS field reference or grid level")
                    alpha = rks_static_alpha.verify(data.get("polarizability"), energy, b3lyp_level,
                                                   prepared.meta["expected_alpha_b3lyp_origin_bohr"])
                if alpha["scf_conv_tol_hartree"] != alpha_tol:
                    raise ValueError("field SCF tolerance does not match the request")
            except (TypeError, ValueError, OverflowError) as exc:
                return failed("E_COMPUTE", "Static polarizability not accepted: %s" % exc)
            if packed_alpha_solver is not None:
                acceptance["packed_wide_polarizability"] = {
                    "solver":packed_alpha_solver,"scf_conv_tol_hartree":alpha_tol,
                    "natoms":expected_natoms,"nao":data["nao"],"nelec":expected_elec,
                    "coordinate_origin_bohr":expected_orig}
                checks.append("packed_wide_polarizability_verified")
            elif cpks_solver is not None:
                acceptance["analytic_b3lyp_cpks"] = {"solver":cpks_solver,"scf_conv_tol_hartree":alpha_tol,
                    "natoms":expected_natoms,"nao":data["nao"],"nelec":cpks_nelec,
                    "coordinate_origin_bohr":cpks_origin,"grid_level":b3lyp_level}
                checks.append("analytic_b3lyp_cpks_verified")
            checks.append("polarizability_verified")
            if prepared.meta.get("expected_full_beta_origin") is not None:
                try:
                    if data.get("scf_method")!="RHF" or data.get("ecp")!={} or data.get("basis_source")!="builtin":
                        raise ValueError("expected conventional RHF with built-in basis")
                    static_beta_tensor.scope_native(static_beta_tensor.PIN,data.get("nao"))
                    if prepared.meta.get("expected_full_beta_solver") is not None:
                        if prepared.meta["expected_full_beta_solver"]!=analytic_beta.SOLVER:
                            raise ValueError("invalid analytic beta solver selector")
                        full_beta_value=analytic_beta.verify(data.get(static_beta_tensor.KEY),
                            prepared.meta["expected_full_beta_origin"],energy,data.get("nao"),
                            prepared.meta["expected_full_beta_nelec"])
                        checks.append("stationary_analytic_beta_verified")
                    else:
                        full_beta_value=static_beta_tensor.verify(data.get(static_beta_tensor.KEY),alpha,
                                                                  prepared.meta["expected_full_beta_origin"])
                except (KeyError,TypeError,ValueError,OverflowError) as exc:
                    common.update(energy=None)
                    return failed("E_COMPUTE", "Full static beta not accepted: %s"%exc)
                checks.append("hyperpolarizability_tensor_verified")
            if prepared.meta.get("expected_diagonal_hyperpolarizability") is True:
                try:
                    beta = static_beta.verify(data.get("hyperpolarizability"), alpha)
                except (TypeError, ValueError) as exc:
                    return failed("E_COMPUTE", "Diagonal first hyperpolarizability not accepted: %s" % exc)
                checks.append("diagonal_hyperpolarizability_verified")
        if (static_beta_tensor.KEY in data
                and prepared.meta.get("expected_full_beta_origin") is None):
            common.update(energy=None)
            return failed("E_COMPUTE","Unexpected full static beta result")
        opt_conv = None
        from .. import tdopt_harmonic_00, tdopt_fc_progression, tdopt_polyatomic_fc
        want_poly_fc = prepared.meta.get("expected_tdopt_polyatomic_fc") is True
        linked_poly_fc = None
        want_00 = prepared.meta.get("expected_tdopt_harmonic_00") is True
        want_fc = prepared.meta.get("expected_tdopt_fc_progression") is True
        harmonic_00 = None
        fc_progression = None
        if (tdopt_polyatomic_fc.FIELD in data
                or want_poly_fc != ((task.options or {}).get(tdopt_polyatomic_fc.OPTION) is True)
                or (want_poly_fc and (not want_00 or want_fc or expected_type != "tdopt"
                                      or not 3 <= expected_natoms <= 4))):
            common.update(energy=None)
            return failed("E_COMPUTE", "Linked harmonic FC request/result provenance differs")
        if (tdopt_fc_progression.FIELD in data or
                want_fc != ((task.options or {}).get(tdopt_fc_progression.OPTION) is True)
                or (want_fc and (not want_00 or expected_type!="tdopt" or expected_natoms!=2))):
            common.update(energy=None)
            return failed("E_COMPUTE", "harmonic FC request/result binding differs")
        if (tdopt_harmonic_00.FIELD in data
                or (tdopt_harmonic_00.RAW_FIELD in data and not want_00)
                or want_00 != ((task.options or {}).get(tdopt_harmonic_00.OPTION) is True)
                or (want_00 and expected_type != "tdopt")):
            common.update(energy=None)
            return failed("E_COMPUTE", "Harmonic 0-0 request or result provenance differs")
        if expected_type == "tdopt":
            problem = self._tdopt_result_problem(task, data, expected, energy)
            if problem:
                return failed("E_NOCONV", problem)
            checks.append("tdopt_verified")
            from .. import tdopt_anchor, tdopt_curvature, tdopt_harmonic
            harmonic = prepared.meta.get("expected_tdopt_endpoint_harmonic") is True
            if (tdopt_harmonic.FIELD in data
                    or harmonic != ((task.options or {}).get(tdopt_harmonic.OPTION) is True)):
                common.update(energy=None)
                return failed("E_COMPUTE", "TDOPT harmonic request or result provenance differs")
            selected = (task.options or {}).get(tdopt_anchor.OPTION) is True
            curvature = prepared.meta.get("expected_tdopt_positive_curvature") is True
            expected_status = tdopt_curvature.STATUS if curvature else "not_checked"
            if curvature != ((task.options or {}).get(tdopt_curvature.OPTION) is True):
                return failed("E_COMPUTE", "TDOPT optional curvature request not bound to preparation")
            nocc = prepared.meta.get("expected_tdopt_anchor_nocc")
            if selected:
                if (type(nocc) is not int or nocc < 1 or data.get("endpoint_minimum_status") != expected_status
                        or data.get("td_solver") != "tda"):
                    return failed("E_COMPUTE", "Missing or conflicting dense anchor qualification")
            elif nocc is not None or "endpoint_minimum_status" in data:
                return failed("E_COMPUTE", "Unexpected dense anchor metadata")
            for i, row in enumerate(data["td_trajectory"]):
                if selected:
                    try:
                        tdopt_anchor.verify(row, data["td_state"], data.get("nao"), i == 0)
                        if row[tdopt_anchor.KEY]["nocc"] != nocc:
                            raise ValueError("occupied dimension inconsistent with request")
                    except ValueError as exc:
                        return failed("E_COMPUTE", "TDOPT anchor rejected: %s" % exc)
                elif tdopt_anchor.KEY in row:
                    return failed("E_COMPUTE", "Unrequested TDOPT anchor")
            if selected:
                checks.append(tdopt_anchor.CHECK)
            emission_solver = prepared.meta.get("expected_vertical_emission_solver")
            if curvature:
                try:
                    if not selected or emission_solver != "TDA" or data.get("basis_source") != "builtin":
                        raise ValueError("missing native dense anchor or built-in basis")
                    tdopt_curvature.verify(data.get(tdopt_curvature.FIELD), data["td_trajectory"][-1],
                                           data["td_state"], task.basis, data.get("cart"), data.get("nao"), nocc)
                except (ValueError, ArithmeticError, KeyError, TypeError, IndexError) as exc:
                    common.update(energy=None)
                    return failed("E_COMPUTE", "TDOPT positive projected curvature rejected: %s" % exc)
                checks.append(tdopt_curvature.CHECK)
                if harmonic:
                    try:
                        endpoint_harmonic = tdopt_harmonic.compute(
                            data[tdopt_curvature.FIELD], data["td_trajectory"][-1],
                            data["td_state"], task.basis, data.get("cart"), data.get("nao"), nocc)
                    except (ValueError, ArithmeticError, KeyError, TypeError, IndexError) as exc:
                        common.update(energy=None)
                        return failed("E_NOCONV", "TDOPT harmonic endpoint modes refused: %s" % exc)
                    checks.append(tdopt_harmonic.CHECK)
                if want_00:
                    try:
                        if not harmonic or not selected or mode != "cpu" or fallback_reason:
                            raise ValueError("harmonic 0-0 requires a verified CPU excited harmonic endpoint")
                        frames = data["td_trajectory"]
                        harmonic_00 = tdopt_harmonic_00.summarize(
                            data.get(tdopt_harmonic_00.RAW_FIELD), frames[0], frames[-1],
                            data["td_state"], task.basis, data.get("cart"), data.get("nao"), nocc,
                            data[tdopt_curvature.FIELD], endpoint_harmonic)
                    except (ValueError, ArithmeticError, KeyError, TypeError, IndexError) as exc:
                        common.update(energy=None)
                        return failed("E_NOCONV", "Harmonic 0-0 refused: %s" % exc)
                    checks.append(tdopt_harmonic_00.CHECK)
            elif harmonic or tdopt_curvature.FIELD in data:
                return failed("E_COMPUTE", "Unexpected TDOPT curvature receipt")
            if emission_solver is not None:
                try:
                    end = data["td_trajectory"][-1]
                    final_rel = geometry.get("final")
                    if not final_rel or data.get("final_xyz") != end["xyz"]:
                        raise ValueError("missing or inconsistent final TDOPT geometry")
                    final_info = _validate_xyz(prepared.abspath(final_rel), expected_natoms,
                                               expected["symbols"])
                    for row, coords in zip(end["xyz"], final_info["coords"]):
                        if any(abs(a-b) > 1e-8 for a, b in zip(row[1:], coords)):
                            raise ValueError("final geometry file does not match emission endpoint")
                    emission_line = td_emission.summarize(data.get("td_vertical_emission_evidence"),
                                                         end, data["td_state"], emission_solver)
                except (OSError, ValueError) as exc:
                    return failed("E_COMPUTE", "Vertical emission line not accepted: %s" % exc)
                checks.append("vertical_emission_verified")
            if want_fc:
                try:
                    if harmonic_00 is None or emission_solver!="TDA" or "vertical_emission_verified" not in checks:
                        raise ValueError("missing checked two-minimum result or vertical reference dipole")
                    source_line=dict(emission_line,endpoint_minimum_status=data["endpoint_minimum_status"])
                    fc_progression=tdopt_fc_progression.summarize(harmonic_00,source_line,
                                                                data[tdopt_curvature.FIELD])
                except (TypeError, ValueError, ArithmeticError, IndexError, KeyError) as exc:
                    common.update(energy=None)
                    return failed("E_NOCONV", "Harmonic FC refused: %s" % exc)
                checks.append(tdopt_fc_progression.CHECK)
            if want_poly_fc:
                try:
                    if (harmonic_00 is None or emission_solver!="TDA"
                            or td_emission.SCHEMA!=emission_line.get("schema")):
                        raise ValueError("Missing checked two-minimum result or vertical reference dipole")
                    source_line=dict(emission_line,endpoint_minimum_status=data["endpoint_minimum_status"])
                    linked_poly_fc=tdopt_polyatomic_fc.summarize(
                        harmonic_00, data[tdopt_harmonic_00.RAW_FIELD], data[tdopt_curvature.FIELD],
                        source_line, data["td_trajectory"])
                except (TypeError,ValueError,ArithmeticError,IndexError,KeyError) as exc:
                    common.update(energy=None)
                    return failed("E_NOCONV", "Linked nonlinear harmonic FC refused: %s" % exc)
                checks.append(tdopt_polyatomic_fc.CHECK)
        if "opt" in expected_stages:
            opt_raw = data.get("opt_converged")
            if opt_raw is None:
                return failed("E_INTERNAL",
                              "result.json 缺少 opt_converged，无法确认几何优化")
            opt_conv, opt_problem = _strict_bool(opt_raw, "opt_converged")
            if opt_problem:
                return failed("E_COMPUTE", "opt_converged 字段不合法：%s" % opt_problem)
            if not geometry.get("final"):
                return failed("E_COMPUTE",
                              "请求包含几何优化阶段，但结果没有终点坐标文件（产物缺失）")
            if opt_conv:
                final_rel = geometry["final"]
                final_path = prepared.abspath(final_rel)
                try:
                    final_info = _validate_xyz(final_path,
                                               expected_natoms or None,
                                               expected["symbols"])
                except ValueError as exc:
                    return failed("E_COMPUTE", "终点几何 %s 不合法：%s"
                                              % (final_rel, exc),
                                  detail="终点 xyz 必须是单帧、原子数与元素顺序与请求一致、"
                                         "三坐标有限")
                acceptance["final_geometry"] = {
                    "path": final_rel,
                    "natoms": final_info["natoms"],
                    "symbols": final_info["symbols"],
                }
                checks.append("final_geometry")
                if "freq" in expected_stages:
                    rows = data.get("final_xyz")
                    if rows is not None and (
                            not isinstance(rows, list) or len(rows) != final_info["natoms"]
                            or any(not isinstance(row, (list, tuple)) or len(row) != 4
                                   or row[0] != symbol
                                   or any(type(v) not in (int, float) or not math.isfinite(v)
                                          or abs(v - ref) > 1e-8 for v, ref in zip(row[1:], xyz))
                                   for row, symbol, xyz in zip(rows, final_info["symbols"],
                                                               final_info["coords"]))):
                        return failed("E_COMPUTE", "final_xyz differs from final geometry")
                    linear = validation.linear_geometry(final_info["coords"])
                    if linear is None:
                        return failed("E_COMPUTE", "invalid optimized frequency geometry")
                    expected["linear"] = linear
                    expected_modes = _expected_modes(final_info["natoms"], linear)
                    modes_alt = None
                    acceptance.pop("expected_modes_alt", None)
                    acceptance.update(expected_modes=expected_modes,
                                      frequency_geometry="opt_final")

        if "freq" in expected_stages:
            strict_freqs, freq_problem = _strict_number_list(data.get("frequencies"),
                                                             "frequencies")
            if freq_problem:
                return failed("E_COMPUTE", "频率字段不合法：%s" % freq_problem)
            if expected_modes == 0:
                if expected_natoms != 1 or reported_natoms != 1 or strict_freqs is None:
                    return failed("E_COMPUTE",
                                  "单原子零个振动模式需要实际 natm=1 和显式空 frequencies 数组")
                if strict_freqs:
                    return failed("E_COMPUTE",
                                  "单原子分子的频率任务不应有振动模式，实际 %d 个"
                                  % len(strict_freqs))
            else:
                allowed = [expected_modes]
                if modes_alt is not None:
                    allowed.append(modes_alt)
                if not strict_freqs:
                    return failed("E_COMPUTE",
                                  "请求包含频率阶段，但结果 frequencies 为空"
                                  "（空数组是缺阶段，不是 0 个模式）")
                if len(strict_freqs) not in allowed:
                    return failed("E_COMPUTE",
                                  "频率个数不对：%d 个原子%s应有 %d 个，实际 %d 个"
                                  % (expected_natoms,
                                     "（线型）" if expected["linear"] else "",
                                     expected_modes, len(strict_freqs)))
            frequencies = strict_freqs
            common["frequencies"] = frequencies
            acceptance["frequency_count"] = len(frequencies)
            reported_modes_raw = data.get("modes_count")
            if reported_modes_raw is not None:
                reported_modes, modes_problem = _strict_int(
                    reported_modes_raw, "modes_count", minimum=0)
                if modes_problem:
                    warnings.append("result.json 的 modes_count 不合法：%s"
                                    % modes_problem)
                elif reported_modes != len(frequencies):
                    warnings.append("result.json 自报 modes_count=%d，实际频率 %d 个"
                                    % (reported_modes, len(frequencies)))
            checks.append("frequency_count")

        if "td" in expected_stages:
            td_raw = data.get("td_converged")
            if td_raw is None:
                return failed("E_INTERNAL", "result.json 缺少 td_converged")
            td_conv, td_problem = _strict_bool(td_raw, "td_converged")
            if td_problem:
                return failed("E_COMPUTE", "td_converged 字段不合法：%s" % td_problem)
            if type(td_raw) is not bool:
                return failed("E_COMPUTE", "td_converged must be boolean")
            if not td_conv:
                return failed("E_NOCONV", "TD 求解未收敛，激发态不可信")
            raw_exc = data.get("excitations")
            if not isinstance(raw_exc, (list, tuple)) or not raw_exc:
                return failed("E_COMPUTE", "TD 结果没有激发态")
            nstates_raw = data.get("nstates")
            if nstates_raw is not None:
                nstates, nstates_problem = _strict_int(nstates_raw, "nstates",
                                                       minimum=0)
                if nstates_problem:
                    return failed("E_COMPUTE", "nstates 字段不合法：%s"
                                              % nstates_problem)
                if nstates != len(raw_exc):
                    return failed("E_COMPUTE",
                                  "nstates=%d 与激发态条数 %d 不符"
                                  % (nstates, len(raw_exc)))
            version = prepared.meta.get("td_protocol")
            problem = td_spectrum_problem(data, td_mult, len(raw_exc), td_nstates,
                                          protocol_version=version)
            if problem:
                return failed(*problem)
            acceptance["td_protocol"] = version
            if "td_mult" in data:
                checks.append("td_spin_and_roots")
            for item in raw_exc:
                if not isinstance(item, dict):
                    return failed("E_COMPUTE", "TD 激发态条目格式错误：%r" % (item,))
                ev = item.get("ev")
                strength = item.get("f")
                try:
                    ev_ok = math.isfinite(float(ev)) and float(ev) > 0
                except (TypeError, ValueError):
                    ev_ok = False
                try:
                    f_ok = math.isfinite(float(strength))
                except (TypeError, ValueError):
                    f_ok = False
                if not ev_ok:
                    return failed("E_COMPUTE", "TD 激发能非有限或 <=0：%r" % (ev,))
                if not f_ok:
                    return failed("E_COMPUTE", "TD 振子强度缺失或非有限：%r" % (strength,))
                nm = item.get("nm")
                if nm is not None:
                    try:
                        if not math.isfinite(float(nm)):
                            return failed("E_COMPUTE", "TD 波长非有限：%r" % (nm,))
                    except (TypeError, ValueError):
                        return failed("E_COMPUTE", "TD 波长非数值：%r" % (nm,))
            checks.append("td_excitations")

        if expected_relaxed_td_dipole is not None or td_relaxed_dipole.FIELD in data:
            try:
                if (expected_relaxed_td_dipole is None or mode != "cpu" or fallback_reason
                        or expected_type != "td" or not isinstance(data.get("excitations"),list)
                        or len(data["excitations"])!=2 or data.get("td_method")!="TDA"
                        or data.get("td_solver")!="pyscf.tdscf.rhf.TDA" or data.get("scf_method")!="RHF"
                        or data.get("basis_name")!=expected_relaxed_td_dipole["basis"]
                        or data.get("basis_source")!="builtin" or data.get("ecp")!={} or data.get("ecp_core")!={}
                        or data.get("cart") is not (expected_relaxed_td_dipole["angular_representation"]=="cartesian")):
                    raise ValueError("unexpected or mismatched analytic restricted TDA dipole model")
                candidate=data.get(td_relaxed_dipole.FIELD)
                if not isinstance(candidate,dict) or data.get("nao")!=candidate.get("nao"):
                    raise ValueError("missing relaxed TDA dipole or AO count differs")
                relaxed_td_dipole=td_relaxed_dipole.verify(candidate,expected_relaxed_td_dipole,energy,
                                                          data["excitations"][0]["ev"])
                td_relaxed_dipole.verify_published_roots(relaxed_td_dipole,data)
            except (ValueError,TypeError,KeyError,ArithmeticError) as exc:
                common.update(energy=None)
                return failed("E_COMPUTE",str(exc))
            checks.append("td_relaxed_permanent_dipole_verified")

        if expected_td_analytic_gradient is not None or td_analytic_gradient.FIELD in data:
            try:
                if (expected_td_analytic_gradient is None or mode!="cpu" or fallback_reason
                        or expected_type!="td" or not isinstance(data.get("excitations"),list)
                        or len(data["excitations"])!=2 or data.get("td_method")!="TDA"
                        or data.get("td_solver")!="pyscf.tdscf.rhf.TDA" or data.get("scf_method")!="RHF"
                        or data.get("basis_name")!=expected_td_analytic_gradient["basis"]
                        or data.get("basis_source")!="builtin" or data.get("ecp")!={} or data.get("ecp_core")!={}
                        or data.get("cart") is not (expected_td_analytic_gradient["angular_representation"]=="cartesian")):
                    raise ValueError("unexpected or mismatched analytic TDA gradient model")
                candidate=data.get(td_analytic_gradient.FIELD)
                if not isinstance(candidate,dict) or data.get("nao")!=candidate.get("nao"):
                    raise ValueError("missing analytic TDA gradient or AO count differs")
                native_td_gradient=td_analytic_gradient.verify(candidate,expected_td_analytic_gradient,energy,
                                                               data["excitations"][0]["ev"])
                td_relaxed_dipole.verify_published_roots(native_td_gradient,data)
                if relaxed_td_dipole is not None and any(native_td_gradient.get(k)!=relaxed_td_dipole.get(k)
                    for k in ("excitation_roots_hartree","excited_total_energy_hartree","state_selection",
                              "cphf_residual_max_hartree","cphf_dense_residual_max_hartree")):
                    raise ValueError("combined native TDA gradient and dipole do not share the selected state response")
            except (ValueError,TypeError,KeyError,ArithmeticError) as exc:
                common.update(energy=None)
                return failed("E_COMPUTE",str(exc))
            checks.append("td_analytic_gradient_verified")

        if "orb" in expected_stages:
            raw_cubes = data.get("cubes")
            cubes = self._cube_list(raw_cubes, prepared)
            if not isinstance(raw_cubes, (list, tuple)) or not raw_cubes:
                return failed("E_COMPUTE", "轨道/密度任务没有导出 cube 清单")
            if len(cubes) != len(raw_cubes):
                return failed("E_COMPUTE",
                              "cube 文件缺失或为空：清单 %d 个，实际可用 %d 个"
                              % (len(raw_cubes), len(cubes)))
            expected_shape = None
            grid, grid_problem = _strict_int(data.get("grid"), "grid", minimum=1)
            if grid_problem:
                return failed("E_COMPUTE", "grid 字段不合法：%s" % grid_problem)
            if grid is not None:
                expected_shape = (grid, grid, grid)
            cube_stats = []
            for item in cubes:
                cube_path = prepared.abspath(item["path"])
                try:
                    info = _validate_cube(cube_path, expected_shape)
                except ValueError as exc:
                    return failed("E_COMPUTE", "cube 产物损坏（%s）：%s"
                                              % (item["path"], exc))
                cube_stats.append({"channels": info["channels"],
                                   "points": info["points"],
                                   "bytes": info["bytes"]})
            acceptance["cubes"] = cube_stats
            checks.append("cubes")

        if "scan" in expected_stages and grid_model is not None:
            from .. import scan_grid
            from ..scan import _DEV_TOL
            if data.get("scan_converged") is not True:
                return failed("E_NOCONV", "simultaneous grid did not converge at every cell")
            if "scan" in data:
                return failed("E_COMPUTE", "simultaneous grid unexpectedly returned a one-dimensional curve")
            candidate = data.get(scan_grid.FIELD)
            try:
                grid_stats = scan_grid.validate(candidate, grid_model, expected_natoms, energy,
                                                (_DEV_TOL["bond"], _DEV_TOL["angle"]))
                final_rel = geometry.get("final")
                if not final_rel:
                    raise ValueError("grid sampled minimum has no final geometry")
                final_info = _validate_xyz(prepared.abspath(final_rel), expected_natoms, expected["symbols"])
                final_coords = candidate["points"][candidate["minimum_index"]]["geometry"]
                if any(abs(x-y)>1e-8 for a,b in zip(final_coords,final_info["coords"]) for x,y in zip(a,b)):
                    raise ValueError("grid final XYZ does not match the verified sampled minimum")
            except (ValueError, TypeError, KeyError, ArithmeticError) as exc:
                return failed("E_COMPUTE", "simultaneous grid receipt rejected: %s" % exc)
            verified_grid = candidate
            scan_conv = True
            acceptance["scan_grid"] = grid_stats
            checks.append("scan_grid")
        elif "scan" in expected_stages:
            scan_flag = data.get("scan_converged")
            if scan_flag is None:
                return failed("E_INTERNAL", "result.json 缺少 scan_converged")
            scan_conv, scan_problem = _strict_bool(scan_flag, "scan_converged")
            if scan_problem:
                return failed("E_COMPUTE", "scan_converged 字段不合法：%s" % scan_problem)
            if not scan_conv:
                return failed("E_NOCONV", "势能面扫描有未收敛的点")
            scan_raw = scan or {}
            points_raw = scan_raw.get("points") or []
            if not points_raw:
                return failed("E_COMPUTE", "扫描结果没有点")
            for index, point in enumerate(points_raw):
                value = (point or {}).get("energy") if isinstance(point, dict) else None
                try:
                    ok_point = value is not None and math.isfinite(float(value))
                except (TypeError, ValueError):
                    ok_point = False
                if not ok_point:
                    return failed("E_COMPUTE",
                                  "扫描第 %d 个点的能量缺失或非有限：%r"
                                  % (index + 1, value))
            acceptance["scan_points"] = len(points_raw)
            checks.append("scan_points")
            if prepared.meta.get("_scan_checkpoint"):
                from .. import scan_restart
                receipt = scan_raw.get("checkpoint_replay")
                if prepared.meta.get("_scan_checkpoint_resuming"):
                    if not scan_restart.valid_receipt(receipt, len(points_raw)):
                        return failed("E_COMPUTE", "scan checkpoint replay receipt is missing or invalid")
                    acceptance["scan_checkpoint_replay"] = dict(receipt)
                    checks.append("scan_checkpoint_replay")
                elif "checkpoint_replay" in scan_raw:
                    return failed("E_COMPUTE", "unexpected scan checkpoint replay receipt for a fresh job")

            # 第二层约束验收：不相信 result.json 自报的 value/deviation/constraint_ok，
            # 按每个点自己的 geometry 重算约束。worker 已经重算过一遍，这里再独立
            # 算一次，防止 worker 或任务快照被替换后发布一条“看起来收敛”的假曲线。
            scan_kind = prepared.meta.get("scan_kind")
            scan_indices_1 = prepared.meta.get("scan_indices") or []
            if scan_kind not in ("bond", "angle", "dihedral") or not scan_indices_1:
                return failed("E_INTERNAL", "prepare 没有记录扫描约束（kind/indices）")
            requested_points = prepared.meta.get("scan_points")
            if (isinstance(requested_points, int) and not isinstance(requested_points, bool)
                    and requested_points >= 0 and len(points_raw) != requested_points):
                return failed("E_COMPUTE",
                              "扫描点数与任务不符：请求 %d 个，结果 %d 个"
                              % (requested_points, len(points_raw)))
            try:
                scan_indices = [int(item) - 1 for item in scan_indices_1]
            except (TypeError, ValueError):
                return failed("E_INTERNAL", "prepare 记录的扫描原子序号不是整数：%r"
                              % (scan_indices_1,))
            scan_natoms = int(expected["natoms"] or 0)
            if (not scan_natoms
                    or any(item < 0 or item >= scan_natoms for item in scan_indices)):
                return failed("E_INTERNAL",
                              "扫描原子序号越界：indices=%r，原子数=%d"
                              % (list(scan_indices_1), scan_natoms))
            from ..scan import _constraint_report
            scan_tolerance = None
            for index, point in enumerate(points_raw):
                if not isinstance(point, dict):
                    return failed("E_COMPUTE", "扫描第 %d 个点不是对象" % (index + 1))
                point_geometry = point.get("geometry")
                if (not isinstance(point_geometry, (list, tuple))
                        or len(point_geometry) != scan_natoms):
                    return failed("E_COMPUTE",
                                  "扫描第 %d 个点缺少完整几何（需要 %d 个原子）"
                                  % (index + 1, scan_natoms))
                coords = []
                for atom_index, atom in enumerate(point_geometry):
                    if not isinstance(atom, (list, tuple)) or len(atom) != 3:
                        return failed("E_COMPUTE",
                                      "扫描第 %d 个点第 %d 个原子坐标不是三元组"
                                      % (index + 1, atom_index + 1))
                    try:
                        xyz = tuple(float(value) for value in atom)
                    except (TypeError, ValueError):
                        return failed("E_COMPUTE",
                                      "扫描第 %d 个点第 %d 个原子坐标不是数值"
                                      % (index + 1, atom_index + 1))
                    if not all(math.isfinite(value) for value in xyz):
                        return failed("E_COMPUTE",
                                      "扫描第 %d 个点第 %d 个原子坐标不是有限数值"
                                      % (index + 1, atom_index + 1))
                    coords.append(xyz)
                target = point.get("target")
                try:
                    target = float(target)
                except (TypeError, ValueError):
                    target = None
                if target is None or not math.isfinite(target):
                    return failed("E_COMPUTE",
                                  "扫描第 %d 个点缺少有限目标值 target" % (index + 1))
                if angular_targets is not None:
                    target = angular_targets[index]
                checkpoint_targets = prepared.meta.get("_scan_checkpoint_targets")
                if checkpoint_targets is not None:
                    if (type(point.get("target")) not in (int, float)
                            or target != float(checkpoint_targets[index])):
                        return failed("E_COMPUTE", "checkpoint scan point target differs from the prepared request")
                    target = float(checkpoint_targets[index])
                measured, deviation, constraint_ok, tolerance = _constraint_report(
                    coords, scan_kind, scan_indices, target)
                scan_tolerance = tolerance
                if not constraint_ok:
                    unit = "angstrom" if scan_kind == "bond" else "degree"
                    return failed(
                        "E_NOCONV",
                        "扫描第 %d 个点约束超差：%s=%.6f，目标 %.6f，偏差 %.6g %s（容差 %.6g %s）"
                        % (index + 1, scan_kind, measured, target, deviation, unit,
                           tolerance, unit))
                if point.get("constraint_ok") is not True:
                    return failed("E_COMPUTE",
                                  "扫描第 %d 个点没有 constraint_ok=True（自报字段与几何不一致）"
                                  % (index + 1))
            acceptance["scan_constraints"] = {
                "kind": scan_kind, "indices": list(scan_indices_1),
                "points": len(points_raw), "tolerance": scan_tolerance,
            }
            checks.append("scan_constraints")
            if angular_targets is not None:
                checks.append("scan_angular_targets")
            if geometry.get("final"):
                final_rel = geometry["final"]
                final_path = prepared.abspath(final_rel)
                try:
                    final_info = _validate_xyz(final_path,
                                               expected_natoms or None,
                                               expected["symbols"])
                except ValueError as exc:
                    return failed("E_COMPUTE",
                                  "扫描最低点几何 %s 不合法：%s"
                                  % (final_rel, exc))
                acceptance["final_geometry"] = {
                    "path": final_rel,
                    "natoms": final_info["natoms"],
                    "symbols": final_info["symbols"],
                }
                checks.append("final_geometry")

        reference = prepared.meta.get("gpu_reference") if mode == "gpu" else None
        if reference is not None:
            limit = 0.5 if data["hessian_kind"] == "analytic_gpu" else 2.0
            values = sorted(float(value) for value in reference["frequencies"])
            delta = (max(abs(a - b) for a, b in zip(sorted(frequencies), values))
                     if len(frequencies) == len(values) else None)
            energy_delta = abs(energy - float(reference["energy"]))
            acceptance["cpu_gpu_comparison"] = {
                "max_frequency_delta_cm": delta, "energy_delta_hartree": energy_delta,
                "frequency_limit_cm": limit, "energy_limit_hartree": 1e-6,
            }
            if delta is None or delta > limit or energy_delta > 1e-6:
                common.update(frequencies=[], imaginary=[], thermo={})
                rejected = failed("E_COMPUTE", "GPU 频率与 CPU 对照不一致")
                for field in ("modes_path", "modes_count", "ir_intensities", "ir_frequencies"):
                    rejected.extra.pop(field, None)
                return rejected
            checks.append("cpu_gpu_comparison")

        if expected_hessian_solver is not None:
            try:
                if mode != "cpu" or fallback_reason:
                    raise ValueError("a fallback or non-CPU route is not permitted")
                hessian_solver = hessian_experiment.checked(data, expected_hessian_solver,
                                                             expected_natoms, prepared.meta.get("expected_hessian_solver_grid"))
            except (TypeError, ValueError, OverflowError) as exc:
                common.update(frequencies=[], imaginary=[], thermo={})
                rejected = failed("E_COMPUTE", "Experimental Hessian requires the requested native receipt: %s" % exc)
                for field in ("hessian", "hessian_kind", "freq_model", "modes_path",
                              "modes_count", "ir_intensities", "ir_frequencies", "thermo_valid"):
                    rejected.extra.pop(field, None)
                rejected.artifacts = [r for r in rejected.artifacts if r["role"] in ("log", "result")]
                return rejected
            checks.append("experimental_hessian_verified")

        expected_ir=prepared.meta.get("expected_analytic_ir_geometry")
        if expected_ir is not None:
            try:
                proof=data.get(rhf_analytic_ir.RECEIPT)
                hs=data.get("hessian")
                irm=data.get("ir_model")
                if (mode!="cpu" or fallback_reason or expected_stages!=["freq"] or scf_conv is not True
                    or data.get("scf_method")!="RHF" or data.get("ecp")!={} or data.get("ecp_core")!={}
                    or clean_integral_model(data.get("scf_integral_model"))!={"kind":"conventional"}
                    or data.get("hessian_kind")!="analytic" or type(hs) is not dict or hs.get("cache")!="off"
                    or data.get("ir_status")!="ok" or data.get("ir_units")!="km/mol" or type(irm) is not dict
                    or irm.get("solver")!=rhf_analytic_ir.SOLVER or type(proof) is not dict
                    or hs.get("analytic_ir_hessian_sha256")!=proof.get("hessian_sha256")
                    or rhf_analytic_ir.requested(task.options or {},task.engine,expected_type,task.method)!=rhf_analytic_ir.SOLVER):
                    raise ValueError("Analytic IR scope, physical binding or fresh Hessian was not accepted")
                ir_checked=rhf_analytic_ir.verify(proof,expected_natoms,expected_ir,data["frequencies"],
                                                 data["ir_frequencies"],data["ir_intensities"])
            except (TypeError,ValueError,KeyError,OverflowError,ArithmeticError) as exc:
                return failed("E_COMPUTE","Requested analytic RHF IR was not accepted: %s" % exc)
            checks.append(rhf_analytic_ir.CHECK)
        elif (rhf_analytic_ir.OPTION in (task.options or {}) and not shared_numeric_ir.selected(task.options or {})
              or rhf_analytic_ir.RECEIPT in data):
            return failed("E_COMPUTE","Unexpected or unbound analytic IR solver evidence")
        exp_shared=prepared.meta.get("expected_shared_numeric_ir_geometry")
        if exp_shared is not None:
            try:
                proof=data.get(shared_numeric_ir.RECEIPT)
                hs=data.get("hessian")
                irm=data.get("ir_model")
                if (mode!="cpu" or fallback_reason or expected_stages!=["freq"] or scf_conv is not True
                    or data.get("scf_method")!="RKS" or data.get("ecp")!={} or data.get("ecp_core")!={}
                    or data.get("hessian_kind")!="numeric" or type(hs) is not dict or hs.get("cache")!="off"
                    or hs.get("method")!="numeric" or hs.get("points")!=6*expected_natoms
                    or hs.get("delta_bohr")!=shared_numeric_ir.STEP_BOHR or hs.get("hess_grid") is not None
                    or hs.get("grid")!=prepared.meta.get("expected_shared_numeric_ir_grid")
                    or data.get("ir_status")!="ok" or data.get("ir_units")!="km/mol" or type(irm) is not dict
                    or irm.get("solver")!=shared_numeric_ir.SOLVER or type(proof) is not dict
                    or shared_numeric_ir.strict_tol({"conv_tol":irm.get("conv_tol")})
                       !=prepared.meta.get("expected_shared_numeric_ir_scf_tol")
                    or shared_numeric_ir.strict_tol(task.options or {})!=prepared.meta.get("expected_shared_numeric_ir_scf_tol")
                    or hs.get("shared_ir_hessian_sha256")!=proof.get("hessian_sha256")
                    or shared_numeric_ir.requested(task.options or {},task.engine,expected_type,task.method)
                       !=shared_numeric_ir.SOLVER):
                    raise ValueError("Unverified native shared B3LYP numeric IR/Hessian/points")
                shared_ir_checked=shared_numeric_ir.verify(proof,expected_natoms,exp_shared,
                   prepared.meta.get("expected_shared_numeric_ir_coords"),prepared.meta.get("expected_shared_numeric_ir_grid"),
                   data["frequencies"],data["ir_frequencies"],data["ir_intensities"],
                   expected_tol=prepared.meta.get("expected_shared_numeric_ir_scf_tol"))
            except (TypeError,ValueError,KeyError,OverflowError,ArithmeticError) as exc:
                return failed("E_COMPUTE","Requested shared numeric B3LYP IR was not accepted: %s" % exc)
            checks.append(shared_numeric_ir.CHECK)
        elif shared_numeric_ir.selected(task.options or {}) or shared_numeric_ir.RECEIPT in data:
            return failed("E_COMPUTE","Unexpected or unbound shared numeric IR solver evidence")
        raman_mode = prepared.meta.get("expected_raman_mode")
        if raman_mode is not None:
            try:
                if (mode != "cpu" or fallback_reason or data.get("method") != "hf"
                        or clean_integral_model(data.get("scf_integral_model")) != {"kind": "conventional"}
                        or data.get("ecp_core") != {} or data.get("scf_converged") is not True
                        or data.get("hessian_kind") != "analytic"
                        or data.get("stationary_point") != "minimum" or data.get("gradient_ok") is not True):
                    raise ValueError("unverified conventional RHF harmonic minimum")
                solver = prepared.meta.get("expected_raman_alpha_solver")
                args = (data.get("raman_evidence"), raman_mode, data.get("frequencies"),
                        expected["symbols"], prepared.meta["expected_raman_center_angstrom"],
                        prepared.meta["expected_raman_scf_tol"])
                if solver is None:
                    raman = static_raman.summarize(*args)
                else:
                    native_hess = data.get("hessian")
                    if prepared.meta.get("expected_raman_depolarization") is True:
                        raise ValueError("Raman CPHF is not accepted with depolarization")
                    if (not isinstance(native_hess, dict) or native_hess.get("cache") != "off"
                            or native_hess.get("method") != "analytic" or data.get("ecp") != {}
                            or data.get("scf_method") != "RHF"):
                        raise ValueError("missing fresh conventional RHF center evidence")
                    raman = raman_analytic.summarize(*args,solver=solver,nao=data.get("nao"),
                                nelec=prepared.meta.get("expected_raman_nelec"))
            except (TypeError, ValueError, OverflowError) as exc:
                return failed("E_COMPUTE", "Static Raman activity not accepted: %s" % exc)
            if solver is not None:
                checks.append("raman_analytic_response_verified")
            checks.append("static_raman_verified")
            if prepared.meta.get("expected_raman_depolarization") is True:
                try:
                    depolarization = raman_depolarization.summarize(raman)
                except (TypeError, ValueError) as exc:
                    return failed("E_COMPUTE", "Raman depolarization not accepted: %s" % exc)
                checks.append("raman_depolarization_verified")

        if expected_all_raman is not None or "raman_all_modes_evidence" in data:
            try:
                native_hess=data.get("hessian")
                if (expected_all_raman is None or mode!="cpu" or fallback_reason or expected_type!="freq"
                        or data.get("method")!="hf" or data.get("basis_name")!=expected_all_raman["basis_name"]
                        or data.get("basis_source")!="builtin"
                        or data.get("cart") is not (expected_all_raman["angular_representation"]=="cartesian")
                        or clean_integral_model(data.get("scf_integral_model"))!={"kind":"conventional"}
                        or data.get("ecp_core")!={} or data.get("ecp")!={} or data.get("scf_converged") is not True
                        or data.get("scf_method")!="RHF" or data.get("hessian_kind")!="analytic"
                        or data.get("stationary_point")!="minimum" or data.get("gradient_ok") is not True
                        or not isinstance(native_hess,dict) or native_hess.get("cache")!="off"
                        or native_hess.get("method")!="analytic" or "raman_evidence" in data):
                    raise ValueError("requires one fresh conventional RHF harmonic minimum")
                all_raman_verified=raman_all_modes.summarize(data.get("raman_all_modes_evidence"),
                    data.get("frequencies"),expected_all_raman,prepared.meta["expected_all_raman_scf_tol"],data.get("nao"))
            except (TypeError,ValueError,KeyError,OverflowError,ArithmeticError) as exc:
                return failed("E_COMPUTE","Complete static Raman table not accepted: %s"%exc)
            checks.append("raman_all_modes_verified")

        if expected_isotope is not None or "isotope_frequency_evidence" in data:
            try:
                native_hess=data.get("hessian")
                if (expected_isotope is None or mode!="cpu" or fallback_reason or expected_type!="freq"
                        or data.get("method")!="hf" or data.get("basis_name")!=expected_isotope["basis_name"]
                        or data.get("basis_source")!="builtin"
                        or data.get("cart") is not (expected_isotope["angular_representation"]=="cartesian")
                        or clean_integral_model(data.get("scf_integral_model"))!={"kind":"conventional"}
                        or data.get("ecp_core")!={} or data.get("ecp")!={} or data.get("scf_converged") is not True
                        or data.get("scf_method")!="RHF" or data.get("hessian_kind")!="analytic"
                        or data.get("stationary_point")!="minimum" or data.get("gradient_ok") is not True
                        or not isinstance(native_hess,dict) or native_hess.get("cache")!="off"
                        or native_hess.get("method")!="analytic" or "raman_evidence" in data
                        or "raman_all_modes_evidence" in data):
                    raise ValueError("requires one fresh conventional RHF harmonic minimum")
                isotope_verified=isotope_harmonics.summarize(data.get("isotope_frequency_evidence"),
                              expected_isotope,data.get("frequencies"),energy)
            except (TypeError,ValueError,KeyError,ArithmeticError) as exc:
                return failed("E_COMPUTE","Isotope harmonic model rejected: %s"%exc)
            checks.append("isotope_frequency_verified")

        # ---- 5) 收敛结论 ----
        if not scf_conv:
            if expected_type == "opt":
                message = "SCF 未收敛，几何优化在中途停止（已走 %d 步）" % opt_steps
            elif expected_type == "scan":
                message = "扫描中至少一个点的 SCF 未收敛，曲线不可靠"
            else:
                message = "SCF 未收敛（%s 个周期）" % data.get("cycles")
            return failed("E_NOCONV", message)

        if "opt" in expected_stages and not opt_conv:
            return failed("E_NOCONV",
                          "几何优化未收敛（%d 步后停止，未到达驻点）" % opt_steps)

        try:
            known = {name for v in split_rhf.VARIANTS for name in (v.opt, v.match)}
            expected_receipts = {split.opt if split_checkpoint else split.match} if split else set()
            if set(data) & known != expected_receipts:
                raise ValueError("missing or unrequested linked OPT/FREQ receipt")
            if split_checkpoint:
                xyz = split_rhf.parse_xyz(Path(prepared.abspath("output/final.xyz")))
                split_rhf.verify_opt_payload(data.get(split.opt), data, split_spec, xyz)
                checks.append(split.opt_check)
            elif split_binding is not None:
                from .registry import JobRegistry
                root, current = split_rhf.generation_layout(prepared.workdir)
                fresh = split_rhf.load_source(root, split_spec["options"][split.source], split_spec, JobRegistry)
                if fresh != split_binding:
                    raise ValueError("source changed during frequency calculation")
                split_rhf.verify_frequency(data, fresh)
                checks.append(split.freq_check)
                if fresh.get(split_rhf.b3lyp_linked_ir.OPTION) is True:
                    checks.append(split_rhf.b3lyp_linked_ir.CHECK)
            elif split_rhf.b3lyp_linked_ir.FIELD in data:
                raise ValueError("unrequested linked B3LYP IR receipt")
            elif (isinstance(data.get("freq_model"), dict)
                  and data["freq_model"].get("geometry_source") == split_rhf.ORIGIN):
                raise ValueError("unrequested linked OPT/FREQ geometry")
        except (ValueError, TypeError, OSError, KeyError, RuntimeError, ArithmeticError, protocol.ProtocolError) as exc:
            common.update(energy=None, frequencies=[], imaginary=[], thermo={})
            rejection = failed("E_COMPUTE", "linked OPT/FREQ result refused: %s" % exc)
            for key in ("freq_model", "geometry_source", "thermo_valid", "thermo_reason",
                        "ir_intensities", "ir_frequencies", "ir_model", "modes_path", "modes_count",
                        * (("hessian", "hessian_kind") if split is split_rhf.B3LYP else ())):
                rejection.extra.pop(key, None)
            return rejection

        success_converged = None
        if expected_type == "opt":
            success_converged = bool(opt_conv)
        elif expected_type == "scan":
            success_converged = bool(scan_conv)
        elif method in _MP2_METHODS or ccsd_method in _CCSD_METHODS or any(key in checks for key in ("casscf_verified","sa_casscf_verified","eom_ee_verified","uccsdt_gradient_verified")):
            success_converged = True

        checks.append("convergence")
        result = ok_result(task, converged=success_converged, **common)
        return finish(result)

    @staticmethod
    def _tdopt_result_problem(task, data, expected, energy):
        options = task.options or {}
        if (data.get("job_type") != "tdopt" or type(data.get("td_state")) is not int
                or data["td_state"] != options.get("td_state", 1)
                or data.get("td_solver") != options.get("td_solver", "tddft")
                or data.get("tdopt_converged") is not True
                or data.get("td_state_consistent") is not True):
            return "TD optimization state, solver or convergence was not verified"
        rows = data.get("td_trajectory")
        count = data.get("td_opt_steps")
        if (type(count) is not int or not 0 <= count <= options.get("maxsteps", 10)
                or not isinstance(rows, list) or len(rows) != count + 1):
            return "TD optimization trajectory length does not match the request"
        numeric = ("energy", "scf_energy", "excitation_energy_ev", "oscillator_strength", "gmax")
        for index, row in enumerate(rows):
            if (not isinstance(row, dict) or type(row.get("step")) is not int
                    or row["step"] != index
                    or any(type(row.get(k)) not in (int, float) or not math.isfinite(row[k])
                           for k in numeric)
                    or row["excitation_energy_ev"] <= 0 or row["gmax"] < 0
                    or row["oscillator_strength"] < 0
                    or not _reaction_geometry(row.get("xyz"), expected["symbols"])
                    or not math.isclose(row["energy"], row["scf_energy"]
                                        + row["excitation_energy_ev"] / 27.211386245988,
                                        rel_tol=0, abs_tol=1e-8)):
                return "TD optimization contains an invalid trajectory frame"
        first, last = rows[0], rows[-1]
        validated = {
            "energy": energy, "scf_energy": last["scf_energy"],
            "td_excitation_energy_ev": first["excitation_energy_ev"],
            "td_oscillator_strength": first["oscillator_strength"],
            "td_final_excitation_energy_ev": last["excitation_energy_ev"],
            "td_final_oscillator_strength": last["oscillator_strength"],
            "td_gradient_max": last["gmax"],
        }
        if (data.get("energy") != last["energy"] or last["gmax"] > 1e-3
                or any(type(data.get(k)) not in (int, float) or data[k] != value
                       for k, value in validated.items())):
            return "TD optimization endpoints disagree with the trajectory"
        return None

    @staticmethod
    def _reaction_problem(task, prepared, data, expected, energy, geometry):
        request = task.options or {}
        qst_method = request.get("ts_method")
        if qst_method in ("qst2", "qst3"):
            source = data.get("ts_guess_source")
            count = request.get("n_images", 11)
            if (data.get("ts_method") != qst_method
                    or data.get("interpolation") != request.get("interpolation", "idpp")
                    or type(data.get("n_images")) is not int or data["n_images"] != count
                    or _finite_number(data.get("ts_energy")) != energy
                    or any(_finite_number(data.get(label + "_energy")) is None
                           for label in ("reactant", "product"))):
                return "QST provenance or reference energies are missing or inconsistent"
            if task.job_type == "ts":
                if (not isinstance(source, str)
                        or source not in {f"{qst_method}:image:{n}" for n in range(1, count-1)}
                        or source != data.get("ts_selected_guess")):
                    return "QST source must identify the selected interior image"
            elif source != qst_method + ":input_ts":
                return "QST IRC source must identify the input saddle"
            if qst_method == "qst3" and _finite_number(data.get("intermediate_energy")) is None:
                return "QST3 intermediate energy is missing"
        imaginary = data.get("imaginary_frequencies")
        restart_count = data.get("restart_count", 0)
        if (type(restart_count) is not int or restart_count < 0
                or ((task.options or {}).get("restart") is True and restart_count == 0)):
            return "Invalid or missing reaction restart_count"
        if data.get("ts_converged") is not True:
            return "No converged transition state was verified"
        if (type(data.get("saddle_order")) is not int or data["saddle_order"] != 1
                or not isinstance(imaginary, list) or len(imaginary) != 1
                or type(imaginary[0]) not in (int, float)
                or not math.isfinite(imaginary[0]) or imaginary[0] >= 0):
            return "The Hessian does not verify exactly one imaginary frequency"
        gradient_max = _finite_number(data.get("gradient_max"))
        gradient_rms = _finite_number(data.get("gradient_rms"))
        if (gradient_max is None or not 0 <= gradient_max <= 4.5e-4
                or gradient_rms is None or not 0 <= gradient_rms <= gradient_max):
            return "The transition-state gradient does not verify a stationary point"
        if task.job_type == "ts":
            if data.get("ts_converged") is not True or not geometry.get("final"):
                return "The saddle optimization did not converge with a final geometry"
            try:
                _validate_xyz(prepared.abspath(geometry["final"]), expected["natoms"],
                              expected["symbols"])
            except ValueError as exc:
                return "Invalid transition-state geometry: %s" % exc
            return None

        if data.get("irc_complete") is not True:
            return "The IRC did not reach all requested minima"
        paths, endpoints = data.get("irc_path"), data.get("irc_endpoints")
        if not isinstance(paths, dict) or not isinstance(endpoints, dict):
            return "The IRC path or endpoints are missing"
        direction = (task.options or {}).get("direction", "both")
        for branch, endpoint_name in (("forward", "product"), ("reverse", "reactant")):
            if direction not in ("both", branch):
                continue
            rows = paths.get(branch)
            if not isinstance(rows, list) or len(rows) < 2:
                return "The %s IRC has fewer than two steps" % branch
            previous_energy, previous_length = energy, 0.0
            for step, row in enumerate(rows, 1):
                if (not isinstance(row, dict) or type(row.get("step")) is not int
                        or row["step"] != step):
                    return "The %s IRC contains a missing or duplicate step" % branch
                current = _finite_number(row.get("energy"))
                length = _finite_number(row.get("arc_length"))
                if (current is None or length is None or current >= previous_energy
                        or length <= previous_length
                        or not _reaction_geometry(row.get("geometry"), expected["symbols"])):
                    return "The %s IRC does not descend with increasing arc length" % branch
                previous_energy, previous_length = current, length
            endpoint = endpoints.get(endpoint_name)
            if not isinstance(endpoint, dict):
                return "The %s IRC minimum is missing" % branch
            end_energy = _finite_number(endpoint.get("energy"))
            if qst_method in ("qst2", "qst3"):
                ref = _finite_number(data.get(endpoint_name + "_energy"))
                rmsd = _finite_number(endpoint.get("rmsd_angstrom"))
                delta = _finite_number(endpoint.get("energy_error"))
                if (ref is None or end_energy is None or delta != abs(end_energy - ref)
                        or delta > qst.ENERGY_LIMIT or rmsd is None or not 0 <= rmsd <= qst.RMSD_LIMIT
                        or _finite_number(endpoint.get("reference_energy")) != ref):
                    return "QST IRC minimum does not match the expected endpoint"
            end_gradient = _finite_number(endpoint.get("gradient_max"))
            spectrum = endpoint.get("frequencies")
            if (not isinstance(spectrum, list) or not spectrum
                    or any(type(v) not in (float, int) or not math.isfinite(v) or v <= 0
                           for v in spectrum)
                    or _finite_number(endpoint.get("lowest_frequency")) != min(spectrum)):
                return "The %s IRC endpoint lacks a positive harmonic spectrum" % branch
            if (type(endpoint.get("saddle_order")) is not int or endpoint["saddle_order"] != 0
                    or end_energy is None or end_energy >= energy
                    or end_energy > previous_energy + 1e-9
                    or end_gradient is None or not 0 <= end_gradient <= 4.5e-4
                    or rows[-1].get("minimum_converged") is not True
                    or not _reaction_geometry(endpoint.get("final_geometry"), expected["symbols"])):
                return "The %s IRC endpoint did not verify a minimum below the saddle" % branch
        return None

    @staticmethod
    def _ccsd_result_problem(method, data, energy, natoms, prepared, stages):
        triples = method == "CCSD(T)"
        if (data.get("method") != method or data.get("ccsd_converged") is not True
                or data.get("ccsd_t") is not triples or data.get("scf_method") != "RHF"):
            return "CCSD 方法或 RHF/CCSD 收敛证据不一致"
        requested_stopping = prepared.meta.get("expected_ccsd_stopping")
        if requested_stopping:
            actual_stopping = data.get("ccsd_stopping_controls")
            try:
                actual = validation.validate_ccsd_stopping(
                    actual_stopping if isinstance(actual_stopping, dict) else {}, energy_only=True)
            except validation.InputError:
                actual = {}
            if actual != requested_stopping or actual_stopping != actual:
                return "CCSD applied stopping controls missing or different from requested"
        iterations = data.get("ccsd_iterations")
        if type(iterations) is not int or iterations < 0:
            return "CCSD 缺少有效迭代次数"
        scf_energy, ccsd, corr, total = (
            _finite_number(data.get(key)) for key in
            ("scf_energy", "ccsd_energy", "ccsd_correlation_energy", "total_energy"))
        if not triples and data.get("ccsd_t_correction") is not None:
            return "CCSD 结果混入微扰三重激发校正"
        correction = _finite_number(data.get("ccsd_t_correction")) if triples else 0.0
        if (None in (scf_energy, ccsd, corr, total, correction) or total != energy
                or not math.isclose(scf_energy + corr, ccsd, rel_tol=0, abs_tol=1e-9)
                or not math.isclose(ccsd + correction, total, rel_tol=0, abs_tol=1e-9)):
            return "CCSD 能量分量缺失或不一致"
        frozen = data.get("n_frozen")
        requested = (prepared.task.options or {}).get("frozen_core", "auto")
        if (type(frozen) is not int or frozen < 0
                or (type(requested) is int and frozen != requested)):
            return "CCSD 冻结核心证据缺失或与请求不一致"
        if prepared.meta.get("expected_ccsd_gradient"):
            gradient = data.get("gradient")
            mode = prepared.meta.get("ccsd_gradient_method")
            expected_gradient = (mode or "numeric_ccsd_t") if triples else "analytic"
            if (data.get("gradient_method") != expected_gradient
                    or data.get("gradient_units") != "hartree/bohr"
                    or not isinstance(gradient, list) or len(gradient) != natoms
                    or any(not isinstance(row, list) or len(row) != 3
                           or any(_finite_number(value) is None for value in row)
                           for row in gradient)):
                return "CCSD 缺少与方法匹配的有效梯度"
            if triples and mode:
                issue = validation.triples_gradient_problem(data, requested, mode)
                if issue:
                    return issue
            if triples and mode != "analytic":
                points = data.get("derivative_points")
                if (data.get("derivative_delta_bohr") != .005
                        or not isinstance(points, list)
                        or sum(isinstance(p, dict) and p.get("stage") == "final_gradient"
                               for p in points) != 6 * natoms
                        or any(not isinstance(p, dict) or p.get("status") != "converged"
                               or p.get("scf_converged") is not True or p.get("ccsd_converged") is not True
                               or _finite_number(p.get("ccsd_t_correction")) is None
                               or _finite_number(p.get("energy")) is None for p in points)):
                    return "CCSD(T) lacks converged total-energy displacement evidence"
        if "freq" in stages and data.get("opt_converged") is not False:
            if data.get("hessian_kind") != "numeric":
                return "CCSD 缺少数值 Hessian 证据"
            if triples:
                proof = data.get("hessian")
                count = 2 * (3 * natoms)**2
                if (not isinstance(proof, dict) or proof.get("delta_bohr") != .005
                        or proof.get("displacements") != count
                        or sum(p.get("stage") == "hessian" for p in data.get("derivative_points", [])) != count):
                    return "CCSD(T) lacks the full central-difference Hessian stencil"
                model = data.get("freq_model")
                source = "opt_final" if "opt" in stages else "external_input"
                if not isinstance(model, dict) or model.get("geometry_source") != source:
                    return "CCSD(T) lacks the expected frequency geometry provenance"
                linear = prepared.meta.get("expected_linear")
                if source == "opt_final":
                    rows = data.get("final_xyz")
                    if (not isinstance(rows, list) or len(rows) != natoms
                            or any(not isinstance(row, list) or len(row) != 4
                                   or not isinstance(row[0], str)
                                   or any(_finite_number(v) is None for v in row[1:])
                                   for row in rows)):
                        return "CCSD(T) lacks the optimized frequency geometry"
                    linear = _linearity([row[0] for row in rows], [row[1:] for row in rows])
                frequencies = data.get("frequencies")
                if (not isinstance(frequencies, list) or len(frequencies) != _expected_modes(natoms, linear)
                        or any(_finite_number(v) is None for v in frequencies)):
                    return "CCSD(T) frequency count does not match the final geometry"
                thermo = data.get("thermo")
                if (isinstance(thermo, dict) and thermo.get("valid") is True
                        and (source != "opt_final" or data.get("gradient_ok") is not True
                             or model.get("same_level") is not True)):
                    return "CCSD(T) thermochemistry lacks same-level stationary geometry evidence"
        if triples and "opt" in stages and (type(data.get("opt_converged")) is not bool
                or not isinstance(data.get("trajectory"), list) or not data["trajectory"]):
            return "CCSD(T) optimization did not produce an optimization trajectory"
        return None

    @staticmethod
    def _attach_extras(result, data, mode, fallback_reason, scf_conv, prepared=None,
                       imaginary=None, publish_td=True):
        freq_model = data.get("freq_model")
        curvature = data.get("curvature")
        thermo = PySCFEngine._clean_thermo(data.get("thermo"))
        raw_warnings = data.get("warnings")
        warnings = []
        if isinstance(raw_warnings, (list, tuple)):
            for item in raw_warnings:
                if isinstance(item, str) and item.strip():
                    warnings.append(item.strip())
        if prepared is not None and prepared.meta.get("source_scrf_note"):
            warnings.append(prepared.meta["source_scrf_note"])
        extras = {
            "backend": mode,
            "device": "gpu" if mode == "gpu" else "cpu",
            "nao": _strict_int(data.get("nao"), "nao", minimum=0)[0],
            "cart": _strict_bool(data.get("cart"), "cart")[0],
            "basis": data.get("basis"),
            "basis_name": data.get("basis_name"),
            "basis_source": data.get("basis_source"),
            "spherical": _strict_bool(data.get("spherical"), "spherical")[0],
            "ecp": _json_safe(data.get("ecp")),
            "ecp_core": _json_safe(data.get("ecp_core")),
            "xc": data.get("method"),
            "scf_cycles": _strict_int(data.get("cycles"), "cycles", minimum=0)[0],
            "scf_integral_model": clean_integral_model(data.get("scf_integral_model"))
                                  if data.get("job_type") == "sp" and scf_conv is True else None,
            "scf_converged": scf_conv,
            # 电子态/开壳层自旋证据：GUI 不展示，但报告和后续验收要能读。
            "charge": _strict_int(data.get("charge"), "charge")[0],
            "mult": _strict_int(data.get("mult"), "mult")[0],
            "spin": _strict_int(data.get("spin"), "spin", minimum=0)[0],
            "spin_square": _finite_number(data.get("spin_square")),
            "spin_expected": _finite_number(data.get("spin_expected")),
            "spin_deviation": _finite_number(data.get("spin_deviation")),
            "spin_contaminated": _strict_bool(data.get("spin_contaminated"),
                                              "spin_contaminated")[0],
            "spin_note": data.get("spin_note"),
            "scf_method": data.get("scf_method"),
            "engine_seconds": _finite_number(data.get("seconds")),
            "hessian": _json_safe(data.get("hessian")),
            "scf_seconds": _finite_number(data.get("scf_seconds")),
            "frequency_seconds": _finite_number(data.get("frequency_seconds")),
            "peak_rss_bytes": _strict_int(data.get("peak_rss_bytes"), "peak_rss_bytes", minimum=0)[0],
            "gpu_memory": _json_safe(data.get("gpu_memory")),
            "hessian_kind": data.get("hessian_kind"),
            "scf_grid": _strict_int(data.get("scf_grid"), "scf_grid", minimum=0)[0],
            "gpu_pool_reserved_bytes": _strict_int(data.get("gpu_pool_reserved_bytes"),
                                                   "gpu_pool_reserved_bytes", minimum=0)[0],
            "modes_path": PySCFEngine._modes_path(data, prepared),
            "modes_count": _strict_int(data.get("modes_count"), "modes_count",
                                       minimum=0)[0],
            "ir_frequencies": _number_list(data.get("ir_frequencies")),
            "ir_intensities": _number_list(data.get("ir_intensities")),
            "ir_units": data.get("ir_units"),
            "ir_method": data.get("ir_method"),
            # P1-3：红外不可用的原因要能传到 GUI；ok 时 ir_reason 为 None，
            # 由下面的 None 过滤跳过，旧 result 缺字段时也不会凭空出现。
            "ir_status": data.get("ir_status"),
            "ir_reason": data.get("ir_reason"),
            "ir_model": _json_safe(data.get("ir_model")),
            "homo_index": _strict_int(data.get("homo_index"), "homo_index",
                                      minimum=0)[0],
            "lumo_index": _strict_int(data.get("lumo_index"), "lumo_index",
                                      minimum=0)[0],
            "mo_energies": _number_list(data.get("mo_energies")),
            "grid": _strict_int(data.get("grid"), "grid", minimum=1)[0],
            "stationary_point": _json_safe(data.get("stationary_point")),
            "n_imaginary": len(imaginary or []),
            "curvature": curvature.get("class") if isinstance(curvature, dict)
                         else None,
            "gradient_max": _finite_number(data.get("gradient_max")),
            "gradient_rms": _finite_number(data.get("gradient_rms")),
            "gradient_ok": _strict_bool(data.get("gradient_ok"), "gradient_ok")[0],
            "gradient_units": data.get("gradient_units"),
            "freq_model": _json_safe(freq_model),
            "geometry_source": freq_model.get("geometry_source")
                               if isinstance(freq_model, dict) else None,
            "thermo_reason": data.get("thermo_reason"),
            "thermo_valid": thermo.get("valid"),
            "cubes": _json_safe(PySCFEngine._cube_list(data.get("cubes"), prepared)),
            "scan": _json_safe(data.get("scan")),
            # 溶剂证据：这次到底用了什么模型/介电常数/TD 响应。气相也会写
            # applied=false，便于报告直接引用，不用猜。
            "solvent_state": _json_safe(data.get("solvent_state")),
            "solvent_equilibrium": data.get("solvent_equilibrium")
                                   if isinstance(data.get("solvent_equilibrium"), bool)
                                   else None,
            "warnings": warnings,
        }
        # The legacy maximum remains a component diagnostic. Do not infer an
        # acceptance norm or migrate legacy classifications from that field.
        stages = prepared.meta.get("expected_stages") if prepared is not None else None
        if (result.ok and mode == "cpu" and isinstance(stages, (list, tuple))
                and "freq" in stages and data.get("job_type") in ("freq", "opt")):
            extras["stationarity_gradient"] = PySCFEngine._clean_stationarity_gradient(
                data.get("stationarity_gradient"), data.get("gradient_ok"))
        if publish_td:
            extras.update(
                td_method=data.get("td_method"),
                nstates=_strict_int(data.get("nstates"), "nstates", minimum=0)[0],
                excitations=_excitation_list(data.get("excitations")))
            extras.update({name: data.get(name) for name in (*TD_SPIN_FIELDS, "td_solver", "td_note")})
            td_mult = data.get("td_mult")
            if type(td_mult) is int and td_mult > 1:
                roots = _excitation_list(data.get("excitations"), preserve_diagnostics=True)
                verified = data.get("td_ms_verification") == TD_MS_VERIFIED
                if not verified:
                    # Legacy worker reports had a True flag without response evidence.
                    for root in roots:
                        root.update(diagnostic_only=True, diagnostic_reason="自旋投影 Ms 未验证")
                visible = [root for root in roots if not root.get("diagnostic_only")]
                extras.update(td_ms_verification=TD_MS_VERIFIED if verified else TD_MS_UNVERIFIED,
                              td_spin_conserving=True if verified else None,
                              td_all_excitations=roots, excitations=visible, nstates=len(visible))
                hidden = [str(root["index"]) for root in roots if root.get("diagnostic_only")]
                if hidden:
                    warnings.append("TD 根 %s 仅供诊断，已从默认光谱排除" % ", ".join(hidden))
        if data.get("job_type") == "td":
            extras.update({name: data.get(name) for name in (
                "scf_method", "spin_square", "spin_expected", "spin_deviation",
                "spin_contaminated", "spin_note",
            )})
        for key, value in extras.items():
            value = _json_safe(value)
            if value is None or value == [] or value == {}:
                continue
            result.extra[key] = value
        if data.get("method") in _MP2_METHODS:
            for name in MP2_RESULT_FIELDS:
                if name in data:
                    result.extra[name] = _json_safe(data[name])
        if prepared is not None:
            result.extra["gpu_status"] = _json_safe(prepared.meta.get("gpu_status"))
            result.extra["fallback_reason"] = fallback_reason or None

    @staticmethod
    def _modes_path(data, prepared):
        """worker 的 modes_file -> 本机绝对路径；文件必须真实存在。"""
        if prepared is None:
            return None
        raw = str(data.get("modes_file") or "").strip().replace(chr(92), "/").lstrip("/")
        if not raw or ".." in raw.split("/"):
            return None
        if not raw.startswith("output/"):
            raw = "output/" + raw
        path = prepared.abspath(raw)
        return path if os.path.isfile(path) else None

    def _geometry_from_files(self, prepared, data):
        geometry = {"final": None, "trajectory": None}
        files = data.get("files") if isinstance(data.get("files"), dict) else {}
        for key, fallback in (("final", "final.xyz"), ("trajectory", "traj.xyz")):
            rel = str(files.get(key) or "").strip().replace("\\", "/").lstrip("/")
            if rel.startswith("output/"):
                rel = rel[len("output/"):]
            if not rel:
                candidate = prepared.abspath("output/" + fallback)
                if os.path.isfile(candidate):
                    geometry[key] = "output/" + fallback
                continue
            if ".." in rel.split("/"):
                continue
            if os.path.isfile(prepared.abspath("output/" + rel)):
                geometry[key] = "output/" + rel
        return geometry

    @staticmethod
    def _cube_list(values, prepared):
        """worker 的 cubes -> extra.cubes；path 统一成 output/xxx，并确认文件真的存在。"""
        out = []
        if prepared is None or not isinstance(values, (list, tuple)):
            return out
        for item in values:
            if not isinstance(item, dict):
                continue
            rel = str(item.get("path") or "").strip().replace("\\", "/").lstrip("/")
            if rel.startswith("output/"):
                rel = rel[len("output/"):]
            if not rel or ".." in rel.split("/"):
                continue
            absolute = prepared.abspath("output/" + rel)
            if not os.path.isfile(absolute) or os.path.getsize(absolute) <= 0:
                continue
            entry = {"path": "output/" + rel,
                     "kind": str(item.get("kind") or "orbital"),
                     "label": str(item.get("label") or rel)}
            index = item.get("index")
            if isinstance(index, int) and not isinstance(index, bool):
                entry["index"] = index
            energy = item.get("mo_energy_ha")
            try:
                energy = float(energy) if energy is not None else None
            except (TypeError, ValueError):
                energy = None
            if energy is not None and math.isfinite(energy):
                entry["mo_energy_ha"] = energy
            out.append(entry)
        return out

    @staticmethod
    def _clean_stationarity_gradient(record, reported_ok):
        """Publish only the optional coherent native worker metric proof."""
        if (not isinstance(record, dict)
                or record.get("schema") != "molviz.stationarity-gradient/1"
                or record.get("units") != "hartree/bohr"
                or type(reported_ok) is not bool or record.get("ok") is not reported_ok):
            return None
        names = ("max_atom_norm", "max_atom_norm_tol", "rms_cartesian_components",
                 "rms_cartesian_components_tol", "diagnostic_max_cartesian_component")
        values = [record.get(key) for key in names]
        try:
            if any(type(x) not in (float, int) or not math.isfinite(x) or x < 0 for x in values):
                return None
        except OverflowError:
            return None
        maxima, max_lim, rms, rms_lim, comp = values
        # A three-component norm is at most sqrt(3) times the largest component.
        # Divide the atom norm so no finite component maximum can overflow the bound.
        component_floor = maxima / math.sqrt(3.0)
        if (min(max_lim, rms_lim) <= 0
                or (maxima <= max_lim and rms <= rms_lim) is not reported_ok
                or (comp > maxima and not math.isclose(comp, maxima, rel_tol=1e-13))
                or (component_floor > comp and not math.isclose(component_floor, comp, rel_tol=1e-13))
                or (rms > comp and not math.isclose(rms, comp, rel_tol=1e-13))):
            return None
        return {"schema": record["schema"], "units": record["units"],
                **dict(zip(names, values)), "ok": reported_ok}

    @staticmethod
    def _clean_thermo(value):
        out = {}
        if not isinstance(value, dict):
            return out
        for key, item in value.items():
            # valid/diagnostic_only 是结论位，只接受真正的布尔；worker 若写成
            # "false" 字符串，不能按 truthy 让 GUI 以为热化学可用。
            if str(key) in ("valid", "diagnostic_only"):
                if isinstance(item, bool):
                    out[str(key)] = item
                continue
            if isinstance(item, bool) or isinstance(item, str) or item is None:
                out[str(key)] = item
            elif isinstance(item, (int, float)):
                if math.isfinite(float(item)):
                    out[str(key)] = float(item)
        return out

    # ---------------------------------------------------------------- 进度
    def _scan_console(self, path, job_type, meta):
        text = self._read_tail(path)
        if not text:
            return 0, -1.0, ""
        step = 0
        found = _STEP_RE.findall(text)
        if found:
            step = max(int(value) for value in found)
        if job_type == "opt":
            try:
                maxsteps = int(meta.get("maxsteps") or 0) or 50
            except (TypeError, ValueError):
                maxsteps = 50
            if meta.get("freq") and ("FREQ-num" in text or "HESS " in text
                                     or "IR " in text):
                ir = _IR_RE.findall(text)
                if ir:
                    done, total = int(ir[-1][0]), int(ir[-1][1])
                    if total > 0:
                        fraction = min(0.99, 0.95 + 0.04 * done / float(total))
                        return step, fraction, "红外强度 %d/%d 原子分量" % (done, total)
                hess = _HESS_RE.findall(text)
                if hess:
                    done, total = int(hess[-1][0]), int(hess[-1][1])
                    if total > 0:
                        return step, min(0.95, 0.88 + 0.07 * done / float(total)), \
                            "优化完成，频率 / Hessian %d/%d" % (done, total)
                return step, 0.9, "优化完成，计算频率"
            if step:
                fraction = min(0.9, 0.05 + 0.85 * min(step, maxsteps) / float(maxsteps))
                return step, fraction, "优化第 %d 步（上限 %d）" % (step, maxsteps)
            return step, 0.03, "准备优化"
        if job_type == "freq":
            hess = _HESS_RE.findall(text)
            ir = _IR_RE.findall(text)
            if ir:
                done, total = int(ir[-1][0]), int(ir[-1][1])
                if total > 0:
                    fraction = min(0.99, 0.95 + 0.04 * done / float(total))
                    return step, fraction, "红外强度 %d/%d 原子分量" % (done, total)
            if hess:
                done, total = int(hess[-1][0]), int(hess[-1][1])
                if total > 0:
                    fraction = min(0.95, 0.05 + 0.9 * done / float(total))
                    return step, fraction, "频率 / Hessian %d/%d" % (done, total)
            return step, 0.02, "SCF 迭代中（频率）"
        if job_type == "td":
            # worker 的顺序：TD SCF ... -> TD <方法> 求解 N 个激发态 ...
            if "TD " in text:
                return step, 0.55, "求解 TD-DFT 激发态"
            return step, 0.15, "SCF 迭代中"
        if job_type == "orb":
            # worker 的顺序：ORB SCF ... -> ORB 导出 ... -> ORB cube 完成
            if "ORB 导出" in text or "ORB cube 完成" in text:
                return step, 0.7, "导出 cube 文件"
            return step, 0.15, "SCF 迭代中"
        if job_type == "scan":
            # worker 每个点打一行 "SCAN 点 i/N ..."；最后一个点完成后才有 SCAN 完成
            found = _SCAN_RE.findall(text)
            if found:
                done, total = int(found[-1][0]), int(found[-1][1])
                if total > 0:
                    fraction = min(0.97, 0.02 + 0.95 * min(done, total) / float(total))
                    if "SCAN 完成" in text:
                        return done, 0.99, "扫描完成（%d 点）" % total
                    return done, fraction, "扫描点 %d/%d" % (done, total)
            if "SCAN " in text:
                return 0, 0.02, "准备扫描"
            return 0, 0.02, "准备扫描"
        return step, -1.0, "SCF 迭代中" if not step else "运行中"

    @staticmethod
    def _read_tail(path, limit=65536):
        try:
            with open(path, "rb") as fh:
                fh.seek(0, os.SEEK_END)
                size = fh.tell()
                fh.seek(max(0, size - limit))
                data = fh.read()
        except OSError:
            return ""
        return data.decode("utf-8", "replace")

    # ---------------------------------------------------------------- cancel
    def cancel(self, prepared=None):
        if prepared is None:
            return False
        prepared.cancel.set()
        # 只终止该 prepared 自己持有的进程；尚未启动时只置取消事件，什么都不杀。
        # 这里保持非阻塞（GUI 线程会调用），完整清理由 run 循环里的 _terminate_process 完成。
        handles = prepared.meta.get("_handles") if isinstance(prepared.meta, dict) else None
        proc = handles.get("proc") if isinstance(handles, dict) else None
        if proc is not None:
            try:
                proc.terminate()
            except Exception:
                pass
        return True

    @staticmethod
    def _rel(path, prepared):
        try:
            return os.path.relpath(path, prepared.workdir).replace(os.sep, "/")
        except ValueError:
            return path.replace(os.sep, "/")

    @staticmethod
    def _tail(path, limit=1500):
        try:
            with open(path, "r", encoding="utf-8", errors="replace") as fh:
                return fh.read()[-limit:]
        except OSError:
            return ""
