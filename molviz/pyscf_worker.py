# -*- coding: utf-8 -*-
"""MolViz 的 PySCF 计算核心（由 engine/pyscf.py 用独立的 PySCF 环境启动）。

一次只算一个任务，输入输出都是 JSON，不依赖 MolViz 的其它模块，也不 import
tkinter / numpy 之外的 GUI 栈：

    python pyscf_worker.py job.json result.json

job.json（v2，见 _handoff/pyscf-job-contract.md）：
    {"atoms": [["C", 1.2, 0.0, -0.5], ...],   # 元素符号 + 埃
     "charge": 0, "mult": 1,
     "method": "B3LYP", "basis": "6-31G(d)",
     "job_type": "sp" | "opt" | "freq" | "td" | "orb" | "scan",
     "options": {"df": true, "grid": 3, "conv_tol": 1e-9, "max_cycle": 100,
                 "maxsteps": 50,          # opt 用
                 "freq": false,           # opt 收敛后接频率（Opt->Freq 接力）
                 "freq_method": "analytic",   # analytic | numeric
                 "nstates": 10,           # td 用：算几个激发态（1..50）
                 "tda": false,            # td 用：true=TDA、false=完整 TD-DFT
                 "mo": ["homo", "lumo"],  # orb 用：要导出的轨道（整数序号或 homo/lumo）
                 "grid": 80,              # orb 用：cube 采样点数（40..120）
                 "density": false,        # orb 用：额外导出电子密度 cube
                 "convergence": {"convergence_grms": 3e-4},     # geomeTRIC 判据
                 "kind": "bond", "indices": [1, 2],            # scan 用：扫什么（1 起算）
                 "points": [0.8, 0.9, 1.0, 1.1, 1.2],          # scan 用：目标值
                 "optimize": true,        # scan 用：其余自由度逐点松弛
                 "maxsteps": 50},         # scan 用：每点最大优化步数
     "solvent": {"model": "PCM", "solvent": "Ethanol", "eps": 24.852},
     "nproc": 8, "memory_mb": 12000, "device": "gpu"}

result.json（v2）见 _handoff/pyscf-job-contract.md §3；单位铁律：
坐标 埃、能量 Ha、梯度 Ha/Bohr、频率 cm^-1、时间 秒。

关键约定（见 _research/algorithm-roadmap.md §3.3.1）：
**Pople 基组（6-31G*、6-311G** 等）在 Gaussian 里是 6D 笛卡尔，PySCF 默认 5D
球谐**。所以 Pople 带极化函数时一律 cart=True，否则 66 原子的 11 聚体会从 418
个基函数变成 396 个，能量静默偏移。

2026-12-09（A1）：从「只支持 sp」扩到 sp/opt/freq + Opt->Freq 接力。
踩过的六个坑见契约文档 §5，实现里的关键点：
- geomeTRIC 用 kernel() 而不是 optimize()，否则拿不到 converged；
- 判据字典要展开成关键字参数，否则被 OptParams(**kwargs) 静默忽略；
- kernel() 结束后 mf 本身仍停在**初始几何**（geomeTRIC 拿的是 mf 的扫描器副本），
  末步的收敛密度/轨道要从回调里的 g_scanner 取，见 _find_last_scf()；
- harmonic_analysis / thermo 的返回值是 tuple，取 [0]。

2026-12-09（A3）：加 job_type="td"（TD-DFT / TD-HF / TDA 垂直激发，出 UV-Vis）。
- 激发态写在 result 顶层的新字段 td_method / nstates / excitations 里，
  适配器再塞进 extra（契约 §2 的 td 段）；
- energy 仍是 SCF 总能（Ha），激发能另给 eV；nm = 1239.841984 / eV；
- 开壳层（mult≠1）直接拒：PySCF 的 TDDFT 只对闭壳层参考成立；
- 溶剂：交给 PySCF 的 SCFWithSolvent.TDDFT()/TDA() 返回的非平衡响应求解器；
  拿不到溶剂模型时直接失败，绝不静默退气相。HF 走 TDHF，没有 TDDFT。

2026-12-09（A4）：加 job_type="orb"（导出 HOMO/LUMO/指定轨道 + 可选电子密度 cube）。
- SCF 复用现有 _prepare_method（DF、cart、溶剂、device 都照旧），算完再导 cube；
- options.mo 的元素是 1 起算的轨道序号或 "homo"/"lumo"（最多 8 个）；
  options.grid 在 orb 里是 **cube 采样点数**（40..120，默认 80），不是 DFT 网格等级
  （orb 的 SCF 固定 grids.level=4，见 _dft_grid_level）；
- cube 写在作业目录 output/ 下：homo.cube / lumo.cube / mo_<序号>.cube / density.cube；
  result["cubes"][].path 只写文件名（相对 output/），适配器补 "output/" 前缀（同 files）；
- 只支持闭壳层（mult=1）：开壳层 alpha/beta 两套轨道暂时不导。

2026-12-09（A5）：加 job_type="scan"（势能面扫描，实现全在 molviz/scan.py）。
- options 里 kind/indices/points/optimize/maxsteps；indices **1 起算**（与界面里的
  原子序号一致），进 scan.scan() 前统一减 1；
- scan 每个点自己建 mf（不经过 _prepare_method），但 options 里的
  grid/conv_tol/max_cycle/df 会原样传给 scan.scan() 并用于每点 SCF；
  请求溶剂模型时直接 E_USAGE，绝不降级成气相；
- 每个点返回后，worker 用点自带的 geometry 独立重算约束偏差（_scan_constraint_recheck），
  只信重算结果：写入 points[].value/deviation/constraint_ok，不沿用 scan.py 的字段；
- result["energy"] 取验收通过点里的最低点，result["scf_converged"] 取所有点 SCF 是否都收敛，
  result["scan"]["all_converged"] 才是"每个点都优化+SCF 收敛+约束重算通过"的总判据；
  有约束超差的点时 final.xyz 一律不写，_validate_result 按 E_NOCONV 拒绝整条曲线；
- 进度行格式 "SCAN 点 i/N ..." 被 engine/pyscf.py 的 _scan_console() 用正则抓。
"""

from __future__ import annotations

import json
import math
import os
import re
import sys
import time
import traceback
import warnings

import numpy as np

if __name__ == "__main__" and not __package__:
    import uccsdt_gradient, rhf_analytic_ir, shared_numeric_ir, rhf_opt_freq as split_rhf
    import basis as basis_library
    import qst
    import eom_bond_derivative, static_beta_tensor, analytic_beta
    import static_alpha, static_beta, casscf_sp, eom_ee, sa_casscf, ccsdt_ecp, ccsd_t_alpha
    import rks_static_alpha
    import static_raman, hessian_experiment, raman_analytic, packed_static_alpha, rks_analytic_alpha, alpha_solver_route
    import tdopt_anchor, tdopt_curvature, tdopt_harmonic_00, tdopt_fc_progression
    import td_emission, pcm_fixed_cavity, td_relaxed_dipole, td_analytic_gradient, raman_all_modes, isotope_harmonics
    from scf_provenance import clean_integral_model, describe_integral_model
    from validation import (InputError, TD_MS_UNVERIFIED, TD_MS_VERIFIED,
                            exact_int, td_spectrum_problem, linear_geometry,
                            native_scf_conv_tol, native_scf_df, native_scf_max_cycle, validate_hf_reference)
else:
    from molviz import uccsdt_gradient, rhf_analytic_ir, shared_numeric_ir, rhf_opt_freq as split_rhf
    from molviz import basis as basis_library
    from molviz import eom_bond_derivative, static_beta_tensor, analytic_beta
    from molviz import qst, rks_static_alpha, static_alpha, static_beta, static_raman, td_emission, casscf_sp, hessian_experiment, eom_ee, raman_analytic, packed_static_alpha, rks_analytic_alpha, alpha_solver_route, sa_casscf, ccsdt_ecp, ccsd_t_alpha
    from molviz import tdopt_anchor, tdopt_curvature, tdopt_harmonic_00, tdopt_fc_progression
    from molviz import pcm_fixed_cavity, td_relaxed_dipole, td_analytic_gradient, raman_all_modes, isotope_harmonics
    from molviz.scf_provenance import clean_integral_model, describe_integral_model
    from molviz.validation import (InputError, TD_MS_UNVERIFIED, TD_MS_VERIFIED,
                                   exact_int, td_spectrum_problem, linear_geometry,
                                   native_scf_conv_tol, native_scf_df, native_scf_max_cycle, validate_hf_reference)

#: 玻尔半径（埃 / Bohr）
BOHR = 0.52917721092
#: 1 Hartree = 627509.5 cal/mol，用于把熵从 Ha/K 换成 cal/(mol K)
HARTREE2CAL = 627509.5024
#: 1 Hartree = 627.5095 kcal/mol（扫描曲线的相对能量）
HARTREE2KCAL = 627.5094740631
T_KELVIN = 298.15
P_PASCAL = 101325.0

_XC = {
    "B3LYP": "b3lyp",
    "B3LYP5": "b3lyp5",
    "PBE0": "pbe0",
    "PBE": "pbe",
    "M06-2X": "m06-2x",
    "M06-L": "m06-l",
    "WB97XD": "wb97x-d",
    "WB97X-D": "wb97x-d",
    "CAM-B3LYP": "cam-b3lyp",
    "TPSSh": "tpssh",
}

#: geomeTRIC 的收敛判据关键字（只认这些，其余一律忽略并告警，见契约坑 3）。
_CONV_KEYS = ("convergence_energy", "convergence_grms", "convergence_gmax",
              "convergence_drms", "convergence_dmax")

#: 支持的任务类型。td = TD-DFT / TDA 垂直激发（UV-Vis）；orb = 导出轨道/密度 cube。
_JOB_TYPES = ("sp", "opt", "freq", "td", "orb", "scan", "ts", "irc", "tdopt")

#: Hartree -> eV（CODATA 2018，pyscf.data.nist 用的是同一套常数）
HARTREE2EV = 27.211386245988
#: hc，波长(nm) = HC_EV_NM / 能量(eV)
HC_EV_NM = 1239.841984
#: TD-DFT 激发态数：默认值与上限（契约 §2 的 options.nstates）
TD_DEFAULT_STATES = 10
TD_MAX_STATES = 50

#: orb：cube 三轴采样点数，默认 80，允许 40..120（契约 §9 的 options.grid）
ORB_DEFAULT_GRID = 80
ORB_MIN_GRID = 40
ORB_MAX_GRID = 120
#: orb：一次最多导出几个轨道（不含电子密度 cube）
ORB_MAX_MOS = 8
#: orb：cube 盒子外扩（Bohr）。轨道与密度用同一盒子，方便叠加等值面。
ORB_BOX_MARGIN = 4.0
#: orb：SCF 用固定 DFT 网格等级（orb 的 options.grid 是 cube 采样点数，不是网格等级）
ORB_SCF_GRID = 4


# --------------------------------------------------------------------------- 基础
class JobError(Exception):
    """带错误码的计算失败（main() 会写进 result.json 的 error.code）。"""

    def __init__(self, message, code="E_COMPUTE"):
        super().__init__(message)
        self.code = code


def _configure_stdout():
    """Windows 控制台默认 code page 下中文会乱码；适配器按 UTF-8 读日志。"""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    try:
        sys.stdout.reconfigure(line_buffering=True)
    except Exception:
        pass


def log(message):
    """进度行：消息在前、时间戳在后。

    适配器（engine/pyscf.py 的 _STEP_RE / _HESS_RE）用 ^OPT step N、^FREQ-num N/M
    这类行首正则抓进度，所以时间戳只能放在行尾，不能加 "[MolViz ...]" 前缀。
    """
    sys.stdout.write("%s  [%s]\n" % (message, time.strftime("%H:%M:%S")))
    sys.stdout.flush()


def _as_bool(value, default=False):
    if value is None:
        return default
    if isinstance(value, str):
        return value.strip().lower() in ("1", "true", "yes", "on", "y", "t")
    return bool(value)


def basis_name(name):
    entry = basis_library.lookup(name)
    return entry.backend_name if entry else basis_library.key(name)


def needs_cart(name):
    entry = basis_library.lookup(name)
    if entry:
        return not entry.spherical
    # Retain the legacy helper's convention for unregistered Pople names.
    name = basis_library.key(name).replace("+", "")
    return name.startswith(("6-31g", "6-311g", "3-21g")) and "*" in name


def ecp_for_basis(basis, symbols):
    """按元素探测基组自带的 ECP；返回 {元素: 基组名} 或 None。

    实际探测在 validation.probe_ecp 里：没有 ECP 的全电子基组和"基组/ECP 库
    加载失败"必须区分，不能像旧版那样一律 continue 当成全电子。
    """
    if __name__ == "__main__" and not __package__:
        from validation import probe_ecp
    else:
        from molviz.validation import probe_ecp
    with warnings.catch_warnings():
        # 探测不存在的 ECP 时 PySCF 会建议装 basis-set-exchange；这是探测噪音。
        warnings.simplefilter("ignore")
        ecp, _core = probe_ecp(basis, symbols)
    return ecp


#: 只有常规闭壳层 MP2 和 RI-MP2 进入独立的相关计算分支。
_UNSUPPORTED_METHOD_MARKERS = ("MP2",)


def _validate_method_name(method):
    """在真正建 SCF 之前验证方法名；返回 (kind, xc)。

    PySCF 对未知 XC 名的报错发生在很后面（有时只在 SCF 第一次求值时），
    所以这里用 libxc 的解析器提前拦截。HF 不需要解析 XC。
    """
    m = str(method or "B3LYP").strip()
    up = m.upper().replace(" ", "")
    if up in ("CCSD", "CCSD(T)", "CCSD-T"):
        return "ccsd", "CCSD" if up == "CCSD" else "CCSD(T)"
    if up in ("MP2", "RI-MP2"):
        return "mp2", up
    if up in ("HF", "RHF", "UHF", "SCF"):
        return "hf", "hf"
    if any(marker in up for marker in _UNSUPPORTED_METHOD_MARKERS):
        raise JobError(
            "方法 %r 目前没有实现（本后端只有 HF 和 DFT）；"
            "请改用 B3LYP、PBE0、M06-2X、wB97XD 等 DFT 方法" % (m,),
            "E_USAGE")
    xc = _XC.get(m, _XC.get(up, m.lower()))
    try:
        from pyscf import dft
        parser = getattr(dft.libxc, "parse_xc", None)
        if parser is not None:
            parser(xc)
    except Exception as exc:
        raise JobError(
            "当前 PySCF 不支持方法 %r（解析为 XC=%r）：%s: %s"
            % (m, xc, type(exc).__name__, exc),
            "E_USAGE")
    return "dft", xc


def method_kind(method):
    kind, name = _validate_method_name(method)
    if kind in ("mp2", "ccsd"):
        raise JobError(name + " requires a separate RHF reference", "E_USAGE")
    return kind, name


def _to_numpy(obj):
    """cupy 数组不能隐式转 numpy（会 TypeError），这里显式转。"""
    if isinstance(obj, (list, tuple)):
        return np.asarray([_to_numpy(item) for item in obj])
    mod = (type(obj).__module__ or "").split(".")[0]
    if mod in ("cupy", "cupyx"):
        import cupy
        return cupy.asnumpy(obj)
    getter = getattr(obj, "get", None)
    if callable(getter) and hasattr(obj, "shape") and not isinstance(obj, np.ndarray):
        # gpu4pyscf 的 CPArrayWithTag 等 cupy 子类，.get() 不经过 __array__
        return np.asarray(getter())
    return np.asarray(obj)


def _mol_xyz(mol):
    """gto.Mole -> [[符号, x, y, z], ...]，单位埃。PySCF 的 atom_coord 是 Bohr。"""
    coords = np.asarray(mol.atom_coords(), dtype=float) * BOHR
    out = []
    for i in range(mol.natm):
        out.append([mol.atom_pure_symbol(i)] + [round(float(v), 8) for v in coords[i]])
    return out


def _write_xyz(path, atoms, comment=""):
    lines = [str(len(atoms)), comment]
    for row in atoms:
        lines.append("%-2s %14.8f %14.8f %14.8f" % (row[0], row[1], row[2], row[3]))
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write("\n".join(lines) + "\n")


def _write_traj_xyz(path, frames, comments=None):
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        for index, atoms in enumerate(frames):
            note = comments[index] if comments and index < len(comments) else "frame %d" % index
            handle.write("%d\n%s\n" % (len(atoms), note))
            for row in atoms:
                handle.write("%-2s %14.8f %14.8f %14.8f\n"
                             % (row[0], row[1], row[2], row[3]))


# --------------------------------------------------------------------- 建分子 / 方法
def _build_mol(spec):
    from pyscf import gto

    raw = spec.get("atoms") or []
    if not isinstance(raw, (list, tuple)) or not raw:
        raise JobError("job.json 里没有 atoms", "E_USAGE")
    atoms = []
    for row in raw:
        try:
            sym = basis_library.periodic.norm(row[0])
            xyz = (float(row[1]), float(row[2]), float(row[3]))
        except (IndexError, TypeError, ValueError):
            raise JobError("atoms 行格式不对（要 [符号, x, y, z]）：%r" % (row,), "E_USAGE")
        atoms.append((sym, xyz))

    if __name__ == "__main__" and not __package__:
        from validation import electron_count, validate_charge_mult
    else:
        from molviz.validation import electron_count, validate_charge_mult

    name = spec.get("basis") or "6-31G(d)"
    route = spec.get("route") or ""
    options = spec.get("options") or {}
    symbols = [row[0] for row in atoms]
    try:
        basis_library.validate_route(route, spec.get("method"), name)
        entry, spherical, core = basis_library.resolve(
            name, symbols, route, spec, str(spec.get("job_type") or "sp").lower())
        if "spherical" in spec and spec["spherical"] is not spherical:
            raise ValueError("job.json 球谐/笛卡尔约定与基组和 route 不一致")
        charge = exact_int(spec.get("charge", 0), "charge")
        mult = exact_int(spec.get("mult", 1), "mult")
        nelec = electron_count(symbols, core, charge)
        validate_charge_mult(charge, mult, nelec)
        basis = entry.backend_name if entry else basis_library.key(name)
        if entry:
            orbital = basis
            ecp = {sym: entry.ecp[sym] for sym in core if core[sym]}
        else:
            orbital = {sym: basis_library.require(shells, [sym]).backend_name
                       if isinstance(shells, str) else shells
                       for sym, shells in spec["gen_basis"].items()}
            ecp = {sym: basis_library.require(data, [sym]).ecp[sym]
                   if isinstance(data, str) else data
                   for sym, data in (spec.get("gen_ecp") or {}).items()}
        for sym, potential in ecp.items():
            native = gto.basis.load_ecp(potential, sym) if isinstance(potential, str) else potential
            if not native or native[0] != core[sym]:
                raise ValueError("元素 %s 的 PySCF ECP 芯电子数与输入模型不一致" % sym)
        cart = not spherical
        mol = gto.M(atom=atoms, basis=orbital, cart=cart, ecp=ecp or None, unit="Angstrom",
                    charge=charge, spin=mult - 1, verbose=int(options.get("verbose", 0) or 0))
        if mol.nelectron != nelec:
            raise ValueError("PySCF 的电子数与输入模型不一致")
    except (ValueError, TypeError, RuntimeError, KeyError) as exc:
        raise JobError(str(exc), "E_USAGE") from exc

    mol.max_memory = int(spec.get("memory_mb") or 8000)
    return mol, basis, cart, charge, mult


def _load_solvent_module():
    """拿 molviz/solvent.py（PCM/SMD 的实现归另一个代理，这里只调用）。"""
    here = os.path.dirname(os.path.abspath(__file__))
    try:
        from . import solvent as _solvent          # 作为包被 import 时
    except Exception:
        if here not in sys.path:
            sys.path.insert(0, here)
        try:
            import solvent as _solvent             # 作为脚本运行时（同目录）
        except Exception as exc:
            raise JobError("找不到 solvent.py（PCM/SMD 支持）：%s" % exc)
    return _solvent


def _dft_grid_level(spec, options):
    """DFT 网格等级。orb 的 options.grid 是 cube 采样点数，不能当网格等级用。

    注意：0 是合法等级（PySCF 的最粗网格），不能写 `or 3` 把 0 静默改成 3。
    """
    if str(spec.get("job_type") or "").strip().lower() == "orb":
        return ORB_SCF_GRID
    raw = options.get("grid", 3)
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return 3
    try:
        if isinstance(raw, bool):
            raise TypeError
        if isinstance(raw, float) and not raw.is_integer():
            raise ValueError
        level = int(str(raw).strip()) if isinstance(raw, str) else int(raw)
    except (TypeError, ValueError):
        raise JobError("options.grid 必须是 0..9 的整数，收到 %r" % (raw,), "E_USAGE")
    if not 0 <= level <= 9:
        raise JobError("options.grid 必须在 0..9，收到 %d" % (level,), "E_USAGE")
    return level


def _check_hf_reference(spec):
    try:
        validate_hf_reference(spec.get("method"), spec.get("mult", 1))
    except InputError as exc:
        raise JobError(str(exc), "E_USAGE") from exc


def _build_mf(mol, spec, options):
    """建 SCF 对象（未加溶剂、未上 GPU）。"""
    from pyscf import scf, dft

    _check_hf_reference(spec)
    kind, xc = method_kind(spec.get("method"))
    mult = int(spec.get("mult", 1) or 1)
    if kind == "hf":
        mf = scf.RHF(mol) if mult == 1 else scf.UHF(mol)
    else:
        mf = dft.RKS(mol) if mult == 1 else dft.UKS(mol)
        mf.xc = xc
        mf.grids.level = _dft_grid_level(spec, options)
        if split_rhf.b3lyp_link.selected(options):
            split_rhf.b3lyp_link.configure(mf)
    if _as_bool(options.get("df", True), True):
        auxbasis = options.get("auxbasis")
        mf = mf.density_fit(auxbasis=None if auxbasis in (None, "", "auto") else auxbasis)
    mf.conv_tol = float(options.get("conv_tol", 1e-9) or 1e-9)
    mf.max_cycle = int(options.get("max_cycle", 100) or 100)
    return mf, kind, xc


def _hf_integral_model(mf):
    """Describe actual CPU HF SCF after kernel, independent of requested options."""
    try:
        from pyscf.df.df_jk import _DFHF
        from pyscf.scf.hf import RHF
        from pyscf.scf.uhf import UHF
        if not isinstance(mf, (RHF, UHF)):
            return None
        df_obj = getattr(mf, "with_df", None)
        if isinstance(mf, _DFHF):
            # Missing metadata or a J-only path does not identify our full DF model.
            if df_obj is None or getattr(mf, "only_dfj", None) is not False:
                return None
            auxmol = getattr(df_obj, "auxmol", None)
            return clean_integral_model({"kind": "density_fitting",
                                         "auxiliary_basis": getattr(auxmol, "basis", None)})
        if df_obj is None:
            return {"kind": "conventional"}
    except Exception:
        # Metadata introspection must not change whether a calculation succeeds.
        return None
    return None


def _spin_report(mf, mol):
    """Describe the converged unrestricted determinant (spin is 2S)."""
    method = "UKS" if mf.istype("UKS") else "UHF" if mf.istype("UHF") else None
    if method is None:
        raise JobError("开壳层 SCF 未使用 UHF/UKS，拒绝发布自旋结果", "E_COMPUTE")
    try:
        measured = float(_to_numpy(mf.spin_square()[0]))
    except Exception as exc:
        raise JobError("自旋报告失败（%s）：%s: %s"
                       % (method, type(exc).__name__, exc), "E_COMPUTE") from exc
    if not math.isfinite(measured):
        raise JobError("自旋报告的 <S²> 非有限", "E_COMPUTE")

    spin = int(mol.spin)
    s = spin / 2
    expected = s * (s + 1)
    deviation = measured - expected
    if method == "UKS":
        contaminated = deviation > 0.50
        note = ("UKS 的 <S²> 来自 Kohn–Sham 单行列式，偏差 > 0.50 仅提示，"
                "不能按 UHF 阈值判定实际波函数的自旋污染。")
    else:
        contaminated = deviation > 0.10
        severity = "严重自旋污染" if deviation > 0.50 else (
            "明显自旋污染" if contaminated else "未超过 UHF 自旋污染提示线")
        note = "%s（UHF，提示线 0.10，严重线 0.50）。" % severity
    return {
        "method": method, "charge": int(mol.charge), "mult": spin + 1, "spin": spin,
        "s_squared": measured, "expected_s_squared": expected, "deviation": deviation,
        "contaminated": contaminated, "note": note,
    }


def _record_spin(mf, mol, result, warnings):
    if not mol.spin:
        return
    report = _spin_report(mf, mol)
    if report["mult"] != result["mult"]:
        raise JobError("SCF 实际多重度与任务请求不一致", "E_COMPUTE")
    result.update(scf_method=report["method"], spin_square=report["s_squared"],
                  spin_expected=report["expected_s_squared"],
                  spin_deviation=report["deviation"],
                  spin_contaminated=report["contaminated"], spin_note=report["note"])
    if report["contaminated"]:
        warnings.append("%s <S²>=%.6f，期望 %.6f，偏差 %+.6f。%s"
                        % (report["method"], report["s_squared"], report["expected_s_squared"],
                           report["deviation"], report["note"]))


def _apply_solvent(mf, spec, quiet=False):
    """把 SCF 包成溶剂化版本；所有「不能算」的情况都转成 E_USAGE。

    这里的 ValueError 全部来自模型名/介电常数/SMD 后端这类用户可见的用法问题，
    不能落到 E_COMPUTE（那会让人以为是数值失败）。
    """
    info = spec.get("solvent")
    if not info:
        return mf
    mod = _load_solvent_module()
    if isinstance(info, str):
        info = {"model": "IEF-PCM", "solvent": info}
    info = dict(info)
    if not info.get("model"):
        info["model"] = "IEF-PCM"
    try:
        info["model"] = mod.resolve_model(info["model"])
    except ValueError as exc:
        raise JobError(str(exc), "E_USAGE") from exc
    if info.get("eps") is None and not info.get("solvent"):
        raise JobError("solvent 里既没有 eps 也没有溶剂名：%r" % (info,), "E_USAGE")
    # 契约：「eps 给数值则直接用」——只给溶剂名时按溶剂表补 eps。
    # SMD 例外：它的默认 eps 来自 MNSOL 描述符表，必须让 apply_pcm 去取，
    # 不能先用 Gaussian 的溶剂表覆盖（两者可能不完全相同）。
    if (str(info.get("model") or "").upper() != "SMD"
            and info.get("eps") is None and info.get("solvent")):
        try:
            found = mod.lookup(info["solvent"])
        except Exception:
            found = None
        if found:
            if found.get("eps") is not None:
                info["eps"] = found["eps"]
            info.setdefault("solvent_key", found.get("key"))
        else:
            log("溶剂 %r 不在溶剂表里，交给 apply_pcm 判断（可能因为没有 eps 而报错）"
                % (info["solvent"],))
    # 非平衡溶剂化要用的光学介电常数：显式值优先，其次 MNSOL 折射率平方。
    # 查不到就留空——由 TD 分支在真正需要时报 E_USAGE，绝不悄悄用水的 1.78。
    try:
        eps_optical, source = mod.optical_eps(info)
    except ValueError as exc:
        raise JobError(str(exc), "E_USAGE") from exc
    if eps_optical is not None:
        info["eps_optical"] = eps_optical
        info["eps_optical_source"] = source
    else:
        info["eps_optical"] = None
        info["eps_optical_source"] = None
    try:
        wrapped = mod.apply_pcm(mf, info)
    except ValueError as exc:
        raise JobError(str(exc), "E_USAGE") from exc
    # SMD 的 eps 由 PySCF 从 MNSOL 描述符表里取，进来时 info['eps'] 可能是空。
    # 把实际生效的值回填，保证 solvent_state / 结果验收看到的是真值。
    if info.get("eps") is None:
        ws = getattr(wrapped, "with_solvent", None)
        used = getattr(ws, "eps", None) if ws is not None else None
        if used is not None:
            try:
                info["eps"] = float(used)
            except (TypeError, ValueError):
                pass
    spec["_solvent_info"] = info
    if not quiet:
        log("溶剂: %s / %s eps=%s eps_optical=%s(%s)"
            % (info.get("model"), info.get("solvent") or "?", info.get("eps"),
               info.get("eps_optical"), info.get("eps_optical_source")))
    return wrapped


def _solvent_equilibrium(options, job_type, has_solvent):
    """解析 options.solvent_equilibrium。

    返回 None（不适用）/ True（平衡）/ False（非平衡）。TD + 溶剂缺省是
    非平衡（PySCF 的默认物理）。其它任务带这个键、或不是布尔值，都算用法错误。
    """
    raw = options.get("solvent_equilibrium")
    if raw is None:
        return False if (job_type == "td" and has_solvent) else None
    if not isinstance(raw, bool):
        raise JobError("options.solvent_equilibrium 必须是 true/false，收到 %r"
                       % (raw,), "E_USAGE")
    if not has_solvent:
        raise JobError("solvent_equilibrium 只对带溶剂的任务有意义，当前任务没有溶剂",
                       "E_USAGE")
    if job_type != "td":
        raise JobError("solvent_equilibrium 只对 td 任务有意义（job_type=%s）"
                       % job_type, "E_USAGE")
    return raw


def _solvent_state(info, equilibrium):
    """result.solvent_state：这次计算实际用了什么溶剂模型（始终存在）。"""
    if not info:
        return {
            "applied": False, "model": None, "solvent": None, "solvent_key": None,
            "eps": None, "eps_optical": None, "eps_optical_source": None,
            "equilibrium": None, "td_response": None, "td_solver": None,
            "label": "气相（无溶剂）",
        }
    mod = _load_solvent_module()
    eps_optical = info.get("eps_optical")
    source = info.get("eps_optical_source")
    td_response = None
    if equilibrium is True:
        td_response = "equilibrium"
    elif equilibrium is False:
        td_response = "non-equilibrium"
    shown = dict(info)
    shown["equilibrium"] = equilibrium
    try:
        label = mod.describe(shown)
    except Exception:
        label = "%s / %s" % (info.get("model"), info.get("solvent") or "?")
    return {
        "applied": True,
        "model": info.get("model") or "IEF-PCM",
        "solvent": info.get("solvent"),
        "solvent_key": info.get("solvent_key"),
        "eps": info.get("eps"),
        "eps_optical": eps_optical,
        "eps_optical_source": source,
        "equilibrium": equilibrium,
        "td_response": td_response,
        "td_solver": None,
        "label": label,
    }


def _device_name(spec):
    return str(spec.get("device") or "cpu").strip().lower() or "cpu"


def _apply_device(mf, spec, quiet=False):
    device = _device_name(spec)
    if device == "cpu":
        return mf
    if device != "gpu":
        raise JobError("device 只支持 cpu / gpu，收到 %r" % (device,), "E_USAGE")
    if not hasattr(mf, "to_gpu"):
        raise JobError("device=gpu，但当前 PySCF 环境没有 gpu4pyscf（mf.to_gpu 不存在）",
                       "E_COMPUTE")
    if not quiet:
        log("device: gpu（gpu4pyscf）")
    converted = mf.to_gpu()
    if getattr(converted, "device", None) != "gpu":
        raise JobError("GPU SCF 对象未报告 GPU 设备", "E_COMPUTE")
    return converted


def _prepare_method(mol, spec, options, quiet=False):
    """建方法：SCF(+DF) -> 溶剂 -> 设备。"""
    mf, kind, xc = _build_mf(mol, spec, options)
    mf = _apply_solvent(mf, spec, quiet=quiet)
    mf = _apply_device(mf, spec, quiet=quiet)
    return mf, kind, xc


def _run_static_alpha(mf, mol, *, frozen_rks=None, center_grid=None):
    """Use the same converged zero-field density at all 12 electronic fields."""
    from pyscf import scf

    label = "B3LYP RKS" if frozen_rks is not None else "RHF"
    coords = mol.atom_coords()
    origin = coords.mean(axis=0)
    with mol.with_common_orig(origin):
        pos = mol.intor_symmetric("int1e_r", comp=3)
    nuc = np.asarray(mol.atom_charges()) @ (coords-origin)
    overlap = np.asarray(mf.get_ovlp())
    h0 = np.asarray(mf.get_hcore())
    dm0 = np.asarray(mf.make_rdm1())
    occ0 = np.asarray(mf.mo_coeff)[:, np.asarray(mf.mo_occ) == 2]
    tol = float(mf.conv_tol)

    def point(obj, f, electronic_energy):
        if not obj.converged or not np.isfinite(electronic_energy):
            raise JobError("Finite-field %s point did not converge: %s" % (label, list(f)), "E_NOCONV")
        occupied = np.asarray(obj.mo_occ) == 2
        if not occupied.any() or occupied.all():
            raise JobError("Finite-field %s requires both occupied and virtual orbitals" % label, "E_USAGE")
        orbitals = np.asarray(obj.mo_coeff)[:, occupied]
        if orbitals.shape != occ0.shape:
            raise JobError("Finite-field occupied space changed dimension", "E_NOCONV")
        gap = float(np.min(np.asarray(obj.mo_energy)[~occupied]) -
                    np.max(np.asarray(obj.mo_energy)[occupied]))
        grad = float(np.linalg.norm(obj.get_grad(obj.mo_coeff, obj.mo_occ)))
        align = float(np.min(np.linalg.svd(occ0.T @ overlap @ orbitals, compute_uv=False)))
        mu = nuc-np.einsum("xij,ji->x", pos, obj.make_rdm1())
        record = dict(scf_converged=True, orbital_grad_norm=grad,
                      homo_lumo_gap_hartree=gap, occupied_overlap_min=align,
                      energy_hartree=float(electronic_energy - f @ nuc),
                      dipole_e_bohr=mu.tolist())
        try:
            static_alpha._point(record)
        except ValueError as exc:
            raise JobError("Finite-field %s failed at %s: %s" % (label, list(f), exc), "E_NOCONV") from exc
        return record

    try:
        if frozen_rks is not None:
            frozen_rks.check(mf, center_grid)
        base = point(mf, np.zeros(3), mf.e_tot)
        if frozen_rks is not None:
            base["quadrature_sha256"] = frozen_rks.check(mf, center_grid)
        samples = []
        for h in (static_alpha.FIELD_AU, static_alpha.FIELD_AU/2):
            for axis in range(3):
                for sign in (-1, 1):
                    f = np.zeros(3)
                    f[axis] = sign*h
                    if frozen_rks is None:
                        candidate = scf.RHF(mol)
                    else:
                        candidate, field_grid = frozen_rks.new_solver()
                    candidate.chkfile = None
                    candidate.conv_tol = tol
                    candidate.conv_tol_grad = mf.conv_tol_grad
                    candidate.max_cycle = mf.max_cycle
                    # Electron Hamiltonian H(F) = H(0) + F.r; nuclear contribution
                    # -F.R_nuclear is included in the separately recorded total energy.
                    core = h0 + f[axis]*pos[axis]
                    candidate.get_hcore = lambda *args, **kwargs: core
                    if frozen_rks is not None:
                        frozen_rks.check(candidate, field_grid)
                    energy = candidate.kernel(dm0=dm0.copy())
                    row = point(candidate, f, energy)
                    if frozen_rks is not None:
                        row["quadrature_sha256"] = frozen_rks.check(candidate, field_grid)
                    row["field_au"] = f.tolist()
                    samples.append(row)
                    log(label + " polarizability sample " + json.dumps(row, allow_nan=False))
        report = static_alpha.summarize(origin.tolist(), tol, base, samples)
        if frozen_rks is not None:
            frozen_rks.check(mf, center_grid)
            report.update(method=rks_static_alpha.METHOD,quadrature=frozen_rks.receipt)
            rks_static_alpha.verify(report, float(mf.e_tot), frozen_rks.level, origin.tolist())
        return report
    except (ValueError, np.linalg.LinAlgError) as exc:
        raise JobError("Static polarizability rejected: %s" % exc, "E_NOCONV") from exc


def _run_static_raman(mf, mol, hess, grad, result, request_mode, *, alpha_solver=None,
                      shared_vibration=None, table_provenance=None):
    from pyscf import gto, scf
    from pyscf.hessian import thermo

    if grad is None:
        raise JobError("Raman requires the analytic gradient at the frequency geometry", "E_NOCONV")
    if (result.get("hessian_kind") != "analytic" or result.get("stationary_point") != "minimum"
            or result.get("gradient_ok") is not True):
        raise JobError("Raman requires a stationary geometry with an analytic minimum Hessian", "E_NOCONV")
    if mol.nucprop or mol.symmetry:
        raise JobError("Raman does not accept custom nuclear masses or symmetry-reoriented geometries", "E_USAGE")
    if alpha_solver is not None:
        center_hessian = result.get("hessian")
        if (not isinstance(center_hessian,dict) or center_hessian.get("cache")!="off"
                or center_hessian.get("method")!="analytic" or _scf_method_label(mf)!="RHF"):
            raise JobError("Analytic Raman samples require a fresh conventional RHF analytic center Hessian", "E_USAGE")
    masses = mol.atom_mass_list(isotope_avg=True)
    vib = (thermo.harmonic_analysis(mol, hess, imaginary_freq=False, mass=masses)
           if shared_vibration is None else shared_vibration)
    freqs = np.asarray(vib["freq_wavenumber"])
    modes = np.asarray(vib["norm_mode"])
    if (modes.shape != (len(result["frequencies"]), mol.natm, 3)
            or np.iscomplexobj(modes) or not np.isfinite(modes).all()
            or freqs.ndim != 1 or not np.array_equal(freqs, result["frequencies"])
            or not 1 <= request_mode <= len(freqs)):
        raise JobError("Raman cannot match the requested mode to a real harmonic eigenvector", "E_USAGE")
    center = mol.atom_coords()*static_raman.BOHR_ANGSTROM
    symbols = [mol.atom_pure_symbol(i) for i in range(mol.natm)]
    vec = modes[request_mode-1]
    raw = dict(mode=request_mode, frequency_cm1=float(freqs[request_mode-1]), symbols=symbols,
               coordinates_angstrom=center.tolist(),
               mass_model=static_raman.MASS_MODEL, masses_amu=masses.tolist(),
               mode_vector_amu_inv_sqrt=vec.tolist(), analytic_gradient_ha_bohr=np.asarray(grad).tolist())
    try:
        static_raman.center_check(raw, request_mode, result["frequencies"], symbols, center.tolist())
    except ValueError as exc:
        raise JobError("Raman center rejected: %s" % exc, "E_NOCONV") from exc
    if table_provenance is not None:
        raw.update(table_provenance)
    dm0 = mf.make_rdm1()
    occ0 = mf.mo_coeff[:, mf.mo_occ == 2]
    samples = []
    steps = (-static_raman.STEP, static_raman.STEP, -static_raman.STEP/2, static_raman.STEP/2)
    for q in steps:
        xyz = (center + q*vec)/static_raman.BOHR_ANGSTROM
        displaced = mol.set_geom_(xyz, unit="Bohr", inplace=False)
        shifted = scf.RHF(displaced)
        if (shifted.mol.nao_nr() != mol.nao_nr()
                or _hf_integral_model(shifted) != {"kind": "conventional"}):
            raise JobError("Raman displacement did not preserve the conventional RHF model", "E_COMPUTE")
        shifted.chkfile = None
        shifted.conv_tol = mf.conv_tol
        shifted.conv_tol_grad = mf.conv_tol_grad
        shifted.max_cycle = mf.max_cycle
        if alpha_solver is None:
            log("Raman finite-field center displacement Q=%+.5f Angstrom sqrt(amu)" % q)
        else:
            log("Raman analytic CPHF displacement Q=%+.5f Angstrom sqrt(amu)" % q)
        energy = shifted.kernel(dm0=dm0.copy())
        if not shifted.converged or not np.isfinite(energy):
            raise JobError("Raman displacement RHF did not converge at Q=%g" % q, "E_NOCONV")
        occ = shifted.mo_coeff[:, shifted.mo_occ == 2]
        cross = gto.intor_cross("int1e_ovlp", mol, displaced)
        if occ.shape != occ0.shape:
            raise JobError("Raman displacement changed the occupied-space dimension", "E_NOCONV")
        align = float(np.min(np.linalg.svd(occ0.T @ cross @ occ, compute_uv=False)))
        if not static_alpha.OVERLAP_MIN <= align <= 1+1e-10:
            raise JobError("Raman displacement switches occupied RHF branch", "E_NOCONV")
        if table_provenance is not None:
            try:
                displaced_stability=raman_all_modes.orbital_stability(shifted)
            except (ValueError,TypeError,RuntimeError,ArithmeticError,np.linalg.LinAlgError) as exc:
                raise JobError("Raman displaced orbital stability rejected: %s"%exc,"E_NOCONV") from exc
        try:
            polar = raman_analytic.point(shifted, displaced, alpha_solver, _run_static_alpha)
        except JobError as exc:
            raise JobError("Raman alpha rejected at Q=%g: %s" % (q, exc), exc.code) from exc
        except (ValueError, np.linalg.LinAlgError, ImportError, OSError, RuntimeError, MemoryError) as exc:
            if alpha_solver is None:
                raise
            raise JobError("Raman analytic CPHF rejected at Q=%g: %s" % (q, exc), "E_COMPUTE") from exc
        sample=dict(q_angstrom_sqrt_amu=q,
                    coordinates_angstrom=(displaced.atom_coords()*static_raman.BOHR_ANGSTROM).tolist(),
                    zero_field_energy_hartree=float(energy),center_occupied_overlap_min=align,polarizability=polar)
        if table_provenance is not None:
            mass=displaced.atom_mass_list(isotope_avg=True).tolist()
            basis_hash=raman_all_modes.basis_fingerprint(displaced._basis)
            angular="cartesian" if displaced.cart else "spherical"
            if (basis_hash!=table_provenance["basis_shells_sha256"]
                    or angular!=table_provenance["angular_representation"]
                    or mass!=masses.tolist() or displaced.has_ecp()):
                raise JobError("Raman all-mode displacement changed basis, angular convention or isotope masses","E_COMPUTE")
            sample.update(basis_shells_sha256=basis_hash,angular_representation=angular,masses_amu=mass,
                          orbital_stability=displaced_stability)
        samples.append(sample)
    raw["samples"] = samples
    try:
        if alpha_solver is None:
            static_raman.summarize(raw, request_mode, result["frequencies"], symbols,
                                   center.tolist(), mf.conv_tol)
        else:
            raw.update(alpha_solver=alpha_solver,alpha_evidence_schema=raman_analytic.analytic_alpha.schema_for(alpha_solver))
            raman_analytic.summarize(raw,request_mode,result["frequencies"],symbols,
                center.tolist(),float(mf.conv_tol),solver=alpha_solver,
                nao=int(mol.nao_nr()),nelec=int(mol.nelectron))
    except ValueError as exc:
        raise JobError("Raman activity rejected: %s" % exc, "E_NOCONV") from exc
    return raw


def _run_raman_table(mf,mol,hess,grad,result,spec,options,vib):
    import pyscf
    want=_raman_table_expect(spec,options)
    native_hess=result.get("hessian")
    if (want is None or grad is None or result.get("stationary_point")!="minimum"
            or result.get("gradient_ok") is not True or result.get("hessian_kind")!="analytic"
            or not isinstance(native_hess,dict) or native_hess.get("cache")!="off"
            or native_hess.get("method")!="analytic" or _scf_method_label(mf)!="RHF"
            or mol.nucprop or mol.symmetry):
        raise JobError("Raman table requires one fresh analytic RHF minimum","E_NOCONV")
    try:
        raman_analytic.backend_scope(pyscf.__version__,int(mol.nao_nr()),int(mol.nelectron),
                                     os.environ.get("MOLVIZ_HESS_CACHE"),solver=raman_all_modes.SOLVER)
        if int(mol.nao_nr())!=want["nao"] or int(mol.nelectron)!=want["nelec"]:
            raise ValueError("native molecule violates declared built-in AO/electron sizes")
        masses=mol.atom_mass_list(isotope_avg=True).tolist()
        vec=np.asarray(vib["norm_mode"])
        freq=np.asarray(vib["freq_wavenumber"])
        if (vec.shape!=(want["modes_expected"],mol.natm,3) or np.iscomplexobj(vec)
                or not np.array_equal(freq,result["frequencies"])):
            raise ValueError("table is not attached to the exact native frequency eigenvectors")
        H=np.asarray(hess).transpose(0,2,1,3).reshape(3*mol.natm,3*mol.natm).tolist()
        constants=np.asarray(vib["force_const_au"]).tolist()
        provenance=dict(basis_name=result["basis_name"],pyscf_version=str(pyscf.__version__),
                        basis_shells_sha256=raman_all_modes.basis_fingerprint(mol._basis),
                        angular_representation="cartesian" if mol.cart else "spherical",
                        orbital_stability=raman_all_modes.orbital_stability(mf))
        center=dict(coordinates_angstrom=(mol.atom_coords()*static_raman.BOHR_ANGSTROM).tolist(),
                    symbols=[mol.atom_pure_symbol(i) for i in range(mol.natm)],masses_amu=masses,
                    analytic_gradient_ha_bohr=np.asarray(grad).tolist(),
                    mass_model=static_raman.MASS_MODEL,**provenance)
        raman_all_modes.center_evidence(center,H,constants,vec.tolist(),result["frequencies"],want)
    except (TypeError,ValueError,ArithmeticError,KeyError,RuntimeError,np.linalg.LinAlgError) as exc:
        raise JobError("Raman table center not accepted: %s"%exc,"E_NOCONV") from exc
    # All modes checked before sampling; no displaced Hessian or electric-field SCF.
    rows=[_run_static_raman(mf,mol,hess,grad,result,i,alpha_solver=raman_all_modes.SOLVER,
                            shared_vibration=vib,table_provenance=provenance)
          for i in range(1,want["modes_expected"]+1)]
    raw=dict(schema=raman_all_modes.RAW_SCHEMA,alpha_solver=raman_all_modes.SOLVER,
             center_native_hessian_evaluations=1,center_harmonic_analyses=1,
             hessian_reuse="same-native-frequency-object",center=center,mode_evidence=rows,
             hessian_cartesian_ha_bohr2=H,force_constants_au_per_amu=constants)
    try:
        raman_all_modes.summarize(raw,result["frequencies"],want,float(mf.conv_tol),int(mol.nao_nr()))
    except (TypeError,ValueError,ArithmeticError,KeyError) as exc:
        raise JobError("incomplete Raman all-mode table: %s"%exc,"E_NOCONV") from exc
    return raw


# ------------------------------------------------------------------------ 优化
def _conv_kwargs(options, warnings):
    """把 options.convergence 展开成 geomeTRIC 的关键字参数（坑 3）。"""
    out = {}
    raw = options.get("convergence")
    if isinstance(raw, dict):
        for key, value in raw.items():
            name = str(key).strip()
            if name in _CONV_KEYS:
                try:
                    out[name] = float(value)
                except (TypeError, ValueError):
                    warnings.append("convergence[%r] 不是数字，已忽略" % (key,))
            else:
                warnings.append("convergence 里的 %r 不是 geomeTRIC 判据，已忽略" % (key,))
    elif raw is not None:
        warnings.append("options.convergence 应该是字典，收到 %r，已忽略" % (type(raw).__name__,))
    for name in _CONV_KEYS:          # 也接受顶层的 convergence_* 写法
        if name not in out and name in options:
            try:
                out[name] = float(options[name])
            except (TypeError, ValueError):
                warnings.append("options[%r] 不是数字，已忽略" % (name,))
    return out


def _find_last_scf(obj, energy, limit=6, geometry=None):
    """在 geomeTRIC 回调对象里找到「最后一步能量」对应的 SCF 对象。

    kernel() 结束后 mf 本身仍停在初始几何（geomeTRIC 用的是 mf 的扫描器副本），
    所以末步密度只能从回调的 g_scanner 上取：g_scanner.base 通常是 SCF 层的
    扫描器，它的 e_tot 与回调 energy 一致、并且带 make_rdm1()。
    """
    seen = set()
    queue = [obj]
    depth = {id(obj): 0}
    while queue:
        cand = queue.pop(0)
        if cand is None or id(cand) in seen:
            continue
        seen.add(id(cand))
        try:
            e_tot = float(getattr(cand, "e_tot", None))
        except (TypeError, ValueError):
            e_tot = None
        if (e_tot is not None and abs(e_tot - energy) < 1e-6
                and callable(getattr(cand, "make_rdm1", None))
                and getattr(cand, "mo_coeff", None) is not None):
            candidate_mol = getattr(cand, "mol", None)
            if geometry is None or (candidate_mol is not None and np.allclose(
                    candidate_mol.atom_coords(), geometry.atom_coords(), rtol=0.0, atol=1e-8)):
                return cand
        d = depth.get(id(cand), 0)
        if d >= limit:
            continue
        for attr in ("base", "_scf"):
            try:
                nxt = getattr(cand, attr, None)
            except Exception:
                nxt = None
            if nxt is not None and id(nxt) not in seen:
                depth[id(nxt)] = d + 1
                queue.append(nxt)
    return None


def _dump_opt_files(outdir, final_xyz, traj, last_energy):
    if not outdir:
        return {}
    frames = [rec["xyz"] for rec in traj if rec.get("xyz")]
    notes = ["step %d  E=%.12f" % (rec["step"], rec["energy"])
             for rec in traj if rec.get("xyz")]
    if not frames:
        frames, notes = [final_xyz], ["final"]
    try:
        _write_xyz(os.path.join(outdir, "final.xyz"), final_xyz,
                   "MolViz final geometry  E=%.12f Ha" % (last_energy or 0.0))
        _write_traj_xyz(os.path.join(outdir, "traj.xyz"), frames, notes)
    except OSError as exc:
        log("写 final.xyz / traj.xyz 失败：%s" % exc)
        return {}
    return {"final": "final.xyz", "trajectory": "traj.xyz"}


def _run_opt(mf, mol, spec, options, result, warnings, outdir):
    """几何优化；返回 (final_mol, state)。未收敛不是崩溃。"""
    try:
        from pyscf.geomopt.geometric_solver import kernel as geom_kernel
    except Exception as exc:
        raise JobError("geomeTRIC 不可用（pyscf.geomopt.geometric_solver 导入失败）：%s" % exc,
                       "E_ENGINE_MISSING") from exc

    maxsteps = int(options.get("maxsteps") or 50)
    conv_kw = _conv_kwargs(options, warnings)
    log("OPT 开始 maxsteps=%d 判据=%s" % (maxsteps, conv_kw or "geomeTRIC 默认"))

    traj = []
    # converged=None 表示"还没拿到末步 SCF 状态"，绝不能初始化为 True：
    # 回调若一直找不到 SCF，旧代码会把未验证的 SCF 当成已收敛发布。
    state = {"e": None, "scf": None, "cycles": 0, "converged": None,
             "bad_scf": 0, "invalid_step": False}
    t_prev = [time.time()]

    def callback(env):
        try:
            now = time.time()
            energy = float(env["energy"])
            if mol.spin:
                grad = _checked_gradient(env["gradients"], mol).ravel()
            else:
                grad = np.asarray(env["gradients"], dtype=float).ravel()
            rec = {"step": len(traj), "energy": round(energy, 12),
                   "grms": round(float(np.sqrt(np.mean(grad * grad))), 10),
                   "gmax": round(float(np.max(np.abs(grad))), 10),
                   "drms": 0.0, "dmax": 0.0,
                   "seconds": round(now - t_prev[0], 2)}
            geo_mol = env.get("mol")
            xyz = _mol_xyz(geo_mol) if geo_mol is not None else None
            if xyz:
                rec["xyz"] = xyz
                if traj and traj[-1].get("xyz"):
                    prev = np.asarray([row[1:] for row in traj[-1]["xyz"]], dtype=float)
                    cur = np.asarray([row[1:] for row in xyz], dtype=float)
                    delta = np.linalg.norm(cur - prev, axis=1)
                    rec["drms"] = round(float(np.sqrt(np.mean(delta * delta))), 8)
                    rec["dmax"] = round(float(delta.max()), 8)
            t_prev[0] = now
            traj.append(rec)
            state["e"] = energy
            scf = _find_last_scf(env.get("g_scanner"), energy,
                                 geometry=geo_mol if mol.spin else None)
            if scf is None:
                state["invalid_step"] = True
                # 拿不到这一步的 SCF = 无法证明该步梯度已收敛；不要沿用上一步的 True。
                state["scf"] = None
                state["converged"] = False
                warnings.append("优化第 %d 步找不到对应的 SCF 对象，无法确认该步梯度是否收敛"
                                % rec["step"])
            else:
                state["scf"] = scf
                state["cycles"] = int(getattr(scf, "cycles", 0) or 0)
                converged_step = bool(getattr(scf, "converged", False))
                state["converged"] = converged_step
                if not converged_step:
                    state["bad_scf"] += 1
                    warnings.append("优化第 %d 步的 SCF 未收敛（%d 个周期），该步梯度不可信"
                                    % (rec["step"], int(getattr(scf, "cycles", 0) or 0)))
            log("OPT step %d  E=%.12f  grms=%.2e gmax=%.2e  drms=%.2e dmax=%.2e  %.1f s"
                % (rec["step"], energy, rec["grms"], rec["gmax"],
                   rec["drms"], rec["dmax"], rec["seconds"]))
        except Exception as exc:   # 记录失败不能拖垮优化本身
            state["converged"] = False
            state["invalid_step"] = True
            warnings.append("优化第 %d 步的回调记录失败（%s: %s），SCF 状态未知"
                            % (len(traj) + 1, type(exc).__name__, exc))
            log("OPT 回调记录失败（不影响优化，但结果标记为未验证）：%s: %s"
                % (type(exc).__name__, exc))

    t0 = time.time()
    try:
        linked_dft = split_rhf.b3lyp_link.selected(options)
        optimizer_method = _analytic_gradient_method(mf, mol) if mol.spin or linked_dft else mf
        conv_flag, final_mol = geom_kernel(optimizer_method, assert_convergence=bool(mol.spin or linked_dft),
                                           callback=callback, maxsteps=maxsteps, **conv_kw)
    except Exception as exc:
        code = "E_NOCONV" if state["bad_scf"] else "E_COMPUTE"
        raise JobError("OPT/geomeTRIC 失败：%s: %s" % (type(exc).__name__, exc), code) from exc
    seconds = time.time() - t0
    steps = max(0, len(traj) - 1)
    log("OPT 结束 converged=%s 迭代 %d 步  %.1f s  E=%.12f"
        % (bool(conv_flag), steps, seconds, (state["e"] if state["e"] is not None else float("nan"))))

    if not conv_flag:
        warnings.append("几何优化在 %d 步（maxsteps=%d）后仍未收敛，最终几何不是驻点"
                        % (steps, maxsteps))
    final_xyz = _mol_xyz(final_mol)
    last_energy = traj[-1]["energy"] if traj else float("nan")
    scf_ok = bool(state.get("converged"))
    bad_scf = int(state.get("bad_scf") or 0)
    if bad_scf:
        warnings.append("优化过程中有 %d 步的 SCF 未收敛，不能把该几何当作可信驻点" % bad_scf)
    if conv_flag and (not scf_ok or bad_scf):
        conv_flag = False
    if mol.spin:
        last_atoms = traj[-1].get("xyz") if traj else None
        if conv_flag and (state["invalid_step"] or not last_atoms or not np.allclose(
                [atom[1:] for atom in last_atoms], final_mol.atom_coords(unit="Angstrom"),
                rtol=0.0, atol=1e-7)):
            raise JobError("OPT 末步梯度或 SCF 与最终几何无法对应", "E_COMPUTE")
        result["opt_gradient_max"] = traj[-1]["gmax"] if traj else None
        result["opt_gradient_rms"] = traj[-1]["grms"] if traj else None
        result["opt_gradient_units"] = "hartree/bohr"
        result["opt_scf_converged"] = scf_ok
        result["opt_scf_cycles"] = int(state["cycles"])
    result["opt_converged"] = bool(conv_flag)
    result["opt_steps"] = steps
    result["trajectory"] = traj
    result["final_xyz"] = final_xyz
    result["energy"] = None if not traj else last_energy
    result["cycles"] = int(state.get("cycles") or 0)
    result["scf_converged"] = scf_ok
    files = _dump_opt_files(outdir, final_xyz, traj, last_energy)
    if files:
        result["files"] = files
    return final_mol, state


# ------------------------------------------------------------------------ 频率
# Hessian 加速选项：默认全部 None = 完全沿用 PySCF 默认行为（与旧版本逐位相同）。
HESS_GRID_MAX = 6


def _hess_tuning(options, warnings):
    """解析 hess_* 选项，返回 {"grid"}（None = 不覆盖 SCF 的网格等级）。

    hess_grid  Hessian 段的 XC 网格等级（只影响 Hessian，SCF 仍用 options.grid）。

    只有这一个旋钮：45 原子五乙醇（B3LYP/6-31G*, IEF-PCM）实测，CPHF 的
    conv_tol_cpscf 不减少 krylov cycle（3 轮就到 krylov 空间平台），level_shift=0.1
    会让频率整体偏高 30-150 cm^-1，两个都拿不到收益，因此不对外暴露。
    """
    out = {"grid": None}

    raw = options.get("hess_grid")
    if raw is not None and not (isinstance(raw, str) and not raw.strip()):
        from numbers import Real

        try:
            if isinstance(raw, bool) or not isinstance(raw, (Real, str)):
                raise ValueError(raw)
            grid = int(raw)
            if not isinstance(raw, str) and raw != grid:
                raise ValueError(raw)
        except (TypeError, ValueError, OverflowError):
            raise JobError("options.hess_grid 必须是 0..%d 的整数，收到 %r"
                           % (HESS_GRID_MAX, raw), "E_USAGE")
        if not 0 <= grid <= HESS_GRID_MAX:
            raise JobError("options.hess_grid 必须在 0..%d，收到 %d"
                           % (HESS_GRID_MAX, grid), "E_USAGE")
        out["grid"] = grid

    return out


def _apply_hess_grid(mf, mol, level, tag):
    """把 mf.grids 换成指定等级（只用于 Hessian 段）；返回原等级以便恢复。"""
    old = int(getattr(mf.grids, "level", 3))
    if old == int(level):
        return old
    mf.grids.level = int(level)
    mf.grids.reset(mol)
    mf.grids.build()
    log("HESS %s XC 网格等级 %d -> %d（npts=%d）"
        % (tag, old, int(level), len(mf.grids.weights)))
    return old


def _restore_hess_grid(mf, mol, old):
    """恢复 SCF 段的网格等级；只重置缓存，下次 build 时按原等级重建。"""
    if old is None or int(getattr(mf.grids, "level", old)) == int(old):
        return
    mf.grids.level = int(old)
    mf.grids.reset(mol)


def _new_stock_rks_hessian_grid(mf, mol, level, spec, device):
    """Build only a detached stock Linux RKS quadrature; never alter its SCF grid."""
    if device != "cpu" or not sys.platform.startswith(("linux", "win")) or spec.get("solvent"):
        return None
    source = getattr(mf, "grids", None)
    if source is None or int(source.level) == int(level):
        return None
    from pyscf import __version__
    from pyscf.dft import gen_grid, radi, rks

    if (__version__ != "2.15.1" or type(mf) is not rks.RKS
            or getattr(mf, "with_solvent", None) is not None
            or mf.second_grids is not None or mf.do_nlc()):
        return None

    def unsafe():
        return JobError("不能独立复制当前 RKS 积分网格配置", "E_COMPUTE")

    # Custom grid classes or instance methods may write outside the temporary
    # grid. Only copy the stock settings, never any fitted grid arrays.
    if (type(source) is not gen_grid.Grids or source.mol is not mol
            or set(vars(source)) - (gen_grid.Grids._keys | {"stdout", "verbose"})):
        raise unsafe()
    for name, allowed in (
        ("radii_adjust", (None, radi.treutler_atomic_radii_adjust, radi.becke_atomic_radii_adjust)),
        ("radi_method", (radi.treutler, radi.delley, radi.mura_knowles, radi.gauss_chebyshev)),
        ("becke_scheme", (gen_grid.original_becke, gen_grid.becke_lko, gen_grid.stratmann)),
        ("prune", (None, gen_grid.nwchem_prune, gen_grid.sg1_prune, gen_grid.treutler_prune)),
    ):
        if not any(getattr(source, name) is choice for choice in allowed):
            raise unsafe()

    def atom_pair(value):
        return (type(value) in (list, tuple) and len(value) == 2
                and all(type(x) is int for x in value))

    atom_grid = source.atom_grid
    if type(atom_grid) is dict:
        if not all(type(k) is str and atom_pair(v) for k, v in atom_grid.items()):
            raise unsafe()
    elif not atom_pair(atom_grid):
        raise unsafe()
    radii = source.atomic_radii
    if radii is not None and (type(radii) is not np.ndarray or radii.ndim != 1
                              or radii.dtype.kind not in "fiu"):
        raise unsafe()
    for name, types in (("alignment", (int,)), ("cutoff", (int, float)),
                        ("symmetry", (bool, str)), ("verbose", (int,))):
        if type(getattr(source, name)) not in types:
            raise unsafe()

    # PySCF Grids.reset/build replace the per-object quadrature buffers. The
    # stock callbacks above read mol/config and allocate own outputs.
    from copy import deepcopy
    temporary = gen_grid.Grids(mol)
    for name in ("radii_adjust", "radi_method", "becke_scheme", "prune",
                 "alignment", "cutoff", "symmetry", "stdout", "verbose"):
        setattr(temporary, name, getattr(source, name))
    temporary.atom_grid = deepcopy(atom_grid)
    temporary.atomic_radii = None if radii is None else radii.copy()
    temporary.level = int(level)
    temporary.reset(mol)
    temporary.build()
    log("HESS analytic XC 网格等级 %d -> %d（npts=%d）"
        % (source.level, temporary.level, len(temporary.weights)))
    return temporary


def _analytic_hessian(mf, mol, spec, tuning, *, experiment=None, ir_capture=None):
    """解析 Hessian。tuning 是 _hess_tuning() 的结果（已校验过）。"""
    device = str(spec.get("device") or "cpu").strip().lower()

    old_grid = None
    original_grids = None
    original_numint = None
    try:
        if device == "cpu" and mol.natm >= 18 and hasattr(mf, "_numint"):
            from copy import copy
            original_numint = mf._numint
            mf._numint = copy(original_numint)

            def bounded_block_loop(mol, grids, nao=None, deriv=0, max_memory=2000,
                                   non0tab=None, blksize=None, buf=None):
                # PySCF's RKS Hessian supplies a 2 GB floor for this argument.
                # Limit the XC integration block while leaving the grid unchanged.
                return original_numint.block_loop(mol, grids, nao, deriv,
                                                  min(max_memory, 128), non0tab,
                                                  blksize, buf)

            mf._numint.block_loop = bounded_block_loop
        if tuning["grid"] is not None:
            temporary = _new_stock_rks_hessian_grid(mf, mol, tuning["grid"], spec, device)
            if temporary is not None:
                original_grids = mf.grids
                mf.grids = temporary
            else:
                old_grid = _apply_hess_grid(mf, mol, tuning["grid"], "analytic")

        if mol.spin and device != "gpu":
            from pyscf import hessian  # noqa: F401 (registers CPU UHF/UKS Hessian methods)

        factory = getattr(mf, "Hessian", None)
        if not callable(factory):
            raise NotImplementedError("SCF backend has no analytic Hessian")
        hess_obj = factory()
        if device == "gpu" and getattr(hess_obj, "device", None) != "gpu":
            raise NotImplementedError("Hessian backend did not report GPU")
        if ir_capture is not None:
            if experiment is not None or old_grid is not None or original_grids is not None:
                raise JobError("Analytic IR requires the unchanged uncached native Hessian","E_USAGE")
            hess=ir_capture.kernel(hess_obj)
        elif experiment is None:
            hess = hess_obj.kernel()
        else:
            try:
                hess, evidence = hessian_experiment.run(hess_obj)
                experiment.update(evidence)
            except Exception as exc:
                raise JobError("Requested experimental Hessian did not complete: %s" % exc, "E_COMPUTE") from exc
    finally:
        # 不管成功还是抛异常，都把 mf 恢复成 SCF 段的样子（后续步骤/回退还要用它）
        try:
            if original_grids is not None:
                try:
                    mf.grids = original_grids
                    if mf.grids is not original_grids:
                        raise RuntimeError("restored grids identity mismatch")
                except Exception as exc:
                    # A JobError cannot be converted into numeric fallback.
                    raise JobError("无法确认 RKS 中心积分网格已恢复", "E_COMPUTE") from exc
            else:
                _restore_hess_grid(mf, mol, old_grid)
        finally:
            if original_numint is not None:
                mf._numint = original_numint
    return _to_numpy(hess)


def _unrestricted_density(mf, mol):
    """Validate both spin channels without converting the object passed to SCF."""
    try:
        dm = mf.make_rdm1()
        array = _to_numpy(dm)
    except Exception as exc:
        raise JobError("读取 α/β 密度失败：%s: %s" % (type(exc).__name__, exc),
                       "E_COMPUTE") from exc
    nao = mol.nao_nr()
    if array.shape != (2, nao, nao) or not np.isfinite(array).all():
        raise JobError("α/β 密度形状不符或含非有限值：%r" % (array.shape,), "E_COMPUTE")
    return dm if hasattr(dm, "copy") else array


def _numeric_hessian(mf, mol, spec, options, warnings, delta_bohr=0.005,
                     tuning=None, diagnostics=None, shared_ir=None):
    """6N 次位移的数值 Hessian：每个点算 SCF + 解析梯度，再中心差分。

    用梯度做差分（而不是只用能量）精度高得多，成本一样（梯度本来就要求 SCF）。

    hess_grid：数值 Hessian 的每个位移点也必须用同一个 Hessian 网格等级；
    否则 meta 里写的是 hess_grid，实际却还在用 SCF 的网格，结果不可复现。
    """
    natm = int(mol.natm)
    coords0 = np.asarray(mol.atom_coords(), dtype=float)
    total = 6 * natm
    device = str(spec.get("device") or "cpu").strip().lower()
    hess_options = dict(options)
    hess_grid = None if tuning is None else tuning.get("grid")
    if hess_grid is not None:
        hess_options["grid"] = hess_grid
    log("FREQ 数值 Hessian：%d 原子 -> 6N = %d 个位移点（△=%.4f Bohr，grid=%s），预计 %d 次 SCF+梯度"
        % (natm, total, delta_bohr,
           "SCF" if hess_grid is None else str(hess_grid), total))
    # PySCF / thermo.harmonic_analysis 的 Hessian 布局是 (atom, atom, cart, cart)
    hess = np.zeros((natm, natm, 3, 3))
    dm_prev = None
    if mol.spin:
        # Start each displacement from the same unrestricted center density.
        dm_prev = _unrestricted_density(mf, mol)
    else:
        try:
            dm_prev = mf.make_rdm1()
        except Exception:
            pass
    done = 0
    t0 = time.time()
    linked_dft = split_rhf.b3lyp_link.selected(options)
    if linked_dft and (dm_prev is None or np.shape(dm_prev) != (mol.nao_nr(),)*2
                       or not np.isfinite(dm_prev).all()):
        raise JobError("B3LYP linked Hessian needs the finite fresh center density", "E_COMPUTE")
    stencil = []
    linked_dipoles = [] if split_rhf.b3lyp_linked_ir.selected(options) else None
    for i in range(natm):
        for j in range(3):
            grads = {}
            for sign in (1.0, -1.0):
                shifted = coords0.copy()
                shifted[i, j] += sign * delta_bohr
                mol_d = mol.copy()
                mol_d.set_geom_(shifted, unit="Bohr")
                mf_d, _kind, _xc = _prepare_method(mol_d, spec, hess_options, quiet=True)
                if shared_ir is not None:
                    try:
                        shared_ir.displaced_scf(mf_d,dm_prev)
                    except (TypeError,ValueError,ArithmeticError) as exc:
                        raise JobError("Strict B3LYP displaced SCF witness failed; no automatic rerun: %s"
                                       % exc,"E_COMPUTE") from exc
                elif linked_dft:
                    # Every displacement uses the same center density, no order-
                    # dependent warm start, and no unadvertised fresh-guess rerun.
                    mf_d.kernel(dm0=dm_prev)
                else:
                    try:
                        mf_d.kernel(dm0=dm_prev.copy() if mol.spin else dm_prev)
                    except TypeError as exc:
                        if mol.spin:
                            raise JobError("数值 Hessian 位移 SCF 拒绝 α/β 初猜：%s" % exc,
                                           "E_COMPUTE") from exc
                        mf_d.kernel()
                if not mf_d.converged:
                    # 未收敛的位移点会产生错误梯度，进而污染整条 Hessian。
                    # 不能只记 warning 继续算：调用方会把这份 Hessian 当成功结果发布。
                    raise JobError(
                        "数值 Hessian 第 %d/%d 个位移点（原子 %d %s%s）的 SCF 未收敛，"
                        "Hessian 不可靠；请增大 max_cycle、放宽 conv_tol 或换初猜后重试"
                        % (done + 1, total, i + 1, "xyz"[j], "+" if sign > 0 else "-"),
                        "E_NOCONV")
                if not _finite_number(mf_d.e_tot):
                    raise JobError("数值 Hessian 位移点 SCF 能量非有限", "E_COMPUTE")
                if not mol.spin and not linked_dft:
                    try:
                        dm_prev = mf_d.make_rdm1()
                    except Exception:
                        dm_prev = None
                try:
                    grads[sign] = _analytic_gradient(mf_d, mol_d)
                except JobError as exc:
                    raise JobError("数值 Hessian 原子 %d %s%+g 梯度失败：%s"
                                   % (i + 1, "xyz"[j], sign, exc), exc.code) from exc
                if shared_ir is not None:
                    try:
                        shared_ir.observe(i,j,sign,delta_bohr,mf_d,mol_d,shifted,grads[sign])
                    except (TypeError,ValueError,ArithmeticError) as exc:
                        raise JobError("Shared numeric IR could not verify actual Hessian displacement: %s" % exc,"E_COMPUTE") from exc
                if linked_dft:
                    try:
                        grid = split_rhf.b3lyp_link.grid_matches(mf_d, rebuild=False)
                        overlap = split_rhf.b3lyp_link.occupation_continuity(mf, mf_d)
                        gap = split_rhf.b3lyp_link.electronic_gap(mf_d)
                        if linked_dipoles is not None:
                            dipole = split_rhf.b3lyp_linked_ir.native_dipole(mf,mf_d,shifted)
                            linked_dipoles.append([i,j,int(sign),grid["sha256"],dipole])
                    except (TypeError, ValueError, ArithmeticError) as exc:
                        raise JobError("B3LYP linked displacement quadrature failed: %s" % exc,
                                       "E_COMPUTE") from exc
                    stencil.append([i,j,int(sign),grid,grads[sign].tolist(),
                                    float(mf_d.e_tot),gap,overlap])
                done += 1
                log("FREQ-num %d/%d  atom %d %s%s  E=%.10f  %.1f s"
                    % (done, total, i + 1, "xyz"[j], "+" if sign > 0 else "-",
                       float(mf_d.e_tot), time.time() - t0))
                del mf_d
                if device == "gpu" and (done % options["_batch_size"] == 0 or done == total):
                    import gc
                    import cupy
                    cupy.cuda.Device().synchronize()
                    gc.collect()
                    cupy.get_default_memory_pool().free_all_blocks()
            # nuc_grad_method().kernel() 返回的是 dE/dR（不是力），差分不加负号
            hess[i, :, j, :] = (grads[1.0] - grads[-1.0]) / (2.0 * delta_bohr)
    asymmetry = _hessian_asymmetry(hess)
    if linked_dft:
        if not np.isfinite(hess).all() or not 0 <= asymmetry <= split_rhf.b3lyp_link.MAX_ASYMMETRY:
            raise JobError("B3LYP linked Hessian antisymmetry %.6g Ha/Bohr² exceeds the gate" % asymmetry,
                           "E_COMPUTE")
        diagnostics["b3lyp_stencil"] = stencil
        if linked_dipoles is not None:
            diagnostics[split_rhf.b3lyp_linked_ir.HESSIAN_FIELD] = linked_dipoles
        diagnostics["b3lyp_cartesian_hessian"] = (0.5 * (hess + hess.transpose(1,0,3,2))).tolist()
    if diagnostics is not None:
        diagnostics["max_asymmetry"] = asymmetry
    hess = 0.5 * (hess + hess.transpose(1, 0, 3, 2))
    log("FREQ 数值 Hessian 完成  %.1f s" % (time.time() - t0))
    return hess


def _hess_cache_module():
    """取 hess_cache：作为包导入时用 molviz.hess_cache，脚本直跑时用同目录模块。"""
    try:
        from molviz import hess_cache
    except ImportError:
        import hess_cache
    return hess_cache


_HESS_RESPONSE_FIELDS = (
    "hessian_kind", "gradient_grid_response", "hessian_grid_response",
    "grid_response_consistent", "model_consistency", "consistency_note",
)
_FREQ_MODEL_FIELDS = (
    "scf_grid", "hess_grid", "df", "auxbasis", "conv_tol", "max_cycle",
    "device", "backend", "backend_version", "gpu4pyscf_version",
    *_HESS_RESPONSE_FIELDS,
)


def _hess_grid_response_model(kind, solvent_dft):
    if not solvent_dft:
        return dict(hessian_kind=kind, gradient_grid_response=None,
                    hessian_grid_response=None, grid_response_consistent=None,
                    model_consistency="unknown",
                    consistency_note="Solvent DFT grid response is not applicable.")
    numeric = kind == "numeric"
    return dict(
        hessian_kind=kind, gradient_grid_response=True,
        hessian_grid_response=numeric, grid_response_consistent=numeric,
        model_consistency="consistent" if numeric else "mixed",
        consistency_note=(
            "Diagnostic and displaced gradients include DFT grid response."
            if numeric else
            "Mixed grid response: the diagnostic gradient includes DFT grid response "
            "and the analytic Hessian omits it."
        ),
    )


def _gpu4pyscf_version():
    try:
        import gpu4pyscf

        return str(getattr(gpu4pyscf, "__version__", None) or "").strip() or None
    except Exception:
        return None


def _hess_model_snapshot(mol, spec, options, tuning, wanted, mf=None):
    """Effective frequency model used for the cache and published provenance."""
    from pyscf import __version__ as pyscf_version

    method = str(spec.get("method") or "B3LYP")
    kind, xc = method_kind(method)
    solvent = spec.get("solvent")
    if solvent:
        module = _load_solvent_module()
        info = solvent if isinstance(solvent, dict) else {"solvent": solvent}
        model = str(info.get("model") or "IEF-PCM").strip()
        model = module._MODEL_WORDS.get(model.lower().replace("-", "").replace(" ", ""), model)
        ws = getattr(mf, "with_solvent", None)
        name = getattr(ws, "solvent", None) or info.get("solvent")
        eps = getattr(ws, "eps", None)
        if eps is None:
            eps = info.get("eps")
        if eps is None and name and model.upper() != "SMD":
            eps = (module.lookup(name) or {}).get("eps")
        solvent = {
            "model": model.upper(),
            "solvent": (module.normalize(name) or str(name).strip().lower()) if name else None,
            "eps": float(eps) if eps is not None else None,
        }
    else:
        solvent = None
    device = _device_name(spec)
    return {
        "backend": "pyscf",
        "backend_version": str(pyscf_version),
        "xc": str(xc),
        "method": method,
        "basis": spec.get("basis") or "6-31G(d)",
        "solvent": solvent,
        "charge": int(mol.charge),
        "spin": int(mol.spin),
        "cart": bool(mol.cart),
        "ecp": mol.ecp,
        **({"gen_basis": mol.basis} if spec.get("gen_basis") else {}),
        "df": _as_bool(options.get("df", True), True),
        "auxbasis": options.get("auxbasis") or "auto",
        "freq_method": wanted,
        **_hess_grid_response_model(wanted, (bool(solvent) or split_rhf.b3lyp_link.selected(options))
                                      and kind == "dft"),
        **(dict(grid_policy=split_rhf.b3lyp_link.GRID_POLICY,
                conv_tol_grad=split_rhf.b3lyp_link.CONV_TOL_GRAD,
                libxc_version=split_rhf.b3lyp_link.LIBXC)
           if split_rhf.b3lyp_link.selected(options) else {}),
        "delta_bohr": 0.005,
        "scf_grid": _dft_grid_level(spec, options),
        "hess_grid": tuning["grid"],
        "conv_tol": float(options.get("conv_tol", 1e-9) or 1e-9),
        "max_cycle": int(options.get("max_cycle", 100) or 100),
        "device": device,
        "gpu4pyscf_version": _gpu4pyscf_version() if device == "gpu" else None,
    }


_CPU_HF_DF_AUX_KEY = "cpu_hf_df_aux_sha256_v1"
_CPU_RKS_RHO_CUTOFF_KEY = "cpu_rks_initial_grid_rho_cutoff_v1"


def _cpu_hf_df_aux_digest(mol, mf, fit):
    """Fingerprint only existing full HF density-fit metadata, never build it."""
    import hashlib
    import struct

    from pyscf.df import DF
    from pyscf.df.df_jk import _DFHF
    from pyscf.gto.mole import Mole
    from pyscf.scf.hf import KohnShamDFT, RHF
    from pyscf.scf.uhf import UHF

    if (not isinstance(mf, _DFHF) or not isinstance(mf, (RHF, UHF))
            or isinstance(mf, KohnShamDFT)
            or getattr(mf, "converged", False) is not True
            or getattr(mf, "only_dfj", None) is not False
            or getattr(mf, "with_solvent", None) is not None
            or type(fit) is not DF or fit.mol is not mol):
        raise ValueError("未确认气相 HF 的完整密度拟合模型")
    aux = fit.auxmol
    if (not isinstance(aux, Mole) or aux.natm != mol.natm or aux.nbas <= 0
            or not isinstance(aux.cart, (bool, np.bool_))
            or [aux.atom_symbol(i) for i in range(aux.natm)]
            != [mol.atom_symbol(i) for i in range(mol.natm)]
            or not np.array_equal(aux.atom_coords(), mol.atom_coords())):
        raise ValueError("已解析辅助基组缺失或原子中心不一致")

    digest = hashlib.sha256(b"molviz-pyscf-cpu-hf-df-aux-v1\0")
    digest.update(struct.pack("<qq?", aux.natm, aux.nbas, aux.cart))
    for i in range(aux.nbas):
        atom, angular, kappa = aux.bas_atom(i), aux.bas_angular(i), aux.bas_kappa(i)
        nprim, nctr = aux.bas_nprim(i), aux.bas_nctr(i)
        exps = np.asarray(aux.bas_exp(i))
        # The integral backend's stored coefficients, not a basis label or
        # the renormalized values returned by the public bas_ctr_coeff method.
        coeffs = np.asarray(aux._libcint_ctr_coeff(i))
        if (not 0 <= atom < aux.natm or angular < 0 or nprim <= 0 or nctr <= 0
                or exps.shape != (nprim,) or coeffs.shape != (nprim, nctr)
                or any(x.dtype.kind != "f" or x.dtype.itemsize != 8 or not np.isfinite(x).all()
                       for x in (exps, coeffs))
                or (exps <= 0).any()):
            raise ValueError("实际辅助基组包含无效的壳层、指数或收缩系数")
        digest.update(struct.pack("<5q", atom, angular, kappa, nprim, nctr))
        for x in (exps, coeffs):
            digest.update(np.ascontiguousarray(x, dtype="<f8").tobytes())
    return digest.hexdigest()


def _cpu_rks_effective_grid_rho_cutoff(mol, mf):
    """Read the already-selected native RKS density-screening policy."""
    from pyscf.dft.rks import RKS

    if (type(mf) is not RKS or mf.mol is not mol or mf.converged is not True
            or getattr(mf, "with_solvent", None) is not None):
        raise ValueError("未确认当前气相 RKS 对象")
    raw = mf.small_rho_cutoff
    if isinstance(raw, np.generic):
        raw = raw.item()
    if type(raw) not in (int, float):
        raise ValueError("密度剪枝阈值不是实数")
    value = float(raw)
    if not math.isfinite(value) or value != raw:
        raise ValueError("不能精确记录有限的密度剪枝阈值")
    # Keep the exact finite scalar even if today's backend disables pruning
    # for it. Only signed zeros have the same cache identity.
    return (0.0 if value == 0.0 else value).hex()


def _hess_cache_context(mol, spec, options, tuning, wanted, warnings, model=None, mf=None):
    """可选 Hessian 缓存的 (root, key, 基础 meta)；没配置或配置坏了返回 (None, None, {})。

    缓存默认关闭，只有 options.hess_cache_dir 或环境变量 MOLVIZ_HESS_CACHE
    显式给出目录才考虑启用。缓存键记录已核验的设置，见 settings。
    """
    raw = options.get("hess_cache_dir") or os.environ.get("MOLVIZ_HESS_CACHE")
    if not raw:
        return None, None, {}
    try:
        settings = model if model is not None else _hess_model_snapshot(
            mol, spec, options, tuning, wanted, mf=mf)
        if sys.platform.startswith(("linux", "win")) and settings["device"] == "cpu":
            fit = getattr(mf, "with_df", None)
            if settings["df"] or fit is not None:
                if (not settings["df"] or wanted != "analytic" or settings["xc"] != "hf"
                        or settings["solvent"] is not None):
                    warnings.append("Hessian 缓存未启用：CPU 密度拟合仅在气相 HF 解析路径核验实际辅助基组")
                    return None, None, {}
                try:
                    fingerprint = _cpu_hf_df_aux_digest(mol, mf, fit)
                except (AttributeError, TypeError, ValueError, IndexError, OverflowError, ImportError) as exc:
                    warnings.append("Hessian 缓存未启用：无法核验 CPU HF 实际辅助基组（%s）" % exc)
                    return None, None, {}
                # A versioned settings field separates old DF keys without
                # invalidating unchanged conventional or other backend keys.
                settings = {**settings, _CPU_HF_DF_AUX_KEY: fingerprint}
            elif settings["xc"] != "hf":
                if wanted != "analytic" or settings["solvent"] is not None:
                    warnings.append("Hessian 缓存未启用：CPU 常规 DFT 仅在气相 RKS 解析路径核验密度剪枝阈值")
                    return None, None, {}
                try:
                    cutoff = _cpu_rks_effective_grid_rho_cutoff(mol, mf)
                except (AttributeError, TypeError, ValueError, OverflowError, ImportError) as exc:
                    warnings.append("Hessian 缓存未启用：无法核验 CPU RKS 密度剪枝阈值（%s）" % exc)
                    return None, None, {}
                settings = {**settings, _CPU_RKS_RHO_CUTOFF_KEY: cutoff}
        if settings["device"] == "gpu" and not settings["gpu4pyscf_version"]:
            warnings.append("Hessian 缓存未启用：无法取得 gpu4pyscf 版本")
            return None, None, {}
        hess_cache = _hess_cache_module()
        from pyscf import lib

        text = os.path.expanduser(str(raw))
        # 适配器传进来的是 Windows 路径；worker 在 WSL 里跑时要换成 /mnt/<盘符>/...
        if os.name != "nt" and len(text) >= 3 and text[1] == ":" and text[2] in ("\\", "/"):
            text = "/mnt/%s/%s" % (text[0].lower(), text[3:].replace("\\", "/"))
        root = os.path.abspath(text)
        grid = settings["hess_grid"] if settings["hess_grid"] is not None else settings["scf_grid"]
        info = {name: settings[name] for name in ("method", "basis", "solvent", "charge", "spin", "xc")}
        info.update(grid=grid, settings=settings, pyscf=settings["backend_version"])
        symbols = [mol.atom_symbol(i) for i in range(mol.natm)]
        coords = np.asarray(mol.atom_coords(), dtype=float) * lib.param.BOHR
        key = hess_cache.key_for(
            symbols=symbols, coords=coords, method=info["method"],
            basis=info["basis"], solvent=info["solvent"], grid=grid,
            charge=info["charge"], spin=info["spin"], settings=settings)
        return root, key, info
    except Exception as exc:                       # noqa: BLE001
        warnings.append("Hessian 缓存未启用（配置无效：%s: %s）"
                        % (type(exc).__name__, exc))
        return None, None, {}


def _hess_cache_load(root, key, warnings):
    """命中返回 (hess, meta)，未命中/损坏返回 None。缓存问题不能中断计算。"""
    if root is None or key is None:
        return None
    try:
        hess_cache = _hess_cache_module()
        hit = hess_cache.load(root, key)
    except Exception as exc:                       # noqa: BLE001
        warnings.append("Hessian 缓存读取失败，改为重算：%s: %s"
                        % (type(exc).__name__, exc))
        return None
    if hit is None:
        return None
    hess, cached = hit
    return hess, cached


def _hess_cache_save(root, key, hess, info, source, warnings):
    """写缓存；失败只告警，不影响已经算出来的 Hessian。"""
    if root is None or key is None:
        return None
    try:
        hess_cache = _hess_cache_module()
        meta = dict(info)
        meta["source"] = source
        return hess_cache.save(root, key, hess, meta=meta)
    except Exception as exc:                       # noqa: BLE001
        warnings.append("Hessian 缓存写入失败（结果仍然有效）：%s: %s"
                        % (type(exc).__name__, exc))
        return None


def _hessian_asymmetry(hess):
    if not np.isfinite(hess).all():
        raise JobError("Hessian 含非有限数值", "E_COMPUTE")
    return float(np.max(np.abs(hess - hess.transpose(1, 0, 3, 2))))


def _hess_cache_matches(extra, model, cache_info, wanted):
    if not isinstance(extra, dict):
        return False
    settings = extra.get("settings")
    expected = cache_info.get("settings", {})
    return (
        isinstance(settings, dict) and extra.get("source") == wanted
        and all(name in settings and settings[name] == model[name]
                for name in _HESS_RESPONSE_FIELDS if name != "consistency_note")
        and isinstance(settings.get("consistency_note"), str)
        and all(name not in expected or settings.get(name) == expected[name]
                for name in (_CPU_HF_DF_AUX_KEY, _CPU_RKS_RHO_CUTOFF_KEY))
    )


def _calc_hessian(mf, mol, spec, options, warnings, *, ir_capture=None, shared_ir=None):
    """返回 (hess(natm,natm,3,3), meta)。解析优先，失败按契约回退数值。"""
    # 先校验 hess_* 选项：放在 try 之前，避免拼错的参数被当成"解析失败"
    # 静默回退到数值 Hessian（那要多跑 6N 次 SCF）。
    tuning = _hess_tuning(options, warnings)
    wanted = str(options.get("freq_method") or "analytic").strip().lower()
    if wanted not in ("analytic", "numeric"):
        warnings.append("freq_method=%r 不认识，按 analytic 处理" % (wanted,))
        wanted = "analytic"

    lab_solver = hessian_experiment.requested(options, "pyscf", str(spec.get("job_type") or "sp").strip().lower())
    if lab_solver is not None and (wanted != "analytic" or tuning["grid"] is not None
            or options.get("hess_cache_dir") is not None or os.environ.get("MOLVIZ_HESS_CACHE")):
        raise JobError("The selected experimental Hessian forbids cache, numeric method, and grid override", "E_USAGE")
    experiment = {} if lab_solver is not None else None
    # 可选 Hessian 缓存默认关闭。只有经过上下文检查才读写，见 settings。
    model = _hess_model_snapshot(mol, spec, options, tuning, wanted, mf=mf)
    if mol.spin and wanted == "numeric":
        model["unrestricted_displacement_model"] = "center-alpha-beta-grid-response"
    grid = model["hess_grid"] if model["hess_grid"] is not None else model["scf_grid"]
    provenance = {name: model[name] for name in ("scf_grid", "hess_grid", "device")}
    provenance.update(model=model, grid=grid, asymmetry_units="hartree/bohr^2",
                      grid_scope="hessian" if model["hess_grid"] is not None else "scf")
    cache_root, cache_key, cache_info = _hess_cache_context(
        mol, spec, options, tuning, wanted, warnings, model=model, mf=mf)
    if shared_ir is not None and (wanted!="numeric" or cache_key is not None or experiment is not None
                                 or ir_capture is not None or tuning["grid"] is not None):
        raise JobError("Shared numeric IR requires fresh matching numeric Hessian with no grid override","E_USAGE")
    if cache_key is not None and ir_capture is not None:
        raise JobError("Explicit analytic IR cannot reuse a cached Hessian","E_USAGE")
    if cache_key is not None:
        hit = _hess_cache_load(cache_root, cache_key, warnings)
        if hit is not None:
            hess, cached = hit
            extra = cached.get("extra") or {}
            settings = extra.get("settings") if isinstance(extra, dict) else None
            valid_response = _hess_cache_matches(extra, model, cache_info, wanted)
            natm = int(mol.natm)
            hess = np.asarray(hess, dtype=float)
            if hess.shape == (3 * natm, 3 * natm):
                hess = hess.reshape(natm, 3, natm, 3).transpose(0, 2, 1, 3)
            if not valid_response or not np.isfinite(hess).all():
                if _CPU_HF_DF_AUX_KEY in cache_info["settings"]:
                    warnings.append("Hessian 缓存缺少匹配的辅助基组或网格响应证据，或包含非有限矩阵，忽略并重算")
                elif _CPU_RKS_RHO_CUTOFF_KEY in cache_info["settings"]:
                    warnings.append("Hessian 缓存缺少匹配的密度剪枝或网格响应证据，或包含非有限矩阵，忽略并重算")
                else:
                    warnings.append("Hessian 缓存缺少匹配的网格响应元数据，忽略并重算")
            elif hess.shape != (natm, natm, 3, 3):
                warnings.append("Hessian 缓存形状异常（%r），忽略并重算" % (hess.shape,))
            else:
                warnings.append("Hessian 命中缓存：%s" % (cache_key[:12] + "..."))
                log("HESS 缓存命中 %s" % (cache_key[:12] + "..."))
                return hess, {
                    **provenance,
                    "model": {**model, **{name: settings[name] for name in _HESS_RESPONSE_FIELDS}},
                    "method": "cache", "shape": [3 * natm, 3 * natm],
                    "seconds": 0.0, "natm": natm, "cache": "hit",
                    "cache_key": cache_key,
                    "max_asymmetry": (cached.get("extra") or {}).get(
                        "max_asymmetry", _hessian_asymmetry(hess)),
                    "cached": {"method": cached.get("method"),
                               "created_at": cached.get("created_at"),
                               "source": (cached.get("extra") or {}).get("source")
                                         or (cached.get("extra") or {}).get("path")},
                }

    if wanted == "analytic":
        t0 = time.time()
        log("HESS 0/1 解析 Hessian 开始")
        try:
            if ir_capture is not None:
                try:
                    hess=_analytic_hessian(mf,mol,spec,tuning,ir_capture=ir_capture)
                except JobError:
                    raise
                except Exception as exc:
                    raise JobError("Requested analytic IR native Hessian response failed: %s" % exc,"E_COMPUTE") from exc
            elif experiment is None:
                hess = _analytic_hessian(mf, mol, spec, tuning)
            else:
                try:
                    hess = _analytic_hessian(mf, mol, spec, tuning, experiment=experiment)
                    if not experiment:
                        raise ValueError("missing experimental native receipt")
                except JobError:
                    raise
                except Exception as exc:
                    raise JobError("Requested analytic Hessian did not complete", "E_COMPUTE") from exc
        except JobError:
            raise
        except (TypeError, NotImplementedError) as exc:
            warnings.append("解析 Hessian 不可用（%s: %s），回退数值 Hessian"
                            % (type(exc).__name__, exc))
            log("解析 Hessian 不可用：%s: %s -> 回退数值" % (type(exc).__name__, exc))
        except Exception as exc:
            if _device_name(spec) == "gpu" and _gpu_oom(exc):
                raise JobError(str(exc), "E_RESOURCE") from exc
            if mol.natm >= 18 and isinstance(exc, MemoryError):
                raise
            warnings.append("解析 Hessian 失败（%s: %s），回退数值 Hessian"
                            % (type(exc).__name__, exc))
            log("解析 Hessian 失败：%s: %s -> 回退数值" % (type(exc).__name__, exc))
        else:
            seconds = time.time() - t0
            hess = np.asarray(hess, dtype=float)
            natm = int(mol.natm)
            # PySCF 的 Hessian.kernel() 返回 (natm,natm,3,3)；也接受扁平 (3N,3N)。
            # 注意 natm==3 时 (3,3,3,3) 两种写法一模一样，以 PySCF 的为准：
            # hess[i, j, a, b] = d2E/dx_{i,a}dx_{j,b}。
            if hess.shape == (3 * natm, 3 * natm):
                hess = hess.reshape(natm, 3, natm, 3).transpose(0, 2, 1, 3)
            elif hess.shape != (natm, natm, 3, 3):
                raise JobError("Hessian 形状异常：%r（期望 (%d,%d,3,3)）"
                               % (hess.shape, natm, natm))
            if not np.isfinite(hess).all():
                raise JobError("解析 Hessian 含非有限值", "E_COMPUTE")
            asymmetry = _hessian_asymmetry(hess)
            if mol.spin:
                if asymmetry > 1e-5:
                    raise JobError("开壳层解析 Hessian 的最大不对称度 %.3g Ha/Bohr² 超出 1e-5"
                                   % asymmetry, "E_COMPUTE")
                hess = 0.5 * (hess + hess.transpose(1, 0, 3, 2))
            log("HESS 1/1 解析 Hessian 完成 %.1f s shape=%dx%d"
                % (seconds, 3 * natm, 3 * natm))
            meta = {**provenance, "method": "analytic", "shape": [3 * natm, 3 * natm],
                    "seconds": round(seconds, 2), "natm": natm, "max_asymmetry": asymmetry}
            used = {k: v for k, v in tuning.items() if v is not None}
            if used:
                meta["tuning"] = used
            cache_path = _hess_cache_save(cache_root, cache_key, hess,
                                          dict(cache_info, max_asymmetry=asymmetry),
                                          "analytic", warnings)
            if experiment is not None:
                meta["_experimental_solver_evidence"] = experiment
            meta["cache"] = "saved" if cache_path else ("miss" if cache_key else "off")
            if ir_capture is not None:
                meta["analytic_ir_hessian_sha256"]=ir_capture.hess_sha
            if cache_path:
                meta["cache_path"] = cache_path
            return hess, meta

    t0 = time.time()
    diagnostics = {}
    if shared_ir is None:
        hess = _numeric_hessian(mf, mol, spec, options, warnings, tuning=tuning,
                                diagnostics=diagnostics)
    else:
        hess=_numeric_hessian(mf,mol,spec,options,warnings,tuning=tuning,
                             diagnostics=diagnostics,shared_ir=shared_ir)
        try:
            shared_ir.finish(hess)
        except (TypeError,ValueError,ArithmeticError) as exc:
            raise JobError("Shared numeric IR stencil incomplete: %s" % exc,"E_COMPUTE") from exc
        diagnostics["shared_ir_hessian_sha256"]=shared_ir.hessian_sha
    natm = int(mol.natm)
    meta = {**provenance, **diagnostics, "method": "numeric", "shape": [3 * natm, 3 * natm],
            "seconds": round(time.time() - t0, 2), "natm": natm,
            "delta_bohr": model["delta_bohr"], "points": 6 * natm}
    if tuning["grid"] is not None:
        meta["tuning"] = {"grid": int(tuning["grid"])}
    # 解析失败回退到数值时，cache_key 属于 analytic 语义，不能把数值结果
    # 塞进 analytic 的 key；只有本来就请求 numeric 才缓存。
    if wanted == "numeric":
        cache_path = _hess_cache_save(cache_root, cache_key, hess, dict(cache_info, **diagnostics),
                                      "numeric", warnings)
        meta["cache"] = "saved" if cache_path else ("miss" if cache_key else "off")
        if cache_path:
            meta["cache_path"] = cache_path
    else:
        meta["model"] = dict(
            model, freq_method="numeric", requested_freq_method=wanted,
            **_hess_grid_response_model("numeric", model["gradient_grid_response"] is True),
        )
        meta["cache"] = "skip-fallback" if cache_key else "off"
    return hess, meta


def _fill_modes(mol, res, freq_cm, outdir, result, warnings):
    """把振动模式存成 output/modes.npz，供 GUI 做动画。

    PySCF harmonic_analysis 已将质量加权本征矢乘以 M^(-1/2) 得到 norm_mode。
    只做整体相位和每模最大原子位移归一化；重复除以 sqrt(mass) 会引入质心漂移。
    这样 GUI 只需要 numpy：positions + amplitude * sin(phase) * displacements。
    """
    if not outdir:
        return
    try:
        norm_mode = np.asarray(res.get("norm_mode"), dtype=float)
        if norm_mode.shape != (len(freq_cm), mol.natm, 3):
            warnings.append("振动模式形状异常（%r），已跳过动画数据导出"
                            % (getattr(norm_mode, "shape", None),))
            return
        if not len(freq_cm):
            return
        if not np.isfinite(norm_mode).all() or not np.isfinite(freq_cm).all():
            warnings.append("频率或振动位移含非有限值，已跳过动画数据导出")
            return
        disp = norm_mode.copy()  # phase fixing below must not mutate the PySCF result
        # 固定相位：每个模让绝对值最大的分量取正，重复显示才一致
        flat = disp.reshape(len(freq_cm), -1)
        sign = np.sign(flat[np.arange(len(freq_cm)), np.argmax(np.abs(flat), axis=1)])
        sign[sign == 0] = 1.0
        disp *= sign[:, None, None]
        max_norm = np.linalg.norm(disp, axis=2).max(axis=1)
        good = max_norm > 0
        if not np.all(good):
            warnings.append("%d 个振动模的位移为零，动画数据里已置零" % int((~good).sum()))
            max_norm[~good] = 1.0
        disp = disp / max_norm[:, None, None]
        symbols = np.asarray([mol.atom_symbol(i) for i in range(mol.natm)])
        path = os.path.join(outdir, "modes.npz")
        tmp = path + ".part"
        with open(tmp, "wb") as fh:
            np.savez_compressed(fh,
                                frequencies=np.asarray(freq_cm, dtype=float),
                                displacements=np.asarray(disp, dtype=np.float32),
                                displacement_convention="pyscf-cartesian-max-atom-v1",
                                symbols=symbols)
        os.replace(tmp, path)
        result["modes_file"] = "modes.npz"
        result["modes_count"] = int(len(freq_cm))
        log("MODES %d 个振动模 -> %s（%.1f KB）"
            % (len(freq_cm), path, os.path.getsize(path) / 1024.0))
    except Exception as exc:
        warnings.append("振动模式数据导出失败（%s: %s），动画不可用"
                        % (type(exc).__name__, exc))
        log("MODES 导出失败：%s: %s" % (type(exc).__name__, exc))


#: 虚频判据：低于这个值（cm^-1）才算虚频。worker 和适配器必须用同一个值。
IMAG_THRESHOLD = -1.0

#: 驻点判据：核梯度（Hartree/Bohr，**非**质量加权）。
#: 数值量级与常见优化阈值相同，但 RMS 仍按 3N 笛卡尔分量，不是优化器的逐原子 RMS。
#: 普通 CPU 频率用逐原子范数的最大值；相关/GPU 等旧路径保留原定义。
#: 可用 options.grad_max_tol / grad_rms_tol 覆盖（单位 Hartree/Bohr）。
GRAD_MAX_TOL = 4.5e-4
GRAD_RMS_TOL = 3.0e-4

#: 近零软模判据（cm^-1）：实频低于它的模式不能证明曲率在该方向上为正，
#: 因此不能单独当作「可靠极小点」的证据。50 cm^-1 是常用的软模分界，
#: 远低于常规小分子最低振动频率（水约 1600 cm^-1）。
#: 可用 options.soft_mode_cm 覆盖。
SOFT_MODE_CM = 50.0

#: Only the internal, successful OPT -> FREQ path can establish same-level provenance.
_GEOMETRY_ORIGINS = ("opt_final", split_rhf.ORIGIN, "external_input", "other_level")


def _gradient_limits(options, warnings):
    """读 options.grad_max_tol / grad_rms_tol（Hartree/Bohr），非法值告警后用默认。"""
    limits = {"max": GRAD_MAX_TOL, "rms": GRAD_RMS_TOL}
    for key, name, default in (("grad_max_tol", "max", GRAD_MAX_TOL),
                               ("grad_rms_tol", "rms", GRAD_RMS_TOL)):
        if key not in options:
            continue
        try:
            value = float(options[key])
        except (TypeError, ValueError):
            warnings.append("options.%s 不是数字（%r），用默认 %.1e"
                            % (key, options[key], default))
            continue
        if not math.isfinite(value) or value <= 0:
            warnings.append("options.%s=%r 不是正数，用默认 %.1e"
                            % (key, options[key], default))
            continue
        limits[name] = value
    return limits


def _soft_mode_limit(options, warnings):
    """近零软模阈值（cm^-1），默认 SOFT_MODE_CM，可由 options.soft_mode_cm 覆盖。"""
    if "soft_mode_cm" not in options:
        return SOFT_MODE_CM
    try:
        value = float(options["soft_mode_cm"])
    except (TypeError, ValueError):
        warnings.append("options.soft_mode_cm 不是数字（%r），用默认 %.0f"
                        % (options["soft_mode_cm"], SOFT_MODE_CM))
        return SOFT_MODE_CM
    if not math.isfinite(value) or value <= 0:
        warnings.append("options.soft_mode_cm=%r 不是正数，用默认 %.0f"
                        % (options["soft_mode_cm"], SOFT_MODE_CM))
        return SOFT_MODE_CM
    return value


def _analytic_gradient_method(mf, mol):
    if getattr(mf, "_molviz_b3lyp_link", False) is True:
        return split_rhf.b3lyp_link.gradient(mf)
    solvated = getattr(mf, "with_solvent", None) is not None
    if not solvated:
        # UKS.Gradients may not have been registered by a prior import.
        method = mf.nuc_grad_method() if mol.spin else mf.Gradients()
    else:
        from pyscf.solvent.grad.pcm import make_grad_object

        method = make_grad_object(mf)
    if getattr(mf, "device", None) == "gpu" and getattr(method, "device", None) != "gpu":
        raise JobError("解析梯度对象未报告 GPU 设备", "E_COMPUTE")
    if (mol.spin or solvated) and hasattr(method, "grid_response"):
        # These analytic gradients differentiate the moving DFT quadrature.
        method.grid_response = True
    return method


def _checked_gradient(gradient, mol):
    grad = np.asarray(_to_numpy(gradient), dtype=float)
    if grad.shape != (int(mol.natm), 3) or not np.isfinite(grad).all():
        raise JobError("核梯度形状不符或含非有限值：%r" % (grad.shape,), "E_COMPUTE")
    return grad


def _analytic_gradient(mf, mol):
    """Strict analytic nuclear derivative in Ha/Bohr, at a converged SCF."""
    if not mf.converged:
        raise JobError("解析核梯度需要已收敛的 SCF", "E_NOCONV")
    try:
        return _checked_gradient(_analytic_gradient_method(mf, mol).kernel(), mol)
    except JobError:
        raise
    except Exception as exc:
        raise JobError("解析核梯度失败：%s: %s" % (type(exc).__name__, exc),
                       "E_COMPUTE") from exc


def _nuclear_gradient(mf, mol, warnings):
    """Closed-shell frequency diagnostics retain their explicit downgrade policy."""
    if mol.spin:
        return _analytic_gradient(mf, mol), None
    try:
        return _checked_gradient(_analytic_gradient_method(mf, mol).kernel(), mol), None
    except Exception as exc:
        return None, "%s: %s" % (type(exc).__name__, exc)


def _gradient_report(grad, limits, note=None, *, atom_norm_gate=False):
    """Keep legacy Cartesian diagnostics; opt in to invariant frequency acceptance."""
    report = {
        "max": None, "rms": None, "ok": None,
        "units": "hartree/bohr",
        "max_tol": float(limits["max"]), "rms_tol": float(limits["rms"]),
        "error": note,
    }
    if grad is None:
        return report
    arr = np.asarray(grad, dtype=float)
    if atom_norm_gate and (arr.ndim != 2 or arr.shape[1] != 3 or not np.isfinite(arr).all()):
        report["error"] = note or "核梯度须为有限的 N×3 数组"
        return report
    flat = arr.reshape(-1)
    if flat.size == 0:
        report["error"] = note or "梯度为空"
        return report
    gmax = float(np.max(np.abs(flat)))
    grms = float(np.sqrt(np.mean(flat * flat)))
    gate_max = gmax
    if atom_norm_gate:
        gate_max = float(np.max(np.linalg.norm(arr, axis=1)))
        if not math.isfinite(gate_max) or not math.isfinite(grms):
            report["error"] = note or "核梯度范数不是有限数值"
            return report
    report["max"] = round(gmax, 10)
    report["rms"] = round(grms, 10)
    report["ok"] = bool(gate_max <= limits["max"] and grms <= limits["rms"])
    if atom_norm_gate:
        report["stationarity_gradient"] = {
            "schema": "molviz.stationarity-gradient/1",
            "units": "hartree/bohr",
            "max_atom_norm": gate_max,
            "max_atom_norm_tol": float(limits["max"]),
            "rms_cartesian_components": grms,
            "rms_cartesian_components_tol": float(limits["rms"]),
            "diagnostic_max_cartesian_component": gmax,
            "ok": report["ok"],
        }
    return report


def _gradient_gate_max(gradient):
    gate = gradient.get("stationarity_gradient")
    if gate is not None:
        return "max_atom_norm", gate["max_atom_norm"]
    return "max", gradient.get("max") or 0.0


def _curvature_report(freq_cm, n_imag, imag_freqs, soft_cm):
    """曲率分类：全正 / 鞍点 / 近零软模。

    all_positive 只表示没有虚频；reliable_minimum 还要求没有近零软模。
    """
    values = [float(x) for x in freq_cm]
    soft = sorted(x for x in values if IMAG_THRESHOLD <= x < soft_cm)
    if n_imag >= 2:
        cls = "higher_saddle"
    elif n_imag == 1:
        cls = "saddle"
    elif soft:
        cls = "minimum_soft"
    else:
        cls = "minimum"
    return {
        "class": cls,
        "all_positive": bool(n_imag == 0),
        "reliable_minimum": bool(n_imag == 0 and not soft),
        "n_imaginary": int(n_imag),
        "imaginary": list(imag_freqs),
        "n_soft": len(soft),
        "soft_modes": soft,
        "lowest_mode": (min(values) if values else None),
        "soft_threshold_cm": float(soft_cm),
        "imag_threshold_cm": float(IMAG_THRESHOLD),
    }


def _stationary_point(curvature, gradient):
    """按梯度判定驻点；曲率只负责极小/鞍点分类。

    P0-4 修订（2026-12-10）：近零软模（<50 cm^-1）仍可能是真实极小点，
    例如弱氢键团簇的分子间模式。软模降低 RRHO 可信度，但不否定
    「梯度达标 + 无虚频」这一驻点事实，因此不再把 minimum_soft 判成
    not_stationary；软模状态保留在 curvature.reliable_minimum 和
    thermo.soft_mode 里供消费方自行降级。
    """
    ok = gradient.get("ok")
    if ok is None:
        return "unknown"  # Missing diagnostic is not evidence of nonstationarity.
    if ok is not True:
        return "not_stationary"
    return "saddle" if curvature.get("n_imaginary") else "minimum"


def _thermo_reasons(curvature, gradient, model, n_imag):
    """列出 thermochemistry 不能标 valid 的全部原因（空列表 = 可以发布）。"""
    reasons = []
    if n_imag:
        reasons.append("曲率不全正：%d 个虚频（最负 %.2f cm^-1），不满足极小点热化学判据"
                       % (n_imag, curvature.get("lowest_mode") or 0.0))
    # 近零软模不等于非驻点：它只降低 RRHO 可信度。软模状态通过
    # curvature.reliable_minimum / thermo.soft_mode 单独发布，不阻断热化学。
    ok = gradient.get("ok")
    if ok is None:
        reasons.append("梯度未知：%s" % (gradient.get("error") or "核梯度未计算"))
    elif not ok:
        label, gmax = _gradient_gate_max(gradient)
        reasons.append("梯度未达标：%s %.2e / rms %.2e Ha/Bohr（阈值 %.2e / %.2e）"
                       % (label, gmax, gradient.get("rms") or 0.0,
                          gradient.get("max_tol") or 0.0,
                          gradient.get("rms_tol") or 0.0))
    if not model.get("same_level", False):
        reasons.append("几何来源 %s 未证明与本频率计算同一理论级别/约束模型"
                       % (model.get("geometry_source") or "未知"))
    return reasons


def _freq_model(spec, options, geometry_source, warnings, snapshot=None):
    """记录这次频率计算实际用的模型：方法/基组/溶剂/约束/几何来源。"""
    solvent = spec.get("solvent")
    if isinstance(solvent, dict):
        solvent_label = "%s/%s" % (solvent.get("model") or "PCM",
                                   solvent.get("solvent") or solvent.get("eps"))
    elif solvent:
        solvent_label = str(solvent)
    else:
        solvent_label = None
    constraints = options.get("constraints", options.get("constraint"))
    if isinstance(constraints, (list, tuple)):
        constraints = [str(x) for x in constraints]
    origin = str(geometry_source or "external_input").strip()
    if origin not in _GEOMETRY_ORIGINS:
        warnings.append("geometry_source=%r 不认识，按 external_input 处理" % (origin,))
        origin = "external_input"
    notes = {
        "opt_final": "几何来自本次作业同一方法/基组/溶剂/约束的优化末步",
        split_rhf.ORIGIN: ("已核对源优化代次、完整几何、实际 B3LYP 网格及占据子空间"
                           if split_rhf.b3lyp_link.selected(options) else
                           "已核对源优化代次、完整几何、实际 RHF 模型和占据子空间"),
        "external_input": "外部输入几何，未证明与本次频率同级别（热化学默认不发布）",
        "other_level": "已知来自其它理论级别/约束的几何（热化学默认不发布）",
    }
    return {
        "method": str(spec.get("method") or "B3LYP").upper(),
        "basis": spec.get("basis") or "6-31G(d)",
        "solvent": solvent_label,
        "constraints": "none" if constraints in (None, "", [], ()) else constraints,
        "geometry_source": origin,
        "same_level": origin in ("opt_final", split_rhf.ORIGIN),
        "note": notes.get(origin),
        **({name: snapshot[name] for name in _FREQ_MODEL_FIELDS} if snapshot is not None else {}),
        **({name: snapshot[name] for name in ("grid_policy", "conv_tol_grad", "libxc_version")}
           if snapshot is not None and split_rhf.b3lyp_link.selected(options) else {}),
    }


def _thermo_provenance(values):
    """Expose documented components of the same PySCF thermo call, if present."""
    def entry(key, unit):
        raw = values.get(key)
        if (isinstance(raw, (tuple, list)) and len(raw) == 2
                and isinstance(raw[1], str) and raw[1] == unit):
            return raw[0]
        return None

    def flag(key):
        raw = entry(key, "")
        return bool(raw) if isinstance(raw, (bool, np.bool_)) else None

    def number(key, unit):
        raw = entry(key, unit)
        if (isinstance(raw, (bool, np.bool_))
                or not isinstance(raw, (int, float, np.integer, np.floating))):
            return None
        try:
            value = float(raw)
        except (ValueError, TypeError, OverflowError):
            return None
        return value if math.isfinite(value) else None

    entropy, enthalpy = flag("qrrho"), flag("qrrho_enthalpy")
    approximation = None
    if entropy is not None and enthalpy is not None:
        approximation = "ideal_gas_qrrho" if entropy or enthalpy else "ideal_gas_rrho"
    symmetry = number("sym_number", "")
    result = {
        "approximation": approximation,
        "qrrho_entropy": entropy,
        "qrrho_enthalpy": enthalpy,
        "rotational_symmetry_number": (
            int(symmetry) if symmetry is not None and symmetry.is_integer() and symmetry > 0 else None),
    }
    for term in ("trans", "rot", "vib", "elec"):
        value = number("S_" + term, "Eh/K")
        converted = None if value is None else value * HARTREE2CAL
        result["s_" + term + "_cal_mol_k"] = (
            converted if converted is not None and math.isfinite(converted) else None)
    return result


def _fill_freqs(mol, mf, hess, result, warnings, outdir=None, options=None,
                model=None, gradient=None, *, harmonic_output=None):
    """谐波分析 + 热化学（坑 6：返回值都是 tuple，取 [0]）。

    P0-4：曲率、梯度、热化学用途分开判定，频率本身总是发布（非驻点频率也是
    合法诊断结果），但：
    - stationary_point 只有在梯度达标后才由曲率分类：无虚频为 minimum，有虚频为 saddle；
    - 近零软模不否定驻点，只把 curvature.class 标成 minimum_soft、
      curvature.reliable_minimum=false，并在 thermo.soft_mode 里保留；
    - thermo.valid 还要求几何与本计算同理论级别 / 同约束模型；
    - 有显著虚频时默认不发布数字（options.thermo_saddle=true 才计算诊断值），
      即使算了也标 valid=false、diagnostic_only=true。
    """
    from pyscf.hessian import thermo

    options = options or {}
    model = model or {}
    if gradient is None:
        gradient = _gradient_report(None, _gradient_limits(options, warnings),
                                    "核梯度未计算")
    res = thermo.harmonic_analysis(mol, hess, imaginary_freq=False)
    if harmonic_output is not None:
        harmonic_output.append(res)
    freq_cm = np.real(np.asarray(res["freq_wavenumber"], dtype=float))
    freq_au = np.real(np.asarray(res["freq_au"], dtype=float))
    result["frequencies"] = freq_cm.tolist()
    imag_freqs = [float(x) for x in freq_cm if float(x) < IMAG_THRESHOLD]
    n_imag = len(imag_freqs)
    result["imaginary"] = list(imag_freqs)
    result["n_imaginary"] = int(n_imag)
    soft_cm = _soft_mode_limit(options, warnings)
    curvature = _curvature_report(freq_cm, n_imag, imag_freqs, soft_cm)
    result["curvature"] = curvature
    result["gradient"] = gradient
    result["gradient_max"] = gradient.get("max")
    result["gradient_rms"] = gradient.get("rms")
    result["gradient_ok"] = gradient.get("ok")
    result["gradient_units"] = gradient.get("units")
    gate = gradient.get("stationarity_gradient")
    if gate is not None:
        result["stationarity_gradient"] = gate
    result["freq_model"] = model
    stationary = _stationary_point(curvature, gradient)
    result["stationary_point"] = stationary
    if n_imag:
        detail = ("梯度达标，驻点分类为鞍点" if stationary == "saddle"
                  else "仅表明负曲率，不足以认定该几何为鞍点")
        warnings.append("检测到 %d 个虚频（最负 %.1f cm^-1）：%s"
                        % (n_imag, float(freq_cm.min()), detail))
    if gradient.get("ok") is False:
        label, gmax = _gradient_gate_max(gradient)
        conclusion = "未通过数值驻点判据" if gate is not None else "该几何不是驻点"
        warnings.append("梯度未达驻点判据：%s %.2e / rms %.2e Ha/Bohr"
                        "（阈值 %.1e / %.1e），%s，不发布可信热化学"
                        % (label, gmax, gradient.get("rms") or 0.0,
                           gradient.get("max_tol") or 0.0,
                           gradient.get("rms_tol") or 0.0, conclusion))
    elif gradient.get("ok") is None:
        warnings.append("核梯度不可用（%s），无法证明该几何是驻点"
                        % (gradient.get("error") or "未知原因"))
    if curvature.get("n_soft"):
        warnings.append("检测到 %d 个近零软模（最低实频 %.2f cm^-1 < %.0f）；"
                        "软模不决定是否为驻点；若使用 RRHO，结果可能偏差较大"
                        % (curvature["n_soft"], curvature.get("lowest_mode") or 0.0,
                           curvature.get("soft_threshold_cm") or 0.0))
    if gate is not None:
        gradient_label = "max_atom_norm=%s rms_cartesian_components=%s diagnostic_max_component=%s" % (
            gate["max_atom_norm"], gradient.get("rms"), gradient.get("max"))
    else:
        gradient_label = "max=%s rms=%s" % (gradient.get("max"), gradient.get("rms"))
    log("FREQ %d 个振动模  最低 %s cm^-1  虚频 %d 个  软模 %d 个"
        "  梯度 %s ok=%s"
        % (len(freq_cm), np.round(freq_cm[:3], 2).tolist(), n_imag,
           curvature.get("n_soft", 0), gradient_label, gradient.get("ok")))
    _fill_modes(mol, res, freq_cm, outdir, result, warnings)

    def value(key):
        raw = th.get(key)
        if isinstance(raw, (tuple, list)):
            raw = raw[0]
        return None if raw is None else float(raw)

    reasons = _thermo_reasons(curvature, gradient, model, n_imag)
    consistency = {
        "model_consistency": model.get("model_consistency", "unknown"),
        "consistency_note": model.get("consistency_note"),
    }
    if consistency["model_consistency"] == "mixed":
        warnings.append(consistency["consistency_note"])
    linked_soft = (split_rhf.b3lyp_link.selected(options) and not n_imag and
                   (not len(freq_cm) or float(min(freq_cm)) < split_rhf.b3lyp_link.MIN_FREQ_THERMO))
    if linked_soft:
        reasons.append("B3LYP 跨作业频率含低于 50 cm^-1 的模式；仅发布诊断频率，不发布 RRHO 热化学")
    if linked_soft or (n_imag and not _as_bool(options.get("thermo_saddle"), False)):
        result["thermo_valid"] = False
        result["thermo_reason"] = "；".join(reasons)
        result["thermo"] = {
            **consistency,
            "valid": False,
            "diagnostic_only": True,
            "stationary_point": stationary,
            "curvature": curvature.get("class"),
            "n_imaginary": int(n_imag),
            "imaginary": list(imag_freqs),
            "gradient_ok": gradient.get("ok"),
            "gradient_max": gradient.get("max"),
            "gradient_rms": gradient.get("rms"),
            "same_level": model.get("same_level"),
            "geometry_source": model.get("geometry_source"),
            "soft_mode": bool(curvature.get("n_soft")),
            "reliable_minimum": bool(curvature.get("reliable_minimum")),
            "thermo_reason": result["thermo_reason"],
            "note": ("B3LYP 跨作业低频模式的 RRHO 热化学不发布" if linked_soft else
                     "有显著虚频时默认不发布 RRHO 热化学；如需诊断值请设 options.thermo_saddle=true"),
        }
        if linked_soft:
            log("THERMO 跳过：未满足 B3LYP 跨作业 50 cm^-1 热化学发布条件")
        else:
            log("THERMO 跳过：有 %d 个虚频，不发布标准 RRHO 热化学" % n_imag)
        return

    try:
        th = thermo.thermo(mf, freq_au, T_KELVIN, P_PASCAL)
    except Exception as exc:
        warnings.append("热力学量计算失败（%s: %s），频率照常给出"
                        % (type(exc).__name__, exc))
        result["thermo_valid"] = False
        result["thermo_reason"] = "thermo.thermo 失败：%s" % (exc,)
        result["thermo"] = {
            **consistency,
            "valid": False,
            "diagnostic_only": True,
            "stationary_point": stationary,
            "curvature": curvature.get("class"),
            "n_imaginary": int(n_imag),
            "gradient_ok": gradient.get("ok"),
            "gradient_max": gradient.get("max"),
            "gradient_rms": gradient.get("rms"),
            "same_level": model.get("same_level"),
            "geometry_source": model.get("geometry_source"),
            "soft_mode": bool(curvature.get("n_soft")),
            "reliable_minimum": bool(curvature.get("reliable_minimum")),
            "thermo_reason": result["thermo_reason"],
            "note": "thermo.thermo 失败，数字不可用",
        }
        return
    s_tot = value("S_tot")
    valid = not reasons
    result["thermo_valid"] = bool(valid)
    result["thermo_reason"] = None if valid else "；".join(reasons)
    result["thermo"] = {
        **consistency,
        "valid": bool(valid),
        "diagnostic_only": not valid,
        "stationary_point": stationary,
        "curvature": curvature.get("class"),
        "n_imaginary": int(n_imag),
        "imaginary": list(imag_freqs),
        "soft_mode": bool(curvature.get("n_soft")),
        "soft_mode_lowest": curvature.get("lowest_mode"),
        "reliable_minimum": bool(curvature.get("reliable_minimum")),
        "temperature": T_KELVIN,
        "pressure_pa": P_PASCAL,
        "zpe_hartree": value("ZPE"),
        "e_zpve": value("E_0K"),
        "h_298": value("H_tot"),
        "g_298": value("G_tot"),
        "s_cal_mol_k": None if s_tot is None else round(s_tot * HARTREE2CAL, 4),
        "s_elec_hartree_per_k": value("S_elec"),
        **_thermo_provenance(th),
        "electronic_multiplicity": int(mf.mol.multiplicity),
        "gradient_ok": gradient.get("ok"),
        "gradient_max": gradient.get("max"),
        "gradient_rms": gradient.get("rms"),
        "same_level": model.get("same_level"),
        "geometry_source": model.get("geometry_source"),
        "thermo_reason": result["thermo_reason"],
    }
    log("THERMO ZPE=%.6f Ha  E(ZPVE)=%.9f  H=%.9f  G=%.9f  S=%.2f cal/mol/K"
        % (value("ZPE") or 0.0, value("E_0K") or 0.0, value("H_tot") or 0.0,
           value("G_tot") or 0.0, (s_tot or 0.0) * HARTREE2CAL))


IR_RESULT_FIELDS = ("ir_frequencies", "ir_intensities", "ir_model", "ir_units", "ir_method")


def _clear_ir_payload(result):
    for field in IR_RESULT_FIELDS:
        result.pop(field, None)


def _scf_method_label(mf):
    # UKS/RKS 继承 UHF/RHF，istype("RHF") 对 RKS 也为真；先按实际类名判定。
    label = type(mf).__name__.upper()
    if label in ("UHF", "UKS", "RHF", "RKS", "ROHF", "ROKS"):
        return label
    for name in ("UKS", "UHF", "RKS", "RHF", "ROKS", "ROHF"):
        try:
            if mf.istype(name):
                return name
        except Exception:
            pass
    return label


def _fill_ir(mol, mf, hess, spec, options, result, warnings):
    """可选：偶极导数 -> 红外强度（km/mol）。气相、CPU、闭壳层与 UHF/UKS 开壳层。

    复用 vib.py 的模式与强度实现；每算一个原子坐标分量要两次位移 SCF，
    所以 3N 个分量就是 6N 次 SCF，大体系很慢，必须由 options.ir 显式打开。
    位移点用与频率相同的 spec/options 重建 SCF；开壳层初始密度是 (2,nao,nao)。
    """
    if not options.get("ir"):
        return

    def unavailable(status, reason):
        _clear_ir_payload(result)
        result.update(ir_status=status, ir_reason=reason)
        warnings.append(reason)

    _clear_ir_payload(result)
    if spec.get("solvent"):
        unavailable("skipped_solvent", "PCM/SMD 溶液模型的偶极导数尚未验证，已跳过红外强度")
        return
    if _device_name(spec) == "gpu":
        unavailable("skipped_device", "GPU 位移 SCF 的红外强度尚未验证，已跳过")
        return
    method = str(spec.get("method") or "B3LYP")
    tag = method.upper()
    if any(mark in tag for mark in ("-D3", "-D4", "DISPERSION", "WB97XD", "WB97X-D")):
        unavailable("skipped_dispersion", "色散校正方法 %s 的红外强度尚未验证，已跳过" % method)
        return
    try:
        try:
            import vib as _vib
        except ImportError:
            from molviz import vib as _vib
    except Exception as exc:
        unavailable("skipped_module", "红外强度模块不可用（%s: %s），已跳过"
                    % (type(exc).__name__, exc))
        return

    t0 = time.time()
    step = 0.005
    basis = spec.get("basis")
    spin = int(mol.spin)
    mult = spin + 1
    requested_mult = int(spec.get("mult", 1) or 1)
    try:
        nproc = max(1, min(8, int(spec.get("nproc") or 4)))
        if getattr(mf, "disp", None) or (hasattr(mf, "do_disp") and mf.do_disp()):
            unavailable("skipped_dispersion", "该 SCF 使用色散校正，已跳过红外强度")
            return
        ir_options = dict(options)

        # 频率与红外必须用同一个电子结构模型：主 SCF、mol 和请求多重度先对齐。
        if requested_mult != mult:
            raise ValueError(
                "红外强度模型多重度不一致：mol.spin=%d（mult=%d），请求 mult=%d"
                % (spin, mult, requested_mult))
        main_mult = int(mol.multiplicity)
        if main_mult != requested_mult:
            raise ValueError("红外强度主分子多重度 %d 与请求 mult=%d 不一致"
                             % (main_mult, requested_mult))
        main_xc = getattr(mf, "xc", None)
        main_grid = getattr(getattr(mf, "grids", None), "level", None)
        main_df = getattr(mf, "with_df", None) is not None
        main_cart = bool(mol.cart)
        main_ecp = mol.ecp
        main_nao = int(mol.nao_nr())

        def _factory(moved):
            built = _prepare_method(moved, spec, ir_options, quiet=True)[0]
            built_mult = int(built.mol.multiplicity)
            built_spin = int(built.mol.spin)
            if built_mult != requested_mult or built_spin != spin:
                raise RuntimeError(
                    "IR 位移 SCF 多重度不一致：期望 mult=%d/spin=%d，实际 mult=%d/spin=%d"
                    % (requested_mult, spin, built_mult, built_spin))
            if str(getattr(built, "xc", None)) != str(main_xc):
                raise RuntimeError("IR 位移 SCF 的方法/泛函 %r 与频率模型 %r 不一致"
                                   % (getattr(built, "xc", None), main_xc))
            built_grid = getattr(getattr(built, "grids", None), "level", None)
            if built_grid != main_grid:
                raise RuntimeError("IR 位移 SCF 的网格 %r 与频率模型 %r 不一致"
                                   % (built_grid, main_grid))
            if (getattr(built, "with_df", None) is not None) != main_df:
                raise RuntimeError("IR 位移 SCF 的 DF 设置与频率模型不一致")
            if (bool(built.mol.cart) != main_cart or built.mol.ecp != main_ecp
                    or int(built.mol.nao_nr()) != main_nao):
                raise RuntimeError("IR 位移 SCF 的基组/ECP/球谐约定与频率模型不一致")
            return built

        log("IR 0/1 振动模式分析（不额外做 SCF）")
        analysis = _vib.analyze(mol, hess)
        freqs = np.asarray(analysis["frequencies"], dtype=float)
        modes = np.asarray(analysis["modes"], dtype=float)
        nmodes = len(freqs)
        log("IR 1/1 共 %d 个振动模；开始 6N=%d 次位移 SCF（%d 线程）"
            % (nmodes, 6 * mol.natm, nproc))
        dm = np.asarray(_to_numpy(mf.make_rdm1()), dtype=float)
        expected_dm = (2, main_nao, main_nao) if spin else (main_nao, main_nao)
        if dm.shape != expected_dm:
            raise ValueError("红外强度初始密度形状应为 %s，实际 %s"
                             % (expected_dm, dm.shape))
        if not np.isfinite(dm).all():
            raise ValueError("红外强度初始密度包含非有限数值")

        def _ir_progress(done, total):
            every = max(1, total // 20)
            if done == total or done % every == 0:
                log("IR %d/%d 原子分量（已完成 %d 次位移 SCF）"
                    % (done, total, 2 * done))

        intensities = _vib.ir_intensities(
            mol, modes[:, :nmodes], method=method, basis=basis, dm=dm,
            step=step, nproc=nproc, progress=_ir_progress, scf_factory=_factory,
        )
        intensities = np.asarray(intensities, dtype=float)
        if (freqs.shape != (nmodes,) or not np.isfinite(freqs).all()
                or intensities.shape != (nmodes,) or not np.isfinite(intensities).all()
                or np.any(intensities < 0)
                or ("frequencies" in result and len(result["frequencies"]) != nmodes)):
            raise ValueError("红外强度和振动模数量不匹配，或包含无效数值")
        snapshot = result.get("hessian", {}).get("model")
        if snapshot is None:
            snapshot = _hess_model_snapshot(
                mol, spec, options, _hess_tuning(options, warnings),
                str(options.get("freq_method") or "analytic"), mf=mf)
        ir_model = {name: snapshot[name] for name in (
            "method", "basis", "scf_grid", "df", "auxbasis", "conv_tol", "max_cycle", "device",
        )}
        if spin:
            scf_method = result.get("scf_method")
            spin_square = result.get("spin_square")
            spin_contaminated = result.get("spin_contaminated")
            if scf_method not in ("UHF", "UKS") or spin_square is None:
                report = _spin_report(mf, mol)
                scf_method = report["method"]
                spin_square = report["s_squared"]
                spin_contaminated = report["contaminated"]
        else:
            scf_method = _scf_method_label(mf)
            spin_square = result.get("spin_square")
            spin_contaminated = result.get("spin_contaminated")
        if "mult" in result and int(result["mult"]) != mult:
            raise ValueError("结果多重度 %r 与红外模型 mult=%d 不一致"
                             % (result.get("mult"), mult))
        if "spin" in result and int(result["spin"]) != spin:
            raise ValueError("结果 spin(2S)=%r 与红外模型 spin=%d 不一致"
                             % (result.get("spin"), spin))
        if spin and spin_square is None:
            raise ValueError("开壳层红外强度缺少 <S²>，不能发布自旋模型")
        ir_model.update(
            spin=spin, mult=mult, scf_method=scf_method,
            spin_square=(None if spin_square is None else float(spin_square)),
            spin_contaminated=spin_contaminated,
            step_angstrom=step, units="km/mol", same_model_as_freq=True, solvent=None,
        )
    except Exception as exc:
        reason = "%s: %s" % (type(exc).__name__, next(iter(str(exc).splitlines()), ""))
        unavailable("failed", "红外强度计算失败（%s），频率照常给出" % reason)
        log("IR 失败：%s" % reason)
        return

    result.update(
        ir_status="ok", ir_reason=None, ir_model=ir_model,
        ir_frequencies=[round(float(x), 4) for x in freqs],
        ir_intensities=[round(float(x), 4) for x in intensities],
        ir_units="km/mol", ir_method="%s/%s" % (method, basis or ""),
    )
    log("IR 完成 %d 根谱线  %.1f s  最强 %.2f km/mol"
        % (nmodes, time.time() - t0, max(intensities, default=0.0)))


def _run_freq(mf, mol, spec, options, result, warnings, dm0=None, dm_source="default",
              outdir=None, geometry_source="external_input", verified_opt=None):
    """在给定 mf/mol 上算 SCF -> Hessian -> 频率 -> 梯度 -> 热化学。

    geometry_source 由内部调用方选择；只有本次优化成功后才使用 opt_final。
    """
    raman_mode = options.get("raman_mode")
    want_all_raman=options.get(raman_all_modes.OPTION) is True
    harmonic_output=[] if want_all_raman else None
    isotope_want=_isotope_expect(spec,options)
    if raman_mode is not None or want_all_raman or isotope_want is not None:
        if _hf_integral_model(mf) != {"kind": "conventional"}:
            raise JobError("Raman requires conventional RHF", "E_USAGE")
        mf.conv_tol = min(mf.conv_tol, static_alpha.SCF_TOL)
        mf.conv_tol_grad = min(1e-8, math.sqrt(mf.conv_tol))
    t0 = time.time()
    if dm0 is not None:
        log("FREQ SCF 起点：%s 的密度" % dm_source)
        try:
            energy = mf.kernel(dm0=dm0)
        except TypeError as exc:
            if mol.spin:
                raise JobError("FREQ SCF 拒绝优化末步 α/β 密度：%s" % exc, "E_COMPUTE") from exc
            energy = mf.kernel()
    else:
        energy = mf.kernel()
    if _device_name(spec) == "gpu":
        import cupy
        cupy.cuda.Device().synchronize()
    scf_seconds = time.time() - t0
    result["scf_seconds"] = scf_seconds
    freq_start = time.perf_counter()
    result["energy"] = float(energy)
    result["cycles"] = int(mf.cycles)
    result["scf_converged"] = bool(mf.converged)
    log("FREQ SCF E=%.12f cycles=%d %.1f s" % (float(energy), int(mf.cycles), scf_seconds))
    if not mf.converged:
        raise JobError("频率计算的主 SCF 未收敛（%d 个周期），Hessian 与频率不可靠"
                       % int(mf.cycles), "E_NOCONV")

    if verified_opt is not None:
        try:
            variant = split_rhf.selected(options)
            result[variant.match] = split_rhf.compare_reference(mf, spec, verified_opt)
            if variant is split_rhf.B3LYP:
                result["scf_method"] = "RKS"
            geometry_source = split_rhf.ORIGIN
        except (ValueError, TypeError, ArithmeticError, np.linalg.LinAlgError) as exc:
            raise JobError("linked OPT/FREQ reference replay refused: %s" % exc, "E_NOCONV") from None
    if mol.spin:
        if mf.mol.multiplicity != result["mult"]:
            raise JobError("FREQ SCF 多重度与热化学请求不一致", "E_COMPUTE")
        _record_spin(mf, mol, result, warnings)
    ir_capture=None
    shared_capture=None
    if shared_numeric_ir.selected(options):
        try:
            shared_binding=shared_numeric_ir.native_scope(spec,os.environ.get("MOLVIZ_HESS_CACHE"))
            shared_capture=shared_numeric_ir.Capture(mf,mol,shared_binding,spec)
        except (TypeError,ValueError,ArithmeticError) as exc:
            raise JobError("Requested B3LYP shared numeric IR scope rejected: %s" % exc,"E_USAGE") from exc
    elif rhf_analytic_ir.OPTION in options:
        try:
            ir_binding=rhf_analytic_ir.native_spec(spec,os.environ.get("MOLVIZ_HESS_CACHE"))
            if ir_binding is None:
                raise ValueError("Analytic IR options do not come from the explicit input")
            ir_capture=rhf_analytic_ir.Capture(mf,mol,ir_binding,spec["atoms"])
        except (TypeError,ValueError,ArithmeticError) as exc:
            raise JobError("Analytic IR scope or native reference rejected: %s" % exc,"E_USAGE") from exc
    if shared_capture is not None:
        hess, meta = _calc_hessian(mf,mol,spec,options,warnings,shared_ir=shared_capture)
    elif ir_capture is None:
        hess, meta = _calc_hessian(mf, mol, spec, options, warnings)
    else:
        hess, meta = _calc_hessian(mf,mol,spec,options,warnings,ir_capture=ir_capture)
    evidence = meta.pop("_experimental_solver_evidence", None)
    if evidence is not None:
        result["hessian_solver_evidence"] = evidence
        result["scf_method"] = _scf_method_label(mf)
    result["hessian_method"] = meta["model"]["freq_method"]
    device = _device_name(spec)
    result["hessian_kind"] = ("%s_gpu" % result["hessian_method"]
                              if device == "gpu" else result["hessian_method"])
    meta["kind"] = result["hessian_kind"]
    meta["scf_cycles"] = int(mf.cycles)
    meta["dm_source"] = dm_source
    meta["scf_seconds"] = round(scf_seconds, 2)
    result["hessian"] = meta

    # P0-4：驻点判据用的核梯度必须在同一个已收敛波函数上算。失败只降级成
    # gradient_ok=None（热化学因此不发布 valid），不影响频率本身。
    # A submitted label is not evidence. It can only downgrade an external
    # geometry to known-other-level, never impersonate our own OPT stage.
    if geometry_source == "external_input":
        claimed = options.get("geometry_source")
        if claimed == "other_level":
            geometry_source = "other_level"
        elif claimed is not None and claimed != "external_input":
            warnings.append("独立频率计算忽略 options.geometry_source 声明；不以输入标签验收同级别几何。")
    snapshot = meta["model"]
    limits = _gradient_limits(options, warnings)
    grad, grad_note = _nuclear_gradient(mf, mol, warnings)
    if device == "gpu" and grad is None:
        raise JobError("GPU 频率的中心解析梯度不可用：%s" % grad_note, "E_COMPUTE")
    if split_rhf.b3lyp_link.selected(options):
        if grad is None:
            raise JobError("B3LYP linked endpoint gradient unavailable: %s" % grad_note, "E_COMPUTE")
        meta["b3lyp_cartesian_gradient"] = grad.tolist()
    if grad is None and snapshot["gradient_grid_response"] is True:
        snapshot.update(
            gradient_grid_response=None, grid_response_consistent=None,
            model_consistency="unknown",
            consistency_note="Diagnostic gradient unavailable; grid response consistency is unknown.",
        )
    model = _freq_model(spec, options, geometry_source, warnings, snapshot=snapshot)
    model.update(device=device, hessian_kind=result["hessian_kind"],
                 xc=snapshot["xc"], cart=snapshot["cart"], ecp=snapshot["ecp"],
                 grid=snapshot["scf_grid"], hessian_grid=meta["grid"],
                 hessian_method=result["hessian_method"])
    model.update({name: result[name] for name in ("charge", "mult", "spin", "scf_method",
                  "spin_square", "spin_expected", "spin_deviation", "spin_contaminated",
                  "spin_note") if name in result})
    if grad_note:
        log("GRAD 核梯度计算失败（%s），梯度达标无法判定" % grad_note)
    _fill_freqs(mol, mf, hess, result, warnings, outdir=outdir, options=options,
                model=model, gradient=_gradient_report(grad, limits, grad_note,
                                                       atom_norm_gate=(device == "cpu")),
                harmonic_output=harmonic_output)
    if shared_capture is not None:
        try:
            if __package__:
                from molviz import vib as _ir_vib
            else:
                import vib as _ir_vib
            proof=shared_numeric_ir.result(shared_capture,hess,result,_ir_vib)
            fr=[round(float(v),4) for v in proof["frequencies"]]
            it=[round(float(v),4) for v in proof["intensities"]]
            shared_numeric_ir.verify(proof,mol.natm,shared_capture.binding,
                [a[1:] for a in spec["atoms"]],shared_capture.grid,result["frequencies"],fr,it,
                expected_tol=shared_capture.tol)
            ir_model={name:snapshot[name] for name in ("method","basis","scf_grid","df","auxbasis",
                                                     "conv_tol","max_cycle","device")}
            ir_model.update(spin=0,mult=1,scf_method="RKS",spin_square=None,spin_contaminated=None,
                dipole_derivative="numeric-shared-native-displaced-SCF",solver=shared_numeric_ir.SOLVER,
                step_angstrom=proof["step_angstrom"],step_bohr=proof["step_bohr"],
                units="km/mol",same_model_as_freq=True,solvent=None)
            result.update(ir_status="ok",ir_reason=None,ir_model=ir_model,ir_frequencies=fr,
                ir_intensities=it,ir_method="B3LYP/%s" % spec.get("basis"),ir_units="km/mol",
                scf_method="RKS",shared_numeric_ir_evidence=proof)
            log("IR central finite difference: %d native B3LYP Hessian SCFs reused at step %.3g Bohr; no extra SCF"
                % (proof["shared_displaced_scf_count"],proof["step_bohr"]))
        except (TypeError,ValueError,ArithmeticError,ImportError) as exc:
            raise JobError("Requested shared numeric B3LYP IR failed native verification: %s" % exc,"E_COMPUTE") from exc
    elif split_rhf.b3lyp_linked_ir.selected(options):
        try:
            if verified_opt is None:
                raise ValueError("Linked B3LYP IR has no verified optimization source")
            receipt = verified_opt["receipt"]
            harmonic = split_rhf.verify_harmonics(result,receipt["atoms_angstrom"],receipt["atoms_bohr"],
                                                   return_modes=True)
            split_rhf.b3lyp_linked_ir.populate(result,verified_opt,harmonic)
            log("Linked B3LYP IR: %d pinned native Hessian SCFs reused; no additional IR SCF" % (6*mol.natm))
        except (TypeError, ValueError, KeyError, ArithmeticError, np.linalg.LinAlgError) as exc:
            raise JobError("Requested linked B3LYP IR refused: %s" % exc,"E_COMPUTE") from exc
    elif ir_capture is None:
        _fill_ir(mol, mf, hess, spec, options, result, warnings)
    else:
        try:
            if __package__:
                from molviz import vib as _ir_vib
            else:
                import vib as _ir_vib
            proof=rhf_analytic_ir.result(ir_capture,hess,result,_ir_vib)
            fr=[round(float(v),4) for v in proof["frequencies"]]
            it=[round(float(v),4) for v in proof["intensities"]]
            rhf_analytic_ir.verify(proof,mol.natm,ir_capture.bind,result["frequencies"],fr,it)
            ir_model={name:snapshot[name] for name in ("method","basis","scf_grid","df","auxbasis",
                                                     "conv_tol","max_cycle","device")}
            ir_model.update(spin=0,mult=1,scf_method="RHF",spin_square=None,spin_contaminated=None,
                dipole_derivative="analytic-nuclear-response",solver=rhf_analytic_ir.SOLVER,step_angstrom=None,
                units="km/mol",same_model_as_freq=True,solvent=None)
            result.update(ir_status="ok",ir_reason=None,ir_model=ir_model,ir_frequencies=fr,
                          ir_intensities=it,ir_method="RHF/%s" % spec.get("basis"),ir_units="km/mol",
                          scf_integral_model=_hf_integral_model(mf),scf_method="RHF",
                          analytic_ir_evidence=proof)
            log("IR analytic RHF: reuse one verified native Hessian nuclear CPHF, zero displaced SCFs")
        except (TypeError,ValueError,ArithmeticError,ImportError) as exc:
            raise JobError("Requested analytic RHF IR failed native verification: %s" % exc,"E_COMPUTE") from exc
    if isotope_want is not None:
        result["isotope_frequency_evidence"]=_isotope_result(mf,mol,hess,grad,result,isotope_want)
        result["scf_method"]=_scf_method_label(mf)
        result["scf_integral_model"]=_hf_integral_model(mf)
    if want_all_raman:
        if len(harmonic_output)!=1:
            raise JobError("Raman table requires exactly one native harmonic analysis","E_COMPUTE")
        result["raman_all_modes_evidence"]=_run_raman_table(mf,mol,hess,grad,result,spec,options,harmonic_output[0])
        result["scf_method"]=_scf_method_label(mf)
        result["scf_integral_model"]=_hf_integral_model(mf)
    if raman_mode is not None:
        raman_solver=options.get(raman_analytic.OPTION)
        if raman_solver is None:
            result["raman_evidence"] = _run_static_raman(mf, mol, hess, grad, result, raman_mode)
        else:
            result["raman_evidence"] = _run_static_raman(mf, mol, hess, grad, result,
                                                         raman_mode, alpha_solver=raman_solver)
            result["scf_method"] = _scf_method_label(mf)
        result["scf_integral_model"] = _hf_integral_model(mf)
    if device == "gpu":
        cupy.cuda.Device().synchronize()
    result["frequency_seconds"] = time.perf_counter() - freq_start
    return meta


# ---------------------------------------------------------------------- TD-DFT
def _td_nstates(options, warnings):
    """options.nstates -> 激发态个数。默认 10，合法范围 1..50。"""
    raw = options.get("nstates", TD_DEFAULT_STATES)
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        raw = TD_DEFAULT_STATES
    try:
        if isinstance(raw, bool):
            raise TypeError
        fvalue = float(raw)
    except (TypeError, ValueError):
        raise JobError("options.nstates 必须是 1..%d 的整数，收到 %r"
                       % (TD_MAX_STATES, raw), "E_USAGE")
    if not math.isfinite(fvalue) or fvalue != int(fvalue):
        raise JobError("options.nstates 必须是整数，收到 %r" % (raw,), "E_USAGE")
    value = int(fvalue)
    if value < 1:
        raise JobError("options.nstates 至少为 1，收到 %r" % (raw,), "E_USAGE")
    if value > TD_MAX_STATES:
        warnings.append("nstates=%d 超过上限 %d，已按 %d 个态计算"
                        % (value, TD_MAX_STATES, TD_MAX_STATES))
        log("TD nstates=%d 超上限，夹到 %d" % (value, TD_MAX_STATES))
        value = TD_MAX_STATES
    return value


def _td_root_vector(raw, label):
    try:
        vector = np.asarray(_to_numpy(raw))
    except (TypeError, ValueError, OverflowError) as exc:
        raise JobError("%s数组不合法：%s: %s" % (label, type(exc).__name__, exc),
                       "E_COMPUTE") from exc
    if vector.ndim != 1 or vector.size == 0 or vector.dtype.kind not in "fiu":
        raise JobError("%s必须是非空实数根数组" % label, "E_COMPUTE")
    bad = np.flatnonzero(~np.isfinite(vector))
    if bad.size:
        raise JobError("第 %d 根%s含非有限数值" % (int(bad[0]) + 1, label), "E_COMPUTE")
    return vector


def _td_ms_verified(mf, solver, spin, root_count):
    """Check the actual unrestricted X/Y blocks, not the solver's label."""
    from pyscf.tdscf import uhf, uks

    if (type(solver) not in (uhf.TDA, uhf.TDHF, uks.TDA, uks.TDDFT, uks.CasidaTDDFT)
            or getattr(solver, "_scf", None) is not mf):
        return False
    occupations = np.asarray(mf.mo_occ)
    if (occupations.ndim != 2 or len(occupations) != 2
            or not np.isin(occupations, (0, 1)).all()):
        return False
    occupied = np.count_nonzero(occupations, axis=1)
    if occupied[0] - occupied[1] != spin:
        return False
    shapes = [(count, occupations.shape[1] - count) for count in occupied]

    def valid_channels(channels, allow_zero):
        if not isinstance(channels, (tuple, list)) or len(channels) != 2:
            return False
        for block, shape in zip(channels, shapes):
            values = np.asarray(block)
            if allow_zero and values.ndim == 0 and values == 0:
                continue  # TDA uses scalar zero for each Y block.
            if values.shape != shape or values.dtype.kind not in "fiuc" or not np.isfinite(values).all():
                return False
        return True

    xy = getattr(solver, "xy", None)
    return isinstance(xy, (tuple, list)) and len(xy) == root_count and all(
        isinstance(root, (tuple, list)) and len(root) == 2
        and valid_channels(root[0], False) and valid_channels(root[1], True)
        and any(np.any(block) for block in root[0]) for root in xy
    )


def _tdopt_guarded_response(td, root, shape):
    """Only positive-metric converged restricted roots may guide TDOPT."""
    e = np.asarray(getattr(td, "e", None))
    flags = np.asarray(getattr(td, "converged", None))
    xy = getattr(td, "xy", None)
    if (e.ndim != 1 or e.dtype.kind not in "fiu" or not np.isfinite(e).all()
            or flags.shape != e.shape or flags.dtype.kind != "b"
            or len(e) < td.nstates or root >= len(e)
            or not isinstance(xy, (list, tuple)) or len(xy) != len(e)):
        raise JobError("TD optimization has incomplete or malformed tracking roots", "E_NOCONV")
    if np.any(e <= 1e-4) or not np.all(flags):
        invalid = (np.flatnonzero((e <= 1e-4) | (~flags)) + 1).tolist()
        raise JobError("TD optimization cannot use nonconverged/collapsed tracking roots %s" % invalid,
                       "E_NOCONV")
    out = []
    for index, axes in enumerate(xy):
        if not isinstance(axes, (list, tuple)) or len(axes) != 2:
            raise JobError("TD optimization root %d has malformed amplitudes" % (index+1), "E_NOCONV")
        x, y = map(np.asarray, axes)
        if (x.shape != shape or x.dtype.kind not in "fiu" or y.dtype.kind not in "fiu"
                or (y.shape != shape and not (y.ndim == 0 and y == 0))
                or not np.isfinite(x).all() or not np.isfinite(y).all()):
            raise JobError("TD optimization root %d has non-real or malformed amplitudes" % (index+1),
                           "E_NOCONV")
        # RHF/RKS returns alpha-spin amplitudes. PySCF scales by ABS(norm),
        # so even a converged positive-frequency root can retain negative norm.
        px, py = float(np.linalg.norm(x))**2, float(np.linalg.norm(y))**2
        metric = 2. * (px - py)
        if not math.isfinite(metric) or abs(metric - 1.) > 1e-6:
            raise JobError("TD optimization root %d has invalid positive excitation metric (2*(||X||^2-||Y||^2)=%g)"
                           % (index+1, metric), "E_NOCONV")
        v = np.asarray(x + y, dtype=float)
        n = float(np.linalg.norm(v))
        if not math.isfinite(n) or n <= 0.:
            raise JobError("TD optimization root %d has invalid transition amplitude" % (index+1), "E_NOCONV")
        out.append(v / n)
    return e, out


def _tdopt_point(mol, spec, options, previous=None, gradient=True):
    """Compute one adiabatic TD energy and its analytic derivative."""
    from pyscf import gto
    from pyscf.data.nist import HARTREE2EV

    mf, kind, _ = _prepare_method(mol, spec, options, quiet=True)
    if getattr(mf, "with_df", None) is not None:
        raise JobError("TD optimization requires exact integrals", "E_USAGE")
    scf_energy = float(mf.kernel())
    if not mf.converged or not np.isfinite(scf_energy):
        raise JobError("TD optimization reference SCF failed", "E_NOCONV")
    occ = mf.mo_occ > 0
    available = int(occ.sum() * (~occ).sum())
    state = options["td_state"]
    if state > available:
        raise JobError("td_state exceeds the occupied-virtual space", "E_USAGE")
    try:
        if options["td_solver"] == "tda":
            td = mf.TDA()
        else:
            td = mf.TDDFT() if kind == "dft" else mf.TDHF()
        td.singlet = True
        td.nstates = min(state + 2, available)
        td.conv_tol = 1e-8
        if options["td_solver"] == "tda":
            # Retain Davidson directions below the default sqrt(lindep)=1e-6
            # until the requested TDA residual threshold has been reached.
            td.lindep = 1e-16
        root = state - 1
        anchor = None
        if options.get(tdopt_anchor.OPTION) is True:
            try:
                anchor = tdopt_anchor.solve(mf, td, mol, root)
            except (ValueError, ArithmeticError) as exc:
                raise JobError(str(exc), "E_NOCONV") from exc
        else:
            td.kernel()
        energies, response = _tdopt_guarded_response(td, root, (int(occ.sum()), int((~occ).sum())))
        excitation = float(energies[root])
        want_emission = options.get("vertical_emission") is True
        strength = float((td.oscillator_strength(gauge="length") if want_emission
                          else td.oscillator_strength())[root])
        if not np.isfinite([excitation, strength]).all() or excitation <= 1e-4 or strength < 0.:
            raise JobError("Invalid or collapsed excitation / length-gauge oscillator strength", "E_NOCONV")

        occupied, virtual = mf.mo_coeff[:, occ], mf.mo_coeff[:, ~occ]
        selected = response[root]
        if anchor is not None:
            try:
                proof = tdopt_anchor.certify(anchor, td, energies, response, root,
                                             previous, mol, occupied, virtual)
            except (ValueError, ArithmeticError) as exc:
                raise JobError(str(exc), "E_NOCONV") from exc
        if previous is not None:
            old_mol, old_occ, old_vir, old, old_energy = previous
            cross = gto.intor_cross("int1e_ovlp", old_mol, mol)
            co = old_occ.T @ cross @ occupied
            cv = old_vir.T @ cross @ virtual
            overlaps = [abs(float(np.vdot(old, co @ amplitude @ cv.T)))
                        for amplitude in response]
            competitor = max(overlaps[:root] + overlaps[root+1:], default=0.0)
            # Require an unambiguous continuation of the same energy-ordered root.
            if (excitation < 0.25 * old_energy or len(overlaps) < td.nstates
                    or overlaps[root] < 0.65 or overlaps[root] - competitor < 0.10):
                raise JobError(
                    "TD root continuity could not be established (target overlap %.3f, "
                    "largest competing overlap %.3f, roots %d/%d)"
                    % (overlaps[root], competitor, len(overlaps), td.nstates), "E_NOCONV")
        if want_emission:
            pos = np.asarray(td.transition_dipole(xy=[td.xy[root]]))
            if (pos.shape != (1, 3) or pos.dtype.kind not in "fi"
                    or not np.isfinite(pos).all() or strength < 0):
                raise JobError("Invalid length-gauge transition dipole", "E_NOCONV")
        derivative = td.nuc_grad_method().kernel(state=state) if gradient else None
    except NotImplementedError as exc:
        raise JobError("TD gradient or solver is unsupported: %s" % exc, "E_USAGE") from exc
    except (RuntimeError, np.linalg.LinAlgError) as exc:
        raise JobError("TD solver or response equations failed: %s" % exc, "E_NOCONV") from exc

    row = dict(energy=scf_energy + excitation, scf_energy=scf_energy,
               excitation_energy_ev=excitation * HARTREE2EV,
               oscillator_strength=strength, xyz=_mol_xyz(mol))
    if anchor is not None:
        row[tdopt_anchor.KEY] = proof
    if want_emission:
        row["_emission_evidence"] = dict(gauge="length", state=state,
                solver=td_emission.solver_label(options["td_solver"], spec["method"]),
                gap_hartree=excitation, transition_position_au=pos[0].tolist(), xyz=row["xyz"])
    if gradient:
        derivative = np.asarray(derivative)
        if derivative.shape != (mol.natm, 3) or not np.isfinite(derivative).all():
            raise JobError("Invalid excited-state nuclear gradient", "E_NOCONV")
        row["gmax"] = float(np.abs(derivative).max())
    return row, derivative, (mol.copy(), occupied, virtual, selected, excitation)


def _run_tdopt(mol, spec, options, result, outdir):
    try:
        from pyscf.geomopt.addons import as_pyscf_method
        from pyscf.geomopt.geometric_solver import kernel
    except ImportError as exc:
        raise JobError("TD optimization requires geomeTRIC", "E_USAGE") from exc

    trajectory = []
    state = None
    last_coords = None
    last_emission = None

    def scanner(geom):
        nonlocal state, last_coords, last_emission
        if len(trajectory) > options["maxsteps"]:
            raise JobError("Excited-state geometry step limit reached", "E_NOCONV")
        row, gradient, state = _tdopt_point(geom, spec, options, state)
        last_coords = geom.atom_coords().copy()
        row["step"] = len(trajectory)
        last_emission = row.pop("_emission_evidence", None)
        if last_emission is not None:
            last_emission["step"] = row["step"]
        trajectory.append(row)
        log("TDOPT step %d E=%.12f excitation=%.6f eV gmax=%.3g"
            % (row["step"], row["energy"], row["excitation_energy_ev"], row["gmax"]))
        return row["energy"], gradient

    # Exact CIS overlaps include spectator core orbitals; make smaller
    # physical steps, never relax the state-continuation tolerance.
    limits = dict(trust=.02, tmax=.03) if options.get(tdopt_anchor.OPTION) is True else {}
    if options.get("tdopt_polyatomic_fc") is True:
        limits.update(tdopt_harmonic_00.GEOMOPT_TOL)
    converged, final = kernel(as_pyscf_method(mol, scanner), maxsteps=options["maxsteps"], **limits)
    if not converged or not trajectory:
        raise JobError("Excited-state geometry optimization did not converge", "E_NOCONV")
    if not np.allclose(final.atom_coords(), last_coords, rtol=0, atol=1e-10):
        scanner(final)
    initial, end = trajectory[0], trajectory[-1]
    if options.get(tdopt_anchor.OPTION) is True:
        # Converged first derivatives are not a certificate of positive curvature.
        result["endpoint_minimum_status"] = "not_checked"
    if end["gmax"] > 1e-3:
        raise JobError("Final excited-state nuclear gradient exceeds 1e-3 Ha/Bohr", "E_NOCONV")
    result.update(
        energy=end["energy"], scf_energy=end["scf_energy"], scf_converged=True,
        tdopt_converged=True, td_state=options["td_state"], td_solver=options["td_solver"],
        td_state_consistent=True, td_opt_steps=len(trajectory)-1, td_trajectory=trajectory,
        td_excitation_energy_ev=initial["excitation_energy_ev"],
        td_oscillator_strength=initial["oscillator_strength"],
        td_final_excitation_energy_ev=end["excitation_energy_ev"],
        td_final_oscillator_strength=end["oscillator_strength"], td_gradient_max=end["gmax"],
        final_xyz=end["xyz"])
    if options.get(tdopt_curvature.OPTION) is True:
        # This is a stronger numerical precondition on one vertical line.
        # Fail before publishing coordinates or stages for a saddle or unresolved endpoint.
        try:
            if not __package__:
                import tdopt_curvature_native as curvature_native
            else:
                from molviz import tdopt_curvature_native as curvature_native
            result[tdopt_curvature.FIELD] = curvature_native.compute(
                state, end, options["td_state"], spec["basis"], bool(final.cart))
            result["endpoint_minimum_status"] = tdopt_curvature.STATUS
        except (ValueError, ArithmeticError, RuntimeError, np.linalg.LinAlgError) as exc:
            raise JobError("Vertical line withheld: %s" % exc, "E_NOCONV") from exc
    if options.get("vertical_emission") is True:
        try:
            td_emission.summarize(last_emission, end, options["td_state"],
                                  td_emission.solver_label(options["td_solver"], spec["method"]))
        except ValueError as exc:
            raise JobError("Vertical emission line rejected: %s" % exc, "E_COMPUTE") from exc
        result["td_vertical_emission_evidence"] = last_emission
    if options.get(tdopt_harmonic_00.OPTION) is True:
        try:
            if not __package__:
                import tdopt_harmonic_00_native as zero
            else:
                from molviz import tdopt_harmonic_00_native as zero
            result[tdopt_harmonic_00.RAW_FIELD] = zero.compute(
                mol, initial, end, options["td_state"], spec["basis"], bool(final.cart),
                result[tdopt_curvature.FIELD], options["maxsteps"])
        except (ValueError, ArithmeticError, RuntimeError, np.linalg.LinAlgError) as exc:
            raise JobError("Harmonic 0-0 withheld: %s" % exc, "E_NOCONV") from exc
    if outdir:
        result["files"] = _dump_opt_files(outdir, end["xyz"], trajectory, end["energy"])


def _run_td(mf, mol, spec, options, result, warnings, expected_dipole=None):
    """SCF -> TD-DFT / TD-HF / TDA -> 前 nstates 个态的 eV / nm / 振子强度。

    写 result["td_method"] / ["nstates"] / ["excitations"]；energy 仍是 SCF 总能，
    激发能只放进 excitations，不覆盖 energy（契约 §2 的 td 段）。
    """
    from pyscf import tdscf  # noqa: F401 (registers TD methods)
    from pyscf.scf.hf import KohnShamDFT

    spin = int(mol.spin)
    mult = spin + 1
    nstates = _td_nstates(options, warnings)
    use_tda = _as_bool(options.get("tda"), False)
    # SCFWithSolvent advertises TDA/TDHF/TDDFT on every wrapped SCF,
    # but each wrapper calls the same native method on its super class.
    # Determine the physical reference first, not the wrapper's namespace.
    is_dft = isinstance(mf, KohnShamDFT)
    if use_tda:
        api = "TDA"
        method = ("TDA-DFT" if is_dft else "TDA-HF") if spin else "TDA"
    elif is_dft:
        api, method = "TDDFT", "TD-DFT"
    else:
        api, method = "TDHF", "TD-HF"
    maker = getattr(mf, api, None)
    if not callable(maker):
        raise JobError("当前参考态（%s）不支持请求的 %s 求解器；不自动换方法"
                       % (type(mf).__name__, method), "E_USAGE")

    if expected_dipole is not None:
        mf.conv_tol_grad=td_relaxed_dipole.SCF_GRAD
        mf.chkfile=None
    t0 = time.time()
    energy = mf.kernel()
    scf_seconds = time.time() - t0
    result["energy"] = float(energy)
    result["cycles"] = int(mf.cycles)
    result["scf_converged"] = bool(mf.converged)
    log("TD SCF E=%.12f cycles=%d %.1f s"
        % (float(energy), int(mf.cycles), scf_seconds))
    if not mf.converged:
        raise JobError("TD-DFT 的基态 SCF 未收敛（%d 个周期），不能计算激发态"
                       % int(mf.cycles), "E_NOCONV")

    if spin:
        _record_spin(mf, mol, result, warnings)
    solvent_info = spec.get("_solvent_info") if spec.get("solvent") else None
    equilibrium = None
    if spec.get("solvent"):
        equilibrium = result.get("solvent_equilibrium")
        if equilibrium is None:
            equilibrium = False
        if not equilibrium and solvent_info is not None and solvent_info.get("eps_optical") is None:
            # 不能把空 eps_optical 交给 PySCF：它的 get_eps_optical() 会拿水的
            # 1.78 顶上并只发一条 logger.warning，结果名义上是"溶剂化 TD"，
            # 实际介电常数却是错的。
            raise JobError(
                "TD 非平衡溶剂化需要光学介电常数 eps_optical，但溶剂 %r 不在 "
                "PySCF 的 MNSOL 表里；请在 solvent 里显式给 eps_optical，"
                "或设 solvent_equilibrium=true 走平衡溶剂化"
                % (solvent_info.get("solvent") or solvent_info.get("solvent_key"),),
                "E_USAGE")
    try:
        if spec.get("solvent"):
            solver = maker(equilibrium_solvation=bool(equilibrium))
        else:
            solver = maker()
    except Exception as exc:
        raise JobError("构建 %s 求解器失败：%s: %s"
                       % (method, type(exc).__name__, exc))
    solver.nstates = nstates
    if expected_dipole is not None:
        solver.conv_tol=td_relaxed_dipole.TDA_TOL
        solver.lindep=1e-16

    # 溶剂：PySCF 的 SCFWithSolvent.TDDFT()/TDA()/TDHF() 会返回 _for_tdscf(...)，
    # 内部复制溶剂对象，按 equilibrium_solvation 决定用光学介电常数还是静态 eps。
    # 这里**不能**再赋 solver.with_solvent = mf.with_solvent，否则会把非平衡响应
    # 覆盖成平衡响应。构建后必须核对 PySCF 真的挂了溶剂、用了我们要的那个 eps，
    # 因为它自己的 get_eps_optical() 在缺省时会偷偷用水值 1.78。
    if spec.get("solvent"):
        if getattr(solver, "with_solvent", None) is None:
            # 不能静默退回气相：那会让“溶剂化 TD”名义与实际不一致。
            raise JobError("TD 溶剂化：%s 求解器没有挂上溶剂模型；"
                           "请改用 TDA 或 DFT 方法，或去掉溶剂" % method, "E_USAGE")
        sw = solver.with_solvent
        actual_eq = bool(getattr(sw, "equilibrium_solvation", False))
        if actual_eq != bool(equilibrium):
            raise JobError("TD 溶剂化：求解器 equilibrium_solvation=%s，与请求的 %s 不一致"
                           % (actual_eq, bool(equilibrium)), "E_USAGE")
        static_eps = (solvent_info or {}).get("eps")
        expected_eps = static_eps if equilibrium else (solvent_info or {}).get("eps_optical")
        try:
            actual_eps = float(getattr(sw, "eps", float("nan")))
        except (TypeError, ValueError):
            actual_eps = float("nan")
        if (expected_eps is None or not math.isfinite(actual_eps)
                or abs(actual_eps - float(expected_eps)) > 1e-6):
            raise JobError(
                "TD 溶剂化：求解器实际 eps=%s，期望 %s（%s）；拒绝把未验证的"
                "介电常数当作溶剂化结果"
                % (actual_eps, expected_eps,
                   "平衡：静态 eps" if equilibrium else "非平衡：eps_optical"),
                "E_USAGE")
        state = result.get("solvent_state")
        if isinstance(state, dict):
            state["equilibrium"] = bool(equilibrium)
            state["td_response"] = "equilibrium" if equilibrium else "non-equilibrium"
            state["td_solver"] = "%s.%s" % (type(solver).__module__,
                                            type(solver).__name__)
        log("TD 溶剂化：%s 响应，求解器 %s，eps=%.4f"
            % ("平衡" if equilibrium else "非平衡",
               type(solver).__name__, actual_eps))

    log("TD %s 求解 %d 个激发态 ..." % (method, nstates))
    t_td = time.time()
    seed_audit=None
    if expected_dipole is not None:
        try:
            seeds,seed_audit=td_relaxed_dipole.seed(mf,solver,mol)
        except ArithmeticError as exc:
            raise JobError(str(exc),"E_NOCONV") from None
        except (ValueError,TypeError,AttributeError,RuntimeError,ImportError,np.linalg.LinAlgError) as exc:
            raise JobError("relaxed TDA dense seed refused: %s"%exc,"E_COMPUTE") from exc
    try:
        raw = solver.kernel() if seed_audit is None else solver.kernel(x0=seeds)
    except Exception as exc:
        # 不静默退气相：换模型会让结果不可比，直接失败并归因。
        raise JobError("%s 求解失败：%s: %s" % (method, type(exc).__name__, exc))
    td_seconds = time.time() - t_td

    conv = getattr(solver, "converged", None)
    if conv is None:
        raise JobError("%s 求解器没有报告根收敛状态，拒绝发布未验证的激发能" % method,
                       "E_NOCONV")
    conv_arr = np.asarray(_to_numpy(conv))
    if conv_arr.ndim != 1 or conv_arr.dtype.kind != "b":
        raise JobError("%s 没有返回合法的逐根收敛布尔数组" % method, "E_COMPUTE")
    conv_arr = conv_arr.reshape(-1)
    if conv_arr.size == 0 or not bool(np.all(conv_arr)):
        failed = [int(i) + 1 for i in np.flatnonzero(~conv_arr.astype(bool))]
        raise JobError("%s 未收敛根序号：%s" % (method, failed or "没有根"), "E_NOCONV")

    raw_energies = raw[0] if isinstance(raw, (tuple, list)) and raw else raw
    energies = _td_root_vector(raw_energies, "激发能")
    if energies.size > nstates or conv_arr.size != energies.size:
        raise JobError("%s 根数不一致：请求 %d，收敛标志 %d，激发能 %d"
                       % (method, nstates, conv_arr.size, energies.size), "E_COMPUTE")
    invalid = np.flatnonzero(energies <= 0)
    if invalid.size:
        raise JobError("%s 第 %d 根激发能 <=0" % (method, int(invalid[0]) + 1), "E_COMPUTE")
    try:
        raw_strengths = solver.oscillator_strength()
        strengths = _td_root_vector(raw_strengths, "振子强度")
    except JobError:
        raise
    except Exception as exc:
        raise JobError("振子强度计算失败：%s: %s" % (type(exc).__name__, exc),
                       "E_COMPUTE") from exc
    if strengths.size != energies.size:
        raise JobError("振子强度个数（%d）与激发能个数（%d）不一致，拒绝补 0"
                       % (strengths.size, energies.size), "E_COMPUTE")
    if not bool(np.all(np.isfinite(strengths))):
        raise JobError("%s 的振子强度含非有限数值" % method, "E_COMPUTE")

    if energies.size != nstates:
        raise JobError("%s 根数不一致：请求 %d，实际 %d" % (method, nstates, energies.size),
                       "E_COMPUTE")
    excitations = []
    selected_roots = []
    for idx in np.argsort(energies, kind="stable")[:nstates]:
        ev = float(energies[idx]) * HARTREE2EV
        if not math.isfinite(ev) or ev <= 0:
            raise JobError("invalid TD energy at root %d" % (int(idx) + 1), "E_COMPUTE")
        nm = HC_EV_NM / ev
        osc = float(strengths[idx])
        if spin and not (math.isfinite(nm) and math.isfinite(osc)):
            raise JobError("%s 第 %d 根波长或振子强度换算后非有限"
                           % (method, int(idx) + 1), "E_COMPUTE")
        if not spin:
            ev, nm, osc = round(ev, 3), round(nm, 1), round(osc, 6)
        selected_roots.append(idx)
        root = {"index": len(excitations) + 1, "ev": ev, "nm": nm, "f": osc}
        if spin and use_tda and ev < 0.5 and abs(osc) < 1e-6:
            # Screening rule, not a state assignment: near-zero dark TDA roots
            # can reflect rotations of a broken-symmetry reference (e.g. OH).
            root.update(diagnostic_only=True,
                        diagnostic_reason="开壳层 TDA 低能暗根（<0.5 eV，|f|<1e-6），物理指认未证明")
        excitations.append(root)
    if not excitations:
        raise JobError("%s 没有返回有效的激发能（nstates=%d）" % (method, nstates))

    result.update(td_protocol=2, td_method=method, td_converged=True, nstates=len(excitations),
                  excitations=excitations,
                  td_solver=f"{type(solver).__module__}.{type(solver).__name__}")
    verified = _td_ms_verified(mf, solver, spin, energies.size) if spin else True
    if spin:
        result["td_ms_verification"] = TD_MS_VERIFIED if verified else TD_MS_UNVERIFIED
        if not verified:
            warnings.append("未能验证 TD 的 α/β 响应块与参考态 Ms，开壳层谱仅供诊断")
            for root in excitations:
                root.update(diagnostic_only=True, diagnostic_reason="自旋投影 Ms 未验证")
    result.update(td_spin_conserving=True if verified else None,
                  td_ms=spin / 2, td_mult=mult, td_spin=spin,
                  td_roots_requested=nstates, td_roots_returned=len(excitations),
                  td_root_converged=[bool(conv_arr[i]) for i in selected_roots])
    if expected_dipole is not None:
        try:
            full=options.get(td_analytic_gradient.OPTION) is True
            response=td_relaxed_dipole.calculate(mf,solver,mol,expected_dipole,seed_audit,full_gradient=full)
            if full:
                result[td_analytic_gradient.FIELD]=response.pop(td_analytic_gradient.FIELD)
            if options.get(td_relaxed_dipole.OPTION) is True:
                result[td_relaxed_dipole.FIELD]=response
            result["scf_method"]="RHF"
        except ArithmeticError as exc:
            raise JobError(str(exc),"E_NOCONV") from None
        except (ValueError,TypeError,KeyError,AttributeError,RuntimeError,ImportError,np.linalg.LinAlgError) as exc:
            raise JobError("relaxed TDA dipole refused: %s"%exc,"E_COMPUTE") from exc
    first = excitations[0]
    log("TD %s 完成：%d 态  首激发 %.3f eV / %.1f nm  f=%.6f  %.1f s"
        % (method, len(excitations), first["ev"], first["nm"], first["f"],
           td_seconds))


# ---------------------------------------------------------------- 轨道 / 密度 cube
def _orb_grid(options):
    """options.grid（orb 的 cube 采样点数）-> int，越界抛 E_USAGE。"""
    raw = options.get("grid", ORB_DEFAULT_GRID)
    if isinstance(raw, bool):
        raise JobError("options.grid 必须是 %d..%d 的整数，收到 %r"
                       % (ORB_MIN_GRID, ORB_MAX_GRID, raw), "E_USAGE")
    try:
        grid = int(raw)
    except (TypeError, ValueError):
        raise JobError("options.grid 必须是 %d..%d 的整数，收到 %r"
                       % (ORB_MIN_GRID, ORB_MAX_GRID, raw), "E_USAGE") from None
    if not ORB_MIN_GRID <= grid <= ORB_MAX_GRID:
        raise JobError("options.grid 是 cube 三轴采样点数，应在 %d..%d，收到 %d"
                       % (ORB_MIN_GRID, ORB_MAX_GRID, grid), "E_USAGE")
    return grid


def _orb_mo_tokens(options):
    """options.mo -> [("homo", None) | ("lumo", None) | ("mo", 序号)]，保持请求顺序。"""
    raw = options.get("mo")
    if raw is None:
        raw = ["homo", "lumo"]
    if not isinstance(raw, (list, tuple)) or isinstance(raw, (str, bytes)):
        raise JobError("options.mo 必须是列表，元素是 1 起算的轨道序号或 "
                       "\"homo\"/\"lumo\"，收到 %r" % (raw,), "E_USAGE")
    if not raw:
        raise JobError("options.mo 不能是空列表；默认 [\"homo\", \"lumo\"]", "E_USAGE")
    if len(raw) > ORB_MAX_MOS:
        raise JobError("options.mo 最多 %d 个轨道，收到 %d 个"
                       % (ORB_MAX_MOS, len(raw)), "E_USAGE")
    tokens = []
    for item in raw:
        if isinstance(item, bool):
            raise JobError("options.mo 的元素必须是轨道序号或 \"homo\"/\"lumo\"，收到 %r"
                           % (item,), "E_USAGE")
        if isinstance(item, str):
            key = item.strip().lower()
            if key in ("homo", "lumo"):
                tokens.append((key, None))
                continue
            if key.isdigit():
                tokens.append(("mo", int(key)))
                continue
            raise JobError("options.mo 的字符串元素只认 \"homo\" / \"lumo\" 或整数序号，"
                           "收到 %r" % (item,), "E_USAGE")
        if isinstance(item, int):
            if item < 1:
                raise JobError("options.mo 的轨道序号从 1 起算，收到 %d" % item, "E_USAGE")
            tokens.append(("mo", item))
            continue
        raise JobError("options.mo 的元素必须是整数轨道序号或 \"homo\"/\"lumo\"，"
                       "收到 %r" % (item,), "E_USAGE")
    return tokens


def _orb_plan(tokens, homo_index, nmo):
    """token -> ([(标签, 序号, 文件名)], 重复的序号)，越界统一在这里报。"""
    plan, seen, duplicates = [], set(), []
    for kind, value in tokens:
        if kind == "homo":
            index, label, filename = homo_index, "HOMO", "homo.cube"
        elif kind == "lumo":
            index = homo_index + 1
            if index > nmo:
                raise JobError("该体系没有 LUMO：HOMO 是第 %d 个，共 %d 个轨道"
                               % (homo_index, nmo), "E_USAGE")
            label, filename = "LUMO", "lumo.cube"
        else:
            index, label, filename = value, "MO %d" % value, "mo_%d.cube" % value
        if index < 1 or index > nmo:
            raise JobError("轨道序号 %r 超出范围：本体系共 %d 个轨道（1..%d），"
                           "HOMO 是第 %d 个" % (label, nmo, nmo, homo_index), "E_USAGE")
        if index in seen:
            duplicates.append(index)
            continue
        seen.add(index)
        plan.append((label, index, filename))
    return plan, duplicates


def _run_orb(mf, mol, spec, options, result, warnings, outdir):
    """SCF -> 导出 HOMO/LUMO/指定轨道（+ 可选电子密度）cube。

    写 result 的 homo_index / lumo_index / mo_energies / cubes / grid；
    energy 仍是 SCF 总能。cubes[].path 只写文件名（相对 output/），
    适配器补 "output/" 前缀（与契约 §3 的 files 同一规则）。
    """
    mult = int(spec.get("mult", 1) or 1)
    if mult != 1:
        raise JobError("轨道 / 密度 cube 导出目前只支持闭壳层单重态（mult=1），"
                       "收到 mult=%d；开壳层（alpha/beta 两套轨道）暂不支持，"
                       "请改用 sp / opt / freq" % mult, "E_USAGE")
    tokens = _orb_mo_tokens(options)      # 参数错误赶在 SCF 之前报，别白算
    grid = _orb_grid(options)
    density = _as_bool(options.get("density"), False)

    t0 = time.time()
    energy = mf.kernel()
    scf_seconds = time.time() - t0
    result["energy"] = float(energy)
    result["cycles"] = int(mf.cycles)
    result["scf_converged"] = bool(mf.converged)
    log("ORB SCF E=%.12f cycles=%d %.1f s"
        % (float(energy), int(mf.cycles), scf_seconds))
    if not mf.converged:
        raise JobError("轨道/密度 cube 的 SCF 未收敛（%d 个周期），拒绝导出不可信的轨道"
                       % int(mf.cycles), "E_NOCONV")

    mo_energy = np.asarray(_to_numpy(mf.mo_energy), dtype=float).reshape(-1)
    mo_occ = np.asarray(_to_numpy(mf.mo_occ), dtype=float).reshape(-1)
    coeff = np.asarray(_to_numpy(mf.mo_coeff), dtype=float)
    if coeff.ndim != 2:
        raise JobError("闭壳层 SCF 的 mo_coeff 应为二维数组，实际 shape=%r"
                       % (coeff.shape,), "E_COMPUTE")
    nmo = int(min(mo_energy.size, coeff.shape[1]))
    if nmo < 1:
        raise JobError("SCF 没有轨道（nmo=0），无法导出 cube", "E_COMPUTE")
    occupied = [i for i, occ in enumerate(mo_occ[:nmo]) if occ > 0.0]
    if not occupied:
        raise JobError("SCF 没有占据轨道（mo_occ 全 0），无法确定 HOMO", "E_COMPUTE")
    homo_index = max(occupied) + 1                     # 1 起算
    lumo_index = homo_index + 1 if homo_index < nmo else None
    result["homo_index"] = int(homo_index)
    result["lumo_index"] = int(lumo_index) if lumo_index else None
    result["mo_energies"] = [round(float(value), 10) for value in mo_energy]
    result["grid"] = int(grid)
    log("ORB HOMO=#%d %.6f Ha  LUMO=%s  nmo=%d"
        % (homo_index, float(mo_energy[homo_index - 1]),
           ("#%d %.6f Ha" % (lumo_index, float(mo_energy[lumo_index - 1])))
           if lumo_index else "无空轨道", nmo))

    plan, duplicates = _orb_plan(tokens, homo_index, nmo)
    for index in duplicates:
        warnings.append("轨道 %d 被重复请求，只导出一次" % index)

    outdir = os.path.abspath(outdir or os.getcwd())
    os.makedirs(outdir, exist_ok=True)
    planned = [os.path.join(outdir, filename) for _label, _index, filename in plan]
    if density:
        planned.append(os.path.join(outdir, "density.cube"))
    log("ORB 导出 %d 个轨道 cube%s，grid=%d，目录=%s"
        % (len(plan), " + 电子密度" if density else "", grid, outdir))

    from pyscf.tools import cubegen
    cubes, t_cube = [], time.time()
    try:
        for label, index, filename in plan:
            path = os.path.join(outdir, filename)
            log("ORB 导出 %s（轨道 #%d）-> %s" % (label, index, filename))
            cubegen.orbital(mol, path, coeff[:, index - 1],
                            nx=grid, ny=grid, nz=grid, margin=ORB_BOX_MARGIN)
            cubes.append({"label": label, "index": int(index),
                          "mo_energy_ha": round(float(mo_energy[index - 1]), 10),
                          "kind": "orbital", "path": filename})
        if density:
            dm = np.asarray(_to_numpy(mf.make_rdm1()), dtype=float)
            if dm.ndim == 3:            # 防御：个别版本把 alpha/beta 摞在一起
                dm = dm[0]
            log("ORB 导出 电子密度 -> density.cube")
            cubegen.density(mol, os.path.join(outdir, "density.cube"), dm,
                            nx=grid, ny=grid, nz=grid, margin=ORB_BOX_MARGIN)
            cubes.append({"label": "density", "kind": "density",
                          "path": "density.cube"})
    except Exception as exc:
        # 不留半个 cube：把本次可能写出的文件全清掉（含正在写的那个）
        for path in planned:
            try:
                os.remove(path)
            except OSError:
                pass
        raise JobError("导出 cube 失败（%s: %s）" % (type(exc).__name__, exc))
    cube_seconds = time.time() - t_cube

    # P0-8：cubegen 失败不总是抛异常（磁盘满 / 写入被截断）。逐个核对文件真实存在且非空，
    # 否则 result 里会出现指向空文件的 cube，适配器/界面上就是一张空白图。
    for item in cubes:
        path = os.path.join(outdir, item["path"])
        try:
            size = os.path.getsize(path)
        except OSError:
            size = 0
        if size <= 0:
            raise JobError("cube 文件缺失或为空：%s" % path, "E_COMPUTE")
    result["cubes"] = cubes
    total_mb = 0.0
    for item in cubes:
        try:
            total_mb += os.path.getsize(os.path.join(outdir, item["path"])) / (1024.0 * 1024.0)
        except OSError:
            pass
    log("ORB cube 完成：%d 个文件 %.1f MB  %.1f s"
        % (len(cubes), total_mb, cube_seconds))


# ------------------------------------------------------------------------ 扫描
_SCAN_KINDS = {"bond": 2, "angle": 3, "dihedral": 4}
_SCAN_VALUE_UNIT = {"bond": "angstrom", "angle": "degree", "dihedral": "degree"}
_SCAN_VALUE_LABEL = {"bond": "键长(Å)", "angle": "键角(°)", "dihedral": "二面角(°)"}
_SCAN_ALIASES = {"bonds": "bond", "distance": "bond", "stretch": "bond",
                 "bend": "angle", "torsion": "dihedral", "tors": "dihedral"}
_SCAN_MAX_POINTS = 200


def _load_scan_module():
    """拿 molviz/scan.py（扫描算法归另一个代理，这里只调用）。"""
    here = os.path.dirname(os.path.abspath(__file__))
    try:
        from . import scan as _scan          # 作为包被 import 时
    except Exception:
        if here not in sys.path:
            sys.path.insert(0, here)
        try:
            import scan as _scan             # 作为脚本运行时（同目录）
        except Exception as exc:
            raise JobError("找不到 scan.py（势能面扫描）：%s" % exc)
    return _scan


def _scan_int(value, name, low, high):
    if isinstance(value, bool):
        raise JobError("%s 必须是 %d..%d 的整数，收到 %r" % (name, low, high, value), "E_USAGE")
    try:
        number = int(value)
    except (TypeError, ValueError):
        raise JobError("%s 必须是 %d..%d 的整数，收到 %r"
                       % (name, low, high, value), "E_USAGE") from None
    if not low <= number <= high:
        raise JobError("%s 应在 %d..%d，收到 %d" % (name, low, high, number), "E_USAGE")
    return number


def _scan_options(options):
    """options -> (kind, 0 起算的 indices, points, optimize, maxsteps)。"""
    kind = str(options.get("kind") or "").strip().lower()
    kind = _SCAN_ALIASES.get(kind, kind)
    if kind not in _SCAN_KINDS:
        raise JobError("扫描需要 options.kind = bond / angle / dihedral，收到 %r"
                       % (options.get("kind"),), "E_USAGE")

    raw = options.get("indices")
    if isinstance(raw, (str, bytes)) or not isinstance(raw, (list, tuple)) or not raw:
        raise JobError("扫描需要 options.indices（原子序号数组，1 起算），收到 %r"
                       % (raw,), "E_USAGE")
    size = _SCAN_KINDS[kind]
    if len(raw) != size:
        raise JobError("kind=%s 需要 %d 个原子序号（1 起算），收到 %d 个"
                       % (kind, size, len(raw)), "E_USAGE")
    indices = []
    for item in raw:
        number = _scan_int(item, "options.indices 的元素", 1, 100000)
        indices.append(number - 1)     # scan.py 用 0 起算
    if len(set(indices)) != len(indices):
        raise JobError("options.indices 里有重复原子：%r" % (list(raw),), "E_USAGE")

    raw_points = options.get("points")
    if isinstance(raw_points, (str, bytes)) or not isinstance(raw_points, (list, tuple)) \
            or not raw_points:
        raise JobError("扫描需要 options.points（目标值数组），收到 %r" % (raw_points,), "E_USAGE")
    if len(raw_points) > _SCAN_MAX_POINTS:
        raise JobError("options.points 最多 %d 个点，收到 %d 个"
                       % (_SCAN_MAX_POINTS, len(raw_points)), "E_USAGE")
    points = []
    for item in raw_points:
        if isinstance(item, bool):
            raise JobError("options.points 里有非数值：%r" % (item,), "E_USAGE")
        try:
            value = float(item)
        except (TypeError, ValueError):
            raise JobError("options.points 里有非数值：%r" % (item,), "E_USAGE") from None
        if not math.isfinite(value):
            raise JobError("options.points 里有非有限数值：%r" % (item,), "E_USAGE")
        points.append(value)
    if kind == "bond":
        bad = [v for v in points if v <= 0]
        if bad:
            raise JobError("键长扫描的点必须 > 0 Å，收到 %r" % (bad,), "E_USAGE")
    elif kind == "angle":
        bad = [v for v in points if not 0 < v < 180]
        if bad:
            raise JobError("键角扫描的点必须 0 < 角度 < 180 度，收到 %r" % (bad,), "E_USAGE")

    optimize = _as_bool(options.get("optimize"), True)
    maxsteps = _scan_int(options.get("maxsteps", 50), "options.maxsteps", 1, 1000)
    return kind, indices, points, optimize, maxsteps


def _scan_constraint_recheck(scan_mod, kind, indices, point, target):
    """拿点自己带的 geometry 独立重算被约束的内坐标：返回 (value, deviation, ok)。

    不信任 scan.py 报的 value/converged/deviation：几何缺失、形状不符、含非有限
    数值、退化（测量为 nan）或者 scan 模块缺依赖函数，一律返回 (None, None,
    False)，由上层按"约束未通过"拒绝。二面角沿用 scan.py 的 wrap 规则。
    """
    if not _finite_number(target):
        return None, None, False
    try:
        coords = np.asarray(point.get("geometry"), dtype=float)
    except (TypeError, ValueError):
        return None, None, False
    if coords.ndim != 2 or coords.shape[1] != 3 or coords.shape[0] <= max(indices):
        return None, None, False
    if not np.isfinite(coords).all():
        return None, None, False
    try:
        value = float(scan_mod._internal_value(coords, kind, indices))
        tolerance = float(scan_mod._DEV_TOL[kind])
    except Exception:
        return None, None, False
    if not math.isfinite(value):
        return None, None, False
    if kind == "dihedral":
        deviation = float(scan_mod._wrap_degree(value - float(target)))
        value = float(target) + deviation
    else:
        deviation = value - float(target)
    return value, deviation, bool(abs(deviation) <= tolerance)


def _run_scan_grid(scan_mod, mol, spec, options, result, outdir):
    if __package__:
        from . import scan_grid
    else:
        import scan_grid
    method = str(spec.get("method") or "B3LYP")
    basis = basis_name(spec.get("basis"))
    scf = {"grid": _dft_grid_level(spec, options),
           "conv_tol": float(options.get("conv_tol", 1e-9) or 1e-9),
           "max_cycle": int(options.get("max_cycle", 100) or 100),
           "df": _as_bool(options.get("df", True), True)}
    def notify(i, n, state):
        log("SCAN 点 %d/%d  simultaneous bond+angle: %s" % (i+1, n, state))
    try:
        model = scan_grid.normalize(options[scan_grid.OPTION])
        symbols = [mol.atom_pure_symbol(i) for i in range(mol.natm)]
        scan_grid.scope(native=str(spec.get("device") or "cpu").lower()=="cpu",
                        method=method, basis=basis, mult=mol.spin+1, charge=mol.charge,
                        symbols=symbols, model=model, solvent=spec.get("solvent"),
                        custom_basis=bool(spec.get("gen_basis") or spec.get("gen_ecp")))
        if any(k in options for k in ("kind", "indices", "points", "scan_checkpoint",
                                      "scan_resume_file", "scan_pause_after")):
            raise ValueError("grid cannot be combined with one-dimensional scan or checkpoint")
        if (not outdir or options.get("optimize", True) is not True or scf["df"] or
                (scan_mod._needs_cart(basis) != mol.cart and
                 any(mol.bas_angular(i) >= 2 for i in range(mol.nbas)))):
            raise ValueError("grid requires relaxed geometry, native output and matching basis convention")
        nproc = int(spec.get("nproc") or 4)
        maximum = options.get("maxsteps", scan_grid.DEFAULT_MAXSTEPS)
        if type(maximum) is not int or not 1 <= maximum <= 150:
            raise ValueError("invalid grid maxsteps")
        grid, failures = scan_grid.calculate(scan_mod, mol, model, method=method,
                                             basis=basis, maxsteps=maximum, nproc=nproc,
                                             scf=scf, notify=notify)
    except (ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
        raise JobError("Invalid simultaneous grid: %s" % exc, "E_USAGE") from exc
    if failures:
        error = JobError("Simultaneous grid: %d point(s) not accepted; no map or minimum published"
                         % len(failures), "E_NOCONV")
        error.diagnostics = {"scan_grid_failures": failures}
        raise error
    row = grid["points"][grid["minimum_index"]]
    atoms = [[symbol, *coord] for symbol, coord in zip(symbols, row["geometry"])]
    _write_xyz(os.path.join(outdir, "final.xyz"), atoms, "simultaneous grid: sampled minimum")
    result.update({scan_grid.FIELD: grid, "energy": grid["minimum_energy_ha"],
                   "scf_converged": True, "scan_converged": True, "files": {"final": "final.xyz"}})


def _run_scan(mol, spec, options, result, warnings, outdir=None):
    """势能面扫描：结果进 result["scan"]，energy 取验收通过点里的最低点。"""
    scan_mod = _load_scan_module()
    if "scan_grid" in options:
        return _run_scan_grid(scan_mod, mol, spec, options, result, outdir)
    kind, indices, points, optimize, maxsteps = _scan_options(options)

    basis = basis_name(spec.get("basis"))
    if spec.get("solvent"):
        # 扫描走的是 scan.py 自己的 SCF，没接 PCM/SMD。绝不静默降级成气相：
        # 那会发布一条看起来成功、但方法与请求不符的曲线。先拒绝，避免
        # 在检查溶剂之前碰任何分子对象。
        raise JobError("扫描暂不支持溶剂模型（PCM/SMD）；请改用 sp / opt，"
                       "或删掉溶剂设置", "E_USAGE")
    if scan_mod._needs_cart(basis) != mol.cart and any(
            mol.bas_angular(i) >= 2 for i in range(mol.nbas)):
        raise JobError("扫描的基组球谐/笛卡尔约定与请求不一致", "E_USAGE")
    method = str(spec.get("method") or "B3LYP")
    nproc = int(spec.get("nproc") or 0) or 4

    requested_angular = ()
    if (sys.platform.startswith(("linux", "win"))
            and str(spec.get("device") or "cpu").strip().lower() == "cpu"
            and optimize and kind in ("angle", "dihedral")):
        requested_angular = tuple(scan_mod._normalise_points(points, kind))

    total = len(points)
    unit = _SCAN_VALUE_UNIT[kind]
    label = _SCAN_VALUE_LABEL[kind]
    started = time.time()

    checkpoint_enabled = options.get("scan_checkpoint") is True
    restart_kwargs = {}
    prefix = []
    replay_summary = None
    checkpoint_rows = []
    last_saved = 0
    scf_options = {"grid": _dft_grid_level(spec, options),
                   "conv_tol": float(options.get("conv_tol", 1e-9) or 1e-9),
                   "max_cycle": int(options.get("max_cycle", 100) or 100),
                   "df": _as_bool(options.get("df", True), True)}
    if checkpoint_enabled:
        if __package__:
            from . import scan_restart
        else:
            import scan_restart
        try:
            scan_restart.require_scope(
                native=str(spec.get("device") or "cpu").lower() == "cpu",
                method=method, basis=basis, mult=mol.spin + 1, charge=mol.charge,
                symbols=[mol.atom_pure_symbol(i) for i in range(mol.natm)],
                kind=kind, optimize=optimize, solvent=spec.get("solvent"),
                custom_basis=bool(spec.get("gen_basis") or spec.get("gen_ecp")))
            controls = scan_restart.options(options, total)
            if not outdir:
                raise ValueError("scan checkpoint requires a job output directory")
            checkpoint_path = os.path.join(outdir, scan_restart.NAME)
            checkpoint_identity = scan_restart.identity(spec, scan_mod)
            if controls.get(scan_restart.RESUME):
                rows = scan_restart.load(controls[scan_restart.RESUME], checkpoint_identity)
                prefix, replay_summary = scan_restart.verify(
                    rows, mol=mol, scan_mod=scan_mod, kind=kind, indices=indices,
                    points=points, method=method, basis=basis, nproc=nproc, scf=scf_options)
                checkpoint_rows = [scan_restart.compact(row) for row in prefix]
                last_saved = len(checkpoint_rows)
                if controls.get(scan_restart.PAUSE, total) <= last_saved:
                    raise ValueError("scan_pause_after must extend the resumed prefix")
                scan_restart.save(checkpoint_path, checkpoint_identity, checkpoint_rows)
                log("SCAN checkpoint: %d/%d accepted prefix points rechecked" % (last_saved, total))
            restart_kwargs["_verified_prefix"] = prefix
        except (OSError, ValueError, TypeError, RecursionError, OverflowError) as exc:
            raise JobError("Invalid scan checkpoint: %s" % exc, "E_USAGE") from exc

    def _on_point(index, point, point_warnings=()):
        nonlocal last_saved
        value = point.get("value")
        energy = point.get("energy")
        log("SCAN 点 %d/%d  %s=%s  E=%s  %s"
            % (index + 1, total, label,
               "-" if value is None else "%.4f" % float(value),
               "-" if energy is None else "%.10f" % float(energy),
               "收敛" if point.get("converged") else "未收敛"))
        if (checkpoint_enabled and index == last_saved and not point_warnings
                and point.get("converged") is True):
            checkpoint_rows.append(scan_restart.compact(point))
            scan_restart.save(checkpoint_path, checkpoint_identity, checkpoint_rows)
            last_saved += 1
        if checkpoint_enabled and controls.get(scan_restart.PAUSE) == index + 1:
            if last_saved != index + 1:
                raise JobError("Cannot pause: the requested prefix has an unaccepted point", "E_NOCONV")
            raise JobError("Scan paused on request after %d accepted points; resume from %s"
                           % (last_saved, scan_restart.NAME), "E_CANCELLED")

    log("SCAN %s 原子=%s  %d 点  optimize=%s maxsteps=%d  基组=%s 方法=%s nproc=%d"
        % (label, " ".join(str(i + 1) for i in indices), total, optimize, maxsteps,
           basis, method, nproc))
    data = scan_mod.scan(mol, kind, indices, points, optimize=optimize, method=method,
                         basis=basis, maxsteps=maxsteps, nproc=nproc, callback=_on_point,
                         **scf_options, **restart_kwargs)

    points_out = []
    rejected = []
    rows = data.get("points") if requested_angular else data["points"]
    if requested_angular and (not isinstance(rows, list) or len(rows) != len(requested_angular)):
        raise JobError("松弛角度扫描返回的点数组与任务不符", "E_COMPUTE")
    for index, point in enumerate(rows):
        if requested_angular and (not isinstance(point, dict)
                or not scan_mod._matches_angular_target(
                    kind, requested_angular[index], point.get("target"))):
            raise JobError("松弛角度扫描第 %d 个点的 target 不符合请求的 %.10g 度"
                           % (index + 1, requested_angular[index]), "E_COMPUTE")
        item = dict(point)
        item["optimized"] = bool(optimize)     # scan.py 不写这个字段，适配层补
        target = (requested_angular[index] if requested_angular else item.get("target"))
        if target is None and index < len(points):
            target = points[index]             # scan.py 按请求顺序逐点返回
        # 不信任 scan.py 报的 converged/deviation：拿实际几何重算约束
        value, deviation, constraint_ok = _scan_constraint_recheck(
            scan_mod, kind, indices, item, target)
        item["value"] = value                  # 一律用重算值
        item["deviation"] = deviation
        item["constraint_ok"] = constraint_ok
        if _finite_number(target):
            item["target"] = float(target)
        points_out.append(item)
        if not constraint_ok:
            rejected.append(index + 1)

    finite = [(pos, float(point["energy"])) for pos, point in enumerate(points_out)
              if point.get("energy") is not None and _finite_number(point.get("energy"))]
    # "重算通过"的点：约束几何重算达标，且优化器/SCF 自己也算收敛
    accepted = [(pos, energy) for pos, energy in finite
                if points_out[pos].get("constraint_ok")
                and points_out[pos].get("converged")]
    # 最低点/终态几何只从验收通过的点里选；一个都没有就退回收敛/能量诊断值
    lowest = min((energy for _, energy in (accepted or finite)), default=None)
    min_index = (min(accepted, key=lambda item: item[1])[0] if accepted else None)

    for item in points_out:
        energy = item.get("energy")
        if energy is not None and lowest is not None and _finite_number(energy):
            item["relative_kcal"] = round((float(energy) - lowest) * HARTREE2KCAL, 4)

    all_converged = bool(points_out) and all(
        bool(p.get("converged")) and bool(p.get("constraint_ok")) for p in points_out)
    scf_all = bool(points_out) and all(bool(p.get("scf_converged")) for p in points_out)
    # Recompute after this layer's own constraint checks: do not copy a
    # derived span from a partial or unverified lower-level curve.
    barrier = None
    if all_converged and scf_all and len(accepted) == len(points_out) == len(points):
        values = [energy for _, energy in accepted]
        barrier = (max(values) - min(values)) * HARTREE2KCAL
    elapsed = round(time.time() - started, 2)

    if rejected:
        warnings.append("扫描有 %d 个点没有通过约束重算（点 %s），该曲线不可发布"
                        % (len(rejected), "、".join("%d" % i for i in rejected)))
    if not accepted:
        warnings.append("扫描没有通过约束校验的点，不写 final.xyz，结果按 E_NOCONV 拒绝")

    geometry_file = ""
    if min_index is not None and outdir:
        chosen = points_out[min_index]
        geometry = chosen.get("geometry") or []
        symbols = [mol.atom_pure_symbol(i) for i in range(mol.natm)]
        if len(geometry) == len(symbols) and chosen.get("value") is not None:
            atoms = [[symbols[i]] + [float(v) for v in geometry[i]]
                     for i in range(len(symbols))]
            try:
                _write_xyz(os.path.join(outdir, "final.xyz"), atoms,
                           "scan minimum: point %d, %s=%.4f %s"
                           % (min_index, label, float(chosen["value"]), unit))
                geometry_file = "final.xyz"
            except Exception as exc:
                warnings.append("写 final.xyz（最低点几何）失败：%s" % exc)

    result["scan"] = {
        "kind": data["kind"],
        "indices": [int(i) + 1 for i in data["indices"]],     # 回 1 起算，与任务契约一致
        "points": points_out,
        "unit": unit,
        "units": data["units"],
        "hartree2kcal": HARTREE2KCAL,
        "barrier_kcal": barrier,
        "min_index": min_index,
        "min_value": None if min_index is None else points_out[min_index]["value"],
        "min_energy": lowest,
        "all_converged": all_converged,
        "rejected_points": rejected,      # 1 起算，仅作诊断；非空即整条曲线按 E_NOCONV 拒绝
        "optimized": bool(optimize),
        "maxsteps": maxsteps,
        "seconds": elapsed,
        "meta": data.get("meta"),
        "warnings": list(data.get("warnings") or []),
    }
    if replay_summary is not None:
        result["scan"]["checkpoint_replay"] = replay_summary
    if geometry_file:
        result["files"] = {"final": geometry_file}
    if data.get("warnings"):
        warnings.extend(str(item) for item in data["warnings"])
    result["energy"] = lowest
    result["scf_converged"] = scf_all
    result["scan_converged"] = all_converged
    result["min_index"] = min_index
    log("SCAN 完成：%d 点 验收通过 %d 点 最低点 %s  E=%.10f Ha  barrier=%s  %.1f s"
        % (total, len(accepted),
           "-" if min_index is None
           else "%s=%.4f" % (label, float(points_out[min_index]["value"])),
           lowest if lowest is not None else float("nan"),
           "unavailable" if barrier is None else "%.3f kcal/mol" % barrier,
           elapsed))


# ------------------------------------------------------------------------ 结果验收
def _finite_number(value):
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def _expected_frequencies(result, spec):
    atoms = spec.get("atoms") or []
    optimized = (spec.get("job_type") or result.get("job_type")) == "opt"
    rows = result.get("final_xyz") if optimized else atoms
    if (not rows or len(rows) != len(atoms)
            or result.get("natm", len(atoms)) != len(atoms)
            or any(not isinstance(row, (list, tuple)) or len(row) != 4
                   or row[0] != atom[0] for row, atom in zip(rows, atoms))):
        raise JobError("missing or inconsistent frequency geometry", "E_COMPUTE")
    linear = linear_geometry([row[1:] for row in rows])
    if linear is None:
        raise JobError("invalid frequency geometry", "E_COMPUTE")
    return 0 if len(rows) == 1 else 3 * len(rows) - (5 if linear else 6)


def _preflight_cpu_frequency_rotor(mol, spec, options, result, kind):
    """Predict only a known native rotor split; keep independent result checks."""
    if (_device_name(spec) != "cpu" or kind not in ("hf", "dft")
            or result.get("job_type") != "freq" or spec.get("solvent")
            or options.get("solvent") or len(spec.get("atoms") or []) < 3):
        return
    try:
        import pyscf
        from pyscf import gto
        from pyscf.hessian import thermo
        # The local version's harmonic_analysis calls this exact rotor API.
        # Older/newer or substituted backends retain the original late guard.
        if pyscf.__version__ != "2.15.1" or mol.has_ecp():
            return
        rows = gto.format_atom([(row[0], row[1:]) for row in spec["atoms"]],
                               unit="Angstrom")
        coords = np.asarray(mol.atom_coords(), dtype=float)
        if (tuple(mol.atom_pure_symbol(i) for i in range(mol.natm))
                != tuple(symbol for symbol, _ in rows)
                or not np.array_equal(coords, np.asarray([xyz for _, xyz in rows]))):
            return
        mass = np.asarray(mol.atom_mass_list(isotope_avg=True), dtype=float)
        if mass.shape != (mol.natm,) or not np.isfinite(mass).all() or np.any(mass <= 0):
            return
        # Match harmonic_analysis's centering and actual installed rotor call,
        # without copying its rotational-constant thresholds.
        center = np.einsum("z,zx->x", mass, coords) / mass.sum()
        rotational = thermo.rotation_const(mass, coords - center)
        if np.any(np.isnan(rotational)) or np.any(rotational <= 0):
            return
        rotor = thermo._get_rotor_type(rotational)
        if rotor not in ("LINEAR", "REGULAR"):
            return
        geom_modes = _expected_frequencies(result, spec)
        projected_modes = 3 * mol.natm - (5 if rotor == "LINEAR" else 6)
    except (ImportError, AttributeError, ValueError, TypeError, IndexError, RuntimeError, JobError):
        return  # Unable to establish this prediction; use the normal late guard.
    if geom_modes != projected_modes:
        raise JobError(
            "近线性几何的振动模式数约定冲突：几何判定预计 %d 个，"
            "PySCF 的 %s 投影预计 %d 个；尚未运行频率阶段的 SCF 或 Hessian。"
            "请检查输入坐标及所需投影约定。"
            % (geom_modes, rotor, projected_modes), "E_COMPUTE")


def _validate_result(result, spec, outdir):
    """P0-8：产物/收敛校验放在 worker 内，失败就不许写成 ok=true。

    适配器还有一层同样的验收；这里先挡住"进程退出 0 但结果不可信"的情况，
    避免下游（GUI/CLI）把半成品当成成功。
    """
    job_type = str(result.get("job_type") or spec.get("job_type") or "sp").lower()

    def fail(message, code="E_INTERNAL"):
        raise JobError(message, code)

    if not bool(result.get("scf_converged")):
        fail("SCF 未收敛，结果不可信", "E_NOCONV")
    energy = result.get("energy")
    if energy is None or not _finite_number(energy):
        fail("结果缺少有限的总能量（energy=%r）" % (energy,), "E_INTERNAL")

    requested_mult = spec.get("mult", 1)
    if job_type in ("sp", "opt", "freq") and requested_mult > 1:
        if (result.get("mult") != requested_mult or result.get("spin") != requested_mult - 1
                or result.get("scf_method") not in ("UHF", "UKS")
                or not all(_finite_number(result.get(name))
                           for name in ("spin_square", "spin_expected", "spin_deviation"))
                or not isinstance(result.get("spin_contaminated"), bool) or not result.get("spin_note")):
            fail("开壳层结果缺少可验收的 UHF/UKS 自旋报告", "E_COMPUTE")

    if job_type == "opt":
        if not bool(result.get("opt_converged")):
            fail("几何优化未收敛，终点几何不能当作驻点", "E_NOCONV")
        if not result.get("final_xyz"):
            fail("几何优化没有写出终点坐标（final_xyz 为空）", "E_INTERNAL")

    if job_type in ("freq", "opt"):
        optfreq = _as_bool(
            (spec.get("options") or {}).get("freq"), False)
        if job_type == "opt" and not result.get("frequencies") and not optfreq:
            # opt 没接 freq 时没有频率字段，这是合法组合
            pass
        else:
            freqs = result.get("frequencies")
            if not isinstance(freqs, (list, tuple)):
                fail("频率结果缺失或不是数组，不能发布", "E_COMPUTE")
            if not all(_finite_number(v) for v in freqs):
                fail("频率结果含非有限数值", "E_COMPUTE")
            expected = _expected_frequencies(result, spec)
            if not freqs and (expected != 0 or type(result.get("natm")) is not int
                              or result["natm"] != 1):
                fail("频率结果为空，不能发布：只有已确认的单原子作业允许零个模式", "E_COMPUTE")
            if len(freqs) != expected:
                fail("频率个数不对：应有 %d 个（3N-6/3N-5），实际 %d 个"
                     % (expected, len(freqs)), "E_COMPUTE")

    if job_type == "td":
        if "td_converged" not in result:
            fail("TD 结果缺少 td_converged", "E_INTERNAL")
        if type(result["td_converged"]) is not bool:
            fail("TD 的 td_converged 必须是布尔值", "E_COMPUTE")
        if not bool(result.get("td_converged")):
            fail("TD 求解未收敛，激发态不可信", "E_NOCONV")
        excitations = result.get("excitations")
        if not isinstance(excitations, (list, tuple)) or not excitations:
            fail("TD 没有激发态结果", "E_COMPUTE")
        problem = td_spectrum_problem(result, requested_mult, len(excitations),
                                      _td_nstates(spec.get("options") or {}, []))
        if problem:
            fail(problem[1], problem[0])
        for item in excitations:
            if not isinstance(item, dict):
                fail("TD 激发态条目格式错误：%r" % (item,), "E_COMPUTE")
            ev = item.get("ev")
            nm = item.get("nm")
            strength = item.get("f")
            if not (_finite_number(ev) and float(ev) > 0):
                fail("TD 激发能非有限或 <=0：%r" % (ev,), "E_COMPUTE")
            if nm is not None and not _finite_number(nm):
                fail("TD 波长非有限：%r" % (nm,), "E_COMPUTE")
            if strength is None or not _finite_number(strength):
                fail("TD 振子强度缺失或非有限：%r" % (strength,), "E_COMPUTE")

    if job_type == "orb":
        cubes = result.get("cubes")
        if not isinstance(cubes, (list, tuple)) or not cubes:
            fail("轨道/密度任务没有导出任何 cube 文件", "E_COMPUTE")
        for item in cubes:
            name = item.get("path") if isinstance(item, dict) else None
            if not name:
                fail("cube 条目缺少 path：%r" % (item,), "E_COMPUTE")
            path = os.path.join(outdir or os.getcwd(), name)
            if not os.path.isfile(path) or os.path.getsize(path) <= 0:
                fail("cube 文件缺失或为空：%s" % path, "E_COMPUTE")

    if job_type == "scan":
        if not bool(result.get("scan_converged")):
            fail("势能面扫描有未收敛或约束超差的点", "E_NOCONV")
        if "scan_grid" in (spec.get("options") or {}):
            if __package__:
                from . import scan_grid
            else:
                import scan_grid
            try:
                scan_mod = _load_scan_module()
                scan_grid.validate(result.get(scan_grid.FIELD), spec["options"]["scan_grid"],
                                   len(spec["atoms"]), result.get("energy"),
                                   (scan_mod._DEV_TOL["bond"], scan_mod._DEV_TOL["angle"]))
            except (ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
                fail("Invalid simultaneous scan grid: %s" % exc, "E_COMPUTE")
            return
        scan = result.get("scan") or {}
        points = scan.get("points") or []
        if not points:
            fail("扫描结果没有点", "E_COMPUTE")
        unit = _SCAN_VALUE_UNIT.get(str(scan.get("kind")), "")
        for index, point in enumerate(points):
            item = point or {}
            value = item.get("energy")
            if value is None or not _finite_number(value):
                fail("扫描第 %d 个点的能量缺失或非有限：%r" % (index + 1, value), "E_COMPUTE")
            # 约束按实际几何重算过才算数：缺字段/非 True 都当没通过（老结果同样拦下）
            if item.get("constraint_ok") is not True:
                fail("扫描第 %d 个点未通过约束重算（constraint_ok=%r，偏差 %r %s，目标 %r）"
                     % (index + 1, item.get("constraint_ok"), item.get("deviation"),
                        unit, item.get("target")), "E_NOCONV")


# ------------------------------------------------------------------------ 主流程
def _project_internal(vector, coords, masses):
    """Remove translations and rotations in mass-weighted Cartesian space."""
    centered = coords - np.average(coords, axis=0, weights=masses)
    root = np.sqrt(masses)[:, None]
    rigid = []
    for axis in np.eye(3):
        rigid.extend([(root * axis).ravel(), (root * np.cross(axis, centered)).ravel()])
    _, singular, axes = np.linalg.svd(rigid, full_matrices=False)
    axes = axes[singular > singular[0] * 1e-10]
    flat = vector.ravel()
    return (flat - axes.T @ (axes @ flat)).reshape(coords.shape)


def _qst_setup(mol, spec, options, job, deadline, config):
    from pyscf.geomopt.geometric_solver import kernel

    def check_time(*_):
        if time.monotonic() >= deadline:
            raise JobError("QST setup reached the reaction time limit", "E_NOCONV")

    def evaluate(coords):
        check_time()
        geom = mol.set_geom_(coords, unit="Angstrom", inplace=False)
        mf, _, _ = _prepare_method(geom, spec, options, quiet=True)
        energy = float(mf.kernel())
        if not mf.converged or not np.isfinite(energy):
            raise JobError("QST image SCF did not converge", "E_NOCONV")
        return mf, energy

    names = ["reactant", "intermediate", "product"] if "intermediate" in config else ["reactant", "product"]
    points, energies = {}, {}
    for name in names:
        xyz = np.array([row[1:] for row in config[name]], dtype=float)
        if name != "intermediate" and config["endpoint_opt"]:
            mf, _ = evaluate(xyz)
            ok, optimized = kernel(mf, callback=check_time, maxsteps=int(options.get("max_cycles", 50)))
            if not ok:
                raise JobError("QST %s endpoint optimization did not converge" % name, "E_NOCONV")
            xyz = optimized.atom_coords(unit="Angstrom")
        points[name] = xyz
        _, energies[name] = evaluate(xyz)

    method = config["ts_method"]
    label = method + ":input_ts"
    guesses = None
    if job == "ts":
        try:
            path = qst.images([points[name] for name in names], config["n_images"],
                              config["interpolation"], mol.atom_mass_list())
        except ValueError as exc:
            raise JobError(str(exc), "E_NOCONV") from exc
        # Exclude the known endpoints. Reuse the energy of the exact QST3 waypoint.
        waypoint = (len(path) - 1) // 2 if "intermediate" in config else None
        energies_by_image = {}
        for index, xyz in enumerate(path[1:-1], 1):
            energies_by_image[index] = energies["intermediate"] if index == waypoint else evaluate(xyz)[1]
        index = max(energies_by_image, key=energies_by_image.get)
        label = "%s:image:%d" % (method, index)
        guesses = [{"label": label,
                    "geometry": [[mol.atom_pure_symbol(i), *xyz.tolist()] for i, xyz in enumerate(path[index])]}]
    metadata = {key: config[key] for key in ("ts_method", "interpolation", "n_images")}
    metadata.update(ts_guess_source=label, reactant_energy=energies["reactant"],
                    product_energy=energies["product"], intermediate_energy=energies.get("intermediate"),
                    ts_energy=None)
    return guesses, metadata, points


def _qst_match_endpoints(result, reference):
    labels = ("reactant", "product")
    ends = result["irc_endpoints"]

    def match(order):
        details = {}
        for expected, actual in zip(labels, order):
            endpoint = ends[actual]
            difference = abs(endpoint["energy"] - result[expected + "_energy"])
            rmsd = qst.ordered_rmsd([row[1:] for row in endpoint["final_geometry"]], reference[expected])
            if difference > qst.ENERGY_LIMIT or rmsd > qst.RMSD_LIMIT:
                return None
            details[expected] = dict(endpoint, reference_energy=result[expected + "_energy"],
                                     energy_error=difference, rmsd_angstrom=rmsd)
        return details

    candidates = [(match(order), order) for order in (labels, labels[::-1])]
    valid = [(details, order) for details, order in candidates if details is not None]
    if not valid:
        raise JobError("IRC minima do not match the ordered QST reactant/product (energy and aligned RMSD)",
                       "E_NOCONV")
    details, order = min(valid, key=lambda item: sum(x["rmsd_angstrom"] for x in item[0].values()))
    result["irc_endpoints"] = details
    if order != labels:
        path = result["irc_path"]
        result["irc_path"] = {"forward": path["reverse"], "reverse": path["forward"]}


_REACTION_GRADIENT_MAX = 4.5e-4  # Ha/Bohr, largest atom gradient norm.


def _reaction_check_time(deadline):
    if time.monotonic() >= deadline:
        raise JobError("Reaction-path time limit reached", "E_NOCONV")


def _reaction_evaluate(geom, spec, options, deadline):
    _reaction_check_time(deadline)
    method, _, _ = _prepare_method(geom, spec, options, quiet=True)
    energy = float(method.kernel())
    if not method.converged:
        raise JobError("SCF did not converge", "E_NOCONV")
    _reaction_check_time(deadline)
    gradient = method.nuc_grad_method().kernel()
    if not np.isfinite(energy) or not np.isfinite(gradient).all():
        raise JobError("Non-finite SCF energy or gradient", "E_COMPUTE")
    return method, energy, gradient


def _reaction_analyze(method, deadline):
    from pyscf.hessian.thermo import harmonic_analysis

    _reaction_check_time(deadline)
    vib = harmonic_analysis(method.mol, method.Hessian().kernel(), imaginary_freq=False)
    freq = np.asarray(vib["freq_wavenumber"])
    if not np.isfinite(freq).all():
        raise JobError("Non-finite harmonic frequencies", "E_COMPUTE")
    return freq, vib["norm_mode"][freq < 0]


def _reaction_gmax(gradient):
    return float(np.linalg.norm(gradient, axis=1).max())


def _verify_saved_saddle(mol, coords, best, spec, options, deadline):
    """Check the saved candidate itself, not the identity hash or optimizer."""
    geom = mol.set_geom_(coords, unit="Angstrom", inplace=False)
    method, energy, gradient = _reaction_evaluate(geom, spec, options, deadline)
    maximum = _reaction_gmax(gradient)
    if maximum > _REACTION_GRADIENT_MAX:
        raise ValueError("saved TS is not stationary (gradient max %.6g Ha/Bohr)" % maximum)
    # The checkpoint geometry is rounded to 8 places in Angstrom. Allow
    # small reevaluation differences, but not reuse of a materially different
    # electronic result. Absolute energy tolerance avoids scaling with atoms.
    if abs(energy - best["energy"]) > 1e-7:
        raise ValueError("saved TS energy disagrees with the current evaluation")
    rms = float(np.sqrt(np.mean(gradient**2)))
    if (not _finite_number(best.get("gradient_max")) or
            not _finite_number(best.get("gradient_rms")) or
            not 0 <= best["gradient_rms"] <= best["gradient_max"] <= _REACTION_GRADIENT_MAX or
            abs(maximum - best["gradient_max"]) > 1e-6 or
            abs(rms - best["gradient_rms"]) > 1e-6):
        raise ValueError("saved TS gradient diagnostics disagree with the current evaluation")

    freq, _ = _reaction_analyze(method, deadline)
    _reaction_check_time(deadline)
    if np.count_nonzero(freq < 0) != 1:
        raise ValueError("saved TS is not a first-order saddle on the current model")
    saved = best.get("frequencies")
    if (not isinstance(saved, list) or len(saved) != freq.size or
            not all(_finite_number(value) for value in saved)):
        raise ValueError("saved TS harmonic spectrum is invalid")
    imaginary = [value for value in saved if value < 0]
    if (len(imaginary) != 1 or best.get("imaginary_frequencies") != imaginary or
            best.get("imaginary") != imaginary or best.get("saddle_order") != 1 or
            best.get("n_imaginary") != 1 or
            not np.allclose(np.sort(saved), np.sort(freq), atol=.1, rtol=1e-5)):
        raise ValueError("saved TS harmonic spectrum disagrees with the current evaluation")


def _verify_saved_irc_branch(mol, path, endpoint, direction, masses, saddle_energy,
                             spec, options, deadline):
    """Recheck the continuation point and any complete endpoint, not the full path."""
    tail = path[-1]
    label = "product" if direction == "forward" else "reactant"

    def geom(rows):
        return mol.set_geom_(np.asarray([r[1:] for r in rows], dtype=float),
                             unit="Angstrom", inplace=False)

    current = geom(tail["geometry"])
    _, energy, gradient = _reaction_evaluate(current, spec, options, deadline)
    _reaction_check_time(deadline)
    # Saved path coordinates may have been rounded to 8 decimals in Angstrom.
    if abs(energy - tail["energy"]) > 1e-7:
        raise ValueError("saved IRC %s tail energy disagrees with current evaluation" % direction)
    if path[0]["energy"] >= saddle_energy or energy >= saddle_energy:
        raise ValueError("saved IRC %s path does not descend from the current TS" % direction)
    tangent = _project_internal(-gradient / np.sqrt(masses)[:, None],
                                current.atom_coords(), masses)
    if (abs(_reaction_gmax(gradient) - tail["gradient_max"]) > 1e-6 or
            abs(np.linalg.norm(gradient) - tail["gradient_norm"]) > 1e-6 or
            not np.allclose(tangent, tail["tangent"], atol=1e-6, rtol=1e-5)):
        raise ValueError("saved IRC %s tail gradient or tangent disagrees with current evaluation"
                         % direction)
    if endpoint is None:
        return

    endpoint_geom = geom(endpoint["final_geometry"])
    method, end_energy, end_gradient = _reaction_evaluate(endpoint_geom, spec, options, deadline)
    _reaction_check_time(deadline)
    maximum = _reaction_gmax(end_gradient)
    if maximum > _REACTION_GRADIENT_MAX:
        raise ValueError("saved IRC %s endpoint is not stationary (gradient max %.6g Ha/Bohr)"
                         % (label, maximum))
    if (abs(end_energy - endpoint["energy"]) > 1e-7 or end_energy >= saddle_energy or
            endpoint["energy"] >= saddle_energy or endpoint["energy"] > tail["energy"] + 1e-9 or
            end_energy > energy + 1e-7):
        raise ValueError("saved IRC %s endpoint energy disagrees with current evaluation" % label)
    if abs(maximum - endpoint["gradient_max"]) > 1e-6:
        raise ValueError("saved IRC %s endpoint gradient disagrees with current evaluation" % label)
    frequencies, _ = _reaction_analyze(method, deadline)
    _reaction_check_time(deadline)
    if not frequencies.size or not np.all(frequencies > 0):
        raise ValueError("saved IRC %s endpoint is not a minimum on the current model" % label)
    saved = endpoint["frequencies"]
    if (len(saved) != frequencies.size or endpoint.get("lowest_frequency") != min(saved) or
            not np.allclose(np.sort(saved), np.sort(frequencies), atol=.1, rtol=1e-5)):
        raise ValueError("saved IRC %s endpoint spectrum disagrees with current evaluation" % label)


def _run_reaction(mf, mol, spec, options, result, outdir, result_path):
    import hashlib

    def digest(payload):
        encoded = json.dumps(payload, sort_keys=True, allow_nan=False).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    limit = float(options.get("time_limit_s", 590))
    if not np.isfinite(limit) or limit <= 0:
        raise JobError("Reaction time limit must be finite and positive", "E_USAGE")
    deadline = time.monotonic() + min(limit, 590)
    job = result["job_type"]
    choice = options.get("direction", "both") if job == "irc" else "ts"
    symbols = [mol.atom_pure_symbol(i) for i in range(mol.natm)]
    def geometry(rows):
        if [r[0] for r in rows] != symbols:
            raise ValueError("atom order mismatch")
        xyz = np.array([r[1:] for r in rows], dtype=float)
        if xyz.shape != (mol.natm, 3) or not np.isfinite(xyz).all():
            raise ValueError("invalid checkpoint geometry")
        return xyz
    try:
        config = qst.options(options)
        qst.verify_order(config, symbols)
    except ValueError as exc:
        raise JobError(str(exc), "E_USAGE") from exc
    if config and job == "irc" and choice != "both":
        raise JobError("QST IRC requires both directions", "E_USAGE")
    guesses = options.get("ts_guesses") or [{"label": "input", "geometry": _mol_xyz(mol)}]
    if config:
        selected, metadata, references = _qst_setup(mol, spec, options, job, deadline, config)
        result.update(metadata)
        if selected:
            guesses = selected
    resume_controls = {"restart", "restart_file", "time_limit_s", "max_steps", "max_cycles"}
    model = {key: spec.get(key) for key in
             ("method", "basis", "basis_source", "spherical", "route", "charge", "mult",
              "gen_basis", "gen_ecp")}
    model["options"] = {key: value for key, value in options.items() if key not in resume_controls}
    identity = dict(job_type=job, requested_direction=choice, symbols=symbols,
                    model=model, origin=_mol_xyz(mol), guesses=guesses)
    state = dict(identity, restart_count=0, path={}, endpoints={}, trials=[], best=None)
    if options.get("restart"):
        try:
            with open(options["restart_file"], encoding="utf-8") as stream:
                state = json.load(stream)
            if state.pop("sha256") != digest(state):
                raise ValueError("checkpoint integrity check failed")
            if any(state[k] != v for k, v in identity.items()):
                raise ValueError("reaction identity mismatch")
            geometry(state["geometry"])
            if (type(state["restart_count"]) is not int or state["restart_count"] < 0
                    or type(state["step"]) is not int or state["step"] < 0
                    or not _finite_number(state["timestamp"]) or state["timestamp"] <= 0):
                raise ValueError("invalid checkpoint count or timestamp")
            if state["direction"] not in (("ts",) if job == "ts" else
                                           (("forward","reverse") if choice == "both" else (choice,))):
                raise ValueError("invalid direction")
            for direction, rows in state["path"].items():
                if direction not in ("forward", "reverse") or choice not in ("both", direction):
                    raise ValueError("unexpected path direction")
                previous_arc, previous_energy = 0., float("inf")
                for index, row in enumerate(rows, 1):
                    geometry(row["geometry"])
                    tangent = np.asarray(row["tangent"], dtype=float)
                    if (type(row["step"]) is not int or row["step"] != index
                            or not _finite_number(row["energy"])
                            or not _finite_number(row["arc_length"])
                            or not _finite_number(row["gradient_max"]) or row["gradient_max"] < 0
                            or not _finite_number(row["gradient_norm"]) or row["gradient_norm"] < 0
                            or type(row["minimum_converged"]) is not bool
                            or (row["minimum_converged"] and index != len(rows))
                            or tangent.shape != (mol.natm, 3) or not np.isfinite(tangent).all()):
                        raise ValueError("invalid accepted point")
                    if row["arc_length"] <= previous_arc or row["energy"] >= previous_energy:
                        raise ValueError("nonmonotonic accepted path")
                    previous_arc, previous_energy = row["arc_length"], row["energy"]
                if rows and rows[-1]["minimum_converged"]:
                    endpoint = state["endpoints"]["product" if direction == "forward" else "reactant"]
                    geometry(endpoint["final_geometry"])
                    if (endpoint["saddle_order"] != 0 or not _finite_number(endpoint["energy"])
                            or not _finite_number(endpoint["gradient_max"])
                            or not 0 <= endpoint["gradient_max"] <= _REACTION_GRADIENT_MAX
                            or not isinstance(endpoint["frequencies"], list)
                            or not endpoint["frequencies"]
                            or not all(_finite_number(f) and f > 0 for f in endpoint["frequencies"])):
                        raise ValueError("invalid endpoint")
            if job == "ts":
                trials = state["trials"]
                if not isinstance(trials, list) or len(trials) > len(guesses):
                    raise ValueError("invalid completed TS trials")
                if state["active"] is not None and (type(state["active"]) is not int
                        or state["active"] != len(trials) or state["active"] >= len(guesses)):
                    raise ValueError("invalid active TS trial")
                for trial, guess in zip(trials, guesses):
                    if (trial["label"] != guess["label"]
                            or trial["status"] not in {"converged", "failed", "higher_saddle"}):
                        raise ValueError("invalid TS trial")
                if state["best"] is not None:
                    best = state["best"]
                    coords = geometry(best["final_xyz"])
                    if (not _finite_number(best["energy"]) or best["ts_converged"] is not True
                            or state["selected"] not in {trial["label"] for trial in trials
                                                         if trial["status"] == "converged"}):
                        raise ValueError("invalid saved TS candidate")
                    _verify_saved_saddle(mol, coords, best, spec, options, deadline)
            else:
                ends = state["endpoints"]
                if not isinstance(ends, dict) or set(ends) - {"product", "reactant"}:
                    raise ValueError("invalid saved IRC endpoints")
                for direction, label in (("forward", "product"), ("reverse", "reactant")):
                    path = state["path"].get(direction, [])
                    complete = bool(path) and path[-1]["minimum_converged"]
                    if complete != (ends.get(label) is not None):
                        raise ValueError("saved IRC %s endpoint disagrees with path completion" % label)
                tail = state["path"][state["direction"]][-1]
                for field in ("step", "geometry", "tangent", "energy", "arc_length"):
                    if state[field] != tail[field]:
                        raise ValueError("checkpoint disagrees with last accepted point")
            state["restart_count"] += 1
        except (KeyError, ValueError, OSError, TypeError, IndexError, AttributeError) as exc:
            raise JobError("Invalid reaction checkpoint: %s" % exc, "E_USAGE") from exc
    result["restart_count"] = state["restart_count"]
    def save(**values):
        state.update(values, timestamp=time.time())
        if outdir:
            _write_result(os.path.join(outdir, "reaction_checkpoint.json"), dict(state, sha256=digest(state)))
        if job == "ts" and result_path:
            trials = list(state["trials"])
            if state["active"] is not None:
                trials.append(dict(label=guesses[state["active"]]["label"], status="interrupted",
                                   energy=state["energy"], imaginary=[]))
            reason = "TS interrupted before completing all trials"
            partial = dict(result, ok=False, converged=False, ts_converged=False,
                           ts_guesses=trials, ts_guesses_tried=len(trials), reason=reason,
                           error={"code": "E_NOCONV", "message": reason})
            _write_result(result_path, partial)
    if job == "irc":
        _reaction_single(mf, mol, spec, options, result, outdir, result_path,
                         deadline, state, save)
        if config and result.get("irc_complete"):
            try:
                _qst_match_endpoints(result, references)
            except JobError as exc:
                result.update(ok=False, irc_complete=False, reason=str(exc),
                              error={"code": exc.code, "message": str(exc)})
        return
    for index in range(len(state["trials"]), len(guesses)):
        item = guesses[index]
        resumed = state.get("active") == index
        rows = state["geometry"] if resumed else item["geometry"]
        try:
            geom = (mol.set_geom_(geometry(rows), unit="Angstrom", inplace=False)
                    if resumed or config or options.get("ts_guesses") else mol)
        except (TypeError, ValueError, IndexError) as exc:
            raise JobError("Invalid TS guess geometry: %s" % exc, "E_USAGE") from exc
        method, _, _ = _prepare_method(geom, spec, options, quiet=True)
        trial = dict(result)
        save(active=index, direction="ts", step=state.get("step",0) if resumed else 0,
             arc_length=state["arc_length"] if resumed else 0., geometry=rows,
             energy=state.get("energy") if resumed else None,
             tangent=state.get("tangent") if resumed else None,
             ts_path=state.get("ts_path", []) if resumed else [])
        try:
            local_options = dict(options)
            if resumed:
                local_options.pop("product_geometry", None)
            _reaction_single(method, geom, spec, local_options, trial, None, None,
                             deadline, state, save)
        except JobError as exc:
            if exc.code == "E_USAGE":
                raise
            trial.update(ts_converged=False, reason=str(exc))
        except Exception as exc:
            trial.update(ts_converged=False, reason=str(exc))
        status = ("converged" if trial.get("ts_converged") else
                  "higher_saddle" if (trial.get("saddle_order") or 0)>1 else "failed")
        entry = dict(label=item["label"], status=status, energy=trial.get("energy"),
                     imaginary=trial.get("imaginary_frequencies", []), reason=trial.get("reason"))
        if time.monotonic() >= deadline:
            result.update(ok=False, ts_guesses=state["trials"]+[entry], ts_guesses_tried=index+1,
                          error={"code":"E_NOCONV","message":"Reaction time limit reached"})
            return
        state["trials"].append(entry)
        if status == "converged" and (not state["best"] or trial["energy"] < state["best"]["energy"]):
            state.update(best=trial, selected=item["label"])
        save(active=None)
    if state["best"]:
        result.update(state["best"])
        if config:
            result["ts_energy"] = result["energy"]
        if outdir:
            _write_xyz(os.path.join(outdir, "final.xyz"), result["final_xyz"], "Transition state")
            result["files"] = {"final":"final.xyz"}
    else:
        result.update(ok=False, ts_converged=False, reason="No converged first-order saddle",
                      error={"code":"E_NOCONV","message":"No converged first-order saddle"})
    result.update(ts_guesses_tried=len(state["trials"]), ts_selected_guess=state.get("selected"),
                  ts_guesses=state["trials"], restart_count=state["restart_count"])


def _reaction_single(mf, mol, spec, options, result, outdir, result_path, deadline, state, save):
    from pyscf.geomopt.geometric_solver import kernel

    is_ts = result["job_type"] == "ts"

    def check_time(*args):
        _reaction_check_time(deadline)

    def optimize(method, **params):
        def guarded(operation):
            def run(*args, **kwargs):
                check_time()
                return operation(*args, **kwargs)
            return run

        check_time()
        scanner = method.nuc_grad_method().as_scanner()
        scanner.base.kernel = guarded(scanner.base.kernel)
        scanner.kernel = guarded(scanner.kernel)
        return kernel(scanner, **params)

    def checkpoint():
        if result_path:
            reason = "IRC interrupted before completion"
            partial = dict(result, ok=False, converged=False, irc_complete=False,
                           reason=reason, error={"code": "E_NOCONV", "message": reason})
            _write_result(result_path, partial)

    def evaluate(geom):
        return _reaction_evaluate(geom, spec, options, deadline)

    def analyze(method):
        return _reaction_analyze(method, deadline)

    gmax = _reaction_gmax

    if mol.spin or spec.get("solvent") or spec.get("device", "cpu") == "gpu":
        raise JobError("Reaction jobs require a gas-phase CPU singlet", "E_USAGE")
    count_name = "max_cycles" if is_ts else "max_steps"
    try:
        count = exact_int(options.get(count_name, 50 if is_ts else 20), count_name)
    except InputError as exc:
        raise JobError(str(exc), "E_USAGE") from exc
    if count <= 0:
        raise JobError("%s must be positive" % count_name, "E_USAGE")
    if not is_ts:
        if options.get("direction", "both") not in ("both", "forward", "reverse"):
            raise JobError("Invalid IRC direction", "E_USAGE")
        if not _finite_number(options.get("step_size", .10)) or float(options.get("step_size", .10)) <= 0:
            raise JobError("IRC step size must be positive and finite", "E_USAGE")
        if options.get("mode_index", 0) != 0:
            raise JobError("First-order saddle only has mode 0", "E_USAGE")
    result.update(ts_converged=False, gradient_ok=False)
    if not is_ts:
        result.update(irc_complete=False, irc_path={}, irc_endpoints={"reactant": None, "product": None})
    stationary = True
    try:
        if is_ts:
            product = options.get("product_geometry")
            if product is not None:
                try:
                    if [row[0] for row in product] != [mol.atom_pure_symbol(i) for i in range(mol.natm)]:
                        raise ValueError("atom order or symbols differ")
                    coords = np.asarray([row[1:] for row in product], dtype=float)
                    reactant = mol.atom_coords(unit="Angstrom")
                    if coords.shape != reactant.shape or not np.isfinite(coords).all():
                        raise ValueError("invalid product coordinates")
                    centered = coords - coords.mean(axis=0)
                    u, _, vt = np.linalg.svd(centered.T @ (reactant - reactant.mean(axis=0)))
                    u[:, -1] *= np.linalg.det(u @ vt)
                    midpoint = (reactant + centered @ u @ vt + reactant.mean(axis=0)) / 2
                    mol = mol.set_geom_(midpoint, unit="Angstrom", inplace=False)
                    mf, _, _ = _prepare_method(mol, spec, options, quiet=True)
                except (IndexError, ValueError, TypeError) as exc:
                    raise JobError("Invalid product_geometry: %s" % exc, "E_USAGE") from exc
            guess = options.get("initial_hessian", "calc")
            params = dict(transition=True, hessian=True if guess == "calc" else "never")
            if guess == "file":
                try:
                    data = np.loadtxt(options["hessian_file"])
                except (KeyError, ValueError, OSError) as exc:
                    raise JobError("Cannot read Cartesian Hessian: %s" % exc, "E_USAGE") from exc
                if data.shape != (3*mol.natm, 3*mol.natm) or not np.isfinite(data).all() or not np.allclose(data, data.T):
                    raise JobError("Invalid Cartesian Hessian", "E_USAGE")
                params.update(hessian="first", hess_data=data.tolist())
            if guess not in ("calc", "file", "none") or options.get("imaginary_mode", 0) != 0:
                raise JobError("Only lowest-mode TS searches supported", "E_USAGE")
            if "trust" in options:
                params["trust"] = float(options["trust"])
            # The PySCF callback runs before geomeTRIC accepts or rejects a
            # trial. Observe the optimizer after its decision in this worker.
            from geometric import optimize as geometric_optimize
            from unittest.mock import patch

            def accepted(opt):
                xyz = np.asarray(opt.X).reshape(mol.natm, 3)
                previous = np.array([r[1:] for r in state["geometry"]]) / BOHR
                delta = xyz - previous
                length = float(np.linalg.norm(delta))
                if length < 1.e-7 and state["energy"] is not None:
                    return
                geom = mol.set_geom_(xyz, unit="Bohr", inplace=False)
                step = state["step"] + int(state["energy"] is not None)
                rows = _mol_xyz(geom)
                tangent = (delta / length).tolist() if length > 1.e-7 else np.zeros_like(delta).tolist()
                point = dict(step=step, geometry=rows, energy=float(opt.E), tangent=tangent,
                             arc_length=state["arc_length"] + length)
                state.setdefault("ts_path", []).append(point)
                save(**point)

            class CheckpointOptimizer(geometric_optimize.Optimizer):
                def prepareFirstStep(self):
                    super().prepareFirstStep()
                    accepted(self)

                def evaluateStep(self):
                    super().evaluateStep()
                    accepted(self)

            with patch.object(geometric_optimize, "Optimizer", CheckpointOptimizer):
                stationary, mol = optimize(mf, maxsteps=count, callback=check_time, **params)
        reference, energy, grad = evaluate(mol)
        freq, modes = analyze(reference)
        imaginary = freq[freq < 0].tolist()
        result.update(energy=energy, scf_converged=True, final_xyz=_mol_xyz(mol),
                      imaginary_frequencies=imaginary, saddle_order=len(imaginary),
                      frequencies=freq.tolist(), imaginary=imaginary, n_imaginary=len(imaginary),
                      gradient_max=gmax(grad), gradient_rms=float(np.sqrt(np.mean(grad**2))))
        result["gradient_ok"] = gmax(grad) <= _REACTION_GRADIENT_MAX
        if not stationary or len(imaginary) != 1 or not result["gradient_ok"]:
            raise JobError("Geometry is not a converged first-order saddle", "E_NOCONV")
        result["ts_converged"] = True
        if "ts_method" in result:
            result["ts_energy"] = energy
        if is_ts:
            if outdir:
                _write_xyz(os.path.join(outdir, "final.xyz"), result["final_xyz"],
                           "Transition state E=%.12f Ha" % energy)
                result["files"] = {"final": "final.xyz"}
            return
        choice = options.get("direction", "both")
        directions = ("forward", "reverse") if choice == "both" else (choice,)
        masses = mol.atom_mass_list(isotope_avg=True)
        root = np.sqrt(masses)[:, None]
        step = float(options.get("step_size", .10))
        failures = []
        if options.get("restart"):
            # Recheck both branches before accepting cached results or writing
            # any new path step. A failed validation cannot publish a minimum.
            for direction in directions:
                path = state["path"].get(direction, [])
                if path:
                    label = "product" if direction == "forward" else "reactant"
                    try:
                        _verify_saved_irc_branch(mol, path, state["endpoints"].get(label),
                                                 direction, masses, energy, spec, options, deadline)
                    except ValueError as exc:
                        raise JobError("Invalid reaction checkpoint: %s" % exc, "E_USAGE") from exc
        result["irc_endpoints"].update(state["endpoints"])
        def finish_endpoint(method, row, direction):
            check_time()
            conv, end = optimize(method, callback=check_time, maxsteps=50)
            final, ee, gg = evaluate(end)
            end_freq, _ = analyze(final)
            positive = end_freq.size > 0 and np.all(end_freq > 0)
            if conv and positive and ee < energy and ee <= row["energy"] + 1e-9 and gmax(gg) <= 4.5e-4:
                label = "product" if direction == "forward" else "reactant"
                result["irc_endpoints"][label] = dict(energy=ee, final_geometry=_mol_xyz(end),
                                                     saddle_order=0, gradient_max=gmax(gg),
                                                     frequencies=end_freq.tolist(), lowest_frequency=float(min(end_freq)))
                row["minimum_converged"] = True
                save(endpoints=result["irc_endpoints"])
                checkpoint()

        for direction in directions:
            path = result["irc_path"][direction] = state["path"].setdefault(direction, [])
            if path and path[-1]["minimum_converged"]:
                continue
            xyz = mol.atom_coords()
            tangent = _project_internal(modes[0]*root, xyz, masses)
            if direction == "reverse":
                tangent *= -1
            last, arc, peak_gradient = energy, 0., 0.
            if path:
                tail = path[-1]
                xyz = mol.set_geom_(np.array([r[1:] for r in tail["geometry"]]), unit="Angstrom", inplace=False).atom_coords()
                tangent = np.array(tail["tangent"])
                last, arc = tail["energy"], tail["arc_length"]
                peak_gradient = max(pt["gradient_max"] for pt in path)
                if len(path) >= 2 and tail["gradient_max"] < min(.01, .8 * peak_gradient):
                    trial = mol.set_geom_(xyz, unit="Bohr", inplace=False)
                    method, _, _ = evaluate(trial)
                    finish_endpoint(method, tail, direction)
                    if not tail["minimum_converged"]:
                        failures.append(direction)
                    continue
            for k in range(len(path), int(options.get("max_steps", 20))):
                norm = np.linalg.norm(tangent)
                if norm < 1e-14:
                    break
                tangent /= norm
                distance = step
                for _ in range(12):
                    trial = mol.set_geom_(xyz + distance*tangent/root, unit="Bohr", inplace=False)
                    method, e, grad = evaluate(trial)
                    if e < last:
                        break
                    distance *= .5
                else:
                    break
                # Correct transverse Euler drift within the plane normal to
                # this step. Each accepted correction lowers electronic energy.
                for _ in range(3):
                    qgrad = _project_internal(grad/root, trial.atom_coords(), masses)
                    lateral = qgrad - np.sum(qgrad*tangent)*tangent
                    if np.linalg.norm(lateral) < .0005:
                        break
                    correction = -lateral * min(1., .25*distance/np.linalg.norm(lateral))
                    corrected = mol.set_geom_(trial.atom_coords() + correction/root,
                                              unit="Bohr", inplace=False)
                    candidate, ce, cg = evaluate(corrected)
                    if ce >= e:
                        break
                    trial, method, e, grad = corrected, candidate, ce, cg
                displacement = np.linalg.norm((trial.atom_coords()-xyz)*root)
                xyz, last, arc = trial.atom_coords(), e, arc + float(displacement)
                row = dict(step=k+1, energy=e, arc_length=arc, geometry=_mol_xyz(trial),
                           gradient_max=gmax(grad), gradient_norm=float(np.linalg.norm(grad)),
                           minimum_converged=False)
                row["tangent"] = _project_internal(-grad/root, xyz, masses).tolist()
                if options.get("ts_method") in ("qst2", "qst3"):
                    row["geometry"] = [[symbol, *coords.tolist()] for symbol, coords in zip(
                        (mol.atom_pure_symbol(i) for i in range(mol.natm)), xyz * BOHR)]
                path.append(row)
                save(direction=direction, step=k+1, geometry=row["geometry"], energy=e,
                     tangent=row["tangent"], arc_length=arc)
                checkpoint()
                peak_gradient = max(peak_gradient, gmax(grad))
                if k >= 1 and gmax(grad) < min(.01, .8 * peak_gradient):
                    finish_endpoint(method, row, direction)
                    break
                tangent = _project_internal(-grad/root, xyz, masses)
            if not path or not path[-1]["minimum_converged"]:
                failures.append(direction)
        if failures:
            raise JobError("No validated minimum within path limits: " + ", ".join(failures), "E_NOCONV")
        result["irc_complete"] = True
    except JobError as exc:
        if exc.code != "E_NOCONV":
            raise
        result.update(ok=False, reason=str(exc), error={"code": exc.code, "message": str(exc)})
    except Exception as exc:
        if is_ts or not any(result["irc_path"].values()):
            raise
        reason = "%s: %s" % (type(exc).__name__, exc)
        result.update(ok=False, reason=reason, error={"code": "E_COMPUTE", "message": reason})


def _mp2_job(mol, spec, options, result, outdir):
    from pyscf import scf, mp, df
    from pyscf.data.elements import chemcore

    job = result["job_type"]
    ri = result["method"] == "RI-MP2"
    for key in ("gradient", "ri_compare", "allow_large"):
        if key in options and type(options[key]) is not bool:
            raise JobError("%s must be boolean" % key, "E_USAGE")
    if options.get("gradient") and job != "sp":
        raise JobError("gradient is an option for MP2 single points", "E_USAGE")
    freq = job == "freq" or (job == "opt" and options.get("freq"))
    deriv = job in ("opt", "freq") or options.get("gradient")
    if mol.spin or job not in ("sp", "opt", "freq") or spec.get("solvent") or _device_name(spec) != "cpu":
        raise JobError("MP2 requires a closed-shell gas-phase CPU sp/opt/freq job", "E_USAGE")
    if freq and mol.natm > 12 and not options.get("allow_large"):
        raise JobError("MP2 frequencies above 12 atoms require allow_large", "E_USAGE")
    if freq and str(options.get("freq_method", "numeric")).lower() != "numeric":
        raise JobError("MP2 only supports numeric Hessians", "E_USAGE")
    if not ri and (options.get("auxbasis") is not None or options.get("ri_compare")):
        raise JobError("auxbasis and ri_compare require RI-MP2", "E_USAGE")
    if options.get("constraints") or options.get("constraint"):
        raise JobError("MP2 constrained jobs are unavailable", "E_USAGE")
    frozen = options.get("frozen_core", "auto")
    if isinstance(frozen, str) and frozen.strip().lower() == "auto":
        frozen = "auto"
    nf = int(chemcore(mol)) if frozen == "auto" else frozen
    if type(nf) is not int or not 0 <= nf < mol.nelectron // 2:
        raise JobError("frozen_core must leave at least one occupied orbital", "E_USAGE")
    aux = None
    if ri:
        aux = options.get("auxbasis", "auto")
        if not isinstance(aux, str) or not aux.strip():
            raise JobError("auxbasis must be a basis name or auto", "E_USAGE")
        aux = aux.strip()
        if aux.lower() == "auto":
            aux = df.addons.make_auxbasis(mol, mp2fit=True)
        try:
            df.addons.make_auxmol(mol, aux)
        except Exception as exc:
            raise JobError("Invalid MP2 fitting basis: %s" % exc, "E_USAGE") from exc
    for key in ("conv_tol", "mp2_conv_tol"):
        if key in options and (not _finite_number(options[key]) or float(options[key]) <= 0):
            raise JobError("%s must be finite and positive" % key, "E_USAGE")

    def correlate(reference, use_ri):
        post = mp.MP2(reference, frozen=nf)
        if use_ri:
            post = post.density_fit(auxbasis=aux)
        if "mp2_conv_tol" in options:
            post.conv_tol = float(options["mp2_conv_tol"])
        try:
            post.kernel()
        except Exception as exc:
            raise JobError("MP2 correlation calculation failed: %s" % exc, "E_COMPUTE") from exc
        # Canonical RHF MP2 is a direct evaluation. PySCF only sets a
        # convergence flag for the iterative or empty-active-space paths.
        if not getattr(post, "converged", True) or not np.isfinite([post.e_corr, post.e_tot]).all():
            raise JobError("MP2 correlation failed to converge", "E_COMPUTE")
        return post

    def evaluate(geometry, need_gradient):
        reference = scf.RHF(geometry)
        reference.conv_tol = float(options.get("conv_tol", 1e-9))
        reference.max_cycle = int(options.get("max_cycle", 100))
        reference.kernel()
        if not reference.converged:
            raise JobError("MP2 reference RHF did not converge", "E_NOCONV")
        post = correlate(reference, ri)
        grad = None
        if need_gradient:
            try:
                grad = _checked_gradient(post.nuc_grad_method().kernel(), geometry)
            except NotImplementedError as exc:
                raise JobError("%s analytic gradient unavailable in PySCF" % result["method"],
                               "E_USAGE") from exc
        return reference, post, grad

    warnings = result["warnings"]
    if job == "opt":
        from pyscf.geomopt.addons import as_pyscf_method
        from pyscf.geomopt.geometric_solver import kernel
        trajectory = []

        def scan(geometry):
            _, post, grad = evaluate(geometry, True)
            trajectory.append(dict(step=len(trajectory), energy=float(post.e_tot),
                                   xyz=_mol_xyz(geometry), grms=float(np.sqrt(np.mean(grad**2))),
                                   gmax=float(np.max(np.abs(grad)))))
            return post.e_tot, grad

        ok, mol = kernel(as_pyscf_method(mol, scan), maxsteps=int(options.get("maxsteps", 50)),
                         **_conv_kwargs(options, warnings))
        result.update(opt_converged=bool(ok), opt_steps=max(0, len(trajectory)-1),
                      trajectory=trajectory, final_xyz=_mol_xyz(mol))
    reference, post, grad = evaluate(mol, deriv)
    energy = float(post.e_tot)
    result.update(scf_energy=float(reference.e_tot), energy=energy, mp2_energy=energy,
                  correlation_energy=float(post.e_corr), total_energy=energy,
                  frozen_core=frozen, n_frozen=nf, ri=ri, auxbasis=aux, ri_error_hartree=None,
                  scf_method="RHF", cycles=int(reference.cycles), scf_converged=True,
                  mp2_converged=True)
    if ri and options.get("ri_compare"):
        result["ri_error_hartree"] = energy - float(correlate(reference, False).e_tot)
    if job == "opt":
        files = _dump_opt_files(outdir, result["final_xyz"], trajectory, energy)
        if files:
            result["files"] = files
    if freq and result.get("opt_converged", True):
        delta = 0.005  # Bohr
        coords = mol.atom_coords()
        tensor = np.empty((mol.natm, 3, mol.natm, 3))
        for atom in range(mol.natm):
            for axis in range(3):
                shift = np.zeros_like(coords)
                shift[atom, axis] = delta
                plus = evaluate(mol.set_geom_(coords + shift, unit="Bohr", inplace=False), True)[2]
                minus = evaluate(mol.set_geom_(coords - shift, unit="Bohr", inplace=False), True)[2]
                tensor[atom, axis] = (plus - minus) / (2 * delta)
        tensor = (tensor + tensor.transpose(2, 3, 0, 1)) * 0.5
        model = _freq_model(spec, options, "opt_final" if job == "opt" else "external_input", warnings)
        model.update(hessian_kind="numeric", frozen_core=frozen, n_frozen=nf, auxbasis=aux,
                     model_consistency="consistent", freq_method="numeric", ri=ri)
        result.update(hessian_kind="numeric", hessian_method="numeric",
                      hessian=dict(model=model, displacements=6 * mol.natm, delta_bohr=delta))
        _fill_freqs(mol, post, tensor.transpose(0, 2, 1, 3), result, warnings, outdir, options,
                    model, _gradient_report(grad, _gradient_limits(options, warnings)))
        result["gradient_report"] = result["gradient"]
    if grad is not None:
        result.update(gradient=grad.tolist(), gradient_method="analytic",
                      gradient_units="hartree/bohr")


def _triples_gradient(post):
    """Real canonical RHF CCSD(T) Lagrangian, including triples response."""
    import numpy as np
    try:
        from pyscf.cc import ccsd_t_lambda
        from pyscf.grad import ccsd_t
    except ImportError as exc:
        raise JobError("PySCF CCSD(T) analytic gradient unavailable", "E_USAGE") from exc
    if np.iscomplexobj(post.mo_coeff) or post.mol.spin or post.mol.has_ecp():
        raise JobError("CCSD(T) gradient requires real all-electron RHF", "E_USAGE")
    eris = post.ao2mo()
    ok, l1, l2 = ccsd_t_lambda.kernel(post, eris, post.t1, post.t2,
                                     tol=1e-10, max_cycle=100, verbose=0)
    if not ok:
        raise JobError("CCSD(T) lambda did not converge", "E_NOCONV")
    grad = ccsd_t.Gradients(post).kernel(l1=l1, l2=l2, eris=eris)
    return _checked_gradient(grad, post.mol)


def _ccsd_t_difference(energy, size, delta, center=None):
    """Central energy differences in Cartesian Bohr coordinates."""
    plus = np.array([energy(((i, 1),)) for i in range(size)])
    minus = np.array([energy(((i, -1),)) for i in range(size)])
    if center is None:
        return (plus - minus) / (2 * delta)
    tensor = np.diag((plus - 2 * center + minus) / delta**2)
    for i in range(size):
        for j in range(i):
            mixed = sum(si * sj * energy(((i, si), (j, sj)))
                        for si in (-1, 1) for sj in (-1, 1))
            tensor[i, j] = tensor[j, i] = mixed / (4 * delta**2)
    tensor = (tensor + tensor.T) / 2
    if not np.isfinite(tensor).all():
        raise JobError("Nonfinite CCSD(T) numerical Hessian", "E_COMPUTE")
    return tensor


def _isotope_expect(spec,options):
    try:
        job=str(spec.get("job_type") or "sp").strip().lower()
        setting=isotope_harmonics.requested(options,"pyscf",job,spec.get("method"))
        if setting is None:
            return None
        if (any(k in spec for k in ("gen_basis","gen_ecp","ecp","pseudo","x2c","relativistic"))
                or re.search(r"(?<![\w-])SCRF(?=\s|[=(]|$)",spec.get("route") or "",re.I)):
            raise ValueError("isotope frequency rejects custom Hamiltonian or source SCRF")
        return isotope_harmonics.scope(options,setting,sys.platform,_device_name(spec),spec.get("solvent"),
            False,spec.get("basis"),spec.get("charge",0),spec.get("mult",1),spec.get("atoms"),
            os.environ.get("MOLVIZ_HESS_CACHE"),raw=False)
    except ValueError as exc:
        raise JobError(str(exc),"E_USAGE") from None


def _isotope_result(mf,mol,hess,grad,result,want):
    import pyscf
    model=result.get("hessian")
    if (pyscf.__version__!=isotope_harmonics.PYSCF or grad is None or _scf_method_label(mf)!="RHF"
            or mol.nucprop or mol.symmetry or mol.has_ecp()
            or result.get("stationary_point")!="minimum" or result.get("gradient_ok") is not True
            or result.get("hessian_kind")!="analytic" or not isinstance(model,dict)
            or model.get("cache")!="off" or model.get("method")!="analytic"):
        raise JobError("isotope frequencies require one fresh analytical RHF stationary-minimum Hessian","E_NOCONV")
    try:
        H=np.asarray(hess).transpose(0,2,1,3).reshape(3*mol.natm,3*mol.natm).tolist()
        raw=dict(schema=isotope_harmonics.RAW_SCHEMA,pyscf_version=str(pyscf.__version__),
                 native_hessian_evaluations=1,method="RHF",basis_name=result["basis_name"],
                 angular_representation="cartesian" if mol.cart else "spherical",energy_hartree=float(mf.e_tot),
                 basis_shells_sha256=isotope_harmonics._digest(mol._basis),
                 symbols=[mol.atom_pure_symbol(i) for i in range(mol.natm)],array_order="atom-major xyz",
                 coordinates_angstrom=(mol.atom_coords()*isotope_harmonics.BOHR_A).tolist(),
                 gradient_ha_bohr=np.asarray(grad).tolist(),hessian_cartesian_ha_bohr2=H,
                 hessian_sha256=isotope_harmonics._digest(H),
                 natural_average_masses_amu=mol.atom_mass_list(isotope_avg=True).tolist())
        isotope_harmonics.summarize(raw,want,result["frequencies"],result["energy"])
    except (TypeError,ValueError,KeyError,ArithmeticError,np.linalg.LinAlgError) as exc:
        raise JobError("isotope harmonic analysis failed: %s"%exc,"E_NOCONV") from exc
    return raw


def _raman_table_expect(spec,options):
    try:
        job=str(spec.get("job_type") or "sp").strip().lower()
        if not raman_all_modes.requested(options,"pyscf",job,spec.get("method")):
            return None
        if (any(k in spec for k in ("gen_basis","gen_ecp","ecp","pseudo","x2c","relativistic"))
                or re.search(r"(?<![\w-])SCRF(?=\s|[=(]|$)",spec.get("route") or "",re.I)):
            raise ValueError("Raman all modes rejects custom Hamiltonian or source SCRF")
        return raman_all_modes.scope(options,sys.platform,_device_name(spec),spec.get("solvent"),
            False,spec.get("basis"),spec.get("charge",0),spec.get("mult",1),spec.get("atoms"),
            os.environ.get("MOLVIZ_HESS_CACHE"),raw=False)
    except ValueError as exc:
        raise JobError(str(exc),"E_USAGE") from None


def _relaxed_td_dipole_expect(spec,options):
    try:
        job=str(spec.get("job_type") or "sp").strip().lower()
        want_mu=td_relaxed_dipole.requested(options,"pyscf",job,spec.get("method"))
        want_grad=td_analytic_gradient.requested(options,"pyscf",job,spec.get("method"))
        if not (want_mu or want_grad):
            return None
        if (any(k in spec for k in ("gen_basis","gen_ecp","ecp","pseudo","x2c","relativistic"))
                or re.search(r"(?<![\w-])SCRF(?=\s|[=(]|$)",spec.get("route") or "",re.I)):
            raise ValueError("relaxed TDA dipole rejects external Hamiltonian or source SCRF")
        expected=td_relaxed_dipole.scope(options, sys.platform,_device_name(spec),spec.get("solvent"),
             spec.get("basis"),spec.get("charge",0),spec.get("mult",1),spec.get("atoms"),raw=False)
        if want_grad:
            td_analytic_gradient.scope(expected)
        return expected
    except ValueError as exc:
        raise JobError(str(exc),"E_USAGE") from None


def _fixed_pcm_expect(spec, options):
    try:
        job = str(spec.get("job_type") or "sp").strip().lower()
        cavity = pcm_fixed_cavity.request(options, "pyscf", job, spec.get("method"))
        if cavity is None:
            return None
        if any(k in spec for k in ("gen_basis","gen_ecp","ecp","pseudo","x2c","relativistic")):
            raise ValueError("fixed-cavity C-PCM does not allow alternate basis or Hamiltonian")
        if re.search(r"(?<![\w-])SCRF(?=\s|[=(]|$)",spec.get("route") or "",re.I):
            raise ValueError("fixed-cavity C-PCM does not accept SCRF source settings")
        if type(spec.get("memory_mb",8000)) is not int or spec.get("memory_mb",8000)<128:
            raise ValueError("fixed-cavity C-PCM requires at least 128 MB configured backend memory")
        return pcm_fixed_cavity.scope(options,cavity,spec.get("solvent"),sys.platform,_device_name(spec),
              spec.get("basis"),spec.get("charge",0),spec.get("mult",1),spec.get("atoms"),raw=False)
    except ValueError as exc:
        raise JobError(str(exc),"E_USAGE") from None


def _ccsdt_ecp_expect(spec, options):
    job = str(spec.get("job_type") or "sp").strip().lower()
    try:
        if not ccsdt_ecp.requested(options, "pyscf", job, spec.get("method")):
            return None
        if any(key in spec for key in ("gen_basis", "gen_ecp", "ecp", "x2c",
                                      "relativistic", "pseudo", "pseudopotential")):
            raise ValueError("audited CCSD(T)/LANL2DZ forbids external ECP or relativity settings")
        if re.search(r"(?<![\w-])SCRF(?=\s|[=(]|$)", spec.get("route") or "", re.I):
            raise ValueError("audited CCSD(T)/LANL2DZ does not support a source SCRF route")
        return ccsdt_ecp.expect(options, sys.platform, _device_name(spec), spec.get("solvent"),
                            spec.get("charge", 0), spec.get("mult", 1), spec.get("basis"),
                            spec.get("atoms"), raw=False)
    except ValueError as exc:
        raise JobError(str(exc), "E_USAGE") from None


def _ccsd_job(mol, spec, options, result, outdir, expected_ecp=None):
    from pyscf import scf
    from pyscf.cc import rccsd
    from pyscf.data.elements import chemcore

    ecp_ao = None
    if expected_ecp is not None:
        try:
            ecp_ao = ccsdt_ecp.molecule_receipt(mol, expected_ecp)
        except (ValueError, TypeError, AttributeError, RuntimeError) as exc:
            raise JobError(str(exc), "E_USAGE") from None
    job = result["job_type"]
    triples = result["method"] == "CCSD(T)"
    if ccsd_t_alpha.requested(options,job,result["method"],"pyscf"):
        try:
            ccsd_t_alpha.scope(job,result["method"],mol.charge,mol.multiplicity,_device_name(spec),
                               spec.get("solvent"),mol.ecp or mol.has_ecp(),spec.get("basis"),mol.natm,int(mol.nelectron))
            if (options.get("df") is not False or type(options.get("frozen_core")) is not int
                    or options["frozen_core"]!=0):
                raise ValueError("Missing canonical all-electron field options")
        except (TypeError,ValueError) as exc:
            raise JobError(str(exc),"E_USAGE") from None
        try:
            late=ccsd_t_alpha.rccsd_late_diis
            if late.requested(options) is None:
                property_record=ccsd_t_alpha.solve(mol)
            else:
                property_record,proof=ccsd_t_alpha.solve(mol,late_diis_spec=spec)
                result[late.RECEIPT]=proof
            zero=property_record["zero_field"]
            hf,c,t,E=(zero[k] for k in ("rhf_total_hartree","ccsd_corr_hartree","triples_hartree","total_hartree"))
            result.update(scf_method="RHF",scf_energy=hf,scf_converged=True,
                          cycles=zero["rhf_cycles"],ccsd_iterations=zero["ccsd_cycles"],
                          ccsd_converged=True,ccsd_energy=hf+c,ccsd_t=True,ccsd_correlation_energy=c,
                          ccsd_t_correction=t,energy=E,total_energy=E,frozen_core=0,n_frozen=0,
                          max_memory=mol.max_memory,gradient=None,gradient_method=None,gradient_units=None,
                          hessian_kind=None,scf_integral_model={"kind":"conventional"},
                          ccsd_t_polarizability=property_record)
            ccsd_t_alpha.verify(property_record,E,int(mol.nao_nr()),int(mol.nelectron))
            log("CCSD(T) polarizability verified from 37 field-relaxed energies")
            return
        except (ArithmeticError,ValueError) as exc:
            raise JobError(str(exc),"E_NOCONV") from None
    for name in ("gradient", "allow_large", "freq"):
        if name in options and type(options[name]) is not bool:
            raise JobError("%s must be boolean" % name, "E_USAGE")
    freq = job == "freq" or (job == "opt" and options.get("freq", False))
    deriv = job in ("opt", "freq") or options.get("gradient", False)
    mode = options.get("gradient_method", "numeric_ccsd_t")
    if triples and "gradient_method" in options:
        if mode not in ("analytic", "numeric") or not deriv or freq:
            raise JobError("gradient_method requires CCSD(T) gradient or opt without freq", "E_USAGE")
        if mol.has_ecp() or any(options.get(k) for k in ("ecp", "x2c", "relativistic")):
            raise JobError("CCSD(T) requires all-electron nonrelativistic RHF", "E_USAGE")
    if triples:
        if (_as_bool(options.get("df"), False) or options.get("auxbasis")
                or options.get("solvent") or options.get("broken_symmetry")
                or str(options.get("reference", "RHF")).strip().upper() != "RHF"):
            raise JobError("CCSD(T) requires gas-phase RHF and exact integrals (df=false)", "E_USAGE")
        if freq and mol.natm > 3:
            raise JobError("CCSD(T) frequencies require at most 3 atoms", "E_USAGE")
        if deriv and (mol.natm > 6 or (mol.natm > 4 and not options.get("allow_large"))):
            raise JobError("CCSD(T) derivatives above 4 atoms require allow_large; hard limit 6", "E_USAGE")
    steps = options.get("maxsteps", 8 if triples else 50)
    if triples and job == "opt" and (type(steps) is not int or not 1 <= steps <= 1000):
        raise JobError("CCSD(T) optimization requires maxsteps in 1..1000", "E_USAGE")
    if options.get("gradient") and job != "sp":
        raise JobError("gradient is an option for single points", "E_USAGE")
    if options.get("freq") and job == "sp":
        raise JobError("freq requires an opt or freq job", "E_USAGE")
    if freq and str(options.get("freq_method", "numeric")).lower() != "numeric":
        raise JobError("CCSD only supports numeric Hessians", "E_USAGE")
    if job in ("opt", "freq") and mol.natm > 8 and not options.get("allow_large"):
        raise JobError("CCSD opt/freq above 8 atoms requires allow_large", "E_USAGE")
    if options.get("constraint") or options.get("constraints"):
        raise JobError("CCSD constrained jobs are unavailable", "E_USAGE")
    frozen = options.get("frozen_core", "auto")
    if isinstance(frozen, str):
        frozen = frozen.strip().lower()
    nf = int(chemcore(mol)) if frozen == "auto" else frozen
    if type(nf) is not int or not 0 <= nf < mol.nelectron // 2:
        raise JobError("frozen_core must leave at least one occupied orbital", "E_USAGE")
    memory = options.get("max_memory", mol.max_memory)
    if isinstance(memory, bool) or not _finite_number(memory) or float(memory) < 32:
        raise JobError("CCSD max_memory must be at least 32 MB", "E_USAGE")
    memory = float(memory)
    nao = mol.nao_nr()
    # Budget a dense four-index integral tensor and several amplitude work arrays.
    occupied = mol.nelectron // 2 - nf
    virtual = nao - mol.nelectron // 2
    if virtual < 1:
        raise JobError("CCSD requires at least one virtual orbital", "E_USAGE")
    required = 32 + 8 * (nao**4 + 8 * (occupied * virtual)**2) / 1e6
    if triples and deriv:
        # Budget triples intermediates in addition to orbitals and doubles.
        required += 8 * (occupied + 1) * virtual**3 / 1e6
    if triples and mode == "analytic":
        required += 8 * 8 * (occupied * virtual)**3 / 1e6
    if required > memory:
        raise JobError("Estimated CCSD workspace %.1f MB exceeds max_memory" % required,
                       "E_USAGE")
    mol.max_memory = memory

    audit = []
    delta = 0.005
    analytic = triples and mode == "analytic"
    numeric = triples and deriv and not analytic
    timed = triples and deriv
    budget = options.get("ccsd_t_time_limit_s", 580)
    if timed and (type(budget) not in (int, float) or not math.isfinite(budget) or budget <= 0):
        raise JobError("Invalid CCSD(T) derivative time budget", "E_USAGE")
    deadline = time.monotonic() + min(budget, 580) if timed else None

    def check_budget():
        if deadline is not None and time.monotonic() >= deadline:
            raise JobError("CCSD(T) derivative time budget exceeded", "E_USAGE")

    def evaluate(geometry, need_gradient):
        check_budget()
        reference = scf.RHF(geometry)
        reference.max_memory = memory
        reference.conv_tol = float(options.get("conv_tol", 1e-12))
        reference.max_cycle = int(options.get("max_cycle", 100))
        if expected_ecp is not None:
            reference.conv_tol, reference.max_cycle = ccsdt_ecp.SCF_TOL, ccsdt_ecp.MAX_CYCLE
        if timed:
            reference.conv_tol = min(reference.conv_tol, 1e-13)
        reference.kernel()
        if not np.isfinite(reference.e_tot):
            raise JobError("Nonfinite CCSD reference RHF energy", "E_COMPUTE")
        if not reference.converged:
            raise JobError("CCSD reference RHF did not converge", "E_NOCONV")
        check_budget()
        post = rccsd.RCCSD(reference, frozen=nf)
        post.max_memory = memory
        if "ccsd_energy_tol_hartree" in options:
            post.conv_tol = options["ccsd_energy_tol_hartree"]
            post.conv_tol_normt = options["ccsd_amplitude_tol"]
        if expected_ecp is not None:
            post.max_cycle = ccsdt_ecp.MAX_CYCLE
            post.conv_tol, post.conv_tol_normt = ccsdt_ecp.CC_TOL, ccsdt_ecp.CC_NORM
        if analytic:
            post.max_cycle = 200
        if timed:
            post.conv_tol = 1e-13
            post.conv_tol_normt = 1e-9
        post.kernel()
        if not np.isfinite([post.e_corr, post.e_tot]).all():
            raise JobError("Nonfinite RCCSD energy", "E_COMPUTE")
        if not post.converged:
            raise JobError("RCCSD did not converge", "E_NOCONV")
        check_budget()
        correction = float(post.ccsd_t()) if triples else None
        total = float(post.e_tot) + (correction if triples else 0.0)
        if not np.isfinite(total):
            raise JobError("Nonfinite CCSD(T) total or correction", "E_COMPUTE")
        check_budget()
        grad = None
        if need_gradient:
            grad = (_triples_gradient(post) if triples else
                    _checked_gradient(post.nuc_grad_method().kernel(), geometry))
            check_budget()
            if not triples and not post.converged_lambda:
                raise JobError("CCSD gradient lambda equations did not converge", "E_NOCONV")
        return reference, post, grad, correction, total

    def numerical(geometry, stage, center=None, hessian=False):
        coords = geometry.atom_coords()
        def energy(offsets):
            point = dict(stage=stage, offsets=[list(pair) for pair in offsets])
            audit.append(point)
            shifted = coords.copy().reshape(-1)
            for index, sign in offsets:
                shifted[index] += sign * delta
            try:
                displaced = geometry.set_geom_(shifted.reshape(coords.shape), unit="Bohr", inplace=False)
                ref, post, _, correction, total = evaluate(displaced, False)
            except JobError as exc:
                point.update(status=exc.code, message=str(exc))
                exc.diagnostics = {"ccsd_t": True, "derivative_points": audit,
                                   "derivative_delta_bohr": delta}
                raise
            point.update(status="converged", scf_converged=True, ccsd_converged=True,
                         scf_cycles=int(ref.cycles), ccsd_iterations=int(post.cycles),
                         ccsd_t_correction=correction, energy=total)
            return total
        return _ccsd_t_difference(energy, coords.size, delta, center if hessian else None)

    warnings = result["warnings"]
    if job == "opt":
        from pyscf.geomopt.addons import as_pyscf_method
        from pyscf.geomopt.geometric_solver import kernel
        trajectory = []

        def scan(geometry):
            _, _, grad, _, total = evaluate(geometry, not numeric)
            if numeric:
                grad = _checked_gradient(numerical(geometry, "opt_%d" % len(trajectory))
                                         .reshape(mol.natm, 3), geometry)
            trajectory.append(dict(step=len(trajectory), energy=total,
                                   xyz=_mol_xyz(geometry), grms=float(np.sqrt(np.mean(grad**2))),
                                   gmax=float(np.max(np.abs(grad)))))
            return total, grad

        ok, mol = kernel(as_pyscf_method(mol, scan), maxsteps=int(steps),
                         **_conv_kwargs(options, warnings))
        result.update(opt_converged=bool(ok), opt_steps=max(0, len(trajectory)-1),
                      trajectory=trajectory, final_xyz=_mol_xyz(mol))
    reference, post, grad, correction, total = evaluate(mol, deriv and not numeric)
    energy = float(post.e_tot)
    if numeric:
        grad = _checked_gradient(numerical(mol, "final_gradient").reshape(mol.natm, 3), mol)
        result.update(derivative_points=audit, derivative_delta_bohr=delta)
    if timed:
        peak = float(np.max(np.abs(grad)))
        result.update(gradient_max=peak, max_grad=peak)
        if analytic:
            result.update(triples_lambda_converged=True, gradient_n_frozen=nf)
    result.update(scf_method="RHF", scf_energy=float(reference.e_tot), scf_converged=True,
                  cycles=int(reference.cycles), ccsd_iterations=int(post.cycles),
                  ccsd_converged=True, ccsd_energy=energy, ccsd_t=triples,
                  ccsd_correlation_energy=float(post.e_corr), ccsd_t_correction=correction,
                  energy=total, total_energy=total, frozen_core=frozen, n_frozen=nf,
                  max_memory=memory, gradient=None, gradient_method=None, gradient_units=None,
                  hessian_kind=None)
    if expected_ecp is not None:
        try:
            receipt = ccsdt_ecp.audit(mol, reference, post, ecp_ao, correction, total, expected_ecp)
            ccsdt_ecp.verify(receipt, expected_ecp, result)
        except (ValueError, TypeError, AttributeError, RuntimeError, ArithmeticError) as exc:
            raise JobError(str(exc), "E_COMPUTE") from None
        result[ccsdt_ecp.FIELD] = receipt
        log("CCSD(T)/LANL2DZ native ECP audited against the same-model two-electron singlet FCI")
    if "ccsd_energy_tol_hartree" in options:
        result["ccsd_stopping_controls"] = {
            "ccsd_energy_tol_hartree": float(post.conv_tol),
            "ccsd_amplitude_tol": float(post.conv_tol_normt),
        }
    result.setdefault("opt_converged", None)
    if job == "opt":
        files = _dump_opt_files(outdir, result["final_xyz"], trajectory, total)
        if files:
            result["files"] = files
    if freq and (job == "freq" or result["opt_converged"]):
        if triples:
            first = len(audit)
            tensor = numerical(mol, "hessian", center=total, hessian=True)
            tensor = tensor.reshape(mol.natm, 3, mol.natm, 3)
            displacement_count = len(audit) - first
        else:
            coords = mol.atom_coords()
            tensor = np.empty((mol.natm, 3, mol.natm, 3))
            for atom in range(mol.natm):
                for axis in range(3):
                    shift = np.zeros_like(coords)
                    shift[atom, axis] = delta
                    plus = evaluate(mol.set_geom_(coords + shift, unit="Bohr", inplace=False), True)[2]
                    minus = evaluate(mol.set_geom_(coords - shift, unit="Bohr", inplace=False), True)[2]
                    tensor[atom, axis] = (plus - minus) / (2 * delta)
            tensor = (tensor + tensor.transpose(2, 3, 0, 1)) * 0.5
            displacement_count = 6 * mol.natm
        model = _freq_model(spec, options, "opt_final" if job == "opt" else "external_input", warnings)
        model.update(hessian_kind="numeric", frozen_core=frozen, n_frozen=nf,
                     model_consistency="consistent", freq_method="numeric")
        result.update(hessian_kind="numeric", hessian_method="numeric",
                      hessian=dict(model=model, displacements=displacement_count, delta_bohr=delta))
        thermo_reference = post
        if triples:
            # PySCF thermochemistry reads e_tot and mol, but does not run SCF.
            reference.e_tot = total
            thermo_reference = reference
        _fill_freqs(mol, thermo_reference, tensor.transpose(0, 2, 1, 3), result, warnings, outdir, options,
                    model, _gradient_report(grad, _gradient_limits(options, warnings)))
        result["gradient_report"] = result["gradient"]
    if grad is not None:
        result.update(gradient=grad.tolist(), gradient_method=mode if triples else "analytic",
                      gradient_units="hartree/bohr")


def _gpu_oom(exc):
    while exc is not None:
        message = str(exc).lower()
        if (type(exc).__name__ == "OutOfMemoryError" or "out of memory" in message
                or "out_of_memory" in message or "memoryallocation" in message):
            return True
        exc = exc.__cause__ or exc.__context__
    return False


def _usage_guard(spec):
    """请求本身非法时必须在探测 GPU 栈之前报 E_USAGE。

    否则「错误码」会随当前环境有没有 gpu4pyscf 漂移：CPU 环境是 E_USAGE，
    缺 GPU 栈时变成 E_ENGINE_MISSING。规则与 _run_job 开头的守卫保持一致。
    """
    job_type = str(spec.get("job_type") or "sp").strip().lower()
    device = str(spec.get("device") or "cpu").strip().lower()
    method = str(spec.get("method") or "").strip().upper()
    options = spec.get("options") or {}
    mult = spec.get("mult", 1)
    if job_type not in _JOB_TYPES:
        raise JobError("PySCF 后端不支持 job_type=%r，只支持 sp / opt / freq / td / orb / scan / ts / irc / tdopt"
                       % (job_type,), "E_USAGE")
    if method in ("CCSD", "CCSD(T)", "CCSD-T") and (
            device != "cpu" or spec.get("solvent") or mult != 1
            or job_type not in ("sp", "opt", "freq")):
        raise JobError("CCSD requires a closed-shell gas-phase CPU sp/opt/freq job", "E_USAGE")
    if job_type in ("ts", "irc") and (
            device != "cpu" or spec.get("solvent") or options.get("solvent")
            or type(mult) is not int or mult != 1
            or str(spec.get("method", "")).strip().upper() in {"UHF", "UKS", "ROHF", "ROKS"}
            or options.get("broken_symmetry")):
        raise JobError("Reaction jobs require a gas-phase restricted CPU singlet", "E_USAGE")
    if method in ("MP2", "RI-MP2") and device != "cpu":
        raise JobError("MP2 requires CPU", "E_USAGE")
    if job_type == "td" and device == "gpu":
        try:
            requested_mult = exact_int(mult, "mult")
        except InputError as exc:
            raise JobError(str(exc), "E_USAGE") from exc
        if requested_mult > 1:
            raise JobError("开壳层 TD 目前仅支持 CPU（气相或溶剂，mult=%d），"
                           "不支持 GPU" % requested_mult, "E_USAGE")


def run_job(spec, outdir=None, result_path=None):
    if __name__ == "__main__" and not __package__:
        from validation import validate_ccsd_stopping
    else:
        from molviz.validation import validate_ccsd_stopping
    try:
        control_options = dict(spec.get("options") or {})
    except (TypeError, ValueError) as exc:
        raise JobError("options must be a mapping", "E_USAGE") from exc
    try:
        validate_ccsd_stopping(
            control_options, energy_only=str(spec.get("method", "")).strip().upper() == "CCSD"
            and str(spec.get("job_type") or "sp").strip().lower() == "sp"
            and _device_name(spec) == "cpu" and type(spec.get("mult", 1)) is int
            and spec.get("mult", 1) == 1 and not spec.get("solvent")
            and not control_options.get("solvent")
            and control_options.get("gradient", False) is False
            and control_options.get("freq", False) is False)
    except InputError as exc:
        raise JobError(str(exc), "E_USAGE") from exc
    _isotope_expect(spec,control_options)
    _raman_table_expect(spec,control_options)
    _relaxed_td_dipole_expect(spec,control_options)
    _fixed_pcm_expect(spec, control_options)
    try:
        if shared_numeric_ir.selected(control_options):
            shared_numeric_ir.native_scope(spec,os.environ.get("MOLVIZ_HESS_CACHE"))
        else:
            rhf_analytic_ir.native_spec(spec,os.environ.get("MOLVIZ_HESS_CACHE"))
    except (TypeError,ValueError) as exc:
        raise JobError(str(exc),"E_USAGE") from exc
    _ccsdt_ecp_expect(spec, control_options)
    try:
        want_nevpt=casscf_sp.nevpt.requested(control_options,spec.get("method"),
                                             str(spec.get("job_type") or "sp").lower(),"pyscf")
    except ValueError as exc:
        raise JobError(str(exc),"E_USAGE") from None
    if casscf_sp.requested(spec.get("method")):
        try:
            ccopt=casscf_sp.settings(spec.get("options"))
            if want_nevpt:
                casscf_sp.nevpt.check_scope(spec.get("atoms") or [],spec.get("basis"),
                                     ccopt[casscf_sp.KEYS[0]],ccopt[casscf_sp.KEYS[1]])
            casscf_sp.scope(str(spec.get("job_type") or "sp").lower(), spec.get("charge", 0),
                            spec.get("mult", 1), _device_name(spec), spec.get("solvent"),
                            spec.get("gen_ecp"), spec.get("basis"), len(spec.get("atoms") or []))
        except (ValueError, TypeError) as exc:
            raise JobError(str(exc), "E_USAGE") from None
    elif sa_casscf.requested(spec.get("method")):
        try:
            sa_casscf.settings(spec.get("options"))
            sa_casscf.scope(str(spec.get("job_type") or "sp").lower(),spec.get("charge",0),
                            spec.get("mult",1),_device_name(spec),spec.get("solvent"),
                            spec.get("gen_ecp"),spec.get("basis"),len(spec.get("atoms") or []))
        except (ValueError,TypeError) as exc:
            raise JobError(str(exc),"E_USAGE") from None
    elif (set(sa_casscf.KEYS)|{sa_casscf.sa_natural.OPTION,sa_casscf.pair.OPTION}) & control_options.keys():
        raise JobError("CASSCF options require method=CASSCF or SA-CASSCF", "E_USAGE")
    try:
        eom_bond_root=_eom_bond_settings(spec, control_options)
    except (ValueError,TypeError,IndexError,OverflowError) as exc:
        raise JobError(str(exc),"E_USAGE") from None
    if eom_ee.requested(spec.get("method")):
        try:
            normal=spec.get("options")
            if eom_bond_root is not None:
                normal={k:v for k,v in normal.items() if k!=eom_bond_derivative.OPTION}
            eom_ee.settings(normal)
            eom_ee.scope(str(spec.get("job_type") or "sp").lower(), spec.get("charge", 0),
                            spec.get("mult", 1), _device_name(spec), spec.get("solvent"),
                            spec.get("gen_ecp"), spec.get("basis"), len(spec.get("atoms") or []))
        except (ValueError, TypeError) as exc:
            raise JobError(str(exc), "E_USAGE") from None
    elif {eom_ee.KEY,eom_ee.strength.OPTION} & control_options.keys():
        raise JobError("EOM-EE-CCSD options require method=EOM-EE-CCSD", "E_USAGE")
    try:
        if ccsd_t_alpha.requested(control_options,str(spec.get("job_type") or "sp").lower(),
                                  spec.get("method"),"pyscf"):
            ccsd_t_alpha.rccsd_late_diis.native_preflight(spec)
            ccsd_t_alpha.task_settings({k:v for k,v in control_options.items() if
                k not in ("gradient","allow_large","max_memory")})
            if (any(control_options.get(k,False) is not False for k in ("gradient","allow_large"))
                    or _device_name(spec)!="cpu" or spec.get("solvent")
                    or type(spec.get("charge",0)) is not int or spec.get("charge",0)!=0
                    or type(spec.get("mult",1)) is not int or spec.get("mult",1)!=1
                    or control_options.get("max_memory",64)<64):
                raise ValueError("Invalid CCSD(T) finite-field worker model")
    except (ValueError,TypeError) as exc:
        raise JobError(str(exc),"E_USAGE") from None
    if uccsdt_gradient.requested(spec.get("method")):
        try:
            _uccsdt_gradient_settings(spec, control_options)
        except (ValueError, TypeError) as exc:
            raise JobError(str(exc),"E_USAGE") from None
    _check_hf_reference(spec)  # also before GPU probing or CPU fallback
    if _device_name(spec) != "gpu":
        result = _run_job(spec, outdir, result_path)
        if "frequency_seconds" in result:
            if os.name == "nt":
                try:
                    import psutil
                    result["peak_rss_bytes"] = psutil.Process().memory_info().peak_wset
                except (ImportError, AttributeError):
                    pass
            else:
                import resource
                rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                result["peak_rss_bytes"] = rss if sys.platform == "darwin" else rss * 1024
        return result
    _usage_guard(spec)
    import gc
    import threading
    try:
        import gpu4pyscf
        import cupy
        pool = cupy.get_default_memory_pool()
        free, _ = cupy.cuda.runtime.memGetInfo()
    except Exception as exc:
        code = "E_RESOURCE" if _gpu_oom(exc) else "E_ENGINE_MISSING"
        raise JobError("GPU initialization failed: %s" % exc, code) from exc

    options = dict(spec.get("options") or {})
    mib = 1024 ** 2
    try:
        limit = exact_int(options.get("gpu_memory_limit_mb", 11000), "gpu_memory_limit_mb") * 1_000_000
        requested = options.get("gpu_batch")
        batch = None if requested in (None, "auto") else exact_int(requested, "gpu_batch")
        if not 0 < limit <= 11_000_000_000 or (batch is not None and batch <= 0):
            raise ValueError("GPU memory limit and batch size must be positive")
    except (InputError, ValueError) as exc:
        raise JobError(str(exc), "E_USAGE") from exc
    previous = pool.get_limit()
    budget = min(limit, previous or limit, free + pool.free_bytes())
    # Conservative working-set model: library workspace, atom-centered blocks,
    # and three double-precision cubic AO intermediates for hybrid exchange.
    built = _build_mol(spec)
    natm = built[0].natm
    nao = built[0].nao_nr()
    estimate = (128 + 32 * natm) * mib + 3 * 8 * nao ** 3
    options["_batch_size"] = min(batch or max(1, budget // estimate), max(1, 6 * natm))
    memory = dict(limit_bytes=limit, effective_budget_bytes=budget,
                  estimated_bytes=estimate, free_before_bytes=free,
                  reserved_before_bytes=pool.total_bytes(), batch_size=options["_batch_size"],
                  peak_reserved_bytes=pool.total_bytes(), min_free_bytes=free)
    if estimate > budget:
        exc = JobError("Estimated GPU workspace %d exceeds available budget %d bytes" %
                       (estimate, budget), "E_RESOURCE")
        exc.diagnostics = {"gpu_memory": memory}
        raise exc
    stop = threading.Event()

    def sample():
        while not stop.wait(0.01):
            memory["peak_reserved_bytes"] = max(memory["peak_reserved_bytes"], pool.total_bytes())
            memory["min_free_bytes"] = min(memory["min_free_bytes"], cupy.cuda.runtime.memGetInfo()[0])

    monitor = threading.Thread(target=sample, daemon=True)
    pool.set_limit(size=budget)
    monitor.start()
    try:
        result = _run_job(dict(spec, options=options), outdir, result_path, built=built)
    except Exception as exc:
        # Tracebacks retain failed solver frames (and their live device arrays).
        cause = exc
        while cause is not None:
            traceback.clear_frames(cause.__traceback__)
            cause = cause.__cause__ or cause.__context__
        exc.diagnostics = dict(getattr(exc, "diagnostics", {}), gpu_memory=memory)
        if _gpu_oom(exc):
            error = JobError(str(exc), "E_RESOURCE")
            error.diagnostics = exc.diagnostics
            raise error from exc
        raise
    finally:
        stop.set()
        monitor.join()
        try:
            memory["peak_reserved_bytes"] = max(memory["peak_reserved_bytes"], pool.total_bytes())
            cupy.cuda.Device().synchronize()
            gc.collect()
            pool.free_all_blocks()
            cupy.get_default_pinned_memory_pool().free_all_blocks()
            memory["reserved_after_bytes"] = pool.total_bytes()
            memory["free_after_bytes"] = cupy.cuda.runtime.memGetInfo()[0]
        finally:
            pool.set_limit(size=previous)
    result.update(gpu_memory=memory, gpu_pool_reserved_bytes=memory["reserved_after_bytes"])
    return result


def _eom_bond_settings(spec, raw):
    if raw is None or eom_bond_derivative.OPTION not in raw:
        return None
    rank=eom_bond_derivative.requested(raw)
    rows=spec.get("atoms") or []
    eom_bond_derivative.scope(str(spec.get("job_type") or "sp").lower(),spec.get("method"),
        spec.get("charge",0),spec.get("mult",1),_device_name(spec),spec.get("solvent"),
        spec.get("gen_ecp"),spec.get("basis"),[basis_library.periodic.norm(a[0]) for a in rows])
    if (spec.get("gen_basis") or type(spec.get("nproc",1)) is not int or spec.get("nproc",1)!=1
            or re.search(r"(?<![\w-])SCRF(?=\s|[=(]|$)",spec.get("route") or "",re.I)):
        raise ValueError("H2 EOM bond derivative uses one thread, a built-in basis and no source SCRF")
    eom_bond_derivative._coords([[float(v)/0.52917721092 for v in row[1:]] for row in rows])
    return rank


def _uccsdt_gradient_settings(spec, options):
    method_options=uccsdt_gradient.settings(options)
    uccsdt_gradient.scope(sys.platform,str(spec.get("job_type") or "sp").lower(),
        spec.get("charge",0),spec.get("mult",1),_device_name(spec),
        spec.get("solvent"),spec.get("gen_ecp"),spec.get("basis"),len(spec.get("atoms") or []))
    if (spec.get("gen_basis") or type(spec.get("nproc",1)) is not int
            or spec.get("nproc",1)!=1 or re.search(r"(?<![\w-])SCRF(?=\s|[=(]|$)",spec.get("route") or "",re.I)):
        raise ValueError("UCCSD(T) gradient requires built-in all-electron basis, one thread, and no source SCRF")
    return method_options


def _run_job(spec, outdir=None, result_path=None, built=None):
    """执行一个作业，返回 result.json 的内容（dict）。outdir 是额外产物目录。"""
    t_start = time.time()
    import pyscf
    from pyscf import gto, scf, dft  # noqa: F401  (确认环境可用)

    job_type = str(spec.get("job_type") or "sp").strip().lower()
    if job_type not in _JOB_TYPES:
        raise JobError("PySCF 后端不支持 job_type=%r，只支持 sp / opt / freq / td / orb / scan / ts / irc / tdopt"
                       % (job_type,), "E_USAGE")

    warnings = []
    options = dict(spec.get("options") or {})
    expected_relaxed_td_dipole = _relaxed_td_dipole_expect(spec,options)
    expected_isotope=_isotope_expect(spec,options)
    expected_all_raman=_raman_table_expect(spec,options)
    expected_pcm = _fixed_pcm_expect(spec, options)
    expected_ccsdt_ecp = _ccsdt_ecp_expect(spec, options)
    is_uccsdt_gradient=uccsdt_gradient.requested(spec.get("method"))
    if is_uccsdt_gradient:
        try:
            options=_uccsdt_gradient_settings(spec, options)
        except (ValueError, TypeError) as exc:
            raise JobError(str(exc),"E_USAGE") from None
    device = str(spec.get("device") or "cpu").strip().lower()
    is_mp2 = str(spec.get("method")).strip().upper() in ("MP2", "RI-MP2")
    is_ccsd = str(spec.get("method")).strip().upper() in ("CCSD", "CCSD(T)", "CCSD-T")
    is_casscf = casscf_sp.requested(spec.get("method"))
    try:
        split = split_rhf.selected(options)
        if split:
            split_rhf.scope(spec)
            if pyscf.__version__ != split_rhf.PIN or os.environ.get("MOLVIZ_HESS_CACHE"):
                raise ValueError("linked OPT/FREQ requires pinned PySCF without Hessian-cache override")
    except (ValueError, TypeError, KeyError) as exc:
        raise JobError(str(exc), "E_USAGE") from None
    raw_lab_options = dict(options) if hessian_experiment.OPTION in options else None
    try:
        lab_solver = hessian_experiment.requested(options, "pyscf", job_type)
        packed_alpha_solver,cpks_solver = alpha_solver_route.requested(options,"pyscf",job_type,spec.get("method"))
        if packed_alpha_solver is not None:
            packed_static_alpha.request_settings(options)
        elif cpks_solver is not None:
            rks_analytic_alpha.request_settings(options)
        raman_solver = raman_analytic.requested(options, "pyscf", job_type)
        if raman_solver is not None:
            if str(spec.get("method") or "").strip().upper() not in ("HF","RHF"):
                raise ValueError("Raman CPHF requires HF/RHF")
            native_raman_keys={"raman_mode",raman_analytic.OPTION,"device","allow_cpu_fallback",
                "df","freq_method","ir","grad_max_tol","grad_rms_tol","conv_tol","max_cycle",
                "raman_depolarization"}
            if set(options).difference(native_raman_keys) or options.get("ir",False) is not False:
                raise ValueError("unsupported native options for Raman CPHF")
    except ValueError as exc:
        raise JobError(str(exc), "E_USAGE") from None
    if is_casscf:
        options = casscf_sp.settings(spec.get("options"))
    is_sa_casscf = sa_casscf.requested(spec.get("method"))
    if is_sa_casscf:
        options = sa_casscf.settings(spec.get("options"))
    is_eom = eom_ee.requested(spec.get("method"))
    try:
        eom_bond_root=_eom_bond_settings(spec,options)
    except (ValueError,TypeError,IndexError,OverflowError) as exc:
        raise JobError(str(exc),"E_USAGE") from None
    if is_eom:
        bare=spec.get("options")
        if eom_bond_root is not None:
            bare={k:v for k,v in bare.items() if k!=eom_bond_derivative.OPTION}
        options = eom_ee.settings(bare)
    # Keep the direct worker's absent/null default. Unlike the public adapter,
    # this worker can see only its actual CPU device, including a CPU retry.
    if (sys.platform.startswith(("linux", "win")) and device == "cpu" and job_type in ("sp", "freq")
            and not (is_mp2 or is_ccsd or is_uccsdt_gradient)):
        try:
            if options.get("df") is not None:
                options["df"] = native_scf_df(options["df"], direct=True)
            if options.get("conv_tol") is not None:
                options["conv_tol"] = native_scf_conv_tol(options["conv_tol"])
            if options.get("max_cycle") is not None:
                options["max_cycle"] = native_scf_max_cycle(options["max_cycle"])
        except InputError as exc:
            raise JobError(str(exc), "E_USAGE") from None
    if is_ccsd and (device != "cpu" or spec.get("solvent") or spec.get("mult", 1) != 1
                    or job_type not in ("sp", "opt", "freq")):
        raise JobError("CCSD requires a closed-shell gas-phase CPU sp/opt/freq job", "E_USAGE")
    if job_type in ("ts", "irc") and (
            device != "cpu" or spec.get("solvent") or options.get("solvent")
            or type(spec.get("mult", 1)) is not int or spec.get("mult", 1) != 1
            or str(spec.get("method", "")).strip().upper() in {"UHF", "UKS", "ROHF", "ROKS"}
            or options.get("broken_symmetry")):
        raise JobError("Reaction jobs require a gas-phase restricted CPU singlet", "E_USAGE")
    try:
        want_emission = td_emission.requested(options, "pyscf", job_type)
        want_curvature = tdopt_curvature.requested(options, "pyscf", job_type, spec.get("method"))
        want_00 = tdopt_harmonic_00.requested(options, "pyscf", job_type, spec.get("method"))
        want_fc = tdopt_fc_progression.requested(options, "pyscf", job_type, spec.get("method"))
        want_poly_fc=options.get("tdopt_polyatomic_fc",False)
        if (type(want_poly_fc) is not bool or (want_poly_fc and
                (not want_00 or want_fc or not 3 <= len(spec.get("atoms") or ()) <= 4))):
            raise ValueError("Linked nonlinear harmonic FC requires the native 3–4 atom two-minimum route")
        if want_fc and len(spec.get("atoms") or ())!=2:
            raise ValueError("harmonic FC accepts exactly two atoms")
        if want_00 and (pyscf.__version__ != tdopt_curvature.VERSION or spec.get("solvent")
                        or re.search(r"(?<![\w-])SCRF(?=\s|[=(]|$)", spec.get("route") or "", re.I)):
            raise ValueError("harmonic 0-0 requires pinned gas-phase PySCF without source SCRF")
        if want_curvature and (spec.get("gen_basis") or spec.get("gen_ecp") or spec.get("ecp") or spec.get("nproc",1)!=1):
            raise ValueError("curvature requires a conventional one-thread built-in all-electron model")
        want_anchor = tdopt_anchor.requested(spec.get("options") or {}, "pyscf", job_type,
                                             spec.get("method"))
        if want_emission and not sys.platform.startswith(("linux", "win")):
            raise ValueError("vertical emission is supported on TDOPT only")
    except ValueError as exc:
        raise JobError(str(exc), "E_USAGE") from exc
    if job_type == "tdopt":
        options.setdefault("df", False)
        options.setdefault("td_state", 1)
        options.setdefault("td_solver", "tddft")
        options.setdefault("maxsteps", 10)
        if (device != "cpu" or spec.get("solvent") or options.get("solvent")
                or type(spec.get("mult", 1)) is not int or spec.get("mult", 1) != 1
                or str(spec.get("method", "")).strip().upper() in {"UHF", "UKS", "ROHF", "ROKS"}
                or options.get("broken_symmetry") or options["df"] is not False
                or options.get("td_singlet", True) is not True
                or type(options["td_state"]) is not int or options["td_state"] < 1
                or options["td_solver"] not in ("tda", "tddft")
                or type(options["maxsteps"]) is not int or options["maxsteps"] < 1):
            raise JobError("Invalid tdopt options or unsupported reference", "E_USAGE")
        method_kind(spec.get("method"))
    if is_mp2 and device != "cpu":
        raise JobError("MP2 requires CPU", "E_USAGE")
    if job_type == "td" and device == "gpu":
        try:
            requested_mult = exact_int(spec.get("mult", 1), "mult")
        except InputError as exc:
            raise JobError(str(exc), "E_USAGE") from exc
        if requested_mult > 1:
            raise JobError("开壳层 TD 目前仅支持 CPU（气相或溶剂，mult=%d），"
                           "不支持 GPU" % requested_mult, "E_USAGE")
    if device == "gpu":
        try:
            import gpu4pyscf  # noqa: F401  (给 pyscf 的类打上 .to_gpu)
        except Exception as exc:
            raise JobError("device=gpu，但当前环境没有 gpu4pyscf：%s" % exc, "E_ENGINE_MISSING")
    elif device not in ("", "cpu"):
        raise JobError("device 只支持 cpu / gpu，收到 %r" % (device,), "E_USAGE")

    from pyscf.lib.exceptions import BasisNotFoundError
    try:
        mol, basis, cart, charge, mult = built or _build_mol(spec)
    except BasisNotFoundError as exc:
        if not (is_mp2 or is_ccsd):
            raise
        raise JobError("Invalid orbital basis: %s" % exc, "E_USAGE") from exc
    if want_curvature:
        try:
            tdopt_curvature.scope(spec.get("basis"), [mol.atom_pure_symbol(i) for i in range(mol.natm)], charge)
            if mol.has_ecp() or type(mol.basis) is not str:
                raise ValueError("curvature requires a conventional built-in all-electron model")
        except ValueError as exc:
            raise JobError(str(exc), "E_USAGE") from exc
    if want_anchor:
        try:
            tdopt_anchor.dimensions(mol)
        except ValueError as exc:
            raise JobError(str(exc), "E_USAGE") from exc
    if is_uccsdt_gradient:
        if any(mol.bas_angular(i)>1 for i in range(mol.nbas)):
            raise JobError("UCCSD(T) gradient accepts only s/p shells", "E_USAGE")
        if cart:
            # For s/p, libcint's 'sp' Cartesian convention is exactly
            # identical to the spherical representation, unlike d or above.
            nao=mol.nao_nr()
            if not np.array_equal(mol.cart2sph_coeff(normalized="sp"),np.eye(nao)):
                raise JobError("s/p angular views are not identical", "E_USAGE")
            mol=mol.copy()
            mol.cart=False
            cart=False
            if mol.nao_nr()!=nao:
                raise JobError("s/p angular dimensions changed", "E_USAGE")
    entry = basis_library.lookup(spec.get("basis"))
    core = {mol.atom_pure_symbol(i): int(mol.atom_nelec_core(i))
            for i in range(mol.natm)}
    all_electron_heavy = sorted(sym for sym, count in core.items()
                                if basis_library.periodic.znum(sym) > 36 and not count)
    if all_electron_heavy:
        warnings.append("重元素使用全电子基组：%s；未施加相对论修正"
                        % "、".join(all_electron_heavy))

    try:
        if lab_solver is not None:
            hessian_experiment.scope(raw_lab_options, platform=sys.platform, method=spec.get("method"),
                device=device, charge=charge, mult=mult, natm=int(mol.natm),
                solvent=spec.get("solvent") or options.get("solvent"),
                ecp=mol.ecp or any(core.values()), cache_env=os.environ.get("MOLVIZ_HESS_CACHE"))
            if pyscf.__version__ != hessian_experiment.PIN or not 2 <= mol.nao_nr() <= 24:
                raise ValueError("Experimental Hessian requires verified PySCF 2.15.1 and 2-24 AO functions")
        want_alpha = static_alpha.requested(options)
        want_beta = static_beta.requested(options, "pyscf", job_type, spec.get("method"))
        want_full_beta = static_beta_tensor.requested(options, "pyscf", job_type, spec.get("method"))
        beta_solver=analytic_beta.required(options)
        if want_full_beta:
            static_beta_tensor.scope_native(pyscf.__version__,int(mol.nao_nr()))
            raw_atoms=spec["atoms"]
            coords=[list(a[1:]) for a in raw_atoms]
            static_beta_tensor.scope(coords,[mol.atom_pure_symbol(i) for i in range(mol.natm)],
                entry is None or bool(spec.get("gen_basis")) or mol.has_ecp(),mol.atom_coords().mean(axis=0).tolist())
        want_rks_alpha = want_alpha and rks_static_alpha.applies(spec.get("method"))
        if expected_isotope is not None:
            if (pyscf.__version__!=isotope_harmonics.PYSCF or mol.spin or mol.has_ecp()
                    or mol.cart is not (expected_isotope["angular_representation"]=="cartesian")):
                raise ValueError("isotope frequencies require the pinned native all-electron reference")
        if expected_all_raman is not None:
            raman_analytic.backend_scope(pyscf.__version__,int(mol.nao_nr()),int(mol.nelectron),
                                         os.environ.get("MOLVIZ_HESS_CACHE"),solver=raman_all_modes.SOLVER)
            if (mol.nelectron!=expected_all_raman["nelec"] or mol.spin or mol.has_ecp()
                    or mol.cart is not (expected_all_raman["angular_representation"]=="cartesian")):
                raise ValueError("Raman table native molecule differs from the declared all-electron basis/charge")
        want_raman = static_raman.requested(options, "pyscf", job_type)
        if want_raman is not None:
            if not sys.platform.startswith(("linux", "win")):
                raise ValueError("Raman is supported on CPU only")
            static_raman.scope(job_type, spec.get("method"), charge, mult,
                               device, spec.get("solvent") or options.get("solvent"),
                               mol.ecp or any(core.values()), mol.natm)
            if (options.get("df") is not False or options.get("freq_method") != "analytic"
                    or options.get("broken_symmetry") or options.get("hess_cache_dir")):
                raise ValueError("Raman requires a fresh analytic conventional RHF Hessian")
            if mol.nao_nr() > static_raman.MAX_AO:
                raise ValueError("Raman is limited to 50 AO functions")
            if raman_solver is not None:
                raman_analytic.backend_scope(pyscf.__version__,int(mol.nao_nr()),int(mol.nelectron),
                                             os.environ.get("MOLVIZ_HESS_CACHE"),solver=raman_solver)
                if options.get("hess_grid") is not None or options.get("allow_cpu_fallback", False) is not False:
                    raise ValueError("Raman CPHF does not accept Hessian grid override or CPU fallback")
        if want_alpha:
            if not sys.platform.startswith(("linux", "win")):
                raise ValueError("polarizability is supported on CPU only")
            alpha_contract = rks_static_alpha if want_rks_alpha else static_alpha
            alpha_contract.scope(job_type, spec.get("method"), charge, mult,
                                 device, spec.get("solvent") or options.get("solvent"),
                                 mol.ecp or any(core.values()), mol.natm)
            if want_rks_alpha:
                # Adapter emits only these known B3LYP options.
                if cpks_solver is None:
                    rks_static_alpha.request_settings(options)
                else:
                    options["grid"] = rks_analytic_alpha.request_settings(options)
                    rks_analytic_alpha.scope(pyscf.__version__,int(mol.nao_nr()),int(mol.nelectron))
            if options.get("df") is not False or options.get("broken_symmetry"):
                raise ValueError("polarizability requires conventional restricted integrals")
            if mol.nao_nr() > static_alpha.MAX_AO:
                raise ValueError("polarizability is limited to 80 AO functions")
            if packed_alpha_solver is not None:
                packed_static_alpha.backend_scope(pyscf.__version__,int(mol.nao_nr()),int(mol.nelectron))
    except ValueError as exc:
        raise JobError(str(exc), "E_USAGE") from exc

    if (job_type in ("ts", "irc") and os.name == "nt"
            and mol.nao_nr() <= 128 and mol.max_memory > 512):
        # PySCF sizes temporary Hessian/J-K buffers from max_memory even
        # for small systems. A smaller buffer budget avoids large native
        # allocation failures on Windows without changing the model.
        mol.max_memory = 512
        warnings.append("Windows TS/IRC temporary buffer budget capped at 512 MB")
    if job_type == "orb" and mult != 1:
        # 同理：轨道 cube 需要明确的一套 alpha/beta 系数，开壳层暂不做
        raise JobError("轨道 / 密度 cube 导出目前只支持闭壳层单重态（mult=1），"
                       "收到 mult=%d；开壳层（alpha/beta 两套轨道）暂不支持，"
                       "请改用 sp / opt / freq" % mult, "E_USAGE")
    nproc = int(spec.get("nproc") or 0)
    if nproc and device != "gpu":
        if nproc > 8:      # 契约 §4：Windows CPU 下 >8 线程实测 malloc 失败
            log("nproc=%d 超过 CPU 上限，压到 8（>8 线程会 malloc 失败）" % nproc)
            nproc = 8
    if nproc:
        pyscf.lib.num_threads(nproc)

    if is_casscf:
        try:
            casscf_sp.scope(job_type, charge, mult, device, spec.get("solvent"),
                            mol.ecp or any(core.values()), spec.get("basis"), mol.natm)
            casscf_sp.settings(options, int(mol.nelectron))
        except ValueError as exc:
            raise JobError(str(exc), "E_USAGE") from None
        kind, xc = "casscf", "CASSCF"
    elif is_sa_casscf:
        try:
            sa_casscf.scope(job_type,charge,mult,device,spec.get("solvent"),
                            mol.ecp or any(core.values()),spec.get("basis"),mol.natm)
            sa_casscf.settings(options,int(mol.nelectron))
        except ValueError as exc:
            raise JobError(str(exc),"E_USAGE") from None
        kind,xc = "sa_casscf",sa_casscf.METHOD
    elif is_eom:
        try:
            eom_ee.scope(job_type, charge, mult, device, spec.get("solvent"),
                            mol.ecp or any(core.values()), spec.get("basis"), mol.natm)
            eom_ee.basis_dimensions(int(mol.nelectron), int(mol.nao_nr()), options[eom_ee.KEY])
            if eom_bond_root is not None:
                eom_bond_derivative.scope(job_type,spec.get("method"),charge,mult,device,
                            spec.get("solvent"),mol.ecp or any(core.values()),spec.get("basis"),
                            [mol.atom_pure_symbol(i) for i in range(mol.natm)])
                if (mol.nelectron!=2 or mol.nao_nr() not in (2,4) or mol.symmetry
                        or any(mol.bas_angular(i)!=0 for i in range(mol.nbas))):
                    raise ValueError("H2 EOM numerical bond derivative allows only the verified s-shell AO space")
                if cart:
                    nao=mol.nao_nr()
                    if not np.array_equal(mol.cart2sph_coeff(normalized="sp"),np.eye(nao)):
                        raise ValueError("H2 s-shell angular representations are not identical")
                    mol=mol.copy()
                    mol.cart=False
                    cart=False
                    if mol.nao_nr()!=nao:
                        raise ValueError("H2 s-shell angular dimensions changed")
        except ValueError as exc:
            raise JobError(str(exc), "E_USAGE") from None
        kind, xc = "eom_ee", "EOM-EE-CCSD"
    elif is_uccsdt_gradient:
        try:
            uccsdt_gradient.scope(sys.platform,job_type,charge,mult,device,spec.get("solvent"),
                mol.ecp or any(core.values()),spec.get("basis"),mol.natm)
            uccsdt_gradient.dims(int(mol.nao_nr()),*(int(n) for n in mol.nelec))
        except (ValueError,TypeError) as exc:
            raise JobError(str(exc),"E_USAGE") from None
        kind,xc="uccsdt_gradient",uccsdt_gradient.METHOD
    elif is_mp2 or is_ccsd:
        kind, xc = _validate_method_name(spec["method"])
    elif job_type == "scan":
        # 扫描的每个点由 scan.py 自己建 mf，这里只取方法标签，别白跑一次 SCF
        kind, xc = method_kind(spec.get("method"))
    else:
        mf, kind, xc = _prepare_method(mol, spec, options)
    solvent_info = spec.get("_solvent_info") if spec.get("solvent") else None
    solvent_eq = _solvent_equilibrium(options, job_type, bool(spec.get("solvent")))
    log("job=%s  %s/%s  atoms=%d nao=%d cart=%s charge=%d mult=%d nproc=%s device=%s"
        % (job_type, str(spec.get("method") or "B3LYP").upper(), spec.get("basis") or "6-31G(d)",
           mol.natm, mol.nao_nr(), cart, charge, mult, nproc or "-", device or "cpu"))

    result = {
        "ok": True,
        "job_type": job_type,
        "device": device or "cpu",
        "energy_label": "%s/%s" % (str(spec.get("method") or "B3LYP").upper(),
                                   spec.get("basis") or "6-31G(d)"),
        "nao": int(mol.nao_nr()),
        "cart": bool(cart),
        "basis": basis,
        "basis_name": entry.name if entry else ("GenECP" if basis == "genecp" else "Gen"),
        "basis_source": "builtin" if entry else "gen",
        "spherical": not cart,
        "ecp": {sym: data if isinstance(data, str) else "GenECP"
                for sym, data in (mol.ecp or {}).items()},
        "ecp_core": {sym: count for sym, count in core.items() if count},

        "method": "hf" if kind == "hf" else xc,
        "natm": int(mol.natm),
        "charge": charge,
        "mult": mult,
        "spin": int(mol.spin),  # 2S, whereas mult is 2S + 1
        "solvent_equilibrium": solvent_eq,
        "solvent_state": _solvent_state(solvent_info, solvent_eq),
        "warnings": warnings,
    }

    if kind == "casscf":
        try:
            evidence, cycles = casscf_sp.solve(mol, options)
            result.update(energy=evidence["energy_hartree"], cycles=cycles,
                          energy_label=casscf_sp.label(options, spec.get("basis") or "6-31G(d)"),
                          method="CASSCF", scf_method="RHF", scf_converged=True,
                          scf_integral_model={"kind": "conventional"}, casscf=evidence)
            casscf_sp.verify(evidence, options, result)
        except ArithmeticError as exc:
            raise JobError(str(exc), "E_NOCONV") from None
        except ValueError as exc:
            raise JobError(str(exc), "E_COMPUTE") from None
    elif kind == "sa_casscf":
        try:
            evidence,cycles = sa_casscf.solve(mol,options)
            result.update(energy=evidence["weighted_objective_hartree"],cycles=cycles,
                          energy_label=sa_casscf.label(options,spec.get("basis") or "6-31G(d)"),
                          method=sa_casscf.METHOD,scf_method="RHF",scf_converged=True,
                          scf_integral_model={"kind":"conventional"},sa_casscf=evidence)
            sa_casscf.verify(evidence,options,result)
            log("SA-CASSCF weighted objective verified for %d ordered singlet roots" % len(evidence["roots"]))
        except ArithmeticError as exc:
            raise JobError(str(exc),"E_NOCONV") from None
        except ValueError as exc:
            raise JobError(str(exc),"E_COMPUTE") from None
    elif kind == "eom_ee":
        try:
            if eom_bond_root is None:
                evidence, cycles = eom_ee.solve(mol, options)
            else:
                requested_bond={**options,eom_bond_derivative.OPTION:eom_bond_root}
                evidence,cycles,bond_proof=eom_bond_derivative.solve(mol,requested_bond)
                result[eom_bond_derivative.FIELD]=eom_bond_derivative.verify(
                    bond_proof,requested_bond,evidence,mol.atom_coords())
                log("Verified H2 EOM numerical energy derivative along bond, not an analytic gradient")
            result.update(energy=evidence["ccsd_ground_energy_hartree"], cycles=cycles,
                          energy_label=eom_ee.label(spec.get("basis") or "6-31G(d)"),
                          method="EOM-EE-CCSD", scf_method="RHF", scf_converged=True,
                          scf_integral_model={"kind": "conventional"}, eom_ee=evidence)
            result["eom_ee"] = eom_ee.verify(evidence, options, result)
            log("EOM-EE-CCSD: %d singlet vertical roots (%s)" %
                (len(evidence["roots"]), "length-gauge oscillator evidence verified"
                 if evidence["oscillator_strengths_computed"] else "no oscillator strengths"))
        except ArithmeticError as exc:
            raise JobError(str(exc), "E_NOCONV") from None
        except ValueError as exc:
            raise JobError(str(exc), "E_COMPUTE") from None
    elif kind == "uccsdt_gradient":
        try:
            evidence=uccsdt_gradient.solve(mol)
            ss=evidence["uhf_spin_square"]
            result.update(energy=evidence["total_hartree"],cycles=evidence["scf_cycles"],
                method=uccsdt_gradient.METHOD,scf_method="UHF",scf_converged=True,
                ccsd_converged=True,scf_integral_model={"kind":"conventional"},
                energy_label=uccsdt_gradient.label(spec["basis"]),spin_square=ss,
                spin_expected=.75,spin_deviation=ss-.75,spin_contaminated=False,
                spin_note="Measured UHF reference determinant, not a spin-pure CC wavefunction.",
                gradient=evidence["gradient"],gradient_method=uccsdt_gradient.GRAD_METHOD,
                gradient_units="hartree/bohr",uccsd_t_gradient=evidence,
                uccsdt_geometry_bohr=mol.atom_coords().tolist())
            uccsdt_gradient.verify(evidence,mol.atom_coords(),int(mol.nelectron),result)
            log("UCCSD(T) Cartesian analytic gradient; triples lambda and orbital response verified")
        except ArithmeticError as exc:
            raise JobError(str(exc),"E_NOCONV") from None
        except (ValueError,TypeError,MemoryError) as exc:
            raise JobError(str(exc),"E_COMPUTE") from None
    elif kind == "ccsd":
        try:
            _ccsd_job(mol, spec, options, result, outdir, expected_ccsdt_ecp)
        except MemoryError as exc:
            raise JobError("Insufficient memory for CCSD", "E_USAGE") from exc
    elif kind == "mp2":
        _mp2_job(mol, spec, options, result, outdir)
    else:
        if job_type in ("sp", "freq") and kind == "dft":
            result["scf_grid"] = int(mf.grids.level)
        if job_type == "sp":
            frozen_rks = center_grid = None
            if want_alpha:
                if want_rks_alpha:
                    if __package__:
                        from molviz.rks_alpha_grid import FrozenGrid
                    else:
                        from rks_alpha_grid import FrozenGrid
                    try:
                        frozen_rks = FrozenGrid(mf, mol, options["grid"])
                        center_grid = frozen_rks.bind(mf)
                        if cpks_solver is not None and len(center_grid.coords)>rks_analytic_alpha.MAX_POINTS:
                            raise ValueError("analytic B3LYP CPKS supports at most 100000 frozen grid points")
                    except ValueError as exc:
                        raise JobError("B3LYP grid refused: %s" % exc, "E_USAGE") from exc
                elif _hf_integral_model(mf) != {"kind": "conventional"}:
                    raise JobError("polarizability requires conventional RHF", "E_USAGE")
                mf.conv_tol = min(mf.conv_tol, static_beta.SCF_TOL if (want_beta or want_full_beta) else static_alpha.SCF_TOL)
                mf.conv_tol_grad = min(static_beta.GRAD_SELECT_TOL if (want_beta or want_full_beta) else 1e-9,
                                       math.sqrt(mf.conv_tol))
            t0 = time.time()
            if expected_pcm is None:
                energy = mf.kernel()
            else:
                try:
                    pcm = pcm_fixed_cavity.solve(mf,mol,expected_pcm)
                except ArithmeticError as exc:
                    raise JobError(str(exc),"E_NOCONV") from None
                except (ValueError, RuntimeError, ImportError, AttributeError, KeyError, TypeError,
                        MemoryError, np.linalg.LinAlgError) as exc:
                    raise JobError("fixed-cavity C-PCM rejected: %s"%exc,"E_COMPUTE") from exc
                result[pcm_fixed_cavity.FIELD] = pcm
                energy = pcm["cpcm_energy_hartree"]
                result["scf_method"] = "RHF"
            seconds = time.time() - t0
            result["energy"] = float(energy)
            result["cycles"] = int(mf.cycles)
            result["scf_converged"] = bool(mf.converged)
            log("SP E=%.12f cycles=%d %.1f s" % (float(energy), int(mf.cycles), seconds))
            if want_alpha:
                if not mf.converged or not np.isfinite(energy):
                    raise JobError("Zero-field polarizability reference did not converge", "E_NOCONV")
                if want_rks_alpha and cpks_solver is not None:
                    try:
                        result["polarizability"] = rks_analytic_alpha.compute(mf,mol,frozen_rks,center_grid)
                        result["scf_method"] = _scf_method_label(mf)
                    except (ValueError, np.linalg.LinAlgError, ImportError, OSError, RuntimeError, MemoryError) as exc:
                        raise JobError("Requested analytic B3LYP CPKS did not complete: %s" % exc,"E_COMPUTE") from exc
                elif want_rks_alpha:
                    result["polarizability"] = _run_static_alpha(
                        mf, mol, frozen_rks=frozen_rks, center_grid=center_grid)
                elif packed_alpha_solver is None:
                    result["polarizability"] = _run_static_alpha(mf, mol)
                else:
                    try:
                        result["polarizability"] = packed_static_alpha.compute(mf,mol)
                        result["scf_method"] = _scf_method_label(mf)
                    except (ValueError, np.linalg.LinAlgError, ImportError, OSError, RuntimeError, MemoryError) as exc:
                        raise JobError("Requested packed RHF alpha did not complete: %s" % exc,"E_COMPUTE") from exc
                if want_full_beta:
                    try:
                        if _scf_method_label(mf)!="RHF":
                            raise ValueError("full static beta native reference was not RHF")
                        if beta_solver is None:
                            result[static_beta_tensor.KEY]=static_beta_tensor.solve(mf,mol,result["polarizability"])
                        else:
                            result[static_beta_tensor.KEY]=analytic_beta.solve(mf,mol)
                        result["scf_method"]="RHF"
                    except (ArithmeticError, ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
                        raise JobError("Full static beta rejected: %s"%exc,"E_NOCONV") from exc
                if want_beta:
                    try:
                        result["hyperpolarizability"] = static_beta.summarize(result["polarizability"])
                    except ValueError as exc:
                        raise JobError("Diagonal first hyperpolarizability rejected: %s" % exc,
                                       "E_NOCONV") from exc
            if mf.converged:
                if device != "gpu" and kind == "hf":
                    actual_integrals = _hf_integral_model(mf)
                    if actual_integrals is not None:
                        result["scf_integral_model"] = actual_integrals
                        log("SCF 积分：" + describe_integral_model(actual_integrals))
                _record_spin(mf, mol, result, warnings)

        elif job_type in ("ts", "irc"):
            _run_reaction(mf, mol, spec, options, result, outdir, result_path)
            result["converged"] = bool(result.get("ok"))
            result["seconds"] = round(time.time() - t_start, 2)
            if result["converged"]:
                _validate_result(result, spec, outdir)
            return result

        elif job_type == "freq":
            _preflight_cpu_frequency_rotor(mol, spec, options, result, kind)
            verification = None
            if split and split.source in options:
                try:
                    if not result_path or os.path.basename(result_path) != "result.json":
                        raise ValueError("linked OPT/FREQ requires the committed-registry worker layout")
                    root, current = split_rhf.generation_layout(os.path.dirname(os.path.dirname(result_path)))
                    if options[split.source]["job_id"] == current.parent.parent.name:
                        raise ValueError("linked OPT/FREQ source and target job IDs must differ")
                    if not __package__:
                        sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
                    from molviz.engine.registry import JobRegistry
                    verification = split_rhf.load_source(root, options[split.source], spec, JobRegistry)
                    if split is split_rhf.B3LYP:
                        mol = split_rhf.b3lyp_link.rebase(mf, spec, verification, split_rhf.same_atoms)
                except (OSError, ValueError, TypeError, KeyError, RuntimeError) as exc:
                    raise JobError("linked OPT/FREQ source refused: %s" % exc, "E_USAGE") from None
            _run_freq(mf, mol, spec, options, result, warnings, outdir=outdir, verified_opt=verification)

        elif job_type == "tdopt":
            _run_tdopt(mol, spec, options, result, outdir)

        elif job_type == "td":
            _run_td(mf, mol, spec, options, result, warnings, expected_relaxed_td_dipole)

        elif job_type == "orb":
            _run_orb(mf, mol, spec, options, result, warnings, outdir)

        elif job_type == "scan":
            _run_scan(mol, spec, options, result, warnings, outdir)

        else:   # opt（可接频率）
            final_mol, opt_state = _run_opt(mf, mol, spec, options, result, warnings, outdir)
            if split and split.opt in options and result.get("opt_converged") is True:
                try:
                    endpoint = opt_state.get("scf")
                    if endpoint is None or opt_state.get("invalid_step") or opt_state.get("bad_scf"):
                        raise ValueError("missing converged endpoint SCF")
                    receipt = split_rhf.native_receipt(endpoint, spec)
                    final = [[final_mol.atom_pure_symbol(i), *row] for i, row in
                             enumerate(final_mol.atom_coords(unit="Angstrom").tolist())]
                    if not split_rhf.same_atoms(final, receipt["atoms_angstrom"]):
                        raise ValueError("last converged SCF does not belong to the OPT endpoint")
                    result[split.opt] = receipt
                    if split is split_rhf.B3LYP:
                        result["scf_method"] = "RKS"
                except (ValueError, TypeError, ArithmeticError, AttributeError, np.linalg.LinAlgError) as exc:
                    raise JobError("linked OPT/FREQ endpoint refused: %s" % exc, "E_COMPUTE") from None
            if _as_bool(options.get("freq"), False):
                if not result.get("opt_converged"):
                    warnings.append("几何优化未收敛，跳过频率计算（非驻点 Hessian 无意义）")
                    log("OPT->FREQ 跳过：优化未收敛")
                else:
                    dm0, source = None, "default"
                    scf_last = opt_state.get("scf")
                    if mol.spin:
                        dm0 = _unrestricted_density(scf_last, final_mol)
                        source = "opt-last"
                    elif scf_last is not None:
                        try:
                            dm0 = scf_last.make_rdm1()
                            source = "opt-last"
                        except Exception as exc:
                            warnings.append("取优化末步密度失败（%s: %s），频率段用默认初猜"
                                            % (type(exc).__name__, exc))
                    else:
                        warnings.append("拿不到优化末步的密度/轨道，频率段用默认初猜")
                    log("OPT->FREQ 接力：终点几何 %d 原子，密度来源=%s" % (final_mol.natm, source))
                    mol2 = final_mol.copy()
                    mf2, _k, _x = _prepare_method(mol2, spec, options, quiet=True)
                    _run_freq(mf2, mol2, spec, options, result, warnings,
                              dm0=dm0, dm_source=source, outdir=outdir,
                              geometry_source="opt_final")
            elif result["scf_converged"] and opt_state.get("scf") is not None:
                # 先补自旋报告再走 _validate_result：否则"优化未收敛"会被
                # "缺少可验收的自旋报告"抢先盖成 E_COMPUTE，错误码就错了。
                _record_spin(opt_state["scf"], final_mol, result, warnings)

    if job_type == "scan":
        # 扫描的"收敛"是每个点都优化+SCF 收敛，不是单点 SCF 那个
        result["converged"] = bool(result.get("scan_converged"))
    else:
        result["converged"] = result.get("scf_converged")   # 兼容旧适配器的别名
    if device == "gpu":
        import cupy
        result["gpu_pool_reserved_bytes"] = cupy.get_default_memory_pool().total_bytes()
    result["seconds"] = round(time.time() - t_start, 2)
    try:
        _validate_result(result, spec, outdir)
    except JobError as exc:
        if kind in ("mp2", "ccsd") and job_type == "opt" and result.get("opt_converged") is False:
            exc.diagnostics = result
        raise
    log("done job=%s %.1f s" % (job_type, result["seconds"]))
    return result


def _write_result(path, data):
    tmp = path + ".part"
    try:
        with open(tmp, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(data, handle, ensure_ascii=False, indent=2, allow_nan=False)
    except (TypeError, ValueError) as exc:
        # 非有限数值（NaN/Inf）不能写进 JSON；写一份明确的失败结果，
        # 否则适配器可能拿不到 result.json，只能报 E_ENGINE_CRASH，丢掉真正原因。
        fallback = {
            "ok": False,
            "error": {"code": "E_INTERNAL",
                      "message": "结果含非有限数值，无法序列化：%s: %s"
                                 % (type(exc).__name__, exc)},
        }
        with open(tmp, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(fallback, handle, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def main(argv):
    _configure_stdout()
    if len(argv) != 3:
        sys.stderr.write("用法: python pyscf_worker.py job.json result.json\n")
        return 2
    job_path, result_path = argv[1], argv[2]
    outdir = os.path.dirname(os.path.abspath(result_path)) or os.getcwd()

    try:
        with open(job_path, "r", encoding="utf-8-sig") as handle:
            spec = json.load(handle)
    except Exception as exc:
        data = {"ok": False, "error": {"code": "E_USAGE",
                                       "message": "读 job.json 失败：%s" % exc,
                                       "detail": traceback.format_exc()}}
        _write_result(result_path, data)
        return 2

    try:
        data = run_job(spec, outdir=outdir, result_path=result_path)
        code = 0 if data.get("ok") else 2
    except Exception as exc:      # 计算失败也要写 result.json，适配器靠它归因
        log("失败：%s: %s" % (type(exc).__name__, exc))
        traceback.print_exc(file=sys.stdout)
        data = {**getattr(exc, "diagnostics", {}), "ok": False, "error": {"code": getattr(exc, "code", "E_COMPUTE"),
                                       "message": str(exc),
                                       "detail": traceback.format_exc()}}
        if (isinstance(spec, dict)
                and str(spec.get("method")).strip().upper() in ("MP2", "RI-MP2")
                and str(spec.get("job_type")).strip().lower() == "opt"):
            data["opt_converged"] = False
        code = 2
    _write_result(result_path, data)
    return code


if __name__ == "__main__":
    sys.exit(main(sys.argv))
