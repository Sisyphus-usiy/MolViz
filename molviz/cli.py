# -*- coding: utf-8 -*-
"""MolViz 命令行接口。

设计目标（和用户约定的）：非交互、可脚本化、可被 AI 调用。

    molviz info   <结构文件>            读结构，报原子/键/分子式/route/氢键
    molviz input  <结构文件> [-o 输出]   勾选项或手写 route，生成 .gjf
    molviz batch  <文件或目录...> [-o 目] 批量生成 .gjf（不跑计算）
    molviz parse  <输出文件>            读 Gaussian .out/.log，报能量/收敛/报错
    molviz render <结构文件> [-o 图]     离屏渲染 PNG
    molviz spectrum <result.json>      从 TD 结果导出 UV-Vis/CD（CSV/SVG/JSON）

全局约定：
  --json    输出机器可读 JSON（ensure_ascii=False）
  --dry-run 只算不写盘（input）
  --force   允许覆盖已存在文件
  退出码    0 成功 / 1 用法或输入错误 / 2 计算异常终止 / 3 未收敛 / 4 拒绝覆盖
"""

import argparse
import json
import math
import os
import signal
import sys
import threading
import time

from . import __version__
from . import gout, inputgen, parsers, report, solvent, spectra
from . import sdk as _sdk
from .plugins import PluginError, PluginRegistry
from .scf_provenance import describe_integral_model

EXIT_OK = 0
EXIT_USAGE = 1
EXIT_FAIL = 2
EXIT_NOCONV = 3
EXIT_EXISTS = 4

_STYLES = _sdk._STYLES

_PROG = "molviz"


#: scan 的内坐标 -> 中文标签与单位
_SCAN_KIND_LABEL = {"bond": "键长", "angle": "键角", "dihedral": "二面角"}
_SCAN_UNIT_TEXT = {"angstrom": "Å", "degree": "度"}


def _scan_lines(extra, root="", job_id=""):
    """scan 结果的摘要行（run 与 job result 共用）；不是扫描就返回空列表。"""
    grid = (extra or {}).get("scan_grid")
    if isinstance(grid, dict) and grid.get("schema") == "molviz.simultaneous-relaxed-bond-angle/1":
        rows = grid["points"]
        lines = ["二维扫描：同时约束键长和键角，%d 个验收点" % len(rows)]
        for row in rows:
            lines.append("  %.5f Å   %.5f°   E=%.10f Ha" %
                         (row["targets"][0], row["targets"][1], row["energy"]))
        lines.append("网格采样最低点：第 %d 点（不代表反应势垒）" % (grid["minimum_index"] + 1))
        if root and job_id:
            lines.append("网格数据：%s" % os.path.normpath(os.path.join(root, job_id, "result.json")))
        return lines
    scan = (extra or {}).get("scan")
    if not isinstance(scan, dict) or not scan.get("points"):
        return []
    kind = str(scan.get("kind") or "bond")
    label = _SCAN_KIND_LABEL.get(kind, kind)
    unit = str(scan.get("unit") or scan.get("value_unit") or "")
    unit_text = _SCAN_UNIT_TEXT.get(unit, unit)
    indices = [int(value) for value in (scan.get("indices") or [])]
    points = [item for item in (scan.get("points") or []) if isinstance(item, dict)]
    optimized = bool(scan.get("optimized"))

    lines = ["扫描：%s %s 共 %d 点（%s%s）"
             % (label, "-".join(str(value) for value in indices), len(points),
                "逐点优化，其余自由度松弛" if optimized else "刚性扫描，只改被扫坐标",
                "" if scan.get("maxsteps") is None
                else "，每点最多 %d 步" % int(scan["maxsteps"]))]
    for index, point in enumerate(points):
        value = point.get("value")
        target = point.get("target")
        energy = point.get("energy")
        text = "  %2d  %8.4f %s" % (index + 1,
                                    float(target if target is not None else value or 0.0),
                                    unit_text)
        if value is not None:
            text += "  实测 %8.4f" % float(value)
        if energy is not None:
            text += "  E=%.10f Ha" % float(energy)
        relative = point.get("relative_kcal")
        if relative is not None:
            text += "  ΔE=%+8.3f kcal/mol" % float(relative)   # 相对曲线最低点
        text += "  " + ("收敛" if point.get("converged") else "未收敛")
        lines.append(text)

    min_index = scan.get("min_index")
    if isinstance(min_index, int) and 0 <= min_index < len(points):
        lowest = points[min_index]
        text = "最低点：第 %d 点  %s=%.4f %s" % (min_index + 1, label,
                                                 float(lowest.get("value") or 0.0), unit_text)
        if lowest.get("energy") is not None:
            text += "  E=%.10f Ha" % float(lowest["energy"])
        lines.append(text)
    barrier = scan.get("barrier_kcal")
    if barrier is not None:
        lines.append("势垒（最高点 - 最低点）：%.3f kcal/mol" % float(barrier))
    failed = [index + 1 for index, point in enumerate(points) if not point.get("converged")]
    if failed:
        lines.append("注意：%d/%d 个点未收敛（%s），曲线不可信"
                     % (len(failed), len(points),
                        "、".join(str(value) for value in failed[:8])
                        + ("…" if len(failed) > 8 else "")))
    seconds = scan.get("seconds")
    if seconds is not None:
        lines.append("扫描耗时：%.1f s" % float(seconds))
    if root and job_id:
        lines.append("曲线数据：%s" % os.path.normpath(
            os.path.join(root, job_id, "result.json")))
    return lines


# ------------------------------------------------------------------ 小工具
def _dump(obj):
    print(json.dumps(obj, ensure_ascii=False, indent=2))


def _fail(msg, code=EXIT_USAGE):
    print("错误：" + msg, file=sys.stderr)
    return code


def _need_file(path):
    if not os.path.isfile(path):
        raise FileNotFoundError(2, "找不到文件", path)


def _guard_out(path, force):
    """返回 True 表示可以写。已存在且没给 --force 就拒绝。"""
    if path and os.path.exists(path) and not force:
        return False
    return True


_header_value = _sdk._header


def _pick(value, table):
    """把用户输入对齐到选项表的键；中文名也认；认不出就原样返回。"""
    if value is None:
        return ""
    v = value.strip()
    low = v.lower()
    for row in table:
        key = row[0]
        if key.lower() == low:
            return key
    for row in table:
        if len(row) > 1 and str(row[1]).lower() == low:
            return row[0]
    return v


def _solvent(value):
    if not value:
        return ""
    v = value.strip()
    low = v.lower()
    for key, cn in inputgen.SOLVENTS:
        if key.lower() == low or cn == v:
            return key
    return v


# ------------------------------------------------------------------ info
def _mp2_lines(data):
    if "mp2_energy" not in data:
        return []
    lines = [
        "RHF 能量：%.10f Ha" % data["scf_energy"],
        "MP2 相关能：%.10f Ha" % data["correlation_energy"],
        "MP2 总能：%.10f Ha" % data["mp2_energy"],
        "冻结核心轨道数：%d（%s）" % (data["n_frozen"], data["frozen_core"]),
    ]
    if data.get("ri"):
        lines.append("RI 辅助基组：" + str(data["auxbasis"]))
        error = data.get("ri_error_hartree")
        lines.append("RI − MP2：%+.8g Ha" % error if error is not None else
                     "RI − MP2：未计算常规 MP2 对照")
    return lines


def _ccsd_lines(data):
    if "ccsd_energy" not in data:
        return []
    lines = [
        "RHF 能量：%.10f Ha" % data["scf_energy"],
        "CCSD 相关能：%.10f Ha" % data["ccsd_correlation_energy"],
        "CCSD 总能：%.10f Ha" % data["ccsd_energy"],
    ]
    controls = data.get("ccsd_stopping_controls")
    if isinstance(controls, dict):
        from .validation import InputError, validate_ccsd_stopping
        try:
            actual = validate_ccsd_stopping(controls, energy_only=True)
        except InputError:
            actual = {}
        if actual:
            lines.append("CCSD 实际停止阈值（非误差界）：能量变化 %.3g Ha；振幅更新范数 %.3g"
                         % (actual["ccsd_energy_tol_hartree"], actual["ccsd_amplitude_tol"]))
    if data.get("ccsd_t"):
        lines.append("CCSD(T) 微扰校正：%+.12g Ha" % data["ccsd_t_correction"])
        lines.append("CCSD(T) 总能：%.10f Ha" % data["total_energy"])
    ecp = data.get("ccsd_t_ecp")
    if isinstance(ecp, dict) and "ccsd_t_fci_difference_hartree" in ecp:
        lines.append("LANL2DZ 有效芯势（球谐，2 个价电子）；无额外全电子相对论修正。")
        lines.append("同哈密顿量单重态 FCI 对照差：%+.3g Ha（不是对实验的误差界）"
                     % ecp["ccsd_t_fci_difference_hartree"])
    lines.append("冻结核心轨道数：%d（%s）" % (data["n_frozen"], data["frozen_core"]))
    if data.get("gradient_method"):
        lines.append("梯度：%s（%s）" % (data["gradient_method"], data["gradient_units"]))
        if data.get("max_grad") is not None:
            lines.append("max_grad = %.10g" % data["max_grad"])
            for i, row in enumerate(data["gradient"], 1):
                lines.append("%3d  %+.10f  %+.10f  %+.10f" % (i, *row))
    if data.get("hessian_kind"):
        lines.append("Hessian：" + data["hessian_kind"])
    return lines


def _print_raman_depolarization(data):
    from .raman_depolarization import SCHEMA

    if not isinstance(data, dict) or data.get("schema") != SCHEMA:
        return
    ratio = data.get("ratio")
    if type(ratio) in (int, float) and 0 <= ratio <= .75:
        print("Raman 退偏振比（入射电场垂直散射平面、90°、各向同性取向）：%.7g" % ratio)
    else:
        reason = {"zero-denominator": "平行通道因子为零，比值未定义。",
                  "below-resolution": "张量信号低于经验数值分辨指标。",
                  "step-sensitive": "改变核位移或电场步长时，比值不稳定。"}.get(data.get("status"))
        if reason:
            print("Raman 退偏振比不发布：" + reason)


def _print_isotope_frequencies(data):
    if isinstance(data,dict) and data.get("schema")=="molviz.rhf-harmonic-isotope-frequency/1":
        print("同一 RHF Hessian 的质量同位素比较（谐波波数 cm⁻¹；没有逐模指认）：")
        for k in ("all_common_isotopes","isotope_variant"):
            row=data.get(k)
            if isinstance(row,dict):
                s=row.get("atom_labels");f=row.get("frequencies_cm1")
                if (isinstance(s,list) and all(isinstance(v,str) for v in s) and isinstance(f,list)
                        and all(type(v) in (int,float) and math.isfinite(v) for v in f)):
                    print("  "+" ".join(s)+"："+", ".join("%.4f"%v for v in f))
        delta=data.get("harmonic_zpe_variant_minus_common_hartree")
        if type(delta) in (int,float) and math.isfinite(delta):
            print("  零点能变化（变体−全常见同位素）：%+.9g Ha"%delta)


def _print_raman_table(data):
    if isinstance(data,dict) and data.get("schema")=="molviz.rhf-static-nonresonant-raman-all-modes/1":
        rows=data.get("modes")
        if isinstance(rows,list) and rows and all(isinstance(r,dict) and
                type(r.get("mode")) is int and type(r.get("frequency_cm1")) in (int,float) and
                type(r.get("activity_a4_amu_inv")) in (int,float) and
                math.isfinite(r["frequency_cm1"]) and math.isfinite(r["activity_a4_amu_inv"]) for r in rows):
            print("静态非共振 Raman 活性（模式 / cm⁻¹ / Å⁴·amu⁻¹；不是实验谱强度）")
            for r in rows:
                print("%3d  %10.3f  %12.6f"%(r["mode"],r["frequency_cm1"],r["activity_a4_amu_inv"]))


def _print_raman(data):
    if not isinstance(data, dict):
        return
    from .static_raman import SCHEMA
    from .raman_analytic import SCHEMAS as CPHF_SCHEMAS
    f, a = data.get("frequency_cm1"), data.get("activity_a4_amu_inv")
    mode = data.get("mode")
    if (data.get("schema") in (SCHEMA,*CPHF_SCHEMAS) and type(mode) is int
            and all(type(x) in (int, float) and 0 <= x < 1e12 for x in (f, a))):
        if data.get("schema") in CPHF_SCHEMAS:
            print("Raman 电子响应：实验性解析 RHF CPHF，四个 Q 点，无位移电场计算")
        print("静态非共振 Raman 模式 %d：%.3f cm^-1，活性 %.8g Å^4/amu（非强度）" % (mode, f, a))


def _print_tda_analytic_gradient(data):
    if isinstance(data,dict) and data.get("schema")=="molviz.rhf-tda-first-singlet-cartesian-gradient/1":
        block=data.get("excited_total")
        rows=block.get("gradient_hartree_per_bohr") if isinstance(block,dict) else None
        if isinstance(rows,list) and rows and all(isinstance(r,list) and len(r)==3 and
                all(type(x) in (int,float) and math.isfinite(x) for x in r) for r in rows):
            print("第一单重态 RHF–TDA 固定几何总能量解析梯度（Ha/bohr；力为负梯度）：")
            for i,row in enumerate(rows,1):
                print("%3d  %+.9f  %+.9f  %+.9f"%(i,*row))


def _print_relaxed_tda_dipole(data):
    if isinstance(data,dict) and data.get("schema")=="molviz.rhf-tda-relaxed-permanent-dipole/1":
        row=data.get("relaxed_tda")
        vec=row.get("total_debye") if isinstance(row,dict) else None
        if isinstance(vec,list) and len(vec)==3 and all(type(x) in (int,float) and math.isfinite(x) for x in vec):
            print("第一单重态 RHF–TDA 弛豫永久偶极（Debye；固定核，非跃迁偶极）："
                  + "  ".join("%+.8f"%x for x in vec))


def _print_vertical_emission(data):
    if not isinstance(data, dict) or data.get("geometry_source") != "tdopt_final":
        return
    from .td_emission import SCHEMA
    if data.get("schema") != SCHEMA:
        return
    ev, nm = data.get("transition_energy_ev"), data.get("vacuum_wavelength_nm")
    if any(type(v) not in (int, float) or not 0 < v < 1e9 for v in (ev, nm)):
        return
    if "endpoint_minimum_status" in data:
        from .tdopt_curvature import STATUS
        if data["endpoint_minimum_status"] == STATUS:
            print("垂直发射线（优化终点 → S0）：%.6f eV，%.3f nm" % (ev, nm))
            print("投影内坐标曲率数值检验为正；不是严格极小值证明、荧光谱、强度或寿命。")
            return
        if data["endpoint_minimum_status"] != "not_checked":
            return
        print("垂直发射线（激发态优化终点 → S0）：%.6f eV，%.3f nm" % (ev, nm))
        print("仅为该几何的电子跃迁，未验证为极小值，不能据此认定弛豫荧光或发射谱。")
        return
    print("垂直发射线（激发态优化几何 → S0，非光谱）：%.6f eV，%.3f nm" % (ev, nm))


def _print_tdopt_endpoint_harmonic(extra):
    from .tdopt_harmonic import CHECK, FIELD, SCHEMA
    row = extra.get(FIELD)
    if CHECK not in ((extra.get("acceptance") or {}).get("checks") or ()) or not isinstance(row, dict) or row.get("schema") != SCHEMA:
        return
    f = row.get("frequencies_cm1")
    z = row.get("excited_state_harmonic_zpe_hartree")
    if not isinstance(f, list) or not f or any(type(w) not in (int, float) or not 0 < w < 1e8 for w in f) or type(z) not in (int,float) or not 0 < z < 1e4:
        return
    print("激发态终点谐振（cm⁻¹）：" + "、".join("%.4f" % w for w in f))
    from . import tdopt_harmonic_00 as h00
    z00 = extra.get(h00.FIELD)
    if h00.CHECK in extra["acceptance"]["checks"] and isinstance(z00,dict) and z00.get("schema")==h00.SCHEMA:
        print("该激发态的谐振零点能：%.10f Ha。" % z)
        print("绝热谐近似 0–0：%.8f eV（%.4f cm⁻¹）；不是垂直线或荧光谱。" %
              (z00["harmonic_00_ev"], z00["harmonic_00_cm1"]))
        from . import tdopt_fc_progression as fc
        rows = extra.get(fc.FIELD)
        if fc.CHECK in extra["acceptance"]["checks"] and isinstance(rows,dict) and rows.get("schema")==fc.SCHEMA:
            print("双原子一维谐近似 Franck–Condon：%d 条线；表中相对光子率仅在所列通道归一化。" %
                  len(rows["lines"]))
        from . import tdopt_polyatomic_fc as poly_fc
        linked=extra.get(poly_fc.FIELD)
        if (poly_fc.CHECK in extra["acceptance"]["checks"] and isinstance(linked,dict)
                and linked.get("schema")==poly_fc.SCHEMA):
            print("双端点联算 Franck–Condon：发射 %d 条、吸收 %d 条；共切面 0–0 %.8f eV。" % (
                len(linked["emission"]["sticks"]),len(linked["absorption"]["sticks"]),
                linked["common_chart_harmonic_0_0_eV"]))
            print("仅为谐近似 Condon 离散线；--json 可查看截断账本和各线数值。")
    else:
        print("该激发态的谐振零点能：%.10f Ha；未计算 0–0 跃迁或光谱。" % z)


def _print_beta(data):
    from .static_beta import AXES, SCHEMA

    if not isinstance(data, dict) or data.get("schema") != SCHEMA:
        return
    components = data.get("components")
    if not isinstance(components, dict):
        return
    for axis in AXES:
        item = components.get(axis)
        if not isinstance(item, dict):
            continue
        value = item.get("value_au")
        if type(value) in (int, float) and math.isfinite(value):
            print("静态第一超极化率 β_%s：%.8g a.u." % (axis, value))
        elif item.get("status") == "below-resolution":
            print("静态第一超极化率 β_%s：低于数值分辨指标（不宣称严格为零）" % axis)


def _print_fixed_cpcm(data):
    if (isinstance(data,dict) and data.get("schema")=="molviz.rhf-cpcm-fixed-cavity/1"
            and type(data.get("delta_electrostatic_solvation_hartree")) in (int,float)
            and math.isfinite(data["delta_electrostatic_solvation_hartree"])):
        print("固定空腔 C-PCM：相对同几何真空总能变化 %+.9f Ha（静电模型，不是溶剂化自由能）"
              % data["delta_electrostatic_solvation_hartree"])


def _print_full_beta(data):
    from .static_beta_tensor import SCHEMA,LEGACY_SCHEMA
    from .analytic_beta import SCHEMA as ANALYTIC_SCHEMA
    if isinstance(data,dict) and data.get("schema") in (SCHEMA,LEGACY_SCHEMA,ANALYTIC_SCHEMA):
        print("静态电子一阶超极化率（固定核 / a.u.）：")
        for name,item in data.get("components",{}).items():
            v=item.get("value_au")
            if v is None:
                print(f"  β{name}：低于数值分辨率")
            else:
                print(f"  β{name} = {v:+.8f}")


def _print_alpha(data):
    if isinstance(data, dict) and "mean_au" in data and "tensor_au" in data:
        if data.get("solver")=="analytic-cphf-packed-wide-v1":
            print("方法：实验性压缩积分 RHF CPHF；无位移电场 SCF，未做有限场斜率检查")
        elif data.get("solver")=="analytic-cpks-b3lyp-v1":
            print("方法：实验性固定网格 B3LYP CPKS；无位移电场 SCF，未做有限场斜率检查")
        print("静态电子偶极极化率（固定核 / a.u.）：平均 %.8f" % data["mean_au"])
        for row in data["tensor_au"]:
            print("  " + "  ".join("%.8f" % value for value in row))


def _print_result_warnings(data):
    messages = data.get("warnings")
    if isinstance(messages, list):
        for message in messages:
            if isinstance(message, str) and message.strip():
                print("警告：" + message.strip(), file=sys.stderr)


def cmd_info(args):
    _need_file(args.file)
    if args.file.lower().endswith(".json"):
        from .engine.pyscf import CCSD_RESULT_FIELDS, MP2_RESULT_FIELDS
        with open(args.file, encoding="utf-8-sig") as handle:
            data = json.load(handle)
        if not isinstance(data, dict):
            return _fail("计算结果 JSON 顶层必须是对象")
        extra = data.get("extra")
        markers = {"mp2_energy", "ccsd_energy"}
        source = extra if isinstance(extra, dict) and markers.intersection(extra) else data
        if "ccsd_energy" in source:
            fields, lines = CCSD_RESULT_FIELDS, _ccsd_lines
        elif "mp2_energy" in source:
            fields, lines = MP2_RESULT_FIELDS, _mp2_lines
        else:
            return _fail("JSON 文件里没有 MP2 或 CCSD 结果")
        summary = {key: source[key] for key in fields if key in source}
        for key in ("warnings", "krylov_diagnostics"):
            if key in source:
                summary[key] = source[key]
        summary["energy_unit"] = data.get("energy_unit", "Ha")
        if args.json:
            _dump(summary)
        else:
            for line in lines(summary):
                print(line)
            _print_result_warnings(summary)
        return EXIT_OK
    mol = _read_structure(args)
    data = _sdk._describe(args.file, mol, atoms=args.atoms)
    hb_count = data["hbonds"]
    scrf = data["solvent"]

    if args.json:
        _dump(data)
        return EXIT_OK

    print("文件      : " + args.file)
    print("格式      : " + str(mol.fmt))
    print("原子      : %d" % mol.n_atoms())
    print("化学键    : %d%s" % (len(mol.bonds),
                                "（来自文件连接表）" if data["bonds_from_file"] else "（按距离推断）"))
    print("分子式    : " + mol.formula())
    print("电荷/自旋 : %s / %s" % (mol.charge, mol.mult))
    print("氢键      : %d 条（O–H···O 判据）" % hb_count)
    if mol.title:
        print("标题      : " + mol.title)
    if mol.route:
        print("route     : " + mol.route)
    print("溶剂      : " + solvent.describe(scrf))
    for line in (mol.header or []):
        print("头        : " + line)
    return EXIT_OK


# ------------------------------------------------------------------ input
def cmd_input(args):
    _need_file(args.file)
    mol = _read_structure(args)
    data = _sdk._build(
        mol, route=args.route, task=_pick(args.task, inputgen.TASKS),
        method=_pick(args.method, inputgen.METHODS), basis=_pick(args.basis, inputgen.BASES),
        solvent=_solvent(args.solvent) if not args.route else "",
        solvent_model=args.solvent_model, switches=args.switch, extra=args.extra or "",
        mem=args.mem, nproc=args.nproc)
    route, text, mem, nproc = (data[key] for key in ("route", "text", "mem", "nproc"))
    lines = text.count("\n")

    out = os.path.abspath(args.output) if args.output else None

    if args.dry_run:
        if args.json:
            _dump({"ok": True, "dry_run": True, "route": route,
                   "mem": str(mem), "nproc": str(nproc),
                   "out": out, "lines": lines})
        else:
            print("route     : " + route)
            print("%Mem      : " + str(mem))
            print("%NProc    : " + str(nproc))
            print("将写入    : " + (out or "（标准输出）"))
            print("行数      : %d（--dry-run，未写盘）" % lines)
        return EXIT_OK

    if out is None:
        if args.json:
            _dump({"ok": True, "route": route, "out": None, "lines": lines, "gjf": text})
        else:
            sys.stdout.write(text)
        return EXIT_OK

    if not _guard_out(out, args.force):
        return _fail("文件已存在，加 --force 才覆盖：%s" % out, EXIT_EXISTS)

    with open(out, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)

    if args.json:
        _dump({"ok": True, "route": route, "mem": str(mem), "nproc": str(nproc),
               "out": out, "lines": lines})
    else:
        print("已写入    : " + out)
        print("route     : " + route)
        print("行数      : %d" % lines)
    return EXIT_OK

# ------------------------------------------------------------------ batch
_BATCH_EXTS = (".gjf", ".com", ".inp", ".xyz", ".pdb", ".mol", ".sdf")


def _expand_batch_inputs(paths):
    """展开目录；返回结构文件列表（保持给定顺序）。"""
    files = []
    seen = set()
    for raw in paths:
        if os.path.isdir(raw):
            names = sorted(os.listdir(raw))
            for name in names:
                path = os.path.join(raw, name)
                if (os.path.isfile(path)
                        and os.path.splitext(name)[1].lower() in _BATCH_EXTS):
                    key = os.path.normcase(os.path.abspath(path))
                    if key not in seen:
                        seen.add(key)
                        files.append(path)
        elif os.path.isfile(raw):
            key = os.path.normcase(os.path.abspath(raw))
            if key not in seen:
                seen.add(key)
                files.append(raw)
        else:
            raise FileNotFoundError(2, "找不到文件或目录", raw)
    return files


def _batch_out_path(src, out_dir, used):
    """给源文件挑一个不覆盖自己的输出名；同目录同名时加 _new。"""
    stem = os.path.splitext(os.path.basename(src))[0]
    name = stem + ".gjf"
    out = os.path.join(out_dir, name)
    if os.path.normcase(os.path.abspath(out)) == os.path.normcase(os.path.abspath(src)):
        name = stem + "_new.gjf"
        out = os.path.join(out_dir, name)
    n = 2
    while os.path.normcase(os.path.abspath(out)) in used:
        name = "%s_%d.gjf" % (stem, n)
        out = os.path.join(out_dir, name)
        n += 1
    used.add(os.path.normcase(os.path.abspath(out)))
    return os.path.abspath(out)


def cmd_batch(args):
    """批量把结构文件转成 Gaussian 输入。不跑计算，只写 .gjf。"""
    try:
        files = _expand_batch_inputs(args.files)
    except FileNotFoundError as exc:
        return _fail("找不到：%s" % (exc.filename or exc))

    if not files:
        return _fail("没有找到可处理的结构文件（%s）" % ", ".join(_BATCH_EXTS))

    if args.route:
        route = args.route.strip()
    else:
        task = _pick(args.task, inputgen.TASKS)
        method = _pick(args.method, inputgen.METHODS)
        basis = _pick(args.basis, inputgen.BASES)
        switches = []
        for s in (args.switch or []):
            key = s.strip().lower()
            if key not in inputgen._SWITCH_FRAG:
                valid = ", ".join(k for k, _f, _d in inputgen.SWITCHES)
                return _fail("不认识的开关 %r；可选：%s" % (s, valid))
            switches.append(key)
        route = inputgen.build_route(
            task=task, method=method, basis=basis,
            solvent=_solvent(args.solvent),
            solvent_model=args.solvent_model,
            switches=switches, extra=args.extra or "")

    out_dir = os.path.abspath(args.out_dir or "batch_inputs")
    used = set()
    entries = []
    n_written = n_exists = n_failed = 0

    for src in files:
        entry = {"source": os.path.abspath(src), "out": None,
                 "status": "", "lines": None}
        try:
            mol = parsers.read(src)
            mem = args.mem or _header_value(mol, "Mem", "2GB")
            nproc = args.nproc or _header_value(mol, "NProcShared", "8")
            out = _batch_out_path(src, out_dir, used)
            chk = os.path.splitext(out)[0] + ".chk" if args.chk else None
            text = inputgen.compose_gjf(mol, route, mem=str(mem),
                                        nproc=str(nproc), chk=chk)
            entry.update(out=out, chk=chk, lines=text.count("\n"),
                         atoms=mol.n_atoms(), formula=mol.formula(),
                         mem=str(mem), nproc=str(nproc))
        except Exception as exc:
            entry["status"] = "failed"
            entry["error"] = "%s: %s" % (type(exc).__name__, exc)
            n_failed += 1
            entries.append(entry)
            continue

        if args.dry_run:
            entry["status"] = "exists" if os.path.exists(out) else "planned"
            entries.append(entry)
            continue

        if os.path.exists(out) and not args.force:
            entry["status"] = "exists"
            n_exists += 1
            entries.append(entry)
            continue

        try:
            os.makedirs(os.path.dirname(out), exist_ok=True)
            tmp = out + ".tmp"
            with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
                fh.write(text)
            os.replace(tmp, out)
            entry["status"] = "written"
            n_written += 1
        except OSError as exc:
            entry["status"] = "failed"
            entry["error"] = "%s: %s" % (type(exc).__name__, exc)
            n_failed += 1
        entries.append(entry)

    ok = (n_failed == 0) and (args.dry_run or n_exists == 0)
    if args.json:
        _dump({"ok": ok, "dry_run": bool(args.dry_run), "route": route,
               "out_dir": out_dir, "count": len(files), "written": n_written,
               "exists": n_exists, "failed": n_failed, "files": entries})
    else:
        print("route     : " + route)
        print("输出目录  : " + out_dir)
        print("处理      : %d 个文件" % len(files))
        for entry in entries:
            status = entry["status"]
            if status == "written":
                print("  [写入] %s -> %s" % (entry["source"], entry["out"]))
            elif status == "planned":
                print("  [将写入] %s -> %s（--dry-run，未写盘）" % (entry["source"], entry["out"]))
            elif status == "exists":
                print("  [跳过] %s -> %s（已存在；加 --force 覆盖）"
                      % (entry["source"], entry["out"]))
            else:
                print("  [失败] %s：%s" % (entry["source"], entry.get("error") or "未知错误"))
        print("结果      : 写入 %d，跳过 %d，失败 %d%s"
              % (n_written, n_exists, n_failed, "（--dry-run）" if args.dry_run else ""))

    if n_failed:
        return EXIT_USAGE
    if n_exists:
        return EXIT_EXISTS
    return EXIT_OK


# ------------------------------------------------------------------ parse
def cmd_parse(args):
    _need_file(args.file)
    info = _sdk._parse(args.file)
    scrf = info["solvent"]
    code = info["exit_code"]

    if args.json:
        _dump(info)
    else:
        print(gout.summary(info))
        print("溶剂      : " + solvent.describe(scrf))
        print("退出码    : %d（0 正常 / 2 异常终止 / 3 未收敛）" % code)
    return code


# ------------------------------------------------------------------ render
def cmd_render(args):
    _need_file(args.file)
    w, h = args.width, args.height
    mol = _read_structure(args)
    mode = args.label_mode or ("elem" if args.labels else "none")
    out = args.output or (os.path.splitext(os.path.abspath(args.file))[0] + ".png")
    data = _sdk._render(mol, out, w, h, args.style, ss=args.ss, mode=mode, force=args.force)
    out = data["out"]
    if mode != "none":
        # 离屏光栅器只管圆和线，不带字体：标签是 GUI 画布上单独画的
        sys.stderr.write("注意：导出的 PNG 不含原子标签（标签只在 GUI 里显示）\n")
    if args.json:
        _dump(data)
    else:
        print("已渲染    : " + out)
        print("尺寸      : %d×%d（超采样 %dx，%d 个绘制指令）" % (w, h, args.ss and 2 ** args.ss or 1, data["ops"]))
    return EXIT_OK


# ------------------------------------------------------------------ report
def cmd_report(args):
    _need_file(args.file)
    mol = parsers.read(args.file)
    out = args.output or (os.path.splitext(os.path.abspath(args.file))[0] + "_report.html")
    out = os.path.abspath(out)
    if not _guard_out(out, args.force):
        return _fail("文件已存在，加 --force 才覆盖：%s" % out, EXIT_EXISTS)

    if args.dry_run:
        if args.json:
            _dump({"ok": True, "dry_run": True, "out": out, "result": args.job or None})
        else:
            print("将生成    : " + out)
            print("结果来源  : " + (args.job or "无（只出结构与 route）"))
        return EXIT_OK

    started = time.perf_counter()
    summary = {}
    path = report.write_report(mol, out, args.job, title=args.title, _summary=summary)
    elapsed = time.perf_counter() - started
    size = os.path.getsize(path)
    if args.json:
        _dump({"ok": True, "out": path, "bytes": size, "seconds": round(elapsed, 3),
               "result": args.job or None,
               "title": (summary["title"] if summary.get("diagnostic_only")
                         else args.title or (mol.title or "")),
               "has_result": args.job is not None,
               **({"diagnostic_only": True} if summary.get("diagnostic_only") else {})})
        return EXIT_OK
    print("已生成报告: " + path)
    print("大小      : %.1f KB（%.2f 秒）" % (size / 1024.0, elapsed))
    print("内容      : 结构图 + 分子信息 + 计算级别" +
          (" + 能量/频率/红外/热力学/激发态" if args.job is not None else "（未提供结果）"))
    return EXIT_OK


# ------------------------------------------------------------------ spectrum
def _spectrum_result(path):
    """读 result.json，返回 (data, excitations)；目录则找里面的 result.json。"""
    if os.path.isdir(path):
        path = os.path.join(path, "result.json")
    _need_file(path)
    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        raise ValueError("result.json 顶层必须是对象")
    excitations = data.get("excitations")
    if excitations is None:
        nested = data.get("result")
        if isinstance(nested, dict):
            excitations = nested.get("excitations")
    if not excitations:
        raise ValueError("result.json 里没有 excitations（不是 TD 结果？）")
    return data, excitations


def _spectrum_window(text, excitations):
    if text is None or str(text).strip().lower() in ("", "auto"):
        return spectra.auto_range(excitations, padding_ev=1.0)
    parts = str(text).replace(",", " ").split()
    if len(parts) != 2:
        raise ValueError("--range 需要 auto 或 'lo,hi'（单位 eV）")
    low, high = float(parts[0]), float(parts[1])
    if not (0.0 < low < high):
        raise ValueError("--range 需要 0 < lo < hi")
    return low, high


def _spectrum_payload(view, source):
    return {
        "ok": True,
        "source": source,
        "kind": view["kind"],
        "broadening": view["broadening"],
        "sigma_ev": view["sigma_ev"],
        "range_ev": list(view["range_ev"]),
        "points": view["points"],
        "nstates": view["nstates"],
        "integral": view["integral"],
        "total_strength": view["total_strength"],
        "n_peaks": len(view["peaks"]),
        "peaks": view["peaks"],
        "x": [round(float(value), 6) for value in view["x"]],
        "y": [round(float(value), 8) for value in view["y"]],
    }


def cmd_spectrum(args):
    try:
        data, excitations = _spectrum_result(args.file)
        window = _spectrum_window(args.range, excitations)
        if args.kind == "cd":
            view = spectra.cd(excitations, broadening=args.broadening,
                              sigma_ev=args.sigma, range_ev=window,
                              points=args.points, min_intensity=args.min_intensity)
        else:
            view = spectra.uv_vis(excitations, broadening=args.broadening,
                                  sigma_ev=args.sigma, range_ev=window,
                                  points=args.points, min_intensity=args.min_intensity)
    except ValueError as exc:
        return _fail(str(exc), EXIT_USAGE)
    out = os.path.abspath(args.output) if args.output else None
    if out and not _guard_out(out, args.force):
        return _fail("文件已存在，加 --force 才覆盖：%s" % out, EXIT_EXISTS)
    fmt = args.format
    if not fmt:
        suffix = os.path.splitext(out or "")[1].lower()
        fmt = {".csv": "csv", ".svg": "svg", ".json": "json"}.get(suffix, "svg")
    payload = _spectrum_payload(view, os.path.abspath(args.file))
    text = None
    try:
        if fmt == "csv":
            text = None
            if out:
                spectra.spectrum_to_csv(out, view)
            else:
                text = spectra.spectrum_csv_text(view)
        elif fmt == "svg":
            if out:
                spectra.spectrum_to_svg(out, view, theme=args.theme,
                                        title=args.title)
            else:
                text = spectra.spectrum_svg_text(view, theme=args.theme,
                                                 title=args.title)
        else:
            text = json.dumps(payload, ensure_ascii=False, indent=2)
            if out:
                with open(out, "w", encoding="utf-8", newline="\n") as fh:
                    fh.write(text + "\n")
                text = None
    except ValueError as exc:
        return _fail(str(exc), EXIT_USAGE)
    if text is not None and not (args.json and fmt != "json"):
        sys.stdout.write(text)
        if not text.endswith("\n"):
            sys.stdout.write("\n")
    summary = {key: payload[key] for key in ("ok", "source", "kind", "broadening",
                                             "sigma_ev", "range_ev", "points",
                                             "nstates", "integral",
                                             "total_strength", "n_peaks")}
    if out:
        summary["out"] = out
        summary["format"] = fmt
    if fmt == "json":
        if out:
            _dump(summary)
    elif args.json:
        _dump(summary)
    elif out:
        print("已写入    : " + out)
        print("光谱      : %s（%s, σ=%.3g eV）"
              % ("UV-Vis" if args.kind == "uv-vis" else "CD",
                 args.broadening, view["sigma_ev"]))
        print("能量窗口  : %.2f–%.2f eV（%d 点，%d 个激发态）"
              % (view["range_ev"][0], view["range_ev"][1], view["points"],
                 view["nstates"]))
        print("峰        : %d 个" % len(view["peaks"]))
    return EXIT_OK


# ------------------------------------------------------------------ 连接层
def _jobs_root(args):
    root = getattr(args, "jobs_root", None) or os.environ.get("MOLVIZ_JOBS")
    return os.path.abspath(os.path.expanduser(root or "molviz_jobs"))


def _make_registry(args, with_engines=True):
    from .engine import registry as engine_registry
    root = _jobs_root(args)
    if not with_engines:
        return engine_registry.JobRegistry(root)
    config = {}
    exe = getattr(args, "engine_exe", None)
    if exe:
        config["executable"] = exe
    pyscf_config = {}
    py = getattr(args, "pyscf_python", None)
    if py:
        pyscf_config["python"] = py
    registry = engine_registry.new_registry(root, gaussian_config=config,
                                            pyscf_config=pyscf_config)
    if getattr(args, "plugin_registry", None):
        args.plugin_registry.install_engines(registry)
    return registry


def _pct(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "  ?"
    if number < 0:
        return "  ?"
    return "%3d%%" % int(round(number * 100))


def _scan_jobs(root):
    from .engine.registry import list_persisted_jobs
    return list_persisted_jobs(root)


def _job_line(job):
    return "%-22s %-10s %5s  %-4s  %s" % (
        job.get("job_id", "?"), job.get("state", "?"), _pct(job.get("progress")),
        job.get("job_type", ""), job.get("message", ""))


def cmd_gpu_doctor(args):
    from .gpu import gpu_status

    status = gpu_status()
    if args.json:
        _dump(status)
    elif status["available"]:
        print("GPU 可用 · %s · gpu4pyscf %s · CuPy %s" %
              (status["device_name"], status["gpu4pyscf_version"], status["cupy_version"]))
        print("CUDA Driver API %s，空闲 %.2f / %.2f GiB" %
              (status["cuda_driver"], status["memory_free"] / 2**30,
               status["memory_total"] / 2**30))
    else:
        print("GPU 不可用：" + str(status["reason"]))
    return EXIT_OK if status["available"] else EXIT_FAIL


def _submit_foreground(registry, task, timeout, on_progress):
    """Cancel only a job submitted here; wait for its actual terminal publication."""
    interrupted = False
    reason = None

    def request_interrupt(signum, frame):
        # Never re-enter registry locks or interrupt Thread.join from a signal handler.
        nonlocal interrupted
        interrupted = True

    capture = (threading.current_thread() is threading.main_thread()
               and signal.getsignal(signal.SIGINT) == signal.default_int_handler)
    if capture:
        previous = signal.signal(signal.SIGINT, request_interrupt)
    try:
        registry.submit(task, wait=False, on_progress=on_progress)
        deadline = None if timeout is None else time.monotonic() + timeout
        while True:
            remaining = None if deadline is None else deadline - time.monotonic()
            if interrupted or (remaining is not None and remaining <= 0):
                reason = "interrupt" if interrupted else "timeout"
                registry.cancel(task.id)
                break
            if registry.join_local(task.id, .05 if remaining is None else min(.05, remaining)):
                break
        # A cancellation request is not a terminal result. The worker may even
        # have completed normally during the race. Never synthesize its state.
        return registry.wait(task.id), reason
    finally:
        if capture:
            signal.signal(signal.SIGINT, previous)


def cmd_aimd(args):
    from . import aimd
    try:
        result = aimd.run(args.input, pyscf_python=args.pyscf_python, timeout=args.timeout)
    except aimd.AIMDError as exc:
        exit_code = EXIT_USAGE if exc.code in ("E_USAGE", "E_INPUT", "E_ENGINE_MISSING") else EXIT_FAIL
        if args.json:
            _dump({"ok": False, "error": {"code": exc.code, "message": str(exc)}})
            return exit_code
        return _fail("%s: %s" % (exc.code, exc), exit_code)
    if args.json:
        _dump(result)
    else:
        frames = result["frames"]
        print("RHF Born–Oppenheimer NVE / 速度 Verlet（无恒温）：%d 步，%.6f fs"
              % (len(frames)-1, frames[-1]["time_fs"]))
        if "fixed_point_charges" in result["request"]:
            print("固定点电荷静电外场；仅积分量子核，外部点电荷不移动。")
        print("最大总能量偏差：%.8g Ha" % result["maximum_abs_energy_change_hartree"])
        print("用 --json 读取每一帧的坐标、速度和力。")
    return EXIT_OK



def cmd_aimd_restart(args):
    from . import aimd, aimd_restart
    try:
        d=aimd_restart.run(args.previous,expected_sha256=args.expected_sha256,steps=args.steps,
                           pyscf_python=args.pyscf_python,timeout=args.timeout)
    except aimd.AIMDError as e:
        if args.json:
            _dump({"ok":False,"error":{"code":e.code,"message":str(e)}})
        else:
            print(f"{e.code}: {e}",file=sys.stderr)
        return {"E_USAGE":1,"E_INPUT":1,"E_ENGINE_MISSING":2,"E_NOCONV":3}.get(e.code,4)
    if args.json:
        _dump(d)
    else:
        frames=d["trajectory"]["frames"]
        print("RHF NVE 续算 %d 步，总计 %d 步 / %.6f fs。"
              % (d["steps_added"],frames[-1]["step"],frames[-1]["time_fs"]))
        print("用 --json 输出完整且可继续续算的轨迹。")
    return EXIT_OK


def cmd_casscf_gradient(args):
    from . import casscf_gradient as C
    try:
        d=C.run(args.input,pyscf_python=args.pyscf_python,timeout=args.timeout)
    except C.Error as e:
        if args.json:
            _dump({"ok":False,"error":{"code":e.code,"message":str(e)}})
        else:
            print(f"{e.code}: {e}",file=sys.stderr)
        return {"E_USAGE":1,"E_INPUT":1,"E_ENGINE_MISSING":2,"E_NOCONV":3}.get(e.code,4)
    if args.json:
        _dump(d)
    else:
        print("固定构型、轨道优化单重态 CASSCF 解析笛卡尔梯度（Ha/bohr）；力 = 负梯度：")
        print("CASSCF 总能 %.12f Ha" % d["summary"]["energy_hartree"])
        for atom,row in zip(d["request"]["atoms"],d["summary"]["gradient_hartree_per_bohr"]):
            print("%3s  %+.10f  %+.10f  %+.10f" % (atom["symbol"],*row))
    return 0


def cmd_casscf4_gradient(args):
    from . import casscf_gradient as C
    try:
        d=C.run4(args.input,pyscf_python=args.pyscf_python,timeout=args.timeout)
    except C.Error as e:
        if args.json:
            _dump({"ok":False,"error":{"code":e.code,"message":str(e)}})
        else:
            print(f"{e.code}: {e}",file=sys.stderr)
        return {"E_USAGE":1,"E_INPUT":1,"E_ENGINE_MISSING":2,"E_NOCONV":3}.get(e.code,4)
    if args.json:
        _dump(d)
    else:
        print("固定构型四活性电子单重态 CASSCF 解析笛卡尔梯度（Ha/bohr）；力 = 负梯度：")
        print("CASSCF 总能 %.12f Ha" % d["summary"]["energy_hartree"])
        for atom,row in zip(d["request"]["atoms"],d["summary"]["gradient_hartree_per_bohr"]):
            print("%3s  %+.10f  %+.10f  %+.10f" % (atom["symbol"],*row))
    return 0


def cmd_polyatomic_harmonic_fc(args):
    from . import polyatomic_harmonic_fc as FC
    try:
        data = FC.run(args.input, max_quanta=args.max_quanta)
    except FC.Error as exc:
        status = EXIT_NOCONV if exc.code == "E_NOCONV" else EXIT_USAGE
        if args.json:
            _dump({"ok": False, "error": {"code": exc.code, "message": str(exc)}})
            return status
        return _fail("%s: %s" % (exc.code, exc), status)
    if args.json:
        _dump(data)
    else:
        print("多原子谐近似 Franck–Condon 线列（用户提供端点；非完整光谱）")
        print("共同切空间近似：将激发态笛卡尔 Hessian 投影到基态线性振动子空间；不验证输入端点驻定性。")
        print("0–0：%.8f eV；报告开放通道的 Franck–Condon 权重合计 %.8g" %
              (data["harmonic_00_ev"], data["franck_condon_probability_ledger"]["reported_open"]))
        for row in data["sticks"]:
            print("%12.4f cm^-1  FC=%.8g  相对光子率=%.8g" %
                  (row["photon_wavenumber_cm1"], row["franck_condon_factor"],
                   row["relative_photon_rate_within_reported_open_channels"]))
    return EXIT_OK


def cmd_sa_casscf_gradient(args):
    from . import sa_casscf_gradient as S
    try:
        d=S.run(args.input,pyscf_python=args.pyscf_python,timeout=args.timeout)
    except S.Error as e:
        if args.json:
            _dump({"ok":False,"error":{"code":e.code,"message":str(e)}})
        else:
            print(f"{e.code}: {e}",file=sys.stderr)
        return {"E_USAGE":1,"E_INPUT":1,"E_ENGINE_MISSING":2,"E_NOCONV":3}.get(e.code,4)
    if args.json:
        _dump(d)
    else:
        p=d["summary"]
        print("固定构型 SA-CASSCF 加权总能解析梯度（Ha/bohr，不是单个态的梯度）：")
        print("加权总能 %.12f Ha" % p["weighted_objective_hartree"])
        for a,row in zip(d["request"]["atoms"],p["weighted_gradient_hartree_per_bohr"]):
            print("%3s  %+.10f  %+.10f  %+.10f" % (a["symbol"],*row))
    return 0


def cmd_sa_casscf_electric_transition(args):
    from . import sa_casscf_electric_transition as S
    try:
        d=S.run(args.input,pyscf_python=args.pyscf_python,timeout=args.timeout)
    except S.Error as e:
        if args.json:
            _dump({"ok":False,"error":{"code":e.code,"message":str(e)}})
        else:
            print(f"{e.code}: {e}",file=sys.stderr)
        return {"E_USAGE":1,"E_INPUT":1,"E_ENGINE_MISSING":2,"E_NOCONV":3}.get(e.code,4)
    if args.json:
        _dump(d)
    else:
        p=d["summary"]
        print("SA-CASSCF 1→2 长度规范电偶极 (e·bohr)：%+.10f %+.10f %+.10f" % tuple(p["total_transition_dipole_e_bohr"]))
        print("跃迁能量 %.10f Ha；吸收振子强度 %.10g" % (p["excitation_energy_hartree"],p["length_gauge_isotropic_absorption_oscillator_strength"]))
    return 0


def cmd_sa_casscf_derivative_coupling(args):
    from . import sa_casscf_derivative_coupling as S
    try:
        d=S.run(args.input,pyscf_python=args.pyscf_python,timeout=args.timeout)
    except S.Error as e:
        if args.json:
            _dump({"ok":False,"error":{"code":e.code,"message":str(e)}})
        else:
            print(f"{e.code}: {e}",file=sys.stderr)
        return {"E_USAGE":1,"E_INPUT":1,"E_ENGINE_MISSING":2,"E_NOCONV":3}.get(e.code,4)
    if args.json:
        _dump(d)
    else:
        print("固定构型 SA-CASSCF 数值非绝热导数耦合 ⟨1|∇R 2⟩（bohr^-1；局部相位，无 ETF 修正）：")
        for a,row in zip(d["request"]["atoms"],d["summary"]["d12_bohr_inverse"]):
            print("%3s  %+.10f  %+.10f  %+.10f" % (a["symbol"],*row))
    return 0


def cmd_sa_casscf_weighted_polarizability(args):
    from . import sa_casscf_weighted_polarizability as S
    try:
        d=S.run(args.input,pyscf_python=args.pyscf_python,timeout=args.timeout)
    except S.Error as e:
        if args.json:
            _dump({"ok":False,"error":{"code":e.code,"message":str(e)}})
        else:
            print(f"{e.code}: {e}",file=sys.stderr)
        return {"E_USAGE":1,"E_INPUT":1,"E_ENGINE_MISSING":2,"E_NOCONV":3}.get(e.code,4)
    if args.json:
        _dump(d)
    else:
        q=d["summary"]
        print("固定权重 SA-CASSCF 平均目标的静态电极化率 (a.u.)，不是单态性质：")
        for row in q["weighted_objective_static_tensor_au"]:
            print("  %+.10f  %+.10f  %+.10f" % tuple(row))
        print("各向同性分量 (迹/3)：%.10f a.u." % q["isotropic_trace_over_three_au"])
    return 0



def cmd_sa_casscf_rootwise_gradient(args):
    from . import sa_casscf_rootwise_gradient as R
    try:
        q=R.run(args.input,pyscf_python=args.pyscf_python,timeout=args.timeout)
    except R.Error as e:
        if args.json:
            _dump({"ok":False,"error":{"code":e.code,"message":str(e)}})
        else:
            print(f"{e.code}: {e}",file=sys.stderr)
        return {"E_USAGE":1,"E_INPUT":1,"E_ENGINE_MISSING":2,"E_NOCONV":3,"E_TIMEOUT":3}.get(e.code,4)
    if args.json:
        _dump(q)
    else:
        print("固定权重 SA-CASSCF 的共享优化轨道上两个单重态的解析核梯度（Ha/bohr）：")
        for i,rows in enumerate(q["summary"]["per_root_gradients_hartree_per_bohr"],start=1):
            print(f"  单重态 {i}")
            for a,row in zip(q["request"]["atoms"],rows):
                print("%3s  %+.10f  %+.10f  %+.10f" % (a["symbol"],*row))
    return 0


def cmd_sa_casscf_weighted_hyperpolarizability(args):
    from . import sa_casscf_weighted_hyperpolarizability as S
    try:
        d=S.run(args.input,pyscf_python=args.pyscf_python,timeout=args.timeout)
    except S.Error as e:
        if args.json:
            _dump({"ok":False,"error":{"code":e.code,"message":str(e)}})
        else:
            print(f"{e.code}: {e}",file=sys.stderr)
        return {"E_USAGE":1,"E_INPUT":1,"E_ENGINE_MISSING":2,"E_NOCONV":3,"E_TIMEOUT":3}.get(e.code,4)
    if args.json:
        _dump(d)
    else:
        print("固定权重共轨道 SA-CASSCF 静态 β（a.u.，固定核，不是单态性质或频率响应）：")
        b=d["summary"]["fully_relaxed_weighted_beta_au"]
        axes="xyz"
        for i in range(3):
            for j in range(i,3):
                for k in range(j,3):
                    print("  %s%s%s %+.10f" % (axes[i],axes[j],axes[k],b[i][j][k]))
    return 0



def cmd_sa_casscf_rootwise_static_energy_polarizability(args):
    from . import sa_casscf_rootwise_static_energy_polarizability as S
    try:
        d=S.run(args.input,pyscf_python=args.pyscf_python,timeout=args.timeout)
    except S.Error as e:
        if args.json:
            _dump({"ok":False,"error":{"code":e.code,"message":str(e)}})
        else:
            print(f"{e.code}: {e}",file=sys.stderr)
        return {"E_USAGE":1,"E_INPUT":1,"E_ENGINE_MISSING":2,"E_NOCONV":3,"E_TIMEOUT":3}.get(e.code,4)
    if args.json:
        _dump(d)
    else:
        print("共用固定权重 SA-CASSCF 轨道随静电场变化的逐态能量曲率 α（a.u.）：")
        for i,z in enumerate(d["summary"]["per_root_static_energy_curvature_alpha_au"],start=1):
            print(f"  单重态 {i}")
            for row in z:
                print("    %+.10f  %+.10f  %+.10f" % tuple(row))
        print("不是普通偶极导数；逐态张量不要求半正定。")
    return 0



def cmd_oniom_bridge(args):
    from . import oniom_bridge as S
    try:
        d=S.run(args.input,pyscf_python=args.pyscf_python,timeout=args.timeout)
    except S.Error as e:
        if args.json:
            _dump({"ok":False,"error":{"code":e.code,"message":str(e)}})
        else:
            print(f"{e.code}: {e}",file=sys.stderr)
        return {"E_USAGE":1,"E_INPUT":1,"E_ENGINE_MISSING":2,"E_NOCONV":3,"E_TIMEOUT":3}.get(e.code,4)
    if args.json:
        _dump(d)
    else:
        q=d["summary"]
        print("气相两层相减式 QM:QM ONIOM（单个 C–C 桥，无 MM）；总能量 %.12f Ha" % q["total_energy_hartree"])
        print("原分子各原子的解析核力（Ha/bohr）：")
        for a,row in zip(d["request"]["atoms"],q["whole_real_force_hartree_per_bohr"]):
            print("  %3s  %+.10f  %+.10f  %+.10f" % (a["symbol"],*row))
    return 0


def cmd_spinfree_mrcisd(args):
    from . import spinfree_mrcisd as S
    try:
        d=S.run(args.input,pyscf_python=args.pyscf_python,timeout=args.timeout)
    except S.Error as e:
        if args.json:
            _dump({"ok":False,"error":{"code":e.code,"message":str(e)}})
        else:
            print(f"{e.code}: {e}",file=sys.stderr)
        return {"E_USAGE":1,"E_INPUT":1,"E_ENGINE_MISSING":2,"E_NOCONV":3,"E_TIMEOUT":3}.get(e.code,4)
    if args.json:
        _dump(d)
    else:
        print("冻结 CASSCF 轨道的自旋纯、非收缩 MR-CISD（Ha）：")
        for row in d["summary"]["roots"]:
            print("  %d  CAS %+.12f  MR-CISD %+.12f  同基组 FCI %+.12f" %
                  (row["one_based_rank"], row["CASSCF_fixed_orbitals_CASCI_hartree"],
                   row["MRCISD_Ritz_hartree"],row["same_finite_basis_singlet_FCI_hartree"]))
    return 0


def cmd_dyall_sc_nevpt2(args):
    from . import dyall_sc_nevpt2 as S
    try:
        d=S.run(args.input,pyscf_python=args.pyscf_python,timeout=args.timeout)
    except S.Error as e:
        if args.json:
            _dump({"ok":False,"error":{"code":e.code,"message":str(e)}})
        else:
            print(f"{e.code}: {e}",file=sys.stderr)
        return {"E_USAGE":1,"E_INPUT":1,"E_ENGINE_MISSING":2,"E_NOCONV":3,"E_TIMEOUT":3}.get(e.code,4)
    if args.json:
        _dump(d)
    else:
        q=d["summary"]
        print("固定 CASSCF(2,2) 基态单重态的 Dyall SC-NEVPT2（Ha）")
        print("  参考总能量 %+.12f；二阶修正 %+.12f；修正总能量 %+.12f" %
              (q["reference_CASSCF_total_energy_hartree"],q["SC_NEVPT2_correction_hartree"],q["corrected_total_energy_hartree"]))
        for r in q["eight_orthogonal_external_classes"]:
            print("  %-5s %+.12f" % (r["label"],r["correction_hartree"]))
    return 0


def cmd_spinfree_mrcisd_absorption(args):
    from . import spinfree_mrcisd_absorption as A
    try:
        r=A.run(args.input,pyscf_python=args.pyscf_python,timeout=args.timeout)
    except A.Error as e:
        if args.json:
            _dump({"ok":False,"error":{"code":e.code,"message":str(e)}})
        else:
            print(f"{e.code}: {e}",file=sys.stderr)
        return {"E_USAGE":1,"E_INPUT":1,"E_ENGINE_MISSING":2,"E_NOCONV":3,"E_TIMEOUT":3}.get(e.code,4)
    if args.json:
        _dump(r)
    else:
        print("冻结 CASSCF 轨道的自旋纯 MR-CISD 长度规范吸收跃迁：")
        for x in r["summary"]["transitions"]:
            print("  1 → %d  ΔE %+.10f Ha  f %.10g  %s" % (x["upper_ritz_root_one_based"],
                  x["absorption_gap_hartree"],x["oscillator_strength"],x["strength_status"]))
    return 0


def cmd_embed_sp(args):
    from . import point_charge_embedding as embedding

    try:
        result = embedding.run(args.input, pyscf_python=args.pyscf_python, timeout=args.timeout)
    except embedding.EmbeddingError as exc:
        code = EXIT_USAGE if exc.code in ("E_USAGE", "E_INPUT", "E_ENGINE_MISSING") else EXIT_FAIL
        if args.json:
            _dump({"ok": False, "error": {"code": exc.code, "message": str(exc)}})
            return code
        return _fail("%s: %s" % (exc.code, exc), code)
    if args.json:
        _dump(result)
    else:
        print("冻结点电荷静电嵌入（RHF；不含 MM 力场或点电荷之间相互作用）")
        print("基组角向约定：球谐函数（spherical）。含极化函数的 Pople 基组可能与普通分子命令的笛卡尔约定不同。")
        print("真空 RHF：%.12f Ha" % result["vacuum_rhf_energy_hartree"])
        print("QM + 外场静电：%.12f Ha" % result["embedded_qm_plus_external_electrostatic_energy_hartree"])
        print("相对真空：%+.10f Ha" % result["embedded_minus_vacuum_hartree"])
        gradients=result.get("analytic_gradients")
        if gradients is not None:
            print("嵌入总能量解析梯度（Ha/bohr）；力为负梯度，不含电荷间相互作用：")
            for name,k in (("QM 核","qm_total_gradient_hartree_per_bohr"),("外部点电荷","site_total_gradient_hartree_per_bohr")):
                for i,r in enumerate(gradients[k],1):
                    print("%s %d  %+.9f  %+.9f  %+.9f"%(name,i,*r))
    return EXIT_OK


def cmd_counterpoise(args):
    from . import counterpoise
    try:
        result = counterpoise.run(args.input, pyscf_python=args.pyscf_python, timeout=args.timeout)
    except counterpoise.CounterpoiseError as exc:
        code = EXIT_USAGE if exc.code in ("E_USAGE", "E_INPUT", "E_ENGINE_MISSING") else EXIT_FAIL
        if args.json:
            _dump({"ok": False, "error": {"code": exc.code, "message": str(exc)}})
            return code
        return _fail("%s: %s" % (exc.code, exc), code)
    if args.json:
        _dump(result)
    else:
        print("Boys–Bernardi 反平衡校正：固定构型 RHF，无色散修正或几何松弛。")
        for label, key in (("未校正相互作用能", "uncorrected_interaction_hartree"),
                           ("BSSE 校正量", "bsse_correction_hartree"),
                           ("校正后相互作用能", "counterpoise_interaction_hartree")):
            print("%s：%+.12f Ha" % (label, result[key]))
        print("用 --json 读取五个总能量及实核/幽灵基组审计。")
    return EXIT_OK


def cmd_counterpoise_gradient(args):
    from . import counterpoise_gradient as calc
    try:
        result = calc.run(args.input, pyscf_python=args.pyscf_python, timeout=args.timeout)
    except calc.CounterpoiseGradientError as exc:
        code = EXIT_USAGE if exc.code in ("E_USAGE", "E_INPUT", "E_ENGINE_MISSING") else EXIT_FAIL
        if args.json:
            _dump({"ok": False, "error": {"code": exc.code, "message": str(exc)}})
            return code
        return _fail("%s: %s" % (exc.code, exc), code)
    if args.json:
        _dump(result)
    else:
        print("Boys–Bernardi 固定构型相互作用能梯度；仅限两个已验证的冻结结构。")
        print("力 = 负梯度（Ha/bohr）；不是校正后二聚体总能量的力：")
        for i, (atom, row) in enumerate(zip(result["request"]["atoms"], result["counterpoise_force_hartree_per_bohr"])):
            print("%d %s  %+.10f  %+.10f  %+.10f" % (i,atom["symbol"],*row))
        print("用 --json 读取五个梯度、实核/幽灵基组及力符号审计。")
    return EXIT_OK


def cmd_uhf_cpcm_absorption(args):
    from . import uhf_cpcm_absorption as calc
    try:
        result = calc.run(args.input, pyscf_python=args.pyscf_python, timeout=args.timeout)
    except calc.UHFAlphaError as exc:
        code = (EXIT_USAGE if exc.code in ("E_USAGE", "E_INPUT", "E_ENGINE_MISSING")
                else EXIT_NOCONV if exc.code == "E_NOCONV" else EXIT_FAIL)
        if args.json:
            _dump({"ok": False, "error": {"code": exc.code, "message": str(exc)}})
            return code
        return _fail("%s: %s" % (exc.code, exc), code)
    if args.json:
        _dump(result)
    else:
        print("UHF/TDHF nonequilibrium fixed-cavity C-PCM, isolated solute absorption")
        for row in result["lines"]:
            print("%.8f Ha: length-gauge f %.10g" % (row["energy_hartree"], row["oscillator_strength_length"]))
    return EXIT_OK


def cmd_rhf_giao_shielding(args):
    from . import rhf_giao_shielding as calc
    try:
        result = calc.run(args.input, pyscf_python=args.pyscf_python, timeout=args.timeout)
    except calc.ShieldingError as exc:
        code = (EXIT_USAGE if exc.code in ("E_USAGE", "E_INPUT", "E_ENGINE_MISSING")
                else EXIT_NOCONV if exc.code == "E_NOCONV" else EXIT_FAIL)
        if args.json:
            _dump({"ok": False, "error": {"code": exc.code, "message": str(exc)}})
            return code
        return _fail("%s: %s" % (exc.code, exc), code)
    if args.json:
        _dump(result)
    else:
        print("RHF GIAO absolute shielding (ppm); not chemical shifts")
        for row in result["nuclei"]:
            print("%d %-2s % .7f" % (row["atom_index"], row["element"], row["isotropic_ppm"]))
            for line in row["tensor_ppm"]:
                print("    %.7f %.7f %.7f" % tuple(line))
    return EXIT_OK


def cmd_rks_svwn5_giao_shielding(args):
    from . import rks_svwn5_giao_shielding as calc
    try:
        result = calc.run(args.input, pyscf_python=args.pyscf_python, timeout=args.timeout)
    except calc.ShieldingError as exc:
        code = (EXIT_USAGE if exc.code in ("E_USAGE", "E_INPUT", "E_ENGINE_MISSING")
                else EXIT_NOCONV if exc.code == "E_NOCONV" else EXIT_FAIL)
        if args.json:
            _dump({"ok": False, "error": {"code": exc.code, "message": str(exc)}})
            return code
        return _fail("%s: %s" % (exc.code, exc), code)
    if args.json:
        _dump(result)
    else:
        print("Density-only RKS SVWN5 GIAO absolute shielding (ppm); not chemical shifts")
        for row in result["nuclei"]:
            print("%d %-2s % .7f" % (row["atom_index"], row["element"], row["isotropic_ppm"]))
            for line in row["tensor_ppm"]:
                print("    %.7f %.7f %.7f" % tuple(line))
    return EXIT_OK


def cmd_rks_pbe_giao_shielding(args):
    from . import rks_pbe_giao_shielding as calc
    try:
        result = calc.run(args.input, pyscf_python=args.pyscf_python, timeout=args.timeout)
    except calc.ShieldingError as exc:
        code = (EXIT_USAGE if exc.code in ("E_USAGE", "E_INPUT", "E_ENGINE_MISSING")
                else EXIT_NOCONV if exc.code == "E_NOCONV" else EXIT_FAIL)
        if args.json:
            _dump({"ok": False, "error": {"code": exc.code, "message": str(exc)}})
            return code
        return _fail("%s: %s" % (exc.code, exc), code)
    if args.json:
        _dump(result)
    else:
        print("Pure-GGA RKS PBE GIAO absolute shielding (ppm); not chemical shifts")
        for row in result["nuclei"]:
            print("%d %-2s % .7f" % (row["atom_index"], row["element"], row["isotropic_ppm"]))
            for line in row["tensor_ppm"]:
                print("    %.7f %.7f %.7f" % tuple(line))
    return EXIT_OK


def cmd_rhf_ramsey_coupling(args):
    from . import rhf_ramsey_coupling as calc
    try:
        result = calc.run(args.input, pyscf_python=args.pyscf_python, timeout=args.timeout)
    except calc.RamseyError as exc:
        code = (EXIT_USAGE if exc.code in ("E_USAGE", "E_INPUT", "E_ENGINE_MISSING")
                else EXIT_NOCONV if exc.code == "E_NOCONV" else EXIT_FAIL)
        if args.json:
            _dump({"ok": False, "error": {"code": exc.code, "message": str(exc)}})
            return code
        return _fail("%s: %s" % (exc.code, exc), code)
    if args.json:
        _dump(result)
    else:
        print("Nonrelativistic RHF indirect nuclear Ramsey J (Hz); not direct coupling or a spectrum")
        for row in result["couplings"]:
            print("%d-%d isotropic J: % .7f Hz (full terms via --json)" % (*row["pair"], row["isotropic_J_Hz"]))
            for line in row["tensor_Hz"]:
                print("    %.7f %.7f %.7f" % tuple(line))
    return EXIT_OK


def cmd_rhf_shg(args):
    from . import rhf_shg as calc
    try:
        result = calc.run(args.input, pyscf_python=args.pyscf_python, timeout=args.timeout)
    except calc.SHGError as exc:
        code = (EXIT_USAGE if exc.code in ("E_USAGE", "E_INPUT", "E_ENGINE_MISSING")
                else EXIT_NOCONV if exc.code == "E_NOCONV" else EXIT_FAIL)
        if args.json:
            _dump({"ok": False, "error": {"code": exc.code, "message": str(exc)}})
            return code
        return _fail("%s: %s" % (exc.code, exc), code)
    if args.json:
        _dump(result)
    else:
        print("RHF/TDHF below-pole molecular beta(-2 omega; omega, omega), electric-dipole length gauge (a.u.)")
        for row in result["tensors"]:
            b=row["beta_au"]
            print("omega=%.9g Ha, 2omega=%.9g Ha, max |beta|=%.10g (full signed Cartesian tensor via --json)" %
                  (row["fundamental_hartree"],row["emission_hartree"],max(abs(k) for i in b for j in i for k in j)))
    return EXIT_OK


def cmd_rhf_mixed_beta(args):
    from . import rhf_mixed_beta as calc
    try:
        result = calc.run(args.input, pyscf_python=args.pyscf_python, timeout=args.timeout)
    except calc.MixBetaError as exc:
        code = (EXIT_USAGE if exc.code in ("E_USAGE", "E_INPUT", "E_ENGINE_MISSING")
                else EXIT_NOCONV if exc.code == "E_NOCONV" else EXIT_FAIL)
        if args.json:
            _dump({"ok": False, "error": {"code": exc.code, "message": str(exc)}})
            return code
        return _fail("%s: %s" % (exc.code, exc), code)
    if args.json:
        _dump(result)
    else:
        print("Neutral RHF/TDHF molecular beta(-Omega; w1, w2), all signed frequencies below poles")
        for row in result["tensors"]:
            b=row["beta_au"]
            print("%s w1=%+.9g Ha w2=%+.9g Ha, Omega=%+.9g Ha, max |beta|=%.10g a.u." %
                  (row["process"],*row["signed_input_frequencies_Ha"],row["signed_output_frequency_Ha"],
                   max(abs(x) for i in b for j in i for x in j)))
    return EXIT_OK


def cmd_pbc_gamma_phonons(args):
    from . import pbc_gamma_phonons as calc
    try:
        result = calc.run(args.input, pyscf_python=args.pyscf_python, timeout=args.timeout)
    except calc.PBCError as exc:
        code = (EXIT_USAGE if exc.code in ("E_USAGE", "E_INPUT", "E_ENGINE_MISSING")
                else EXIT_NOCONV if exc.code == "E_NOCONV" else EXIT_FAIL)
        if args.json:
            _dump({"ok": False, "error": {"code": exc.code, "message": str(exc)}})
            return code
        return _fail("%s: %s" % (exc.code, exc), code)
    if args.json:
        _dump(result)
    else:
        print("Gamma-only fixed-cell PBE/GTH-SZV optical modes: %s cm^-1" %
              ", ".join("%.6f" % x for x in result["optical_modes"]["frequencies_cm_inverse"]))
        print("Raw translation residual (Ha/bohr^2): %.8g" %
              result["controls"]["raw_translation_Ha_per_bohr2"])
    return EXIT_OK


def cmd_pbc_kmesh_phonons(args):
    from . import pbc_kmesh_phonons as calc
    try:
        result = calc.run(args.input, pyscf_python=args.pyscf_python, timeout=args.timeout)
    except calc.PBCError as exc:
        code = (EXIT_USAGE if exc.code in ("E_USAGE", "E_INPUT", "E_ENGINE_MISSING")
                else EXIT_NOCONV if exc.code == "E_NOCONV" else EXIT_FAIL)
        if args.json:
            _dump({"ok": False, "error": {"code": exc.code, "message": str(exc)}})
            return code
        return _fail("%s: %s" % (exc.code, exc), code)
    if args.json:
        _dump(result)
    else:
        print("Two-electronic-k fixed-cell nuclear Gamma PBE/GTH-SZV optical modes: %s cm^-1" %
              ", ".join("%.6f" % x for x in result["optical_modes"]["frequencies_cm_inverse"]))
        print("Raw translation residual (Ha/bohr^2): %.8g" %
              result["controls"]["raw_translation_Ha_per_bohr2"])
    return EXIT_OK


def cmd_pbc_kmesh_relax(args):
    from . import pbc_kmesh_relax as calc
    try:
        result = calc.run(args.input, pyscf_python=args.pyscf_python, timeout=args.timeout)
    except calc.PBCError as exc:
        code = (EXIT_USAGE if exc.code in ("E_USAGE", "E_INPUT", "E_ENGINE_MISSING")
                else EXIT_NOCONV if exc.code == "E_NOCONV" else EXIT_FAIL)
        if args.json:
            error = {"code": exc.code, "message": str(exc)}
            if getattr(exc, "diagnostics", None) is not None:
                error["diagnostics"] = exc.diagnostics
            _dump({"ok": False, "error": error})
            return code
        return _fail("%s: %s" % (exc.code, exc), code)
    if args.json:
        _dump(result)
    else:
        print("Fixed-cell 2-k local relaxation: %s; accepted %d steps" %
              (result["termination"], result["accepted_steps"]))
        print("Raw max final Cartesian force %.8g Ha/bohr; energy change %.10g Ha/cell" %
              (result["final_force_gates"]["max_full_cartesian_gradient_Ha_per_bohr"], result["energy_change_Ha_per_cell"]))
    return EXIT_OK


def cmd_pbc_halfq(args):
    from . import pbc_halfq as calc
    try:
        result = calc.run(args.input, pyscf_python=args.pyscf_python, timeout=args.timeout)
    except calc.PBCError as exc:
        code = (EXIT_USAGE if exc.code in ("E_USAGE", "E_INPUT", "E_ENGINE_MISSING")
                else EXIT_NOCONV if exc.code == "E_NOCONV" else EXIT_FAIL)
        if args.json:
            error = {"code": exc.code, "message": str(exc)}
            if getattr(exc, "diagnostics", None) is not None:
                error["diagnostics"] = exc.diagnostics
            _dump({"ok": False, "error": error})
            return code
        return _fail("%s: %s" % (exc.code, exc), code)
    if args.json:
        _dump(result)
    else:
        print("Commensurate nuclear q=%s; six odd supercell modes" % result["task"]["nuclear_q"])
        for i, row in enumerate(result["signed_modes"], 1):
            f = row["imaginary_magnitude_cm_inverse"] if row["is_imaginary"] else row["real_frequency_cm_inverse"]
            print("%d  %.8f%s cm^-1" % (i, f, " i" if row["is_imaginary"] else ""))
    return EXIT_OK


def cmd_uks_optical_placzek(args):
    from . import uks_optical_placzek as calc
    try:
        result = calc.run(args.input, pyscf_python=args.pyscf_python, timeout=args.timeout)
    except calc.UHFAlphaError as exc:
        code = (EXIT_USAGE if exc.code in ("E_USAGE", "E_INPUT", "E_ENGINE_MISSING")
                else EXIT_NOCONV if exc.code == "E_NOCONV" else EXIT_FAIL)
        if args.json:
            _dump({"ok": False, "error": {"code": exc.code, "message": str(exc)}})
            return code
        return _fail("%s: %s" % (exc.code, exc), code)
    if args.json:
        _dump(result)
    else:
        print("Nonresonant UKS solvent projected Placzek activity")
        for row in result["projected_directions"]:
            print("direction %d: %.9g" % (row["direction_index"]+1, row["projected_placzek_activity"]))
    return EXIT_OK


def cmd_uks_cpcm_vibrations(args):
    from . import uks_cpcm_vibrations as calc
    try:
        result = calc.run(args.input, pyscf_python=args.pyscf_python, timeout=args.timeout)
    except calc.UHFAlphaError as exc:
        code = (EXIT_USAGE if exc.code in ("E_USAGE", "E_INPUT", "E_ENGINE_MISSING")
                else EXIT_NOCONV if exc.code == "E_NOCONV" else EXIT_FAIL)
        if args.json:
            _dump({"ok": False, "error": {"code": exc.code, "message": str(exc)}})
            return code
        return _fail("%s: %s" % (exc.code, exc), code)
    if args.json:
        _dump(result)
    else:
        print("Equilibrium solvent UKS internal harmonic modes")
        for row in result["modes"]:
            print("mode %d: %.6f cm^-1" % (row["ordinal"], row["frequency_cm1"]))
    return EXIT_OK


def cmd_uhf_cpcm_relax(args):
    from . import uhf_cpcm_relax as calc
    try:
        result = calc.run(args.input, pyscf_python=args.pyscf_python, timeout=args.timeout)
    except calc.UHFAlphaError as exc:
        code = (EXIT_USAGE if exc.code in ("E_USAGE", "E_INPUT", "E_ENGINE_MISSING")
                else EXIT_NOCONV if exc.code == "E_NOCONV" else EXIT_FAIL)
        if args.json:
            _dump({"ok": False, "error": {"code": exc.code, "message": str(exc)}})
            return code
        return _fail("%s: %s" % (exc.code, exc), code)
    if args.json:
        _dump(result)
    else:
        print("Optimized stationary equilibrium-solvent UHF geometry and modes")
        for row in result["vibrations"]["modes"]:
            print("mode %d: %.6f cm^-1" % (row["ordinal"], row["frequency_cm1"]))
    return EXIT_OK


def cmd_uhf_cpcm_vibrations(args):
    from . import uhf_cpcm_vibrations as calc
    try:
        result = calc.run(args.input, pyscf_python=args.pyscf_python, timeout=args.timeout)
    except calc.UHFAlphaError as exc:
        code = (EXIT_USAGE if exc.code in ("E_USAGE", "E_INPUT", "E_ENGINE_MISSING")
                else EXIT_NOCONV if exc.code == "E_NOCONV" else EXIT_FAIL)
        if args.json:
            _dump({"ok": False, "error": {"code": exc.code, "message": str(exc)}})
            return code
        return _fail("%s: %s" % (exc.code, exc), code)
    if args.json:
        _dump(result)
    else:
        print("Equilibrium-solvent UHF internal harmonic modes")
        for row in result["modes"]:
            print("mode %d: %.6f cm^-1" % (row["ordinal"], row["frequency_cm1"]))
    return EXIT_OK


def cmd_uhf_optical_placzek(args):
    from . import uhf_optical_placzek as calc
    try:
        result = calc.run(args.input, pyscf_python=args.pyscf_python, timeout=args.timeout)
    except calc.UHFAlphaError as exc:
        code = (EXIT_USAGE if exc.code in ("E_USAGE", "E_INPUT", "E_ENGINE_MISSING")
                else EXIT_NOCONV if exc.code == "E_NOCONV" else EXIT_FAIL)
        if args.json:
            _dump({"ok": False, "error": {"code": exc.code, "message": str(exc)}})
            return code
        return _fail("%s: %s" % (exc.code, exc), code)
    if args.json:
        _dump(result)
    else:
        print("UHF/TDHF fixed-SWIG C-PCM projected optical Placzek derivatives (no modes or frequencies)")
        for row in result["projected_directions"]:
            print("direction %d: projected activity %.10g" % (row["direction_index"]+1, row["projected_placzek_activity"]))
    return EXIT_OK


def cmd_uhf_cpcm_dynamic_polarizability(args):
    from . import uhf_cpcm_dynamic_alpha as calc
    try:
        result = calc.run(args.input, pyscf_python=args.pyscf_python, timeout=args.timeout)
    except calc.UHFAlphaError as exc:
        code = (EXIT_USAGE if exc.code in ("E_USAGE", "E_INPUT", "E_ENGINE_MISSING")
                else EXIT_NOCONV if exc.code == "E_NOCONV" else EXIT_FAIL)
        if args.json:
            _dump({"ok": False, "error": {"code": exc.code, "message": str(exc)}})
            return code
        return _fail("%s: %s" % (exc.code, exc), code)
    if args.json:
        _dump(result)
    else:
        print("UHF/TDHF nonequilibrium fixed-cavity C-PCM, solute dynamic response (a.u.)")
        for row in result["tensors"]:
            print("%.8f Ha: isotropic alpha %.10g" % (row["photon_energy_hartree"], row["isotropic_alpha_au"]))
    return EXIT_OK


def cmd_uks_cpcm_absorption(args):
    from . import uks_cpcm_absorption as calc
    try:
        result = calc.run(args.input, pyscf_python=args.pyscf_python, timeout=args.timeout)
    except calc.UHFAlphaError as exc:
        code = (EXIT_USAGE if exc.code in ("E_USAGE", "E_INPUT", "E_ENGINE_MISSING")
                else EXIT_NOCONV if exc.code == "E_NOCONV" else EXIT_FAIL)
        if args.json:
            _dump({"ok": False, "error": {"code": exc.code, "message": str(exc)}})
            return code
        return _fail("%s: %s" % (exc.code, exc), code)
    if args.json:
        _dump(result)
    else:
        print("UKS/TDDFT nonequilibrium fixed-cavity C-PCM, isolated solute absorption")
        for row in result["lines"]:
            print("%.8f Ha: length-gauge f %.10g" % (row["energy_hartree"], row["oscillator_strength_length"]))
    return EXIT_OK


def cmd_uks_cpcm_dynamic_polarizability(args):
    from . import uks_cpcm_dynamic_alpha as calc
    try:
        result = calc.run(args.input, pyscf_python=args.pyscf_python, timeout=args.timeout)
    except calc.UHFAlphaError as exc:
        code = (EXIT_USAGE if exc.code in ("E_USAGE", "E_INPUT", "E_ENGINE_MISSING")
                else EXIT_NOCONV if exc.code == "E_NOCONV" else EXIT_FAIL)
        if args.json:
            _dump({"ok": False, "error": {"code": exc.code, "message": str(exc)}})
            return code
        return _fail("%s: %s" % (exc.code, exc), code)
    if args.json:
        _dump(result)
    else:
        print("UKS/TDDFT nonequilibrium fixed-cavity C-PCM, solute dynamic response (a.u.)")
        for row in result["tensors"]:
            print("%.8f Ha: isotropic alpha %.10g" % (row["photon_energy_hartree"], row["isotropic_alpha_au"]))
    return EXIT_OK


def cmd_uks_cpcm_polarizability(args):
    from . import uks_cpcm_alpha as calc
    try:
        result = calc.run(args.input, pyscf_python=args.pyscf_python, timeout=args.timeout)
    except calc.UHFAlphaError as exc:
        code = (EXIT_USAGE if exc.code in ("E_USAGE", "E_INPUT", "E_ENGINE_MISSING")
                else EXIT_NOCONV if exc.code == "E_NOCONV" else EXIT_FAIL)
        if args.json:
            _dump({"ok": False, "error": {"code": exc.code, "message": str(exc)}})
            return code
        return _fail("%s: %s" % (exc.code, exc), code)
    if args.json:
        _dump(result)
    else:
        print(result["xc"]+" UKS/C-PCM; equilibrated fixed-cavity solute-only static alpha (a.u.)")
        for row in result["relaxed"]["alpha_au"]:
            print("  "+" ".join("%+.9g" % x for x in row))
    return EXIT_OK


def cmd_uks_isolated_transitions(args):
    from . import uks_tddft_absorption as calc
    try:
        result = calc.run(args.input, pyscf_python=args.pyscf_python, timeout=args.timeout)
    except calc.UHFAlphaError as exc:
        code = (EXIT_USAGE if exc.code in ("E_USAGE", "E_INPUT", "E_ENGINE_MISSING")
                else EXIT_NOCONV if exc.code == "E_NOCONV" else EXIT_FAIL)
        if args.json:
            _dump({"ok": False, "error": {"code": exc.code, "message": str(exc)}})
            return code
        return _fail("%s: %s" % (exc.code, exc), code)
    if args.json:
        _dump(result)
    else:
        print(result["xc"]+" UKS/full TDDFT; isolated length-gauge transitions")
        print("root   energy (Ha)       f       Cartesian dipole (e a0)")
        for row in result["lines"]:
            print("%3d  %+.10f  %.8g  %+.8g %+.8g %+.8g" % (
                row["root_index"],row["excitation_energy_ha"],row["f_length"],*row["transition_dipole_e_bohr"]))
    return EXIT_OK


def cmd_uks_static_hyperpolarizability(args):
    from . import uks_static_beta as calc
    try:
        result = calc.run(args.input, pyscf_python=args.pyscf_python, timeout=args.timeout)
    except calc.UHFAlphaError as exc:
        code = (EXIT_USAGE if exc.code in ("E_USAGE", "E_INPUT", "E_ENGINE_MISSING")
                else EXIT_NOCONV if exc.code == "E_NOCONV" else EXIT_FAIL)
        if args.json:
            _dump({"ok": False, "error": {"code": exc.code, "message": str(exc)}})
            return code
        return _fail("%s: %s" % (exc.code, exc), code)
    if args.json:
        _dump(result)
    else:
        print("Open-shell SVWN UKS analytic static beta (atomic units):")
        for i,axis in enumerate("xyz"):
            print(axis+" slice [j,k]:")
            for row in result["beta_au"][i]:
                print("  "+" ".join("%+.9g"%v for v in row))
    return EXIT_OK


def cmd_uks_dynamic_polarizability(args):
    from . import uks_dynamic_alpha as calc
    try:
        result = calc.run(args.input, pyscf_python=args.pyscf_python, timeout=args.timeout)
    except calc.UHFAlphaError as exc:
        code = (EXIT_USAGE if exc.code in ("E_USAGE", "E_INPUT", "E_ENGINE_MISSING")
                else EXIT_NOCONV if exc.code == "E_NOCONV" else EXIT_FAIL)
        if args.json:
            _dump({"ok": False, "error": {"code": exc.code, "message": str(exc)}})
            return code
        return _fail("%s: %s" % (exc.code, exc), code)
    if args.json:
        _dump(result)
    else:
        print("Open-shell UKS %s below-pole static-kernel TDDFT response:" % result["xc"])
        for row in result["tensors"]:
            print("  %.8g Ha: alpha iso %.9g a.u." % (row["photon_energy_hartree"],row["isotropic_au"]))
    return EXIT_OK


def cmd_uks_static_polarizability(args):
    from . import uks_static_alpha as calc
    try:
        result = calc.run(args.input, pyscf_python=args.pyscf_python, timeout=args.timeout)
    except calc.UHFAlphaError as exc:
        code = (EXIT_USAGE if exc.code in ("E_USAGE", "E_INPUT", "E_ENGINE_MISSING")
                else EXIT_NOCONV if exc.code == "E_NOCONV" else EXIT_FAIL)
        if args.json:
            _dump({"ok": False, "error": {"code": exc.code, "message": str(exc)}})
            return code
        return _fail("%s: %s" % (exc.code, exc), code)
    if args.json:
        _dump(result)
    else:
        print("Open-shell UKS %s static solute polarizability (atomic units):" % result["xc"])
        for row in result["coupled"]["alpha_au"]:
            print("  "+" ".join("%+.9g"%v for v in row))
    return EXIT_OK


def cmd_uhf_tdhf_absorption(args):
    from . import uhf_tdhf_absorption as calc
    try:
        result = calc.run(args.input, pyscf_python=args.pyscf_python, timeout=args.timeout)
    except calc.UHFAlphaError as exc:
        code = (EXIT_USAGE if exc.code in ("E_USAGE", "E_INPUT", "E_ENGINE_MISSING")
                else EXIT_NOCONV if exc.code == "E_NOCONV" else EXIT_FAIL)
        if args.json:
            _dump({"ok": False, "error": {"code": exc.code, "message": str(exc)}})
            return code
        return _fail("%s: %s" % (exc.code, exc), code)
    if args.json:
        _dump(result)
    else:
        print("Isolated UHF/TDHF length-gauge electric absorption lines:")
        for r in result["lines"]:
            print("  root %d: %.9g Ha   f = %.9g" % (r["root_index"],r["excitation_energy_ha"],r["f_length"]))
    return EXIT_OK


def cmd_uhf_raman(args):
    from . import uhf_raman as calc
    try:
        result = calc.run(args.input, pyscf_python=args.pyscf_python, timeout=args.timeout)
    except calc.UHFAlphaError as exc:
        code = (EXIT_USAGE if exc.code in ("E_USAGE", "E_INPUT", "E_ENGINE_MISSING")
                else EXIT_NOCONV if exc.code == "E_NOCONV" else EXIT_FAIL)
        if args.json:
            _dump({"ok": False, "error": {"code": exc.code, "message": str(exc)}})
            return code
        return _fail("%s: %s" % (exc.code, exc), code)
    if args.json:
        _dump(result)
    else:
        print("UHF static nonresonant Raman activities (not experimental intensities):")
        for j,r in enumerate(result["modes"],1):
            print("  %d: %.5g cm^-1  %+.8g Angstrom^4/amu" % (j,r["frequency_cm1"],r["activity"]))
    return EXIT_OK


def cmd_uhf_cpcm_polarizability(args):
    from . import uhf_cpcm_alpha as calc
    try:
        result = calc.run(args.input, pyscf_python=args.pyscf_python, timeout=args.timeout)
    except calc.UHFAlphaError as exc:
        code = (EXIT_USAGE if exc.code in ("E_USAGE", "E_INPUT", "E_ENGINE_MISSING")
                else EXIT_NOCONV if exc.code == "E_NOCONV" else EXIT_FAIL)
        if args.json:
            _dump({"ok": False, "error": {"code": exc.code, "message": str(exc)}})
            return code
        return _fail("%s: %s" % (exc.code, exc), code)
    if args.json:
        _dump(result)
    else:
        print("Equilibrium fixed-cavity UHF C-PCM solute-only polarizability:")
        for row in result["relaxed"]["alpha_au"]:
            print("  "+" ".join("%+.9g"%v for v in row))
    return EXIT_OK


def cmd_uhf_static_hyperpolarizability(args):
    from . import uhf_static_beta as calc
    try:
        result = calc.run(args.input, pyscf_python=args.pyscf_python, timeout=args.timeout)
    except calc.UHFAlphaError as exc:
        code = (EXIT_USAGE if exc.code in ("E_USAGE", "E_INPUT", "E_ENGINE_MISSING")
                else EXIT_NOCONV if exc.code == "E_NOCONV" else EXIT_FAIL)
        if args.json:
            _dump({"ok": False, "error": {"code": exc.code, "message": str(exc)}})
            return code
        return _fail("%s: %s" % (exc.code, exc), code)
    if args.json:
        _dump(result)
    else:
        print("Static open-shell UHF first electric hyperpolarizability (atomic units):")
        for i,axis in enumerate("xyz"):
            print(axis+" slice [j,k]:")
            for row in result["beta_au"][i]:
                print("  "+" ".join("%+.9g"%v for v in row))
    return EXIT_OK


def cmd_uhf_dynamic_polarizability(args):
    from . import uhf_dynamic_alpha as calc
    try:
        result = calc.run(args.input, pyscf_python=args.pyscf_python, timeout=args.timeout)
    except calc.UHFAlphaError as exc:
        code = (EXIT_USAGE if exc.code in ("E_USAGE", "E_INPUT", "E_ENGINE_MISSING")
                else EXIT_NOCONV if exc.code == "E_NOCONV" else EXIT_FAIL)
        if args.json:
            _dump({"ok": False, "error": {"code": exc.code, "message": str(exc)}})
            return code
        return _fail("%s: %s" % (exc.code, exc), code)
    if args.json:
        _dump(result)
    else:
        print("Static nuclei, open-shell TDHF real off-resonance polarizability:")
        for r in result["tensors"]:
            print("  %.8g Ha   isotropic %+.10g a.u." % (r["photon_energy_hartree"],r["isotropic_alpha_au"]))
    return EXIT_OK


def cmd_uhf_static_polarizability(args):
    from . import uhf_static_alpha as calc
    try:
        result = calc.run(args.input, pyscf_python=args.pyscf_python, timeout=args.timeout)
    except calc.UHFAlphaError as exc:
        code = (EXIT_USAGE if exc.code in ("E_USAGE", "E_INPUT", "E_ENGINE_MISSING")
                else EXIT_NOCONV if exc.code == "E_NOCONV" else EXIT_FAIL)
        if args.json:
            _dump({"ok": False, "error": {"code": exc.code, "message": str(exc)}})
            return code
        return _fail("%s: %s" % (exc.code, exc), code)
    if args.json:
        _dump(result)
    else:
        print("Static UHF electronic polarizability (atomic units):")
        for row in result["alpha_au"]:
            print("  " + " ".join("%+.9g" % x for x in row))
    return EXIT_OK


def cmd_tdhf_polarizability(args):
    from . import dynamic_alpha as calc
    try:
        result = calc.run(args.input, pyscf_python=args.pyscf_python, timeout=args.timeout)
    except calc.DynamicPolarizabilityError as exc:
        code = (EXIT_USAGE if exc.code in ("E_USAGE", "E_INPUT", "E_ENGINE_MISSING")
                else EXIT_NOCONV if exc.code == "E_NOCONV" else EXIT_FAIL)
        if args.json:
            _dump({"ok": False, "error": {"code": exc.code, "message": str(exc)}})
            return code
        return _fail("%s: %s" % (exc.code, exc), code)
    if args.json:
        _dump(result)
    else:
        print("RHF/TDHF 固定核动态极化率：实部、离共振，无吸收谱。")
        print("最低单重态模型极点 %.8g Ha；只接受其 80%% 以下。" % result["response"]["first_pole_hartree"])
        for row in result["tensors"]:
            print("光子能量 %.8g Ha，迹均值 %.10g a.u." %
                  (row["photon_energy_hartree"], row["mean_alpha_au"]))
            for r in row["alpha_au"]:
                print("  "+" ".join("%+.10g" % x for x in r))
    return EXIT_OK


def cmd_counterpoise_gradient_general(args):
    from . import counterpoise_general as calc
    from .counterpoise_gradient import CounterpoiseGradientError
    try:
        result=calc.run(args.input,pyscf_python=args.pyscf_python,timeout=args.timeout)
    except CounterpoiseGradientError as exc:
        code=EXIT_USAGE if exc.code in ("E_USAGE","E_INPUT","E_ENGINE_MISSING") else EXIT_FAIL
        if args.json:
            _dump({"ok":False,"error":{"code":exc.code,"message":str(exc)}})
            return code
        return _fail("%s: %s"%(exc.code,exc),code)
    if args.json:
        _dump(result)
    else:
        print("Boys–Bernardi 固定构型相互作用能梯度：受限的 中性闭壳层模型。")
        print("力 = 负相互作用梯度（Ha/bohr），并非二聚体总能量力：")
        for i,(atom,row) in enumerate(zip(result["request"]["atoms"],result["counterpoise_force_hartree_per_bohr"])):
            print("%d %s  %+.10f  %+.10f  %+.10f"%(i,atom["symbol"],*row))
        print("用 --json 读取五个带核及幽灵基组运动的独立梯度和证据。")
    return EXIT_OK


def cmd_cpcm_polarizability(args):
    from . import cpcm_alpha as calc
    try:
        data=calc.run(args.input,pyscf_python=args.pyscf_python,timeout=args.timeout)
    except calc.CpcmPolarizabilityError as exc:
        code=(EXIT_USAGE if exc.code in ("E_USAGE","E_INPUT","E_ENGINE_MISSING")
              else EXIT_NOCONV if exc.code=="E_NOCONV" else EXIT_FAIL)
        if args.json:
            _dump({"ok":False,"error":{"code":exc.code,"message":str(exc)}})
            return code
        return _fail("%s: %s"%(exc.code,exc),code)
    if args.json:
        _dump(data)
    else:
        print("固定空腔 C-PCM/RHF 静态电子极化率：外场仅耦合溶质，表面电荷随密度重新平衡。")
        for k,label in (("gas","真空"),("equilibrium","C-PCM")):
            print("%s（迹均值 %.10g a.u.）"%(label,data[k]["mean_alpha_au"]))
            for r in data[k]["alpha_au"]:
                print("  "+" ".join("%+.10g"%x for x in r))
        print("不是宏观溶剂响应、SMD 或实验谱。")
    return EXIT_OK


def cmd_b3lyp_cpcm_polarizability(args):
    from . import b3lyp_cpcm_alpha as calc
    try:
        data=calc.run(args.input,pyscf_python=args.pyscf_python,timeout=args.timeout)
    except calc.ERROR as exc:
        code=(EXIT_USAGE if exc.code in ("E_USAGE","E_INPUT","E_ENGINE_MISSING")
              else EXIT_NOCONV if exc.code=="E_NOCONV" else EXIT_FAIL)
        if args.json:
            _dump({"ok":False,"error":{"code":exc.code,"message":str(exc)}})
            return code
        return _fail("%s: %s"%(exc.code,exc),code)
    if args.json:
        _dump(data)
    else:
        print("固定空腔 C-PCM/B3LYP 静态电子极化率：外场仅耦合溶质，表面电荷随密度重新平衡。")
        for k,label in (("gas","真空"),("equilibrium","C-PCM")):
            print("%s（迹均值 %.10g a.u.）"%(label,data[k]["mean_alpha_au"]))
            for r in data[k]["alpha_au"]:
                print("  "+" ".join("%+.10g"%x for x in r))
        print("不是宏观溶剂响应、SMD 或实验谱。")
    return EXIT_OK


def cmd_tda_hessian(args):
    from . import tda_numeric_hessian as calc
    try:
        value = calc.run(args.input, pyscf_python=args.pyscf_python, timeout=args.timeout)
    except calc.HessianError as exc:
        code = EXIT_USAGE if exc.code in ("E_USAGE", "E_INPUT", "E_ENGINE_MISSING") else EXIT_FAIL
        if args.json:
            _dump({"ok": False, "error": {"code": exc.code, "message": str(exc)}})
            return code
        return _fail("%s: %s" % (exc.code, exc), code)
    if args.json:
        _dump(value)
    else:
        print("固定构型 RHF–TDA 首个隔离单重态的数值笛卡尔 Hessian（非振动频率）。")
        print("可靠跟踪的位移数：%d；用 --json 获取矩阵、解析梯度及波函数重叠。" %
              value["displacement_count"])
    return EXIT_OK


def cmd_uccsdt_hessian(args):
    from . import uccsdt_numeric_hessian as calc
    try:
        solver=getattr(args,"solver",None)
        if solver is None:
            result = calc.run(args.input,pyscf_python=args.pyscf_python,timeout=args.timeout)
        else:
            result = calc.run(args.input,pyscf_python=args.pyscf_python,timeout=args.timeout,solver=solver)
    except calc.HessianError as exc:
        code = EXIT_USAGE if exc.code in ("E_USAGE","E_INPUT","E_ENGINE_MISSING") else EXIT_FAIL
        if args.json:
            _dump({"ok":False,"error":{"code":exc.code,"message":str(exc)}})
            return code
        return _fail("%s: %s" % (exc.code,exc),code)
    if args.json:
        _dump(result)
    else:
        print("固定构型 UCCSD(T) 数值笛卡尔 Hessian（非解析 Hessian、非频率）。")
        print("使用 %d 个有自旋和耦合簇振幅续接证据的位移点。" % result["displacement_count"])
    return EXIT_OK


def cmd_pbc_bands(args):
    from . import pbc_bands
    try:
        result = pbc_bands.run(args.input,pyscf_python=args.pyscf_python,timeout=args.timeout)
    except pbc_bands.PBCError as exc:
        code = EXIT_USAGE if exc.code in ("E_USAGE","E_INPUT","E_ENGINE_MISSING") else EXIT_FAIL
        if args.json:
            _dump({"ok":False,"error":{"code":exc.code,"message":str(exc)}})
            return code
        return _fail("%s: %s"%(exc.code,exc),code)
    if args.json:
        _dump(result)
    else:
        print("周期 PBE 固定密度 Kohn–Sham 本征值（Ha，未平移的原生能量参照）")
        print("只报告指定点；不插值，不判定带隙或金属性。")
        for row in result["path_points"]:
            print("%s  %s  %s"%(row["label"],row["scaled"]," ".join("%.9f"%v for v in row["eigenvalues_hartree"])))
    return EXIT_OK


def cmd_pbc_dos_rebin(args):
    from . import pbc_dos_rebin
    try:
        result = pbc_dos_rebin.run(args.input,source_sha256=args.source_sha256,
                                   sigma_ev=args.sigma_ev,window_ev=args.window_ev,bins=args.bins)
    except pbc_dos_rebin.PBCError as exc:
        if args.json:
            _dump({"ok":False,"error":{"code":exc.code,"message":str(exc)}})
            return EXIT_USAGE
        return _fail("%s: %s"%(exc.code,exc),EXIT_USAGE)
    if not args.json:
        print("# 仅重绘导入的数值；已复核矩阵与积分，不验证原始来源，未进行新 SCF。")
        print("# source_sha256="+result["source_sha256"])
    return _print_pbc_dos(result,args.json)


def cmd_pbc_dos(args):
    from . import pbc_dos
    try:
        result = pbc_dos.run(args.input,pyscf_python=args.pyscf_python,timeout=args.timeout)
    except pbc_dos.PBCError as exc:
        code = EXIT_USAGE if exc.code in ("E_USAGE","E_INPUT","E_ENGINE_MISSING") else EXIT_FAIL
        if args.json:
            _dump({"ok":False,"error":{"code":exc.code,"message":str(exc)}})
            return code
        return _fail("%s: %s"%(exc.code,exc),code)
    return _print_pbc_dos(result,args.json)


def _print_pbc_dos(result,as_json):
    if as_json:
        _dump(result)
    else:
        print("# 采样态密度（态/eV/输入晶胞，双自旋），以采样最高占据态为零；非连续极限或材料带隙。")
        print("# sigma_eV=%.8g  低/高两端窗外态数=%.9g/%.9g"%(result["request"]["sigma_ev"],
            result["total"]["below_states"],result["total"]["above_states"]))
        atoms = result["atoms"]
        print("left_eV,right_eV,total,"+",".join("%s%d"%(r["symbol"],r["atom_index"]) for r in atoms))
        grid = result["energy_edges_ev"]
        for i,(lo,hi) in enumerate(zip(grid,grid[1:])):
            print(",".join("%.12g"%v for v in [lo,hi,result["total"]["states_per_ev"][i],
                                            *(r["states_per_ev"][i] for r in atoms)]))
    return EXIT_OK


def cmd_pbc_sampling_check(args):
    from . import pbc_sampling
    try:
        result = pbc_sampling.run(args.input,pyscf_python=args.pyscf_python,timeout=args.timeout)
    except pbc_sampling.PBCError as exc:
        code = EXIT_USAGE if exc.code in ("E_USAGE","E_INPUT","E_ENGINE_MISSING") else EXIT_FAIL
        if args.json:
            _dump({"ok":False,"error":{"code":exc.code,"message":str(exc)}})
            return code
        return _fail("%s: %s"%(exc.code,exc),code)
    if args.json:
        _dump(result)
    else:
        print("周期 PBE/KRKS 双网格检查：每个组合独立自洽，能量单位 Ha/输入晶胞")
        for row in result["points"]:
            print("FFT/XC %s  k %s  E %.12f"%(row["cell_mesh"],row["kmesh"],row["energy_hartree_per_cell"]))
        print("差分（后者减前者）：能量 Ha/晶胞；价电子低频密度差为 26 项傅里叶系数的二范数，单位 e")
        for label,d in result["contrasts"].items():
            print("%s: %+.10g  %.8g"%(label,d["energy_hartree_per_cell"],d["low_mode_l2_electrons"]))
        print("mixed 为两种实空间网格上的 k 网格差分之差。仅供比较，不判定收敛或材料带隙。")
    return EXIT_OK


def cmd_pbc_kmesh_sp(args):
    from . import pbc_kmesh

    try:
        result = pbc_kmesh.run(args.input, pyscf_python=args.pyscf_python, timeout=args.timeout)
    except pbc_kmesh.PBCError as exc:
        code = EXIT_USAGE if exc.code in ("E_USAGE", "E_INPUT", "E_ENGINE_MISSING") else EXIT_FAIL
        if args.json:
            _dump({"ok": False, "error": {"code": exc.code, "message": str(exc)}})
            return code
        return _fail("%s: %s" % (exc.code, exc), code)
    if args.json:
        _dump(result)
    else:
        print("三维周期 Γ 中心均匀网格 PBE/KRKS（CPU；无对称性约化）")
        print("k 网格：%s，%d 点均匀权重" % (" × ".join(map(str,result["kmesh"])),result["nkpoints"]))
        print("能量（每个输入晶胞）：%.12f Ha" % result["energy_hartree_per_cell"])
        print("仅当前 k 网格及实空间网格；不表示体相或能带收敛。")
    return EXIT_OK


def cmd_fci_diatomic_positive_box_anharmonic(args):
    from . import fci_diatomic_positive_box_anharmonic as E
    try:
        r=E.run(args.input)
    except E.Error as e:
        if args.json:print(json.dumps({"ok":False,"error":{"code":e.code,"message":str(e)}}))
        else:print(f"{e.code}: {e}",file=sys.stderr)
        return {"E_INPUT":1,"E_ENGINE_MISSING":2,"E_NOCONV":3}.get(e.code,4)
    if args.json:print(json.dumps(r,allow_nan=False,indent=2))
    else:
        print("Model: positive-bond finite-box 1D anharmonic radial levels and variable dipole.")
        print("Finite Dirichlet-box model only; no global bound state, physical spectrum or rate.")
        print(f"Authenticated box: {r['positive_finite_box_bohr']} Bohr.")
        for p in r["lines"]:
            print(f"lower v={p['final_v']}: {p['positive_finite_box_photon_energy_eV']:.9g} eV, finite-box dipole strength {p['squared_finite_box_model_strength_e2_Bohr2']:.9g} e^2 Bohr^2")
    return 0


def cmd_fci_diatomic_harmonic_noncondon(args):
    from . import fci_diatomic_harmonic_noncondon as E
    try:
        r=E.run(args.input)
    except E.Error as e:
        if args.json:print(json.dumps({"ok":False,"error":{"code":e.code,"message":str(e)}}))
        else:print(f"{e.code}: {e}",file=sys.stderr)
        return {"E_INPUT":1,"E_ENGINE_MISSING":2,"E_NOCONV":3}.get(e.code,4)
    if args.json:print(json.dumps(r,allow_nan=False,indent=2))
    else:
        print("Model: bounded R-dependent dipole on authenticated paired harmonic stretches.")
        print("Harmonic 0-0 estimate only; no quantitative physical spectrum, rate or lifetime.")
        print(f"Harmonic 0-0: {r['model_harmonic_0_0_eV']:.9g} eV.")
        for p in r["lines"]:
            print(f"lower v={p['final_v']}: {p['photon_model_eV']:.9g} eV, model dipole strength {p['squared_truncated_model_dipole_strength_e2_Bohr2']:.9g} e^2 Bohr^2")
    return 0


def cmd_fci_diatomic_harmonic_condon(args):
    from . import fci_diatomic_harmonic_condon as E
    try:
        r=E.run(args.input)
    except E.Error as e:
        if args.json:print(json.dumps({"ok":False,"error":{"code":e.code,"message":str(e)}}))
        else:print(f"{e.code}: {e}",file=sys.stderr)
        return {"E_INPUT":1,"E_ENGINE_MISSING":2,"E_NOCONV":3}.get(e.code,4)
    if args.json:print(json.dumps(r,allow_nan=False,indent=2))
    else:
        print("Model: one-dimensional harmonic Condon progression from paired relaxed singlets.")
        print("Harmonic 0-0 estimate only; no quantitative physical spectrum, rate or lifetime.")
        print(f"Harmonic 0-0: {r['harmonic_0_0_eV']:.9g} eV.")
        for p in r["lines"]:
            print(f"lower v={p['final_v']}: {p['photon_eV']:.9g} eV, FC factor {p['harmonic_FC_factor']:.9g} (not renormalized)")
    return 0


def cmd_fci_relaxed_diatomic_emission(args):
    from . import fci_relaxed_diatomic_emission as E
    try:
        r=E.run(args.input)
    except E.Error as e:
        if args.json:print(json.dumps({"ok":False,"error":{"code":e.code,"message":str(e)}}))
        else:print(f"{e.code}: {e}",file=sys.stderr)
        return {"E_INPUT":1,"E_ENGINE_MISSING":2,"E_NOCONV":3}.get(e.code,4)
    if args.json:print(json.dumps(r,allow_nan=False,indent=2))
    else:
        print("Resolved vertical electronic emission at a qualified relaxed diatomic FCI geometry.")
        print("Not a vibronic spectrum, adiabatic 0-0 transition or lifetime.")
        for p in r["lines"]:
            print(f"lower singlet {p['lower_singlet_ordinal']}: {p['photon_energy_eV']:.9g} eV, {p['vacuum_wavelength_nm']:.9g} nm, dipole strength {p['electronic_dipole_strength_e2_Bohr2']:.9g} e^2 Bohr^2")
    return 0


def cmd_fci_relaxed_group_emission(args):
    from . import fci_relaxed_group_emission as E
    try:
        r=E.run(args.input)
    except E.Error as e:
        if args.json:print(json.dumps({"ok":False,"error":{"code":e.code,"message":str(e)}}))
        else:print(f"{e.code}: {e}",file=sys.stderr)
        return {"E_INPUT":1,"E_ENGINE_MISSING":2,"E_NOCONV":3}.get(e.code,4)
    if args.json:print(json.dumps(r,allow_nan=False,indent=2))
    else:
        print("Grouped vertical electronic emission sticks at a numerically relaxed upper singlet FCI geometry.")
        print("Not a vibronic spectrum, adiabatic 0-0 transition or lifetime.")
        for p in r["lines"]:
            print(f"{p['lower_spatial_electronic_irrep']} (rank {p['lower_rank']}): {p['photon_energy_eV']:.9g} eV, {p['vacuum_wavelength_nm']:.9g} nm, dipole strength {p['trace_dipole_strength_e2_Bohr2']:.9g} e^2 Bohr^2")
    return 0


def cmd_fci_singlet_vertical_emission(args):
    from . import fci_singlet_vertical_emission as E
    try:
        r=E.run(args.input)
    except E.Error as exc:
        if args.json:
            print(json.dumps({"ok":False,"error":{"code":exc.code,"message":str(exc)}}))
        else:
            print(f"{exc.code}: {exc}",file=sys.stderr)
        return {"E_INPUT":1,"E_ENGINE_MISSING":2,"E_NOCONV":3}.get(exc.code,4)
    if args.json:
        print(json.dumps(r,allow_nan=False,indent=2))
    else:
        print("Singlet FCI/STO-3G vertical electronic emission, same geometry")
        print("Photon %.8f eV (%.8f nm); dipole strength %.9g e^2 bohr^2" %
              (r["energy_eV"],r["vacuum_wavelength_nm"],r["dipole_strength_e2_bohr2"]))
        print("Vacuum Einstein A %.9g s^-1" % r["vacuum_spontaneous_einstein_A_s_inverse"])
    return 0


def cmd_fci_singlet_harmonic_00(args):
    from . import fci_singlet_harmonic_00 as E
    try:
        r=E.run(args.input)
    except E.Error as exc:
        if args.json:
            print(json.dumps({"ok":False,"error":{"code":exc.code,"message":str(exc)}}))
        else:
            print(f"{exc.code}: {exc}",file=sys.stderr)
        return {"E_INPUT":1,"E_ENGINE_MISSING":2,"E_NOCONV":3}.get(exc.code,4)
    if args.json:
        print(json.dumps(r,allow_nan=False,indent=2))
    else:
        print("Two-minimum singlet FCI/STO-3G harmonic 0-0 energy")
        print("0-0 %.8f eV (%.6f cm^-1); electronic %.9f Ha; zero-point correction %.9f Ha" %
              (r["harmonic_0_0_energy_ev"],r["harmonic_0_0_wavenumber_cm_inverse"],
               r["adiabatic_electronic_difference_hartree"],r["zero_point_energy_difference_hartree"]))
    return 0


def cmd_fci_singlet_excited_ir(args):
    from . import fci_singlet_excited_ir as E
    try:
        r=E.run(args.input)
    except E.Error as exc:
        if args.json:
            print(json.dumps({"ok":False,"error":{"code":exc.code,"message":str(exc)}}))
        else:
            print(f"{exc.code}: {exc}",file=sys.stderr)
        return {"E_INPUT":1,"E_ENGINE_MISSING":2,"E_NOCONV":3}.get(exc.code,4)
    if args.json:
        print(json.dumps(r,allow_nan=False,indent=2))
    else:
        print("Intrastate harmonic IR of a qualified excited singlet FCI/STO-3G minimum")
        for group in r["mode_groups"]:
            print("%s cm^-1; multiplicity %d; summed integrated intensity %.8g km/mol" %
                  (", ".join("%.6f"%v for v in group["wavenumbers_cm_inverse"]),
                   group["group_size"],group["summed_IR_intensity_km_per_mol"]))
            print("  Finite-amplitude check: %s" % group["finite_amplitude_locality_check"]["finite_amplitude_diagnostic"])
    return 0


def cmd_fci_singlet_anharmonic_e(args):
    from . import fci_singlet_anharmonic_e as E
    try:
        r=E.run(args.input)
    except E.Error as exc:
        if args.json:
            print(json.dumps({"ok":False,"error":{"code":exc.code,"message":str(exc)}}))
        else:
            print(f"{exc.code}: {exc}",file=sys.stderr)
        return {"E_INPUT":1,"E_ENGINE_MISSING":2,"E_NOCONV":3}.get(exc.code,4)
    if args.json:
        print(json.dumps(r,allow_nan=False,indent=2))
    else:
        print("2D breathing-frozen anharmonic E-group transition, FCI/STO-3G sheet")
        q=r["final_disk_transition"]
        print("%.8f cm^-1; group multiplicity 2; summed strength %.9g e^2 bohr^2" %
              (r["group_wavenumber_cm_inverse"],q["summed_dipole_strength_e2_bohr2"]))
        print("Reduction only: not a full molecular vibrational spectrum.")
    return 0


def cmd_fci_singlet_mixed_isotope_e(args):
    from . import fci_singlet_mixed_isotope_e as E
    try:
        r=E.run(args.input)
    except E.Error as exc:
        if args.json:
            print(json.dumps({"ok":False,"error":{"code":exc.code,"message":str(exc)}}))
        else:
            print(f"{exc.code}: {exc}",file=sys.stderr)
        return {"E_INPUT":1,"E_ENGINE_MISSING":2,"E_NOCONV":3}.get(exc.code,4)
    if args.json:
        print(json.dumps(r,allow_nan=False,indent=2))
    else:
        print("Mixed-isotope 2D breathing-frozen split transitions, FCI/STO-3G sheet")
        q=r["final_disk_transition"]
        for line in q["two_lowest_transitions"]:
            print("%.7f cm^-1; isotope-reflection parity %+d; strength %.8g e^2 bohr^2" %
                  (line["wavenumber_cm_inverse"],line["isotope_reflection_parity"],line["dipole_strength_e2_bohr2"]))
        print("Mode splitting %.7f cm^-1; reduced model only, not a full vibrational spectrum." % r["splitting_cm_inverse"])
    return 0


def cmd_fci_singlet_breathing_e_3d(args):
    from . import fci_singlet_breathing_e_3d as E
    try:
        r=E.run(args.input)
    except E.Error as exc:
        if args.json:
            print(json.dumps({"ok":False,"error":{"code":exc.code,"message":str(exc)}}))
        else:
            print(f"{exc.code}: {exc}",file=sys.stderr)
        return {"E_INPUT":1,"E_ENGINE_MISSING":2,"E_NOCONV":3}.get(exc.code,4)
    if args.json:
        print(json.dumps(r,allow_nan=False,indent=2))
    else:
        print("Breathing-active 3D fixed-frame E-group vibrational transition")
        print("%.8f cm^-1; grouped dipole strength %.8g e^2 bohr^2" %
              (r["transition_wavenumber_cm_inverse"],r["transition"]["group_dipole_strength_e2_bohr2"]))
        print("Three affine internal coordinates; not full rovibrational dynamics.")
    return 0


def cmd_fci_singlet_anharmonic_fc_1d(args):
    from . import fci_singlet_anharmonic_fc_1d as E
    try:
        r=E.run(args.input)
    except E.Error as exc:
        if args.json:
            print(json.dumps({"ok":False,"error":{"code":exc.code,"message":str(exc)}}))
        else:
            print(f"{exc.code}: {exc}",file=sys.stderr)
        return {"E_INPUT":1,"E_ENGINE_MISSING":2,"E_NOCONV":3}.get(exc.code,4)
    if args.json:
        print(json.dumps(r,allow_nan=False,indent=2))
    else:
        print("Paired FCI: one-coordinate anharmonic origin %.9f eV" % r["active_only_anharmonic_00_eV"])
        print("Resolved finite-domain nuclear sticks: %d emission, %d absorption." %
              (len(r["emission"]["sticks"]),len(r["absorption"]["sticks"])))
        if r["basis_analytic_equilateral_homonuclear_snap"]:
            print("Exactly equilateral slice: electric-dipole dark; overlap sticks are not optical peaks.")
        print("Two orthogonal vibrational coordinates are frozen; no frozen zero-point energy included.")
    return 0


def cmd_fci_singlet_triatomic(args):
    from . import fci_singlet_triatomic as F
    try:
        result=F.run(args.input)
    except F.Error as exc:
        if args.json:
            print(json.dumps({"ok":False,"error":{"code":exc.code,"message":str(exc)}}))
        else:
            print(f"{exc.code}: {exc}",file=sys.stderr)
        return {"E_INPUT":1,"E_ENGINE_MISSING":2,"E_NOCONV":3}.get(exc.code,4)
    if args.json:
        print(json.dumps(result,allow_nan=False,indent=2))
    else:
        print("Excited singlet FCI/STO-3G: all three internal coordinates relaxed.")
        print("Final sides (bohr): %.8f %.8f %.8f" % tuple(result["final_lengths_bohr"]))
        print("Final angle %.9f deg; energy %.12f Ha." % (result["final_angle_deg"],result["final_energy_hartree"]))
    return 0


def cmd_fci_singlet_plane(args):
    from . import fci_singlet_plane as F
    try:
        result=F.run(args.input)
    except F.Error as exc:
        if args.json:
            print(json.dumps({"ok":False,"error":{"code":exc.code,"message":str(exc)}}))
        else:
            print(f"{exc.code}: {exc}",file=sys.stderr)
        return {"E_INPUT":1,"E_ENGINE_MISSING":2,"E_NOCONV":3}.get(exc.code,4)
    if args.json:
        print(json.dumps(result,allow_nan=False,indent=2))
    else:
        print("Excited singlet FCI/STO-3G: constrained two-bond local minimum")
        print("Lengths (bohr): %.8f, %.8f"%tuple(result["final_bonds_bohr"]))
        print("Energy (hartree): %.11f; angle and orbital basis model fixed."%result["final_energy_hartree"])
    return 0


def cmd_eom_bond_relax(args):
    from . import eom_bond_relax as R
    try:
        result=R.run(args.input,pyscf_python=args.pyscf_python,timeout=args.timeout)
    except R.Error as exc:
        if args.json:
            print(json.dumps({"ok":False,"error":{"code":exc.code,"message":str(exc)}},ensure_ascii=False))
        else:
            print(f"{exc.code}: {exc}",file=sys.stderr)
        return {"E_USAGE":1,"E_INPUT":1,"E_ENGINE_MISSING":2,"E_NOCONV":3,"E_TIMEOUT":4,"E_CANCELLED":130}.get(exc.code,4)
    if args.json:
        print(json.dumps(result,ensure_ascii=False,indent=2))
    else:
        s=result["summary"]
        print("EOM-EE-CCSD 单重态沿指定输入键轴的约束局部极小值（不是无约束极小值）")
        print("键长 %.9f → %.9f bohr；曲率 %.9g Ha/bohr²" %
              (s["initial_length_bohr"],s["final_length_bohr"],s["final_path_curvature_hartree_per_bohr2"]))
        print("路径外梯度范数 %.9g Ha/bohr；其余原子与轴方向固定。" %
              s["off_path_full_gradient_norm_hartree_per_bohr"])
    return 0


def cmd_eom_two_electron_geometry(args):
    from . import eom_two_electron_geometry as E
    try:
        r=E.run(args.input,pyscf_python=args.pyscf_python,timeout=args.timeout)
    except E.Error as exc:
        if args.json:
            print(json.dumps({"ok":False,"error":{"code":exc.code,"message":str(exc)}}))
        else:
            print(f"{exc.code}: {exc}",file=sys.stderr)
        return {"E_INPUT":1,"E_ENGINE_MISSING":2,"E_NOCONV":3,"E_TIMEOUT":124}.get(exc.code,4)
    if args.json:
        print(json.dumps(r,allow_nan=False,indent=2))
    else:
        print("Exact two-electron EOM-CCSD: %d guarded all-coordinate descent steps" % len(r["accepted_steps"]))
        print("Excited energy at final geometry %.10f Ha; no minimum claimed." % r["final_native_excited_energy_hartree"])
    return 0


def cmd_eom_four_electron_segment(args):
    from . import eom_four_electron_segment as E
    try:
        r=E.run(args.input,pyscf_python=args.pyscf_python,timeout=args.timeout)
    except E.Error as exc:
        if args.json:
            print(json.dumps({"ok":False,"error":{"code":exc.code,"message":str(exc)}}))
        else:
            print(f"{exc.code}: {exc}",file=sys.stderr)
        return {"E_INPUT":1,"E_ENGINE_MISSING":2,"E_NOCONV":3,"E_TIMEOUT":124}.get(exc.code,4)
    if args.json:
        print(json.dumps(r,allow_nan=False,indent=2))
    else:
        print("Four-electron singlet CCSD/EOM path: %d linked cells" % r["path_cells_accepted"])
        print("Excited total energy change %.10f Ha; this is a path, not an optimization." % r["initial_to_final_excited_total_change_hartree"])
    return 0


def cmd_eom_four_electron_cartesian(args):
    from . import eom_four_electron_descent as E
    try:
        r=E.run(args.input,pyscf_python=args.pyscf_python,timeout=args.timeout)
    except E.Error as exc:
        if args.json:
            print(json.dumps({"ok":False,"error":{"code":exc.code,"message":str(exc)}}))
        else:
            print(f"{exc.code}: {exc}",file=sys.stderr)
        return {"E_INPUT":1,"E_ENGINE_MISSING":2,"E_NOCONV":3,"E_TIMEOUT":124}.get(exc.code,4)
    if args.json:
        print(json.dumps(r,allow_nan=False,indent=2))
    else:
        print("Four-electron analytic Cartesian adjoint: %d accepted generated steps" % len(r["accepted_steps"]))
        print("Final excited total energy %.10f Ha; no minimum claimed." % r["final_excited_total_hartree"])
    return 0


def cmd_cartesian_sp_integrals(args):
    from . import cartesian_sp_integrals_public as E
    try:
        r=E.run(args.input,pyscf_python=args.pyscf_python,timeout=args.timeout)
    except E.Error as exc:
        if args.json:
            print(json.dumps({"ok":False,"error":{"code":exc.code,"message":str(exc)}}))
        else:
            print(f"{exc.code}: {exc}",file=sys.stderr)
        return {"E_INPUT":1,"E_ENGINE_MISSING":2,"E_NOCONV":3,"E_TIMEOUT":124}.get(exc.code,4)
    if args.json:
        print(json.dumps(r,allow_nan=False,indent=2))
    else:
        print("Core and electron repulsion integrals: %d Cartesian s/p AOs" % len(r["ao_order"]))
        print("Native AO tensors, derivatives and remainder bounds; no electronic state solved.")
    return 0


def cmd_sparse_four_electron_ccsd_eom(args):
    from . import sparse_four_electron_public as E
    try:
        r=E.run(args.input,pyscf_python=args.pyscf_python,timeout=args.timeout)
    except E.Error as exc:
        if args.json:
            print(json.dumps({"ok":False,"error":{"code":exc.code,"message":str(exc)}}))
        else:
            print(f"{exc.code}: {exc}",file=sys.stderr)
        return {"E_INPUT":1,"E_ENGINE_MISSING":2,"E_NOCONV":3,"E_TIMEOUT":124}.get(exc.code,4)
    if args.json:
        print(json.dumps(r,allow_nan=False,indent=2))
    else:
        print("%d determinants; %d projected singlet SD amplitudes" % (r["determinant_dimension_ms0"],r["spin_singlet_SD_dimension"]))
        print("Excited total energy %.10f Ha; fixed nuclei, no gradient claimed." % r["excited_total_hartree"])
    return 0

def cmd_sparse_six_electron_ccsd_eom(args):
    from . import sparse_six_electron_public as E
    try:
        r=E.run(args.input,pyscf_python=args.pyscf_python,timeout=args.timeout)
    except E.Error as exc:
        if args.json:
            print(json.dumps({"ok":False,"error":{"code":exc.code,"message":str(exc)}}))
        else:
            print(f"{exc.code}: {exc}",file=sys.stderr)
        return {"E_INPUT":1,"E_ENGINE_MISSING":2,"E_NOCONV":3,"E_TIMEOUT":124}.get(exc.code,4)
    if args.json:
        print(json.dumps(r,allow_nan=False,indent=2))
    else:
        print("%d determinants; %d projected singlet SD amplitudes" % (r["determinant_dimension_ms0"],r["spin_singlet_SD_dimension"]))
        print("Excited total energy %.10f Ha; fixed nuclei, no gradient claimed." % r["excited_total_hartree"])
    return 0

def cmd_sparse_six_electron_eom_nuclear(args):
    from . import sparse_six_electron_nuclear as E
    try:
        r=E.run(args.input,pyscf_python=args.pyscf_python,timeout=args.timeout)
    except E.Error as exc:
        if args.json:
            print(json.dumps({"ok":False,"error":{"code":exc.code,"message":str(exc)}}))
        else:
            print(f"{exc.code}: {exc}",file=sys.stderr)
        return {"E_INPUT":1,"E_ENGINE_MISSING":2,"E_NOCONV":3,"E_TIMEOUT":124}.get(exc.code,4)
    if args.json:
        print(json.dumps(r,allow_nan=False,indent=2))
    else:
        print("Analytic EOM nuclear gradient: %d Cartesian components." % r["cartesian_components"])
        print("Excited total energy %.10f Ha; local fixed-geometry nuclear gradient, no optimization claimed." % r["excited_total_hartree"])
    return 0


def cmd_sparse_six_electron_sp_resolve_root(args):
    from . import eom_six_electron_sp_selection as E
    try:
        r=E.resolve(args.input,pyscf_python=args.pyscf_python,timeout=args.timeout,certificate_out=args.certificate_out)
    except E.Error as exc:
        if args.json:
            print(json.dumps({"ok":False,"error":{"code":exc.code,"message":str(exc)}}))
        else:
            print(f"{exc.code}: {exc}",file=sys.stderr)
        return {"E_INPUT":1,"E_ENGINE_MISSING":2,"E_NOCONV":3,"E_TIMEOUT":124}.get(exc.code,4)
    if args.json:
        print(json.dumps(r,allow_nan=False,indent=2))
    else:
        print(f"Initial singlet rank {r['original_select_rank']} uniquely certified in the requested Hartree window.")
    return 0


def cmd_sparse_six_electron_sp_selected_opt(args):
    from . import eom_six_electron_sp_selection as E
    try:
        r=E.selected_run(args.certificate,certificate_sha256=args.certificate_sha256,
                         pyscf_python=args.pyscf_python,timeout=args.timeout,accepted_step_limit=args.accepted_step_limit,
                         checkpoint_in=args.checkpoint_in,checkpoint_sha256=args.checkpoint_sha256,checkpoint_out=args.checkpoint_out)
    except E.Error as exc:
        if args.json:
            print(json.dumps({"ok":False,"error":{"code":exc.code,"message":str(exc)}}))
        else:
            print(f"{exc.code}: {exc}",file=sys.stderr)
        return {"E_INPUT":1,"E_ENGINE_MISSING":2,"E_NOCONV":3,"E_TIMEOUT":124}.get(exc.code,4)
    if args.json:
        print(json.dumps(r,allow_nan=False,indent=2))
    else:
        print(f"{r['status']}: {r['accepted_steps']} guarded steps on the original selected root; no minimum certified.")
        print(f"Selected checkpoint SHA-256: {r['checkpoint_sha256']}")
    return 3 if r['status'] in ("step_not_qualified","gradient_bound_unresolved") else 0


def cmd_sparse_six_electron_sp_selected_optical(args):
    from . import eom_six_electron_sp_optical as E
    try:
        r=E.run(args.certificate,args.checkpoint,certificate_sha256=args.certificate_sha256,
                checkpoint_sha256=args.checkpoint_sha256,pyscf_python=args.pyscf_python,timeout=args.timeout)
    except E.Error as exc:
        if args.json:
            print(json.dumps({"ok":False,"error":{"code":exc.code,"message":str(exc)}}))
        else:
            print(f"{exc.code}: {exc}",file=sys.stderr)
        return {"E_INPUT":1,"E_ENGINE_MISSING":2,"E_NOCONV":3,"E_TIMEOUT":124}.get(exc.code,4)
    if args.json:
        print(json.dumps(r,allow_nan=False,indent=2))
    else:
        v=r['vertical']
        print(f"Same-geometry vertical EOM line: {v['photon_energy_ev']:.9f} eV, {v['vacuum_wavelength_nm']:.8f} nm in vacuum.")
        print("Length-gauge EOM transition product; not relaxed emission, rate, or spectrum.")
    return 0


def cmd_sparse_six_electron_sp_selected_stationary(args):
    from . import eom_six_electron_sp_stationary as E
    try:
        r=E.run(args.certificate,certificate_sha256=args.certificate_sha256,pyscf_python=args.pyscf_python,
                gradient_tolerance=args.gradient_tolerance,max_accepted_steps=args.max_accepted_steps,
                initial_trust_bohr=args.initial_trust_bohr,timeout=args.timeout)
    except E.Error as exc:
        if args.json:
            print(json.dumps({"ok":False,"error":{"code":exc.code,"message":str(exc)}}))
        else:
            print(f"{exc.code}: {exc}",file=sys.stderr)
        return {"E_INPUT":1,"E_ENGINE_MISSING":2,"E_NOCONV":3,"E_TIMEOUT":124}.get(exc.code,4)
    if args.json:
        print(json.dumps(r,allow_nan=False,indent=2))
    else:
        print(f"{r['stationary_gradient_status']}: {r['accepted_steps']} accepted adaptive steps; no minimum inferred.")
        print(f"Three-internal-coordinate gradient norm enclosure (Ha/Bohr): {r['final_three_direction_gradient_norm_interval_hartree_per_bohr']}.")
    return 0 if r['stationary_gradient_status']=="full_internal_gradient_tolerance_met" else 3


def cmd_sparse_six_electron_sp_selected_stationary_coherent(args):
    from . import eom_six_electron_sp_stationary_coherent as E
    try:
        r=E.run(args.certificate,certificate_sha256=args.certificate_sha256,pyscf_python=args.pyscf_python,
                gradient_tolerance=args.gradient_tolerance,max_accepted_steps=args.max_accepted_steps,
                initial_trust_bohr=args.initial_trust_bohr,timeout=args.timeout)
    except E.Error as exc:
        if args.json:
            print(json.dumps({"ok":False,"error":{"code":exc.code,"message":str(exc)}}))
        else:
            print(f"{exc.code}: {exc}",file=sys.stderr)
        return {"E_INPUT":1,"E_ENGINE_MISSING":2,"E_NOCONV":3,"E_TIMEOUT":124}.get(exc.code,4)
    if args.json:
        print(json.dumps(r,allow_nan=False,indent=2))
    else:
        print(f"{r['stationary_gradient_status']}: {r['accepted_steps']} accepted adaptive steps with coherent whole-cell proof; no minimum inferred.")
        print(f"Three-internal-coordinate gradient norm enclosure (Ha/Bohr): {r['final_three_direction_gradient_norm_interval_hartree_per_bohr']}.")
    return 0 if r['stationary_gradient_status']=="full_internal_gradient_tolerance_met" else 3


def cmd_sparse_six_electron_sp_selected_stationary_terminal(args):
    from . import eom_six_electron_sp_stationary_terminal as E
    try:
        r=E.run(args.certificate,args.path,certificate_sha256=args.certificate_sha256,
                path_sha256=args.path_sha256,pyscf_python=args.pyscf_python,timeout=args.timeout)
    except E.Error as exc:
        if args.json:
            print(json.dumps({"ok":False,"error":{"code":exc.code,"message":str(exc)}}))
        else:
            print(f"{exc.code}: {exc}",file=sys.stderr)
        return {"E_INPUT":1,"E_ENGINE_MISSING":2,"E_NOCONV":3,"E_TIMEOUT":124}.get(exc.code,4)
    if args.json:
        print(json.dumps(r,allow_nan=False,indent=2))
    else:
        print(f"{r['status']}: same terminal geometry, no exact zero or minimum certified.")
        print(f"Three-internal-coordinate norm (Ha/Bohr): {r['final_norm_interval_hartree_per_bohr']}.")
    return 0 if r['status']==E.PASSED else 3


def cmd_sparse_six_electron_sp_selected_local_harmonic(args):
    from . import eom_six_electron_sp_local_harmonic as E
    try:
        r=E.run(args.certificate,args.path,args.terminal,certificate_sha256=args.certificate_sha256,
                path_sha256=args.path_sha256,terminal_sha256=args.terminal_sha256,
                isotope_sets=args.isotopes,pyscf_python=args.pyscf_python,timeout=args.timeout)
    except E.Error as exc:
        if args.json:
            print(json.dumps({"ok":False,"error":{"code":exc.code,"message":str(exc)}}))
        else:
            print(f"{exc.code}: {exc}",file=sys.stderr)
        return {"E_INPUT":1,"E_ENGINE_MISSING":2,"E_NOCONV":3,"E_TIMEOUT":124}.get(exc.code,4)
    if args.json:
        print(json.dumps(r,allow_nan=False,indent=2))
    else:
        print("Local projected numerical harmonic estimates, cm^-1. Not an exact stationary minimum.")
        for v in r['mass_projections']:
            print(f"{v['isotope_mass_numbers']}: {v['modeled_harmonic_wavenumber_cm_minus1']}")
    return 0


def cmd_sparse_six_electron_sp_selected_local_optical_coupling(args):
    from . import eom_six_electron_sp_local_optical_coupling as E
    try:
        r=E.run(args.certificate,args.path,args.terminal,args.harmonic,certificate_sha256=args.certificate_sha256,
                path_sha256=args.path_sha256,terminal_sha256=args.terminal_sha256,harmonic_sha256=args.harmonic_sha256,
                pyscf_python=args.pyscf_python,timeout=args.timeout)
    except E.Error as exc:
        if args.json:print(json.dumps({"ok":False,"error":{"code":exc.code,"message":str(exc)}}))
        else:print(f"{exc.code}: {exc}",file=sys.stderr)
        return {"E_INPUT":1,"E_ENGINE_MISSING":2,"E_NOCONV":3,"E_TIMEOUT":124}.get(exc.code,4)
    if args.json:
        print(json.dumps(r,allow_nan=False,indent=2))
    else:
        print("Local numerical EOM dipole/dyad/gap slopes; not a spectrum or relaxed emission.")
        for row in r['mass_weighted_mode_derivatives']:
            values=[m['signed_oscillator_contraction_slope_per_sqrt_u_bohr'] for m in row['modes']]
            print(f"{row['isotope_mass_numbers']}: {values}")
    return 0


def cmd_sparse_ten_electron_sp_eom_triplet_two_chords(args):
    from . import sparse_ten_electron_sp_triplet_recovery_public as E
    try:
        r=E.run(args.source,prior_sha256=args.prior_sha256,from_fresh_task=args.from_fresh_task,
                next_max_atom_displacement_bohr=args.next_max_atom_displacement_bohr,
                next_proof_node_budget=args.next_proof_node_budget,pyscf_python=args.pyscf_python,timeout=args.timeout)
    except E.Error as e:
        if args.json:print(json.dumps({"ok":False,"error":{"code":e.code,"message":str(e)}}))
        else:print(f"{e.code}: {e}",file=sys.stderr)
        return {"E_INPUT":1,"E_ENGINE_MISSING":2,"E_NOCONV":3,"E_TIMEOUT":124}.get(e.code,4)
    if args.json:print(json.dumps(r,allow_nan=False,indent=2))
    else:
        print("Two enclosed same-triplet descent chords; no geometry convergence or minimum asserted.")
        print(f"Combined modeled triplet energy change: {r['total_energy_change_both_chords_Ha']:.10g} Ha")
    return 0


def cmd_sparse_ten_electron_sp_singlet_stark_curvature(args):
    from . import sparse_ten_electron_sp_singlet_stark_curvature_public as E
    try:
        r=E.run(args.path,args.stark,path_sha256=args.path_sha256,stark_sha256=args.stark_sha256,
                pyscf_python=args.pyscf_python,timeout=args.timeout)
    except E.Error as e:
        if args.json:print(json.dumps({"ok":False,"error":{"code":e.code,"message":str(e)}}))
        else:print(f"{e.code}: {e}",file=sys.stderr)
        return {"E_INPUT":1,"E_ENGINE_MISSING":2,"E_NOCONV":3,"E_TIMEOUT":124}.get(e.code,4)
    if args.json:print(json.dumps(r,allow_nan=False,indent=2))
    else:
        print("Analytic fixed-direction singlet gap curvature, not a tensor or an optical signal.")
        for p in r["points"]:
            x=p["native_analytic_curvature"]["excitation_second_Ha_per_au2"]
            print(f"{p['role']}: {x:.12g} Ha/(atomic unit of field)^2")
    return 0


def cmd_sparse_ten_electron_sp_singlet_stark(args):
    from . import sparse_ten_electron_sp_singlet_stark_public as E
    try:
        r=E.run(args.path,path_sha256=args.path_sha256,node_index=args.node,field_direction=args.field_direction,
             field_halfwidth_au=args.field_halfwidth_au,sample_field_au=args.sample_field_au,
             pyscf_python=args.pyscf_python,timeout=args.timeout)
    except E.Error as e:
        if args.json:print(json.dumps({"ok":False,"error":{"code":e.code,"message":str(e)}}))
        else:print(f"{e.code}: {e}",file=sys.stderr)
        return {"E_INPUT":1,"E_ENGINE_MISSING":2,"E_NOCONV":3,"E_TIMEOUT":124}.get(e.code,4)
    if args.json:print(json.dumps(r,allow_nan=False,indent=2))
    else:
        s=r["static_stark"]["signed_static_derivatives"]["excitation_difference_e_bohr"]
        print("Fixed-nuclei same-singlet static field response (not optical intensity or polarizability).")
        print("Excitation difference of permanent dipoles, e·Bohr: "+", ".join(map(str,s)))
    return 0


def cmd_sparse_ten_electron_sp_singlet_optical(args):
    from . import sparse_ten_electron_sp_singlet_optical_public as E
    try:
        r=E.run(args.path,path_sha256=args.path_sha256,node_indices=args.node,
                pyscf_python=args.pyscf_python,timeout=args.timeout)
    except E.Error as e:
        if args.json:print(json.dumps({"ok":False,"error":{"code":e.code,"message":str(e)}}))
        else:print(f"{e.code}: {e}",file=sys.stderr)
        return {"E_INPUT":1,"E_ENGINE_MISSING":2,"E_NOCONV":3,"E_TIMEOUT":124}.get(e.code,4)
    if args.json:print(json.dumps(r,allow_nan=False,indent=2))
    else:
        print("Same-root 10e singlet vertical length-gauge properties (not relaxed emission or a rate).")
        for w in r["readouts"]:
            print(f"Knot {w['shared_knot_index']}: {w['energy']['vertical_photon_gap_eV']:.10g} eV,"
                  f" signed oscillator contraction {w['optical']['signed_upward_length_gauge_oscillator_contraction']:.10g}")
    return 0


def cmd_sparse_ten_electron_sp_eom_triplet_step(args):
    from . import sparse_ten_electron_sp_triplet_step_public as E
    try:
        r=E.run(args.input,pyscf_python=args.pyscf_python,timeout=args.timeout)
    except E.Error as exc:
        if args.json:print(json.dumps({"ok":False,"error":{"code":exc.code,"message":str(exc)}}))
        else:print(f"{exc.code}: {exc}",file=sys.stderr)
        return {"E_INPUT":1,"E_ENGINE_MISSING":2,"E_NOCONV":3,"E_TIMEOUT":124}.get(exc.code,4)
    if args.json:print(json.dumps(r,allow_nan=False,indent=2))
    else:
        s=r["accepted_chord"]
        print(f"One guarded triplet move (not convergence), Delta E {s['actual_native_energy_change_Ha']:.9g} Ha")
        print(s["landed_geometry_bohr"])
    return 0


def cmd_sparse_ten_electron_sp_eom_triplet_nuclear(args):
    from . import sparse_ten_electron_sp_triplet_public as E
    try:
        r=E.run(args.input,pyscf_python=args.pyscf_python,timeout=args.timeout)
    except E.Error as exc:
        if args.json:print(json.dumps({"ok":False,"error":{"code":exc.code,"message":str(exc)}}))
        else:print(f"{exc.code}: {exc}",file=sys.stderr)
        return {"E_INPUT":1,"E_ENGINE_MISSING":2,"E_NOCONV":3,"E_TIMEOUT":124}.get(exc.code,4)
    if args.json:print(json.dumps(r,allow_nan=False,indent=2))
    else:
        q=r["triplet_analytic_cartesian_response"]
        print(f"Fixed S=1, M_s=0 triplet excitation: {q['selected_triplet_excitation_hartree']:.12g} Hartree")
        print(f"Analytic coupled Cartesian excited total-energy gradient (Hartree/Bohr): {q['cartesian_gradient_hartree_per_bohr']}")
    return 0


def cmd_sparse_ten_electron_sp_eom_step(args):
    from . import sparse_ten_electron_sp_step_public as E
    try:
        r=E.run(args.input,pyscf_python=args.pyscf_python,timeout=args.timeout)
    except E.Error as exc:
        if args.json:print(json.dumps({"ok":False,"error":{"code":exc.code,"message":str(exc)}}))
        else:print(f"{exc.code}: {exc}",file=sys.stderr)
        return {"E_INPUT":1,"E_ENGINE_MISSING":2,"E_NOCONV":3,"E_TIMEOUT":124}.get(exc.code,4)
    if args.json:print(json.dumps(r,allow_nan=False,indent=2))
    else:
        w=r["accepted_chord"]
        print(f"One guarded step (not nuclear convergence); ΔE {w['actual_native_energy_change_Ha']:.8g} Ha.")
        print(w['landed_geometry_bohr'])
    return 0


def cmd_sparse_ten_electron_sp_eom_nuclear(args):
    from . import sparse_ten_electron_sp_public as E
    try:
        r=E.run(args.input,pyscf_python=args.pyscf_python,timeout=args.timeout)
    except E.Error as exc:
        if args.json:print(json.dumps({"ok":False,"error":{"code":exc.code,"message":str(exc)}}))
        else:print(f"{exc.code}: {exc}",file=sys.stderr)
        return {"E_INPUT":1,"E_ENGINE_MISSING":2,"E_NOCONV":3,"E_TIMEOUT":124}.get(exc.code,4)
    if args.json:print(json.dumps(r,allow_nan=False,indent=2))
    else:
        f=r["analytic_excited_total_cartesian_response"]
        print(f"10e singlet excitation: {f['numerical_excitation_energy_hartree']:.12g} Ha")
        print(f"Fixed-point analytic excited total energy gradient (Ha/bohr): {f['cartesian_gradient_hartree_per_bohr']}")
    return 0


def cmd_sparse_six_electron_sp_selected_local_permanent_ir(args):
    from . import eom_six_electron_sp_local_permanent_ir as E
    try:
        r=E.run(args.certificate,args.path,args.terminal,args.harmonic,certificate_sha256=args.certificate_sha256,
                path_sha256=args.path_sha256,terminal_sha256=args.terminal_sha256,harmonic_sha256=args.harmonic_sha256,
                pyscf_python=args.pyscf_python,timeout=args.timeout)
    except E.Error as exc:
        if args.json:print(json.dumps({"ok":False,"error":{"code":exc.code,"message":str(exc)}}))
        else:print(f"{exc.code}: {exc}",file=sys.stderr)
        return {"E_INPUT":1,"E_ENGINE_MISSING":2,"E_NOCONV":3,"E_TIMEOUT":124}.get(exc.code,4)
    if args.json:
        print(json.dumps(r,allow_nan=False,indent=2))
    else:
        print("Fully relaxed excited permanent dipole; local IR dipole slopes only, not an IR spectrum.")
        print(r['central_permanent_field']['field']['permanent_dipole_e_bohr'])
        for row in r['local_mass_weighted_IR_dipole_derivatives']:
            print(f"{row['isotope_mass_numbers']}: {[m['dipole_slope_norm_e_per_sqrt_u'] for m in row['mode_dipole_slopes']]}")
    return 0


def cmd_sparse_six_electron_sp_eom_opt(args):
    from . import eom_six_electron_sp_trajectory as E
    try:
        r=E.run(args.input,pyscf_python=args.pyscf_python,timeout=args.timeout,
                checkpoint_in=args.checkpoint_in,checkpoint_sha256=args.checkpoint_sha256,checkpoint_out=args.checkpoint_out)
    except E.Error as exc:
        if args.json:
            print(json.dumps({"ok":False,"error":{"code":exc.code,"message":str(exc)}}))
        else:
            print(f"{exc.code}: {exc}",file=sys.stderr)
        return {"E_INPUT":1,"E_ENGINE_MISSING":2,"E_NOCONV":3,"E_TIMEOUT":124}.get(exc.code,4)
    if args.json:
        print(json.dumps(r,allow_nan=False,indent=2))
    else:
        print(f"{r['status']}: {r['accepted_steps']} same-state guarded p-AO steps; no minimum certified.")
        print(f"Checkpoint SHA-256: {r['checkpoint_sha256']}")
    return 3 if r['status'] in ("step_not_qualified","gradient_bound_unresolved") else 0


def cmd_sparse_six_electron_sp_eom_nuclear(args):
    from . import sparse_six_electron_sp_public as E
    try:
        r=E.run(args.input,pyscf_python=args.pyscf_python,timeout=args.timeout)
    except E.Error as exc:
        if args.json:
            print(json.dumps({"ok":False,"error":{"code":exc.code,"message":str(exc)}}))
        else:
            print(f"{exc.code}: {exc}",file=sys.stderr)
        return {"E_INPUT":1,"E_ENGINE_MISSING":2,"E_NOCONV":3,"E_TIMEOUT":124}.get(exc.code,4)
    if args.json:
        print(json.dumps(r,allow_nan=False,indent=2))
    else:
        print("9 analytic Cartesian components; %d guarded short steps, no minimum certified." % r["accepted_steps"])
    return 0


def cmd_sparse_six_electron_eom_opt(args):
    from . import sparse_six_electron_trajectory as E
    try:
        r=E.run(args.input,pyscf_python=args.pyscf_python,timeout=args.timeout,
                checkpoint_in=args.checkpoint_in,checkpoint_sha256=args.checkpoint_sha256,checkpoint_out=args.checkpoint_out)
    except E.Error as exc:
        if args.json:
            print(json.dumps({"ok":False,"error":{"code":exc.code,"message":str(exc)}}))
        else:
            print(f"{exc.code}: {exc}",file=sys.stderr)
        return {"E_INPUT":1,"E_ENGINE_MISSING":2,"E_NOCONV":3,"E_TIMEOUT":124}.get(exc.code,4)
    if args.json:
        print(json.dumps(r,allow_nan=False,indent=2))
    else:
        print(f"{r['status']}: {r['accepted_steps']} guarded six-electron steps; no minimum certified.")
        print(f"Checkpoint SHA-256: {r['checkpoint_sha256']}")
    return 3 if r['status'] in ("step_not_qualified","gradient_bound_unresolved") else 0


def cmd_sparse_six_electron_eom_descent(args):
    from . import sparse_six_electron_descent as E
    try:
        r=E.run(args.input,pyscf_python=args.pyscf_python,timeout=args.timeout)
    except E.Error as exc:
        if args.json:
            print(json.dumps({"ok":False,"error":{"code":exc.code,"message":str(exc)}}))
        else:
            print(f"{exc.code}: {exc}",file=sys.stderr)
        return {"E_INPUT":1,"E_ENGINE_MISSING":2,"E_NOCONV":3,"E_TIMEOUT":124}.get(exc.code,4)
    if args.json:
        print(json.dumps(r,allow_nan=False,indent=2))
    else:
        print("One verified six-electron singlet EOM nuclear descent step on %d joined cells." % r["path_cells_accepted"])
        print("Energy change %.10g Ha; lowest enclosed Armijo margin %.10g Ha; no minimum is claimed." %
              (r["actual_center_excited_total_change_hartree"],r["enclosed_armijo_margin_lower_hartree"]))
    return 0

def cmd_sparse_sp_diatomic_eom(args):
    from . import eom_sparse_sp_diatomic as E
    try:
        r=E.run(args.input,pyscf_python=args.pyscf_python,timeout=args.timeout)
    except E.Error as exc:
        if args.json:
            print(json.dumps({"ok":False,"error":{"code":exc.code,"message":str(exc)}}))
        else:
            print(f"{exc.code}: {exc}",file=sys.stderr)
        return {"E_INPUT":1,"E_ENGINE_MISSING":2,"E_NOCONV":3,"E_TIMEOUT":124}.get(exc.code,4)
    if args.json:
        print(json.dumps(r,allow_nan=False,indent=2))
    else:
        print("Analytic diatomic nuclear gradient; %d accepted short bond steps" % len(r["accepted_steps"]))
        print("Final excited total energy %.10f Ha; no optimized minimum claimed." % r["gradients"][-1]["excited_total_hartree"])
    return 0


def cmd_sparse_sp_triatomic_eom(args):
    from . import eom_sparse_sp_triatomic as E
    try:
        r=E.run(args.input,pyscf_python=args.pyscf_python,timeout=args.timeout)
    except E.Error as exc:
        if args.json:
            print(json.dumps({"ok":False,"error":{"code":exc.code,"message":str(exc)}}))
        else:
            print(f"{exc.code}: {exc}",file=sys.stderr)
        return {"E_INPUT":1,"E_ENGINE_MISSING":2,"E_NOCONV":3,"E_TIMEOUT":124}.get(exc.code,4)
    if args.json:
        print(json.dumps(r,allow_nan=False,indent=2))
    else:
        print("Analytic nonlinear p nuclear gradient; %d accepted Cartesian descent steps" % len(r["accepted_steps"]))
        print("Final excited total energy %.10f Ha; no optimized minimum claimed." % r["gradients"][-1]["excited_total_hartree"])
    return 0


def cmd_sparse_sp_triatomic_opt(args):
    from . import eom_sparse_sp_triatomic_opt as E
    try:
        r=E.run(args.input,pyscf_python=args.pyscf_python,timeout=args.timeout,
                checkpoint_in=args.checkpoint_in,checkpoint_sha256=args.checkpoint_sha256,checkpoint_out=args.checkpoint_out)
    except E.Error as exc:
        if args.json:
            print(json.dumps({"ok":False,"error":{"code":exc.code,"message":str(exc)}}))
        else:
            print(f"{exc.code}: {exc}",file=sys.stderr)
        return {"E_INPUT":1,"E_ENGINE_MISSING":2,"E_NOCONV":3,"E_TIMEOUT":124}.get(exc.code,4)
    if args.json:
        print(json.dumps(r,allow_nan=False,indent=2))
    else:
        print("Nonlinear sparse EOM optimizer: %s; %d accepted steps" % (r["status"],len(r["checkpoint"]["steps"])))
        print("Checkpoint SHA-256: "+r["checkpoint_sha256"]+"; no optimized minimum claimed.")
    return 3 if r["status"] in ("step_not_qualified","gradient_bound_unresolved") else 0


def cmd_eom_cartesian(args):
    from . import eom_cartesian
    try:
        data=eom_cartesian.run(args.input,pyscf_python=args.pyscf_python,timeout=args.timeout)
    except eom_cartesian.EOMCartesianError as exc:
        if args.json:
            print(json.dumps({"ok":False,"error":{"code":exc.code,"message":str(exc)}},ensure_ascii=False))
        else:
            print(f"{exc.code}: {exc}",file=sys.stderr)
        return {"E_USAGE":1,"E_INPUT":1,"E_ENGINE_MISSING":2,"E_NOCONV":3,"E_TIMEOUT":4}.get(exc.code,4)
    if args.json:
        print(json.dumps(data,ensure_ascii=False,indent=2))
    else:
        s=data["summary"]
        print("EOM-EE-CCSD 单重态 %d，激发态总能 %.12f Ha，激发能 %.12f Ha" %
              (s["requested_state_at_center"],s["excited_total_energy_hartree"],s["excitation_gap_hartree"]))
        print("固定构型的数值笛卡尔梯度 (Ha/bohr)；不是解析梯度或结构优化：")
        for atom,row in zip(data["request"]["atoms"],s["excited_total_gradient_hartree_per_bohr"]):
            print("%3s  %+.10f %+.10f %+.10f" % (atom["symbol"],*row))
    return 0


def cmd_pbc_volume(args):
    from . import pbc_volume
    try:
        result = pbc_volume.run(args.input, pyscf_python=args.pyscf_python, timeout=args.timeout)
    except pbc_volume.PBCError as exc:
        code = EXIT_NOCONV if exc.code == "E_NOCONV" else EXIT_USAGE if exc.code in ("E_USAGE","E_INPUT") else EXIT_FAIL
        if args.json:
            _dump({"ok": False, "error": {"code": exc.code, "message": str(exc)}})
            return code
        return _fail("%s: %s" % (exc.code, exc), code)
    if args.json:
        _dump(result)
    else:
        data=result["summary"]
        print("周期 Γ PBE/GTH：外压下固定晶胞轴比、固定分数坐标的局部体积极小。")
        print("初始／末端体积 %.8f / %.8f bohr³；焓变化 %+.10g Ha" %
              (data["original_volume_bohr3"],data["relaxed_volume_bohr3"],data["enthalpy_change_hartree"]))
        print("独立回算的末端压力 %.8f GPa；目标 %.8f GPa" %
              (data["original_and_shifted_independent_rks_pressure_gpa"][0],data["tested_pressure_target_gpa"]))
        print("不是全晶胞或离子优化，不代表网格或体相计算已收敛。")
    return EXIT_OK


def cmd_pbc_shear(args):
    from . import pbc_shear
    try:
        result = pbc_shear.run(args.input, pyscf_python=args.pyscf_python, timeout=args.timeout)
    except pbc_shear.PBCError as exc:
        code = (EXIT_NOCONV if exc.code == "E_NOCONV" else EXIT_USAGE
                if exc.code in ("E_USAGE", "E_INPUT") else EXIT_FAIL)
        if args.json:
            _dump({"ok":False,"error":{"code":exc.code,"message":str(exc)}})
            return code
        return _fail("%s: %s" % (exc.code, exc), code)
    if args.json:
        _dump(result)
    else:
        d=result["summary"]
        print("周期 Γ PBE/GTH：数值剪应力 σ%s = %+.9f GPa" % (d["component"],d["shear_gpa"]))
        print("对工程剪切 γ 作差分；分数坐标、FFT 网格点数和体积固定。不是全应力张量或网格收敛。")
        if not d["nonzero_sign_resolved_under_tested_diagnostics"]:
            print("所测步长/网格平移不足以判定该分量的非零符号。")
    return EXIT_OK


def cmd_pbc_stress(args):
    from . import pbc_stress
    try:
        result = pbc_stress.run(args.input, pyscf_python=args.pyscf_python, timeout=args.timeout)
    except pbc_stress.PBCError as exc:
        code = EXIT_NOCONV if exc.code == "E_NOCONV" else EXIT_USAGE if exc.code in ("E_USAGE","E_INPUT") else EXIT_FAIL
        if args.json:
            _dump({"ok":False,"error":{"code":exc.code,"message":str(exc)}})
            return code
        return _fail("%s: %s" % (exc.code, exc), code)
    if args.json:
        _dump(result)
    else:
        data=result["summary"]
        print("周期 Γ PBE/GTH：固定分数坐标的数值法向应力（GPa，拉伸为正）")
        print("对角应力 x/y/z：" + "  ".join("%+.9f" % x for x in data["normal_stress_gpa"]))
        print("平均压力：%+.9f GPa（压缩为正）" % data["net_pressure_gpa"])
        print("每个应变点网格数固定；只检验所测步长和网格偏移，不是全应力张量或网格收敛。")
    return EXIT_OK


def cmd_pbc_ionic(args):
    from . import pbc_ionic
    try:
        data=pbc_ionic.run(args.input,pyscf_python=args.pyscf_python,timeout=args.timeout)
    except pbc_ionic.PBCError as exc:
        if args.json:
            print(json.dumps({"ok":False,"error":{"code":exc.code,"message":str(exc)}},ensure_ascii=False))
        else:
            print(f"{exc.code}: {exc}",file=sys.stderr)
        return {"E_USAGE":1,"E_INPUT":1,"E_ENGINE_MISSING":2,"E_NOCONV":3,"E_TIMEOUT":4}.get(exc.code,4)
    if args.json:
        print(json.dumps(data,ensure_ascii=False,indent=2))
    else:
        s=data["summary"]
        print("周期 Γ 点 PBE/GTH 固定晶胞；力 (Ha/bohr)，未强制平移总和为零：")
        for symbol,row in zip(s["atom_symbols"],s["forces_hartree_per_bohr"]):
            print("%3s  %+.10f %+.10f %+.10f" % (symbol,*row))
        if s["large_finite_grid_translation_artifact"]:
            print("警告：有限 FFT 网格的平移误差显著；这些力仅用于当前离散网格诊断，请对照更细网格。")
        if s["relaxation"] is not None:
            print("约束下的双原子键长：%.10g Bohr；晶胞、中心和方向固定。" % s["relaxation"]["final_bond_bohr"])
    return 0


def cmd_pbc_sp(args):
    from . import pbc_sp

    try:
        result = pbc_sp.run(args.input, pyscf_python=args.pyscf_python, timeout=args.timeout)
    except pbc_sp.PBCError as exc:
        code = EXIT_USAGE if exc.code in ("E_USAGE", "E_INPUT", "E_ENGINE_MISSING") else EXIT_FAIL
        if args.json:
            _dump({"ok": False, "error": {"code": exc.code, "message": str(exc)}})
            return code
        return _fail("%s: %s" % (exc.code, exc), code)
    if args.json:
        _dump(result)
    else:
        print("三维周期 Γ 点 PBE/RKS，GTH / FFTDF（CPU）")
        print("能量（指定晶胞、指定网格）：%.12f Ha / cell" % result["energy_hartree_per_cell"])
        print("该结果不是布里渊区积分或体相收敛能量。")
    return EXIT_OK


def cmd_pbc_mesh_sweep(args):
    from . import pbc_mesh_sweep, pbc_sp
    try:
        out = pbc_mesh_sweep.run(args.input, pyscf_python=args.pyscf_python,
                                 timeout=args.timeout, mesh_timeout=args.mesh_timeout)
    except pbc_sp.PBCError as exc:
        if args.json:
            _dump({"ok": False, "error": {"code": exc.code, "message": str(exc)}})
            return EXIT_USAGE
        return _fail("%s: %s" % (exc.code, exc), EXIT_USAGE)
    if args.json:
        _dump(out)
    else:
        print("周期 Γ 点 PBE：显式 FFT/XC 网格灵敏度（不是收敛认证）")
        print("序号  网格              能量（Ha/晶胞）      相对首项（Ha/晶胞）")
        for row in out["points"]:
            mesh = "×".join(map(str,row["mesh"]))
            if row["state"] == "done":
                delta = row["delta_from_first_hartree_per_cell"]
                print("%-5d %-17s % .12f    %s" % (row["index"], mesh,
                      row["energy_hartree_per_cell"], "—" if delta is None else "%+.8g" % delta))
            else:
                print("%-5d %-17s %s: %s" % (row["index"],mesh,row["state"],row["error"]["code"]))
        if out["comparison"] != "matched_model_against_first_mesh":
            print({"inconsistent_actual_model":"实际模型记录不一致，未比较能量差。",
                   "first_mesh_unavailable":"首项未通过，未报告相对能量差。",
                   "need_second_verified_mesh":"没有第二个通过的网格，未报告相对能量差。"}[out["comparison"]])
        print("每个网格独立求解 SCF；这些数值不能证明网格或体相收敛。")
    return EXIT_OK if out["ok"] else EXIT_FAIL


def cmd_run(args):
    from .engine import protocol
    if args.timeout is not None and (not math.isfinite(args.timeout) or args.timeout < 0):
        return _fail("--timeout 必须为非负有限秒数")
    task = protocol.Task.load(args.task)
    if args.gradient_method:
        if task.method.upper() not in ("CCSD(T)", "CCSD-T") or task.job_type not in ("sp", "opt"):
            return _fail("--gradient-method requires CCSD(T) sp or opt")
        task.options["gradient_method"] = args.gradient_method
        if task.job_type == "sp":
            task.options["gradient"] = True
    if args.allow_cpu_fallback:
        task.options["allow_cpu_fallback"] = True
    if args.engine:
        task.engine = args.engine
    if args.job_id:
        task.id = args.job_id
    task.check()
    root = _jobs_root(args)

    if args.dry_run:
        engine = _make_registry(args).engine(task.engine)
        workdir = os.path.join(root, "_dryrun", task.id)
        os.makedirs(workdir, exist_ok=True)
        prepared = engine.prepare(task, workdir)
        inputs = []
        for name in sorted(os.listdir(prepared.input_dir)):
            full = os.path.join(prepared.input_dir, name)
            if os.path.isfile(full):
                inputs.append(full)
        info = {"job_id": task.id, "engine": task.engine, "workdir": workdir,
                "inputs": inputs}
        if args.json:
            _dump(info)
            return EXIT_OK
        print("引擎：" + task.engine)
        print("作业目录：" + workdir)
        for full in inputs:
            print("输入文件：" + full)
        text_path = inputs[0] if inputs else ""
        if text_path:
            with open(text_path, "r", encoding="utf-8", errors="replace") as handle:
                print("")
                print(handle.read().rstrip())
        return EXIT_OK

    registry = _make_registry(args)
    known = registry.engine_names()
    if task.engine not in known:
        return _fail("没有名为 %r 的引擎（已注册：%s）" % (task.engine, ", ".join(known)))
    last = [None]

    def on_progress(event):
        if args.json:
            return
        message = getattr(event, "message", "") or getattr(event, "phase", "")
        line = "  %s  %s" % (_pct(getattr(event, "fraction", -1)), message)
        if last[0] == line:
            return
        last[0] = line
        print(line, file=sys.stderr)

    if not args.json:
        print("作业 %s → 引擎 %s（%s/%s，%s）" % (task.id, task.engine, task.method,
                                                task.basis, task.job_type), file=sys.stderr)
    result, reason = _submit_foreground(registry, task, args.timeout, on_progress)
    if result.state == "cancelled" and reason:
        prefix = "等待超时，" if reason == "timeout" else ""
        print("%s已取消作业 %s" % (prefix, task.id), file=sys.stderr)

    if args.json:
        _dump(result.to_dict())
    else:
        print("")
        print("状态：" + result.state + "（退出码 %d）" % result.exit_code)
        print("作业目录：" + os.path.join(root, result.job_id))
        if result.energy is not None:
            print("能量：%.10f %s" % (result.energy, result.energy_unit) +
                  ("（%s）" % result.energy_label if result.energy_label else ""))
        if result.ok and task.options.get("casscf_sc_nevpt2") is True:
            try:
                p = report._verified_casscf_nevpt2_result(result.to_dict(),task.to_dict(),task.options)
            except (ValueError, TypeError, KeyError, OverflowError):
                pass  # Do not format unverified or incomplete correction data.
            else:
                print("H₂ 固定构型强收缩 SC-NEVPT2（Ha；主能量仍为 CASSCF 参考总能量）：")
                print("  CASSCF 参考总能量：%.11f Ha" % p["casscf_reference_hartree"])
                print("  SC-NEVPT2 二阶修正：%+.11f Ha" % p["correction_hartree"])
                print("  SC-NEVPT2 修正后总能量：%.11f Ha" % p["corrected_total_hartree"])
        if result.ok and "sa_casscf" in result.extra:
            print("SA-CASSCF 共用轨道的单重态总能量（Ha，非跃迁能量）：")
            for root in result.extra["sa_casscf"]["roots"]:
                print("  根 %d  权重 %.7g  % .12f Ha" %
                      (root["root"],root["weight"],root["energy_hartree"]))
            occ = result.extra["sa_casscf"].get("active_natural_occupations")
            if occ is not None:
                print("活性空间自然占据数（自旋求和、降序；不是初始 RHF 轨道编号）：")
                for row in occ["roots"]:
                    print("  根 %d：" % row["root"], ", ".join("%.9g" % v for v in row["occupations"]))
                print("  混合密度本征值：", ", ".join("%.9g" % v for v in occ["ensemble"]["occupations"]))
        if result.ok and "eom_ee" in result.extra:
            eom_result=result.extra["eom_ee"]
            strengths=eom_result.get("length_gauge_absorption")
            if strengths is None:
                print("EOM-EE-CCSD 单重态垂直激发能（eV；未计算振子强度）：")
                for root in eom_result["roots"]:
                    print("  %d  %12.7f eV" % (root["root"],root["gap_ev"]))
            else:
                print("EOM-EE-CCSD 单重态垂直吸收跃迁（长度规范振子强度，无量纲）：")
                for root,row in zip(eom_result["roots"],strengths["roots"]):
                    f=row["oscillator_strength"]
                    print("  %d  %12.7f eV   f=%s" % (root["root"],root["gap_ev"],
                               "低于数值分辨率" if f is None else "%.9g" % f))
        if result.ok and "eom_bond_derivative" in result.extra:
            p=result.extra["eom_bond_derivative"]
            dr=p["derivatives"]
            print("H₂ EOM 第 %d 态沿键长的数值能量导数（Ha/bohr；非解析核梯度）：" % p["root"])
            print("  激发态总能量 dE/dR：%+.9g" % dr["eom_excited_total"]["richardson"])
            print("  激发能差 dω/dR：%+.9g" % dr["vertical_gap"]["richardson"])
        if result.converged is not None:
            print("收敛：" + ("是" if result.converged else "否"))
        if result.opt_steps:
            print("优化步数：%d" % result.opt_steps)
        if result.frequencies:
            print("频率：%d 个，虚频 %d 个" % (len(result.frequencies), len(result.imaginary)))
        extra = getattr(result, "extra", None) or {}
        if result.ok and "ccsd_t_polarizability" in extra:
            alpha=extra["ccsd_t_polarizability"]
            print("CCSD(T) 静态电子极化率张量（固定核，a.u.）：")
            for axis,row in zip(alpha["axis_order"],alpha["tensor_au"]):
                print("  %s  %s" % (axis,"  ".join("% .8g" % v for v in row)))
            print("各向同性平均：%.8g a.u." % alpha["mean_au"])
            late=extra.get("ccsd_t_alpha_solver")
            if late is not None:
                print("  显式微型 H4 求解器：%s（归一化 DIIS %d 次）" %
                      (late["solver"],late["normalized_steps"]))
        _print_isotope_frequencies(extra.get("isotope_frequency"))
        _print_raman_table(extra.get("raman_all_modes"))
        _print_raman(extra.get("raman"))
        _print_raman_depolarization(extra.get("raman_depolarization"))
        _print_tda_analytic_gradient(extra.get("td_analytic_gradient"))
        _print_relaxed_tda_dipole(extra.get("td_relaxed_permanent_dipole"))
        _print_vertical_emission(extra.get("vertical_emission_line"))
        _print_tdopt_endpoint_harmonic(extra)
        if extra.get("hessian_solver"):
            print("实验 Hessian：" + extra["hessian_solver"]["solver"] + "（已核验原响应残差）")
        _print_fixed_cpcm(extra.get("pcm_fixed_cavity"))
        _print_alpha(extra.get("polarizability"))
        _print_beta(extra.get("hyperpolarizability"))
        _print_full_beta(extra.get("hyperpolarizability_tensor"))
        _print_result_warnings(extra)
        for line in _mp2_lines(extra) + _ccsd_lines(extra):
            print(line)
        if extra.get("device"):
            print("实际设备：" + extra["device"])
        if extra.get("scf_integral_model") is not None:
            print("SCF 积分：" + describe_integral_model(extra["scf_integral_model"]))
        if extra.get("hessian_kind"):
            print("Hessian：" + extra["hessian_kind"])
        if extra.get("fallback_reason"):
            print("CPU 回退原因：" + extra["fallback_reason"])
        ir_freqs = list(extra.get("ir_frequencies") or [])
        ir_ints = list(extra.get("ir_intensities") or [])
        if ir_freqs and len(ir_freqs) == len(ir_ints):
            ranked = sorted(zip(ir_ints, ir_freqs), reverse=True)
            print("红外强度（前 %d 根，km/mol）：" % min(5, len(ranked)))
            for intensity, wavenumber in ranked[:5]:
                print("  %7.1f cm^-1  %8.2f" % (float(wavenumber), float(intensity)))
            data = os.path.join(root, result.job_id, "result.json")
            print("共 %d 根谱线，完整数据见 %s" % (len(ranked), os.path.normpath(data)))
        excitations = extra.get("excitations") or []
        if excitations:
            method = extra.get("td_method") or "TD-DFT"
            print("激发态（%s，前 %d 个）：" % (method, min(5, len(excitations))))
            for item in excitations[:5]:
                print("  %2d  %7.3f eV  %6.1f nm  f=%.6f"
                      % (int(item.get("index") or 0), float(item.get("ev") or 0.0),
                         float(item.get("nm") or 0.0), float(item.get("f") or 0.0)))
            print("共 %d 态，UV-Vis 数据见 result.json"
                  % int(extra.get("nstates") or len(excitations)))
        cubes = extra.get("cubes") or []
        if cubes:
            print("轨道立方体（网格 %s³）：" % (extra.get("grid") or "?"))
            for item in cubes:
                rel = item.get("path") or ""
                label = item.get("label") or item.get("kind") or "cube"
                energy = item.get("mo_energy_ha")
                line = "  %-7s" % label
                if energy is not None:
                    line += "  %+.8f Ha" % float(energy)
                print(line + "  " + os.path.normpath(os.path.join(root, result.job_id, rel)))
        for line in _scan_lines(extra, root, result.job_id):
            print(line)
        if result.error is not None:
            print("错误：[" + result.error.code + "] " + result.error.message)
            if result.error.detail:
                print("细节：" + result.error.detail)
            hint = protocol.error_hint(result.error.code)
            if hint:
                print("建议：" + hint)
        if result.log_path:
            print("日志：" + os.path.normpath(os.path.join(root, result.job_id, result.log_path)))

    if result.state == "done":
        return EXIT_OK if result.converged is not False else EXIT_NOCONV
    if result.state == "cancelled":
        return EXIT_FAIL if reason == "timeout" else 130
    return result.exit_code or EXIT_FAIL


def cmd_job(args):
    root = _jobs_root(args)
    registry = _make_registry(args, with_engines=False)
    run_id = getattr(args, "run_id", None)
    if run_id is not None and args.action != "artifacts":
        return _fail("--run-id 仅适用于 job artifacts")

    if args.action == "list":
        jobs = _scan_jobs(root)
        if args.state:
            jobs = [job for job in jobs if job.get("state") == args.state]
        if args.json:
            _dump(jobs)
            return EXIT_OK
        if not jobs:
            print("没有作业（%s）" % root)
            return EXIT_OK
        print("%-22s %-10s %5s  %-4s  %s" % ("作业", "状态", "进度", "类型", "说明"))
        for job in jobs:
            print(_job_line(job))
        return EXIT_OK

    if not args.job_id:
        return _fail("job %s 需要作业 id" % args.action)

    if args.action == "artifacts":
        manifest = registry.artifact_manifest(args.job_id, run_id=run_id)
        if args.json:
            _dump(manifest)
        else:
            print(f"作业：{manifest['job_id']} / {manifest['run_id']}（{manifest['state']}）")
            for item in manifest["artifacts"]:
                suffix = "" if item["available"] else f" ({item['reason']})"
                print(f"  {item['field']}: {item['path'] or '不可用'}{suffix}")
        return EXIT_OK

    if args.action == "status":
        status = registry.status(args.job_id)
        if args.json:
            _dump(status.to_dict())
            return EXIT_OK
        info = status.to_dict()
        print("作业：" + info["job_id"])
        print("状态：" + info["state"] + ((" / " + info["phase"]) if info["phase"] else ""))
        print("进度：" + _pct(info["progress"]))
        print("说明：" + (info["message"] or "-"))
        print("更新：" + (info["updated_at"] or "-"))
        if info.get("error"):
            print("错误：[%s] %s" % (info["error"]["code"], info["error"]["message"]))
        return EXIT_OK

    # result
    result = registry.result(args.job_id)
    if args.json:
        _dump(result.to_dict())
        return EXIT_OK
    print("作业：" + result.job_id + "（" + result.engine + "）")
    print("状态：" + result.state + "（退出码 %d）" % result.exit_code)
    if result.energy is not None:
        print("能量：%.10f %s" % (result.energy, result.energy_unit))
    if result.converged is not None:
        print("收敛：" + ("是" if result.converged else "否"))
    if result.frequencies:
        print("频率：" + ", ".join("%.1f" % value for value in result.frequencies[:12]))
    extra = getattr(result, "extra", None) or {}
    _print_isotope_frequencies(extra.get("isotope_frequency"))
    _print_raman_table(extra.get("raman_all_modes"))
    _print_raman(extra.get("raman"))
    _print_raman_depolarization(extra.get("raman_depolarization"))
    _print_tda_analytic_gradient(extra.get("td_analytic_gradient"))
    _print_relaxed_tda_dipole(extra.get("td_relaxed_permanent_dipole"))
    _print_vertical_emission(extra.get("vertical_emission_line"))
    _print_tdopt_endpoint_harmonic(extra)
    if extra.get("hessian_solver"):
        print("实验 Hessian：" + extra["hessian_solver"]["solver"] + "（已核验原响应残差）")
    _print_fixed_cpcm(extra.get("pcm_fixed_cavity"))
    _print_alpha(extra.get("polarizability"))
    _print_beta(extra.get("hyperpolarizability"))
    _print_full_beta(extra.get("hyperpolarizability_tensor"))
    _print_result_warnings(extra)
    ir_freqs = list(extra.get("ir_frequencies") or [])
    ir_ints = list(extra.get("ir_intensities") or [])
    if ir_freqs and len(ir_freqs) == len(ir_ints):
        ranked = sorted(zip(ir_ints, ir_freqs), reverse=True)
        print("红外强度（前 %d 根，km/mol）：" % min(5, len(ranked)))
        for intensity, wavenumber in ranked[:5]:
            print("  %7.1f cm^-1  %8.2f" % (float(wavenumber), float(intensity)))
    for line in _scan_lines(extra, root, result.job_id):
        print(line)
    if result.error is not None:
        print("错误：[%s] %s" % (result.error.code, result.error.message))
    return EXIT_OK if result.state == "done" else (result.exit_code or EXIT_FAIL)


# ------------------------------------------------------------------ parser
def cmd_queue(args):
    from .engine.protocol import Task
    from .engine.queue import JobQueue
    queue = JobQueue(_jobs_root(args), _make_registry(args), getattr(args, "max_parallel", 1))
    op = args.queue_action
    if op == "start":
        queue.start()
        try:
            while queue.thread.is_alive():
                queue.thread.join(.5)
        except KeyboardInterrupt:
            queue.stop()
            return 0
        return EXIT_FAIL
    if op == "add":
        with open(args.file, encoding="utf-8-sig") as handle:
            task = Task.from_dict(json.load(handle))
        if task.molecule.source_file:
            task.molecule.source_file = os.path.abspath(os.path.join(os.path.dirname(args.file), task.molecule.source_file))
        answer = queue.add(task, args.priority, args.job_id, max_attempts=args.max_attempts)
    elif op == "list":
        answer = queue.list(args.state)
        if not args.json:
            for entry in answer:
                print(entry["job_id"], entry["state"], entry["priority"])
            return 0
    elif op == "retry":
        answer = queue.retry(args.job_id, restart=args.restart)
    else:
        answer = getattr(queue, op)(args.job_id)
    _dump(answer)
    return 0


def _read_structure(args):
    plugins = getattr(args, "plugin_registry", None)
    custom = plugins.parser(os.path.splitext(args.file)[1]) if plugins else None
    return (custom or parsers.read)(args.file)


def _plugin_command(args):
    registry = args.plugin_registry
    if args.plugin_action != "list":
        target = registry if args.plugin_action == "load" else PluginRegistry()
        data = target.load(args.path, force=args.force)
    else:
        data = registry.list()
    _dump(data)
    return EXIT_OK


def _export_with_plugins(args):
    from .export import cmd_export
    from .plugins import BUILTIN_EXPORTERS

    if args.format in BUILTIN_EXPORTERS:
        return cmd_export(args)
    exporter = args.plugin_registry.exporter(args.format)
    if exporter is None:
        return _fail("未知导出格式：" + args.format)
    if not _guard_out(args.output, args.force):
        return _fail("文件已存在，加 --force 才覆盖：" + args.output, EXIT_EXISTS)
    exporter(args.input, args.output)
    if args.json:
        _dump({"output": args.output})
    else:
        print(args.output)
    return EXIT_OK


def build_parser():
    epilog = """退出码：
  0  成功
  1  用法错误 / 文件不存在 / 参数不认识
  2  Gaussian 任务异常终止（有 Error termination）
  3  优化未收敛（正常结束但没有驻点）
  4  目标文件已存在且没给 --force
  130 Ctrl+C 取消（run）
"""
    p = argparse.ArgumentParser(
        prog=_PROG, description="MolViz 命令行：读结构、生成输入、读结果、出图。",
        epilog=epilog, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("-V", "--version", action="version", version="MolViz " + __version__)
    sub = p.add_subparsers(dest="cmd", metavar="命令")
    from .periodic_tools.routes import ROUTES
    for name, (_, desc) in ROUTES.items():
        sub.add_parser(name, help=desc, description=desc)


    def add(name, help_text):
        sp = sub.add_parser(name, help=help_text, description=help_text)
        sp.add_argument("--json", action="store_true", help="输出 JSON（便于脚本/AI 读取）")
        sp.add_argument("--force", action="store_true", help="允许覆盖已存在的文件")
        return sp

    sp = sub.add_parser("fci-diatomic-positive-box-anharmonic",help="Positive-R diatomic radial finite-box eigenstates and variable-dipole transitions")
    sp.add_argument("input",help="molviz.fci-diatomic-positive-box-anharmonic/1 JSON (Bohr)")
    sp.add_argument("--json",action="store_true")
    sp.set_defaults(func=cmd_fci_diatomic_positive_box_anharmonic)

    sp = sub.add_parser("fci-diatomic-harmonic-noncondon",help="Bounded R-dependent transition dipole between paired 1D harmonic FCI surfaces")
    sp.add_argument("input",help="molviz.fci-diatomic-harmonic-noncondon/1 JSON (Bohr)")
    sp.add_argument("--json",action="store_true")
    sp.set_defaults(func=cmd_fci_diatomic_harmonic_noncondon)

    sp = sub.add_parser("fci-diatomic-harmonic-condon",help="Model harmonic 0-0 and one-stretch Condon sticks on two guarded relaxed FCI surfaces")
    sp.add_argument("input",help="molviz.fci-diatomic-harmonic-condon/1 JSON (Bohr)")
    sp.add_argument("--json",action="store_true")
    sp.set_defaults(func=cmd_fci_diatomic_harmonic_condon)

    sp = sub.add_parser("fci-relaxed-diatomic-emission",help="Relax an isolated two-electron H/He diatomic singlet and resolve individual lower singlet lines")
    sp.add_argument("input",help="molviz.fci-relaxed-diatomic-emission/1 JSON (Bohr)")
    sp.add_argument("--json",action="store_true")
    sp.set_defaults(func=cmd_fci_relaxed_diatomic_emission)

    sp = sub.add_parser("fci-relaxed-group-emission",help="Relax a rank-one singlet and emit into resolved S3 lower singlet groups (two-electron H/He)")
    sp.add_argument("input",help="molviz.fci-relaxed-group-emission/1 JSON (Bohr)")
    sp.add_argument("--json",action="store_true")
    sp.set_defaults(func=cmd_fci_relaxed_group_emission)

    sp = sub.add_parser("fci-singlet-vertical-emission",help="Same-geometry dipole line between isolated H/He triatomic FCI singlets")
    sp.add_argument("input",help="molviz.fci-singlet-vertical-emission/1 JSON")
    sp.add_argument("--json",action="store_true")
    sp.set_defaults(func=cmd_fci_singlet_vertical_emission)

    sp = sub.add_parser("fci-singlet-harmonic-00",help="Harmonic two-minimum 0-0 energy for isolated H/He triatomic FCI singlets")
    sp.add_argument("input",help="molviz.fci-singlet-harmonic-00/1 JSON")
    sp.add_argument("--json",action="store_true")
    sp.set_defaults(func=cmd_fci_singlet_harmonic_00)

    sp = sub.add_parser("fci-singlet-excited-ir",help="Harmonic intrastate IR modes of a qualified isolated H/He excited FCI singlet")
    sp.add_argument("input",help="molviz.fci-singlet-excited-ir/1 JSON")
    sp.add_argument("--json",action="store_true")
    sp.set_defaults(func=cmd_fci_singlet_excited_ir)

    sp = sub.add_parser("fci-singlet-anharmonic-e",help="Breathing-frozen 2D finite-amplitude FCI vibrational transition")
    sp.add_argument("input",help="molviz.fci-singlet-anharmonic-e/1 JSON")
    sp.add_argument("--json",action="store_true")
    sp.set_defaults(func=cmd_fci_singlet_anharmonic_e)

    sp = sub.add_parser("fci-singlet-mixed-isotope-e",help="Resolve mixed H/D E-plane vibrational transitions on the guarded H3+ FCI sheet")
    sp.add_argument("input",help="molviz.fci-singlet-mixed-isotope-e/1 JSON")
    sp.add_argument("--json",action="store_true")
    sp.set_defaults(func=cmd_fci_singlet_mixed_isotope_e)

    sp = sub.add_parser("fci-singlet-breathing-e-3d",help="Couple breathing and E-motion on the guarded H3+ singlet FCI sheet")
    sp.add_argument("input",help="molviz.fci-singlet-breathing-e-3d/1 JSON")
    sp.add_argument("--json",action="store_true")
    sp.set_defaults(func=cmd_fci_singlet_breathing_e_3d)

    sp = sub.add_parser("fci-singlet-anharmonic-fc-1d",help="Paired isolated singlet FCI minima: affine anharmonic 1D nuclear sticks")
    sp.add_argument("input",help="molviz.fci-singlet-anharmonic-fc-1d/1 JSON")
    sp.add_argument("--json",action="store_true")
    sp.set_defaults(func=cmd_fci_singlet_anharmonic_fc_1d)

    sp = sub.add_parser("excited-fci-triatomic-opt",help="Two-electron H/He triatomic: angle-free adiabatic excited singlet FCI relaxation")
    sp.add_argument("input",help="molviz.excited-fci-triatomic-opt/1 JSON")
    sp.add_argument("--json",action="store_true")
    sp.set_defaults(func=cmd_fci_singlet_triatomic)

    sp = sub.add_parser("excited-fci-two-bond",help="Two-electron H/He triatomic: adiabatic excited FCI minimum along two fixed rays")
    sp.add_argument("input",help="molviz.excited-fci-two-bond/1 JSON")
    sp.add_argument("--json",action="store_true")
    sp.set_defaults(func=cmd_fci_singlet_plane)

    sp = sub.add_parser("eom-two-electron-geometry-steps",help="Guarded two-electron singlet EOM-CCSD full-coordinate Cartesian steps")
    sp.add_argument("input",help="molviz.rhf-eom-two-electron-geometry-steps/1 JSON")
    sp.add_argument("--pyscf-python",default=None,help="Absolute Python of pinned PySCF 2.15.1")
    sp.add_argument("--timeout",type=int,default=240)
    sp.add_argument("--json",action="store_true")
    sp.set_defaults(func=cmd_eom_two_electron_geometry)

    sp = sub.add_parser("eom-four-electron-segment",help="Guarded true four-electron singlet CCSD/EOM root on one Cartesian segment")
    sp.add_argument("input",help="molviz.rhf-eom-four-electron-segment/1 JSON")
    sp.add_argument("--pyscf-python",default=None,help="Absolute Python of pinned PySCF 2.15.1")
    sp.add_argument("--timeout",type=int,default=240)
    sp.add_argument("--json",action="store_true")
    sp.set_defaults(func=cmd_eom_four_electron_segment)

    sp = sub.add_parser("eom-four-electron-cartesian",help="Analytic four-electron CCSD/EOM Cartesian gradient and guarded automatic descent")
    sp.add_argument("input",help="molviz.rhf-eom-four-electron-cartesian/1 JSON")
    sp.add_argument("--pyscf-python",default=None,help="Absolute Python of pinned PySCF 2.15.1")
    sp.add_argument("--timeout",type=int,default=300)
    sp.add_argument("--json",action="store_true")
    sp.set_defaults(func=cmd_eom_four_electron_cartesian)

    sp = sub.add_parser("cartesian-sp-integrals",help="Contracted Cartesian s/p AO tensors with analytic derivatives and signed segment bounds")
    sp.add_argument("input",help="molviz.cartesian-sp-ao-integrals/1 JSON")
    sp.add_argument("--pyscf-python",default=None,help="Absolute Python of pinned PySCF 2.15.1")
    sp.add_argument("--timeout",type=int,default=180)
    sp.add_argument("--json",action="store_true")
    sp.set_defaults(func=cmd_cartesian_sp_integrals)

    sp = sub.add_parser("sparse-four-electron-ccsd-eom",help="Fixed-geometry sparse four-electron CCSD/EOM and amplitude adjoint")
    sp.add_argument("input",help="molviz.sparse-four-electron-ccsd-eom/1 JSON")
    sp.add_argument("--pyscf-python",default=None,help="Absolute Python of pinned PySCF 2.15.1")
    sp.add_argument("--timeout",type=int,default=180)
    sp.add_argument("--json",action="store_true")
    sp.set_defaults(func=cmd_sparse_four_electron_ccsd_eom)

    sp = sub.add_parser("sparse-six-electron-ccsd-eom",help="Fixed-geometry sparse six-electron CCSD/EOM and amplitude adjoint")
    sp.add_argument("input",help="molviz.sparse-six-electron-ccsd-eom/1 JSON")
    sp.add_argument("--pyscf-python",default=None,help="Absolute Python of pinned PySCF 2.15.1")
    sp.add_argument("--timeout",type=int,default=180)
    sp.add_argument("--json",action="store_true")
    sp.set_defaults(func=cmd_sparse_six_electron_ccsd_eom)

    sp = sub.add_parser("sparse-six-electron-eom-nuclear",help="Analytic six-electron sparse EOM Cartesian nuclear gradient")
    sp.add_argument("input",help="molviz.sparse-six-electron-eom-nuclear/1 JSON")
    sp.add_argument("--pyscf-python",default=None,help="Absolute Python of pinned PySCF 2.15.1")
    sp.add_argument("--timeout",type=int,default=180)
    sp.add_argument("--json",action="store_true")
    sp.set_defaults(func=cmd_sparse_six_electron_eom_nuclear)

    sp = sub.add_parser("sparse-six-electron-sp-resolve-root",help="Resolve a six-electron p-AO singlet from a certified initial Hartree window")
    sp.add_argument("input",help="molviz.sparse-six-electron-sp-eom-window/1 JSON")
    sp.add_argument("--pyscf-python",default=None)
    sp.add_argument("--timeout",type=int,default=150)
    sp.add_argument("--certificate-out",default=None,help="New canonical verified-window selection receipt file")
    sp.add_argument("--json",action="store_true")
    sp.set_defaults(func=cmd_sparse_six_electron_sp_resolve_root)

    sp = sub.add_parser("sparse-six-electron-sp-selected-opt",help="Guarded six-electron p-AO trajectory bound to a pinned initial selection")
    sp.add_argument("certificate",help="Exact original canonical root-selection receipt")
    sp.add_argument("--certificate-sha256",required=True,help="Caller-pinned SHA-256 of original selection receipt")
    sp.add_argument("--accepted-step-limit",type=int,default=None,help="Override only the total number of accepted steps")
    sp.add_argument("--pyscf-python",default=None)
    sp.add_argument("--timeout",type=int,default=600)
    sp.add_argument("--checkpoint-in",default=None)
    sp.add_argument("--checkpoint-sha256",default=None)
    sp.add_argument("--checkpoint-out",default=None)
    sp.add_argument("--json",action="store_true")
    sp.set_defaults(func=cmd_sparse_six_electron_sp_selected_opt)

    sp = sub.add_parser("sparse-six-electron-sp-selected-optical",help="One vertical EOM-CCSD optical transition at the exact pinned selected geometry")
    sp.add_argument("certificate",help="Original canonical selected root certificate JSON")
    sp.add_argument("checkpoint",help="Canonical selected checkpoint JSON after a genuinely accepted step")
    sp.add_argument("--certificate-sha256",required=True)
    sp.add_argument("--checkpoint-sha256",required=True)
    sp.add_argument("--pyscf-python",default=None,help="Absolute Python of pinned PySCF 2.15.1")
    sp.add_argument("--timeout",type=int,default=90)
    sp.add_argument("--json",action="store_true")
    sp.set_defaults(func=cmd_sparse_six_electron_sp_selected_optical)

    sp = sub.add_parser("sparse-six-electron-sp-selected-stationary",help="Adaptive full internal gradient stopping on the exact selected EOM root")
    sp.add_argument("certificate",help="Original canonical selected-root certificate")
    sp.add_argument("--certificate-sha256",required=True)
    sp.add_argument("--gradient-tolerance",type=float,default=1.5e-4,help="Maximum full internal Euclidean gradient norm in Ha/Bohr")
    sp.add_argument("--max-accepted-steps",type=int,default=3)
    sp.add_argument("--initial-trust-bohr",type=float,default=.020)
    sp.add_argument("--pyscf-python",default=None,help="Absolute Python of pinned PySCF 2.15.1")
    sp.add_argument("--timeout",type=int,default=480)
    sp.add_argument("--json",action="store_true")
    sp.set_defaults(func=cmd_sparse_six_electron_sp_selected_stationary)

    sp = sub.add_parser("sparse-six-electron-sp-selected-stationary-coherent",help="Adaptive fixed-root geometry with signed coherent full-chord proof cells")
    sp.add_argument("certificate",help="Original canonical selected root certificate")
    sp.add_argument("--certificate-sha256",required=True)
    sp.add_argument("--gradient-tolerance",type=float,default=1.5e-4,help="Maximum full internal gradient norm in Ha/Bohr")
    sp.add_argument("--max-accepted-steps",type=int,default=3)
    sp.add_argument("--initial-trust-bohr",type=float,default=.020)
    sp.add_argument("--pyscf-python",default=None,help="Absolute Python of pinned PySCF 2.15.1")
    sp.add_argument("--timeout",type=int,default=480)
    sp.add_argument("--json",action="store_true")
    sp.set_defaults(func=cmd_sparse_six_electron_sp_selected_stationary_coherent)

    sp = sub.add_parser("sparse-six-electron-sp-selected-stationary-terminal",help="Refine the original full internal stop on a double-pinned coherent path")
    sp.add_argument("certificate",help="Original canonical selected root certificate")
    sp.add_argument("path",help="Exact successful coherent path JSON, containing at least one accepted step")
    sp.add_argument("--certificate-sha256",required=True)
    sp.add_argument("--path-sha256",required=True)
    sp.add_argument("--pyscf-python",default=None,help="Absolute Python of pinned PySCF 2.15.1")
    sp.add_argument("--timeout",type=int,default=240)
    sp.add_argument("--json",action="store_true")
    sp.set_defaults(func=cmd_sparse_six_electron_sp_selected_stationary_terminal)

    sp = sub.add_parser("sparse-six-electron-sp-selected-local-harmonic",help="Numerical same-root local excited-state Hessian and harmonic estimates")
    sp.add_argument("certificate",help="Original canonical selected-root certificate")
    sp.add_argument("path",help="Exact accepted coherent path JSON")
    sp.add_argument("terminal",help="Exact verified positive terminal tolerance receipt")
    sp.add_argument("--certificate-sha256",required=True)
    sp.add_argument("--path-sha256",required=True)
    sp.add_argument("--terminal-sha256",required=True)
    sp.add_argument("--isotopes",type=int,nargs=3,action="append",required=True,help="Ordered isotope mass numbers; 1–3 uses")
    sp.add_argument("--pyscf-python",default=None,help="Absolute Python of pinned PySCF 2.15.1")
    sp.add_argument("--timeout",type=int,default=540)
    sp.add_argument("--json",action="store_true")
    sp.set_defaults(func=cmd_sparse_six_electron_sp_selected_local_harmonic)

    sp = sub.add_parser("sparse-six-electron-sp-selected-local-optical-coupling",help="Tracked local EOM transition dipole and invariant dyad response")
    sp.add_argument("certificate",help="Original canonical selected-root certificate")
    sp.add_argument("path",help="Exact accepted coherent trajectory")
    sp.add_argument("terminal",help="Exact positive terminal gradient-tolerance receipt")
    sp.add_argument("harmonic",help="Exact signed local harmonic result, with fixed isotope patterns")
    sp.add_argument("--certificate-sha256",required=True)
    sp.add_argument("--path-sha256",required=True)
    sp.add_argument("--terminal-sha256",required=True)
    sp.add_argument("--harmonic-sha256",required=True)
    sp.add_argument("--pyscf-python",default=None,help="Absolute Python of pinned PySCF 2.15.1")
    sp.add_argument("--timeout",type=int,default=480)
    sp.add_argument("--json",action="store_true")
    sp.set_defaults(func=cmd_sparse_six_electron_sp_selected_local_optical_coupling)

    sp = sub.add_parser("sparse-ten-electron-sp-eom-triplet-two-chords",help="Fresh or exact-checkpoint recovered two same-triplet guarded nuclear steps")
    sp.add_argument("source",help="Original one-step strict task (--from-fresh-task) or prior accepted JSON receipt (--prior-sha256)")
    w = sp.add_mutually_exclusive_group(required=True)
    w.add_argument("--from-fresh-task",action="store_true")
    w.add_argument("--prior-sha256",help="Caller pin for exact accepted prior JSON bytes")
    sp.add_argument("--next-max-atom-displacement-bohr",type=float,default=.003)
    sp.add_argument("--next-proof-node-budget",type=int,default=255)
    sp.add_argument("--pyscf-python",default=None,help="Absolute Python of pinned PySCF 2.15.1")
    sp.add_argument("--timeout",type=int,default=540)
    sp.add_argument("--json",action="store_true")
    sp.set_defaults(func=cmd_sparse_ten_electron_sp_eom_triplet_two_chords)

    sp = sub.add_parser("sparse-ten-electron-sp-singlet-stark-curvature",help="Analytic second derivative on an exactly authenticated 10e singlet field line")
    sp.add_argument("path",help="Exact accepted public 10e singlet one-chord receipt")
    sp.add_argument("stark",help="Exact accepted signed singlet Stark receipt that used this exact path")
    sp.add_argument("--path-sha256",required=True)
    sp.add_argument("--stark-sha256",required=True)
    sp.add_argument("--pyscf-python",default=None,help="Absolute pinned PySCF scientific executable")
    sp.add_argument("--timeout",type=int,default=420)
    sp.add_argument("--json",action="store_true")
    sp.set_defaults(func=cmd_sparse_ten_electron_sp_singlet_stark_curvature)

    sp = sub.add_parser("sparse-ten-electron-sp-singlet-stark",help="Authenticated 10e singlet permanent dipoles and guarded directional static field")
    sp.add_argument("path",help="Exact accepted 10e singlet one-chord JSON result")
    sp.add_argument("--path-sha256",required=True)
    sp.add_argument("--node",type=int,help="Use a shared knot index; omit for landed knot")
    sp.add_argument("--field-direction",type=float,nargs=3,default=(1.,0.,0.),metavar=("X","Y","Z"))
    sp.add_argument("--field-halfwidth-au",type=float,default=.0008)
    sp.add_argument("--sample-field-au",type=float,default=0.)
    sp.add_argument("--pyscf-python",default=None,help="Absolute Python of pinned PySCF 2.15.1")
    sp.add_argument("--timeout",type=int,default=420)
    sp.add_argument("--json",action="store_true")
    sp.set_defaults(func=cmd_sparse_ten_electron_sp_singlet_stark)

    sp = sub.add_parser("sparse-ten-electron-sp-singlet-optical",help="Authenticated 10e singlet vertical optical property from prior whole-chord knot")
    sp.add_argument("path",help="Actual accepted sparse-ten-electron-sp-eom-step singlet JSON result")
    sp.add_argument("--path-sha256",required=True,help="Caller pin for exact file bytes")
    sp.add_argument("--node",type=int,action="append",help="Up to three shared knot indices; omit for landed knot")
    sp.add_argument("--pyscf-python",default=None,help="Absolute Python of pinned PySCF 2.15.1")
    sp.add_argument("--timeout",type=int,default=420)
    sp.add_argument("--json",action="store_true")
    sp.set_defaults(func=cmd_sparse_ten_electron_sp_singlet_optical)

    sp = sub.add_parser("sparse-ten-electron-sp-eom-triplet-step",help="One guarded 10e/7AO physical triplet EOM-EE-CCSD nuclear step")
    sp.add_argument("input",help="molviz.sparse-ten-electron-sp-eom-triplet-step/1 strict JSON")
    sp.add_argument("--pyscf-python",default=None,help="Absolute Python of pinned PySCF 2.15.1")
    sp.add_argument("--timeout",type=int,default=420)
    sp.add_argument("--json",action="store_true")
    sp.set_defaults(func=cmd_sparse_ten_electron_sp_eom_triplet_step)

    sp = sub.add_parser("sparse-ten-electron-sp-eom-triplet-nuclear",help="Ten-electron physical triplet EOM-EE-CCSD energy and Cartesian gradient")
    sp.add_argument("input",help="molviz.sparse-ten-electron-sp-eom-triplet-nuclear/1 strict JSON")
    sp.add_argument("--pyscf-python",default=None,help="Absolute Python of pinned PySCF 2.15.1")
    sp.add_argument("--timeout",type=int,default=100)
    sp.add_argument("--json",action="store_true")
    sp.set_defaults(func=cmd_sparse_ten_electron_sp_eom_triplet_nuclear)

    sp = sub.add_parser("sparse-ten-electron-sp-eom-step",help="One guarded same-state ten-electron singlet EOM-EE-CCSD nuclear step")
    sp.add_argument("input",help="molviz.sparse-ten-electron-sp-eom-step/1 strict JSON")
    sp.add_argument("--pyscf-python",default=None,help="Absolute Python of pinned PySCF 2.15.1")
    sp.add_argument("--timeout",type=int,default=420)
    sp.add_argument("--json",action="store_true")
    sp.set_defaults(func=cmd_sparse_ten_electron_sp_eom_step)

    sp = sub.add_parser("sparse-ten-electron-sp-eom-nuclear",help="Ten-electron EOM-EE-CCSD fixed-point singlet energy and analytic Cartesian gradient")
    sp.add_argument("input",help="molviz.sparse-ten-electron-sp-eom-nuclear/1 strict JSON")
    sp.add_argument("--pyscf-python",default=None,help="Absolute Python of pinned PySCF 2.15.1")
    sp.add_argument("--timeout",type=int,default=100)
    sp.add_argument("--json",action="store_true")
    sp.set_defaults(func=cmd_sparse_ten_electron_sp_eom_nuclear)

    sp = sub.add_parser("sparse-six-electron-sp-selected-local-permanent-ir",help="Relaxed neutral excited permanent dipole and local IR mode slopes")
    sp.add_argument("certificate",help="Original canonical neutral selected-root certificate")
    sp.add_argument("path",help="Exact accepted coherent trajectory")
    sp.add_argument("terminal",help="Exact positive terminal gradient-tolerance receipt")
    sp.add_argument("harmonic",help="Exact signed local harmonic result with fixed isotope patterns")
    sp.add_argument("--certificate-sha256",required=True)
    sp.add_argument("--path-sha256",required=True)
    sp.add_argument("--terminal-sha256",required=True)
    sp.add_argument("--harmonic-sha256",required=True)
    sp.add_argument("--pyscf-python",default=None,help="Absolute Python of pinned PySCF 2.15.1")
    sp.add_argument("--timeout",type=int,default=480)
    sp.add_argument("--json",action="store_true")
    sp.set_defaults(func=cmd_sparse_six_electron_sp_selected_local_permanent_ir)

    sp = sub.add_parser("sparse-six-electron-sp-eom-opt",help="Up to two guarded seven-Cartesian-AO six-electron singlet EOM steps with restart")
    sp.add_argument("input",help="molviz.sparse-six-electron-sp-eom-opt/1 JSON")
    sp.add_argument("--pyscf-python",default=None,help="Absolute Python of pinned PySCF 2.15.1")
    sp.add_argument("--timeout",type=int,default=600)
    sp.add_argument("--checkpoint-in",default=None)
    sp.add_argument("--checkpoint-sha256",default=None)
    sp.add_argument("--checkpoint-out",default=None)
    sp.add_argument("--json",action="store_true")
    sp.set_defaults(func=cmd_sparse_six_electron_sp_eom_opt)

    sp = sub.add_parser("sparse-six-electron-sp-eom-nuclear",help="Seven-Cartesian-AO six-electron EOM gradient and optional verified short descent")
    sp.add_argument("input",help="molviz.sparse-six-electron-sp-eom-nuclear/1 JSON")
    sp.add_argument("--pyscf-python",default=None,help="Absolute Python of pinned PySCF 2.15.1")
    sp.add_argument("--timeout",type=int,default=500)
    sp.add_argument("--json",action="store_true")
    sp.set_defaults(func=cmd_sparse_six_electron_sp_eom_nuclear)

    sp = sub.add_parser("sparse-six-electron-eom-opt",help="Up to two same-state guarded six-electron EOM steps with restart")
    sp.add_argument("input",help="molviz.sparse-six-electron-eom-opt/1 JSON")
    sp.add_argument("--pyscf-python",default=None,help="Absolute Python of pinned PySCF 2.15.1")
    sp.add_argument("--timeout",type=int,default=500)
    sp.add_argument("--checkpoint-in",default=None)
    sp.add_argument("--checkpoint-sha256",default=None)
    sp.add_argument("--checkpoint-out",default=None)
    sp.add_argument("--json",action="store_true")
    sp.set_defaults(func=cmd_sparse_six_electron_eom_opt)

    sp = sub.add_parser("sparse-six-electron-eom-descent",help="One joined-path guarded sparse six-electron EOM nuclear descent step")
    sp.add_argument("input",help="molviz.sparse-six-electron-eom-descent/1 JSON")
    sp.add_argument("--pyscf-python",default=None,help="Absolute Python of pinned PySCF 2.15.1")
    sp.add_argument("--timeout",type=int,default=220)
    sp.add_argument("--json",action="store_true")
    sp.set_defaults(func=cmd_sparse_six_electron_eom_descent)

    sp = sub.add_parser("sparse-sp-diatomic-eom",help="Small p-bearing diatomic EOM nuclear adjoint and guarded short bond step")
    sp.add_argument("input",help="molviz.sparse-sp-four-electron-diatomic-eom/1 JSON")
    sp.add_argument("--pyscf-python",default=None,help="Absolute Python of pinned PySCF 2.15.1")
    sp.add_argument("--timeout",type=int,default=360)
    sp.add_argument("--json",action="store_true")
    sp.set_defaults(func=cmd_sparse_sp_diatomic_eom)

    sp = sub.add_parser("sparse-sp-triatomic-eom",help="Bent p-bearing triatomic EOM analytic gradient and guarded Cartesian descent")
    sp.add_argument("input",help="molviz.sparse-sp-four-electron-triatomic-eom/1 JSON")
    sp.add_argument("--pyscf-python",default=None,help="Absolute Python of pinned PySCF 2.15.1")
    sp.add_argument("--timeout",type=int,default=420)
    sp.add_argument("--json",action="store_true")
    sp.set_defaults(func=cmd_sparse_sp_triatomic_eom)

    sp = sub.add_parser("sparse-sp-triatomic-opt",help="Same-chart nonlinear p EOM steps with exact-hash restart")
    sp.add_argument("input",help="molviz.sparse-sp-four-electron-triatomic-opt/1 JSON")
    sp.add_argument("--pyscf-python",default=None,help="Absolute Python of pinned PySCF 2.15.1")
    sp.add_argument("--timeout",type=int,default=1000)
    sp.add_argument("--checkpoint-in",default=None)
    sp.add_argument("--checkpoint-sha256",default=None)
    sp.add_argument("--checkpoint-out",default=None)
    sp.add_argument("--json",action="store_true")
    sp.set_defaults(func=cmd_sparse_sp_triatomic_opt)

    sp = sub.add_parser("eom-bond-relax",help="Linux/Windows CPU：沿固定键轴的单重态 EOM-EE-CCSD 数值约束松弛")
    sp.add_argument("input",help="molviz.eom-ccsd-constrained-bond-relax/1 JSON")
    sp.add_argument("--pyscf-python",help="PySCF 2.15.1 解释器或当前 Python")
    sp.add_argument("--timeout",type=float,default=420.,help="总时限（1–720 秒）")
    sp.add_argument("--json",action="store_true")
    sp.set_defaults(func=cmd_eom_bond_relax)

    sp = sub.add_parser("eom-cartesian-derivative",help="Linux/Windows CPU 固定构型 EOM-EE-CCSD 单重态数值笛卡尔梯度")
    sp.add_argument("input",help="molviz.rhf-eom-ee-cartesian/1 JSON")
    sp.add_argument("--pyscf-python",help="PySCF 2.15.1 解释器，或用当前 Python")
    sp.add_argument("--timeout",type=float,default=240.,help="总时限（1–360 秒）")
    sp.add_argument("--json",action="store_true")
    sp.set_defaults(func=cmd_eom_cartesian)

    sp = sub.add_parser("pbc-volume-relax", help="Linux/Windows CPU：Γ 点 PBE/GTH 固定轴比和分数坐标的局部体积松弛")
    sp.add_argument("input", help="声明同一固定点阵模型、外压与 log(V/V0) 括区的 JSON")
    sp.add_argument("--pyscf-python")
    sp.add_argument("--timeout", type=int, default=1200)
    sp.add_argument("--json", action="store_true")
    sp.set_defaults(func=cmd_pbc_volume)

    sp = sub.add_parser("pbc-shear-stress", help="Linux/Windows CPU：Γ 点 PBE/GTH 的一个指定数值剪应力分量")
    sp.add_argument("input", help="molviz.pbc-pbe-shear-stress/1 JSON；指定 xy、xz 或 yz")
    sp.add_argument("--pyscf-python")
    sp.add_argument("--timeout", type=int, default=480)
    sp.add_argument("--json", action="store_true")
    sp.set_defaults(func=cmd_pbc_shear)

    sp = sub.add_parser("pbc-stress", help="Linux/Windows CPU Γ 点 PBE/GTH 固定分数坐标的数值法向应力")
    sp.add_argument("input", help="独立 JSON 请求；不是晶胞优化")
    sp.add_argument("--pyscf-python")
    sp.add_argument("--timeout", type=int, default=900)
    sp.add_argument("--json", action="store_true")
    sp.set_defaults(func=cmd_pbc_stress)

    sp = sub.add_parser("pbc-ionic", help="Linux/Windows CPU Γ 点 PBE/GTH 固定晶胞离子力与双原子键长约束松弛")
    sp.add_argument("input",help="molviz.pbc-pbe-ionic/1 JSON")
    sp.add_argument("--pyscf-python")
    sp.add_argument("--timeout",type=float,default=240.)
    sp.add_argument("--json",action="store_true")
    sp.set_defaults(func=cmd_pbc_ionic)

    sp = sub.add_parser("pbc-sp", help="CPU 三维周期 Γ 点 PBE 单点（独立 JSON 请求）")
    sp.add_argument("input", help="molviz.pbc-pbe-sp/1 JSON")
    sp.add_argument("--pyscf-python", help="PySCF 2.15.1 的解释器；默认读 MOLVIZ_PYSCF_PYTHON 或当前 Python")
    sp.add_argument("--timeout", type=float, default=120, help="终止时限秒数（1..180）")
    sp.add_argument("--json", action="store_true", help="输出可核查的单点计算 JSON")
    sp.set_defaults(func=cmd_pbc_sp)

    sp = sub.add_parser("pbc-mesh-sweep", help="有限次周期 Γ 点 PBE 显式网格灵敏度比较")
    sp.add_argument("input", help="molviz.pbc-pbe-mesh-sweep/1 JSON")
    sp.add_argument("--pyscf-python", help="PySCF 2.15.1 的解释器；默认读 MOLVIZ_PYSCF_PYTHON 或当前 Python")
    sp.add_argument("--timeout", type=float, default=120, help="全部网格的时间预算（秒，2..180）")
    sp.add_argument("--mesh-timeout", type=float, default=60, help="每个网格的时限（秒，1..180）")
    sp.add_argument("--json", action="store_true", help="输出所有状态与通过验收的原始记录")
    sp.set_defaults(func=cmd_pbc_mesh_sweep)

    sp = sub.add_parser("aimd", help="CPU 微型 RHF Born–Oppenheimer NVE 动力学")
    sp.add_argument("input", help="molviz.hf-bomd/1 JSON；H₂ 可选固定点电荷外场")
    sp.add_argument("--pyscf-python", help="PySCF 2.15.1 解释器路径或 PATH 中的程序名；默认读 MOLVIZ_PYSCF_PYTHON 或当前 Python")
    sp.add_argument("--timeout", type=float, default=120, help="终止时限秒数（1..180）")
    sp.add_argument("--json", action="store_true", help="输出完整轨迹及单位/模型验收证据")
    sp.set_defaults(func=cmd_aimd)

    sp = sub.add_parser("aimd-restart", help="Linux/Windows RHF 气相 NVE 轨迹验收并续算")
    sp.add_argument("previous", help="先前成功运行的 aimd 或 aimd-restart JSON 文件")
    sp.add_argument("--expected-sha256", required=True, help="可信旧文件的 64 位 SHA-256")
    sp.add_argument("--steps", type=int, required=True, help="新增 1..20 步；累计最多 80 步")
    sp.add_argument("--pyscf-python", help="PySCF 2.15.1 解释器")
    sp.add_argument("--timeout", type=float, default=120, help="终止时限秒数（1..180）")
    sp.add_argument("--json", action="store_true", help="输出累计完整轨迹，含续算交界验证")
    sp.set_defaults(func=cmd_aimd_restart)

    sp = sub.add_parser("embed-sp", help="RHF 固定点电荷静电嵌入单点")
    sp.add_argument("input", help="molviz.rhf-point-charge-embedding/1 JSON")
    sp.add_argument("--pyscf-python", help="PySCF 2.15.1 解释器；默认读 MOLVIZ_PYSCF_PYTHON 或当前 Python")
    sp.add_argument("--timeout", type=float, default=120, help="终止时限秒数（1..180）")
    sp.add_argument("--json", action="store_true", help="输出真空及嵌入总能量、各分项和验收证据")
    sp.set_defaults(func=cmd_embed_sp)

    sp = sub.add_parser("polyatomic-harmonic-fc", help="Linux/Windows CPU：给定两端点谐模型的多原子 Franck–Condon 发射线列")
    sp.add_argument("input", help="两端点几何、Cartesian Hessian、能隙的 JSON")
    sp.add_argument("--max-quanta", type=int, choices=(0,1,2), default=2, help="末态总振动量子数上限")
    sp.add_argument("--json", action="store_true")
    sp.set_defaults(func=cmd_polyatomic_harmonic_fc)

    sp = sub.add_parser("casscf-gradient",help="Linux/Windows CPU 固定构型单重态 CASSCF 解析笛卡尔梯度")
    sp.add_argument("input",help="molviz.casscf-analytic-gradient/1 JSON")
    sp.add_argument("--pyscf-python",help="PySCF 2.15.1 解释器或当前 Python")
    sp.add_argument("--timeout",type=float,default=120.,help="总时限 1–300 秒")
    sp.add_argument("--json",action="store_true")
    sp.set_defaults(func=cmd_casscf_gradient)

    sp = sub.add_parser("casscf4-gradient",help="Linux/Windows CPU 固定构型四活性电子单重态 CASSCF 解析笛卡尔梯度")
    sp.add_argument("input",help="molviz.casscf4-analytic-gradient/1 JSON")
    sp.add_argument("--pyscf-python",help="PySCF 2.15.1 解释器或当前 Python")
    sp.add_argument("--timeout",type=float,default=180.,help="总时限 1–300 秒")
    sp.add_argument("--json",action="store_true")
    sp.set_defaults(func=cmd_casscf4_gradient)

    sp = sub.add_parser("sa-casscf-gradient",help="Linux/Windows CPU 两单重态加权 SA-CASSCF 解析核梯度")
    sp.add_argument("input",help="molviz.sa-casscf-analytic-gradient/1 JSON")
    sp.add_argument("--pyscf-python",help="PySCF 2.15.1 解释器或当前 Python")
    sp.add_argument("--timeout",type=float,default=180.,help="总时限 1–300 秒")
    sp.add_argument("--json",action="store_true")
    sp.set_defaults(func=cmd_sa_casscf_gradient)

    sp = sub.add_parser("sa-casscf-electric-transition",help="Linux/Windows CPU 双单重态 SA-CASSCF 长度规范电跃迁")
    sp.add_argument("input",help="molviz.sa-casscf-electric-transition/1 JSON")
    sp.add_argument("--pyscf-python",help="PySCF 2.15.1 解释器或当前 Python")
    sp.add_argument("--timeout",type=float,default=180.,help="总时限 1–300 秒")
    sp.add_argument("--json",action="store_true")
    sp.set_defaults(func=cmd_sa_casscf_electric_transition)

    sp = sub.add_parser("sa-casscf-derivative-coupling",help="Linux/Windows CPU 两单重态 SA-CASSCF 数值导数耦合")
    sp.add_argument("input",help="molviz.sa-casscf-derivative-coupling/1 JSON")
    sp.add_argument("--pyscf-python",help="PySCF 2.15.1 解释器或当前 Python")
    sp.add_argument("--timeout",type=float,default=240.,help="完整差分步总时限 1–420 秒")
    sp.add_argument("--json",action="store_true")
    sp.set_defaults(func=cmd_sa_casscf_derivative_coupling)

    sp = sub.add_parser("sa-casscf-weighted-polarizability",help="Linux/Windows CPU 两单重态固定加权 SA-CASSCF 静态电极化率")
    sp.add_argument("input",help="molviz.sa-casscf-weighted-static-polarizability/1 JSON")
    sp.add_argument("--pyscf-python",help="PySCF 2.15.1 解释器或当前 Python")
    sp.add_argument("--timeout",type=float,default=180.,help="总工作时限 1–240 秒")
    sp.add_argument("--json",action="store_true")
    sp.set_defaults(func=cmd_sa_casscf_weighted_polarizability)

    sp = sub.add_parser("sa-casscf-rootwise-gradient",help="Linux/Windows CPU 的固定权重共轨道 SA-CASSCF 逐根解析梯度")
    sp.add_argument("input",help="molviz.sa-casscf-rootwise-analytic-gradient/1 JSON")
    sp.add_argument("--pyscf-python",help="PySCF 2.15.1 解释器或当前 Python")
    sp.add_argument("--timeout",type=float,default=180.,help="总时限 1–240 秒")
    sp.add_argument("--json",action="store_true")
    sp.set_defaults(func=cmd_sa_casscf_rootwise_gradient)

    sp = sub.add_parser("sa-casscf-weighted-hyperpolarizability",help="Linux/Windows CPU 固定权重两单重态 SA-CASSCF 静态电子 β")
    sp.add_argument("input",help="molviz.sa-casscf-weighted-static-hyperpolarizability/1 JSON")
    sp.add_argument("--pyscf-python",help="PySCF 2.15.1 解释器或当前 Python")
    sp.add_argument("--timeout",type=float,default=180.,help="工作时限 1–240 秒")
    sp.add_argument("--json",action="store_true")
    sp.set_defaults(func=cmd_sa_casscf_weighted_hyperpolarizability)

    sp = sub.add_parser("sa-casscf-rootwise-static-energy-polarizability",
                        help="Linux/Windows CPU 共用固定权重 SA 轨道的逐态静电场能量曲率")
    sp.add_argument("input",help="molviz.sa-casscf-rootwise-static-energy-polarizability/1 JSON")
    sp.add_argument("--pyscf-python",help="PySCF 2.15.1 解释器或当前 Python")
    sp.add_argument("--timeout",type=float,default=180.,help="后台计算工作时限 1–240 秒")
    sp.add_argument("--json",action="store_true")
    sp.set_defaults(func=cmd_sa_casscf_rootwise_static_energy_polarizability)

    sp = sub.add_parser("oniom-bridge",help="Linux/Windows CPU 固定分区的单 C–C 桥气相两层 QM:QM 能量和解析核力")
    sp.add_argument("input",help="molviz.qmqm-oniom-bridge/1；显式键图、实原子子集和比例氢封端")
    sp.add_argument("--pyscf-python",help="PySCF 2.15.1 的解释器路径")
    sp.add_argument("--timeout",type=float,default=120.,help="后台计算工作时限 1–240 秒")
    sp.add_argument("--json",action="store_true")
    sp.set_defaults(func=cmd_oniom_bridge)

    sp = sub.add_parser("spinfree-mrcisd",help="Linux/Windows CPU 小体系冻结 CAS(2,2) 轨道的自旋纯非收缩 MR-CISD")
    sp.add_argument("input",help="molviz.spinfree-mrcisd/1；显式的活动 RHF 轨道标签")
    sp.add_argument("--pyscf-python",help="PySCF 2.15.1 的解释器路径")
    sp.add_argument("--timeout",type=float,default=120.,help="后台计算工作时限 1–240 秒")
    sp.add_argument("--json",action="store_true")
    sp.set_defaults(func=cmd_spinfree_mrcisd)

    sp = sub.add_parser("dyall-sc-nevpt2",help="Linux/Windows CPU 四／六电子固定 CAS(2,2) 基态的 Dyall SC-NEVPT2 能量")
    sp.add_argument("input",help="molviz.dyall-sc-nevpt2/1；固定基态活性 RHF 轨道标签")
    sp.add_argument("--pyscf-python",help="PySCF 2.15.1 的解释器路径")
    sp.add_argument("--timeout",type=float,default=120.,help="后台计算工作时限 1–240 秒")
    sp.add_argument("--json",action="store_true")
    sp.set_defaults(func=cmd_dyall_sc_nevpt2)

    sp = sub.add_parser("spinfree-mrcisd-absorption",help="Linux/Windows CPU 冻结 CASSCF 小体系 MR-CISD 长度规范吸收")
    sp.add_argument("input",help="molviz.spinfree-mrcisd-absorption/1 JSON")
    sp.add_argument("--pyscf-python",help="PySCF 2.15.1 的解释器路径")
    sp.add_argument("--timeout",type=float,default=180.,help="后台计算时限 1–240 秒")
    sp.add_argument("--json",action="store_true")
    sp.set_defaults(func=cmd_spinfree_mrcisd_absorption)

    sp = sub.add_parser("counterpoise", help="固定构型双片段 RHF Boys–Bernardi BSSE 校正")
    sp.add_argument("input", help="molviz.rhf-counterpoise/1 JSON")
    sp.add_argument("--pyscf-python", help="PySCF 2.15.1 解释器路径或 PATH 中的程序名；默认读 MOLVIZ_PYSCF_PYTHON 或当前 Python")
    sp.add_argument("--timeout", type=float, default=120, help="五个单点的合用时限（1..180 秒）")
    sp.add_argument("--json", action="store_true", help="输出五个总能量、校正及实核/幽灵基组审计")
    sp.set_defaults(func=cmd_counterpoise)

    sp = sub.add_parser("counterpoise-gradient", help="两个固定构型的 RHF Boys–Bernardi 相互作用梯度")
    sp.add_argument("input", help="molviz.rhf-counterpoise/1；仅限冻结 He₂/6-31G 与交错 H₂⋯H₂/STO-3G")
    sp.add_argument("--pyscf-python", help="PySCF 2.15.1 解释器路径或 PATH 中的程序名；默认读 MOLVIZ_PYSCF_PYTHON 或当前 Python")
    sp.add_argument("--timeout", type=float, default=120, help="五个梯度的合用时限（1..180 秒）")
    sp.add_argument("--json", action="store_true", help="输出已复核的五个梯度、幽灵中心和力符号")
    sp.set_defaults(func=cmd_counterpoise_gradient)

    sp = sub.add_parser("uhf-cpcm-absorption", help="Isolated UHF/TDHF solute electric absorption sticks in nonequilibrium fixed-cavity C-PCM")
    sp.add_argument("input", help="molviz.uhf-cpcm-noneq-isolated-absorption-task/1 JSON")
    sp.add_argument("--pyscf-python", help="pinned PySCF 2.15.1 interpreter")
    sp.add_argument("--timeout", type=float, default=120)
    sp.add_argument("--json", action="store_true")
    sp.set_defaults(func=cmd_uhf_cpcm_absorption)

    sp = sub.add_parser("rhf-giao-shielding", help="All-electron RHF London/GIAO absolute NMR shielding tensors (Linux CPU)")
    sp.add_argument("input", help="molviz.rhf-giao-shielding-task/1 JSON")
    sp.add_argument("--pyscf-python", help="pinned PySCF 2.15.1 interpreter")
    sp.add_argument("--timeout", type=float, default=90)
    sp.add_argument("--json", action="store_true")
    sp.set_defaults(func=cmd_rhf_giao_shielding)

    sp = sub.add_parser("rks-svwn5-giao-shielding", help="Density-only SVWN5 RKS London/GIAO NMR shielding tensors (Linux CPU)")
    sp.add_argument("input", help="molviz.rks-svwn5-giao-shielding-task/1 JSON")
    sp.add_argument("--pyscf-python", help="pinned PySCF 2.15.1 interpreter")
    sp.add_argument("--timeout", type=float, default=120)
    sp.add_argument("--json", action="store_true")
    sp.set_defaults(func=cmd_rks_svwn5_giao_shielding)

    sp = sub.add_parser("rks-pbe-giao-shielding", help="Pure GGA PBE RKS London/GIAO NMR shielding tensors (Linux CPU)")
    sp.add_argument("input", help="molviz.rks-pbe-giao-shielding-task/1 JSON")
    sp.add_argument("--pyscf-python", help="pinned PySCF 2.15.1 interpreter")
    sp.add_argument("--timeout", type=float, default=120)
    sp.add_argument("--json", action="store_true")
    sp.set_defaults(func=cmd_rks_pbe_giao_shielding)

    sp = sub.add_parser("rhf-ramsey-coupling", help="Nonrelativistic all-term RHF indirect nuclear Ramsey J (Linux CPU)")
    sp.add_argument("input", help="molviz.rhf-ramsey-coupling-task/1 JSON")
    sp.add_argument("--pyscf-python", help="pinned PySCF 2.15.1 interpreter")
    sp.add_argument("--timeout", type=float, default=120)
    sp.add_argument("--json", action="store_true")
    sp.set_defaults(func=cmd_rhf_ramsey_coupling)

    sp = sub.add_parser("rhf-shg", help="Closed-shell RHF/TDHF nonresonant second harmonic first hyperpolarizability (Linux CPU)")
    sp.add_argument("input", help="molviz.rhf-tdhf-second-harmonic-beta-task/1 JSON")
    sp.add_argument("--pyscf-python", help="pinned PySCF 2.15.1 interpreter")
    sp.add_argument("--timeout", type=float, default=120)
    sp.add_argument("--json", action="store_true")
    sp.set_defaults(func=cmd_rhf_shg)

    sp = sub.add_parser("rhf-mixed-beta", help="Nondegenerate RHF/TDHF sum- and difference-frequency beta (Linux CPU)")
    sp.add_argument("input", help="molviz.rhf-tdhf-nondegenerate-frequency-mixing-beta-task/1 JSON")
    sp.add_argument("--pyscf-python", help="pinned PySCF 2.15.1 interpreter")
    sp.add_argument("--timeout", type=float, default=120)
    sp.add_argument("--json", action="store_true")
    sp.set_defaults(func=cmd_rhf_mixed_beta)

    sp = sub.add_parser("pbc-gamma-phonons", help="Fixed-cell Gamma nuclear force constants and harmonic optical modes (Linux CPU)")
    sp.add_argument("input", help="molviz.pbc-pbe-gamma-force-constants/1 JSON")
    sp.add_argument("--pyscf-python", help="pinned PySCF 2.15.1 interpreter")
    sp.add_argument("--timeout", type=float, default=650)
    sp.add_argument("--json", action="store_true")
    sp.set_defaults(func=cmd_pbc_gamma_phonons)

    sp = sub.add_parser("pbc-kmesh-phonons", help="Electronic 2-point k-mesh fixed-cell nuclear Gamma modes (Linux CPU)")
    sp.add_argument("input", help="molviz.pbc-pbe-kmesh-nuclear-gamma-force-constants/1 JSON")
    sp.add_argument("--pyscf-python", help="pinned PySCF 2.15.1 interpreter")
    sp.add_argument("--timeout", type=float, default=1050)
    sp.add_argument("--json", action="store_true")
    sp.set_defaults(func=cmd_pbc_kmesh_phonons)

    sp = sub.add_parser("pbc-kmesh-relax", help="Local two-electronic-k fixed-cell ionic relaxation (Linux CPU)")
    sp.add_argument("input", help="molviz.pbc-pbe-kmesh-ionic-relax/1 JSON")
    sp.add_argument("--pyscf-python", help="pinned PySCF 2.15.1 interpreter")
    sp.add_argument("--timeout", type=float, default=900)
    sp.add_argument("--json", action="store_true")
    sp.set_defaults(func=cmd_pbc_kmesh_relax)

    sp = sub.add_parser("pbc-half-q", help="Actual commensurate nuclear half-q modes in doubled cell (Linux CPU)")
    sp.add_argument("input", help="molviz.pbc-pbe-nuclear-half-q/1 JSON")
    sp.add_argument("--pyscf-python", help="pinned PySCF 2.15.1 interpreter")
    sp.add_argument("--timeout", type=float, default=1150)
    sp.add_argument("--json", action="store_true")
    sp.set_defaults(func=cmd_pbc_halfq)

    sp = sub.add_parser("uks-optical-placzek", help="UKS nonequilibrium C-PCM projected optical Raman activity, optionally using a verified harmonic mode")
    sp.add_argument("input", help="molviz.uks-noneq-optical-cpcm-placzek-task/1 JSON")
    sp.add_argument("--pyscf-python", help="pinned PySCF 2.15.1 interpreter")
    sp.add_argument("--timeout", type=float, default=330)
    sp.add_argument("--json", action="store_true")
    sp.set_defaults(func=cmd_uks_optical_placzek)

    sp = sub.add_parser("uks-cpcm-vibrations", help="Static-equilibrium open-shell semilocal UKS C-PCM nuclear Hessian and internal harmonic modes")
    sp.add_argument("input", help="molviz.uks-equilibrium-cpcm-vibration-task/1 JSON")
    sp.add_argument("--pyscf-python", help="pinned PySCF 2.15.1 interpreter")
    sp.add_argument("--timeout", type=float, default=280)
    sp.add_argument("--json", action="store_true")
    sp.set_defaults(func=cmd_uks_cpcm_vibrations)

    sp = sub.add_parser("uhf-cpcm-relax", help="Relax a local equilibrium UHF/SWIG C-PCM geometry; compute modes and optional mode-linked optical Raman activity")
    sp.add_argument("input", help="molviz.uhf-equilibrium-cpcm-relax-task/1 JSON")
    sp.add_argument("--pyscf-python", help="pinned PySCF 2.15.1 interpreter")
    sp.add_argument("--timeout", type=float, default=160)
    sp.add_argument("--json", action="store_true")
    sp.set_defaults(func=cmd_uhf_cpcm_relax)

    sp = sub.add_parser("uhf-cpcm-vibrations", help="Static-equilibrium C-PCM UHF Cartesian Hessian and harmonic internal modes")
    sp.add_argument("input", help="molviz.uhf-equilibrium-cpcm-vibration-task/1 JSON")
    sp.add_argument("--pyscf-python", help="pinned PySCF 2.15.1 interpreter")
    sp.add_argument("--timeout", type=float, default=150)
    sp.add_argument("--json", action="store_true")
    sp.set_defaults(func=cmd_uhf_cpcm_vibrations)

    sp = sub.add_parser("uhf-optical-placzek", help="UHF fixed-SWIG projected nonresonant optical Placzek derivatives on supplied mass-weighted directions")
    sp.add_argument("input", help="molviz.uhf-noneq-optical-cpcm-projected-placzek-task/1 JSON")
    sp.add_argument("--pyscf-python", help="pinned PySCF 2.15.1 interpreter")
    sp.add_argument("--timeout", type=float, default=120)
    sp.add_argument("--json", action="store_true")
    sp.set_defaults(func=cmd_uhf_optical_placzek)

    sp = sub.add_parser("uhf-cpcm-dynamic-polarizability", help="Open-shell UHF/TDHF nonequilibrium fixed-cavity C-PCM dynamic solute response")
    sp.add_argument("input", help="molviz.uhf-cpcm-noneq-dynamic-solute-polarizability-task/1 JSON")
    sp.add_argument("--pyscf-python", help="pinned PySCF 2.15.1 interpreter")
    sp.add_argument("--timeout", type=float, default=120)
    sp.add_argument("--json", action="store_true")
    sp.set_defaults(func=cmd_uhf_cpcm_dynamic_polarizability)

    sp = sub.add_parser("uks-cpcm-absorption", help="Isolated UKS/TDDFT solute electric absorption sticks in nonequilibrium fixed-cavity C-PCM")
    sp.add_argument("input", help="molviz.uks-cpcm-noneq-isolated-absorption-task/1 JSON")
    sp.add_argument("--pyscf-python", help="pinned PySCF 2.15.1 interpreter")
    sp.add_argument("--timeout", type=float, default=120)
    sp.add_argument("--json", action="store_true")
    sp.set_defaults(func=cmd_uks_cpcm_absorption)

    sp = sub.add_parser("uks-cpcm-dynamic-polarizability", help="Open-shell semilocal UKS/TDDFT nonequilibrium fixed-cavity C-PCM dynamic solute response")
    sp.add_argument("input", help="molviz.uks-cpcm-noneq-dynamic-solute-polarizability-task/1 JSON")
    sp.add_argument("--pyscf-python", help="pinned PySCF 2.15.1 interpreter")
    sp.add_argument("--timeout", type=float, default=120)
    sp.add_argument("--json", action="store_true")
    sp.set_defaults(func=cmd_uks_cpcm_dynamic_polarizability)

    sp = sub.add_parser("uks-cpcm-polarizability", help="Open-shell semilocal UKS fixed-cavity C-PCM solute-only static polarizability")
    sp.add_argument("input", help="molviz.uks-cpcm-solute-static-polarizability-task/1 JSON")
    sp.add_argument("--pyscf-python", help="PySCF 2.15.1 interpreter")
    sp.add_argument("--timeout", type=float, default=120)
    sp.add_argument("--json", action="store_true")
    sp.set_defaults(func=cmd_uks_cpcm_polarizability)

    sp = sub.add_parser("uks-isolated-transitions", help="Open-shell SVWN/PBE UKS full TDDFT isolated electric transition dipoles and dyads")
    sp.add_argument("input", help="molviz.uks-tddft-isolated-transition-task/1 JSON")
    sp.add_argument("--pyscf-python", help="PySCF 2.15.1 interpreter")
    sp.add_argument("--timeout", type=float, default=120)
    sp.add_argument("--json", action="store_true")
    sp.set_defaults(func=cmd_uks_isolated_transitions)

    sp = sub.add_parser("uks-static-hyperpolarizability", help="Open-shell SVWN UKS analytic static first hyperpolarizability")
    sp.add_argument("input", help="molviz.uks-svwn-static-first-hyperpolarizability-task/1 JSON")
    sp.add_argument("--pyscf-python", help="PySCF 2.15.1 interpreter")
    sp.add_argument("--timeout", type=float, default=120)
    sp.add_argument("--json", action="store_true")
    sp.set_defaults(func=cmd_uks_static_hyperpolarizability)

    sp = sub.add_parser("uks-dynamic-polarizability", help="Open-shell UKS spin-coupled TDDFT below-pole dynamic electric polarizability")
    sp.add_argument("input", help="molviz.uks-tdks-dynamic-polarizability-task/1 JSON")
    sp.add_argument("--pyscf-python", help="PySCF 2.15.1 interpreter")
    sp.add_argument("--timeout", type=float, default=120)
    sp.add_argument("--json", action="store_true")
    sp.set_defaults(func=cmd_uks_dynamic_polarizability)

    sp = sub.add_parser("uks-static-polarizability", help="Open-shell UKS with spin-dependent XC static electric polarizability")
    sp.add_argument("input", help="molviz.uks-semilocal-static-polarizability-task/1 JSON")
    sp.add_argument("--pyscf-python", help="PySCF 2.15.1 interpreter")
    sp.add_argument("--timeout", type=float, default=120)
    sp.add_argument("--json", action="store_true")
    sp.set_defaults(func=cmd_uks_static_polarizability)

    sp = sub.add_parser("uhf-tdhf-absorption", help="Open-shell UHF/TDHF selected isolated discrete absorption transitions")
    sp.add_argument("input", help="molviz.uhf-tdhf-isolated-absorption-task/1 JSON")
    sp.add_argument("--pyscf-python", help="PySCF 2.15.1 interpreter")
    sp.add_argument("--timeout", type=float, default=120)
    sp.add_argument("--json", action="store_true")
    sp.set_defaults(func=cmd_uhf_tdhf_absorption)

    sp = sub.add_parser("uhf-raman", help="Open-shell UHF static nonresonant Raman activities at stationary bent triatomic geometries")
    sp.add_argument("input", help="molviz.uhf-static-nonresonant-raman-task/1 JSON")
    sp.add_argument("--pyscf-python", help="PySCF 2.15.1 interpreter")
    sp.add_argument("--timeout", type=float, default=120)
    sp.add_argument("--json", action="store_true")
    sp.set_defaults(func=cmd_uhf_raman)

    sp = sub.add_parser("uhf-cpcm-polarizability", help="Open-shell UHF equilibrium fixed-cavity C-PCM solute polarizability")
    sp.add_argument("input", help="molviz.uhf-cpcm-solute-static-polarizability-task/1 JSON")
    sp.add_argument("--pyscf-python", help="PySCF 2.15.1 interpreter")
    sp.add_argument("--timeout", type=float, default=120)
    sp.add_argument("--json", action="store_true")
    sp.set_defaults(func=cmd_uhf_cpcm_polarizability)

    sp = sub.add_parser("uhf-static-hyperpolarizability", help="Open-shell UHF static first electric hyperpolarizability")
    sp.add_argument("input", help="molviz.uhf-static-first-hyperpolarizability-task/1 JSON")
    sp.add_argument("--pyscf-python", help="PySCF 2.15.1 interpreter")
    sp.add_argument("--timeout", type=float, default=120)
    sp.add_argument("--json", action="store_true")
    sp.set_defaults(func=cmd_uhf_static_hyperpolarizability)

    sp = sub.add_parser("uhf-dynamic-polarizability", help="Open-shell UHF/TDHF off-resonance dynamic electric polarizability")
    sp.add_argument("input", help="molviz.uhf-tdhf-dynamic-polarizability-task/1 JSON")
    sp.add_argument("--pyscf-python", help="PySCF 2.15.1 interpreter")
    sp.add_argument("--timeout", type=float, default=120)
    sp.add_argument("--json", action="store_true")
    sp.set_defaults(func=cmd_uhf_dynamic_polarizability)

    sp = sub.add_parser("uhf-static-polarizability", help="Open-shell UHF static clamped-nuclei electric polarizability")
    sp.add_argument("input", help="molviz.uhf-static-polarizability-task/1 JSON")
    sp.add_argument("--pyscf-python", help="PySCF 2.15.1 interpreter")
    sp.add_argument("--timeout", type=float, default=120)
    sp.add_argument("--json", action="store_true")
    sp.set_defaults(func=cmd_uhf_static_polarizability)

    sp = sub.add_parser("tdhf-polarizability", help="RHF/TDHF 离共振频率依赖电偶极极化率")
    sp.add_argument("input", help="molviz.rhf-tdhf-dynamic-polarizability-task/1 JSON")
    sp.add_argument("--pyscf-python", help="PySCF 2.15.1 解释器路径或 PATH 程序名")
    sp.add_argument("--timeout", type=float, default=120, help="计算时限（1–180 s）")
    sp.add_argument("--json", action="store_true", help="输出实 3×3 极化率张量与完整有限基组极点证据")
    sp.set_defaults(func=cmd_tdhf_polarizability)

    sp=sub.add_parser("counterpoise-gradient-general", help="显式中性 RHF 分片 Boys–Bernardi 相互作用梯度（≤30 AO）")
    sp.add_argument("input",help="molviz.rhf-counterpoise-gradient-general-task/1 JSON")
    sp.add_argument("--pyscf-python",help="PySCF 2.15.1 解释器路径或 PATH 程序名")
    sp.add_argument("--timeout",type=float,default=120,help="五个固定构型梯度总时限")
    sp.add_argument("--json",action="store_true",help="输出绝对和带符号组合梯度、幽灵运动及其审计")
    sp.set_defaults(func=cmd_counterpoise_gradient_general)

    sp = sub.add_parser("cpcm-polarizability", help="固定 C-PCM 空腔中的溶质静态电偶极响应")
    sp.add_argument("input",help="molviz.rhf-cpcm-solute-static-polarizability-task/1 JSON")
    sp.add_argument("--pyscf-python",help="PySCF 2.15.1 解释器路径或 PATH 程序名")
    sp.add_argument("--timeout",type=float,default=120,help="计算时限（1–180 s）")
    sp.add_argument("--json",action="store_true",help="输出真空/介电张量与固定空腔轨道响应证据")
    sp.set_defaults(func=cmd_cpcm_polarizability)

    sp = sub.add_parser("b3lyp-cpcm-polarizability", help="Linux/Windows B3LYP 固定 C-PCM 空腔中的溶质静态电偶极响应")
    sp.add_argument("input",help="molviz.b3lyp-cpcm-solute-static-polarizability-task/1 JSON")
    sp.add_argument("--pyscf-python",help="PySCF 2.15.1 解释器路径或 PATH 程序名")
    sp.add_argument("--timeout",type=float,default=120,help="计算时限（1–180 s）")
    sp.add_argument("--json",action="store_true",help="输出真空/介电张量与固定空腔轨道响应证据")
    sp.set_defaults(func=cmd_b3lyp_cpcm_polarizability)

    sp = sub.add_parser("tda-hessian", help="固定构型 RHF–TDA 低根数值 Hessian（非频率）")
    sp.add_argument("input", help="molviz.rhf-tda-cartesian-hessian/1 JSON")
    sp.add_argument("--pyscf-python", help="PySCF 2.15.1 解释器路径或 PATH 中的程序名；默认读 MOLVIZ_PYSCF_PYTHON 或当前 Python")
    sp.add_argument("--timeout", type=float, default=120, help="中心及所有位移点合用时限（1..180 秒）")
    sp.add_argument("--json", action="store_true", help="输出笛卡尔曲率及根跟踪、梯度、差分审计")
    sp.set_defaults(func=cmd_tda_hessian)

    sp = sub.add_parser("uccsdt-hessian", help="开壳层固定构型 UCCSD(T) 数值 Hessian")
    sp.add_argument("input", help="molviz.uccsdt-cartesian-hessian/1 JSON；仅 NH₂ 与 H₃")
    sp.add_argument("--pyscf-python", help="PySCF 2.15.1 解释器；默认读 MOLVIZ_PYSCF_PYTHON 或当前 Python")
    sp.add_argument("--timeout", type=float, default=150, help="全程时限（1..180 秒）")
    sp.add_argument("--solver", help="默认原范围 37 点；13 点可选 internal-ward-v1（两个固定输入）或 internal-ward-general-v1（实验性非线性三原子中性双重态，受维度与数值检查限制）")
    sp.add_argument("--json", action="store_true", help="输出矩阵和各点的解析梯度、分自旋续接证据")
    sp.set_defaults(func=cmd_uccsdt_hessian)

    sp = sub.add_parser("pbc-bands",help="CPU 周期 PBE 固定密度显式 k 路径采样")
    sp.add_argument("input",help="molviz.pbc-pbe-fixed-density-bands/1 JSON")
    sp.add_argument("--pyscf-python",help="PySCF 2.15.1 解释器；默认 MOLVIZ_PYSCF_PYTHON 或当前 Python")
    sp.add_argument("--timeout",type=float,default=120,help="单次参考和路径共用时限；1..180 秒")
    sp.add_argument("--json",action="store_true",help="输出本征值、参考密度和广义本征问题的核验记录")
    sp.set_defaults(func=cmd_pbc_bands)

    sp = sub.add_parser("pbc-dos-rebin",help="仅重绘导入的原始态密度 JSON，复核矩阵但不认证来源，不重做 SCF")
    sp.add_argument("input",help="原始 pbc-dos --json 输出文件")
    sp.add_argument("--source-sha256",required=True,help="原始文件的预期 SHA-256；不等于来源认证")
    sp.add_argument("--sigma-ev",required=True,type=float,help="高斯标准差，0.05–2 eV")
    sp.add_argument("--window-ev",required=True,type=float,nargs=2,metavar=("LOW","HIGH"))
    sp.add_argument("--bins",required=True,type=int,help="8–4096 箱，箱宽应在 0.0001 eV 至标准差之间")
    sp.add_argument("--json",action="store_true",help="输出导入复算的独立 JSON；默认带说明的 CSV")
    sp.set_defaults(func=cmd_pbc_dos_rebin)

    sp = sub.add_parser("pbc-dos",help="周期 PBE/KRKS 采样态密度与逐原子 Löwdin 投影")
    sp.add_argument("input",help="molviz.pbc-pbe-dos/1 JSON")
    sp.add_argument("--pyscf-python",help="PySCF 2.15.1；默认 MOLVIZ_PYSCF_PYTHON 或当前 Python")
    sp.add_argument("--timeout",type=float,default=120,help="后端时限秒数 1..180")
    sp.add_argument("--json",action="store_true",help="包含模型核验与投影证据；默认输出带说明的 CSV")
    sp.set_defaults(func=cmd_pbc_dos)

    sp = sub.add_parser("pbc-sampling-check",help="周期 PBE/KRKS 两组 FFT/XC 与两组 k 网格的交叉检查")
    sp.add_argument("input",help="molviz.pbc-pbe-sampling-check/1 JSON")
    sp.add_argument("--pyscf-python",help="PySCF 2.15.1；默认 MOLVIZ_PYSCF_PYTHON 或当前 Python")
    sp.add_argument("--timeout",type=float,default=360,help="总时限秒数 4..720，单点最多 180 秒")
    sp.add_argument("--json",action="store_true",help="输出四个单点、价电子密度低频傅里叶分量及交叉差分")
    sp.set_defaults(func=cmd_pbc_sampling_check)

    sp = sub.add_parser("pbc-kmesh-sp", help="CPU 周期 PBE/KRKS 显式小型 Γ 中心 k 网格单点")
    sp.add_argument("input", help="molviz.pbc-pbe-kmesh-sp/1 JSON")
    sp.add_argument("--pyscf-python", help="PySCF 2.15.1 解释器；默认读 MOLVIZ_PYSCF_PYTHON 或当前 Python")
    sp.add_argument("--timeout", type=float, default=120, help="终止时限秒数（1..180）")
    sp.add_argument("--json", action="store_true", help="输出每个输入晶胞的能量与 k 网格验收证据")
    sp.set_defaults(func=cmd_pbc_kmesh_sp)

    from .doctor import cmd_doctor

    sp = sub.add_parser("doctor", help="离线检查运行环境和作业目录")
    sp.add_argument("--json", action="store_true")
    sp.add_argument("--fix", action="store_true")
    sp.add_argument("--jobs-root")
    sp.add_argument("--profile", choices=("full", "core", "cpu"), default="full",
                    help="full 检查桌面与引擎；core 仅基础环境；cpu 仅检查 PySCF 依赖")
    sp.add_argument("--pyscf-python", help="仅 profile=cpu：选择实际运行 PySCF 的 Python")
    sp.set_defaults(func=cmd_doctor)

    from .schema import cmd_migrate

    sp = add("export", "导出几何、频率与结果摘要")
    sp.add_argument("--plugin", action="append", default=[], metavar="PATH")
    sp.add_argument("input")
    sp.add_argument("--format", required=True, help="molden/csv/xyz/json/pdb/sdf 或插件格式")
    sp.add_argument("-o", "--output", required=True)
    sp.set_defaults(func=_export_with_plugins)

    sp = sub.add_parser("migrate", help="迁移历史作业 JSON")
    sp.add_argument("input")
    sp.add_argument("--write", action="store_true")
    sp.add_argument("--json", action="store_true")
    sp.set_defaults(func=cmd_migrate)

    sp = add("info", "查看分子结构或后 HF 结果")
    sp.add_argument("--plugin", action="append", default=[], metavar="PATH")
    sp.add_argument("file", help="结构文件或 MP2/CCSD result.json")
    sp.add_argument("--atoms", action="store_true", help="JSON 里附带全部原子坐标")
    sp.set_defaults(func=cmd_info)

    sp = add("input", "生成 Gaussian 输入（勾选项 或 手写 route）")
    sp.add_argument("--plugin", action="append", default=[], metavar="PATH")
    sp.add_argument("file", help="结构文件")
    sp.add_argument("-o", "--output", help="输出 .gjf 路径；省略则打印到标准输出")
    sp.add_argument("--route", help="直接给完整 route 行，忽略下面的勾选项")
    sp.add_argument("--task", default="optfreq", help="opt / freq / optfreq / sp / td")
    sp.add_argument("--method", default="B3LYP", help="B3LYP / B3LYP-D3BJ / M06-2X / wB97XD …")
    sp.add_argument("--basis", default="6-31G(d)", help="6-31G(d) / 6-311++G(d,p) / def2TZVP …")
    sp.add_argument("--solvent", default="", help="甲醇 / Water / Methanol … 省略为气相")
    sp.add_argument("--solvent-model", default="IEF-PCM", choices=["", "IEF-PCM", "SMD"],
                    help="溶剂模型：IEF-PCM（默认）/ SMD / 空字符串=气相")
    sp.add_argument("--switch", action="append", metavar="KEY",
                    help="额外开关，可重复：ultrafine/d3/calcfc/scftight/nosymm/stable/guessmix")
    sp.add_argument("--extra", default="", help="原样拼到 route 末尾的其它文字")
    sp.add_argument("--mem", help="%%Mem，省略则沿用原文件或 2GB")
    sp.add_argument("--nproc", help="核心数，省略则沿用原文件或 8")
    sp.add_argument("--dry-run", action="store_true", help="只显示结果，不写盘")
    sp.set_defaults(func=cmd_input)


    sp = add("batch", "批量生成 Gaussian 输入（多个结构文件或目录）")
    sp.add_argument("files", nargs="+", help="结构文件或目录；目录会收集 .gjf/.xyz/.pdb/.sdf 等")
    sp.add_argument("-o", "--out-dir", default="batch_inputs",
                    help="输出目录，默认 ./batch_inputs")
    sp.add_argument("--route", help="所有文件共用一条 route；忽略下面的勾选项")
    sp.add_argument("--task", default="optfreq", help="opt / freq / optfreq / sp / td")
    sp.add_argument("--method", default="B3LYP", help="B3LYP / B3LYP-D3BJ / M06-2X / wB97XD …")
    sp.add_argument("--basis", default="6-31G(d)", help="6-31G(d) / 6-311++G(d,p) / def2TZVP …")
    sp.add_argument("--solvent", default="", help="甲醇 / Water / Methanol … 省略为气相")
    sp.add_argument("--solvent-model", default="IEF-PCM", choices=["", "IEF-PCM", "SMD"],
                    help="溶剂模型：IEF-PCM（默认）/ SMD / 空字符串=气相")
    sp.add_argument("--switch", action="append", metavar="KEY",
                    help="额外开关，可重复：ultrafine/d3/calcfc/scftight/nosymm/stable/guessmix")
    sp.add_argument("--extra", default="", help="原样拼到 route 末尾的其它文字")
    sp.add_argument("--mem", help="%%Mem，省略则每个文件沿用原 %%Mem 或 2GB")
    sp.add_argument("--nproc", help="核心数，省略则每个文件沿用原 %%NProcShared 或 8")
    sp.add_argument("--chk", action="store_true",
                    help="顺带写 %%chk= 指向输出同名的 .chk（Gaussian 作业用）")
    sp.add_argument("--dry-run", action="store_true", help="只显示将写到哪里，不写盘")
    sp.set_defaults(func=cmd_batch)

    sp = add("parse", "读 Gaussian 输出：能量、收敛、虚频、报错定位")
    sp.add_argument("file", help=".out / .log")
    sp.set_defaults(func=cmd_parse)

    sp = add("render", "离屏渲染结构图 PNG")
    sp.add_argument("--plugin", action="append", default=[], metavar="PATH")
    sp.add_argument("file", help="结构文件")
    sp.add_argument("-o", "--output", help="输出 PNG；省略则同名 .png")
    sp.add_argument("--style", default="ball", choices=sorted(_STYLES), help="ball/stick/space")
    sp.add_argument("--width", type=int, default=900)
    sp.add_argument("--height", type=int, default=700)
    sp.add_argument("--labels", action="store_true", help="显示元素标签（= --label-mode elem）")
    sp.add_argument("--label-mode", choices=("none", "elem", "index", "both"),
                    help="标签模式：none / elem（元素）/ index（序号）/ both（元素+序号）")
    sp.add_argument("--ss", type=int, default=2, choices=(1, 2, 3), help="超采样级别，默认 2")
    sp.set_defaults(func=cmd_render)

    sp = add("report", "导出单文件 HTML 报告（结构图 + 能量/频率/热力学）")
    sp.add_argument("file", help="结构文件")
    sp.add_argument("--job", help="作业目录或 result.json / *.out；省略则只出结构与 route")
    sp.add_argument("-o", "--output", help="输出 .html 路径；省略则 <分子名>_report.html")
    sp.add_argument("--title", help="报告标题；省略用文件里的分子标题")
    sp.add_argument("--dry-run", action="store_true", help="只显示将写到哪里，不生成")
    sp.set_defaults(func=cmd_report)

    sp = add("spectrum", "从 result.json 导出 UV-Vis / CD 光谱（CSV/SVG/JSON）")
    sp.add_argument("file", help="result.json，或包含 result.json 的作业目录")
    sp.add_argument("--kind", default="uv-vis", choices=("uv-vis", "cd"),
                    help="uv-vis（默认）/ cd；cd 需要旋转强度")
    sp.add_argument("--format", choices=("csv", "svg", "json"),
                    help="输出格式；省略按 -o 后缀推断，否则 svg")
    sp.add_argument("-o", "--output", help="输出路径；省略则打印到标准输出")
    sp.add_argument("--sigma", type=float, default=0.15,
                    help="展宽 σ（eV，高斯=标准差，洛伦兹=半高半宽）；0=棒状谱")
    sp.add_argument("--points", type=int, default=800, help="能量网格点数")
    sp.add_argument("--broadening", default="gaussian",
                    choices=("gaussian", "lorentzian"), help="展宽线型")
    sp.add_argument("--range", default="auto", help="能量窗口 auto 或 lo,hi（eV）")
    sp.add_argument("--min-intensity", type=float, default=0.0,
                    help="峰表过滤阈值（按绝对值）")
    sp.add_argument("--theme", default="dark", choices=("dark", "paper"),
                    help="SVG 主题")
    sp.add_argument("--title", help="SVG 标题")
    sp.set_defaults(func=cmd_spectrum)

    sp = add("remote", "通过 OpenSSH 提交和管理 Slurm/PBS 作业")
    sp.add_argument("action", choices=("doctor", "submit", "status", "cancel", "fetch"))
    sp.add_argument("target", nargs="?")
    sp.add_argument("--config", required=True)
    sp.add_argument("--job-id")
    sp.add_argument("--jobs-root", default="molviz_jobs")
    from .engine.remote import remote_cli
    sp.set_defaults(func=remote_cli)

    sp = add("gpu", "探测 PySCF GPU 环境")
    sp.add_argument("action", choices=("doctor",))
    sp.set_defaults(func=cmd_gpu_doctor)

    sp = add("run", "提交 task.json 并执行（mock / pyscf / g09）")
    sp.add_argument("--plugin", action="append", default=[], metavar="PATH")
    sp.add_argument("task", help="任务 JSON（engine, job_type, method, basis, molecule），PySCF 支持 tdopt")
    sp.add_argument("--jobs-root", help="作业根目录，默认读 MOLVIZ_JOBS，未设置时为 ./molviz_jobs")
    sp.add_argument("--engine", help="覆盖 task.engine（mock / pyscf / g09）")
    sp.add_argument("--job-id", help="覆盖 task.id")
    sp.add_argument("--engine-exe", help="Gaussian 可执行文件；默认读环境变量 MOLVIZ_G09")
    py_default = "当前 Python"
    sp.add_argument("--pyscf-python", help="PySCF 解释器绝对路径；默认读 MOLVIZ_PYSCF_PYTHON 或 " + py_default)
    sp.add_argument("--timeout", type=float, help="等待秒数；到期请求取消并等候终态，省略则一直等")
    sp.add_argument("--dry-run", action="store_true", help="只准备输入并打印，不执行计算")
    sp.add_argument("--gradient-method", choices=("analytic", "numeric"), help="CCSD(T) sp/opt")
    sp.add_argument("--allow-cpu-fallback", action="store_true",
                    help="GPU 不可用或计算子进程失败时，允许 PySCF 改用 CPU")
    sp.set_defaults(func=cmd_run)

    sp = add("job", "查看作业：status / list / result / artifacts")
    sp.add_argument("action", choices=("status", "list", "result", "artifacts"),
                    help="status=看进度，list=列全部，result=看结果，artifacts=列固定代次产物")
    sp.add_argument("job_id", nargs="?", help="作业 id（list 除外）")
    sp.add_argument("--run-id", help="仅 artifacts：指定要核对的代次")
    sp.add_argument("--jobs-root", help="作业根目录，默认读 MOLVIZ_JOBS，未设置时为 ./molviz_jobs")
    sp.add_argument("--state", help="list 时只看某状态：queued/running/done/failed/cancelled")
    sp.set_defaults(func=cmd_job)

    queue = sub.add_parser("queue", help="本地持久队列：add/list/start/pause/resume/cancel/retry")
    queue.add_argument("--jobs-root")
    actions = queue.add_subparsers(dest="queue_action", required=True)
    for action in ("add", "list", "start", "pause", "resume", "cancel", "retry"):
        parser = actions.add_parser(action)
        parser.add_argument("--jobs-root", default=argparse.SUPPRESS)
        parser.set_defaults(func=cmd_queue)
        if action == "add":
            parser.add_argument("file")
            parser.add_argument("--job-id")
            parser.add_argument("--priority", type=int, default=0)
            parser.add_argument("--max-attempts", type=int, default=1)
        elif action == "list":
            parser.add_argument("--state")
            parser.add_argument("--json", action="store_true")
        elif action == "start":
            parser.add_argument("--max-parallel", type=int, default=1)
            parser.add_argument("--foreground", action="store_true")
        else:
            parser.add_argument("job_id")
            if action == "retry":
                parser.add_argument("--restart", action="store_true")
    plugin = sub.add_parser("plugin", help="检查或显式加载本地插件")
    actions = plugin.add_subparsers(dest="plugin_action", required=True)
    for action in ("list", "load", "doctor"):
        parser = actions.add_parser(action)
        parser.set_defaults(func=_plugin_command)
        parser.add_argument("--plugin", action="append", default=[], metavar="PATH")
        if action != "list":
            parser.add_argument("path")
            parser.add_argument("--force", action="store_true")

    from .server import serve
    server = sub.add_parser("serve", help="启动带 Bearer 鉴权的本地 REST 服务")
    server.add_argument("--host", default="127.0.0.1")
    server.add_argument("--port", default=8765, type=int)
    server.add_argument("--jobs-root")
    server.add_argument("--token-file", required=True)
    server.add_argument("--allow-remote", action="store_true")
    server.add_argument("--plugin", action="append", default=[], metavar="PATH")
    server.set_defaults(func=serve)
    p.command_names = frozenset(sub.choices)
    return p


def _utf8_stdout():
    """Windows 下重定向/管道时默认用 ANSI 代码页，中文会变乱码；统一成 UTF-8。"""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass


def main(argv=None):
    _utf8_stdout()
    from .periodic_tools.routes import ROUTES
    from importlib import import_module
    az=list(sys.argv[1:] if argv is None else argv)
    if az and az[0] in ROUTES:
        return import_module(".periodic_tools." + ROUTES[az[0]][0], __package__).main(az[1:])
    parser = build_parser()
    args = parser.parse_args(argv)
    if not getattr(args, "cmd", None):
        parser.print_help()
        return EXIT_USAGE
    from .engine.protocol import ProtocolError
    try:
        args.plugin_registry = PluginRegistry()
        for path in getattr(args, "plugin", []):
            args.plugin_registry.load(path)
        return args.func(args)
    except _sdk.MolVizError as exc:
        return _fail("%s: %s" % (exc.code, exc.message), exc.exit_code)
    except PluginError as exc:
        return _fail(str(exc))
    except ProtocolError as exc:
        return _fail("%s: %s" % (exc.code, exc), exc.exit_code)
    except FileNotFoundError as exc:
        return _fail("找不到文件：%s" % (exc.filename or exc))
    except KeyboardInterrupt:
        return 130
    except Exception as exc:  # CLI 不抛栈，给一行可读错误
        return _fail("%s: %s" % (type(exc).__name__, exc), EXIT_FAIL)


if __name__ == "__main__":
    sys.exit(main())
