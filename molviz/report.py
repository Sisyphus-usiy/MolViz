# -*- coding: utf-8 -*-
"""单文件 HTML 报告导出。

把"当前分子 + 一次计算结果"拼成一份自包含的 HTML：结构图（base64 内嵌 PNG）、
方法/route、能量、频率、热力学、激发态、错误与警告。不联网、不引外部 CSS/JS，
双击就能看，Ctrl+P 就能打印成 PDF（A4 宽度、白底）。

    from molviz.report import build_report, write_report

    html = build_report(mol, "path/to/result.json", title="水分子")
    out = write_report(mol, "water_report.html", "path/to/result.json")

result 接受：
  * None                      只出结构 + route（不崩）
  * molviz.engine.protocol.Result
  * dict（result.json 的内容，或 molviz.gout.parse() 的返回值）
  * result.json / 作业目录 / Gaussian .out 的路径
"""

import base64
import datetime
import errno
import html
import json
import math
import os
import sys
from pathlib import Path

from . import __version__, gout, parsers, raster, render, solvent, spectra
from .scf_provenance import clean_integral_model, describe_integral_model
from .camera import Camera
from .export import diagnostic_pyscf_geometry, embedded_geometry, imaginary_indices, imaginary_values

__all__ = ["build_report", "write_report"]

#: 1 Hartree = 627.5094740631 kcal/mol（CODATA 2018）
HA_TO_KCAL = 627.5094740631

#: 频率表最多列多少个（虚频额外保留，不因为排在 20 名以后就被藏起来）
FREQ_LIMIT = 20

#: 报告里结构图的底色/描边。GUI 用深色背景，打印要浅底，否则整块深色吃墨、
#: 而且白氢球在白纸上根本看不见——所以另配一套"纸面"配色。
PAPER_BG = (252, 253, 255)
PAPER_EDGE = (62, 68, 82)
PAPER_STICK = (38, 42, 52)

_CSS = """
:root {
  --ink: #1d2430;
  --muted: #5b6676;
  --line: #dde3ec;
  --accent: #0f6b6b;
  --bad: #c0392b;
  --soft: #f7f9fc;
}
* { box-sizing: border-box; }
html, body { margin: 0; padding: 0; }
body {
  background: #eef1f5;
  color: var(--ink);
  font-family: "Microsoft YaHei", "PingFang SC", "Noto Sans CJK SC", "Segoe UI", sans-serif;
  font-size: 14px;
  line-height: 1.62;
}
.page {
  width: 210mm;
  min-height: 297mm;
  margin: 10mm auto;
  padding: 16mm 16mm 14mm;
  background: #fff;
  box-shadow: 0 2px 18px rgba(20, 30, 50, .12);
}
.head {
  display: flex;
  justify-content: space-between;
  align-items: flex-end;
  gap: 16px;
  border-bottom: 2px solid var(--ink);
  padding-bottom: 8px;
  margin-bottom: 14px;
}
.kicker {
  font-size: 10.5px;
  letter-spacing: 2.4px;
  color: var(--accent);
  font-weight: 700;
}
h1 { font-size: 22px; margin: 2px 0 0; letter-spacing: .5px; }
.sub { color: var(--muted); margin: 3px 0 0; font-size: 12.5px; }
.meta { text-align: right; color: var(--muted); font-size: 11.5px; line-height: 1.65; white-space: nowrap; }
.mono, code {
  font-family: Consolas, "Cascadia Mono", "DejaVu Sans Mono", monospace;
}
h2 {
  font-size: 15px;
  margin: 22px 0 8px;
  padding-left: 8px;
  border-left: 4px solid var(--accent);
  line-height: 1.3;
}
.figure { margin: 0 0 4px; }
.figure img {
  display: block;
  width: 100%;
  height: auto;
  border: 1px solid var(--line);
  border-radius: 4px;
  background: #fff;
}
.figcap { color: var(--muted); font-size: 11.5px; text-align: center; margin-top: 6px; }
table { width: 100%; border-collapse: collapse; font-size: 13px; }
th, td { border: 1px solid var(--line); padding: 5px 8px; vertical-align: top; }
thead th { background: #f2f5fa; text-align: left; font-weight: 600; color: #38414f; }
table.kv th {
  width: 24%;
  background: var(--soft);
  text-align: left;
  font-weight: 600;
  color: #38414f;
  white-space: nowrap;
}
td.num, th.num { text-align: right; font-variant-numeric: tabular-nums; }
table.freq td.idx, table.freq th.idx { width: 46px; text-align: right; color: var(--muted); }
table.freq td.val { width: 34%; text-align: right; font-family: Consolas, monospace; font-variant-numeric: tabular-nums; }
table.freq td.unit { width: 22%; color: var(--muted); }
table.td td.ev, table.td td.nm, table.td td.f { text-align: right; font-family: Consolas, monospace; }
table.peaks td { text-align: right; font-family: Consolas, monospace; font-variant-numeric: tabular-nums; }
table.peaks td.assign { text-align: center; color: var(--muted); }
table.ir-lines { break-inside: auto; overflow-wrap: anywhere; }
table.ir-lines caption { text-align: left; font-weight: 600; margin: 6px 0; }
.figure svg { display: block; width: 100%; height: auto; border: 1px solid var(--line); border-radius: 4px; background: #fff; }
tr.imag td { background: #fdecea; color: var(--bad); font-weight: 600; }
.badge {
  display: inline-block;
  padding: 0 8px;
  border-radius: 9px;
  font-size: 12px;
  font-weight: 600;
  line-height: 19px;
}
.badge.ok { background: #e6f4ea; color: #1e7b3c; }
.badge.bad { background: #fdecea; color: var(--bad); }
.badge.na { background: #eef1f5; color: var(--muted); }
.tag { font-size: 11.5px; padding: 0 6px; border-radius: 3px; background: #fdecea; color: var(--bad); }
.note {
  border: 1px solid var(--line);
  background: var(--soft);
  padding: 8px 12px;
  border-radius: 4px;
  font-size: 13px;
  margin: 8px 0;
}
.note.warn { border-color: #e7d3a0; background: #fffaf0; }
.note.error { border-color: #e8b4ad; background: #fdf3f2; color: var(--bad); }
.route {
  display: block;
  padding: 7px 10px;
  background: #f7f9fc;
  border: 1px solid #e3e9f2;
  border-radius: 4px;
  font-size: 12.5px;
  white-space: pre-wrap;
  word-break: break-word;
}
ul.warnlist { margin: 6px 0 2px 20px; padding: 0; font-size: 13px; }
ul.warnlist li { margin: 3px 0; }
.foot {
  margin-top: 26px;
  padding-top: 8px;
  border-top: 1px solid var(--line);
  color: #7a8496;
  font-size: 11px;
  display: flex;
  justify-content: space-between;
  gap: 12px;
}
@media screen and (max-width: 860px) {
  .page { width: auto; min-height: 0; margin: 0; padding: 14px; box-shadow: none; }
  .head { flex-direction: column; align-items: flex-start; }
  .meta { text-align: left; white-space: normal; }
}
@media print {
  body { background: #fff; font-size: 12.5px; }
  .page { width: auto; min-height: 0; margin: 0; padding: 0; box-shadow: none; }
  h2 { break-after: avoid; }
  .figure, table, .note, ul.warnlist { break-inside: avoid; }
  tr { break-inside: avoid; }
}
@page { size: A4; margin: 14mm; }
"""


# ------------------------------------------------------------------ 公开 API
def _missing_geometry_report(data, source, *, title=None, geometry_note=None):
    """结果有、几何缺失时的诊断报告：不画结构，不借用当前视图。"""
    route = str((data or {}).get("route") or "").strip()
    solvent_text = solvent.describe(solvent.parse_scrf(route))
    heading = str(title or "").strip() or "计算结果（缺少结构几何）"
    stamp = datetime.datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %z")
    note = (str(geometry_note).strip() if geometry_note else
            "本次计算没有可读的终态几何。报告只包含结果数据，不含结构图，"
            "以免把另一个分子的几何拼进这次计算。")
    body = [
        _head_block(heading, _esc("结构几何不可用 · 结果数据仍来自本次作业"), stamp),
        '<p class="note warn"><b>缺少结构几何。</b>%s</p>' % _esc(note),
        _method_block(route, solvent_text, data, source),
    ]
    if data is not None:
        body.append(_energy_block(data))
        body.append(data.get("native_research_html", ""))
        body.append(_freq_block(data))
        ir_block = _ir_block(data)
        if ir_block:
            body.append(ir_block)
        body.append(_thermo_block(data))
        if data["excitations"]:
            body.append(_td_block(data))
            body.append(_uv_vis_block(data))
            body.append(_cd_block(data))
        body.append(_alert_block(data))
    body.append(_foot_block(data, source, None))
    return _document(heading, "".join(body))


def _declares_state(mol):
    return str(getattr(mol, "fmt", "")).upper() in ("GJF", "COM", "INP")


def _report_state(mol, data):
    """XYZ 不携带电荷/多重度。不要用解析器的默认 0/1 覆盖作业态。"""
    values = []
    declared = _declares_state(mol)
    for key, label in (("charge", "电荷"), ("mult", "自旋多重度")):
        value = getattr(mol, key, None)
        if data is not None:
            recorded = data.get(key)
            if recorded is not None:
                if type(recorded) is not int or (key == "mult" and recorded < 1):
                    raise ValueError("结果中的%s无效" % label)
                if declared and value is not None and recorded != value:
                    raise ValueError("结构与作业结果的%s不一致，请核对 --job" % label)
            value = recorded
        values.append("未提供" if value is None else value)
    return tuple(values)


def _gout_orientation_note(mol, orientation):
    symbols, reference = orientation
    if [a.sym for a in mol.atoms] != symbols:
        raise ValueError("结构与 Gaussian 日志末次记载取向的元素顺序不一致，请核对 --job")
    proposed = [tuple(a.xyz) for a in mol.atoms]
    if not all(math.isfinite(value) for row in proposed for value in row):
        raise ValueError("结构坐标含非有限值，无法核对 Gaussian 日志中的取向")
    # Compare ordered atom-pair distances, not laboratory axes or translation.
    # The log/XYZ coordinates are rounded; this is not a chirality check.
    for i in range(len(proposed)):
        for j in range(i):
            if abs(math.dist(proposed[i], proposed[j]) - math.dist(reference[i], reference[j])) > 1e-5:
                return ("结构图及氢键来自单独提供的结构，内部距离与同一 Gaussian 记录的"
                        "末次记载取向不同；能量等数值来自日志。")
    return ("结构的元素顺序与内部距离同该 Gaussian 记录的末次记载取向一致"
            "（距离容差 0.00001 Å）；此核对不证明其为终态几何。")


def _native_run_final(data, source):
    """Pin the comparison to the run in the already-read native result."""
    job_id, run_id, generation = data["native_run_identity"]
    if (type(job_id) is not str or not job_id or type(run_id) is not str or not run_id
            or type(generation) is not int or generation <= 0 or not os.path.isabs(source)):
        return None
    origin = Path(source)
    if origin.name != "result.json":
        return None
    try:
        if origin.is_symlink():
            return None
        folder = origin.resolve().parent
    except (OSError, RuntimeError):
        return None
    if folder.name == run_id and folder.parent.name == "runs":
        job = folder.parent.parent
    else:
        job = folder
    if job.name != job_id:
        return None
    final = data.get("final")
    if type(final) is not str:
        return None
    prefix = "runs/%s/" % run_id
    name = final.replace("\\", "/")
    if name.startswith(prefix):
        name = name[len(prefix):]
    if name not in ("output/final.xyz", "final.xyz"):
        return None

    from .engine.protocol import ProtocolError
    from .engine.registry import JobRegistry

    try:
        manifest = JobRegistry.artifact_manifest_at(job.parent, job_id, run_id=run_id)
        if (manifest["job_id"], manifest["run_id"], manifest["generation"]) != (
                job_id, run_id, generation):
            return None
        relative = prefix + name
        if not any(item["field"] == "geometry.final" and item["available"]
                   and item["path"] == relative for item in manifest["artifacts"]):
            return None
        target = job / relative
        if target.resolve(strict=True) != target:
            return None
        geometry = parsers.parse_xyz(target.read_text(encoding="utf-8-sig"))
    except (OSError, TypeError, ValueError, ProtocolError, RuntimeError):
        return None
    if not geometry.atoms or any(not math.isfinite(value)
                                 for atom in geometry.atoms for value in atom.xyz):
        return None
    return geometry


def _geometry_note(mol, data, source):
    """只核对结果、已读日志及标准本地 XYZ；不按任意路径另取几何。"""
    count = data.get("natoms")
    if count is not None and count != mol.n_atoms():
        raise ValueError("结构与作业结果的原子数不一致，请核对 --job")
    # A linked FREQ has no final.xyz of its own: verified_report already
    # checked this display against the current OPT endpoint and FREQ input.
    if data.get("verified_opt_generation") is not None:
        return ""
    terminal = data.get("snapshot")
    if terminal is None:
        orientation = data.get("gout_orientation")
        if orientation is not None:
            return _gout_orientation_note(mol, orientation)
        unknown = "报告未独立核实结构图与作业终态几何一致。"
        if data.get("native_run_identity") is not None:
            terminal = _native_run_final(data, source)
            if terminal is None:
                return unknown + "无法按结果记录的运行代次核对终态 XYZ，未改用作业根目录的当前几何。"
        else:
            final = data.get("final")
            if not final or not os.path.isabs(source):
                return unknown
            name = str(final).replace("\\", "/")
            if name not in ("output/final.xyz", "final.xyz"):
                return unknown
            folder = Path(source).resolve().parent
            path = (folder / name).resolve()
            if not path.is_relative_to(folder) or not path.is_file():
                return unknown
            terminal = parsers.parse_xyz(path.read_text(encoding="utf-8-sig"))
    if [a.sym for a in mol.atoms] != [a.sym for a in terminal.atoms]:
        raise ValueError("结构与结果记录的原子数或元素顺序不一致，请核对 --job")
    if any(abs(x - y) > 1e-6 for a, b in zip(mol.atoms, terminal.atoms)
           for x, y in zip(a.xyz, b.xyz)):
        if data.get("snapshot") is not None:
            return "结构图及氢键来自单独提供的结构，坐标与内嵌快照不同；结果来自 JSON。"
        return ("结构图及氢键来自单独提供的结构，坐标与终态不同。"
                "能量等数值来自作业结果；如需终态图，请使用该作业的 final.xyz。")
    return ""


def build_report(mol, result=None, *, title=None, width=900, height=680,
                 allow_missing_geometry=False, geometry_note=None, _summary=None):
    """把分子和计算结果拼成 HTML 字符串（单文件、离线、可打印）。

    mol      parsers.read() 得到的 Molecule（或任何有同样属性的对象）
    result   None / Result / dict / result.json / .out 路径，见模块说明
    title    报告标题；省略用分子标题，再不行用"分子式 结构分析"
    width    结构图宽度（像素，默认 900）
    height   结构图高度（像素，默认 680）
    allow_missing_geometry
             为 True 且 mol 为 None 时，生成不含结构图的"结果诊断"报告，
             避免把当前视图里另一个分子的几何拼进这次计算的结果。
    geometry_note
             缺少几何时写进报告的原因（建议包含期望的终态文件路径）。
    """
    width = _dimension(width, "width")
    height = _dimension(height, "height")
    data, source = _prepare_result(result, report_molecule=mol)

    if mol is None:
        if not allow_missing_geometry:
            raise ValueError("build_report 需要分子对象（mol）")
        return _missing_geometry_report(data, source, title=title,
                                        geometry_note=geometry_note)
    formula = _formula(mol)
    n_atoms = int(getattr(mol, "n_atoms", lambda: 0)() or 0)
    charge, mult = _report_state(mol, data)
    provenance = _geometry_note(mol, data, source) if data is not None else ""
    route = str((data or {}).get("route") or getattr(mol, "route", "") or "").strip()
    solvent_text = solvent.describe(solvent.parse_scrf(route))

    diagnostic = data is not None and data.get("diagnostic_geometry") is True
    # The worker's machine-generated XYZ comment can carry an energy that
    # the parent deliberately did not accept. Do not repeat it in the report.
    file_title = getattr(mol, "title", "") or ""
    old_trial_title = diagnostic and str(file_title).startswith("MolViz final geometry")
    heading = str(title or ("" if old_trial_title else file_title) or "").strip()
    if old_trial_title and not title:
        heading = "PySCF 作业诊断（未验收试探几何）"
    if not heading:
        heading = (formula + " 结构分析") if formula else "分子结构分析报告"
    if _summary is not None:
        _summary.update(title=heading,
                        diagnostic_only=diagnostic or (data or {}).get("unverified_split") is True)

    hbonds = mol.hbonds() if n_atoms else []
    png = _structure_png(mol, width, height, hbonds) if n_atoms else b""

    stamp = datetime.datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %z")
    sub = "%s · %d 个原子 · 电荷 %s / 自旋多重度 %s" % (formula or "（空结构）", n_atoms, charge, mult)
    body = [
        _head_block(heading, _esc(sub), stamp),
    ]
    if diagnostic:
        body.append('<p class="note warn"><b>PySCF 作业未通过验收。</b>结构图仅供诊断，'
                    '不能视为已优化构型；具体原因见提示与警告。</p>')
    if data is not None and data.get("unverified_split"):
        body.append('<p class="note warn"><b>跨作业频率未核验。</b>以下数值、能量标签及单位均为原记录，'
                    '仅供诊断，不作为已验收结果。</p>')
    if provenance:
        body.append('<p class="note warn">%s</p>' % _esc(provenance))
    elif data is not None and data.get("snapshot") is not None:
        body.append('<p class="note">结构图与 JSON 内嵌快照的元素顺序和坐标一致'
                    '（逐分量容差 0.000001 Å）。</p>')
    body.append(_figure_block(png, formula, width, height, len(hbonds)))
    if data is None:
        body.append(
            '<p class="note warn"><b>未提供计算结果。</b>本报告只包含结构（图与原子数）和计算级别'
            '（route）。补上作业目录或 result.json 可生成含能量、频率、热力学的完整报告。</p>')
    body.append(_overview_block(mol, formula, n_atoms, hbonds, charge, mult,
                                show_title=not old_trial_title))
    body.append(_method_block(route, solvent_text, data, source))
    if data is not None:
        body.append(_energy_block(data))
        body.append(data.get("native_research_html", ""))
        body.append(_freq_block(data))
        ir_block = _ir_block(data)
        if ir_block:
            body.append(ir_block)
        body.append(_thermo_block(data))
        if data["excitations"]:
            body.append(_td_block(data))
            body.append(_uv_vis_block(data))
            body.append(_cd_block(data))
        body.append(_alert_block(data))
    body.append(_foot_block(data, source, mol))

    return _document(heading, "".join(body))


def write_report(mol, path, result=None, *, title=None,
                 allow_missing_geometry=False, geometry_note=None, _summary=None):
    """生成报告并写盘，返回绝对路径（UTF-8、\\n 换行）。"""
    text = build_report(mol, result, title=title,
                        allow_missing_geometry=allow_missing_geometry,
                        geometry_note=geometry_note, _summary=_summary)
    out = os.path.abspath(os.fspath(path))
    folder = os.path.dirname(out)
    if folder and not os.path.isdir(folder):
        os.makedirs(folder, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
    return out


# ------------------------------------------------------------------ 已提交的研究结果
def _research_file(path):
    # New section is intentionally limited to a small native receipt, not an
    # arbitrary source of JSON or arbitrary links in a purported result.
    if path.resolve(strict=True) != path or path.stat().st_size > 2*1024*1024:
        raise ValueError("unavailable native research receipt")
    with path.open("r", encoding="utf-8-sig") as fh:
        doc = json.load(fh)
    if type(doc) is not dict:
        raise ValueError("invalid native research receipt")
    return doc


def _research_ready(raw):
    a = raw.get("acceptance")
    return (raw.get("schema") == "molviz.result/1" and type(raw.get("schema_version")) is int
            and raw["schema_version"] == 1 and raw.get("engine") == "pyscf"
            and raw.get("backend") == raw.get("device") == "cpu"
            and raw.get("ok") is True and raw.get("state") == "done"
            and type(raw.get("exit_code")) is int and raw["exit_code"] == 0
            and raw.get("error") is None and raw.get("scf_converged") is True
            and raw.get("energy_unit") == "hartree"
            and isinstance(a, dict) and type(a.get("returncode")) is int and a["returncode"] == 0
            and type(a.get("checks")) is list
            and all(type(v) is str for v in a["checks"])
            and {"process_returncode", "electronic_state", "convergence"} <= set(a["checks"]))


def _same_research_result(raw, archived):
    # Registry's root fallback can project artifact paths but not quantities,
    # job metadata, or acceptance. Prefer exact typed equality elsewhere.
    projected = {"geometry", "log_path", "artifacts", "modes_path", "cubes"}
    def canonical(doc):
        return json.dumps({k:v for k,v in doc.items() if k not in projected},
                          sort_keys=True, allow_nan=False, separators=(",", ":"))
    return canonical(raw) == canonical(archived)


def _research_values(rows):
    return _kv([(k, _esc(v)) for k,v in rows])


def _research_positive(x, zero=False):
    if (type(x) not in (int,float) or not math.isfinite(x)
            or x < 0 or (x == 0 and not zero)):
        raise ValueError("invalid nonnegative research result")
    return x


def _view_alpha(raw, task, opts):
    from . import static_alpha as sa
    if task["job_type"] != "sp" or opts.get("polarizability") is not True:
        raise ValueError("incompatible polarizability receipt")
    from . import packed_static_alpha as pa, rks_analytic_alpha as cpks, alpha_solver_route as route
    packed_alpha_solver,cpks_solver=route.requested(opts,"pyscf",task["job_type"],task.get("method"))
    if cpks_solver is not None:
        ac=raw["acceptance"]
        binding=ac.get("analytic_b3lyp_cpks")
        if (not isinstance(binding,dict) or binding.get("solver")!=cpks_solver
                or "analytic_b3lyp_cpks_verified" not in ac["checks"]
                or "packed_wide_polarizability_verified" in ac["checks"]
                or "diagonal_hyperpolarizability_verified" in ac["checks"]
                or raw.get("xc")!="b3lyp" or raw.get("scf_method")!="RKS"
                or binding.get("nao")!=raw.get("nao") or binding.get("grid_level")!=raw.get("scf_grid")):
            raise ValueError("inconsistent frozen-grid B3LYP CPKS receipt")
        alpha=cpks.verify(raw.get("polarizability"),raw.get("energy"),
            scf_tol=binding.get("scf_conv_tol_hartree"),natoms=binding.get("natoms"),
            nao=binding.get("nao"),nelec=binding.get("nelec"),
            origin=binding.get("coordinate_origin_bohr"),level=binding.get("grid_level"))
        method="B3LYP/RKS"
    elif packed_alpha_solver is not None:
        ac=raw["acceptance"]
        check=ac.get("packed_wide_polarizability")
        if (not isinstance(check,dict) or check.get("solver")!=packed_alpha_solver
                or "packed_wide_polarizability_verified" not in ac["checks"]
                or "diagonal_hyperpolarizability_verified" in ac["checks"]
                or raw.get("xc")!="hf" or raw.get("scf_method")!="RHF"
                or raw.get("scf_integral_model")!={"kind":"conventional"}
                or check.get("nao")!=raw.get("nao")):
            raise ValueError("inconsistent packed analytic polarizability receipt")
        alpha=pa.verify(raw.get("polarizability"),raw.get("energy"),
            scf_tol=check.get("scf_conv_tol_hartree"),natoms=check.get("natoms"),
            nao=check.get("nao"),nelec=check.get("nelec"),origin=check.get("coordinate_origin_bohr"))
        method="RHF"
    elif raw.get("xc") == "hf" and raw.get("scf_integral_model") == {"kind":"conventional"}:
        alpha = sa.verify(raw.get("polarizability"), raw.get("energy"))
        method = "RHF"
    elif (raw.get("xc") == "b3lyp" and str(task.get("method", "")).upper() == "B3LYP"
          and opts.get("df", False) is False):
        from . import rks_static_alpha as rsa
        atoms = task["molecule"]["atoms"]
        coords = [a["xyz"] for a in atoms]
        if not coords or any(len(row)!=3 or not all(type(v) in (int,float) and math.isfinite(v) for v in row) for row in coords):
            raise ValueError("missing verified input coordinate origin")
        origin = [math.fsum(row[k] for row in coords)/(0.52917721092*len(coords)) for k in range(3)]
        alpha = rsa.verify(raw.get("polarizability"), raw.get("energy"), rsa.request_settings(opts), origin)
        method = "B3LYP/RKS"
    else:
        raise ValueError("incompatible polarizability model")
    rows = [("各向同性平均", "%.9g a.u." % alpha["mean_au"])]
    rows.extend(("张量 %s 行（x, y, z）" % axis,
                 " / ".join("%.9g" % a for a in row) + " a.u.")
                for axis,row in zip(alpha["axis_order"],alpha["tensor_au"]))
    if cpks_solver is not None:
        rows.extend([("电子响应","实验性解析 B3LYP CPKS（原冻结网格和交换-相关核）"),
                     ("有限电场斜率检查","不适用；无位移电场 SCF"),
                     ("原响应算子残差","%.3g Ha" % alpha["stock_response_residual_max_hartree"]),
                     ("最小响应曲率","%.8g Ha" % alpha["min_curvature_hartree"])])
        return _section(method+" 静态极化率",_research_values(rows)+
                        '<p class="note">固定核、静态、解析电响应；不是随入射频率变化的极化率。</p>')
    if packed_alpha_solver is not None:
        rows.extend([("电子响应","实验性解析 RHF CPHF（压缩交换积分）"),
                     ("有限电场斜率检查","不适用；无位移电场 SCF"),
                     ("原响应算子残差","%.3g Ha" % alpha["stock_response_residual_max_hartree"]),
                     ("最小响应曲率","%.8g Ha" % alpha["min_curvature_hartree"])])
        return _section(method+" 静态极化率",_research_values(rows)+
                        '<p class="note">固定核、静态、解析电响应；不是随入射频率变化的极化率。</p>')
    return _section(method+" 静态极化率", _research_values(rows) +
                    '<p class="note">固定核构型，有限电场；不是随入射频率变化的极化率。</p>')


def _view_beta(raw, task, opts):
    from . import static_alpha as sa, static_beta as sb
    if (not sb.requested(opts, "pyscf", task["job_type"], task.get("method"))
            or raw.get("xc") != "hf" or raw.get("scf_integral_model") != {"kind":"conventional"}
            or "polarizability_verified" not in raw["acceptance"]["checks"]):
        raise ValueError("incompatible first hyperpolarizability receipt")
    alpha = sa.verify(raw.get("polarizability"), raw.get("energy"))
    beta = sb.verify(raw.get("hyperpolarizability"), alpha)
    rows = [(axis, "低于数值分辨力（未指定为零）" if v["value_au"] is None
             else "%.9g a.u." % v["value_au"])
            for axis in sb.AXES for v in [beta["components"][axis]]]
    return _section("RHF 静态第一超极化率（仅对角分量）",
                    _research_values(rows) +
                    '<p class="note">固定核构型、有限电场。报告仅列输入坐标系的 '
                    'βₓₓₓ、βᵧᵧᵧ、βzzz，不代表全张量或动态响应。</p>')


def _view_emission(raw, task, opts):
    from . import td_emission as te
    p = raw.get("vertical_emission_line")
    sequence = raw.get("td_trajectory")
    if (type(p) is not dict or p.get("schema") != te.SCHEMA
            or p.get("line_kind") != "vertical-emission-electric-dipole"
            or p.get("geometry_source") != "tdopt_final" or p.get("gauge") != "length"
            or task["job_type"] != "tdopt" or opts.get("vertical_emission") is not True
            or raw.get("tdopt_converged") is not True or raw.get("td_state_consistent") is not True
            or "tdopt_verified" not in raw["acceptance"]["checks"]
            or type(sequence) is not list or not sequence or type(sequence[-1]) is not dict):
        raise ValueError("incompatible vertical emission receipt")
    end = sequence[-1]
    es, eh = p["ground_energy_hartree"], p["excited_energy_hartree"]
    if not all(type(v) in (int,float) and math.isfinite(v) for v in (es,eh)):
        raise ValueError("invalid TDOPT endpoint energies")
    au = _research_positive(p.get("transition_energy_hartree"))
    ev = _research_positive(p.get("transition_energy_ev"))
    nm = _research_positive(p.get("vacuum_wavelength_nm"))
    dip2 = _research_positive(p.get("electric_dipole_strength_au"), zero=True)
    f_abs = _research_positive(p.get("reverse_absorption_oscillator_strength_length"), zero=True)
    s0,s1 = p.get("final_electronic_state_index"),p.get("initial_electronic_state_index")
    if (type(s0) is not int or s0 != 0 or type(s1) is not int or s1 <= 0
            or type(opts.get("td_state",1)) is not int or s1 != opts.get("td_state",1)
            or s1 != raw.get("td_state") or p.get("response_solver") != te.solver_label(
                opts.get("td_solver","tddft"), task["method"])
            or type(p.get("trajectory_step")) is not int or p["trajectory_step"] != end.get("step")
            or type(p.get("geometry_angstrom")) is not list or not p["geometry_angstrom"]
            or p["geometry_angstrom"] != end.get("xyz")
            or eh != raw.get("energy") or eh != end.get("energy") or es != end.get("scf_energy")
            or au <= te.MIN_GAP_HARTREE or not math.isclose(eh-es,au,abs_tol=3e-10,rel_tol=0)
            or not math.isclose(au*te.HARTREE_TO_EV,ev,abs_tol=1e-9,rel_tol=1e-9)
            or not math.isclose(te.HC_EV_NM/ev,nm,abs_tol=1e-8,rel_tol=1e-9)
            or not math.isclose(2/3*au*dip2,f_abs,abs_tol=1e-14,rel_tol=2e-8)
            or f_abs != end.get("oscillator_strength")):
        raise ValueError("inconsistent vertical emission line")
    from . import tdopt_anchor, tdopt_curvature, tdopt_harmonic
    want_harmonic = tdopt_harmonic.requested(opts, "pyscf", task["job_type"], task["method"])
    curvature = tdopt_curvature.requested(opts, "pyscf", task["job_type"], task["method"])
    qualified = opts.get(tdopt_anchor.OPTION, False)
    expected_status = tdopt_curvature.STATUS if curvature else "not_checked"
    checks = raw["acceptance"]["checks"]
    if curvature:
        if not qualified or tdopt_curvature.CHECK not in checks or raw.get("basis_source") != "builtin":
            raise ValueError("unverified numerical endpoint curvature")
        tdopt_curvature.verify(raw.get(tdopt_curvature.FIELD), end, s1, task["basis"], raw.get("cart"),
                               raw.get("nao"), end.get(tdopt_anchor.KEY, {}).get("nocc"))
    elif tdopt_curvature.FIELD in raw or tdopt_curvature.CHECK in checks:
        raise ValueError("unrequested endpoint curvature")
    if type(qualified) is not bool:
        raise ValueError("malformed TDOPT anchor option")
    if qualified:
        if (tdopt_anchor.CHECK not in raw["acceptance"]["checks"]
                or raw.get("endpoint_minimum_status") != expected_status
                or p.get("endpoint_minimum_status") != expected_status
                or p.get("response_solver") != "TDA"
                or str(task["method"]).strip().upper() not in ("HF", "RHF")):
            raise ValueError("inconsistent anchor endpoint qualification")
        for i,frame in enumerate(sequence):
            if not isinstance(frame,dict) or frame.get("step") != i:
                raise ValueError("malformed TDOPT anchor frame")
            tdopt_anchor.verify(frame, s1, raw.get("nao"), i == 0)
    elif (tdopt_anchor.CHECK in raw["acceptance"]["checks"] or "endpoint_minimum_status" in p
            or "endpoint_minimum_status" in raw):
        raise ValueError("unrequested TDOPT anchor")
    hp = None
    if want_harmonic:
        if tdopt_harmonic.CHECK not in checks:
            raise ValueError("missing checked harmonic endpoint property")
        hp = tdopt_harmonic.verify(raw.get(tdopt_harmonic.FIELD), raw.get(tdopt_curvature.FIELD), end, s1,
                                  task["basis"], raw.get("cart"), raw.get("nao"), end[tdopt_anchor.KEY]["nocc"])
    elif tdopt_harmonic.CHECK in checks or tdopt_harmonic.FIELD in raw:
        raise ValueError("unrequested excited harmonic property")
    rows = [("状态", "S%d → S0 · %s" % (s1,p["response_solver"])),
            ("几何", "激发态优化终点（第 %d 步）" % p["trajectory_step"]),
            ("能量差", "%.8g eV" % ev),("真空波长", "%.8g nm" % nm)]
    if qualified:
        if curvature:
            rows.append(("曲率检验", "投影内坐标曲率数值为正；不构成严格极小值证明。"))
        else:
            rows.append(("极小值检验", "未验证为极小值。优化收敛也可能对应鞍点。"))
        rows.append(("解释范围", "仅为该几何的电子跃迁，不能据此认定弛豫荧光。"))
    out = _section("垂直发射线", _research_values(rows) +
                   '<p class="note">这是单条垂直跃迁的线中心，不是荧光谱、发光强度或寿命。</p>')
    if hp is not None:
        out += _section("激发态终点谐振", _research_values([
            ("频率（cm⁻¹）", "、".join("%.6g" % w for w in hp["frequencies_cm1"])),
            ("绝对谐振零点能", "%.10g Ha" % hp["excited_state_harmonic_zpe_hartree"]),
            ("质量约定", "常规天然平均原子质量"),
            ("适用范围", "同一激发态的数值谐近似；这个绝对零点能不是 0–0 跃迁、谱线形状、强度或热化学。"
             if opts.get("tdopt_harmonic_00") is True else
             "同一激发态的数值谐近似；未计算 0–0 跃迁、谱线形状、强度或热化学。")]))
    return out


_HARMONIC_00_CHECK = "tdopt_adiabatic_harmonic_00_verified"


def _view_harmonic_00(raw, task, opts, archive, molecule):
    from . import tdopt_anchor as ta, tdopt_curvature as tc, tdopt_harmonic as th, tdopt_harmonic_00 as zz
    if not zz.requested(opts,"pyscf",task["job_type"],task["method"]):
        raise ValueError("harmonic 0-0 was not requested")
    if not {ta.CHECK,tc.CHECK,th.CHECK,"vertical_emission_verified"} <= set(raw["acceptance"]["checks"]):
        raise ValueError("missing tracked excited endpoint checks")
    worker = archive/"output"/"result.json"
    prepared = archive/"input"/"job.json"
    if not (worker.is_file() and prepared.is_file()):
        raise ValueError("missing archived native 0-0 evidence")
    native = _research_file(worker)
    spec = _research_file(prepared)
    seq = raw["td_trajectory"]
    end = seq[-1]
    source = spec.get("options") or {}
    if (not zz.requested(source,"pyscf",spec["job_type"],spec["method"])
            or spec.get("device")!="cpu" or spec.get("charge")!=0 or spec.get("mult")!=1
            or spec.get("nproc")!=1 or spec.get("solvent") or spec.get("gen_basis") or spec.get("gen_ecp")
            or source.get("td_state")!=raw.get("td_state") or native.get("ok") is not True
            or native.get("job_type")!="tdopt" or native.get("device")!="cpu"
            or native.get("td_trajectory")!=seq or native.get("energy")!=raw.get("energy")
            or native.get("cart") is not raw.get("cart") or native.get("nao")!=raw.get("nao")
            or native.get("basis_source")!="builtin" or native.get(tc.FIELD)!=raw.get(tc.FIELD)):
        raise ValueError("native, prepared, and committed harmonic 0-0 jobs disagree")
    rendered = getattr(molecule,"atoms", ())
    if (len(rendered)!=len(end["xyz"]) or any(a.sym!=b[0] or len(a.xyz)!=3
            or any(not math.isfinite(v) or abs(v-w)>1e-6 for v,w in zip(a.xyz,b[1:]))
            for a,b in zip(rendered,end["xyz"]))):
        raise ValueError("report geometry/order is not the excited endpoint")
    value = zz.summarize(native.get(zz.RAW_FIELD),seq[0],end,raw["td_state"],task["basis"],
                         raw.get("cart"),raw.get("nao"),end[ta.KEY]["nocc"],raw[tc.FIELD],raw[th.FIELD])
    if tc.signature(value)!=tc.signature(raw.get(zz.FIELD)):
        raise ValueError("published 0-0 no longer matches the reconstructed endpoints")
    rows = [
        ("模型", "RHF 基态与经追踪的 CIS（RHF/TDA）单重激发态；两个数值局部极小值"),
        ("绝热电子能差", "%.10g Ha" % value["adiabatic_electronic_gap_hartree"]),
        ("基态 / 激发态谐振零点能", "%.10g / %.10g Ha" %
         (value["ground_harmonic_zpe_hartree"], value["excited_harmonic_zpe_hartree"])),
        ("谐近似 0–0", "%.8g eV / %.8g cm⁻¹" % (value["harmonic_00_ev"], value["harmonic_00_cm1"])),
    ]
    html = _section("绝热谐近似 0–0 跃迁",_research_values(rows)+
                    '<p class="note">比较两个不同核几何；不是垂直发射线。未计算形状、强度、0–0 实验谱或寿命。</p>')
    try:
        from . import td_emission as te, tdopt_fc_progression as fc
        if fc.requested(opts,"pyscf",task["job_type"],task["method"]):
            if (fc.CHECK not in raw["acceptance"]["checks"]
                    or not fc.requested(source,"pyscf",spec["job_type"],spec["method"])):
                raise ValueError("missing native progression request")
            evidence=te.summarize(native.get("td_vertical_emission_evidence"),end,raw["td_state"],"TDA")
            evidence["endpoint_minimum_status"]=tc.STATUS
            result=fc.summarize(value,evidence,raw[tc.FIELD])
            if tc.signature(evidence)!=tc.signature(raw.get("vertical_emission_line")) or (
                    tc.signature(result)!=tc.signature(raw.get(fc.FIELD))):
                raise ValueError("progression does not match the archived 0-0 and dipole")
            html += _render_harmonic_fc(result)
    except (TypeError, ValueError, ArithmeticError, IndexError, KeyError):
        # The standalone verified 0-0 may still be displayed; reject the progression.
        pass
    return html


def _render_harmonic_fc(p):
    rows=_research_values([
        ("显示 / 受限剔除的 FC 权重", "%.6g / %.6g" %
         (p["positive_energy_reported_fc_mass"],p["large_amplitude_omitted_fc_mass"])),
        ("能量不足而关闭的通道 FC 权重", "%.6g" % p["closed_sampled_fc_mass"]),
        ("显示线覆盖的采样模型光子率比例", "%.6g" % p["displayed_fraction_of_sampled_model_photon_rate"]),
    ])
    tab = ('<table class="peaks"><thead><tr><th>终态 v</th><th>能量 (eV)</th><th>真空波长 (nm)</th>'
           '<th>FC 因子</th><th>相对光子率</th></tr></thead><tbody>')
    for a in p["lines"]:
        tab += ("<tr><td>%d</td><td>%.8g</td><td>%.8g</td><td>%.7g</td><td>%.7g</td></tr>" %
                (a["final_v"],a["photon_energy_ev"],a["photon_wavelength_nm"],
                 a["franck_condon_factor"],a["relative_photon_rate"]))
    notes = ('<p class="note">初态 v′=0；恒定电子跃迁偶极近似。相对光子率按 E³×FC，仅在表列通道归一化。'
             '省略非局域伸缩、转动、展宽、非谐修正与绝对强度；不是实验谱。</p>')
    energies=[a["photon_energy_ev"] for a in p["lines"]]
    lo,hi=min(energies),max(energies)
    pad=max(.03*(hi-lo),.02)
    lo,hi=lo-pad,hi+pad
    peak=max(a["relative_photon_rate"] for a in p["lines"])
    svg=['<svg viewBox="0 0 620 181" width="100%" role="img" aria-label="未展宽相对光子率线图（报告通道）">',
         '<path d="M61 20V143H601" fill="none" stroke="#6a7482" stroke-width="1"/>',
         '<text x="61" y="15" fill="#525e6b" font-size="12">相对光子率（所列通道）</text>']
    for i in range(5):
        mark = lo + (hi-lo)*i/4
        k = 61+540*i/4
        svg.append('<line x1="%.2f" x2="%.2f" y1="143" y2="148" stroke="#6a7482"/>'%(k,k))
        svg.append('<text x="%.2f" y="162" text-anchor="middle" fill="#525e6b" font-size="11">%.3g</text>'%(k,mark))
    for a in p["lines"]:
        x=61+540*(a["photon_energy_ev"]-lo)/(hi-lo)
        y=143-111*a["relative_photon_rate"]/peak
        svg.append('<line x1="%.3f" x2="%.3f" y1="143" y2="%.3f" stroke="#006c75" stroke-width="2.3">'
                   '<title>v=%d；%.6g eV；相对光子率 %.6g</title></line>'%
                   (x,x,y,a["final_v"],a["photon_energy_ev"],a["relative_photon_rate"]))
    svg.append('<text x="601" y="177" text-anchor="end" fill="#525e6b" font-size="11">光子能量 (eV)</text></svg>')
    return _section("双原子谐近似 Franck–Condon 线列",rows+''.join(svg)+tab+'</tbody></table>'+notes)


def _view_raman(raw, task, opts):
    from . import static_raman as sr
    from . import raman_analytic as ra
    p = raw.get("raman")
    mode = sr.requested(opts, "pyscf", task["job_type"])
    alpha_solver = ra.requested(opts, "pyscf", task["job_type"])
    checks = raw["acceptance"]["checks"]
    expected_schema = ra.schema_for(alpha_solver) if alpha_solver is not None else sr.SCHEMA
    f = raw.get("frequencies")
    if (type(p) is not dict or p.get("schema") != expected_schema
            or p.get("mass_model") != sr.MASS_MODEL or mode is None
            or raw.get("xc") != "hf" or raw.get("hessian_kind") != "analytic"
            or raw.get("stationary_point") != "minimum" or raw.get("gradient_ok") is not True
            or "frequency_count" not in raw["acceptance"]["checks"]
            or type(f) is not list or not 1 <= mode <= len(f)
            or type(p.get("mode")) is not int or p["mode"] != mode
            or _research_positive(p.get("frequency_cm1")) != f[mode-1]):
        raise ValueError("incompatible Raman mode/activity receipt")
    if alpha_solver is not None:
        if ("static_raman_verified" not in checks or "raman_analytic_response_verified" not in checks
                or "raman_depolarization_verified" in checks or p.get("alpha_solver") != alpha_solver
                or p.get("experimental") is not True or p.get("electric_field_step_check") !=
                    "not-applicable-analytic-response"
                or type(p.get("response_geometry_points")) is not int or p["response_geometry_points"] != 4
                or type(p.get("displaced_electric_field_scf_points")) is not int
                or p["displaced_electric_field_scf_points"] != 0
                or {"derivative_coarse_field_coarse_q_a2_sqrtamu_inv",
                    "derivative_coarse_field_fine_q_a2_sqrtamu_inv"}.intersection(p)):
            raise ValueError("incompatible analytic Raman provenance")
    elif "raman_analytic_response_verified" in checks:
        raise ValueError("analytic Raman acceptance contradicts the task")
    mean,gamma2,activity = sr.invariants(p.get("derivative_tensor_a2_sqrtamu_inv"))
    if (mean != p.get("mean_derivative_a2_sqrtamu_inv")
            or gamma2 != p.get("anisotropic_derivative_squared_a4_amu_inv")
            or activity != _research_positive(p.get("activity_a4_amu_inv"), zero=True)):
        raise ValueError("inconsistent Raman activity")
    rows = [("模式编号（从 1 起）", mode),
            ("谐振频率", "%.8g cm⁻¹" % p["frequency_cm1"]),
            ("Raman 活性", "%.9g Å⁴/amu" % activity)]
    if alpha_solver is not None:
        rows.extend([("电子响应", ("实验性解析 RHF CPHF（压缩积分扩展）"
                                 if alpha_solver==ra.WIDE_SOLVER else "实验性解析 RHF CPHF")),
                     ("数值步长检查", "4 个振动位移点；无位移电场 SCF；电场步长检查不适用")])
    return _section("单振动模式静态非共振 Raman 活性", _research_values(rows) +
                    '<p class="note">活性仅对应所选模式；不是散射强度、仪器谱图或全模 Raman 光谱。</p>')


def _research_worker_view(raw, task):
    if raw.get("energy_unit") != "hartree":
        raise ValueError("unsupported energy convention")
    if raw.get("ecp") not in (None, {}) or raw.get("ecp_core") not in (None, {}):
        raise ValueError("unsupported core model")
    return dict(raw, job_type=task["job_type"], method=raw.get("xc"), ecp={}, ecp_core={})


def _view_casscf(raw, task, opts):
    from . import casscf_sp as cas
    if not cas.requested(task.get("method")) or raw.get("converged") is not True:
        raise ValueError("incompatible CASSCF receipt")
    p = cas.verify(raw.get("casscf"),cas.settings(opts),_research_worker_view(raw,task))
    ids = p["initial_rhf_orbitals"]
    return _section("CASSCF 单点能量及活动空间",
                    _research_values([("活动空间 CAS(电子数, 轨道数)", "(%d, %d)" % (p["active_electrons"],len(ids))),
                                      ("起始 RHF 轨道编号（从 1 起）", ", ".join(map(str,ids))),
                                      ("CASSCF 总能量", "%.11f Ha" % p["energy_hartree"]),
                                      ("RHF 参考能量", "%.11f Ha" % p["rhf_energy_hartree"]),
                                      ("CI 残差", "%.4g Ha" % p["ci_residual_hartree"])]))


def _fixed_casscf_single_point(raw):
    """Typed native stage only; unknown/older/optimization reports keep prior wording."""
    a, geometry = raw.get("acceptance"), raw.get("geometry")
    if not isinstance(a, dict) or not isinstance(geometry, dict):
        return False
    requested, reported = a.get("requested"), a.get("reported")
    return (raw.get("engine") == "pyscf" and a.get("engine") == "pyscf"
            and a.get("acceptance_schema") == "molviz.pyscf.acceptance"
            and type(a.get("acceptance_version")) is int and a["acceptance_version"] == 1
            and a.get("outcome") == "ok" and a.get("mode") == "cpu"
            and raw.get("job_type", "sp") == "sp" and raw.get("stages", []) == []
            and raw.get("requested_stages", []) == [] and a.get("requested_stages", []) == []
            and raw.get("opt_converged") is None
            and raw.get("xc") == "CASSCF"
            and a.get("requested_job_type") == a.get("reported_job_type") == "sp"
            and a.get("job_type_match") is True
            and isinstance(requested, dict) and requested.get("job_type") == "sp"
            and requested.get("stages") == []
            and isinstance(reported, dict) and reported.get("job_type") == "sp"
            and reported.get("stages", []) == []
            and type(raw.get("opt_steps")) is int and raw["opt_steps"] == 0
            and geometry.get("final") is None and geometry.get("trajectory") is None)


def _verified_casscf_nevpt2_result(raw, task, opts):
    """After caller binds the native run, recheck accepted labels and quantities."""
    from . import casscf_sp as cas
    if (not _research_ready(raw) or not _fixed_casscf_single_point(raw)
            or not {"casscf_verified", "casscf_sc_nevpt2_verified"} <= set(raw["acceptance"]["checks"])
            or raw.get("converged") is not True or raw.get("scf_converged") is not True
            or raw["acceptance"].get("reported_scf_converged") is not True or task.get("engine") != "pyscf"
            or task.get("schema") != "molviz.task/1" or type(task.get("schema_version")) is not int
            or task["schema_version"] != 1 or task.get("job_type") != "sp"
            or task.get("id") != raw.get("job_id") or not cas.requested(task.get("method"))
            or type(opts) is not dict or type(task.get("options")) is not dict or opts != task["options"]
            or opts.get(cas.nevpt.OPTION) is not True):
        raise ValueError("missing accepted fixed-geometry CASSCF SC-NEVPT2 receipt")
    settings = cas.settings(opts)
    basis = raw.get("basis_name")
    if (type(basis) is not str or type(task.get("basis")) is not str
            or basis.strip().lower() != task["basis"].strip().lower()
            or type(raw.get("energy_label")) is not str
            or raw["energy_label"].casefold() != cas.label(settings, basis).casefold()):
        raise ValueError("mismatched SC-NEVPT2 base method/basis label")
    # The human CLI obtains a terminal Result from the live registry; the
    # HTML caller has already pinned archived task/result to a committed run.
    # A provided generation on either route must never contradict that binding.
    run_id, generation = raw.get("run_id"), raw.get("generation")
    if (type(run_id) is not str or not run_id or type(generation) is not int or generation < 1
            or ("run_id" in task and (type(task["run_id"]) is not str or task["run_id"] != run_id))
            or ("generation" in task and (type(task["generation"]) is not int or task["generation"] != generation))):
        raise ValueError("mismatched SC-NEVPT2 run identity")
    a = raw["acceptance"]
    molecule = task.get("molecule")
    if (type(molecule) is not dict or type(molecule.get("charge")) is not int or molecule["charge"] != 0
            or type(molecule.get("mult")) is not int or molecule["mult"] != 1
            or type(raw.get("charge")) is not int or raw["charge"] != 0
            or type(raw.get("mult")) is not int or raw["mult"] != 1
            or a.get("electronic_state_match") is not True or a.get("natoms_match") is not True
            or a.get("expected_natoms") != 2 or a["requested"].get("natoms") != 2
            or a["reported"].get("natoms") != 2
            or type(a["requested"].get("charge")) is not int or a["requested"]["charge"] != 0
            or type(a["requested"].get("mult")) is not int or a["requested"]["mult"] != 1
            or any(type(a.get(k)) is not dict or type(a[k].get("charge")) is not int
                   or type(a[k].get("mult")) is not int or (a[k]["charge"], a[k]["mult"]) != (0, 1)
                   for k in ("expected_electronic_state", "reported_electronic_state"))):
        raise ValueError("SC-NEVPT2 is not bound to the neutral two-electron H2 task")
    atoms = molecule.get("atoms")
    if (type(atoms) is not list or len(atoms) != 2 or any(
            type(atom) is not dict or atom.get("symbol") != "H" or type(atom.get("xyz")) is not list
            or len(atom["xyz"]) != 3 or not all(type(x) in (int, float) and math.isfinite(x)
                                                for x in atom["xyz"]) for atom in atoms)):
        raise ValueError("missing finite H2 coordinates in bound SC-NEVPT2 task")
    rows = [["H", *atom["xyz"]] for atom in atoms]
    cas.nevpt.check_scope(rows,basis,settings[cas.KEYS[0]],settings[cas.KEYS[1]])
    p = cas.verify(raw.get("casscf"), settings, _research_worker_view(raw, task))[cas.nevpt.FIELD]
    # For the audited two unit charges, E_nuc=1/R_bohr. Compare in Hartree,
    # allowing roundoff but not a different bond length in a same-ID task.
    expected_nuclear_repulsion = 0.52917721092 / math.dist(atoms[0]["xyz"], atoms[1]["xyz"])
    if abs(p["nuclear_repulsion_hartree"] - expected_nuclear_repulsion) > 2e-9:
        raise ValueError("SC-NEVPT2 nuclear repulsion differs from the bound H2 bond")
    return p


def _view_casscf_nevpt2(raw, task, opts):
    p = _verified_casscf_nevpt2_result(raw, task, opts)
    rows = [
        ("CASSCF 参考总能量（结果的主能量）", "%.11f Ha" % p["casscf_reference_hartree"]),
        ("SC-NEVPT2 二阶修正", "%+.11f Ha" % p["correction_hartree"]),
        ("SC-NEVPT2 修正后总能量（参考 + 修正）", "%.11f Ha" % p["corrected_total_hartree"]),
    ]
    return _section("H₂ 固定构型强收缩 SC-NEVPT2", _research_values(rows) +
                    '<p class="note">修正后总能量不是变分 FCI 能量；本作业未优化几何。</p>')


def _view_sa_casscf(raw, task, opts):
    from . import sa_casscf as sa
    if not sa.requested(task.get("method")) or raw.get("converged") is not True:
        raise ValueError("incompatible SA-CASSCF receipt")
    p = sa.verify(raw.get("sa_casscf"),opts,_research_worker_view(raw,task))
    ids = p["initial_rhf_orbitals"]
    rows = [("活动空间 CAS(电子数, 轨道数)", "(%d, %d)" % (p["active_electrons"],len(ids))),
            ("共享轨道加权目标（不是电子态的能量）", "%.11f Ha" % p["weighted_objective_hartree"]),
            ("RHF 参考能量", "%.11f Ha" % p["rhf_energy_hartree"])]
    rows.extend(("单重态 %d · 权重 %.6g" % (r["root"],r["weight"]),
                 "%.11f Ha" % r["energy_hartree"]) for r in p["roots"])
    occ = p.get(sa.sa_natural.FIELD)
    if occ is not None:
        rows.extend(("根 %d · 活性空间自然占据数（降序）" % r["root"],
                     ", ".join("%.8g" % z for z in r["occupations"])) for r in occ["roots"])
        rows.append(("共享活性空间混合密度本征值（非逐项平均占据数）",
                     ", ".join("%.8g" % z for z in occ["ensemble"]["occupations"])))
    return _section("SA-CASSCF 共同轨道的单重态总能",
                    _research_values(rows) +
                    '<p class="note">这些量是共用同一组优化轨道的电子态总能，不是跃迁能量或振子强度。</p>')


def _view_eom(raw, task, opts):
    from . import eom_ee as ee
    if not ee.requested(task.get("method")) or raw.get("converged") is not True:
        raise ValueError("incompatible EOM-EE-CCSD receipt")
    p = ee.verify(raw.get("eom_ee"),ee.settings(opts),_research_worker_view(raw,task))
    rows = [("CCSD 基态总能量", "%.11f Ha" % p["ccsd_ground_energy_hartree"])]
    rows.extend(("单重态根 %d" % r["root"],"%.9g eV · %.9g Ha" % (r["gap_ev"],r["gap_hartree"]))
                for r in p["roots"])
    strength=p.get("length_gauge_absorption")
    if strength is None:
        note="仅列能量差，未计算振子强度或吸收谱。"
    else:
        if "eom_ee_length_gauge_verified" not in raw["acceptance"]["checks"]:
            raise ValueError("missing accepted length-gauge EOM evidence")
        rows.extend(("根 %d 振子强度（长度规范）" % v["root"],
            "低于数值分辨率" if v["oscillator_strength"] is None else "%.9g" % v["oscillator_strength"])
            for v in strength["roots"])
        note="无量纲振子强度来自 EOM 左、右跃迁矩的乘积；未生成吸收谱。"
    return _section("EOM-EE-CCSD 单重态垂直激发能",
                    _research_values(rows) + '<p class="note">%s</p>' % _esc(note))


def _view_ccsd_t_alpha(raw,task,opts):
    from . import ccsd_t_alpha as ca, rccsd_late_diis as ld
    if not (task["job_type"]=="sp" and str(task.get("method")).upper() in {"CCSD(T)","CCSD-T"}
            and opts.get(ca.OPTION) is True and raw.get("xc")=="CCSD(T)"
            and raw.get("ccsd_converged") is True and raw.get("n_frozen")==0
            and raw.get("scf_integral_model")=={"kind":"conventional"}):
        raise ValueError("incompatible native CCSD(T) polarizability receipt")
    prop=raw.get("ccsd_t_polarizability")
    if type(prop) is not dict:
        raise ValueError("missing native CCSD(T) polarizability")
    verified=ca.verify(prop,raw.get("energy"),raw.get("nao"),prop.get("total_electrons"))
    rows=[("各向同性平均","%.9g a.u." % verified["mean_au"])]
    rows.extend(("张量 %s 行（x, y, z）" % axis,
                 " / ".join("%.9g" % v for v in row)+" a.u.")
                for axis,row in zip(verified["axis_order"],verified["tensor_au"]))
    if ld.requested(opts) is not None:
        side=raw.get(ld.RECEIPT)
        if type(side) is not dict or ld.CHECK not in raw.get("acceptance",{}).get("checks",[]):
            raise ValueError("Missing accepted experimental H4 solver evidence")
        geometry=side.get("geometry_sha256")
        if type(task.get("molecule")) is dict and task["molecule"].get("atoms"):
            atoms=[[a["symbol"],*map(float,a["xyz"])] for a in task["molecule"]["atoms"]]
            geometry=ld.model(task.get("basis"),True,1,atoms)
        proof=ld.verify(side,verified,geometry)
        rows.append(("显式微型 H4 求解器","%s（归一化 DIIS %d 次）" %
                     (proof["solver"],proof["normalized_steps"])))
    return _section("CCSD(T) 静态电子极化率",
                  _research_values(rows)+'<p class="note">固定核构型；来自有限电场下重新收敛的总能量。不是未弛豫偶极或频率响应。</p>')


_ISOTOPE_CHECK = "isotope_frequency_verified"


def _same_isotope_projection(published, recomputed):
    """Compare the typed projection before displaying it; BLAS reruns may differ in ulps."""
    if type(published) is not type(recomputed):
        return False
    if type(recomputed) is dict:
        return set(published)==set(recomputed) and all(
            _same_isotope_projection(published[k],v) for k,v in recomputed.items())
    if type(recomputed) is list:
        return len(published)==len(recomputed) and all(
            _same_isotope_projection(x,y) for x,y in zip(published,recomputed))
    if type(recomputed) is float:
        return math.isclose(published,recomputed,rel_tol=3e-12,abs_tol=2e-10)
    return published==recomputed


def _typed_isotope_fields(value, fields):
    return type(value) is dict and all(type(value.get(k)) is type(v) and value[k]==v
                                       for k,v in fields.items())


def _isotope_frequency_only(data, *, worker):
    # Current terminal ABI has no job_type (the acceptance report owns it);
    # the raw worker has a mandatory type and may omit every optimizer field.
    if ((worker or "job_type" in data) and not _typed_isotope_fields(data,{"job_type":"freq"})):
        return False
    if "opt_steps" in data and not _typed_isotope_fields(data,{"opt_steps":0}):
        return False
    geom=data.get("geometry")
    if geom is not None and (type(geom) is not dict
                             or any(geom.get(k) is not None for k in ("final","trajectory"))):
        return False
    if any(data.get(k) is not None for k in ("final_xyz","optimized_geometry","opt_geometry",
               "optimization_trajectory","opt_trajectory","trajectory","opt_trace","optimization_steps")):
        return False
    if any(k in data and data[k] is not None and data[k] is not False
           for k in ("opt_converged","optimization_converged","geometry_optimized")):
        return False
    if "geometry_source" in data and data["geometry_source"]!="external_input":
        return False
    # Null terminal convergence is valid for frequency-only jobs. The worker
    # positively attests both general and SCF convergence.
    conv=data.get("converged")
    return (data.get("scf_converged") is True and
            (conv is True if worker else (conv is None or conv is True)))


def _isotope_accepted_freq(accept,n,nmodes):
    primary=dict(acceptance_schema="molviz.pyscf.acceptance",acceptance_version=1,
                 engine="pyscf",mode="cpu",outcome="ok",requested_job_type="freq",
                 requested_stages=["freq"],expected_natoms=n,expected_modes=nmodes,
                 returncode=0,reported_job_type="freq",job_type_match=True,natoms_match=True,
                 reported_scf_converged=True,electronic_state_match=True,frequency_count=nmodes)
    state={"charge":0,"mult":1}
    if not _typed_isotope_fields(accept,primary):
        return False
    if (not _typed_isotope_fields(accept.get("requested"),
                               dict(job_type="freq",stages=["freq"],natoms=n,modes=nmodes,**state))
            or not _typed_isotope_fields(accept.get("reported"),dict(job_type="freq",natoms=n))
            or not _typed_isotope_fields(accept.get("expected_electronic_state"),state)
            or not _typed_isotope_fields(accept.get("reported_electronic_state"),state)):
        return False
    return (type(accept.get("checks")) is list and
            all(type(k) is str for k in accept["checks"]) and {"process_returncode","reported_job_type",
            "reported_natoms","scf_energy","electronic_state","solvent_state","frequency_count",
            _ISOTOPE_CHECK,"convergence"} <= set(accept["checks"]))


def _isotope_gas(state):
    return (_typed_isotope_fields(state,{"applied":False}) and
            all(state.get(k) is None for k in ("model","solvent","solvent_key","eps","eps_optical","eps_optical_source",
                                              "equilibrium","td_response","td_solver")))


def _isotope_hf(value):
    return type(value) is str and value.strip().lower() in {"rhf","hf"}


def _view_isotope_frequency(raw,task,opts,archive,molecule):
    from . import isotope_harmonics as iso
    setting=iso.requested(opts,task.get("engine"),task.get("job_type"),task.get("method"))
    prepared=task.get("molecule")
    if (setting is None or molecule is None or type(prepared) is not dict
            or type(prepared.get("atoms")) is not list):
        raise ValueError("isotope report needs the archived inline geometry and explicit isotope selection")
    atoms=[]
    for a in prepared["atoms"]:
        if (type(a) is not dict or type(a.get("xyz")) is not list or len(a["xyz"])!=3
                or not all(iso.num(x,100.) for x in a["xyz"])):
            raise ValueError("invalid prepared isotope atom order or coordinates")
        atoms.append((a["symbol"],*a["xyz"]))
    rendered=getattr(molecule,"atoms",None)
    if (not isinstance(rendered,(list,tuple)) or len(rendered)!=len(atoms)
            or any(a.sym!=b[0] or not all(math.isfinite(x) and abs(x)<=100. and abs(x-y)<=1e-6
                        for x,y in zip(a.xyz,b[1:])) or len(a.xyz)!=3 for a,b in zip(rendered,atoms))):
        raise ValueError("report coordinates/order differ from the committed isotope job")
    want=iso.scope(opts,setting,sys.platform,"cpu",False,False,task.get("basis"),
                   prepared.get("charge"),prepared.get("mult"),atoms,False)
    expected_cart=want["angular_representation"]=="cartesian"
    accept=raw["acceptance"]
    n=len(atoms)
    hess=raw.get("hessian")
    model=hess.get("model") if type(hess) is dict else None
    basis_name=want["basis_name"]
    if (not _isotope_accepted_freq(accept,n,want["mode_count"])
            or not _isotope_frequency_only(raw,worker=False)
            or not _typed_isotope_fields(raw,dict(scf_method="RHF",charge=0,mult=1,spin=0,
                basis_name=basis_name,cart=expected_cart,stationary_point="minimum",gradient_ok=True,
                hessian_kind="analytic",spherical=not expected_cart))
            or not _isotope_hf(raw.get("xc")) or raw.get("fallback_reason") is not None
            or not _isotope_gas(raw.get("solvent_state"))
            or not _typed_isotope_fields(hess,dict(method="analytic",cache="off",natm=n))
            or not _typed_isotope_fields(model,dict(backend="pyscf",backend_version=iso.PYSCF,device="cpu",
                method="RHF",charge=0,spin=0,cart=expected_cart,df=False,ecp={},hessian_kind="analytic"))
            or model.get("solvent") is not None or not _isotope_hf(model.get("xc"))
            or type(model.get("basis")) is not str or model["basis"].strip().upper()!=basis_name):
        raise ValueError("incompatible isotope report frequency-only RHF acceptance")
    # Only the verified generation's fixed-layout worker receipt; never follow
    # arbitrary artifact links or a caller-supplied worker path.
    native=_research_file(archive/"output"/"result.json")
    energy=raw.get("energy")
    freq=raw.get("frequencies")
    if (not _isotope_frequency_only(native,worker=True)
            or not _typed_isotope_fields(native,dict(ok=True,job_type="freq",device="cpu",natm=n,
                scf_method="RHF",charge=0,mult=1,spin=0,stationary_point="minimum",gradient_ok=True,
                hessian_kind="analytic",cart=expected_cart,spherical=not expected_cart,basis_name=basis_name))
            or not _isotope_hf(native.get("method")) or not _isotope_gas(native.get("solvent_state"))
            or native.get("hessian")!=hess or native.get("frequencies")!=freq or not iso.num(energy)
            or native.get("energy")!=energy or native.get("ecp") not in (None,{})):
        raise ValueError("isotope worker and committed frequency-only terminal result disagree")
    checked=iso.summarize(native.get("isotope_frequency_evidence"),want,freq,energy)
    if not _same_isotope_projection(raw.get(iso.FIELD),checked):
        raise ValueError("published isotope projection does not reproduce the archived single Hessian")
    names=("普通平均质量（参考）","全常见同位素（参考）","指定同位素（变体）")
    keys=("ordinary_average_control","all_common_isotopes","isotope_variant")
    rows=[]
    for i,(label,key) in enumerate(zip(names,keys)):
        row=checked[key]
        labels=want["symbols"] if i==0 else row["atom_labels"]
        masses=" / ".join("%s: %.9g u" % (label,mass) for label,mass in zip(labels,row["masses_amu"]))
        modes=" / ".join("%.3f" % v for v in row["frequencies_cm1"])
        rows.extend(((label+" · 核质量（输入原子顺序）",masses),
                     (label+" · 谐振波数（升序）",modes+" cm⁻¹"),
                     (label+" · 谐振零点能","%.9f Ha" % row["harmonic_zpe_hartree"])))
    rows.append(("ΔZPE（指定同位素 − 全常见同位素）",
                 "%+.9f Ha" % checked["harmonic_zpe_variant_minus_common_hartree"]))
    return _section("指定同位素谐振频率与零点能", _research_values(rows)+
        '<p class="note">三个质量组共用同一固定构型和电子 Hessian；仅改变核质量。'
        '波数分别排序，不声明逐模对应；不是实验谱线、非谐修正或完整热化学。</p>')


_RESEARCH_VIEWS = (
    ("ccsd_t_polarizability_verified", _view_ccsd_t_alpha),
    ("polarizability_verified", _view_alpha),
    ("diagonal_hyperpolarizability_verified", _view_beta),
    ("vertical_emission_verified", _view_emission),
    (_HARMONIC_00_CHECK, _view_harmonic_00),
    ("static_raman_verified", _view_raman),
    (_ISOTOPE_CHECK, _view_isotope_frequency),
    ("casscf_verified", _view_casscf),
    ("casscf_sc_nevpt2_verified", _view_casscf_nevpt2),
    ("sa_casscf_verified", _view_sa_casscf),
    ("eom_ee_verified", _view_eom),
)


def _native_research_sections(raw, source, *, report_molecule=None, summary=None):
    """Read only a native terminal receipt and its generation's task; no solver."""
    if not _research_ready(raw) or not any(tag in raw["acceptance"]["checks"]
                                            for tag,_ in _RESEARCH_VIEWS):
        return ""
    job_id, run_id, generation = (raw.get(k) for k in ("job_id","run_id","generation"))
    if (type(job_id) is not str or type(run_id) is not str or type(generation) is not int
            or generation <= 0):
        return ""
    from .engine.protocol import ProtocolError
    from .engine.registry import JobRegistry
    try:
        origin = Path(source)
        if not origin.is_absolute() or origin.name != "result.json" or origin.resolve(strict=True) != origin:
            return ""
        folder = origin.parent
        historical = folder.name == run_id and folder.parent.name == "runs"
        job = folder.parent.parent if historical else folder
        if job.name != job_id:
            return ""
        manifest = JobRegistry.artifact_manifest_at(job.parent, job_id,
                                                      run_id=run_id if historical else None)
        if tuple(manifest[k] for k in ("job_id","run_id","generation","state")) != (
                job_id,run_id,generation,"done"):
            return ""
        archive = job / "runs" / run_id
        archived = _research_file(archive/"result.json")
        task = _research_file(archive/"task.json")
        if (not _research_ready(archived) or not _same_research_result(raw,archived)
                or (task.get("id"),task.get("run_id"),task.get("generation")) != (job_id,run_id,generation)
                or type(task.get("generation")) is not int
                or task.get("schema") != "molviz.task/1" or task.get("engine") != "pyscf"
                or task.get("job_type") != archived["acceptance"]["requested"]["job_type"]
                or type(task.get("options")) is not dict):
            return ""
    except (OSError, ValueError, TypeError, KeyError, OverflowError, RuntimeError, ProtocolError):
        return ""
    sections = []
    for tag,view in _RESEARCH_VIEWS:
        if tag in archived["acceptance"]["checks"]:
            if view is _view_isotope_frequency:
                try:
                    # Majority of top-level data are checked against the archive
                    # above; geometry is intentionally projected by the registry.
                    # A frequency source must nonetheless itself have no opt files.
                    if not _isotope_frequency_only(raw,worker=False):
                        raise ValueError("requested terminal source contains contradictory optimization evidence")
                    sections.append(view(archived,task,task["options"],archive,report_molecule))
                except (OSError, ValueError, TypeError, KeyError, ArithmeticError, ImportError):
                    continue  # A malformed or unavailable isotope receipt cannot certify a table.
                if summary is not None:
                    summary["verified_isotope_reference"]=True
            elif view is _view_harmonic_00:
                try:
                    sections.append(view(archived,task,task["options"],archive,report_molecule))
                except (OSError, ValueError, TypeError, KeyError, ArithmeticError, ImportError, IndexError):
                    continue  # Detached or inconsistent 0-0 evidence is never displayed.
            else:
                try:
                    sections.append(view(archived,task,task["options"]))
                except (ValueError, TypeError, KeyError, OverflowError):
                    continue  # A malformed property must not prevent the rest of the report.
    if not sections:
        return ""
    return ('<p class="note">以下量来自本地作业 %s 的已提交运行 %s。'
            '它们是指定计算模型的结果；报告所用结构图可能来自另行提供的结构。</p>'
            % (_esc(job_id),_esc(run_id))) + "".join(sections)



# ------------------------------------------------------------------ 结果读取
def _accepted_gout_orientation(text, raw):
    """Last recorded orientation in an accepted, explicitly completed Opt record."""
    count = raw.get("natoms")
    # Bound the all-pairs report check, and require coordinates and count from this record.
    if (not raw.get("ok") or not raw.get("version")
            or not raw.get("requested", {}).get("opt") or not raw.get("optimization_completed")
            or type(count) is not int or not 1 <= count <= 1000):
        return None
    active, uncertain = gout._active_record(text.splitlines())
    if uncertain:
        return None
    end = next((i for i, line in enumerate(active)
                if line.strip().startswith("Normal termination of Gaussian")), None)
    if end is None:
        return None
    body = active[:end]
    stripped = [line.strip() for line in body]
    # An unclosed or linked multi-route record was not independently segmented.
    if (sum(line.startswith(gout._GAUSSIAN_BANNERS) for line in stripped) != 1
            or sum(gout._route_start(line) for line in stripped) != 1
            or any(line.lower() == "--link1--" for line in stripped)):
        return None
    from .engine.gaussian import GaussianEngine
    frames = GaussianEngine._standard_orientations("\n".join(body))
    if frames and len(frames[-1][0]) == count:
        return frames[-1]
    return None


def _prepare_result(result, *, report_molecule=None):
    """把各种形状的 result 归一成 dict。返回 (数据或 None, 来源说明)。"""
    if result is None:
        return None, ""

    if isinstance(result, dict):
        data = _normalize(dict(result))
        _restore_verified_split_thermo(data, result, None, report_molecule)
        return data, "传入的结果字典"

    to_dict = getattr(result, "to_dict", None)
    if callable(to_dict):
        raw = to_dict()
        label = "作业 %s（%s）" % (raw.get("job_id") or "?", raw.get("engine") or "?")
        data = _normalize(raw)
        _restore_verified_split_thermo(data, raw, None, report_molecule)
        return data, label

    if isinstance(result, (str, os.PathLike)):
        path = os.fspath(result)
        if os.path.isdir(path):
            candidate = os.path.join(path, "result.json")
            if not os.path.isfile(candidate):
                raise FileNotFoundError(errno.ENOENT, "作业目录里没有 result.json", candidate)
            path = candidate
        if not os.path.isfile(path):
            raise FileNotFoundError(errno.ENOENT, "找不到结果文件", path)
        full = os.path.normpath(os.path.abspath(path))
        if os.path.splitext(full)[1].lower() in (".out", ".log"):
            text = Path(full).read_text(encoding="utf-8", errors="replace")
            raw = gout.parse_text(text, path=full)
            data = _normalize(raw)
            data["gout_orientation"] = _accepted_gout_orientation(text, raw)
            return data, full
        with open(full, "r", encoding="utf-8-sig") as fh:
            raw = json.load(fh)
        if not isinstance(raw, dict):
            raise ValueError("结果文件顶层必须是 JSON 对象：%s" % full)
        data = _normalize(raw)
        _restore_verified_split_thermo(data, raw, full if data.get("state") == "done" else None,
                                       report_molecule)
        if data.get("state") == "done":
            data["native_research_html"] = _native_research_sections(
                raw,full,report_molecule=report_molecule,summary=data)
        return data, full

    raise TypeError("result 只支持 None / Result / dict / 路径，收到 %s" % type(result).__name__)


def _normalize(raw):
    """统一成报告用的一层数据结构。"""
    if not isinstance(raw, dict):
        raise TypeError("结果数据必须是字典，收到 %s" % type(raw).__name__)
    if "normal_termination" in raw and "segments" in raw and "atoms" in raw:
        # orca.parse_text() / its exported JSON is not a Gaussian log.
        error = {"code": "E_ORCA", "message": raw["error"]} if raw.get("error") else None
        native_ok = raw.get("normal_termination") and not error and raw.get("energy") is not None
        segments = raw["segments"]
        active = segments[-1] if isinstance(segments, list) and segments else None
        # The flattened opt_steps can refer to an earlier, unrelated segment.
        # With unknown/legacy metadata do not invent an optimization request.
        active_steps = active.get("opt_steps") if isinstance(active, dict) else None
        optimized = raw.get("optimization_completed") is True
        unverified = type(active_steps) is int and active_steps > 0 and not optimized
        code = 2 if not native_ok else (3 if unverified else 0)
        warnings = raw.get("problems")
        if code == 3:
            warnings = list(warnings) if isinstance(warnings, list) else []
            warnings.append("缺少可确认的 ORCA 优化收敛标记；能量和坐标仅为已记录数据，不代表已优化结构。")
        data = _from_engine(dict(raw, engine="ORCA", error=error,
                                 state="failed" if code else "done", exit_code=code,
                                 warnings=warnings, converged=True if optimized else None))
        if unverified:
            data["convergence_unverified"] = True
    elif "normal_termination" in raw and "schema" not in raw:
        data = _from_gout(raw)
    else:
        data = _from_engine(raw)
    data["snapshot"] = embedded_geometry(raw)
    issues = data.pop("measurement_issues", ())
    if issues:
        data["warnings"].extend(issues)
        if data["state"] == "done":
            data["state"], data["exit_code"] = "failed", 3
            data["report_status_only"] = True
            data["warnings"].append("来源记录仍标为 done；此处状态仅反映报告数据验收，不是来源进程的退出状态。")
    return data


def _pyscf_solvent_summary(raw, extra):
    """Actual solver metadata, not speculation from a GJF route or local runtime."""
    if raw.get("ok") is not True or raw.get("state") != "done":
        return "未记录（无已接受的计算结果）"
    state = raw.get("solvent_state", extra.get("solvent_state"))
    if isinstance(state, dict):
        model, name = state.get("model"), state.get("solvent")
        eps = _num(state.get("eps"))
        if (state.get("applied") is False and model in (None, "") and name in (None, "")
                and state.get("eps") is None):
            return "气相（无溶剂）"
        if (state.get("applied") is True and isinstance(model, str) and model.strip()
                and eps is not None and eps >= 1.0):
            label = model.strip()
            if isinstance(name, str) and name.strip():
                label += " / " + name.strip()
            return "%s（eps=%.4f）" % (label, eps)
    return "未记录（不能从结构 route 推断）"


def _checked_measurements(raw):
    """Check typed scalar energy and native cm⁻¹ vector without changing source data."""
    def finite(value):
        try:
            return type(value) in (int, float) and _num(value) is not None
        except OverflowError:  # e.g. an integer too large to represent as a float
            return False

    updates, issues = {}, []
    energy = raw.get("energy")
    if energy is not None and not finite(energy):
        updates["energy"] = None
        issues.append("电子能量字段不是有限数值，未展示此值。")
    if "energy_unit" in raw:
        unit = raw["energy_unit"]
        if not isinstance(unit, str) or not unit.strip():
            updates.update(energy=None, energy_unit="未确认")
            issues.append("显式能量单位不是有效的非空文本，未展示能量或换算。")
    modes = raw.get("frequencies")
    if modes is not None and (not isinstance(modes, (list, tuple)) or
                              any(not finite(value) for value in modes)):
        updates.update(frequencies=[], imaginary=[])
        issues.append("振动频率必须是有限数值序列；整个异常序列未展示，以免改变原有编号。")
    return (dict(raw, **updates) if updates else raw), issues


def _checked_frequency_labels(source):
    # Validate a classification against the full supplied, unrounded vector.
    raw, issues = _checked_measurements(source)
    vector = raw.get("frequencies")
    freqs = _numbers(vector)
    if vector is not source.get("frequencies"):
        # The earlier measurement check already diagnosed the corrupt vector.
        return raw, issues, freqs, [], ""
    for key in ("imaginary", "imaginary_frequencies"):
        if key not in raw:
            continue
        values = raw[key]
        try:
            valid = (isinstance(values, (list, tuple))
                     and all(type(val) in (int, float) and val < 0 and _num(val) is not None
                             for val in values)
                     and len(imaginary_indices(vector or [], values)) == len(values))
        except OverflowError:
            valid = False
        if not valid:
            note = "虚频标签与原始频率序列不一致或格式无效；不展示虚频计数、最负频率或对应标记。"
            return raw, issues, freqs, [], note
        break
    else:
        # Only truly absent classification metadata permits legacy inference.
        values = imaginary_values(raw, freqs)
    declared_count = raw.get("n_imaginary")
    note = ""
    if declared_count is not None and (type(declared_count) is not int or declared_count != len(values)):
        note = "来源虚频计数与可用的虚频分类不一致；未采用来源计数。"
    return raw, issues, freqs, _numbers(values), note


def _pyscf_td_rejection_note(raw, extra):
    """Only machine-declared rejection; do not infer status for legacy spectra."""
    records = (raw, extra)
    engine = raw.get("engine") or extra.get("engine")
    acceptance = [r["acceptance"] for r in records
                  if isinstance(r.get("acceptance"), dict)
                  and r["acceptance"].get("acceptance_schema") == "molviz.pyscf.acceptance"]
    if engine:
        if engine != "pyscf":
            return ""
    elif not acceptance and not any(
            "td_protocol" in r or "td_root_converged" in r for r in records):
        return ""
    if (any(r.get("ok") is False or r.get("td_converged") is False
            or r.get("state") in ("failed", "cancelled") for r in records)
            or any(a.get("outcome") in ("failed", "cancelled") for a in acceptance)):
        return "PySCF 激发态作业未通过验收；未展示激发态表或光谱，请核对原始记录。"
    for r in records:
        flags = r.get("td_root_converged")
        if isinstance(flags, (list, tuple)) and any(flag is False for flag in flags):
            return "PySCF 至少一个激发态未收敛；未展示激发态表或光谱，请核对原始记录。"
    return ""


def _reported_pyscf_hessian_defect(raw):
    """Read a fresh source-reported diagnostic, not an accuracy criterion."""
    if (raw.get("schema") != "molviz.result/1" or raw.get("engine") != "pyscf"
            or raw.get("state") != "done" or raw.get("ok") is not True
            or type(raw.get("exit_code")) is not int or raw["exit_code"] != 0
            or raw.get("device") != "cpu"):
        return None
    acceptance = raw.get("acceptance")
    if (not isinstance(acceptance, dict)
            or acceptance.get("acceptance_schema") != "molviz.pyscf.acceptance"
            or type(acceptance.get("acceptance_version")) is not int
            or acceptance["acceptance_version"] != 1 or acceptance.get("engine") != "pyscf"
            or acceptance.get("mode") != "cpu" or acceptance.get("outcome") != "ok"):
        return None
    stages, checks = acceptance.get("requested_stages"), acceptance.get("checks")
    if (not isinstance(stages, (list, tuple)) or tuple(stages) not in (("freq",), ("opt", "freq"))
            or not isinstance(checks, (list, tuple)) or "frequency_count" not in checks
            or "convergence" not in checks):
        return None

    from .engine.protocol import _ID_RE
    from .engine.registry import _ARCHIVE_ID

    job_id, run_id, generation = raw.get("job_id"), raw.get("run_id"), raw.get("generation")
    if (type(job_id) is not str or not _ID_RE.fullmatch(job_id) or type(run_id) is not str
            or type(generation) is not int or generation <= 0):
        return None
    run = _ARCHIVE_ID.fullmatch(run_id)
    if run is None or run[1].lstrip("0") != str(generation):
        return None
    hess = raw.get("hessian")
    if not isinstance(hess, dict):
        return None
    method = hess.get("method")
    model = hess.get("model")
    if (method not in ("analytic", "numeric") or hess.get("kind") != method
            or raw.get("hessian_kind") != method or hess.get("device") != "cpu"
            or hess.get("cache") not in ("off", "miss", "saved", "skip-fallback")
            or hess.get("cached") is not None or hess.get("cache_key") is not None
            or hess.get("asymmetry_units") != "hartree/bohr^2"
            or not isinstance(model, dict) or model.get("freq_method") != method
            or model.get("backend") != "pyscf" or model.get("device") != "cpu"):
        return None
    if hess["cache"] == "skip-fallback" and (
            method != "numeric" or model.get("requested_freq_method") != "analytic"):
        return None
    value = hess.get("max_asymmetry")
    if type(value) not in (int, float):
        return None
    try:
        if value >= 0 and math.isfinite(value):
            return method, value if value else 0
    except OverflowError:
        pass
    return None


def _restore_verified_split_thermo(data, raw, full, molecule):
    """Upgrade detached split-OPT attribution only using both native generations."""
    from . import rhf_opt_freq as split_rhf
    model, thermo = raw.get("freq_model"), raw.get("thermo")
    checks = (raw.get("acceptance") or {}).get("checks", []) if isinstance(raw.get("acceptance"), dict) else []
    linked_ir = split_rhf.b3lyp_linked_ir
    def linked_ir_claimed(rec):
        if not isinstance(rec,dict):
            return False
        model_ir = rec.get("ir_model")
        hess_ir = rec.get("hessian")
        return (linked_ir.FIELD in rec or
                (isinstance(model_ir,dict) and model_ir.get("solver")==linked_ir.SOLVER) or
                (isinstance(hess_ir,dict) and linked_ir.HESSIAN_FIELD in hess_ir))
    if (not any(v.match in raw for v in split_rhf.VARIANTS)
            and not linked_ir_claimed(raw) and not linked_ir_claimed(raw.get("extra"))
            and not (isinstance(checks,list) and linked_ir.CHECK in checks)
            and raw.get("geometry_source") != split_rhf.ORIGIN
            and not (isinstance(checks, list) and any(v.freq_check in checks for v in split_rhf.VARIANTS))
            and not any(isinstance(x, dict) and x.get("geometry_source") == split_rhf.ORIGIN
                        for x in (model, thermo))):
        return
    from .engine.protocol import ProtocolError
    from .engine.registry import JobRegistry
    try:
        if full is None:
            raise ValueError("missing current native FREQ result path")
        binding = split_rhf.verified_report(raw, full, molecule, JobRegistry)
    except (OSError, ValueError, TypeError, KeyError, ArithmeticError, AttributeError, RuntimeError, ProtocolError):
        # Never let an inconsistent top-level "valid" flag survive a failed
        # linked readback, even if phase or geometry attribution was altered.
        warning = "跨作业频率的来源、状态、能量单位、模型或构型未通过核验；仅供诊断。"
        data["warnings"].append(warning)
        data["unverified_split"] = True
        if isinstance(data.get("thermo"), dict):
            reason = data["thermo"].get("thermo_reason") or ""
            data["thermo"] = dict(data["thermo"], valid=False, diagnostic_only=True,
                                  thermo_reason=warning + str(reason))
        # Keep diagnostic text/frequencies, but never render a linked IR
        # plot/table whose sources or geometry failed this verification.
        if (data.get("ir_frequencies") or data.get("ir_intensities")
                or raw.get("ir_frequencies") or raw.get("ir_intensities")):
            data["ir_frequencies"], data["ir_intensities"] = [], []
            data["linked_ir_refused"] = True
            data["warnings"].append("无法核对跨作业 FREQ 的来源、构型或红外记录；未显示红外数据。")
        return
    data["thermo"] = dict(raw["thermo"])
    data["verified_opt_generation"] = binding["source"]
    if binding["receipt"]["model"]["method"] == "B3LYP":
        data["verified_b3lyp_endpoint"] = True
        if binding.get(linked_ir.OPTION) is True:
            data["verified_linked_b3lyp_ir"] = True


def _engine_report_thermo(raw, extra):
    """Downgrade explicit contradictory PySCF provenance, never upgrade an import.

    This is a display guard, not authentication of arbitrary result JSON.
    Coherent historical OPT+FREQ exports need not sit next to a live registry.
    """
    thermo = raw.get("thermo")
    if not isinstance(thermo, dict):
        return {}
    if thermo.get("valid") is not True:
        return thermo
    model = raw.get("freq_model", extra.get("freq_model"))
    accept = raw.get("acceptance", extra.get("acceptance"))
    model = model if isinstance(model, dict) else {}
    accept = accept if isinstance(accept, dict) else {}
    if not (raw.get("engine") == "pyscf" or model.get("backend") == "pyscf"
            or accept.get("acceptance_schema") == "molviz.pyscf.acceptance"):
        return thermo
    phases = [raw.get("job_type"), extra.get("job_type"), accept.get("requested_job_type"),
              accept.get("reported_job_type")]
    stages = [accept.get("requested_stages")]
    for field in ("requested", "reported"):
        summary = accept.get(field)
        if isinstance(summary, dict):
            phases.append(summary.get("job_type"))
            if field == "requested":
                stages.append(summary.get("stages"))
    sources = (raw.get("geometry_source"), extra.get("geometry_source"),
               model.get("geometry_source"), thermo.get("geometry_source"),
               accept.get("frequency_geometry"))
    if ("freq" in phases or ["freq"] in stages
            or any(x is not None and x != "opt_final" for x in sources)
            or raw.get("opt_converged") is False
            or model.get("same_level") is False or thermo.get("same_level") is False):
        note = "来源记录为独立频率或几何来源不一致，无法确认本作业内同级别优化。"
        original = thermo.get("thermo_reason")
        if isinstance(original, str) and original.strip():
            note += " 原记录：" + original.strip()
        return dict(thermo, valid=False, diagnostic_only=True, thermo_reason=note)
    return thermo


def _from_engine(raw):
    """result.json / Result.to_dict()：字段本来就是我们自己的协议。"""
    raw, issues, freqs, imaginary, imaginary_note = _checked_frequency_labels(raw)
    excitations = raw.get("excitations")
    if not isinstance(excitations, list):
        excitations = []
    warnings = raw.get("warnings")
    if not isinstance(warnings, list):
        warnings = []
    error = raw.get("error")
    if not isinstance(error, dict):
        error = None
    extra = raw.get("extra")
    if not isinstance(extra, dict):
        extra = {}
    # Result.to_dict() 把 extra 平铺到顶层；result.json 也是平铺的。
    # 老版本/别的引擎可能放在 extra 里，两处都认。
    warnings = list(warnings)
    if excitations:
        note = _pyscf_td_rejection_note(raw, extra)
        if note:
            issues.append(note)
            excitations = []
    if not freqs and imaginary_note:
        warnings.append(imaginary_note)
    if raw.get("engine") == "mock":
        warnings.append("mock 为流程测试，能量等数值不是量子化学计算结果。")
    # 一个频率和一个强度构成一行。不能分别删掉空值再按下标拼接。
    ir_keys = ("ir_frequencies", "ir_intensities")
    ir = raw if any(key in raw for key in ir_keys) else extra
    pairs = _ir_pairs(ir)
    if pairs is None:
        pairs = []
        warnings.append("红外波数与强度缺失、非有限、长度不匹配、强度为负或单位不符，未绘制红外谱图。")
    geometry = raw.get("geometry")
    return {
        "kind": "engine",
        "measurement_issues": issues,
        "imaginary_note": imaginary_note,
        "charge": raw.get("charge", extra.get("charge")),
        "mult": raw.get("mult", raw.get("multiplicity", extra.get("mult"))),
        "natoms": raw.get("natoms"),
        "final": geometry.get("final") if isinstance(geometry, dict) else None,
        "job_id": str(raw.get("job_id") or ""),
        "run_id": raw["run_id"] if isinstance(raw.get("run_id"), str) else "",
        "generation": raw["generation"] if type(raw.get("generation")) is int and raw["generation"] > 0 else None,
        "fixed_casscf_single_point": _fixed_casscf_single_point(raw),
        "native_run_identity": (tuple(raw.get(key) for key in ("job_id", "run_id", "generation"))
                                if raw.get("engine") == "pyscf"
                                and ("run_id" in raw or "generation" in raw) else None),
        "engine": str(raw.get("engine") or ""),
        "diagnostic_geometry": diagnostic_pyscf_geometry(raw),
        "actual_pyscf_solvent": _pyscf_solvent_summary(raw, extra)
                                if raw.get("engine") == "pyscf" else None,
        "reported_hessian_defect": _reported_pyscf_hessian_defect(raw),
        "state": str(raw.get("state") or ""),
        "exit_code": _int(raw.get("exit_code")),
        "energy": _num(raw.get("energy")),
        "energy_unit": str(raw.get("energy_unit") or "hartree"),
        "energy_label": str(raw.get("energy_label") or ""),
        "converged": raw.get("converged") if isinstance(raw.get("converged"), bool) else None,
        "opt_steps": _int(raw.get("opt_steps")) or 0,
        "frequencies": freqs,
        "imaginary": imaginary,
        "verified_monatomic_zero_modes": _verified_monatomic_zero_modes(raw),
        **({"isotope_reference_claimed":True} if _research_ready(raw) and
           _ISOTOPE_CHECK in raw["acceptance"]["checks"] else {}),
        "ir_frequencies": [f for f, _ in pairs],
        "ir_intensities": [i for _, i in pairs],
        "ir_method": str(ir.get("ir_method") or ""),
        **({"verified_analytic_ir":True} if
           isinstance(raw.get("acceptance"),dict) and
           "analytic_ir_verified" in raw["acceptance"].get("checks",[]) and
           isinstance(raw.get("analytic_ir_evidence"),dict) and
           raw["analytic_ir_evidence"].get("solver")=="native-rhf-hessian-cphf-v1" else {}),
        **({"verified_shared_numeric_ir":True} if
           isinstance(raw.get("acceptance"),dict) and isinstance(raw["acceptance"].get("checks"),list) and
           "shared_numeric_ir_verified" in raw["acceptance"]["checks"] and
           isinstance(raw.get("shared_numeric_ir_evidence"),dict) and
           raw["shared_numeric_ir_evidence"].get("solver")=="shared-b3lyp-numeric-displacements-v1" else {}),
        "thermo": _engine_report_thermo(raw, extra),
        "gradient_ok": raw.get("gradient_ok", extra.get("gradient_ok")),
        "excitations": [item for item in excitations if isinstance(item, dict)],
        "td_method": str(raw.get("td_method") or ""),
        "nstates": _int(raw.get("nstates")) or len(excitations),
        "scf_converged": raw.get("scf_converged") if isinstance(raw.get("scf_converged"), bool) else None,
        "scf_cycles": _int(raw.get("scf_cycles")),
        "scf_integral_model": (clean_integral_model(raw.get("scf_integral_model",
                                                           extra.get("scf_integral_model")))
                               if raw.get("scf_converged") is True else None),
        "route": str(raw.get("route") or ""),
        "error": error,
        "warnings": [str(item) for item in warnings],
    }


def _from_gout(raw):
    """molviz.gout.parse() 的结果：Gaussian 输出解析出来的一层平铺字段。"""
    raw, issues, freqs, imaginary, imaginary_note = _checked_frequency_labels(raw)
    thermo = {
        "zpe_hartree": _num(raw.get("zero_point")),
        "e_zpve": _num(raw.get("e_zpve")),
        "g_298": _num(raw.get("e_thermal_free")),
    }
    thermo = {key: value for key, value in thermo.items() if value is not None}
    warnings = [str(item) for item in (raw.get("problems") or [])]
    warnings.extend(str(item) for item in (raw.get("missing") or []))
    if not freqs and imaginary_note:
        warnings.append(imaginary_note)
    # 正常终止不等于请求的阶段全部完成，以解析器的验收结论为准。
    requested = raw.get("requested") or {}
    code = gout.exit_code(dict(raw, requested={"opt": requested.get("opt", False)},
                               error=raw.get("error"), converged=raw.get("converged")))
    if raw.get("ok") is False and not code:
        code = 3
        warnings.append("结果未通过解析器验收。")
    if thermo:
        reasons = []
        if imaginary or any(f < 0 for f in freqs):
            reasons.append("含虚频或负频率")
        expected = _int(raw.get("expected_modes"))
        freq_requested = requested.get("freq")
        if freq_requested is None:  # Older imported parsed records may only keep route.
            freq_requested = gout._requested(str(raw.get("route") or ""))["freq"]
        if expected is None and freq_requested:
            natoms = _int(raw.get("natoms"))
            if natoms == 1:
                expected = 0
            elif natoms and natoms >= 2:
                # Without a known rotor type, use only the geometric lower bound.
                expected = 1 if natoms == 2 else 3 * natoms - (5 if raw.get("linear") is True else 6)
        if expected is not None and len(freqs) < expected:
            reasons.append("频率不完整（已读到 %d 个，至少需要 %d 个）" % (len(freqs), expected))
        elif expected is None and freq_requested and not freqs:
            reasons.append("未读到所请求的振动频率")
        if code and not reasons:
            reasons.append("计算未正常完成或未通过阶段验收")
        if reasons:
            thermo.update(valid=False, diagnostic_only=True,
                          thermo_reason="Gaussian 外部结果抄录，未验收为可用 RRHO：" + "；".join(reasons))
    optimized = raw.get("converged")
    if requested.get("opt") is False and not optimized and not raw.get("opt_steps"):
        optimized = None
    error = None
    if raw.get("error"):
        error = {"code": "E_GAUSSIAN", "message": str(raw.get("error")), "detail": ""}
    return {
        "kind": "gout",
        "measurement_issues": issues,
        "imaginary_note": imaginary_note,
        "natoms": raw.get("natoms"),
        "job_id": str(raw.get("job") or ""),
        "engine": "Gaussian" if raw.get("version") else "",
        "state": "failed" if code else "done",
        "exit_code": code,
        "energy": _num(raw.get("energy")),
        "energy_unit": "hartree",
        "energy_label": str(raw.get("energy_label") or ""),
        "converged": optimized if isinstance(optimized, bool) else None,
        "opt_steps": _int(raw.get("opt_steps")) or 0,
        "frequencies": freqs,
        "imaginary": imaginary,
        "ir_frequencies": [],
        "ir_intensities": [],
        "ir_method": "",
        "thermo": thermo,
        "excitations": [],
        "td_method": "",
        "nstates": 0,
        "scf_converged": True if raw.get("scf_done") else None,
        "scf_cycles": _int(raw.get("n_scf_cycles")),
        "route": str(raw.get("route") or ""),
        "error": error,
        "warnings": warnings,
    }


# ------------------------------------------------------------------ 结构图
def _structure_png(mol, width, height, hbonds):
    """用现有 render.build + raster.render_ops(ss=2) 出 PNG 字节。"""
    cam = Camera()
    cam.fit(mol)
    ops, _meta = render.build(mol, cam, width, height, style=render.STYLE_BALL,
                              show_labels=False, hbonds=tuple(hbonds))
    image = raster.render_ops(_paper_ops(ops), width, height, bg=PAPER_BG, ss=2)
    return raster.png_bytes(image)


def _paper_ops(ops, grow=2.0):
    """纸面配色：给每个球补一圈深色描边、把键压暗。

    原配色是给深色画布用的（H 是接近白色的球），直接画在白纸上会和白底糊成
    一片；描边 + 压暗之后白底也能看清每个原子和键。
    """
    out = []
    for op in ops:
        kind = op.get("kind")
        if kind == "oval" and not op.get("deco"):
            edge = dict(op)
            x0, y0, x1, y1 = edge["box"]
            edge["box"] = (x0 - grow, y0 - grow, x1 + grow, y1 + grow)
            edge["fill"] = PAPER_EDGE
            edge.pop("_rad", None)
            out.append(edge)
        elif kind == "line":
            op = dict(op)
            op["fill"] = _mix(op.get("fill") or PAPER_STICK, PAPER_STICK, 0.45)
        out.append(op)
    return out


def _mix(c1, c2, t):
    return tuple(int(round(c1[i] * (1.0 - t) + c2[i] * t)) for i in range(3))


# ------------------------------------------------------------------ HTML 片段
def _document(heading, body):
    return ("<!DOCTYPE html>\n"
            '<html lang="zh-CN">\n'
            "<head>\n"
            '<meta charset="utf-8">\n'
            '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
            '<meta name="generator" content="MolViz %s">\n'
            "<title>%s</title>\n"
            "<style>%s</style>\n"
            "</head>\n"
            "<body>\n"
            '<main class="page">\n%s\n</main>\n'
            "</body>\n"
            "</html>\n") % (_esc(__version__), _esc(heading + " · MolViz 报告"), _CSS, body)


def _head_block(heading, sub_html, stamp):
    return ('<header class="head">'
            '<div class="head-l">'
            '<div class="kicker">MOLVIZ REPORT</div>'
            "<h1>%s</h1>"
            '<p class="sub">%s</p>'
            "</div>"
            '<div class="meta">生成时间<br><span class="mono">%s</span><br>MolViz %s</div>'
            "</header>") % (_esc(heading), sub_html, _esc(stamp), _esc(__version__))


def _figure_block(png, formula, width, height, n_hbonds):
    if not png:
        return '<p class="note">当前结构没有原子，未生成结构图。</p>'
    encoded = base64.b64encode(png).decode("ascii")
    caption = "图 1　结构图：球棍模型，%d×%d 像素（2× 超采样）" % (width, height)
    if n_hbonds:
        caption += "；蓝色虚线为氢键（O–H···O）"
    return ('<figure class="figure">'
            '<img src="data:image/png;base64,%s" alt="%s 结构图" width="%d" height="%d">'
            '<figcaption class="figcap">%s</figcaption>'
            "</figure>") % (encoded, _esc(formula or "分子"), width, height, _esc(caption))


def _overview_block(mol, formula, n_atoms, hbonds, charge, mult, *, show_title=True):
    n_bonds = len(getattr(mol, "bonds", []) or [])
    source = "（来自文件连接表）" if getattr(mol, "bonds_from_file", False) else "（按距离推断）"
    rows = [
        ("分子式", _esc(formula or "—")),
        ("原子数 / 化学键", "%d / %d %s" % (n_atoms, n_bonds, _esc(source))),
        ("电荷 / 自旋多重度", "%s / %s" % (_esc(charge), _esc(mult))),
        ("氢键", ("%d 条（O–H···O 判据）" % len(hbonds)) if hbonds else "未检出"),
    ]
    if _declares_state(mol) and "未提供" in (charge, mult):
        rows.append(("结构文件声明（电荷 / 自旋多重度）",
                     "%s / %s" % (_esc(mol.charge), _esc(mol.mult))))
    path = getattr(mol, "path", None)
    if path:
        rows.append(("结构文件", '<span class="mono">%s</span>' % _esc(os.path.normpath(path))))
    fmt = getattr(mol, "fmt", "")
    if fmt:
        rows.append(("格式", _esc(fmt)))
    if show_title and getattr(mol, "title", ""):
        rows.append(("标题", _esc(mol.title)))
    return _section("分子信息", _kv(rows))


def _method_block(route, solvent_text, data, source):
    route_html = ('<code class="route">%s</code>' % _esc(route)) if route else "（结构文件里没有 route）"
    prefix = "结构文件" if data is not None and not data.get("route") else ""
    rows = [
        (prefix + "route", route_html),
        (prefix + "溶剂模型", _esc(solvent_text) if route else "未提供"),
        ("结果来源", _esc(source) if data is not None else "未提供（只含结构信息）"),
    ]
    if data is not None and data.get("engine") == "pyscf":
        rows.append(("SCF 积分", _esc(describe_integral_model(data.get("scf_integral_model")))))
    if data is not None:
        if data.get("job_id"):
            rows.append(("作业编号", _esc(data["job_id"])))
        if data.get("run_id"):
            rows.append(("运行 ID", _esc(data["run_id"])))
        if data.get("generation") is not None:
            rows.append(("运行代次", _esc(data["generation"])))
        if data.get("engine"):
            rows.append(("计算引擎", _esc(data["engine"])))
        if data.get("actual_pyscf_solvent") is not None:
            rows.append(("实际溶剂模型（结果记录）", _esc(data["actual_pyscf_solvent"])))
        defect = data.get("reported_hessian_defect")
        if defect is not None and data.get("state") == "done":
            method, value = defect
            rows.append(("Hessian 最大对称性偏差（来源记录）",
                         "%.6g Ha/bohr² · %s Hessian；此诊断不证明频率准确。"
                         % (value, "解析" if method == "analytic" else "数值")))
    return _section("计算级别与方法", _kv(rows))


def _energy_block(data):
    rows = []
    energy = data.get("energy")
    unit = data.get("energy_unit") or "hartree"
    hartree = unit.strip().lower() in ("hartree", "ha")
    if energy is None:
        rows.append(("电子能量 E", "—（结果里没有能量）"))
    else:
        rows.append(("电子能量 E", '<span class="num mono">%.8f</span> %s'
                     % (energy, "Ha" if hartree else _esc(unit))))
        if hartree and not data.get("unverified_split"):
            rows.append(("换算", '<span class="num mono">%s</span> kcal/mol'
                         % _fmt(energy * HA_TO_KCAL, 2)))
        if data.get("energy_label"):
            rows.append(("能量标签", _esc(data["energy_label"])))
        rows.append(("能量单位", _esc(unit)))

    converged = data.get("converged")
    label = "CASSCF 电子态收敛（固定构型）" if data.get("fixed_casscf_single_point") is True else "几何收敛"
    if converged is True:
        rows.append((label, _badge("ok", "已收敛")))
    elif converged is False:
        rows.append((label, _badge("bad", "未收敛")))
    elif data.get("convergence_unverified"):
        rows.append((label, "未确认收敛"))
    else:
        rows.append((label, "—（该任务不判断收敛）"))
    if data.get("opt_steps"):
        rows.append(("优化步数", "%d" % data["opt_steps"]))
    if data.get("scf_converged") is not None:
        text = "已收敛" if data["scf_converged"] else "未收敛"
        badge = _badge("ok" if data["scf_converged"] else "bad", text)
        cycles = data.get("scf_cycles")
        if cycles:
            badge += "（%d 个周期）" % cycles
        rows.append(("SCF", badge))
    if data.get("state"):
        code = data.get("exit_code")
        code_label = "报告验收码" if data.get("report_status_only") else "退出码"
        rows.append(("作业状态", _esc(data["state"]) +
                     (("（%s %d）" % (code_label, code)) if isinstance(code, int) else "")))

    note = ""
    if energy is not None and hartree:
        note = ('<p class="note">1 Ha = 627.5095 kcal/mol。绝对能量的换算只适合同一体系'
                "内部比较；不同体系/方法之间请比较相对能量。</p>")
    return _section("能量与收敛", _kv(rows) + note)


def _verified_monatomic_zero_modes(raw):
    """Require native adapter acceptance, not merely geometry or a normalizer's [] default."""
    if (raw.get("schema") != "molviz.result/1" or raw.get("engine") != "pyscf"
            or raw.get("ok") is not True or raw.get("state") != "done"
            or raw.get("scf_converged") is not True or raw.get("frequencies") != []
            or raw.get("imaginary") != []):
        return False
    proof = raw.get("acceptance")
    if (not isinstance(proof, dict)
            or proof.get("acceptance_schema") != "molviz.pyscf.acceptance"
            or proof.get("engine") != "pyscf" or proof.get("outcome") != "ok"
            or proof.get("reported_scf_converged") is not True
            or proof.get("natoms_match") is not True or proof.get("job_type_match") is not True):
        return False
    requested, reported = proof.get("requested"), proof.get("reported")
    checks, stages = proof.get("checks"), proof.get("requested_stages")
    if (not isinstance(requested, dict) or not isinstance(reported, dict)
            or not isinstance(checks, list) or "frequency_count" not in checks
            or not isinstance(stages, list) or "freq" not in stages
            or requested.get("stages") != stages):
        return False
    job = proof.get("requested_job_type")
    if (job not in ("freq", "opt") or requested.get("job_type") != job
            or reported.get("job_type") != job or proof.get("reported_job_type") != job):
        return False
    fields = ((raw, "schema_version", 1), (raw, "exit_code", 0),
              (proof, "acceptance_version", 1), (proof, "returncode", 0), (proof, "expected_natoms", 1),
              (proof, "expected_modes", 0), (proof, "frequency_count", 0),
              (requested, "natoms", 1), (requested, "modes", 0), (reported, "natoms", 1))
    return all(type(obj.get(key)) is int and obj[key] == target for obj, key, target in fields)


def _vibration_diagnostic(data):
    """Put source/stationarity caveats with the frequency and IR data."""
    thermo = data.get("thermo")
    thermo = thermo if isinstance(thermo, dict) else {}
    if data.get("gradient_ok") is False or thermo.get("gradient_ok") is False:
        note = "本构型的核梯度未过驻点判据。下列谐振数据用于诊断局部曲率，不是平衡构型的振动谱。"
    elif data.get("imaginary"):
        note = "结果含虚频，不能将下列谐振数据当作极小点的振动谱。"
    elif thermo.get("diagnostic_only") is True:
        note = "本结果的热化学仅供诊断；这不等于频率计算失败。请核对热力学量部分的原因。"
    else:
        return ""
    return '<p class="note warn">%s</p>' % note


def _freq_block(data):
    freqs = data["frequencies"]
    imaginary = data["imaginary"]
    if not freqs:
        if data.get("verified_monatomic_zero_modes") is True:
            return _section("振动频率", '<p class="note">单原子：无振动自由度</p>')
        return _section("振动频率",
                        '<p class="note">结果里没有频率数据（route 里可能没有 Freq，'
                        "或该引擎这次没算频率）。</p>")

    marked = imaginary_indices(freqs, imaginary)
    shown = list(enumerate(freqs[:FREQ_LIMIT], 1))
    extra_imag = [(i, freqs[i-1]) for i in sorted(marked) if i > FREQ_LIMIT]
    shown.extend(extra_imag)

    body = []
    for index, value in shown:
        is_imag = index in marked
        row_class = ' class="imag"' if is_imag else ""
        tag = '<span class="tag">虚频</span>' if is_imag else ""
        body.append('<tr%s><td class="idx">%d</td><td class="val">%.1f</td>'
                    '<td class="unit">cm⁻¹</td><td>%s</td></tr>'
                    % (row_class, index, value, tag))

    table = ('<table class="freq">'
             '<thead><tr><th class="idx">#</th><th class="val">频率（cm⁻¹）</th>'
             "<th class=\"unit\">单位</th><th>说明</th></tr></thead>"
             "<tbody>%s</tbody></table>") % "".join(body)

    summary = "共 %d 个频率，表中列出前 %d 个" % (len(freqs), min(len(freqs), FREQ_LIMIT))
    if extra_imag:
        summary += "（另含排在前 %d 名之外的 %d 个虚频）" % (FREQ_LIMIT, len(extra_imag))
    summary += "。"
    parts = [_vibration_diagnostic(data), '<p class="note">%s</p>' % _esc(summary)]
    if data.get("imaginary_note"):
        parts.append('<p class="note warn">%s</p>' % _esc(data["imaginary_note"]))
    if imaginary:
        worst = min(imaginary)
        parts.append('<p class="note warn">检测到 %d 个虚频（最负 %.1f cm⁻¹）：'
                     "该几何可能不是极小点，或对应一个过渡态。</p>" % (len(imaginary), worst))
    parts.append(table)
    heading="振动频率"
    if data.get("verified_isotope_reference") is True:
        heading="振动频率（普通平均质量参考）"
    elif data.get("isotope_reference_claimed") is True:
        heading="振动频率（普通参考；同位素比较未核验）"
        parts.insert(0,'<p class="note warn">未显示指定同位素结果：需要匹配结构与已提交的本地原生频率作业。</p>')
    return _section(heading, "".join(parts))


def _ir_pairs(data):
    """Preserve input order, including inactive modes; never re-pair across gaps."""
    freqs = data.get("ir_frequencies", [])
    ints = data.get("ir_intensities", [])
    if (not isinstance(freqs, (list, tuple)) or not isinstance(ints, (list, tuple))
            or len(freqs) != len(ints)):
        return None
    if freqs and data.get("ir_units", "km/mol") != "km/mol":
        return None
    pairs = []
    for freq, strength in zip(freqs, ints):
        try:
            f, s = _num(freq), _num(strength)
        except OverflowError:
            return None
        if f is None or s is None or s < 0:
            return None
        pairs.append((f, s))
    return pairs


# Display limits only, not changes to spectra.stick_spectrum or the calculation.
_IR_PLOT_MAX = 10000
_IR_PLOT_LINES = 4096


def _ir_plot(lines):
    """Only plot eligible sticks. An omitted chart must not suppress the table."""
    if not lines:
        return "", "没有可绘制的谱线。"
    if len(lines) > _IR_PLOT_LINES:
        return "", "窗内谱线超过 %d 根，未绘图；请查阅下表。" % _IR_PLOT_LINES
    freqs, ints = zip(*lines)
    # Keep the legacy window as a minimum; add shoulders and use round ticks.
    lo = max(0, min(400, 100 * math.floor((min(freqs) - 100) / 100)))
    hi = min(_IR_PLOT_MAX, max(4000, 100 * math.ceil((max(freqs) + 100) / 100)))
    try:
        x, y = spectra.stick_spectrum(freqs, ints, xmin=lo, xmax=hi,
                                     step=1, width=20, kind="lorentzian")
        if not max(y) > 0:
            raise ValueError("No representable profile")
        svg = spectra.svg_text(x, y, width=820, height=300, title="红外谱图",
                               stroke="#0f6b6b", bg="#ffffff", axis="#5b6676",
                               fg="#1d2430")
    except (ArithmeticError, ValueError, RuntimeError, MemoryError):
        return "", "展宽曲线未能生成，请查阅下表。"
    # Other spectra on the same page use the same standalone SVG identifiers.
    svg = (svg.replace("spectrum-title", "ir-spectrum-title")
           .replace('id="x-axis"', 'id="ir-x-axis"').replace('id="y-axis"', 'id="ir-y-axis"'))
    return ('<div class="figure">' + svg + '</div>',
            "绘图范围 %d–%d cm⁻¹，窗内 %d 根谱线。洛伦兹展宽，半高半宽 20 cm⁻¹，"
            "步长 1 cm⁻¹；有限窗口截断峰尾，邻峰可能重叠。强度请读下表，勿直接比较峰高。"
            % (lo, hi, len(lines)))


def _ir_block(data):
    """Report every validated frequency/intensity pair, not just visible maxima."""
    if data.get("linked_ir_refused") is True:
        return _section("红外谱图（未核验）", '<p class="note warn">来源、构型或红外记录未通过跨作业核对；不显示红外曲线或谱线表。</p>')
    pairs = _ir_pairs(data)
    if not pairs:
        return ""
    active = [(f, s) for f, s in pairs if f > 0 and s > 0]
    visible = [(f, s) for f, s in active if f <= _IR_PLOT_MAX]
    outside = len(active) - len(visible)
    figure, description = _ir_plot(visible)
    method = str(data.get("ir_method") or "").strip()
    meta = ("共 %d 条记录，其中 %d 根谱线的波数和强度均为正。" % (len(pairs), len(active)))
    if method:
        meta = method + " · " + meta
    if data.get("verified_analytic_ir"):
        description += "强度来自同一 RHF Hessian 的解析偶极导数；未进行位移 SCF。"
    elif data.get("verified_shared_numeric_ir"):
        description += "强度使用数值 Hessian 的同一组 B3LYP 位移 SCF（中心步长 0.005 Bohr）；并非解析导数。"
    elif data.get("verified_linked_b3lyp_ir"):
        description += "已核对跨作业来源及同一 B3LYP Hessian 的位移偶极（0.005 Bohr）；未增加 IR 的 SCF。相邻差不超过 0.10 cm⁻¹ 的谱线合并，列平均波数和总强度。"
    parts = ['<h2 class="section">红外谱图</h2>', _vibration_diagnostic(data), figure,
             '<p class="note%s">%s</p>' % ("" if figure else " warn", _esc(meta + description))]
    if outside:
        parts.append('<p class="note warn">窗外 %d 根谱线超过绘图上限 %d cm⁻¹，'
                     '未计入曲线（含峰尾）；下表保留全部记录。</p>' % (outside, _IR_PLOT_MAX))
    parts.append('<table class="ir-lines"><caption>未展宽红外谱线（按原始顺序）</caption>'
                 '<thead><tr><th scope="col">序号</th><th scope="col" class="num">波数（cm⁻¹）</th>'
                 '<th scope="col" class="num">强度（km/mol）</th><th scope="col">绘图状态</th>'
                 '</tr></thead><tbody>')
    for index, (freq, strength) in enumerate(pairs, 1):
        if freq <= 0:
            status = "非正波数"
        elif strength == 0:
            status = "零强度"
        elif freq > _IR_PLOT_MAX:
            status = "窗外"
        else:
            status = "窗内" if figure else "未绘制"
        parts.append('<tr><th scope="row">%d</th><td class="num">%s</td>'
                     '<td class="num">%s</td><td>%s</td></tr>' % (index, freq, strength, status))
    parts.append('</tbody></table>')
    return "".join(parts)


def _linked_thermo_source_note(data):
    source = data.get("verified_opt_generation")
    if source is None:
        return ""
    model_label = ("B3LYP 模型、实际积分网格和占据子空间"
                   if data.get("verified_b3lyp_endpoint") else "RHF 模型和占据子空间")
    return ("已核对本次频率与同级别优化作业 %s 的代次 %s；复核了相同端点及实际 %s。"
            % (source["job_id"], source["run_id"], model_label))


def _thermo_block(data):
    raw_thermo = data.get("thermo") or {}
    if not isinstance(raw_thermo, dict):
        raw_thermo = {}
    view = _thermo_view(raw_thermo)
    valid = raw_thermo.get("valid")
    reason = str(raw_thermo.get("thermo_reason") or "").strip()
    if view["invalid_conditions"]:
        valid = False
        warning = "来源%s必须是有限正数；无效条件未展示。" % "、".join(view["invalid_conditions"])
        reason = " ".join(part for part in (reason, warning) if part)
    if view["invalid_scalars"]:
        valid = False
        warning = "来源%s不是有限数值；无效条目未展示。" % "、".join(view["invalid_scalars"])
        reason = " ".join(part for part in (reason, warning) if part)
    rows = []
    if view["zpe"] is not None:
        rows.append(("零点振动能 ZPE", view["zpe"], "Ha",
                     "%.2f kcal/mol" % (view["zpe"] * HA_TO_KCAL)))
    if view["e_zpve"] is not None:
        rows.append(("E + ZPE", view["e_zpve"], "Ha", "—"))
    if view["h"] is not None:
        rows.append(("焓 H", view["h"], "Ha", "—"))
    if view["g"] is not None:
        rows.append(("吉布斯自由能 G", view["g"], "Ha", "—"))
    if view["s"] is not None:
        rows.append(("熵 S", view["s"], "cal/(mol·K)", "—"))
    if not rows:
        if data.get("verified_b3lyp_endpoint") and valid is False:
            source_note = _linked_thermo_source_note(data)
            return _section("热力学量（未发布）", '<p class="note warn">%s</p>'
                            % _esc(source_note + " 未发布 RRHO 热力学：" + (reason or "数值条件未满足")))
        if view["invalid_scalars"]:
            return _section("热力学量（诊断值）", '<p class="note warn">%s</p>'
                            % _esc("没有可展示的热力学量。诊断： " + reason))
        return _section("热力学量", '<p class="note">本次结果没有热力学数据。</p>')

    print_rows = []
    for label, value, unit, extra in rows:
        print_rows.append('<tr><th>%s</th><td class="num mono">%.8f</td>'
                          "<td>%s</td><td>%s</td></tr>"
                          % (_esc(label), value, _esc(unit), _esc(extra)))
    table = ('<table class="kv thermo">'
             "<thead><tr><th>项目</th><th>数值</th><th>单位</th><th>折算</th></tr></thead>"
             "<tbody>%s</tbody></table>") % "".join(print_rows)

    notes = []
    soft = bool(raw_thermo.get("soft_mode"))
    source_note = _linked_thermo_source_note(data)
    if source_note:
        notes.append(source_note)
    if valid is False:
        notes.append("诊断值，不发布：" + (reason or "几何未证明为同级别驻点"))
    elif valid is True:
        if soft:
            lowest = raw_thermo.get("soft_mode_lowest")
            try:
                lowest_text = "%.2f" % float(lowest)
            except (TypeError, ValueError):
                lowest_text = "?"
            notes.append("含近零软模（最低 %s cm⁻¹），RRHO 近似可能偏差较大。"
                         % lowest_text)
        notes.append("热化学有效：几何是同级别驻点。")
    cond = []
    if view["t"] is not None:
        cond.append("温度 %.2f K" % view["t"])
    if view["p"] is not None:
        cond.append("压力 %.0f Pa" % view["p"])
    if cond:
        notes.append("，".join(cond) + "。")
    if view["unrecorded_conditions"]:
        notes.append("来源未明确记录%s；未推定数值。" % "、".join(view["unrecorded_conditions"]))
    note = ('<p class="note">%s</p>' % _esc(" ".join(notes))) if notes else ""
    if valid is False:
        title = "热力学量（诊断值）"
    elif soft:
        title = "热力学量（含软模警告）"
    else:
        title = "热力学量"
    return _section(title, table + note)


def _td_block(data):
    excitations = data["excitations"]
    rows = []
    for index, item in enumerate(excitations, 1):
        ev = _num(item.get("ev"))
        nm = _num(item.get("nm"))
        strength = _num(item.get("f"))
        number = _int(item.get("index")) or index
        rows.append('<tr><td class="idx">%d</td><td class="ev">%s</td>'
                    '<td class="nm">%s</td><td class="f">%s</td></tr>'
                    % (number,
                       ("%.3f" % ev) if ev is not None else "—",
                       ("%.1f" % nm) if nm is not None else "—",
                       ("%.6f" % strength) if strength is not None else "—"))
    table = ('<table class="td">'
             "<thead><tr><th class=\"idx\">#</th><th class=\"ev\">激发能（eV）</th>"
             "<th class=\"nm\">波长（nm）</th><th class=\"f\">振子强度 f</th></tr></thead>"
             "<tbody>%s</tbody></table>") % "".join(rows)
    method = data.get("td_method") or "TD-DFT"
    total = data.get("nstates") or len(excitations)
    note = ('<p class="note">方法 %s；共 %d 个激发态。波长按真空换算（λ = 1239.84 / E）。</p>'
            % (_esc(method), int(total)))
    return _section("激发态", table + note)


def _peak_rows(peaks, strength_key):
    rows = []
    ordered = sorted(peaks, key=lambda peak: abs(peak["intensity"]), reverse=True)[:10]
    for rank, peak in enumerate(ordered, 1):
        energy = peak.get("energy_ev")
        wavelength = peak.get("wavelength_nm")
        intensity = peak.get("intensity")
        width = peak.get("fwhm_ev")
        state = peak.get("assignment")
        purity = peak.get("purity")
        rows.append(
            '<tr><td class="idx">%d</td><td>%s</td><td>%s</td><td>%s</td>'
            '<td>%s</td><td class="assign">%s</td><td>%s</td></tr>'
            % (rank,
               ("%.3f" % energy) if energy is not None else "—",
               ("%.1f" % wavelength) if wavelength is not None else "—",
               ("%.4f" % intensity) if intensity is not None else "—",
               ("%.3f" % width) if width is not None else "—",
               ("S%d" % state) if state is not None else "—",
               ("%.0f%%" % (100.0 * purity)) if purity is not None else "—"))
    return "".join(rows)


def _uv_vis_block(data):
    """TD 结果的 UV-Vis 小节：展宽曲线 + 最强的前 10 个峰。没有 TD 数据就不出现。"""
    excitations = data.get("excitations") or []
    if not excitations:
        return ""
    try:
        window = spectra.auto_range(excitations, padding_ev=1.0)
        view = spectra.uv_vis(excitations, broadening="gaussian", sigma_ev=0.15,
                              range_ev=window, points=900)
        svg = spectra.spectrum_svg_text(view, width=820, height=300,
                                        title="UV-Vis 吸收光谱", theme="paper")
    except Exception:
        return ""
    peaks = view.get("peaks") or []
    if not peaks:
        return ""
    table = ('<table class="peaks"><thead><tr><th class="idx">#</th><th>激发能（eV）</th>'
             "<th>波长（nm）</th><th>强度</th><th>半高宽（eV）</th>"
             "<th>归属</th><th>纯度</th></tr></thead><tbody>%s</tbody></table>"
             % _peak_rows(peaks, "oscillator_strength"))
    method = str(data.get("td_method") or "TD-DFT").strip()
    total = data.get("nstates") or len(excitations)
    low, high = view["range_ev"]
    meta = ("高斯展宽 σ = 0.15 eV（半高宽 %.3f eV）· %s · %s 个激发态 · "
            "能量窗口 %.2f–%.2f eV · 曲线积分 %.4f（Σf = %.4f）"
            % (view["kernel_fwhm_ev"], method, int(total), low, high,
               view["integral"], view["total_strength"]))
    cap = ('<p class="figcap">UV-Vis 吸收光谱：实线为展宽曲线，虚线为各激发态的棒线，'
           "标记为峰位（归属取最大贡献态）。</p>")
    note = ('<p class="note">峰高受相邻峰尾部影响；不同 σ 的峰高不可直接比较，'
            "曲线积分才是总振子强度。CD 只在结果含旋转强度时给出。</p>")
    return _section("UV-Vis 光谱",
                    '<div class="figure">%s</div>%s%s%s' % (svg, cap, table, note))


def _cd_block(data):
    """有旋转强度才有 CD；缺一条就整段不出现（不强画零曲线）。"""
    excitations = data.get("excitations") or []
    if not excitations:
        return ""
    if not any(isinstance(item, dict) and item.get("rotatory_strength") is not None
               for item in excitations):
        return ""
    try:
        window = spectra.auto_range(excitations, padding_ev=1.0)
        view = spectra.cd(excitations, broadening="gaussian", sigma_ev=0.15,
                          range_ev=window, points=900)
        svg = spectra.spectrum_svg_text(view, width=820, height=300,
                                        title="CD 光谱", theme="paper")
    except Exception:
        return ""
    peaks = view.get("peaks") or []
    if not peaks:
        return ""
    rows = []
    ordered = sorted(peaks, key=lambda peak: abs(peak["intensity"]), reverse=True)[:10]
    for rank, peak in enumerate(ordered, 1):
        energy = peak.get("energy_ev")
        wavelength = peak.get("wavelength_nm")
        intensity = peak.get("intensity")
        width = peak.get("fwhm_ev")
        state = peak.get("assignment")
        rotatory = peak.get("rotatory_strength")
        rows.append(
            '<tr><td class="idx">%d</td><td>%s</td><td>%s</td><td>%s</td>'
            '<td>%s</td><td class="assign">%s</td><td>%s</td></tr>'
            % (rank,
               ("%.3f" % energy) if energy is not None else "—",
               ("%.1f" % wavelength) if wavelength is not None else "—",
               ("%+.4f" % intensity) if intensity is not None else "—",
               ("%.3f" % width) if width is not None else "—",
               ("S%d" % state) if state is not None else "—",
               ("%+.4f" % rotatory) if rotatory is not None else "—"))
    table = ('<table class="peaks"><thead><tr><th class="idx">#</th><th>激发能（eV）</th>'
             "<th>波长（nm）</th><th>强度（带符号）</th><th>半高宽（eV）</th>"
             "<th>归属</th><th>R（原始单位）</th></tr></thead><tbody>%s</tbody></table>"
             % "".join(rows))
    method = str(data.get("td_method") or "TD-DFT").strip()
    total = data.get("nstates") or len(excitations)
    low, high = view["range_ev"]
    meta = ("高斯展宽 σ = 0.15 eV（半高宽 %.3f eV）· %s · %s 个激发态 · "
            "能量窗口 %.2f–%.2f eV" % (view["kernel_fwhm_ev"], method, int(total), low, high))
    cap = ('<p class="figcap">CD 光谱：正/负峰对应旋转强度的符号，虚线为零基线，'
           "棒线为各激发态的旋转强度。</p>")
    note = ('<p class="note">只有结果里确实带 rotatory_strength 时才生成 CD；'
            "旋转强度缺失或非有限时不会输出零曲线。单位按结果文件原样展示。</p>")
    return _section("CD 光谱",
                    '<div class="figure">%s</div>%s%s%s' % (svg, cap, table, note))


def _alert_block(data):
    parts = []
    error = data.get("error")
    if error:
        code = error.get("code") or "ERROR"
        message = error.get("message") or ""
        detail = error.get("detail") or ""
        text = '<div class="note error"><b>错误 [%s]</b> %s' % (_esc(code), _esc(message))
        if detail:
            text += "<br>" + _esc(detail)
        parts.append(text + "</div>")
    warnings = data.get("warnings") or []
    if warnings:
        parts.append('<p class="note warn">共 %d 条提示：</p>' % len(warnings))
        parts.append('<ul class="warnlist">%s</ul>'
                     % "".join("<li>%s</li>" % _esc(str(item)) for item in warnings))
    if not parts:
        if data.get("state") in ("failed", "cancelled"):
            parts.append('<p class="note warn">作业没有成功完成，请核对原始日志。</p>')
        else:
            parts.append('<p class="note">本次计算没有报告错误或警告。</p>')
    return _section("提示与警告", "".join(parts))


def _foot_block(data, source, mol):
    left = "MolViz %s · 单文件离线报告（无外部依赖）" % _esc(__version__)
    if data is not None and data.get("state"):
        state = "结果状态：%s" % data["state"]
        if data.get("exit_code") is not None:
            code_label = "报告验收码" if data.get("report_status_only") else "退出码"
            state += "（%s %s）" % (code_label, data["exit_code"])
    else:
        mol_path = getattr(mol, "path", None) if mol is not None else None
        state = ("结构文件：%s" % _esc(os.path.normpath(mol_path)) if mol_path
                 else "结构几何：不可用")
    return ('<footer class="foot"><span>%s</span><span>%s</span></footer>'
            % (left, _esc(source) if (data is not None and source) else state))


# ------------------------------------------------------------------ 小工具
def _section(title, inner):
    return '<section class="sec"><h2>%s</h2>%s</section>' % (_esc(title), inner)


def _kv(rows):
    out = ['<table class="kv"><tbody>']
    for key, value in rows:
        out.append("<tr><th>%s</th><td>%s</td></tr>" % (_esc(key), value))
    out.append("</tbody></table>")
    return "".join(out)


def _badge(kind, text):
    return '<span class="badge %s">%s</span>' % (kind, _esc(text))


def _esc(value):
    return html.escape("" if value is None else str(value))


def _num(value):
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number != number or number in (float("inf"), float("-inf")):
        return None
    return number


def _int(value):
    if isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _numbers(values):
    out = []
    for value in values or []:
        number = _num(value)
        if number is not None:
            out.append(number)
    return out


def _formula(mol):
    try:
        return str(mol.formula())
    except Exception:
        return ""


def _fmt(value, digits=2):
    number = _num(value)
    if number is None:
        return "—"
    return "{:,.{digits}f}".format(number, digits=digits)


def _dimension(value, name):
    try:
        number = int(value)
    except (TypeError, ValueError):
        raise ValueError("%s 必须是整数像素" % name)
    if number < 80:
        raise ValueError("%s 至少 80 像素" % name)
    return number


_THERMO_KEYS = {
    "zpe": ("zpe_hartree", "zpe", "zero_point", "zpve"),
    "e_zpve": ("e_zpve", "e_zpe", "e_plus_zpe"),
    "h": ("h_298", "h_298_15", "enthalpy", "h"),
    "g": ("g_298", "g_298_15", "free_energy", "e_thermal_free", "e_free", "g"),
    "s": ("s_cal_mol_k", "s", "entropy"),
    "t": ("temperature", "t"),
    "p": ("pressure_pa", "pressure", "p_pa"),
}


def _thermo_view(thermo):
    view = {"invalid_conditions": [], "unrecorded_conditions": [], "invalid_scalars": []}
    condition_names = {"t": "温度", "p": "压力"}
    scalar_names = {"zpe": "ZPE", "e_zpve": "E + ZPE", "h": "H", "g": "G", "s": "S"}
    for key, names in _THERMO_KEYS.items():
        value = None
        for name in names:
            if key in condition_names:
                if name not in thermo:
                    continue
                # Null is meaningful optional metadata, not an impossible value.
                if thermo[name] is None:
                    view["unrecorded_conditions"].append(condition_names[key])
                    break
                # An explicitly malformed field must not be hidden by an alias.
                try:
                    value = _num(thermo[name])
                except OverflowError:
                    value = None
                if value is None or value <= 0:
                    view["invalid_conditions"].append(condition_names[key])
                    value = None
                break
            if name not in thermo:
                continue
            # Explicit null is an optional, unrecorded quantity. Neither null nor
            # a malformed value may be replaced with a different alias.
            if thermo[name] is not None:
                try:
                    value = _num(thermo[name])
                except OverflowError:
                    value = None
                if value is None:
                    view["invalid_scalars"].append(scalar_names[key])
            break
        view[key] = value
    return view
