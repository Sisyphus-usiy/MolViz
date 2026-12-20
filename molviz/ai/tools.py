# -*- coding: utf-8 -*-
"""AI 可调用的工具集合。

每个工具是一个字典：{"schema": {...}, "func": callable, "needs_confirm": bool}。
所有工具都返回 dict（ok + 结果，或 ok=False + error），异常不会抛给模型。
"""

from __future__ import annotations

import hashlib
import inspect
import json
import math
import os
import time

from .. import inputgen, parsers, raster, render
from ..camera import Camera
from ..gout import parse as parse_gout

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# 提交后轮询间隔、超时取消后的收尾等待、取结果的等待（秒）。三者都很短，
# 保证 run_job 最迟在 timeout_s + 2s 内返回，不会把界面卡死。
_POLL_S = 0.05
_CANCEL_GRACE_S = 1.0
_RESULT_GRACE_S = 1.0
_TERMINAL_STATES = frozenset(("done", "failed", "cancelled"))


def _real(text):
    """~ 展开 + 绝对化 + 解析符号链接，返回真实绝对路径。"""
    return os.path.realpath(os.path.abspath(os.path.expanduser(str(text))))


def _norm(text):
    """路径比较用：realpath 之后再 normcase（Windows 大小写不敏感）。"""
    return os.path.normcase(_real(text))


class ToolError(RuntimeError):
    """工具层面的可预期错误（路径不对、参数不对等），直接回给模型。"""


def _jsonable(value, depth=0):
    if depth > 8:
        return str(value)
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, dict):
        return {str(k): _jsonable(v, depth + 1) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_jsonable(v, depth + 1) for v in value]
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:  # noqa: BLE001
            pass
    return str(value)


def _schema(name, description, properties=None, required=None):
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties or {},
                "required": list(required or []),
            },
        },
    }


def _prop(kind, description, **extra):
    prop = {"type": kind, "description": description}
    prop.update(extra)
    return prop


def _table_keys(table):
    """兼容 inputgen 的几种表：dict、[(键, 说明), ...]、[(键, 片段, 说明), ...]、[str, ...]。"""
    if isinstance(table, dict):
        return [str(key) for key in table]
    keys = []
    for item in table or []:
        if isinstance(item, (tuple, list)):
            if item:
                keys.append(str(item[0]))
        elif item is not None:
            keys.append(str(item))
    return keys


def _pick(value, table, label):
    keys = _table_keys(table)
    text = str(value or "").strip()
    for key in keys:
        if key == text:
            return key
    low = text.lower()
    for key in keys:
        if key.lower() == low:
            return key
    raise ToolError("不支持的%s：%s（可用：%s）"
                    % (label, text or "（空）", "、".join(keys)))


class ToolBox:
    """把 MolViz 的能力包装成 LLM 可调用的工具。

    app 可以是 molviz.app.App，也可以为 None（自测/无界面时用）。
    on_open(path) 用于把结构装进当前 App，由界面层负责回到主线程执行。
    """

    def __init__(self, app=None, workspace=None, jobs_root=None,
                 on_open=None, registry_factory=None):
        self.app = app
        self.workspace = os.path.abspath(workspace or PROJECT_ROOT)
        if jobs_root:
            root = os.path.expanduser(str(jobs_root))
            if not os.path.isabs(root):
                root = os.path.join(self.workspace, root)
            self.jobs_root = os.path.abspath(root)
        else:
            self.jobs_root = os.path.join(self.workspace, "molviz_jobs")
        self.on_open = on_open
        self.registry_factory = registry_factory
        self.mol = None
        self.last_input_text = ""
        self.last_input_route = ""
        self._workspace_norm = _norm(self.workspace)
        self._forbidden = self._forbidden_roots()
        self._preview_bind = {}
        self._tools = {}
        self._register_all()

    # ------------------------------------------------------------ 路径安全
    @staticmethod
    def _forbidden_roots():
        roots = []
        windir = os.environ.get("WINDIR") or os.environ.get("SystemRoot") or r"C:\Windows"
        roots.append(windir)
        for var in ("ProgramFiles", "ProgramFiles(x86)", "ProgramData"):
            val = os.environ.get(var)
            if val:
                roots.append(val)
        home = os.path.expanduser("~")
        roots.extend([
            os.path.join(home, ".dsh"),
            os.path.join(home, ".ssh"),
            os.path.join(home, ".molviz"),
        ])
        out = []
        for root in roots:
            try:
                out.append(_norm(root))
            except Exception:  # noqa: BLE001
                continue
        return [r for r in out if r]

    def _reject_sensitive(self, full):
        # 先 realpath 再比：符号链接、".."、8.3 短名都不能绕过。
        norm = _norm(full)
        for root in self._forbidden:
            if norm == root or norm.startswith(root + os.sep):
                raise ToolError("拒绝访问系统/敏感目录：%s" % full)

    def _in_workspace(self, full):
        norm = _norm(full)
        return (norm == self._workspace_norm
                or norm.startswith(self._workspace_norm + os.sep))

    def _check_read(self, path):
        text = str(path or "").strip()
        if not text:
            raise ToolError("路径不能为空")
        full = _real(text)
        self._reject_sensitive(full)
        if not os.path.isfile(full):
            raise ToolError("文件不存在：%s" % full)
        return full

    def _check_write(self, path, within_workspace=False):
        text = str(path or "").strip()
        if not text:
            raise ToolError("路径不能为空")
        full = _real(text)
        self._reject_sensitive(full)
        if within_workspace and not self._in_workspace(full):
            raise ToolError("只允许在工作区内写：%s（工作区：%s）"
                            % (full, self.workspace))
        parent = os.path.dirname(full)
        if not os.path.isdir(parent):
            raise ToolError("目录不存在：%s" % parent)
        if os.path.isdir(full):
            raise ToolError("目标是目录，不能当文件写：%s" % full)
        return full

    def _check_dir(self, path, within_workspace=True):
        """校验一个必须已存在的目录（hess 缓存目录用，工具不代建）。"""
        text = str(path or "").strip()
        if not text:
            raise ToolError("路径不能为空")
        full = _real(text)
        self._reject_sensitive(full)
        if within_workspace and not self._in_workspace(full):
            raise ToolError("目录必须位于工作区内：%s（工作区：%s）"
                            % (full, self.workspace))
        if not os.path.isdir(full):
            raise ToolError("目录不存在：%s（请先创建，工具不会代建）" % full)
        return full

    # ------------------------------------------------------------ 工具表
    def _register(self, name, description, properties, required, func,
                  needs_confirm=False):
        self._tools[name] = {
            "schema": _schema(name, description, properties, required),
            "func": func,
            "needs_confirm": bool(needs_confirm),
        }

    def _register_all(self):
        task_keys = list(inputgen.TASKS)
        method_keys = list(inputgen.METHODS)
        basis_keys = list(inputgen.BASES)
        solvent_keys = list(inputgen.SOLVENTS)
        switch_keys = list(inputgen.SWITCHES)

        self._register(
            "open_structure",
            "打开一个分子结构文件（.gjf/.com/.xyz/.pdb/.mol/.sdf），同时装进 MolViz 界面。"
            "返回原子数、分子式、电荷、route 等摘要。需要先打开结构才能做后面的事。",
            {"path": _prop("string", "结构文件的完整路径")},
            ["path"],
            self.open_structure,
        )
        self._register(
            "structure_summary",
            "读取当前已打开结构的概要：文件、分子式、原子/键数、电荷自旋、前 12 个原子的坐标。",
            {},
            [],
            self.structure_summary,
        )
        self._register(
            "generate_input",
            "按当前结构生成 Gaussian 输入文本（%chk/%Mem/%NProcShared + route + 标题 + 电荷自旋 + 坐标）。"
            "只生成不落盘；需要保存时把返回的 text 交给 save_input，或直接调用 save_input 写默认文本。",
            {
                "task": _prop("string", "计算类型：opt 几何优化、freq 频率、optfreq 优化+频率、sp 单点、td 激发态",
                              enum=task_keys),
                "method": _prop("string", "方法/泛函", enum=method_keys),
                "basis": _prop("string", "基组", enum=basis_keys),
                "solvent": _prop("string", "溶剂（空字符串表示气相）", enum=solvent_keys),
                "switches": _prop("array", "附加关键字开关",
                                  items={"type": "string", "enum": switch_keys}),
                "extra": _prop("string", "额外 route 关键字（自由文本）"),
            },
            [],
            self.generate_input,
        )
        self._register(
            "save_input",
            "把生成好的 Gaussian 输入写到文件。text 省略时写入最近一次 generate_input 的结果。"
            "会覆盖同名文件，调用前会请用户确认。",
            {
                "path": _prop("string", "目标 .gjf/.com 文件路径"),
                "text": _prop("string", "要写入的内容；省略则用最近一次 generate_input 的文本"),
            },
            ["path"],
            self.save_input,
            needs_confirm=True,
        )
        self._register(
            "render_png",
            "把当前结构渲染成 PNG 图片（球棍/棍状/空间填充）。path 省略时写到结构文件同目录的 <名字>_ai.png。",
            {
                "path": _prop("string", "输出 PNG 路径；省略则自动命名"),
                "style": _prop("string", "样式", enum=["ball", "stick", "space"]),
                "width": _prop("integer", "图片宽度（像素，200~2400）"),
                "height": _prop("integer", "图片高度（像素，200~2400）"),
            },
            [],
            self.render_png,
        )
        self._register(
            "parse_output",
            "解析 Gaussian 输出文件（.out/.log）：能量、优化步数、频率、虚频、是否正常结束、报错摘要。",
            {"path": _prop("string", "Gaussian 输出文件路径")},
            ["path"],
            self.parse_output,
        )
        self._register(
            "list_jobs",
            "列出计算任务目录里的任务（读 status.json），按更新时间倒序，最多 25 条。",
            {"root": _prop("string", "任务根目录；省略用默认 molviz_jobs")},
            [],
            self.list_jobs,
        )
        self._register(
            "job_status",
            "查看某个任务的详细状态（status.json + result.json 摘要）。",
            {
                "job_id": _prop("string", "任务 id（任务目录名）"),
                "root": _prop("string", "任务根目录；省略用默认 molviz_jobs"),
            },
            ["job_id"],
            self.job_status,
        )
        self._register(
            "run_job",
            "提交一个计算任务并等待结果。task_json 可以是 task.json 的路径，也可以是任务 JSON 文本。"
            "会真正跑计算（g09/PySCF），调用前会请用户确认。",
            {
                "task_json": _prop("string", "task.json 路径或任务 JSON 文本"),
                "engine": _prop("string", "覆盖任务里的引擎名，如 g09 / pyscf / mock"),
            },
            ["task_json"],
            self.run_job,
            needs_confirm=True,
        )
        self._register(
            "write_text",
            "在工作区内写一个文本文件（脚本、说明、数据等）。只允许在工作区写，调用前会请用户确认。",
            {
                "path": _prop("string", "目标文件路径（必须在工作区内）"),
                "text": _prop("string", "文件内容"),
            },
            ["path", "text"],
            self.write_text,
            needs_confirm=True,
        )

    # ------------------------------------------------------------ 对外接口
    def schemas(self):
        return [item["schema"] for item in self._tools.values()]

    def names(self):
        return list(self._tools)

    def needs_confirm(self, name):
        item = self._tools.get(str(name or ""))
        return bool(item and item["needs_confirm"])

    @staticmethod
    def _unknown_args(func, args):
        try:
            allowed = set(inspect.signature(func).parameters)
        except (TypeError, ValueError):
            return []
        return sorted(set(args) - allowed)

    @staticmethod
    def _preview_key(args):
        try:
            blob = json.dumps({"task_json": args.get("task_json", ""),
                               "engine": args.get("engine", "")},
                              sort_keys=True, ensure_ascii=False, default=str)
        except Exception:  # noqa: BLE001
            blob = repr(args)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def preview(self, name, args=None):
        """确认框打开前的只读预检（不提交作业、不写文件）。

        run_job 会先走一遍提交前的全部规则（路径授权、Task.load、结构解析、
        timeout、hess 目录），再把解析后的摘要交给确认框；预检失败时调用方
        必须放弃执行，不能弹出“批准后再失败”的确认。run_job 的每次提交都
        要求存在对应的预览绑定，且绑定单次使用；没有 preview 的 ToolBox.call
        会被拒绝。返回
        {"ok": True, "text": <摘要>, "summary": {...}, "fingerprint": ...}，
        或 {"ok": False, "error": ...}。其它工具不做预检，text 为空串。
        """
        tool = str(name or "").strip()
        item = self._tools.get(tool)
        if item is None:
            return {"ok": False, "error": "未知工具：%s" % (tool or "（空）")}
        if args is None:
            args = {}
        if not isinstance(args, dict):
            return {"ok": False, "error": "工具参数必须是 JSON 对象"}
        unknown = self._unknown_args(item["func"], args)
        if unknown:
            return {"ok": False,
                    "error": "不认识的参数：%s" % ", ".join(unknown)}
        if tool != "run_job":
            return {"ok": True, "text": "", "summary": {}}
        try:
            ctx = self._resolve_run_task(args.get("task_json", ""),
                                         args.get("engine", ""))
        except ToolError as exc:
            return {"ok": False, "error": str(exc)}
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "error": "%s: %s" % (type(exc).__name__, exc)}
        key = self._preview_key(args)
        if len(self._preview_bind) >= 32:
            self._preview_bind.pop(next(iter(self._preview_bind)), None)
        self._preview_bind[key] = ctx["fingerprint"]
        return {"ok": True, "text": ctx["summary_text"],
                "summary": ctx["summary"],
                "fingerprint": ctx["fingerprint"]}

    def call(self, name, args=None):
        """执行工具。run_job 要求先 preview（见 _check_preview_binding），
        这个入口不能绕过预览与提交前授权。"""
        item = self._tools.get(str(name or ""))
        if item is None:
            return {"ok": False, "error": "未知工具：%s" % (name or "（空）")}
        if args is None:
            args = {}
        if not isinstance(args, dict):
            return {"ok": False, "error": "工具参数必须是 JSON 对象"}
        func = item["func"]
        try:
            allowed = set(inspect.signature(func).parameters)
        except (TypeError, ValueError):
            allowed = set(args)
        unknown = sorted(set(args) - allowed)
        if unknown:
            return {"ok": False,
                    "error": "不认识的参数：%s（可用：%s）"
                             % (", ".join(unknown), ", ".join(sorted(allowed)))}
        try:
            result = func(**args)
        except ToolError as exc:
            return {"ok": False, "error": str(exc)}
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "error": "%s: %s" % (type(exc).__name__, exc)}
        if result is None:
            result = {"ok": True}
        elif not isinstance(result, dict):
            result = {"ok": True, "result": result}
        result.setdefault("ok", True)
        return _jsonable(result)

    # ------------------------------------------------------------ 内部工具
    def _mol(self):
        app = self.app
        current = getattr(app, "mol", None) if app is not None else None
        return current or self.mol

    def _require_mol(self):
        mol = self._mol()
        if mol is None:
            raise ToolError("还没有打开任何结构文件，请先调用 open_structure")
        return mol

    def _jobs_root(self, root=None):
        if not root:
            return self.jobs_root
        text = os.path.expanduser(str(root))
        if not os.path.isabs(text):
            text = os.path.join(self.workspace, text)
        return os.path.abspath(text)

    # ------------------------------------------------------------ 各工具实现
    def open_structure(self, path=""):
        full = self._check_read(path)
        mol = parsers.read(full)
        self.mol = mol
        opened = False
        if self.on_open is not None:
            try:
                opened = bool(self.on_open(full))
            except Exception:  # noqa: BLE001
                opened = False
        try:
            counts = mol.counts()
        except Exception:  # noqa: BLE001
            counts = {}
        return {
            "ok": True,
            "path": full,
            "formula": mol.formula(),
            "atoms": mol.n_atoms(),
            "bonds": len(mol.bonds or []),
            "charge": mol.charge,
            "mult": mol.mult,
            "title": mol.title or "",
            "route": mol.route or "",
            "fmt": mol.fmt or "",
            "counts": counts,
            "opened_in_app": opened,
        }

    def structure_summary(self):
        mol = self._require_mol()
        preview = []
        for index, atom in enumerate(list(mol.atoms)[:12]):
            xyz = list(getattr(atom, "xyz", (0.0, 0.0, 0.0)))
            preview.append({
                "index": index + 1,
                "sym": atom.sym,
                "xyz": [round(float(v), 4) for v in xyz[:3]],
            })
        try:
            counts = mol.counts()
        except Exception:  # noqa: BLE001
            counts = {}
        return {
            "ok": True,
            "path": getattr(mol, "path", "") or "",
            "formula": mol.formula(),
            "atoms": mol.n_atoms(),
            "bonds": len(mol.bonds or []),
            "charge": mol.charge,
            "mult": mol.mult,
            "title": mol.title or "",
            "route": mol.route or "",
            "fmt": mol.fmt or "",
            "counts": counts,
            "atoms_preview": preview,
            "truncated": mol.n_atoms() > len(preview),
        }

    def generate_input(self, task="optfreq", method="B3LYP", basis="6-31G(d)",
                       solvent="", switches=None, extra=""):
        mol = self._require_mol()
        task = _pick(task or "optfreq", inputgen.TASKS, "计算类型")
        method = _pick(method or "B3LYP", inputgen.METHODS, "方法")
        basis = _pick(basis or "6-31G(d)", inputgen.BASES, "基组")
        solvent = str(solvent or "").strip()
        if solvent:
            solvent = _pick(solvent, inputgen.SOLVENTS, "溶剂")
        elif "" not in _table_keys(inputgen.SOLVENTS):
            raise ToolError("当前 inputgen 不支持气相（空溶剂）")

        if isinstance(switches, str):
            switches = [s for s in switches.replace(",", " ").split() if s]
        picked = []
        for item in switches or []:
            picked.append(_pick(item, inputgen.SWITCHES, "关键字开关"))
        extra = str(extra or "").strip()

        route = inputgen.build_route(task=task, method=method, basis=basis,
                                     solvent=solvent, switches=picked, extra=extra)
        text = inputgen.compose_gjf(mol, route)
        self.last_input_text = text
        self.last_input_route = route
        return {
            "ok": True,
            "route": route,
            "task": task,
            "method": method,
            "basis": basis,
            "solvent": solvent,
            "switches": picked,
            "lines": text.count("\n") + (0 if text.endswith("\n") else 1),
            "chars": len(text),
            "text": text,
        }

    def save_input(self, path="", text=""):
        full = self._check_write(path)
        data = text if isinstance(text, str) and text.strip() else self.last_input_text
        if not isinstance(data, str) or not data.strip():
            raise ToolError("没有可写入的内容：先调用 generate_input，或把内容放进 text")
        if not data.endswith("\n"):
            data += "\n"
        with open(full, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(data)
        return {
            "ok": True,
            "path": full,
            "bytes": len(data.encode("utf-8")),
            "lines": data.count("\n"),
        }

    def render_png(self, path="", style="ball", width=900, height=700):
        mol = self._require_mol()
        style_text = str(style or "ball").strip().lower()
        styles = {
            "ball": render.STYLE_BALL,
            "ballstick": render.STYLE_BALL,
            "stick": render.STYLE_STICK,
            "space": render.STYLE_SPACE,
            "spacefill": render.STYLE_SPACE,
        }
        if style_text not in styles:
            raise ToolError("不支持的样式：%s（可用：ball、stick、space）" % style_text)
        try:
            width = int(width)
            height = int(height)
        except (TypeError, ValueError):
            raise ToolError("width / height 必须是整数") from None
        if not (200 <= width <= 2400 and 200 <= height <= 2400):
            raise ToolError("width / height 需要在 200~2400 之间")

        target = str(path or "").strip()
        if not target:
            source = getattr(mol, "path", "") or ""
            base = os.path.splitext(os.path.basename(source))[0] if source else "molviz"
            folder = os.path.dirname(source) if source else self.workspace
            target = os.path.join(folder, base + "_ai.png")
        full = self._check_write(target)

        camera = Camera()
        camera.fit(mol)
        try:
            hbonds = mol.hbonds()
        except Exception:  # noqa: BLE001
            hbonds = []
        ops, _meta = render.build(mol, camera, width, height,
                                  style=styles[style_text], show_labels=False,
                                  selection=(), show_cell=False, hbonds=hbonds,
                                  quality=1.0)
        image = raster.render_ops(ops, width, height, ss=3)
        raster.write_png(full, image)
        return {
            "ok": True,
            "path": full,
            "style": styles[style_text],
            "width": width,
            "height": height,
            "bytes": os.path.getsize(full),
        }

    def parse_output(self, path=""):
        full = self._check_read(path)
        info = parse_gout(full)
        if not isinstance(info, dict):
            raise ToolError("解析失败：%s" % full)
        frequencies = [float(v) for v in (info.get("frequencies") or [])]
        return {
            "ok": True,
            "file": info.get("file") or full,
            "version": info.get("version") or "",
            "route": info.get("route") or "",
            "normal_termination": bool(info.get("normal_termination")),
            "gaussian_ok": bool(info.get("ok")),
            "error": info.get("error") or "",
            "problems": list(info.get("problems") or [])[:5],
            "scf_done": bool(info.get("scf_done")),
            "energy": info.get("energy"),
            "energy_label": info.get("energy_label") or "",
            "mp2_energy": info.get("mp2_energy"),
            "opt_steps": info.get("opt_steps"),
            "optimization_completed": bool(info.get("optimization_completed")),
            "stationary_point": bool(info.get("stationary_point")),
            "converged": bool(info.get("converged")),
            "n_frequencies": len(frequencies),
            "frequencies": [round(v, 2) for v in frequencies[:12]],
            "imaginary": info.get("imaginary"),
            "zero_point": info.get("zero_point"),
            "e_zpve": info.get("e_zpve"),
            "e_thermal_free": info.get("e_thermal_free"),
            "cpu_time": info.get("cpu_time"),
            "n_scf_cycles": info.get("n_scf_cycles"),
            "requested": list(info.get("requested") or [])[:8],
        }

    def list_jobs(self, root=""):
        base = self._jobs_root(root)
        jobs = []
        if os.path.isdir(base):
            for name in sorted(os.listdir(base)):
                folder = os.path.join(base, name)
                status_path = os.path.join(folder, "status.json")
                if not os.path.isfile(status_path):
                    continue
                try:
                    from ..engine import protocol
                    status = protocol.Status.load(status_path).to_dict()
                except Exception:  # noqa: BLE001
                    continue
                entry = {"job_id": status.get("job_id") or name}
                for key in ("state", "phase", "progress", "message",
                            "updated_at", "engine", "error"):
                    entry[key] = status.get(key)
                entry["dir"] = folder
                task_path = os.path.join(folder, "task.json")
                if os.path.isfile(task_path):
                    try:
                        from ..engine import protocol
                        task = protocol.Task.load(task_path)
                        entry["job_type"] = task.job_type
                        entry["method"] = task.method
                        entry["basis"] = task.basis
                        entry["molecule"] = os.path.basename(
                            getattr(task.molecule, "source_file", "") or "")
                    except Exception:  # noqa: BLE001
                        pass
                jobs.append(entry)
        jobs.sort(key=lambda item: str(item.get("updated_at") or ""), reverse=True)
        return {
            "ok": True,
            "root": base,
            "count": len(jobs),
            "jobs": jobs[:25],
            "truncated": len(jobs) > 25,
        }

    def job_status(self, job_id="", root=""):
        name = str(job_id or "").strip()
        if not name or name in (".", "..") or "/" in name or "\\" in name:
            raise ToolError("job_id 不合法：%s" % job_id)
        base = self._jobs_root(root)
        folder = os.path.join(base, name)
        status_path = os.path.join(folder, "status.json")
        if not os.path.isfile(status_path):
            raise ToolError("找不到任务 %s（目录：%s）" % (name, folder))
        from ..engine import protocol
        status = protocol.Status.load(status_path).to_dict()
        out = {"ok": True, "job_id": name, "dir": folder}
        for key in ("state", "phase", "progress", "message", "updated_at",
                    "engine", "error"):
            out[key] = status.get(key)
        result_path = os.path.join(folder, "result.json")
        out["has_result"] = False
        if os.path.isfile(result_path):
            try:
                with open(result_path, "r", encoding="utf-8-sig") as fh:
                    data = json.load(fh)
                out["has_result"] = True
                out["result"] = {
                    key: data.get(key)
                    for key in ("job_id", "engine", "state", "energy",
                                "energy_unit", "converged", "opt_steps",
                                "imaginary", "error", "log_path", "exit_code")
                }
            except Exception as exc:  # noqa: BLE001
                out["result_error"] = "读取 result.json 失败：%s" % exc
        return out

    def run_job(self, task_json="", engine=""):
        """提交一个计算任务并等待终态，ok 由计算状态导出，不再固定为真。

        调用前必须先 preview（Agent._run_tool 会自动完成）：没有预览绑定的
        提交会被拒绝，不能借 ToolBox.call 绕过解析与授权。

        成功口径：state == "done" 且 result.ok 为真且 error 为空、converged
        不是 False 时 ok 才为 True（status="success"）。失败 / 取消 / 未收敛
        一律 ok=False，但仍然返回 submitted=True 和 job_id / state /
        exit_code / error / converged / dir，让调用方能区分“没提交”和“提交了
        但没成功”。超时由本层兜底：到 timeout_s 先 cancel，再最多等
        _CANCEL_GRACE_S 秒收尾，最迟 timeout_s + 2 秒内一定返回。
        """
        ctx = self._resolve_run_task(task_json, engine)
        self._check_preview_binding(task_json, engine, ctx)
        task = ctx["task"]
        timeout_s = ctx["timeout_s"]
        factory = self.registry_factory
        if factory is None:
            from ..engine.registry import new_registry
            factory = new_registry
        try:
            registry = factory(self.jobs_root)
        except Exception as exc:  # noqa: BLE001
            raise ToolError("初始化计算引擎失败：%s" % exc) from None
        try:
            engines = list(registry.engine_names())
        except Exception:  # noqa: BLE001
            engines = []
        if engines and task.engine not in engines:
            raise ToolError("没有这个引擎：%s（可用：%s）"
                            % (task.engine, "、".join(engines)))
        try:
            status = registry.submit(task, wait=False)
        except Exception as exc:  # noqa: BLE001
            raise ToolError("任务提交失败：%s" % exc) from None
        job_id = str(getattr(status, "job_id", None) or task.id)
        state = str(getattr(status, "state", "") or "")
        data = {}
        timed_out = False
        load_error = ""
        deadline = time.monotonic() + float(timeout_s)
        while state not in _TERMINAL_STATES:
            if time.monotonic() >= deadline:
                timed_out = True
                try:
                    registry.cancel(job_id)
                except Exception:  # noqa: BLE001
                    pass
                state = self._await_cancel(registry, job_id, _CANCEL_GRACE_S,
                                           state)
                break
            time.sleep(_POLL_S)
            state = self._state_of(registry, job_id, state)
        try:
            result = registry.wait(job_id, timeout=_RESULT_GRACE_S)
        except Exception as exc:  # noqa: BLE001
            result = None
            load_error = str(exc)
        if result is not None:
            try:
                if hasattr(result, "to_dict"):
                    data = result.to_dict()
                else:
                    data = dict(result)
            except Exception as exc:  # noqa: BLE001
                data = {}
                load_error = str(exc)
        if data.get("state"):
            state = str(data.get("state"))
        if not state:
            state = self._state_of(registry, job_id, "")
        error_text, error_code, error_detail = self._split_error(
            data.get("error"))
        if not error_text and load_error and not timed_out:
            error_text = load_error
        converged = data.get("converged")
        if timed_out and state not in ("done", "cancelled"):
            state = "cancelled"
        if timed_out and state != "done":
            # 本层超时是根因；引擎自己回报的取消信息保留在后面，便于排查。
            prefix = ("等待超过 timeout_s=%s 秒，已请求取消（E_TIMEOUT）"
                      % self._fmt_seconds(timeout_s))
            error_text = prefix if not error_text else prefix + "；" + error_text
            error_code = "E_TIMEOUT"
        ok = (state == "done" and bool(data.get("ok"))
              and not error_text and converged is not False)
        if ok:
            status_name = "success"
        elif state == "cancelled":
            status_name = "cancelled"
        elif state == "done":
            status_name = "nonconverged" if converged is False else "failed"
        else:
            status_name = "failed"
        if status_name == "nonconverged" and not error_text:
            error_text = "计算已结束但未收敛（converged=false）"
        return {
            "ok": bool(ok),
            "submitted": True,
            "status": status_name,
            "job_id": job_id,
            "engine": data.get("engine") or task.engine,
            "state": state,
            "timed_out": bool(timed_out),
            "timeout_s": float(timeout_s),
            "energy": data.get("energy"),
            "energy_unit": data.get("energy_unit"),
            "converged": converged,
            "opt_steps": data.get("opt_steps"),
            "frequencies": list(data.get("frequencies") or [])[:12],
            "imaginary": data.get("imaginary"),
            "error": error_text,
            "error_code": error_code,
            "error_detail": error_detail,
            "log_path": data.get("log_path"),
            "exit_code": data.get("exit_code"),
            "dir": os.path.join(self.jobs_root, job_id),
            "source": ctx["source"],
            "source_file": ctx["source_file"],
            "atoms": ctx["atoms"],
        }

    # ------------------------------------------------------------ 任务解析
    def _resolve_run_task(self, task_json, engine=""):
        """把 task_json（文件路径或内联 JSON）解析成已授权、已校验的任务。

        返回 ctx：task / timeout_s / source / task_path / source_file / atoms /
        hess_dir / fingerprint / summary / summary_text。不提交作业；任何一项
        检查失败都抛 ToolError，调用方不得再提交。
        """
        text = str(task_json or "").strip()
        if not text:
            raise ToolError("task_json 不能为空")
        from ..engine import protocol
        task_path = ""
        raw = None
        if text.startswith("{"):
            try:
                raw = json.loads(text)
            except Exception as exc:  # noqa: BLE001
                raise ToolError("task_json 不是合法 JSON：%s" % exc) from None
            if not isinstance(raw, dict):
                raise ToolError("task_json 必须是 JSON 对象")
        else:
            candidate = os.path.abspath(os.path.expanduser(text))
            task_path = self._check_read(candidate)
            try:
                with open(task_path, "r", encoding="utf-8-sig") as fh:
                    raw = json.load(fh)
            except Exception as exc:  # noqa: BLE001
                raise ToolError("读取任务文件失败：%s（%s）"
                                % (exc, task_path)) from None
            if not isinstance(raw, dict):
                raise ToolError("任务文件必须是 JSON 对象：%s" % task_path)
        where = task_path or "内联 JSON"
        timeout_s = self._raw_timeout(raw, where)
        try:
            if task_path:
                task = protocol.Task.load(task_path)
            else:
                task = protocol.Task.from_dict(raw, strict=True)
        except Exception as exc:  # noqa: BLE001
            raise ToolError("任务不合法（E_USAGE）：%s（%s）"
                            % (exc, where)) from None
        if engine:
            task.engine = str(engine).strip()
        try:
            task.check()
        except Exception as exc:  # noqa: BLE001
            raise ToolError("任务校验未通过（E_USAGE）：%s（%s）"
                            % (exc, where)) from None
        if timeout_s is None:
            timeout_s = self._check_timeout(
                getattr(task.resources, "timeout_s", None), where)
        task.resources.timeout_s = float(timeout_s)
        molecule = task.molecule
        source_file = str(getattr(molecule, "source_file", "") or "").strip()
        if source_file and task_path:
            expanded = os.path.expanduser(source_file)
            if not os.path.isabs(expanded):
                # 任务文件是一份“文档”：相对结构文件按任务文件所在目录解析，
                # 不依赖进程 cwd；内联 JSON 没有锚点，仍按 cwd（见 P1-5 报告）。
                molecule.source_file = os.path.join(
                    os.path.dirname(task_path), expanded)
                source_file = molecule.source_file
        atoms = 0
        if source_file:
            source_file = self._check_read(source_file)
            molecule.source_file = source_file
            try:
                resolved = molecule.resolve()
            except Exception as exc:  # noqa: BLE001
                raise ToolError("结构文件解析失败（E_INPUT）：%s（%s）"
                                % (exc, source_file)) from None
            atoms = self._count_atoms(resolved)
        else:
            atoms = len(getattr(molecule, "atoms", None) or [])
        options = dict(getattr(task, "options", None) or {})
        hess_raw = str(options.get("hess_cache_dir") or "").strip()
        hess_dir = ""
        if hess_raw:
            hess_dir = self._check_dir(hess_raw, within_workspace=True)
            options["hess_cache_dir"] = hess_dir
            task.options = options
        job_type = str(getattr(task, "job_type", "") or "")
        method = str(getattr(task, "method", "") or "")
        basis = str(getattr(task, "basis", "") or "")
        route = "/".join(part for part in (method, basis) if part) or "（默认）"
        if source_file:
            molecule_line = "%d 个原子，来源 %s" % (atoms, source_file)
        else:
            molecule_line = "内联坐标 %d 个原子" % atoms
        lines = [
            "任务：%s" % (getattr(task, "id", "") or "（无 id）"),
            "引擎：%s" % (task.engine or "（未指定）"),
            "类型：%s（%s）" % (job_type or "（未指定）", route),
            "分子：%s" % molecule_line,
            "电荷/自旋：%s / %s" % (getattr(molecule, "charge", None),
                                   getattr(molecule, "mult", None)),
            "资源：nproc=%s，内存=%s MB，超时=%s 秒"
            % (getattr(task.resources, "nproc", None),
               getattr(task.resources, "memory_mb", None),
               self._fmt_seconds(timeout_s)),
        ]
        if hess_dir:
            lines.append("Hess 缓存：写入 %s" % hess_dir)
        if task_path:
            lines.append("任务文件：%s" % task_path)
        summary = {
            "task_id": str(getattr(task, "id", "") or ""),
            "engine": str(task.engine or ""),
            "job_type": job_type,
            "method": method,
            "basis": basis,
            "atoms": int(atoms),
            "source": "file" if task_path else "inline",
            "task_path": task_path,
            "source_file": source_file,
            "charge": getattr(molecule, "charge", None),
            "mult": getattr(molecule, "mult", None),
            "nproc": getattr(task.resources, "nproc", None),
            "memory_mb": getattr(task.resources, "memory_mb", None),
            "timeout_s": float(timeout_s),
            "hess_cache_dir": hess_dir,
        }
        stamps = []
        if task_path:
            stamps.append(self._file_stamp(task_path))
        if source_file:
            stamps.append(self._file_stamp(source_file))
        try:
            doc = task.to_dict()
        except Exception:  # noqa: BLE001
            doc = {}
        blob = json.dumps([doc, stamps], sort_keys=True, ensure_ascii=False,
                          default=str)
        return {
            "task": task,
            "timeout_s": float(timeout_s),
            "source": "file" if task_path else "inline",
            "task_path": task_path,
            "source_file": source_file,
            "atoms": int(atoms),
            "hess_dir": hess_dir,
            "fingerprint": hashlib.sha256(blob.encode("utf-8")).hexdigest(),
            "summary": summary,
            "summary_text": "\n".join(lines),
        }

    def _check_preview_binding(self, task_json, engine, ctx):
        """确认框展示的是解析后的任务；提交前核对任务没被改过。

        run_job 的每次提交都必须先经过 preview：找不到绑定（从未预览，或同一
        参数已经提交过一次）直接拒绝，避免 ToolBox.call 被当成绕过解析与授权
        的低层入口。绑定单次使用，指纹不一致同样拒绝。
        """
        key = self._preview_key({"task_json": task_json, "engine": engine})
        seen = self._preview_bind.pop(key, None)
        if seen is None:
            raise ToolError("run_job 提交前必须先经过 preview 解析并绑定任务"
                            "（未找到本次任务的预览记录）；请重新发起并确认。")
        if seen != ctx["fingerprint"]:
            raise ToolError("任务在确认前后发生了变化（task.json 或结构文件被改过），"
                            "已拒绝提交；请重新发起并确认。")

    @staticmethod
    def _check_timeout(value, where=""):
        suffix = "（%s）" % where if where else ""
        if value is None or (isinstance(value, str) and not value.strip()):
            raise ToolError("timeout_s 不能为空%s；必须是正数秒数" % suffix)
        if isinstance(value, bool):
            raise ToolError("timeout_s 必须是正数秒数，收到 %r%s"
                            % (value, suffix))
        try:
            num = float(value)
        except (TypeError, ValueError):
            raise ToolError("timeout_s 必须是正数秒数，收到 %r%s"
                            % (value, suffix)) from None
        if not math.isfinite(num) or num <= 0:
            raise ToolError("timeout_s 必须是正数秒数（>0），收到 %r%s"
                            % (value, suffix))
        return num

    def _raw_timeout(self, raw, where=""):
        """看原始 timeout_s：protocol 会把非数字静默回落成默认值，这里提前拒绝。"""
        resources = raw.get("resources") if isinstance(raw, dict) else None
        if not isinstance(resources, dict) or "timeout_s" not in resources:
            return None
        return self._check_timeout(resources.get("timeout_s"), where)

    @staticmethod
    def _fmt_seconds(value):
        try:
            num = float(value)
        except (TypeError, ValueError):
            return str(value)
        if num == int(num):
            return str(int(num))
        return "%g" % num

    @staticmethod
    def _count_atoms(molecule):
        try:
            counter = getattr(molecule, "n_atoms", None)
            if callable(counter):
                return int(counter())
            return len(getattr(molecule, "atoms", None) or [])
        except Exception:  # noqa: BLE001
            return 0

    @staticmethod
    def _file_stamp(path):
        try:
            stat = os.stat(path)
        except OSError:
            return ""
        return "%d:%d" % (stat.st_size, getattr(stat, "st_mtime_ns", 0))

    @staticmethod
    def _split_error(error):
        if not error:
            return "", "", None
        if isinstance(error, dict):
            code = str(error.get("code") or "")
            message = str(error.get("message") or error.get("detail") or "")
            if not message:
                message = json.dumps(error, ensure_ascii=False, default=str)
            return message, code, error
        return str(error), "", error

    @staticmethod
    def _state_of(registry, job_id, fallback=""):
        try:
            status = registry.status(job_id)
        except Exception:  # noqa: BLE001
            return fallback
        return str(getattr(status, "state", "") or fallback)

    def _await_cancel(self, registry, job_id, grace, fallback):
        stop = time.monotonic() + float(grace)
        state = fallback
        while time.monotonic() < stop:
            state = self._state_of(registry, job_id, state)
            if state in _TERMINAL_STATES:
                return state
            time.sleep(_POLL_S)
        return self._state_of(registry, job_id, state)

    def write_text(self, path="", text=""):
        full = self._check_write(path, within_workspace=True)
        data = "" if text is None else str(text)
        with open(full, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(data)
        return {
            "ok": True,
            "path": full,
            "bytes": len(data.encode("utf-8")),
            "lines": data.count("\n") + (1 if data and not data.endswith("\n") else 0),
        }
