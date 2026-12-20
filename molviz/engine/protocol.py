# -*- coding: utf-8 -*-
"""MolViz 连接层 —— 引擎无关的作业协议（v0.1）。

这一层只回答两个问题：**要算什么**、**算出了什么**。协议里不出现任何引擎专有
概念：没有 route 行、没有 %Mem、没有 .gjf/.log、没有 Gaussian 的开关名。引擎
专有的东西全部关在适配器（`engine/gaussian.py` 之类）内部，以及作业目录的
`input/` `output/` 里。

三种 JSON 文档（都带 `schema` / `schema_version`，便于将来升级）：

    task.json    调用方要算什么 —— 写入后只读
    status.json  跑到哪一步了 —— 注册表反复原子覆盖
    result.json  结果与终态 —— 只写一次，之后只读

纯标准库实现，不 import numpy / tkinter；只有在 `MoleculeSpec.resolve()`
需要回读结构文件时才懒导入 `molviz.parsers`。
"""

from __future__ import annotations

import datetime as _dt
import json
import math
import os
import re
import secrets
import tempfile
from dataclasses import dataclass, field

__all__ = [
    "PROTOCOL_VERSION", "SCHEMA_TASK", "SCHEMA_RESULT", "SCHEMA_STATUS",
    "JOB_TYPES", "STATES", "TERMINAL_STATES",
    "EXIT_OK", "EXIT_USAGE", "EXIT_FAIL", "EXIT_NOCONV", "EXIT_EXISTS",
    "ERROR_CODES", "ProtocolError", "exit_code", "error_label", "error_hint",
    "utcnow", "new_job_id", "job_paths", "ensure_job_dirs",
    "write_json_atomic", "read_json",
    "MoleculeData", "MoleculeSpec", "Resources", "Origin",
    "Task", "Timing", "ErrorInfo", "Result", "Status",
    "ok_result", "error_result",
]

# ------------------------------------------------------------------ 常量
PROTOCOL_VERSION = 1
SCHEMA_TASK = "molviz.task/1"
SCHEMA_RESULT = "molviz.result/1"
SCHEMA_STATUS = "molviz.status/1"

#: 任务类型。opt=几何优化，freq=频率，sp=单点，td=激发态单点，orb=轨道/密度 cube，
#: scan=势能面扫描（扫一个键长/键角/二面角，其余自由度逐点松弛）。
#: （optfreq 是给 v0.2 留的名字，v0.1 不认，见 _research/connection-layer.md）
JOB_TYPES = ("opt", "freq", "sp", "td", "orb", "scan", "ts", "irc", "tdopt")

#: 作业状态机。queued -> running -> done|failed|cancelled，终态不可变。
STATES = ("queued", "running", "done", "failed", "cancelled")
TERMINAL_STATES = frozenset(("done", "failed", "cancelled"))

EXIT_OK = 0        # 成功
EXIT_USAGE = 1     # 用法/输入错
EXIT_FAIL = 2      # 计算失败（含引擎缺失、超时、内部错误、取消）
EXIT_NOCONV = 3    # 正常结束但未收敛
EXIT_EXISTS = 4    # 已存在，拒绝覆盖

#: 错误码 -> (CLI 退出码, 中文名, 默认人话, 建议动作)。
#: 错误码只增不改；改语义要提 schema 大版本。
ERROR_CODES = {
    "E_USAGE": dict(
        exit=EXIT_USAGE, label="用法错误",
        message="任务描述不符合协议（缺字段、类型不对、坐标形状不对）",
        hint="修好 task.json 再提交；具体位置见 detail"),
    "E_INPUT": dict(
        exit=EXIT_USAGE, label="输入不可用",
        message="引用的结构文件不存在或读不出来",
        hint="检查 molecule.source_file 的绝对路径与格式"),
    "E_SCHEMA": dict(
        exit=EXIT_USAGE, label="版本不兼容",
        message="文档的 schema_version 比本程序支持的更高",
        hint="升级 MolViz，或把 task.json 降到当前协议版本"),
    "E_EXISTS": dict(
        exit=EXIT_EXISTS, label="已存在",
        message="同名作业目录/结果已经存在，拒绝覆盖",
        hint="换一个 task.id，或显式要求覆盖"),
    "E_ENGINE_MISSING": dict(
        exit=EXIT_FAIL, label="引擎不可用",
        message="找不到引擎可执行文件（没装，或路径没配）",
        hint="安装引擎，或用环境变量 MOLVIZ_G09 / config['executable'] 指定路径"),
    "E_ENGINE_CRASH": dict(
        exit=EXIT_FAIL, label="引擎异常退出",
        message="引擎子进程非零退出，或输出里没有正常结束标记",
        hint="看作业目录 run/ 下的 stdout/stderr 与 output/ 日志尾部"),
    "E_COMPUTE": dict(
        exit=EXIT_FAIL, label="计算失败",
        message="引擎报错终止",
        hint="看日志里的最后一条报错；常见是几何/SCF 问题"),
    "E_TIMEOUT": dict(
        exit=EXIT_FAIL, label="超时",
        message="运行时间超过 resources.timeout_s",
        hint="调大 timeout_s，或换更省的设置"),
    "E_NOCONV": dict(
        exit=EXIT_NOCONV, label="未收敛",
        message="正常结束但没有到达驻点",
        hint="加大优化步数、换更好的初始结构"),
    "E_CANCELLED": dict(
        exit=EXIT_FAIL, label="已取消",
        message="调用方取消了作业",
        hint="需要的话重新提交"),
    "E_INTERNAL": dict(
        exit=EXIT_FAIL, label="内部错误",
        message="连接层自身出错（不是算错的锅）",
        hint="把 detail 里的 traceback 发给开发者"),
}

_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_SYMBOL_RE = re.compile(r"^[A-Z][a-z]?$")
#: 结构文件里带明确电荷/多重度行的格式；其他格式解析出的 charge/mult 只是默认值。
_STATE_FILE_SUFFIXES = (".gjf", ".com", ".inp")
_OPTION_KEY_RE = re.compile(r"^[a-z][a-z0-9_]*(\.[a-z0-9_]+)*$")


def exit_code(code):
    """错误码 -> CLI 退出码（未知码按 E_INTERNAL 处理）。"""
    return ERROR_CODES.get(code, ERROR_CODES["E_INTERNAL"])["exit"]


def error_label(code):
    return ERROR_CODES.get(code, ERROR_CODES["E_INTERNAL"])["label"]


def error_hint(code):
    return ERROR_CODES.get(code, ERROR_CODES["E_INTERNAL"])["hint"]


class ProtocolError(ValueError):
    """协议层错误。带错误码，CLI 直接映射成退出码。"""

    def __init__(self, message, code="E_USAGE", path=None, detail=None):
        self.code = code if code in ERROR_CODES else "E_INTERNAL"
        self.detail = detail
        self.path = path
        text = message
        if path:
            text = "%s（%s）" % (message, path)
        super().__init__(text)

    @property
    def exit_code(self):
        return exit_code(self.code)


# ------------------------------------------------------------------ 小工具
def utcnow():
    """UTC ISO-8601，秒精度，以 Z 结尾。"""
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def new_job_id(prefix="job"):
    """生成作业 id：job-20261208-211005-a1b2c3（可作目录名，不含中文/空格）。"""
    stamp = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    return "%s-%s-%s" % (prefix, stamp, secrets.token_hex(3))


def _is_num(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _as_str(mapping, key, default=""):
    value = mapping.get(key, default)
    return value if isinstance(value, str) else default


def _as_int(mapping, key, default):
    value = mapping.get(key, default)
    return value if isinstance(value, int) and not isinstance(value, bool) else default


def _strict_int(mapping, key, default, path):
    """缺省时用 default；显式给了就必须是整数，不能 int(0.5) 静默截断。"""
    if key not in mapping:
        return default
    value = mapping[key]
    if isinstance(value, bool) or not isinstance(value, int):
        raise ProtocolError("%s 必须是整数，收到 %r" % (key, value),
                            code="E_USAGE", path=path)
    return value


def _optional_int(mapping, key, default, path):
    """缺省或显式 null 表示“未指定”；显式值必须是真整数（bool 不算）。"""
    if key not in mapping or mapping[key] is None:
        return default
    value = mapping[key]
    if isinstance(value, bool) or not isinstance(value, int):
        raise ProtocolError("%s 必须是整数或 null，收到 %r" % (key, value),
                            code="E_USAGE", path=path)
    return value


def _as_float(mapping, key, default):
    value = mapping.get(key, default)
    return float(value) if _is_num(value) else default


def _as_dict(mapping, key):
    value = mapping.get(key)
    return dict(value) if isinstance(value, dict) else {}


def _input_schema_version(data):
    version = data.get("schema_version", 0)
    return PROTOCOL_VERSION if type(version) is int and version == 0 else version


def _check_schema(schema, expected, version, where, problems):
    if schema != expected:
        problems.append("%s.schema 应为 %r，实际 %r" % (where, expected, schema))
    if not isinstance(version, int) or isinstance(version, bool):
        problems.append("%s.schema_version 必须是整数" % where)
    elif version < 1:
        problems.append("%s.schema_version 必须 >= 1" % where)
    elif version > PROTOCOL_VERSION:
        raise ProtocolError(
            "%s.schema_version=%d 高于本程序支持的 %d" % (where, version, PROTOCOL_VERSION),
            code="E_SCHEMA", path=where)


# ------------------------------------------------------------------ 分子
@dataclass
class MoleculeData:
    """已经摊平的分子：元素符号 + Å 坐标。适配器只认这个，不认文件格式。"""

    symbols: list = field(default_factory=list)
    coords: list = field(default_factory=list)
    charge: int = 0
    mult: int = 1
    title: str = ""

    def __post_init__(self):
        self.symbols = [str(s) for s in self.symbols]
        self.coords = [tuple(float(v) for v in xyz) for xyz in self.coords]

    def n_atoms(self):
        return len(self.symbols)

    def atom_dicts(self):
        return [{"symbol": s, "xyz": [round(float(v), 8) for v in xyz]}
                for s, xyz in zip(self.symbols, self.coords)]

    def to_dict(self):
        return {"charge": self.charge, "mult": self.mult, "title": self.title,
                "atoms": self.atom_dicts()}

    def to_xyz(self, comment=""):
        lines = [str(self.n_atoms()), comment or self.title or "MolViz"]
        for sym, xyz in zip(self.symbols, self.coords):
            lines.append("%-3s %15.8f %15.8f %15.8f" % (sym, xyz[0], xyz[1], xyz[2]))
        return "\n".join(lines) + "\n"

    @classmethod
    def from_atom_dicts(cls, atoms, charge=0, mult=1, title=""):
        symbols, coords = [], []
        for item in atoms or ():
            symbols.append(str(item.get("symbol", "")))
            coords.append(tuple(item.get("xyz") or ()))
        return cls(symbols=symbols, coords=coords, charge=int(charge), mult=int(mult), title=str(title))


@dataclass
class MoleculeSpec:
    """task.json 里的 molecule 段：原子坐标，或引用一个结构文件。"""

    atoms: list = field(default_factory=list)
    source_file: str = ""
    format: str = ""
    # None = 调用方没有指定；显式 0/1 与“未指定”是两回事。
    charge: int | None = None
    mult: int | None = None
    title: str = ""

    def problems(self, where="molecule"):
        out = []
        if not isinstance(self.atoms, list):
            out.append(where + ".atoms 必须是数组")
            self.atoms = []
        if not self.atoms and not self.source_file:
            out.append(where + " 至少要给 atoms 或 source_file 之一")
        if self.source_file and not isinstance(self.source_file, str):
            out.append(where + ".source_file 必须是字符串")
        if self.charge is not None and (not isinstance(self.charge, int)
                                        or isinstance(self.charge, bool)):
            out.append(where + ".charge 必须是整数，或留空表示未指定")
        if self.mult is not None and (not isinstance(self.mult, int)
                                      or isinstance(self.mult, bool) or self.mult < 1):
            out.append(where + ".mult 必须是 >=1 的整数，或留空表示未指定")
        for i, atom in enumerate(self.atoms):
            tag = "%s.atoms[%d]" % (where, i)
            if not isinstance(atom, dict):
                out.append(tag + " 必须是对象")
                continue
            sym = atom.get("symbol")
            if not isinstance(sym, str) or not _SYMBOL_RE.match(sym):
                out.append(tag + ".symbol 不是合法元素符号：%r" % (sym,))
            xyz = atom.get("xyz")
            if not isinstance(xyz, (list, tuple)) or len(xyz) != 3:
                out.append(tag + ".xyz 必须是长度 3 的数组")
                continue
            for k, v in enumerate(xyz):
                if not _is_num(v):
                    out.append("%s.xyz[%d] 不是有限数值：%r" % (tag, k, v))
        return out

    def resolve(self, source=None):
        """返回 MoleculeData，并把电荷/多重度的来源记在 data.state 上。

        - atoms：未指定 -> 0/1（来源 default）
        - source_file：未指定 -> 继承文件值；.gjf/.com/.inp 视为文件声明，
          其他格式解析出的 charge/mult 只是默认值（来源 file-default）
        - 显式值与声明文件冲突 -> ProtocolError（E_USAGE），绝不静默覆盖
        source 可选：调用方已经解析过结构文件时传入，避免重复读盘。
        """
        self._check_state()
        request = {"charge": self.charge, "mult": self.mult}
        if self.atoms:
            charge = 0 if self.charge is None else self.charge
            mult = 1 if self.mult is None else self.mult
            data = MoleculeData.from_atom_dicts(self.atoms, charge, mult, self.title)
            if len(data.coords) != len(data.symbols):
                raise ProtocolError("原子坐标数量与元素数量不一致", path="molecule.atoms")
            data.state = {
                "request": request,
                "file": None,
                "resolved": {"charge": charge, "mult": mult},
                "source": {
                    "charge": "request" if self.charge is not None else "default",
                    "mult": "request" if self.mult is not None else "default",
                },
            }
            return data
        if not self.source_file:
            raise ProtocolError("分子既没有 atoms 也没有 source_file", path="molecule")
        path = os.path.abspath(self.source_file)
        if source is None:
            if not os.path.isfile(path):
                raise ProtocolError("结构文件不存在：%s" % path, code="E_INPUT",
                                    path="molecule.source_file")
            from .. import parsers  # 懒导入：平时不依赖 numpy

            try:
                source = parsers.read(path)
            except Exception as exc:  # 解析失败一律算输入错
                raise ProtocolError("读不出结构文件：%s" % exc, code="E_INPUT",
                                    path="molecule.source_file") from exc
        symbols = [a.sym for a in source.atoms]
        coords = [(float(a.xyz[0]), float(a.xyz[1]), float(a.xyz[2]))
                  for a in source.atoms]
        if not symbols:
            raise ProtocolError("结构文件里没有原子：%s" % path, code="E_INPUT",
                                path="molecule.source_file")
        declared = os.path.splitext(path)[1].lower() in _STATE_FILE_SUFFIXES
        file_charge = getattr(source, "charge", 0)
        file_mult = getattr(source, "mult", 1)
        file_charge = 0 if file_charge is None else int(file_charge)
        file_mult = 1 if file_mult is None else int(file_mult)
        charge, charge_from = self._resolve_state(
            "charge", self.charge, file_charge, declared, path)
        mult, mult_from = self._resolve_state(
            "mult", self.mult, file_mult, declared, path)
        data = MoleculeData(symbols=symbols, coords=coords, charge=charge, mult=mult,
                            title=self.title or getattr(source, "title", "") or "")
        data.state = {
            "request": request,
            "file": {"path": path, "charge": file_charge, "mult": file_mult,
                     "declared": declared},
            "resolved": {"charge": charge, "mult": mult},
            "source": {"charge": charge_from, "mult": mult_from},
        }
        return data

    def _check_state(self):
        if self.charge is not None and (isinstance(self.charge, bool)
                                        or not isinstance(self.charge, int)):
            raise ProtocolError("molecule.charge 必须是整数或留空", code="E_USAGE",
                                path="molecule.charge")
        if self.mult is not None and (isinstance(self.mult, bool)
                                      or not isinstance(self.mult, int) or self.mult < 1):
            raise ProtocolError("molecule.mult 必须是 >=1 的整数或留空", code="E_USAGE",
                                path="molecule.mult")

    @staticmethod
    def _resolve_state(name, requested, file_value, declared, path):
        if requested is not None:
            if declared and requested != file_value:
                raise ProtocolError(
                    "电子态冲突：请求 %s=%r，结构文件 %s 声明 %s=%r；"
                    "请改请求值，或修正结构文件里的电荷/多重度行"
                    % (name, requested, path, name, file_value),
                    code="E_USAGE", path="molecule.%s" % name)
            return requested, "request"
        return file_value, ("file" if declared else "file-default")

    def to_dict(self):
        out = {"title": self.title}
        if self.charge is not None:
            out["charge"] = self.charge
        if self.mult is not None:
            out["mult"] = self.mult
        if self.atoms:
            out["atoms"] = [dict(a) for a in self.atoms]
        if self.source_file:
            out["source_file"] = self.source_file
            if self.format:
                out["format"] = self.format
        return out

    @classmethod
    def from_dict(cls, data):
        if not isinstance(data, dict):
            raise ProtocolError("molecule 必须是对象", path="molecule")
        atoms = data.get("atoms")
        # 兼容既有 v0.1 空模板：完全没有分子内容时缺省仍按 0/1（_p1_7 输入检查）。
        # 只要给了 atoms 或 source_file，缺字段就是“未指定”，由文件/默认值决定。
        empty = not atoms and not data.get("source_file")
        return cls(
            atoms=[dict(a) for a in atoms] if isinstance(atoms, list) else [],
            source_file=_as_str(data, "source_file"),
            format=_as_str(data, "format"),
            charge=_optional_int(data, "charge", 0 if empty else None, "molecule.charge"),
            mult=_optional_int(data, "mult", 1 if empty else None, "molecule.mult"),
            title=_as_str(data, "title"),
        )


# ------------------------------------------------------------------ 资源
@dataclass
class Resources:
    """资源配额。内存用 MB（引擎自己换算成它要的单位）。"""

    nproc: int = 1
    memory_mb: int = 2000
    timeout_s: float = 3600.0
    extra: dict = field(default_factory=dict)

    def problems(self, where="resources"):
        out = []
        if not isinstance(self.nproc, int) or isinstance(self.nproc, bool) or not 1 <= self.nproc <= 1024:
            out.append(where + ".nproc 必须是 1..1024 的整数")
        if not isinstance(self.memory_mb, int) or isinstance(self.memory_mb, bool) or self.memory_mb < 100:
            out.append(where + ".memory_mb 必须是 >=100 的整数（单位 MB）")
        if not _is_num(self.timeout_s) or self.timeout_s <= 0:
            out.append(where + ".timeout_s 必须是正数（秒）")
        return out

    def to_dict(self):
        out = {"nproc": self.nproc, "memory_mb": self.memory_mb, "timeout_s": self.timeout_s}
        out.update({k: v for k, v in self.extra.items() if k not in out})
        return out

    @classmethod
    def from_dict(cls, data):
        if not isinstance(data, dict):
            raise ProtocolError("resources 必须是对象", path="resources")
        known = ("nproc", "memory_mb", "timeout_s")
        return cls(
            nproc=_as_int(data, "nproc", 1),
            memory_mb=_as_int(data, "memory_mb", 2000),
            timeout_s=_as_float(data, "timeout_s", 3600.0),
            extra={k: v for k, v in data.items() if k not in known},
        )


@dataclass
class Origin:
    """输入出处：谁在什么场景下提交的，便于回溯。"""

    kind: str = "api"      # cli | gui | api | test
    path: str = ""
    note: str = ""
    created_at: str = field(default_factory=utcnow)

    def problems(self, where="origin"):
        out = []
        if self.kind not in ("cli", "gui", "api", "test"):
            out.append(where + ".kind 应为 cli/gui/api/test 之一")
        return out

    def to_dict(self):
        out = {"kind": self.kind, "created_at": self.created_at}
        if self.path:
            out["path"] = self.path
        if self.note:
            out["note"] = self.note
        return out

    @classmethod
    def from_dict(cls, data):
        if not isinstance(data, dict):
            data = {}
        known = ("kind", "path", "note", "created_at")
        return cls(kind=_as_str(data, "kind", "api"),
                   path=_as_str(data, "path"),
                   note=_as_str(data, "note"),
                   created_at=_as_str(data, "created_at") or utcnow())


# ------------------------------------------------------------------ Task
_TASK_KEYS = ("schema", "schema_version", "id", "engine", "job_type", "method", "basis",
              "molecule", "resources", "options", "origin", "meta")


@dataclass
class Task:
    """一份作业请求。引擎无关：只有方法/基组/任务类型/分子/资源/附加选项。"""

    id: str
    engine: str
    job_type: str
    method: str
    basis: str
    molecule: MoleculeSpec
    resources: Resources = field(default_factory=Resources)
    options: dict = field(default_factory=dict)
    origin: Origin = field(default_factory=Origin)
    meta: dict = field(default_factory=dict)
    schema: str = SCHEMA_TASK
    schema_version: int = PROTOCOL_VERSION
    extra: dict = field(default_factory=dict)

    def __post_init__(self):
        # 方便直接用 MoleculeData（已解析的分子）构造任务，内部统一成 MoleculeSpec
        if isinstance(self.molecule, MoleculeData):
            self.molecule = MoleculeSpec(atoms=self.molecule.atom_dicts(),
                                         charge=self.molecule.charge,
                                         mult=self.molecule.mult,
                                         title=self.molecule.title)

    # ---------- 构造 ----------
    @classmethod
    def build(cls, engine, job_type="sp", method="B3LYP", basis="6-31G(d)",
              molecule=None, resources=None, options=None, origin=None,
              task_id=None, meta=None):
        """按默认值快速拼一个任务；id 不给就自动生成。"""
        return cls(
            id=task_id or new_job_id(),
            engine=engine,
            job_type=job_type,
            method=method,
            basis=basis,
            molecule=molecule if molecule is not None else MoleculeSpec(),
            resources=resources if resources is not None else Resources(),
            options=dict(options or {}),
            origin=origin if origin is not None else Origin(),
            meta=dict(meta or {}),
        )

    # ---------- 校验 ----------
    def problems(self):
        out = []
        _check_schema(self.schema, SCHEMA_TASK, self.schema_version, "task", out)

        if not isinstance(self.id, str) or not _ID_RE.match(self.id or ""):
            out.append("task.id 只能用字母数字与 ._-，以字母数字开头：%r" % (self.id,))
        if not isinstance(self.engine, str) or not self.engine.strip():
            out.append("task.engine 必须是非空字符串")
        if self.job_type not in JOB_TYPES:
            out.append("task.job_type 应为 %s 之一：%r" % ("/".join(JOB_TYPES), self.job_type))
        if not isinstance(self.method, str) or not self.method.strip():
            out.append("task.method 必须是非空字符串")
        if not isinstance(self.basis, str) or not self.basis.strip():
            out.append("task.basis 必须是非空字符串")
        if not isinstance(self.molecule, MoleculeSpec):
            out.append("task.molecule 类型不对")
        else:
            out.extend(self.molecule.problems())
        if not isinstance(self.resources, Resources):
            out.append("task.resources 类型不对")
        else:
            out.extend(self.resources.problems())
        if not isinstance(self.options, dict):
            out.append("task.options 必须是对象")
        else:
            if "td_analytic_gradient" in self.options:
                from ..td_analytic_gradient import requested as td_gradient_requested
                try:
                    td_gradient_requested(self.options, self.engine, self.job_type, self.method)
                except ValueError as exc:
                    out.append(str(exc))
            if "td_relaxed_permanent_dipole" in self.options:
                from ..td_relaxed_dipole import requested as relaxed_dipole_requested
                try:
                    relaxed_dipole_requested(self.options, self.engine, self.job_type, self.method)
                except ValueError as exc:
                    out.append(str(exc))
            if "pcm_fixed_cavity" in self.options:
                from ..pcm_fixed_cavity import request as pcm_request
                try:
                    pcm_request(self.options, self.engine, self.job_type, self.method)
                except ValueError as exc:
                    out.append(str(exc))
            if "ccsd_t_ecp_audit" in self.options:
                from ..ccsdt_ecp import requested as ecp_audit_requested
                try:
                    ecp_audit_requested(self.options, self.engine, self.job_type, self.method)
                except ValueError as exc:
                    out.append(str(exc))
            if "hyperpolarizability_tensor_solver" in self.options:
                from ..analytic_beta import required as beta_solver_requested
                try:
                    beta_solver_requested(self.options)
                except ValueError as exc:
                    out.append(str(exc))
            if "hyperpolarizability_tensor" in self.options:
                from ..static_beta_tensor import requested as full_beta_requested
                try:
                    full_beta_requested(self.options,self.engine,self.job_type,self.method)
                except ValueError as exc:
                    out.append(str(exc))
            if "hyperpolarizability" in self.options:
                from ..static_beta import requested as beta_requested
                try:
                    beta_requested(self.options, self.engine, self.job_type, self.method)
                except ValueError as exc:
                    out.append(str(exc))
            if "polarizability_solver" in self.options:
                from ..alpha_solver_route import requested as alpha_solver_requested
                try:
                    alpha_solver_requested(self.options,self.engine,self.job_type,self.method)
                except ValueError as exc:
                    out.append(str(exc))
            if "polarizability" in self.options:
                value = self.options["polarizability"]
                if type(value) is not bool:
                    out.append("options.polarizability must be true or false")
                elif value and self.engine != "pyscf":
                    out.append("options.polarizability=true requires engine=pyscf")
            if ("ccsd_t_polarizability" in self.options
                    or "ccsd_t_polarizability_solver" in self.options):
                from ..ccsd_t_alpha import requested as ct_alpha_requested
                try:
                    ct_alpha_requested(self.options,self.job_type,self.method,self.engine)
                except ValueError as exc:
                    out.append(str(exc))
            if ("b3lyp_opt_checkpoint" in self.options or
                    "b3lyp_opt_source" in self.options or "b3lyp_linked_ir" in self.options):
                from .. import rhf_opt_freq
                try:
                    if self.engine != "pyscf":
                        raise ValueError("B3LYP linked OPT/FREQ requires engine=pyscf")
                    if not rhf_opt_freq.matches_method(self.method, rhf_opt_freq.B3LYP):
                        raise ValueError("B3LYP linked OPT/FREQ requires method=B3LYP")
                    rhf_opt_freq.intent(self.options, self.job_type)
                except ValueError as exc:
                    out.append(str(exc))
            if "ir_solver" in self.options:
                from .. import rhf_analytic_ir, shared_numeric_ir
                try:
                    if shared_numeric_ir.selected(self.options):
                        shared_numeric_ir.requested(self.options,self.engine,self.job_type,self.method)
                    else:
                        rhf_analytic_ir.requested(self.options,self.engine,self.job_type,self.method)
                except ValueError as exc:
                    out.append(str(exc))
            if "hessian_solver" in self.options:
                from ..hessian_experiment import requested
                try:
                    requested(self.options, self.engine, self.job_type)
                except ValueError as exc:
                    out.append(str(exc))
            if "raman_depolarization" in self.options:
                from ..raman_depolarization import requested as depolarization_requested
                try:
                    depolarization_requested(self.options, self.engine, self.job_type)
                except ValueError as exc:
                    out.append(str(exc))
            if "isotope_frequency" in self.options:
                from ..isotope_harmonics import requested as isotope_requested
                try:
                    isotope_requested(self.options,self.engine,self.job_type,self.method)
                except ValueError as exc:
                    out.append(str(exc))
            if "raman_all_modes" in self.options:
                from ..raman_all_modes import requested as all_raman_requested
                try:
                    all_raman_requested(self.options,self.engine,self.job_type,self.method)
                except ValueError as exc:
                    out.append(str(exc))
            if "raman_alpha_solver" in self.options:
                from ..raman_analytic import requested as raman_solver_requested
                try:
                    raman_solver_requested(self.options, self.engine, self.job_type)
                except ValueError as exc:
                    out.append(str(exc))
            if "raman_mode" in self.options:
                from ..static_raman import requested as raman_requested
                try:
                    raman_requested(self.options, self.engine, self.job_type)
                except ValueError as exc:
                    out.append(str(exc))
            if "tdopt_dense_anchor" in self.options:
                from ..tdopt_anchor import requested as anchor_requested
                try:
                    anchor_requested(self.options, self.engine, self.job_type, self.method)
                except ValueError as exc:
                    out.append(str(exc))
            if "tdopt_fc_progression" in self.options:
                from ..tdopt_fc_progression import requested as fc_requested
                try:
                    fc_requested(self.options, self.engine, self.job_type, self.method)
                except ValueError as exc:
                    out.append(str(exc))
            if "tdopt_polyatomic_fc" in self.options:
                from ..tdopt_polyatomic_fc import requested as poly_fc_requested
                try:
                    poly_fc_requested(self.options, self.engine, self.job_type, self.method)
                except ValueError as exc:
                    out.append(str(exc))
            if "tdopt_harmonic_00" in self.options:
                from ..tdopt_harmonic_00 import requested as harmonic_00_requested
                try:
                    harmonic_00_requested(self.options, self.engine, self.job_type, self.method)
                except ValueError as exc:
                    out.append(str(exc))
            if "tdopt_harmonic_modes" in self.options:
                from ..tdopt_harmonic import requested as endpoint_harmonic_requested
                try:
                    endpoint_harmonic_requested(self.options, self.engine, self.job_type, self.method)
                except ValueError as exc:
                    out.append(str(exc))
            if "vertical_emission_require_positive_curvature" in self.options:
                from ..tdopt_curvature import requested as curvature_requested
                try:
                    curvature_requested(self.options, self.engine, self.job_type, self.method)
                except ValueError as exc:
                    out.append(str(exc))
            if "vertical_emission" in self.options:
                value = self.options["vertical_emission"]
                if type(value) is not bool:
                    out.append("options.vertical_emission must be true or false")
                elif value and (self.engine != "pyscf" or self.job_type != "tdopt"):
                    out.append("options.vertical_emission=true requires engine=pyscf, job_type=tdopt")
            if "casscf_natural_occupations" in self.options:
                if type(self.options["casscf_natural_occupations"]) is not bool:
                    out.append("casscf_natural_occupations must be true or false")
                if (str(self.method).strip().upper()!="SA-CASSCF" or self.job_type!="sp"
                        or self.engine!="pyscf"):
                    out.append("casscf_natural_occupations requires SA-CASSCF PySCF single point")
            if "casscf_active_pair_diagnostics" in self.options:
                from ..sa_pair_diagnostics import requested as pair_requested
                try:
                    pair_requested(self.options,str(self.method).strip().upper(),self.job_type,self.engine)
                except ValueError as exc:
                    out.append(str(exc))
            if "casscf_sc_nevpt2" in self.options:
                from ..casscf_nevpt2 import requested as nevpt_requested
                try:
                    nevpt_requested(self.options,self.method,self.job_type,self.engine)
                except ValueError as exc:
                    out.append(str(exc))
            casscf_methods = {"CASSCF","SA-CASSCF"}
            method_token = str(self.method).strip().upper()
            if (method_token in casscf_methods
                    or {"casscf_active_electrons","casscf_active_orbitals","casscf_state_weights"} & self.options.keys()):
                if method_token not in casscf_methods or self.engine != "pyscf":
                    out.append("CASSCF and SA-CASSCF options require their named PySCF method")
                if "casscf_state_weights" in self.options and method_token != "SA-CASSCF":
                    out.append("casscf_state_weights requires method=SA-CASSCF")
            if (str(self.method).strip().upper() == "EOM-EE-CCSD"
                    or {"eom_nroots","eom_oscillator_strengths"} & self.options.keys()):
                if str(self.method).strip().upper() != "EOM-EE-CCSD" or self.engine != "pyscf":
                    out.append("EOM-EE-CCSD and its options require method=EOM-EE-CCSD and engine=pyscf")
            for key, value in self.options.items():
                if not isinstance(key, str) or not _OPTION_KEY_RE.match(key):
                    out.append("task.options 的键名不合法：%r（小写字母/数字/下划线，可用 . 分层）" % (key,))
                elif not (value is None or isinstance(value, (dict, list, str, int, float, bool))):
                    out.append("task.options[%r] 只能是 JSON 标量/数组/对象" % (key,))
        if not isinstance(self.origin, Origin):
            out.append("task.origin 类型不对")
        else:
            out.extend(self.origin.problems())
        if not isinstance(self.meta, dict):
            out.append("task.meta 必须是对象")
        return out

    def check(self):
        problems = self.problems()
        if problems:
            raise ProtocolError("任务不合法：" + "；".join(problems), code="E_USAGE",
                                detail="；".join(problems))
        return self

    # ---------- 序列化 ----------
    def to_dict(self):
        out = {
            "schema": self.schema,
            "schema_version": self.schema_version,
            "id": self.id,
            "engine": self.engine,
            "job_type": self.job_type,
            "method": self.method,
            "basis": self.basis,
            "molecule": self.molecule.to_dict(),
            "resources": self.resources.to_dict(),
            "options": json.loads(json.dumps(self.options, ensure_ascii=False)),
            "origin": self.origin.to_dict(),
            "meta": json.loads(json.dumps(self.meta, ensure_ascii=False)),
        }
        for key, value in self.extra.items():
            if key not in out:
                out[key] = value
        return out

    def to_json(self, indent=2):
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent) + "\n"

    @classmethod
    def from_dict(cls, data, strict=True):
        if not isinstance(data, dict):
            raise ProtocolError("task.json 顶层必须是对象")
        known = set(_TASK_KEYS)
        task = cls(
            id=_as_str(data, "id"),
            engine=_as_str(data, "engine"),
            job_type=_as_str(data, "job_type"),
            method=_as_str(data, "method"),
            basis=_as_str(data, "basis"),
            molecule=MoleculeSpec.from_dict(data.get("molecule")),
            resources=Resources.from_dict(data.get("resources")),
            options=_as_dict(data, "options"),
            origin=Origin.from_dict(data.get("origin")),
            meta=_as_dict(data, "meta"),
            schema=_as_str(data, "schema", SCHEMA_TASK),
            schema_version=_input_schema_version(data),
            extra={k: v for k, v in data.items() if k not in known},
        )
        if strict:
            task.check()
        return task

    @classmethod
    def from_json(cls, text, strict=True):
        try:
            data = json.loads(text)
        except ValueError as exc:
            raise ProtocolError("task.json 不是合法 JSON：%s" % exc) from exc
        return cls.from_dict(data, strict=strict)

    @classmethod
    def load(cls, path, strict=True):
        with open(path, "r", encoding="utf-8") as fh:
            return cls.from_json(fh.read(), strict=strict)

    def save(self, path):
        write_json_atomic(path, self.to_dict())

    # ---------- 便利 ----------
    def resolve_molecule(self):
        return self.molecule.resolve()

    def option(self, key, default=None):
        return self.options.get(key, default)


# ------------------------------------------------------------------ Result
@dataclass
class Timing:
    """耗时。时间戳是 UTC ISO-8601；wall_s 是墙钟秒数，直接可用。"""

    submitted_at: str = ""
    started_at: str = ""
    finished_at: str = ""
    wall_s: float = None
    cpu_time: str = ""

    def to_dict(self):
        out = {
            "submitted_at": self.submitted_at or None,
            "started_at": self.started_at or None,
            "finished_at": self.finished_at or None,
            "wall_s": None if self.wall_s is None else round(float(self.wall_s), 3),
        }
        if self.cpu_time:
            out["cpu_time"] = self.cpu_time
        return out

    @classmethod
    def from_dict(cls, data):
        if not isinstance(data, dict):
            return cls()
        return cls(submitted_at=_as_str(data, "submitted_at"),
                   started_at=_as_str(data, "started_at"),
                   finished_at=_as_str(data, "finished_at"),
                   wall_s=_as_float(data, "wall_s", None),
                   cpu_time=_as_str(data, "cpu_time"))


@dataclass
class ErrorInfo:
    code: str = "E_INTERNAL"
    message: str = ""
    detail: str = ""

    def to_dict(self):
        out = {"code": self.code,
               "message": self.message or ERROR_CODES.get(self.code, {}).get("message", "")}
        if self.detail:
            out["detail"] = self.detail
        return out

    @classmethod
    def from_dict(cls, data):
        if data is None:
            return None
        if isinstance(data, str):
            return cls(code="E_INTERNAL", message=data)
        if not isinstance(data, dict):
            return cls(code="E_INTERNAL", message=str(data))
        return cls(code=_as_str(data, "code", "E_INTERNAL"),
                   message=_as_str(data, "message"),
                   detail=_as_str(data, "detail"))


_RESULT_KEYS = ("schema", "schema_version", "job_id", "engine", "state", "ok", "exit_code",
                "converged", "energy", "energy_label", "energy_unit", "frequencies",
                "imaginary", "opt_steps", "geometry", "log_path", "timing", "error",
                "artifacts", "thermo")
REACTION_RESULT_KEYS = ("ts_converged", "saddle_order", "imaginary_frequencies",
                        "irc_path", "irc_endpoints", "irc_complete",
                        "ts_guesses_tried", "ts_selected_guess", "ts_guesses", "restart_count")
_RESULT_KEYS += REACTION_RESULT_KEYS


@dataclass
class Result:
    """作业结果。state 是生命周期，exit_code 是质量结论，二者分开。"""

    job_id: str
    engine: str
    state: str = "queued"
    ok: bool = False
    exit_code: int = EXIT_FAIL
    converged: bool = None            # 只有 opt 有意义；其余任务为 null
    energy: float = None              # 最后能量，单位见 energy_unit
    energy_label: str = ""            # 能量标签（引擎给的原话，比如 SCF Done 里的泛函）
    energy_unit: str = "hartree"
    frequencies: list = field(default_factory=list)   # 全部频率，cm^-1
    imaginary: list = field(default_factory=list)     # 其中负的（虚频）
    opt_steps: int = 0
    geometry: dict = field(default_factory=lambda: {"final": None, "trajectory": None})
    log_path: str = ""                # 相对作业目录，正斜杠
    timing: Timing = field(default_factory=Timing)
    error: ErrorInfo = None
    artifacts: list = field(default_factory=list)     # [{"path","role"}]
    thermo: dict = field(default_factory=dict)        # zpe / e_zpve / e_free 之类
    schema: str = SCHEMA_RESULT
    schema_version: int = PROTOCOL_VERSION
    extra: dict = field(default_factory=dict)

    ts_converged: bool = None
    saddle_order: int = None
    imaginary_frequencies: list = None
    irc_path: dict = None
    irc_endpoints: dict = None
    irc_complete: bool = None
    ts_guesses_tried: int = None
    ts_selected_guess: str = None
    ts_guesses: list = None
    restart_count: int = None

    @property
    def finished(self):
        return self.state in TERMINAL_STATES

    def problems(self):
        out = []
        _check_schema(self.schema, SCHEMA_RESULT, self.schema_version, "result", out)
        if not isinstance(self.job_id, str) or not self.job_id:
            out.append("result.job_id 必须是非空字符串")
        if self.state not in STATES:
            out.append("result.state 应为 %s 之一：%r" % ("/".join(STATES), self.state))
        if isinstance(self.exit_code, bool) or not isinstance(self.exit_code, int):
            out.append("result.exit_code 必须是整数")
        if self.state == "done" and self.exit_code != EXIT_OK:
            out.append("state=done 必须配 exit_code=0")
        if self.state in ("failed", "cancelled") and self.error is None:
            out.append("state=%s 必须带 error" % self.state)
        if not isinstance(self.ok, bool):
            out.append("result.ok 必须是布尔值")
        if self.converged is not None and not isinstance(self.converged, bool):
            out.append("result.converged 必须是布尔值或 null")
        if self.energy is not None and not _is_num(self.energy):
            out.append("result.energy 必须是数值或 null")
        for name in ("ts_converged", "irc_complete"):
            value = getattr(self, name)
            if value is not None and type(value) is not bool:
                out.append("result.%s must be boolean or null" % name)
        if self.saddle_order is not None and (
                type(self.saddle_order) is not int or self.saddle_order < 0):
            out.append("result.saddle_order must be a nonnegative integer or null")
        for name in ("ts_guesses_tried", "restart_count"):
            value = getattr(self, name)
            if value is not None and (type(value) is not int or value < 0):
                out.append("result.%s must be a nonnegative integer or null" % name)
        if self.ts_selected_guess is not None and not isinstance(self.ts_selected_guess, str):
            out.append("result.ts_selected_guess must be a string or null")
        if self.ts_guesses is not None and (not isinstance(self.ts_guesses, list)
                                             or any(not isinstance(g, dict) for g in self.ts_guesses)):
            out.append("result.ts_guesses must be an array of objects or null")
        for name in ("irc_path", "irc_endpoints"):
            value = getattr(self, name)
            if value is not None and not isinstance(value, dict):
                out.append("result.%s must be an object or null" % name)
        for name in ("frequencies", "imaginary", "imaginary_frequencies"):
            values = getattr(self, name)
            if name == "imaginary_frequencies" and values is None:
                continue
            if not isinstance(values, list) or any(not _is_num(v) for v in values):
                out.append("result.%s 必须是数值数组" % name)
        if not isinstance(self.geometry, dict):
            out.append("result.geometry 必须是对象")
        return out

    def check(self):
        problems = self.problems()
        if problems:
            raise ProtocolError("结果不合法：" + "；".join(problems), code="E_INTERNAL",
                                detail="；".join(problems))
        return self

    # ---------- 序列化 ----------
    def to_dict(self):
        out = {
            "schema": self.schema,
            "schema_version": self.schema_version,
            "job_id": self.job_id,
            "engine": self.engine,
            "state": self.state,
            "ok": bool(self.ok),
            "exit_code": int(self.exit_code),
            "converged": self.converged,
            "energy": None if self.energy is None else float(self.energy),
            "energy_label": self.energy_label,
            "energy_unit": self.energy_unit,
            "frequencies": [float(v) for v in self.frequencies],
            "imaginary": [float(v) for v in self.imaginary],
            "opt_steps": int(self.opt_steps),
            "geometry": {"final": self.geometry.get("final"),
                         "trajectory": self.geometry.get("trajectory")},
            "log_path": self.log_path,
            "timing": self.timing.to_dict(),
            "error": None if self.error is None else self.error.to_dict(),
            "artifacts": [dict(a) for a in self.artifacts],
            "thermo": json.loads(json.dumps(self.thermo, ensure_ascii=False)),
        }
        for key in REACTION_RESULT_KEYS:
            value = getattr(self, key)
            if value is not None:
                out[key] = value
        for key, value in self.extra.items():
            if key not in out:
                out[key] = value
        return out

    def to_json(self, indent=2):
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent) + "\n"

    @classmethod
    def from_dict(cls, data, strict=True):
        if not isinstance(data, dict):
            raise ProtocolError("result.json 顶层必须是对象", code="E_INTERNAL")
        known = set(_RESULT_KEYS)
        geometry = data.get("geometry") if isinstance(data.get("geometry"), dict) else {}
        result = cls(
            job_id=_as_str(data, "job_id"),
            engine=_as_str(data, "engine"),
            state=_as_str(data, "state", "queued"),
            ok=bool(data.get("ok", False)),
            exit_code=_as_int(data, "exit_code", EXIT_FAIL),
            converged=data.get("converged") if isinstance(data.get("converged"), bool) else None,
            energy=_as_float(data, "energy", None),
            energy_label=_as_str(data, "energy_label"),
            energy_unit=_as_str(data, "energy_unit", "hartree"),
            frequencies=list(data.get("frequencies") or []),
            imaginary=list(data.get("imaginary") or []),
            opt_steps=_as_int(data, "opt_steps", 0),
            geometry={"final": geometry.get("final"), "trajectory": geometry.get("trajectory")},
            log_path=_as_str(data, "log_path"),
            timing=Timing.from_dict(data.get("timing")),
            error=ErrorInfo.from_dict(data.get("error")),
            artifacts=list(data.get("artifacts") or []),
            thermo=dict(data.get("thermo") or {}),
            **{key: data.get(key) for key in REACTION_RESULT_KEYS},
            schema=_as_str(data, "schema", SCHEMA_RESULT),
            schema_version=_input_schema_version(data),
            extra={k: v for k, v in data.items() if k not in known},
        )
        if strict:
            result.check()
        return result

    @classmethod
    def from_json(cls, text, strict=True):
        try:
            data = json.loads(text)
        except ValueError as exc:
            raise ProtocolError("result.json 不是合法 JSON：%s" % exc, code="E_INTERNAL") from exc
        return cls.from_dict(data, strict=strict)

    @classmethod
    def load(cls, path, strict=True):
        with open(path, "r", encoding="utf-8") as fh:
            return cls.from_json(fh.read(), strict=strict)

    def save(self, path):
        write_json_atomic(path, self.to_dict())


def ok_result(task, **fields):
    """造一个成功结果；fields 里认识的字段直接赋值，不认识的进 extra。"""
    result = Result(job_id=task.id, engine=task.engine, state="done", ok=True, exit_code=EXIT_OK)
    _apply(result, fields)
    return result


def error_result(task, code, message=None, detail=None, **fields):
    """造一个失败/取消结果；state 由错误码决定（E_CANCELLED 才是 cancelled）。"""
    spec = ERROR_CODES.get(code, ERROR_CODES["E_INTERNAL"])
    if code not in ERROR_CODES:
        code = "E_INTERNAL"
    state = "cancelled" if code == "E_CANCELLED" else "failed"
    result = Result(job_id=task.id, engine=task.engine, state=state, ok=False,
                    exit_code=spec["exit"],
                    error=ErrorInfo(code=code, message=message or spec["message"], detail=detail or ""))
    _apply(result, fields)
    return result


def _apply(result, fields):
    for key, value in fields.items():
        if hasattr(result, key) and key not in ("job_id", "engine", "schema", "schema_version"):
            setattr(result, key, value)
        else:
            result.extra[key] = value


# ------------------------------------------------------------------ Status
@dataclass
class Status:
    """作业进度。注册表每次变化都原子覆盖 status.json。"""

    job_id: str
    engine: str = ""
    state: str = "queued"
    phase: str = ""          # prepare | run | finalize
    message: str = ""
    progress: float = -1.0   # 0..1，-1 表示不知道
    step: int = 0
    pid: int = None
    updated_at: str = field(default_factory=utcnow)
    error: ErrorInfo = None
    schema: str = SCHEMA_STATUS
    schema_version: int = PROTOCOL_VERSION

    @property
    def finished(self):
        return self.state in TERMINAL_STATES

    def touch(self, **fields):
        for key, value in fields.items():
            if hasattr(self, key):
                setattr(self, key, value)
        self.updated_at = utcnow()
        return self

    def to_dict(self):
        return {
            "schema": self.schema,
            "schema_version": self.schema_version,
            "job_id": self.job_id,
            "engine": self.engine,
            "state": self.state,
            "phase": self.phase,
            "message": self.message,
            "progress": round(float(self.progress), 4),
            "step": int(self.step),
            "pid": self.pid,
            "updated_at": self.updated_at,
            "error": None if self.error is None else self.error.to_dict(),
        }

    def to_json(self, indent=2):
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent) + "\n"

    @classmethod
    def from_dict(cls, data):
        if not isinstance(data, dict):
            raise ProtocolError("status.json 顶层必须是对象", code="E_INTERNAL")
        return cls(
            job_id=_as_str(data, "job_id"),
            engine=_as_str(data, "engine"),
            state=_as_str(data, "state", "queued"),
            phase=_as_str(data, "phase"),
            message=_as_str(data, "message"),
            progress=_as_float(data, "progress", -1.0),
            step=_as_int(data, "step", 0),
            pid=_as_int(data, "pid", None),
            updated_at=_as_str(data, "updated_at") or utcnow(),
            error=ErrorInfo.from_dict(data.get("error")),
            schema=_as_str(data, "schema", SCHEMA_STATUS),
            schema_version=_input_schema_version(data),
        )

    @classmethod
    def load(cls, path):
        with open(path, "r", encoding="utf-8") as fh:
            return cls.from_dict(json.load(fh))

    def save(self, path):
        write_json_atomic(path, self.to_dict())


# ------------------------------------------------------------------ 目录与文件
def job_paths(root, job_id):
    """作业目录布局。root 是作业根目录，job_id 必须已经过 Task 校验。"""
    base = os.path.abspath(os.path.join(root, job_id))
    return {
        "root": os.path.abspath(root),
        "dir": base,
        "task": os.path.join(base, "task.json"),
        "status": os.path.join(base, "status.json"),
        "result": os.path.join(base, "result.json"),
        "input": os.path.join(base, "input"),
        "output": os.path.join(base, "output"),
        "run": os.path.join(base, "run"),
    }


def ensure_job_dirs(paths):
    for key in ("dir", "input", "output", "run"):
        os.makedirs(paths[key], exist_ok=True)
    return paths


def write_json_atomic(path, obj, indent=2):
    """先写临时文件再 os.replace，避免读端看到半截 JSON。"""
    path = os.path.abspath(path)
    folder = os.path.dirname(path) or "."
    os.makedirs(folder, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".tmp-", suffix=".json", dir=folder)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(obj, fh, ensure_ascii=False, indent=indent)
            fh.write("\n")
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    return path


def read_json(path, default=None):
    """读 JSON；文件不存在返回 default，坏文件抛 ProtocolError。"""
    if not os.path.isfile(path):
        return default
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except ValueError as exc:
        raise ProtocolError("JSON 坏了：%s" % exc, code="E_INTERNAL", path=path) from exc
