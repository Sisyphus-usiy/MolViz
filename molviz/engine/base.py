# -*- coding: utf-8 -*-
"""引擎适配器的公共底座。

适配器只做三件事：把协议 Task 翻译成引擎自己的输入（prepare）、把引擎跑完
（run）、把引擎的原话翻译回协议 Result。这里放三者共用的类型与抽象类。

约定：
- prepare/run 是同步阻塞的，注册表在后台线程里调用；
- 取消靠 PreparedJob.cancel（threading.Event），引擎自己负责杀掉子进程；
- 适配器自己的错误抛 EngineError（带协议错误码），注册表会转成 failed 结果。
"""

from __future__ import annotations

import abc
import os
import threading
from dataclasses import dataclass, field

from . import protocol
from .protocol import PROTOCOL_VERSION, Result, Task

__all__ = [
    "EngineError", "EngineUnavailable", "ProgressEvent", "PreparedJob",
    "Engine", "common_option_spec", "as_bool",
]


class EngineError(RuntimeError):
    """适配器内部错误。code 用协议错误码，注册表据此生成 failed 结果。"""

    code = "E_INTERNAL"

    def __init__(self, message, detail="", code=None):
        super().__init__(message)
        if code:
            self.code = code if code in protocol.ERROR_CODES else "E_INTERNAL"
        self.detail = detail or ""


class EngineUnavailable(EngineError):
    """引擎没装/找不到可执行文件。"""

    code = "E_ENGINE_MISSING"


@dataclass
class ProgressEvent:
    """进度事件。fraction < 0 表示只知道在跑、不知道跑到几成。"""

    phase: str = "run"      # prepare | run | finalize
    fraction: float = -1.0
    message: str = ""
    step: int = 0
    state: str = "running"

    def to_dict(self):
        return {"phase": self.phase, "fraction": self.fraction,
                "message": self.message, "step": self.step, "state": self.state}


_SECRET_ENV_NAMES = {
    "GITHUB_PAT", "GITHUB_TOKEN", "GH_TOKEN", "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY", "DEEPSEEK_API_KEY", "MOLVIZ_AI_KEY",
    "HF_TOKEN", "HUGGINGFACE_TOKEN", "AWS_ACCESS_KEY_ID",
    "AWS_SECRET_ACCESS_KEY", "AZURE_OPENAI_API_KEY",
}
_SECRET_ENV_SUFFIXES = (
    "_TOKEN", "_SECRET", "_PASSWORD", "_PASSWD", "_API_KEY", "_ACCESS_KEY",
    "_PRIVATE_KEY", "_PAT", "_CREDENTIAL", "_CREDENTIALS", "_KEY",
)
_SECRET_ENV_MARKERS = ("TOKEN", "SECRET", "PASSWORD", "PASSWD", "API_KEY",
                       "ACCESS_KEY", "PRIVATE_KEY", "CREDENTIAL")


def _is_secret_env(name):
    """判断环境变量名是否像凭据；只按名字，不读值、不打印值。"""
    key = str(name).upper()
    if key in _SECRET_ENV_NAMES:
        return True
    if key.endswith(_SECRET_ENV_SUFFIXES):
        return True
    return any(marker in key for marker in _SECRET_ENV_MARKERS)


def redacted_env(env):
    """留档用的环境变量：凭据类一律写 ***，避免 prepared.json 泄露 key。"""
    out = {}
    for key, value in (env or {}).items():
        out[key] = "***" if _is_secret_env(key) else value
    return out


@dataclass(eq=False)
class PreparedJob:
    """prepare 的产物：一个已经铺好输入、知道怎么启动的作业。

    command 只在作业目录里留档（run/prepared.json），不进 task.json ——
    协议本身不认识引擎命令行。
    """

    task: Task
    workdir: str
    command: list = None          # argv；None 表示这个引擎不需要外部进程
    env: dict = field(default_factory=dict)
    meta: dict = field(default_factory=dict)
    cancel: threading.Event = field(default_factory=threading.Event, repr=False)

    @property
    def input_dir(self):
        return os.path.join(self.workdir, "input")

    @property
    def output_dir(self):
        return os.path.join(self.workdir, "output")

    @property
    def run_dir(self):
        return os.path.join(self.workdir, "run")

    def abspath(self, relpath):
        return os.path.join(self.workdir, str(relpath).replace("/", os.sep))

    def relpath(self, path):
        """转成作业目录内的相对路径（正斜杠），写进 result.json 用。"""
        rel = os.path.relpath(os.path.abspath(path), os.path.abspath(self.workdir))
        return rel.replace(os.sep, "/")

    def cancelled(self):
        return self.cancel.is_set()

    def to_dict(self):
        """留档用；meta 里下划线开头的是运行时对象（比如子进程句柄），跳过。"""
        meta = {k: v for k, v in self.meta.items()
                if not str(k).startswith("_") and isinstance(v, (str, int, float, bool, list, dict, type(None)))}
        return {
            "job_id": self.task.id,
            "engine": self.task.engine,
            "workdir": self.workdir,
            "command": list(self.command) if self.command else None,
            "env": redacted_env(self.env),
            "meta": meta,
        }


def as_bool(value, default=False):
    """把 JSON 里的开关值收敛成布尔。"""
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        return value.strip().lower() in ("1", "true", "yes", "on", "y", "是")
    return default


def common_option_spec():
    """两个引擎都认的附加选项（引擎无关语义）。UI 可以直接照着渲染控件。"""
    return {
        "solvent": {"type": "string", "default": "", "label": "溶剂",
                    "note": "空 = 气相；写引擎认识的溶剂名"},
        "dispersion": {"type": "enum", "values": ["none", "d3", "d3bj"], "default": "none",
                       "label": "色散校正"},
        "integral_grid": {"type": "enum", "values": ["default", "ultrafine"], "default": "default",
                          "label": "积分网格"},
        "scf_tight": {"type": "bool", "default": False, "label": "SCF 严收敛"},
        "calc_fc": {"type": "bool", "default": False, "label": "优化时现算 Hessian"},
        "nosymm": {"type": "bool", "default": False, "label": "不用对称性"},
        "stable": {"type": "bool", "default": False, "label": "先查波函数稳定性"},
        "guess_mix": {"type": "bool", "default": False, "label": "混合初始猜测"},
        "extra_keywords": {"type": "string", "default": "", "label": "附加关键字（引擎相关，谨慎）",
                           "engine_specific": True},
    }


class Engine(abc.ABC):
    """引擎适配器抽象基类。

    子类必须给出 name、capabilities()、prepare()、run()；cancel() 默认只是
    置位 PreparedJob.cancel 事件，真需要杀进程的引擎自己覆盖。
    """

    name = "base"
    protocol_version = PROTOCOL_VERSION

    def __init__(self, config=None):
        self.config = dict(config or {})

    # ---------- 自我介绍 ----------
    @abc.abstractmethod
    def capabilities(self):
        """返回能力描述（引擎无关词汇），供 UI/CLI 展示与实际可选值校验。"""
        raise NotImplementedError

    def health(self):
        """引擎现在能不能用。默认认为可用。"""
        return {"available": True, "detail": ""}

    # ---------- 生命周期 ----------
    @abc.abstractmethod
    def prepare(self, task, workdir):
        raise NotImplementedError

    @abc.abstractmethod
    def run(self, prepared, on_progress=None):
        raise NotImplementedError

    def cancel(self, prepared=None):
        """请求取消。返回 True 表示已发出取消请求。"""
        if prepared is None:
            return False
        prepared.cancel.set()
        return True

    # ---------- 便利 ----------
    def submit(self, task, workdir, on_progress=None):
        """prepare + run 一步到位（同步）。注册表按阶段分开调用，不用这个。"""
        prepared = self.prepare(task, workdir)
        return self.run(prepared, on_progress)

    @staticmethod
    def _emit(on_progress, event=None, **fields):
        """发进度；回调里抛异常不能影响作业本身。"""
        if on_progress is None:
            return
        if event is None:
            event = ProgressEvent(**fields)
        try:
            on_progress(event)
        except Exception:
            pass

    def describe(self):
        caps = self.capabilities()
        return "%s（%s）" % (caps.get("name", self.name),
                            "可用" if self.health().get("available") else "不可用")

    def __repr__(self):
        return "<%s %s>" % (type(self).__name__, self.name)
