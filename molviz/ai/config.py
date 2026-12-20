# -*- coding: utf-8 -*-
"""AI 配置：默认值 < ~/.molviz/ai.json < 环境变量。

示例 ~/.molviz/ai.json::

    {
      "base_url": "https://api.deepseek.com/v1",
      "api_key": "sk-...",
      "model": "deepseek-flash",
      "temperature": 0.2,
      "max_tokens": 2000,
      "timeout_s": 120
    }

环境变量（优先级高于文件）：MOLVIZ_AI_BASE_URL / MOLVIZ_AI_KEY /
MOLVIZ_AI_MODEL；MOLVIZ_AI_CONFIG 可改配置文件路径。
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass

DEFAULT_BASE_URL = "https://api.deepseek.com/v1"
DEFAULT_MODEL = "deepseek-flash"
DEFAULT_TEMPERATURE = 0.2
DEFAULT_MAX_TOKENS = 2000
DEFAULT_TIMEOUT_S = 120.0

ENV_BASE_URL = "MOLVIZ_AI_BASE_URL"
ENV_KEY = "MOLVIZ_AI_KEY"
ENV_MODEL = "MOLVIZ_AI_MODEL"
ENV_CONFIG = "MOLVIZ_AI_CONFIG"


def config_path():
    """配置文件默认位置：~/.molviz/ai.json（可用环境变量覆盖）。"""
    override = os.environ.get(ENV_CONFIG)
    if override:
        return os.path.abspath(os.path.expanduser(override))
    return os.path.join(os.path.expanduser("~"), ".molviz", "ai.json")


def effort_options(base_url):
    endpoint = base_url.strip().rstrip("/").lower()
    if endpoint in ("https://api.deepseek.com", "https://api.deepseek.com/v1"):
        return ("default", "none", "low", "high", "max")
    return ("default", "none", "minimal", "low", "medium", "high", "xhigh")


@dataclass
class AIConfig:
    base_url: str = DEFAULT_BASE_URL
    api_key: str = ""
    model: str = DEFAULT_MODEL
    temperature: float = DEFAULT_TEMPERATURE
    max_tokens: int = DEFAULT_MAX_TOKENS
    timeout_s: float = DEFAULT_TIMEOUT_S
    path: str = ""
    error: str = ""
    reasoning_effort: str = "default"

    @property
    def configured(self):
        return bool(self.api_key.strip())

    @property
    def endpoint(self):
        return self.base_url.rstrip("/") + "/chat/completions"

    def public(self):
        """不含 api_key 的摘要，方便界面/日志展示。"""
        return {
            "base_url": self.base_url,
            "model": self.model,
            "reasoning_effort": self.reasoning_effort,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "timeout_s": self.timeout_s,
            "configured": self.configured,
            "path": self.path,
            "error": self.error,
        }


def _text(value, default=""):
    if value is None:
        return default
    return str(value).strip() or default


def _number(value, default, cast):
    if value is None:
        return default
    try:
        return cast(value)
    except (TypeError, ValueError):
        return default


def load_config(path=None, env=None):
    """读取配置；文件缺失/损坏都不抛异常，而是把原因放进 cfg.error。"""
    env = os.environ if env is None else env
    path = os.path.abspath(os.path.expanduser(path)) if path else config_path()
    cfg = AIConfig(path=path)
    data = {}
    if os.path.isfile(path):
        loaded = None
        try:
            with open(path, "r", encoding="utf-8-sig") as fh:
                loaded = json.load(fh)
        except Exception as exc:  # noqa: BLE001
            cfg.error = "读取配置失败：%s" % exc
        if isinstance(loaded, dict):
            data = loaded
        elif loaded is not None:
            cfg.error = "配置文件顶层必须是 JSON 对象"

    cfg.base_url = _text(data.get("base_url") or data.get("base"), cfg.base_url)
    cfg.api_key = _text(data.get("api_key") or data.get("key"), "")
    cfg.model = _text(data.get("model"), cfg.model)
    cfg.reasoning_effort = _text(data.get("reasoning_effort"), "default") or "default"
    cfg.temperature = _number(data.get("temperature"), cfg.temperature, float)
    cfg.max_tokens = _number(data.get("max_tokens"), cfg.max_tokens, int)
    cfg.timeout_s = _number(data.get("timeout_s"), cfg.timeout_s, float)

    if env.get(ENV_BASE_URL):
        cfg.base_url = _text(env.get(ENV_BASE_URL), cfg.base_url)
    if env.get(ENV_KEY):
        cfg.api_key = _text(env.get(ENV_KEY), cfg.api_key)
    if env.get(ENV_MODEL):
        cfg.model = _text(env.get(ENV_MODEL), cfg.model)

    if not cfg.base_url:
        cfg.base_url = DEFAULT_BASE_URL
    if not cfg.model:
        cfg.model = DEFAULT_MODEL
    return cfg


def save_config(base_url=None, api_key=None, model=None, path=None, extra=None):
    """把 base_url / api_key / model 合并写进配置文件（界面「保存」用）。

    规则：
    - 文件里其它键（temperature / max_tokens / 用户自己加的备注）原样保留；
    - base_url / model 传空值视为「不修改」；api_key 传空串表示清空；
    - 原子写：先写 <path>.tmp，fsync 后 os.replace 覆盖，避免写一半留下坏文件。

    返回写入后的绝对路径；失败抛 OSError，由调用方转成界面提示。
    """
    target = os.path.abspath(os.path.expanduser(path)) if path else config_path()
    data = {}
    if os.path.isfile(target):
        loaded = None
        try:
            with open(target, "r", encoding="utf-8-sig") as fh:
                loaded = json.load(fh)
        except Exception:  # noqa: BLE001 - 旧文件坏了也允许保存时重写
            loaded = None
        if isinstance(loaded, dict):
            data = dict(loaded)

    if isinstance(extra, dict):
        for key, value in extra.items():
            if key not in ("base_url", "api_key", "model"):
                data[key] = value
    if base_url is not None and str(base_url).strip():
        data["base_url"] = str(base_url).strip()
    if model is not None and str(model).strip():
        data["model"] = str(model).strip()
    if api_key is not None:
        data["api_key"] = str(api_key).strip()

    folder = os.path.dirname(target)
    if folder and not os.path.isdir(folder):
        os.makedirs(folder, exist_ok=True)
    tmp = target + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(data, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
        fh.flush()
        os.fsync(fh.fileno())
    try:
        os.replace(tmp, target)
    except OSError:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise
    return target
