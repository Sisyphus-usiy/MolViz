# -*- coding: utf-8 -*-
"""AI 接入层：配置、OpenAI 兼容客户端、工具集合、function calling 循环。

只依赖标准库（HTTP 用 urllib），不引入任何第三方包。
"""

from .config import AIConfig, config_path, load_config
from .client import AIClient, AIError, urllib_transport
from .agent import Agent

__all__ = [
    "AIConfig", "config_path", "load_config",
    "AIClient", "AIError", "urllib_transport",
    "Agent",
]
