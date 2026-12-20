# -*- coding: utf-8 -*-
"""连接层：引擎无关的作业协议 + 适配器 + 注册表。

对外只需要记三样东西：

    Task / Result      协议数据（protocol.py）
    Engine             适配器基类（base.py）
    JobRegistry        提交、查询、取消、列作业（registry.py）

内置适配器：
    mock                假引擎，测试用（mock.py）
    g09                 Gaussian 09（gaussian.py）
    pyscf               PySCF / gpu4pyscf，默认计算后端（pyscf.py）
"""

from __future__ import annotations

from . import protocol
from .base import (Engine, EngineError, EngineUnavailable, PreparedJob,
                   ProgressEvent, as_bool, common_option_spec)
from .protocol import (ERROR_CODES, JOB_TYPES, PROTOCOL_VERSION, Result, Status,
                       Task, error_result, ok_result)
from .registry import JobRecord, JobRegistry, default_engines, new_registry

__all__ = [
    "protocol", "Engine", "EngineError", "EngineUnavailable", "PreparedJob",
    "ProgressEvent", "as_bool", "common_option_spec",
    "Task", "Result", "Status", "ERROR_CODES", "JOB_TYPES", "PROTOCOL_VERSION",
    "ok_result", "error_result",
    "JobRegistry", "JobRecord", "default_engines", "new_registry",
]

__version__ = "0.1.0"
