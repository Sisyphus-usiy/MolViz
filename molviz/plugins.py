"""Explicitly loaded, trusted local plugins with per-instance registries."""

import importlib.util
import logging
from pathlib import Path
import re
import sys
from threading import RLock
from uuid import uuid4

from .engine.base import Engine

API_VERSION = 1
BUILTIN_ENGINES = frozenset({"mock", "g09", "pyscf", "remote"})
BUILTIN_PARSERS = frozenset({".gjf", ".com", ".inp", ".xyz", ".pdb", ".mol", ".sdf"})
BUILTIN_EXPORTERS = frozenset({"molden", "csv", "xyz", "json", "pdb", "sdf"})
_NAME = re.compile(r"[a-z][a-z0-9_-]*")


class PluginError(ValueError):
    pass


class PluginRegistry:
    version = API_VERSION

    def __init__(self):
        self._lock = RLock()
        self._engines = {}
        self._parsers = {}
        self._exporters = {}
        self._owners = {}  # (kind, normalized key) -> (import name, module)

    def _register(self, table, builtin, name, handler, *, extension=False):
        name = name.strip().lower()
        key = name.lstrip(".") if extension else name
        if extension:
            name = "." + key
        if not _NAME.fullmatch(key) or not callable(handler):
            raise PluginError("无效的插件名称或注册函数 %r" % name)
        with self._lock:
            if name in builtin or name in table:
                raise PluginError("插件名称 %r 已占用" % name)
            table[name] = handler

    def register_engine(self, name, factory):
        self._register(self._engines, BUILTIN_ENGINES, name, factory)

    def register_parser(self, ext, func):
        self._register(self._parsers, BUILTIN_PARSERS, ext, func, extension=True)

    def register_exporter(self, name, func):
        self._register(self._exporters, BUILTIN_EXPORTERS, name, func)

    @staticmethod
    def _engine(name, factory):
        engine = factory()
        if not isinstance(engine, Engine) or engine.name != name:
            raise PluginError("引擎工厂 %r 必须返回同名 Engine" % name)
        return engine

    def install_engines(self, registry):
        with self._lock:
            items = list(self._engines.items())
        engines = [self._engine(name, factory) for name, factory in items]
        for engine in engines:
            registry.register(engine, replace=False)

    def parser(self, ext):
        with self._lock:
            return self._parsers.get(ext.lower())

    def exporter(self, name):
        with self._lock:
            return self._exporters.get(name.lower())

    def list(self):
        with self._lock:
            return {"version": self.version, "engines": sorted(self._engines),
                    "parsers": sorted(self._parsers), "exporters": sorted(self._exporters)}

    @staticmethod
    def _retire(name, module):
        """Optional unregister() is called once, after the last binding goes away."""
        try:
            cleanup = vars(module).get("unregister")
            if callable(cleanup):
                cleanup()
        except (Exception, SystemExit):
            logging.getLogger(__name__).warning("Plugin cleanup failed for %s", name, exc_info=True)
        finally:
            if sys.modules.get(name) is module:
                del sys.modules[name]

    def load(self, filename, *, force=False):
        path = Path(filename).resolve()
        name = "_molviz_plugin_" + uuid4().hex
        try:
            if path.suffix.lower() != ".py" or not path.is_file():
                raise PluginError("需要本地 .py 文件")
            spec = importlib.util.spec_from_file_location(name, path)
            if spec is None or spec.loader is None:
                raise PluginError("无法创建本地插件加载器")
            module = importlib.util.module_from_spec(spec)
            sys.modules[name] = module
            # Timestamp-based bytecode can be stale after a same-size edit.
            exec(compile(path.read_bytes(), str(path), "exec"), module.__dict__)
            register = getattr(module, "register", None)
            if not callable(register):
                raise PluginError("缺少 register(api)")
            staged = PluginRegistry()
            register(_Registration(staged))
            for engine, factory in staged._engines.items():
                self._engine(engine, factory)
            with self._lock:
                tables = (("engine", self._engines, staged._engines),
                          ("parser", self._parsers, staged._parsers),
                          ("exporter", self._exporters, staged._exporters))
                for _, current, pending in tables:
                    overlap = current.keys() & pending.keys()
                    if overlap and not force:
                        raise PluginError("插件名称已占用：" + ", ".join(sorted(overlap)))
                candidates = dict(self._owners.values())
                candidates[name] = module
                for kind, current, pending in tables:
                    current.update(pending)
                    for key in pending:
                        self._owners[kind, key] = (name, module)
                for active, _ in self._owners.values():
                    candidates.pop(active, None)
        except (Exception, SystemExit) as exc:
            sys.modules.pop(name, None)
            raise PluginError("%s：%s：%s" % (path, type(exc).__name__, exc)) from None
        # Cleanup runs outside the transaction and the registry lock.
        for old_name, old_module in candidates.items():
            self._retire(old_name, old_module)
        return staged.list()


class _Registration:
    """Only registration hooks and version are supplied to register(api)."""

    def __init__(self, staged):
        self.version = API_VERSION
        self.register_engine = staged.register_engine
        self.register_parser = staged.register_parser
        self.register_exporter = staged.register_exporter
