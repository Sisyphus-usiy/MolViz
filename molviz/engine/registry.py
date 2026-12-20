# -*- coding: utf-8 -*-
"""作业注册表：内存索引 + 磁盘作业目录，是连接层对外的门面。

职责很窄，但每一条都有用：

- 用文件系统原子占用（O_CREAT|O_EXCL 的 gen-N.claim）给 <root>/<job_id> 建立
  跨进程所有权，同根同 ID 同时提交只有一方能拿到；失败方立即 E_EXISTS（退出码 4）；
- 每次运行一个隔离目录 <job>/runs/<run_id>/，task/status/result/input/output 全在
  自己代次的目录里，绝不和上一次运行混写；
- result.json 只在作业终止时发布一次：先校验 run_id 与产物（存在、非空、不越界），
  再把“作业根视角”的副本原子写到 <job>/result.json；旧代次结果不会被当成新结果；
- 取消只是置位事件 + 让引擎杀进程，最终仍由 run() 返回 cancelled 结果。

旧格式目录（没有 claims/ 所有权标记）按只读历史处理：list/status/result 可读，
不迁移、不删除、不覆盖；同一 ID 想重算请换一个 task.id。

线程模型：submit 立即返回，状态由后台线程推进；wait/result 阻塞等终态。
注册表本身可以被多个线程同时调用（锁只保护索引与状态写入）。
"""

from __future__ import annotations

import copy
import hashlib
import os
import re
import secrets
import shutil
import socket
import tempfile
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field

if os.name == "nt":                                         # pragma: no cover
    import msvcrt
else:                                                       # pragma: no cover
    import fcntl

from . import protocol
from .base import Engine, EngineError, PreparedJob
from .protocol import (Result, Status, Task, error_result, job_paths,
                       ensure_job_dirs, read_json, utcnow, write_json_atomic)

__all__ = ["JobRegistry", "JobRecord", "default_engines", "new_registry"]

_TERMINAL = set(protocol.TERMINAL_STATES)

_RUNS_DIR = "runs"
_CLAIMS_DIR = "claims"
_RUN_SCHEMA = "molviz.run/1"
_RUN_SCHEMA_VERSION = 1
_CLAIM_RE = re.compile(r"^gen-(\d+)\.claim$")
_ARCHIVE_ID = re.compile(r"run-(\d{4,})-\d{8}T\d{6}Z-[0-9a-f]{6}")
_LOCK_TIMEOUT = 30.0


@contextmanager
def _job_lock(root, job_id, timeout=_LOCK_TIMEOUT):
    """同一作业的跨进程元数据锁。

    认领新代次、切换 owner、发布根镜像都必须在这把锁里做。锁文件按作业根
    和 job_id 哈希后放在系统临时目录，不污染作业目录，也不会被
    list_persisted_jobs 当成作业。
    """
    # 锁文件放在系统临时目录，不放在作业根里：Windows 上打开着的文件删不掉，
    # 测试/清理逻辑用 TemporaryDirectory 回收作业根时会被残留锁文件卡住。
    # 文件名把 root 和 job_id 一起哈希，不同作业根之间不会串锁。
    folder = os.environ.get("MOLVIZ_LOCK_DIR") or os.path.join(
        tempfile.gettempdir(), "molviz-registry-locks")
    os.makedirs(folder, exist_ok=True)
    key = os.path.normcase(os.path.abspath(root)) + "\0" + str(job_id)
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:32]
    path = os.path.join(folder, digest + ".lock")
    fd = os.open(path, os.O_CREAT | os.O_RDWR, 0o644)
    acquired = False
    deadline = time.monotonic() + timeout
    try:
        while True:
            try:
                if os.name == "nt":                         # pragma: no cover
                    os.lseek(fd, 0, os.SEEK_SET)
                    msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                else:                                       # pragma: no cover
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                acquired = True
                break
            except OSError:
                if time.monotonic() >= deadline:
                    raise protocol.ProtocolError(
                        "作业 %r 的目录锁等待超时（%s）" % (job_id, path),
                        code="E_EXISTS", path=path)
                time.sleep(0.01)
        yield
    finally:
        if acquired:
            try:
                if os.name == "nt":                         # pragma: no cover
                    os.lseek(fd, 0, os.SEEK_SET)
                    msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
                else:                                       # pragma: no cover
                    fcntl.flock(fd, fcntl.LOCK_UN)
            except OSError:
                pass
        try:
            os.close(fd)
        except OSError:
            pass


def _read_bytes(path):
    """读原始字节用于回滚；文件不存在返回 None，其它 IO 错误不吞掉。"""
    try:
        with open(path, "rb") as fh:
            return fh.read()
    except FileNotFoundError:
        return None


def _restore_bytes(path, payload):
    """恢复一个文件的原始字节；payload=None 表示删掉它。"""
    if payload is None:
        try:
            os.remove(path)
        except OSError:
            pass
        return
    folder = os.path.dirname(path) or "."
    os.makedirs(folder, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".restore-", dir=folder)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(payload)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


# ------------------------------------------------------------------ 小工具
def _job_dir(root, job_id):
    return os.path.join(os.path.abspath(root), job_id)


def _run_paths(job_dir, run_id):
    """一次运行自己的目录布局。引擎只看见这一层，看不见别的代次。"""
    base = os.path.join(job_dir, _RUNS_DIR, run_id)
    return {
        "root": job_dir,
        "dir": base,
        "task": os.path.join(base, "task.json"),
        "status": os.path.join(base, "status.json"),
        "result": os.path.join(base, "result.json"),
        "input": os.path.join(base, "input"),
        "output": os.path.join(base, "output"),
        "run": os.path.join(base, "run"),
    }


def _new_run_id(generation):
    stamp = utcnow().replace("-", "").replace(":", "")     # 20261210T111026Z
    return "run-%04d-%s-%s" % (int(generation), stamp, secrets.token_hex(3))


def _read_doc(path):
    """读元数据；坏了当没有，不能让阅读路径崩掉。"""
    try:
        data = read_json(path, default=None)
    except Exception:                                        # noqa: BLE001
        return None
    return data if isinstance(data, dict) else None


def _list_claims(job_dir):
    """返回 [(generation, claim_path)]，按代次升序。"""
    folder = os.path.join(job_dir, _CLAIMS_DIR)
    try:
        names = os.listdir(folder)
    except OSError:
        return []
    out = []
    for name in names:
        matched = _CLAIM_RE.match(name)
        if matched:
            out.append((int(matched.group(1)), os.path.join(folder, name)))
    out.sort(key=lambda item: item[0])
    return out


def _find_run(job_dir, generation):
    """按代次找运行记录；找不到返回 (None, None)。"""
    folder = os.path.join(job_dir, _RUNS_DIR)
    try:
        names = sorted(os.listdir(folder), reverse=True)
    except OSError:
        return None, None
    for name in names:
        base = os.path.join(folder, name)
        if not os.path.isdir(base):
            continue
        meta = _read_doc(os.path.join(base, "run.json"))
        if not meta:
            continue
        try:
            if int(meta.get("generation") or 0) == int(generation):
                return name, meta
        except (TypeError, ValueError):
            continue
    return None, None


def _read_owner(job_dir):
    data = _read_doc(os.path.join(job_dir, "owner.json"))
    return data or {}


def _owner_doc(job_id, job_dir, run_id, generation, state, created_at):
    return {
        "schema": _RUN_SCHEMA,
        "schema_version": _RUN_SCHEMA_VERSION,
        "job_id": job_id,
        "run_id": run_id,
        "generation": int(generation),
        "state": str(state or ""),
        "job_dir": job_dir,
        "workdir": os.path.join(job_dir, _RUNS_DIR, run_id),
        "pid": os.getpid(),
        "host": socket.gethostname(),
        "created_at": created_at,
        "updated_at": utcnow(),
    }


def _status_doc(status, run_id, generation):
    """status.json 里必须能看出属于哪一次运行。"""
    data = status.to_dict()
    data["run_id"] = run_id
    data["generation"] = int(generation)
    return data


def _task_doc(task, run_id, generation):
    data = task.to_dict()
    data["run_id"] = run_id
    data["generation"] = int(generation)
    return data


def _status_from_doc(data):
    status = Status.from_dict(data)
    status.run_id = str(data.get("run_id") or "")
    try:
        status.generation = int(data.get("generation") or 0)
    except (TypeError, ValueError):
        status.generation = 0
    return status


def _result_from_doc(data):
    result = Result.from_dict(data)
    result.run_id = str(result.extra.get("run_id") or "")
    return result


def _owner_run_id(owner):
    return str((owner or {}).get("run_id") or "")


def _run_doc(job_dir, run_id, name):
    if not run_id:
        return None
    return _read_doc(os.path.join(job_dir, _RUNS_DIR, run_id, name))


def _result_for_owner(job_dir, owner):
    """按 owner 精确取当前代次结果；不接受没有 run_id 的旧根副本。"""
    run_id = _owner_run_id(owner)
    if not run_id:
        return None
    run_base = os.path.join(job_dir, _RUNS_DIR, run_id)
    for base in (run_base, job_dir):
        data = _read_doc(os.path.join(base, "result.json"))
        if data is not None and str(data.get("run_id") or "") == run_id:
            result = _result_from_doc(data)
            if base == run_base and result.state in ("failed", "cancelled"):
                # Non-success has no job-root output/run aliases. Mirror the
                # same job-root-relative projection returned at finalization.
                return _prefix_run_paths(result, run_id)
            return result
    return None


def _status_for_owner(job_dir, owner, fallback_engine=""):
    """当前 owner 对应的状态：本代 status 优先，根镜像只在 run_id 精确匹配时用。"""
    run_id = _owner_run_id(owner)
    try:
        generation = int((owner or {}).get("generation") or 0)
    except (TypeError, ValueError):
        generation = 0
    if run_id:
        for base in (os.path.join(job_dir, _RUNS_DIR, run_id), job_dir):
            data = _read_doc(os.path.join(base, "status.json"))
            if data is not None and str(data.get("run_id") or "") == run_id:
                return _status_from_doc(data)
        status = Status(job_id=os.path.basename(job_dir), engine=fallback_engine,
                        state="queued", phase="", message="已排队", progress=0.0)
        status.run_id = run_id
        status.generation = generation
        return status
    return None


def _within(path, root):
    try:
        return os.path.commonpath([os.path.normcase(os.path.abspath(path)),
                                   os.path.normcase(os.path.abspath(root))]) \
            == os.path.normcase(os.path.abspath(root))
    except ValueError:
        return False


def _iter_result_paths(result):
    """结果里所有“指到一个文件”的字段：log、几何、artifacts、modes、cubes。"""
    seen = set()

    def emit(name, value):
        if not value:
            return
        text = str(value)
        if text in seen:
            return
        seen.add(text)
        yield name, text

    yield from emit("log_path", result.log_path)
    geometry = result.geometry if isinstance(result.geometry, dict) else {}
    yield from emit("geometry.final", geometry.get("final"))
    yield from emit("geometry.trajectory", geometry.get("trajectory"))
    for index, item in enumerate(result.artifacts or ()):
        if isinstance(item, dict):
            yield from emit("artifacts[%d].path" % index, item.get("path"))
    extra = result.extra if isinstance(result.extra, dict) else {}
    yield from emit("extra.modes_path", extra.get("modes_path"))
    cubes = extra.get("cubes")
    if isinstance(cubes, (list, tuple)):
        for index, item in enumerate(cubes):
            if isinstance(item, dict):
                yield from emit("extra.cubes[%d].path" % index, item.get("path"))


def _resolve_inside(workdir, relpath):
    text = str(relpath).replace("\\", "/")
    if os.path.isabs(text):
        return os.path.abspath(text)
    return os.path.abspath(os.path.join(workdir, *[part for part in text.split("/") if part]))


def _check_result(record, result):
    """发布前校验：代次对得上、状态是终态、产物真实存在且不越界。"""
    problems = []
    declared = str(result.extra.get("run_id") or "")
    if declared and declared != record.run_id:
        problems.append("result.run_id=%r 不是当前代次 %r（旧代次产物，拒绝发布）"
                        % (declared, record.run_id))
    if result.state not in _TERMINAL:
        problems.append("result.state=%r 不是终态" % (result.state,))

    workdir = os.path.abspath(record.paths["dir"])
    if result.state == "done":
        for key in ("input", "output"):
            if not os.path.isdir(record.paths[key]):
                problems.append("成功结果的 %s 目录不存在" % key)
    for name, value in _iter_result_paths(result):
        target = _resolve_inside(workdir, value)
        if not _within(target, workdir):
            problems.append("%s 指到本次 run 目录之外：%s" % (name, value))
            continue
        if not os.path.isfile(target):
            problems.append("%s 不存在：%s" % (name, value))
            continue
        try:
            if os.path.getsize(target) <= 0:
                problems.append("%s 是空文件：%s" % (name, value))
        except OSError as exc:
            problems.append("%s 读不到大小：%s（%s）" % (name, value, exc))
    return problems


def _publish_result(result):
    """返回一份作业根 result.json 的副本；相对路径保持引擎原样（相对作业根）。"""
    published = Result.from_dict(result.to_dict(), strict=False)
    published.extra = copy.deepcopy(result.extra)
    return published


def _prefix_run_paths(result, run_id):
    """兼容视图发布失败时，退回 runs/<run_id>/...：路径仍指向本次 run 的已验证产物。"""
    prefix = "%s/%s/" % (_RUNS_DIR, run_id)

    def fixed(value):
        if not value:
            return value
        text = str(value)
        if os.path.isabs(text):
            return text
        rel = text.replace("\\", "/").lstrip("/")
        while rel.startswith("./"):
            rel = rel[2:]
        return rel if rel.startswith(prefix) else prefix + rel

    result.log_path = fixed(result.log_path)
    geometry = dict(result.geometry) if isinstance(result.geometry, dict) else {}
    geometry["final"] = fixed(geometry.get("final"))
    geometry["trajectory"] = fixed(geometry.get("trajectory"))
    result.geometry = geometry
    artifacts = []
    for item in result.artifacts or ():
        if isinstance(item, dict):
            copied = dict(item)
            copied["path"] = fixed(copied.get("path"))
            artifacts.append(copied)
    result.artifacts = artifacts
    extra = result.extra if isinstance(result.extra, dict) else {}
    if extra.get("modes_path"):
        extra["modes_path"] = fixed(extra.get("modes_path"))
    cubes = extra.get("cubes")
    if isinstance(cubes, (list, tuple)):
        copied_cubes = []
        for item in cubes:
            if isinstance(item, dict):
                copied = dict(item)
                copied["path"] = fixed(copied.get("path"))
                copied_cubes.append(copied)
        extra["cubes"] = copied_cubes
    return result
    return result


def _clone_tree(src, dst):
    """把一次 run 的目录镜像到作业根；优先硬链接，失败才复制。"""
    for base, _dirs, files in os.walk(src):
        rel = os.path.relpath(base, src)
        target = dst if rel == "." else os.path.join(dst, rel)
        os.makedirs(target, exist_ok=True)
        for name in files:
            source = os.path.join(base, name)
            dest = os.path.join(target, name)
            try:
                os.link(source, dest)
            except OSError:
                shutil.copy2(source, dest)


def _swap_dir(src, dst):
    """用 src 替换 dst；Windows 上先把旧目录改名挪开，避免非空目录 rename 失败。"""
    stale = dst + ".old-" + secrets.token_hex(3)
    moved = False
    if os.path.lexists(dst):
        os.replace(dst, stale)
        moved = True
    try:
        os.replace(src, dst)
    except BaseException:
        if moved:
            try:
                os.replace(stale, dst)
            except OSError:
                pass
        raise
    if moved:
        shutil.rmtree(stale, ignore_errors=True)


def _publish_view(record):
    """把当前 run 的 input/output/run 发布到作业根，供只认旧布局的调用方读取。

    runs/<run_id>/ 仍是唯一真相；作业根这三层只是“当前代次”的硬链接视图，
    每次终态整体替换，旧代次的文件不会混进来。input/output/run 缺失时发布空目录。
    """
    job_dir = record.job_dir
    staging = os.path.join(job_dir, ".publish-%s-%s"
                           % (record.run_id, secrets.token_hex(3)))
    try:
        os.makedirs(staging)
        for name in ("input", "output", "run"):
            source = record.paths.get(name)
            target = os.path.join(staging, name)
            if source and os.path.isdir(source):
                os.makedirs(target)
                _clone_tree(source, target)
            else:
                os.makedirs(target)
        for name in ("input", "output", "run"):
            _swap_dir(os.path.join(staging, name), os.path.join(job_dir, name))
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def _clear_view(job_dir):
    """删除作业根的旧布局视图（只动 input/output/run 三个镜像目录）。"""
    for name in ("input", "output", "run"):
        path = os.path.join(job_dir, name)
        if os.path.isdir(path):
            shutil.rmtree(path, ignore_errors=True)



# ------------------------------------------------------------------ 记录
@dataclass
class JobRecord:
    """一个作业的内存态。status 是唯一真相，result 到终态才有。"""

    task: Task
    paths: dict                 # 本次 run 的目录（引擎工作目录）
    status: Status
    cancel_event: threading.Event = field(default_factory=threading.Event, repr=False)
    prepared: PreparedJob = None
    result: Result = None
    thread: threading.Thread = None
    submitted_at: str = ""
    last_write: float = 0.0
    job_dir: str = ""
    run_id: str = ""
    generation: int = 0
    root_paths: dict = field(default_factory=dict)
    created_at: str = ""


class JobRegistry:
    """作业门面。root 下每个作业一个目录，每次运行再一个 runs/<run_id>。"""

    def __init__(self, root, engines=None):
        self.root = os.path.abspath(root or os.path.join(os.getcwd(), "molviz_jobs"))
        os.makedirs(self.root, exist_ok=True)
        self._engines = {}
        self._jobs = {}
        self._lock = threading.RLock()
        for engine in engines or ():
            self.register(engine)

    # ---------------------------------------------------------------- 引擎
    def register(self, engine, replace=True):
        if not isinstance(engine, Engine):
            raise protocol.ProtocolError("register() 需要 Engine 实例：%r" % (engine,),
                                         code="E_USAGE")
        name = engine.name
        with self._lock:
            if name in self._engines and not replace:
                raise protocol.ProtocolError("引擎 %r 已注册" % name, code="E_EXISTS")
            self._engines[name] = engine
        return engine

    def engine(self, name):
        with self._lock:
            engine = self._engines.get(name)
        if engine is None:
            raise protocol.ProtocolError(
                "没有注册名为 %r 的引擎（已注册：%s）"
                % (name, ", ".join(self.engine_names()) or "无"), code="E_ENGINE_MISSING")
        return engine

    def engine_names(self):
        with self._lock:
            return sorted(self._engines)

    def engines(self):
        with self._lock:
            items = list(self._engines.values())
        return [engine.capabilities() for engine in items]

    def describe_engines(self):
        with self._lock:
            items = list(self._engines.values())
        out = []
        for engine in items:
            caps = engine.capabilities()
            health = engine.health()
            out.append({"name": engine.name, "available": bool(health.get("available")),
                        "detail": health.get("detail", ""),
                        "protocol_version": caps.get("protocol_version"),
                        "job_types": caps.get("job_types", [])})
        return out

    # ---------------------------------------------------------------- 提交
    def submit(self, task, wait=False, timeout=None, on_progress=None, overwrite=False):
        """校验并提交任务。wait=True 时直接返回终态 Result，否则返回 Status。

        跨进程所有权：认领代次、写代次目录、切换 owner 全部在同一把作业锁内。
        owner 是提交点，永远最后写；在它之前失败只会清掉本次新建的 claim/run，
        旧 owner 和旧根结果原样保留。
        """
        task.check()
        job_id = task.id
        job_dir = _job_dir(self.root, job_id)
        root_paths = job_paths(self.root, job_id)
        os.makedirs(self.root, exist_ok=True)

        with _job_lock(self.root, job_id):
            with self._lock:
                existing = self._jobs.get(job_id)
                if existing is not None and not existing.status.finished:
                    raise protocol.ProtocolError("作业 %r 正在运行，不能重复提交" % job_id,
                                                 code="E_EXISTS", path=existing.paths["status"])

            created = False
            try:
                os.mkdir(job_dir)
                created = True
            except FileExistsError:
                if not os.path.isdir(job_dir):
                    raise protocol.ProtocolError(
                        "作业 %r 的路径已存在但不是目录：%s" % (job_id, job_dir),
                        code="E_EXISTS", path=job_dir)

            owner_path = os.path.join(job_dir, "owner.json")
            prev_owner_bytes = None if created else _read_bytes(owner_path)
            prev_root_bytes = {name: (None if created else _read_bytes(root_paths[name]))
                               for name in ("task", "status")}
            try:
                generation, claim_path = self._claim(job_dir, job_id, created, overwrite)
            except BaseException:
                if created:
                    self._release_claim(job_dir, None, None, True)
                raise

            run_id = _new_run_id(generation)
            run_paths = _run_paths(job_dir, run_id)
            submitted_at = utcnow()
            try:
                os.makedirs(run_paths["dir"])
                ensure_job_dirs(run_paths)
                status = Status(job_id=job_id, engine=task.engine, state="queued",
                                phase="", message="已排队", progress=0.0)
                status.run_id = run_id
                status.generation = generation
                task_doc = _task_doc(task, run_id, generation)
                status_doc = _status_doc(status, run_id, generation)
                # 先把这一代写完整：run 目录是唯一真相，owner 只是指向它的指针。
                write_json_atomic(run_paths["task"], task_doc)
                write_json_atomic(run_paths["status"], status_doc)
                write_json_atomic(os.path.join(run_paths["dir"], "run.json"),
                                  _owner_doc(job_id, job_dir, run_id, generation,
                                             "queued", submitted_at))
                # 根 task/status 是当前代次的镜像，先写；owner 最后切换。
                write_json_atomic(root_paths["task"], task_doc)
                write_json_atomic(root_paths["status"], status_doc)
                write_json_atomic(owner_path,
                                  _owner_doc(job_id, job_dir, run_id, generation,
                                             "queued", submitted_at))
            except BaseException:
                # owner 可能已经切过去（故障注入点就在 owner 写入），不能留下悬空指针。
                _restore_bytes(owner_path, prev_owner_bytes)
                for name, payload in prev_root_bytes.items():
                    _restore_bytes(root_paths[name], payload)
                self._release_claim(job_dir, claim_path, run_paths["dir"], created)
                raise

            record = JobRecord(task=task, paths=run_paths, status=status,
                               submitted_at=submitted_at, last_write=time.time(),
                               job_dir=job_dir, run_id=run_id, generation=generation,
                               root_paths=root_paths, created_at=submitted_at)
            with self._lock:
                self._jobs[job_id] = record
                thread = threading.Thread(target=self._execute, args=(record, on_progress),
                                          name="molviz-job-%s" % job_id, daemon=True)
                record.thread = thread
                thread.start()

        if wait:
            return self.wait(job_id, timeout=timeout)
        return status

    def _claim(self, job_dir, job_id, created, overwrite):
        """原子占一个代次。返回 (generation, claim_path)。"""
        claims_dir = os.path.join(job_dir, _CLAIMS_DIR)
        if not created and not os.path.isdir(claims_dir):
            legacy = any(os.path.exists(os.path.join(job_dir, name))
                         for name in ("task.json", "status.json", "result.json",
                                      "input", "output", "run"))
            if legacy:
                raise protocol.ProtocolError(
                    "作业 %r 是旧格式目录（没有所有权标记），按只读历史处理，不迁移也不覆盖；"
                    "请换一个 task.id（或手工复制到新目录）" % job_id,
                    code="E_EXISTS", path=job_dir)
            raise protocol.ProtocolError(
                "作业 %r 的目录已存在但没有所有权标记（可能另一个进程正在创建）；"
                "请换一个 task.id 或稍后重试" % job_id,
                code="E_EXISTS", path=job_dir)

        os.makedirs(claims_dir, exist_ok=True)
        claims = _list_claims(job_dir)
        if not claims:
            generation = 1
        else:
            current, current_path = claims[-1]
            run_id, meta = _find_run(job_dir, current)
            state = str((meta or {}).get("state") or "")
            if state not in _TERMINAL:
                raise protocol.ProtocolError(
                    "作业 %r 正在运行或状态未知（第 %d 代 %s，state=%r），不能重复提交；"
                    "等它结束，或换一个 task.id" % (job_id, current, run_id or "?", state or "unknown"),
                    code="E_EXISTS", path=current_path)
            if not overwrite:
                raise protocol.ProtocolError(
                    "作业 %r 已经有历史（第 %d 代 %s，%s）；换个 task.id 或传 overwrite=True"
                    % (job_id, current, run_id or "?", state),
                    code="E_EXISTS", path=current_path)
            generation = current + 1

        claim_path = os.path.join(claims_dir, "gen-%04d.claim" % generation)
        try:
            fd = os.open(claim_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        except FileExistsError:
            raise protocol.ProtocolError(
                "作业 %r 的第 %d 代刚被另一个进程占用（%s）；这是跨进程所有权保护，"
                "请换一个 task.id 或稍后重试" % (job_id, generation, claim_path),
                code="E_EXISTS", path=claim_path)
        try:
            payload = ("%s generation=%d pid=%d job=%s\n"
                       % (utcnow(), generation, os.getpid(), job_id))
            os.write(fd, payload.encode("utf-8", "replace"))
        finally:
            os.close(fd)
        return generation, claim_path

    @staticmethod
    def _release_claim(job_dir, claim_path, run_dir, created):
        """只清理本次 submit 自己刚建的东西；已有目录/旧代次一律不动。"""
        try:
            if run_dir and os.path.isdir(run_dir):
                shutil.rmtree(run_dir, ignore_errors=True)
        except OSError:
            pass
        try:
            if claim_path and os.path.isfile(claim_path):
                os.remove(claim_path)
        except OSError:
            pass
        if not created:
            return
        try:
            claims_dir = os.path.join(job_dir, _CLAIMS_DIR)
            runs_dir = os.path.join(job_dir, _RUNS_DIR)
            if os.path.isdir(claims_dir) and not os.listdir(claims_dir):
                os.rmdir(claims_dir)
            if os.path.isdir(runs_dir) and not os.listdir(runs_dir):
                os.rmdir(runs_dir)
            os.rmdir(job_dir)
        except OSError:
            pass

    def _execute(self, record, on_progress):
        task = record.task
        paths = record.paths

        def report(event):
            self._progress(record, event)
            if on_progress is not None:
                try:
                    on_progress(event)
                except Exception:
                    pass

        try:
            engine = self.engine(task.engine)
            health = engine.health()
            if not health.get("available"):
                raise EngineError(health.get("detail") or "引擎不可用",
                                  code="E_ENGINE_MISSING")
            self._set_status(record, state="running", phase="prepare",
                             message="准备输入", progress=0.0, force=True)
            prepared = engine.prepare(task, paths["dir"])
            if not isinstance(prepared, PreparedJob):
                raise EngineError("引擎 %r 的 prepare() 没有返回 PreparedJob" % engine.name)
            prepared.cancel = record.cancel_event
            record.prepared = prepared
            write_json_atomic(os.path.join(paths["run"], "prepared.json"), prepared.to_dict())

            if record.cancel_event.is_set():
                result = error_result(task, "E_CANCELLED", "作业在准备阶段被取消",
                                      timing=self._timing(record))
            else:
                self._set_status(record, phase="run", message="运行中", progress=0.0,
                                 force=True)
                result = engine.run(prepared, on_progress=report)
            result = self._finalize(record, result)
            return result
        except EngineError as exc:
            self._fail(record, exc.code, str(exc), exc.detail)
        except protocol.ProtocolError as exc:
            self._fail(record, exc.code, str(exc), exc.detail)
        except BaseException as exc:   # 适配器的 bug 不能拖垮注册表
            self._fail(record, "E_INTERNAL", "引擎适配器内部错误：%s" % exc, repr(exc))

    def _finalize(self, record, result):
        task = record.task
        if not isinstance(result, Result):
            raise protocol.ProtocolError("引擎返回的不是 Result：%r" % (result,),
                                         code="E_INTERNAL")
        result.job_id = task.id
        result.engine = task.engine
        if isinstance(task.meta.get('queue_restart'), dict):
            result.extra.update(task.meta['queue_restart'])
        if result.timing is None:
            result.timing = protocol.Timing()
        if not result.timing.submitted_at:
            result.timing.submitted_at = record.submitted_at
        if not result.timing.finished_at:
            result.timing.finished_at = utcnow()
        try:
            result.check()
        except protocol.ProtocolError as exc:
            result = error_result(task, "E_INTERNAL", "结果自检不通过：%s" % exc,
                                  detail=str(exc), timing=result.timing)

        declared_run_id = str(result.extra.get("run_id") or "")
        if not declared_run_id:
            result.extra["run_id"] = record.run_id
        result.extra["generation"] = record.generation
        problems = _check_result(record, result)
        if problems:
            try:
                result.save(os.path.join(record.paths["dir"], "result.rejected.json"))
            except Exception:                                  # noqa: BLE001
                pass
            result = error_result(task, "E_INTERNAL",
                                  "终态产物校验不通过，拒绝发布：%s" % "；".join(problems[:3]),
                                  detail="；".join(problems),
                                  timing=result.timing or self._timing(record))
            result.extra["run_id"] = record.run_id
            result.extra["generation"] = record.generation
        # 本次 run 的原生产物（路径相对 run 目录，留档用）。无论是否当前代次，
        # 这一代自己的结果都必须落盘，方便事后审计/恢复。
        result.save(os.path.join(record.paths["dir"], "result.json"))
        published = _publish_result(result)
        # 发布作业根和切换 owner 必须在同一把作业锁内完成：新 submit 要么看到
        # 完整旧结果，要么看到完整新代次，不会看到“新 owner + 旧根结果”。
        with _job_lock(self.root, task.id):
            current = self._is_current(record)
            if current:
                # 成功结果把 input/output/run 做成硬链接视图，result 的相对路径
                # 保持引擎原样；失败/取消/被拒的结果不发布成功视图。
                if result.state == "done" and not problems:
                    try:
                        _publish_view(record)
                    except OSError:
                        _clear_view(record.job_dir)
                        _prefix_run_paths(published, record.run_id)
                else:
                    _clear_view(record.job_dir)
                    _prefix_run_paths(published, record.run_id)
                published.save(record.root_paths["result"])
            # run meta 始终记录本次真实终态；根文件和 owner 只在仍为当前代次时写。
            self._write_run_meta(record, published.state)
            self._write_owner_if_current(record, published.state, locked=True)
            self._set_status(record, state=published.state, phase="finalize",
                             message=self._state_message(published), progress=1.0,
                             error=published.error, force=True, locked=True)
        record.result = published
        return published

    def _fail(self, record, code, message, detail=""):
        task = record.task
        try:
            result = error_result(task, code, message, detail=detail,
                                  timing=self._timing(record))
            self._finalize(record, result)
        except Exception as exc:
            self._set_status(record, state="failed", phase="finalize",
                             message="作业失败：%s" % exc, progress=1.0, force=True)

    def _timing(self, record):
        return protocol.Timing(submitted_at=record.submitted_at, finished_at=utcnow())

    @staticmethod
    def _state_message(result):
        if result.state == "done":
            return "完成"
        if result.state == "cancelled":
            return "已取消"
        error = result.error
        return "失败：%s" % (error.message if error else "")

    def _progress(self, record, event):
        phase = getattr(event, "phase", "run") or "run"
        fraction = getattr(event, "fraction", -1.0)
        message = getattr(event, "message", "") or ""
        step = getattr(event, "step", 0) or 0
        self._set_status(record, state="running", phase=phase, message=message,
                         progress=float(fraction), step=int(step))

    @staticmethod
    def _is_current(record):
        """owner 与最高 claim 都还指着我这一代，才允许发布作业根视图。

        owner 可能还没来得及切换（新进程刚占 claim），所以不能只看 owner；
        反过来 owner 已切到新一代但本代 claim 仍在时，最高代次也会否决旧线程。
        """
        current = _read_owner(record.job_dir)
        claims = _list_claims(record.job_dir)
        highest = claims[-1][0] if claims else 0
        if record.generation < highest:
            return False
        run_id = _owner_run_id(current)
        if not run_id:
            return True
        if run_id != record.run_id:
            return False
        declared = current.get("generation")
        if declared in (None, ""):
            return True             # 旧格式 owner 没有 generation，只能按 run_id
        try:
            return int(declared) == int(record.generation)
        except (TypeError, ValueError):
            return False

    def _write_run_meta(self, record, state):
        try:
            write_json_atomic(
                os.path.join(record.paths["dir"], "run.json"),
                _owner_doc(record.task.id, record.job_dir, record.run_id,
                           record.generation, state, record.created_at))
        except OSError:
            pass

    def _write_owner_if_current(self, record, state, locked=False):
        """只有自己仍是最新代次时才写 owner.json，避免旧线程盖掉新代次。"""
        if not locked:
            with _job_lock(self.root, record.task.id):
                self._write_owner_if_current(record, state, locked=True)
            return
        if not self._is_current(record):
            return
        try:
            write_json_atomic(
                os.path.join(record.job_dir, "owner.json"),
                _owner_doc(record.task.id, record.job_dir, record.run_id,
                           record.generation, state, record.created_at))
        except OSError:
            pass

    def _set_status(self, record, force=False, locked=False, **fields):
        if not locked:
            with _job_lock(self.root, record.task.id):
                self._set_status(record, force=force, locked=True, **fields)
            return
        with self._lock:
            record.status.touch(**fields)
            now = time.time()
            if not force and (now - record.last_write) < 0.2:
                return
            record.last_write = now
            doc = _status_doc(record.status, record.run_id, record.generation)
            try:
                write_json_atomic(record.paths["status"], doc)
            except OSError:
                pass
        # 根 status 只是当前代次的镜像：被别人接管后旧线程不许再盖。
        if record.root_paths and self._is_current(record):
            try:
                write_json_atomic(record.root_paths["status"], doc)
            except OSError:
                pass

    # ---------------------------------------------------------------- 查询
    def status(self, job_id):
        with self._lock:
            record = self._jobs.get(job_id)
        job_dir = _job_dir(self.root, job_id)
        root_paths = job_paths(self.root, job_id)
        owner = _read_owner(job_dir)
        current = _owner_run_id(owner)
        if record is not None:
            if not current:
                return record.status
            if current == record.run_id:
                try:
                    same_generation = (int(owner.get("generation") or 0)
                                       == int(record.generation))
                except (TypeError, ValueError):
                    same_generation = False
                if same_generation or owner.get("generation") in (None, ""):
                    return record.status
            # 本进程的内存记录是旧代次，另一个进程已经接管：按 owner 精确报告。
            status = _status_for_owner(job_dir, owner, fallback_engine=record.status.engine)
            if status is not None:
                return status
            raise protocol.ProtocolError(
                "作业 %r 的 owner 指向 %r，但对应状态文件缺失" % (job_id, current),
                code="E_INTERNAL", path=root_paths["status"])
        if current:
            status = _status_for_owner(job_dir, owner, fallback_engine="")
            if status is not None:
                return status
            raise protocol.ProtocolError(
                "作业 %r 的 owner 指向 %r，但对应状态文件缺失" % (job_id, current),
                code="E_INTERNAL", path=root_paths["status"])
        # 没有 owner 的旧格式：只读根镜像。
        data = _read_doc(root_paths["status"])
        if data is None:
            raise protocol.ProtocolError("没有作业 %r（%s 不存在）" % (job_id, root_paths["status"]),
                                         code="E_USAGE", path=root_paths["status"])
        return _status_from_doc(data)

    def result(self, job_id, timeout=None):
        record = self._wait_record(job_id, timeout=timeout)
        job_dir = _job_dir(self.root, job_id)
        root_paths = job_paths(self.root, job_id)
        owner = _read_owner(job_dir)
        current = _owner_run_id(owner)
        if record is not None:
            if current and current != record.run_id:
                raise protocol.ProtocolError(
                    "作业 %r 的内存记录属于旧代次 %r，当前代次 %r 已由另一个进程接管；"
                    "不会把旧产物当成新结果" % (job_id, record.run_id or "?", current),
                    code="E_USAGE", path=record.paths["result"])
            if current:
                try:
                    same_generation = (int(owner.get("generation") or 0)
                                       == int(record.generation))
                except (TypeError, ValueError):
                    same_generation = False
                if not same_generation and owner.get("generation") not in (None, ""):
                    raise protocol.ProtocolError(
                        "作业 %r 的内存记录属于旧代次 generation=%s，当前代次 generation=%s；"
                        "不会把旧产物当成新结果"
                        % (job_id, record.generation, owner.get("generation")),
                        code="E_USAGE", path=record.paths["result"])
            if record.result is not None:
                return record.result
            if current:
                result = _result_for_owner(job_dir, owner)
                if result is not None:
                    return result
                raise protocol.ProtocolError(
                    "作业 %r 当前代次 %r 还没有发布结果" % (job_id, current),
                    code="E_USAGE", path=record.paths["result"])
            # 旧格式（无 owner）才允许退回根 result。
        if current:
            result = _result_for_owner(job_dir, owner)
            if result is not None:
                return result
            raise protocol.ProtocolError(
                "作业 %r 当前代次 %r 还没有发布结果（不会把旧根结果当成新结果）"
                % (job_id, current),
                code="E_USAGE", path=root_paths["result"])
        data = _read_doc(root_paths["result"])
        if data is None:
            raise protocol.ProtocolError("作业 %r 还没有结果（%s 不存在）"
                                         % (job_id, root_paths["result"]),
                                         code="E_USAGE", path=root_paths["result"])
        return _result_from_doc(data)

    def artifact_manifest(self, job_id, *, run_id=None):
        """Read a terminal generation's own record; never use moving root aliases."""
        return self.artifact_manifest_at(self.root, job_id, run_id=run_id)

    @staticmethod
    def artifact_manifest_at(root, job_id, *, run_id=None):
        """Read the manifest without opening a registry or creating directories."""
        reserved = getattr(os.path, "isreserved", lambda name: False)
        if (not isinstance(job_id, str) or not protocol._ID_RE.fullmatch(job_id)
                or job_id.endswith(".") or reserved(job_id)):
            raise protocol.ProtocolError("作业 ID 格式无效", code="E_USAGE")

        root = os.path.realpath(root)
        job_dir = os.path.join(root, job_id)
        if os.path.normcase(os.path.realpath(job_dir)) != os.path.normcase(job_dir):
            raise protocol.ProtocolError("作业目录不是固定路径", code="E_USAGE")
        if run_id is None:
            # Only select once. Even a later overwrite cannot change the paths.
            owner = _read_owner(job_dir)
            run_id = _owner_run_id(owner)
            if not run_id or owner.get("job_id") != job_id:
                raise protocol.ProtocolError("找不到作业的已登记代次", code="E_USAGE")

        match = _ARCHIVE_ID.fullmatch(run_id) if isinstance(run_id, str) else None
        if match is None:
            raise protocol.ProtocolError("run_id 格式无效", code="E_USAGE")
        generation = int(match.group(1))
        paths = _run_paths(job_dir, run_id)
        base = paths["dir"]

        def archive_doc(path):
            if os.path.normcase(os.path.realpath(path)) != os.path.normcase(path):
                return None
            data = _read_doc(path)
            if (not data or data.get("run_id") != run_id or data.get("job_id") != job_id
                    or type(data.get("generation")) is not int or data["generation"] != generation):
                return None
            return data

        info = archive_doc(os.path.join(base, "run.json"))
        if info is None:
            raise protocol.ProtocolError("找不到此作业代次的记录", code="E_USAGE")
        state = info.get("state")
        status = archive_doc(paths["status"])
        saved = archive_doc(paths["result"])
        if state not in _TERMINAL or not status or not saved or status.get("state") != state or saved.get("state") != state:
            raise protocol.ProtocolError("此作业代次的完整终态尚不可用", code="E_USAGE")
        result = _result_from_doc(saved)
        records = []
        for field, value in _iter_result_paths(result):
            target = os.path.realpath(_resolve_inside(base, value))
            path = None
            size = None
            if not _within(target, base):
                reason = "outside_run"
            else:
                path = os.path.relpath(target, job_dir).replace(os.sep, "/")
                try:
                    if os.path.isfile(target):
                        size = os.path.getsize(target)
                except OSError:
                    pass
                reason = "" if size else ("empty" if size == 0 else "missing")
            records.append(dict(field=field, path=path, available=not reason,
                                reason=reason, size_bytes=size))
        return dict(schema="molviz.artifact-manifest/1", job_id=job_id, run_id=run_id,
                    generation=generation, state=state, artifacts=records)

    def wait(self, job_id, timeout=None):
        return self.result(job_id, timeout=timeout)

    def _wait_record(self, job_id, timeout=None):
        with self._lock:
            record = self._jobs.get(job_id)
        if record is None:
            return None
        if record.thread is not None:
            record.thread.join(timeout)
        return record

    def join_local(self, job_id, timeout=None):
        """Wait only for this registry's worker. False means still running, not failed."""
        record = self._wait_record(job_id, timeout=timeout)
        if record is None or record.thread is None:
            raise protocol.ProtocolError("作业 %r 不由当前进程执行" % job_id, code="E_USAGE")
        return not record.thread.is_alive()

    def cancel(self, job_id):
        with self._lock:
            record = self._jobs.get(job_id)
        if record is None:
            status = self.status(job_id)
            if status.finished:
                return status
            raise protocol.ProtocolError("作业 %r 不在本进程里，无法取消" % job_id,
                                         code="E_USAGE")
        if record.status.finished:
            return record.status
        if record.thread is None:
            owner = _read_owner(record.job_dir)
            raise protocol.ProtocolError(
                "作业 %r 由另一个进程运行（run_id=%s，pid=%s），本进程不能取消；"
                "请到提交它的进程里取消" % (job_id, owner.get("run_id") or "?",
                                       owner.get("pid") or "?"),
                code="E_USAGE")
        record.cancel_event.set()
        prepared = record.prepared
        if prepared is not None:
            try:
                self.engine(record.task.engine).cancel(prepared)
            except Exception:
                pass
        # A fast worker can finalize while the engine handles cancel().
        # Do not overwrite its terminal message with "cancelling".
        with _job_lock(self.root, job_id):
            if not record.status.finished:
                self._set_status(record, message="正在取消", force=True, locked=True)
        return record.status

    def list(self, state=None):
        with self._lock:
            records = list(self._jobs.values())
        out = []
        for record in records:
            status = record.status
            if state and status.state != state:
                continue
            out.append({
                "job_id": status.job_id,
                "engine": status.engine,
                "state": status.state,
                "phase": status.phase,
                "progress": status.progress,
                "message": status.message,
                "updated_at": status.updated_at,
                "job_type": record.task.job_type,
                "method": record.task.method,
                "basis": record.task.basis,
                "dir": record.job_dir or record.paths["dir"],
                "run_dir": record.paths["dir"],
                "run_id": record.run_id,
                "generation": record.generation,
            })
        out.sort(key=lambda item: item["updated_at"])
        return out

    def status_snapshot(self, job_id):
        """Serialize mutable in-process status under the registry lock."""
        with self._lock:
            return self.status(job_id).to_dict()

    def list_persisted(self):
        return list_persisted_jobs(self.root)

    def load(self, job_id):
        """从磁盘把作业读回内存（进程重启后接着查）。只读，不接管运行中的作业。"""
        with self._lock:
            existing = self._jobs.get(job_id)
            if existing is not None and not existing.status.finished:
                return existing
        job_dir = _job_dir(self.root, job_id)
        root_paths = job_paths(self.root, job_id)
        owner = _read_owner(job_dir)
        run_id = _owner_run_id(owner)
        try:
            generation = int(owner.get("generation") or 0)
        except (TypeError, ValueError):
            generation = 0
        paths = _run_paths(job_dir, run_id) if run_id else root_paths
        task_path = paths["task"]
        if not os.path.isfile(task_path):
            task_path = root_paths["task"]
        task = Task.load(task_path)
        if run_id:
            status = _status_for_owner(job_dir, owner, fallback_engine=task.engine)
            if status is None:
                status = Status(job_id=job_id, engine=task.engine,
                                state="queued", message="已排队")
                status.run_id = run_id
                status.generation = generation
            result = _result_for_owner(job_dir, owner)
        else:
            status_data = _read_doc(root_paths["status"])
            if status_data is None:
                status = Status(job_id=job_id, engine=task.engine)
            else:
                status = _status_from_doc(status_data)
            data = _read_doc(root_paths["result"])
            result = _result_from_doc(data) if data is not None else None
        record = JobRecord(task=task, paths=paths, status=status,
                           submitted_at=status.updated_at, job_dir=job_dir,
                           run_id=run_id, generation=generation,
                           root_paths=root_paths)
        record.result = result
        with self._lock:
            current = self._jobs.get(job_id)
            if current is not None and not current.status.finished:
                return current
            self._jobs[job_id] = record
        return record


def list_persisted_jobs(root):
    """读盘扫描作业目录：进程退出后 job list 仍然能看到历史。"""
    out = []
    if not os.path.isdir(root):
        return out
    for name in sorted(os.listdir(root)):
        folder = os.path.join(root, name)
        status_path = os.path.join(folder, "status.json")
        if not os.path.isfile(status_path):
            continue
        try:
            owner = _read_owner(folder)
            run_id = _owner_run_id(owner)
            if run_id:
                data = _run_doc(folder, run_id, "status.json")
                if data is None or str(data.get("run_id") or "") != run_id:
                    data = _read_doc(status_path)
                if data is None or str(data.get("run_id") or "") != run_id:
                    continue
                task_path = (os.path.join(folder, _RUNS_DIR, run_id, "task.json"))
                if not os.path.isfile(task_path):
                    task_path = os.path.join(folder, "task.json")
            else:
                data = _read_doc(status_path)
                if data is None:
                    continue
                task_path = os.path.join(folder, "task.json")
            status_obj = _status_from_doc(data)
            item = status_obj.to_dict()
            item["run_id"] = status_obj.run_id
            item["generation"] = status_obj.generation
        except Exception:
            continue
        if os.path.isfile(task_path):
            try:
                task = protocol.Task.load(task_path)
            except Exception:
                task = None
            if task is not None:
                item.update(job_type=task.job_type, method=task.method, basis=task.basis)
        item["dir"] = folder
        item["run_id"] = str(item.get("run_id") or "")
        out.append(item)
    out.sort(key=lambda job: job.get("updated_at") or "")
    return out


def default_engines(gaussian_config=None, pyscf_config=None, remote_config=None):
    """标准配置：mock 永远在，g09/pyscf 在环境不全时自己 report 不可用。"""
    from .gaussian import GaussianEngine
    from .mock import MockEngine
    from .pyscf import PySCFEngine
    from .remote import RemoteEngine
    remote = [RemoteEngine(remote_config)] if remote_config is not None else []
    return remote + [MockEngine(), GaussianEngine(gaussian_config or {}),
            PySCFEngine(pyscf_config or {})]


def new_registry(root, gaussian_config=None, pyscf_config=None):
    return JobRegistry(root, engines=default_engines(gaussian_config, pyscf_config))
