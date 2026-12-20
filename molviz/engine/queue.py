"""Durable local queue. OS file locks release automatically on process death."""
import hashlib
import math
import json
import os
import threading
import time
from contextlib import contextmanager, ExitStack
from pathlib import Path

from .protocol import Task, ProtocolError, write_json_atomic
from . import registry as reg


@contextmanager
def lock(path, wait=True):
    with open(path, "a+b") as stream:
        while True:
            try:
                stream.seek(0)
                if os.name == "nt":
                    import msvcrt
                    msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except (PermissionError, BlockingIOError):
                if not wait:
                    yield False
                    return
                time.sleep(.02)
        yield True


def _digest(doc):
    return hashlib.sha256(json.dumps(doc, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _verify_task(entry):
    doc = entry["task"]
    if doc["engine"] == "pyscf":
        mol = doc["molecule"]
        if (mol.get("source_file") and not mol.get("atoms")) or (
                str(doc.get("basis")).lower() in {"gen", "genecp"} and
                "queue_model" not in doc["meta"]):
            raise ValueError("missing frozen PySCF model")
        if ("queue_model" in doc["meta"] or "task_sha256" in entry) and (
                entry.get("task_sha256") != _digest(doc)):
            raise ValueError("queued task checksum mismatch")


def _last_frame(path, symbols, trajectory):
    lines = path.read_text(encoding="utf8").splitlines()
    index = step = 0
    atoms = None
    while index < len(lines):
        if not lines[index].strip():
            index += 1
            continue
        if (step and not trajectory) or int(lines[index]) != len(symbols):
            raise ValueError("geometry size or frame count mismatch")
        rows = [line.split() for line in lines[index+2:index+2+len(symbols)]]
        if any(len(row) != 4 for row in rows) or [r[0] for r in rows] != symbols:
            raise ValueError("geometry atoms mismatch")
        atoms = [dict(symbol=r[0], xyz=list(map(float, r[1:]))) for r in rows]
        if not all(math.isfinite(v) for a in atoms for v in a["xyz"]):
            raise ValueError("nonfinite geometry")
        index += len(symbols) + 2
        step += 1
    if not atoms:
        raise ValueError("empty geometry")
    return atoms, step - 1


class JobQueue:
    def __init__(self, root, registry, max_parallel=1, poll_interval=.5):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.registry = registry
        if max_parallel < 1 or poll_interval <= 0:
            raise ValueError("positive parallelism and interval required")
        self.max_parallel = max_parallel
        self.poll_interval = poll_interval
        self.path = self.root / "queue.json"
        self.stop_event = threading.Event()
        self.thread = None
        self.active = {}

    @contextmanager
    def transaction(self):
        with lock(self.root / ".queue.lock"):
            try:
                data = json.loads(self.path.read_text(encoding="utf-8"))
                if not isinstance(data, dict):
                    raise ValueError("invalid queue")
            except FileNotFoundError:
                data = {}
            except (ValueError, UnicodeError):
                self.path.rename(self.root / ("queue.json.corrupt-%d" % time.time_ns()))
                data = {}
            before = json.dumps(data)
            yield data
            if before != json.dumps(data) or not self.path.exists():
                write_json_atomic(str(self.path), data)

    def add(self, task, priority=0, job_id=None, overwrite=False, max_attempts=1):
        task = Task.from_dict(task.to_dict())
        if job_id is not None:
            task.id = job_id
        task.check()
        if task.engine == "pyscf" and task.molecule.source_file and not task.molecule.atoms:
            self.registry.engine(task.engine).freeze_queue_model(task)
        elif task.engine == "pyscf" and task.molecule.atoms:
            # Inline coordinates bypass freeze_queue_model. Match the default
            # multiplicity of MoleculeSpec.resolve without invoking an engine.
            from ..validation import InputError, validate_hf_reference
            mult = task.molecule.mult
            try:
                validate_hf_reference(task.method, 1 if mult is None else mult)
            except InputError as exc:
                raise ProtocolError(str(exc), path="method") from exc
        if max_attempts < 1:
            raise ValueError("positive max_attempts required")
        with self.transaction() as data:
            if task.id in data and (not overwrite or data[task.id]["state"] == "running"):
                raise ProtocolError("job already exists", code="E_EXISTS")
            entry = dict(job_id=task.id, task=task.to_dict(), priority=int(priority),
                         attempts=0, max_attempts=max_attempts, created_at=time.time(),
                         started_at=None, finished_at=None, run_id=None, last_error=None,
                         state="queued", resume_mode=None, overwrite=overwrite)
            if task.engine == "pyscf":
                entry["task_sha256"] = _digest(entry["task"])
            data[task.id] = entry
            return entry

    def list(self, state=None):
        with self.transaction() as data:
            return sorted((e for e in data.values() if not state or e["state"] == state),
                          key=lambda e: (-e["priority"], e["created_at"]))

    def change(self, job_id, old, new):
        with self.transaction() as data:
            e = data[job_id]
            if e["state"] not in old:
                raise ValueError("invalid transition from " + e["state"])
            if new == "cancelled" and e["state"] == "running":
                e["cancel_requested"] = True
            else:
                e["state"] = new
                if new == "cancelled":
                    e["finished_at"] = time.time()
            return e

    def pause(self, job_id):
        return self.change(job_id, {"queued"}, "paused")

    def resume(self, job_id):
        return self.change(job_id, {"paused"}, "queued")

    def cancel(self, job_id):
        return self.change(job_id, {"paused", "queued", "running"}, "cancelled")

    def retry(self, job_id, restart=False):
        if not restart:
            raise ValueError("explicit --restart required")
        with self.transaction() as data:
            e = data[job_id]
            if e["state"] not in {"orphaned", "failed", "done", "cancelled"}:
                raise ValueError("job is not terminal")
            e.update(state="queued", resume_mode="restart_from_scratch", finished_at=None,
                     cancel_requested=False, overwrite=True)
            _verify_task(e)
            task = Task.from_dict(e["task"])
            caps = self.registry.engine(task.engine).capabilities()
            e["checkpoint_capable"] = bool(caps.get("features", {}).get("checkpoint"))
            task.meta["queue_restart"] = dict(parent_job_id=job_id, parent_run_id=e.get("run_id"),
                                              restart_from_step=None)
            if e.get("run_id"):
                base = self.root / job_id / "runs" / e["run_id"]
                result = reg._read_doc(str(base / "result.json")) or {}
                if result and result.get("run_id") != e["run_id"]:
                    raise ValueError("parent run mismatch")
                if "queue_model" in task.meta:
                    parent = reg._read_doc(str(base / "task.json")) or {}
                    if (parent.get("run_id") != e["run_id"] or
                            any(parent.get(k) != v for k, v in e["task"].items())):
                        raise ValueError("parent task mismatch")
                geometry = result.get("geometry") or {}
                for key in ("final", "trajectory"):
                    rel = geometry.get(key)
                    if rel is None or rel == "":
                        continue
                    if not isinstance(rel, str):
                        raise ValueError("invalid geometry reference")
                    path = (base / rel).resolve()
                    if not path.is_relative_to(base.resolve()) or not path.is_file():
                        raise ValueError("invalid geometry path")
                    molecule = task.molecule.resolve()
                    atoms, step = _last_frame(path, molecule.symbols, key == "trajectory")
                    task.molecule.atoms = atoms
                    task.molecule.charge, task.molecule.mult = molecule.charge, molecule.mult
                    e["resume_mode"] = "restart_from_geometry"
                    if key == "trajectory":
                        task.meta["queue_restart"]["restart_from_step"] = step
                    break
            task.check()
            e["task"] = task.to_dict()
            if task.engine == "pyscf":
                e["task_sha256"] = _digest(e["task"])
            return e

    def tick(self):
        with self.transaction() as data:
            for e in data.values():
                if e["state"] != "running":
                    continue
                jid = e["job_id"]
                if jid in self.active:
                    if e.get("cancel_requested"):
                        self.registry.cancel(jid)
                    status = self.registry.status(jid)
                    if not status.finished:
                        continue
                    self.active.pop(jid).close()
                    result = self.registry.result(jid)
                    e.update(state=result.state if result.ok or result.state == "cancelled" else "failed",
                             finished_at=time.time(), last_error=result.error.message if result.error else None,
                             checkpoint=result.extra.get("checkpoint"))
                    continue
                with lock(self.root / (".queue-" + jid + ".lock"), False) as acquired:
                    if acquired:
                        self.recover(e)
            slots = self.max_parallel - sum(e["state"] == "running" for e in data.values())
            if self.stop_event.is_set() or slots <= 0:
                return
            queued = sorted((e for e in data.values() if e["state"] == "queued"),
                            key=lambda e: (-e["priority"], e["created_at"]))
            for e in queued[:slots]:
                jid = e["job_id"]
                stack = ExitStack()
                if not stack.enter_context(lock(self.root / (".queue-" + jid + ".lock"), False)):
                    stack.close()
                    continue
                e.update(state="running", started_at=time.time(), finished_at=None,
                         attempts=e["attempts"]+1, owner_pid=os.getpid(), run_id=None)
                try:
                    write_json_atomic(str(self.path), data)
                    _verify_task(e)
                    status = self.registry.submit(Task.from_dict(e["task"]), overwrite=e["overwrite"])
                    e["run_id"] = status.run_id
                    self.active[jid] = stack
                except Exception as exc:
                    stack.close()
                    e.update(state="failed", last_error=str(exc), finished_at=time.time())

    def recover(self, e):
        folder = self.root / e["job_id"]
        claims = reg._list_claims(str(folder))
        if claims:
            generation, claim = claims[-1]
            rid, meta = reg._find_run(str(folder), generation)
            if meta and meta.get("pid") == e["owner_pid"] and (not e["run_id"] or rid == e["run_id"]):
                base = folder / "runs" / rid
                e["run_id"] = rid
                result = reg._read_doc(str(base / "result.json"))
                if result and result.get("run_id") == rid and result.get("state") == "cancelled":
                    e.update(state="cancelled", finished_at=time.time())
                    return
                if result and result.get("run_id") == rid and meta["state"] in reg._TERMINAL:
                    e.update(state=result["state"] if result["ok"] else "failed", finished_at=time.time())
                    return
                for path in (base/"status.json", folder/"status.json", base/"run.json", folder/"owner.json"):
                    doc = reg._read_doc(str(path))
                    if doc and doc.get("run_id") == rid:
                        doc.update(state="failed", message="queue owner exited")
                        write_json_atomic(str(path), doc)
        e.update(state="orphaned", last_error="queue owner exited", finished_at=time.time())
        if e["attempts"] < e["max_attempts"] and not e.get("cancel_requested"):
            e.update(state="queued", resume_mode="restart", overwrite=True)

    def start(self):
        if self.thread and self.thread.is_alive():
            return
        self.stop_event.clear()
        def run():
            while not self.stop_event.is_set() or self.active:
                self.tick()
                time.sleep(self.poll_interval)
        self.thread = threading.Thread(target=run, daemon=True)
        self.thread.start()

    def stop(self):
        self.stop_event.set()
        if self.thread:
            self.thread.join()
