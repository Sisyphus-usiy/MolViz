"""OpenSSH transport for Slurm and PBS. No scheduler fields enter the protocol."""
import io
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import shlex
import subprocess
import tarfile
import tempfile
import shutil
import time
import threading

from .base import Engine, EngineError, PreparedJob
from .protocol import ProtocolError, Result, error_result, write_json_atomic


def identifier(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}", value):
        raise ProtocolError("Invalid identifier")
    return value


def load_config(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as exc:
        raise ProtocolError("Cannot read remote configuration") from exc


class DeadlineExpired(Exception):
    pass


class RemoteEngine(Engine):
    name = "remote"
    terminal = {"done", "absent", "failed", "timeout", "cancelled"}

    def __init__(self, config):
        allowed = set("host user port identity_file remote_root scheduler python modules walltime partition max_parallel".split())
        if not isinstance(config, dict) or set(config) - allowed:
            raise ProtocolError("Unsupported configuration fields")
        super().__init__(config)
        self._clock = threading.local()
        for key in ("user", "host"):
            identifier(config.get(key))
        root = config.get("remote_root", "")
        if not isinstance(root, str) or not root.startswith("/") or ".." in PurePosixPath(root).parts or re.search(r"[\x00-\x1f]", root):
            raise ProtocolError("Invalid remote_root")
        limit = config.get("max_parallel", 1)
        if type(limit) is not int or limit < 1:
            raise ProtocolError("Invalid max_parallel")
        self.scheduler = config.get("scheduler")
        if self.scheduler not in ("slurm", "pbs"):
            raise ProtocolError("Invalid scheduler")
        port = config.get("port", 22)
        if type(port) is not int or not 1 <= port <= 65535:
            raise ProtocolError("Invalid port")
        for key in ("identity_file","python","partition","walltime"):
            if key in config and (not isinstance(config[key], str) or not config[key] or re.search(r"[\x00-\x1f]", config[key])):
                raise ProtocolError("Invalid " + key)
        modules = config.get("modules", [])
        if not isinstance(modules, list) or not all(isinstance(m,str) and re.fullmatch(r"[A-Za-z0-9][\w./+-]*",m) for m in modules):
            raise ProtocolError("Invalid modules")
        self.ssh = ["ssh", "-T", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
                    "-o", "ConnectTimeout=10", "-p", str(port)]
        if config.get("identity_file"):
            self.ssh.extend(["-i", config["identity_file"]])
        self.ssh += ["--", config["user"] + "@" + config["host"]]

    def call(self, command, data=b"", timeout=30):
        deadline = getattr(self._clock, "deadline", None)
        if deadline is not None:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise DeadlineExpired
            timeout = min(timeout, remaining)
        try:
            reply = subprocess.run(self.ssh + [command], input=data, capture_output=True, timeout=timeout)
        except subprocess.TimeoutExpired as exc:
            if deadline is not None and (timeout == remaining or time.monotonic() >= deadline):
                raise DeadlineExpired from exc
            raise ConnectionError("SSH timed out") from exc
        except OSError as exc:
            raise ConnectionError("SSH unavailable or timed out") from exc
        if deadline is not None and time.monotonic() >= deadline:
            raise DeadlineExpired
        if reply.returncode == 255:
            raise ConnectionError("SSH connection failed")
        return reply

    def health(self):
        names = ("sbatch", "squeue", "scancel") if self.scheduler == "slurm" else ("qsub", "qstat", "qdel")
        try:
            for command in ["true"] + ["command -v " + n for n in names]:
                if self.call(command).returncode:
                    return {"available": False, "detail": "Failed: " + command}
            return {"available": True, "detail": self.scheduler}
        except ConnectionError as exc:
            return {"available": False, "detail": str(exc)}

    def capabilities(self):
        return {"name": self.name, "job_types": ["sp", "freq", "opt"], "features": {"cancel": True}}

    def directory(self, job):
        return self.config["remote_root"].rstrip("/") + "/jobs/" + identifier(job)

    def prepare(self, task, workdir):
        dest = self.directory(task.id)
        local = Path(workdir) / "input"
        local.mkdir(parents=True, exist_ok=True)
        payload = task.to_dict()
        payload["engine"] = "pyscf"
        mol = task.resolve_molecule()
        payload["molecule"] = {"atoms": mol.atom_dicts(), "charge": mol.charge, "mult": mol.mult}
        (local / "task.json").write_text(json.dumps(payload), encoding="utf8")
        worker = ("from molviz.engine.protocol import Task; from molviz.engine.pyscf import PySCFEngine; "
                  "import sys; t=Task.load('task.json'); e=PySCFEngine({'mode':'cpu','python':sys.executable}); "
                  "r=e.submit(t,'.'); r.save('result.json'); sys.exit(r.exit_code)")
        script = ["#!/bin/sh", "set -eu", "cd " + shlex.quote(dest)]
        for module in self.config.get("modules", []):
            script.append(shlex.join(["module", "load", module]))
        script.append(shlex.join([self.config.get("python", "python3"), "-c", worker]))
        (local / "run.sh").write_bytes(("\n".join(script) + "\n").encode())
        archive = io.BytesIO()
        with tarfile.open(fileobj=archive, mode="w") as tar:
            for name in ("task.json", "run.sh"):
                tar.add(local / name, arcname=name)
        base = shlex.quote(str(PurePosixPath(dest).parent))
        folder = shlex.quote(dest)
        stage = f"umask 077 && mkdir -p {base} && mkdir {folder} && cd {folder} && tar xf -"
        try:
            reply = self.call(stage, archive.getvalue())
        except ConnectionError as exc:
            raise EngineError(str(exc), code="E_ENGINE_CRASH") from exc
        if reply.returncode:
            raise EngineError("Staging failed or job directory exists", code="E_INPUT")
        wall = self.config.get("walltime", "04:00:00")
        match = re.fullmatch(r"(\d+):([0-5]\d):([0-5]\d)", wall)
        if not match:
            raise ProtocolError("walltime must be HH:MM:SS")
        hours, minutes, seconds = map(int, match.groups())
        budget = min(hours * 3600 + minutes * 60 + seconds, math.ceil(task.resources.timeout_s))
        if budget <= 0:
            raise ProtocolError("walltime must be positive")
        wall = f"{budget // 3600:02d}:{budget // 60 % 60:02d}:{budget % 60:02d}"
        if self.scheduler == "slurm":
            submit = ["sbatch", "--parsable", "--job-name=molviz-" + task.id, "--output=" + dest + "/slurm.out", "--time=" + wall]
            if self.config.get("partition"):
                submit.append("--partition=" + self.config["partition"])
        else:
            submit = ["qsub", "-N", "molviz-" + task.id, "-o", dest + "/pbs.out", "-j", "oe", "-l", "walltime=" + wall]
            if self.config.get("partition"):
                submit.extend(["-q", self.config["partition"]])
        return PreparedJob(task, str(workdir), submit + [dest + "/run.sh"], meta={"remote_dir": dest, "submit": submit + [dest + "/run.sh"]})

    def launch(self, prepared):
        reply = self.call(shlex.join(prepared.command))
        jid = reply.stdout.decode().strip().split(";")[0]
        if reply.returncode or not re.fullmatch(r"[0-9]+(?:\.[\w.-]+)?", jid):
            raise EngineError("Submission failed or returned invalid ID", code="E_ENGINE_CRASH")
        prepared.meta["jid"] = jid
        prepared.meta.pop("cleanup_state", None)
        prepared.meta.pop("needs_reconciliation", None)
        self._save_meta(prepared)
        return jid

    def state(self, prepared):
        jid = identifier(prepared.meta["jid"])
        argv = ["squeue", "-h", "-j", jid, "-o", "%T"] if self.scheduler == "slurm" else ["qstat", "-f", jid]
        reply = self.call(shlex.join(argv))
        raw = reply.stdout.decode().strip()
        if reply.returncode:
            if re.search(rb"unknown job id|invalid job id", reply.stderr, re.I):
                return "absent"
            raise EngineError("Scheduler status failed", code="E_ENGINE_CRASH")
        if self.scheduler == "pbs":
            match = re.search(r"job_state\s*=\s*(\S+)", raw)
            raw = match[1] if match else raw
        return {"": "absent", "PENDING": "queued", "QUEUED": "queued", "Q": "queued", "H": "queued",
                "R": "running", "RUNNING": "running", "COMPLETED": "done", "F": "done", "C": "done",
                "FAILED": "failed", "TIMEOUT": "timeout", "CANCELLED": "cancelled"}.get(raw, raw)

    def _save_meta(self, prepared):
        meta = dict(prepared.meta, endpoint=self.ssh[-1], port=self.config.get("port",22),
                    scheduler=self.scheduler)
        write_json_atomic(str(Path(prepared.workdir) / "remote.json"), meta)

    def _reconcile(self, prepared):
        previous = getattr(self._clock, "deadline", None)
        self._clock.deadline = time.monotonic() + 8
        prepared.meta.update(needs_reconciliation=True, cleanup_state="unknown")
        try:
            self._save_meta(prepared)
            state = self.state(prepared)
            if state not in self.terminal:
                cmd = "scancel" if self.scheduler == "slurm" else "qdel"
                reply = self.call(shlex.join([cmd, identifier(prepared.meta["jid"])]))
                while True:
                    state = self.state(prepared)
                    if state in self.terminal or reply.returncode:
                        break
                    time.sleep(max(0, min(0.5, self._clock.deadline - time.monotonic())))
            prepared.meta.update(cleanup_state=state, needs_reconciliation=state not in self.terminal)
        except (ConnectionError, DeadlineExpired, EngineError):
            pass  # Unknown is never reported as confirmed cancellation.
        finally:
            self._clock.deadline = previous
        self._save_meta(prepared)
        return not prepared.meta["needs_reconciliation"]

    def cancel(self, prepared=None):
        if prepared is None:
            return False
        prepared.cancel.set()
        return "jid" not in prepared.meta or self._reconcile(prepared)

    max_members = 4096
    max_file = 512 * 1024**2
    max_total = 2 * 1024**3
    max_packet = max_total + 32 * 1024**2
    chunk = 65536

    def _receive(self, command, packet, timeout):
        expired = threading.Event()
        with subprocess.Popen(self.ssh + [command], stdin=subprocess.DEVNULL,
                              stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as proc:
            def stop():
                expired.set()
                proc.kill()

            timer = threading.Timer(timeout, stop)
            timer.start()
            try:
                with packet.open("wb") as dest:
                    while data := proc.stdout.read(self.chunk):
                        if dest.tell() + len(data) > self.max_packet:
                            raise EngineError("Archive transfer limit", code="E_ENGINE_CRASH")
                        dest.write(data)
                status = proc.wait()
            finally:
                timer.cancel()
                timer.join()
                if proc.poll() is None:
                    proc.kill()
            if expired.is_set():
                raise subprocess.TimeoutExpired(proc.args, timeout)
            return status

    def _unpack(self, packet, stage, prepared):
        total = 0
        seen = set()
        # Bound extension headers before tarfile can allocate their payload.
        extensions = 0
        class Header(tarfile.TarInfo):
            @classmethod
            def frombuf(cls, *args):
                nonlocal extensions
                info = super().frombuf(*args)
                if info.type not in (tarfile.REGTYPE, tarfile.AREGTYPE, tarfile.DIRTYPE):
                    extensions += 1
                    if extensions > 2 or info.type not in (tarfile.XHDTYPE, tarfile.GNUTYPE_LONGNAME) or not 0 <= info.size <= 65536:
                        raise EngineError("Unsupported archive header", code="E_ENGINE_CRASH")
                else:
                    extensions = 0
                return info

        with tarfile.open(packet, "r:", tarinfo=Header) as tar:
            for member in tar:
                parts = member.name.split("/")
                key = member.name.casefold()
                total += member.size
                if (len(seen) >= self.max_members or not 0 <= member.size <= self.max_file
                        or total > self.max_total or (key == "result.json" and member.size > 8*1024**2)):
                    raise EngineError("Result archive limit", code="E_ENGINE_CRASH")
                if (not all(p and p not in (".","..") and not getattr(os.path, "isreserved", lambda value: False)(p) and not p.endswith((" ", ".")) and not re.search(r'[\\:\x00]', p) for p in parts)
                    or (parts[0] != "output" and member.name not in ("result.json","slurm.out","pbs.out"))
                    or key in seen or member.sparse is not None
                    or not (member.isfile() or member.isdir())
                    or (member.isdir() and (member.size or parts[0] != "output"))
                    or (member.isfile() and key == "output")):
                    raise EngineError("Unsafe result archive", code="E_ENGINE_CRASH")
                seen.add(key)
                dest = stage.joinpath(*parts)
                if member.isdir():
                    dest.mkdir(parents=True, exist_ok=True)
                else:
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    with tar.extractfile(member) as src, dest.open("xb") as out:
                        shutil.copyfileobj(src, out, self.chunk)
            with packet.open("rb") as stream:
                stream.seek(tar.offset)
                if (packet.stat().st_size % 512 or stream.read(1024) != bytes(1024)
                        or any(any(block) for block in iter(lambda: stream.read(self.chunk), b""))):
                    raise EngineError("Incomplete result archive", code="E_ENGINE_CRASH")
        if "result.json" not in seen:
            return None
        record = Result.from_dict(json.loads((stage / "result.json").read_text("utf8")))
        if record.job_id != prepared.task.id:
            raise EngineError("Mismatched result ID", code="E_ENGINE_CRASH")
        record.engine = prepared.task.engine
        record.save(str(stage / "result.json"))
        return record

    @staticmethod
    def _publish(stage, work):
        moved = []
        try:
            for name in ("output", "slurm.out", "pbs.out", "result.json"):
                src, dst, backup = stage / name, work / name, stage.parent / name
                if not src.exists():
                    continue
                if os.path.lexists(dst):
                    dst.rename(backup)
                moved.append((src, dst, backup))
                src.rename(dst)
        except OSError:
            for src, dst, backup in reversed(moved):
                if not src.exists():
                    dst.rename(src)
                if os.path.lexists(backup):
                    backup.rename(dst)
            raise

    def fetch(self, prepared):
        folder = shlex.quote(prepared.meta["remote_dir"])
        command = (f"cd {folder} && set -- && for f in result.json output slurm.out pbs.out; do "
                   'if test -e "$f"; then set -- "$@" "$f"; fi; done && test "$#" -gt 0 && tar cf - "$@"')
        deadline = getattr(self._clock, "deadline", None)
        timeout = 30 if deadline is None else min(30, deadline - time.monotonic())
        if timeout <= 0:
            raise DeadlineExpired
        work = Path(prepared.workdir)
        try:
            with tempfile.TemporaryDirectory(dir=work) as tmp:
                packet = Path(tmp) / "packet.tar"
                stage = Path(tmp) / "stage"
                stage.mkdir()
                status = self._receive(command, packet, timeout)
                if status == 255:
                    raise ConnectionError("SSH connection failed")
                if status:
                    return None
                record = self._unpack(packet, stage, prepared)
                if deadline is not None and time.monotonic() >= deadline:
                    raise DeadlineExpired
                if record:
                    self._publish(stage, work)
                return record
        except subprocess.TimeoutExpired as exc:
            if deadline is not None and (timeout < 30 or time.monotonic() >= deadline):
                raise DeadlineExpired from exc
            raise ConnectionError("SSH transfer timed out") from exc
        except (tarfile.TarError, ValueError, EOFError) as exc:
            raise EngineError("Invalid result archive", code="E_ENGINE_CRASH") from exc

    def run(self, prepared, on_progress=None):
        deadline = time.monotonic() + prepared.task.resources.timeout_s
        failures = 0
        active = False
        if prepared.cancelled():
            return error_result(prepared.task, "E_CANCELLED", "Cancelled before submit")
        self._clock.deadline = deadline
        try:
            self.launch(prepared)
            active = True
            step = 0
            while time.monotonic() < deadline:
                try:
                    if prepared.cancelled():
                        confirmed = self.cancel(prepared)
                        if not confirmed:
                            return error_result(prepared.task, "E_ENGINE_CRASH",
                                                f"jid={prepared.meta['jid']} needs reconciliation")
                        state = prepared.meta["cleanup_state"]
                    else:
                        state = self.state(prepared)
                    self._emit(on_progress, message=state)
                    if state in self.terminal:
                        active = False
                        result = self.fetch(prepared)
                        if state in {"done","absent"} and result:
                            return result
                        code = {"cancelled":"E_CANCELLED","timeout":"E_TIMEOUT","failed":"E_COMPUTE"}.get(state,"E_ENGINE_CRASH")
                        if state == "absent" and prepared.cancelled():
                            code = "E_CANCELLED"
                        return error_result(prepared.task, code, "Scheduler: " + state)
                    failures = 0
                except ConnectionError:
                    failures += 1
                    if failures == 3:
                        raise
                delay = (1,2,5,10,30)[min(step,4)]
                time.sleep(max(0, min(delay, deadline - time.monotonic())))
                step += 1
            raise DeadlineExpired
        except DeadlineExpired:
            message = "Remote deadline expired; remote files retained"
            if active:
                confirmed = self._reconcile(prepared)
                message += f"; jid={prepared.meta['jid']}; " + (
                    "scheduler state=" + prepared.meta["cleanup_state"] if confirmed else "needs reconciliation")
            return error_result(prepared.task, "E_TIMEOUT", message)
        except ConnectionError as exc:
            return error_result(prepared.task, "E_ENGINE_CRASH", str(exc) + "; remote files retained")
        finally:
            del self._clock.deadline


def remote_cli(args):
    from .protocol import Task
    engine = RemoteEngine(load_config(args.config))
    root = Path(args.jobs_root).resolve()
    status = 0
    if args.action == "doctor":
        data = engine.health()
        status = 0 if data["available"] else 1
    elif not args.target:
        raise ProtocolError("Missing task path or job ID")
    elif args.action == "submit":
        task = Task.load(args.target)
        task.id = identifier(args.job_id or task.id)
        task.engine = "remote"
        path = root / task.id
        path.mkdir(parents=True, exist_ok=False)
        task.save(str(path / "task.json"))
        prepared = engine.prepare(task, path)
        data = {"job_id": task.id, "scheduler_id": engine.launch(prepared)}
    else:
        job = identifier(args.target)
        path = root / job
        task = Task.load(str(path / "task.json"))
        meta = json.loads((path / "remote.json").read_text(encoding="utf8"))
        if (task.id != job or meta["remote_dir"] != engine.directory(job) or
                meta["endpoint"] != engine.ssh[-1] or meta["scheduler"] != engine.scheduler or
                meta["port"] != engine.config.get("port",22)):
            raise ProtocolError("Configuration does not match job")
        prepared = PreparedJob(task, str(path), meta=meta)
        if args.action == "fetch":
            result = engine.fetch(prepared)
            data = {"job_id":job, "fetched":bool(result)}
            status = 0 if result else 1
        elif args.action == "cancel":
            confirmed = engine.cancel(prepared)
            data = {"job_id":job, "requested":True, "scheduler_id":meta["jid"],
                    "scheduler_state":meta["cleanup_state"], "needs_reconciliation":not confirmed}
            status = 0 if confirmed else 1
        else:
            state = engine.state(prepared)
            if state in {"done", "absent"}:
                record = engine.fetch(prepared)
                state = record.state if record else "unknown"
            data = {"job_id":job, "state":state}
    print(json.dumps(data, ensure_ascii=False) if args.json else "  ".join(f"{k}={v}" for k,v in data.items()))
    return status
