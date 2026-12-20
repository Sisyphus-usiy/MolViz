# -*- coding: utf-8 -*-
"""假引擎 mock：不真算，但把状态机、文件布局、取消、失败分支都走一遍。

它存在的意义只有一个 —— 让连接层（协议/注册表/CLI）在没有计算软件、没有
计算资源的机器上也能被测通。

行为由 task.options 里的 mock.* 控制（测试专用，不出现在 capabilities 里）：

    mock.duration   总时长（秒，默认 0.15，会乘 latency_scale）
    mock.steps      分几步走（默认 4，每步发一次进度）
    mock.energy     返回的能量（hartree，默认 -76.0）
    mock.fail       失败注入：true 或错误码字符串（E_COMPUTE / E_TIMEOUT …）
    mock.fail_at    在哪一阶段失败：prepare / run（默认 run）
    mock.converge   opt 任务是否收敛（默认 true）
    mock.imaginary  虚频列表（默认 []，只有 freq 任务用）
"""

from __future__ import annotations

import json
import os
import time

from . import protocol
from .base import Engine, EngineError, PreparedJob, common_option_spec
from .protocol import Result, Timing, error_result, ok_result, utcnow

__all__ = ["MockEngine", "DEFAULT_DURATION"]

DEFAULT_DURATION = 0.15
DEFAULT_ENERGY = -76.0
DEFAULT_FREQUENCIES = [1100.0, 1250.0, 3200.0]


class MockEngine(Engine):
    """内存里的假引擎；永远可用，跑得飞快。"""

    name = "mock"
    protocol_version = protocol.PROTOCOL_VERSION

    def __init__(self, config=None):
        super().__init__(config)
        self.latency_scale = float(self.config.get("latency_scale") or 1.0)

    # ---------------------------------------------------------------- 能力
    def capabilities(self):
        return {
            "name": self.name,
            "protocol_version": self.protocol_version,
            "job_types": list(protocol.JOB_TYPES),
            "methods": ["B3LYP", "HF", "mock"],
            "bases": ["6-31G(d)", "STO-3G", "mock"],
            "options": common_option_spec(),
            "features": {"trajectory": True, "frequencies": True, "cancel": True,
                         "progress": True, "async": True},
            "resources": {"nproc": {"min": 1, "max": 1024},
                          "memory_mb": {"min": 100},
                          "timeout_s": True},
            "notes": "测试用假引擎：行为由 task.options 的 mock.* 控制，不参与真实计算",
        }

    def health(self):
        return {"available": True, "detail": "内存假引擎，无需安装"}

    # ---------------------------------------------------------------- prepare
    def prepare(self, task, workdir):
        # 结构先解析一遍：引用文件坏了要在准备阶段就报 E_INPUT，而不是跑一半才说
        molecule = task.resolve_molecule()
        options = dict(task.options or {})
        if str(options.get("mock.fail_at", "")).strip().lower() == "prepare":
            raise EngineError("mock 引擎：按 mock.fail_at=prepare 在准备阶段失败",
                              code=self._fail_code(options))

        workdir = os.path.abspath(workdir)
        os.makedirs(os.path.join(workdir, "input"), exist_ok=True)
        os.makedirs(os.path.join(workdir, "output"), exist_ok=True)

        plan = {
            "kind": "mock",
            "job_type": task.job_type,
            "n_atoms": molecule.n_atoms(),
            "duration_s": self._duration(options),
            "steps": self._steps(options),
            "fail": options.get("mock.fail", False),
            "fail_at": options.get("mock.fail_at", "run"),
        }
        with open(os.path.join(workdir, "input", "mock_plan.json"), "w", encoding="utf-8", newline="\n") as fh:
            json.dump(plan, fh, ensure_ascii=False, indent=2)
            fh.write("\n")
        task.save(os.path.join(workdir, "input", "task_snapshot.json"))

        prepared = PreparedJob(task=task, workdir=workdir, command=None,
                               meta={"kind": "in-process", "pid": None, "plan": plan})
        return prepared

    # ---------------------------------------------------------------- run
    def run(self, prepared, on_progress=None):
        task = prepared.task
        options = dict(task.options or {})
        molecule = task.resolve_molecule()
        duration = self._duration(options)
        steps = self._steps(options)
        slice_s = duration / float(steps)

        started_at = utcnow()
        t0 = time.perf_counter()
        self._emit(on_progress, phase="run", fraction=0.0, step=0,
                   message="mock 引擎开始（%s / %s/%s，%d 个原子）"
                           % (task.job_type, task.method, task.basis, molecule.n_atoms()))

        log_lines = [
            "mock engine (MolViz connection layer) v0.1",
            "job_id: %s" % task.id,
            "job_type: %s  method: %s  basis: %s" % (task.job_type, task.method, task.basis),
            "atoms: %d  charge: %d  mult: %d" % (molecule.n_atoms(), molecule.charge, molecule.mult),
            "planned steps: %d  duration: %.3fs" % (steps, duration),
        ]

        done_steps = 0
        for i in range(1, steps + 1):
            if prepared.cancel.wait(slice_s):
                return self._finish_cancelled(prepared, molecule, log_lines, i - 1, steps,
                                              started_at, t0)
            done_steps = i
            log_lines.append("step %d/%d ok" % (i, steps))
            self._emit(on_progress, phase="run", fraction=i / float(steps), step=i,
                       message="mock：第 %d/%d 步" % (i, steps))

        # 收尾产物
        output_dir = prepared.output_dir
        os.makedirs(output_dir, exist_ok=True)
        geometry, trajectory = self._write_geometry(output_dir, molecule, task.job_type, done_steps)

        energy = self._energy(options)
        frequencies, imaginary = self._spectrum(task.job_type, options)
        converged = None
        if task.job_type == "opt":
            converged = bool(options.get("mock.converge", True))

        log_lines.append("energy: %.10f hartree" % energy)
        if task.job_type in ("freq", "opt"):
            log_lines.append("frequencies: %s" % " ".join("%.2f" % f for f in frequencies))
        log_lines.append("Normal termination (mock)")
        log_path = os.path.join(output_dir, "mock.log")
        self._write_lines(log_path, log_lines)

        timing = Timing(started_at=started_at, finished_at=utcnow(),
                        wall_s=time.perf_counter() - t0)
        artifacts = self._artifacts(prepared, log_path, geometry)

        fail_code = self._fail_code(options, only_on_run=True)
        if fail_code:
            with open(log_path, "a", encoding="utf-8", newline="\n") as fh:
                fh.write("Error termination (mock): injected failure %s\n" % fail_code)
            return error_result(task, fail_code,
                                "mock 引擎：按 mock.fail 注入 %s" % fail_code,
                                timing=timing, log_path="output/mock.log",
                                geometry=geometry, artifacts=artifacts,
                                energy=energy if fail_code != "E_TIMEOUT" else None,
                                frequencies=frequencies, imaginary=imaginary,
                                converged=converged, opt_steps=done_steps)

        if task.job_type == "opt" and converged is False:
            return error_result(task, "E_NOCONV",
                                "mock 引擎：优化 %d 步内没有收敛（mock.converge=false）" % done_steps,
                                timing=timing, log_path="output/mock.log",
                                geometry=geometry, artifacts=artifacts,
                                energy=energy, frequencies=frequencies,
                                imaginary=imaginary, converged=False, opt_steps=done_steps)

        result = ok_result(task, timing=timing, log_path="output/mock.log",
                           geometry=geometry, artifacts=artifacts,
                           energy=energy, energy_label="mock", energy_unit="hartree",
                           frequencies=frequencies, imaginary=imaginary,
                           converges_hint=None)
        result.converged = converged
        result.opt_steps = done_steps if task.job_type == "opt" else 0
        return result

    # ---------------------------------------------------------------- 内部
    def _duration(self, options):
        try:
            value = float(options.get("mock.duration", DEFAULT_DURATION))
        except (TypeError, ValueError):
            value = DEFAULT_DURATION
        return max(0.0, value) * max(0.0, self.latency_scale)

    def _steps(self, options):
        try:
            value = int(options.get("mock.steps", 4))
        except (TypeError, ValueError):
            value = 4
        return max(1, min(1000, value))

    def _energy(self, options):
        try:
            return float(options.get("mock.energy", DEFAULT_ENERGY))
        except (TypeError, ValueError):
            return DEFAULT_ENERGY

    def _spectrum(self, job_type, options):
        if job_type not in ("freq", "opt"):
            return [], []
        raw = options.get("mock.frequencies", DEFAULT_FREQUENCIES)
        if not isinstance(raw, (list, tuple)):
            raw = DEFAULT_FREQUENCIES
        frequencies = []
        for value in raw:
            try:
                frequencies.append(float(value))
            except (TypeError, ValueError):
                continue
        if not frequencies:
            frequencies = list(DEFAULT_FREQUENCIES)
        raw = options.get("mock.imaginary", [])
        imaginary = []
        if isinstance(raw, (list, tuple)):
            for value in raw:
                try:
                    imaginary.append(float(value))
                except (TypeError, ValueError):
                    continue
        return frequencies + imaginary, imaginary

    def _fail_code(self, options, only_on_run=False):
        fail = options.get("mock.fail", False)
        fail_at = str(options.get("mock.fail_at", "run")).strip().lower()
        if only_on_run and fail_at == "prepare":
            return ""
        if not fail:
            return ""
        if isinstance(fail, str):
            code = fail.strip().upper()
            if code in ("E_COMPUTE", "E_TIMEOUT", "E_ENGINE_CRASH", "E_INTERNAL", "E_NOCONV"):
                return code
        return "E_COMPUTE"

    def _finish_cancelled(self, prepared, molecule, log_lines, done_steps, steps, started_at, t0):
        output_dir = prepared.output_dir
        os.makedirs(output_dir, exist_ok=True)
        log_lines.append("cancelled after step %d/%d" % (done_steps, steps))
        log_path = os.path.join(output_dir, "mock.log")
        self._write_lines(log_path, log_lines)
        timing = Timing(started_at=started_at, finished_at=utcnow(),
                        wall_s=time.perf_counter() - t0)
        return error_result(prepared.task, "E_CANCELLED",
                            "mock 引擎：第 %d/%d 步被取消" % (done_steps, steps),
                            timing=timing, log_path="output/mock.log",
                            geometry={"final": None, "trajectory": None},
                            converged=None, opt_steps=done_steps)

    def _write_geometry(self, output_dir, molecule, job_type, done_steps):
        os.makedirs(output_dir, exist_ok=True)
        final_path = os.path.join(output_dir, "final.xyz")
        self._write_lines(final_path, molecule.to_xyz("mock final geometry").splitlines())
        traj = {"final": "output/final.xyz", "trajectory": None}
        if job_type == "opt":
            frames = []
            for step in range(max(1, min(done_steps, 6))):
                scale = 1.0 + 0.002 * step
                coords = [(x * scale, y * scale, z * scale) for (x, y, z) in molecule.coords]
                frame = protocol.MoleculeData(symbols=molecule.symbols, coords=coords,
                                              charge=molecule.charge, mult=molecule.mult,
                                              title="mock step %d" % (step + 1))
                frames.append(frame.to_xyz("mock step %d" % (step + 1)))
            traj_path = os.path.join(output_dir, "traj.xyz")
            self._write_lines(traj_path, "".join(frames).splitlines())
            traj["trajectory"] = "output/traj.xyz"
        return traj, traj["trajectory"]

    def _artifacts(self, prepared, log_path, geometry):
        items = [{"path": "output/mock.log", "role": "log"}]
        if geometry.get("final"):
            items.append({"path": geometry["final"], "role": "geometry"})
        if geometry.get("trajectory"):
            items.append({"path": geometry["trajectory"], "role": "trajectory"})
        return items

    @staticmethod
    def _write_lines(path, lines):
        with open(path, "w", encoding="utf-8", newline="\n") as fh:
            fh.write("\n".join(lines) + "\n")
