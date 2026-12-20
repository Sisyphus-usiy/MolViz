# -*- coding: utf-8 -*-
"""Gaussian 09 适配器。

这一层是引擎专有的：route、%Mem、.gjf、link 9999 这些概念只出现在本文件里，
协议层（protocol.py）完全不知道它们的存在。换 ORCA / Q-Chem 时只需要再写一个
同构的适配器，registry 与 CLI 不用动。

可配置项（构造参数 config，或环境变量）：

    executable / MOLVIZ_G09   可执行文件名或绝对路径（默认 "g09"）
    memory_mb                 默认内存（MI 里给 memory_mb 优先）
    nproc                     默认核数
    timeout_s                 默认超时（秒，0 = 不限）
    scratch                   GAUSS_SCRDIR（默认作业 run 目录）
    env                       额外环境变量 dict

约定：命令行是 g09 <input.gjf> <output.out>，工作目录是作业的 run/ 子目录，
所以 %chk 用相对文件名就落在 run/ 里。
"""

from __future__ import annotations

import math
import os
import re
import shutil
import subprocess
import time

from . import protocol
from .base import Engine, PreparedJob, as_bool
from .protocol import Result, Timing, error_result, ok_result, utcnow

__all__ = ["GaussianEngine", "ELEMENTS"]

ELEMENTS = [
    "", "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne", "Na", "Mg", "Al", "Si",
    "P", "S", "Cl", "Ar", "K", "Ca", "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni",
    "Cu", "Zn", "Ga", "Ge", "As", "Se", "Br", "Kr", "Rb", "Sr", "Y", "Zr", "Nb", "Mo",
    "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn", "Sb", "Te", "I", "Xe", "Cs", "Ba",
    "La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb",
    "Lu", "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg", "Tl", "Pb", "Bi", "Po",
    "At", "Rn", "Fr", "Ra", "Ac", "Th", "Pa", "U", "Np", "Pu", "Am", "Cm", "Bk", "Cf",
    "Es", "Fm", "Md", "No", "Lr", "Rf", "Db", "Sg", "Bh", "Hs", "Mt", "Ds", "Rg", "Cn",
    "Nh", "Fl", "Mc", "Lv", "Ts", "Og",
]

_JOB_TYPE_ROUTE = {"opt": "opt", "freq": "freq", "sp": "sp", "td": "td"}
_ORIENTATION_RE = re.compile(r"^\s*(Standard|Input) orientation:\s*$", re.M | re.I)
_SCF_RE = re.compile(r"SCF Done:")
_STEP_RE = re.compile(r"Step number\s+(\d+)")
_OPT_DONE_RE = re.compile(r"Optimization completed")


class _LogTail:
    """增量读取 Gaussian 输出，只保留最后一行不完整内容。

    运行中每秒轮询都全量读 .out 会让长日志的累计 I/O 和内存随轮询次数增长；
    这里按字节 offset 追加读取，按换行切分，最后一行不完整时留到下次。
    文件被截断或替换（inode 改变 / 变小）时自动从头重读。
    """

    def __init__(self):
        self._offset = 0
        self._inode = None
        self._pending = b""
        self._scf_count = 0
        self._step_no = 0
        self._opt_done = False
        self.bytes_read = 0
        self.resets = 0

    def reset(self):
        self._offset = 0
        self._inode = None
        self._pending = b""
        self._scf_count = 0
        self._step_no = 0
        self._opt_done = False
        self.resets += 1

    def update(self, path):
        try:
            stat = os.stat(path)
        except OSError:
            return self._scf_count, self._step_no
        if self._inode is None:
            self._inode = stat.st_ino
        elif stat.st_ino != self._inode or stat.st_size < self._offset:
            self.reset()
            self._inode = stat.st_ino
        try:
            with open(path, "rb") as handle:
                handle.seek(self._offset)
                chunk = handle.read()
                self._offset = handle.tell()
        except OSError:
            return self._scf_count, self._step_no
        self.bytes_read += len(chunk)
        if not chunk:
            return self._scf_count, self._step_no
        data = self._pending + chunk
        lines = data.split(b"\n")
        self._pending = lines.pop()
        text = b"\n".join(lines).decode("utf-8", "replace")
        self._scf_count += len(_SCF_RE.findall(text))
        for match in _STEP_RE.finditer(text):
            try:
                self._step_no = max(self._step_no, int(match.group(1)))
            except (TypeError, ValueError):
                pass
        if _OPT_DONE_RE.search(text):
            self._opt_done = True
        return self._scf_count, self._step_no

    def message(self, elapsed):
        if self._opt_done:
            return "优化完成，收尾中（%.0fs）" % elapsed
        if self._step_no:
            return "优化第 %d 步，SCF %d 次（%.0fs）" % (
                self._step_no, self._scf_count, elapsed)
        if self._scf_count:
            return "SCF 已收敛 %d 次（%.0fs）" % (self._scf_count, elapsed)
        return "运行中（%.0fs）" % elapsed


_COMMON_INSTALLS = (
    r"D:\g09w\g09.exe",
    r"C:\G09W\g09.exe",
    r"D:\G16W\g16.exe",
    r"C:\G16W\g16.exe",
    r"D:\Gaussian09\g09.exe",
    r"D:\Gaussian16\g16.exe",
)


class GaussianEngine(Engine):
    """调用本机 g09 运行 .gjf，读 .out 得到结果。"""

    name = "g09"
    protocol_version = protocol.PROTOCOL_VERSION

    def __init__(self, config=None):
        super().__init__(config)
        cfg = self.config
        self.executable = str(cfg.get("executable") or os.environ.get("MOLVIZ_G09") or "g09")
        self.default_memory_mb = int(cfg.get("memory_mb") or 2000)
        self.default_nproc = int(cfg.get("nproc") or 8)
        self.default_timeout_s = int(cfg.get("timeout_s") or 0)
        self.scratch = cfg.get("scratch") or ""
        self.extra_env = dict(cfg.get("env") or {})
        self._proc = None
        self._proc_lock = None

    # ---------------------------------------------------------------- 能力
    def capabilities(self):
        return {
            "name": self.name,
            "protocol_version": self.protocol_version,
            "job_types": list(protocol.JOB_TYPES),
            "methods": "any",          # 交给 Gaussian 的 route 自己校验
            "bases": "any",
            "options": {
                "solvent": {"type": "str", "default": ""},
                "dispersion": {"type": "enum", "values": ["none", "d3", "d3bj"], "default": "none"},
                "integral_grid": {"type": "enum", "values": ["default", "ultrafine"], "default": "default"},
                "scf_tight": {"type": "bool", "default": False},
                "calc_fc": {"type": "bool", "default": False},
                "nosymm": {"type": "bool", "default": False},
                "stable": {"type": "bool", "default": False},
                "guess_mix": {"type": "bool", "default": False},
                "extra_keywords": {"type": "str", "default": ""},
                "opt_freq": {"type": "bool", "default": False,
                             "note": "opt 任务顺带算频率（route 用 opt freq）"},
            },
            "features": {"trajectory": True, "frequencies": True, "cancel": True,
                         "progress": True, "checkpoint": True},
            "resources": {"nproc": {"min": 1, "max": 256},
                          "memory_mb": {"min": 100},
                          "timeout_s": True},
            "notes": "需要本机已装 Gaussian 09（g09 或 MOLVIZ_G09 指向可执行文件）",
        }

    def health(self):
        path = self._resolve_executable()
        if path:
            return {"available": True, "detail": path}
        return {"available": False,
                "detail": "找不到 Gaussian 可执行文件 %r；可用 config['executable'] "
                          "或环境变量 MOLVIZ_G09 指定" % self.executable}

    def _resolve_executable(self):
        target = self.executable
        if os.path.isabs(target) and os.path.isfile(target):
            return target
        found = shutil.which(target)
        if found:
            return found
        for suffix in (".exe", ".bat", ".cmd"):
            found = shutil.which(target + suffix)
            if found:
                return found
        if os.path.isfile(target):
            return os.path.abspath(target)
        # Windows 上 g09/g16 通常不加入 PATH：只对默认名做常见安装目录回退，
        # 显式配置的路径不猜。
        if os.path.basename(target).lower() in ("g09", "g09.exe", "g16", "g16.exe"):
            for candidate in _COMMON_INSTALLS:
                if os.path.isfile(candidate):
                    return candidate
        return ""

    # ---------------------------------------------------------------- prepare
    def prepare(self, task, workdir):
        path = self._resolve_executable()
        # 没有 g09 也允许先生成输入（预览/存档）；提交时注册表会用 health() 拦成
        # E_ENGINE_MISSING，直接 run() 也会返回同样的错误码。
        if not path:
            path = self.executable

        molecule = task.resolve_molecule()
        workdir = os.path.abspath(workdir)
        input_dir = os.path.join(workdir, "input")
        output_dir = os.path.join(workdir, "output")
        run_dir = os.path.join(workdir, "run")
        for path_ in (input_dir, output_dir, run_dir):
            os.makedirs(path_, exist_ok=True)

        options = dict(task.options or {})
        job_type = self._route_job_type(task, options)
        route = self._build_route(task, options, job_type)
        nproc = int(task.resources.nproc or self.default_nproc)
        memory_mb = int(task.resources.memory_mb or self.default_memory_mb)
        mem = self._mem_string(memory_mb)
        chk = "%s.chk" % task.id
        gjf_text = self._compose(molecule, route, mem, nproc, chk)

        gjf_path = os.path.join(input_dir, "job.gjf")
        with open(gjf_path, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(gjf_text)
        with open(os.path.join(input_dir, "route.txt"), "w", encoding="utf-8", newline="\n") as fh:
            fh.write(route + "\n")
        task.save(os.path.join(input_dir, "task_snapshot.json"))

        out_name = "job.out"
        out_abs = os.path.join(output_dir, out_name)
        env = dict(os.environ)
        env.update(self.extra_env)
        scratch = self.scratch or os.path.join(run_dir, "scratch")
        os.makedirs(scratch, exist_ok=True)
        env["GAUSS_SCRDIR"] = scratch
        # g09.exe 只是启动器，真正的 l1.exe/l103.exe 靠 GAUSS_EXEDIR 找；
        # 没设过就按可执行文件所在目录推，并把它加进 PATH。
        exe_dir = os.path.dirname(os.path.abspath(path))
        if exe_dir and not env.get("GAUSS_EXEDIR"):
            env["GAUSS_EXEDIR"] = exe_dir
        if exe_dir:
            env["PATH"] = exe_dir + os.pathsep + env.get("PATH", "")

        prepared = PreparedJob(
            task=task, workdir=workdir,
            command=[path, gjf_path, out_abs],
            env=env,
            meta={
                "kind": "gaussian",
                "executable": path,
                "gjf": "input/job.gjf",
                "out": "output/job.out",
                "route": route,
                # Validate the submitted molecule even if its source changes later.
                "submitted_symbols": list(molecule.symbols),
                "submitted_linear": self._is_linear(molecule.coords),
                "submitted_kind": job_type,
                "mem": mem,
                "nproc": nproc,
                "chk": chk,
                "cwd": "run",
                "timeout_s": int(task.resources.timeout_s or self.default_timeout_s or 0),
            },
        )
        return prepared

    def _route_job_type(self, task, options):
        job_type = _JOB_TYPE_ROUTE.get(task.job_type, task.job_type)
        if as_bool(options.get("opt_freq"), False) and job_type in ("opt", "freq"):
            return "optfreq"
        return job_type

    def _build_route(self, task, options, job_type):
        from .. import inputgen   # 延迟导入：引擎模块不依赖 GUI/渲染栈

        switches = []
        dispersion = str(options.get("dispersion", "none") or "none").lower()
        if dispersion in ("d3", "d3bj", "gd3bj", "d3(bj)"):
            switches.append("d3")
        if as_bool(options.get("integral_grid"), False) or \
                str(options.get("integral_grid", "")).lower() == "ultrafine":
            switches.append("ultrafine")
        for key, switch in (("scf_tight", "scftight"), ("calc_fc", "calcfc"),
                            ("nosymm", "nosymm"), ("stable", "stable"),
                            ("guess_mix", "guessmix")):
            if as_bool(options.get(key), False):
                switches.append(switch)
        solv_opt = options.get("solvent", "") or ""
        solvent_model = "IEF-PCM"
        if isinstance(solv_opt, dict):
            solvent = str(solv_opt.get("solvent", "") or "")
            model = str(solv_opt.get("model", "") or "").upper()
            if model in ("SMD", "PCM", "IEF-PCM"):
                solvent_model = "SMD" if model == "SMD" else "IEF-PCM"
        else:
            solvent = str(solv_opt)
        extra = str(options.get("extra_keywords", "") or "")
        return inputgen.build_route(task=job_type, method=task.method, basis=task.basis,
                                    solvent=solvent, solvent_model=solvent_model,
                                    switches=tuple(switches), extra=extra)

    def _mem_string(self, memory_mb):
        # Gaussian 的 %Mem 缺省单位是 MW（兆字，8 字节），不是 MB。
        # 协议里的 memory_mb 明确是 MB，必须带 MB 后缀，否则 2000 会被读成 16 GB。
        return "%dMB" % max(100, int(memory_mb))

    def _compose(self, molecule, route, mem, nproc, chk):
        # compose_gjf 要的是 structure.Molecule（带 to_gjf），协议里的是
        # MoleculeData（纯数据），这里做一次适配。
        from .. import inputgen
        from ..structure import Molecule
        mol = Molecule()
        mol.title = (molecule.title or "%s/%s %s"
                     % (route.split()[1] if len(route.split()) > 1 else "MolViz",
                        molecule.charge, molecule.mult))
        mol.charge = int(molecule.charge)
        mol.mult = int(molecule.mult)
        for sym, xyz in zip(molecule.symbols, molecule.coords):
            mol.add_atom(sym, xyz)
        return inputgen.compose_gjf(mol, route, mem=mem, nproc=nproc, chk=chk)

    # ---------------------------------------------------------------- run
    def run(self, prepared, on_progress=None):
        meta = prepared.meta
        exe = meta.get("executable") or ""
        if not exe or not os.path.isfile(exe):
            return error_result(prepared.task, "E_ENGINE_MISSING",
                                "Gaussian 可执行文件不存在：%r" % exe,
                                log_path=None, timing=None)

        task = prepared.task
        run_dir = prepared.run_dir
        out_path = prepared.abspath(meta.get("out", "output/job.out"))
        timeout_s = int(meta.get("timeout_s") or 0)
        started_at = utcnow()
        t0 = time.perf_counter()

        self._emit(on_progress, phase="run", fraction=0.0, step=0,
                   message="启动 %s" % os.path.basename(exe))
        # 旧输出绝不能留给本次解析：g09 启动失败时，上一次的 job.out 还在，
        # 会被误判成这次算成功了。
        for stale in (out_path,
                      os.path.join(prepared.output_dir, "final.xyz"),
                      os.path.join(prepared.output_dir, "traj.xyz")):
            try:
                if os.path.isfile(stale):
                    os.remove(stale)
            except OSError:
                pass

        log_dir = os.path.join(run_dir, "logs")
        os.makedirs(log_dir, exist_ok=True)
        console_path = os.path.join(log_dir, "g09_console.log")
        console = open(console_path, "w", encoding="utf-8", errors="replace", newline="\n")
        try:
            # g09.exe 是启动器：第一个参数是输入 .gjf 的绝对路径，第二个是输出 .out；
            # cwd 留在 run/ 让 .chk 和临时文件落在这里。
            proc = subprocess.Popen(
                prepared.command or meta.get("command"), cwd=run_dir, env=prepared.env,
                stdout=console, stderr=subprocess.STDOUT,
                universal_newlines=True, errors="replace")
        except OSError as exc:
            return error_result(task, "E_ENGINE_MISSING",
                                "启动 Gaussian 失败：%s" % exc,
                                timing=Timing(started_at=started_at, finished_at=utcnow(),
                                              wall_s=time.perf_counter() - t0))
        self._proc = proc

        cancelled = False
        timed_out = False
        last_report = 0.0
        tail = _LogTail()
        while True:
            if prepared.cancel.is_set():
                cancelled = True
                self._terminate(proc)
                break
            if timeout_s > 0 and (time.perf_counter() - t0) > timeout_s:
                timed_out = True
                self._terminate(proc)
                break
            code = proc.poll()
            if code is not None:
                break
            now = time.perf_counter()
            if now - last_report > 1.0:
                last_report = now
                scf_count, step_no = tail.update(out_path)
                self._emit(on_progress, phase="run", fraction=-1.0, step=step_no,
                           message=tail.message(now - t0))
            time.sleep(0.2)

        try:
            proc.wait(timeout=10)
        except Exception:
            pass
        try:
            console.close()
        except Exception:
            pass
        self._proc = None
        elapsed = time.perf_counter() - t0
        timing = Timing(started_at=started_at, finished_at=utcnow(), wall_s=elapsed)

        if cancelled:
            return error_result(task, "E_CANCELLED",
                                "作业被取消（已终止 g09 进程）", timing=timing,
                                log_path=self._rel(out_path, prepared))
        if timed_out:
            return error_result(task, "E_TIMEOUT",
                                "作业超过 %d 秒超时，已终止 g09 进程" % timeout_s,
                                timing=timing, log_path=self._rel(out_path, prepared))

        if not os.path.isfile(out_path):
            return error_result(task, "E_ENGINE_CRASH",
                                "g09 结束但没生成输出文件 %s（退出码 %s）"
                                % (os.path.basename(out_path), proc.returncode),
                                timing=timing)
        text = self._read_text(out_path)
        if not text.strip():
            return error_result(task, "E_ENGINE_CRASH",
                                "g09 输出文件为空（退出码 %s）" % proc.returncode,
                                timing=timing, log_path=self._rel(out_path, prepared))

        return self._result_from_output(task, prepared, out_path, text, timing,
                                        proc.returncode)

    def _result_from_output(self, task, prepared, out_path, text, timing,
                            returncode=None):
        from .. import gout
        meta = prepared.meta or {}
        kind = meta.get("submitted_kind") or self._route_job_type(task, task.options or {})
        needs_opt = kind in ("opt", "optfreq")
        symbols = meta.get("submitted_symbols")
        linear = meta.get("submitted_linear")
        if symbols is None:  # Older prepared jobs did not store this information.
            try:
                molecule = task.resolve_molecule()
                symbols = molecule.symbols
                linear = self._is_linear(molecule.coords)
            except (OSError, ValueError, TypeError, RuntimeError):
                symbols = None
        natoms = len(symbols) if symbols else None
        frames = self._standard_orientations(text, symbols) if symbols or not needs_opt else []
        if needs_opt and frames:
            linear = self._is_linear(frames[-1][1])
        try:
            info = gout.parse_text(text, path=out_path, natoms=natoms, linear=linear)
        except Exception as exc:
            return error_result(task, "E_INTERNAL",
                                "解析 Gaussian 输出失败：%s" % exc,
                                detail=repr(exc), timing=timing,
                                log_path=self._rel(out_path, prepared))

        if info.get("cpu_time"):
            timing.cpu_time = str(info["cpu_time"])
        geometry = self._geometry(prepared, frames, needs_opt)
        artifacts = [{"path": self._rel(out_path, prepared), "role": "log"}]
        if geometry.get("final"):
            artifacts.append({"path": geometry["final"], "role": "geometry"})
        if geometry.get("trajectory"):
            artifacts.append({"path": geometry["trajectory"], "role": "trajectory"})
        common = dict(timing=timing, log_path=self._rel(out_path, prepared),
                      geometry=geometry, artifacts=artifacts,
                      energy=info.get("energy"), energy_label=info.get("energy_label"),
                      frequencies=list(info.get("frequencies") or []),
                      imaginary=list(info.get("imaginary") or []),
                      converged=info.get("converged"),
                      opt_steps=int(info.get("opt_steps") or 0))

        normal = bool(info.get("normal_termination"))
        error_text = (info.get("error") or "").strip()

        if error_text:
            code = "E_COMPUTE"
            message = "Gaussian 报错：%s" % self._short(error_text)
            if "Link 9999" in text and task.job_type == "opt":
                code = "E_NOCONV"
                message = "Gaussian 优化未收敛（Link 9999）：%s" % self._short(error_text)
            return error_result(task, code, message, timing=timing,
                                log_path=common["log_path"], geometry=geometry,
                                artifacts=artifacts, energy=common["energy"],
                                energy_label=common["energy_label"],
                                frequencies=common["frequencies"],
                                imaginary=common["imaginary"],
                                converged=False, opt_steps=common["opt_steps"])

        if not normal:
            return error_result(task, "E_ENGINE_CRASH",
                                "g09 非正常结束（无 Normal termination，退出码 %s）"
                                % returncode,
                                timing=timing, log_path=common["log_path"],
                                geometry=geometry, artifacts=artifacts,
                                energy=common["energy"], energy_label=common["energy_label"],
                                frequencies=common["frequencies"],
                                imaginary=common["imaginary"],
                                converged=False, opt_steps=common["opt_steps"])

        if returncode not in (None, 0):
            return error_result(task, "E_ENGINE_CRASH",
                                "Gaussian reported normal termination but exited with code %s" % returncode,
                                **dict(common, converged=False))

        # Both optfreq entry points require both stages in the output route.
        required = ("opt", "freq") if kind == "optfreq" else (kind,)
        missing = [name for name in required if name in info["requested"]
                   and not info["requested"][name]]
        if missing:
            return error_result(task, "E_COMPUTE",
                                "输出 route 与请求的阶段不符：要求 %s，实际 route 是 %r"
                                % (" + ".join(required).upper(), info.get("route")),
                                timing=timing, log_path=common["log_path"],
                                geometry=geometry, artifacts=artifacts,
                                energy=common["energy"], energy_label=common["energy_label"],
                                frequencies=common["frequencies"],
                                imaginary=common["imaginary"],
                                converged=False, opt_steps=common["opt_steps"])

        stage_missing = list(info.get("missing") or [])
        if natoms and info["natoms"] != natoms:
            stage_missing.append("output atom count differs from the submitted molecule")
        if needs_opt and not geometry.get("final"):
            stage_missing.append("missing or invalid final orientation (atom order, elements or coordinates)")
        if stage_missing:
            code = "E_NOCONV" if (info["requested"]["opt"]
                                  or info["requested"]["freq"]) else "E_COMPUTE"
            return error_result(task, code,
                                "Gaussian 正常结束，但请求的阶段产物不完整："
                                + "；".join(stage_missing),
                                timing=timing, log_path=common["log_path"],
                                geometry=geometry, artifacts=artifacts,
                                energy=common["energy"], energy_label=common["energy_label"],
                                frequencies=common["frequencies"],
                                imaginary=common["imaginary"],
                                converged=False, opt_steps=common["opt_steps"])

        result = ok_result(task, **common)
        result.ok = True
        result.extra["process_returncode"] = returncode
        result.extra["stage_missing"] = []
        return result

    @staticmethod
    def _is_linear(coords):
        """判断分子是否共线：频率模数是 3N-5 而不是 3N-6。"""
        pts = [tuple(float(v) for v in xyz) for xyz in (coords or ())]
        if len(pts) < 3:
            return True
        origin = pts[0]
        vec = None
        for p in pts[1:]:
            d = (p[0] - origin[0], p[1] - origin[1], p[2] - origin[2])
            if (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]) > 1e-12:
                vec = d
                break
        if vec is None:
            return True
        scale = (vec[0] * vec[0] + vec[1] * vec[1] + vec[2] * vec[2]) ** 0.5
        for p in pts[2:]:
            d = (p[0] - origin[0], p[1] - origin[1], p[2] - origin[2])
            cross = (vec[1] * d[2] - vec[2] * d[1],
                     vec[2] * d[0] - vec[0] * d[2],
                     vec[0] * d[1] - vec[1] * d[0])
            norm = (cross[0] * cross[0] + cross[1] * cross[1] + cross[2] * cross[2]) ** 0.5
            dnorm = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]) ** 0.5
            if norm > 1e-6 * max(1.0, scale * dnorm):
                return False
        return True

    # ---------------------------------------------------------------- cancel
    def cancel(self, prepared):
        prepared.cancel.set()
        proc = self._proc
        if proc is not None:
            try:
                proc.terminate()
            except Exception:
                pass
        return True

    @staticmethod
    def _terminate(proc):
        try:
            proc.terminate()
            proc.wait(timeout=5)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass

    # ---------------------------------------------------------------- 输出解析
    def _geometry(self, prepared, coords, needs_opt):
        if not coords:
            return {"final": None, "trajectory": None}
        symbols, final = coords[-1]
        output_dir = prepared.output_dir
        os.makedirs(output_dir, exist_ok=True)
        final_path = os.path.join(output_dir, "final.xyz")
        self._write_xyz(final_path, symbols, final, "g09 final geometry")
        geometry = {"final": "output/final.xyz", "trajectory": None}
        if needs_opt and len(coords) > 1:
            lines = []
            for index, (symbols_i, coords_i) in enumerate(coords):
                lines.extend(self._xyz_lines(symbols_i, coords_i, "g09 frame %d" % (index + 1)))
            traj_path = os.path.join(output_dir, "traj.xyz")
            with open(traj_path, "w", encoding="utf-8", newline="\n") as fh:
                fh.write("\n".join(lines) + "\n")
            geometry["trajectory"] = "output/traj.xyz"
        return geometry

    @staticmethod
    def _standard_orientations(text, expected=None):
        # Standard and Input are different reference frames. Never splice them
        # into one trajectory, or fall back to a prior step if the last is bad.
        headings = list(_ORIENTATION_RE.finditer(text))
        if not headings:
            return []
        kind = headings[-1][1].lower()
        frames = []
        for i, heading in enumerate(headings):
            if heading[1].lower() != kind:
                continue
            end = headings[i + 1].start() if i + 1 < len(headings) else len(text)
            parts = re.split(r"(?m)^[ \t]*-{5,}[ \t\r]*$", text[heading.end():end], maxsplit=3)
            if len(parts) != 4 or "Angstroms" not in parts[1]:
                return []
            symbols, coords = [], []
            for index, line in enumerate(parts[2].strip().splitlines(), 1):
                row = line.split()
                if len(row) != 6:
                    return []
                try:
                    center, number, _ = map(int, row[:3])
                    xyz = tuple(float(v.replace("D", "E")) for v in row[3:])
                except ValueError:
                    return []
                if (center != index or not 0 < number < len(ELEMENTS)
                        or not all(map(math.isfinite, xyz))):
                    return []
                symbols.append(ELEMENTS[number])
                coords.append(xyz)
            if not symbols or (expected and symbols != list(expected)):
                return []
            frames.append((symbols, coords))
        return frames

    def _write_xyz(self, path, symbols, coords, comment):
        with open(path, "w", encoding="utf-8", newline="\n") as fh:
            fh.write("\n".join(self._xyz_lines(symbols, coords, comment)) + "\n")

    @staticmethod
    def _xyz_lines(symbols, coords, comment):
        lines = ["%d" % len(symbols), comment]
        for sym, (x, y, z) in zip(symbols, coords):
            lines.append("%-2s %14.8f %14.8f %14.8f" % (sym, x, y, z))
        return lines

    @staticmethod
    def _read_text(path):
        try:
            with open(path, "r", encoding="utf-8", errors="replace") as fh:
                return fh.read()
        except OSError:
            return ""

    @staticmethod
    def _rel(path, prepared):
        try:
            return os.path.relpath(path, prepared.workdir).replace(os.sep, "/")
        except ValueError:
            return path.replace(os.sep, "/")

    @staticmethod
    def _short(text, limit=300):
        text = " ".join(text.split())
        return text if len(text) <= limit else text[:limit] + "..."
