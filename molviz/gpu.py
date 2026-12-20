"""Probe CUDA in a child process, including driver/kernel compatibility."""
import json
import os
import subprocess
import sys

_MARKER = "MOLVIZ_GPU_STATUS "
_PROBE = r"""
import json
status = {}
try:
    import cupy
    status["cupy_version"] = cupy.__version__
    runtime = cupy.cuda.runtime
    status["cuda_driver"] = runtime.driverGetVersion()
    device = cupy.cuda.Device()
    properties = runtime.getDeviceProperties(device.id)
    name = properties["name"]
    status["device_name"] = name.decode("utf-8", "replace") if isinstance(name, bytes) else str(name)
    status["memory_free"], status["memory_total"] = device.mem_info
    if float(cupy.ones(2).sum()) != 2.0:
        raise RuntimeError("CUDA smoke kernel produced an unexpected value")
    import gpu4pyscf
    status["gpu4pyscf_version"] = gpu4pyscf.__version__
    status["available"] = True
except Exception as exc:
    status.update(available=False, reason=f"{type(exc).__name__}: {exc}")
print("MOLVIZ_GPU_STATUS " + json.dumps(status), flush=True)
"""


def gpu_status(command=None, env=None):
    """Return CUDA status. Memory fields are bytes and driver is the CUDA API version."""
    if command is None and os.name == "nt":
        from .engine.pyscf import PySCFEngine
        return PySCFEngine().gpu_status()
    stage = "probe_launch"
    code = "launch_error"
    status = dict.fromkeys(("gpu4pyscf_version", "cupy_version", "cuda_driver",
                            "device_name", "memory_total", "memory_free", "returncode"))
    status.update(available=False, reason=None, fallback_reason=None, host_python=sys.executable)
    try:
        argv = command(_PROBE) if command else [sys.executable, "-B", "-c", _PROBE]
        proc = subprocess.run(argv, capture_output=True, encoding="utf-8",
                              errors="replace", timeout=25, env=env)
        status["returncode"] = proc.returncode
        is_wsl = os.path.basename(str(argv[0])).lower() in {"wsl", "wsl.exe"}
        if proc.returncode:
            tail = (proc.stderr or proc.stdout).replace(chr(0), "").strip()[-1200:]
            status["reason"] = f"GPU 探测子进程退出码 {proc.returncode}。{tail}"
            denied = is_wsl and "Wsl/E_ACCESSDENIED" in (proc.stderr + proc.stdout).replace(chr(0), "")
            stage = "wsl_launch" if denied else "probe_process"
            code = "Wsl/E_ACCESSDENIED" if denied else "nonzero_exit"
            status["fallback_reason"] = dict(stage=stage, code=code, message=status["reason"])
            return status
        stage, code = "probe_output", "invalid_payload"
        line = next(line for line in proc.stdout.splitlines() if line.startswith(_MARKER))
        data = json.loads(line[len(_MARKER):])
        if not isinstance(data, dict) or type(data.get("available")) is not bool:
            raise ValueError("invalid GPU status payload")
        status.update(data)
        if not status["available"] and not status["reason"]:
            status["reason"] = "GPU 探测子进程未报告可用设备"
        if not status["available"]:
            stage, code = "cuda_probe", "device_unavailable"
    except (OSError, subprocess.TimeoutExpired, ValueError, StopIteration, IndexError) as exc:
        if isinstance(exc, subprocess.TimeoutExpired):
            stage, code = "probe_process", "timeout"
        status["reason"] = f"GPU 探测未完成（{type(exc).__name__}）"
        if isinstance(exc, OSError):
            status["reason"] += f" {exc}"
    if not status["available"]:
        status["fallback_reason"] = dict(stage=stage, code=code, message=status["reason"])
    return status
