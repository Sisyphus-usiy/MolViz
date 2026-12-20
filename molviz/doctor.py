"""Bounded, offline probes for the MolViz command line."""
import importlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


def _probe_command(argv, timeout=10):
    try:
        result = subprocess.run(argv, capture_output=True, timeout=timeout, check=False)
        output = result.stdout or result.stderr
        encoding = "utf-16" if b"\0" in output and output.startswith((b"\xff\xfe", b"\xfe\xff")) else (
            "utf-16-le" if b"\0" in output else "utf-8")
        return result.returncode == 0, output.decode(encoding, "replace").strip()
    except (OSError, subprocess.TimeoutExpired) as exc:
        return False, str(exc)


def _check_modules(add, *, core=False):
    modules = {}
    hints = {"tkinter": "Use a Python distribution with Tcl/Tk.",
             "numpy": "Use the portable runtime or a Python environment with NumPy.",
             "pyscf": "Use the PySCF interpreter or set MOLVIZ_PYSCF_PYTHON for the calculation engine."}
    for name, hint in hints.items():
        if core and name != "numpy":
            add(name, "SKIP", "Optional; not checked by headless core profile.")
            continue
        try:
            module = importlib.import_module(name)
            modules[name] = module
            version = getattr(module, "__version__", getattr(module, "TkVersion", "available"))
            if name == "pyscf":
                version = f"{version}, {module.lib.num_threads()} CPU threads"
            add(name, "PASS", str(version))
        except Exception as exc:
            add(name, "FAIL", f"{type(exc).__name__}: {exc}", hint)
    return modules


def _check_display(add, tk):
    if tk is None:
        add("display", "SKIP", "Tkinter unavailable")
        return
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        add("display", "SKIP", str(exc), "Run from a desktop session to check display settings.")
        return
    try:
        root.withdraw()
        from tkinter import font
        fonts = {family.casefold() for family in font.families(root)}
        preferred = ("Microsoft YaHei UI", "Microsoft YaHei", "SimHei", "PingFang SC", "Noto Sans CJK SC")
        cjk = next((name for name in preferred if name.casefold() in fonts), None)
        add("display", "PASS", f"Tk {root.tk.call('info', 'patchlevel')}, "
            f"{root.winfo_fpixels('1i') / 96:.2f}x DPI")
        add("font", "PASS" if cjk else "WARN",
            cjk or "No preferred Chinese font found (e.g. Noto Sans CJK SC).")
    finally:
        root.destroy()


def _check_write(add, name, directory, fix):
    try:
        if fix:
            directory.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=directory, prefix=".molviz-doctor-") as handle:
            handle.write(b"write probe")
            handle.flush()
        add(name, "PASS", str(directory))
    except OSError as exc:
        add(name, "FAIL", f"{directory}: {exc}", "Choose a writable directory or use --fix to create it.")


def _check_platform(add, tk):
    _check_display(add, tk)
    # This adapter has only the Windows -> WSL GPU path. Even a successful
    # cupy import on Linux would not validate native MolViz GPU dispatch.
    if sys.platform.startswith("linux"):
        add("gpu", "SKIP", "Native Linux GPU dispatch is not supported; use CPU mode.")
        add("wsl", "SKIP", "Windows-only WSL probe is not applicable on Linux.")
    else:
        try:
            gpu = importlib.import_module("gpu4pyscf")
            cupy = importlib.import_module("cupy")
            count = cupy.cuda.runtime.getDeviceCount()
            detail = (f"gpu4pyscf {gpu.__version__}, CUDA {cupy.cuda.runtime.runtimeGetVersion()}, "
                      f"{count} CUDA devices")
            add("gpu", "PASS" if count else "WARN", detail)
        except Exception as exc:
            add("gpu", "WARN", f"{type(exc).__name__}: {exc}", "Use CPU mode if CUDA is unavailable.")

        wsl = shutil.which("wsl.exe")
        if wsl:
            ok, detail = _probe_command([wsl, "--list", "--quiet"], timeout=5)
            ready, reason = _probe_command([wsl, "--exec", "true"], timeout=5) if ok else (False, detail)
            add("wsl", "PASS" if ready else "WARN",
                f"Distros: {'; '.join(detail.splitlines()) or 'none'}. "
                + ("Default distro executes true." if ready else f"Probe failed: {reason}"))
        else:
            add("wsl", "SKIP", "wsl.exe unavailable")


def _cpu_doctor(args):
    from .engine.pyscf import PySCFEngine

    if args.fix or args.jobs_root is not None:
        raise ValueError("doctor --profile cpu 只探测依赖，不接受 --fix 或 --jobs-root")
    state = PySCFEngine({"mode": "cpu", "python": getattr(args, "pyscf_python", None)}).cpu_readiness()
    if args.json:
        print(json.dumps(state, ensure_ascii=False))
    else:
        print(f"PySCF CPU {state['state']} ({state['reason']}) @ {state['interpreter']}")
        print(state["detail"])
        for job, info in state["job_types"].items():
            if info["blocked_by"]:
                print(f"  {job}: 依赖不可用 ({', '.join(info['blocked_by'])})")
    return 0 if state["available"] else 1


def cmd_doctor(args):
    if getattr(args, "profile", "full") == "cpu":
        return _cpu_doctor(args)
    if getattr(args, "pyscf_python", None) is not None:
        raise ValueError("--pyscf-python 仅适用于 doctor --profile cpu")
    from molviz.engine.registry import default_engines

    checks = []

    def add(name, status, detail, hint=""):
        checks.append(dict(name=name, status=status, detail=detail, hint=hint))

    add("python", "PASS" if sys.version_info >= (3, 10) else "FAIL",
        f"{sys.version.split()[0]} @ {Path(sys.executable).absolute()}",
        "Use Python 3.10 or later.")
    core = getattr(args, "profile", "full") == "core"
    modules = _check_modules(add, core=True) if core else _check_modules(add)
    if core:
        for name in ("display", "gpu", "wsl"):
            add(name, "SKIP", "Outside headless core profile.")
    else:
        _check_platform(add, modules.get("tkinter"))

    cwd = Path.cwd()
    jobs = Path(args.jobs_root or os.environ.get("MOLVIZ_JOBS") or cwd / "molviz_jobs").expanduser().absolute()
    cache = Path(os.environ.get("MOLVIZ_HESS_CACHE") or jobs / ".hess-cache").expanduser().absolute()
    for name, path in (("cwd", cwd), ("jobs_root", jobs), ("cache", cache)):
        _check_write(add, name, path, args.fix)
    try:
        nearest = next((path for path in (jobs, *jobs.parents) if path.exists()), cwd)
        add("disk", "PASS", f"{shutil.disk_usage(nearest).free / 2**30:.2f} GiB free @ {nearest.anchor}")
    except OSError as exc:
        add("disk", "WARN", str(exc))

    if core:
        from .engine.mock import MockEngine
        engines = [MockEngine()]
        for engine in ("g09", "pyscf"):
            add(f"engine:{engine}", "SKIP", "Optional engine; not checked by headless core profile.")
            checks[-1]["available"] = None
    else:
        engines = default_engines(pyscf_config={"mode": "cpu"})
    for engine in engines:
        try:
            health = engine.health()
            available, detail = health["available"], health["detail"]
        except Exception as exc:
            available, detail = False, str(exc)
        status = "PASS" if available else "WARN"
        hint = ""
        if engine.name == "pyscf":
            detail = f"CPU interpreter {engine.python}: {detail}"
            if not available:
                status = "FAIL"
                hint = "Check MOLVIZ_PYSCF_PYTHON, PySCF installation and worker script."
            # Two venv executables can be symlinks to the same base Python,
            # but have different site-packages. Keep their invocation paths.
            elif Path(engine.python).absolute() != Path(sys.executable).absolute():
                for row in checks:
                    if row["name"] == "pyscf" and row["status"] == "FAIL":
                        row.update(status="WARN", hint="GUI runtime only. Separate CPU engine verified.")
        add(f"engine:{engine.name}", status, str(detail), hint)
        checks[-1]["available"] = bool(available)

    summary = {state: sum(row["status"] == state for row in checks)
               for state in ("PASS", "WARN", "FAIL", "SKIP")}
    if args.json:
        print(json.dumps({"checks": checks, "summary": summary}, ensure_ascii=False))
    else:
        for row in checks:
            print(f"{row['status']:4}  {row['name']:15}  {row['detail']}")
            if row["hint"] and row["status"] in ("WARN", "FAIL"):
                print(f"       {row['hint']}")
        print("  ".join(f"{state}={count}" for state, count in summary.items()))
    return int(bool(summary["FAIL"]))
