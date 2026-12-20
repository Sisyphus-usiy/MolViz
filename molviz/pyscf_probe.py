"""Dependency-only checks in the selected PySCF interpreter (no calculation)."""
import importlib
import json
import os
import subprocess

_SCHEMA = "molviz.pyscf-cpu-readiness/1"
_MARKER = "MOLVIZ_CPU_READINESS\t"
_PROBE_TIMEOUT = 20
_GEOM_JOBS = frozenset(("opt", "tdopt", "ts", "irc"))
JOBS = ("sp", "freq", "td", "orb", "opt", "tdopt", "ts", "irc", "scan:rigid", "scan:relaxed")


def _import(name, *, attribute=None):
    try:
        mod = importlib.import_module(name)
        if attribute and not callable(getattr(mod, attribute, None)):
            raise ImportError(f"{name}.{attribute} is missing or not callable")
        return {"status": "ok", "module": name, "detail": "", "version": str(getattr(mod, "__version__", ""))}
    except ModuleNotFoundError as exc:
        return {"status": "missing", "module": name, "missing": exc.name,
                "detail": str(exc)[:300], "version": ""}
    except Exception as exc:
        return {"status": "import_error", "module": name,
                "detail": f"{type(exc).__name__}: {exc}"[:300], "version": ""}


def _checks():
    # Same callable the worker actually imports. find_spec() alone cannot
    # diagnose a broken install or a missing transitive import.
    pyscf = _import("pyscf")
    if pyscf["status"] == "ok":
        for module in ("pyscf.gto", "pyscf.scf", "pyscf.dft"):
            part = _import(module)
            if part["status"] != "ok":
                pyscf = part
                break
    solver = {"status": "skipped", "module": "pyscf.geomopt.geometric_solver",
              "detail": "core PySCF modules did not load", "version": ""}
    if pyscf["status"] == "ok":
        solver = _import("geometric")
        if solver["status"] == "ok":
            kernel = _import("pyscf.geomopt.geometric_solver", attribute="kernel")
            if kernel["status"] != "ok":
                solver = kernel
    return {"pyscf": pyscf, "geometry_solver": solver}


def inspect_cpu(python, worker, extra_env=None):
    """Return import readiness, not a guarantee that a scientific job will succeed."""
    python = os.path.abspath(os.path.expanduser(python))
    # Do not resolve the executable symlink; venv identity depends on this path.
    base = dict(schema=_SCHEMA, engine="pyscf", device="cpu", interpreter=python,
                worker=os.path.abspath(worker), state="unavailable",
                available=False, reason="", detail="", dependencies={}, job_types={})
    for key, path in (("interpreter", python), ("worker", worker)):
        if not os.path.isfile(path):
            base.update(reason=key + "_missing",
                        detail=f"Missing {key}; verify the selected PySCF interpreter and installed worker.")
            return base

    env = dict(os.environ)
    env.update(extra_env or {})
    # Match native interpreter selection, do not mutate the caller's environment.
    env.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    try:
        proc = subprocess.run([python, "-B", __file__], capture_output=True, env=env,
                              encoding="utf-8", errors="replace", timeout=_PROBE_TIMEOUT, check=False)
        rows = [line[len(_MARKER):] for line in proc.stdout.splitlines() if line.startswith(_MARKER)]
        if proc.returncode or len(rows) != 1:
            errors = proc.stderr.strip().splitlines()
            detail = errors[-1][:300] if errors else f"Unexpected interpreter response ({proc.returncode})"
            base.update(reason="probe_failed", detail=detail)
            return base
        deps = json.loads(rows[0])
        if (not isinstance(deps, dict) or set(deps) != {"pyscf", "geometry_solver"}
                or any(not isinstance(row, dict) or row.get("status") not in
                       {"ok", "missing", "import_error", "skipped"} for row in deps.values())):
            raise ValueError("invalid CPU readiness response")
    except subprocess.TimeoutExpired:
        base.update(reason="probe_timeout", detail=f"CPU diagnosis exceeded {_PROBE_TIMEOUT} seconds.")
        return base
    except (OSError, ValueError) as exc:
        base.update(reason="probe_failed", detail=str(exc)[:300])
        return base

    base["dependencies"] = deps
    core, solver = deps["pyscf"], deps["geometry_solver"]
    base["available"] = core["status"] == "ok"
    blocker = core if not base["available"] else solver
    if blocker["status"] == "ok":
        base.update(state="ready", reason="imports_ok", detail="CPU dependency imports passed.")
    else:
        scope = "geometry_solver" if base["available"] else "pyscf"
        state = "limited" if base["available"] else "unavailable"
        base.update(state=state, reason=f"{scope}_{blocker['status']}", detail=blocker["detail"])
    for job in JOBS:
        geometry = job in _GEOM_JOBS or job == "scan:relaxed"
        requirements = ["pyscf", "geometry_solver"] if geometry else ["pyscf"]
        blocked = [name for name in requirements if deps[name]["status"] != "ok"]
        base["job_types"][job] = {"imports_ok": not blocked, "blocked_by": blocked}
    return base


if __name__ == "__main__":
    print(_MARKER + json.dumps(_checks(), ensure_ascii=True))
