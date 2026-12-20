"""Executable selection for standalone PySCF commands, no solver imports."""
import os
import shutil
import sys


def pyscf_executable(explicit=None):
    """Select once on the caller PATH, preserving an executable venv symlink."""
    selected = (explicit if explicit is not None else
                os.environ.get("MOLVIZ_PYSCF_PYTHON",sys.executable))
    requested = os.fsdecode(os.fspath(selected))
    if not requested or "\x00" in requested:
        raise ValueError("missing or invalid executable")
    expanded = os.path.expanduser(requested)
    if requested.startswith("~") and expanded.startswith("~"):
        raise ValueError("interpreter home could not be expanded")
    if "/" in expanded:
        # Anchor slash paths before entering the worker temporary directory.
        # Do not use realpath; a venv may rely on its launcher symlink spelling.
        found = os.path.abspath(expanded)
        if not os.path.isfile(found) or not os.access(found,os.X_OK):
            found = None
    else:
        # Search only caller PATH; cwd is permitted only when explicitly listed.
        found = shutil.which(expanded,path=os.environ.get("PATH",os.defpath))
    if not found:
        raise FileNotFoundError(expanded)
    return os.path.abspath(found)
