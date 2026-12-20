"""Platform-neutral source identity for pinned PySCF and MolViz modules."""
from __future__ import annotations

import hashlib
from pathlib import Path


def source_sha256(path):
    """Hash source with CRLF normalized to LF; hash native binaries verbatim."""
    p = Path(path)
    data = p.read_bytes()
    if p.suffix.lower() in (".py", ".pyw"):
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def module_sha256(module):
    return source_sha256(module.__file__)
