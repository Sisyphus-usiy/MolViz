"""Bind a GUI mode preview to the result that produced it, never to atom count."""
from dataclasses import dataclass
import json
from pathlib import Path
import re

import numpy as np

from . import mode_integrity, parsers, vibplay


@dataclass
class Playback:
    modes: vibplay.ModeData
    xyz: np.ndarray
    final_path: str
    integrity: str = "not_applicable"

    def matches(self, mol):
        # Displacements are Cartesian in this exact frame. No Kabsch fit, no
        # permutation of equivalent atoms. XYZ output has eight decimals in Å.
        return (mol is not None and [a.sym for a in mol.atoms] == self.modes.symbols
                and np.allclose(mol.coords(), self.xyz, atol=1e-8, rtol=0))


def _run_file(job_dir, run_id, name):
    """Resolve only the declared run. Never fall back to a same-named root file."""
    if not job_dir or not name:
        raise ValueError("Missing job directory or artifact")
    job = Path(job_dir).resolve(strict=True)
    path = Path(str(name).replace("\\", "/"))
    root = job
    if run_id:
        if not re.fullmatch(r"[A-Za-z0-9_-]+", run_id):
            raise ValueError("Invalid run ID")
        root = job / "runs" / run_id
    if not path.is_absolute():
        path = (job if path.parts[:1] == ("runs",) else root) / path
    path = path.resolve(strict=True)
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError("Artifact outside this run")
    return path


def load_playback(job_dir, result, modes_path, frequencies):
    """Check row order, displacements, symbols and the equilibrium reference.

    This checks consistency of local artifacts, not their authenticity. Older
    PySCF files without a known normalization remain readable via load_modes.
    """
    if not result.ok or result.state != "done":
        raise ValueError("Not a completed result")
    extra = result.extra or {}
    run_id = extra.get("run_id")
    path = _run_file(job_dir, run_id, modes_path)
    acceptance = extra.get("acceptance")
    native = (result.engine == "pyscf" and extra.get("device") != "gpu"
              and not extra.get("fallback_reason"))
    if native and isinstance(acceptance, dict) and "modes_integrity" in acceptance:
        if not run_id or acceptance.get("mode") != "cpu" or extra.get("device") != "cpu":
            raise mode_integrity.ModeIntegrityError("Mode record does not belong to this native run")
        expected = Path(job_dir).resolve(strict=True) / "runs" / run_id / mode_integrity.MODES_PATH
        if path != expected:
            raise mode_integrity.ModeIntegrityError("Mode file not in its recorded run")
        request = acceptance.get("requested")
        natm = request.get("natoms") if isinstance(request, dict) else None
        blob = mode_integrity.checked_bytes(path, acceptance["modes_integrity"], natm, len(frequencies))
        modes = vibplay.load_checked_mode_bytes(blob)
        integrity = "match"
    else:
        modes = vibplay.load_modes(path)
        integrity = "legacy_unverified" if native else "not_applicable"
    if result.engine == "pyscf" and modes.convention != "pyscf-cartesian-max-atom-v1":
        raise ValueError("Unverified PySCF displacement convention")
    if (not modes.symbols or len(modes) != len(frequencies) or
            not np.allclose(modes.frequencies, frequencies, rtol=0, atol=1e-8)):
        raise ValueError("Mode rows do not match result")
    # float32 export of individually normalized displacement vectors
    if not np.allclose(np.linalg.norm(modes.displacements, axis=2).max(axis=1),
                       1.0, atol=1e-6, rtol=0):
        raise ValueError("Invalid maximum displacement")

    final = (result.geometry or {}).get("final")
    if final:
        path = _run_file(job_dir, run_id, final)
        if path.suffix.lower() != ".xyz":
            raise ValueError("Expected final XYZ")
        mol = parsers.parse_xyz(path.read_text(encoding="utf-8"))
        symbols, xyz = [a.sym for a in mol.atoms], mol.coords()
        final_path = str(path)
        if result.engine == "pyscf":
            # Detect a stale or manually edited final.xyz even when it has
            # the same elements. Use worker metadata only from this run.
            for artifact in result.artifacts or ():
                if artifact.get("role") != "result":
                    continue
                record = _run_file(job_dir, run_id, artifact["path"])
                rows = json.loads(record.read_text(encoding="utf-8"))["final_xyz"]
                coords = np.asarray([row[1:] for row in rows], dtype=float)
                if ([row[0] for row in rows] != symbols or xyz.shape != coords.shape
                        or not np.allclose(xyz, coords, atol=1e-8, rtol=0)):
                    raise ValueError("Worker geometry differs from final XYZ")
    else:
        # A standalone PySCF freq does not write final.xyz. Use the worker's
        # actual input, not a currently open file or a user-editable source path.
        if result.engine != "pyscf" or extra.get("geometry_source") == "opt_final":
            raise ValueError("Missing final geometry")
        path = _run_file(job_dir, run_id, "input/job.json")
        spec = json.loads(path.read_text(encoding="utf-8"))
        if spec["job_type"] != "freq":
            raise ValueError("Not a standalone frequency calculation")
        symbols = [row[0] for row in spec["atoms"]]
        xyz = np.asarray([row[1:] for row in spec["atoms"]], dtype=float)
        final_path = ""
    if (symbols != modes.symbols or xyz.shape != (modes.natm, 3) or
            not np.isfinite(xyz).all()):
        raise ValueError("Mismatch between normal modes and reference structure")
    return Playback(modes, xyz, final_path, integrity)
