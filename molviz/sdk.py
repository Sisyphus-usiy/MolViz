"""Headless MolViz API. The application supplies the existing numerics stack."""

from functools import wraps
import json
import math
import os
import re

from . import gout, inputgen, parsers, raster, render, solvent
from .camera import Camera
from .engine import protocol
from .engine.base import Engine, EngineError
from .engine.registry import JobRegistry, default_engines

__all__ = ["MolViz", "MolVizError"]

_STYLES = {"ball": render.STYLE_BALL, "stick": render.STYLE_STICK, "space": render.STYLE_SPACE}
_JOB_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")


class MolVizError(Exception):
    def __init__(self, code, message, hint="", exit_code=None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.hint = hint or (protocol.error_hint(code) if code in protocol.ERROR_CODES else "")
        self.exit_code = protocol.exit_code(code) if exit_code is None else exit_code


def _plain(value):
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _public(func):
    @wraps(func)
    def call(*args, **kwargs):
        try:
            value = _plain(func(*args, **kwargs))
            # Detach protocol objects and ensure the public value is strict JSON.
            return json.loads(json.dumps(value, ensure_ascii=False, allow_nan=False))
        except MolVizError:
            raise
        except protocol.ProtocolError as exc:
            raise MolVizError(exc.code, str(exc), exit_code=exc.exit_code) from None
        except EngineError as exc:
            raise MolVizError(exc.code, str(exc)) from None
        except FileNotFoundError as exc:
            raise MolVizError("E_NOT_FOUND", str(exc), exit_code=1) from None
        except FileExistsError as exc:
            raise MolVizError("E_EXISTS", str(exc)) from None
        except (TypeError, ValueError) as exc:
            raise MolVizError("E_USAGE", str(exc)) from None
        except OSError as exc:
            raise MolVizError("E_IO", str(exc)) from None
        except Exception:
            raise MolVizError("E_INTERNAL", "MolViz 操作失败") from None
    return call


def _describe(path, mol, atoms=False):
    scrf = solvent.parse_scrf(mol.route)
    data = {
        "file": os.path.abspath(path), "format": mol.fmt, "atoms": mol.n_atoms(),
        "bonds": len(mol.bonds), "bonds_from_file": bool(mol.bonds_from_file),
        "formula": mol.formula(), "charge": mol.charge, "mult": mol.mult,
        "title": mol.title, "route": mol.route, "header": list(mol.header or []),
        "hbonds": len(mol.hbonds()), "solvent": scrf, "solvent_text": solvent.describe(scrf),
        "elements": dict(sorted(mol.counts().items())), "ok": True,
    }
    if atoms:
        data["atom_list"] = [
            {"index": i + 1, "element": a.sym, "x": round(a.xyz[0], 6),
             "y": round(a.xyz[1], 6), "z": round(a.xyz[2], 6)}
            for i, a in enumerate(mol.atoms)
        ]
    return data


def _header(mol, key, default):
    for line in mol.header or []:
        stripped = line.strip()
        if stripped.lower().startswith("%" + key.lower() + "="):
            return stripped.split("=", 1)[1].strip()
    return default


def _build(mol, *, route=None, mem=None, nproc=None, switches=(), **options):
    if route:
        route = route.strip()
    else:
        valid = {name for name, _, _ in inputgen.SWITCHES}
        switches = [name.strip().lower() for name in switches or ()]
        for name in switches:
            if name not in valid:
                raise MolVizError("E_USAGE", "不认识的开关 %r；可选：%s" % (name, ", ".join(sorted(valid))))
        route = inputgen.build_route(switches=switches, **options)
    mem = str(mem or _header(mol, "Mem", "2GB"))
    nproc = str(nproc or _header(mol, "NProcShared", "8"))
    return {"route": route, "text": inputgen.compose_gjf(mol, route, mem=mem, nproc=nproc),
            "mem": mem, "nproc": nproc}


def _parse(path):
    info = gout.parse(path)
    info["file"] = os.path.abspath(path)
    scrf = solvent.parse_scrf(info.get("route"))
    info.update(solvent=scrf, solvent_text=solvent.describe(scrf), exit_code=gout.exit_code(info))
    return info


def _render(mol, out, width, height, style, *, ss=2, mode="none", force=False):
    if (type(width) is not int or type(height) is not int
            or width < 80 or height < 80 or style not in _STYLES):
        raise MolVizError("E_USAGE", "宽高至少 80 像素，样式为 ball、stick 或 space")
    out = os.path.abspath(out)
    if os.path.exists(out) and not force:
        raise MolVizError("E_EXISTS", "文件已存在：" + out)
    cam = Camera()
    cam.fit(mol)
    ops, _ = render.build(mol, cam, width, height, style=_STYLES[style],
                          show_labels=mode, hbonds=mol.hbonds())
    png = raster.png_bytes(raster.render_ops(ops, width, height, ss=ss))
    with open(out, "wb" if force else "xb") as fh:
        fh.write(png)
    return {"ok": True, "out": out, "width": width, "height": height, "style": style,
            "ss": 2 ** ss, "ops": len(ops), "label_mode": mode, "labels_drawn": False}


class MolViz:
    @_public
    def __init__(self, jobs_root=None, engine=None, engine_exe=None, *, plugins=None):
        self._closed = False
        self._plugins = plugins
        if isinstance(engine, Engine):
            self._default = engine.name
            self._registry = JobRegistry(jobs_root, [engine])
        else:
            if engine is not None and not isinstance(engine, str):
                raise MolVizError("E_USAGE", "engine 必须是引擎名称或 Engine 实例")
            self._default = engine or "mock"
            config = {"executable": os.fspath(engine_exe)} if engine_exe else {}
            self._registry = JobRegistry(jobs_root, default_engines(gaussian_config=config))
        if plugins is not None:
            plugins.install_engines(self._registry)
        self._registry.engine(self._default)

    def _open(self):
        if self._closed:
            raise MolVizError("E_USAGE", "MolViz 实例已关闭")

    def _read(self, path):
        self._open()
        custom = self._plugins.parser(os.path.splitext(os.fspath(path))[1]) if self._plugins else None
        return (custom or parsers.read)(path)

    @_public
    def info(self, path):
        return _describe(path, self._read(path))

    @_public
    def build_input(self, path, **options):
        return _build(self._read(path), **options)

    @_public
    def render(self, path, out, width=900, height=700, style="ball"):
        return _render(self._read(path), out, width, height, style)

    @_public
    def parse_output(self, path):
        self._open()
        return _parse(path)

    @_public
    def submit(self, task, wait=False, on_progress=None):
        self._open()
        if type(wait) is not bool or (on_progress is not None and not callable(on_progress)):
            raise MolVizError("E_USAGE", "wait 必须是布尔值，on_progress 必须可调用")
        if isinstance(task, (str, os.PathLike)):
            with open(task, encoding="utf-8") as fh:
                task = json.load(fh)
        if not isinstance(task, dict):
            raise MolVizError("E_USAGE", "task 必须是字典或 JSON 文件路径")
        data = json.loads(json.dumps(task, allow_nan=False))
        data.setdefault("engine", self._default)
        data.setdefault("resources", {})
        request = protocol.Task.from_dict(data)
        self._check_id(request.id)
        self._registry.engine(request.engine)
        callback = ((lambda event: on_progress(event.to_dict())) if on_progress else None)
        submitted = self._registry.submit(request, wait=wait, on_progress=callback)
        return submitted.to_dict() if wait else self._registry.status_snapshot(request.id)

    @staticmethod
    def _check_id(job_id):
        reserved = getattr(os.path, "isreserved", lambda name: False)
        if (not isinstance(job_id, str) or not _JOB_ID.fullmatch(job_id)
                or job_id.endswith(".") or reserved(job_id)):
            raise MolVizError("E_USAGE", "作业 ID 格式无效")

    def _job_status(self, job_id):
        self._open()
        self._check_id(job_id)
        try:
            return self._registry.status_snapshot(job_id)
        except protocol.ProtocolError as exc:
            if exc.code == "E_USAGE" and not os.path.exists(
                    os.path.join(self._registry.root, job_id, "status.json")):
                raise MolVizError("E_NOT_FOUND", "找不到作业 " + job_id, exit_code=1) from None
            raise

    @_public
    def status(self, job_id):
        return self._job_status(job_id)

    @_public
    def result(self, job_id):
        status = self._job_status(job_id)
        if status["state"] not in protocol.TERMINAL_STATES:
            raise MolVizError("E_PENDING", "作业结果尚未发布", exit_code=1)
        return self._registry.result(job_id).to_dict()

    @_public
    def artifact_manifest(self, job_id, *, run_id=None):
        """List terminal artifacts pinned to a saved run ID, or the current run."""
        self._open()
        self._check_id(job_id)
        return self._registry.artifact_manifest(job_id, run_id=run_id)

    @_public
    def cancel(self, job_id):
        self._job_status(job_id)
        self._registry.cancel(job_id)
        return self._registry.status_snapshot(job_id)

    @_public
    def engines(self):
        self._open()
        return self._registry.engines()

    @_public
    def aimd(self, task, *, pyscf_python=None, timeout=120):
        """Run a small Linux/Windows RHF Born–Oppenheimer trace; H2 may use fixed point charges."""
        self._open()
        from . import aimd
        try:
            return aimd.run(task, pyscf_python=pyscf_python, timeout=timeout)
        except aimd.AIMDError as exc:
            raise MolVizError(exc.code, str(exc)) from None

    @_public
    def aimd_restart(self, previous, *, expected_sha256, steps, pyscf_python=None, timeout=120):
        """Append to a digest-pinned complete RHF NVE trajectory without resetting its clock/drift."""
        self._open()
        from . import aimd, aimd_restart
        try:
            return aimd_restart.run(previous, expected_sha256=expected_sha256,steps=steps,
                                    pyscf_python=pyscf_python,timeout=timeout)
        except aimd.AIMDError as exc:
            raise MolVizError(exc.code,str(exc)) from None

    @_public
    def embedded_single_point(self, task, *, pyscf_python=None, timeout=120):
        """Compare vacuum RHF and fixed point-charge electrostatic embedding."""
        self._open()
        from . import point_charge_embedding as embedding

        try:
            return embedding.run(task, pyscf_python=pyscf_python, timeout=timeout)
        except embedding.EmbeddingError as exc:
            raise MolVizError(exc.code, str(exc)) from None

    @_public
    def counterpoise(self, task, *, pyscf_python=None, timeout=120):
        """Compute the bounded Linux two-fragment RHF Boys–Bernardi interaction."""
        self._open()
        from . import counterpoise
        try:
            return counterpoise.run(task, pyscf_python=pyscf_python, timeout=timeout)
        except counterpoise.CounterpoiseError as exc:
            raise MolVizError(exc.code, str(exc)) from None

    @_public
    def counterpoise_gradient(self, task, *, pyscf_python=None, timeout=120):
        """Return the scoped fixed-geometry CP interaction gradient and its negative force."""
        self._open()
        from . import counterpoise_gradient as calc
        try:
            return calc.run(task, pyscf_python=pyscf_python, timeout=timeout)
        except calc.CounterpoiseGradientError as exc:
            raise MolVizError(exc.code, str(exc)) from None

    @_public
    def uhf_cpcm_absorption(self, task, *, pyscf_python=None, timeout=120):
        """Stable UHF/TDHF discrete optical solute absorption in C-PCM; slow charge frozen."""
        self._open()
        from . import uhf_cpcm_absorption as calc
        try:
            return calc.run(task, pyscf_python=pyscf_python, timeout=timeout)
        except calc.UHFAlphaError as exc:
            raise MolVizError(exc.code, str(exc)) from None

    @_public
    def rhf_giao_shielding(self, task, *, pyscf_python=None, timeout=90):
        """All-electron closed-shell RHF/GIAO absolute NMR shielding tensors, in ppm."""
        self._open()
        from . import rhf_giao_shielding as calc
        try:
            return calc.run(task, pyscf_python=pyscf_python, timeout=timeout)
        except calc.ShieldingError as exc:
            raise MolVizError(exc.code, str(exc)) from None

    @_public
    def rks_svwn5_giao_shielding(self, task, *, pyscf_python=None, timeout=120):
        """Closed-shell density-only SVWN5 RKS GIAO absolute shielding tensors, in ppm."""
        self._open()
        from . import rks_svwn5_giao_shielding as calc
        try:
            return calc.run(task, pyscf_python=pyscf_python, timeout=timeout)
        except calc.ShieldingError as exc:
            raise MolVizError(exc.code, str(exc)) from None

    @_public
    def rks_pbe_giao_shielding(self, task, *, pyscf_python=None, timeout=120):
        """Closed-shell pure GGA PBE RKS GIAO absolute shielding tensors, in ppm."""
        self._open()
        from . import rks_pbe_giao_shielding as calc
        try:
            return calc.run(task, pyscf_python=pyscf_python, timeout=timeout)
        except calc.ShieldingError as exc:
            raise MolVizError(exc.code, str(exc)) from None

    @_public
    def rhf_ramsey_coupling(self, task, *, pyscf_python=None, timeout=120):
        """All five fixed-geometry closed-shell RHF indirect Ramsey J tensors, in Hz."""
        self._open()
        from . import rhf_ramsey_coupling as calc
        try:
            return calc.run(task, pyscf_python=pyscf_python, timeout=timeout)
        except calc.RamseyError as exc:
            raise MolVizError(exc.code, str(exc)) from None

    @_public
    def rhf_shg(self, task, *, pyscf_python=None, timeout=120):
        """Closed-shell real TDHF electric-dipole second harmonic first hyperpolarizability."""
        self._open()
        from . import rhf_shg as calc
        try:
            return calc.run(task, pyscf_python=pyscf_python, timeout=timeout)
        except calc.SHGError as exc:
            raise MolVizError(exc.code, str(exc)) from None

    @_public
    def rhf_mixed_beta(self, task, *, pyscf_python=None, timeout=120):
        """Closed-shell molecular TDHF signed sum- and difference-frequency first hyperpolarizability."""
        self._open()
        from . import rhf_mixed_beta as calc
        try:
            return calc.run(task, pyscf_python=pyscf_python, timeout=timeout)
        except calc.MixBetaError as exc:
            raise MolVizError(exc.code, str(exc)) from None

    @_public
    def pbc_gamma_phonons(self, task, *, pyscf_python=None, timeout=650):
        """Fixed-cell PBE/GTH-SZV Gamma nuclear force constants and optical modes."""
        self._open()
        from . import pbc_gamma_phonons as calc
        try:
            return calc.run(task, pyscf_python=pyscf_python, timeout=timeout)
        except calc.PBCError as exc:
            raise MolVizError(exc.code, str(exc)) from None

    @_public
    def pbc_kmesh_phonons(self, task, *, pyscf_python=None, timeout=1050):
        """Electronic-mesh PBE fixed-cell nuclear Gamma force constants and optical modes."""
        self._open()
        from . import pbc_kmesh_phonons as calc
        try:
            return calc.run(task, pyscf_python=pyscf_python, timeout=timeout)
        except calc.PBCError as exc:
            raise MolVizError(exc.code, str(exc)) from None

    @_public
    def pbc_kmesh_relax(self, task, *, pyscf_python=None, timeout=900):
        """Local fixed-cell PBE/GTH ionic relaxation with all internal Cartesian directions."""
        self._open()
        from . import pbc_kmesh_relax as calc
        try:
            return calc.run(task, pyscf_python=pyscf_python, timeout=timeout)
        except calc.PBCError as exc:
            error = MolVizError(exc.code, str(exc))
            if getattr(exc, "diagnostics", None) is not None:
                error.relaxation_diagnostics = exc.diagnostics
            raise error from None

    @_public
    def pbc_halfq(self, task, *, pyscf_python=None, timeout=1150):
        """Actual commensurate nuclear half-q odd force constants and pointwise signed phonon modes."""
        self._open()
        from . import pbc_halfq as calc
        try:
            return calc.run(task, pyscf_python=pyscf_python, timeout=timeout)
        except calc.PBCError as exc:
            error = MolVizError(exc.code, str(exc))
            if getattr(exc, "diagnostics", None) is not None:
                error.relaxation_diagnostics = exc.diagnostics
            raise error from None

    @_public
    def uks_optical_placzek(self, task, *, pyscf_python=None, timeout=330):
        """UKS solvent projected optical Raman activity, optionally with an actual computed harmonic mode."""
        self._open()
        from . import uks_optical_placzek as calc
        try:
            return calc.run(task, pyscf_python=pyscf_python, timeout=timeout)
        except calc.UHFAlphaError as exc:
            raise MolVizError(exc.code, str(exc)) from None

    @_public
    def uks_cpcm_vibrations(self, task, *, pyscf_python=None, timeout=280):
        """Moving-XC-grid semilocal UKS equilibrium-solvent Hessian and internal modes."""
        self._open()
        from . import uks_cpcm_vibrations as calc
        try:
            return calc.run(task, pyscf_python=pyscf_python, timeout=timeout)
        except calc.UHFAlphaError as exc:
            raise MolVizError(exc.code, str(exc)) from None

    @_public
    def uhf_cpcm_relax(self, task, *, pyscf_python=None, timeout=160):
        """Actual equilibrium-solvent UHF nuclear Hessian and projected internal modes."""
        self._open()
        from . import uhf_cpcm_relax as calc
        try:
            return calc.run(task, pyscf_python=pyscf_python, timeout=timeout)
        except calc.UHFAlphaError as exc:
            raise MolVizError(exc.code, str(exc)) from None

    @_public
    def uhf_cpcm_vibrations(self, task, *, pyscf_python=None, timeout=150):
        """Actual equilibrium-solvent UHF nuclear Hessian and projected internal modes."""
        self._open()
        from . import uhf_cpcm_vibrations as calc
        try:
            return calc.run(task, pyscf_python=pyscf_python, timeout=timeout)
        except calc.UHFAlphaError as exc:
            raise MolVizError(exc.code, str(exc)) from None

    @_public
    def uhf_optical_placzek(self, task, *, pyscf_python=None, timeout=120):
        """Projected UHF/TDHF optical solvent Placzek derivatives on supplied internal directions."""
        self._open()
        from . import uhf_optical_placzek as calc
        try:
            return calc.run(task, pyscf_python=pyscf_python, timeout=timeout)
        except calc.UHFAlphaError as exc:
            raise MolVizError(exc.code, str(exc)) from None

    @_public
    def uhf_cpcm_dynamic_polarizability(self, task, *, pyscf_python=None, timeout=120):
        """Stable UHF optical solute response with frozen slow C-PCM charge."""
        self._open()
        from . import uhf_cpcm_dynamic_alpha as calc
        try:
            return calc.run(task, pyscf_python=pyscf_python, timeout=timeout)
        except calc.UHFAlphaError as exc:
            raise MolVizError(exc.code, str(exc)) from None

    @_public
    def uks_cpcm_absorption(self, task, *, pyscf_python=None, timeout=120):
        """Stable UKS/TDDFT discrete optical solute absorption in C-PCM; slow charge frozen."""
        self._open()
        from . import uks_cpcm_absorption as calc
        try:
            return calc.run(task, pyscf_python=pyscf_python, timeout=timeout)
        except calc.UHFAlphaError as exc:
            raise MolVizError(exc.code, str(exc)) from None

    @_public
    def uks_cpcm_dynamic_polarizability(self, task, *, pyscf_python=None, timeout=120):
        """Stable semilocal UKS optical solute response with frozen slow C-PCM charge."""
        self._open()
        from . import uks_cpcm_dynamic_alpha as calc
        try:
            return calc.run(task, pyscf_python=pyscf_python, timeout=timeout)
        except calc.UHFAlphaError as exc:
            raise MolVizError(exc.code, str(exc)) from None

    @_public
    def uks_cpcm_polarizability(self, task, *, pyscf_python=None, timeout=120):
        """Compute equilibrium fixed-cavity semilocal UKS C-PCM solute static response and a fixed-charge control."""
        self._open()
        from . import uks_cpcm_alpha as calc
        try:
            return calc.run(task, pyscf_python=pyscf_python, timeout=timeout)
        except calc.UHFAlphaError as exc:
            raise MolVizError(exc.code, str(exc)) from None

    @_public
    def uks_isolated_transitions(self, task, *, pyscf_python=None, timeout=120):
        """Return isolated full adiabatic UKS transitions, Cartesian dipoles and dyads."""
        self._open()
        from . import uks_tddft_absorption as calc
        try:
            return calc.run(task, pyscf_python=pyscf_python, timeout=timeout)
        except calc.UHFAlphaError as exc:
            raise MolVizError(exc.code, str(exc)) from None

    @_public
    def uks_static_hyperpolarizability(self, task, *, pyscf_python=None, timeout=120):
        """Compute analytic open-shell SVWN UKS static cubic energy derivative."""
        self._open()
        from . import uks_static_beta as calc
        try:
            return calc.run(task, pyscf_python=pyscf_python, timeout=timeout)
        except calc.UHFAlphaError as exc:
            raise MolVizError(exc.code, str(exc)) from None

    @_public
    def uks_dynamic_polarizability(self, task, *, pyscf_python=None, timeout=120):
        """Compute spin-coupled open-shell semilocal UKS dynamic adiabatic response below the first pole."""
        self._open()
        from . import uks_dynamic_alpha as calc
        try:
            return calc.run(task, pyscf_python=pyscf_python, timeout=timeout)
        except calc.UHFAlphaError as exc:
            raise MolVizError(exc.code, str(exc)) from None

    @_public
    def uks_static_polarizability(self, task, *, pyscf_python=None, timeout=120):
        """Compute spin-coupled open-shell semilocal UKS static electric polarizability."""
        self._open()
        from . import uks_static_alpha as calc
        try:
            return calc.run(task, pyscf_python=pyscf_python, timeout=timeout)
        except calc.UHFAlphaError as exc:
            raise MolVizError(exc.code, str(exc)) from None

    @_public
    def uhf_tdhf_absorption(self, task, *, pyscf_python=None, timeout=120):
        """Compute selected stable UHF/TDHF length-gauge isolated absorption lines."""
        self._open()
        from . import uhf_tdhf_absorption as calc
        try:
            return calc.run(task, pyscf_python=pyscf_python, timeout=timeout)
        except calc.UHFAlphaError as exc:
            raise MolVizError(exc.code, str(exc)) from None

    @_public
    def uhf_raman(self, task, *, pyscf_python=None, timeout=120):
        """Compute static nonresonant harmonic Raman activities at a regular open-shell UHF minimum."""
        self._open()
        from . import uhf_raman as calc
        try:
            return calc.run(task, pyscf_python=pyscf_python, timeout=timeout)
        except calc.UHFAlphaError as exc:
            raise MolVizError(exc.code, str(exc)) from None

    @_public
    def uhf_cpcm_polarizability(self, task, *, pyscf_python=None, timeout=120):
        """Compute static solute-only fixed-SWIG C-PCM electric polarizability of open-shell UHF."""
        self._open()
        from . import uhf_cpcm_alpha as calc
        try:
            return calc.run(task, pyscf_python=pyscf_python, timeout=timeout)
        except calc.UHFAlphaError as exc:
            raise MolVizError(exc.code, str(exc)) from None

    @_public
    def uhf_static_hyperpolarizability(self, task, *, pyscf_python=None, timeout=120):
        """Compute clamped-nuclei static first electric hyperpolarizability of stable open-shell UHF."""
        self._open()
        from . import uhf_static_beta as calc
        try:
            return calc.run(task, pyscf_python=pyscf_python, timeout=timeout)
        except calc.UHFAlphaError as exc:
            raise MolVizError(exc.code, str(exc)) from None

    @_public
    def uhf_dynamic_polarizability(self, task, *, pyscf_python=None, timeout=120):
        """Compute real below-pole clamped-nuclei UHF/TDHF electric polarizability."""
        self._open()
        from . import uhf_dynamic_alpha as calc
        try:
            return calc.run(task, pyscf_python=pyscf_python, timeout=timeout)
        except calc.UHFAlphaError as exc:
            raise MolVizError(exc.code, str(exc)) from None

    @_public
    def uhf_static_polarizability(self, task, *, pyscf_python=None, timeout=120):
        """Compute static clamped-nuclei real-collinear UHF polarizability."""
        self._open()
        from . import uhf_static_alpha as calc
        try:
            return calc.run(task, pyscf_python=pyscf_python, timeout=timeout)
        except calc.UHFAlphaError as exc:
            raise MolVizError(exc.code, str(exc)) from None

    @_public
    def tdhf_polarizability(self, task, *, pyscf_python=None, timeout=120):
        """Compute small real below-first-pole clamped-nuclei RHF/TDHF polarizability."""
        self._open()
        from . import dynamic_alpha as calc
        try:
            return calc.run(task, pyscf_python=pyscf_python, timeout=timeout)
        except calc.DynamicPolarizabilityError as exc:
            raise MolVizError(exc.code, str(exc)) from None

    @_public
    def counterpoise_gradient_general(self, task, *, pyscf_python=None, timeout=120):
        """General bounded neutral-RHF Boys–Bernardi interaction gradient."""
        self._open()
        from . import counterpoise_general as calc
        from .counterpoise_gradient import CounterpoiseGradientError
        try:
            return calc.run(task,pyscf_python=pyscf_python,timeout=timeout)
        except CounterpoiseGradientError as exc:
            raise MolVizError(exc.code,str(exc)) from None

    @_public
    def cpcm_polarizability(self, task, *, pyscf_python=None, timeout=120):
        """Static clamped-nuclei solute dipole response with equilibrium fixed-cavity C-PCM."""
        self._open()
        from . import cpcm_alpha as calc
        try:
            return calc.run(task,pyscf_python=pyscf_python,timeout=timeout)
        except calc.CpcmPolarizabilityError as exc:
            raise MolVizError(exc.code,str(exc)) from None

    @_public
    def b3lyp_cpcm_polarizability(self, task, *, pyscf_python=None, timeout=120):
        """B3LYP static clamped-nuclei solute dipole response with equilibrium fixed-cavity C-PCM."""
        self._open()
        from . import b3lyp_cpcm_alpha as calc
        try:
            return calc.run(task,pyscf_python=pyscf_python,timeout=timeout)
        except calc.ERROR as exc:
            raise MolVizError(exc.code,str(exc)) from None

    @_public
    def tda_hessian(self, task, *, pyscf_python=None, timeout=120):
        """Fixed-geometry numerical Hessian of the first isolated gas RHF–TDA singlet."""
        self._open()
        from . import tda_numeric_hessian as calc
        try:
            return calc.run(task, pyscf_python=pyscf_python, timeout=timeout)
        except calc.HessianError as exc:
            raise MolVizError(exc.code, str(exc)) from None

    @_public
    def uccsdt_hessian(self,task,*,pyscf_python=None,timeout=150,solver=None):
        """Fixed-geometry numerical UCCSD(T) curvature; internal-ward-v1 is frozen, internal-ward-general-v1 experimentally checks bounded nonlinear neutral triatomic doublets."""
        self._open()
        from . import uccsdt_numeric_hessian as calc
        try:
            if solver is None:
                return calc.run(task,pyscf_python=pyscf_python,timeout=timeout)
            return calc.run(task,pyscf_python=pyscf_python,timeout=timeout,solver=solver)
        except calc.HessianError as exc:
            raise MolVizError(exc.code,str(exc)) from None

    @_public
    def periodic_pbe_bands(self, task, *, pyscf_python=None, timeout=120):
        """Sample fixed-density periodic KS eigenvalues (small Linux PBE reference)."""
        self._open()
        from . import pbc_bands
        try:
            return pbc_bands.run(task, pyscf_python=pyscf_python, timeout=timeout)
        except pbc_bands.PBCError as exc:
            raise MolVizError(exc.code, str(exc)) from None

    @_public
    def periodic_pbe_dos_rebin(self, path, *, source_sha256, sigma_ev, window_ev, bins):
        """Replot an imported original DOS; no new SCF or origin authentication."""
        self._open()
        from . import pbc_dos_rebin
        try:
            return pbc_dos_rebin.run(path,source_sha256=source_sha256,
                                     sigma_ev=sigma_ev,window_ev=window_ev,bins=bins)
        except pbc_dos_rebin.PBCError as exc:
            raise MolVizError(exc.code,str(exc)) from None

    @_public
    def periodic_pbe_dos(self, task, *, pyscf_python=None, timeout=120):
        """Sample finite-mesh PBE DOS with spin-degenerate atom Löwdin projections."""
        self._open()
        from . import pbc_dos
        try:
            return pbc_dos.run(task,pyscf_python=pyscf_python,timeout=timeout)
        except pbc_dos.PBCError as exc:
            raise MolVizError(exc.code,str(exc)) from None

    @_public
    def pbc_sampling_check(self, task, *, pyscf_python=None, timeout=360):
        """Cross two explicit FFT/XC and two unreduced k meshes; all four SCFs must pass."""
        self._open()
        from . import pbc_sampling
        try:
            return pbc_sampling.run(task,pyscf_python=pyscf_python,timeout=timeout)
        except pbc_sampling.PBCError as exc:
            raise MolVizError(exc.code,str(exc)) from None

    @_public
    def pbc_kmesh_single_point(self, task, *, pyscf_python=None, timeout=120):
        """Explicit small unreduced Gamma-centered periodic KRKS calculation (CPU)."""
        self._open()
        from . import pbc_kmesh

        try:
            return pbc_kmesh.run(task, pyscf_python=pyscf_python, timeout=timeout)
        except pbc_kmesh.PBCError as exc:
            raise MolVizError(exc.code, str(exc)) from None

    @_public
    def polyatomic_harmonic_fc(self, task, *, max_quanta=2):
        """Cold Condon sticks from a user-supplied harmonic pair on Linux/Windows CPU."""
        self._open()
        from . import polyatomic_harmonic_fc as FC
        try:
            return FC.run(task, max_quanta=max_quanta)
        except FC.Error as exc:
            raise MolVizError(exc.code, str(exc)) from None

    @_public
    def casscf_gradient(self, task, *, pyscf_python=None, timeout=120):
        """Bounded state-specific analytic CASSCF Cartesian gradient on Linux/Windows CPU."""
        self._open()
        from . import casscf_gradient as C
        try:
            return C.run(task,pyscf_python=pyscf_python,timeout=timeout)
        except C.Error as exc:
            raise MolVizError(exc.code,str(exc)) from None

    @_public
    def casscf4_gradient(self, task, *, pyscf_python=None, timeout=180):
        """Bounded orbital-optimized four-electron singlet CASSCF analytic gradient."""
        self._open()
        from . import casscf_gradient as C
        try:
            return C.run4(task,pyscf_python=pyscf_python,timeout=timeout)
        except C.Error as exc:
            raise MolVizError(exc.code,str(exc)) from None

    @_public
    def sa_casscf_gradient(self, task, *, pyscf_python=None, timeout=180):
        """Analytic Cartesian derivative of the optimized two-singlet weighted SA objective."""
        self._open()
        from . import sa_casscf_gradient as S
        try:
            return S.run(task,pyscf_python=pyscf_python,timeout=timeout)
        except S.Error as exc:
            raise MolVizError(exc.code,str(exc)) from None

    @_public
    def sa_casscf_electric_transition(self, task, *, pyscf_python=None, timeout=180):
        """Length-gauge electric transition from the first to the second shared-orbital singlet."""
        self._open()
        from . import sa_casscf_electric_transition as S
        try:
            return S.run(task,pyscf_python=pyscf_python,timeout=timeout)
        except S.Error as exc:
            raise MolVizError(exc.code,str(exc)) from None

    @_public
    def sa_casscf_derivative_coupling(self, task, *, pyscf_python=None, timeout=240):
        """Local numerical Cartesian SA-CASSCF coupling of two isolated real singlets."""
        self._open()
        from . import sa_casscf_derivative_coupling as S
        try:
            return S.run(task,pyscf_python=pyscf_python,timeout=timeout)
        except S.Error as exc:
            raise MolVizError(exc.code,str(exc)) from None

    @_public
    def sa_casscf_weighted_polarizability(self, task, *, pyscf_python=None, timeout=180):
        """Static electronic polarizability of the two-real-singlet SA weighted objective."""
        self._open()
        from . import sa_casscf_weighted_polarizability as S
        try:
            return S.run(task,pyscf_python=pyscf_python,timeout=timeout)
        except S.Error as exc:
            raise MolVizError(exc.code,str(exc)) from None

    @_public
    def sa_casscf_rootwise_gradient(self, task, *, pyscf_python=None, timeout=180):
        """Two analytic per-singlet gradients at the same optimized fixed-weight SA orbitals."""
        self._open()
        from . import sa_casscf_rootwise_gradient as R
        try:
            return R.run(task,pyscf_python=pyscf_python,timeout=timeout)
        except R.Error as exc:
            raise MolVizError(exc.code,str(exc)) from None

    @_public
    def sa_casscf_weighted_hyperpolarizability(self, task, *, pyscf_python=None, timeout=180):
        """Clamped-nuclei analytic static beta of the two-singlet fixed-weight SA objective."""
        self._open()
        from . import sa_casscf_weighted_hyperpolarizability as S
        try:
            return S.run(task,pyscf_python=pyscf_python,timeout=timeout)
        except S.Error as exc:
            raise MolVizError(exc.code,str(exc)) from None

    @_public
    def sa_casscf_rootwise_static_energy_polarizability(self, task, *, pyscf_python=None, timeout=180):
        """Per-root static energy curvature on one fixed-weight shared SA orbital branch."""
        self._open()
        from . import sa_casscf_rootwise_static_energy_polarizability as R
        try:
            return R.run(task,pyscf_python=pyscf_python,timeout=timeout)
        except R.Error as exc:
            raise MolVizError(exc.code,str(exc)) from None

    @_public
    def oniom_bridge(self, task, *, pyscf_python=None, timeout=120):
        """Fixed-partition single-bridge QM:QM subtractive energy and analytic real nuclear forces."""
        self._open()
        from . import oniom_bridge as S
        try:
            return S.run(task,pyscf_python=pyscf_python,timeout=timeout)
        except S.Error as exc:
            raise MolVizError(exc.code,str(exc)) from None

    @_public
    def spinfree_mrcisd(self, task, *, pyscf_python=None, timeout=120):
        """Tiny complete-reference uncontracted spin-free MR-CISD on fixed CASSCF orbitals."""
        self._open()
        from . import spinfree_mrcisd as S
        try:
            return S.run(task,pyscf_python=pyscf_python,timeout=timeout)
        except S.Error as exc:
            raise MolVizError(exc.code,str(exc)) from None

    @_public
    def dyall_sc_nevpt2(self, task, *, pyscf_python=None, timeout=120):
        """Strongly contracted Dyall correction of a fixed tiny four/six-electron CASSCF singlet."""
        self._open()
        from . import dyall_sc_nevpt2 as S
        try:
            return S.run(task,pyscf_python=pyscf_python,timeout=timeout)
        except S.Error as exc:
            raise MolVizError(exc.code,str(exc)) from None

    @_public
    def spinfree_mrcisd_absorption(self, task, *, pyscf_python=None, timeout=180):
        """Isolated length-gauge absorption in fixed-orbital spin-free MR-CISD."""
        self._open()
        from . import spinfree_mrcisd_absorption as A
        try:
            return A.run(task,pyscf_python=pyscf_python,timeout=timeout)
        except A.Error as exc:
            raise MolVizError(exc.code,str(exc)) from None

    @_public
    def fci_diatomic_positive_box_anharmonic(self, task):
        """Solve an isolated positive radial box on paired FCI surfaces."""
        self._open()
        from . import fci_diatomic_positive_box_anharmonic as E
        try:
            return E.run(task)
        except E.Error as exc:
            raise MolVizError(exc.code,str(exc)) from None

    @_public
    def fci_diatomic_harmonic_noncondon(self, task):
        """Integrate a bounded, phase-aligned R-dependent electronic transition dipole."""
        self._open()
        from . import fci_diatomic_harmonic_noncondon as E
        try:
            return E.run(task)
        except E.Error as exc:
            raise MolVizError(exc.code,str(exc)) from None

    @_public
    def fci_diatomic_harmonic_condon(self, task):
        """Return the model harmonic 0-0 and one-dimensional Condon progression."""
        self._open()
        from . import fci_diatomic_harmonic_condon as E
        try:
            return E.run(task)
        except E.Error as exc:
            raise MolVizError(exc.code,str(exc)) from None

    @_public
    def fci_relaxed_diatomic_emission(self, task):
        """Relax one isolated FCI stretch and return individually resolved lower lines."""
        self._open()
        from . import fci_relaxed_diatomic_emission as E
        try:
            return E.run(task)
        except E.Error as exc:
            raise MolVizError(exc.code,str(exc)) from None

    @_public
    def fci_relaxed_group_emission(self, task):
        """Grouped vertical E1 sticks only at a replayed fully relaxed upper FCI geometry."""
        self._open()
        from . import fci_relaxed_group_emission as E
        try:
            return E.run(task)
        except E.Error as exc:
            raise MolVizError(exc.code,str(exc)) from None

    @_public
    def fci_singlet_vertical_emission(self, task):
        """Compute a single isolated electronic FCI vertical emission line."""
        self._open()
        from . import fci_singlet_vertical_emission as E
        try:
            return E.run(task)
        except E.Error as exc:
            raise MolVizError(exc.code,str(exc)) from None

    @_public
    def fci_singlet_harmonic_00(self, task):
        """Optimize two isolated FCI singlets and report their harmonic 0-0 energy only."""
        self._open()
        from . import fci_singlet_harmonic_00 as E
        try:
            return E.run(task)
        except E.Error as exc:
            raise MolVizError(exc.code,str(exc)) from None

    @_public
    def fci_singlet_excited_ir(self, task):
        """Recompute one full-triangle excited FCI minimum and report harmonic IR mode groups."""
        self._open()
        from . import fci_singlet_excited_ir as E
        try:
            return E.run(task)
        except E.Error as exc:
            raise MolVizError(exc.code,str(exc)) from None

    @_public
    def fci_singlet_anharmonic_e(self, task):
        """Compute a reduced 2D finite-amplitude E-group transition on a verified FCI singlet."""
        self._open()
        from . import fci_singlet_anharmonic_e as E
        try:
            return E.run(task)
        except E.Error as exc:
            raise MolVizError(exc.code,str(exc)) from None

    @_public
    def fci_singlet_mixed_isotope_e(self, task):
        """Compute resolved mixed H/D E-plane vibrational transitions on the guarded FCI singlet."""
        self._open()
        from . import fci_singlet_mixed_isotope_e as E
        try:
            return E.run(task)
        except E.Error as exc:
            raise MolVizError(exc.code,str(exc)) from None

    @_public
    def fci_singlet_breathing_e_3d(self, task):
        """Compute a breathing-active E-group transition in the 3D bounded affine FCI model."""
        self._open()
        from . import fci_singlet_breathing_e_3d as E
        try:
            return E.run(task)
        except E.Error as exc:
            raise MolVizError(exc.code,str(exc)) from None

    @_public
    def fci_singlet_anharmonic_fc_1d(self, task):
        """Recompute paired FCI minima and guarded one-coordinate quantum overlaps and transitions."""
        self._open()
        from . import fci_singlet_anharmonic_fc_1d as E
        try:
            return E.run(task)
        except E.Error as exc:
            raise MolVizError(exc.code,str(exc)) from None

    @_public
    def excited_fci_triatomic_opt(self, task):
        """Relax every triatomic internal coordinate on an isolated excited singlet FCI root."""
        self._open()
        from . import fci_singlet_triatomic as F
        try:
            return F.run(task)
        except F.Error as exc:
            raise MolVizError(exc.code,str(exc)) from None

    @_public
    def excited_fci_two_bond(self, task):
        """Two-dimensional adiabatic excited singlet FCI constrained minimum (H/He triatomics; 2e)."""
        self._open()
        from . import fci_singlet_plane as F
        try:
            return F.run(task)
        except F.Error as exc:
            raise MolVizError(exc.code,str(exc)) from None

    @_public
    def eom_bond_relax(self, task, *, pyscf_python=None, timeout=420):
        """Constrained numerical EOM-EE-CCSD bond relaxation, not an unrestricted optimizer."""
        self._open()
        from . import eom_bond_relax as R
        try:
            return R.run(task,pyscf_python=pyscf_python,timeout=timeout)
        except R.Error as exc:
            raise MolVizError(exc.code,str(exc)) from None

    @_public
    def eom_two_electron_geometry_steps(self, task, *, pyscf_python=None, timeout=240):
        """Run one to three full Cartesian descent steps in the exact two-electron EOM sector."""
        self._open()
        from . import eom_two_electron_geometry as E
        try:
            return E.run(task, pyscf_python=pyscf_python, timeout=timeout)
        except E.Error as exc:
            raise MolVizError(exc.code,str(exc)) from None

    @_public
    def eom_four_electron_segment(self, task, *, pyscf_python=None, timeout=240):
        """Continue a stationary RHF, true CCSD and isolated singlet EOM root on one scoped four-electron Cartesian segment."""
        self._open()
        from . import eom_four_electron_segment as E
        try:
            return E.run(task, pyscf_python=pyscf_python, timeout=timeout)
        except E.Error as exc:
            raise MolVizError(exc.code,str(exc)) from None

    @_public
    def eom_four_electron_cartesian(self, task, *, pyscf_python=None, timeout=300):
        """Compute a full analytic four-electron CCSD/EOM Cartesian adjoint and up to two verified automatic descent steps."""
        self._open()
        from . import eom_four_electron_descent as E
        try:
            return E.run(task, pyscf_python=pyscf_python, timeout=timeout)
        except E.Error as exc:
            raise MolVizError(exc.code,str(exc)) from None

    @_public
    def cartesian_sp_integrals(self, task, *, pyscf_python=None, timeout=180):
        """Compute native Cartesian s/p AO tensors and analytic derivatives/whole-segment linear remainder bounds."""
        self._open()
        from . import cartesian_sp_integrals_public as E
        try:
            return E.run(task, pyscf_python=pyscf_python, timeout=timeout)
        except E.Error as exc:
            raise MolVizError(exc.code,str(exc)) from None

    @_public
    def sparse_four_electron_ccsd_eom(self, task, *, pyscf_python=None, timeout=180):
        """Solve scoped fixed-geometry sparse 4e CCSD/EOM and optionally evaluate a fixed-orbital amplitude response."""
        self._open()
        from . import sparse_four_electron_public as E
        try:
            return E.run(task, pyscf_python=pyscf_python, timeout=timeout)
        except E.Error as exc:
            raise MolVizError(exc.code,str(exc)) from None

    @_public
    def sparse_six_electron_ccsd_eom(self, task, *, pyscf_python=None, timeout=180):
        """Solve scoped fixed-geometry sparse 4e CCSD/EOM and optionally evaluate a fixed-orbital amplitude response."""
        self._open()
        from . import sparse_six_electron_public as E
        try:
            return E.run(task, pyscf_python=pyscf_python, timeout=timeout)
        except E.Error as exc:
            raise MolVizError(exc.code,str(exc)) from None

    @_public
    def sparse_six_electron_eom_nuclear(self, task, *, pyscf_python=None, timeout=180):
        """Solve scoped fixed-geometry sparse 4e CCSD/EOM and optionally evaluate a fixed-orbital amplitude response."""
        self._open()
        from . import sparse_six_electron_nuclear as E
        try:
            return E.run(task, pyscf_python=pyscf_python, timeout=timeout)
        except E.Error as exc:
            raise MolVizError(exc.code,str(exc)) from None

    @_public
    def sparse_six_electron_sp_resolve_root(self, task, *, pyscf_python=None, timeout=150, certificate_out=None):
        """Resolve one isolated six-electron p-AO root in an explicit initial Hartree window."""
        self._open()
        from . import eom_six_electron_sp_selection as E
        try:
            return E.resolve(task,pyscf_python=pyscf_python,timeout=timeout,certificate_out=certificate_out)
        except E.Error as exc:
            raise MolVizError(exc.code,str(exc)) from None

    @_public
    def sparse_six_electron_sp_selected_opt(self, certificate, *, certificate_sha256, pyscf_python=None, timeout=600,
                                            accepted_step_limit=None, checkpoint_in=None, checkpoint_sha256=None,
                                            checkpoint_out=None):
        """Run the original pinned selected root; the window is never re-evaluated on resume."""
        self._open()
        from . import eom_six_electron_sp_selection as E
        try:
            return E.selected_run(certificate,certificate_sha256=certificate_sha256,pyscf_python=pyscf_python,
                       timeout=timeout,accepted_step_limit=accepted_step_limit,checkpoint_in=checkpoint_in,
                       checkpoint_sha256=checkpoint_sha256,checkpoint_out=checkpoint_out)
        except E.Error as exc:
            raise MolVizError(exc.code,str(exc)) from None

    @_public
    def sparse_six_electron_sp_selected_optical(self, certificate, checkpoint, *, certificate_sha256,
                                              checkpoint_sha256, pyscf_python=None, timeout=90):
        """One same-geometry EOM length-gauge line on the exactly pinned carried root."""
        self._open()
        from . import eom_six_electron_sp_optical as E
        try:
            return E.run(certificate,checkpoint,certificate_sha256=certificate_sha256,
                         checkpoint_sha256=checkpoint_sha256,pyscf_python=pyscf_python,timeout=timeout)
        except E.Error as exc:
            raise MolVizError(exc.code,str(exc)) from None

    @_public
    def sparse_six_electron_sp_selected_stationary(self, certificate, *, certificate_sha256, gradient_tolerance=1.5e-4,
                                                 max_accepted_steps=3, initial_trust_bohr=.020, pyscf_python=None, timeout=480):
        """Return an independently gated selected-root all-internal stationary search status, not a minimum."""
        self._open()
        from . import eom_six_electron_sp_stationary as E
        try:
            return E.run(certificate,certificate_sha256=certificate_sha256,gradient_tolerance=gradient_tolerance,
                         max_accepted_steps=max_accepted_steps,initial_trust_bohr=initial_trust_bohr,
                         pyscf_python=pyscf_python,timeout=timeout)
        except E.Error as exc:
            raise MolVizError(exc.code,str(exc)) from None

    @_public
    def sparse_six_electron_sp_selected_stationary_coherent(self, certificate, *, certificate_sha256, gradient_tolerance=1.5e-4,
                                                          max_accepted_steps=3, initial_trust_bohr=.020, pyscf_python=None, timeout=480):
        """Adaptive stationary test with a stronger signed whole-chord proof and the same physical acceptances."""
        self._open()
        from . import eom_six_electron_sp_stationary_coherent as E
        try:
            return E.run(certificate,certificate_sha256=certificate_sha256,gradient_tolerance=gradient_tolerance,
                         max_accepted_steps=max_accepted_steps,initial_trust_bohr=initial_trust_bohr,
                         pyscf_python=pyscf_python,timeout=timeout)
        except E.Error as exc:
            raise MolVizError(exc.code,str(exc)) from None

    @_public
    def sparse_six_electron_sp_selected_stationary_terminal(self, certificate, path, *, certificate_sha256, path_sha256,
                                                          pyscf_python=None, timeout=240):
        """Certify the original gradient tolerance without moving a coherent trajectory's exact endpoint."""
        self._open()
        from . import eom_six_electron_sp_stationary_terminal as E
        try:
            return E.run(certificate,path,certificate_sha256=certificate_sha256,path_sha256=path_sha256,
                         pyscf_python=pyscf_python,timeout=timeout)
        except E.Error as exc:
            raise MolVizError(exc.code,str(exc)) from None

    @_public
    def sparse_six_electron_sp_selected_local_harmonic(self, certificate, path, terminal, *, certificate_sha256, path_sha256,
                                                     terminal_sha256, isotope_sets, pyscf_python=None, timeout=540):
        """Numerical same-root local excited-state harmonic modes, not an exact minimum."""
        self._open()
        from . import eom_six_electron_sp_local_harmonic as E
        try:
            return E.run(certificate,path,terminal,certificate_sha256=certificate_sha256,path_sha256=path_sha256,
                         terminal_sha256=terminal_sha256,isotope_sets=isotope_sets,pyscf_python=pyscf_python,timeout=timeout)
        except E.Error as exc:
            raise MolVizError(exc.code,str(exc)) from None

    @_public
    def sparse_six_electron_sp_selected_local_optical_coupling(self, certificate, path, terminal, harmonic, *, certificate_sha256,
            path_sha256, terminal_sha256, harmonic_sha256, pyscf_python=None, timeout=480):
        """Local tracked EOM transition dipole/dyad slopes, not a spectrum or approximate intensity."""
        self._open()
        from . import eom_six_electron_sp_local_optical_coupling as E
        try:
            return E.run(certificate,path,terminal,harmonic,certificate_sha256=certificate_sha256,path_sha256=path_sha256,
                 terminal_sha256=terminal_sha256,harmonic_sha256=harmonic_sha256,pyscf_python=pyscf_python,timeout=timeout)
        except E.Error as exc:
            raise MolVizError(exc.code,str(exc)) from None

    @_public
    def sparse_ten_electron_sp_eom_triplet_two_chords(self, source, *, prior_sha256=None, from_fresh_task=False,
            next_max_atom_displacement_bohr=.003, next_proof_node_budget=255, pyscf_python=None, timeout=540):
        """Two same-triplet guarded steps, optionally resuming exact authenticated prior raw bytes."""
        self._open()
        from . import sparse_ten_electron_sp_triplet_recovery_public as E
        try:
            return E.run(source,prior_sha256=prior_sha256,from_fresh_task=from_fresh_task,
                next_max_atom_displacement_bohr=next_max_atom_displacement_bohr,
                next_proof_node_budget=next_proof_node_budget,pyscf_python=pyscf_python,timeout=timeout)
        except E.Error as exc:
            raise MolVizError(exc.code,str(exc)) from None

    @_public
    def sparse_ten_electron_sp_singlet_stark_curvature(self, path, stark, *, path_sha256, stark_sha256,
                                                      pyscf_python=None, timeout=420):
        """Analytic second derivative along the already authenticated singlet field, not a tensor."""
        self._open()
        from . import sparse_ten_electron_sp_singlet_stark_curvature_public as E
        try:
            return E.run(path,stark,path_sha256=path_sha256,stark_sha256=stark_sha256,
                         pyscf_python=pyscf_python,timeout=timeout)
        except E.Error as exc:
            raise MolVizError(exc.code,str(exc)) from None

    @_public
    def sparse_ten_electron_sp_singlet_stark(self, path, *, path_sha256, node_index=None, field_direction=(1.,0.,0.),
            field_halfwidth_au=.0008, sample_field_au=0., pyscf_python=None, timeout=420):
        """Fully relaxed permanent dipoles with a guarded directional signed field on an authenticated 10e singlet."""
        self._open()
        from . import sparse_ten_electron_sp_singlet_stark_public as E
        try:
            return E.run(path,path_sha256=path_sha256,node_index=node_index,field_direction=field_direction,
                field_halfwidth_au=field_halfwidth_au,sample_field_au=sample_field_au,pyscf_python=pyscf_python,timeout=timeout)
        except E.Error as exc:
            raise MolVizError(exc.code,str(exc)) from None

    @_public
    def sparse_ten_electron_sp_singlet_optical(self, path, *, path_sha256, node_indices=None,
            pyscf_python=None, timeout=420):
        """Read the replay-authenticated 10e singlet vertical optical property, no spectrum or rate."""
        self._open()
        from . import sparse_ten_electron_sp_singlet_optical_public as E
        try:
            return E.run(path,path_sha256=path_sha256,node_indices=node_indices,
                         pyscf_python=pyscf_python,timeout=timeout)
        except E.Error as exc:
            raise MolVizError(exc.code,str(exc)) from None

    @_public
    def sparse_ten_electron_sp_eom_triplet_step(self, task, *, pyscf_python=None, timeout=420):
        """One verified physical triplet 10e nuclear step; not a convergence test."""
        self._open()
        from . import sparse_ten_electron_sp_triplet_step_public as E
        try:
            return E.run(task,pyscf_python=pyscf_python,timeout=timeout)
        except E.Error as exc:
            raise MolVizError(exc.code,str(exc)) from None

    @_public
    def sparse_ten_electron_sp_eom_triplet_nuclear(self, task, *, pyscf_python=None, timeout=100):
        """Ten-electron fixed-geometry physical triplet EOM and its relaxed nuclear derivative."""
        self._open()
        from . import sparse_ten_electron_sp_triplet_public as E
        try:
            return E.run(task,pyscf_python=pyscf_python,timeout=timeout)
        except E.Error as exc:
            raise MolVizError(exc.code,str(exc)) from None

    @_public
    def sparse_ten_electron_sp_eom_step(self, task, *, pyscf_python=None, timeout=420):
        """One proof-guarded 10e singlet EOM-EE-CCSD step, not a geometry convergence test."""
        self._open()
        from . import sparse_ten_electron_sp_step_public as E
        try:
            return E.run(task,pyscf_python=pyscf_python,timeout=timeout)
        except E.Error as exc:
            raise MolVizError(exc.code,str(exc)) from None

    @_public
    def sparse_ten_electron_sp_eom_nuclear(self, task, *, pyscf_python=None, timeout=100):
        """Ten-electron fixed-geometry positive singlet EOM-EE-CCSD and relaxed nuclear derivative."""
        self._open()
        from . import sparse_ten_electron_sp_public as E
        try:
            return E.run(task,pyscf_python=pyscf_python,timeout=timeout)
        except E.Error as exc:
            raise MolVizError(exc.code,str(exc)) from None

    @_public
    def sparse_six_electron_sp_selected_local_permanent_ir(self, certificate, path, terminal, harmonic, *, certificate_sha256,
            path_sha256, terminal_sha256, harmonic_sha256, pyscf_python=None, timeout=480):
        """Neutral excited static-field permanent dipole and local IR dipole slopes only."""
        self._open()
        from . import eom_six_electron_sp_local_permanent_ir as E
        try:
            return E.run(certificate,path,terminal,harmonic,certificate_sha256=certificate_sha256,path_sha256=path_sha256,
                         terminal_sha256=terminal_sha256,harmonic_sha256=harmonic_sha256,pyscf_python=pyscf_python,timeout=timeout)
        except E.Error as exc:
            raise MolVizError(exc.code,str(exc)) from None

    @_public
    def sparse_six_electron_sp_eom_opt(self, task, *, pyscf_python=None, timeout=600,
                                       checkpoint_in=None, checkpoint_sha256=None, checkpoint_out=None):
        """Take at most two guarded p-AO six-electron steps or resume an exactly pinned prefix."""
        self._open()
        from . import eom_six_electron_sp_trajectory as E
        try:
            return E.run(task,pyscf_python=pyscf_python,timeout=timeout,checkpoint_in=checkpoint_in,
                         checkpoint_sha256=checkpoint_sha256,checkpoint_out=checkpoint_out)
        except E.Error as exc:
            raise MolVizError(exc.code,str(exc)) from None

    @_public
    def sparse_six_electron_sp_eom_nuclear(self, task, *, pyscf_python=None, timeout=500):
        """Nonlinear seven-AO six-electron analytic EOM gradient and optional single certified descent."""
        self._open()
        from . import sparse_six_electron_sp_public as E
        try:
            return E.run(task,pyscf_python=pyscf_python,timeout=timeout)
        except E.Error as exc:
            raise MolVizError(exc.code,str(exc)) from None

    @_public
    def sparse_six_electron_eom_opt(self, task, *, pyscf_python=None, timeout=500,
                                    checkpoint_in=None, checkpoint_sha256=None, checkpoint_out=None):
        """Run up to two same-state guarded six-electron steps or resume an exactly pinned prefix."""
        self._open()
        from . import sparse_six_electron_trajectory as E
        try:
            return E.run(task, pyscf_python=pyscf_python, timeout=timeout, checkpoint_in=checkpoint_in,
                         checkpoint_sha256=checkpoint_sha256, checkpoint_out=checkpoint_out)
        except E.Error as exc:
            raise MolVizError(exc.code,str(exc)) from None

    @_public
    def sparse_six_electron_eom_descent(self, task, *, pyscf_python=None, timeout=220):
        """Take one guarded nonlinear six-electron H/He STO-3G singlet EOM-CCSD descent step; no minimum is asserted."""
        self._open()
        from . import sparse_six_electron_descent as E
        try:
            return E.run(task, pyscf_python=pyscf_python, timeout=timeout)
        except E.Error as exc:
            raise MolVizError(exc.code,str(exc)) from None

    @_public
    def sparse_sp_diatomic_eom(self, task, *, pyscf_python=None, timeout=360):
        """Compute analytic sparse p diatomic nuclear gradient and optionally a single verified bond-only descent step."""
        self._open()
        from . import eom_sparse_sp_diatomic as E
        try:
            return E.run(task, pyscf_python=pyscf_python, timeout=timeout)
        except E.Error as exc:
            raise MolVizError(exc.code,str(exc)) from None

    @_public
    def sparse_sp_triatomic_eom(self, task, *, pyscf_python=None, timeout=420):
        """Compute analytic sparse nonlinear p-bearing nuclear gradient and optionally an all-coordinate verified short step."""
        self._open()
        from . import eom_sparse_sp_triatomic as E
        try:
            return E.run(task, pyscf_python=pyscf_python, timeout=timeout)
        except E.Error as exc:
            raise MolVizError(exc.code,str(exc)) from None

    @_public
    def sparse_sp_triatomic_opt(self, task, *, pyscf_python=None, timeout=1000,
                                checkpoint_in=None, checkpoint_sha256=None, checkpoint_out=None):
        """Run 0–3 fully guarded nonlinear sparse EOM steps with exact-hash restart."""
        self._open()
        from . import eom_sparse_sp_triatomic_opt as E
        try:
            return E.run(task,pyscf_python=pyscf_python,timeout=timeout,checkpoint_in=checkpoint_in,
                         checkpoint_sha256=checkpoint_sha256,checkpoint_out=checkpoint_out)
        except E.Error as exc:
            raise MolVizError(exc.code,str(exc)) from None

    @_public
    def eom_cartesian_derivative(self, task, *, pyscf_python=None, timeout=240):
        """Small fixed-geometry singlet EOM-EE-CCSD numerical excited total gradient."""
        self._open()
        from . import eom_cartesian
        try:
            return eom_cartesian.run(task,pyscf_python=pyscf_python,timeout=timeout)
        except eom_cartesian.EOMCartesianError as exc:
            raise MolVizError(exc.code,str(exc)) from None

    @_public
    def pbc_volume_relax(self, task, *, pyscf_python=None, timeout=1200):
        """Fixed-shape/fractional-position local volume minimum of E+P_ext V."""
        self._open()
        from . import pbc_volume
        try:
            return pbc_volume.run(task, pyscf_python=pyscf_python, timeout=timeout)
        except pbc_volume.PBCError as exc:
            raise MolVizError(exc.code, str(exc)) from None

    @_public
    def pbc_shear_stress(self, task, *, pyscf_python=None, timeout=480):
        """One specified finite-grid Γ engineering-shear component (not full tensor)."""
        self._open()
        from . import pbc_shear
        try:
            return pbc_shear.run(task, pyscf_python=pyscf_python, timeout=timeout)
        except pbc_shear.PBCError as exc:
            raise MolVizError(exc.code, str(exc)) from None

    @_public
    def pbc_stress(self, task, *, pyscf_python=None, timeout=900):
        """Small Linux Gamma PBE/GTH finite-strain normal stress, not full tensor."""
        self._open()
        from . import pbc_stress
        try:
            return pbc_stress.run(task, pyscf_python=pyscf_python, timeout=timeout)
        except pbc_stress.PBCError as exc:
            raise MolVizError(exc.code, str(exc)) from None

    @_public
    def pbc_ionic(self, task, *, pyscf_python=None, timeout=240):
        """Verified fixed-cell Gamma PBE/GTH forces or bounded diatomic stretch."""
        self._open()
        from . import pbc_ionic
        try:
            return pbc_ionic.run(task,pyscf_python=pyscf_python,timeout=timeout)
        except pbc_ionic.PBCError as exc:
            raise MolVizError(exc.code, str(exc)) from None

    @_public
    def pbc_single_point(self, task, *, pyscf_python=None, timeout=120):
        """Calculate one explicitly declared Linux Γ-point periodic PBE cell."""
        self._open()
        from . import pbc_sp

        try:
            return pbc_sp.run(task, pyscf_python=pyscf_python, timeout=timeout)
        except pbc_sp.PBCError as exc:
            raise MolVizError(exc.code, str(exc)) from None

    @_public
    def pbc_mesh_sweep(self, task, *, pyscf_python=None, timeout=120, mesh_timeout=60):
        """Observe the effect of declared meshes; partial returns retain every row."""
        self._open()
        from . import pbc_mesh_sweep, pbc_sp
        try:
            return pbc_mesh_sweep.run(task, pyscf_python=pyscf_python, timeout=timeout,
                                      mesh_timeout=mesh_timeout)
        except pbc_sp.PBCError as exc:
            raise MolVizError(exc.code, str(exc)) from None

    @_public
    def cpu_readiness(self, *, pyscf_python=None):
        """Dependency imports in the actual CPU environment, not a trial calculation."""
        self._open()
        from .engine.pyscf import PySCFEngine
        engine = self._registry.engine("pyscf")
        if not isinstance(engine, PySCFEngine):
            raise MolVizError("E_USAGE", "CPU readiness requires the built-in PySCF engine")
        if pyscf_python is not None:
            engine = PySCFEngine(dict(engine.config, mode="cpu", python=os.fspath(pyscf_python)))
        return engine.cpu_readiness()

    @_public
    def close(self):
        self._closed = True

    @property
    def periodic_tools(self):
        from .periodic_tools.sdk import PeriodicTools
        return PeriodicTools()
