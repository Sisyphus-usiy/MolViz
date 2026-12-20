"""Read-only job browser. The scan worker never calls Tk."""
from dataclasses import dataclass
from pathlib import Path
from queue import Empty, SimpleQueue
import re
import threading
import tkinter as tk

from . import ui
from .dashboard import Dashboard, bounded_json, bounded_text, mapping, number
from .engine.protocol import TERMINAL_STATES
from .engine.registry import _run_paths

_COLUMNS = (("Job ID", 22), ("Engine", 10), ("Type", 9), ("State", 10), ("Progress", 8),
            ("Energy (Ha)", 14), ("Steps", 6), ("Freqs", 6), ("Started", 19),
            ("Seconds", 8), ("Error", 16))
_STATES = ("all", "running", "done", "failed", "cancelled")
_DETAIL = (
    ("Engine", "engine"), ("Engine version", "engine_version"), ("Method", "method"),
    ("Basis", "basis"), ("Solvent", "solvent"), ("Charge", "charge"), ("Multiplicity", "mult"),
    ("Grid", "grid"), ("Density fitting", "df"), ("Device", "device"), ("Threads", "threads"),
    ("Elapsed seconds", "wall_s"), ("Protocol version", "protocol_version"),
    ("Run ID", "run_id"), ("Schema version", "schema_version"), ("Result", "result_path"),
    ("Acceptance", "acceptance"), ("Thermochemistry valid", "thermo_valid"),
    ("Stationary point", "stationary_point"), ("Model consistency", "model_consistency"),
)


@dataclass
class JobRow:
    values: tuple
    result: dict
    detail: dict
    artifact: Path | None
    trajectory: list

    @property
    def state(self):
        return self.values[3]


def _existing_artifact(directory, rel):
    if not isinstance(rel, str) or not rel:
        return None
    try:
        target = (directory / rel).resolve()
        return target if target.is_relative_to(directory.resolve()) and target.is_file() else None
    except (OSError, ValueError, RuntimeError):
        return None


_NUMBER = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eEdD][-+]?\d+)?"
_OPT_LOG = re.compile(
    rf"\bOPT step\s+(\d+)\s+E=({_NUMBER})\s+grms=({_NUMBER})\s+gmax=({_NUMBER})"
    rf"\s+drms=({_NUMBER})\s+dmax=({_NUMBER})")
_XYZ_NOTE = re.compile(rf"^\s*step\s+(\d+)\s+E=({_NUMBER})(?:\s|$)", re.M)


def _trajectory(directory, geometry, log_path):
    log = _existing_artifact(directory, log_path)
    logged = [dict(zip(("step", "energy", "rms_force", "max_force",
                        "rms_displacement", "max_displacement"),
                       [int(fields[0]), *(float(raw.replace("D", "E").replace("d", "e"))
                                          for raw in fields[1:])]))
              for fields in _OPT_LOG.findall(bounded_text(log) or "")]
    if logged:
        return logged
    xyz = _existing_artifact(directory, geometry.get("trajectory"))
    return [{"step": int(step), "energy": float(energy.replace("D", "E").replace("d", "e"))}
            for step, energy in _XYZ_NOTE.findall(bounded_text(xyz) or "")]


def _local_json(path):
    return bounded_json(path) or {} if path.is_file() and not path.is_symlink() else {}


def _owner_key(path):
    owner = _local_json(path)
    run_id = owner.get("run_id")
    if not isinstance(run_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", run_id):
        return None
    return run_id, owner.get("generation")


def _job_snapshot(directory):
    """Use the registry's committed owner and immutable run paths, not its mirrors."""
    owner_path = directory / "owner.json"
    if not owner_path.exists() and not owner_path.is_symlink():
        # A first submit has a claims directory before owner.json is committed.
        # A damaged managed job is not ownerless legacy history either.
        claims = directory / "claims"
        if claims.exists() or claims.is_symlink():
            return None
        files = [directory / name for name in ("status.json", "result.json", "task.json")]
        status, result, task = map(_local_json, files)
        if owner_path.exists() or owner_path.is_symlink() or claims.exists():
            return None  # changed from ownerless while scanning
        if not (status or result or task):
            return None
        return directory, files[1], status, result, task

    key = _owner_key(owner_path)
    if key is None:
        return None
    run_id, generation = key
    paths = _run_paths(directory, run_id)
    base = Path(paths["dir"])
    if base.is_symlink() or base.parent.is_symlink():
        return None

    def read(name):
        path = Path(paths[name])
        blob = _local_json(path)
        declared = blob.get("generation")
        # Old owner/doc pairs may omit generation; their unique run ID
        # still has to match. Never ignore explicitly conflicting generations.
        if (blob.get("run_id") != run_id or
                generation not in (None, "") and declared not in (None, "")
                and str(declared) != str(generation)):
            return {}
        return blob

    status, result, task = (read(name) for name in ("status", "result", "task"))
    if key != _owner_key(owner_path) or not status:
        return None
    if status.get("state") not in TERMINAL_STATES or status.get("state") != result.get("state"):
        # Result is staged before the terminal status is committed.
        result = {}
    return base, Path(paths["result"]), status, result, task


def scan_jobs(root):
    try:
        directories = sorted(Path(root).iterdir(), key=lambda path: path.name.casefold())
    except OSError:
        return []
    rows = []
    for directory in directories:
        if directory.is_symlink() or not directory.is_dir():
            continue
        snapshot = _job_snapshot(directory)
        if snapshot is None:
            continue
        base, result_path, status, result, task = snapshot
        extra = {**result, **mapping(result.get("extra"))}
        timing = mapping(result.get("timing"))
        thermo = mapping(result.get("thermo"))
        settings = mapping(task.get("options"))
        resources = mapping(task.get("resources"))
        model = mapping(extra.get("freq_model"))
        molecule = mapping(task.get("molecule"))
        error = mapping(status.get("error") or result.get("error"))
        engine = status.get("engine") or result.get("engine") or task.get("engine")
        state = status.get("state") or result.get("state")
        matching = not status.get("run_id") or not result.get("run_id") or status["run_id"] == result["run_id"]
        if not matching:
            # A newly submitted generation can coexist briefly with the old top-level result.
            result, extra, timing, thermo, model = {}, {}, {}, {}, {}
            error = mapping(status.get("error"))
        progress = number(status.get("progress"))
        frequencies = result.get("frequencies")
        kind = task.get("job_type") or extra.get("job_type")
        geometry = mapping(result.get("geometry"))
        artifact = (_existing_artifact(base, geometry.get("final")) or
                    _existing_artifact(base, result.get("log_path")))
        state_model = thermo.get("model_consistency", model.get("model_consistency", extra.get("model_consistency")))
        values = (directory.name, engine, kind, state,
                  None if progress is None or progress < 0 else f"{100*progress:.0f}%",
                  result.get("energy"), result.get("opt_steps"),
                  len(frequencies) if isinstance(frequencies, list) else None,
                  timing.get("started_at", status.get("started_at")), timing.get("wall_s"), error.get("code"))
        detail = dict(engine=engine, engine_version=model.get("backend_version", extra.get("engine_version")),
                      method=model.get("method", task.get("method")), basis=model.get("basis", task.get("basis")),
                      solvent=model.get("solvent", settings.get("solvent")), charge=model.get("charge", molecule.get("charge")),
                      mult=model.get("mult", molecule.get("mult")), grid=model.get("scf_grid", settings.get("grid")),
                      df=model.get("df", settings.get("df")), device=model.get("device", resources.get("device")),
                      threads=resources.get("nproc"), wall_s=timing.get("wall_s"),
                      protocol_version=extra.get("protocol_version"),
                      run_id=status.get("run_id", extra.get("run_id")), schema_version=result.get("schema_version"),
                      result_path=str(result_path) if result else None, acceptance=extra.get("acceptance"),
                      thermo_valid=thermo.get("valid"), stationary_point=extra.get("stationary_point"),
                      model_consistency=state_model)
        history = _trajectory(base, geometry, result.get("log_path")) if kind == "opt" else []
        rows.append(JobRow(values, result, detail, artifact, history))
    return rows


class JobsPanel(tk.Frame):
    def __init__(self, parent, root, on_load, tr):
        super().__init__(parent, bg=ui.BG_APP)
        self.root_path = Path(root)
        self.on_load = on_load
        self.tr = tr
        self.rows = []
        self.visible_rows = []
        self.messages = SimpleQueue()
        self.started = False
        self.busy = False
        top = tk.Frame(self, bg=ui.BG_APP)
        top.pack(fill="x")
        self.path_label = tk.Label(self, text=str(self.root_path), bg=ui.BG_APP, fg=ui.FG_DIM, anchor="w")
        self.path_label.pack(fill="x")
        self.refresh_btn = ui.Button(top, text="", command=self.refresh)
        self.refresh_btn.pack(side="left")
        self.load_btn = ui.Button(top, text="", command=self.load_selected)
        self.load_btn.pack(side="right")
        self.load_btn.set_enabled(False)
        self.filter = ui.Select(top, values=(), on_change=lambda *_: self._populate())
        self.filter.pack(side="left", padx=5)
        self.filter.current(0)
        self.info = tk.Label(self, bg=ui.BG_APP, fg=ui.FG_DIM, anchor="w")
        self.info.pack(fill="x")

        table = tk.Frame(self, bg=ui.BG_CARD)
        table.pack(fill="x")
        self.listbox = tk.Listbox(table, height=7, exportselection=False, font="TkFixedFont",
                                  bg=ui.BG_CARD, fg=ui.FG_TEXT, selectbackground=ui.ACCENT_SOFT,
                                  highlightthickness=0, borderwidth=0)
        self.listbox.grid(row=0, column=0, sticky="nsew")
        table.columnconfigure(0, weight=1)
        vertical = tk.Scrollbar(table, command=self.listbox.yview)
        vertical.grid(row=0, column=1, sticky="ns")
        horizontal = tk.Scrollbar(table, orient="horizontal", command=self.listbox.xview)
        horizontal.grid(row=1, column=0, sticky="ew")
        self.listbox.configure(yscrollcommand=vertical.set, xscrollcommand=horizontal.set)
        self.listbox.bind("<<ListboxSelect>>", self._selection)
        self.listbox.bind("<Double-Button-1>", self._double)
        self.details = tk.Text(self, height=5, wrap="word", bg=ui.BG_CARD, fg=ui.FG_TEXT,
                               highlightthickness=0, borderwidth=0)
        self.details.pack(fill="x", pady=5)
        self.details.tag_configure("warn", foreground=ui.WARN_COLOR)
        self.details.configure(state="disabled")
        self.dashboard = Dashboard(self, tr)
        self.dashboard.pack(fill="both", expand=True)
        self.refresh_texts()

    def refresh_texts(self):
        self.refresh_btn.configure_text(self.tr("jobs.refresh"))
        self.load_btn.configure_text(self.tr("jobs.load"))
        self.filter.configure_values([self.tr(f"jobs.filter.{state}") for state in _STATES])
        self._populate()

    def on_show(self):
        if not self.started:
            self.refresh()

    def refresh(self):
        if self.busy:
            return
        self.started = self.busy = True
        self.refresh_btn.set_enabled(False)
        self.info.configure(text=self.tr("jobs.scanning"))

        def read():
            try:
                rows = scan_jobs(self.root_path)
            except OSError:
                rows = []
            self.messages.put(rows)

        threading.Thread(target=read, daemon=True, name="molviz-jobs-read").start()
        self.after(25, self._poll_scan)

    def _poll_scan(self):
        try:
            rows = self.messages.get_nowait()
        except Empty:
            self.after(25, self._poll_scan)
            return
        self.rows = rows
        self.busy = False
        self.refresh_btn.set_enabled(True)
        self._populate()

    def _populate(self):
        if not hasattr(self, "listbox"):
            return
        current = self.filter.current()
        index = current if isinstance(current, int) and 0 <= current < len(_STATES) else 0
        state = _STATES[index]
        self.visible_rows = [row for row in self.rows if state == "all" or row.state == state]
        self.listbox.delete(0, "end")
        self.listbox.insert("end", self._table(tuple(label for label, _ in _COLUMNS)))
        self.listbox.itemconfigure(0, fg=ui.FG_DIM)
        for row in self.visible_rows:
            self.listbox.insert("end", self._table(row.values))
        if not self.busy:
            self.info.configure(text=f"{len(self.visible_rows)}" if self.visible_rows else self.tr("jobs.no_jobs"))
        self._selection()

    @staticmethod
    def _table(values):
        parts = []
        for value, (_, width) in zip(values, _COLUMNS):
            text = "—" if value is None else f"{value:.8g}" if isinstance(value, float) else str(value)
            text = text.replace("\n", " ")
            parts.append((text if len(text) <= width else text[:width-1]+"…").ljust(width))
        return "  ".join(parts)

    def _selected(self):
        selection = self.listbox.curselection()
        index = selection[0]-1 if selection else -1
        return self.visible_rows[index] if 0 <= index < len(self.visible_rows) else None

    def _selection(self, event=None):
        row = self._selected()
        self.load_btn.set_enabled(bool(row and row.artifact))
        self.dashboard.set_result(row.result if row else {}, row.trajectory if row else None)
        self.details.configure(state="normal")
        self.details.delete("1.0", "end")
        if row:
            for label, name in _DETAIL:
                value = row.detail.get(name)
                warn = (name == "thermo_valid" and value is False or
                        name == "model_consistency" and value == "mixed" or
                        name == "acceptance" and (value == "invalid" or mapping(value).get("ok") is False))
                self.details.insert("end", f"{label}: {self.tr('jobs.unrecorded') if value is None else value}\n",
                                    "warn" if warn else ())
        self.details.configure(state="disabled")

    def _double(self, event):
        self.listbox.selection_clear(0, "end")
        self.listbox.selection_set(self.listbox.nearest(event.y))
        self._selection()
        self.load_selected()
        return "break"

    def load_selected(self):
        row = self._selected()
        if row is not None and row.artifact is not None:
            self.on_load(str(row.artifact))
