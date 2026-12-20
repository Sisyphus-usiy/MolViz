"""Convergence charts from recorded result data."""
from dataclasses import dataclass
import json
import math
from pathlib import Path
import tkinter as tk

from . import raster, ui
from .export import imaginary_indices, imaginary_values

MAX_BYTES = 5 * 1024 * 1024
EV_PER_HARTREE = 27.211386245988


def bounded_text(path):
    if path is None:
        return None
    try:
        path = Path(path)
        if path.stat().st_size > MAX_BYTES:
            return None
        with path.open("rb") as handle:
            raw = handle.read(MAX_BYTES + 1)
        return raw.decode("utf-8-sig", "replace") if len(raw) <= MAX_BYTES else None
    except (OSError, ValueError):
        return None


def bounded_json(path):
    raw = bounded_text(path)
    if raw is None:
        return None
    try:
        data = json.loads(raw)
        return data if isinstance(data, dict) else None
    except (ValueError, RecursionError):
        return None


def mapping(value):
    return value if isinstance(value, dict) else {}


def number(value):
    try:
        return float(value) if type(value) in (int, float) and math.isfinite(value) else None
    except OverflowError:
        return None


def _history(source, fields, axes):
    if isinstance(source, dict):
        rows = source.get("history")
        if not isinstance(rows, list):
            steps = source.get("steps")
            if isinstance(steps, list) and any(isinstance(step, dict) for step in steps):
                rows = steps
            else:
                ys = next((source[key] for key in fields if isinstance(source.get(key), list)), [])
                xs = next((source[key] for key in axes if isinstance(source.get(key), list)), steps)
                xs = xs if isinstance(xs, list) else range(1, len(ys) + 1)
                rows = [{axes[0]: x, fields[0]: y} for x, y in zip(xs, ys)]
    else:
        rows = source if isinstance(source, (list, tuple)) else []
    points = []
    for index, row in enumerate(rows, 1):
        if not isinstance(row, dict):
            continue
        x = next((v for name in axes if (v := number(row.get(name))) is not None), index)
        y = next((v for name in fields if (v := number(row.get(name))) is not None), None)
        if y is not None:
            points.append((x, y))
    return points


@dataclass
class Chart:
    title: str
    series: list
    thresholds: tuple = ()
    bars: bool = False
    imaginary_indices: frozenset = frozenset()


def charts(result, trajectory=None, unit="Ha"):
    extra = {**result, **mapping(result.get("extra"))}
    opt = extra.get("optimization")
    if not _history(opt, ("energy", "energy_ha"), ("step", "cycle")):
        opt = extra.get("opt_history", extra.get("optimization_steps", trajectory))
    opt_settings = mapping(extra.get("optimization"))
    force_history = extra.get("forces")
    if not isinstance(force_history, (list, tuple, dict)):
        force_history = opt
    if not _history(force_history, ("max_force", "force_max", "max_gradient", "gmax", "grms"), ("step", "cycle")):
        force_history = trajectory if trajectory else force_history
    max_force = _history(force_history, ("max_force", "force_max", "max_gradient", "gmax"), ("step", "cycle"))
    rms_force = _history(force_history, ("rms_force", "force_rms", "rms_gradient", "grms"), ("step", "cycle"))
    scf = extra.get("scf_history", extra.get("scf_iterations", extra.get("scf")))
    raw_freq = result.get("frequencies")
    raw_freq = raw_freq if isinstance(raw_freq, (tuple, list)) else ()
    freq = [(index, value) for index, raw in enumerate(raw_freq, 1)
            if (value := number(raw)) is not None]
    values = [y for _, y in freq]
    selected = imaginary_indices(values, imaginary_values(result, values))
    marked = frozenset(freq[i-1][0] for i in selected)
    factor = EV_PER_HARTREE if unit == "eV" else 1.0
    energy = _history(opt, ("energy", "energy_ha"), ("step", "cycle"))
    out = [
        Chart(f"Optimization energy ({unit})", [("Energy", [(x, y * factor) for x, y in energy])]),
        Chart("Optimization forces (Ha/Bohr)", [("Max", max_force), ("RMS", rms_force)],
              tuple(value for key in ("max_force_threshold", "rms_force_threshold")
                    if (value := number(opt_settings.get(key, extra.get(key)))) is not None)),
        Chart("SCF energy (Ha)", [("Energy", _history(scf, ("energy", "energy_ha"), ("cycle", "step")))]),
        Chart("SCF DIIS error", [("DIIS", _history(scf, ("diis_error", "error"), ("cycle", "step")))]),
        Chart("Frequencies (cm⁻¹)", [("Frequency", freq)], bars=True, imaginary_indices=marked),
    ]
    displacement = extra.get("displacements", trajectory if trajectory else opt)
    series = [(label, _history(displacement, (field,), ("step", "cycle")))
              for label, field in (("Max", "max_displacement"), ("RMS", "rms_displacement"))]
    if any(points for _, points in series):
        out.insert(2, Chart("Optimization displacement (Å)", series))
    return out


def _rgb(color):
    return tuple(bytes.fromhex(color[1:]))


class Dashboard(tk.Frame):
    def __init__(self, parent, tr=None):
        super().__init__(parent, bg=ui.BG_APP)
        self.tr = tr or (lambda key: {"jobs.empty_chart": "No step data recorded"}.get(key, key))
        self.result = {}
        self.trajectory = None
        self.ops = []
        self.hover_points = []
        self.unit = tk.StringVar(self, "Ha")
        tools = tk.Frame(self, bg=ui.BG_APP)
        tools.pack(fill="x")
        for unit in ("Ha", "eV"):
            tk.Radiobutton(tools, text=unit, variable=self.unit, value=unit, command=self.redraw,
                           bg=ui.BG_APP, fg=ui.FG_TEXT, selectcolor=ui.BG_INPUT,
                           activebackground=ui.BG_APP, activeforeground=ui.FG_TEXT).pack(side="left")
        self.hover = tk.Label(tools, bg=ui.BG_APP, fg=ui.FG_TEXT, anchor="w")
        self.hover.pack(side="left", padx=8)
        body = tk.Frame(self, bg=ui.BG_APP)
        body.pack(fill="both", expand=True)
        self.canvas = tk.Canvas(body, height=205, bg=ui.BG_CARD, highlightthickness=0)
        self.canvas.pack(side="left", fill="both", expand=True)
        scroll = tk.Scrollbar(body, command=self.canvas.yview)
        scroll.pack(side="right", fill="y")
        self.canvas.configure(yscrollcommand=scroll.set)
        self.canvas.bind("<Configure>", lambda event: self.redraw())
        self.canvas.bind("<Motion>", self._motion)
        self.canvas.bind("<Leave>", lambda event: self.hover.configure(text=""))
        for seq in ui.wheel_events(self.canvas):
            self.canvas.bind(seq, self._wheel)

    def _wheel(self, event):
        self.canvas.yview_scroll(-1 if ui.wheel_delta(event) > 0 else 1, "units")
        return "break"

    def set_result(self, result, trajectory=None):
        self.result = mapping(result)
        self.trajectory = trajectory
        self.canvas.yview_moveto(0)
        self.redraw()

    def _motion(self, event):
        cy = self.canvas.canvasy(event.y)
        nearest = min(self.hover_points, key=lambda p: (p[0]-event.x)**2 + (p[1]-cy)**2,
                      default=None)
        self.hover.configure(text=nearest[2] if nearest and
                             abs(nearest[0]-event.x) <= 12 and abs(nearest[1]-cy) <= 16 else "")

    def _line(self, x1, y1, x2, y2, color, width=1, tag=None):
        self.canvas.create_line(x1, y1, x2, y2, fill=color, width=width, tags=tag or ())
        self.ops.append(dict(kind="line", p=(x1, y1, x2, y2), fill=_rgb(color), width=width))

    def _draw_chart(self, chart, top, width, height, scale):
        canvas = self.canvas
        def label(x, y, text, **kwargs):
            canvas.create_text(x, y, text=text, fill=ui.FG_TEXT, **kwargs)

        label(10*scale, top+12*scale, chart.title, anchor="w")
        points = [point for _, series in chart.series for point in series]
        if not points:
            label(width/2, top+height/2, self.tr("jobs.empty_chart"))
            return
        left, right = 62*scale, width-16*scale
        upper, bottom = top+32*scale, top+height-25*scale
        xmin, xmax = min(x for x, _ in points), max(x for x, _ in points)
        values = [value for _, value in points] + list(chart.thresholds)
        if chart.bars:
            values.append(0)
            xmin, xmax = xmin - 0.5, xmax + 0.5
        if xmin == xmax:
            xmin, xmax = xmin-0.5, xmax+0.5
        ymin, ymax = min(values), max(values)
        if ymin == ymax:
            pad = max(abs(ymin)*0.01, 1e-6)
            ymin, ymax = ymin-pad, ymax+pad

        def x_at(value):
            return left+(value-xmin)/(xmax-xmin)*(right-left)
        def y_at(value):
            return bottom-(value-ymin)/(ymax-ymin)*(bottom-upper)

        self._line(left, upper, left, bottom, ui.BORDER)
        self._line(left, bottom, right, bottom, ui.BORDER)
        for frac in (0.0, 0.5, 1.0):
            value = ymin+(ymax-ymin)*frac
            y = y_at(value)
            self._line(left, y, right, y, ui.BORDER)
            label(left-4*scale, y, f"{value:.4g}", anchor="e")
        first, last = min(x for x, _ in points), max(x for x, _ in points)
        for x in sorted({first, last}):
            label(x_at(x), bottom+12*scale, f"{x:g}")
        for threshold in chart.thresholds:
            y = y_at(threshold)
            self._line(left, y, right, y, ui.WARN_COLOR, tag="threshold")
        palette = (ui.ACCENT, ui.OK_COLOR)
        for index, (name, series) in enumerate(chart.series):
            color = palette[index % len(palette)]
            if series and len(chart.series) > 1:
                canvas.create_text(right-46*scale*index, top+12*scale,
                                   text=name, fill=color, anchor="e")
            previous = None
            for x, y in sorted(series):
                px, py = x_at(x), y_at(y)
                self.hover_points.append((px, py, f"{name} {x:g}: {y:.8g}"))
                if chart.bars:
                    color = ui.BAD_COLOR if x in chart.imaginary_indices else ui.ACCENT
                    self._line(px, y_at(0), px, py, color,
                               max(1, min(8*scale, (right-left)/(xmax-xmin)*0.62)),
                               tag="imaginary" if x in chart.imaginary_indices else "frequency")
                else:
                    if previous is not None:
                        self._line(*previous, px, py, color, 2*scale)
                    r = 2*scale
                    box = (px-r, py-r, px+r, py+r)
                    canvas.create_oval(*box, fill=color, outline="")
                    self.ops.append(dict(kind="oval", box=box, fill=_rgb(color)))
                    previous = (px, py)

    def redraw(self):
        self.canvas.delete("all")
        self.ops.clear()
        self.hover_points.clear()
        scale = max(1.0, self.canvas.winfo_fpixels("1i") / 96)
        width = max(235*scale, self.canvas.winfo_width())
        height = 155*scale
        items = charts(self.result, self.trajectory, self.unit.get())
        for index, chart in enumerate(items):
            self._draw_chart(chart, height*index, width, height, scale)
        self.size = (math.ceil(width), math.ceil(height*len(items)))
        self.canvas.configure(scrollregion=(0, 0, *self.size))

    def export_png(self, path):
        self.redraw()
        return raster.render_png(str(path), self.ops, *self.size, bg=_rgb(ui.BG_CARD), ss=2)
