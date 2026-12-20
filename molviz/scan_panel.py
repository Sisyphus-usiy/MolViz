# -*- coding: utf-8 -*-
"""「扫描（PES）」页：把 scan 作业接到 GUI 上。

这一页只做三件事：

- 把「扫什么 / 扫哪些点」翻译成后端要的 options（kind / indices / points），
  序号一律 1 起算，与界面上看到的原子编号一致；
- 提交、取消、推进度：作业跑在注册表自己的线程里，GUI 线程只读队列，
  不做任何阻塞调用；
- 把 result.json 里的 scan 块画成势能曲线 + 逐点表格。

曲线用 tk.Canvas 手画（不引 matplotlib）：横轴是扫描坐标，纵轴是相对能量
（kcal/mol，最低点 = 0）。重绘只读缓存，不重算数据。
"""

import csv
import io
import queue
import re
import threading

import tkinter as tk
from tkinter import font as tkfont
from tkinter import filedialog, messagebox, ttk

from . import inputgen, ui
from .compute_panel import _default_jobs_root

__all__ = ["ScanPanel", "KINDS", "KIND_ATOMS", "MIN_POINTS", "MAX_POINTS",
           "scan_payload", "points_preview"]

KINDS = ("bond", "angle", "dihedral")
KIND_ATOMS = {"bond": 2, "angle": 3, "dihedral": 4}
KIND_UNIT_KEY = {"bond": "scan.unit_angstrom",
                 "angle": "scan.unit_degree",
                 "dihedral": "scan.unit_degree"}

MIN_POINTS = 2
MAX_POINTS = 50           # 后端收 200，界面按交接文档卡在 50：再多也看不清曲线
MAX_STEPS = 1000
DEFAULT_STEPS = 50
DEFAULT_NPROC = 4
DEFAULT_MEMORY = 4000

POLL_MS = 120             # 队列轮询间隔
PLOT_H = 190              # 逻辑像素，实际高度乘 dpi
PLOT_REDRAW_MS = 60       # resize 防抖

# 引擎给的扫描进度行："扫描点 3/5（12s）"；旧版 worker 是 "SCAN 点 3/5"
_SCAN_MSG_RE = re.compile(r"(?:扫描点|SCAN\s*点)\s*(\d+)\s*/\s*(\d+)")

_SPLIT_RE = re.compile(r"[,，;；\s]+")


# ---------------------------------------------------------------- 纯函数
def _as_float_list(raw):
    """把 extra / dict 里的数组读成 float 列表；有坏值就整体作废。"""
    if not isinstance(raw, (list, tuple)):
        return []
    out = []
    for item in raw:
        if isinstance(item, bool):
            return []
        try:
            value = float(item)
        except (TypeError, ValueError):
            return []
        if value != value or value in (float("inf"), float("-inf")):
            return []
        out.append(value)
    return out


def scan_payload(res):
    """从结果对象里取出 scan 块。

    磁盘上的 result.json 顶层就有 "scan"；Python 里 Result 把未知字段收进
    extra，所以两种形状都要认（自检里还会直接喂 dict / SimpleNamespace）。
    """
    if res is None:
        return None
    data = None
    if isinstance(res, dict):
        data = res.get("scan")
    else:
        extra = getattr(res, "extra", None)
        if isinstance(extra, dict):
            data = extra.get("scan")
        if data is None:
            data = getattr(res, "scan", None)
    return data if isinstance(data, dict) else None


def points_preview(points, unit="", limit=6):
    """把点列表缩成一行预览：0.800, 0.900, …, 1.200（共 5 点）。"""
    if not points:
        return ""
    shown = ["%.4g" % float(v) for v in points[:limit]]
    tail = ", …" if len(points) > limit else ""
    return ", ".join(shown) + tail


class ScanPanel(tk.Frame):
    """侧栏里的「扫描（PES）」页。"""

    def __init__(self, master, app):
        super().__init__(master, bg=ui.BG_APP)
        self.app = app
        self.root = app.root if app is not None else self.winfo_toplevel()
        self._cards = []          # [(key, tr_key)]，refresh_texts 用
        self._labels = []         # [(widget, tr_key, kwargs)]
        self._buttons = []        # [(widget, tr_key)]
        self._checks = []         # [(widget, tr_key)]
        self._q = queue.Queue()
        self._registry_obj = None
        self._job_id = ""
        self._running = False
        self._poll_job = None
        self._plot_job = None
        self._plot_data = None    # {"values": [...], "rel": [...], "unit": "Å"}
        self.scan_data = None     # 最近一次结果里的 scan 块
        self._preview_points = []
        self._log_lines = []
        self._build()
        self._render_empty()

    # ------------------------------------------------------------ 小工具
    def _t(self, key, **kw):
        return self.app.tr(key, **kw)

    def _card(self, key, tr_key):
        frame, body = self.app._card(self, key)
        self._cards.append((key, tr_key))
        return frame, body

    def _label(self, parent, tr_key, **kw):
        lbl = tk.Label(parent, bg=ui.BG_CARD, fg=ui.FG_DIM, anchor="w",
                       justify="left", font=self.app._font(9), **kw)
        self._labels.append((lbl, tr_key))
        return lbl

    def _hint(self, parent, tr_key, **kw):
        """灰色小字提示：跟着语言刷新，内容带参数时由调用方直接 configure。"""
        lbl = tk.Label(parent, bg=ui.BG_CARD, fg=ui.FG_FAINT, anchor="w",
                       justify="left", font=self.app._font(8),
                       wraplength=self.app.sp(280), **kw)
        self._labels.append((lbl, tr_key))
        return lbl

    def _button(self, parent, tr_key, command=None, kind="default", **kw):
        btn = ui.Button(parent, kind=kind, command=command,
                        bg=ui.BG_CARD, font=self.app._font(10), **kw)
        self._buttons.append((btn, tr_key))
        return btn

    def _check(self, parent, tr_key, variable, **kw):
        chk = ui.Check(parent, variable=variable, bg=ui.BG_CARD,
                       font=self.app._font(9), **kw)
        self._checks.append((chk, tr_key))
        return chk

    # ------------------------------------------------------------ 布局
    def _build(self):
        sp = self.app.sp
        self.columnconfigure(0, weight=1)
        row = 0

        # ---- 扫描设置
        card, body = self._card("c_scan", "panel.c_scan")
        card.grid(row=row, column=0, sticky="ew")
        row += 1
        body.columnconfigure(1, weight=1)

        self._label(body, "scan.kind").grid(row=0, column=0, sticky="w",
                                                     pady=sp(3))
        self.cmb_kind = ui.Select(body, values=self._kind_labels(), index=0,
                                  width=sp(200), height=sp(30), bg=ui.BG_CARD,
                                  font=self.app._font(10),
                                  on_change=self.on_kind_change)
        self.cmb_kind.grid(row=0, column=1, sticky="ew", pady=sp(3))

        self._label(body, "scan.indices").grid(row=1, column=0,
                                                        sticky="nw",
                                                        pady=(sp(6), 0))
        self.var_indices = tk.StringVar(value="1 2")
        self.ent_indices = self.app._entry(body, self.var_indices, width=14)
        self.ent_indices.grid(row=1, column=1, sticky="w", pady=(sp(6), 0))
        self.lbl_indices_hint = self._hint(body, "scan.indices_hint")
        self.lbl_indices_hint.grid(row=2, column=0, columnspan=2, sticky="ew",
                                   pady=(sp(2), 0))

        self._label(body, "scan.mode").grid(row=3, column=0, sticky="w",
                                                     pady=(sp(8), 0))
        self.cmb_mode = ui.Select(body, values=self._mode_labels(), index=0,
                                  width=sp(200), height=sp(30), bg=ui.BG_CARD,
                                  font=self.app._font(10),
                                  on_change=self.on_mode_change)
        self.cmb_mode.grid(row=3, column=1, sticky="ew", pady=(sp(8), 0))

        # 起点 / 终点 / 步数
        self.frm_steps = tk.Frame(body, bg=ui.BG_CARD)
        self.frm_steps.grid(row=4, column=0, columnspan=2, sticky="ew",
                            pady=(sp(6), 0))
        self.lbl_start = self._label(self.frm_steps, "scan.start")
        for i in range(3):
            self.frm_steps.columnconfigure(i, weight=1, uniform="step")
        self.lbl_start.grid(row=0, column=0, sticky="w")
        self.var_start = tk.StringVar(value="0.8")
        self.ent_start = self.app._entry(self.frm_steps, self.var_start, width=7)
        self.ent_start.grid(row=1, column=0, sticky="ew", padx=(0, sp(6)))

        self.lbl_end = self._label(self.frm_steps, "scan.end")
        self.lbl_end.grid(row=0, column=1, sticky="w")
        self.var_end = tk.StringVar(value="1.2")
        self.ent_end = self.app._entry(self.frm_steps, self.var_end, width=7)
        self.ent_end.grid(row=1, column=1, sticky="ew", padx=(0, sp(6)))

        self.lbl_steps = self._label(self.frm_steps, "scan.steps")
        self.lbl_steps.grid(row=0, column=2, sticky="w")
        self.var_steps = tk.StringVar(value="5")
        self.ent_steps = self.app._entry(self.frm_steps, self.var_steps, width=4)
        self.ent_steps.grid(row=1, column=2, sticky="ew", padx=(0, sp(6)))

        # 直接列出点
        self.frm_list = tk.Frame(body, bg=ui.BG_CARD)
        self.frm_list.grid(row=4, column=0, columnspan=2, sticky="ew",
                           pady=(sp(6), 0))
        self.lbl_list = self._label(self.frm_list, "scan.list")
        self.lbl_list.grid(row=0, column=0, sticky="w", padx=(0, sp(4)))
        self.var_list = tk.StringVar(value="0.8, 0.9, 1.0, 1.1, 1.2")
        self.ent_list = self.app._entry(self.frm_list, self.var_list, width=22)
        self.ent_list.grid(row=0, column=1, sticky="ew")
        self.frm_list.columnconfigure(1, weight=1)
        self.lbl_list_hint = self._hint(self.frm_list, "scan.list_hint")
        self.lbl_list_hint.grid(row=1, column=0, columnspan=2, sticky="ew",
                                pady=(sp(2), 0))
        self.frm_list.grid_remove()

        self.lbl_preview = tk.Label(body, bg=ui.BG_CARD, fg=ui.FG_DIM, anchor="w",
                                    justify="left", font=self.app._font(8),
                                    wraplength=sp(300), text="")
        self.lbl_preview.grid(row=5, column=0, columnspan=2, sticky="ew",
                              pady=(sp(6), 0))

        # ---- 优化设置
        card, body = self._card("c_scan_opt", "panel.c_scan_opt")
        card.grid(row=row, column=0, sticky="ew", pady=(sp(10), 0))
        row += 1
        body.columnconfigure(1, weight=1)

        self.var_opt = tk.BooleanVar(value=True)
        self.chk_opt = self._check(body, "scan.optimize", self.var_opt,
                                   width=sp(260), height=sp(24))
        self.chk_opt.grid(row=0, column=0, columnspan=2, sticky="w")
        self.lbl_opt_hint = self._hint(body, "scan.optimize_hint")
        self.lbl_opt_hint.grid(row=1, column=0, columnspan=2, sticky="ew",
                               pady=(sp(2), 0))

        self._label(body, "scan.method").grid(row=2, column=0, sticky="w",
                                                      pady=(sp(6), 0))
        self.cmb_method = ui.Select(body, values=[k for k, _ in inputgen.METHODS],
                                    index=0, width=sp(200), height=sp(30),
                                    bg=ui.BG_CARD, font=self.app._font(10))
        self.cmb_method.grid(row=2, column=1, sticky="ew", pady=(sp(6), 0))
        try:
            self.cmb_method.current(
                [k for k, _ in inputgen.METHODS].index("B3LYP"))
        except ValueError:
            pass

        self._label(body, "scan.basis").grid(row=3, column=0, sticky="w",
                                                     pady=sp(3))
        self.cmb_basis = ui.Select(body, values=[k for k, _ in inputgen.BASES],
                                   index=0, width=sp(200), height=sp(30),
                                   bg=ui.BG_CARD, font=self.app._font(10))
        self.cmb_basis.grid(row=3, column=1, sticky="ew", pady=sp(3))
        try:
            self.cmb_basis.current(
                [k for k, _ in inputgen.BASES].index("6-31G(d)"))
        except ValueError:
            pass

        self._label(body, "scan.engine").grid(row=4, column=0, sticky="w",
                                                      pady=sp(3))
        self.cmb_engine = ui.Select(body, values=self._engine_names(), index=0,
                                    width=sp(200), height=sp(30), bg=ui.BG_CARD,
                                    font=self.app._font(10))
        self.cmb_engine.grid(row=4, column=1, sticky="ew", pady=sp(3))
        try:
            self.cmb_engine.current(self.cmb_engine.values.index("pyscf"))
        except ValueError:
            pass

        nums = tk.Frame(body, bg=ui.BG_CARD)
        nums.grid(row=5, column=0, columnspan=2, sticky="ew", pady=(sp(8), 0))
        self.lbl_maxsteps = self._label(nums, "scan.maxsteps")
        self.lbl_maxsteps.grid(row=0, column=0, sticky="w", padx=(0, sp(4)))
        self.var_maxsteps = tk.StringVar(value=str(DEFAULT_STEPS))
        self.ent_maxsteps = self.app._entry(nums, self.var_maxsteps, width=5)
        self.ent_maxsteps.grid(row=0, column=1, sticky="w", padx=(0, sp(10)))

        self.lbl_nproc = self._label(nums, "scan.nproc")
        self.lbl_nproc.grid(row=0, column=2, sticky="w", padx=(0, sp(4)))
        self.var_nproc = tk.StringVar(value=str(DEFAULT_NPROC))
        self.ent_nproc = self.app._entry(nums, self.var_nproc, width=4)
        self.ent_nproc.grid(row=0, column=3, sticky="w")

        self.lbl_memory = self._label(nums, "scan.memory")
        self.lbl_memory.grid(row=1, column=0, sticky="w", padx=(0, sp(4)),
                             pady=(sp(6), 0))
        self.var_memory = tk.StringVar(value=str(DEFAULT_MEMORY))
        self.ent_memory = self.app._entry(nums, self.var_memory, width=7)
        self.ent_memory.grid(row=1, column=1, sticky="w", pady=(sp(6), 0))

        # ---- 运行
        card, body = self._card("c_scan_run", "panel.c_scan_run")
        card.grid(row=row, column=0, sticky="ew", pady=(sp(10), 0))
        row += 1
        body.columnconfigure(0, weight=2)
        body.columnconfigure(1, weight=1)

        self.btn_start = self._button(body, "scan.start_btn", command=self.on_start,
                                      kind="primary", width=sp(150), height=sp(32))
        self.btn_start.grid(row=0, column=0, sticky="ew", padx=(0, sp(6)))
        self.btn_cancel = self._button(body, "scan.cancel_btn",
                                       command=self.on_cancel, kind="ghost",
                                       width=sp(88), height=sp(32))
        self.btn_cancel.grid(row=0, column=1, sticky="ew")
        self.btn_csv = self._button(body, "scan.export_btn", command=self.on_export,
                                    width=sp(200), height=sp(28))
        self.btn_csv.grid(row=1, column=0, columnspan=2, sticky="ew",
                          pady=(sp(6), 0))

        self.progress = ui.Progress(body, height=sp(8), bg=ui.BG_CARD,
                                    width=sp(280))
        self.progress.grid(row=2, column=0, columnspan=2, sticky="ew",
                           pady=(sp(10), 0))

        self.lbl_phase = tk.Label(body, bg=ui.BG_CARD, fg=ui.FG_DIM, anchor="w",
                                  justify="left", font=self.app._font(9),
                                  wraplength=sp(300), text="")
        self.lbl_phase.grid(row=3, column=0, columnspan=2, sticky="ew",
                            pady=(sp(4), 0))

        init_phase = self._t("scan.idle")
        self.lbl_point = tk.Label(body, bg=ui.BG_CARD, fg=ui.FG_FAINT, anchor="w",
                                  justify="left", font=self.app._font(8),
                                  wraplength=sp(300), text=init_phase)
        self.lbl_point.grid(row=4, column=0, columnspan=2, sticky="ew")

        # ---- 势能曲线
        card, body = self._card("c_scan_plot", "panel.c_scan_plot")
        card.grid(row=row, column=0, sticky="ew", pady=(sp(10), 0))
        row += 1
        self.lbl_summary = tk.Label(body, bg=ui.BG_CARD, fg=ui.FG_DIM, anchor="w",
                                    justify="left", font=self.app._font(8),
                                    wraplength=sp(300), text="")
        self.lbl_summary.pack(fill="x")
        self.plot = tk.Canvas(body, width=sp(300), height=sp(PLOT_H),
                              bg=ui.BG_INPUT, highlightthickness=1,
                              highlightbackground=ui.BORDER, bd=0)
        self.plot.pack(fill="x", pady=(sp(6), 0))
        self.plot.bind("<Configure>", self._on_plot_resize)

        # ---- 逐点表格
        card, body = self._card("c_scan_points", "panel.c_scan_points")
        card.grid(row=row, column=0, sticky="ew", pady=(sp(10), 0))
        row += 1
        self._units = tk.Label(body, bg=ui.BG_CARD, fg=ui.FG_DIM, anchor="w",
                               font=self.app._font(8), wraplength=sp(300))
        self._units.pack(fill="x", pady=(0, sp(4)))
        self._table_scroll = ttk.Scrollbar(body, orient="horizontal")
        box = tk.Frame(body, bg=ui.BG_CARD)
        box.pack(fill="both", expand=True)
        self.tree = ttk.Treeview(box, columns=("idx", "value", "energy", "rel",
                                               "conv"),
                                 show="headings", selectmode="browse", height=6)
        self._col_heads = (("idx", "scan.col.idx"), ("value", "scan.col.value"),
                           ("energy", "scan.col.energy"),
                           ("rel", "scan.col.rel"),
                           ("conv", "scan.col.conv"))
        self._table_font = tkfont.Font(font=self.app._font(9, True))
        self._table_scroll.configure(command=self.tree.xview)
        self.tree.configure(xscrollcommand=self._table_view)
        sb = self.app._vscroll(box, self.tree)
        sb.pack(side="right", fill="y", padx=(sp(4), 0))
        self.tree.pack(side="left", fill="both", expand=True)
        self.tree.tag_configure("scan_min", font=(self.app.font_family, 9, "bold"),
                                foreground=ui.ACCENT)

        # ---- 日志
        card, body = self._card("c_scan_log", "panel.c_scan_log")
        card.grid(row=row, column=0, sticky="ew", pady=(sp(10), 0))
        row += 1
        self.txt_log = tk.Text(body, width=1, height=5, bd=0, relief="flat",
                               bg=ui.BG_INPUT, fg=ui.FG_DIM, wrap="word",
                               highlightthickness=1,
                               highlightbackground=ui.BORDER,
                               font=self.app._font(8), padx=sp(8), pady=sp(6))
        self.txt_log.pack(fill="x")
        self.txt_log.configure(state="disabled")

        for var in (self.var_start, self.var_end, self.var_steps, self.var_list):
            var.trace_add("write", lambda *_a: self._refresh_preview())

        self._set_busy(False)
        self.on_kind_change()

    # ------------------------------------------------------------ 文案
    def _kind_labels(self):
        return [self._t("scan.kind_bond"), self._t("scan.kind_angle"),
                self._t("scan.kind_dihedral")]

    def _mode_labels(self):
        return [self._t("scan.mode_steps"), self._t("scan.mode_list")]

    def kind(self):
        idx = self.cmb_kind.current()
        if isinstance(idx, int) and 0 <= idx < len(KINDS):
            return KINDS[idx]
        return KINDS[0]

    def unit_text(self, kind=None):
        return self._t(KIND_UNIT_KEY[kind or self.kind()])

    def mode(self):
        return "steps" if self.cmb_mode.current() == 0 else "list"

    def refresh_texts(self):
        for key, tr_key in self._cards:
            head = self.app.card_heads.get(key)
            if head is not None:
                head.configure(text=self._t(tr_key))
        for lbl, tr_key in self._labels:
            try:
                lbl.configure(text=self._t(tr_key))
            except tk.TclError:
                pass
        for btn, tr_key in self._buttons:
            btn.configure_text(self._t(tr_key))
        for chk, tr_key in self._checks:
            chk.text = self._t(tr_key)
            chk.refresh()
        # 下拉框里的选项也带文案，换语言要整组重设（current 会保持）
        self.cmb_kind.configure_values(self._kind_labels())
        self.cmb_mode.configure_values(self._mode_labels())
        self._refresh_col_heads()
        self._refresh_indices_hint()
        self._refresh_preview()
        self._set_log_text(self._log_lines)
        if not self._running:
            self.lbl_point.configure(text=self._t("scan.idle"))
        self._draw_plot()

    def _table_view(self, first, last):
        bar = self._table_scroll
        if float(last) - float(first) < 1:
            if not bar.winfo_manager():
                bar.pack(fill="x")
        else:
            bar.pack_forget()
        bar.set(first, last)

    def _size_columns(self):
        # 根据实际文字留出最小宽度，避免表格挤掉收敛列或截断能量尾数。
        rows = [self.tree.item(item, "values") for item in self.tree.get_children()]
        for i, (col, _) in enumerate(self._col_heads):
            texts = [self.tree.heading(col, "text")] + [row[i] for row in rows]
            size = max(map(self._table_font.measure, texts)) + self.app.sp(12)
            self.tree.column(col, width=size, minwidth=size, anchor="e", stretch=True)
        self.tree.xview_moveto(0)

    def _refresh_col_heads(self):
        self._units.configure(text="    ·    ".join(
            self._t(key) for col, key in self._col_heads if col in ("energy", "rel")))
        for col, tr_key in self._col_heads:
            text = self._t(tr_key)
            if col == "value":
                text = "%s / %s" % (text, self.unit_text())
            elif col in ("energy", "rel"):
                text = text.partition(" / ")[0]
            self.tree.heading(col, text=text)
        self._size_columns()

    def _refresh_indices_hint(self):
        n = KIND_ATOMS[self.kind()]
        self.lbl_indices_hint.configure(
            text=self._t("scan.indices_hint", n=n))

    def _refresh_preview(self):
        try:
            points = self._parse_points()
        except ValueError as exc:
            self._preview_points = []
            self.lbl_preview.configure(text=str(exc), fg=ui.WARN_COLOR)
            return
        self._preview_points = points
        self.lbl_preview.configure(
            text=self._t("scan.preview", n=len(points),
                         points=points_preview(points)),
            fg=ui.FG_DIM)

    # ------------------------------------------------------------ 交互
    def on_kind_change(self):
        self._refresh_indices_hint()
        self._refresh_col_heads()
        self._refresh_preview()

    def on_mode_change(self):
        if self.mode() == "steps":
            self.frm_list.grid_remove()
            self.frm_steps.grid()
        else:
            self.frm_steps.grid_remove()
            self.frm_list.grid()
        self._refresh_preview()

    def on_show(self):
        """切到这一页时重画一次曲线：Canvas 隐藏时宽度是 1，尺寸算不出来。"""
        try:
            self.root.after_idle(self._draw_plot)
        except tk.TclError:
            pass

    # ------------------------------------------------------------ 输入解析
    def _parse_indices(self, n_atoms=None):
        kind = self.kind()
        need = KIND_ATOMS[kind]
        raw = (self.var_indices.get() or "").strip()
        if not raw:
            raise ValueError(self._t("scan.err_indices_empty"))
        tokens = [tok for tok in _SPLIT_RE.split(raw) if tok]
        out = []
        for tok in tokens:
            try:
                value = int(tok)
            except (TypeError, ValueError):
                raise ValueError(self._t("scan.err_indices_int", bad=tok))
            out.append(value)
        if len(out) != need:
            raise ValueError(self._t("scan.err_indices_count", n=need,
                                     kind=self._t("scan.kind_" + kind),
                                     got=len(out)))
        for value in out:
            if value < 1:
                raise ValueError(self._t("scan.err_indices_range", idx=value))
        seen = set()
        for value in out:
            if value in seen:
                raise ValueError(self._t("scan.err_indices_dup", idx=value))
            seen.add(value)
        if n_atoms:
            for value in out:
                if value > n_atoms:
                    raise ValueError(self._t("scan.err_indices_atom", idx=value,
                                             count=n_atoms))
        return out

    def _parse_float(self, raw, tr_key):
        text = (raw or "").strip()
        if not text:
            raise ValueError(self._t("scan.err_number", field=self._t(tr_key)))
        try:
            value = float(text)
        except (TypeError, ValueError):
            raise ValueError(self._t("scan.err_number", field=self._t(tr_key)))
        if value != value or value in (float("inf"), float("-inf")):
            raise ValueError(self._t("scan.err_number", field=self._t(tr_key)))
        return value

    def _parse_points(self):
        kind = self.kind()
        if self.mode() == "steps":
            start = self._parse_float(self.var_start.get(), "scan.start")
            end = self._parse_float(self.var_end.get(), "scan.end")
            if not end > start:
                raise ValueError(self._t("scan.err_points_order"))
            raw_steps = (self.var_steps.get() or "").strip()
            try:
                steps = int(raw_steps)
            except (TypeError, ValueError):
                raise ValueError(self._t("scan.err_steps", n=MAX_POINTS))
            if steps < MIN_POINTS or steps > MAX_POINTS:
                raise ValueError(self._t("scan.err_steps", n=MAX_POINTS))
            span = (end - start) / float(steps - 1)
            points = [start + span * i for i in range(steps)]
            points[0], points[-1] = start, end        # 掐掉浮点漂移
        else:
            raw = (self.var_list.get() or "").strip()
            if not raw:
                raise ValueError(self._t("scan.err_points_empty"))
            points = []
            for tok in [t for t in _SPLIT_RE.split(raw) if t]:
                try:
                    value = float(tok)
                except (TypeError, ValueError):
                    raise ValueError(self._t("scan.err_points_float", bad=tok))
                if value != value or value in (float("inf"), float("-inf")):
                    raise ValueError(self._t("scan.err_points_float", bad=tok))
                points.append(value)
            if len(points) < MIN_POINTS:
                raise ValueError(self._t("scan.err_points_count", n=MIN_POINTS,
                                         got=len(points)))
            if len(points) > MAX_POINTS:
                raise ValueError(self._t("scan.err_points_many", n=MAX_POINTS,
                                         got=len(points)))
        points = self._clean_points(points, kind)
        return points

    def _clean_points(self, points, kind):
        """和后端 _normalise_points 同一套规矩，只是报错换成界面文案。"""
        out = []
        for value in points:
            if kind == "bond":
                if value <= 0:
                    raise ValueError(self._t("scan.err_bond", value="%g" % value))
                out.append(value)
            elif kind == "angle":
                if not (0.0 < value < 180.0):
                    raise ValueError(self._t("scan.err_angle", value="%g" % value))
                out.append(value)
            else:
                # 二面角按 (−180, 180] 折叠，跟后端一致
                wrapped = (value + 180.0) % 360.0 - 180.0
                out.append(180.0 if wrapped == -180.0 else wrapped)
        return sorted(out)

    def _read_int(self, var, tr_key, low, high):
        raw = (var.get() or "").strip()
        try:
            value = int(float(raw))
        except (TypeError, ValueError, OverflowError):
            raise ValueError(self._t("scan.err_number", field=self._t(tr_key)))
        if value < low or value > high:
            raise ValueError(self._t("scan.err_range", field=self._t(tr_key),
                                     low=low, high=high, value=value))
        return value

    def _engine_names(self):
        """列出声明支持 scan 的引擎名；探测失败时只剩 pyscf。"""
        try:
            names = []
            for caps in self._registry().engines():
                jobs = (caps or {}).get("job_types") or []
                name = (caps or {}).get("name") or ""
                if name and "scan" in jobs:
                    names.append(name)
        except Exception:                       # noqa: BLE001  探测失败就退化成 PySCF
            names = []
        names = sorted(set(names))
        if "pyscf" not in names:
            names.append("pyscf")
        return names

    def _registry(self):
        if self._registry_obj is None:
            from .engine import new_registry
            self._registry_obj = new_registry(_default_jobs_root())
        return self._registry_obj

    # ------------------------------------------------------------ 提交
    def _build_task(self, job_id):
        from .engine import protocol as ep

        mol = self.app.mol
        if mol is None:
            raise ValueError(self._t("scan.err_no_mol"))
        charge = getattr(mol, "charge", None)
        mult = getattr(mol, "mult", None)
        if charge is None or mult is None:
            raise ValueError(self._t("scan.err_charge"))
        atoms = getattr(mol, "atoms", None) or []
        kind = self.kind()
        indices = self._parse_indices(len(atoms))
        points = self._parse_points()
        engine = self.cmb_engine.get() or "pyscf"

        maxsteps = self._read_int(self.var_maxsteps, "scan.maxsteps", 1, MAX_STEPS)
        nproc = self._read_int(self.var_nproc, "scan.nproc", 1, 1024)
        memory = self._read_int(self.var_memory, "scan.memory", 100, 1 << 20)

        options = {"kind": kind, "indices": indices, "points": points,
                   "optimize": bool(self.chk_opt.get()), "maxsteps": maxsteps}
        spec = ep.MoleculeSpec(
            atoms=[{"symbol": a.sym,
                    "xyz": [float(a.xyz[0]), float(a.xyz[1]), float(a.xyz[2])]}
                   for a in atoms],
            charge=int(charge or 0), mult=int(mult or 1),
            title=getattr(mol, "title", "") or "",
            source_file=getattr(mol, "path", "") or "")
        task = ep.Task.build(
            engine=engine, job_type="scan",
            method=self.cmb_method.get(), basis=self.cmb_basis.get(),
            molecule=spec,
            resources=ep.Resources(nproc=nproc, memory_mb=memory,
                                   timeout_s=3600.0),
            options=options,
            origin=ep.Origin(kind="gui", path=getattr(mol, "path", "") or "",
                             note="MolViz 扫描页"),
            task_id=job_id, meta={"kind": kind})
        task.check()
        return task

    def on_start(self):
        if self._running:
            self._set_phase(self._t("scan.busy"))
            return
        from .engine import protocol as ep

        job_id = ep.new_job_id("gui")
        try:
            task = self._build_task(job_id)
        except ValueError as exc:
            self._warn(str(exc))
            return
        except Exception as exc:                # noqa: BLE001
            self._warn(self._t("scan.start_failed", error=exc))
            return

        self._job_id = job_id
        self.scan_data = None
        self._plot_data = None
        self._render_empty()
        self._set_log_lines([])
        self._running = True
        self._set_busy(True)
        self.progress.set(0.0, ui.ACCENT)
        self.lbl_point.configure(text=self._t("scan.point_none"))
        self._set_phase(self._t("scan.submitted", job=job_id,
                                engine=task.engine))
        self.app.set_status(self._t("scan.submitted", job=job_id,
                                    engine=task.engine))
        threading.Thread(target=self._work, args=(task,), name="molviz-scan-job",
                         daemon=True).start()
        self._start_polling()

    def _warn(self, text):
        messagebox.showinfo(self.app.tr("dialog.error"), text)

    def _work(self, task):
        try:
            res = self._registry().submit(
                task, wait=True,
                on_progress=lambda ev: self._q.put(("progress", ev)))
            self._q.put(("done", res))
        except Exception as exc:                # noqa: BLE001
            self._q.put(("error", exc))

    def on_cancel(self):
        if not self._running or not self._job_id:
            return
        try:
            # 只置取消位，不杀进程：worker 自己收尾、写终态结果
            self._registry().cancel(self._job_id)
            self._set_phase(self._t("scan.cancelling"))
        except Exception as exc:                # noqa: BLE001
            self._set_phase(str(exc))

    def on_export(self):
        if self.scan_data is None:
            self._warn(self._t("scan.err_no_result"))
            return ""
        path = filedialog.asksaveasfilename(
            parent=self.root, title=self._t("scan.export_btn"),
            defaultextension=".csv", initialfile="scan-%s.csv" % self._job_id,
            filetypes=(("CSV", "*.csv"),))
        if not path:
            return ""
        try:
            with open(path, "w", encoding="utf-8-sig", newline="") as fh:
                fh.write(self.to_csv_text())
        except Exception as exc:                # noqa: BLE001
            self._warn(self._t("scan.csv_failed", error=exc))
            return ""
        self.app.set_status(self._t("scan.csv_done", path=path))
        return path

    def to_csv_text(self):
        """逐点数据 -> CSV 文本；表头用英文，免得 Excel 猜错编码/单位。"""
        buf = io.StringIO()
        writer = csv.writer(buf, lineterminator="\n")
        writer.writerow(["point", "value", "unit", "energy_hartree",
                         "relative_kcal", "converged", "optimized"])
        unit = "angstrom" if (self.scan_data or {}).get("unit") == "angstrom" \
            else "degree"
        for i, row in enumerate(self._rows(), 1):
            writer.writerow([i, "%.6f" % row["value"], unit,
                             "%.8f" % row["energy"], "%.4f" % row["rel"],
                             1 if row["converged"] else 0,
                             1 if row["optimized"] else 0])
        return buf.getvalue()

    # ------------------------------------------------------------ 队列
    def _start_polling(self):
        if self._poll_job is None:
            try:
                self._poll_job = self.root.after(POLL_MS, self._poll_queue)
            except tk.TclError:
                self._poll_job = None

    def _poll_queue(self):
        self._poll_job = None
        while True:
            try:
                kind, payload = self._q.get_nowait()
            except queue.Empty:
                break
            try:
                if kind == "progress":
                    self._apply_progress(payload)
                elif kind == "done":
                    self._finish(payload)
                elif kind == "error":
                    self._fail(payload)
            except tk.TclError:                 # 窗口已经关了
                return
            except Exception as exc:            # noqa: BLE001  别让 GUI 线程挂掉
                self._append_log("!! %s" % exc)
        if self._running or not self._q.empty():
            self._start_polling()

    def _apply_progress(self, ev):
        fraction = getattr(ev, "fraction", -1.0)
        message = getattr(ev, "message", "") or ""
        phase = getattr(ev, "phase", "") or ""
        if message:
            self._append_log(message)
        if isinstance(fraction, (int, float)) and 0.0 <= fraction <= 1.0:
            self.progress.set(min(1.0, float(fraction)), ui.ACCENT)
        found = _SCAN_MSG_RE.search(message)
        if found:
            done, total = int(found.group(1)), int(found.group(2))
            self.lbl_point.configure(
                text=self._t("scan.point", i=done, n=total))
            self._set_phase(self._t("scan.point", i=done, n=total))
        elif phase == "finalize":
            self._set_phase(self._t("scan.finalizing"))
        elif message:
            self._set_phase(message)

    def _finish(self, res):
        self._running = False
        self._set_busy(False)
        ok = bool(getattr(res, "ok", True))
        state = str(getattr(res, "state", "") or "")
        self.progress.set(1.0 if ok else 0.0,
                          ui.OK_COLOR if ok else ui.BAD_COLOR)
        self._append_log(self._t("scan.finished", state=state or "done"))
        data = scan_payload(res)
        if state == "cancelled":
            self._set_phase(self._t("scan.cancelled"))
        elif not ok and data is None:
            self._set_phase(self._failure_text(res))
        self.show_result(res)
        if data is None:
            self.lbl_point.configure(text=self._t("scan.point_none"))
        if not self._q.empty():
            self._start_polling()

    def _fail(self, exc):
        self._running = False
        self._set_busy(False)
        self.progress.set(0.0, ui.BAD_COLOR)
        self._append_log("!! %s" % exc)
        self._set_phase(self._t("scan.start_failed", error=exc))

    def _failure_text(self, res):
        err = getattr(res, "error", None)
        if isinstance(err, dict):
            msg = err.get("message") or err.get("code") or ""
        else:
            msg = str(err or "")
        return self._t("scan.failed", error=msg or str(getattr(res, "state", "")))

    # ------------------------------------------------------------ 结果
    def _rows(self):
        """把 scan 块摊平成表格/CSV 用的行。缺字段不猜，直接给默认值。"""
        data = self.scan_data or {}
        points = data.get("points")
        if not isinstance(points, (list, tuple)) or not points:
            return []
        energies = []
        for item in points:
            try:
                energies.append(float((item or {}).get("energy")))
            except (TypeError, ValueError, AttributeError):
                energies.append(None)
        known = [e for e in energies if e is not None]
        base = min(known) if known else 0.0
        rows = []
        for i, item in enumerate(points):
            item = item if isinstance(item, dict) else {}
            energy = energies[i]
            try:
                rel = float(item.get("relative_kcal"))
            except (TypeError, ValueError):
                rel = (energy - base) * 627.5094740631 if energy is not None else None
            try:
                value = float(item.get("value"))
            except (TypeError, ValueError):
                value = None
            rows.append({"value": value, "energy": energy, "rel": rel,
                         "converged": bool(item.get("converged", True)),
                         "optimized": bool(item.get("optimized", False)),
                         "scf": bool(item.get("scf_converged",
                                             item.get("converged", True)))})
        return rows

    def show_result(self, res):
        """把一次 scan 结果画到界面上；没有 scan 块就回到空状态。"""
        data = scan_payload(res)
        self.scan_data = data
        if not data:
            self._render_empty()
            return
        rows = self._rows()
        kind = str(data.get("kind") or "")
        if kind not in KIND_ATOMS:
            kind = self.kind()
        unit = self.unit_text(kind)
        self._fill_table(rows)
        # 成对过滤缺失值，并把后端的零基下标映射到曲线上的点。
        valid = [i for i, row in enumerate(rows)
                 if row["value"] is not None and row["rel"] is not None]
        lowest = data.get("min_index")
        self._plot_data = None
        if valid:
            self._plot_data = {
                "values": [rows[i]["value"] for i in valid],
                "rel": [rows[i]["rel"] for i in valid],
                "unit": unit,
                "min_index": valid.index(lowest) if lowest in valid else None,
            }
        self._draw_plot()
        self._fill_summary(data, unit)
        self.lbl_point.configure(text=self._t("scan.point_done", n=len(rows)))
        if not self._running:
            self.btn_csv.set_enabled(True)

    def _fill_summary(self, data, unit):
        parts = []
        barrier = data.get("barrier_kcal")
        try:
            barrier = float(barrier)
        except (TypeError, ValueError):
            barrier = None
        if barrier is not None:
            parts.append(self._t("scan.sum_barrier", barrier="%.2f" % barrier))
        try:
            min_value = float(data.get("min_value"))
            parts.append(self._t("scan.sum_min", value="%.4f" % min_value,
                                 unit=unit))
        except (TypeError, ValueError):
            pass
        if data.get("all_converged") is not None:
            parts.append(self._t("scan.sum_conv",
                                 state=self._t("scan.yes") if data.get("all_converged")
                                 else self._t("scan.no")))
        try:
            parts.append(self._t("scan.sum_time",
                                 seconds="%.1f" % float(data.get("seconds"))))
        except (TypeError, ValueError):
            pass
        self.lbl_summary.configure(text=" ｜ ".join(parts), fg=ui.FG_DIM)
        if parts:
            self._set_phase(self._t("scan.done", n=len(self._rows())))

    def _fill_table(self, rows):
        self.tree.delete(*self.tree.get_children())
        min_index = (self.scan_data or {}).get("min_index")
        for i, row in enumerate(rows, 1):
            conv = self._t("scan.yes") if row["converged"] else self._t("scan.no")
            values = (i,
                      "—" if row["value"] is None else "%.4f" % row["value"],
                      "—" if row["energy"] is None else "%.6f" % row["energy"],
                      "—" if row["rel"] is None else "%.2f" % row["rel"],
                      conv)
            tags = ("scan_min",) if min_index == i - 1 else ()
            self.tree.insert("", "end", values=values, tags=tags)
        self._size_columns()

    def _render_empty(self):
        self.tree.delete(*self.tree.get_children())
        self._size_columns()
        self._plot_data = None
        self.lbl_summary.configure(text="", fg=ui.FG_DIM)
        if hasattr(self, "btn_csv"):
            self.btn_csv.set_enabled(False)
        self._draw_plot()

    # ------------------------------------------------------------ 曲线
    def _on_plot_resize(self, _event=None):
        if self._plot_job is not None:
            try:
                self.root.after_cancel(self._plot_job)
            except Exception:                   # noqa: BLE001
                pass
        try:
            self._plot_job = self.root.after(PLOT_REDRAW_MS, self._draw_plot)
        except tk.TclError:
            self._plot_job = None

    def _draw_plot(self):
        """重画曲线；只读 self._plot_data，不重算任何后端数据。"""
        self._plot_job = None
        try:
            canvas = self.plot
            canvas.delete("all")
        except tk.TclError:
            return
        w = canvas.winfo_width()
        h = canvas.winfo_height()
        # 窗口还没映射时 winfo_* 只有 1，退回控件请求尺寸，离屏/隐藏也能画。
        try:
            if w <= 8:
                w = int(canvas.cget("width"))
            if h <= 8:
                h = int(canvas.cget("height"))
        except (tk.TclError, ValueError):
            pass
        if w <= 8 or h <= 8:
            return
        sp = self.app.sp
        data = self._plot_data
        if not data or not data.get("values"):
            canvas.create_text(w / 2.0, h / 2.0, text=self._t("scan.empty"),
                               fill=ui.FG_FAINT, font=self.app._font(9),
                               tags="scan_empty")
            return
        values = data["values"]
        rel = data.get("rel") or [0.0] * len(values)
        n = min(len(values), len(rel))
        values, rel = values[:n], rel[:n]
        if n < 1:
            return

        tick_font = tkfont.Font(font=self.app._font(8))
        left = max(sp(50), sp(26) + max(tick_font.measure("%.1f" % v) for v in (min(rel), max(rel))))
        right = max(sp(16), sp(4) + tick_font.measure("%.3g" % max(values)) // 2)
        top, bottom = sp(16), sp(28)
        x0, x1 = left, max(left + sp(40), w - right)
        y0, y1 = top, max(top + sp(40), h - bottom)

        vmin, vmax = min(values), max(values)
        if vmax - vmin < 1e-9:
            pad = max(abs(vmin) * 0.05, 0.05)
            vmin, vmax = vmin - pad, vmax + pad
        rmin = min(0.0, min(rel))
        rmax = max(rel)
        if rmax - rmin < 1e-9:
            rmax = rmin + 1.0
        head = rmax + (rmax - rmin) * 0.18

        def px(v):
            return x0 + (v - vmin) / (vmax - vmin) * (x1 - x0)

        def py(r):
            return y1 - (r - rmin) / (head - rmin) * (y1 - y0)

        # 网格 + 纵轴刻度
        for frac in (0.0, 0.5, 1.0):
            r = rmin + (rmax - rmin) * frac
            y = py(r)
            canvas.create_line(x0, y, x1, y, fill=ui.BORDER, dash=(2, 4),
                               tags="scan_grid")
            canvas.create_text(x0 - sp(6), y, text="%.1f" % r, anchor="e",
                               fill=ui.FG_FAINT, font=self.app._font(8))
        # 横轴刻度
        for i in range(5):
            v = vmin + (vmax - vmin) * i / 4.0
            x = px(v)
            canvas.create_text(x, y1 + sp(9), text="%.3g" % v, anchor="n",
                               fill=ui.FG_FAINT, font=self.app._font(8))
        canvas.create_line(x0, y1, x1, y1, fill=ui.BORDER)
        canvas.create_line(x0, y0, x0, y1, fill=ui.BORDER)
        try:
            canvas.create_text(sp(10), (y0 + y1) / 2.0,
                               text=self._t("scan.plot_ylim"), angle=90,
                               fill=ui.FG_FAINT, font=self.app._font(8))
        except tk.TclError:
            pass

        order = sorted(range(n), key=lambda k: values[k])
        pts = []
        for k in order:
            pts.extend((px(values[k]), py(rel[k])))
        if n >= 2:
            canvas.create_line(*pts, fill=ui.ACCENT, width=max(1, sp(2)),
                               tags="scan_curve")
        for k in order:
            r = sp(3)
            canvas.create_oval(px(values[k]) - r, py(rel[k]) - r,
                               px(values[k]) + r, py(rel[k]) + r,
                               fill=ui.ACCENT, outline="", tags="scan_dot")

        # 最低点：大圆点 + 竖直虚线 + 文字标注
        min_idx = data.get("min_index")
        if not isinstance(min_idx, int) or not 0 <= min_idx < n:
            return  # 没有通过验收的点时，不能把第一个点标成最低点。
        mv, mr = values[min_idx], rel[min_idx]
        mx, my = px(mv), py(mr)
        canvas.create_line(mx, my, mx, y1, fill=ui.WARN_COLOR, dash=(3, 3),
                           tags="scan_min")
        r = sp(6)
        canvas.create_oval(mx - r, my - r, mx + r, my + r, outline=ui.WARN_COLOR,
                           width=sp(2), tags="scan_min")
        label = self._t("scan.min_label", value="%.3f" % mv,
                        unit=data.get("unit") or "")
        tx = min(max(sp(5), mx - tick_font.measure(label) / 2), w - tick_font.measure(label) - sp(6))
        canvas.create_text(tx, max(my - sp(18), y0 + sp(8)), text=label,
                           anchor="sw", fill=ui.FG_TEXT,
                           font=self.app._font(8), tags="scan_min")

    # ------------------------------------------------------------ 杂项
    def _set_busy(self, busy):
        self.btn_start.set_enabled(not busy)
        self.btn_start.command = None if busy else self.on_start
        self.btn_cancel.set_enabled(bool(busy))
        self.btn_csv.set_enabled(not busy and self.scan_data is not None)

    def _set_phase(self, text):
        self.lbl_phase.configure(text=text or "")

    def _append_log(self, line):
        text = str(line).strip()
        if not text:
            return
        self._log_lines.append(text)
        if len(self._log_lines) > 200:
            self._log_lines = self._log_lines[-200:]
        self._set_log_text(self._log_lines)

    def _set_log_lines(self, lines):
        self._log_lines = list(lines)[-200:]
        self._set_log_text(self._log_lines)

    def _set_log_text(self, lines):
        try:
            self.txt_log.configure(state="normal")
            self.txt_log.delete("1.0", "end")
            self.txt_log.insert("end", "\n".join(lines))
            self.txt_log.see("end")
            self.txt_log.configure(state="disabled")
        except tk.TclError:
            pass

