# -*- coding: utf-8 -*-
"""「计算」页：提交 sp / opt / opt+freq / freq / td（激发态）/ orb（轨道等值面），
显示进度、日志、结果、激发态跃迁、频率、热力学、几何轨迹与轨道等值面。

后端只调用 molviz.engine 的连接层（Task / JobRegistry），不直接碰 PySCF 或
Gaussian；作业目录默认 <molviz>/molviz_jobs，可用环境变量 MOLVIZ_JOBS 覆盖。
"""

from __future__ import annotations

import os
import queue
import re
import shutil
import tempfile
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from .export import imaginary_indices
from .playback import load_playback
from . import elements, inputgen, orbital, parsers, solvent, spectra, ui

# TASK_KINDS 是「协议里的经典五种」；orb 单独放 TASK_CHOICES，下拉和 _build_task 用
# 后者。老的自检（_gui_compute_tests/run_checks.py）直接断言 TASK_KINDS 的长度和末项，
# 这样加 orb 不会让它退化。
TASK_KINDS = ("sp", "opt", "optfreq", "freq", "td")
ORB_KIND = "orb"
TASK_CHOICES = TASK_KINDS + (ORB_KIND,)

ORB_MO_CHOICES = ("homo", "lumo", "both", "index")
ORB_GRID_CHOICES = (40, 60, 80)
ORB_GRID_DEFAULT = 40
ORB_ISO_DEFAULT = 0.020
ORB_ISO_RANGE = (0.005, 0.050)
ORB_ISO_STEP = 0.005
ORB_OPACITY = 0.45          # 两个相位都用半透明，才看得见里面的原子/另一相
ORB_POLL_MS = 40
NSTATES_DEFAULT = 10
NSTATES_RANGE = (1, 50)

# 频率段的 XC 网格：标准 grid4 与快速 grid3。grid2 会把极软模的虚频符号
# 翻正（五乙醇实测 -17.84 -> +12.65 cm^-1），所以不放进界面。
HESS_GRID_CHOICES = ("standard", "fast")
HESS_GRID_VALUES = {"standard": 4, "fast": 3}
# 频率缓存默认放用户目录；删除这个目录不会影响任何作业输入/输出
HESS_CACHE_DIR = os.path.join(os.path.expanduser("~"), ".molviz", "hess_cache")

# 振动动画幅度（Å）：每个模已归一化到最大原子位移 1 Å，这里只是缩放
VIB_AMP_VALUES = (0.10, 0.20, 0.30, 0.50)
VIB_AMP_DEFAULT = 1          # 默认 0.20 Å
LOG_TAIL = 40
POLL_MS = 120
LOG_MS = 500
MAX_FRAMES = 500
MAX_FRAME_BYTES = 8 * 1024 * 1024

# 关窗握手（P1-4）：运行中先请求取消，最多等这么久再销毁窗口。超时也照样
# 退出，但日志/状态栏必须写明「取消未确认」——不能把「请求已发出」当「已取消」。
CLOSE_TIMEOUT_MS = 10000
CLOSE_POLL_MS = 100

# 红外谱图：展宽参数和 report.py 的 _ir_block 保持一致（洛伦兹 20 cm⁻¹），
# 这样 GUI 上看到的曲线和导出的报告是同一根。
IR_XMIN, IR_XMAX, IR_STEP, IR_WIDTH = 400, 4000, 1, 20
IR_TICKS = (4000, 3000, 2000, 1000, 400)
IR_CANVAS_H = 170          # 逻辑像素；实际高度乘 dpi
IR_HEAD_ROOM = 0.08        # 纵向顶部余量
IR_REDRAW_MS = 60          # resize 防抖


def _default_jobs_root():
    env = (os.environ.get("MOLVIZ_JOBS") or "").strip()
    if env:
        return os.path.abspath(env)
    here = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(os.path.dirname(here), "molviz_jobs")


def _norm_rel(root, rel):
    """把结果里的相对路径（正斜杠）落到作业目录上。"""
    if not rel:
        return ""
    path = str(rel).replace("\\", "/")
    if os.path.isabs(path):
        return path
    cand = os.path.join(root, *[p for p in path.split("/") if p])
    if os.path.isfile(cand):
        return cand
    base = os.path.basename(path)
    for alt in (os.path.join(root, "output", base), os.path.join(root, base)):
        if os.path.isfile(alt):
            return alt
    return cand


def _float_list(raw):
    """把 extra 里的数组读成 float 列表；有一项读不动就整体作废。

    红外强度是按谱线一一对应的，中间跳过一个会让频率和强度错位，
    所以这里宁可整组丢弃（调用方看到长度不对就整卡隐藏），不做部分保留。
    """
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


def _fmt_bytes(n):
    """文件大小：cube 从几百 KB 到几十 MB 都有，统一成 KB/MB。"""
    try:
        n = float(n)
    except (TypeError, ValueError):
        return "—"
    if n <= 0:
        return "—"
    if n < 1024 * 1024:
        return "%.0f KB" % (n / 1024.0)
    return "%.1f MB" % (n / (1024.0 * 1024.0))


def split_xyz_frames(text):
    """把多帧 xyz（每帧：原子数 / 注释 / 坐标）切成一段段文本。"""
    lines = (text or "").splitlines()
    frames = []
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if not line:
            i += 1
            continue
        try:
            n = int(line.split()[0])
        except (ValueError, IndexError):
            break
        block = lines[i:i + n + 2]
        if len(block) < n + 2:
            break
        frames.append("\n".join(block) + "\n")
        i += n + 2
    return frames


# 关窗相关文案：i18n.py 不在本任务允许改动的范围里，而这几个 key 只有关闭
# 路径用得到，就近放一张双语小表，不把不存在的 key 塞给 Translator。
CLOSE_TEXT = {
    "close.ask": (
        "作业仍在运行。退出会先请求取消、等它收尾（最多 {seconds} 秒）；"
        "界面会保持可见，结束后自动关闭。继续吗？",
        "A job is still running. Quitting first requests cancellation and waits "
        "up to {seconds} s for it to settle; this window stays visible until "
        "then. Continue?",
    ),
    "close.waiting": (
        "正在请求取消并等待作业收尾（最多 {seconds} 秒）…",
        "Requesting cancellation and waiting for the job to settle "
        "(up to {seconds} s)…",
    ),
    "close.cancelled": (
        "取消已确认：作业在退出前收尾完毕。",
        "Cancellation confirmed: the job settled before exit.",
    ),
    "close.finished": (
        "作业在退出前已结束（状态：{state}）。",
        "The job finished before exit (state: {state}).",
    ),
    "close.failed": (
        "作业异常结束，取消结果无法确认。",
        "The job ended with an error; cancellation could not be confirmed.",
    ),
    "close.timeout": (
        "取消未确认：等待 {seconds} 秒后强制退出，后台作业可能仍在收尾。",
        "Cancellation NOT confirmed: forced exit after {seconds} s; "
        "the background job may still be settling.",
    ),
}


def _seconds_text(seconds):
    """10 -> "10"，0.3 -> "0.3"；别把短期限写成「0 秒」。"""
    text = ("%.1f" % max(0.0, float(seconds))).rstrip("0").rstrip(".")
    return text or "0"


def close_text(lang, key, **kw):
    """关窗文案（中/英）。lang 取 App.lang；i18n.py 不能改，故单独一张表。"""
    zh, en = CLOSE_TEXT[key]
    text = en if str(lang).lower().startswith("en") else zh
    return text.format(**kw)


class ComputePanel(tk.Frame):
    """右侧栏第 5 页。线程 + queue + root.after 的写法照 ai_panel.py。"""

    def __init__(self, master, app):
        super().__init__(master, bg=ui.BG_APP)
        self.app = app
        self.root = app.root

        self._cards = []          # (card_head_key, i18n_key)
        self._labels = []         # (label, i18n_key)
        self._buttons = []        # (ui.Button, i18n_key)
        self._checks = []         # (ui.Check, i18n_key)
        self.kv = {}

        self._q = queue.Queue()
        self._poll_after = None
        self._log_after = None
        self._running = False
        self._job_id = ""
        self._job_dir = ""
        self._engine = ""
        self.res = None
        self._health = {}
        self._health_busy = False
        self._log_text = ""

        # 取消 / 关窗握手（P1-4）：主线程只置位 + 禁用按钮，registry.cancel
        # 可能在 engine.cancel 里等秒级，必须放 daemon 线程；结果用 _q 回主线程。
        self._cancelling = False
        self._cancel_thread = None
        self._cancel_ack = False
        self._cancel_error_text = ""   # 取消失败的文案：盖住后续进度，直到作业收尾
        self._shutdown = None     # {deadline, done, message, timed_out}

        self._frames = []
        self._frame_dir = ""
        self._frame_idx = 0
        self._syncing = False
        self._final_path = ""
        self._traj_path = ""

        self._registry_obj = None
        self.extra_options = {}   # 测试用：额外的 task.options（mock.* 之类）

        # ---- 轨道等值面：结果卡的 cube 行、提取线程、等值面缓存
        self._orb_cubes = []      # [{path,label,index,energy,size,kind}]
        self._orb_rows = []       # 结果卡里动态重建的小部件（表头 + 每行）
        self._orb_last = []       # 当前显示的是哪几个 cube（「应用」重提取用）
        self._orb_cache = {}      # (path, mtime, iso) -> {meshes, stats, grid, ms}
        self.orb_cache_hits = 0
        self.orb_cache_misses = 0
        self._orb_q = queue.Queue()
        self._orb_after = None
        self._orb_gen = 0
        self._orb_busy = False
        self._orb_iso = ORB_ISO_DEFAULT

        # 振动动画：结果里的 modes.npz，没有就隐藏控件
        self._vib_modes = None
        self._vib_row = None
        self._playback = None

        # 电子态输入框上一次同步自哪个分子；换分子才覆盖用户输入
        self._state_mol = None

        self._build()
        self._render_empty()

    # ------------------------------------------------------------ 文案
    def _t(self, key, **kw):
        return self.app.tr(key, **kw)

    def _label(self, parent, tr_key, **kw):
        lbl = tk.Label(parent, bg=ui.BG_CARD, fg=ui.FG_DIM, anchor="w",
                       font=self.app._font(9), **kw)
        self._labels.append((lbl, tr_key))
        return lbl

    def _card(self, key, tr_key):
        card, body = self.app._card(self, key)
        self._cards.append((key, tr_key))
        return card, body

    def _button(self, parent, tr_key, command=None, kind="default", **kw):
        btn = ui.Button(parent, kind=kind, font=self.app._font(9),
                        bg=ui.BG_CARD, command=command, **kw)
        self._buttons.append((btn, tr_key))
        btn.configure_text(self._t(tr_key))
        return btn

    def _check(self, parent, tr_key, variable, **kw):
        chk = ui.Check(parent, text=self._t(tr_key), variable=variable,
                       bg=ui.BG_CARD, font=self.app._font(9), **kw)
        self._checks.append((chk, tr_key))
        return chk

    def refresh_texts(self):
        tr = self.app.tr
        for key, tr_key in self._cards:
            head = self.app.card_heads.get(key)
            if head is not None:
                head.configure(text=tr(tr_key))
        for lbl, tr_key in self._labels:
            lbl.configure(text=tr(tr_key))
        for btn, tr_key in self._buttons:
            btn.configure_text(tr(tr_key))
        for chk, tr_key in self._checks:
            chk.text = tr(tr_key)
            chk.refresh()

        self.cmb_task.configure_values(self._task_labels())
        self.cmb_hess.configure_values(self._hess_labels())
        self.cmb_orb_mo.configure_values(self._orb_mo_labels())
        self.cmb_solvent.configure_values(self._solvent_labels())
        mi = self.cmb_solvent_model.current()
        self.cmb_solvent_model.configure_values(self._solvent_model_labels())
        if isinstance(mi, int) and 0 <= mi < len(self.cmb_solvent_model.values):
            self.cmb_solvent_model.current(mi)
        self._refresh_engine_hint()

        for col, key in (("idx", "comp.freq.index"), ("val", "comp.freq.value"),
                         ("imag", "comp.freq.imag")):
            self.tree_freq.heading(col, text=tr(key))
        for col, key in (("index", "comp.td.index"), ("ev", "comp.td.ev"),
                         ("nm", "comp.td.nm"), ("f", "comp.td.f")):
            self.tree_td.heading(col, text=tr(key))
        if self._log_text:
            self._set_log(self._log_text)

        if self.res is not None:
            self._show_result(self.res)
        else:
            self._render_empty()
        self._sync_vib_button()

    def _task_labels(self):
        return [self._t("comp.task." + k) for k in TASK_CHOICES]

    def _hess_labels(self):
        return [self._t("comp.hess_grid." + k) for k in HESS_GRID_CHOICES]

    def _orb_mo_labels(self):
        return [self._t("comp.orb.mo." + k) for k in ORB_MO_CHOICES]

    def _solvent_labels(self):
        zh = self.app.lang == "zh"
        out = []
        for key, name in inputgen.SOLVENTS:
            if not key:
                out.append(self._t("comp.solvent.none"))
            else:
                out.append(name if zh else key)
        return out

    def _solvent_model_labels(self):
        is_zh = self.app.lang == "zh"
        return [cn if is_zh else en for _k, cn, en in inputgen.SOLVENT_MODELS]

    def _solvent_key(self):
        idx = self.cmb_solvent.current()
        keys = [k for k, _ in inputgen.SOLVENTS]
        if isinstance(idx, int) and 0 <= idx < len(keys):
            return keys[idx]
        return ""

    def _solvent_model_key(self):
        idx = self.cmb_solvent_model.current()
        keys = [k for k, _zh, _en in inputgen.SOLVENT_MODELS]
        if isinstance(idx, int) and 0 <= idx < len(keys):
            return keys[idx]
        return ""

    def _on_solvent_model_change(self):
        self.cmb_solvent.set_enabled(bool(self._solvent_model_key()))
        self.on_form_change()

    # ------------------------------------------------------------ 布局
    def _build(self):
        sp = self.app.sp
        self.columnconfigure(0, weight=1)
        row = 0

        # ---- 计算设置
        card, body = self._card("c_job", "panel.c_job")
        card.grid(row=row, column=0, sticky="ew")
        row += 1
        body.columnconfigure(1, weight=1)

        self._label(body, "comp.task").grid(row=0, column=0, sticky="w", pady=sp(3))
        self.cmb_task = ui.Select(body, values=self._task_labels(), index=0,
                                  width=sp(200), height=sp(30), bg=ui.BG_CARD,
                                  font=self.app._font(10), on_change=self.on_form_change)
        self.cmb_task.grid(row=0, column=1, sticky="ew", pady=sp(3))

        self._label(body, "comp.method").grid(row=1, column=0, sticky="w", pady=sp(3))
        self.cmb_method = ui.Select(body, values=[k for k, _ in inputgen.METHODS], index=0,
                                    width=sp(200), height=sp(30), bg=ui.BG_CARD,
                                    font=self.app._font(10))
        self.cmb_method.grid(row=1, column=1, sticky="ew", pady=sp(3))
        try:
            self.cmb_method.current([k for k, _ in inputgen.METHODS].index("B3LYP"))
        except ValueError:
            pass

        self._label(body, "comp.basis").grid(row=2, column=0, sticky="w", pady=sp(3))
        self.cmb_basis = ui.Select(body, values=[k for k, _ in inputgen.BASES], index=0,
                                   width=sp(200), height=sp(30), bg=ui.BG_CARD,
                                   font=self.app._font(10))
        self.cmb_basis.grid(row=2, column=1, sticky="ew", pady=sp(3))
        try:
            self.cmb_basis.current([k for k, _ in inputgen.BASES].index("6-31G(d)"))
        except ValueError:
            pass

        self._label(body, "comp.solvent").grid(row=3, column=0, sticky="w", pady=sp(3))
        solvent_box = tk.Frame(body, bg=ui.BG_CARD)
        solvent_box.grid(row=3, column=1, sticky="ew", pady=sp(3))
        solvent_box.columnconfigure(1, weight=1)
        self.cmb_solvent_model = ui.Select(
            solvent_box, values=self._solvent_model_labels(), index=0,
            width=sp(92), height=sp(30), bg=ui.BG_CARD,
            font=self.app._font(10), on_change=self._on_solvent_model_change)
        self.cmb_solvent_model.grid(row=0, column=0, sticky="w")
        self.cmb_solvent = ui.Select(
            solvent_box, values=self._solvent_labels(), index=0,
            width=sp(120), height=sp(30), bg=ui.BG_CARD,
            font=self.app._font(10), searchable=True,
            search_keys=[name + " " + key for key, name in inputgen.SOLVENTS],
            search_hint=self._t("ui.search"),
            search_empty=self._t("ui.no_match"))
        self.cmb_solvent.grid(row=0, column=1, sticky="ew", padx=(sp(6), 0))
        self.cmb_solvent.set_enabled(False)

        self._label(body, "comp.engine").grid(row=4, column=0, sticky="w", pady=sp(3))
        self.cmb_engine = ui.Select(body, values=self._engine_names(), index=0,
                                    width=sp(200), height=sp(30), bg=ui.BG_CARD,
                                    font=self.app._font(10), on_change=self.on_form_change)
        self.cmb_engine.grid(row=4, column=1, sticky="ew", pady=sp(3))
        try:
            self.cmb_engine.current(self.cmb_engine.values.index("pyscf"))
        except ValueError:
            self.cmb_engine.current(0)

        self.lbl_engine_hint = tk.Label(body, bg=ui.BG_CARD, fg=ui.FG_FAINT, anchor="w",
                                        justify="left", font=self.app._font(8),
                                        wraplength=sp(300))
        self.lbl_engine_hint.grid(row=5, column=0, columnspan=2, sticky="ew",
                                  pady=(sp(2), 0))
        # 小体系（nao 小）用 CPU 往往更快：单独一行灰字，跟着引擎走
        self.lbl_engine_tip = tk.Label(body, bg=ui.BG_CARD, fg=ui.FG_FAINT,
                                       anchor="w", justify="left",
                                       font=self.app._font(8), wraplength=sp(300),
                                       text="")
        self.lbl_engine_tip.grid(row=6, column=0, columnspan=2, sticky="ew")

        nums = tk.Frame(body, bg=ui.BG_CARD)
        nums.grid(row=7, column=0, columnspan=2, sticky="ew", pady=(sp(8), 0))
        self.lbl_maxsteps = self._label(nums, "comp.maxsteps")
        self.lbl_maxsteps.grid(row=0, column=0, sticky="w", padx=(0, sp(4)))
        self.var_maxsteps = tk.StringVar(value="50")
        self.ent_maxsteps = self.app._entry(nums, self.var_maxsteps, width=5)
        self.ent_maxsteps.grid(row=0, column=1, sticky="w", padx=(0, sp(12)))

        self._label(nums, "comp.nproc").grid(row=0, column=2, sticky="w", padx=(0, sp(4)))
        self.var_nproc = tk.StringVar(value="8")
        self.ent_nproc = self.app._entry(nums, self.var_nproc, width=4)
        self.ent_nproc.grid(row=0, column=3, sticky="w", padx=(0, sp(12)))

        self._label(nums, "comp.memory").grid(row=1, column=0, sticky="w",
                                              padx=(0, sp(4)), pady=(sp(6), 0))
        self.var_memory = tk.StringVar(value="8000")
        self.ent_memory = self.app._entry(nums, self.var_memory, width=7)
        self.ent_memory.grid(row=1, column=1, sticky="w", padx=(0, sp(12)),
                             pady=(sp(6), 0))

        self._label(nums, "comp.timeout").grid(row=1, column=2, sticky="w",
                                               padx=(0, sp(4)), pady=(sp(6), 0))
        self.var_timeout = tk.StringVar(value="86400")
        self.ent_timeout = self.app._entry(nums, self.var_timeout, width=7)
        self.ent_timeout.grid(row=1, column=3, sticky="w", padx=(0, sp(12)),
                              pady=(sp(6), 0))

        # ---- 电子态：电荷 / 多重度（开壳层必须显式给，别让后端猜）
        self.frm_state = tk.Frame(body, bg=ui.BG_CARD)
        self.frm_state.grid(row=8, column=0, columnspan=2, sticky="ew",
                            pady=(sp(8), 0))
        self.lbl_charge = self._label(self.frm_state, "comp.charge")
        self.lbl_charge.grid(row=0, column=0, sticky="w", padx=(0, sp(4)))
        self.var_charge = tk.StringVar(value="0")
        self.ent_charge = self.app._entry(self.frm_state, self.var_charge, width=5)
        self.ent_charge.grid(row=0, column=1, sticky="w", padx=(0, sp(12)))
        self.lbl_mult = self._label(self.frm_state, "comp.mult")
        self.lbl_mult.grid(row=0, column=2, sticky="w", padx=(0, sp(4)))
        self.var_mult = tk.StringVar(value="1")
        self.ent_mult = self.app._entry(self.frm_state, self.var_mult, width=5)
        self.ent_mult.grid(row=0, column=3, sticky="w")
        self.lbl_state_hint = self._label(self.frm_state, "comp.state_hint")
        self.lbl_state_hint.configure(fg=ui.FG_FAINT, font=self.app._font(8),
                                      wraplength=sp(300), justify="left")
        self.lbl_state_hint.grid(row=1, column=0, columnspan=4, sticky="ew",
                                 pady=(sp(2), 0))

        # ---- TD-DFT / UV-Vis 参数（只有任务类型选 td 时才显示）
        self.frm_td = tk.Frame(body, bg=ui.BG_CARD)
        self.frm_td.grid(row=9, column=0, columnspan=2, sticky="ew",
                         pady=(sp(8), 0))
        self.lbl_nstates = self._label(self.frm_td, "comp.nstates")
        self.lbl_nstates.grid(row=0, column=0, sticky="w", padx=(0, sp(4)))
        self.var_nstates = tk.StringVar(value=str(NSTATES_DEFAULT))
        self.ent_nstates = self.app._entry(self.frm_td, self.var_nstates, width=5)
        self.ent_nstates.grid(row=0, column=1, sticky="w")
        self.var_tda = tk.BooleanVar(value=False)
        self.chk_tda = self._check(self.frm_td, "comp.tda", self.var_tda,
                                   width=sp(250), height=sp(24))
        self.chk_tda.grid(row=1, column=0, columnspan=2, sticky="w",
                          pady=(sp(6), 0))
        self.lbl_tda_hint = self._label(self.frm_td, "comp.tda.hint")
        self.lbl_tda_hint.configure(fg=ui.FG_FAINT, font=self.app._font(8),
                                    wraplength=sp(280), justify="left")
        self.lbl_tda_hint.grid(row=2, column=0, columnspan=2, sticky="ew",
                               pady=(sp(2), 0))
        self.frm_td.grid_remove()

        # ---- 轨道 / 等值面参数（只有任务类型选 orb 时才显示）
        self.frm_orb = tk.Frame(body, bg=ui.BG_CARD)
        self.frm_orb.grid(row=10, column=0, columnspan=2, sticky="ew",
                          pady=(sp(8), 0))
        self.frm_orb.columnconfigure(1, weight=1)

        self.lbl_orb_mo = self._label(self.frm_orb, "comp.orb.mo")
        self.lbl_orb_mo.grid(row=0, column=0, sticky="w", padx=(0, sp(4)))
        self.cmb_orb_mo = ui.Select(self.frm_orb, values=self._orb_mo_labels(),
                                    index=0, width=sp(190), height=sp(30),
                                    bg=ui.BG_CARD, font=self.app._font(10),
                                    on_change=self._on_orb_mo_change)
        self.cmb_orb_mo.grid(row=0, column=1, sticky="ew")

        self.frm_orb_index = tk.Frame(self.frm_orb, bg=ui.BG_CARD)
        self.frm_orb_index.grid(row=1, column=0, columnspan=2, sticky="ew",
                                pady=(sp(6), 0))
        self.lbl_orb_index = self._label(self.frm_orb_index, "comp.orb.index")
        self.lbl_orb_index.grid(row=0, column=0, sticky="w", padx=(0, sp(4)))
        self.var_orb_index = tk.StringVar(value="1")
        self.ent_orb_index = self.app._entry(self.frm_orb_index, self.var_orb_index,
                                             width=5)
        self.ent_orb_index.grid(row=0, column=1, sticky="w")
        self.lbl_orb_index_hint = self._label(self.frm_orb_index,
                                              "comp.orb.index.hint")
        self.lbl_orb_index_hint.configure(fg=ui.FG_FAINT, font=self.app._font(8),
                                          wraplength=sp(280), justify="left")
        self.lbl_orb_index_hint.grid(row=1, column=0, columnspan=2, sticky="ew",
                                     pady=(sp(2), 0))
        self.frm_orb_index.grid_remove()

        self.lbl_orb_grid = self._label(self.frm_orb, "comp.orb.grid")
        self.lbl_orb_grid.grid(row=2, column=0, sticky="w", padx=(0, sp(4)),
                               pady=(sp(6), 0))
        self.cmb_orb_grid = ui.Select(self.frm_orb,
                                      values=[str(g) for g in ORB_GRID_CHOICES],
                                      index=0, width=sp(90), height=sp(30),
                                      bg=ui.BG_CARD, font=self.app._font(10))
        self.cmb_orb_grid.grid(row=2, column=1, sticky="w", pady=(sp(6), 0))

        self.lbl_orb_grid_hint = self._label(self.frm_orb, "comp.orb.grid.hint")
        self.lbl_orb_grid_hint.configure(fg=ui.FG_FAINT, font=self.app._font(8),
                                         wraplength=sp(280), justify="left")
        self.lbl_orb_grid_hint.grid(row=3, column=0, columnspan=2, sticky="ew",
                                    pady=(sp(2), 0))

        self.var_orb_density = tk.BooleanVar(value=False)
        self.chk_orb_density = self._check(self.frm_orb, "comp.orb.density",
                                           self.var_orb_density,
                                           width=sp(250), height=sp(24))
        self.chk_orb_density.grid(row=4, column=0, columnspan=2, sticky="w",
                                  pady=(sp(6), 0))
        self.frm_orb.grid_remove()

        # ---- 频率网格（只有 freq / opt+freq 才显示）
        self.frm_hess = tk.Frame(body, bg=ui.BG_CARD)
        self.frm_hess.grid(row=11, column=0, columnspan=2, sticky="ew",
                           pady=(sp(8), 0))
        self.frm_hess.columnconfigure(1, weight=1)
        self.lbl_hess = self._label(self.frm_hess, "comp.hess_grid")
        self.lbl_hess.grid(row=0, column=0, sticky="w", padx=(0, sp(4)))
        self.cmb_hess = ui.Select(self.frm_hess, values=self._hess_labels(), index=0,
                                  width=sp(190), height=sp(30), bg=ui.BG_CARD,
                                  font=self.app._font(10))
        self.cmb_hess.grid(row=0, column=1, sticky="ew")
        self.lbl_hess_hint = self._label(self.frm_hess, "comp.hess_grid.hint")
        self.lbl_hess_hint.configure(fg=ui.FG_FAINT, font=self.app._font(8),
                                     wraplength=sp(280), justify="left")
        self.lbl_hess_hint.grid(row=1, column=0, columnspan=2, sticky="ew",
                                pady=(sp(2), 0))
        self.var_hess_cache = tk.BooleanVar(value=False)
        self.chk_hess_cache = self._check(self.frm_hess, "comp.hess_cache",
                                          self.var_hess_cache,
                                          width=sp(250), height=sp(24))
        self.chk_hess_cache.grid(row=2, column=0, columnspan=2, sticky="w",
                                 pady=(sp(6), 0))
        self.lbl_hess_cache_hint = self._label(self.frm_hess, "comp.hess_cache.hint")
        self.lbl_hess_cache_hint.configure(fg=ui.FG_FAINT, font=self.app._font(8),
                                           wraplength=sp(280), justify="left")
        self.lbl_hess_cache_hint.grid(row=3, column=0, columnspan=2, sticky="ew",
                                      pady=(sp(2), 0))
        self.frm_hess.grid_remove()

        # ---- 红外强度（只有 freq / opt+freq 才显示；默认关，因为很慢）
        self.frm_ir = tk.Frame(body, bg=ui.BG_CARD)
        self.frm_ir.grid(row=12, column=0, columnspan=2, sticky="ew",
                         pady=(sp(8), 0))
        self.var_ir = tk.BooleanVar(value=False)
        self.chk_ir = self._check(self.frm_ir, "comp.ir", self.var_ir,
                                  width=sp(250), height=sp(24))
        self.chk_ir.grid(row=0, column=0, columnspan=2, sticky="w")
        self.lbl_ir_hint = self._label(self.frm_ir, "comp.ir.hint")
        self.lbl_ir_hint.configure(fg=ui.FG_FAINT, font=self.app._font(8),
                                   wraplength=sp(280), justify="left")
        self.lbl_ir_hint.grid(row=1, column=0, columnspan=2, sticky="ew",
                              pady=(sp(2), 0))
        self.frm_ir.grid_remove()

        # ---- 运行
        card, body = self._card("c_run", "panel.c_run")
        card.grid(row=row, column=0, sticky="ew", pady=(sp(10), 0))
        row += 1
        body.columnconfigure(0, weight=2)
        body.columnconfigure(1, weight=1)
        self.btn_start = self._button(body, "comp.start", command=self.on_start,
                                      kind="primary", width=sp(150), height=sp(32))
        self.btn_start.grid(row=0, column=0, sticky="ew", padx=(0, sp(6)))
        self.btn_cancel = self._button(body, "comp.cancel", command=self.on_cancel,
                                       kind="ghost", width=sp(88), height=sp(32))
        self.btn_cancel.grid(row=0, column=1, sticky="ew")
        self.btn_dir = self._button(body, "comp.open_dir", command=self.on_open_dir,
                                    width=sp(200), height=sp(28))
        self.btn_dir.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(sp(6), 0))

        self.progress = ui.Progress(body, height=sp(8), bg=ui.BG_CARD, width=sp(280))
        self.progress.grid(row=2, column=0, columnspan=2, sticky="ew", pady=(sp(10), 0))

        self.lbl_phase = tk.Label(body, bg=ui.BG_CARD, fg=ui.FG_DIM, anchor="w",
                                  justify="left", font=self.app._font(9),
                                  wraplength=sp(300))
        self.lbl_phase.grid(row=3, column=0, columnspan=2, sticky="ew", pady=(sp(4), 0))

        # ---- 日志
        card, body = self._card("c_log", "panel.c_log")
        card.grid(row=row, column=0, sticky="ew", pady=(sp(10), 0))
        row += 1
        box = tk.Frame(body, bg=ui.BG_CARD)
        box.pack(fill="both", expand=True)
        self.txt_log = self.app._text(box, height=7)
        self.txt_log.configure(state="disabled")
        sb = self.app._vscroll(box, self.txt_log)
        self.txt_log.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y", padx=(sp(4), 0))

        # ---- 结果
        card, body = self._card("c_result", "panel.c_result")
        card.grid(row=row, column=0, sticky="ew", pady=(sp(10), 0))
        row += 1
        top = tk.Frame(body, bg=ui.BG_CARD)
        top.pack(fill="x")
        self.lbl_energy = tk.Label(top, bg=ui.BG_CARD, fg=ui.FG_TEXT, anchor="w",
                                   font=self.app._font(17, True), text="—")
        self.lbl_energy.pack(side="left")
        self.lbl_unit = tk.Label(top, bg=ui.BG_CARD, fg=ui.FG_DIM, anchor="sw",
                                 font=self.app._font(9), text="Ha")
        self.lbl_unit.pack(side="left", padx=(sp(4), 0), pady=(0, sp(3)))
        self.lbl_energy_meta = tk.Label(body, bg=ui.BG_CARD, fg=ui.FG_FAINT, anchor="w",
                                        justify="left", font=self.app._font(8),
                                        wraplength=sp(300))
        self.lbl_energy_meta.pack(fill="x")
        self.lbl_state = tk.Label(body, bg=ui.BG_CARD, fg=ui.FG_DIM, anchor="w",
                                  justify="left", font=self.app._font(9),
                                  wraplength=sp(300))
        self.lbl_state.pack(fill="x", pady=(sp(2), 0))
        self.lbl_hint = tk.Label(body, bg=ui.BG_CARD, fg=ui.FG_FAINT, anchor="w",
                                 justify="left", font=self.app._font(8),
                                 wraplength=sp(300))
        self.lbl_hint.pack(fill="x")

        self._kv(body, (("converged", "comp.lbl.converged"),
                        ("scf", "comp.lbl.scf"),
                        ("steps", "comp.lbl.steps"),
                        ("imag", "comp.lbl.imag"),
                        ("wall", "comp.lbl.wall"),
                        ("job", "comp.lbl.job")))

        self.btn_report = self._button(body, "comp.export_report",
                                       command=self.on_export_report,
                                       width=sp(180), height=sp(28))
        self.btn_report.pack(anchor="w", pady=(sp(8), 0))

        # ---- 轨道等值面（orb 任务的结果；没有 cube 时整卡隐藏）
        card, body = self._card("c_orb", "panel.c_orb")
        card.grid(row=row, column=0, sticky="ew", pady=(sp(10), 0))
        row += 1
        self.card_orb = card
        self.frm_orb_table = tk.Frame(body, bg=ui.BG_CARD)
        self.frm_orb_table.pack(fill="x")

        act = tk.Frame(body, bg=ui.BG_CARD)
        act.pack(fill="x", pady=(sp(6), 0))
        self.btn_orb_all = self._button(act, "comp.orb.show_all",
                                        command=self.on_orb_show_all,
                                        width=sp(96), height=sp(26))
        self.btn_orb_all.pack(side="left")
        self.btn_orb_clear = self._button(act, "comp.orb.clear",
                                          command=self.on_orb_clear, kind="ghost",
                                          width=sp(72), height=sp(26))
        self.btn_orb_clear.pack(side="left", padx=(sp(6), 0))

        iso_row = tk.Frame(body, bg=ui.BG_CARD)
        iso_row.pack(fill="x", pady=(sp(6), 0))
        self.lbl_orb_iso = self._label(iso_row, "comp.orb.iso")
        self.lbl_orb_iso.pack(side="left", padx=(0, sp(4)))
        self.var_orb_iso = tk.StringVar(value="%.3f" % ORB_ISO_DEFAULT)
        self.spn_orb_iso = tk.Spinbox(
            iso_row, from_=ORB_ISO_RANGE[0], to=ORB_ISO_RANGE[1],
            increment=ORB_ISO_STEP, format="%.3f", width=7,
            textvariable=self.var_orb_iso, relief="flat", bd=0,
            bg=ui.BG_INPUT, fg=ui.FG_TEXT, buttonbackground=ui.BG_INPUT,
            insertbackground=ui.ACCENT, font=self.app._font(9),
            highlightthickness=1, highlightbackground=ui.BORDER,
            highlightcolor=ui.ACCENT)
        self.spn_orb_iso.pack(side="left")
        self.btn_orb_apply = self._button(iso_row, "comp.orb.apply",
                                          command=self.on_orb_apply,
                                          width=sp(64), height=sp(24))
        self.btn_orb_apply.pack(side="left", padx=(sp(6), 0))

        self.lbl_orb_stats = tk.Label(body, bg=ui.BG_CARD, fg=ui.FG_FAINT,
                                      anchor="w", justify="left",
                                      font=self.app._font(8),
                                      wraplength=sp(300), text="")
        self.lbl_orb_stats.pack(fill="x", pady=(sp(4), 0))
        self.card_orb.grid_remove()

        # ---- 激发态（TD-DFT / TDA）
        card, body = self._card("c_td", "panel.c_td")
        card.grid(row=row, column=0, sticky="ew", pady=(sp(10), 0))
        row += 1
        td_cols = ("index", "ev", "nm", "f")
        self.tree_td = ttk.Treeview(body, columns=td_cols, show="headings",
                                    selectmode="browse", height=6)
        for col, key in (("index", "comp.td.index"), ("ev", "comp.td.ev"),
                         ("nm", "comp.td.nm"), ("f", "comp.td.f")):
            self.tree_td.heading(col, text=self._t(key))
        self.tree_td.column("index", width=sp(38), anchor="e", stretch=False)
        self.tree_td.column("ev", width=sp(64), anchor="e", stretch=False)
        self.tree_td.column("nm", width=sp(64), anchor="e", stretch=False)
        self.tree_td.column("f", width=sp(86), anchor="e", stretch=True)
        self.tree_td.pack(fill="x")
        self.lbl_td = tk.Label(body, bg=ui.BG_CARD, fg=ui.FG_FAINT, anchor="w",
                               justify="left", font=self.app._font(9),
                               wraplength=sp(300), text="")
        self.lbl_td.pack(fill="x", pady=(sp(4), 0))

        # ---- 频率
        card, body = self._card("c_freq", "panel.c_freq")
        card.grid(row=row, column=0, sticky="ew", pady=(sp(10), 0))
        row += 1
        cols = ("idx", "val", "imag")
        self.tree_freq = ttk.Treeview(body, columns=cols, show="headings",
                                      selectmode="browse", height=6)
        for col, key in (("idx", "comp.freq.index"), ("val", "comp.freq.value"),
                         ("imag", "comp.freq.imag")):
            self.tree_freq.heading(col, text=self._t(key))
        self.tree_freq.column("idx", width=sp(38), anchor="e", stretch=False)
        self.tree_freq.column("val", width=sp(120), anchor="e", stretch=True)
        self.tree_freq.column("imag", width=sp(64), anchor="center", stretch=False)
        self.tree_freq.tag_configure("imag", foreground=ui.BAD_COLOR)
        self.tree_freq.tag_configure("ok", foreground=ui.FG_TEXT)
        self.tree_freq.pack(fill="x")
        self.tree_freq.bind("<<TreeviewSelect>>", self.on_freq_select)

        # 频率表下面：播放振动 + 幅度选择（只有结果带 modes.npz 才显示）
        self.frm_vib = tk.Frame(body, bg=ui.BG_CARD)
        self.frm_vib.pack(fill="x", pady=(sp(6), 0))
        self.btn_vib = self._button(self.frm_vib, "comp.vib.play",
                                    command=self.on_vib_play,
                                    width=sp(96), height=sp(26))
        self.btn_vib.pack(side="left")
        self.lbl_vib_amp = self._label(self.frm_vib, "comp.vib.amp")
        self.lbl_vib_amp.pack(side="left", padx=(sp(8), 0))
        self.cmb_vib_amp = ui.Select(
            self.frm_vib, values=self._vib_amp_labels(),
            index=VIB_AMP_DEFAULT, width=sp(82), height=sp(26),
            bg=ui.BG_CARD, font=self.app._font(9))
        self.cmb_vib_amp.pack(side="left", padx=(sp(4), 0))
        self.frm_vib.pack_forget()
        self.lbl_vib_hint = tk.Label(body, bg=ui.BG_CARD, fg=ui.FG_DIM,
                                     anchor="w", justify="left",
                                     wraplength=sp(300),
                                     font=self.app._font(8),
                                     text=self._t("comp.vib.hint"))
        self._labels.append((self.lbl_vib_hint, "comp.vib.hint"))
        self.lbl_vib_hint.pack(fill="x", pady=(sp(2), 0))
        self.lbl_vib_hint.pack_forget()

        self.lbl_freq = tk.Label(body, bg=ui.BG_CARD, fg=ui.FG_DIM, anchor="w",
                                 font=self.app._font(9), text="")
        self.lbl_freq.pack(fill="x", pady=(sp(4), 0))

        # ---- 红外谱图（只有带 ir_* 的频率结果才显示）
        card, body = self._card("c_ir", "panel.c_ir")
        card.grid(row=row, column=0, sticky="ew", pady=(sp(10), 0))
        row += 1
        self.card_ir = card
        self.cv_ir = tk.Canvas(body, bg=ui.BG_CARD, bd=0, highlightthickness=0,
                               width=sp(280), height=sp(IR_CANVAS_H))
        self.cv_ir.pack(fill="x")
        self.lbl_ir = tk.Label(body, bg=ui.BG_CARD, fg=ui.FG_FAINT, anchor="w",
                               justify="left", font=self.app._font(8),
                               wraplength=sp(300), text="")
        self.lbl_ir.pack(fill="x", pady=(sp(4), 0))
        self._ir_curve = None     # (x, y) 已算好的谱线；resize 只重画不重算
        self._ir_max = 0.0
        self._ir_after = None
        self.cv_ir.bind("<Configure>", self._on_ir_resize)
        self.card_ir.grid_remove()

        # ---- 热力学
        card, body = self._card("c_thermo", "panel.c_thermo")
        card.grid(row=row, column=0, sticky="ew", pady=(sp(10), 0))
        row += 1
        self._kv(body, (("zpe", "comp.thermo.zpe"),
                        ("e0", "comp.thermo.e0"),
                        ("h", "comp.thermo.h"),
                        ("g", "comp.thermo.g"),
                        ("s", "comp.thermo.s")))
        self.lbl_thermo = tk.Label(body, bg=ui.BG_CARD, fg=ui.FG_FAINT, anchor="w",
                                   font=self.app._font(8), text="")
        self.lbl_thermo.pack(fill="x", pady=(sp(2), 0))

        # ---- 几何 / 轨迹
        card, body = self._card("c_geom", "panel.c_geom")
        card.grid(row=row, column=0, sticky="ew", pady=(sp(10), 0))
        row += 1
        self.btn_final = self._button(body, "comp.load_final",
                                      command=self.on_load_final, width=sp(200),
                                      height=sp(28))
        self.btn_final.pack(fill="x")

        self.frm_traj = tk.Frame(body, bg=ui.BG_CARD)
        self.frm_traj.pack(fill="x", pady=(sp(8), 0))
        nav = tk.Frame(self.frm_traj, bg=ui.BG_CARD)
        nav.pack(fill="x")
        self.btn_prev = self._button(nav, "comp.prev", command=lambda: self.step_frame(-1),
                                     kind="ghost", width=sp(72), height=sp(26))
        self.btn_prev.pack(side="left")
        self.btn_next = self._button(nav, "comp.next", command=lambda: self.step_frame(1),
                                     kind="ghost", width=sp(72), height=sp(26))
        self.btn_next.pack(side="right")
        self.lbl_frame = tk.Label(nav, bg=ui.BG_CARD, fg=ui.FG_DIM, anchor="center",
                                  font=self.app._font(9), text="")
        self.lbl_frame.pack(side="left", fill="x", expand=True)

        self.scale_frame = tk.Scale(self.frm_traj, from_=0, to=0, orient="horizontal",
                                    showvalue=0, resolution=1,
                                    bg=ui.BG_CARD, fg=ui.FG_DIM,
                                    troughcolor=ui.BG_INPUT,
                                    activebackground=ui.ACCENT,
                                    highlightthickness=0, bd=0,
                                    sliderrelief="flat", sliderlength=sp(12),
                                    width=sp(6), command=self._on_slider)
        self.scale_frame.pack(fill="x", pady=(sp(4), 0))

        self._set_busy(False)
        self._set_traj_enabled(False)

    def _kv(self, body, rows):
        sp = self.app.sp
        grid = tk.Frame(body, bg=ui.BG_CARD)
        grid.pack(fill="x", pady=(sp(6), 0))
        for i, (key, tr_key) in enumerate(rows):
            k = self._label(grid, tr_key)
            k.grid(row=i, column=0, sticky="w", pady=sp(2))
            v = tk.Label(grid, bg=ui.BG_CARD, fg=ui.FG_TEXT, anchor="w",
                         justify="left", font=self.app._font(9),
                         wraplength=sp(250), text="—")
            v.grid(row=i, column=1, sticky="w", pady=sp(2))
            self.kv[key] = v
        grid.columnconfigure(1, weight=1)

    # ------------------------------------------------------------ 引擎
    def _engine_names(self):
        try:
            names = list(self._registry().engine_names())
        except Exception:
            names = []
        return names or ["mock"]

    def _registry(self):
        if self._registry_obj is None:
            from .engine import new_registry
            self._registry_obj = new_registry(_default_jobs_root())
        return self._registry_obj

    def _probe_health(self):
        if self._health_busy or self._health:
            return
        self._health_busy = True
        self.lbl_engine_hint.configure(text=self._t("comp.engine_checking"))

        def work():
            try:
                items = self._registry().describe_engines()
            except Exception as exc:  # noqa: BLE001
                items = [{"name": "?", "available": False, "detail": str(exc)}]
            self._q.put(("health", items))

        threading.Thread(target=work, name="molviz-health", daemon=True).start()

    def _refresh_engine_hint(self):
        name = self.cmb_engine.get()
        info = self._health.get(name)
        # PySCF 的 CPU/GPU 是同一个引擎里的两种后端，只有它值得提醒小体系别用 GPU
        self.lbl_engine_tip.configure(text=(self._t("comp.engine_small")
                                            if name == "pyscf" else ""))
        if info is None:
            self.lbl_engine_hint.configure(
                text=self._t("comp.engine_checking") if self._health_busy else "")
            return
        if info.get("available"):
            self.lbl_engine_hint.configure(text=self._t("comp.engine_ok", name=name),
                                           fg=ui.OK_COLOR)
        else:
            self.lbl_engine_hint.configure(
                text=self._t("comp.engine_bad", name=name,
                             detail=(info.get("detail") or "")[:160]),
                fg=ui.WARN_COLOR)

    def _task_kind(self):
        idx = self.cmb_task.current()
        if isinstance(idx, int) and 0 <= idx < len(TASK_CHOICES):
            return TASK_CHOICES[idx]
        return ""

    def on_form_change(self, _event=None):
        kind = self._task_kind()
        is_opt = kind in ("opt", "optfreq")
        for widget in (self.lbl_maxsteps, self.ent_maxsteps):
            if is_opt:
                widget.grid()
            else:
                widget.grid_remove()
        # td 只算垂直激发、不优化几何：maxsteps 上面已经藏起来，这里露出激发态参数
        if kind == "td":
            self.frm_td.grid()
        else:
            self.frm_td.grid_remove()
        # orb 的轨道/网格/密度参数只在 orb 任务下出现
        if kind == ORB_KIND:
            self.frm_orb.grid()
            self._on_orb_mo_change()
        else:
            self.frm_orb.grid_remove()
        # 频率网格 / 红外强度只在频率类任务下有意义（sp/opt/td/orb 后端也不会去算）
        if kind in ("freq", "optfreq"):
            self.frm_hess.grid()
            self.frm_ir.grid()
        else:
            self.frm_hess.grid_remove()
            self.frm_ir.grid_remove()
        self._refresh_engine_hint()

    def _on_orb_mo_change(self, _event=None):
        """只有「指定序号」才露出序号输入框。"""
        if self.cmb_orb_mo.current() == ORB_MO_CHOICES.index("index"):
            self.frm_orb_index.grid()
        else:
            self.frm_orb_index.grid_remove()

    # ------------------------------------------------------------ 表单 → 任务
    def _int_field(self, var, tr_key, low, high):
        raw = (var.get() or "").strip()
        try:
            value = int(float(raw))
        except (TypeError, ValueError, OverflowError):
            raise ValueError(self._t("comp.need_number", field=self._t(tr_key)))
        return max(low, min(high, value))

    def _range_field(self, var, tr_key, low, high):
        """和 _int_field 一样读整数，但越界直接报错，不静默夹断。"""
        raw = (var.get() or "").strip()
        try:
            value = int(float(raw))
        except (TypeError, ValueError, OverflowError):
            raise ValueError(self._t("comp.need_number", field=self._t(tr_key)))
        if value < low or value > high:
            raise ValueError(self._t("comp.need_range", field=self._t(tr_key),
                                     low=low, high=high, value=value))
        return value

    def _orb_mo_choice(self):
        idx = self.cmb_orb_mo.current()
        if isinstance(idx, int) and 0 <= idx < len(ORB_MO_CHOICES):
            return ORB_MO_CHOICES[idx]
        return "homo"

    def _orb_mo_tokens(self):
        """下拉选择 -> 后端要的 options.mo 列表；只做正整数校验，越界交给后端。"""
        choice = self._orb_mo_choice()
        if choice == "index":
            raw = (self.var_orb_index.get() or "").strip()
            if not raw.isdigit():
                raise ValueError(self._t("comp.need_number",
                                         field=self._t("comp.orb.index")))
            value = int(raw)
            if value < 1:
                raise ValueError(self._t("comp.need_number",
                                         field=self._t("comp.orb.index")))
            return [value]
        if choice == "both":
            return ["homo", "lumo"]
        return [choice]

    def _hess_grid_value(self):
        idx = self.cmb_hess.current()
        if not isinstance(idx, int) or not (0 <= idx < len(HESS_GRID_CHOICES)):
            idx = 0
        return HESS_GRID_VALUES[HESS_GRID_CHOICES[idx]]

    def _read_orb_iso(self):
        """读结果卡的等值面输入框：0.005～0.050，非法值直接报错。"""
        raw = (self.var_orb_iso.get() or "").strip()
        try:
            value = float(raw)
        except (TypeError, ValueError, OverflowError):
            raise ValueError(self._t("comp.orb.need_iso", value=raw))
        if not (ORB_ISO_RANGE[0] - 1e-9 <= value <= ORB_ISO_RANGE[1] + 1e-9):
            raise ValueError(self._t("comp.orb.need_iso", value=raw))
        return round(value, 4)

    # ------------------------------------------------------------ 电子态
    def _set_state_enabled(self, enabled):
        state = "normal" if enabled else "disabled"
        self.ent_charge.configure(state=state)
        self.ent_mult.configure(state=state)

    def sync_state_from_mol(self, mol=None):
        """把 mol 的 charge/mult 填进输入框；mol is None 时置默认值并禁用。"""
        if mol is None:
            self._state_mol = None
            self.var_charge.set("0")
            self.var_mult.set("1")
            self._set_state_enabled(False)
            return
        self._state_mol = mol
        try:
            charge = int(getattr(mol, "charge", 0) or 0)
        except (TypeError, ValueError):
            charge = 0
        try:
            mult = int(getattr(mol, "mult", 1) or 1)
        except (TypeError, ValueError):
            mult = 1
        self.var_charge.set(str(charge))
        self.var_mult.set(str(mult))
        self._set_state_enabled(True)

    def _state_int(self, var, bad_key):
        raw = (var.get() or "").strip()
        if not re.fullmatch(r"[+-]?[0-9]+", raw):
            raise ValueError(self._t(bad_key, value=raw))
        return int(raw)

    def _state_fields(self):
        """读并校验电荷/多重度；只用于本次任务，绝不写回 mol。"""
        mol = self.app.mol
        if mol is None:
            raise ValueError(self._t("comp.no_mol"))
        charge = self._state_int(self.var_charge, "comp.state.bad_charge")
        mult = self._state_int(self.var_mult, "comp.state.bad_mult")
        if mult < 1:
            raise ValueError(self._t("comp.state.bad_mult", value=mult))
        nuclear = sum(elements.znum(getattr(atom, "sym", "")) for atom in mol.atoms)
        nelec = nuclear - charge
        if nelec < 0:
            raise ValueError(self._t("comp.state.bad_electrons",
                                     charge=charge, nelec=nelec))
        unpaired = mult - 1
        if unpaired > nelec:
            raise ValueError(self._t("comp.state.too_many_unpaired", mult=mult,
                                     unpaired=unpaired, nelec=nelec))
        if (nelec - unpaired) % 2:
            raise ValueError(self._t("comp.state.bad_parity", charge=charge,
                                     mult=mult, nelec=nelec, unpaired=unpaired,
                                     rest=nelec - unpaired))
        return charge, mult

    def _build_task(self, job_id):
        from .engine import protocol as ep

        if self.app.mol is None or not self.app.mol.atoms:
            raise ValueError(self._t("comp.no_mol"))
        mol = self.app.mol
        kind = TASK_CHOICES[self.cmb_task.current()]
        job_type = "opt" if kind == "optfreq" else kind

        nproc = self._int_field(self.var_nproc, "comp.nproc", 1, 1024)
        memory = self._int_field(self.var_memory, "comp.memory", 100, 1 << 20)
        timeout = self._int_field(self.var_timeout, "comp.timeout", 1, 7 * 24 * 3600)

        options = {}
        if kind in ("opt", "optfreq"):
            options["maxsteps"] = self._int_field(self.var_maxsteps, "comp.maxsteps",
                                                  1, 1000)
        if kind == "optfreq":
            options["freq"] = True
        if kind in ("freq", "optfreq"):
            # 频率段 Hessian 网格：标准 4 / 快速 3；SCF 的网格仍由引擎默认决定
            options["hess_grid"] = self._hess_grid_value()
            if bool(self.var_hess_cache.get()):
                options["hess_cache_dir"] = HESS_CACHE_DIR
            # 后端契约：只有这两种任务读 options["ir"]；别的任务不带这个键
            options["ir"] = bool(self.var_ir.get())
        if kind == "td":
            # td 不优化几何，不带 maxsteps；溶剂沿用下面的 options["solvent"]
            low, high = NSTATES_RANGE
            options["nstates"] = self._range_field(self.var_nstates, "comp.nstates",
                                                   low, high)
            options["tda"] = bool(self.chk_tda.get())
        if kind == ORB_KIND:
            # 后端契约：mo 是列表（1 起算的序号，或 "homo"/"lumo"），grid 是立方格点数
            options["mo"] = self._orb_mo_tokens()
            options["grid"] = int(self.cmb_orb_grid.get() or ORB_GRID_DEFAULT)
            options["density"] = bool(self.chk_orb_density.get())
        key = self._solvent_key()
        model_key = self._solvent_model_key()
        if key and model_key:
            eps = None
            info = solvent.lookup(key)
            if info:
                eps = info.get("eps")
            # 后端契约：PCM 家族统一写 "PCM"；SMD 单独写 "SMD"。
            block = {"model": "SMD" if model_key == "SMD" else "PCM",
                     "solvent": key}
            # SMD 的介电常数应来自 PySCF 的 MNSOL 描述符表；不要用 Gaussian
            # 溶剂表里的 eps 覆盖它，否则两套模型的参数会串。
            if eps and model_key != "SMD":
                block["eps"] = eps
            options["solvent"] = block
        options.update(self.extra_options or {})

        atoms = [{"symbol": a.sym, "xyz": [float(a.xyz[0]), float(a.xyz[1]),
                                           float(a.xyz[2])]} for a in mol.atoms]
        charge, mult = self._state_fields()
        spec = ep.MoleculeSpec(atoms=atoms, charge=charge, mult=mult,
                               title=mol.title or "",
                               source_file=mol.path or "")
        task = ep.Task.build(
            engine=self.cmb_engine.get() or "mock",
            job_type=job_type,
            method=self.cmb_method.get(),
            basis=self.cmb_basis.get(),
            molecule=spec,
            resources=ep.Resources(nproc=nproc, memory_mb=memory, timeout_s=float(timeout)),
            options=options,
            origin=ep.Origin(kind="gui", path=mol.path or "", note="MolViz 计算页"),
            task_id=job_id,
            meta={"kind": kind},
        )
        task.check()
        return task

    # ------------------------------------------------------------ 运行
    def on_start(self):
        if self._running:
            self._set_phase(self._t("comp.busy"))
            return
        if self._shutdown_active():
            # 关窗握手中：不再接新作业，免得等待期内又冒出一个提交
            self._set_phase(close_text(
                self.app.lang, "close.waiting",
                seconds=_seconds_text((self._shutdown or {}).get("seconds") or
                                      CLOSE_TIMEOUT_MS / 1000.0)))
            return
        from .engine import protocol as ep

        job_id = ep.new_job_id("gui")
        try:
            task = self._build_task(job_id)
        except ValueError as exc:
            messagebox.showinfo(self.app.tr("dialog.error"), str(exc))
            return
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror(self.app.tr("dialog.error"),
                                 self._t("comp.start_failed", error=exc))
            return

        self._clear_frames()
        self._job_id = job_id
        # 新作业重新拥有取消/关窗状态：上一个作业迟到的 cancel_ack/错误不能
        # 带进来，否则关窗握手会以为已经请求过取消，跳过对本次作业的取消。
        self._cancelling = False
        self._cancel_ack = False
        self._cancel_error_text = ""
        self._cancel_thread = None
        self._shutdown = None
        self._engine = task.engine
        self._job_dir = os.path.join(_default_jobs_root(), job_id)
        self._result = None
        self.app.clear_orbitals(redraw=False)   # 新作业提交，旧等值面作废
        self._orb_last = []
        self._orb_gen += 1                      # 作废还在后台跑的提取
        self._orb_busy = False
        self.res = None
        self._log_text = ""
        self._final_path = ""
        self._traj_path = ""
        self._set_log("")
        self._render_empty(keep_log=True)
        self._running = True
        self._set_busy(True)
        self.progress.set(0.0, ui.ACCENT)
        self._set_phase(self._t("comp.submitted", job=job_id, engine=task.engine))
        self.app.set_status(self._t("comp.submitted", job=job_id, engine=task.engine))

        threading.Thread(target=self._work, args=(task,), name="molviz-gui-job",
                         daemon=True).start()
        self._start_polling()
        self._start_log_timer()

    def _work(self, task):
        try:
            res = self._registry().submit(task, wait=True,
                                          on_progress=lambda ev: self._q.put(("progress", ev)))
            self._q.put(("done", res))
        except Exception as exc:  # noqa: BLE001
            self._q.put(("error", exc))

    # ------------------------------------------------------ 取消 / 关窗握手
    def on_cancel(self):
        """点「取消」：只置位 + 禁按钮 + 起 daemon 线程，主线程立即返回。

        registry.cancel 会调 engine.cancel，真实引擎（高斯/PySCF）可能在里面
        等秒级（gaussian.py:429 / pyscf.py:199），放主线程会把界面卡住，所以
        一律丢到后台线程，结果用 _q 回到主线程（P1-4）。连点忽略，同一作业
        只发一次 cancel；返回 True 表示这次真的发起了请求。
        """
        if not self._running or not self._job_id:
            return False
        if self._cancelling or self._cancel_pending():
            return False
        job_id = self._job_id
        self._cancelling = True
        self._cancel_ack = False
        self._cancel_error_text = ""
        self.btn_cancel.set_enabled(False)
        self._set_phase(self._t("comp.cancel_requested"))
        self.app.set_status(self._t("comp.cancel_requested"), fg=ui.WARN_COLOR)
        self._cancel_thread = threading.Thread(
            target=self._cancel_worker, args=(job_id,),
            name="molviz-gui-cancel", daemon=True)
        self._cancel_thread.start()
        return True

    def _cancel_pending(self):
        thread = self._cancel_thread
        return thread is not None and thread.is_alive()

    def _cancel_worker(self, job_id):
        """后台线程：只调一次 registry.cancel，成功/异常都必须投回主线程。"""
        try:
            self._registry().cancel(job_id)
        except Exception as exc:  # noqa: BLE001
            self._q.put(("cancel_error", (job_id, exc)))
        else:
            self._q.put(("cancel_ack", job_id))

    def _on_cancel_ack(self, job_id):
        """取消请求已被注册表接受——注意这只是「请求已发出」，不是「已取消」。"""
        self._cancel_thread = None
        if job_id != self._job_id:
            return
        if not self._running:
            # 作业已经收尾：这是迟到的 ack，只清线程，别把 _cancel_ack 留给
            # 下一个作业（否则下次关窗会跳过取消请求，白等到超时）。
            return
        self._cancel_ack = True
        self._set_phase(self._t("comp.cancel_requested"))

    def _on_cancel_error(self, job_id, exc):
        self._cancel_thread = None
        if job_id != self._job_id or not self._running:
            # 同上：收尾后的迟到错误不写进状态，免得污染下一次作业的阶段行。
            return
        self._cancelling = False
        self._cancel_ack = False
        self._cancel_error_text = str(exc)
        self.btn_cancel.set_enabled(True)
        self._set_phase(str(exc))
        self.app.set_status(str(exc), fg=ui.BAD_COLOR)

    def is_busy(self):
        """关窗路径用：还有作业在跑（含正在收尾）就返回 True。"""
        return bool(self._running)

    def begin_shutdown(self, timeout_ms=CLOSE_TIMEOUT_MS):
        """关窗握手：请求取消并开始计时；不 join、不 wait、不销毁窗口。

        返回 True 表示确实有作业要等，False 表示本来就空闲。重复调用复用同一
        个期限，不会让等待时间越拖越长。
        """
        if not self.is_busy():
            self._shutdown = {"done": True, "message": "",
                              "timed_out": False, "deadline": 0.0}
            return False
        state = self._shutdown
        if state is None or state.get("done"):
            seconds = max(0.0, float(timeout_ms) / 1000.0)
            state = {"deadline": time.monotonic() + seconds,
                     "seconds": seconds, "done": False,
                     "message": "", "timed_out": False}
            self._shutdown = state
        if not self._cancelling and not self._cancel_ack:
            self.on_cancel()
        self.app.set_status(close_text(self.app.lang, "close.waiting",
                                       seconds=_seconds_text(state["seconds"])),
                            fg=ui.WARN_COLOR)
        return True

    def shutdown_done(self):
        """轮询用：返回 (是否结束, 结果文案)，不阻塞、不碰线程。

        结束条件是「作业真的收尾了」（_work 把 done/error 投回来、_running 归
        False）或「等到期限」。到期只代表没等到，文案必须是「取消未确认」。
        """
        state = self._shutdown
        if state is None or state.get("done"):
            return True, (state or {}).get("message", "") or ""
        if not self._running:
            message = self._shutdown_message()
            state["done"] = True
            state["message"] = message
            return True, message
        if time.monotonic() >= float(state.get("deadline") or 0.0):
            message = close_text(self.app.lang, "close.timeout",
                                 seconds=_seconds_text(state.get("seconds") or
                                                       CLOSE_TIMEOUT_MS / 1000.0))
            state["done"] = True
            state["timed_out"] = True
            state["message"] = message
            return True, message
        return False, ""

    def _shutdown_message(self):
        state = getattr(self.res, "state", "") or ""
        if state == "cancelled":
            return close_text(self.app.lang, "close.cancelled")
        if state:
            return close_text(self.app.lang, "close.finished", state=state)
        return close_text(self.app.lang, "close.failed")

    def _shutdown_active(self):
        state = self._shutdown
        return state is not None and not state.get("done")

    def note_shutdown(self, message):
        """窗口销毁前把握手结果写进日志/阶段栏，留下可追的证据。"""
        if not message:
            return ""
        try:
            stamp = time.strftime("%H:%M:%S")
            self._set_log((self._log_text + "\n[" + stamp + "] " + message).strip())
            self._set_phase(message)
        except Exception:  # noqa: BLE001
            pass
        return message

    def on_export_report(self):
        """把当前结果导出成单文件 HTML。

        几何必须来自本次作业的终态；终态缺失/不可读时导出不含结构图的诊断报告，
        绝不回退到当前视图——那会把另一个分子的几何拼进这次计算的结果里。
        """
        if self.res is None:
            messagebox.showinfo(self.app.tr("dialog.error"),
                                self._t("comp.report_no_result"))
            return

        mol = None
        geometry_note = None
        final = self._final_path
        if final and os.path.isfile(final):
            try:
                mol = parsers.read(final)
            except Exception as exc:  # noqa: BLE001
                geometry_note = ("终态几何文件存在但读不了：%s\n%s"
                                 % (final, exc))
        else:
            geometry_note = ("本次作业没有可用的终态几何文件：%s"
                             % (final or "结果里没有 geometry.final"))

        base = os.path.splitext(os.path.basename(getattr(mol, "path", "") or "molviz"))[0]
        folder = self._job_dir if os.path.isdir(self._job_dir) else os.getcwd()
        path = filedialog.asksaveasfilename(
            parent=self.root,
            title=self._t("comp.export_report"),
            initialdir=folder,
            initialfile=base + "_report.html",
            defaultextension=".html",
            filetypes=(("HTML", "*.html"), ("All files", "*.*")),
        )
        if not path:
            return
        try:
            from . import report
            out = report.write_report(mol, path, self.res,
                                      title=(getattr(mol, "title", "") or None),
                                      allow_missing_geometry=True,
                                      geometry_note=geometry_note)
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror(self.app.tr("dialog.error"), str(exc))
            return
        self.app.set_status(self._t("comp.report_done", path=out))

    def on_open_dir(self):
        path = self._job_dir or _default_jobs_root()
        if not os.path.isdir(path):
            messagebox.showinfo(self.app.tr("dialog.error"),
                                self._t("comp.jobdir_failed", path=path))
            return
        try:
            os.startfile(path)          # Windows：资源管理器
        except AttributeError:
            import webbrowser
            webbrowser.open("file://" + path.replace("\\", "/"))
        except OSError as exc:
            messagebox.showerror(self.app.tr("dialog.error"), str(exc))

    def _set_busy(self, busy):
        self.btn_start.command = None if busy else self.on_start
        self.btn_start.set_enabled(not busy)
        self.btn_cancel.command = self.on_cancel
        self.btn_cancel.set_enabled(bool(busy))
        self.btn_dir.command = self.on_open_dir
        self.btn_dir.set_enabled(True)

    def _set_phase(self, text):
        self.lbl_phase.configure(text=text)

    # ------------------------------------------------------------ 轮询
    def _start_polling(self):
        if self._poll_after is None:
            self._poll_after = self.root.after(POLL_MS, self._poll_queue)

    def _poll_queue(self):
        self._poll_after = None
        while True:
            try:
                kind, payload = self._q.get_nowait()
            except queue.Empty:
                break
            if kind == "progress":
                self._apply_progress(payload)
            elif kind == "health":
                self._health = {item.get("name"): item for item in payload}
                self._health_busy = False
                self._refresh_engine_hint()
            elif kind == "cancel_ack":
                self._on_cancel_ack(payload)
            elif kind == "cancel_error":
                self._on_cancel_error(*payload)
            elif kind == "done":
                self._finish(payload)
            elif kind == "error":
                self._finish_error(payload)
        if self._running or not self._q.empty():
            self._poll_after = self.root.after(POLL_MS, self._poll_queue)

    def _apply_progress(self, ev):
        fraction = getattr(ev, "fraction", -1.0)
        phase = getattr(ev, "phase", "") or ""
        message = getattr(ev, "message", "") or ""
        step = getattr(ev, "step", 0) or 0
        if fraction is not None and fraction >= 0:
            self.progress.set(fraction, ui.ACCENT)
        # 取消请求发出后 / 取消失败后，阶段行留给握手状态：进度事件不许把它
        # 覆盖成「进度 xx%」，否则界面会把「已请求取消」抹掉，看起来像没在取消。
        if self._cancelling or self._cancel_error_text:
            return
        if fraction is not None and fraction >= 0:
            text = self._t("comp.progress", phase=self._phase_text(phase),
                           percent="%d%%" % int(round(fraction * 100)))
        else:
            text = self._phase_text(phase) or self._t("comp.progress_unknown")
        if step:
            text += " · " + self._t("comp.step", step=step)
        if message:
            text += " · " + message
        self._set_phase(text)

    def _phase_text(self, phase):
        if phase in ("prepare", "run", "finalize"):
            return self._t("comp.phase." + phase)
        return ""

    def _start_log_timer(self):
        if self._log_after is None:
            self._log_after = self.root.after(LOG_MS, self._tick)

    def _tick(self):
        self._log_after = None
        self._refresh_log()
        if self._running and self._job_id:
            try:
                status = self._registry().status(self._job_id)
                self._apply_status(status)
            except Exception:  # noqa: BLE001
                pass
            self._log_after = self.root.after(LOG_MS, self._tick)

    def _apply_status(self, status):
        if not self._running:
            return
        fraction = getattr(status, "progress", -1.0)
        if fraction is not None and fraction >= 0 and fraction < 1.0:
            self.progress.set(fraction, ui.ACCENT)
        # 取消请求/取消失败后，阶段行归握手状态所有；后台状态轮询不能把
        # “已请求取消”或错误文案改回普通进度（P1-4 测试 T3）。
        if self._cancelling or self._cancel_error_text:
            return
        phase = getattr(status, "phase", "") or ""
        message = getattr(status, "message", "") or ""
        if self.progress.get() >= 0:
            text = self._t("comp.progress", phase=self._phase_text(phase) or
                           self._t("comp.state.running"),
                           percent="%d%%" % int(round(max(0.0, fraction) * 100)))
        else:
            text = self._phase_text(phase) or message
        if message and message not in text:
            text += " · " + message
        self._set_phase(text)

    # ------------------------------------------------------------ 收尾
    def _finish(self, res):
        self._running = False
        self._cancelling = False
        self._cancel_ack = False
        self._cancel_error_text = ""
        self._cancel_thread = None
        self._set_busy(False)
        self.res = res
        self._result = res
        self._refresh_log(final=True)
        frac = 1.0 if getattr(res, "state", "") in ("done", "failed", "cancelled") else 0.0
        color = ui.OK_COLOR if getattr(res, "ok", False) else ui.BAD_COLOR
        self.progress.set(frac, color)
        self._show_result(res)
        self._set_phase(self._state_line(res))
        self.app.set_status(self._state_line(res))

    def _finish_error(self, exc):
        self._running = False
        self._cancelling = False
        self._cancel_ack = False
        self._cancel_error_text = ""
        self._cancel_thread = None
        self._set_busy(False)
        self._refresh_log(final=True)
        self.progress.set(0.0, ui.BAD_COLOR)
        self._set_phase(self._t("comp.start_failed", error=exc))
        # 关窗握手中异常是预期分支：别弹模态框（会在销毁窗口时抢事件循环），
        # 由 _poll_close 把握手结果写进日志/状态栏。
        if not self._shutdown_active():
            messagebox.showerror(self.app.tr("dialog.error"), str(exc))

    def _state_line(self, res):
        state = getattr(res, "state", "")
        if state == "cancelled":
            return self._t("comp.cancelled")
        if state == "done":
            return self._t("comp.done")
        err = getattr(res, "error", None)
        if err is not None and getattr(err, "code", "") == "E_NOCONV":
            return self._t("comp.noconv")
        message = getattr(err, "message", "") if err is not None else ""
        return self._t("comp.failed", message=message or self._t("comp.state.failed"))

    # ------------------------------------------------------------ 结果渲染
    def clear_for_draft(self):
        """清除上一次作业的展示，保留作业目录和正在运行的任务。"""
        self._orb_gen += 1
        self._orb_busy = False
        if self._running:
            return
        self._result = self.res = None
        self._log_text = self._final_path = self._traj_path = ""
        self._job_dir = self._job_id = ""
        self._set_log("")
        self._render_empty()

    def _render_empty(self, keep_log=False):
        self.lbl_energy.configure(text="—", fg=ui.FG_TEXT)
        self.lbl_energy_meta.configure(text="")
        self.lbl_state.configure(text=self._t("comp.no_result"), fg=ui.FG_FAINT)
        self.lbl_hint.configure(text="")
        for key in self.kv:
            self.kv[key].configure(text=self._t("comp.na"))
        self._fill_freq([], [])
        self._fill_thermo({})
        self._fill_td({})
        self._fill_ir({})
        self._fill_orb_cubes([])
        self._orb_last = []
        self.btn_final.command = None
        self.btn_final.set_enabled(False)
        self.btn_report.set_enabled(False)
        self._set_traj_enabled(False)
        if not keep_log:
            self.progress.set(-1.0)
            self._set_phase("")

    def _show_result(self, res):
        err = getattr(res, "error", None)
        state = getattr(res, "state", "")
        ok = bool(getattr(res, "ok", False))

        energy = getattr(res, "energy", None)
        if energy is None:
            self.lbl_energy.configure(text="—", fg=ui.FG_DIM)
        else:
            self.lbl_energy.configure(text="%.10f" % float(energy), fg=ui.FG_TEXT)
        label = getattr(res, "energy_label", "") or ""
        engine = getattr(res, "engine", "") or ""
        self.lbl_energy_meta.configure(text=" ".join(x for x in (engine, label) if x))
        self.lbl_unit.configure(text=(getattr(res, "energy_unit", "") or "hartree")
                                .replace("hartree", "Ha"))

        state_text = self._state_line(res)
        color = ui.OK_COLOR if ok else (ui.WARN_COLOR if getattr(err, "code", "") == "E_NOCONV"
                                        else ui.BAD_COLOR)
        if state == "cancelled":
            color = ui.FG_DIM
        self.lbl_state.configure(text=state_text, fg=color)

        extra = getattr(res, "extra", {}) or {}
        if not isinstance(extra, dict):
            extra = {}
        warns = []
        raw_warn = extra.get("warnings")
        if isinstance(raw_warn, (list, tuple)):
            warns = [str(w).strip() for w in raw_warn if str(w).strip()]

        parts = []
        if err is not None:
            tr = self.app.tr
            code = getattr(err, "code", "") or ""
            try:
                from .engine import protocol as ep
                hint = ep.error_hint(code) or ""
                label_code = ep.error_label(code) or code
            except Exception:  # noqa: BLE001
                hint, label_code = "", code
            if label_code and label_code != code:
                parts.append(self._t("comp.hint.code_label", code=code,
                                     label=label_code))
            else:
                parts.append(self._t("comp.hint.code", code=code))
            if hint:
                parts.append(self._t("comp.error_hint", hint=hint))
        # 引擎警告（例如「TD-DFT 溶剂化失败，已按气相计算」）也要让用户看见
        parts.extend(warns)
        self.lbl_hint.configure(text=" · ".join(parts),
                                fg=ui.WARN_COLOR if warns else ui.FG_FAINT)

        conv = getattr(res, "converged", None)
        self.kv["converged"].configure(
            text=self._t("comp.yes") if conv is True else
            (self._t("comp.no") if conv is False else self._t("comp.na")))
        cycles = extra.get("scf_cycles", extra.get("cycles"))
        self.kv["scf"].configure(text="—" if cycles is None else str(cycles))
        steps = getattr(res, "opt_steps", 0) or 0
        self.kv["steps"].configure(text=str(steps) if steps else self._t("comp.na"))
        imag = list(getattr(res, "imaginary", []) or [])
        self.kv["imag"].configure(text=str(len(imag)))
        timing = getattr(res, "timing", None)
        wall = getattr(timing, "wall_s", None) if timing is not None else None
        self.kv["wall"].configure(text="—" if wall is None else "%.2f s" % float(wall))
        self.kv["job"].configure(text=getattr(res, "job_id", "") or "—")

        freqs = list(getattr(res, "frequencies", []) or [])
        self._fill_freq(freqs, imag, extra.get("modes_path"), result=res)
        self._fill_thermo(getattr(res, "thermo", {}) or {})
        self._fill_td(extra)
        self._fill_ir(extra)
        self._fill_orb_cubes(self._orb_cubes_from_extra(extra))

        root = self._job_dir
        geometry = getattr(res, "geometry", {}) or {}
        final = _norm_rel(root, geometry.get("final"))
        if self._playback is not None:
            # 同一作业 ID 下，根目录的兼容视图可能已换成下一代。
            final = self._playback.final_path
        traj = _norm_rel(root, geometry.get("trajectory"))
        self._final_path = final
        has_final = bool(final) and os.path.isfile(final)
        self.btn_final.command = (lambda: self.on_load_final()) if has_final else None
        self.btn_final.set_enabled(has_final)
        # 结果在就能导出；终态几何缺失时报告会明确标注并省略结构图。
        self.btn_report.set_enabled(self.res is not None)
        if traj and os.path.isfile(traj):
            if traj != self._traj_path or not self._frames:
                self._prepare_frames(traj)
            self._traj_path = traj
        else:
            self._clear_frames()
            self._traj_path = ""
            self._set_traj_enabled(False)

    # ------------------------------------------------------------ 轨道等值面
    def _orb_cubes_from_extra(self, extra):
        """把 result.extra["cubes"] 规整成结果卡的行数据；只保留真实存在的文件。"""
        raw = extra.get("cubes") if isinstance(extra, dict) else None
        if not isinstance(raw, (list, tuple)):
            return []
        out = []
        for item in raw:
            if not isinstance(item, dict):
                continue
            path = _norm_rel(self._job_dir, item.get("path"))
            if not path or not os.path.isfile(path):
                continue
            idx = item.get("index")
            if isinstance(idx, bool) or not isinstance(idx, int):
                idx = None
            try:
                energy = float(item.get("mo_energy_ha"))
            except (TypeError, ValueError):
                energy = None
            try:
                size = os.path.getsize(path)
            except OSError:
                size = 0
            label = str(item.get("label") or os.path.basename(path))
            out.append({"path": path, "label": label, "index": idx,
                        "energy": energy, "size": size,
                        "kind": str(item.get("kind") or "")})
        return out

    def _clear_orb_table(self):
        for widget in self._orb_rows:
            try:
                widget.destroy()
            except tk.TclError:
                pass
        self._orb_rows = []

    def _fill_orb_cubes(self, cubes):
        """重建结果卡里的 cube 表：序号 / 标签 / 能量 / 大小 / 显示按钮。"""
        self._orb_cubes = list(cubes or [])
        self._clear_orb_table()
        if not self._orb_cubes:
            self.card_orb.grid_remove()
            self.lbl_orb_stats.configure(text="")
            return
        self.card_orb.grid()
        frm = self.frm_orb_table
        frm.columnconfigure(1, weight=1)
        heads = ("comp.orb.head.index", "comp.orb.head.label",
                 "comp.orb.head.energy", "comp.orb.head.size")
        for col, key in enumerate(heads):
            lbl = tk.Label(frm, bg=ui.BG_CARD, fg=ui.FG_FAINT, anchor="w",
                           font=self.app._font(8), text=self._t(key))
            lbl.grid(row=0, column=col, sticky="w",
                     padx=(0, self.app.sp(8)))
            self._orb_rows.append(lbl)
        shown = {row.get("path") for row in self._orb_last}
        for i, cube in enumerate(self._orb_cubes, start=1):
            fg = ui.ACCENT if cube["path"] in shown else ui.FG_TEXT
            num = "—" if cube["index"] is None else str(cube["index"])
            energy = ("%.5f" % cube["energy"]) if cube["energy"] is not None else "—"
            cells = ((num, "e"), (cube["label"], "w"), (energy, "e"),
                     (_fmt_bytes(cube["size"]), "e"))
            for col, (text, anchor) in enumerate(cells):
                lbl = tk.Label(frm, bg=ui.BG_CARD, fg=fg, anchor=anchor,
                               justify="left", font=self.app._font(8),
                               text=text)
                lbl.grid(row=i, column=col, sticky="we",
                         padx=(0, self.app.sp(8)), pady=(self.app.sp(2), 0))
                self._orb_rows.append(lbl)
            btn = ui.Button(frm, text=self._t("comp.orb.show"),
                            command=(lambda p=cube["path"], l=cube["label"]:
                                     self.on_orb_show(p, l)),
                            width=self.app.sp(52), height=self.app.sp(24),
                            kind="ghost",
                            font=self.app._font(8))
            btn.grid(row=i, column=4, sticky="e",
                     pady=(self.app.sp(2), 0))
            self._orb_rows.append(btn)

    def on_orb_show(self, path, label):
        self._orb_show([(path, label)])

    def on_orb_show_all(self):
        if not self._orb_cubes:
            self.app.set_status(self._t("comp.orb.empty"))
            return
        self._orb_show([(c["path"], c["label"]) for c in self._orb_cubes])

    def on_orb_clear(self):
        self._orb_last = []
        self.lbl_orb_stats.configure(text="")
        self.app.clear_orbitals()
        self._fill_orb_cubes(self._orb_cubes)
        self.app.set_status(self._t("comp.orb.none"))

    def on_orb_apply(self):
        """改了等值面数值后按当前显示的 cube 重新提取。"""
        if not self._orb_last:
            self.app.set_status(self._t("comp.orb.none"))
            return
        self._orb_show([(row["path"], row["label"]) for row in self._orb_last])

    def _orb_show(self, pairs):
        try:
            iso = self._read_orb_iso()
        except ValueError as exc:
            self.app.set_status(str(exc), fg=ui.BAD_COLOR)
            return
        self._orb_iso = iso
        wanted = []
        for path, label in pairs:
            path = _norm_rel(self._job_dir, path)
            if not path or not os.path.isfile(path):
                self.app.set_status(self._t("comp.orb.missing",
                                            path=str(path) or "?"),
                                    fg=ui.BAD_COLOR)
                return
            try:
                mtime = os.path.getmtime(path)
            except OSError:
                mtime = 0.0
            wanted.append({"path": path, "label": str(label),
                           "key": (path, round(mtime, 6), iso)})
        if not wanted:
            return
        self._orb_last = [{"path": w["path"], "label": w["label"],
                           "key": w["key"]} for w in wanted]
        done = []
        todo = []
        for row in wanted:
            entry = self._orb_cache.get(row["key"])
            if entry is not None:
                self.orb_cache_hits += 1
                done.append((row["key"], entry))
            else:
                self.orb_cache_misses += 1
                todo.append((row["key"], row["path"]))
        self._orb_gen += 1
        gen = self._orb_gen
        if not todo:
            self._apply_orb_payload(gen, [], done, None)
            return
        self._orb_busy = True
        self.app.set_status(self._t("comp.orb.extracting"))
        threading.Thread(target=self._orb_work, args=(todo, done, iso, gen),
                         name="molviz-orb", daemon=True).start()
        if self._orb_after is not None:
            try:
                self.root.after_cancel(self._orb_after)
            except Exception:  # noqa: BLE001
                pass
        self._orb_after = self.root.after(ORB_POLL_MS, self._orb_poll)

    def _orb_work(self, todo, done, iso, gen):
        """后台线程：读 cube、按 iso 提取正负相，**不碰任何 Tk 控件**。"""
        payload = []
        error = ""
        for key, path in todo:
            try:
                cube = orbital.read_cube(path)
                started = time.perf_counter()
                pos, neg = orbital.both_phases(cube, iso=iso)
                cost_ms = (time.perf_counter() - started) * 1000.0
                meshes = orbital.phase_layers((pos, neg), ORB_OPACITY)
                payload.append({"key": key, "meshes": meshes,
                                "stats": [orbital.stats(pos),
                                          orbital.stats(neg)],
                                "grid": [int(n) for n in cube.values.shape],
                                "ms": cost_ms})
            except Exception as exc:  # noqa: BLE001
                if not error:
                    error = "%s: %s" % (type(exc).__name__, exc)
        self._orb_q.put(("orb", gen, payload, done, error))

    def _orb_poll(self):
        self._orb_after = None
        msg = None
        while True:
            try:
                msg = self._orb_q.get_nowait()
            except queue.Empty:
                break
        if msg is not None:
            self._apply_orb_payload(*msg[1:])
        if self._orb_busy and self._orb_after is None:
            self._orb_after = self.root.after(ORB_POLL_MS, self._orb_poll)

    def _apply_orb_payload(self, gen, payload, done, error):
        if gen != self._orb_gen:      # 用户已经点了别的轨道，这批结果作废
            return
        self._orb_busy = False
        if error:
            # 提取失败：只报错误，画布上原来的等值面保持不动（不闪成空白）
            self.app.set_status(self._t("comp.orb.failed", error=error),
                                fg=ui.BAD_COLOR)
            return
        cache = {}
        for key, entry in done:
            cache[key] = entry
            self._orb_cache[key] = entry
        for entry in payload:
            cache[entry["key"]] = entry
            self._orb_cache[entry["key"]] = entry
        # 缓存只留最近 24 份（每份最多 8 个 cube 的网格），防止换 iso 换轨道时越攒越多
        while len(self._orb_cache) > 24:
            self._orb_cache.pop(next(iter(self._orb_cache)))
        meshes = []
        verts = 0
        faces = 0
        cost_ms = 0.0
        grids = set()
        labels = []
        for row in self._orb_last:
            entry = cache.get(row.get("key"))
            if entry is None:
                continue
            meshes.extend(entry["meshes"])
            for stat in entry["stats"]:
                verts += int(stat.get("n_vertices", 0) or 0)
                faces += int(stat.get("n_faces", 0) or 0)
            cost_ms += float(entry.get("ms") or 0.0)
            grid = entry.get("grid") or []
            if grid:
                grids.add("×".join(str(int(n)) for n in grid))
            labels.append(row["label"])
        if not meshes:
            self.app.set_status(self._t("comp.orb.none"))
            return
        label = " + ".join(dict.fromkeys(labels))
        self.app.show_orbitals(meshes, label=label)
        self.app.set_status(self._t("comp.orb.status", label=label,
                                    iso=self._orb_iso))
        self.lbl_orb_stats.configure(text=self._t(
            "comp.orb.stats", grid="/".join(sorted(grids)), verts=verts,
            faces=faces, ms="%.0f" % cost_ms))
        self._fill_orb_cubes(self._orb_cubes)   # 刷新「显示中」高亮

    def _fill_freq(self, freqs, imag, modes_path=None, *, result=None):
        tree = self.tree_freq
        if getattr(self.app, "vibration_active", lambda: False)():
            try:
                self.app.stop_vibration()
            except Exception:  # noqa: BLE001
                pass
        self._vib_modes = None
        self._vib_row = None
        self._playback = None
        self._hide_vib()
        tree.delete(*tree.get_children())
        marked = imaginary_indices(freqs, imag)
        for i, value in enumerate(freqs, 1):
            is_imag = i in marked
            tree.insert("", "end", values=(i, "%10.2f" % float(value),
                                           self._t("comp.yes") if is_imag else ""),
                        tags=("imag" if is_imag else "ok",))
        if freqs:
            self.lbl_freq.configure(text=self._t("comp.freq.count", n=len(imag)),
                                    fg=ui.WARN_COLOR if imag else ui.FG_DIM)
        else:
            self.lbl_freq.configure(text=self._t("comp.freq.empty"), fg=ui.FG_FAINT)
        if freqs and modes_path:
            try:
                self._playback = load_playback(self._job_dir, result or self.res,
                                               modes_path, freqs)
            except Exception:  # unreadable, stale or unverified artifact; keep frequency rows
                self.lbl_vib_hint.configure(text=self._t("comp.vib.unverified"), fg=ui.WARN_COLOR)
                self.lbl_vib_hint.pack(fill="x", pady=(self.app.sp(2), 0), before=self.lbl_freq)
            else:
                self._vib_modes = self._playback.modes
                self._show_passing_vib_hint()
                self._show_vib()
        self._sync_vib_button()

    def _show_passing_vib_hint(self):
        key = ("comp.vib.legacy_unverified"
               if getattr(self._playback, "integrity", None) == "legacy_unverified"
               else "comp.vib.hint")
        self.lbl_vib_hint.configure(text=self._t(key), fg=ui.FG_DIM)

    def _vib_amp_labels(self):
        return ["%.2f Å" % v for v in VIB_AMP_VALUES]

    def _vib_amp(self):
        try:
            return float(self.cmb_vib_amp.get().split()[0])
        except (AttributeError, ValueError, IndexError):
            return VIB_AMP_VALUES[VIB_AMP_DEFAULT]

    def _show_vib(self):
        sp = self.app.sp
        self.frm_vib.pack(fill="x", pady=(sp(6), 0), before=self.lbl_freq)
        self.lbl_vib_hint.pack(fill="x", pady=(sp(2), 0), before=self.lbl_freq)

    def _hide_vib(self):
        self.frm_vib.pack_forget()
        self.lbl_vib_hint.pack_forget()

    def _sync_vib_button(self):
        active = bool(getattr(self.app, "vibration_active", lambda: False)())
        key = "comp.vib.stop" if active else "comp.vib.play"
        try:
            self.btn_vib.configure_text(self._t(key))
        except Exception:  # noqa: BLE001
            pass

    def on_freq_select(self, _event=None):
        if getattr(self.app, "vibration_active", lambda: False)():
            chosen = self.tree_freq.selection()
            # 播放中重新触发同一行（例如程序化 selection_set 的延迟事件）不算切换，
            # 只有真的换了另一行才停，否则动画刚启动就被自己的事件停掉。
            if chosen and chosen[0] == self._vib_row:
                return
            self._vib_row = None
            try:
                self.app.stop_vibration()
            except Exception:  # noqa: BLE001
                pass
        self._sync_vib_button()

    def on_vib_play(self):
        if getattr(self.app, "vibration_active", lambda: False)():
            self._vib_row = None
            self.app.stop_vibration()
            self._sync_vib_button()
            return
        if self._vib_modes is None:
            self.app.set_status(self._t("comp.vib.none"), fg=ui.FG_FAINT)
            self._hide_vib()
            return
        tree = self.tree_freq
        children = tree.get_children()
        if not children:
            return
        chosen = tree.selection()
        iid = chosen[0] if chosen else children[0]
        try:
            idx = int(tree.item(iid, "values")[0]) - 1
            freq = float(tree.item(iid, "values")[1])
        except (IndexError, TypeError, ValueError):
            return
        if idx < 0 or idx >= len(self._vib_modes):
            return
        if not chosen:
            tree.selection_set(iid)
            tree.see(iid)
        if self._playback is None or not self._playback.matches(self.app.mol):
            key = ("comp.vib.need_final" if self._playback and self._playback.final_path
                   else "comp.vib.need_input")
            self.app.set_status(self._t(key), fg=ui.WARN_COLOR)
            self.lbl_vib_hint.configure(text=self._t(key), fg=ui.WARN_COLOR)
            return
        self._show_passing_vib_hint()
        _freq, disp = self._vib_modes.mode(idx)
        ok = self.app.start_vibration(
            disp, amplitude=self._vib_amp(),
            label="%.2f cm⁻¹" % freq)
        self._vib_row = iid if ok else None
        self._sync_vib_button()
        if not ok:
            self._hide_vib()

    def _set_td_head(self, suffix=""):
        """卡片标题后面挂「· TD-DFT · 共 5 态」，没有数据时恢复成纯标题。"""
        head = self.app.card_heads.get("c_td")
        if head is None:
            return
        base = self._t("panel.c_td")
        head.configure(text=(base + " · " + suffix) if suffix else base)

    def _fill_td(self, extra):
        """把 res.extra 里的 td_method / excitations 填成 # eV nm f 表。"""
        tree = self.tree_td
        tree.delete(*tree.get_children())
        items = []
        if isinstance(extra, dict):
            raw = extra.get("excitations")
            if isinstance(raw, (list, tuple)):
                items = [item for item in raw if isinstance(item, dict)]
        rows = 0
        for pos, item in enumerate(items, 1):
            try:
                ev = float(item.get("ev"))
                nm = float(item.get("nm"))
            except (TypeError, ValueError):
                continue
            try:
                f_text = "%.6f" % float(item.get("f"))
            except (TypeError, ValueError):
                f_text = self._t("comp.na")
            index = item.get("index")
            if not isinstance(index, int) or isinstance(index, bool) or index < 1:
                index = pos
            tree.insert("", "end",
                        values=(index, "%.3f" % ev, "%.1f" % nm, f_text))
            rows += 1
        method = str(extra.get("td_method") or "") if isinstance(extra, dict) else ""
        if rows:
            bits = [x for x in (method, self._t("comp.td.count", n=rows)) if x]
            self._set_td_head(" · ".join(bits))
            self.lbl_td.configure(text="", fg=ui.FG_FAINT)
        else:
            self._set_td_head("")
            self.lbl_td.configure(text=self._t("comp.td.empty"), fg=ui.FG_FAINT)

    def _fill_thermo(self, thermo):
        if not isinstance(thermo, dict):
            thermo = {}

        def pick(*names):
            for name in names:
                value = thermo.get(name)
                if value is None:
                    continue
                try:
                    return float(value)
                except (TypeError, ValueError):
                    return value
            return None

        zpe = pick("zpe_hartree", "zpe")
        e0 = pick("e_zpve", "e0", "e_zero")
        h = pick("h_298", "h", "enthalpy")
        g = pick("g_298", "g", "e_free", "free_energy")
        s = pick("s_cal_mol_k", "s", "entropy")

        # P0-4：热化学数字可能是诊断值。有效时正常显示；无效时保留数字，
        # 但把原因写在卡片底部并用警告色，避免被当成可引用的 G。
        valid = thermo.get("valid")
        reason = str(thermo.get("thermo_reason") or "").strip()
        if valid is False:
            if not reason:
                reason = self._t("comp.thermo.no_reason")
            note = self._t("comp.thermo.diagnostic", reason=reason)
            note_fg, value_fg = ui.WARN_COLOR, ui.FG_FAINT
        elif valid is True:
            if thermo.get("soft_mode"):
                lowest = thermo.get("soft_mode_lowest")
                try:
                    lowest_text = "%.2f" % float(lowest)
                except (TypeError, ValueError):
                    lowest_text = "?"
                note = self._t("comp.thermo.soft", mode=lowest_text)
                note_fg, value_fg = ui.WARN_COLOR, ui.FG_TEXT
            else:
                note = self._t("comp.thermo.valid")
                note_fg, value_fg = ui.OK_COLOR, ui.FG_TEXT
        else:
            note = "" if thermo else self._t("comp.thermo.empty")
            note_fg, value_fg = ui.FG_FAINT, ui.FG_TEXT

        for key, value, unit in (("zpe", zpe, "Ha"), ("e0", e0, "Ha"),
                                 ("h", h, "Ha"), ("g", g, "Ha"),
                                 ("s", s, "cal/(mol·K)")):
            if value is None:
                text = self._t("comp.na")
            elif isinstance(value, float):
                text = "%.6f %s" % (value, unit) if key != "s" else "%.3f %s" % (value, unit)
            else:
                text = str(value)
            self.kv[key].configure(text=text, fg=value_fg)
        self.lbl_thermo.configure(text=note, fg=note_fg)

    # ------------------------------------------------------------ 红外谱图
    def _clear_ir(self):
        """没有强度数据：清空画布并整卡隐藏，不留一张空图。"""
        self._ir_curve = None
        self._ir_max = 0.0
        self.cv_ir.delete("all")
        self.lbl_ir.configure(text="")
        self.card_ir.grid_remove()

    def _fill_ir(self, extra):
        """把 extra 里的 ir_frequencies / ir_intensities 画成谱图。

        字段缺失、长度不一致、全是零强度都按「没有数据」处理——mock 引擎和
        旧版结果里根本没有这些键，不能崩。展宽参数与 report.py 的 _ir_block 相同。
        """
        freqs = _float_list(extra.get("ir_frequencies")) if isinstance(extra, dict) else []
        ints = _float_list(extra.get("ir_intensities")) if isinstance(extra, dict) else []
        # 频率与强度按下标一一对应：长度对不上就整组作废，宁可不画也不许错位
        if not freqs or len(freqs) != len(ints):
            self._clear_ir()
            return
        count = len(freqs)
        curve = None
        # 至少要有一根正强度才值得画；全 0 说明这次没有可比的强度
        if any(value > 0 for value in ints):
            try:
                curve = spectra.stick_spectrum(freqs, ints, xmin=IR_XMIN,
                                               xmax=IR_XMAX, step=IR_STEP,
                                               width=IR_WIDTH, kind="lorentzian")
            except (ValueError, TypeError):
                curve = None
        if curve is None:
            self._clear_ir()
            return
        x, y = curve
        top = float(max(y)) if len(y) else 0.0
        if not (top > 0.0):
            self._clear_ir()
            return
        self._ir_curve = (x, y)
        self._ir_max = top
        method = str(extra.get("ir_method") or "").strip() or self._t("comp.na")
        self.lbl_ir.configure(text=self._t("comp.ir.meta", method=method, n=count))
        self.card_ir.grid()
        self._draw_ir()

    def _on_ir_resize(self, _event=None):
        """窗口/侧栏宽度变化：防抖后重画，谱线本身不重算。"""
        if self._ir_curve is None:
            return
        if self._ir_after is not None:
            try:
                self.root.after_cancel(self._ir_after)
            except tk.TclError:
                pass
        self._ir_after = self.root.after(IR_REDRAW_MS, self._redraw_ir)

    def _redraw_ir(self):
        self._ir_after = None
        self._draw_ir()

    def _draw_ir(self):
        """按画布当前尺寸把缓存好的 (x, y) 映射成像素。

        横轴按红外惯例反过来：左边 4000、右边 400；纵轴 0..max(y)，
        顶部留 IR_HEAD_ROOM 的余量，最高的峰不会贴到边框。
        """
        cv = self.cv_ir
        cv.delete("all")
        curve = self._ir_curve
        if not curve:
            return
        width = cv.winfo_width()
        height = cv.winfo_height()
        if width <= 1 or height <= 1:      # 还没布局好，等 <Configure>
            return
        sp = self.app.sp
        pad_l, pad_r = sp(30), sp(14)
        pad_t, pad_b = sp(18), sp(18)
        plot_w = width - pad_l - pad_r
        plot_h = height - pad_t - pad_b
        if plot_w < sp(24) or plot_h < sp(24):
            return
        base = pad_t + plot_h
        top = self._ir_max * (1.0 + IR_HEAD_ROOM)
        span = float(IR_XMAX - IR_XMIN)

        # 坐标轴
        cv.create_line(pad_l, pad_t, pad_l, base, fill=ui.BORDER)
        cv.create_line(pad_l, base, pad_l + plot_w, base, fill=ui.BORDER)
        for value in IR_TICKS:
            if value < IR_XMIN or value > IR_XMAX:
                continue
            px = pad_l + (IR_XMAX - value) / span * plot_w
            cv.create_line(px, base, px, base - sp(3), fill=ui.FG_FAINT)
            # 两端的刻度文字夹回画布内，免得被裁掉半个数字
            tx = max(pad_l + sp(8), min(px, width - sp(8)))
            cv.create_text(tx, base + sp(3), text=str(value), anchor="n",
                           fill=ui.FG_FAINT, font=self.app._font(7))
        cv.create_text(pad_l - sp(4), pad_t, text="%.1f" % self._ir_max,
                       anchor="e", fill=ui.FG_FAINT, font=self.app._font(7))
        cv.create_text(pad_l - sp(4), base, text="0", anchor="e",
                       fill=ui.FG_FAINT, font=self.app._font(7))
        cv.create_text(pad_l + plot_w, sp(4), text=self._t("comp.ir.axis"),
                       anchor="ne", fill=ui.FG_FAINT, font=self.app._font(7))

        # 曲线：x 升序 -> 反向映射，点序从右往左，create_line 照画不误
        pts = []
        for xv, yv in zip(curve[0], curve[1]):
            fx = (IR_XMAX - float(xv)) / span
            if fx < 0.0 or fx > 1.0:
                continue
            pts.append(pad_l + fx * plot_w)
            pts.append(base - (float(yv) / top) * plot_h)
        if len(pts) >= 4:
            cv.create_line(*pts, fill=ui.ACCENT, width=1.5)

    # ------------------------------------------------------------ 几何 / 轨迹
    def _load_mol(self, path):
        """把 xyz 读进画布：复用 App 的显示链路，不动「生成输入」面板。"""
        app = self.app
        mol = parsers.read(path)
        if not app._confirm_unsaved():
            return False
        app.stop_vibration(redraw=False, quiet=True)
        # 作业终态和临时轨迹不是编辑文件。修改后走“另存为”，不直接写回产物。
        mol.path = None
        app.mol = mol
        app._edit_stack_ready()
        app._update_title()
        app.hidden = set()
        app.selection = []
        app.clear_orbitals(redraw=False)   # 手动载入几何/换分子，旧的等值面不对应了
        app.hbonds = mol.hbonds()
        app.cam.fit(mol)
        app.fill_tree()
        app.show_info()
        app.redraw()
        return True

    def on_load_final(self):
        path = self._final_path
        if not path or not os.path.isfile(path):
            return
        try:
            if not self._load_mol(path):
                return
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror(self.app.tr("dialog.error"), str(exc))
            return
        self.app.set_status(self._t("comp.loaded_final", job=self._job_id))

    def _prepare_frames(self, path):
        self._clear_frames()
        try:
            with open(path, "r", encoding="utf-8", errors="replace") as fh:
                text = fh.read(MAX_FRAME_BYTES)
        except OSError:
            self._set_traj_enabled(False)
            return
        frames = split_xyz_frames(text)
        if len(frames) > MAX_FRAMES:
            stride = max(1, len(frames) // MAX_FRAMES)
            frames = frames[::stride]
            if frames and frames[-1] != split_xyz_frames(text)[-1]:
                frames.append(split_xyz_frames(text)[-1])
        self._frames = frames
        try:
            self._frame_dir = tempfile.mkdtemp(prefix="molviz_frames_")
        except OSError:
            self._frame_dir = ""
        if not frames or not self._frame_dir:
            self._set_traj_enabled(False)
            return
        self._frame_idx = len(frames) - 1
        self._syncing = True
        try:
            self.scale_frame.configure(from_=0, to=len(frames) - 1)
            self.scale_frame.set(self._frame_idx)
        finally:
            self._syncing = False
        self._set_traj_enabled(True)
        self._update_frame_label()

    def _clear_frames(self):
        self._frames = []
        self._frame_idx = 0
        if self._frame_dir and os.path.isdir(self._frame_dir):
            shutil.rmtree(self._frame_dir, ignore_errors=True)
        self._frame_dir = ""

    def _set_traj_enabled(self, on):
        state = "normal" if on else "disabled"
        try:
            self.scale_frame.configure(state=state)
        except tk.TclError:
            pass
        self.btn_prev.command = lambda: self.step_frame(-1)
        self.btn_next.command = lambda: self.step_frame(1)
        self.btn_prev.set_enabled(on)
        self.btn_next.set_enabled(on)
        if not on:
            self.lbl_frame.configure(text="")

    def _update_frame_label(self):
        if not self._frames:
            self.lbl_frame.configure(text="")
            return
        self.lbl_frame.configure(text=self._t("comp.frame", i=self._frame_idx + 1,
                                              n=len(self._frames)))

    def _on_slider(self, value):
        if self._syncing or not self._frames:
            return
        try:
            idx = int(float(value))
        except (TypeError, ValueError):
            return
        self._show_frame(idx)

    def step_frame(self, delta):
        if not self._frames:
            return
        self._show_frame(max(0, min(len(self._frames) - 1, self._frame_idx + delta)))

    def _show_frame(self, idx):
        if not self._frames or not self._frame_dir:
            return
        idx = max(0, min(len(self._frames) - 1, idx))
        path = os.path.join(self._frame_dir, "frame_%04d.xyz" % idx)
        if not os.path.isfile(path):
            try:
                with open(path, "w", encoding="utf-8", newline="\n") as fh:
                    fh.write(self._frames[idx])
            except OSError as exc:
                self._set_phase(str(exc))
                return
        try:
            if not self._load_mol(path):
                return
            self._frame_idx = idx
        except Exception as exc:  # noqa: BLE001
            self._set_phase(str(exc))
            return
        finally:
            self._syncing = True
            try:
                self.scale_frame.set(self._frame_idx)
            finally:
                self._syncing = False
            self._update_frame_label()
        self.app.set_status(self._t("comp.loaded_frame", i=idx + 1, n=len(self._frames)))

    # ------------------------------------------------------------ 日志
    def _log_file(self):
        root = self._job_dir
        if not root or not os.path.isdir(root):
            return ""
        preferred = os.path.join(root, "run", "logs", "pyscf_console.log")
        if os.path.isfile(preferred):
            return preferred
        best, best_m = "", -1.0
        for base, _dirs, files in os.walk(root):
            for name in files:
                if not name.lower().endswith((".log", ".out")):
                    continue
                path = os.path.join(base, name)
                try:
                    m = os.path.getmtime(path)
                except OSError:
                    continue
                if m > best_m:
                    best, best_m = path, m
        return best

    def _tail(self, path, n=LOG_TAIL):
        try:
            size = os.path.getsize(path)
            with open(path, "rb") as fh:
                if size > 65536:
                    fh.seek(size - 65536)
                data = fh.read()
        except OSError:
            return ""
        text = data.decode("utf-8", "replace")
        return "\n".join(text.splitlines()[-n:])

    def _refresh_log(self, final=False):
        if not self._job_dir:
            return
        path = self._log_file()
        text = self._tail(path) if path else ""
        if not text and not final:
            text = ""
        if text:
            self._set_log(text)
        elif not self._log_text:
            self._set_log(self._t("comp.log.empty"))

    def _set_log(self, text):
        if text == self._log_text:
            return
        self._log_text = text
        widget = self.txt_log
        widget.configure(state="normal")
        widget.delete("1.0", "end")
        widget.insert("1.0", text)
        widget.see("end")
        widget.configure(state="disabled")

    # ------------------------------------------------------------ 生命周期
    def on_show(self):
        self._probe_health()
        if self.app.mol is None:
            self.sync_state_from_mol(None)
            return
        # 只在换分子时复位；切回标签页不能抹掉用户刚输入的电荷/多重度
        if self.app.mol is not self._state_mol:
            self.sync_state_from_mol(self.app.mol)
        if self.cmb_solvent.current() == 0:
            self._sync_solvent_from_mol()

    def _sync_solvent_from_mol(self):
        """默认溶剂：从当前分子 route 里解析，解析不出来就是无溶剂。"""
        route = getattr(self.app.mol, "route", "") or ""
        info = None
        try:
            info = solvent.parse_scrf(route)
        except Exception:  # noqa: BLE001
            info = None
        if not info:
            return
        model_key = info.get("model") or ""
        models = [k for k, _zh, _en in inputgen.SOLVENT_MODELS]
        try:
            self.cmb_solvent_model.current(models.index(model_key))
        except ValueError:
            self.cmb_solvent_model.current(0)
        key = info.get("solvent") or ""
        keys = [k for k, _ in inputgen.SOLVENTS]
        lowered = {k.lower(): i for i, k in enumerate(keys)}
        idx = lowered.get(str(key).lower())
        if idx is not None:
            self.cmb_solvent.current(idx)
        self.cmb_solvent.set_enabled(bool(self._solvent_model_key()))

    def destroy(self):
        for attr in ("_poll_after", "_log_after", "_orb_after", "_ir_after"):
            job = getattr(self, attr, None)
            if job is not None:
                try:
                    self.root.after_cancel(job)
                except tk.TclError:
                    pass
                setattr(self, attr, None)
        self._clear_frames()
        super().destroy()
