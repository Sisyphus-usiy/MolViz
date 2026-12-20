# -*- coding: utf-8 -*-
"""MolViz 主窗口。

界面全部用自绘控件（molviz.ui），不再用 ttk 的立体边框控件；
进程声明 per-monitor DPI 感知，避免 Windows 缩放把窗口拉糊。
"""

import base64
import os
import queue
import sys
import threading
import time

import numpy as np
import tkinter as tk
from tkinter import filedialog, font as tkfont, messagebox, ttk

from . import bonds as bonds_mod
from . import clean as clean_mod
from . import config as config_mod
from . import edit as edit_mod
from . import elements, fragments, gout, i18n, inputgen, parsers, raster, render, solvent, ui
from . import vibplay
from . import uff, uff_preview, valence
from .ai_panel import AIPanel
from .camera import Camera
from .structure import Molecule
from .compute_panel import (CLOSE_POLL_MS, CLOSE_TIMEOUT_MS, ComputePanel,
                            _seconds_text, close_text)
from .compute_panel import _default_jobs_root
from .edit_ui import EditPanel
from .jobs_panel import JobsPanel
from .scan_panel import ScanPanel

BG_CANVAS = "#101217"


def _hex(rgb):
    return "#%02x%02x%02x" % (rgb[0], rgb[1], rgb[2])


def angle_deg(mol, i, j, k):
    """i-j-k 键角（度）；有重合原子时返回 None。"""
    pi = np.asarray(mol.atoms[i].xyz, dtype=float)
    pj = np.asarray(mol.atoms[j].xyz, dtype=float)
    pk = np.asarray(mol.atoms[k].xyz, dtype=float)
    u = pi - pj
    v = pk - pj
    nu = float(np.linalg.norm(u))
    nv = float(np.linalg.norm(v))
    if nu < 1e-9 or nv < 1e-9:
        return None
    c = float(np.dot(u, v) / (nu * nv))
    return float(np.degrees(np.arccos(max(-1.0, min(1.0, c)))))


def dihedral_deg(mol, i, j, k, l):
    """i-j-k-l 二面角（度，atan2 有符号，范围 -180..180）；退化时返回 None。"""
    p0 = np.asarray(mol.atoms[i].xyz, dtype=float)
    p1 = np.asarray(mol.atoms[j].xyz, dtype=float)
    p2 = np.asarray(mol.atoms[k].xyz, dtype=float)
    p3 = np.asarray(mol.atoms[l].xyz, dtype=float)
    b0 = p0 - p1
    b1 = p2 - p1
    b2 = p3 - p2
    n1 = np.cross(b0, b1)
    n2 = np.cross(b1, b2)
    if (float(np.linalg.norm(n1)) < 1e-9 or float(np.linalg.norm(n2)) < 1e-9
            or float(np.linalg.norm(b1)) < 1e-9):
        return None
    b1n = b1 / float(np.linalg.norm(b1))
    m1 = np.cross(n1, b1n)
    x = float(np.dot(n1, n2))
    y = float(np.dot(m1, n2))
    return float(np.degrees(np.arctan2(y, x)))


def selection_measure(mol, selection):
    """选中 2/3/4 个原子时的几何量：返回 (kind, value, idxs) 或 None。"""
    if mol is None:
        return None
    n = mol.n_atoms()
    sel = [int(i) for i in selection if 0 <= int(i) < n]
    if len(sel) == 2:
        return ("distance", float(mol.distance(sel[0], sel[1])), sel)
    if len(sel) == 3:
        val = angle_deg(mol, *sel)
        return None if val is None else ("angle", float(val), sel)
    if len(sel) == 4:
        val = dihedral_deg(mol, *sel)
        return None if val is None else ("dihedral", float(val), sel)
    return None


class App:
    def __init__(self, root, path=None, selftest=False):
        self.root = root
        self.selftest = selftest
        self.tr = i18n.Translator("zh")
        self.lang = "zh"
        self.mol = None
        self.cam = Camera()
        self.style = render.STYLE_BALL
        self.label_mode = render.LABEL_NONE   # none / elem / index / both
        self.selection = []
        self.hidden = set()           # 仅显示层隐藏的原子序号（不进分子/文件）
        self.hbonds = []
        self._meta = None
        self._sel_box = None          # 空白处拖拽框选的临时状态
        self._drag = None
        self._dragged = False
        self._ops = []
        self._photo = None
        self._smooth_job = None
        self._smooth_gen = 0          # 每次重画 +1，后台算完的旧结果直接丢掉
        self._smooth_poll = None
        self._smooth_q = queue.Queue()
        self._redraw_job = None
        self._syncing_tree = False
        self.card_heads = {}
        self.res_info = None
        self.res_path = None
        # 计算页「显示」按钮塞进来的轨道等值面（render.build 的 meshes 参数）
        self.orbital_meshes = []
        self.orbital_label = ""

        # 关窗握手（P1-4）：运行中的作业先请求取消，等它收尾或到期限再销毁。
        # 主线程只轮询 Tk after，不 join 线程、不 sleep、不 root.update()。
        self._closing = False
        self._close_deadline = None
        self._close_after = None
        self.close_timeout_ms = CLOSE_TIMEOUT_MS

        # 振动动画：_vib_mol 是显示用的副本，_vib_frames 是预先算好的 24 帧
        self._vib_mol = None
        self._vib_frames = None
        self._vib_index = 0
        self._vib_job = None
        self._vib_fps = 25

        # ---- 编辑（第 6 页）：撤销栈 / 脏标记 / 拖动 / 待放置
        self._uff_generation = 0
        self._uff_pending = None
        self._uff_preview_dialog = None
        self._edit_on = False         # 顶栏「编辑」开关
        self._edit_stack = None       # 当前分子的撤销栈（EditStack）
        self._edit_snap = None        # 打开/写回时的结构快照，用来判脏
        self._edit_place = False      # 「加原子」是否在等画布点击
        self._edit_drag = None        # 正在拖动的原子信息
        self._edit_ctx = None         # 手工管理的撤销上下文（一次拖动一条）
        self._edit_sym = "C"          # 当前元素

        try:
            self.dpi = max(1.0, root.winfo_fpixels("1i") / 96.0)
        except Exception:
            self.dpi = 1.0

        self.font_family = self._pick_font()
        self._setup_style()
        self._build_ui()
        self._build_menu()
        self._bind_events()
        self.refresh_texts()

        if path:
            self.open(path, quiet=True)
        else:
            self.set_status(self.tr("status.empty"))

        if selftest:
            self.root.update_idletasks()
            self.redraw()
            self.root.update()

    # ------------------------------------------------------------ 尺寸/外观
    def sp(self, v):
        """按屏幕 DPI 缩放一个逻辑像素值。"""
        return int(round(v * self.dpi))

    def _pick_font(self):
        try:
            fams = set(tkfont.families(self.root))
        except Exception:
            fams = set()
        for name in ("Microsoft YaHei UI", "Microsoft YaHei", "SimHei",
                     "PingFang SC", "Noto Sans CJK SC", "Segoe UI"):
            if name in fams:
                return name
        return "TkDefaultFont"

    def _font(self, size=10, bold=False):
        fam = self.font_family
        return (fam, size, "bold") if bold else (fam, size)

    def _setup_style(self):
        st = ttk.Style(self.root)
        try:
            st.theme_use("clam")
        except tk.TclError:
            pass
        ff = self.font_family
        st.configure(".", background=ui.BG_CARD, foreground=ui.FG_TEXT,
                     fieldbackground=ui.BG_INPUT, font=(ff, 9),
                     borderwidth=0, focuscolor=ui.BG_CARD)
        st.configure("Treeview", background=ui.BG_CARD,
                     fieldbackground=ui.BG_CARD, foreground=ui.FG_TEXT,
                     borderwidth=0, rowheight=self.sp(23), font=(ff, 9))
        st.layout("Treeview", [("Treeview.treearea", {"sticky": "nswe"})])
        st.configure("Treeview.Heading", background=ui.BG_CARD,
                     foreground=ui.FG_DIM, borderwidth=0, relief="flat",
                     font=(ff, 9), padding=(self.sp(4), self.sp(5)))
        st.map("Treeview.Heading", background=[("active", ui.BG_CARD)],
               relief=[("active", "flat")])
        st.map("Treeview", background=[("selected", ui.SELECT_ROW)],
               foreground=[("selected", "#ffffff")])
        st.configure("Slim.Vertical.TScrollbar", gripcount=0,
                     background=ui.BORDER, darkcolor=ui.BG_CARD,
                     lightcolor=ui.BG_CARD, troughcolor=ui.BG_CARD,
                     bordercolor=ui.BG_CARD, arrowcolor=ui.FG_FAINT,
                     relief="flat", arrowsize=self.sp(10),
                     width=self.sp(9))
        st.map("Slim.Vertical.TScrollbar",
               background=[("active", ui.FG_FAINT)])

    # ------------------------------------------------------------ 布局
    def _build_ui(self):
        root = self.root
        sp = self.sp
        root.configure(bg=ui.BG_APP)
        root.geometry("%dx%d" % (sp(1340), sp(870)))
        root.minsize(sp(980), sp(640))

        # ---- 顶栏
        top = tk.Frame(root, bg=ui.BG_APP, height=sp(58))
        top.pack(side="top", fill="x")
        top.pack_propagate(False)
        self.topbar = top

        brand = tk.Frame(top, bg=ui.BG_APP)
        brand.pack(side="left", padx=(sp(18), sp(10)))
        tk.Label(brand, text="MolViz", bg=ui.BG_APP, fg=ui.FG_TEXT,
                 font=self._font(13, True)).pack(anchor="w")
        tk.Label(brand, text="分子视界", bg=ui.BG_APP, fg=ui.FG_DIM,
                 font=self._font(8)).pack(anchor="w")

        tk.Frame(top, bg=ui.BORDER, width=1, height=sp(28)).pack(
            side="left", padx=(sp(6), sp(14)))

        self.btn_new = ui.Button(top, width=sp(68), height=sp(32),
                                 bg=ui.BG_APP, font=self._font(10),
                                 command=self.on_new)
        self.btn_new.pack(side="left", padx=(0, sp(6)))
        self.btn_open = ui.Button(top, kind="primary", width=sp(70),
                                  height=sp(32), bg=ui.BG_APP,
                                  font=self._font(10), command=self.on_open)
        self.btn_open.pack(side="left")
        self.btn_reset = ui.Button(top, width=sp(84), height=sp(32),
                                   bg=ui.BG_APP, font=self._font(10),
                                   command=self.on_reset)
        self.btn_reset.pack(side="left", padx=(sp(8), 0))

        tk.Frame(top, bg=ui.BORDER, width=1, height=sp(28)).pack(
            side="left", padx=(sp(14), sp(14)))

        self.lbl_style = tk.Label(top, bg=ui.BG_APP, fg=ui.FG_DIM,
                                  font=self._font(9))
        self.lbl_style.pack(side="left", padx=(0, sp(8)))
        self.cmb_style = ui.Select(top, values=(), index=0, width=sp(117),
                                   height=sp(32), bg=ui.BG_APP,
                                   font=self._font(10),
                                   on_change=self.on_style)
        self.cmb_style.pack(side="left")

        # 标签按钮：点一下换一种模式（无 → 元素 → 序号 → 元素+序号 → 无）
        self.btn_labels = ui.Button(top, width=sp(148), height=sp(32),
                                    bg=ui.BG_APP, font=self._font(10),
                                    command=self.on_labels)
        self.btn_labels.pack(side="left", padx=(sp(12), 0))

        # 「编辑」开关：开着才能拖动原子；关着拖动只转视角
        self.btn_edit = ui.Button(top, width=sp(84), height=sp(32),
                                  bg=ui.BG_APP, font=self._font(10),
                                  command=self.toggle_edit)
        self.btn_edit.pack(side="left", padx=(sp(8), 0))

        self.cmb_lang = ui.Select(top, values=("中文", "English"), index=0,
                                  width=sp(92), height=sp(32),
                                  bg=ui.BG_APP, font=self._font(10),
                                  on_change=self.on_lang)
        self.cmb_lang.pack(side="right", padx=(0, sp(18)))

        # ---- 状态栏（先占位，保证 body 能撑满）
        bar = tk.Frame(root, bg=ui.BG_APP)
        bar.pack(side="bottom", fill="x")
        tk.Frame(bar, bg=ui.BORDER, height=1).pack(side="top", fill="x")
        self.status = tk.Label(bar, bg=ui.BG_APP, fg=ui.FG_DIM,
                               anchor="w", font=self._font(9),
                               padx=sp(18), pady=sp(7))
        self.status.pack(side="left", fill="x", expand=True)

        # ---- 主体
        body = tk.Frame(root, bg=ui.BG_APP)
        body.pack(side="top", fill="both", expand=True)

        self.canvas = tk.Canvas(body, bg=BG_CANVAS, highlightthickness=0,
                                bd=0, cursor="fleur")
        self.canvas.pack(side="left", fill="both", expand=True)

        side_wrap = tk.Frame(body, bg=ui.BG_APP)
        side_wrap.pack(side="right", fill="y")
        tk.Frame(side_wrap, bg=ui.BORDER, width=1).pack(side="left", fill="y")

        side = tk.Frame(side_wrap, bg=ui.BG_APP, width=sp(392))
        side.pack(side="left", fill="y")
        side.pack_propagate(False)
        self.side = side

        self.tabs = ui.Tabs(side, labels=("", "", "", "", "", "", ""), index=0,
                            height=sp(40), bg=ui.BG_APP,
                            font=self._font(10), on_change=self._show_page)
        self.tabs.pack(side="top", fill="x", padx=sp(14), pady=(0, sp(2)))

        pages = tk.Frame(side, bg=ui.BG_APP)
        pages.pack(side="top", fill="both", expand=True, padx=sp(14),
                   pady=(sp(10), sp(12)))
        pages.rowconfigure(0, weight=1)
        pages.columnconfigure(0, weight=1)

        self.page_info = tk.Frame(pages, bg=ui.BG_APP)
        self.page_gen = tk.Frame(pages, bg=ui.BG_APP)
        self.page_res = tk.Frame(pages, bg=ui.BG_APP)
        self.page_ai = tk.Frame(pages, bg=ui.BG_APP)
        self.page_comp = tk.Frame(pages, bg=ui.BG_APP)
        self.page_edit = tk.Frame(pages, bg=ui.BG_APP)
        self.page_scan = tk.Frame(pages, bg=ui.BG_APP)
        self.page_jobs = tk.Frame(pages, bg=ui.BG_APP)
        for p in (self.page_info, self.page_gen, self.page_res, self.page_ai,
                  self.page_comp, self.page_edit, self.page_scan, self.page_jobs):
            p.grid(row=0, column=0, sticky="nsew")
        self.page_info.tkraise()

        self._build_info_page(self.page_info)
        sa = ui.ScrollArea(self.page_gen, bg=ui.BG_APP,
                           scrollbar_style="Slim.Vertical.TScrollbar")
        sa.pack(fill="both", expand=True)
        self._build_input_tab(sa.inner)

        sa_res = ui.ScrollArea(self.page_res, bg=ui.BG_APP,
                               scrollbar_style="Slim.Vertical.TScrollbar")
        sa_res.pack(fill="both", expand=True)
        self._build_result_page(sa_res.inner)

        self._build_ai_page(self.page_ai)

        sa_comp = ui.ScrollArea(self.page_comp, bg=ui.BG_APP,
                                scrollbar_style="Slim.Vertical.TScrollbar")
        sa_comp.pack(fill="both", expand=True)
        self.compute_panel = ComputePanel(sa_comp.inner, self)
        self.compute_panel.pack(fill="x", expand=True)

        self.jobs_panel = JobsPanel(self.page_jobs, _default_jobs_root(), self.open_any, self.tr)
        self.jobs_panel.pack(fill="both", expand=True)

        sa_edit = ui.ScrollArea(self.page_edit, bg=ui.BG_APP,
                                scrollbar_style="Slim.Vertical.TScrollbar")
        sa_edit.pack(fill="both", expand=True)
        self.edit_panel = EditPanel(sa_edit.inner, self)
        self.edit_panel.pack(fill="x", expand=True)

        sa_scan = ui.ScrollArea(self.page_scan, bg=ui.BG_APP,
                                scrollbar_style="Slim.Vertical.TScrollbar")
        sa_scan.pack(fill="both", expand=True)
        self.scan_panel = ScanPanel(sa_scan.inner, self)
        self.scan_panel.pack(fill="x", expand=True)

    def _build_ai_page(self, parent):
        self.ai_panel = AIPanel(parent, self)
        self.ai_panel.pack(fill="both", expand=True)

    def _show_page(self, idx):
        pages = (self.page_info, self.page_gen, self.page_res, self.page_ai,
                 self.page_comp, self.page_edit, self.page_scan, self.page_jobs)
        index = max(0, min(len(pages) - 1, int(idx or 0)))
        pages[index].tkraise()
        if index == 3 and getattr(self, "ai_panel", None) is not None:
            self.ai_panel.on_show()
        if index == 4 and getattr(self, "compute_panel", None) is not None:
            self.compute_panel.on_show()
        if index == 5 and getattr(self, "edit_panel", None) is not None:
            self.edit_panel.sync_state()
        if index == 6 and getattr(self, "scan_panel", None) is not None:
            self.scan_panel.on_show()
        if index == 7:
            self.jobs_panel.on_show()

    def _card(self, parent, key, expand=False):
        frame = tk.Frame(parent, bg=ui.BG_CARD, highlightthickness=1,
                         highlightbackground=ui.BORDER)
        head = tk.Label(frame, bg=ui.BG_CARD, fg=ui.FG_DIM, anchor="w",
                        font=self._font(9))
        head.pack(fill="x", padx=self.sp(13), pady=(self.sp(10), 0))
        body = tk.Frame(frame, bg=ui.BG_CARD)
        body.pack(fill="both", expand=True, padx=self.sp(13),
                  pady=(self.sp(6), self.sp(12)))
        self.card_heads[key] = head
        return frame, body

    def _entry(self, parent, var, width=10):
        return tk.Entry(parent, textvariable=var, width=width, bd=0,
                        relief="flat", bg=ui.BG_INPUT, fg=ui.FG_TEXT,
                        insertbackground=ui.ACCENT,
                        highlightthickness=1,
                        highlightbackground=ui.BORDER,
                        highlightcolor=ui.ACCENT,
                        font=self._font(10))

    def _text(self, parent, height=4):
        txt = tk.Text(parent, height=height, width=1, wrap="word", bd=0, relief="flat",
                       bg=ui.BG_INPUT, fg=ui.FG_TEXT,
                       insertbackground=ui.ACCENT,
                       highlightthickness=1,
                       highlightbackground=ui.BORDER,
                       highlightcolor=ui.ACCENT,
                       font=self._font(9), padx=self.sp(8), pady=self.sp(6),
                       selectbackground=ui.ACCENT_SOFT,
                       selectforeground="#ffffff")
        txt.bind("<Control-a>", lambda e: (txt.tag_add("sel", "1.0", "end-1c"), "break")[1])
        return txt

    def _vscroll(self, parent, widget):
        sb = ttk.Scrollbar(parent, orient="vertical", style="Slim.Vertical.TScrollbar",
                           command=widget.yview)
        widget.configure(yscrollcommand=sb.set)
        return sb

    # ---------------------------------------------------------- 文件信息页
    def _build_info_page(self, page):
        sp = self.sp

        card_info, bi = self._card(page, "info")
        card_info.pack(side="top", fill="x")
        self.info_labels = {}
        rows = ("file", "fmt", "atoms", "bonds", "formula", "charge",
                "solvent", "hbonds")
        for r, key in enumerate(rows):
            k = tk.Label(bi, bg=ui.BG_CARD, fg=ui.FG_DIM, anchor="w",
                         font=self._font(9), width=7)
            k.grid(row=r, column=0, sticky="w", pady=sp(2))
            v = tk.Label(bi, bg=ui.BG_CARD, fg=ui.FG_TEXT, anchor="w",
                         justify="left", font=self._font(9))
            v.grid(row=r, column=1, sticky="w", pady=sp(2))
            self.info_labels[key] = (k, v)
        bi.columnconfigure(1, weight=1)

        card_route, br = self._card(page, "route")
        card_route.pack(side="top", fill="x", pady=(sp(10), 0))
        self.txt_route = self._text(br, height=4)
        self.txt_route.pack(fill="x")
        self.txt_route.configure(state="disabled")

        card_atoms, ba = self._card(page, "atoms")
        card_atoms.pack(side="top", fill="both", expand=True, pady=(sp(10), 0))
        cols = ("idx", "sym", "x", "y", "z")
        self.tree = ttk.Treeview(ba, columns=cols, show="headings",
                                 selectmode="browse")
        widths = {"idx": 44, "sym": 52, "x": 70, "y": 70, "z": 70}
        for c in cols:
            self.tree.heading(c, text=c)
            self.tree.column(c, width=sp(widths[c]),
                             anchor="e" if c != "sym" else "center",
                             stretch=(c in ("x", "y", "z")))
        sb = self._vscroll(ba, self.tree)
        self.tree.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y", padx=(sp(4), 0))
        self.tree.tag_configure("sel", font=(self.font_family, 9, "bold"))
        self.tree.bind("<<TreeviewSelect>>", self.on_tree_select)

    def _build_result_page(self, page):
        sp = self.sp
        bar = tk.Frame(page, bg=ui.BG_APP)
        bar.pack(side="top", fill="x")

        self.btn_res_open = ui.Button(
            bar, kind="primary", width=sp(112), height=sp(32), bg=ui.BG_APP,
            font=self._font(10), command=self.on_open_result)
        self.btn_res_open.pack(side="left")
        self.btn_res_copy = ui.Button(
            bar, kind="ghost", width=sp(104), height=sp(32), bg=ui.BG_APP,
            font=self._font(10), command=self.on_copy_result)
        self.btn_res_copy.pack(side="left", padx=(sp(8), 0))
        self.lbl_res_name = tk.Label(bar, bg=ui.BG_APP, fg=ui.FG_FAINT,
                                     anchor="w", font=self._font(9))
        self.lbl_res_name.pack(side="left", padx=(sp(10), 0), fill="x",
                               expand=True)

        self.res_labels = {}
        card, body = self._card(page, "res_sum")
        card.pack(side="top", fill="x", pady=(sp(12), 0))
        self._kv_rows(body, ("state", "version", "cpu"))

        card, body = self._card(page, "res_energy")
        card.pack(side="top", fill="x", pady=(sp(10), 0))
        self._kv_rows(body, ("scf", "mp2", "zpe", "free"))

        card, body = self._card(page, "res_opt")
        card.pack(side="top", fill="x", pady=(sp(10), 0))
        self._kv_rows(body, ("steps", "converged", "freq", "imag"))

        card, body = self._card(page, "res_err")
        card.pack(side="top", fill="x", pady=(sp(10), 0))
        self.txt_res_err = self._text(body, height=5)
        self.txt_res_err.pack(fill="x")
        self.txt_res_err.configure(state="disabled")

        card, body = self._card(page, "res_route")
        card.pack(side="top", fill="x", pady=(sp(10), 0))
        self.txt_res_route = self._text(body, height=3)
        self.txt_res_route.pack(fill="x")
        self.txt_res_route.configure(state="disabled")

    def _kv_rows(self, body, keys):
        sp = self.sp
        for r, key in enumerate(keys):
            k = tk.Label(body, bg=ui.BG_CARD, fg=ui.FG_DIM, anchor="w",
                         font=self._font(9), width=9)
            k.grid(row=r, column=0, sticky="w", pady=sp(2))
            v = tk.Label(body, bg=ui.BG_CARD, fg=ui.FG_TEXT, anchor="w",
                         justify="left", font=self._font(9),
                         wraplength=sp(250))
            v.grid(row=r, column=1, sticky="w", pady=sp(2))
            self.res_labels[key] = (k, v)
        body.columnconfigure(1, weight=1)

    def _build_menu(self):
        def mk():
            return tk.Menu(self.root, tearoff=0, bd=0, relief="flat",
                           bg=ui.BG_CARD, fg=ui.FG_TEXT,
                           activebackground=ui.ACCENT_SOFT,
                           activeforeground="#ffffff",
                           activeborderwidth=0,
                           font=self._font(10))
        self.menubar = tk.Menu(self.root, tearoff=0, bd=0, relief="flat",
                               bg=ui.BG_CARD, fg=ui.FG_TEXT,
                               activebackground=ui.ACCENT_SOFT,
                               activeforeground="#ffffff",
                               activeborderwidth=0,
                               font=self._font(10))
        self.m_file = mk()
        self.m_recent = mk()
        self.m_view = mk()
        self.m_lang = mk()
        self.m_help = mk()
        self.menubar.add_cascade(menu=self.m_file)
        self.menubar.add_cascade(menu=self.m_view)
        self.menubar.add_cascade(menu=self.m_lang)
        self.menubar.add_cascade(menu=self.m_help)
        # 文件菜单：新建 / 打开 / 最近打开 ｜ 重新载入 ｜ 另存结构为… / 复制坐标 ｜ 退出
        # 索引集中放 _file_index，refresh_texts 按它配文案，以后插项只改一处。
        self.m_file.add_command(command=self.on_new, accelerator="Ctrl+N")
        self.m_file.add_command(command=self.on_open)
        self.m_file.add_cascade(menu=self.m_recent)
        self.m_file.add_command(command=self.on_reload)
        self.m_file.add_separator()
        self.m_file.add_command(command=self.on_save_structure_as)
        self.m_file.add_command(command=self.on_copy_coords)
        self.m_file.add_separator()
        self.m_file.add_command(command=self.on_close)
        self._file_index = {"new": 0, "open": 1, "recent": 2, "reload": 3,
                            "save_as": 5, "copy_xyz": 6, "exit": 8}
        self.m_recent.bind("<<MenuSelect>>", self._on_recent_hover)
        self._recent_menu_paths = []
        self._status_saved = None
        # 每次拉开「文件」都按磁盘上的最新列表重建，别拿陈旧菜单
        self.m_file.configure(postcommand=self._refresh_recent_menu)
        self._refresh_recent_menu()
        self.m_view.add_command(command=self.on_reset)
        self.m_view.add_separator()
        self.m_view.add_command(command=lambda: self.set_style(render.STYLE_BALL))
        self.m_view.add_command(command=lambda: self.set_style(render.STYLE_STICK))
        self.m_view.add_command(command=lambda: self.set_style(render.STYLE_SPACE))
        self.m_view.add_separator()
        self.var_label_menu = tk.StringVar(value=self.label_mode)
        for _m in render.LABEL_MODES:
            self.m_view.add_radiobutton(variable=self.var_label_menu, value=_m,
                                        command=lambda m=_m: self.on_labels(m))
        self.m_lang.add_command(command=lambda: self.set_lang("zh"))
        self.m_lang.add_command(command=lambda: self.set_lang("en"))
        self.m_help.add_command(command=self.on_about)
        self.m_help.add_separator()
        self.m_help.add_command(command=self.on_ai_settings)
        self.root.config(menu=self.menubar)

    def _bind_events(self):
        c = self.canvas
        c.bind("<Configure>", lambda e: self.redraw())
        c.bind("<ButtonPress-1>", self.on_press)
        c.bind("<B1-Motion>", self.on_drag)
        c.bind("<ButtonRelease-1>", self.on_release)
        c.bind("<ButtonPress-2>", self.on_press)
        c.bind("<B2-Motion>", self.on_drag)
        c.bind("<ButtonRelease-2>", self.on_release)
        c.bind("<ButtonPress-3>", self.on_press)
        c.bind("<B3-Motion>", self.on_pan)
        c.bind("<ButtonRelease-3>", self.on_release)
        for seq in ui.wheel_events(c):
            c.bind(seq, self.on_wheel)
        self.root.bind("<Control-n>", lambda e: self.on_new())
        self.root.bind("<Control-s>", lambda e: self.edit_writeback())
        self.root.bind("<Control-o>", lambda e: self.on_open())
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)
        # 编辑快捷键：焦点在输入框/表格里时让原生行为生效（见 _edit_key_blocked）
        for seq, fn in (("<Control-z>", self.edit_undo),
                        ("<Control-Z>", self.edit_undo),
                        ("<Control-Shift-Z>", self.edit_redo),
                        ("<Control-Shift-z>", self.edit_redo),
                        ("<Control-y>", self.edit_redo),
                        ("<Control-Y>", self.edit_redo),
                        ("<Delete>", self.edit_delete_selected),
                        ("<BackSpace>", self.edit_delete_selected),
                        ("<Escape>", self.edit_escape),
                        ("<Control-a>", self.select_all),
                        ("<Control-A>", self.select_all),
                        ("<KeyPress-h>", self.on_key_hide),
                        ("<KeyPress-H>", self.on_key_hide),
                        ("<KeyPress-f>", self.on_key_freeze),
                        ("<KeyPress-F>", self.on_key_freeze)):
            self.root.bind_all(seq, fn)

    # ------------------------------------------------------------ 文案
    def refresh_texts(self):
        tr = self.tr
        self.root.title(tr("app.title"))
        self.btn_new.configure_text(tr("toolbar.new"))
        self.btn_open.configure_text(tr("toolbar.open"))
        self.btn_reset.configure_text(tr("toolbar.reset"))
        self.lbl_style.configure(text=tr("menu.style"))
        self._sync_label_ui()
        self.cmb_style.configure_values((tr("style.ballstick"), tr("style.stick"),
                                         tr("style.spacefill")))
        self.cmb_style.current({render.STYLE_BALL: 0, render.STYLE_STICK: 1,
                                render.STYLE_SPACE: 2}.get(self.style, 0))
        self.tabs.set_labels((tr("panel.tab_info"), tr("panel.tab_gen"),
                             tr("panel.tab_res"), tr("panel.tab_ai"),
                             tr("panel.tab_comp"), tr("panel.tab_edit"),
                             tr("panel.tab_scan")),
                             inserted_tabs=((5, 7, tr("panel.tab_jobs")),))
        self.btn_edit.configure_text(
            tr("edit.toggle_on") if self._edit_on else tr("edit.toggle_off"))
        if getattr(self, "ai_panel", None) is not None:
            self.ai_panel.refresh_texts()
        if getattr(self, "compute_panel", None) is not None:
            self.compute_panel.refresh_texts()
        if getattr(self, "edit_panel", None) is not None:
            self.edit_panel.refresh_texts()
        if getattr(self, "scan_panel", None) is not None:
            self.scan_panel.refresh_texts()
        self.jobs_panel.tr = self.jobs_panel.dashboard.tr = tr
        self.jobs_panel.refresh_texts()
        if getattr(self, "gen_cmbs", None) and "solvent_model" in self.gen_cmbs:
            sel = self.gen_cmbs["solvent_model"]
            cur = sel.current()
            names = [cn if self.lang == "zh" else en
                     for _k, cn, en in inputgen.SOLVENT_MODELS]
            sel.configure_values(names)
            if isinstance(cur, int) and 0 <= cur < len(sel.values):
                sel.current(cur)
        self._update_title()
        for key in ("g_preset", "g_method", "g_switches", "g_route"):
            self.card_heads[key].configure(text=tr("panel." + key))
        self.card_heads["info"].configure(text=tr("panel.info"))
        self.card_heads["route"].configure(text=tr("info.route"))
        self.card_heads["atoms"].configure(text=tr("panel.atoms"))
        self.btn_res_open.configure_text(tr("res.open"))
        self.btn_res_copy.configure_text(tr("res.copy"))
        for key in ("res_sum", "res_energy", "res_opt", "res_err", "res_route"):
            self.card_heads[key].configure(text=tr("panel." + key))
        for key, (k, _v) in self.res_labels.items():
            k.configure(text=tr("res." + key))
        if self.res_info:
            self._fill_result()
        else:
            self.lbl_res_name.configure(text=tr("res.none"))
        for key, (k, _v) in self.info_labels.items():
            k.configure(text=tr("info." + key))
        for c, key in (("idx", "col.idx"), ("sym", "col.sym"),
                       ("x", "col.x"), ("y", "col.y"), ("z", "col.z")):
            self.tree.heading(c, text=tr(key))
        self.menubar.entryconfigure(0, label=tr("menu.file"))
        self.menubar.entryconfigure(1, label=tr("menu.view"))
        self.menubar.entryconfigure(2, label=tr("menu.lang"))
        self.menubar.entryconfigure(3, label=tr("menu.help"))
        self.m_file.entryconfigure(self._file_index["new"], label=tr("menu.new"))
        self.m_file.entryconfigure(self._file_index["open"], label=tr("menu.open"))
        self.m_file.entryconfigure(self._file_index["recent"], label=tr("menu.recent"))
        self.m_file.entryconfigure(self._file_index["reload"], label=tr("menu.reload"))
        self.m_file.entryconfigure(self._file_index["save_as"],
                                   label=tr("menu.save_structure"))
        self.m_file.entryconfigure(self._file_index["copy_xyz"],
                                   label=tr("menu.copy_coords"))
        self.m_file.entryconfigure(self._file_index["exit"], label=tr("menu.exit"))
        self._refresh_recent_menu()
        self.m_view.entryconfigure(0, label=tr("menu.reset"))
        for i, key in ((2, "style.ballstick"), (3, "style.stick"), (4, "style.spacefill")):
            self.m_view.entryconfigure(i, label=tr(key))
        for _i, _m in enumerate(render.LABEL_MODES):
            self.m_view.entryconfigure(6 + _i, label=tr("label." + _m))
        self.m_help.entryconfigure(0, label=tr("menu.about"))
        self.m_help.entryconfigure(2, label=tr("menu.ai_settings"))

    def set_lang(self, lang):
        self.lang = lang
        self.tr = i18n.Translator(lang)
        self.cmb_lang.current(0 if lang == "zh" else 1)
        self.refresh_texts()
        if self.mol:
            self.show_info()
            self.set_loaded_status()
            self._update_sel_status()
            if not self.mol.atoms:
                self.redraw()
        else:
            self.set_status(self.tr("status.empty"))

    # ------------------------------------------------------------ 状态栏
    def set_status(self, text, fg=None):
        # fg 传了就用（错误提示走红字），否则回到常规灰
        self.status.configure(text=text, fg=fg or ui.FG_DIM)

    def set_loaded_status(self):
        if not self.mol:
            return
        src = self.tr("status.bonds_file") if self.mol.bonds_from_file else self.tr("status.bonds_auto")
        self.status.configure(text=self.tr(
            "status.loaded",
            name=os.path.basename(self.mol.path or "") or self.tr("edit.untitled"),
            atoms=self.mol.n_atoms(),
            bonds=len(self.mol.bonds),
            bondsrc=src,
        ) + "   |   " + self.tr("ui.sel.hint"), fg=ui.FG_DIM)

    # ------------------------------------------------------------ 轨道等值面
    def show_orbitals(self, meshes, label=""):
        """显示一组轨道等值面（meshes=None/[] 等同于清除）。"""
        self.orbital_meshes = list(meshes or [])
        self.orbital_label = str(label or "")
        self.redraw()

    def clear_orbitals(self, redraw=True):
        """清掉当前显示的轨道等值面；redraw=False 给调用方自己批量重画用。"""
        if not self.orbital_meshes and not self.orbital_label:
            if redraw and self.mol:
                self.redraw()
            return
        self.orbital_meshes = []
        self.orbital_label = ""
        if redraw:
            self.redraw()

    # ------------------------------------------------------------ 文件
    def on_new(self):
        """新建未命名结构，首个原子可以直接点在画布上。"""
        if not self._confirm_unsaved():
            return False
        return self._start_blank()

    def _start_blank(self, source=None):
        mol = Molecule()
        if source and os.path.splitext(source)[1].lower() == ".xyz":
            mol.fmt = "XYZ"
        self._replace_structure(mol)
        self.compute_panel.clear_for_draft()
        self.cmb_g_preset.current(0)
        self.var_gen_nproc.set("8")
        self.var_gen_mem.set("2GB")
        self.var_gen_snippet.set("")
        self.res_info = self.res_path = None
        self._fill_result()
        self.cam.reset_angles()
        self.cam.zoom = 0.28
        self.tabs.select(5)
        self.toggle_edit(True)
        self.edit_arm_place()
        if source:
            self.set_status(self.tr("status.blank_file", name=os.path.basename(source)))
        return True

    @staticmethod
    def _blank_input(path):
        # 仅界面将空白输入当作草稿。解析器、计算接口和结果文件仍严格校验。
        if os.path.splitext(path)[1].lower() not in (
                "", ".txt", ".xyz", ".gjf", ".com", ".inp", ".mol", ".sdf", ".pdb"):
            return False
        with open(path, "rb") as stream:
            first = True
            while True:
                chunk = stream.read(8192)
                if not chunk:
                    return True
                if first:
                    chunk = chunk.removeprefix(b"\xef\xbb\xbf")
                    first = False
                if chunk.strip():
                    return False

    def on_open(self):
        path = filedialog.askopenfilename(
            title=self.tr("dialog.open"),
            filetypes=[(self.tr("dialog.openfilter"),
                        "*.gjf *.com *.xyz *.pdb *.mol *.sdf *.inp"),
                       (self.tr("dialog.resultfilter"), "*.out *.log"),
                       ("All files", "*.*")],
        )
        if path:
            self.open_any(path)

    def on_reload(self):
        if self.mol and self.mol.path:
            self.open(self.mol.path)
        else:
            self.set_status(self.tr("dialog.reload_none"))

    def open(self, path, quiet=False):
        if not quiet and not self._confirm_unsaved():
            return False
        try:
            blank = self._blank_input(path)
            if not blank:
                mol = parsers.read(path)
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror(self.tr("dialog.error"), f"{path}\n\n{exc}")
            return False
        if blank:
            return self._start_blank(path)
        self._replace_structure(mol)
        # 同名输出解析稍慢，留到首帧之后。
        self.root.after(1, lambda: self._autoload_result_if_current(mol, path))
        self.set_loaded_status()
        if not self.selftest:
            self._remember_recent(path)
        return True

    def _replace_structure(self, mol):
        self._uff_generation += 1
        self._drop_uff_preview()
        self.stop_vibration(redraw=False, quiet=True)
        self._drag = None
        self.mol = mol
        if getattr(self, "compute_panel", None) is not None:
            self.compute_panel.sync_state_from_mol(mol)
        self.selection = []
        self.hidden = set()
        self._cancel_sel_box()
        # 换分子：编辑状态全部重置（撤销栈跟着新分子重建）
        self._edit_place = False
        self._edit_drag = None
        self._edit_ctx = None
        self._edit_stack = None
        self._edit_snap = None
        self._edit_stack_ready()
        self.clear_orbitals(redraw=False)   # 换分子，旧的等值面不对应了
        self.hbonds = mol.hbonds()
        self.cam.fit(mol)
        self.fill_tree()
        self.show_info()
        self.gen_load_from_mol()
        self.redraw()
        self.refresh_edit_ui()
        self._update_title()   # 换了文件，标题上的 ♦ 也要跟着清掉

    # ------------------------------------------------------------ 最近打开
    def recent_files(self):
        """最近打开列表（绝对路径，最新在前，最多 10 条）。读不出来当空。"""
        return config_mod.load_recent()

    def _refresh_recent_menu(self):
        """按磁盘上的最新列表重建子菜单（菜单每次拉开都会刷一次）。"""
        menu = getattr(self, "m_recent", None)
        if menu is None:
            return
        menu.delete(0, "end")
        paths = self.recent_files()
        self._recent_menu_paths = list(paths)
        if not paths:
            menu.add_command(label=self.tr("menu.recent_empty"), state="disabled")
            return
        for path in paths:
            missing = not os.path.isfile(path)
            label = os.path.basename(path) or path
            if missing:
                # 文件被挪走/删掉：标出来，但仍然可点（点了提示并自动移除）
                label = "%s  %s" % (label, self.tr("menu.recent_missing"))
            menu.add_command(label=label,
                             foreground=(ui.FG_FAINT if missing else ui.FG_TEXT),
                             command=lambda p=path: self.on_open_recent(p))

    def _on_recent_hover(self, _event=None):
        """悬停时把完整路径放状态栏——Tk 菜单挂不了 tooltip，只能这样。"""
        menu = getattr(self, "m_recent", None)
        if menu is None:
            return
        try:
            idx = menu.index("active")
        except tk.TclError:
            return
        if not isinstance(idx, int):
            idx = None
        if idx is None:
            if self._status_saved is not None:
                text, fg = self._status_saved
                self.status.configure(text=text, fg=fg)
                self._status_saved = None
            return
        paths = getattr(self, "_recent_menu_paths", ())
        if 0 <= idx < len(paths):
            if self._status_saved is None:
                self._status_saved = (self.status.cget("text"),
                                      self.status.cget("fg"))
            self.set_status(paths[idx])

    def _remember_recent(self, path):
        """把刚打开的文件记到最前；写盘失败只提示，不影响这次打开。"""
        try:
            config_mod.add_recent(path)
        except Exception as exc:  # noqa: BLE001
            self.set_status(self.tr("status.recent_save_failed", error=exc),
                            fg=ui.WARN_COLOR)
            return False
        self._refresh_recent_menu()
        return True

    def _forget_recent(self, path):
        try:
            config_mod.remove_recent(path)
        except Exception as exc:  # noqa: BLE001
            self.set_status(self.tr("status.recent_save_failed", error=exc),
                            fg=ui.WARN_COLOR)
        self._refresh_recent_menu()

    def on_open_recent(self, path):
        if not path:
            return False
        if not os.path.isfile(path):
            self._forget_recent(path)
            note = self.tr("status.recent_missing", path=path)
            self.set_status(note, fg=ui.WARN_COLOR)
            messagebox.showwarning(self.tr("dialog.recent_missing_title"), note)
            return False
        return self.open(path)   # 结构脏了会先走现有的「是否保存」流程

    # ------------------------------------------------------------ 另存 / 复制坐标
    def on_save_structure_as(self):
        """把当前结构另存成 .gjf 或 .xyz（按返回的扩展名决定格式）。"""
        mol = self.mol
        if mol is None or not mol.atoms:
            self.set_status(self.tr("edit.no_mol"))
            return False
        src = mol.path or ""
        base = (os.path.splitext(os.path.basename(src))[0] if src
                else (mol.title or "structure"))
        want = ".xyz" if (mol.fmt or "").upper() == "XYZ" else ".gjf"
        path = filedialog.asksaveasfilename(
            title=self.tr("dialog.save_structure"),
            defaultextension=want,
            initialfile=base + want,
            filetypes=[(self.tr("dialog.gjffilter"), "*.gjf *.com"),
                       (self.tr("dialog.xyzfilter"), "*.xyz"),
                       (self.tr("dialog.allfiles"), "*.*")],
        )
        if not path:
            return False
        ext = os.path.splitext(path)[1].lower()
        if not ext:
            path += want
            ext = want
        if ext not in (".gjf", ".com", ".xyz"):
            self.set_status(self.tr("status.save_struct_ext", path=path),
                            fg=ui.WARN_COLOR)
            return False
        try:
            if ext == ".xyz":
                text = mol.to_xyz(comment=mol.title or os.path.basename(path))
            else:
                text = mol.to_gjf()   # 附加段保护在 to_gjf 里，别绕过
            with open(path, "w", encoding="utf-8", newline="\n") as fh:
                fh.write(text)
        except Exception as exc:  # noqa: BLE001
            self.set_status(self.tr("status.save_structure_failed", path=path, error=exc),
                            fg=ui.BAD_COLOR)
            if not self.selftest:
                messagebox.showerror(self.tr("dialog.save_failed"),
                                     "%s\n\n%s" % (path, exc))
            return False
        # 未命名草稿首次保存后关联新路径。已有文件另存仍只导出副本。
        if not src:
            mol.path = path
            mol.fmt = ext[1:].upper()
            self._mark_saved()
            self.show_info()
            if not self.selftest:
                self._remember_recent(path)
        if self.is_dirty():
            self.set_status(self.tr("status.save_structure_dirty", path=path))
        else:
            self.set_status(self.tr("status.save_structure_done", path=path))
        return True

    def on_copy_coords(self):
        """把当前结构的 XYZ 文本放进剪贴板。"""
        mol = self.mol
        if mol is None or not mol.atoms:
            self.set_status(self.tr("edit.no_mol"))
            return False
        self._to_clipboard(mol.to_xyz(),
                           self.tr("status.copy_xyz", n=mol.n_atoms()))
        return True

    def fill_tree(self):
        self.tree.delete(*self.tree.get_children())
        if not self.mol:
            return
        for i, a in enumerate(self.mol.atoms):
            self.tree.insert("", "end", iid=str(i),
                             values=(i + 1, a.sym,
                                     f"{a.xyz[0]:.4f}", f"{a.xyz[1]:.4f}", f"{a.xyz[2]:.4f}"))

    def show_info(self):
        m = self.mol
        vals = {
            "file": (os.path.basename(m.path) if m.path else self.tr("edit.untitled")) if m else "-",
            "fmt": m.fmt if m and m.fmt else "-",
            "atoms": str(m.n_atoms()) if m else "-",
            "bonds": str(len(m.bonds)) if m else "-",
            "formula": m.formula() if m else "-",
            "charge": f"{m.charge} / {m.mult}" if m else "-",
            "hbonds": f"{len(self.hbonds)}" if m else "-",
            "solvent": (solvent.describe(solvent.parse_scrf(m.route)) if m
                        else "-"),
        }
        for key, (_k, v) in self.info_labels.items():
            v.configure(text=vals.get(key, "-"))
        self.txt_route.configure(state="normal")
        self.txt_route.delete("1.0", "end")
        self.txt_route.insert("1.0", (m.route if m else "") or "-")
        self.txt_route.configure(state="disabled")

    # ------------------------------------------------------------ 视图
    def on_reset(self):
        if not self.mol:
            return
        self.cam.fit(self.mol)
        self.cam.reset_angles()
        self.redraw()

    def on_style(self, _event=None):
        idx = self.cmb_style.current()
        self.style = (render.STYLE_BALL, render.STYLE_STICK, render.STYLE_SPACE)[max(0, min(2, idx))]
        self.redraw()

    def set_style(self, style):
        self.style = style
        self.cmb_style.current({render.STYLE_BALL: 0, render.STYLE_STICK: 1,
                                render.STYLE_SPACE: 2}[style])
        self.redraw()

    def on_labels(self, mode=None):
        """点按钮循环切换四种标签模式；也可以用菜单直接指定。"""
        modes = render.LABEL_MODES
        if mode is None:
            try:
                i = modes.index(self.label_mode)
            except ValueError:
                i = 0
            mode = modes[(i + 1) % len(modes)]
        self.label_mode = mode if mode in modes else render.LABEL_NONE
        self._sync_label_ui()
        self.redraw()

    def _sync_label_ui(self):
        tr = self.tr
        name = tr("label." + self.label_mode)
        if getattr(self, "btn_labels", None) is not None:
            self.btn_labels.configure_text(tr("label.button", name=name))
        if getattr(self, "var_label_menu", None) is not None:
            self.var_label_menu.set(self.label_mode)

    def on_lang(self, _event=None):
        self.set_lang("zh" if self.cmb_lang.current() == 0 else "en")

    def on_about(self):
        messagebox.showinfo(self.tr("menu.about"), self.tr("about.text"))

    def on_ai_settings(self):
        """帮助菜单 → AI 设置…：打开内置设置窗（等同 AI 页右上角「设置」）。"""
        panel = getattr(self, "ai_panel", None)
        if panel is None:
            return
        panel.open_settings()

    def on_rebonds(self):
        if not self.mol:
            return
        bonds_mod.apply(self.mol)
        self.hbonds = self.mol.hbonds()
        self.show_info()
        self.set_loaded_status()
        self.redraw()
        self.set_status(self.tr("status.rebonds", n=len(self.mol.bonds)))

    # ------------------------------------------------------------ 交互
    def on_press(self, event):
        self.canvas.focus_set()
        self._drag = (event.x, event.y, event.num)
        self._dragged = False
        # 编辑模式：左键按住原子 = 拖原子（Ctrl+单击留给多选，放置模式留给落原子）
        if (event.num == 1 and self._edit_on and self.mol is not None
                and not self._edit_place and not (event.state & 0x0005)):
            idx = self.edit_hit(event.x, event.y)
            if idx is not None:
                self._begin_atom_drag(idx, event.x, event.y)
                return
        # 空白拖动默认旋转。Ctrl 框选，Shift 追加框选。
        if (event.num == 1 and self.mol is not None and event.state & 0x0005
                and self._pick_index(event.x, event.y) < 0
                and not self._hit_bond(event.x, event.y)):
            self._sel_box = {"x0": event.x, "y0": event.y,
                             "x1": event.x, "y1": event.y,
                             "add": bool(event.state & 0x0001),
                             "active": False}

    def on_drag(self, event):
        if self._sel_box is not None:
            box = self._sel_box
            box["x1"], box["y1"] = event.x, event.y
            if not box["active"]:
                if abs(event.x - box["x0"]) + abs(event.y - box["y0"]) > 4:
                    box["active"] = True
                    self._dragged = True
                else:
                    return
            self._draw_sel_box()
            self._drag = (event.x, event.y, 1)
            return
        if not self._drag:
            return
        x0, y0, button = self._drag
        dx, dy = event.x - x0, event.y - y0
        # 越过阈值前一直相对按下点计算，慢拖也不能在松手时变成一次点击。
        if not self._dragged:
            if abs(dx) + abs(dy) <= self.sp(3):
                return
            self._dragged = True
            if self._edit_drag is None:
                self._pivot = self.mol.centroid() if self.mol and self.mol.atoms else None
        self._drag = (event.x, event.y, button)
        if self._edit_drag is not None:
            self._edit_drag_to(event.x, event.y)
            return
        before = self.cam.rotation()
        self.cam.rotate(dx / self.dpi, dy / self.dpi)
        if self._pivot is not None:
            # 保持几何中心的投影不动，避免偏离画布中心的结构绕空白处公转。
            offset = before @ (self._pivot - self.cam.center)
            self.cam.center = self._pivot - self.cam.rotation().T @ offset
        self.request_redraw()

    def on_pan(self, event):
        if not self._drag:
            return
        x0, y0, _ = self._drag
        dx, dy = event.x - x0, event.y - y0
        if abs(dx) + abs(dy) > 2:
            self._dragged = True
        self.cam.pan(dx, dy, 1.0)
        self._drag = (event.x, event.y, 3)
        self.request_redraw()

    def on_release(self, event):
        if self._drag is None:
            return
        self._drag = None
        if self._dragged:
            self.request_redraw()
        if self._sel_box is not None:
            box = self._sel_box
            self._sel_box = None
            self._remove_sel_box()
            if box["active"]:
                self._apply_box_selection(box)
                self._drag = None
                return
        if self._edit_drag is not None:
            self._end_atom_drag()
            self._drag = None
            return
        if event.num == 1 and not self._dragged:
            if self._edit_on and self._edit_place:
                if self.edit_hit(event.x, event.y) is None:
                    self.edit_place_at(event.x, event.y)
                    return
                self._edit_place = False
            self.pick(event.x, event.y,
                      ctrl=bool(event.state & 0x0004),
                      shift=bool(event.state & 0x0001))
        self._drag = None

    def on_wheel(self, event):
        step = 1.1 if ui.wheel_delta(event) > 0 else 1 / 1.1
        self.cam.zoom_by(step)
        self.request_redraw()

    def request_redraw(self):
        """把连续的鼠标事件合并成每帧一次重画。

        鼠标事件比一帧还密（Windows 上 120Hz 鼠标一秒能发几百个 Motion），
        以前每个事件都同步重画，事件越积越多，拖起来就是"跟不上手"。
        """
        if self._redraw_job is not None:
            return
        self._redraw_job = self.root.after_idle(self._redraw_idle)

    def _redraw_idle(self):
        self._redraw_job = None
        self.redraw()

    def _pick_index(self, x, y):
        """光标下最靠前的原子序号；隐藏原子不参与点选。"""
        if not self.mol or self._meta is None:
            return -1
        sx = self._meta["sx"]
        sy = self._meta["sy"]
        rr = self._meta["radius"]
        z = self._meta["z"]
        best, best_score = -1, 1e18
        for i in range(min(len(sx), self.mol.n_atoms())):
            if i in self.hidden:
                continue
            d = ((sx[i] - x) ** 2 + (sy[i] - y) ** 2) ** 0.5
            if d <= max(rr[i], 9.0):
                score = d - z[i] * 2.0
                if score < best_score:
                    best, best_score = i, score
        return best

    def _hit_bond(self, x, y, tol=4.0):
        """光标是否压在某根键上（键不是空白，按下去应该旋转而不是框选）。"""
        if not self.mol or self._meta is None:
            return False
        sx = self._meta["sx"]
        sy = self._meta["sy"]
        t2 = float(tol) * float(tol)
        for i, j in self.mol.bonds:
            if i in self.hidden or j in self.hidden:
                continue
            x1, y1 = float(sx[i]), float(sy[i])
            x2, y2 = float(sx[j]), float(sy[j])
            dx, dy = x2 - x1, y2 - y1
            l2 = dx * dx + dy * dy
            if l2 <= 1e-9:
                continue
            t = max(0.0, min(1.0, ((x - x1) * dx + (y - y1) * dy) / l2))
            px, py = x1 + t * dx, y1 + t * dy
            if (x - px) ** 2 + (y - py) ** 2 <= t2:
                return True
        return False

    def pick(self, x, y, ctrl=False, shift=False):
        """单击选中；Shift 追加/移除，Ctrl 保留旧语义，点空白清空。

        Ctrl 的旧语义：没选中时选一个；已选一个时把第二个加进来并测距
        （编辑页“Ctrl+单击第二个原子”成键仍可用）；已选多个时回到只选
        当前这一个，和旧版单击的兜底一致。
        """
        if not self.mol or self._meta is None:
            return
        best = self._pick_index(x, y)
        if best < 0:
            if shift:
                return
            if self.selection:
                self.selection = []
                self._sync_tree_selection()
                self.redraw()
                self.refresh_edit_ui()
                self._update_sel_status(extra=self.tr("ui.sel.cleared"))
            else:
                self._update_sel_status()
            return
        ctrl_add = False
        if shift:
            if best in self.selection:
                self.selection = [i for i in self.selection if i != best]
            else:
                self.selection = list(self.selection) + [best]
        elif ctrl and len(self.selection) == 1 and best not in self.selection:
            self.selection = [self.selection[0], best]
            ctrl_add = True
        else:
            self.selection = [best]
        self._sync_tree_selection()
        self.redraw()
        extra = None
        if not ctrl_add and best in self.selection:
            a = self.mol.atoms[best]
            extra = self.tr("status.pick", idx=best + 1, sym=a.sym,
                            cn=elements.cn_name(a.sym),
                            x=a.xyz[0], y=a.xyz[1], z=a.xyz[2])
        self._update_sel_status(extra=extra)
        # 选中变了，编辑页的「选中/删除/成键」状态要立刻跟上
        self.refresh_edit_ui()

    # ------------------------------------------------------------ 选择 / 隐藏 / 冻结
    def _sel_visible(self):
        """当前选中且未被隐藏的原子（按选择顺序）。"""
        if self.mol is None:
            return []
        n = self.mol.n_atoms()
        return [i for i in self.selection if 0 <= i < n and i not in self.hidden]

    def _selection_text(self):
        """状态栏用：2/3/4 原子的几何量 + 已选数 + 隐藏数。"""
        if self.mol is None:
            return ""
        sel = self._sel_visible()
        parts = []
        m = selection_measure(self.mol, sel)
        if m is not None:
            kind, value, idxs = m
            if kind == "distance":
                parts.append(self.tr("ui.sel.distance", i=idxs[0] + 1,
                                     j=idxs[1] + 1, d=value))
            elif kind == "angle":
                parts.append(self.tr("ui.sel.angle", i=idxs[0] + 1,
                                     j=idxs[1] + 1, k=idxs[2] + 1, a=value))
            else:
                parts.append(self.tr("ui.sel.dihedral", i=idxs[0] + 1,
                                     j=idxs[1] + 1, k=idxs[2] + 1,
                                     l=idxs[3] + 1, a=value))
        if sel:
            parts.append(self.tr("ui.sel.selected", n=len(sel)))
        if self.hidden:
            parts.append(self.tr("ui.sel.hidden", n=len(self.hidden)))
        return " ｜ ".join(parts)

    def _update_sel_status(self, extra=None):
        """把选择状态写进状态栏；没有选择也没有隐藏时保持原样。"""
        text = self._selection_text()
        if extra:
            text = extra + (" ｜ " + text if text else "")
        if text:
            self.set_status(text)
        return text

    def _remove_sel_box(self):
        try:
            self.canvas.delete("selbox")
        except tk.TclError:
            pass

    def _cancel_sel_box(self):
        self._sel_box = None
        if getattr(self, "canvas", None) is not None:
            self._remove_sel_box()

    def _draw_sel_box(self):
        box = self._sel_box
        if box is None:
            return
        self._remove_sel_box()
        self.canvas.create_rectangle(box["x0"], box["y0"],
                                     box["x1"], box["y1"],
                                     outline="#ffd24a", width=1,
                                     dash=(4, 3), tags="selbox")

    def _apply_box_selection(self, box):
        """矩形框选：只选投影中心落在框内、且未隐藏的原子。"""
        if self.mol is None or self._meta is None:
            return
        x0, x1 = sorted((box["x0"], box["x1"]))
        y0, y1 = sorted((box["y0"], box["y1"]))
        sx = self._meta["sx"]
        sy = self._meta["sy"]
        hits = [i for i in range(min(len(sx), self.mol.n_atoms()))
                if i not in self.hidden
                and x0 <= sx[i] <= x1 and y0 <= sy[i] <= y1]
        if box["add"]:
            merged = list(self.selection)
            seen = set(merged)
            for i in hits:
                if i not in seen:
                    merged.append(i)
                    seen.add(i)
            self.selection = merged
        else:
            self.selection = hits
        self._sync_tree_selection()
        self.redraw()
        if self.selection or self.hidden:
            self._update_sel_status()
        else:
            self.set_status(self.tr("ui.sel.cleared"))
        self.refresh_edit_ui()

    def select_all(self, event=None):
        """Ctrl+A：选中所有未隐藏的原子。"""
        if self._edit_key_blocked():
            return None
        if self.mol is None:
            return None
        self.selection = [i for i in range(self.mol.n_atoms())
                          if i not in self.hidden]
        self._sync_tree_selection()
        self.redraw()
        self.refresh_edit_ui()
        self._update_sel_status()
        return "break"

    def hide_selected(self):
        """H：只隐藏选中原子的显示，不改分子、不影响保存/导出。"""
        if self.mol is None:
            return 0
        sel = self._sel_visible()
        if not sel:
            self.set_status(self.tr("ui.sel.need_sel"))
            return 0
        self.hidden.update(sel)
        self.selection = [i for i in self.selection if i not in self.hidden]
        self._sync_tree_selection()
        self.redraw()
        self.refresh_edit_ui()
        self._update_sel_status(extra=self.tr("ui.sel.hide_done",
                                                  n=len(sel),
                                                  total=len(self.hidden)))
        return len(sel)

    def show_all_atoms(self):
        """Shift+H：取消所有隐藏。"""
        n = len(self.hidden)
        if not n:
            self.set_status(self.tr("ui.sel.none_hidden"))
            return 0
        self.hidden = set()
        if self.mol is not None:
            self.redraw()
            self.refresh_edit_ui()
        self.set_status(self.tr("ui.sel.shown", n=n))
        return n

    def on_key_hide(self, event=None):
        if self._edit_key_blocked():
            return None
        state = getattr(event, "state", 0) if event is not None else 0
        if state & 0x0004:          # Ctrl+H 不抢
            return None
        shift = bool(state & 0x0001) or (
            event is not None and getattr(event, "keysym", "") == "H")
        if shift:
            self.show_all_atoms()
        else:
            self.hide_selected()
        return "break"

    def toggle_freeze(self):
        """F：冻结/解冻选中原子（写入 Atom.frozen，可撤销）。"""
        if self.mol is None:
            return 0
        sel = self._sel_visible()
        if not sel:
            self.set_status(self.tr("ui.sel.need_sel"))
            return 0
        frozen_now = all(bool(getattr(self.mol.atoms[i], "frozen", False))
                         for i in sel)
        target = not frozen_now
        stack = self._edit_stack_ready()
        if stack is None:
            return 0
        label = self.tr("ui.sel.unfreeze_action" if target
                        else "ui.sel.freeze_action")
        with stack.edit(label):
            changed = edit_mod.set_frozen(self.mol, sel, target)
        if changed:
            self.redraw()
            self.refresh_edit_ui()
            key = "ui.sel.unfrozen" if target else "ui.sel.frozen"
            self.set_status(self.tr(key, n=changed))
        return changed

    def on_key_freeze(self, event=None):
        if self._edit_key_blocked():
            return None
        state = getattr(event, "state", 0) if event is not None else 0
        if state & 0x0004:          # Ctrl+F 留给别的用途
            return None
        self.toggle_freeze()
        return "break"

    def _sync_tree_selection(self):
        """画布上点中的原子，让右侧原子表也滚到那一行并高亮。

        以前只有"表格 → 画布"这一向，所以点原子时右边表格一点反应都没有。
        """
        if not self.mol or getattr(self, "tree", None) is None:
            return
        want = str(self.selection[0]) if self.selection else ""
        self._syncing_tree = True
        try:
            for iid in self.tree.selection():
                if iid != want:
                    self.tree.selection_remove(iid)
            for iid in self.tree.get_children():
                tags = self.tree.item(iid, "tags")
                if "sel" in tags and iid != want:
                    self.tree.item(iid, tags=[t for t in tags if t != "sel"])
            if want:
                if self.tree.selection() != (want,):
                    self.tree.selection_set(want)
                self.tree.see(want)
                self.tree.focus(want)
                self.tree.item(want, tags=["sel"])
        except tk.TclError:
            pass
        finally:
            self._syncing_tree = False

    def on_tree_select(self, _event=None):
        if getattr(self, "_syncing_tree", False):
            return
        sel = self.tree.selection()
        if not sel:
            return
        i = int(sel[0])
        # Tk 可能在 _syncing_tree 复位后才投递画布同步产生的选择事件。
        if self.selection[:1] == [i] and i not in self.hidden:
            return
        if i in self.hidden:       # 表里点隐藏原子 = 顺手恢复显示
            self.hidden.discard(i)
        self.selection = [i]
        self.redraw()
        self.refresh_edit_ui()
        self._update_sel_status()

    # ------------------------------------------------------------ 生成输入
    def _build_input_tab(self, tab):
        """勾选式生成输入：下拉表第一项是"自由编写"，下面是自动化选项。"""
        sp = self.sp
        tab.columnconfigure(0, weight=1)
        r = 0

        card, b = self._card(tab, "g_preset")
        card.grid(row=r, column=0, sticky="ew")
        r += 1
        self.cmb_g_preset = ui.Select(
            b, values=[p[1] for p in inputgen.PRESETS], index=0,
            width=sp(300), height=sp(32), bg=ui.BG_CARD,
            font=self._font(10), on_change=self.on_gen_preset)
        self.cmb_g_preset.pack(fill="x")

        self.gen_task_keys = [k for k, _, _ in inputgen.TASKS]
        self.gen_method_keys = [k for k, _ in inputgen.METHODS]
        self.gen_basis_keys = [k for k, _ in inputgen.BASES]
        self.gen_solvent_keys = [k for k, _ in inputgen.SOLVENTS]
        self.gen_solvent_model_keys = [k for k, _zh, _en in inputgen.SOLVENT_MODELS]
        task_names = ["几何优化 (Opt)", "频率 (Freq)", "优化+频率 (Opt Freq)",
                      "单点能 (SP)", "激发态 (TD)"]
        solvent_names = [zh for _, zh in inputgen.SOLVENTS]
        solvent_search = [zh + " " + key for key, zh in inputgen.SOLVENTS]
        model_names = [zh for _k, zh, _en in inputgen.SOLVENT_MODELS]

        card2, b2 = self._card(tab, "g_method")
        card2.grid(row=r, column=0, sticky="ew", pady=(sp(10), 0))
        r += 1
        b2.columnconfigure(1, weight=1)
        self.gen_cmbs = {}
        self.gen_labels = {}
        rows = (("task", "任务", task_names),
                ("method", "方法", self.gen_method_keys),
                ("basis", "基组", self.gen_basis_keys),
                ("solvent", "溶剂", solvent_names))
        for i, (key, text, values) in enumerate(rows):
            lbl = tk.Label(b2, bg=ui.BG_CARD, fg=ui.FG_DIM, text=text,
                           anchor="w", font=self._font(9), width=4)
            lbl.grid(row=i, column=0, sticky="w", pady=sp(3))
            if key == "solvent":
                box = tk.Frame(b2, bg=ui.BG_CARD)
                box.grid(row=i, column=1, sticky="ew", pady=sp(3))
                box.columnconfigure(1, weight=1)
                mdl = ui.Select(box, values=model_names, index=0,
                                width=sp(104), height=sp(30), bg=ui.BG_CARD,
                                font=self._font(10), on_change=self.on_gen_change)
                mdl.grid(row=0, column=0, sticky="w")
                sel = ui.Select(box, values=values, index=0, width=sp(120),
                                height=sp(30), bg=ui.BG_CARD,
                                font=self._font(10), on_change=self.on_gen_change,
                                searchable=True, search_keys=solvent_search,
                                search_hint=self.tr("ui.search"),
                                search_empty=self.tr("ui.no_match"))
                sel.grid(row=0, column=1, sticky="ew", padx=(sp(6), 0))
                self.gen_cmbs["solvent_model"] = mdl
            else:
                sel = ui.Select(b2, values=values, index=0, width=sp(220),
                                height=sp(30), bg=ui.BG_CARD,
                                font=self._font(10), on_change=self.on_gen_change)
                sel.grid(row=i, column=1, sticky="ew", pady=sp(3))
            self.gen_labels[key] = lbl
            self.gen_cmbs[key] = sel
        self.gen_cmbs["task"].current(2)      # 默认"优化+频率"

        # ---- 常用关键字
        card3, b3 = self._card(tab, "g_switches")
        card3.grid(row=r, column=0, sticky="ew", pady=(sp(10), 0))
        r += 1
        b3.columnconfigure(0, weight=1)
        self.gen_switch_vars = {}
        self.gen_checks = {}
        for i, (key, frag, tip) in enumerate(inputgen.SWITCHES):
            var = tk.BooleanVar(value=False)
            chk = ui.Check(b3, text=frag, variable=var, width=sp(300),
                           height=sp(26), bg=ui.BG_CARD,
                           font=self._font(9), command=self.on_gen_change)
            chk.grid(row=i, column=0, sticky="ew", pady=sp(1))
            chk.bind("<Enter>", lambda e, t=tip: self.set_status(t))
            self.gen_switch_vars[key] = var
            self.gen_checks[key] = chk

        # ---- 资源 + route + 按钮
        card4, b4 = self._card(tab, "g_route")
        card4.grid(row=r, column=0, sticky="ew", pady=(sp(10), 0))
        r += 1
        res = tk.Frame(b4, bg=ui.BG_CARD)
        res.pack(fill="x")
        tk.Label(res, bg=ui.BG_CARD, fg=ui.FG_DIM, text="内存",
                 font=self._font(9)).pack(side="left")
        self.var_gen_mem = tk.StringVar(value="2GB")
        self._entry(res, self.var_gen_mem, width=7).pack(side="left", padx=(sp(6), sp(14)))
        tk.Label(res, bg=ui.BG_CARD, fg=ui.FG_DIM, text="核数",
                 font=self._font(9)).pack(side="left")
        self.var_gen_nproc = tk.StringVar(value="8")
        self._entry(res, self.var_gen_nproc, width=4).pack(side="left", padx=(sp(6), 0))

        self.var_gen_extra = tk.StringVar(value="")
        self.lbl_g_extra = tk.Label(b4, bg=ui.BG_CARD, fg=ui.FG_DIM,
                                    text="其它关键字（可直接手写）", anchor="w",
                                    font=self._font(9))
        self.lbl_g_extra.pack(fill="x", pady=(sp(10), sp(4)))
        self.ent_g_extra = self._entry(b4, self.var_gen_extra, width=20)
        self.ent_g_extra.pack(fill="x")
        self.ent_g_extra.bind("<KeyRelease>", self.on_gen_change)

        self.lbl_g_route = tk.Label(b4, bg=ui.BG_CARD, fg=ui.FG_DIM,
                                    text="route 行（可以直接改）", anchor="w",
                                    font=self._font(9))
        self.lbl_g_route.pack(fill="x", pady=(sp(10), sp(4)))
        box = tk.Frame(b4, bg=ui.BG_CARD)
        box.pack(fill="both", expand=True)
        self.txt_gen_route = self._text(box, height=5)
        sb = self._vscroll(box, self.txt_gen_route)
        self.txt_gen_route.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y", padx=(sp(4), 0))

        # ---- 自由写：任意关键字直接补进 route（不经过"按选项刷新"）
        self.lbl_g_snippet = tk.Label(
            b4, bg=ui.BG_CARD, fg=ui.FG_DIM, anchor="w",
            text="自己写：任意关键字，回车就补到 route 末尾", font=self._font(9))
        self.lbl_g_snippet.pack(fill="x", pady=(sp(10), sp(4)))
        snip = tk.Frame(b4, bg=ui.BG_CARD)
        snip.pack(fill="x")
        self.var_gen_snippet = tk.StringVar(value="")
        self.ent_g_snippet = self._entry(snip, self.var_gen_snippet, width=20)
        self.ent_g_snippet.pack(side="left", fill="x", expand=True, ipady=sp(2))
        self.ent_g_snippet.bind("<Return>", self.on_gen_append_snippet)
        self.btn_g_append = ui.Button(snip, text="加入 route", kind="primary",
                                      width=sp(104), height=sp(30),
                                      bg=ui.BG_CARD, font=self._font(9),
                                      command=self.on_gen_append_snippet)
        self.btn_g_append.pack(side="left", padx=(sp(6), 0))

        copy = tk.Frame(b4, bg=ui.BG_CARD)
        copy.pack(fill="x", pady=(sp(6), 0))
        self.btn_g_copy_route = ui.Button(copy, text="复制 route",
                                          width=sp(120), height=sp(28),
                                          bg=ui.BG_CARD, font=self._font(9),
                                          command=self.on_gen_copy_route)
        self.btn_g_copy_route.pack(side="left")
        self.btn_g_copy_gjf = ui.Button(copy, text="复制完整输入",
                                        width=sp(136), height=sp(28),
                                        bg=ui.BG_CARD, font=self._font(9),
                                        command=self.on_gen_copy_gjf)
        self.btn_g_copy_gjf.pack(side="left", padx=(sp(6), 0))

        btns = tk.Frame(b4, bg=ui.BG_CARD)
        btns.pack(fill="x", pady=(sp(10), 0))
        btns.columnconfigure(0, weight=1)
        btns.columnconfigure(1, weight=1)
        self.btn_g_refresh = ui.Button(btns, text="按选项刷新", kind="primary",
                                       width=sp(120), height=sp(32),
                                       bg=ui.BG_CARD, font=self._font(10),
                                       command=self.on_gen_change)
        self.btn_g_refresh.grid(row=0, column=0, sticky="ew", padx=(0, sp(6)))
        self.btn_g_save = ui.Button(btns, text="另存为…", width=sp(110),
                                    height=sp(32), bg=ui.BG_CARD,
                                    font=self._font(10),
                                    command=self.on_gen_save)
        self.btn_g_save.grid(row=0, column=1, sticky="ew")
        self.btn_g_write = ui.Button(btns, text="写回当前文件（覆盖）",
                                     kind="ghost", width=sp(240),
                                     height=sp(30), bg=ui.BG_CARD,
                                     font=self._font(9),
                                     command=self.on_gen_writeback)
        self.btn_g_write.grid(row=1, column=0, columnspan=2, sticky="ew",
                              pady=(sp(8), 0))

    def _gen_set_combo(self, key, value, keys):
        try:
            self.gen_cmbs[key].current(keys.index(value))
        except (ValueError, AttributeError):
            pass

    def _gen_sync_checks(self):
        for c in self.gen_checks.values():
            c.refresh()

    def on_gen_preset(self, _event=None):
        idx = self.cmb_g_preset.current()
        if idx <= 0:
            self.on_gen_change()
            return
        settings = inputgen.PRESETS[idx][2] or {}
        self._gen_set_combo("task", settings.get("task"), self.gen_task_keys)
        self._gen_set_combo("method", settings.get("method"), self.gen_method_keys)
        self._gen_set_combo("basis", settings.get("basis"), self.gen_basis_keys)
        if "solvent" in settings:
            self._gen_set_combo("solvent", settings.get("solvent"), self.gen_solvent_keys)
            self._gen_set_combo("solvent_model",
                                settings.get("solvent_model", "IEF-PCM"),
                                self.gen_solvent_model_keys)
        want = set(settings.get("switches") or [])
        for key, var in self.gen_switch_vars.items():
            var.set(key in want)
        self._gen_sync_checks()
        self.on_gen_change()

    def _gen_settings(self):
        def pick(key, keys, default=0):
            i = self.gen_cmbs[key].current()
            return keys[i] if 0 <= i < len(keys) else keys[default]
        return dict(task=pick("task", self.gen_task_keys),
                    method=pick("method", self.gen_method_keys),
                    basis=pick("basis", self.gen_basis_keys),
                    solvent=pick("solvent", self.gen_solvent_keys),
                    solvent_model=pick("solvent_model",
                                       self.gen_solvent_model_keys),
                    switches=[k for k, v in self.gen_switch_vars.items() if v.get()],
                    extra=self.var_gen_extra.get())

    def on_gen_change(self, _event=None):
        settings = self._gen_settings()
        if "solvent" in self.gen_cmbs:
            self.gen_cmbs["solvent"].set_enabled(
                bool(settings.get("solvent_model")))
        route = inputgen.build_route(**settings)
        self.txt_gen_route.delete("1.0", "end")
        self.txt_gen_route.insert("1.0", route)
        self.set_status(inputgen.describe(route))

    def _gen_route_text(self):
        return self.txt_gen_route.get("1.0", "end").strip()

    def _gen_set_route_text(self, text):
        self.txt_gen_route.delete("1.0", "end")
        self.txt_gen_route.insert("1.0", text)

    def on_gen_append_snippet(self, _event=None):
        """自由写：把输入框里的文字原样补到 route 末尾。"""
        s = self.var_gen_snippet.get().strip()
        if not s:
            self.set_status("先在上面的框里写点东西，再按回车。")
            return "break"
        cur = self._gen_route_text()
        self._gen_set_route_text((cur + " " + s).strip() if cur else s)
        self.var_gen_snippet.set("")
        self.set_status("已加入 route：" + s)
        self.ent_g_snippet.focus_set()
        return "break"

    def _to_clipboard(self, text, note):
        self.root.clipboard_clear()
        self.root.clipboard_append(text)
        self.set_status(note)

    def on_gen_copy_route(self):
        route = self._gen_route_text()
        if not route:
            self.set_status("route 是空的，没有可复制的内容。")
            return
        self._to_clipboard(route, "route 已复制到剪贴板（%d 字符）" % len(route))

    def on_gen_copy_gjf(self):
        if not self.mol or not self.mol.atoms:
            self.on_gen_copy_route()
            return
        route, text = self._gen_gjf_text()
        if not route:
            self.set_status("route 是空的，没有可复制的内容。")
            return
        self._to_clipboard(text, "完整输入已复制到剪贴板（%d 行）" % text.count("\n"))

    def _gen_gjf_text(self):
        route = self._gen_route_text()
        if not route:
            return None, None
        mem = self.var_gen_mem.get().strip() or "2GB"
        try:
            nproc = int(self.var_gen_nproc.get().strip() or 8)
        except ValueError:
            nproc = 8
        return route, inputgen.compose_gjf(self.mol, route, mem=mem, nproc=nproc)

    def on_gen_save(self):
        if not self.mol or not self.mol.atoms:
            messagebox.showinfo(self.tr("dialog.error"), self.tr("edit.no_mol"))
            return
        route, text = self._gen_gjf_text()
        if not route:
            messagebox.showinfo(self.tr("dialog.error"), "route 行是空的。")
            return
        base = os.path.splitext(os.path.basename(self.mol.path or "input.gjf"))[0]
        path = filedialog.asksaveasfilename(
            title="另存为 Gaussian 输入",
            defaultextension=".gjf",
            initialfile=base + "_new.gjf",
            filetypes=[("Gaussian 输入", "*.gjf *.com"), ("All files", "*.*")],
        )
        if not path:
            return
        try:
            with open(path, "w", encoding="utf-8", newline="\n") as fh:
                fh.write(text)
        except OSError as exc:
            messagebox.showerror(self.tr("dialog.error"), str(exc))
            return
        self.set_status("已生成输入文件：" + path)

    def on_gen_writeback(self):
        if not self.mol or not self.mol.atoms or not self.mol.path:
            messagebox.showinfo(self.tr("dialog.error"), "先打开一个结构文件。")
            return
        route, text = self._gen_gjf_text()
        if not route:
            return
        if not messagebox.askyesno(
                "确认",
                "会用新的 route 覆盖：\n%s\n\n原文件会被替换（建议先用「另存为」）。继续？"
                % self.mol.path):
            return
        try:
            with open(self.mol.path, "w", encoding="utf-8", newline="\n") as fh:
                fh.write(text)
        except OSError as exc:
            messagebox.showerror(self.tr("dialog.error"), str(exc))
            return
        self.open(self.mol.path, quiet=True)
        self.set_status("已写回：" + self.mol.path)

    def gen_load_from_mol(self):
        """打开文件后，把文件里现有的 route 反填到面板上。"""
        if not self.mol:
            return
        info = inputgen.parse_route(self.mol.route)
        self._gen_set_combo("task", info["task"], self.gen_task_keys)
        self._gen_set_combo("method", info["method"], self.gen_method_keys)
        self._gen_set_combo("basis", info["basis"], self.gen_basis_keys)
        self._gen_set_combo("solvent", info["solvent"], self.gen_solvent_keys)
        self._gen_set_combo("solvent_model", info.get("solvent_model", ""),
                            self.gen_solvent_model_keys)
        want = set(info["switches"])
        for key, var in self.gen_switch_vars.items():
            var.set(key in want)
        self.var_gen_extra.set(info["extra"])
        self.gen_cmbs["solvent"].set_enabled(bool(info.get("solvent_model")))
        self.txt_gen_route.delete("1.0", "end")
        self.txt_gen_route.insert("1.0", self.mol.route or "")
        for hdr in self.mol.header:
            if hdr.lower().startswith("%mem"):
                self.var_gen_mem.set(hdr.split("=", 1)[-1])
            elif hdr.lower().startswith("%nproc"):
                self.var_gen_nproc.set(hdr.split("=", 1)[-1])

    # ------------------------------------------------------------ 读结果
    def on_open_result(self):
        path = filedialog.askopenfilename(
            title=self.tr("dialog.open_result"),
            filetypes=[(self.tr("dialog.resultfilter"), "*.out *.log"),
                       ("All files", "*.*")],
        )
        if path:
            self.load_result(path)

    def open_any(self, path):
        """按扩展名分派：.out/.log 当结果读，其它当结构读。"""
        if path.lower().endswith((".out", ".log")):
            return self.load_result(path)
        return self.open(path)

    def load_result(self, path, switch=True):
        try:
            info = gout.parse(path)
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror(self.tr("dialog.error"),
                                 "%s\n\n%s" % (path, exc))
            return False
        self.res_info = info
        self.res_path = path
        self._fill_result()
        if switch:
            self.tabs.select(2)
        self.set_status(self.tr("status.result",
                                name=os.path.basename(path),
                                state=self._res_state_text(info),
                                code=gout.exit_code(info)))
        return True

    def _res_state_text(self, info):
        if info.get("error"):
            return self.tr("res.state_err")
        if info.get("normal_termination"):
            return self.tr("res.state_ok")
        return self.tr("res.state_open")

    def _fill_result(self):
        info = self.res_info
        tr = self.tr
        if not info:
            self.lbl_res_name.configure(text=tr("res.none"))
            for _key, (_k, v) in self.res_labels.items():
                v.configure(text="—", fg=ui.FG_TEXT)
            self._set_text(self.txt_res_err, "")
            self._set_text(self.txt_res_route, "")
            return

        state = self._res_state_text(info)
        color = (ui.BAD_COLOR if info.get("error")
                 else ui.OK_COLOR if info.get("normal_termination")
                 else ui.WARN_COLOR)
        self.lbl_res_name.configure(text=os.path.basename(info.get("file") or ""))
        self.res_labels["state"][1].configure(text=state, fg=color)
        self.res_labels["version"][1].configure(text=info.get("version") or "—")
        self.res_labels["cpu"][1].configure(text=info.get("cpu_time") or "—")

        def energy(key):
            v = info.get(key)
            return ("%.8f a.u." % v) if v is not None else "—"

        scf = energy("energy")
        if info.get("energy") is not None and info.get("energy_label"):
            scf += "  (%s)" % info["energy_label"]
        self.res_labels["scf"][1].configure(text=scf)
        self.res_labels["mp2"][1].configure(text=energy("mp2_energy"))
        self.res_labels["zpe"][1].configure(text=energy("e_zpve"))
        self.res_labels["free"][1].configure(text=energy("e_thermal_free"))

        want_opt = bool((info.get("requested") or {}).get("opt"))
        if want_opt:
            self.res_labels["steps"][1].configure(
                text=tr("res.steps_fmt", n=info.get("opt_steps", 0)))
            self.res_labels["converged"][1].configure(
                text=tr("res.yes") if info.get("converged") else tr("res.no"),
                fg=ui.FG_TEXT if info.get("converged") else ui.WARN_COLOR)
        else:
            self.res_labels["steps"][1].configure(text="—")
            self.res_labels["converged"][1].configure(text="—", fg=ui.FG_TEXT)

        freqs = info.get("frequencies") or []
        imag = info.get("imaginary") or []
        if freqs:
            self.res_labels["freq"][1].configure(text=tr("res.freq_fmt", n=len(freqs)))
            imag_txt = tr("res.imag_fmt", n=len(imag))
            if imag:
                imag_txt += "：" + ", ".join("%.1f" % f for f in imag[:6])
            self.res_labels["imag"][1].configure(
                text=imag_txt, fg=ui.BAD_COLOR if imag else ui.FG_TEXT)
        else:
            self.res_labels["freq"][1].configure(text="—")
            self.res_labels["imag"][1].configure(text="—", fg=ui.FG_TEXT)

        diag = []
        if info.get("error"):
            diag.append(info["error"])
        for p in (info.get("problems") or []):
            if p != info.get("error"):
                diag.append(p)
        self._set_text(self.txt_res_err,
                       "\n".join(diag) if diag else tr("res.err_none"))
        self._set_text(self.txt_res_route, info.get("route") or "—")

    def _set_text(self, widget, text):
        widget.configure(state="normal")
        widget.delete("1.0", "end")
        widget.insert("1.0", text or "")
        widget.configure(state="disabled")

    def on_copy_result(self):
        if not self.res_info:
            self.set_status(self.tr("res.none"))
            return
        text = gout.summary(self.res_info)
        self._to_clipboard(text, "结果摘要已复制到剪贴板（%d 字符）" % len(text))

    def _autoload_result_if_current(self, mol, path):
        if self.mol is mol:          # 这一毫秒里又打开了别的文件，就别读了
            self._autoload_result(path)

    def _autoload_result(self, path):
        """打开结构时，如果旁边有同名 .out/.log，就顺手把结果读进来。"""
        base = os.path.splitext(path)[0]
        for ext in (".out", ".log"):
            cand = base + ext
            if os.path.isfile(cand):
                self.load_result(cand, switch=False)
                return

    # ------------------------------------------------------------ 编辑
    def _edit_stack_ready(self):
        """撤销栈跟着当前分子走：换了分子就重建，并把当时的结构当作"已保存"。"""
        if self.mol is None:
            self._edit_stack = None
            self._edit_snap = None
            return None
        if self._edit_stack is None or self._edit_stack.mol is not self.mol:
            self._edit_stack = edit_mod.EditStack(self.mol)
            self._edit_stack.on_change = self._on_edit_change
            self._edit_snap = edit_mod.snapshot(self.mol)
        return self._edit_stack

    def is_dirty(self):
        """内存里的结构是否与磁盘上的（打开/写回时的）不一样。"""
        if self.mol is None or self._edit_snap is None:
            return False
        return edit_mod.snapshot(self.mol) != self._edit_snap

    def _mark_saved(self):
        if self.mol is not None:
            self._edit_snap = edit_mod.snapshot(self.mol)
        self.refresh_edit_ui()
        self._update_title()

    def _update_title(self):
        """标题加 ♦ 表示有未保存的修改（切换语言也会重算）。"""
        title = self.tr("app.title")
        if self.is_dirty():
            title += " ♦"
        self.root.title(title)

    def _on_edit_change(self, _mol, label):
        """撤销栈每次提交都会回调到这里：状态栏 + 标题 + 编辑页一起刷新。"""
        self._uff_generation += 1
        self._drop_uff_preview()
        if label.startswith("撤销："):
            text = self.tr("edit.undo_now", name=label[3:])
        elif label.startswith("重做："):
            text = self.tr("edit.redo_now", name=label[3:])
        else:
            text = self.tr("edit.status", action=label)
        self.set_status(text)
        self._update_title()
        self.refresh_edit_ui()

    def refresh_edit_ui(self):
        panel = getattr(self, "edit_panel", None)
        if self.mol is not None and not self.mol.atoms:
            self.request_redraw()
        if panel is not None:
            panel.set_element(self._edit_sym)
            panel.sync_state()

    def _after_edit_ui(self):
        """结构变了之后：原子表、信息卡、画布、编辑页一起跟上。"""
        self.stop_vibration(redraw=False, quiet=True)
        if self.mol is not None:
            n = self.mol.n_atoms()
            self.selection = [i for i in self.selection if 0 <= i < n]
            self.hidden = {i for i in self.hidden if 0 <= i < n}
            if not n:
                self.cam.fit(self.mol)
                self.cam.zoom = 0.28
            self.hbonds = self.mol.hbonds()
        else:
            self.hidden = set()
        self.fill_tree()
        self._sync_tree_selection()
        self.show_info()
        self.redraw()
        self.refresh_edit_ui()
        self._update_sel_status()

    # ---------- 开关 ----------
    def toggle_edit(self, force=None):
        """顶栏「编辑」开关：开=拖原子，关=只转视角。"""
        on = (not self._edit_on) if force is None else bool(force)
        self._edit_on = on
        if not on:
            self._edit_place = False
        if hasattr(self, "btn_edit"):
            self.btn_edit.set_checked(on)
            self.btn_edit.configure_text(
                self.tr("edit.toggle_on") if on else self.tr("edit.toggle_off"))
        self.set_status(self.tr("edit.mode_on") if on else self.tr("edit.mode_off"))
        self.refresh_edit_ui()

    # ---------- 元素 / 加原子 ----------
    def edit_pick_element(self, sym):
        """放置时只切换下一原子的元素，退出放置后可修改选中原子。"""
        sym = elements.norm(sym)
        if not elements.is_element(sym):
            return
        self._edit_sym = sym
        stack = self._edit_stack_ready()
        n = 0
        if self.mol is not None and stack is not None and not self._edit_place:
            idxs = [i for i in self.selection if 0 <= i < self.mol.n_atoms()]
            if idxs:
                with stack.edit(self.tr("edit.label.element")):
                    for i in idxs:
                        edit_mod.set_element(self.mol, i, sym)
                n = len(idxs)
        if n:
            self._after_edit_ui()
            self.set_status(self.tr("edit.element_done", n=n, sym=sym,
                                    cn=elements.cn_name(sym)))
        else:
            self.refresh_edit_ui()
            self.set_status(self.tr("edit.element_sel", sym=sym,
                                    cn=elements.cn_name(sym)))

    def edit_arm_place(self):
        """「加原子」：进入/退出待放置状态（点画布落原子）。"""
        if self.mol is None:
            self.set_status(self.tr("edit.no_mol"))
            return
        if not self._edit_on:
            self.toggle_edit(True)
        self._edit_place = not self._edit_place
        if self._edit_place:
            self.set_status(self.tr("edit.place_on", sym=self._edit_sym))
        else:
            self.set_status(self.tr("edit.place_off"))
        self.refresh_edit_ui()

    def edit_escape(self, event=None):
        """Esc：先取消框选，再退出放置模式，最后清空选中。"""
        if self._sel_box is not None:
            self._cancel_sel_box()
            self._drag = None
            return "break"
        if self._edit_place:
            self._edit_place = False
            self.refresh_edit_ui()
            self.set_status(self.tr("edit.place_off"))
            return "break"
        if self.selection:
            self.selection = []
            self._sync_tree_selection()
            self.redraw()
            self.refresh_edit_ui()
            self._update_sel_status(extra=self.tr("ui.sel.cleared"))
            return "break"
        return None

    # ---------- 投影数学（与 render.project 保持一致） ----------
    def _atom_depth(self, i):
        """原子在相机坐标里的 z（透视深度）。"""
        p = np.asarray(self.mol.atoms[i].xyz, dtype=float)
        return float(((p - self.cam.center) @ self.cam.rotation().T)[2])

    def _proj_scale(self, w, h, depth=0.0):
        """屏幕像素 / 埃，含透视因子。"""
        rmol = max(self.mol.radius(), 1.0)
        base = self.cam.zoom * min(w, h) / (1.95 * rmol)
        d = max(self.cam.dist, rmol * 2.0)
        f = d / max(d - depth, d * 0.55)
        return f * base

    def screen_to_world(self, x, y, depth=None):
        """画布坐标 → 世界坐标（depth 指定该点所在平面，None 用选中原子）。"""
        if self.mol is None:
            return None
        c = self.canvas
        w = max(c.winfo_width(), 2)
        h = max(c.winfo_height(), 2)
        if depth is None:
            depth = self._atom_depth(self.selection[0]) if len(self.selection) == 1 else 0.0
        scale = self._proj_scale(w, h, depth)
        if abs(scale) < 1e-9:
            return None
        q0 = (x - w * 0.5 - self.cam.panx) / scale
        q1 = -(y - h * 0.5 - self.cam.pany) / scale
        R = self.cam.rotation()
        return np.asarray(self.cam.center, dtype=float) + R.T @ np.array([q0, q1, depth])

    def edit_place_at(self, x, y):
        """在画布点处放一个原子；离选中原子够近就自动连一条单键。"""
        if self.mol is None:
            self.set_status(self.tr("edit.no_mol"))
            return False
        stack = self._edit_stack_ready()
        if stack is None:
            return False
        partner = self.selection[0] if len(self.selection) == 1 else None
        depth = self._atom_depth(partner) if partner is not None else None
        pos = self.screen_to_world(x, y, depth)
        if pos is None:
            return False
        bonds = []
        if partner is not None:
            a = self.mol.atoms[partner]
            limit = elements.cov(a.sym) + elements.cov(self._edit_sym) + 0.45
            if float(np.linalg.norm(pos - np.asarray(a.xyz, dtype=float))) <= limit:
                bonds = [(partner, 1)]
        try:
            with stack.edit(self.tr("edit.label.add")):
                new_i = edit_mod.add_atom(self.mol, self._edit_sym, pos, bonds=bonds)
        except edit_mod.EditError as exc:
            self.set_status(str(exc))
            return False
        self.selection = [new_i]
        self._after_edit_ui()
        self.set_status(self.tr("edit.place_on", sym=self._edit_sym))
        return True

    # ---------- 删除 / 成键 ----------
    def _edit_key_blocked(self):
        """焦点在输入框里时，别抢 Delete、Ctrl+Z 这些键。

        原子表（Treeview）不算输入框：在表里选中原子后按 Delete 也应该能删，
        否则用户会以为快捷键坏了。
        """
        try:
            w = self.root.focus_get()
        except (KeyError, tk.TclError):
            return False
        if w is None:
            return False
        try:
            return w.winfo_class() in ("Entry", "TEntry", "Text", "Spinbox",
                                       "TCombobox")
        except tk.TclError:
            return False

    def edit_delete_selected(self, event=None):
        """删除选中的原子（Delete / Backspace / 按钮）。"""
        if event is not None and self._edit_key_blocked():
            return None
        if not self._edit_on:
            if event is not None and self.selection:
                self.set_status(self.tr("edit.off_hint"))
                return "break"
            return None
        if self._edit_drag is not None:
            self._end_atom_drag()
            self._drag = None
        if self.mol is None or not self.selection:
            if event is not None and self._edit_on:
                self.set_status(self.tr("edit.need_sel"))
                return "break"
            return None
        sel = [i for i in self.selection if 0 <= i < self.mol.n_atoms()]
        if not sel:
            self.selection = []
            self.refresh_edit_ui()
            return None
        stack = self._edit_stack_ready()
        try:
            with stack.edit(self.tr("edit.label.delete")):
                n = edit_mod.delete_atoms(self.mol, sel, allow_empty=True)
        except edit_mod.EditError as exc:
            self.set_status(str(exc))
            return "break"
        removed = set(sel)
        self.hidden = {new for new, old in enumerate(
            i for i in range(self.mol.n_atoms() + n) if i not in removed
        ) if old in self.hidden}
        self.selection = []
        if not self.mol.atoms:
            self._edit_place = True
        self._after_edit_ui()
        self.set_status(self.tr("edit.del_done", n=n))
        return "break"

    def _edit_pair(self):
        """成键/断键都要求正好选中两个原子。"""
        if self.mol is None:
            self.set_status(self.tr("edit.no_mol"))
            return None
        sel = [i for i in self.selection if 0 <= i < self.mol.n_atoms()]
        if len(sel) != 2 or sel[0] == sel[1]:
            self.set_status(self.tr("edit.bond_need2"))
            self.refresh_edit_ui()
            return None
        return int(sel[0]), int(sel[1])

    def _bond_order(self, i, j):
        """当前键级；没有键返回 0。"""
        key = (min(i, j), max(i, j))
        if key not in {(min(a, b), max(a, b)) for a, b in self.mol.bonds}:
            return 0
        orders = getattr(self.mol, "bond_orders", None) or {}
        return int(orders.get(key, 1))

    def edit_cycle_bond(self):
        """成键：无 → 单 → 双 → 三 → 单。"""
        pair = self._edit_pair()
        if pair is None:
            return
        i, j = pair
        cur = self._bond_order(i, j)
        nxt = 1 if cur == 0 else (2 if cur == 1 else (3 if cur == 2 else 1))
        stack = self._edit_stack_ready()
        with stack.edit(self.tr("edit.label.bond")):
            edit_mod.set_bond_order(self.mol, i, j, nxt)
        self._after_edit_ui()
        self.set_status(self.tr("edit.bond_made", i=i + 1, j=j + 1, order=nxt))

    def edit_remove_bond(self):
        """断键：两个原子之间的键直接删掉。"""
        pair = self._edit_pair()
        if pair is None:
            return
        i, j = pair
        stack = self._edit_stack_ready()
        with stack.edit(self.tr("edit.label.unbond")):
            ok = edit_mod.remove_bond(self.mol, i, j)
        self._after_edit_ui()
        if ok:
            self.set_status(self.tr("edit.unbond_done", i=i + 1, j=j + 1))
        else:
            self.set_status(self.tr("edit.unbond_none", i=i + 1, j=j + 1))

    # ---------- 结构工具：补氢 / UFF 预优化 / 清理重叠 ----------
    def _struct_tool_stack(self):
        """三个结构工具的公共前提：有分子、不在拖动 / 放置中，撤销栈就绪。"""
        if self.mol is None:
            self.set_status(self.tr("edit.no_mol"))
            return None
        if self._edit_drag is not None or self._edit_ctx is not None:
            self.set_status(self.tr("edit.struct_busy"))
            return None
        return self._edit_stack_ready()

    def _struct_tool_done(self):
        """结构工具改完后的统一收尾：置脏 + 原子表 / 信息卡 / 画布 / 编辑页一起刷新。"""
        self.mol.bonds_from_file = False
        self._after_edit_ui()
        self._update_title()

    def _struct_panel(self, key, warn=False, **kw):
        """在编辑页的结果行留一份（换语言会自动重画，不会留着旧语言的句子）。"""
        panel = getattr(self, "edit_panel", None)
        if panel is not None:
            panel.set_struct_result(key, warn=warn, **kw)

    def edit_insert_fragment(self, key):
        """插入片段：选中 1 个原子时接到它上面，否则放到分子旁边。"""
        if self.mol is None:
            self.set_status(self.tr("edit.no_mol"))
            return False
        try:
            frag = fragments.get(key)
        except KeyError:
            self.set_status(self.tr("edit.struct_error", error="unknown fragment: %s" % key))
            return False
        if not self._edit_on:
            self.toggle_edit(True)
        stack = self._struct_tool_stack()
        if stack is None:
            return False
        sel = [i for i in self.selection if 0 <= i < self.mol.n_atoms()]
        center = np.asarray(self.mol.centroid(), dtype=float)
        bond_to = None
        if len(sel) == 1:
            bond_to = sel[0]
            atom = self.mol.atoms[bond_to]
            vec = np.asarray(atom.xyz, dtype=float) - center
            norm = float(np.linalg.norm(vec))
            if norm < 1e-6:
                vec = np.array([1.0, 0.0, 0.0])
            else:
                vec = vec / norm
            dist = (elements.cov(atom.sym)
                    + elements.cov(frag.symbols[frag.anchor]) + 0.25)
            origin = np.asarray(atom.xyz, dtype=float) + vec * dist
        elif self.mol.n_atoms():
            anchor = np.asarray(frag.coords[frag.anchor], dtype=float)
            frag_r = max(float(np.linalg.norm(np.asarray(c, dtype=float) - anchor))
                         for c in frag.coords)
            origin = center + np.array([self.mol.radius() + frag_r + 1.0, 0.0, 0.0])
        else:
            origin = np.zeros(3)
        try:
            with stack.edit(self.tr("edit.frag_label", name=frag.name(self.lang))):
                new = edit_mod.insert_fragment(self.mol, frag, origin, bond_to=bond_to)
        except Exception as exc:                      # noqa: BLE001 - 出错要让用户看见
            self.set_status(self.tr("edit.struct_error", error=exc))
            return False
        self._edit_place = False
        if len(new) == self.mol.n_atoms():
            self.cam.fit(self.mol)
            self.cam.zoom = 0.76
        self.selection = [new[frag.anchor]]
        self._struct_tool_done()
        self.set_status(self.tr("edit.frag_done", name=frag.name(self.lang),
                                n=len(new)))
        return True

    def edit_add_hydrogens(self):
        """补氢：按价键给缺氢的重原子补 H，整批算一次撤销。"""
        stack = self._struct_tool_stack()
        if stack is None:
            return False
        try:
            todo = valence.implicit_hydrogens(self.mol)
            if not todo:
                self.set_status(self.tr("edit.hadd_none"))
                self._struct_panel("edit.struct_hadd_none")
                return False
            with stack.edit(self.tr("edit.label.hadd")):
                added = valence.add_hydrogens(self.mol)
        except Exception as exc:                      # noqa: BLE001 - 出错要让用户看见
            self.set_status(self.tr("edit.struct_error", error=exc))
            return False
        if not added:
            self.set_status(self.tr("edit.hadd_none"))
            self._struct_panel("edit.struct_hadd_none")
            return False
        self._struct_tool_done()
        total = self.mol.n_atoms()
        self.set_status(self.tr("edit.hadd_done", n=len(added), total=total))
        self._struct_panel("edit.struct_hadd_res", n=len(added),
                           total=total, bonds=len(self.mol.bonds))
        return True

    def _uff_job_busy(self):
        comp = getattr(self, "compute_panel", None)
        scan = getattr(self, "scan_panel", None)
        return bool(getattr(self, "_closing", False) or
                    any(getattr(p, "_running", False) or getattr(p, "_cancelling", False)
                        for p in (comp, scan)))

    def _uff_context(self):
        comp = getattr(self, "compute_panel", None)
        scan = getattr(self, "scan_panel", None)
        selections = []
        for n in ("var_charge", "var_mult", "var_method", "var_basis", "var_site_model"):
            var = getattr(comp, n, None)
            get = getattr(var, "get", None)
            selections.append(str(get()) if callable(get) else None)
        return (getattr(self, "_uff_generation", 0), self._uff_job_busy(),
                (id(comp), getattr(comp, "_job_id", ""), getattr(comp, "_job_dir", ""),
                 id(getattr(comp, "_state_mol", None))),
                (id(scan), getattr(scan, "_job_id", "")), tuple(selections))

    def _drop_uff_preview(self):
        win = getattr(self, "_uff_preview_dialog", None)
        self._uff_pending = None
        self._uff_preview_dialog = None
        if win is not None:
            try:
                win.destroy()
            except tk.TclError:
                pass

    def _uff_report(self, result, message, *, warn=False):
        def fmt(x):
            return "—" if x is None else f"{x:.5g}"
        reason = self.tr("edit.uff_reason_" + result["reason"])
        self.set_status(self.tr(message, reason=reason))
        self._struct_panel("edit.uff_diagnostics", warn=warn, status=self.tr(message, reason=reason),
            gradient=fmt(result.get("max_grad")), full=fmt(result.get("full_max_grad")),
            e0=fmt(result.get("initial_energy")), e1=fmt(result.get("energy")),
            steps=result.get("steps", 0))

    def _start_uff_preopt(self, preserve_pose):
        stack = self._struct_tool_stack()
        if stack is None:
            return False
        if self._uff_job_busy():
            self.set_status(self.tr("edit.uff_job_busy"))
            return False
        self._drop_uff_preview()
        mol = self.mol
        try:
            context = self._uff_context()
            stamp = uff_preview.molecule_stamp(mol)
            result = (uff_preview.preserve_fragment_pose(mol) if preserve_pose
                      else uff.relax(mol, inplace=False))
            if self.mol is not mol or context != self._uff_context() or stamp != uff_preview.molecule_stamp(mol):
                self.set_status(self.tr("edit.uff_stale"))
                return False
            if not result["previewable"]:
                if result.get("converged"):
                    self._uff_report(result,"edit.uff_unchanged")
                    return True
                if result.get("internal_converged"):
                    self._uff_report(result,"edit.uff_internal_unchanged")
                    return True
                self._uff_report(result, "edit.uff_no_candidate", warn=True)
                return False
            ticket = uff_preview.preview(mol, stamp, context, result, "pose" if preserve_pose else "whole")
            self._uff_pending = ticket
            if result.get("converged") and not preserve_pose:
                if not self._adopt_uff_preview(ticket, automatic=True):
                    return False
                self._uff_report(result, "edit.uff_applied" if result["overall_converged"] else "edit.uff_free_applied")
                return True
            label = "edit.uff_preview_pose" if preserve_pose else "edit.uff_preview_failed"
            self._uff_report(result, label, warn=not preserve_pose)
            self._show_uff_preview(ticket)
            return True
        except Exception as exc:  # API, numeric and preview errors remain noncommitting
            self._drop_uff_preview()
            self.set_status(self.tr("edit.struct_error", error=exc))
            return False

    def edit_uff_relax(self):
        """Default optimizer and force field; an unqualified result is only a preview."""
        return self._start_uff_preopt(False)

    def edit_uff_pose(self):
        """User-selected isolated fragment relaxation, never whole-system convergence."""
        if self.mol is None or self._struct_tool_stack() is None:
            return False
        if self._uff_job_busy():
            self.set_status(self.tr("edit.uff_job_busy"))
            return False
        if not messagebox.askokcancel(self.tr("edit.uff_pose"), self.tr("edit.uff_pose_confirm"),
                                      parent=self.root):
            self.set_status(self.tr("edit.uff_cancelled"))
            return False
        return self._start_uff_preopt(True)

    def _adopt_uff_preview(self, ticket, automatic=False):
        if ticket is not getattr(self, "_uff_pending", None):
            self.set_status(self.tr("edit.uff_stale"))
            return False
        try:
            stack = self._struct_tool_stack()
            if (self._uff_job_busy() or stack is None or stack.mol is not self.mol
                    or getattr(stack, "_pending", None) is not None
                    or not ticket.applicable(self.mol, self._uff_context())):
                self._drop_uff_preview()
                self.set_status(self.tr("edit.uff_stale"))
                return False
            values = [np.array(row, dtype=float) for row in ticket.candidate]
        except Exception:
            self._drop_uff_preview()
            self.set_status(self.tr("edit.uff_stale"))
            return False
        # Remove the capability before editing: an old, double or queued click
        # cannot re-enter, and the next undo/redo is one normal EditStack action.
        self._drop_uff_preview()
        with stack.edit(self.tr("edit.label.uff" if automatic else "edit.uff_manual_label")):
            for a, row in zip(self.mol.atoms, values):
                a.xyz = row
        self.clear_orbitals(redraw=False)
        self._struct_tool_done()
        if not automatic:
            self.set_status(self.tr("edit.uff_manual_pose" if ticket.mode == "pose" else "edit.uff_manual_unconverged"))
            self._struct_panel("edit.uff_manual_pose" if ticket.mode == "pose" else "edit.uff_manual_unconverged",
                               warn=ticket.mode != "pose")
        return True

    def _discard_uff_preview(self, ticket):
        if ticket is not getattr(self, "_uff_pending", None):
            return False
        self._drop_uff_preview()
        self.set_status(self.tr("edit.uff_discarded"))
        self._struct_panel("edit.uff_discarded")
        return True

    def _show_uff_preview(self, ticket):
        # Nonmodal, detached coordinate view. It never swaps self.mol or changes
        # what the generator, save action, undo stack or job sees.
        view = tk.Toplevel(self.root)
        self._uff_preview_dialog = view
        view.title(self.tr("edit.uff_title_preview"))
        view.transient(self.root)
        reason = self.tr("edit.uff_reason_" + ticket.reason)
        diag = dict(ticket.summary)
        fmt = lambda x: "—" if x is None else f"{x:.5g}"
        hint = ("edit.uff_preview_pose" if ticket.mode == "pose" else "edit.uff_preview_failed")
        text = self.tr("edit.uff_diagnostics", status=self.tr(hint, reason=reason),
                       gradient=fmt(diag["max_grad"]), full=fmt(diag["full_max_grad"]),
                       e0=fmt(diag["initial_energy"]), e1=fmt(diag["energy"]), steps=diag["steps"])
        ttk.Label(view, text=text, justify="left", wraplength=680).pack(fill="x", padx=12, pady=8)
        box = ttk.Frame(view)
        box.pack(fill="both", expand=True, padx=12)
        for key, coords in (("edit.uff_original_xyz", ticket.original), ("edit.uff_candidate_xyz", ticket.candidate)):
            col = ttk.Frame(box)
            col.pack(side="left", fill="both", expand=True, padx=4)
            ttk.Label(col, text=self.tr(key)).pack(anchor="w")
            pane = tk.Text(col, width=38, height=12, wrap="none")
            bar = ttk.Scrollbar(col, orient="vertical", command=pane.yview)
            pane.configure(yscrollcommand=bar.set)
            bar.pack(side="right", fill="y")
            pane.pack(side="left", fill="both", expand=True)
            pane.insert("1.0", "\n".join(f"{i:4d} {s:2s} {x:10.5f} {y:10.5f} {z:10.5f}"
                for i,(s,(x,y,z)) in enumerate(zip(ticket.symbols,coords),1)))
            pane.configure(state="disabled")
        row = ttk.Frame(view)
        row.pack(fill="x", padx=12, pady=10)
        ttk.Button(row, text=self.tr("edit.uff_discard_button"),
                   command=lambda: self._discard_uff_preview(ticket)).pack(side="right", padx=5)
        ttk.Button(row, text=self.tr("edit.uff_adopt_button"),
                   command=lambda: self._adopt_uff_preview(ticket)).pack(side="right", padx=5)
        view.protocol("WM_DELETE_WINDOW", lambda: self._discard_uff_preview(ticket))

    def edit_clean_clashes(self):
        """清理重叠：只把撞在一起的原子推开，不动化学键。"""
        stack = self._struct_tool_stack()
        if stack is None:
            return False
        try:
            before = int(clean_mod.stats(self.mol)["clashes"])
            if before <= 0:
                self.set_status(self.tr("edit.clean_none"))
                self._struct_panel("edit.struct_clean_none")
                return False
            with stack.edit(self.tr("edit.label.clean")):
                res = clean_mod.relax(self.mol, only_clashes=True)
            st = clean_mod.stats(self.mol)
        except Exception as exc:                      # noqa: BLE001
            self.set_status(self.tr("edit.struct_error", error=exc))
            return False
        after = int(st["clashes"])
        dmin = float(st["min_nonbonded"])
        if after < before or float(res.get("rms_disp") or 0.0) > 1e-12:
            self._struct_tool_done()
        if after > 0:
            self.set_status(self.tr("edit.clean_left", before=before,
                                    after=after, d=dmin))
        else:
            self.set_status(self.tr("edit.clean_done", before=before,
                                    after=after, d=dmin))
        self._struct_panel("edit.struct_clean_res", warn=after > 0,
                           before=before, after=after, d=dmin)
        return True

    # ---------- 撤销 / 重做 ----------
    def edit_undo(self, event=None):
        if self._edit_key_blocked():
            return None
        if self._edit_stack is None:
            self._edit_stack_ready()
        if self._edit_stack is None or not self._edit_stack.can_undo():
            self.set_status(self.tr("edit.undo_none"))
            return "break" if event is not None else None
        was_empty = not self.mol.atoms
        self._edit_stack.undo()
        if was_empty and self.mol.atoms:
            self.cam.fit(self.mol)
            self.cam.zoom = 0.76
            self._edit_place = False
        self._after_edit_ui()
        return "break" if event is not None else None

    def edit_redo(self, event=None):
        if self._edit_key_blocked():
            return None
        if self._edit_stack is None:
            self._edit_stack_ready()
        if self._edit_stack is None or not self._edit_stack.can_redo():
            self.set_status(self.tr("edit.redo_none"))
            return "break" if event is not None else None
        self._edit_stack.redo()
        if not self.mol.atoms:
            self._edit_place = self._edit_on
        self._after_edit_ui()
        return "break" if event is not None else None

    # ---------- 拖动原子 ----------
    def edit_hit(self, x, y):
        """光标下的原子序号（评分与 pick 一致：越近、越靠前优先）。"""
        if not self.mol or self._meta is None:
            return None
        sx = self._meta["sx"]
        sy = self._meta["sy"]
        rr = self._meta["radius"]
        z = self._meta["z"]
        best, best_score = None, 1e18
        for i in range(min(len(sx), self.mol.n_atoms())):
            if i in self.hidden:
                continue
            d = ((sx[i] - x) ** 2 + (sy[i] - y) ** 2) ** 0.5
            if d <= max(rr[i], 9.0):
                score = d - z[i] * 2.0
                if score < best_score:
                    best, best_score = i, score
        return best

    def _begin_atom_drag(self, idx, x, y):
        """按下原子：进入撤销上下文，整段拖动只留一条记录。"""
        atom = self.mol.atoms[int(idx)]
        if bool(getattr(atom, "frozen", False)):
            self.set_status(self.tr("ui.sel.is_frozen"))
            return
        stack = self._edit_stack_ready()
        if stack is None:
            return
        if self.vibration_active():
            self.stop_vibration(quiet=True)
        self._edit_drag = {"idx": int(idx), "z": self._atom_depth(idx),
                           "last": (x, y)}
        self.selection = [int(idx)]
        self._sync_tree_selection()
        ctx = stack.edit(self.tr("edit.label.move"))
        ctx.__enter__()
        self._edit_ctx = ctx
        self.refresh_edit_ui()

    def _edit_drag_to(self, x, y):
        """把屏幕位移换算成世界位移：沿相机平面移动，深度保持不变。"""
        d = self._edit_drag
        if not d:
            return
        now = self.screen_to_world(x, y, d["z"])
        last = self.screen_to_world(d["last"][0], d["last"][1], d["z"])
        if now is None or last is None:
            return
        try:
            edit_mod.translate(self.mol, [d["idx"]], now - last)
        except edit_mod.EditError:
            return
        d["last"] = (x, y)
        self.request_redraw()

    def _end_atom_drag(self):
        """松开：提交这一段拖动（没动过就不会产生撤销记录）。"""
        d = self._edit_drag
        ctx = self._edit_ctx
        self._edit_drag = None
        self._edit_ctx = None
        if ctx is not None:
            ctx.__exit__(None, None, None)
        if d is not None and self.mol is not None:
            a = self.mol.atoms[d["idx"]]
            self.set_status(self.tr("edit.moving", idx=d["idx"] + 1,
                                    x=a.xyz[0], y=a.xyz[1], z=a.xyz[2]))
            self.show_info()
        self.refresh_edit_ui()

    # ---------- 写回 / 脏标记 ----------
    def edit_writeback(self, silent=False):
        """把当前结构写回原文件（GJF/COM/XYZ）。返回是否写成功。"""
        if self.mol is not None and self.mol.atoms and not self.mol.path:
            return self.on_save_structure_as()
        if self.mol is None or not self.mol.atoms or not self.mol.path:
            if not silent:
                self.set_status(self.tr("edit.no_mol"))
            return False
        fmt = (self.mol.fmt or "").upper()
        path = self.mol.path
        if fmt not in ("GJF", "COM", "XYZ"):
            self.set_status(self.tr("edit.writeback_fmt", fmt=fmt or "?"))
            return False
        if not silent:
            ok = messagebox.askyesno(
                self.tr("edit.writeback"),
                self.tr("edit.writeback_confirm", path=path))
            if not ok:
                return False
        try:
            if fmt == "XYZ":
                text = self.mol.to_xyz(
                    comment=self.mol.title or os.path.basename(path))
            else:
                text = self.mol.to_gjf()
            with open(path, "w", encoding="utf-8", newline="\n") as fh:
                fh.write(text)
        except Exception as exc:  # noqa: BLE001
            self.set_status(self.tr("edit.save_failed", error=exc))
            if not self.selftest:
                messagebox.showerror(self.tr("dialog.error"), str(exc))
            return False
        self._mark_saved()
        self.show_info()
        self.set_status(self.tr("edit.saved", path=path))
        return True

    def _confirm_unsaved(self):
        """有未保存修改时问一句。返回 False 表示用户选了「取消」。"""
        if not self.is_dirty():
            return True
        name = os.path.basename(self.mol.path or "") or self.tr("edit.untitled")
        ans = messagebox.askyesnocancel(self.tr("edit.unsaved_title"),
                                        self.tr("edit.unsaved", name=name))
        if ans is None:
            return False
        if ans:
            # 保存失败或者这种格式不支持写回：别继续，免得改动直接丢
            self.edit_writeback(silent=True)
            return not self.is_dirty()
        return True

    # ------------------------------------------------------------ 振动动画
    def vibration_active(self):
        return self._vib_mol is not None

    def start_vibration(self, displacement, amplitude=0.20, label="", fps=25):
        """在画布上循环播放一个振动模式。

        displacement 是 worker 归一化过的笛卡尔位移（每个模最大原子位移 1 Å），
        这里只按幅度缩放，不改 self.mol，所以选中、表格、写回都不受影响。
        """
        if not self.mol:
            return False
        base = self.mol.coords()
        disp = np.asarray(displacement, dtype=float)
        if disp.shape != base.shape:
            self.set_status(self.tr("status.vib_bad_shape"), fg=ui.BAD_COLOR)
            return False
        try:
            frames = vibplay.frames(base, disp, amplitude=float(amplitude), count=24)
        except Exception as exc:  # noqa: BLE001
            self.set_status(self.tr("status.vib_failed", error=str(exc)),
                            fg=ui.BAD_COLOR)
            return False
        self.stop_vibration(redraw=False, quiet=True)
        self._vib_mol = edit_mod.clone(self.mol)
        self._vib_frames = frames
        self._vib_index = 0
        self._vib_fps = max(1, int(fps))
        self._apply_vib_frame(0)
        self.set_status(self.tr("status.vib_playing", label=label or "-",
                                amp=float(amplitude)))
        self.redraw()
        self._vib_job = self.root.after(int(1000 / self._vib_fps), self._vib_tick)
        return True

    def stop_vibration(self, redraw=True, quiet=False):
        """停止动画并回到原结构。返回之前是否在播放。"""
        was = self._vib_mol is not None
        if self._vib_job is not None:
            try:
                self.root.after_cancel(self._vib_job)
            except Exception:
                pass
            self._vib_job = None
        self._vib_mol = None
        self._vib_frames = None
        self._vib_index = 0
        if was and getattr(self, "compute_panel", None) is not None:
            self.compute_panel._vib_row = None
            self.compute_panel._sync_vib_button()
        if redraw and self.mol:
            self.redraw()
        if was and not quiet:
            self.set_status(self.tr("status.vib_stopped"))
        return was

    def _apply_vib_frame(self, index):
        if self._vib_mol is None or not self._vib_frames:
            return
        frame = self._vib_frames[index]
        for atom, xyz in zip(self._vib_mol.atoms, frame):
            atom.xyz = np.array(xyz, dtype=float, copy=True)

    def _vib_tick(self):
        self._vib_job = None
        if self._vib_mol is None or not self._vib_frames:
            return
        self._vib_index = (self._vib_index + 1) % len(self._vib_frames)
        self._apply_vib_frame(self._vib_index)
        self.redraw()
        if self._vib_mol is not None:
            self._vib_job = self.root.after(int(1000 / self._vib_fps),
                                            self._vib_tick)

    def on_close(self):
        """关窗/菜单退出：未保存确认 -> 运行中先取消 -> 收尾/超时后再销毁。

        主线程绝不 join 计算线程：用户点「是」后只发起取消并挂一个 after 轮询，
        窗口保持可见；作业真的收尾了、或到了期限（默认 10s）才 destroy。超时
        也照样退出，但状态栏/日志必须写明「取消未确认」（P1-4）。
        """
        if self._closing:
            return "break"
        if not self._confirm_unsaved():
            return "break"
        panel = getattr(self, "compute_panel", None)
        if panel is not None and panel.is_busy():
            if not self._ask_close_running():
                return "break"
            self._begin_close(panel)
            return "break"
        self._destroy_window()
        return "break"

    def _ask_close_running(self):
        """运行中关窗：告知会先请求取消并等待；选「否」什么都不做。"""
        text = close_text(self.lang, "close.ask",
                          seconds=_seconds_text(self.close_timeout_ms / 1000.0))
        try:
            return bool(messagebox.askyesno(
                self.tr("menu.exit"), text, parent=self.root, icon="warning"))
        except tk.TclError:
            return False

    def _begin_close(self, panel):
        """发起关窗握手：只请求取消 + 设期限，不阻塞、不销毁窗口。"""
        self._closing = True
        panel.begin_shutdown(self.close_timeout_ms)
        self.set_status(close_text(self.lang, "close.waiting",
                                   seconds=_seconds_text(
                                       self.close_timeout_ms / 1000.0)),
                        fg=ui.WARN_COLOR)
        # 比面板期限多 1s 兜底：面板先按自己的期限报「未确认」，app 不会更早强退
        self._close_deadline = time.monotonic() + self.close_timeout_ms / 1000.0 + 1.0
        self._close_after = self.root.after(CLOSE_POLL_MS, self._poll_close)

    def _poll_close(self):
        """Tk after 轮询：作业收尾或到期限 -> 写结论、销毁窗口。"""
        self._close_after = None
        panel = getattr(self, "compute_panel", None)
        done, message = True, ""
        if panel is not None:
            try:
                done, message = panel.shutdown_done()
            except Exception as exc:  # noqa: BLE001
                done, message = True, str(exc)
        if not done and self._close_deadline is not None \
                and time.monotonic() >= self._close_deadline:
            done = True
            message = close_text(self.lang, "close.timeout",
                                 seconds=_seconds_text(
                                     self.close_timeout_ms / 1000.0))
        if not done:
            self._close_after = self.root.after(CLOSE_POLL_MS, self._poll_close)
            return
        if message and panel is not None:
            panel.note_shutdown(message)
        if message:
            timeout_msg = close_text(self.lang, "close.timeout",
                                     seconds=_seconds_text(
                                         self.close_timeout_ms / 1000.0))
            self.set_status(message,
                            fg=ui.WARN_COLOR if message == timeout_msg else None)
        self._closing = False
        self._destroy_window()

    def _destroy_window(self):
        """真正销毁窗口：取消轮询 after、停振动，再 destroy。"""
        if self._close_after is not None:
            try:
                self.root.after_cancel(self._close_after)
            except Exception:  # noqa: BLE001
                pass
            self._close_after = None
        self.stop_vibration(redraw=False, quiet=True)
        self.root.destroy()

    # ------------------------------------------------------------ 绘制
    def redraw(self):
        if self.selftest and not self.mol:
            return
        c = self.canvas
        w = max(c.winfo_width(), 2)
        h = max(c.winfo_height(), 2)
        c.delete("all")
        mol = self._vib_mol or self.mol
        if not mol:
            return
        if not mol.atoms:
            self._meta = None
            self._ops = []
            self._smooth_gen += 1
            key = "edit.blank_place" if self._edit_place else "edit.blank_hint"
            c.create_text(w / 2, h / 2, text=self.tr(key, sym=self._edit_sym),
                          width=max(1, w - self.sp(36)), justify="center",
                          fill=ui.FG_DIM, font=self._font(12))
            return
        ops, meta = render.build(mol, self.cam, w, h,
                                 style=self.style,
                                 show_labels=self.label_mode,
                                 selection=self.selection,
                                 hidden=self.hidden,
                                 hbonds=self.hbonds if mol is self.mol else (),
                                 # 拖动/振动时只画低质量线框，网格先藏起来
                                 meshes=None if (self._drag or self._vib_mol)
                                 else (self.orbital_meshes or None),
                                 quality=0.45 if self._drag else 1.0)
        self._meta = meta
        self._ops = ops
        # 作废还在后台跑的旧帧，免得它算完后把上一帧的图贴上来
        self._smooth_gen += 1
        self._draw_ops(ops)
        if self._smooth_job is not None:
            try:
                self.root.after_cancel(self._smooth_job)
            except Exception:
                pass
            self._smooth_job = None
        # 动画每帧都走 Tk 图元：离屏光栅化 200 ms 一帧，跟不上 25 fps
        if self._vib_mol is None:
            self._smooth_job = self.root.after(200, self._smooth)

    def _draw_ops(self, ops, text_only=False):
        c = self.canvas
        for o in ops:
            k = o["kind"]
            if text_only and k != "text":
                continue
            if k == "line":
                x0, y0, x1, y1 = o["p"]
                c.create_line(x0, y0, x1, y1, fill=_hex(o["fill"]), tags="vec",
                              width=max(1, int(round(o["width"]))))
            elif k == "oval":
                x0, y0, x1, y1 = o["box"]
                fill = _hex(o["fill"]) if o.get("fill") else ""
                outline = _hex(o["outline"]) if o.get("outline") else ""
                width = int(round(o.get("width", 0) or 0))
                c.create_oval(x0, y0, x1, y1, fill=fill, outline=outline,
                              width=width, tags="vec")
            elif k == "text":
                x, y = o["p"]
                c.create_text(x, y, text=o["text"], fill=_hex(o["fill"]), tags="txt",
                              font=(self.font_family, o.get("size", 9)))

    def _smooth(self):
        """离屏光栅化当前视图（带抗锯齿）。

        以前这一步在主线程里跑：66 个原子、1400×1100 的窗口要约 0.3~0.4 秒，
        每次松开鼠标或滚轮都会卡一下。现在丢给后台线程，算完再贴图，
        主线程始终用 Tk 图元维持交互。
        """
        self._smooth_job = None
        c = self.canvas
        if not self.mol or not self._ops or self._vib_mol is not None:
            return
        w = max(c.winfo_width(), 2)
        h = max(c.winfo_height(), 2)
        if w < 8 or h < 8:
            return
        self._smooth_gen += 1
        try:
            threading.Thread(target=self._smooth_worker,
                             args=(self._smooth_gen, list(self._ops), w, h),
                             daemon=True).start()
        except Exception:
            return
        if self._smooth_poll is None:
            self._smooth_poll = self.root.after(16, self._poll_smooth)

    def _smooth_worker(self, gen, ops, w, h):
        try:
            img = raster.render_ops(ops, w, h, ss=2)
        except Exception:
            img = None
        self._smooth_q.put((gen, img))

    def _poll_smooth(self):
        self._smooth_poll = None
        try:
            gen, img = self._smooth_q.get_nowait()
        except queue.Empty:
            self._smooth_poll = self.root.after(16, self._poll_smooth)
            return
        # 后台渲染期间又转过/缩放过，这张就过期了，扔掉
        if img is not None and gen == self._smooth_gen:
            try:
                photo = tk.PhotoImage(data=raster.ppm_bytes(img), format="ppm")
                self._photo = photo          # 留引用，否则图被回收成空白
                c = self.canvas
                # 先贴图、再撤掉矢量球棍、最后补文字：整个过程没有"空白帧"，
                # 所以从低清到高清是"变清楚"，而不是"闪一下再变清楚"。
                c.delete("img")
                c.delete("txt")
                c.create_image(0, 0, image=photo, anchor="nw", tags="img")
                c.delete("vec")
                self._draw_ops(self._ops, text_only=True)
                c.tag_lower("img")
            except Exception:
                pass
        if not self._smooth_q.empty():
            self._smooth_poll = self.root.after(16, self._poll_smooth)


def _enable_dpi_awareness():
    """必须在 tk.Tk() 之前调用：否则 Windows 会把整个窗口位图放大，字全糊。"""
    if sys.platform != "win32":
        return
    import ctypes
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)   # per-monitor
        return
    except Exception:
        pass
    try:
        ctypes.windll.user32.SetProcessDPIAware()
    except Exception:
        pass


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    selftest = "--selftest" in argv
    argv = [a for a in argv if a != "--selftest"]
    path = argv[0] if argv else None
    # 自检模式不带文件时，自动打开仓库里的示例分子：否则窗口里没有分子，
    # 自检只会报 NO-MOL，什么也验证不到。
    if selftest and not path:
        demo = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            os.pardir, "_demo_optfreq.gjf")
        demo = os.path.normpath(demo)
        if os.path.exists(demo):
            path = demo

    _enable_dpi_awareness()
    root = tk.Tk()
    if selftest:
        root.withdraw()
    try:
        root.tk.call("tk", "scaling", root.winfo_fpixels("1i") / 72.0)
    except tk.TclError:
        pass
    app = App(root, path=path, selftest=selftest)
    if selftest:
        ok = app.mol is not None
        root.update_idletasks()
        root.destroy()
        print("selftest:", "OK" if ok else "NO-MOL")
        return 0 if ok else 2
    root.mainloop()
    return 0
