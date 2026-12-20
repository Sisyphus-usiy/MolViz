# -*- coding: utf-8 -*-
"""元素周期表选择器。

主族按族竖排（1、2、13–18 各一列），过渡金属和镧系/锕系各自单独成块，
点击格子返回元素符号。界面全部用 molviz.ui 的自绘控件，不引第三方依赖。
"""

from __future__ import annotations

import tkinter as tk

from . import elements
from . import ui

# 主族列的顺序。每一列是一个族，行号由元素的周期决定。
MAIN_GROUPS = (1, 2, 13, 14, 15, 16, 17, 18)
TRANSITION_ROWS = (
    ("Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn"),
    ("Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd"),
    ("Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg"),
    ("Rf", "Db", "Sg", "Bh", "Hs", "Mt", "Ds", "Rg", "Cn"),
)
LANTHANIDES = ("La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb",
               "Dy", "Ho", "Er", "Tm", "Yb", "Lu")
ACTINIDES = ("Ac", "Th", "Pa", "U", "Np", "Pu", "Am", "Cm", "Bk",
             "Cf", "Es", "Fm", "Md", "No", "Lr")

CELL_W = 42
CELL_H = 32
GAP = 3


def _blend(rgb, bg, t):
    vals = [int(round(c * t + b * (1.0 - t))) for c, b in zip(rgb, bg)]
    return "#%02x%02x%02x" % tuple(vals)


class ElementCell(tk.Canvas):
    """一个元素格子：底色按元素分类着色，右上角小字是原子序数。"""

    def __init__(self, master, app, sym, on_click, on_hover, on_leave):
        self.app = app
        self.sym = sym
        self.z = elements.znum(sym)
        self._click = on_click
        self._hover_cb = on_hover
        self._leave_cb = on_leave
        self._hover = False
        self._current = False
        self._match = True
        w, h = app.sp(CELL_W), app.sp(CELL_H)
        super().__init__(master, width=w, height=h, bg=ui.BG_APP,
                         highlightthickness=0, bd=0, takefocus=0,
                         cursor="hand2")
        self.bind("<Configure>", lambda e: self._paint())
        self.bind("<Enter>", self._enter)
        self.bind("<Leave>", self._leave)
        self.bind("<Button-1>", self._press)
        self._paint()

    def _enter(self, _e=None):
        self._hover = True
        self._paint()
        self._hover_cb(self.sym)

    def _leave(self, _e=None):
        self._hover = False
        self._paint()
        self._leave_cb(self.sym)

    def _press(self, _e=None):
        self._click(self.sym)

    def set_current(self, current):
        self._current = bool(current)
        self._paint()

    def set_match(self, match):
        self._match = bool(match)
        self._paint()

    def _paint(self):
        w = max(2, self.winfo_width() or self.app.sp(CELL_W))
        h = max(2, self.winfo_height() or self.app.sp(CELL_H))
        self.delete("all")
        if not self._match:
            fill = ui.BG_APP
            outline = ui.BORDER
            fg = ui.FG_FAINT
        else:
            rgb = elements.color(self.sym)
            base = (18, 22, 31)  # ui.BG_CARD 的 RGB 值
            fill = _blend(rgb, base, 0.28 if not self._hover else 0.44)
            outline = _blend(rgb, base, 0.55)
            if self._current:
                outline = ui.ACCENT
            fg = ui.FG_TEXT
        width = 2 if self._current else 1
        ui.rounded_rect(self, 1, 1, w - 1, h - 1, ui.RADIUS,
                        fill=fill, outline=outline, width=width)
        self.create_text(w / 2.0, h * 0.44, text=self.sym,
                         fill=fg, font=self.app._font(11, True))
        self.create_text(w - 5, h - 4, text=str(self.z), anchor="se",
                         fill=ui.FG_FAINT if self._match else ui.FG_FAINT,
                         font=self.app._font(7))


class ElementPicker(tk.Toplevel):
    """模态周期表；on_pick(symbol) 选定后调用，窗口随后关闭。"""

    def __init__(self, master, app, on_pick=None, current="C",
                 on_close=None, modal=True, show=True):
        super().__init__(master)
        self.app = app
        self.tr = app.tr
        self.on_pick = on_pick
        self.on_close = on_close
        self.modal = bool(modal)
        self.current = elements.norm(current or "C")
        if not elements.is_element(self.current):
            self.current = "C"
        self.cells = {}
        self._matches = []
        self._closing = False
        self.withdraw()
        self.title(self.tr("picker.title"))
        self.configure(bg=ui.BG_APP)
        self.transient(master)
        self.resizable(False, False)
        self.protocol("WM_DELETE_WINDOW", self.close)
        self.bind("<Escape>", lambda e: self.close())
        self.var_search = tk.StringVar(value="")
        self._build()
        self._set_preview(self.current)
        self.var_search.trace_add("write", lambda *a: self._on_search())
        self._on_search()
        if show:
            self._show(modal)

    # ------------------------------------------------------------ 构建
    def _label(self, parent, text="", dim=ui.FG_DIM, size=9, bold=False):
        return tk.Label(parent, text=text, bg=ui.BG_APP, fg=dim, anchor="w",
                        justify="left", font=self.app._font(size, bold))

    def _section(self, parent, title):
        outer = tk.Frame(parent, bg=ui.BG_APP)
        lb = self._label(outer, title, ui.FG_DIM, 9)
        lb.pack(anchor="w", pady=(0, self.app.sp(4)))
        grid = tk.Frame(outer, bg=ui.BG_APP)
        grid.pack(anchor="w")
        return outer, grid

    def _build(self):
        app = self.app
        sp = app.sp
        pad = sp(16)
        root = tk.Frame(self, bg=ui.BG_APP, padx=pad, pady=pad)
        root.pack(fill="both", expand=True)

        head = tk.Frame(root, bg=ui.BG_APP)
        head.pack(fill="x")
        self.lbl_title = self._label(head, self.tr("picker.title"),
                                     ui.FG_TEXT, 15, True)
        self.lbl_title.pack(side="left")
        self.btn_close = ui.Button(head, text="✕", width=sp(30), height=sp(28),
                                   kind="ghost", bg=ui.BG_APP,
                                   font=app._font(10),
                                   command=self.close)
        self.btn_close.pack(side="right")
        self.lbl_sub = self._label(root, self.tr("picker.sub"), ui.FG_FAINT, 9)
        self.lbl_sub.pack(fill="x", pady=(sp(2), sp(8)))

        search = tk.Frame(root, bg=ui.BG_APP)
        search.pack(fill="x", pady=(0, sp(4)))
        self.ent_search = tk.Entry(
            search, textvariable=self.var_search, bg=ui.BG_INPUT,
            fg=ui.FG_TEXT, insertbackground=ui.FG_TEXT, relief="flat",
            highlightthickness=1, highlightbackground=ui.BORDER,
            highlightcolor=ui.ACCENT, font=app._font(10))
        self.ent_search.pack(side="left", fill="x", expand=True, ipady=sp(5))
        self.lbl_match = self._label(search, "", ui.FG_FAINT, 9)
        self.lbl_match.pack(side="left", padx=(sp(10), 0))

        body = tk.Frame(root, bg=ui.BG_APP)
        body.pack(fill="both", expand=True, pady=(sp(8), 0))

        main_outer, self.main_box = self._section(
            body, self.tr("picker.main"))
        main_outer.grid(row=0, column=0, sticky="nw")
        self._build_main(self.main_box)

        bottom = tk.Frame(body, bg=ui.BG_APP)
        bottom.grid(row=1, column=0, sticky="nw", pady=(sp(12), 0))
        trans_outer, self.trans_box = self._section(
            bottom, self.tr("picker.transition"))
        trans_outer.grid(row=0, column=0, sticky="nw")
        self._build_transition(self.trans_box)
        f_outer, self.f_box = self._section(
            bottom, self.tr("picker.fblock"))
        f_outer.grid(row=0, column=1, sticky="nw", padx=(sp(24), 0))
        self._build_fblock(self.f_box)
        for sym, cell in self.cells.items():
            cell.set_current(sym == self.current)

        foot = tk.Frame(root, bg=ui.BG_APP)
        foot.pack(fill="x", pady=(sp(10), 0))
        self.lbl_preview = self._label(foot, "", ui.FG_TEXT, 10)
        self.lbl_preview.pack(side="left")
        self.lbl_hint = self._label(foot, self.tr("picker.hint"), ui.FG_FAINT, 8)
        self.lbl_hint.pack(side="right")

    def _grid_header(self, box, col, text):
        tk.Label(box, text=text, bg=ui.BG_APP, fg=ui.FG_FAINT,
                 font=self.app._font(8)).grid(
            row=0, column=col, padx=self.app.sp(GAP), sticky="w")

    def _add_cell(self, box, sym, row, col):
        cell = ElementCell(box, self.app, sym, self._choose,
                           self._set_preview, lambda s: self._set_preview(self.current))
        cell.grid(row=row, column=col, padx=self.app.sp(GAP),
                  pady=self.app.sp(GAP))
        self.cells[sym] = cell
        return cell

    def _build_main(self, box):
        for i, group in enumerate(MAIN_GROUPS, 1):
            self._grid_header(box, i, str(group))
        for r in range(1, 8):
            tk.Label(box, text=str(r), bg=ui.BG_APP, fg=ui.FG_FAINT,
                     font=self.app._font(8)).grid(
                row=r, column=0, padx=(0, self.app.sp(GAP)), sticky="e")
        for sym in elements.symbols():
            meta = elements.meta(sym)
            if not meta or not meta[2]:
                continue
            group, period = meta[2], meta[1]
            if group not in MAIN_GROUPS:
                continue
            self._add_cell(box, sym, period,
                           MAIN_GROUPS.index(group) + 1)

    def _build_transition(self, box):
        for r, row in enumerate(TRANSITION_ROWS):
            for c, sym in enumerate(row):
                self._add_cell(box, sym, r, c)

    def _build_fblock(self, box):
        for r, row in enumerate((LANTHANIDES, ACTINIDES)):
            for c, sym in enumerate(row):
                self._add_cell(box, sym, r, c)

    # ------------------------------------------------------------ 交互
    def _on_search(self):
        q = self.var_search.get().strip().lower()
        self._matches = []
        for sym in elements.symbols():
            cell = self.cells.get(sym)
            if cell is None:
                continue
            hit = (not q or q in sym.lower()
                   or q in elements.cn_name(sym).lower()
                   or q in elements.name_en(sym).lower()
                   or q == str(elements.znum(sym)))
            cell.set_match(hit)
            if hit:
                self._matches.append(sym)
        n = len(self._matches)
        self.lbl_match.configure(
            text=(self.tr("picker.match", n=n) if q else
                  self.tr("picker.all", n=len(self.cells))))
        return self._matches

    def _set_preview(self, sym):
        if not elements.is_element(sym):
            return
        cat = self.tr("elem.cat." + elements.category(sym))
        self.lbl_preview.configure(text=self.tr(
            "picker.preview", sym=sym, cn=elements.cn_name(sym),
            z=elements.znum(sym), cat=cat))

    def _choose(self, sym):
        if not elements.is_element(sym):
            return
        self._set_preview(sym)
        if self.on_pick:
            try:
                self.on_pick(sym)
            finally:
                self.close()
        else:
            self.close()

    def _show(self, modal):
        self.update_idletasks()
        w, h = self.winfo_reqwidth(), self.winfo_reqheight()
        try:
            mw, mh = self.master.winfo_width(), self.master.winfo_height()
            mx, my = self.master.winfo_rootx(), self.master.winfo_rooty()
        except Exception:
            mw = mh = 0
            mx = my = 0
        sw, sh = self.winfo_screenwidth(), self.winfo_screenheight()
        x = mx + max(0, (mw - w) // 2)
        y = my + max(0, (mh - h) // 2)
        x = max(8, min(x, sw - w - 8))
        y = max(8, min(y, sh - h - 48))
        self.geometry("+%d+%d" % (x, y))
        self.deiconify()
        self.lift()
        self.ent_search.focus_set()
        if modal:
            self.after(30, self._grab)

    def _grab(self):
        if self._closing:
            return
        try:
            self.grab_set()
        except tk.TclError:
            pass

    def set_search(self, text):
        self.var_search.set(str(text))

    def close(self):
        if self._closing:
            return
        self._closing = True
        try:
            if self.grab_current() is self:
                self.grab_release()
        except tk.TclError:
            pass
        try:
            self.destroy()
        finally:
            if self.on_close:
                self.on_close()
