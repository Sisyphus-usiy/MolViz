# -*- coding: utf-8 -*-
"""极简自绘控件：用 Canvas 画出扁平、圆角、有悬停反馈的控件。

tkinter 自带的 ttk 控件是 90 年代观感（立体边框、方块按钮、Win95 风格的
下拉列表）。这里全部自己画一遍，外观是现代扁平风：
- Button / Select / Check / Tabs 都是 Canvas 子类，圆角 + 悬停变色；
- 下拉列表用无边框 Toplevel 画，不再是系统列表框；
- 调色板集中在文件顶部，换主题只改这里。
"""

import math

import tkinter as tk
import tkinter.font as tkfont
from tkinter import ttk

BG_APP = "#0b0d11"
BG_CARD = "#12161f"
BG_INPUT = "#0e1219"
BG_HOVER = "#1b2231"
BORDER = "#242c3b"
FG_TEXT = "#e9edf6"
FG_DIM = "#8b95a7"
FG_FAINT = "#5d6675"
ACCENT = "#4d8cf5"
ACCENT_HOVER = "#6ba0ff"
ACCENT_PRESS = "#3f7ade"
ACCENT_SOFT = "#1e2f4d"
SELECT_ROW = "#2b4a7d"
OK_COLOR = "#46b17b"
WARN_COLOR = "#f5a524"
BAD_COLOR = "#e5484d"
FG_ON_ACCENT = "#ffffff"
RADIUS = 7


def rounded_points(x0, y0, x1, y1, r, steps=7):
    """圆角矩形的顶点列表（每个角用 steps 段折线近似圆弧）。"""
    r = max(0.0, min(r, (x1 - x0) / 2.0, (y1 - y0) / 2.0))
    pts = []
    for cx, cy, a0, a1 in (
            (x1 - r, y0 + r, -90.0, 0.0),     # 右上
            (x1 - r, y1 - r, 0.0, 90.0),      # 右下
            (x0 + r, y1 - r, 90.0, 180.0),    # 左下
            (x0 + r, y0 + r, 180.0, 270.0)):  # 左上
        for i in range(steps + 1):
            a = math.radians(a0 + (a1 - a0) * i / steps)
            pts.extend((cx + r * math.cos(a), cy + r * math.sin(a)))
    return pts


def rounded_rect(canvas, x0, y0, x1, y1, r, fill, outline="", width=1):
    return canvas.create_polygon(rounded_points(x0, y0, x1, y1, r),
                                 fill=fill, outline=outline or fill,
                                 width=width, smooth=False)


class _Canvas(tk.Canvas):
    def __init__(self, master, width, height, bg, cursor="arrow"):
        super().__init__(master, width=width, height=height, bg=bg,
                         highlightthickness=0, bd=0, takefocus=0, cursor=cursor)
        self._bg = bg
        self._cw = int(width)
        self._ch = int(height)

    def _fit_text(self, text, font, maxw):
        try:
            f = tkfont.Font(font=font)
        except Exception:
            return text
        if maxw <= 8 or f.measure(text) <= maxw:
            return text
        out = text
        while out and f.measure(out + "…") > maxw:
            out = out[:-1]
        return (out + "…") if out else ""


class Button(_Canvas):
    """扁平圆角按钮。kind: default / primary / ghost。"""

    def __init__(self, master, text="", command=None, width=96, height=30,
                 kind="default", bg=BG_CARD, font=None, checked=False):
        super().__init__(master, width, height, bg, cursor="hand2")
        self.command = command
        self.kind = kind
        self._checked = bool(checked)
        self.font = font or ("Microsoft YaHei UI", 10)
        self.text = text
        self._state = "normal"
        self._enabled = True
        self.bind("<Configure>", self._on_configure)
        self.bind("<Enter>", lambda e: self._paint("hover"))
        self.bind("<Leave>", lambda e: self._paint("normal"))
        self.bind("<Button-1>", lambda e: self._paint("press"))
        self.bind("<ButtonRelease-1>", self._release)
        self._paint("normal")

    def _on_configure(self, event):
        self._cw, self._ch = event.width, event.height
        self._paint(self._state)

    def _colors(self, state):
        # checked：用于「开/关」类按钮的选中态（软底 + 亮字 + 描边）
        if self._checked:
            if state == "press":
                return ACCENT, "", FG_ON_ACCENT
            return ACCENT_SOFT, ACCENT, ACCENT_HOVER
        if self.kind == "primary":
            fill = {"hover": ACCENT_HOVER, "press": ACCENT_PRESS}.get(state, ACCENT)
            return fill, "", FG_ON_ACCENT
        if self.kind == "ghost":
            fill = BG_HOVER if state in ("hover", "press") else self._bg
            return fill, "", FG_TEXT if state != "normal" else FG_DIM
        fill = BG_HOVER if state in ("hover", "press") else BG_INPUT
        return fill, BORDER, FG_TEXT

    def _paint(self, state):
        self._state = state
        if self._cw <= 1 or self._ch <= 1:
            return
        fill, outline, fg = self._colors(state)
        if not self._enabled:
            fg = FG_FAINT
        self.delete("all")
        rounded_rect(self, 0.5, 0.5, self._cw - 0.5, self._ch - 0.5, RADIUS,
                     fill, outline)
        self.create_text(self._cw / 2.0, self._ch / 2.0,
                         text=self._fit_text(self.text, self.font, self._cw - 16),
                         fill=fg, font=self.font)

    def _release(self, event):
        inside = 0 <= event.x <= self._cw and 0 <= event.y <= self._ch
        self._paint("hover" if inside else "normal")
        if inside and self.command and self._enabled:
            self.command()

    def set_enabled(self, enabled=True):
        """禁用后点击无效、文字变灰（用于提交中防重复）。"""
        self._enabled = bool(enabled)
        self.configure(cursor="hand2" if self._enabled else "arrow")
        self._paint("normal")

    def configure_text(self, text=None):
        if text is not None:
            self.text = text
        self._paint(self._state)

    def set_checked(self, checked=True):
        """切换按钮的「选中」外观（默认行为不变的附加能力）。"""
        checked = bool(checked)
        if checked == self._checked:
            return
        self._checked = checked
        self._paint(self._state)

    def is_checked(self):
        return self._checked

    def is_enabled(self):
        return self._enabled


class Select(_Canvas):
    """下拉选择：外观自绘，展开时是一个无边框深色浮层。

    选项多于 12 项（或显式 searchable=True）时，浮层顶部会出现搜索框，
    输入即过滤；匹配范围是显示文字 + search_keys（用于中文界面里
    同时按英文名搜索溶剂）。
    """

    MAX_ROWS = 10

    def __init__(self, master, values=(), index=-1, width=160, height=30,
                 bg=BG_CARD, font=None, on_change=None, searchable=None,
                 search_keys=None, search_hint="搜索", search_empty="无匹配"):
        self._font = font or ("Microsoft YaHei UI", 10)
        self.values = list(values)
        super().__init__(master, width, height, bg, cursor="hand2")
        self.on_change = on_change
        self._index = index
        self._enabled = True
        self._popup = None
        self._popup_canvas = None
        self._searchable = searchable
        self.search_keys = list(search_keys) if search_keys else None
        self.search_hint = search_hint
        self.search_empty = search_empty
        self._filtered = []
        self._row_h = 0
        self._search_h = 0
        self._visible_rows = 0
        self.bind("<Configure>", self._on_configure)
        self.bind("<Button-1>", self._open)
        self.bind("<Enter>", lambda e: self._paint(True))
        self.bind("<Leave>", lambda e: self._paint(False))
        self._paint(False)

    def _on_configure(self, event):
        self._cw, self._ch = event.width, event.height
        self._paint(False)

    # --- 兼容 ttk.Combobox 的常用接口
    def current(self, idx=None):
        if idx is None:
            return self._index
        self._index = idx
        self._paint(False)
        return idx

    def get(self):
        return self._value()

    def set(self, value):
        if value in self.values:
            self._index = self.values.index(value)
            self._paint(False)

    def configure_values(self, values, search_keys=None):
        self.values = list(values)
        if search_keys is not None:
            self.search_keys = list(search_keys)
        elif self.search_keys is not None and len(self.search_keys) != len(self.values):
            self.search_keys = None
        if self._index >= len(self.values):
            self._index = 0 if self.values else -1
        self._paint(False)

    def set_search_keys(self, keys):
        self.search_keys = list(keys) if keys else None

    def set_enabled(self, enabled):
        self._enabled = bool(enabled)
        try:
            self.configure(cursor="hand2" if self._enabled else "arrow")
        except Exception:
            pass
        if not self._enabled:
            self._close()
        self._paint(False)

    def is_enabled(self):
        return self._enabled

    def bind_selected(self, func):
        self.on_change = func

    def _value(self):
        if 0 <= self._index < len(self.values):
            return self.values[self._index]
        return ""

    def _paint(self, hover):
        if self._cw <= 1 or self._ch <= 1:
            return
        self.delete("all")
        if not self._enabled:
            fill, border, fg, arrow = BG_APP, BORDER, FG_FAINT, FG_FAINT
        elif hover:
            fill, border, fg, arrow = BG_HOVER, BORDER, FG_TEXT, FG_DIM
        else:
            fill, border, fg, arrow = BG_INPUT, BORDER, FG_TEXT, FG_DIM
        rounded_rect(self, 0.5, 0.5, self._cw - 0.5, self._ch - 0.5, RADIUS,
                     fill, border)
        txt = self._fit_text(self._value(), self._font, self._cw - 32)
        self.create_text(11, self._ch / 2.0, text=txt, anchor="w",
                         fill=fg, font=self._font)
        x = self._cw - 14
        y = self._ch / 2.0
        self.create_polygon(x - 4, y - 2, x + 4, y - 2, x, y + 3,
                            fill=arrow, outline="")

    def _is_searchable(self):
        if self._searchable is None:
            return len(self.values) > 12
        return bool(self._searchable)

    def _search_text(self, idx):
        parts = [self.values[idx]]
        if self.search_keys is not None and idx < len(self.search_keys):
            parts.append(self.search_keys[idx])
        return " ".join(parts).casefold()

    def _open(self, _event=None):
        if not self._enabled:
            return
        if self._popup is not None:
            self._close()
            return
        rows = len(self.values)
        if not rows or not self.winfo_ismapped():
            return
        row_h = max(26, int(self._ch * 0.92))
        visible = min(rows, self.MAX_ROWS)
        body_h = visible * row_h + 8
        search_h = max(40, int(round(self._ch * 1.0))) if self._is_searchable() else 0
        h = search_h + body_h
        pop = tk.Toplevel(self)
        pop.overrideredirect(True)
        pop.configure(bg=BG_APP)
        x = self.winfo_rootx()
        y = self.winfo_rooty() + self._ch + 4
        sh = pop.winfo_screenheight()
        if y + h > sh - 8:
            y = max(8, self.winfo_rooty() - h - 4)
        pop.geometry("%dx%d+%d+%d" % (self._cw, h, x, y))

        cv = tk.Canvas(pop, bg=BG_CARD, highlightthickness=1,
                       highlightbackground=BORDER, bd=0,
                       yscrollincrement=row_h)
        self._popup_canvas = cv
        self._row_h = row_h
        self._search_h = search_h
        self._visible_rows = visible
        self._filtered = list(range(rows))

        entry = None
        if search_h:
            hint_w = tkfont.Font(font=self._font).measure(self.search_hint)
            hint = tk.Label(pop, text=self.search_hint, bg=BG_CARD, fg=FG_DIM,
                            font=self._font, anchor="w")
            hint.place(x=10, y=(search_h - 28) / 2.0, width=hint_w, height=28)
            ex = 10 + hint_w + 8
            entry = tk.Entry(pop, bg=BG_INPUT, fg=FG_TEXT,
                             insertbackground=FG_TEXT, relief="flat", bd=0,
                             highlightthickness=1, highlightbackground=BORDER,
                             highlightcolor=ACCENT, font=self._font)
            entry.place(x=ex, y=(search_h - 28) / 2.0,
                        width=max(40, self._cw - ex - 10), height=28)
            entry.bind("<KeyRelease>", lambda e: self._filter(entry.get()))
            entry.bind("<Return>", lambda e: self._choose(self._filtered[0])
                       if self._filtered else None)
            entry.bind("<Escape>", lambda e: self._close())
            cv.place(x=0, y=search_h, width=self._cw, height=body_h)
            pop.update_idletasks()
            pop.focus_force()
            entry.focus_set()
        else:
            cv.pack(fill="both", expand=True)

        self._popup = pop
        self._paint_rows()
        self._scroll_to_current()
        def _wheel(event):
            delta = -1 if wheel_delta(event) > 0 else 1
            cv.yview_scroll(delta, "units")
            return "break"
        for seq in wheel_events(cv):
            cv.bind(seq, _wheel)
            pop.bind(seq, _wheel)
        pop.bind("<Escape>", lambda e: self._close())

    def _paint_rows(self):
        cv = self._popup_canvas
        if cv is None:
            return
        cv.delete("all")
        n = len(self._filtered)
        cv.configure(scrollregion=(0, 0, self._cw, n * self._row_h + 8))
        if not n:
            cv.create_text(self._cw / 2.0, 28, text=self.search_empty,
                           fill=FG_DIM, font=self._font)
            return
        for pos, idx in enumerate(self._filtered):
            top = 4 + pos * self._row_h
            cy = top + self._row_h / 2.0
            if idx == self._index:
                rounded_rect(cv, 5, top + 1, self._cw - 5,
                             top + self._row_h - 1, 5, ACCENT_SOFT)
            cv.create_text(12, cy, text=self._fit_text(self.values[idx],
                                                       self._font,
                                                       self._cw - 26),
                           anchor="w", fill=FG_TEXT, font=self._font)
            hit = cv.create_rectangle(0, top, self._cw, top + self._row_h,
                                      fill="", outline="")
            cv.tag_bind(hit, "<Button-1>", lambda e, k=idx: self._choose(k))

    def _scroll_to_current(self):
        cv = self._popup_canvas
        if cv is None or self._index not in self._filtered:
            return
        pos = self._filtered.index(self._index)
        first = max(0, pos - self._visible_rows + 1)
        total = max(1, len(self._filtered) * self._row_h + 8)
        cv.yview_moveto(float(first * self._row_h) / float(total))

    def _filter(self, query):
        q = (query or "").strip().casefold()
        if q:
            self._filtered = [i for i in range(len(self.values))
                              if q in self._search_text(i)]
        else:
            self._filtered = list(range(len(self.values)))
        self._paint_rows()
        if self._popup_canvas is not None:
            self._popup_canvas.yview_moveto(0)

    def _choose(self, idx):
        if not self._enabled:
            return
        if not (0 <= idx < len(self.values)):
            return
        self._index = idx
        self._close()
        self._paint(False)
        if self.on_change:
            self.on_change()

    def _close(self):
        if self._popup is not None:
            try:
                self._popup.destroy()
            except Exception:
                pass
        self._popup = None
        self._popup_canvas = None
        self._filtered = []


class Check(_Canvas):
    """方形勾选框 + 文字，整行可点。"""

    def __init__(self, master, text="", variable=None, command=None,
                 width=200, height=24, bg=BG_CARD, font=None):
        super().__init__(master, width, height, bg, cursor="hand2")
        self.text = text
        self.var = variable if variable is not None else tk.BooleanVar(value=False)
        self.command = command
        self.font = font or ("Microsoft YaHei UI", 10)
        self.bind("<Button-1>", self._toggle)
        self.bind("<Enter>", lambda e: self._paint(True))
        self.bind("<Leave>", lambda e: self._paint(False))
        self.bind("<Configure>", lambda e: self._resize(e))
        self._paint(False)

    def _resize(self, event):
        self._cw, self._ch = event.width, event.height
        self._paint(False)

    def get(self):
        return bool(self.var.get())

    def set(self, val):
        self.var.set(bool(val))
        self._paint(False)

    def refresh(self):
        self._paint(False)

    def _toggle(self, _e=None):
        self.var.set(not self.var.get())
        self._paint(False)
        if self.command:
            self.command()

    def _paint(self, hover):
        if self._cw <= 1 or self._ch <= 1:
            return
        self.delete("all")
        box = max(14, int(self._ch * 0.62))
        y0 = (self._ch - box) / 2.0
        on = bool(self.var.get())
        fill = ACCENT if on else (BG_HOVER if hover else BG_INPUT)
        rounded_rect(self, 2, y0, 2 + box, y0 + box, 4, fill,
                     ACCENT if on else BORDER)
        if on:
            cx, cy = 2 + box / 2.0, y0 + box / 2.0
            self.create_line(cx - 4, cy, cx - 1.5, cy + 3, cx + 4.5, cy - 3.5,
                             fill=FG_ON_ACCENT, width=2,
                             capstyle="round", joinstyle="round")
        self.create_text(2 + box + 9, self._ch / 2.0,
                         text=self._fit_text(self.text, self.font,
                                             self._cw - box - 20),
                         anchor="w", fill=FG_TEXT if on or hover else FG_DIM,
                         font=self.font)


class Tabs(_Canvas):
    """按字体实测宽度分行，绘制和点击共用同一组标签边界。"""

    PAD_X = 8
    MIN_W = 28

    def __init__(self, master, labels=(), index=0, width=300, height=38,
                 bg=BG_APP, font=None, on_change=None):
        super().__init__(master, width, height, bg)
        self.labels = list(labels)
        self._inserted_tabs = ()
        self._index = index
        self.font = font or ("Microsoft YaHei UI", 10)
        self._font = tkfont.Font(font=self.font)
        self._row_height = int(height)
        self._hitboxes = []
        self._widths = []
        self.on_change = on_change
        self.bind("<Button-1>", self._click)
        self.bind("<Configure>", self._resize)
        self._paint()

    def _resize(self, event):
        self._cw, self._ch = event.width, event.height
        self._paint()

    def current(self):
        return self._index

    def select(self, idx, quiet=False):
        if idx == self._index and not quiet:
            return
        self._index = idx
        self._paint()
        if self.on_change and not quiet:
            self.on_change(idx)

    def set_labels(self, labels, inserted_tabs=()):
        self.labels = list(labels)
        self._inserted_tabs = tuple(inserted_tabs)
        self._widths = []
        self._paint()

    def _tab_items(self):
        items = list(enumerate(self.labels))
        for offset, index, label in self._inserted_tabs:
            items.insert(offset, (index, label))
        return items

    def _rows(self, items):
        # Preserve display order. Minimize row count, then uneven tab counts
        # and finally uneven free space. The logical page IDs stay untouched.
        cw = max(1, self._cw)
        natural = [min(cw, max(self.MIN_W, self._font.measure(label) + 2 * self.PAD_X))
                   for _, label in items]
        best = [(0, 0, 0)]
        start = [0]
        for end in range(1, len(items) + 1):
            used = 0
            choice = None
            for first in range(end - 1, -1, -1):
                used += natural[first]
                if used > cw:
                    break
                rows, counts, slack = best[first]
                cost = (rows + 1, counts + (end - first) ** 2, slack + (cw - used) ** 2)
                if choice is None or cost < choice:
                    choice, cut = cost, first
            best.append(choice)
            start.append(cut)
        result = []
        end = len(items)
        while end:
            first = start[end]
            widths = natural[first:end]
            extra = (cw - sum(widths)) / len(widths)
            result.append([w + extra for w in widths])
            end = first
        return result[::-1]

    def _tab_widths(self):
        return [w for row in self._rows(self._tab_items()) for w in row]

    def _click(self, event):
        for left, top, right, bottom, index in self._hitboxes:
            if left <= event.x < right and top <= event.y < bottom:
                self.select(index)
                return

    def _paint(self):
        self.delete("all")
        self._hitboxes = []
        self._widths = []
        if self._cw <= 1:
            return
        items = self._tab_items()
        top = 0
        for widths in self._rows(items):
            row = []
            left = 0
            edge = 0.0
            height = self._row_height
            for col, width in enumerate(widths):
                index, label = items[len(self._widths)]
                edge += width
                right = self._cw if col == len(widths) - 1 else round(edge)
                self._widths.append(right - left)
                active = index == self._index
                # A single unusually long translation can wrap within its own row.
                text = self.create_text(0, 0, text=label, font=self.font,
                                        width=max(1, right - left - 4), justify="center",
                                        fill=FG_TEXT if active else FG_DIM)
                box = self.bbox(text)
                if box:
                    height = max(height, box[3] - box[1] + 10)
                row.append((left, right, index, text, label))
                left = right
            bottom = top + height
            for left, right, index, text, label in row:
                cx = (left + right) / 2
                self.coords(text, cx, top + height / 2 - 1)
                self._hitboxes.append((left, top, right, bottom, index))
                if index == self._index:
                    half = min(self._font.measure(label) / 2 + 8, (right - left) / 2 - 2)
                    if half > 0:
                        rounded_rect(self, cx - half, bottom - 3, cx + half, bottom - 1,
                                     1, ACCENT)
            top = bottom
        requested = max(top, self._row_height)
        if int(self.cget("height")) != requested:
            self.configure(height=requested)
        self.create_line(0, requested - 0.5, self._cw, requested - 0.5, fill=BORDER)


class Progress(tk.Canvas):
    """极简进度条：0..1；-1 表示进度未知（只画底色）。"""

    def __init__(self, master, height=8, bg=BG_CARD, color=ACCENT, width=120):
        super().__init__(master, height=height, bg=bg, highlightthickness=0,
                         bd=0, width=width, takefocus=0)
        self._value = -1.0
        self.color = color
        self.bind("<Configure>", lambda e: self._paint())
        self._paint()

    def set(self, value, color=None):
        try:
            value = float(value)
        except (TypeError, ValueError):
            value = -1.0
        self._value = max(-1.0, min(1.0, value))
        if color:
            self.color = color
        self._paint()

    def get(self):
        return self._value

    def _paint(self):
        self.delete("all")
        w = self.winfo_width()
        h = self.winfo_height()
        if w <= 2 or h <= 2:
            return
        rounded_rect(self, 0, 0, w, h, min(h / 2.0, RADIUS), BG_INPUT, "")
        if self._value <= 0.0:
            return
        fill_w = max(2.0, w * self._value)
        rounded_rect(self, 0, 0, fill_w, h, min(h / 2.0, RADIUS), self.color, "")


class Separator(tk.Frame):
    def __init__(self, master, color=BORDER, height=1):
        super().__init__(master, bg=color, height=height)


def wheel_events(widget):
    if widget.tk.call("tk", "windowingsystem") == "x11":
        return ("<Button-4>", "<Button-5>")
    return ("<MouseWheel>",)


def wheel_delta(event):
    return {4: 120, 5: -120}.get(getattr(event, "num", None), getattr(event, "delta", 0))


class ScrollArea(tk.Frame):
    """可纵向滚动的容器：内容放到 .inner 里，宽度自动跟随。"""

    def __init__(self, master, bg=BG_APP, scrollbar_style=None):
        super().__init__(master, bg=bg)
        self.canvas = tk.Canvas(self, bg=bg, highlightthickness=0, bd=0,
                                takefocus=0)
        self.inner = tk.Frame(self.canvas, bg=bg)
        self._win = self.canvas.create_window((0, 0), window=self.inner,
                                              anchor="nw")
        self._vsb = None
        self.canvas.pack(side="left", fill="both", expand=True)
        if scrollbar_style:
            self._vsb = ttk.Scrollbar(self, orient="vertical",
                                      style=scrollbar_style,
                                      command=self.canvas.yview)
            self.canvas.configure(yscrollcommand=self._on_scroll)
        self.inner.bind("<Configure>", self._on_inner)
        self.canvas.bind("<Configure>", self._on_canvas)
        self.bind("<Enter>", lambda e: self._bind_wheel(True))
        self.bind("<Leave>", lambda e: self._bind_wheel(False))

    def _on_inner(self, _e=None):
        self.canvas.configure(scrollregion=self.canvas.bbox("all"))

    def _on_canvas(self, event):
        self.canvas.itemconfigure(self._win, width=event.width)

    def _on_scroll(self, first, last):
        if not self._vsb:
            return
        if float(first) <= 0.0 and float(last) >= 1.0:
            self._vsb.pack_forget()
        elif not self._vsb.winfo_manager():
            # Reserve the scrollbar before the canvas takes the remaining width.
            self._vsb.pack(side="right", fill="y", padx=(4, 0), before=self.canvas)
        self._vsb.set(first, last)

    def _bind_wheel(self, on):
        for seq in wheel_events(self):
            if on:
                self.bind_all(seq, self._wheel, add="+")
            else:
                self.unbind_all(seq)

    def _wheel(self, event):
        if isinstance(event.widget, (tk.Text, tk.Listbox, ttk.Treeview)):
            return
        self.canvas.yview_scroll(int(-1 * (wheel_delta(event) / 120)), "units")
