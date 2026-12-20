# -*- coding: utf-8 -*-
"""编辑页（第 6 个侧栏标签页）。

这一页只负责界面与状态显示；真正的结构修改逻辑全部在 App.edit_* 里，
这样撤销栈、脏标记、状态栏只有一处真相，不会两边各说一套。
"""

import tkinter as tk

from . import elements
from . import fragments
from . import ui
from .element_picker import ElementPicker


class EditPanel(tk.Frame):
    """侧栏「编辑」页：模式提示 / 加原子与改元素 / 选中删除 / 成键 / 撤销 / 保存。"""

    def __init__(self, master, app):
        super().__init__(master, bg=ui.BG_APP)
        self.app = app
        self.element = "C"          # 当前元素（元素按钮的选中项）
        self.elem_btns = {}
        self._picker = None
        self._struct_rec = None     # 上一次结构工具的结果：(i18n 键, 是否警告, 参数)
        self._struct_mol = None     # 记下结果时用的分子对象（换分子后结果作废）
        self._frag_keys = fragments.keys()
        self._build()
        self.refresh_texts()

    # ------------------------------------------------------------ 构建
    def _label(self, parent, dim=ui.FG_DIM, size=9, wrap=326):
        """卡片里的一行说明文字：自动换行，左对齐。"""
        lb = tk.Label(parent, text="", bg=ui.BG_CARD, fg=dim, anchor="w",
                      justify="left", font=self.app._font(size),
                      wraplength=self.app.sp(wrap))
        return lb

    def _build(self):
        app = self.app
        sp = app.sp

        # ---- 模式提示
        card, body = app._card(self, "e_mode")
        card.pack(side="top", fill="x")
        self.lbl_mode = self._label(body, ui.FG_TEXT)
        self.lbl_mode.pack(fill="x")
        self.lbl_keys = self._label(body, ui.FG_FAINT)
        self.lbl_keys.pack(fill="x", pady=(sp(6), 0))

        # ---- 加原子 / 改元素
        card, body = app._card(self, "e_add")
        card.pack(side="top", fill="x", pady=(sp(10), 0))
        row = tk.Frame(body, bg=ui.BG_CARD)
        row.pack(fill="x")
        self.btn_elem = ui.Button(row, width=sp(144), height=sp(30),
                                  bg=ui.BG_CARD, font=app._font(10),
                                  command=self.open_picker)
        self.btn_elem.pack(side="left")
        self.btn_table = ui.Button(row, width=sp(104), height=sp(30),
                                   bg=ui.BG_CARD, font=app._font(9),
                                   command=self.open_picker)
        self.btn_table.pack(side="left", padx=(sp(8), 0))
        self.btn_place = ui.Button(body, width=sp(182), height=sp(28),
                                   bg=ui.BG_CARD, font=app._font(9),
                                   command=app.edit_arm_place)
        self.btn_place.pack(side="top", anchor="w", pady=(sp(8), 0))
        self.lbl_add = self._label(body)
        self.lbl_add.pack(fill="x", pady=(sp(6), 0))

        # ---- 选中与删除
        card, body = app._card(self, "e_atoms")
        card.pack(side="top", fill="x", pady=(sp(10), 0))
        self.lbl_sel = self._label(body, ui.FG_TEXT)
        self.lbl_sel.pack(fill="x")
        self.btn_del = ui.Button(body, width=sp(104), height=sp(28),
                                 bg=ui.BG_CARD, font=app._font(9),
                                 command=app.edit_delete_selected)
        self.btn_del.pack(side="top", anchor="w", pady=(sp(8), 0))
        self.lbl_del = self._label(body, ui.FG_FAINT)
        self.lbl_del.pack(fill="x", pady=(sp(6), 0))

        # ---- 成键与断键
        card, body = app._card(self, "e_bonds")
        card.pack(side="top", fill="x", pady=(sp(10), 0))
        line = tk.Frame(body, bg=ui.BG_CARD)
        line.pack(fill="x")
        self.btn_bond = ui.Button(line, width=sp(132), height=sp(28),
                                  bg=ui.BG_CARD, font=app._font(9),
                                  command=app.edit_cycle_bond)
        self.btn_bond.pack(side="left")
        self.btn_unbond = ui.Button(line, width=sp(84), height=sp(28),
                                    bg=ui.BG_CARD, font=app._font(9),
                                    command=app.edit_remove_bond)
        self.btn_unbond.pack(side="left", padx=(sp(8), 0))
        self.lbl_bond = self._label(body)
        self.lbl_bond.pack(fill="x", pady=(sp(6), 0))

        # ---- 结构工具（补氢 / UFF 预优化 / 清理重叠）
        card, body = app._card(self, "e_struct")
        card.pack(side="top", fill="x", pady=(sp(10), 0))
        line = tk.Frame(body, bg=ui.BG_CARD)
        line.pack(fill="x")
        self.btn_hadd = ui.Button(line, width=sp(78), height=sp(28),
                                  bg=ui.BG_CARD, font=app._font(9),
                                  command=app.edit_add_hydrogens)
        self.btn_hadd.pack(side="left")
        self.btn_uff = ui.Button(line, width=sp(112), height=sp(28),
                                 bg=ui.BG_CARD, font=app._font(9),
                                 command=app.edit_uff_relax)
        self.btn_uff.pack(side="left", padx=(sp(8), 0))
        self.btn_clean = ui.Button(line, width=sp(94), height=sp(28),
                                   bg=ui.BG_CARD, font=app._font(9),
                                   command=app.edit_clean_clashes)
        self.btn_clean.pack(side="left", padx=(sp(8), 0))
        pose_line = tk.Frame(body, bg=ui.BG_CARD)
        pose_line.pack(fill="x", pady=(sp(6), 0))
        self.btn_uff_pose = ui.Button(pose_line, width=sp(204), height=sp(28),
                                      bg=ui.BG_CARD, font=app._font(9),
                                      command=app.edit_uff_pose)
        self.btn_uff_pose.pack(side="left")
        self.lbl_struct = self._label(body, ui.FG_FAINT)
        self.lbl_struct.pack(fill="x", pady=(sp(6), 0))
        self.lbl_struct_res = self._label(body, ui.FG_FAINT)
        self.lbl_struct_res.pack(fill="x", pady=(sp(4), 0))

        # ---- 片段库（常用分子 / 官能团）
        card, body = app._card(self, "e_frag")
        card.pack(side="top", fill="x", pady=(sp(10), 0))
        row = tk.Frame(body, bg=ui.BG_CARD)
        row.pack(fill="x")
        self.cmb_frag = ui.Select(
            row, values=fragments.labels(app.lang), index=0,
            width=sp(238), height=sp(30), bg=ui.BG_CARD,
            font=app._font(9), searchable=True,
            search_keys=self._frag_search_keys(),
            search_hint=app.tr("ui.search"),
            search_empty=app.tr("ui.no_match"),
            on_change=self._on_frag_change)
        self.cmb_frag.pack(side="left", fill="x", expand=True)
        self.btn_frag = ui.Button(row, width=sp(72), height=sp(30),
                                  bg=ui.BG_CARD, font=app._font(9),
                                  command=self.on_insert_fragment)
        self.btn_frag.pack(side="left", padx=(sp(8), 0))
        self.lbl_frag_hint = self._label(body, ui.FG_FAINT)
        self.lbl_frag_hint.pack(fill="x", pady=(sp(6), 0))
        self.lbl_frag = self._label(body, ui.FG_TEXT)
        self.lbl_frag.pack(fill="x", pady=(sp(4), 0))

        # ---- 撤销与重做
        card, body = app._card(self, "e_undo")
        card.pack(side="top", fill="x", pady=(sp(10), 0))
        line = tk.Frame(body, bg=ui.BG_CARD)
        line.pack(fill="x")
        self.btn_undo = ui.Button(line, width=sp(96), height=sp(28),
                                  bg=ui.BG_CARD, font=app._font(9),
                                  command=app.edit_undo)
        self.btn_undo.pack(side="left")
        self.btn_redo = ui.Button(line, width=sp(96), height=sp(28),
                                  bg=ui.BG_CARD, font=app._font(9),
                                  command=app.edit_redo)
        self.btn_redo.pack(side="left", padx=(sp(8), 0))
        self.lbl_undo = self._label(body, ui.FG_FAINT)
        self.lbl_undo.pack(fill="x", pady=(sp(6), 0))

        # ---- 保存
        card, body = app._card(self, "e_file")
        card.pack(side="top", fill="x", pady=(sp(10), 0))
        self.lbl_dirty = self._label(body, ui.FG_TEXT)
        self.lbl_dirty.pack(fill="x")
        self.btn_wb = ui.Button(body, width=sp(148), height=sp(28),
                                bg=ui.BG_CARD, font=app._font(9),
                                command=app.edit_writeback)
        self.btn_wb.pack(side="top", anchor="w", pady=(sp(8), 0))
        self.lbl_wb = self._label(body, ui.FG_FAINT)
        self.lbl_wb.pack(fill="x", pady=(sp(6), 0))

    # ------------------------------------------------------------ 文案
    def refresh_texts(self):
        """语言切换时重设所有静态文案（含本页 7 张卡片的标题）。"""
        tr = self.app.tr
        self.btn_place.configure_text(tr("edit.add"))
        self.btn_table.configure_text(tr("edit.periodic"))
        self.btn_del.configure_text(tr("edit.del"))
        self.btn_bond.configure_text(tr("edit.bond"))
        self.btn_unbond.configure_text(tr("edit.unbond"))
        self.btn_undo.configure_text(tr("edit.undo"))
        self.btn_redo.configure_text(tr("edit.redo"))
        self.btn_wb.configure_text(tr("edit.writeback"))
        self.btn_hadd.configure_text(tr("edit.hadd"))
        self.btn_uff.configure_text(tr("edit.uff"))
        self.btn_uff_pose.configure_text(tr("edit.uff_pose"))
        self.btn_clean.configure_text(tr("edit.clean"))
        self.btn_frag.configure_text(tr("edit.frag_btn"))
        self.lbl_struct.configure(text=tr("edit.struct_hint"))
        self.lbl_frag_hint.configure(text=tr("edit.frag_hint"))
        self.cmb_frag.configure_values(
            fragments.labels(self.app.lang),
            search_keys=self._frag_search_keys())
        self.lbl_keys.configure(text=tr("edit.keys"))
        self.lbl_add.configure(text=tr("edit.add_hint"))
        self.lbl_del.configure(text=tr("edit.del_hint"))
        self.lbl_bond.configure(text=tr("edit.bond_hint"))
        self.lbl_wb.configure(text=tr("edit.writeback_hint"))
        # 卡片标题由这一页自己负责（app.refresh_texts 只刷它固定认识的那几张卡）
        for key in ("e_mode", "e_add", "e_atoms", "e_bonds", "e_struct",
                    "e_frag", "e_undo", "e_file"):
            head = self.app.card_heads.get(key)
            if head is not None:
                head.configure(text=tr("panel." + key))
        self._paint_struct_result()
        self._paint_frag_info()
        self.sync_state()

    # ------------------------------------------------------------ 片段库
    def _frag_search_keys(self):
        out = []
        for frag in fragments.FRAGMENTS:
            out.append("%s %s %s" % (frag.name_en, frag.formula(), frag.key))
        return out

    def _frag_current(self):
        idx = self.cmb_frag.current()
        if not 0 <= idx < len(self._frag_keys):
            return 0
        return idx

    def _on_frag_change(self, *_args):
        self._paint_frag_info()

    def _paint_frag_info(self):
        tr = self.app.tr
        frag = fragments.FRAGMENTS[self._frag_current()]
        self.lbl_frag.configure(text=tr(
            "edit.frag_info", name=frag.name(self.app.lang),
            formula=frag.formula(), n=frag.atom_count(),
            cat=tr("frag.cat." + frag.category)))

    def on_insert_fragment(self):
        frag = fragments.FRAGMENTS[self._frag_current()]
        self.app.edit_insert_fragment(frag.key)

    # ------------------------------------------------------------ 状态
    def set_element(self, sym):
        """切换当前元素（周期表按钮上的文字跟着走）。"""
        sym = elements.norm(sym)
        if elements.is_element(sym):
            self.element = sym
        self.sync_state()

    def open_picker(self):
        """打开元素周期表；已经开着就提到前面。"""
        if self._picker is not None:
            try:
                if self._picker.winfo_exists():
                    self._picker.lift()
                    return
            except Exception:
                pass
            self._picker = None
        self._picker = ElementPicker(
            self.winfo_toplevel(), self.app,
            on_pick=self.app.edit_pick_element,
            current=self.element,
            on_close=self._picker_closed)

    def _picker_closed(self):
        self._picker = None

    def sync_state(self):
        """把 App 的状态刷到界面上：模式、选中、撤销、脏标记、按钮可用性。"""
        app = self.app
        tr = app.tr
        mol = getattr(app, "mol", None)
        sel = list(getattr(app, "selection", None) or [])
        editing = bool(getattr(app, "_edit_on", False))
        stack = getattr(app, "_edit_stack", None)
        armed = bool(getattr(app, "_edit_place", False))

        # 模式提示
        if mol is None:
            self.lbl_mode.configure(text=tr("edit.no_mol"))
        else:
            key = "edit.on_hint" if editing else "edit.off_hint"
            self.lbl_mode.configure(text=tr(key))

        # 当前元素 / 周期表按钮
        self.btn_elem.configure_text(tr("edit.element_btn", sym=self.element,
                                        cn=elements.cn_name(self.element)))
        can_pick = bool(mol) and editing
        self.btn_elem.set_enabled(can_pick)
        self.btn_table.set_enabled(can_pick)
        self.cmb_frag.set_enabled(can_pick)
        self.btn_frag.set_enabled(can_pick)
        self._paint_frag_info()

        # 加原子按钮：待放置时显示「放置中…」
        self.btn_place.configure_text(
            tr("edit.add_armed") if armed else tr("edit.add"))
        self.btn_place.set_checked(armed)
        self.btn_place.set_enabled(bool(mol) and editing)

        # 选中情况
        n = mol.n_atoms() if mol else 0
        sel = [i for i in sel if 0 <= i < n]
        if not mol or not sel:
            self.lbl_sel.configure(text=tr("edit.sel_none"))
        elif len(sel) == 1:
            i = sel[0]
            sym = mol.atoms[i].sym
            self.lbl_sel.configure(text=tr("edit.sel_one", idx=i + 1, sym=sym,
                                           cn=elements.cn_name(sym)))
        elif len(sel) == 2:
            i, j = sel
            self.lbl_sel.configure(text=tr("edit.sel_two", i=i + 1, j=j + 1,
                                           d=mol.distance(i, j)))
        else:
            self.lbl_sel.configure(text=tr("edit.sel_many", n=len(sel)))

        self.btn_del.set_enabled(bool(mol) and editing and bool(sel))
        self.btn_bond.set_enabled(bool(mol) and editing and len(sel) == 2)
        self.btn_unbond.set_enabled(bool(mol) and editing and len(sel) == 2)

        # 结构工具：只要求有分子（补氢 / UFF / 清理重叠都不依赖选中）
        for btn in (self.btn_hadd, self.btn_uff, self.btn_uff_pose, self.btn_clean):
            btn.set_enabled(bool(mol and mol.atoms))
        self._paint_struct_result()

        # 撤销 / 重做
        cu = bool(stack is not None and stack.can_undo())
        cr = bool(stack is not None and stack.can_redo())
        self.btn_undo.set_enabled(cu)
        self.btn_redo.set_enabled(cr)
        if cu:
            self.lbl_undo.configure(text=tr("edit.undo_next",
                                            name=stack.undo_label()))
        elif cr:
            self.lbl_undo.configure(text=tr("edit.redo_next",
                                            name=stack.redo_label()))
        else:
            self.lbl_undo.configure(text=tr("edit.none"))

        # 脏标记 + 计数
        dirty = bool(app.is_dirty()) if mol else False
        parts = []
        if mol:
            parts.append(tr("edit.count", n=n, b=len(mol.bonds)))
        parts.append(tr("edit.dirty_yes") if dirty else tr("edit.dirty_no"))
        self.lbl_dirty.configure(text=" · ".join(parts))
        draft = mol is not None and not mol.path
        self.btn_wb.configure_text(tr("menu.save_structure" if draft else "edit.writeback"))
        self.lbl_wb.configure(text=tr("edit.save_hint" if draft else "edit.writeback_hint"))
        self.btn_wb.set_enabled(bool(mol and mol.atoms))

    # ------------------------------------------------------------ 结构工具结果
    def set_struct_result(self, key, warn=False, **kw):
        """显示上一次结构工具的结果；只存 i18n 键和参数，换语言时自动重画。"""
        self._struct_rec = (key, bool(warn), dict(kw))
        self._struct_mol = getattr(self.app, "mol", None)
        self._paint_struct_result()

    def _paint_struct_result(self):
        """按当前语言画结果行；换了分子就显示占位符，避免旧结果误导。"""
        tr = self.app.tr
        rec = getattr(self, "_struct_rec", None)
        mol = getattr(self.app, "mol", None)
        if rec is None or mol is None or mol is not getattr(self, "_struct_mol", None):
            self.lbl_struct_res.configure(text=tr("edit.none"), fg=ui.FG_FAINT)
            return
        key, warn, kw = rec
        self.lbl_struct_res.configure(text=tr(key, **kw),
                                      fg=ui.WARN_COLOR if warn else ui.FG_TEXT)
