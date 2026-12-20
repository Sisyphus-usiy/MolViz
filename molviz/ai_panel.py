# -*- coding: utf-8 -*-
"""AI 助手面板（右侧第 4 个标签页）。

对话记录用 Text 展示；工具调用以「⚙ 工具名({...})」的形式插在记录里。
需要确认的工具会在记录里插入「允许 / 拒绝」按钮，工作线程等主线程给结果。
"""

from __future__ import annotations

import json
import threading
import tkinter as tk
from tkinter import ttk

from . import ui
from .ai.agent import Agent
from .ai.config import load_config
from .ai.settings import AISettingsDialog, provider_label
from .ai.tools import ToolBox

CONFIRM_TIMEOUT_S = 300.0


class AIPanel(tk.Frame):
    """主窗口右侧的 AI 对话面板。"""

    def __init__(self, master, app, config=None, toolbox=None,
                 confirm_timeout=CONFIRM_TIMEOUT_S):
        super().__init__(master, bg=ui.BG_APP)
        self.app = app
        self.sp = getattr(app, "sp", lambda v: int(v))
        self._font = getattr(
            app, "_font",
            lambda size=10, bold=False: ("Microsoft YaHei UI", size))
        self.config = config if config is not None else load_config()
        self.toolbox = toolbox or ToolBox(app=app, on_open=self._open_from_ai)
        self.confirm_timeout = float(confirm_timeout)
        self.history = []
        self._busy = False
        self._build()
        self.refresh_texts()
        self._show_empty_hint()

    # ------------------------------------------------------------ 小工具
    @property
    def tr(self):
        return getattr(self.app, "tr", None) or (lambda key, **kw: key)

    def _post(self, func, *args):
        root = getattr(self.app, "root", None)
        try:
            target = root if root is not None else self
            target.after(0, lambda: self._safe(func, args))
            return True
        except Exception:  # noqa: BLE001
            return False

    @staticmethod
    def _safe(func, args):
        try:
            func(*args)
        except Exception:  # noqa: BLE001
            pass

    # ------------------------------------------------------------ 布局
    def _build(self):
        sp = self.sp
        font = self._font
        self.columnconfigure(0, weight=1)
        self.rowconfigure(1, weight=1)

        head = tk.Frame(self, bg=ui.BG_APP)
        head.grid(row=0, column=0, sticky="ew", padx=sp(10), pady=(sp(6), sp(6)))
        head.columnconfigure(0, weight=1)
        self.lbl_status = tk.Label(head, text="", bg=ui.BG_APP, fg=ui.FG_DIM,
                                   anchor="w", justify="left",
                                   wraplength=sp(228), font=font(8))
        self.lbl_status.grid(row=0, column=0, sticky="w")
        self.btn_settings = ui.Button(head, text="", width=sp(58), height=sp(24),
                                      kind="ghost", bg=ui.BG_APP, font=font(8),
                                      command=self.open_settings)
        self.btn_settings.grid(row=0, column=1, sticky="ne", padx=(sp(4), 0))
        self.btn_reload = ui.Button(head, text="", width=sp(70), height=sp(24),
                                    kind="ghost", bg=ui.BG_APP, font=font(8),
                                    command=self.reload_config)
        self.btn_reload.grid(row=0, column=2, sticky="ne", padx=(sp(4), 0))

        card = tk.Frame(self, bg=ui.BG_CARD, highlightthickness=1,
                        highlightbackground=ui.BORDER)
        card.grid(row=1, column=0, sticky="nsew", padx=sp(10))
        card.columnconfigure(0, weight=1)
        card.rowconfigure(0, weight=1)

        self.txt = tk.Text(card, bg=ui.BG_CARD, fg=ui.FG_TEXT,
                           insertbackground=ui.FG_TEXT, relief="flat", bd=0,
                           highlightthickness=0, wrap="word", state="disabled",
                           cursor="arrow", padx=sp(9), pady=sp(7),
                           font=font(9), spacing1=1, spacing3=5,
                           selectbackground=ui.ACCENT_SOFT)
        self.txt.grid(row=0, column=0, sticky="nsew")
        bar = ttk.Scrollbar(card, orient="vertical",
                            style="Slim.Vertical.TScrollbar",
                            command=self.txt.yview)
        bar.grid(row=0, column=1, sticky="ns")
        self.txt.configure(yscrollcommand=bar.set)
        self.txt.tag_configure("me", foreground=ui.ACCENT_HOVER,
                               font=font(9, True), spacing1=sp(6))
        self.txt.tag_configure("ai", foreground=ui.FG_TEXT)
        self.txt.tag_configure("tool", foreground=ui.WARN_COLOR,
                               font=font(9, True))
        self.txt.tag_configure("res", foreground=ui.FG_FAINT)
        self.txt.tag_configure("err", foreground=ui.BAD_COLOR)
        self.txt.tag_configure("ok", foreground=ui.OK_COLOR)
        self.txt.tag_configure("dim", foreground=ui.FG_FAINT)
        self.txt.tag_configure("empty_hint", foreground=ui.FG_FAINT)
        self.txt.tag_configure("confirm", foreground=ui.WARN_COLOR,
                               font=font(9, True))

        bottom = tk.Frame(self, bg=ui.BG_APP)
        bottom.grid(row=2, column=0, sticky="ew", padx=sp(10),
                    pady=(sp(6), sp(10)))
        bottom.columnconfigure(0, weight=1)

        wrap = tk.Frame(bottom, bg=ui.BG_INPUT, highlightthickness=1,
                        highlightbackground=ui.BORDER)
        wrap.grid(row=0, column=0, sticky="ew")
        wrap.columnconfigure(0, weight=1)
        self.input = tk.Text(wrap, height=4, width=1, bg=ui.BG_INPUT,
                             fg=ui.FG_TEXT, insertbackground=ui.ACCENT,
                             relief="flat", bd=0, highlightthickness=0,
                             wrap="word", padx=sp(7), pady=sp(6),
                             font=font(9))
        self.input.grid(row=0, column=0, sticky="ew")
        self.input.bind("<Control-Return>", self._on_hotkey)

        row = tk.Frame(bottom, bg=ui.BG_APP)
        row.grid(row=1, column=0, sticky="ew", pady=(sp(6), 0))
        row.columnconfigure(0, weight=1)
        self.lbl_hint = tk.Label(row, text="", bg=ui.BG_APP, fg=ui.FG_FAINT,
                                 anchor="w", font=font(8))
        self.lbl_hint.grid(row=0, column=0, sticky="w")
        self.btn_clear = ui.Button(row, text="", width=sp(60), height=sp(28),
                                   kind="ghost", bg=ui.BG_APP, font=font(9),
                                   command=self.clear)
        self.btn_clear.grid(row=0, column=1, sticky="e", padx=(0, sp(6)))
        self.btn_send = ui.Button(row, text="", width=sp(76), height=sp(28),
                                  kind="primary", bg=ui.BG_APP, font=font(9),
                                  command=self.on_send)
        self.btn_send.grid(row=0, column=2, sticky="e")

    # ------------------------------------------------------------ 文案 / 状态
    def refresh_texts(self):
        self.btn_reload.configure_text(self.tr("ai.reload"))
        self.btn_settings.configure_text(self.tr("ai.settings"))
        self.btn_clear.configure_text(self.tr("ai.clear"))
        self.lbl_hint.configure(text=self.tr("ai.hint"))
        if self._empty_hint_visible():
            self._show_empty_hint(force=True)
        self._refresh_status()

    def _refresh_status(self):
        cfg = self.config
        if getattr(cfg, "configured", False):
            text = self.tr("ai.status_configured",
                           provider=provider_label(cfg.base_url, self.tr),
                           model=cfg.model)
            color = ui.FG_DIM
        else:
            text = self.tr("ai.unconfigured", path=cfg.path)
            color = ui.WARN_COLOR
        error = getattr(cfg, "error", "")
        if error:
            text = "%s · %s" % (text, str(error)[:100])
            color = ui.WARN_COLOR
        self.lbl_status.configure(text=text, fg=color)
        self._sync_send()

    def _sync_send(self):
        if self._busy:
            self.btn_send.configure_text(self.tr("ai.thinking"))
            self.btn_send.command = None
            self.btn_clear.command = None
            return
        self.btn_send.configure_text(self.tr("ai.send"))
        configured = bool(getattr(self.config, "configured", False))
        self.btn_send.command = self.on_send if configured else None
        self.btn_clear.command = self.clear

    # ------------------------------------------------------------ 记录
    def _append(self, text, tag="ai", prefix=""):
        try:
            if not self.txt.winfo_exists():
                return
            self.txt.configure(state="normal")
            if prefix:
                self.txt.insert("end", prefix, (tag,))
            self.txt.insert("end", str(text) + "\n", tag)
            self.txt.see("end")
            self.txt.configure(state="disabled")
        except tk.TclError:
            pass

    def _empty_hint_visible(self):
        try:
            return bool(self.txt.tag_ranges("empty_hint"))
        except tk.TclError:
            return False

    def _clear_empty_hint(self):
        try:
            ranges = self.txt.tag_ranges("empty_hint")
            if ranges:
                self.txt.configure(state="normal")
                self.txt.delete(ranges[0], ranges[1])
                self.txt.configure(state="disabled")
        except tk.TclError:
            pass

    def _show_empty_hint(self, force=False):
        try:
            if not force and not self._empty_hint_visible():
                if self.txt.index("end-1c") != "1.0":
                    return
            self.txt.configure(state="normal")
            self.txt.delete("1.0", "end")
            self.txt.insert("end", self.tr("ai.empty") + "\n",
                            ("dim", "empty_hint"))
            self.txt.configure(state="disabled")
        except tk.TclError:
            pass

    @staticmethod
    def _brief(result):
        if not isinstance(result, dict):
            return str(result)[:280]
        if not result.get("ok", True):
            return "失败：" + str(result.get("error") or "未知错误")[:280]
        keys = ("path", "formula", "atoms", "route", "lines", "energy",
                "state", "count", "width", "height", "job_id")
        bits = []
        for key in keys:
            if key not in result:
                continue
            value = result[key]
            if value in (None, "", [], {}):
                continue
            if isinstance(value, float):
                value = "%.6f" % value
            bits.append("%s=%s" % (key, value))
        return ("成功 " + " · ".join(bits))[:300] if bits else "成功"

    # ------------------------------------------------------------ 发送 / 事件
    def _on_hotkey(self, _event=None):
        self.on_send()
        return "break"

    def on_send(self):
        if self._busy:
            return
        if not getattr(self.config, "configured", False):
            self._append(self.tr("ai.no_key"), "err")
            return
        text = self.input.get("1.0", "end").strip()
        if not text:
            return
        self.input.delete("1.0", "end")
        self._clear_empty_hint()
        self._append(text, "me", self.tr("ai.you") + "  ")
        self._busy = True
        self._sync_send()
        agent = Agent(
            self.config, self.toolbox,
            on_event=lambda kind, payload: self._post(self._on_event, kind, payload),
            confirm_callback=self._confirm,
        )
        worker = threading.Thread(target=self._worker, args=(agent, text),
                                  daemon=True)
        worker.start()

    def _worker(self, agent, text):
        try:
            result = agent.ask(text, history=list(self.history))
            self.history = result.get("history") or self.history
        except Exception as exc:  # noqa: BLE001
            self._post(self._on_event, "error",
                       {"message": "%s: %s" % (type(exc).__name__, exc)})
            self._post(self._on_event, "done",
                       {"text": "", "rounds": 0, "stopped": True})

    def _on_event(self, kind, payload):
        payload = payload or {}
        if kind == "assistant_text":
            text = str(payload.get("text") or "").strip()
            if text:
                self._append(text, "ai", "AI  ")
        elif kind == "tool_call":
            name = payload.get("name") or "?"
            args = payload.get("arguments") or {}
            try:
                arg_text = json.dumps(args, ensure_ascii=False)
            except Exception:  # noqa: BLE001
                arg_text = str(args)
            if len(arg_text) > 220:
                arg_text = arg_text[:217] + "..."
            self._append("%s(%s)" % (name, arg_text), "tool", "⚙ ")
        elif kind == "tool_result":
            result = payload.get("result") or {}
            tag = "res" if result.get("ok", True) else "err"
            self._append("    " + self._brief(result), tag)
        elif kind == "error":
            self._append(str(payload.get("message") or "未知错误"), "err", "✗ ")
        elif kind == "done":
            self._busy = False
            self._sync_send()

    # ------------------------------------------------------------ 确认
    def _confirm(self, name, args, preview_text=""):
        event = threading.Event()
        box = {"ok": False, "event": event, "frame": None}
        if not self._post(self._show_confirm, name, args, box,
                          str(preview_text or "")):
            return False
        if not event.wait(self.confirm_timeout):
            self._post(self._append, self.tr("ai.timeout"), "err")
            return False
        return bool(box.get("ok"))

    def _show_confirm(self, name, args, box, preview_text=""):
        text = str(preview_text or "").strip()
        if text:
            # 预检摘要 = 已经解析、校验过的任务，用户批准的就是它，而不是原始 JSON。
            if len(text) > 900:
                text = text[:897] + "..."
            self._append("%s：%s" % (self.tr("ai.confirm"), name), "confirm")
            for line in text.splitlines():
                self._append("    " + line, "dim")
        else:
            try:
                arg_text = json.dumps(args, ensure_ascii=False)
            except Exception:  # noqa: BLE001
                arg_text = str(args)
            if len(arg_text) > 260:
                arg_text = arg_text[:257] + "..."
            self._append("%s：%s(%s)" % (self.tr("ai.confirm"), name, arg_text),
                         "confirm")
        frame = tk.Frame(self.txt, bg=ui.BG_CARD)
        yes = ui.Button(frame, text=self.tr("ai.allow"), width=self.sp(58),
                        height=self.sp(26), kind="primary", bg=ui.BG_CARD,
                        font=self._font(8),
                        command=lambda: self._resolve_confirm(box, True))
        no = ui.Button(frame, text=self.tr("ai.deny"), width=self.sp(58),
                       height=self.sp(26), kind="default", bg=ui.BG_CARD,
                       font=self._font(8),
                       command=lambda: self._resolve_confirm(box, False))
        yes.pack(side="left", padx=(0, self.sp(6)))
        no.pack(side="left")
        self.txt.configure(state="normal")
        self.txt.window_create("end", window=frame)
        self.txt.insert("end", "\n")
        self.txt.see("end")
        self.txt.configure(state="disabled")
        box["frame"] = frame

    def _resolve_confirm(self, box, ok):
        box["ok"] = bool(ok)
        frame = box.get("frame")
        if frame is not None:
            try:
                frame.destroy()
            except Exception:  # noqa: BLE001
                pass
        self._append(self.tr("ai.allowed") if ok else self.tr("ai.denied"),
                     "ok" if ok else "dim")
        event = box.get("event")
        if event is not None:
            event.set()

    # ------------------------------------------------------------ 设置
    def open_settings(self):
        # 设置窗是「非模态」的（见 AISettingsDialog.run 的说明），这里挡住重复打开。
        old = getattr(self, "_settings_dlg", None)
        if old is not None:
            try:
                if old.winfo_exists():
                    old.lift()
                    old.focus_force()
                    return False
            except tk.TclError:
                pass
        dlg = AISettingsDialog(self, app=self.app, config=self.config,
                               on_saved=self.apply_config)
        self._settings_dlg = dlg
        try:
            return dlg.run()
        finally:
            self._settings_dlg = None

    def apply_config(self, cfg):
        self.config = cfg
        self._refresh_status()
        self._append(self.tr("ai.settings.applied"), "dim")

    # ------------------------------------------------------------ 其它
    def reload_config(self):
        cfg = load_config()
        self.config = cfg
        self._refresh_status()
        if cfg.configured:
            self._append(self.tr("ai.reloaded"), "dim")
        elif cfg.error:
            self._append(cfg.error, "err")

    def clear(self):
        if self._busy:
            return
        self.history = []
        try:
            self.txt.configure(state="normal")
            self.txt.delete("1.0", "end")
            self.txt.configure(state="disabled")
        except tk.TclError:
            pass
        self._show_empty_hint(force=True)

    def on_show(self):
        try:
            self.input.focus_set()
            self.txt.see("end")
        except Exception:  # noqa: BLE001
            pass

    def _open_from_ai(self, path):
        app = self.app
        if app is None or not hasattr(app, "open"):
            return False
        done = threading.Event()
        box = {"ok": False}

        def run():
            try:
                box["ok"] = bool(app.open(path, quiet=True))
            except Exception:  # noqa: BLE001
                box["ok"] = False
            finally:
                done.set()

        try:
            app.root.after(0, run)
        except Exception:  # noqa: BLE001
            return False
        done.wait(20.0)
        return box["ok"]
