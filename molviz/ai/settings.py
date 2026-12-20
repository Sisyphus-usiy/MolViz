# -*- coding: utf-8 -*-
r"""「AI 设置」窗：服务商预设 + base_url + API Key + 模型 + 测试连接 + 保存。

普通用户不用再手写 %USERPROFILE%\.molviz\ai.json：
选服务商、粘贴 Key、点「测试连接」确认能通，再点「保存」就生效。

界面全部用 molviz.ui 的自绘控件（Button / Select），不引任何第三方依赖；
测试连接在后台线程里跑，结果用 queue + after 轮询回主线程，不卡界面。
"""

from __future__ import annotations

import queue
import sys
import threading
import tkinter as tk

from .. import i18n, ui
from .client import probe_connection
from .config import config_path, load_config, save_config

def dark_titlebar(win):
    """把 Windows 系统标题栏刷成深色（Win10 1809+ / Win11），失败就保持原样。

    Tk 不能给 toplevel 自绘系统标题栏，只能请 DWM 把标题栏按深色模式画；
    属性 20 是 Win10 build 18985 之后的 DWMWA_USE_IMMERSIVE_DARK_MODE，
    更老的版本用 19。拿不到窗口句柄或系统不支持时静默跳过，不影响功能。
    """
    if not sys.platform.startswith("win"):
        return False
    try:
        import ctypes
        from ctypes import wintypes

        hwnd = wintypes.HWND(int(win.wm_frame(), 16))
        value = ctypes.c_int(1)
        dwm = ctypes.windll.dwmapi
        for attr in (20, 19):
            hr = dwm.DwmSetWindowAttribute(
                hwnd, ctypes.c_uint(attr), ctypes.byref(value), ctypes.sizeof(value)
            )
            if hr == 0:
                # Win11 还会把标题栏底色/文字色带到深色，顺手对齐卡片色
                clr = ctypes.c_uint32(0x00000000 | (0x1F << 16) | (0x16 << 8) | 0x12)
                for attr2 in (35, 36):  # DWMWA_CAPTION_COLOR / DWMWA_TEXT_COLOR
                    dwm.DwmSetWindowAttribute(
                        hwnd, ctypes.c_uint(attr2), ctypes.byref(clr), ctypes.sizeof(clr)
                    )
                return True
    except Exception:
        return False
    return False


TEST_TIMEOUT_S = 10.0
# 「测试连接」拿到 /models 列表后，下拉最多列这么多项（再多就只显示前 60 个）。
MODEL_LIMIT = 60

# 预设服务商：label_key 走 i18n，base_url / model 只是默认值，界面上仍可手改。
# 模型名随服务商更新会过时，所以以「测试连接」拉回来的实时列表为准（见 _finish_test）。
PROVIDERS = (
    {"key": "deepseek", "label_key": "ai.settings.provider.deepseek",
     "base_url": "https://api.deepseek.com/v1", "model": "deepseek-flash",
     "models": ("deepseek-flash", "deepseek-v4-pro")},
    {"key": "siliconflow", "label_key": "ai.settings.provider.siliconflow",
     "base_url": "https://api.siliconflow.cn/v1",
     "model": "deepseek-ai/DeepSeek-V3",
     "models": ("deepseek-ai/DeepSeek-V3",
                "Qwen/Qwen2.5-72B-Instruct")},
    {"key": "openai", "label_key": "ai.settings.provider.openai",
     "base_url": "https://api.openai.com/v1", "model": "gpt-4o-mini",
     "models": ("gpt-4o-mini", "gpt-4o")},
    {"key": "moonshot", "label_key": "ai.settings.provider.moonshot",
     "base_url": "https://api.moonshot.cn/v1", "model": "moonshot-v1-8k",
     "models": ("moonshot-v1-8k", "moonshot-v1-32k")},
    {"key": "custom", "label_key": "ai.settings.provider.custom",
     "base_url": "", "model": "", "models": ()},
)


def _norm_url(value):
    return str(value or "").strip().rstrip("/").lower()


def provider_key(base_url):
    """按 base_url 认服务商；认不出返回 "custom"。"""
    target = _norm_url(base_url)
    if not target:
        return "custom"
    for prov in PROVIDERS:
        if prov["base_url"] and _norm_url(prov["base_url"]) == target:
            return prov["key"]
    return "custom"


def provider_label(base_url, tr=None):
    """服务商显示名（认不出就是「自定义」）。"""
    tr = tr or i18n.Translator("zh")
    for prov in PROVIDERS:
        if prov["key"] == provider_key(base_url):
            return tr(prov["label_key"])
    return tr("ai.settings.provider.custom")


class AISettingsDialog(tk.Toplevel):
    """设置窗；构造时只搭界面（窗口保持隐藏），run() 才显示并阻塞。

    非模态（原因见 run()）：设置窗里要用自绘下拉，模态 grab 会吞掉浮层点击。
    """

    def __init__(self, master, app=None, config=None, on_saved=None,
                 probe=None, timeout=TEST_TIMEOUT_S):
        super().__init__(master)
        self.app = app
        self.tr = (getattr(app, "tr", None) if app is not None else None) \
            or i18n.Translator("zh")
        dpi = 1.0
        try:
            dpi = max(1.0, float(self.winfo_fpixels("1i")) / 96.0)
        except Exception:  # noqa: BLE001
            dpi = 1.0
        self.sp = getattr(app, "sp", None) or (lambda v: int(round(v * dpi)))
        self.font = getattr(app, "_font", None) or (
            lambda size=10, bold=False: ("Microsoft YaHei UI", size, "bold")
            if bold else ("Microsoft YaHei UI", size))
        self.config = config if config is not None else load_config()
        self.path = getattr(self.config, "path", "") or config_path()
        self.on_saved = on_saved
        self._probe = probe or probe_connection
        self.timeout = float(timeout or TEST_TIMEOUT_S)
        self._queue = queue.Queue()
        self._testing = False
        # 「测试连接」成功后从 /models 拉回来的模型 id（None = 还没拉过）
        self._fetched_models = None
        self._poll_job = None
        self.saved = False
        self.result = None

        self.withdraw()
        self.title(self.tr("ai.settings.title"))
        self.configure(bg=ui.BG_APP)
        self.resizable(False, False)
        dark_titlebar(self)
        self._build()
        self._load_values()
        self._place_over(master)
        self.bind("<Escape>", lambda _e: self.cancel())
        self.bind("<Return>", lambda _e: self.save())
        self.protocol("WM_DELETE_WINDOW", self.cancel)

    # ------------------------------------------------------------ 布局
    def _build(self):
        sp, font = self.sp, self.font
        self.canvas = tk.Canvas(self, bg=ui.BG_APP, highlightthickness=0, bd=0,
                                width=sp(474), height=sp(380))
        self.canvas.pack(fill="both", expand=True)
        self.body = tk.Frame(self.canvas, bg=ui.BG_CARD)
        self._win = self.canvas.create_window(2, 2, window=self.body,
                                              anchor="nw")
        self.canvas.bind("<Configure>", self._on_resize)

        box = tk.Frame(self.body, bg=ui.BG_CARD)
        box.pack(fill="both", expand=True, padx=sp(20), pady=sp(16))
        box.columnconfigure(1, weight=1)

        self.lbl_title = tk.Label(box, text=self.tr("ai.settings.title"),
                                  bg=ui.BG_CARD, fg=ui.FG_TEXT, anchor="w",
                                  font=font(12, True))
        self.lbl_title.grid(row=0, column=0, columnspan=2, sticky="w")
        self.lbl_sub = tk.Label(box, text=self.tr("ai.settings.subtitle"),
                                bg=ui.BG_CARD, fg=ui.FG_DIM, anchor="w",
                                justify="left", wraplength=sp(410),
                                font=font(8))
        self.lbl_sub.grid(row=1, column=0, columnspan=2, sticky="w",
                          pady=(sp(4), sp(14)))

        self._label(box, "ai.settings.provider", 2)
        self.cmb_provider = ui.Select(
            box, values=self._provider_labels(), index=len(PROVIDERS) - 1,
            width=sp(220), height=sp(30), bg=ui.BG_CARD, font=font(10),
            on_change=self._on_provider)
        self.cmb_provider.grid(row=2, column=1, sticky="ew", pady=sp(5))

        self._label(box, "ai.settings.base_url", 3)
        _wrap, self.ent_base = self._field(box, 3)

        self._label(box, "ai.settings.api_key", 4)
        key_row = tk.Frame(box, bg=ui.BG_CARD)
        key_row.grid(row=4, column=1, sticky="ew")
        key_row.columnconfigure(0, weight=1)
        _kwrap, self.ent_key = self._field(key_row, 0, show="\u2022")
        self.btn_show = ui.Button(key_row, text=self.tr("ai.settings.show"),
                                  width=sp(50), height=sp(28), kind="ghost",
                                  bg=ui.BG_CARD, font=font(8),
                                  command=self._toggle_key)
        self.btn_show.grid(row=0, column=1, sticky="e", padx=(sp(6), 0))

        self._label(box, "ai.settings.model", 5)
        self.cmb_model = ui.Select(
            box, values=(), index=-1, width=sp(220), height=sp(30),
            bg=ui.BG_CARD, font=font(10), on_change=self._on_model)
        self.cmb_model.grid(row=5, column=1, sticky="ew", pady=sp(5))

        self.lbl_custom = self._label(box, "ai.settings.model_custom_label", 6)
        self.wrap_custom, self.ent_model = self._field(box, 6)
        self.lbl_custom.grid_remove()
        self.wrap_custom.grid_remove()
        self._custom_shown = False

        self.lbl_models = tk.Label(box, text="", bg=ui.BG_CARD, fg=ui.FG_FAINT,
                                   anchor="w", justify="left",
                                   wraplength=sp(400), font=font(8))
        self.lbl_models.grid(row=7, column=1, sticky="w")

        self._label(box, "ai.settings.effort", 8)
        self.cmb_effort = ui.Select(box, values=(), width=sp(220), height=sp(30),
                                    bg=ui.BG_CARD, font=font(10))
        self.cmb_effort.grid(row=8, column=1, sticky="ew", pady=sp(5))
        self.lbl_result = tk.Label(box, text="", bg=ui.BG_CARD, fg=ui.FG_DIM,
                                   anchor="w", justify="left",
                                   wraplength=sp(410), font=font(9))
        self.lbl_result.grid(row=9, column=0, columnspan=2, sticky="w",
                             pady=(sp(12), sp(12)))

        row = tk.Frame(box, bg=ui.BG_CARD)
        row.grid(row=10, column=0, columnspan=2, sticky="ew")
        row.columnconfigure(0, weight=1)
        self.btn_test = ui.Button(row, text=self.tr("ai.settings.test"),
                                  width=sp(96), height=sp(30),
                                  kind="default", bg=ui.BG_CARD, font=font(9),
                                  command=self.on_test)
        self.btn_test.grid(row=0, column=0, sticky="w")
        self.btn_cancel = ui.Button(row, text=self.tr("ai.settings.cancel"),
                                    width=sp(74), height=sp(30), kind="ghost",
                                    bg=ui.BG_CARD, font=font(9),
                                    command=self.cancel)
        self.btn_cancel.grid(row=0, column=1, sticky="e", padx=(0, sp(8)))
        self.btn_save = ui.Button(row, text=self.tr("ai.settings.save"),
                                  width=sp(86), height=sp(30), kind="primary",
                                  bg=ui.BG_CARD, font=font(9),
                                  command=self.save)
        self.btn_save.grid(row=0, column=2, sticky="e")

    def _label(self, parent, key, row):
        lbl = tk.Label(parent, text=self.tr(key), bg=ui.BG_CARD,
                       fg=ui.FG_DIM, anchor="w", font=self.font(9))
        lbl.grid(row=row, column=0, sticky="w", padx=(0, self.sp(12)),
                 pady=self.sp(5))
        return lbl

    def _field(self, parent, row, show=""):
        """带内边距的输入框（外层 Frame 画边框，Entry 自己无边框）。"""
        sp = self.sp
        wrap = tk.Frame(parent, bg=ui.BG_INPUT, highlightthickness=1,
                        highlightbackground=ui.BORDER,
                        highlightcolor=ui.ACCENT)
        wrap.grid(row=row, column=1, sticky="ew", pady=sp(5))
        entry = tk.Entry(wrap, bd=0, relief="flat", bg=ui.BG_INPUT,
                         fg=ui.FG_TEXT, insertbackground=ui.ACCENT,
                         highlightthickness=0, font=self.font(10), show=show)
        entry.pack(fill="x", padx=sp(8), pady=sp(5))
        entry.bind("<FocusIn>",
                   lambda _e: wrap.configure(highlightbackground=ui.ACCENT))
        entry.bind("<FocusOut>",
                   lambda _e: wrap.configure(highlightbackground=ui.BORDER))
        return wrap, entry

    def _on_resize(self, event):
        w, h = max(2, int(event.width)), max(2, int(event.height))
        self.canvas.delete("card")
        pts = ui.rounded_points(0.5, 0.5, w - 0.5, h - 0.5, 13)
        self.canvas.create_polygon(pts, fill=ui.BG_CARD, outline=ui.BORDER,
                                   width=1, tags="card")
        self.canvas.tag_lower("card")
        self.canvas.itemconfigure(self._win, width=max(1, w - 4),
                                  height=max(1, h - 4))

    def _place_over(self, master):
        """按内容算尺寸，居中到主窗口上；算不出就居中到屏幕。"""
        self.update_idletasks()
        w = max(self.body.winfo_reqwidth(), self.sp(474)) + 4
        h = self.body.winfo_reqheight() + 4
        self.canvas.configure(width=w, height=h)
        x = y = 0
        try:
            parent = master.winfo_toplevel() if master is not None else None
            pw, ph = parent.winfo_width(), parent.winfo_height()
            if pw > 1 and ph > 1:
                x = parent.winfo_rootx() + (pw - w) // 2
                y = parent.winfo_rooty() + (ph - h) // 2
            else:
                x = (self.winfo_screenwidth() - w) // 2
                y = (self.winfo_screenheight() - h) // 3
        except Exception:  # noqa: BLE001
            x = (self.winfo_screenwidth() - w) // 2
            y = (self.winfo_screenheight() - h) // 3
        x = max(0, min(x, max(0, self.winfo_screenwidth() - w)))
        y = max(0, min(y, max(0, self.winfo_screenheight() - h)))
        self.geometry("%dx%d+%d+%d" % (w, h, x, y))
        self.minsize(w, h)

    # ------------------------------------------------------------ 取值
    @staticmethod
    def _value(entry):
        try:
            return entry.get().strip()
        except tk.TclError:
            return ""

    @staticmethod
    def _set_entry(entry, text):
        entry.delete(0, "end")
        if text:
            entry.insert(0, text)

    def _provider_labels(self):
        return tuple(self.tr(p["label_key"]) for p in PROVIDERS)

    def _provider(self):
        idx = self.cmb_provider.current()
        if 0 <= idx < len(PROVIDERS):
            return PROVIDERS[idx]
        return PROVIDERS[-1]

    def _load_values(self):
        cfg = self.config
        base = getattr(cfg, "base_url", "") or ""
        self._set_entry(self.ent_base, base)
        self._set_entry(self.ent_key, getattr(cfg, "api_key", "") or "")
        self._efforts(base, getattr(cfg, "reasoning_effort", "default"))
        key = provider_key(base)
        for i, prov in enumerate(PROVIDERS):
            if prov["key"] == key:
                self.cmb_provider.current(i)
                break
        self._rebuild_models()
        model = getattr(cfg, "model", "") or self._provider()["model"]
        self._apply_model(model)
        self._sync_hint()
        self._set_result(self.tr("ai.settings.ready"), ui.FG_FAINT)

    def _sync_hint(self):
        if self._fetched_models is not None:
            total = len(self._fetched_models)
            if total > MODEL_LIMIT:
                text = self.tr("ai.settings.models_fetched_more",
                               n=total, shown=MODEL_LIMIT)
            else:
                text = self.tr("ai.settings.models_fetched", n=total)
        else:
            models = self._provider().get("models") or ()
            if models:
                text = self.tr("ai.settings.models_hint",
                               models=" · ".join(models))
            else:
                text = self.tr("ai.settings.models_hint_free")
        self.lbl_models.configure(text=text)

    # ------------------------------------------------------------ 模型下拉
    def _preset_models(self):
        """下拉里的预设项：优先用「测试连接」从服务商拉回来的实时列表。"""
        if self._fetched_models is not None:
            return list(self._fetched_models)[:MODEL_LIMIT]
        return list(self._provider().get("models") or ())

    def _model_options(self):
        models = self._preset_models()
        models.append(self.tr("ai.settings.model_custom"))
        return models

    def _is_custom_model(self):
        return self.cmb_model.current() >= len(self._preset_models())

    def _rebuild_models(self):
        options = self._model_options()
        self.cmb_model.configure_values(options)
        if self.cmb_model.current() < 0 and options:
            self.cmb_model.current(0)
        return options

    def _model_value(self):
        """下拉选中的预设，或「自定义…」下面输入框里的手填值。"""
        if self._is_custom_model():
            return self._value(self.ent_model)
        return self.cmb_model.get()

    def _apply_model(self, model):
        model = (model or "").strip()
        presets = self._preset_models()
        if model and model in presets:
            self.cmb_model.current(presets.index(model))
        elif model:
            self.cmb_model.current(len(presets))
            self._set_entry(self.ent_model, model)
        else:
            self.cmb_model.current(len(presets))
            self._set_entry(self.ent_model, "")
        self._sync_model_state()

    def _sync_model_state(self, focus=False):
        custom = self._is_custom_model()
        if custom:
            self.lbl_custom.grid()
            self.wrap_custom.grid()
            self.lbl_models.grid_remove()
        else:
            self.lbl_custom.grid_remove()
            self.wrap_custom.grid_remove()
            self.lbl_models.grid()
        self._custom_shown = custom
        self._refit()
        if custom and focus:
            try:
                self.ent_model.focus_set()
            except tk.TclError:
                pass

    def _refit(self):
        """显示/隐藏自定义输入框后按内容重算窗口高度。"""
        try:
            self.update_idletasks()
            w = max(self.body.winfo_reqwidth(), self.sp(474)) + 4
            h = self.body.winfo_reqheight() + 4
            self.canvas.configure(width=w, height=h)
            self.minsize(w, h)
            if self.winfo_ismapped():
                self.geometry("%dx%d+%d+%d" % (w, h, self.winfo_x(),
                                               self.winfo_y()))
        except tk.TclError:
            pass

    def _on_model(self, _idx=None):
        self._sync_model_state(focus=True)

    def _efforts(self, base, current="default"):
        from .config import effort_options
        self.effort_values = effort_options(base)
        labels = [self.tr("ai.settings.effort." + v) for v in self.effort_values]
        self.cmb_effort.configure_values(labels)
        self.cmb_effort.current(self.effort_values.index(current)
                                if current in self.effort_values else 0)

    def _on_provider(self):
        """选中预设：自动填 base_url，重建模型下拉并选中该服务商主模型。"""
        prov = self._provider()
        filled = []
        if prov["base_url"]:
            self._set_entry(self.ent_base, prov["base_url"])
            filled.append(prov["base_url"])
        self._fetched_models = None   # 换服务商就丢掉上一个服务商的实时列表
        self._rebuild_models()
        self._apply_model(prov["model"])
        self._efforts(prov["base_url"])
        self._sync_hint()
        if filled:
            self._set_result(self.tr("ai.settings.filled",
                                     provider=self.tr(prov["label_key"])),
                             ui.FG_FAINT)

    def _toggle_key(self):
        hidden = bool(self.ent_key.cget("show"))
        self.ent_key.configure(show="" if hidden else "\u2022")
        self.btn_show.configure_text(
            self.tr("ai.settings.hide") if hidden else self.tr("ai.settings.show"))

    def _set_result(self, text, color=ui.FG_DIM):
        try:
            self.lbl_result.configure(text=text, fg=color)
        except tk.TclError:
            pass

    # ------------------------------------------------------------ 测试连接
    def on_test(self):
        if self._testing:
            return
        base = self._value(self.ent_base)
        key = self._value(self.ent_key)
        model = self._model_value()
        if not base:
            self._set_result(self.tr("ai.settings.need_base_url"), ui.WARN_COLOR)
            return
        if not key:
            self._set_result(self.tr("ai.settings.need_key"), ui.WARN_COLOR)
            return
        self._testing = True
        self.btn_test.configure_text(self.tr("ai.settings.testing"))
        self.btn_test.command = None
        self._set_result(self.tr("ai.settings.testing"), ui.FG_DIM)
        worker = threading.Thread(target=self._probe_worker,
                                  args=(base, key, model), daemon=True)
        worker.start()
        self._drain()

    def _probe_worker(self, base, key, model):
        try:
            result = self._probe(base, key, model, timeout=self.timeout)
        except Exception as exc:  # noqa: BLE001 - 线程里绝不能让异常逃出去
            result = {"ok": False, "kind": "network", "status": 0,
                      "models": None, "model": model,
                      "message": "%s: %s" % (type(exc).__name__, exc)}
        self._queue.put(result)

    def _drain(self):
        """主线程轮询队列（不用工作线程直接碰 Tk）。"""
        self._poll_job = None
        try:
            if not self.winfo_exists():
                return
        except tk.TclError:
            return
        item = None
        while True:
            try:
                item = self._queue.get_nowait()
            except queue.Empty:
                break
        if item is None:
            self._poll_job = self.after(80, self._drain)
            return
        self._finish_test(item)

    def _finish_test(self, result):
        result = result or {}
        self._testing = False
        self.btn_test.configure_text(self.tr("ai.settings.test"))
        self.btn_test.command = self.on_test
        kind = str(result.get("kind") or "")
        ok = bool(result.get("ok"))
        if ok and kind == "ok_models":
            ids = result.get("model_ids") or []
            if self._apply_fetched(ids):
                count = len(ids)
            else:
                count = result.get("models")
            text = self.tr("ai.settings.test_ok_models",
                           n=count if count is not None else "?")
        elif ok:
            text = self.tr("ai.settings.test_ok_chat",
                           model=result.get("model") or self._model_value())
        elif kind == "auth":
            text = self.tr("ai.settings.test_auth")
        elif kind == "timeout":
            text = self.tr("ai.settings.test_timeout")
        elif kind == "empty":
            text = str(result.get("message") or "")
        else:
            text = self.tr("ai.settings.test_failed",
                           error=str(result.get("message") or "未知错误"))
        self._set_result(text, ui.OK_COLOR if ok else ui.BAD_COLOR)

    def _apply_fetched(self, ids):
        """用 /models 的实时列表重建下拉：当前值还在就保留，否则选第一个。"""
        unique = []
        for item in ids or ():
            value = str(item or "").strip()
            if value and value not in unique:
                unique.append(value)
        if not unique:
            return False
        current = self._model_value()
        self._fetched_models = unique
        self._rebuild_models()
        presets = self._preset_models()
        if current in presets:
            self.cmb_model.current(presets.index(current))
        else:
            self.cmb_model.current(0)
        self._sync_model_state()
        self._sync_hint()
        return True

    # ------------------------------------------------------------ 保存 / 取消
    def save(self):
        base = self._value(self.ent_base)
        key = self._value(self.ent_key)
        model = self._model_value()
        if not base:
            self._set_result(self.tr("ai.settings.need_base_url"), ui.WARN_COLOR)
            return False
        if not model:
            self._set_result(self.tr("ai.settings.need_model"), ui.WARN_COLOR)
            return False
        try:
            from .config import effort_options
            effort = self.effort_values[max(0, self.cmb_effort.current())]
            if effort not in effort_options(base):
                self._efforts(base)
                self._set_result(self.tr("ai.settings.effort.reset"), ui.BAD_COLOR)
                return False
            path = save_config(base_url=base, api_key=key, model=model,
                               extra={"reasoning_effort": effort},
                               path=self.path)
        except Exception as exc:  # noqa: BLE001 - 写盘失败要变成界面提示
            self._set_result(
                self.tr("ai.settings.save_failed",
                        error="%s: %s" % (type(exc).__name__, exc)),
                ui.BAD_COLOR)
            return False
        self.path = path
        self.saved = True
        self.result = load_config(path=path)
        callback = self.on_saved
        if callable(callback):
            try:
                callback(self.result)
            except Exception:  # noqa: BLE001 - 回调出错不影响保存结果
                pass
        try:
            self.destroy()
        except tk.TclError:
            pass
        return True

    def cancel(self):
        self.saved = False
        try:
            self.destroy()
        except tk.TclError:
            pass

    # ------------------------------------------------------------ 模态显示
    def _focus_first(self):
        try:
            self.ent_base.focus_set()
            self.ent_base.select_range(0, "end")
        except tk.TclError:
            pass

    def run(self):
        """显示并阻塞到关窗；返回是否保存成功。

        故意不 grab_set：Tk 的 local grab 会把不属于本窗口子树的指针事件
        全部重定向过来，而 ui.Select 的下拉浮层是独立的 Toplevel（不设 grab），
        一 grab 就会「浮层弹出来但点不中」。牺牲模态、换取下拉可用；
        重复打开由 AIPanel.open_settings 挡掉。
        """
        try:
            master = self.master
            self.transient(master.winfo_toplevel() if master is not None else None)
        except Exception:  # noqa: BLE001
            pass
        self.deiconify()
        self.lift()
        self.after(60, self._focus_first)
        self.wait_window(self)
        return self.saved
