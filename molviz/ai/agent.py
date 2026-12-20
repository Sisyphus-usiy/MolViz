# -*- coding: utf-8 -*-
"""function calling 循环：LLM -> 工具 -> LLM，直到模型给出最终答复。"""

from __future__ import annotations

import inspect
import json

from .client import AIClient, AIError
from .skill import SKILL_TEXT

MAX_ROUNDS = 8
MAX_TOOL_CHARS = 12000

_BASE_PROMPT = """你是 MolViz（分子视界）桌面程序内置的 AI 助手，帮用户读分子结构、生成 Gaussian 输入、渲染结构图、读输出文件、查看和提交计算任务。

工作方式：
- 需要事实（原子数、坐标、能量、文件内容、任务状态）时，调用工具去拿，不要凭空编造。
- 改文件或提交计算前，先简短说明你要做什么；save_input / write_text / run_job 会弹窗请用户确认，被拒绝就停下来问清楚，不要绕开。
- 一次只做用户要求的事；工具失败（ok=false）时读懂 error，换参数或向用户说明，不要重复同一个失败调用。
- 所有数值、路径都以工具返回为准；提到文件时给完整绝对路径。
- 用中文回答，简洁具体，不要长篇大论。
"""

# 系统提示 = 身份 + 工作手册。手册在 skill.py，改行为改那里。
SYSTEM_PROMPT = _BASE_PROMPT.rstrip() + "\n\n" + SKILL_TEXT.strip() + "\n"


class Agent:
    """带确认回调的 function calling 循环。

    on_event(kind, payload) 会在以下时机被调用：
    assistant_text / tool_call / tool_result / error / done。
    confirm_callback(name, args) -> bool 决定是否执行 needs_confirm 的工具；
    回调若接受第三个位置参数，会额外收到工具的预检摘要（preview 文本），
    确认框因此展示的是解析后的任务，而不是模型的原始参数。
    """

    def __init__(self, config, tools, on_event=None, confirm_callback=None,
                 client=None, max_rounds=MAX_ROUNDS):
        self.config = config
        self.tools = tools
        self.on_event = on_event
        self.confirm_callback = confirm_callback
        self.client = client or AIClient(config)
        self.max_rounds = max(1, int(max_rounds))
        self._schemas = self._collect_schemas(tools)

    @staticmethod
    def _collect_schemas(tools):
        if hasattr(tools, "schemas"):
            try:
                return list(tools.schemas())
            except Exception:  # noqa: BLE001
                return []
        schemas = []
        for item in tools or []:
            if isinstance(item, dict) and isinstance(item.get("schema"), dict):
                schemas.append(item["schema"])
        return schemas

    @staticmethod
    def _clean_history(history):
        out = []
        for item in history or []:
            if not isinstance(item, dict):
                continue
            role = item.get("role")
            if role not in ("user", "assistant", "tool", "system"):
                continue
            message = {"role": role}
            for key in ("content", "tool_calls", "tool_call_id", "name"):
                if key in item and item[key] is not None:
                    message[key] = item[key]
            if "content" not in message:
                message["content"] = ""
            out.append(message)
        return out

    def _emit(self, kind, payload):
        if self.on_event is None:
            return
        try:
            self.on_event(kind, payload)
        except Exception:  # noqa: BLE001
            pass

    def _dispatch(self, name, args):
        if hasattr(self.tools, "call"):
            return self.tools.call(name, args)
        for item in self.tools or []:
            if not isinstance(item, dict):
                continue
            schema = item.get("schema") or {}
            function = schema.get("function") or {}
            if function.get("name") != name:
                continue
            func = item.get("func")
            if func is None:
                return {"ok": False, "error": "工具没有实现：%s" % name}
            result = func(**args)
            if isinstance(result, dict):
                result.setdefault("ok", True)
                return result
            return {"ok": True, "result": result}
        return {"ok": False, "error": "未知工具：%s" % name}

    def _needs_confirm(self, name):
        if hasattr(self.tools, "needs_confirm"):
            try:
                return bool(self.tools.needs_confirm(name))
            except Exception:  # noqa: BLE001
                return False
        for item in self.tools or []:
            if not isinstance(item, dict):
                continue
            schema = item.get("schema") or {}
            function = schema.get("function") or {}
            if function.get("name") == name:
                return bool(item.get("needs_confirm"))
        return False

    def _preview(self, name, args):
        """确认框打开前的只读预检，没有 preview 能力的工具视为通过。"""
        if not hasattr(self.tools, "preview"):
            return {"ok": True, "text": "", "summary": {}}
        try:
            info = self.tools.preview(name, args)
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "error": "%s: %s" % (type(exc).__name__, exc)}
        return info if isinstance(info, dict) else {"ok": True, "text": ""}

    def _ask_confirm(self, name, args, text):
        """按回调签名决定是否传预检摘要，兼容只收 (name, args) 的旧回调。"""
        if self.confirm_callback is None:
            return False
        wide = False
        try:
            params = list(inspect.signature(self.confirm_callback).parameters.values())
        except (TypeError, ValueError):
            params = None
        if params is None:
            wide = False
        elif any(p.kind == p.VAR_POSITIONAL for p in params):
            wide = True
        else:
            wide = len(params) >= 3
        try:
            if wide:
                return bool(self.confirm_callback(name, args, text))
            return bool(self.confirm_callback(name, args))
        except Exception:  # noqa: BLE001
            return False

    def _run_tool(self, name, args):
        if not name:
            return {"ok": False, "error": "模型返回了空的工具名"}
        info = self._preview(name, args)
        if not info.get("ok", True):
            return {"ok": False,
                    "error": str(info.get("error")
                                 or "提交前检查没有通过，已取消执行。")}
        if self._needs_confirm(name):
            if not self._ask_confirm(name, args, str(info.get("text") or "")):
                return {"ok": False,
                        "error": "用户拒绝了这次操作，没有执行。请询问用户或换一种做法。"}
        try:
            return self._dispatch(name, args)
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "error": "%s: %s" % (type(exc).__name__, exc)}

    @staticmethod
    def _parse_call(call, round_no, index):
        call = call if isinstance(call, dict) else {}
        function = call.get("function") or {}
        if not isinstance(function, dict):
            function = {}
        name = str(function.get("name") or "").strip()
        raw = function.get("arguments")
        args = {}
        if isinstance(raw, dict):
            args = raw
        elif isinstance(raw, list):
            args = {"value": raw}
        elif isinstance(raw, str) and raw.strip():
            try:
                loaded = json.loads(raw)
                args = loaded if isinstance(loaded, dict) else {"value": loaded}
            except Exception:  # noqa: BLE001
                args = {"_raw": raw}
        call_id = str(call.get("id") or "").strip() or "call_%d_%d" % (round_no, index)
        return call_id, name, args

    def ask(self, user_text, history=None):
        text_in = str(user_text or "").strip()
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        messages.extend(self._clean_history(history))
        if not text_in:
            self._emit("done", {"text": "", "rounds": 0, "stopped": True})
            return {"text": "", "history": self._clean_history(messages[1:]), "rounds": 0}
        messages.append({"role": "user", "content": text_in})

        final_text = ""
        rounds = 0
        error = ""
        finished = False

        for rounds in range(1, self.max_rounds + 1):
            try:
                reply = self.client.chat(messages, tools=self._schemas or None)
            except AIError as exc:
                error = str(exc)
                self._emit("error", {"message": error, "detail": exc.detail})
                break
            except Exception as exc:  # noqa: BLE001
                error = "%s: %s" % (type(exc).__name__, exc)
                self._emit("error", {"message": error, "detail": ""})
                break

            content = str(reply.get("content") or "").strip()
            calls = reply.get("tool_calls") or []
            if content:
                final_text = content
                self._emit("assistant_text", {"text": content})

            if not calls:
                if not content:
                    error = "模型返回了空消息"
                    self._emit("error", {"message": error, "detail": ""})
                messages.append({"role": "assistant", "content": content})
                finished = True
                break

            messages.append({
                "role": "assistant",
                "content": content,
                "tool_calls": calls,
            })
            # Keep provider tool-continuation data within this round only.
            raw = reply.get("raw")
            if isinstance(raw, dict) and isinstance(raw.get("reasoning_content"), str):
                messages[-1]["reasoning_content"] = raw["reasoning_content"]
            for index, call in enumerate(calls):
                call_id, name, args = self._parse_call(call, rounds, index)
                self._emit("tool_call", {"id": call_id, "name": name, "arguments": args})
                result = self._run_tool(name, args)
                self._emit("tool_result", {"id": call_id, "name": name, "result": result})
                payload = json.dumps(result, ensure_ascii=False, default=str)
                if len(payload) > MAX_TOOL_CHARS:
                    payload = payload[:MAX_TOOL_CHARS] + "…（结果过长，已截断）"
                messages.append({
                    "role": "tool",
                    "tool_call_id": call_id,
                    "name": name,
                    "content": payload,
                })

        if not finished and not error:
            error = "超过 %d 轮工具调用上限，已停止" % self.max_rounds
            self._emit("error", {"message": error, "detail": ""})

        self._emit("done", {
            "text": final_text,
            "rounds": rounds,
            "stopped": not finished,
            "error": error,
        })
        return {
            "text": final_text,
            "history": self._clean_history(messages[1:]),
            "rounds": rounds,
            "error": error,
        }
