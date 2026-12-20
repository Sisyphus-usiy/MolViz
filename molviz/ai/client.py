# -*- coding: utf-8 -*-
"""OpenAI 兼容的 Chat Completions 客户端（标准库 urllib 实现）。

transport 签名：transport(url, headers, payload, timeout) -> dict；
测试时注入假 transport 即可，不会发出真实网络请求。
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request

from .config import DEFAULT_MODEL, effort_options


class AIError(RuntimeError):
    """调用 AI 接口失败（配置、网络、HTTP 状态、返回格式都归到这里）。"""

    def __init__(self, message, status=None, detail=""):
        super().__init__(message)
        self.message = str(message)
        self.status = status
        self.detail = detail or ""

    def __str__(self):
        if self.status:
            return "[HTTP %s] %s" % (self.status, self.message)
        return self.message


def urllib_transport(url, headers, payload, timeout):
    """真正发请求的唯一入口；返回解析后的 JSON 对象。"""
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = response.read()
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            detail = exc.read().decode("utf-8", "replace")
        except Exception:  # noqa: BLE001
            pass
        raise AIError("接口返回 HTTP %s" % exc.code, status=exc.code,
                      detail=detail[:800]) from None
    except urllib.error.URLError as exc:
        raise AIError("网络错误：%s" % getattr(exc, "reason", exc),
                      detail=str(getattr(exc, "reason", exc))) from None
    except TimeoutError:
        raise AIError("请求超时（%.0f 秒）" % float(timeout or 0)) from None
    try:
        data = json.loads(raw.decode("utf-8", "replace"))
    except Exception as exc:  # noqa: BLE001
        raise AIError("接口返回的不是 JSON：%s" % exc,
                      detail=raw[:500].decode("utf-8", "replace")) from None
    if not isinstance(data, dict):
        raise AIError("接口返回格式不对（顶层不是 JSON 对象）")
    return data


class AIClient:
    """最小客户端：一次 chat 调用返回一个规范化后的 assistant 消息。"""

    def __init__(self, config, transport=None):
        self.config = config
        self._transport = transport or urllib_transport

    def chat(self, messages, tools=None, tool_choice="auto",
             temperature=None, max_tokens=None):
        cfg = self.config
        if not cfg.configured:
            raise AIError("未配置 API key（见 README 的「AI 助手」一节）")
        payload = {
            "model": cfg.model,
            "messages": list(messages),
            "temperature": float(cfg.temperature if temperature is None else temperature),
            "max_tokens": int(cfg.max_tokens if max_tokens is None else max_tokens),
            "stream": False,
        }
        effort = getattr(cfg, "reasoning_effort", "default")
        choices = effort_options(cfg.base_url)
        deepseek = "max" in choices
        if effort not in choices:
            raise AIError("此接口不支持所选思考强度，请重新设置或选用服务商默认。")
        if effort != "default":
            payload.pop("temperature", None)
            if deepseek:
                payload["thinking"] = {"type": "disabled" if effort == "none" else "enabled"}
            if not deepseek or effort != "none":
                payload["reasoning_effort"] = effort
            if cfg.base_url.rstrip("/").lower() == "https://api.openai.com/v1":
                payload["max_completion_tokens"] = payload.pop("max_tokens")
        if tools:
            payload["tools"] = list(tools)
            payload["tool_choice"] = tool_choice or "auto"
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "Authorization": "Bearer %s" % cfg.api_key,
        }
        data = self._transport(cfg.endpoint, headers, payload, cfg.timeout_s)
        return self._normalize(data)

    @staticmethod
    def _normalize(data):
        if not isinstance(data, dict):
            raise AIError("接口返回格式不对（不是 JSON 对象）")
        error = data.get("error")
        if error:
            message = error.get("message") if isinstance(error, dict) else str(error)
            raise AIError("接口报错：%s" % (message or "未知错误"),
                          detail=json.dumps(error, ensure_ascii=False, default=str)[:800])
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            raise AIError("接口没有返回 choices",
                          detail=json.dumps(data, ensure_ascii=False, default=str)[:800])
        choice = choices[0] if isinstance(choices[0], dict) else {}
        message = choice.get("message")
        if not isinstance(message, dict):
            raise AIError("接口返回的 message 格式不对",
                          detail=json.dumps(choice, ensure_ascii=False, default=str)[:800])

        content = message.get("content")
        if isinstance(content, list):  # 少数兼容实现返回 [{type:text,...}]
            parts = []
            for part in content:
                if isinstance(part, dict):
                    parts.append(str(part.get("text") or ""))
                else:
                    parts.append(str(part))
            content = "".join(parts)
        elif content is not None and not isinstance(content, str):
            content = str(content)

        calls = []
        for call in message.get("tool_calls") or []:
            if not isinstance(call, dict):
                continue
            function = call.get("function") or {}
            if not isinstance(function, dict):
                function = {}
            arguments = function.get("arguments")
            if isinstance(arguments, (dict, list)):
                arguments = json.dumps(arguments, ensure_ascii=False)
            calls.append({
                "id": str(call.get("id") or ""),
                "type": "function",
                "function": {
                    "name": str(function.get("name") or ""),
                    "arguments": str(arguments or "{}"),
                },
            })
        return {
            "role": "assistant",
            "content": content or "",
            "tool_calls": calls,
            "finish_reason": choice.get("finish_reason") or "",
            "raw": message,
        }


# ---------------------------------------------------------------- 连接测试
def urllib_get(url, headers, timeout):
    """发一个 GET 请求；4xx/5xx 不抛异常，返回 (状态码, 响应字节)。

    设置窗的「测试连接」用它查 /models：状态码交给调用方判断，
    这样 404/405 可以安静地退回 chat 探测，而不是抛出异常。
    """
    request = urllib.request.Request(url, headers=headers, method="GET")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return int(getattr(response, "status", 200) or 200), response.read()
    except urllib.error.HTTPError as exc:
        try:
            body = exc.read()
        except Exception:  # noqa: BLE001
            body = b""
        return int(exc.code), body


def _probe(ok, kind, message, status=0, models=None, model="",
           model_ids=None):
    return {"ok": bool(ok), "kind": kind, "status": int(status or 0),
            "models": models, "model": model, "message": str(message),
            "model_ids": list(model_ids) if model_ids else []}


def _short(text, limit=140):
    """把服务端返回的片段压成一行，避免弹窗里出现大段 HTML。"""
    if isinstance(text, (bytes, bytearray)):
        text = bytes(text).decode("utf-8", "replace")
    return " ".join(str(text or "").split())[:limit]


def _model_ids(raw):
    """从 /models 的响应里取出模型 id 列表（原样保留大小写）；解析不了返回 None。

    兼容三种常见形状：{"data": [{"id": ...}]}、{"models": [...]}、顶层数组；
    元素既可以是字符串，也可以是带 id / name / model 字段的对象。
    """
    try:
        if isinstance(raw, (bytes, bytearray)):
            data = json.loads(bytes(raw).decode("utf-8", "replace"))
        else:
            data = json.loads(str(raw))
    except Exception:  # noqa: BLE001
        return None
    items = data
    if isinstance(data, dict):
        items = data.get("data")
        if items is None:
            items = data.get("models")
    if not isinstance(items, list):
        return None
    found = []
    for item in items:
        if isinstance(item, str):
            value = item
        elif isinstance(item, dict):
            value = item.get("id") or item.get("name") or item.get("model")
        else:
            value = None
        value = str(value or "").strip()
        if value and value not in found:
            found.append(value)
    return found


def _model_count(raw):
    """从 /models 的响应里数模型个数；解析不了返回 None。"""
    ids = _model_ids(raw)
    return None if ids is None else len(ids)


def _network_result(exc, timeout, model=""):
    text = str(getattr(exc, "reason", "") or exc)
    low = text.lower()
    if isinstance(exc, TimeoutError) or "timed out" in low or "timeout" in low:
        return _probe(False, "timeout",
                      "连接超时（%.0f 秒），请检查网络或 base_url" % float(timeout or 0),
                      model=model)
    return _probe(False, "network", "网络连接失败：%s" % _short(text), model=model)


def probe_connection(base_url, api_key, model="", timeout=10.0, get=None, post=None):
    """测一次「这个 base_url + key + model 能不能用」。

    顺序：GET {base}/models（Bearer key）→ 200 就数模型个数；
    404/405 说明服务端没开 /models，退回 POST {base}/chat/completions，
    body 只发一句 ping、max_tokens=1。401/403 直接给认证失败。

    返回 dict：ok / kind（ok_models|ok_chat|auth|timeout|network|http|empty）/
    status / models（个数）/ model_ids（拿到的模型 id，界面用它刷新下拉）/
    model / message。message 是中文兜底文案，
    界面按 kind 走自己的 i18n；任何情况下都不回显 api_key。
    get / post 可注入假实现，自测不联网。
    """
    base = str(base_url or "").strip().rstrip("/")
    key = str(api_key or "").strip()
    model = str(model or "").strip()
    if not base:
        return _probe(False, "empty", "请先填写 base_url", model=model)
    if not key:
        return _probe(False, "empty", "请先填写 API Key", model=model)
    timeout = float(timeout or 10.0)
    auth = {"Authorization": "Bearer %s" % key, "Accept": "application/json"}
    get = get or urllib_get
    post = post or urllib_transport

    try:
        status, raw = get(base + "/models", dict(auth), timeout)
    except Exception as exc:  # noqa: BLE001 - 网络层什么异常都可能有
        return _network_result(exc, timeout, model)

    if status == 200:
        ids = _model_ids(raw)
        if ids is None:
            return _probe(True, "ok_models",
                          "连接成功（HTTP 200，但没解析到模型列表）",
                          status=200, model=model)
        return _probe(True, "ok_models", "连接成功，可用模型 %d 个" % len(ids),
                      status=200, models=len(ids), model=model, model_ids=ids)
    if status in (401, 403):
        return _probe(False, "auth", "认证失败：Key 无效或无权限",
                      status=status, model=model)
    if status not in (404, 405):
        return _probe(False, "http",
                      "接口返回 HTTP %d：%s" % (status, _short(raw) or "无内容"),
                      status=status, model=model)

    # ---- /models 不存在：退回一次最小 chat 调用
    used = model or DEFAULT_MODEL
    payload = {"model": used,
               "messages": [{"role": "user", "content": "ping"}],
               "max_tokens": 1, "stream": False}
    headers = dict(auth)
    headers["Content-Type"] = "application/json"
    try:
        data = post(base + "/chat/completions", headers, payload, timeout)
    except AIError as exc:
        if exc.status in (401, 403):
            return _probe(False, "auth", "认证失败：Key 无效或无权限",
                          status=exc.status, model=used)
        return _probe(False, "http", "测试失败：%s" % exc,
                      status=exc.status or 0, model=used)
    except Exception as exc:  # noqa: BLE001
        return _network_result(exc, timeout, used)
    if isinstance(data, dict) and data.get("error"):
        return _probe(False, "http", "接口报错：%s" % _short(data.get("error")),
                      status=200, model=used)
    return _probe(True, "ok_chat", "连接成功（模型 %s）" % used,
                  status=200, model=used)
