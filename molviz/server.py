"""Bearer-authenticated local HTTP interface for trusted clients."""

from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
import secrets
import sys
from urllib.parse import unquote, urlsplit

from .sdk import MolViz, MolVizError

MAX_BODY = 1024 * 1024
_STATUS = {"E_USAGE": 400, "E_INPUT": 400, "E_NOT_FOUND": 404, "E_EXISTS": 409,
           "E_PENDING": 409, "E_ENGINE_MISSING": 503}


class _RequestError(Exception):
    def __init__(self, status, code, message):
        self.status, self.code, self.message = status, code, message


class _Handler(BaseHTTPRequestHandler):
    def setup(self):
        self.request.settimeout(5)
        super().setup()

    def log_message(self, *_args):
        # A request URL, header or parsing error can contain credentials.
        pass

    def _reply(self, status, data=None, error=None):
        payload = json.dumps({"ok": error is None, "data": data, "error": error},
                             ensure_ascii=False, allow_nan=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        if status == 401:
            self.send_header("WWW-Authenticate", "Bearer")
        if status == 405 and getattr(self, "_allowed", None):
            self.send_header("Allow", self._allowed)
        self.end_headers()
        self.close_connection = True
        if self.command != "HEAD":
            self.wfile.write(payload)

    def send_error(self, code, message=None, explain=None):
        self._reply(code, error={"code": "E_HTTP", "message": "无效 HTTP 请求", "hint": ""})

    def _authenticate(self):
        values = self.headers.get_all("Authorization", [])
        fields = values[0].split() if len(values) == 1 else []
        if (len(fields) != 2 or fields[0].lower() != "bearer"
                or not secrets.compare_digest(fields[1].encode("utf-8"), self.server.token)):
            raise _RequestError(401, "E_AUTH", "需要有效的 Bearer token")

    def _body(self):
        lengths = self.headers.get_all("Content-Length", [])
        if (self.headers.get("Transfer-Encoding") is not None or len(lengths) != 1
                or not lengths[0].isascii() or not lengths[0].isdecimal()):
            raise _RequestError(400, "E_USAGE", "需要有效的 Content-Length")
        digits = lengths[0].lstrip("0") or "0"
        if len(digits) > 7 or int(digits) > MAX_BODY:
            raise _RequestError(413, "E_TOO_LARGE", "请求体超过 1 MB")
        try:
            raw = self.rfile.read(int(digits))
            if len(raw) != int(digits):
                raise ValueError("short body")
            data = json.loads(raw.decode("utf-8"), parse_constant=_invalid_number)
        except TimeoutError:
            raise _RequestError(408, "E_TIMEOUT", "读取请求体超时") from None
        except (ValueError, RecursionError):
            raise _RequestError(400, "E_USAGE", "无效 JSON 请求体") from None
        if not isinstance(data, dict):
            raise _RequestError(400, "E_USAGE", "请求体必须是 JSON 对象")
        return data

    def _target(self, path):
        api = self.server.api
        routes = {
            "/health": {"GET": lambda: {"status": "ok"}},
            "/v1/engines": {"GET": api.engines},
            "/v1/info": {"POST": api.info},
            "/v1/input": {"POST": lambda path, options=None: api.build_input(path, **(
                {} if options is None else options))},
            "/v1/render": {"POST": self._render},
            "/v1/jobs": {"GET": api._registry.list_persisted, "POST": self._submit},
        }
        if path in routes:
            return routes[path]
        parts = path.split("/")
        if len(parts) in (4, 5) and parts[:3] == ["", "v1", "jobs"] and parts[3]:
            job_id = unquote(parts[3])
            if len(parts) == 4:
                return {"GET": lambda: api.status(job_id)}
            if parts[4] == "result":
                return {"GET": lambda: api.result(job_id)}
            if parts[4] == "cancel":
                return {"POST": lambda: api.cancel(job_id)}
        raise _RequestError(404, "E_NOT_FOUND", "未知路由")

    def _submit(self, *, task=None, task_path=None):
        if (task is None) == (task_path is None):
            raise MolVizError("E_USAGE", "必须提供 task 或 task_path 之一")
        if task is not None and not isinstance(task, dict):
            raise MolVizError("E_USAGE", "task 必须是 JSON 对象")
        if task_path is not None and not isinstance(task_path, str):
            raise MolVizError("E_USAGE", "task_path 必须是字符串")
        return self.server.api.submit(task if task is not None else task_path)

    def _render(self, path, out, width=900, height=700, style="ball"):
        if (type(width) is not int or type(height) is not int
                or not 80 <= width <= 4096 or not 80 <= height <= 4096
                or width * height > 4_000_000):
            raise MolVizError("E_USAGE", "REST 渲染宽高为 80–4096，且总像素不能超过 400 万")
        return self.server.api.render(path, out, width, height, style)

    def _dispatch(self):
        try:
            path = urlsplit(self.path).path
            if path == "/v1" or path.startswith("/v1/"):
                self._authenticate()
            routes = self._target(path)
            func = routes.get(self.command)
            if func is None:
                self._allowed = ", ".join(routes)
                raise _RequestError(405, "E_METHOD", "此路由不支持该方法")
            # Cancel also accepts an empty POST, as it has no arguments.
            empty_cancel = path.endswith("/cancel") and not (
                self.headers.get_all("Content-Length", []) not in ([], ["0"])
                or self.headers.get("Transfer-Encoding") is not None)
            body = self._body() if self.command == "POST" and not empty_cancel else {}
            data = func(**body)
            status = 202 if path == "/v1/jobs" and self.command == "POST" else 200
            self._reply(status, data)
        except _RequestError as exc:
            self._reply(exc.status, error={"code": exc.code, "message": exc.message, "hint": ""})
        except MolVizError as exc:
            status = _STATUS.get(exc.code, 500)
            message = exc.message if status < 500 else "MolViz 服务操作失败"
            self._reply(status, error={"code": exc.code, "message": message,
                                      "hint": exc.hint if status < 500 else ""})
        except (TypeError, ValueError):
            self._reply(400, error={"code": "E_USAGE", "message": "请求参数无效", "hint": ""})
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True
        except Exception:
            self._reply(500, error={"code": "E_INTERNAL", "message": "MolViz 服务操作失败", "hint": ""})

    def __getattr__(self, name):
        if name.startswith("do_"):
            return self._dispatch
        raise AttributeError(name)


def _invalid_number(value):
    raise ValueError(value)


class _Server(HTTPServer):
    def handle_error(self, request, client_address):
        # Keep transport errors out of user-facing output.
        pass


def _create_server(host, port, jobs_root, token_file, *, allow_remote=False, plugins=None):
    if host != "127.0.0.1" and not allow_remote:
        raise MolVizError("E_USAGE", "默认只允许 127.0.0.1；非本地绑定需要 --allow-remote")
    path = os.path.abspath(token_file)
    server = _Server((host, port), _Handler)
    api = None
    try:
        api = MolViz(jobs_root, plugins=plugins)
        token = secrets.token_urlsafe(32)
        try:
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        except FileExistsError:
            raise MolVizError("E_EXISTS", "token 文件已存在，请指定新的路径：" + path) from None
        with os.fdopen(fd, "w", encoding="ascii", newline="\n") as out:
            out.write(token + "\n")
        server.api, server.token = api, token.encode("ascii")
    except BaseException:
        server.server_close()
        if api:
            api.close()
        raise
    if host != "127.0.0.1":
        print("警告：远程监听已开启，HTTP Bearer token 通过明文传输", file=sys.stderr, flush=True)
    print("MolViz REST http://%s:%d" % server.server_address, flush=True)
    print("Token 文件 " + path, flush=True)
    return server


def serve(args):
    with _create_server(args.host, args.port, args.jobs_root, args.token_file,
                        allow_remote=args.allow_remote, plugins=args.plugin_registry) as server:
        try:
            server.serve_forever()
        finally:
            server.api.close()
    return 0
