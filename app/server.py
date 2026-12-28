"""手元の PC だけで受ける、小さな Web サーバー（Python 標準の部品だけ）。"""
from __future__ import annotations

import dataclasses
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from . import ROOT, calc, spec as S
from .jobs import Jobs
from .text import TABLE, msg
from .worker import core_reason

STATIC = {"/": ("index.html", "text/html"), "/app.css": ("app.css", "text/css"), "/app.js": ("app.js", "text/javascript")}
MAX_BODY = 200_000


def meta() -> dict:
    """画面の欄を作る表。"""
    return {"languages": TABLE["languages"], "text": TABLE["text"], "groups": S.GROUPS, "items": [dataclasses.asdict(i) for i in S.ITEMS], "spacing_fit": S.SPACING_FIT,
            "defaults": S.Spec().model_dump(), "cost_keys": S.COST_KEYS}


class Server(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, port: int) -> None:
        super().__init__(("127.0.0.1", port), Handler)
        self.jobs = Jobs()
        self.hosts = {f"127.0.0.1:{self.server_port}", f"localhost:{self.server_port}"}


class Handler(BaseHTTPRequestHandler):
    server: Server
    server_version, sys_version = "app", ""

    def log_message(self, *_) -> None:
        """要求の記録は残さない。"""

    def _send(self, code: int, body: bytes, kind: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", f"{kind}; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy",
                         "default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; img-src 'self' data:; "
                         "base-uri 'none'; form-action 'none'; frame-ancestors 'none'")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, x: object, code: int = 200) -> None:
        self._send(code, json.dumps(calc.clean(x), ensure_ascii=False, allow_nan=False).encode(), "application/json")

    def _mine(self) -> bool:
        """自分の画面からの要求か（ほかのサイトから操作されないように）。"""
        origin = self.headers.get("Origin")
        ok = self.headers.get("Host") in self.server.hosts and (
            origin is None or origin in {f"http://{h}" for h in self.server.hosts})
        if not ok:
            self._json({"reasons": [msg("error.foreign")]}, 403)
        return ok

    def do_GET(self) -> None:
        if not self._mine():
            return
        if self.path in STATIC:
            name, kind = STATIC[self.path]
            self._send(200, (ROOT / "app" / "static" / name).read_bytes(), kind)
        elif self.path == "/api/meta":
            self._json(meta())
        elif self.path.startswith("/api/sim/") and (job := self.server.jobs.all.get(self.path[9:])):
            self._json(job.view())
        else:
            self._json({"reasons": [msg("error.not_found")]}, 404)

    def do_POST(self) -> None:
        if not self._mine():
            return
        try:
            size = int(self.headers.get("Content-Length") or 0)
            if self.headers.get_content_type() != "application/json" or not 0 <= size <= MAX_BODY:
                self.close_connection = True
                return self._json({"reasons": [msg("error.too_big")]}, 400)
            raw = json.loads(self.rfile.read(size) or b"null")
            self._json(self._act(raw))
        except S.BadInput as e:
            self._json({"reasons": e.reasons}, 422)
        except (ValueError, RecursionError):
            self._json({"reasons": [msg("error.bad_request")]}, 400)
        except KeyError:
            self._json({"reasons": [msg("error.not_found")]}, 404)
        except Exception as e:                            # 計算できない時も、画面は止めずに理由を出す
            self._json({"reasons": [msg("error.failed"), core_reason(e)]}, 500)

    def _act(self, raw: object) -> object:
        jobs = self.server.jobs
        if self.path == "/api/model":
            return calc.evaluate(S.parse(raw))
        if self.path == "/api/sim":
            s = S.parse(raw)
            if why := S.blockers(s) + S.sim_blockers(s):
                raise S.BadInput(*why)
            return jobs.add(s.model_dump()).view()
        if self.path.startswith("/api/sim/") and self.path.endswith("/cancel"):
            job = jobs.all[self.path[9:-7]]
            jobs.cancel(job)
            return job.view()
        if self.path == "/api/yaml/export":
            return {"text": S.to_yaml(S.parse(raw))}
        if self.path == "/api/yaml/import":
            if not isinstance(raw, dict) or not isinstance(raw.get("text"), str):
                raise S.BadInput(msg("error.no_yaml"))
            s, missing = S.from_yaml(raw["text"])
            return {"spec": s.model_dump(), "missing": missing}
        raise KeyError(self.path)
