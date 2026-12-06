"""HTTP API and split-page UI for Nimbus agentic RAG."""

from __future__ import annotations

import json
import os
import time
import uuid
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, quote, unquote, urlparse

from application import NimbusApplication
from application.jobs import Busy
from config import env_bool, env_int, env_str, load_env_file, max_request_bytes, project_root, with_error_code


ROOT = project_root(Path(__file__))
STATIC_DIR = Path(__file__).resolve().parent / "static"


CROSS_ORIGIN_PATHS = {"/api/pipeline", "/api/feedback"}


class ApiError(Exception):
    def __init__(self, message: str, status: HTTPStatus = HTTPStatus.BAD_REQUEST) -> None:
        super().__init__(message)
        self.status = status


class NimbusHandler(SimpleHTTPRequestHandler):
    app: NimbusApplication
    static_dir = STATIC_DIR
    server_version = "NimbusAgentic/1.0"

    def translate_path(self, path: str) -> str:
        parsed = unquote(urlparse(path).path)
        relative = "index.html" if parsed == "/" else "dashboard.html" if parsed in {"/dashboard", "/dashboard/"} else "manifest.html" if parsed in {"/manifest", "/manifest/"} else parsed.lstrip("/")
        requested = (self.static_dir / relative).resolve()
        try:
            requested.relative_to(self.static_dir.resolve())
        except ValueError:
            return str(self.static_dir / "__not_found__")
        return str(requested)

    def do_GET(self) -> None:
        if not self._host_guard():
            return
        path = urlparse(self.path).path
        if not path.startswith("/api/"):
            super().do_GET()
            return
        if path.startswith("/api/assets/") and path.endswith("/original"):
            if not self._cross_origin_read_allowed():
                self.send_json({"error": "This origin cannot read app files."}, HTTPStatus.FORBIDDEN)
                return
            self.serve_original(path)
            return
        self.dispatch("GET")

    def do_OPTIONS(self) -> None:
        """Preflight for the cross-origin routes of the test bench web app: adopt a pipeline, read feedback and originals."""
        if not self._host_guard():
            return
        path = urlparse(self.path).path
        is_original = path.startswith("/api/assets/") and path.endswith("/original")
        if path not in CROSS_ORIGIN_PATHS and not is_original:
            self.send_error(HTTPStatus.FORBIDDEN)
            return
        if not self._bench_origin_allowed():
            self.send_error(HTTPStatus.FORBIDDEN)
            return
        self.send_response(HTTPStatus.NO_CONTENT)
        self._send_cors_headers()
        self.send_header("Access-Control-Allow-Methods", "POST, OPTIONS" if path == "/api/pipeline" else "GET, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def _bench_origin_allowed(self) -> bool:
        origin = self.headers.get("Origin") or ""
        port = env_int("BENCH_PORT", 8102)
        allowed = {f"http://127.0.0.1:{port}", f"http://localhost:{port}"}
        host = os.environ.get("BENCH_HOST") or "127.0.0.1"
        allowed.add(f"http://{host}:{port}")
        return origin in allowed

    def _cross_origin_read_allowed(self) -> bool:
        """A read with no Origin or the app's own origin is allowed; another site only if it is the test bench."""
        return self._own_origin() or self._bench_origin_allowed()

    def _allowed_hosts(self) -> set[str]:
        """Host header values this service answers: loopback with its own port (a DNS-rebinding guard), plus HOST when remote is allowed."""
        port = int(getattr(self.server, "server_port"))
        hosts = {f"127.0.0.1:{port}", f"localhost:{port}", f"[::1]:{port}"}
        if env_bool("NIMBUS_ALLOW_REMOTE", False) and env_str("HOST", ""):
            hosts.add(f"{env_str('HOST', '')}:{port}".lower())
        return hosts

    def _host_guard(self) -> bool:
        """Refuse an /api/ request whose Host is not this service's own address, so a rebound DNS name cannot reach it."""
        if not urlparse(self.path).path.startswith("/api/"):
            return True
        if (self.headers.get("Host") or "").lower() in self._allowed_hosts():
            return True
        self.close_connection = True
        self.send_json({"error": "This Host is not allowed. Use the address the service listens on."}, HTTPStatus.FORBIDDEN)
        return False

    def _own_origin(self) -> bool:
        """No Origin (not a browser cross-site call), or an origin made of an allowed host."""
        origin = self.headers.get("Origin")
        return not origin or origin in {f"http://{host}" for host in self._allowed_hosts()}

    def _send_cors_headers(self) -> None:
        self.send_header("Access-Control-Allow-Origin", str(self.headers.get("Origin")))
        self.send_header("Vary", "Origin")

    def do_POST(self) -> None:
        if not self._host_guard():
            return
        path = urlparse(self.path).path
        if path.startswith("/api/sessions/") and path.endswith("/chat/stream"):
            self.serve_chat_stream(path)
            return
        self.dispatch("POST")

    def do_DELETE(self) -> None:
        if self._host_guard():
            self.dispatch("DELETE")

    def do_PATCH(self) -> None:
        if self._host_guard():
            self.dispatch("PATCH")

    def end_headers(self) -> None:
        path = urlparse(self.path).path
        bench_read = self.command == "GET" and (path == "/api/feedback" or (path.startswith("/api/assets/") and path.endswith("/original")))
        if ((path == "/api/pipeline" and self.command == "POST") or bench_read) and self._bench_origin_allowed():
            self._send_cors_headers()
        self.send_header("Cache-Control", "no-store" if self.path.startswith("/api/") else "no-cache")
        super().end_headers()

    def dispatch(self, method: str) -> None:
        parsed = urlparse(self.path)
        started = time.perf_counter()
        try:
            status, payload = self.route(method, parsed.path, parse_qs(parsed.query))
        except ApiError as exc:
            self._record_http_timing(method, parsed.path, started, "error", int(exc.status))
            self.app.runtime.log("warning", "http", "api_error", str(exc), context={"method": method, "path": parsed.path})
            self.send_json({"error": str(exc)}, exc.status)
            return
        except Busy as exc:
            self._record_http_timing(method, parsed.path, started, "error", 409)
            self.app.runtime.log("warning", "http", "busy", str(exc), context={"method": method, "path": parsed.path})
            self.send_json({"error": str(exc)}, HTTPStatus.CONFLICT)
            return
        except ValueError as exc:
            self._record_http_timing(method, parsed.path, started, "error", 400)
            self.app.runtime.log("warning", "http", "validation_error", str(exc), context={"method": method, "path": parsed.path})
            self.send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
            return
        except Exception as exc:
            self._record_http_timing(method, parsed.path, started, "error", 500)
            self.app.runtime.log("error", "http", "unhandled_error", str(exc), context={"method": method, "path": parsed.path})
            self.send_json({"error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)
            return
        self._record_http_timing(method, parsed.path, started, "success", int(status))
        self.send_json(payload, status)

    def _record_http_timing(self, method: str, path: str, started: float, status: str, status_code: int) -> None:
        duration_ms = (time.perf_counter() - started) * 1000
        interaction_id = f"http_{uuid.uuid4().hex}"
        subcategory = self.api_subcategory(path)
        source = (
            "frontend"
            if self.headers.get("Sec-Fetch-Site") or self.headers.get("Referer")
            else "api_client"
        )
        metadata = {
            "method": method,
            "path": path,
            "status_code": status_code,
            "client": self.client_address[0],
        }
        self.app.runtime.log_interaction(
            category="frontend_api",
            subcategory=subcategory,
            source_component=source,
            target_component=f"api:{subcategory}",
            event="request",
            message=f"{method} {path} returned {status_code}",
            duration_ms=duration_ms,
            status=status,
            context=metadata,
            interaction_id=interaction_id,
        )
        self.app.runtime.record_timing(
            "http",
            f"{method} {path}",
            duration_ms,
            status=status,
            metadata=metadata,
            category="frontend_api",
            subcategory=subcategory,
            source_component=source,
            target_component=f"api:{subcategory}",
            interaction_id=interaction_id,
            mirror_log=False,
        )

    def log_message(self, format: str, *args) -> None:
        if self.path.startswith("/api/"):
            return
        try:
            self.app.runtime.log(
                "info", "http", "request", format % args,
                context={"client": self.client_address[0], "path": self.path},
            )
        except Exception:
            pass

    @staticmethod
    def api_subcategory(path: str) -> str:
        parts = [part for part in str(path).split("/") if part]
        if len(parts) < 2:
            return "root"
        family = parts[1].replace("-", "_")
        return family

    def route(self, method: str, path: str, params: dict[str, list[str]]) -> tuple[HTTPStatus, dict]:
        if method == "GET":
            if path == "/api/health":
                return HTTPStatus.OK, self.app.health()
            if path == "/api/system":
                return HTTPStatus.OK, {"health": self.app.health(), "llm": self.app.llm_status()}
            if path == "/api/chunking-strategies":
                return HTTPStatus.OK, {"strategies": self.app.chunking_strategies()}
            if path == "/api/assets":
                return HTTPStatus.OK, {"assets": self.app.assets()}
            if path == "/api/pipeline":
                return HTTPStatus.OK, self.app.pipeline_status()
            if path == "/api/jobs":
                return HTTPStatus.OK, {"jobs": self.app.jobs.jobs(self.query_int(params, "limit", 25))}
            if path.startswith("/api/jobs/"):
                return HTTPStatus.OK, {"job": self.app.jobs.job(self.integer_id(path))}
            if path == "/api/feedback":
                if not self._cross_origin_read_allowed():
                    raise ApiError("This origin cannot read chat feedback.", HTTPStatus.FORBIDDEN)
                return HTTPStatus.OK, {"feedback": self.app.feedback(
                    params.get("rating", [None])[0] or None, self.query_int(params, "limit", 200))}
            if path == "/api/sessions":
                return HTTPStatus.OK, {"sessions": self.app.sessions()}
            if path.startswith("/api/sessions/") and path.endswith("/messages"):
                return HTTPStatus.OK, {"messages": self.app.messages(self.string_id(path, -2, "session_"))}
            if path.startswith("/api/sessions/") and path.endswith("/state"):
                return HTTPStatus.OK, {"state": self.app.session_state(self.string_id(path, -2, "session_"))}
            if path == "/api/settings":
                return HTTPStatus.OK, self.app.settings()
            if path == "/api/prompts":
                return HTTPStatus.OK, {"prompts": self.app.prompt_catalog()}
            if path == "/api/executions":
                kind = params.get("kind", [""])[0].strip()
                if kind not in {"ingestion", "retrieval"}:
                    raise ApiError("kind must be ingestion or retrieval.")
                return HTTPStatus.OK, {"executions": self.app.executions(
                    kind,
                    self.query_int(params, "limit", 200),
                    status=params.get("status", [None])[0],
                    search=params.get("search", [None])[0],
                )}
            if path.startswith("/api/executions/"):
                execution_id = unquote(path.rsplit("/", 1)[-1]).strip()
                if not execution_id.startswith(("ingestion_", "retrieval_")):
                    raise ApiError("Invalid execution ID.")
                return HTTPStatus.OK, {"execution": self.app.execution(execution_id)}
            if path == "/api/performance":
                return HTTPStatus.OK, self.app.performance(
                    self.clamped_int(params.get("window_minutes", [60])[0], 60, 1, 10080)
                )
            if path == "/api/logs":
                job_id = params.get("job_id", [None])[0]
                return HTTPStatus.OK, {"logs": self.app.logs(
                    scope=params.get("scope", ["all"])[0],
                    limit=self.query_int(params, "limit", 500),
                    level=params.get("level", [None])[0],
                    component=params.get("component", [None])[0],
                    category=params.get("category", [None])[0],
                    subcategory=params.get("subcategory", [None])[0],
                    source_component=params.get("source", [None])[0],
                    target_component=params.get("target", [None])[0],
                    status=params.get("status", [None])[0],
                    interaction_id=params.get("interaction_id", [None])[0],
                    job_id=int(job_id) if job_id else None,
                    search=params.get("search", [None])[0],
                    summary=params.get("summary", ["0"])[0] == "1",
                )}
            if path == "/api/log-facets":
                return HTTPStatus.OK, self.app.log_facets(params.get("scope", ["all"])[0])
            if path.startswith("/api/logs/"):
                return HTTPStatus.OK, {"log": self.app.log_entry(
                    self.integer_id(path), params.get("scope", ["main"])[0]
                )}
            if path == "/api/search":
                query = params.get("q", [""])[0].strip()
                if not query:
                    raise ApiError("q is required.")
                return HTTPStatus.OK, self.app.search(query, self.query_int(params, "top_k", 6))
            if path.startswith("/api/assets/") and path.endswith("/manifest"):
                return HTTPStatus.OK, self.app.asset_manifest(self.asset_id(path, -2))
            if path.startswith("/api/assets/") and path.endswith("/history"):
                return HTTPStatus.OK, self.app.asset_history(self.asset_id(path, -2))
        elif method == "POST":
            if path == "/api/assets":
                return HTTPStatus.ACCEPTED, {"job_id": self.app.queue_ingest(self.read_json()), "queued": True}
            if path == "/api/pipeline":
                origin = self.headers.get("Origin")
                if origin and not self._bench_origin_allowed() and not self._own_origin():
                    raise ApiError("This origin cannot change the app pipeline.", HTTPStatus.FORBIDDEN)
                return HTTPStatus.OK, self.app.adopt_pipeline(self.read_json())
            if path == "/api/pipeline/reindex":
                return HTTPStatus.ACCEPTED, self.app.reindex_assets()
            if path == "/api/sessions":
                payload = self.read_json()
                return HTTPStatus.CREATED, {"session": self.app.create_session(str(payload.get("title") or "New session"))}
            if path.startswith("/api/sessions/") and path.endswith("/chat"):
                payload = self.read_json()
                return HTTPStatus.OK, self.app.chat(
                    self.string_id(path, -2, "session_"),
                    str(payload.get("message") or ""),
                    str(payload.get("image_data") or "") or None,
                    str(payload.get("image_mime") or "") or None,
                    str(payload.get("image_name") or "") or None,
                    str(payload.get("mode") or "") or None,
                )
            if path.startswith("/api/messages/") and path.endswith("/feedback"):
                payload = self.read_json()
                try:
                    return HTTPStatus.OK, self.app.save_feedback(
                        self.integer_id(path.removesuffix("/feedback")), str(payload.get("rating") or ""), str(payload.get("note") or ""))
                except LookupError as exc:
                    raise ApiError(str(exc), HTTPStatus.NOT_FOUND) from exc
            if path == "/api/ask":
                payload = self.read_json()
                return HTTPStatus.OK, self.app.ask(
                    str(payload.get("question") or ""),
                    self.clamped_int(payload.get("top_k"), 6, 1, 20),
                    str(payload.get("mode") or "") or None,
                )
            if path == "/api/reset":
                payload = self.read_json()
                if payload.get("confirm") is not True:
                    raise ApiError("Reset requires confirm: true.")
                return HTTPStatus.OK, {"ok": True, "result": self.app.reset_all()}
            if path == "/api/prompts/reset":
                return HTTPStatus.OK, {"prompt": self.app.reset_prompt(self.read_json())}
        elif method == "PATCH":
            if path == "/api/settings":
                return HTTPStatus.OK, self.app.update_settings(self.read_json())
            if path == "/api/prompts":
                return HTTPStatus.OK, {"prompt": self.app.update_prompt(self.read_json())}
            if path.startswith("/api/sessions/"):
                payload = self.read_json()
                return HTTPStatus.OK, {"session": self.app.rename_session(
                    self.string_id(path, -1, "session_"), str(payload.get("title") or "")
                )}
        elif method == "DELETE":
            if path.startswith("/api/assets/"):
                self.app.delete_asset(self.asset_id(path, -1))
                return HTTPStatus.OK, {"ok": True}
            if path.startswith("/api/sessions/"):
                self.app.delete_session(self.string_id(path, -1, "session_"))
                return HTTPStatus.OK, {"ok": True}
        raise ApiError("Not found.", HTTPStatus.NOT_FOUND)

    def serve_original(self, path: str) -> None:
        try:
            data, content_type, filename = self.app.asset_original(self.asset_id(path, -2))
        except ValueError as exc:
            self.send_json({"error": str(exc)}, HTTPStatus.NOT_FOUND)
            return
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Content-Disposition", self.content_disposition_header(filename))
        self.end_headers()
        self.wfile.write(data)

    def serve_chat_stream(self, path: str) -> None:
        started = time.perf_counter()
        try:
            payload = self.read_json()
            events = self.app.chat_stream(
                self.string_id(path, -3, "session_"),
                str(payload.get("message") or ""),
                str(payload.get("image_data") or "") or None,
                str(payload.get("image_mime") or "") or None,
                str(payload.get("image_name") or "") or None,
                str(payload.get("mode") or "") or None,
            )
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Connection", "close")
            self.send_header("X-Accel-Buffering", "no")
            self.end_headers()
            for event in events:
                event_type = str(event.get("type") or "message")
                data = json.dumps(event, ensure_ascii=False, default=str)
                self.wfile.write(f"event: {event_type}\ndata: {data}\n\n".encode("utf-8"))
                self.wfile.flush()
            self.close_connection = True
            self._record_http_timing("POST", path, started, "success", 200)
        except (BrokenPipeError, ConnectionResetError):
            self._record_http_timing("POST", path, started, "error", 499)
        except Exception as exc:
            self._record_http_timing("POST", path, started, "error", 500)
            try:
                data = json.dumps({"type": "stream.error", "error": str(exc)}, ensure_ascii=False)
                self.wfile.write(f"event: stream.error\ndata: {data}\n\n".encode("utf-8"))
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass

    def read_json(self) -> dict:
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError as exc:
            raise ApiError("Invalid Content-Length.") from exc
        maximum = max_request_bytes()
        if length > maximum:
            raise ApiError("Request body is too large.", HTTPStatus.REQUEST_ENTITY_TOO_LARGE)
        try:
            payload = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ApiError("Request body must be valid UTF-8 JSON.") from exc
        if not isinstance(payload, dict):
            raise ApiError("Request body must be a JSON object.")
        return payload

    def send_json(self, payload: dict, status: HTTPStatus = HTTPStatus.OK) -> None:
        payload = with_error_code(payload, status)
        data = json.dumps(payload, ensure_ascii=True, default=str).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    @staticmethod
    def asset_id(path: str, offset: int) -> str:
        try:
            value = path.split("/")[offset]
        except IndexError as exc:
            raise ApiError("Invalid asset id.") from exc
        if not value.startswith("asset_"):
            raise ApiError("Invalid asset id.")
        return value

    @staticmethod
    def string_id(path: str, offset: int, prefix: str) -> str:
        try:
            value = path.split("/")[offset]
        except IndexError as exc:
            raise ApiError("Invalid id.") from exc
        if not value.startswith(prefix):
            raise ApiError("Invalid id.")
        return value

    @staticmethod
    def integer_id(path: str) -> int:
        try:
            return int(path.rstrip("/").rsplit("/", 1)[-1])
        except ValueError as exc:
            raise ApiError("Invalid numeric id.") from exc

    @staticmethod
    def clamped_int(value: Any, default: int, minimum: int, maximum: int) -> int:
        try:
            number = int(value)
        except (TypeError, ValueError):
            number = default
        return max(minimum, min(maximum, number))

    @classmethod
    def query_int(cls, params: dict[str, list[str]], name: str, default: int) -> int:
        return cls.clamped_int(params.get(name, [default])[0], default, 1, 1000)

    @staticmethod
    def content_disposition_header(filename: str) -> str:
        clean = str(filename or "download").replace("\r", "_").replace("\n", "_").replace('"', "_")
        return f'attachment; filename="{clean}"; filename*=UTF-8\'\'{quote(str(filename), safe="")}'


def handler_for(app: NimbusApplication):
    class BoundHandler(NimbusHandler):
        pass

    BoundHandler.app = app
    return BoundHandler


def create_application(root: Path = ROOT) -> NimbusApplication:
    load_env_file(root / ".env")
    return NimbusApplication(root)


def main() -> None:
    app = create_application()
    host = env_str("HOST", "127.0.0.1")
    port = env_int("PORT", 8000)
    if host not in {"127.0.0.1", "localhost", "::1"} and not env_bool("NIMBUS_ALLOW_REMOTE", False):
        raise RuntimeError("Refusing a non-loopback bind without NIMBUS_ALLOW_REMOTE=1.")
    mcp_host = env_str("MCP_HOST", "127.0.0.1")
    mcp_port = env_int("MCP_PORT", port + 1)
    if mcp_host not in {"127.0.0.1", "localhost", "::1"}:
        raise RuntimeError("The local MCP server must bind to a loopback address.")
    mcp_url = app.start_mcp(mcp_host, mcp_port)
    app.start_integrity_check()
    print(f"Nimbus listening on http://{host}:{port}")
    print(f"Nimbus MCP listening on {mcp_url}")
    ThreadingHTTPServer((host, port), handler_for(app)).serve_forever()


if __name__ == "__main__":
    main()
