"""HTTP API and web app of the test bench service. It runs apart from the RAG app, on its own port."""

from __future__ import annotations

import json
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

from config import env_bool, env_int, env_str, load_env_file, max_request_bytes, project_root, with_error_code
from connections import ConnectionNotFound
from recipes import RecipeNotFound
from testbench import Busy, DatasetNotFound, ExperimentNotFound, Testbench

STATIC_DIR = Path(__file__).resolve().parent / "static"
# Files the bench web app shares with the RAG app web, served read-only from the app's static folder.
SHARED_DIR = Path(__file__).resolve().parents[1] / "api" / "static"
SHARED_FILES = {"shared.js", "app.css", "tokens.css", "kit.css", "kit.js", "favicon.png", "logo-mark.png", "apple-touch-icon.png"}
RESET_SCOPES = {"clear-dbs": "clear DBs", "clear-runs": "clear runs", "clear-all": "clear all"}


class ApiError(Exception):
    def __init__(self, message: str, status: HTTPStatus = HTTPStatus.BAD_REQUEST) -> None:
        super().__init__(message)
        self.status = status


class BenchHandler(SimpleHTTPRequestHandler):
    bench: Testbench
    server_version = "NimbusTestBench/1.0"

    def translate_path(self, path: str) -> str:
        relative = unquote(urlparse(path).path).lstrip("/") or "index.html"
        root = SHARED_DIR if relative in SHARED_FILES else STATIC_DIR
        requested = (root / relative).resolve()
        try:
            requested.relative_to(root.resolve())
        except ValueError:
            return str(STATIC_DIR / "__not_found__")
        return str(requested)

    def end_headers(self) -> None:
        self.send_header("Cache-Control", "no-store" if self.path.startswith("/api/") else "no-cache")
        super().end_headers()

    def log_message(self, format: str, *args) -> None:  # noqa: A002 - the base class names it format
        if not self.path.startswith("/api/"):
            super().log_message(format, *args)

    def _allowed_hosts(self) -> set[str]:
        """Host header values this service answers: loopback with its own port (a DNS-rebinding guard), plus BENCH_HOST when remote is allowed."""
        port = int(getattr(self.server, "server_port"))
        hosts = {f"127.0.0.1:{port}", f"localhost:{port}", f"[::1]:{port}"}
        if env_bool("NIMBUS_ALLOW_REMOTE", False) and env_str("BENCH_HOST", ""):
            hosts.add(f"{env_str('BENCH_HOST', '')}:{port}".lower())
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

    def do_OPTIONS(self) -> None:
        if self._host_guard():
            self.send_error(HTTPStatus.NOT_IMPLEMENTED)

    def do_GET(self) -> None:
        if not self._host_guard():
            return
        if urlparse(self.path).path.startswith("/api/"):
            self.dispatch("GET")
        else:
            super().do_GET()

    def do_POST(self) -> None:
        if self._host_guard():
            self.dispatch("POST")

    def do_PUT(self) -> None:
        if self._host_guard():
            self.dispatch("PUT")

    def do_DELETE(self) -> None:
        if self._host_guard():
            self.dispatch("DELETE")

    def dispatch(self, method: str) -> None:
        parsed = urlparse(self.path)
        try:
            status, payload = self.route(method, parsed.path, parse_qs(parsed.query))
        except (ConnectionNotFound, RecipeNotFound, DatasetNotFound, ExperimentNotFound) as exc:
            status, payload = HTTPStatus.NOT_FOUND, {"error": str(exc)}
        except Busy as exc:
            status, payload = HTTPStatus.CONFLICT, {"error": str(exc)}
        except ApiError as exc:
            status, payload = exc.status, {"error": str(exc)}
        except ValueError as exc:
            status, payload = HTTPStatus.BAD_REQUEST, {"error": str(exc)}
        except Exception as exc:  # noqa: BLE001 - the browser shows the error; the log keeps it
            self.bench.runtime.log("error", "bench_http", "unhandled_error", str(exc), context={"method": method, "path": parsed.path})
            status, payload = HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)}
        self.send_json(payload, status)

    def route(self, method: str, path: str, params: dict[str, list[str]]) -> tuple[HTTPStatus, dict]:
        bench = self.bench
        if method == "GET":
            if path == "/api/health":
                return HTTPStatus.OK, bench.health()
            if path == "/api/model-connections":
                return HTTPStatus.OK, {"connections": bench.connections.listing()}
            if path == "/api/testbench/catalog":
                return HTTPStatus.OK, bench.recipes.catalog()
            if path == "/api/testbench/recipes":
                kind = (params.get("kind") or [""])[0] or None
                return HTTPStatus.OK, {"recipes": bench.recipe_listing(kind)}
            if path.startswith("/api/testbench/recipes/"):
                return HTTPStatus.OK, {"recipe": bench.recipes.get(self.string_id(path, -1, "recipe_"))}
            if path == "/api/testbench/datasets":
                return HTTPStatus.OK, {"datasets": bench.datasets.list()}
            if path.startswith("/api/testbench/datasets/") and path.endswith("/drafts"):
                return HTTPStatus.OK, bench.datasets.drafts(unquote(path.split("/")[-2]))
            if path == "/api/testbench/experiments":
                return HTTPStatus.OK, {"experiments": bench.experiments.listing()}
            if path.startswith("/api/testbench/experiments/"):
                return HTTPStatus.OK, {"experiment": bench.experiments.get(self.string_id(path, -1, "experiment_"))}
            if path == "/api/testbench/export":
                return HTTPStatus.OK, bench.export_pipeline(
                    (params.get("ingestion") or [""])[0], (params.get("retrieval") or [""])[0])
            if path == "/api/testbench/activity":
                limit = max(1, min(int((params.get("limit") or ["200"])[0]), 1000))
                return HTTPStatus.OK, {"logs": bench.runtime.logs(limit)}
        elif method == "POST":
            if path == "/api/model-connections":
                return HTTPStatus.CREATED, {"connection": bench.connections.add(self.read_json())}
            if path == "/api/testbench/recipes":
                return HTTPStatus.CREATED, {"recipe": bench.recipes.create(self.read_json())}
            if path == "/api/testbench/sweeps":
                return HTTPStatus.CREATED, bench.sweeps.create(self.read_json())
            if path == "/api/testbench/datasets":
                return HTTPStatus.CREATED, {"dataset": bench.datasets.add(self.read_json())}
            if path.startswith("/api/testbench/datasets/") and path.endswith("/feedback"):
                payload = self.read_json()
                return HTTPStatus.CREATED, bench.datasets.import_feedback(
                    unquote(path.split("/")[-2]), payload.get("items"), payload.get("files"))
            if path.startswith("/api/testbench/datasets/") and path.endswith("/drafts"):
                return HTTPStatus.ACCEPTED, bench.datasets.generate(unquote(path.split("/")[-2]), self.read_json())
            if path.startswith("/api/testbench/drafts/"):
                return HTTPStatus.OK, bench.datasets.review(self.string_id(path, -1, "draft_"), self.read_json())
            if path == "/api/testbench/experiments":
                return HTTPStatus.ACCEPTED, {"experiment": bench.experiments.start(self.read_json())}
            if path.startswith("/api/testbench/reset/"):
                scope = RESET_SCOPES.get(path.rsplit("/", 1)[-1])
                if scope is None:
                    raise ApiError("Reset scope must be clear-dbs, clear-runs, or clear-all.", HTTPStatus.NOT_FOUND)
                if self.read_json().get("confirm") is not True:
                    raise ApiError("A reset needs confirm: true.")
                return HTTPStatus.OK, {"ok": True, "result": bench.reset(scope)}
        elif method == "PUT":
            if path.startswith("/api/testbench/recipes/"):
                return HTTPStatus.OK, {"recipe": bench.recipes.update(self.string_id(path, -1, "recipe_"), self.read_json())}
        elif method == "DELETE":
            if path.startswith("/api/model-connections/"):
                bench.connections.delete(unquote(path.rsplit("/", 1)[-1]))
                return HTTPStatus.OK, {"deleted": True}
            if path.startswith("/api/testbench/recipes/"):
                bench.recipes.delete(self.string_id(path, -1, "recipe_"))
                return HTTPStatus.OK, {"deleted": True}
            if path.startswith("/api/testbench/datasets/"):
                bench.datasets.delete(unquote(path.rsplit("/", 1)[-1]))
                return HTTPStatus.OK, {"deleted": True}
        raise ApiError("Not found.", HTTPStatus.NOT_FOUND)

    def read_json(self) -> dict:
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError as exc:
            raise ApiError("Invalid Content-Length.") from exc
        if length > max_request_bytes():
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
    def string_id(path: str, offset: int, prefix: str) -> str:
        value = path.split("/")[offset] if path.split("/") else ""
        if not value.startswith(prefix):
            raise ApiError("Invalid id.")
        return value


def handler_for(bench: Testbench) -> type[BenchHandler]:
    return type("BoundBenchHandler", (BenchHandler,), {"bench": bench})


def main() -> None:
    root = project_root(Path(__file__))
    load_env_file(root / ".env")
    host = env_str("BENCH_HOST", "127.0.0.1")
    port = env_int("BENCH_PORT", 8102)
    if host not in {"127.0.0.1", "localhost", "::1"} and not env_bool("NIMBUS_ALLOW_REMOTE", False):
        raise RuntimeError("Refusing a non-loopback bind without NIMBUS_ALLOW_REMOTE=1.")
    bench = Testbench(root)
    print(f"Nimbus test bench listening on http://{host}:{port}")
    ThreadingHTTPServer((host, port), handler_for(bench)).serve_forever()


if __name__ == "__main__":
    main()
