#!/usr/bin/env python3
import argparse
import json
import os
import signal
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path
from urllib.error import URLError
from urllib.parse import urlparse
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parent.parent
RUNTIME_DIR = ROOT / "data" / "runtime"
PID_FILE = RUNTIME_DIR / "nimbus.pid"
OUT_LOG = RUNTIME_DIR / "nimbus.out.log"
ERR_LOG = RUNTIME_DIR / "nimbus.err.log"
BENCH_PID_FILE = RUNTIME_DIR / "bench.pid"
BENCH_OUT_LOG = RUNTIME_DIR / "bench.out.log"
BENCH_ERR_LOG = RUNTIME_DIR / "bench.err.log"
TARGETS = ("app", "bench", "all")
COMPOSE_FILE = ROOT / "docker-compose.data.yml"


def cleanup_targets(root: Path = ROOT) -> list[Path]:
    """Return application-generated paths that are safe to remove.

    The list is deliberately explicit. Source, configuration, environments,
    evaluation fixtures, private project documents, and Docker storage are not
    cleanup targets.
    """
    targets = [
        root / "__pycache__",
        root / ".pytest_cache",
        root / ".ruff_cache",
        root / ".mypy_cache",
        root / ".cache",
        root / ".coverage",
        root / "coverage.xml",
        root / "htmlcov",
        root / "build",
        root / "dist",
        root / "logs",
        root / "graphify-out",
        root / "data" / "runtime",
        root / "data" / "prompt-overrides",
        root / "data" / "runtime.sqlite",
        root / "data" / "runtime.sqlite-shm",
        root / "data" / "runtime.sqlite-wal",
        root / "data" / "evaluation-runtime.sqlite",
        root / "data" / "evaluation-runtime.sqlite-shm",
        root / "data" / "evaluation-runtime.sqlite-wal",
    ]

    for base_name in ("src", "scripts", "tests", "eval_data"):
        base = root / base_name
        if not base.exists():
            continue
        targets.extend(base.rglob("__pycache__"))

    src = root / "src"
    if src.exists():
        targets.extend(src.glob("*.egg-info"))

    reports = root / "eval_data" / "reports"
    if reports.exists():
        targets.extend(path for path in reports.iterdir() if path.name != ".gitkeep")

    targets.extend(root.glob("*.log"))
    targets.extend((root / "data").glob("*.log") if (root / "data").exists() else [])

    # Remove children only once when an explicit parent is already a target.
    unique = sorted(set(targets), key=lambda path: len(path.parts))
    selected: list[Path] = []
    for path in unique:
        if any(parent == path or parent in path.parents for parent in selected):
            continue
        selected.append(path)
    return selected


def _validate_cleanup_target(root: Path, path: Path) -> None:
    root_resolved = root.resolve()
    path_resolved = path.resolve(strict=False)
    if path_resolved == root_resolved or root_resolved not in path_resolved.parents:
        raise ValueError(f"Refusing cleanup outside the project: {path}")

    protected = {
        root_resolved / ".git",
        root_resolved / ".venv",
        root_resolved / "venv",
        root_resolved / ".conda",
        root_resolved / ".env",
        root_resolved / "docker-compose.data.yml",
        root_resolved / "docs",
        root_resolved / "src",
        root_resolved / "scripts",
        root_resolved / "tests",
        root_resolved / "eval_data",
        root_resolved / "data",
    }
    if path_resolved in protected:
        raise ValueError(f"Refusing to remove protected project path: {path}")


def _path_usage(path: Path) -> tuple[int, int]:
    if path.is_symlink() or path.is_file():
        try:
            return 1, path.lstat().st_size
        except OSError:
            return 1, 0
    files = 0
    size = 0
    if path.is_dir():
        for child in path.rglob("*"):
            if child.is_file() or child.is_symlink():
                files += 1
                try:
                    size += child.lstat().st_size
                except OSError:
                    pass
    return files, size


def clean_generated_files(root: Path = ROOT) -> dict[str, int]:
    removed_paths = 0
    removed_files = 0
    removed_bytes = 0
    errors: list[str] = []

    for path in cleanup_targets(root):
        if not path.exists() and not path.is_symlink():
            continue
        try:
            _validate_cleanup_target(root, path)
            files, size = _path_usage(path)
            if path.is_symlink() or path.is_file():
                path.unlink()
            else:
                shutil.rmtree(path)
            removed_paths += 1
            removed_files += files
            removed_bytes += size
        except (OSError, ValueError) as exc:
            errors.append(f"{path}: {exc}")

    if errors:
        details = "\n".join(f"  - {error}" for error in errors)
        raise RuntimeError(f"Cleanup was incomplete:\n{details}")
    return {
        "paths": removed_paths,
        "files": removed_files,
        "bytes": removed_bytes,
    }


def format_bytes(value: int) -> str:
    amount = float(value)
    for unit in ("B", "KiB", "MiB", "GiB"):
        if amount < 1024 or unit == "GiB":
            return f"{amount:.1f} {unit}"
        amount /= 1024
    return f"{amount:.1f} GiB"


def load_env() -> None:
    env_path = ROOT / ".env"
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


def env_int(name: str, default: int) -> int:
    value = os.environ.get(name)
    return int(value) if value else default


def host() -> str:
    return os.environ.get("HOST") or "127.0.0.1"


def port() -> int:
    return env_int("PORT", 8000)


def bench_host() -> str:
    return os.environ.get("BENCH_HOST") or "127.0.0.1"


def bench_port() -> int:
    return env_int("BENCH_PORT", 8102)


def qdrant_url() -> str:
    default_port = env_int("QDRANT_PORT", 6333)
    return os.environ.get("QDRANT_URL") or f"http://127.0.0.1:{default_port}"


def parsed_host_port(value: str | None, default_host: str, default_port: int) -> tuple[str, int]:
    raw = value or ""
    if raw and "://" not in raw:
        raw = f"//{raw}"
    parsed = urlparse(raw)
    return parsed.hostname or default_host, parsed.port or default_port


def postgres_endpoint() -> tuple[str, int]:
    return parsed_host_port(os.environ.get("POSTGRES_URL"), "127.0.0.1", 5432)


def neo4j_endpoint() -> tuple[str, int]:
    return parsed_host_port(os.environ.get("NEO4J_URL"), "127.0.0.1", 7687)


def minio_base_url() -> str:
    endpoint = os.environ.get("MINIO_ENDPOINT") or "127.0.0.1:9000"
    if endpoint.startswith(("http://", "https://")):
        return endpoint.rstrip("/")
    secure = (os.environ.get("MINIO_SECURE") or "0").lower() not in {"", "0", "false"}
    return f"{'https' if secure else 'http'}://{endpoint}".rstrip("/")


def http_ok(url: str, timeout: float = 2.0) -> bool:
    try:
        with urlopen(url, timeout=timeout):
            return True
    except (OSError, URLError):
        return False


def wait_http_ok(url: str, seconds: int) -> bool:
    deadline = time.time() + seconds
    while time.time() < deadline:
        if http_ok(url):
            return True
        time.sleep(0.5)
    return http_ok(url)


def port_open(bind_host: str, bind_port: int) -> bool:
    probe_host = "127.0.0.1" if bind_host in {"0.0.0.0", "::"} else bind_host
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.5)
        return sock.connect_ex((probe_host, bind_port)) == 0


def listening_pids(bind_port: int) -> list[int]:
    if os.name != "nt":
        return []
    command = (
        f"@(Get-NetTCPConnection -LocalPort {int(bind_port)} -State Listen -ErrorAction SilentlyContinue "
        "| Select-Object -ExpandProperty OwningProcess -Unique) -join ','"
    )
    completed = subprocess.run(
        ["powershell", "-NoProfile", "-Command", command], capture_output=True, text=True
    )
    if completed.returncode != 0:
        return []
    return [int(value) for value in completed.stdout.strip().split(",") if value.strip().isdigit()]


def read_pid(pid_file: Path | None = None) -> int | None:
    pid_file = pid_file or PID_FILE
    try:
        pid = int(pid_file.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return None
    if not process_exists(pid):
        try:
            pid_file.unlink()
        except OSError:
            pass
        return None
    return pid


def process_exists(pid: int) -> bool:
    if pid <= 0:
        return False
    if sys.platform == "win32":
        import ctypes

        process_query_limited_information = 0x1000
        handle = ctypes.windll.kernel32.OpenProcess(process_query_limited_information, False, pid)
        if not handle:
            return False
        ctypes.windll.kernel32.CloseHandle(handle)
        return True
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def stop_pid(pid: int, label: str) -> bool:
    if not process_exists(pid):
        return False
    nimbus_line(f"{label}: winding down PID {pid}...")
    try:
        os.kill(pid, signal.SIGTERM)
    except OSError:
        return False
    deadline = time.time() + 10
    while time.time() < deadline:
        if not process_exists(pid):
            return True
        time.sleep(0.25)
    try:
        os.kill(pid, signal.SIGKILL if hasattr(signal, "SIGKILL") else signal.SIGTERM)
    except OSError:
        pass
    return not process_exists(pid)


def app_data_service_status() -> dict | None:
    command = [shutil.which("uv"), "run", "python"] if shutil.which("uv") else [python_executable()]
    code = """
import json
from pathlib import Path
from config import load_env_file
from storage import DataServices

load_env_file(Path.cwd() / ".env")
services = DataServices()
try:
    print(json.dumps(services.status(), ensure_ascii=True))
finally:
    services.close()
"""
    completed = subprocess.run(
        [*command, "-c", code],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        return None
    try:
        return json.loads(completed.stdout)
    except json.JSONDecodeError:
        return None


def data_platform_status(services: list[str] | None = None) -> list[dict]:
    wanted = {service.lower() for service in (services or [])}
    needs_app_status = not wanted or bool(wanted & {"postgres", "neo4j", "minio"})
    app_status = app_data_service_status() if needs_app_status else None

    def included(name: str) -> bool:
        return not wanted or name in wanted

    statuses = []
    if included("postgres"):
        host_value, port_value = postgres_endpoint()
        info = app_status.get("postgres") if app_status else None
        statuses.append({
            "name": "postgres",
            "target": (info or {}).get("url") or f"{host_value}:{port_value}",
            "ready": (info or {}).get("status") == "ready" if info else port_open(host_value, port_value),
            "check": "driver" if info else "port",
        })
    if included("neo4j"):
        host_value, port_value = neo4j_endpoint()
        info = app_status.get("neo4j") if app_status else None
        statuses.append({
            "name": "neo4j",
            "target": (info or {}).get("url") or f"{host_value}:{port_value}",
            "ready": (info or {}).get("status") == "ready" if info else port_open(host_value, port_value),
            "check": "driver" if info else "bolt port",
        })
    if included("qdrant"):
        url = qdrant_url().rstrip("/")
        statuses.append({
            "name": "qdrant",
            "target": url,
            "ready": http_ok(f"{url}/collections"),
            "check": "http",
        })
    if included("minio"):
        url = minio_base_url()
        info = app_status.get("minio") if app_status else None
        statuses.append({
            "name": "minio",
            "target": (info or {}).get("endpoint") or url,
            "ready": (info or {}).get("status") == "ready" if info else http_ok(f"{url}/minio/health/ready"),
            "check": "client" if info else "http",
        })
    return statuses


def wait_data_platform_ready(services: list[str] | None = None, seconds: int = 180) -> bool:
    deadline = time.time() + seconds
    while time.time() < deadline:
        statuses = data_platform_status(services)
        if statuses and all(item["ready"] for item in statuses):
            return True
        time.sleep(2)
    statuses = data_platform_status(services)
    return bool(statuses) and all(item["ready"] for item in statuses)


def nimbus_line(message: str) -> None:
    print(message)


def start_data_platform(services: list[str] | None = None) -> None:
    services = services or []
    label = ", ".join(services) if services else "postgres, neo4j, qdrant, minio"
    nimbus_line(f"Data platform: waking {label}...")
    docker_compose(["up", "-d", *services], check=True)
    nimbus_line("Data platform: waiting for real readiness...")
    if not wait_data_platform_ready(services, 180):
        missing = [item["name"] for item in data_platform_status(services) if not item["ready"]]
        raise SystemExit(f"Data platform did not become ready: {', '.join(missing)}. Run status for details.")
    nimbus_line("Data platform: all systems green.")


def start_data_platform_if_needed() -> None:
    """Start the data containers for a single-service restart only when they are down."""
    statuses = data_platform_status()
    if not statuses or not all(item["ready"] for item in statuses):
        start_data_platform()


def stop_data_platform(services: list[str] | None = None) -> None:
    services = services or []
    label = ", ".join(services) if services else "all data services"
    nimbus_line(f"Data platform: quieting {label}...")
    docker_compose(["stop", *services], check=True)
    nimbus_line("Data platform: settled.")


def start_qdrant() -> None:
    start_data_platform(["qdrant"])


def stop_qdrant() -> None:
    stop_data_platform(["qdrant"])


def docker(args: list[str], check: bool = False) -> str:
    completed = subprocess.run(["docker", *args], capture_output=True, text=True, check=check)
    return completed.stdout


def docker_compose(args: list[str], check: bool = False) -> str:
    if not COMPOSE_FILE.exists():
        raise SystemExit(f"Missing data platform compose file: {COMPOSE_FILE}")

    commands = []
    if shutil.which("docker"):
        commands.append(["docker", "compose", "-f", str(COMPOSE_FILE), *args])
    if shutil.which("docker-compose"):
        commands.append(["docker-compose", "-f", str(COMPOSE_FILE), *args])
    if not commands:
        raise SystemExit("Docker Compose is not available. Install Docker Engine with the Compose plugin (Linux) or Docker Desktop (Windows, macOS), then try again.")

    last = None
    for command in commands:
        completed = subprocess.run(command, capture_output=True, text=True)
        if completed.returncode == 0:
            return completed.stdout
        last = completed

    message = (last.stderr or last.stdout or "unknown error").strip() if last else "unknown error"
    if check:
        raise SystemExit(f"Docker Compose failed: {message}")
    return ""


def python_executable() -> str:
    candidates = [
        ROOT / ".venv" / "Scripts" / "python.exe",
        ROOT / ".venv" / "bin" / "python",
        ROOT / ".conda" / "python.exe",
    ]
    for candidate in candidates:
        if candidate.exists():
            return str(candidate)
    return sys.executable


def nimbus_command() -> list[str]:
    uv = shutil.which("uv")
    if uv:
        return [uv, "run", "python", "-m", "api.server"]
    return [python_executable(), "-m", "api.server"]


def bench_command() -> list[str]:
    uv = shutil.which("uv")
    if uv:
        return [uv, "run", "python", "-m", "bench_api.server"]
    return [python_executable(), "-m", "bench_api.server"]


def _launch(
    name: str,
    command: list[str],
    bind_host: str,
    bind_port: int,
    pid_file: Path,
    out_log: Path,
    err_log: Path,
    foreground: bool,
    port_name: str,
) -> bool:
    """Start one service. Return True when it is healthy (or ran in the foreground)."""
    if port_open(bind_host, bind_port):
        raise SystemExit(
            f"{name} port {bind_port} is already in use. Run stop first or choose another {port_name}."
        )
    if foreground:
        nimbus_line(f"{name}: foreground launch at http://{bind_host}:{bind_port}...")
        os.chdir(ROOT)
        subprocess.run(command, check=True)
        return True

    RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
    nimbus_line(f"{name}: waking at http://{bind_host}:{bind_port}...")
    # Process logs describe the current launch only; durable component history
    # belongs in RuntimeStore and is available from Dashboard -> Logs.
    with out_log.open("wb") as stdout, err_log.open("wb") as stderr:
        process = subprocess.Popen(
            command,
            cwd=ROOT,
            stdout=stdout,
            stderr=stderr,
            start_new_session=(os.name != "nt"),
        )
    pid_file.write_text(str(process.pid), encoding="utf-8")
    health = f"http://127.0.0.1:{bind_port}/api/health"
    if wait_http_ok(health, 30):
        nimbus_line(f"{name} is awake: http://127.0.0.1:{bind_port}")
        return True
    if process.poll() is not None:
        try:
            pid_file.unlink()
        except OSError:
            pass
        print(f"{name} exited during startup before health responded at {health}.")
    else:
        print(f"{name} PID {process.pid} started, but health did not respond at {health}.")
    print(f"Check logs: {out_log} and {err_log}")
    if err_log.exists():
        print("Recent errors:")
        for line in err_log.read_text(encoding="utf-8", errors="replace").splitlines()[-20:]:
            print(f"  {line}")
    return False


def start_nimbus(foreground: bool = False) -> bool:
    return _launch(
        "Nimbus", nimbus_command(), host(), port(),
        PID_FILE, OUT_LOG, ERR_LOG, foreground, "PORT",
    )


def start_bench(foreground: bool = False) -> bool:
    return _launch(
        "Bench", bench_command(), bench_host(), bench_port(),
        BENCH_PID_FILE, BENCH_OUT_LOG, BENCH_ERR_LOG, foreground, "BENCH_PORT",
    )


def _stop_service(name: str, pid_file: Path, service_port: int) -> None:
    stopped = False
    pid = read_pid(pid_file)
    if pid:
        stopped = stop_pid(pid, name) or stopped
    try:
        pid_file.unlink()
    except OSError:
        pass
    for owner_pid in listening_pids(service_port):
        stopped = stop_pid(owner_pid, f"{name} port owner") or stopped
    if not stopped:
        nimbus_line(f"{name}: already quiet.")


def stop_nimbus() -> None:
    _stop_service("Nimbus", PID_FILE, port())


def stop_bench() -> None:
    _stop_service("Bench", BENCH_PID_FILE, bench_port())


def stop_services(target: str = "all") -> None:
    """Stop the selected services. One service never stops the other."""
    if target in ("app", "all"):
        stop_nimbus()
    if target in ("bench", "all"):
        stop_bench()


def start_services(target: str = "all", foreground: bool = False) -> None:
    """Start the selected services. A failed start does not stop the other one."""
    if foreground and target == "all":
        raise SystemExit("--foreground needs one service. Use: start app --foreground or start bench --foreground.")
    failed: list[str] = []
    for name, starter in (("app", start_nimbus), ("bench", start_bench)):
        if target not in (name, "all"):
            continue
        try:
            ok = starter(foreground)
        except SystemExit as exc:
            print(f"{name}: {exc}")
            ok = False
        if not ok:
            failed.append(name)
    if failed:
        raise SystemExit(f"Failed to start: {', '.join(failed)}.")


def clean_application(start_after: bool = False) -> None:
    nimbus_line("Nimbus clean: stopping the app and the test bench only...")
    stop_nimbus()
    stop_bench()
    for label, bind_host, bind_port in (
        ("app", host(), port()),
        ("bench", bench_host(), bench_port()),
    ):
        if port_open(bind_host, bind_port):
            raise SystemExit(
                f"Nimbus clean stopped because the {label} port {bind_port} is still in use. "
                "No generated files were removed."
            )

    nimbus_line("Nimbus clean: removing local runtime state and generated artifacts...")
    try:
        result = clean_generated_files()
    except RuntimeError as exc:
        raise SystemExit(str(exc)) from exc

    nimbus_line(
        "Nimbus clean: removed "
        f"{result['files']} files ({format_bytes(result['bytes'])}) "
        f"from {result['paths']} generated paths."
    )
    nimbus_line(
        "Preserved: Docker containers, volumes, databases, .env, environments, "
        "source, evaluation fixtures, the test bench database, and private project documents."
    )
    if start_after:
        nimbus_line("Nimbus clean: starting a fresh application instance...")
        start_data_platform()
        start_services("all")
    else:
        nimbus_line(r"Nimbus remains stopped. Run .\nimbus.bat start when ready.")


def _service_status(label: str, bind_host: str, bind_port: int, pid_file: Path, out_log: Path) -> None:
    pid = read_pid(pid_file)
    print(label)
    print(f"  URL:    http://127.0.0.1:{bind_port}")
    print(f"  Health: {'ready' if http_ok(f'http://127.0.0.1:{bind_port}/api/health') else 'not responding'}")
    print(f"  PID:    {pid if pid else 'unknown'}")
    print(f"  Port:   {'listening' if port_open(bind_host, bind_port) else 'free'}")
    print(f"  Logs:   {out_log}")
    print("")


def status() -> None:
    _service_status("Nimbus app", host(), port(), PID_FILE, OUT_LOG)
    _service_status("Nimbus test bench", bench_host(), bench_port(), BENCH_PID_FILE, BENCH_OUT_LOG)
    print("Data platform")
    for item in data_platform_status():
        health = "ready" if item["ready"] else "not responding"
        print(f"  {item['name']:<8} {health:<15} {item['target']} ({item['check']})")
    print("")
    print("Docker Compose")
    try:
        output = docker_compose(["ps"])
        if output.strip():
            for line in output.splitlines():
                print(f"  {line}")
    except SystemExit as exc:
        print(f"  unavailable: {exc}")


def main() -> None:
    load_env()
    parser = argparse.ArgumentParser(description="Cross-platform Nimbus controller")
    parser.add_argument(
        "action",
        choices=[
            "start",
            "stop",
            "restart",
            "status",
            "clean",
            "start-data",
            "stop-data",
            "start-qdrant",
            "stop-qdrant",
        ],
    )
    parser.add_argument(
        "target",
        nargs="?",
        choices=TARGETS,
        default="all",
        help="Service for start, stop, and restart: app, bench, or all (default).",
    )
    parser.add_argument("--foreground", action="store_true")
    parser.add_argument("--keep-data", action="store_true")
    parser.add_argument("--keep-qdrant", action="store_true")
    parser.add_argument(
        "--start-after-clean",
        "--start",
        dest="start_after_clean",
        action="store_true",
        help="Start Nimbus after the clean action finishes.",
    )
    args = parser.parse_args()

    keep_data = args.keep_data or args.keep_qdrant
    if args.action in ("start", "restart") and args.foreground and args.target == "all":
        parser.error("--foreground needs one service: use app or bench, not all.")

    if args.action == "start":
        start_data_platform()
        start_services(args.target, foreground=args.foreground)
    elif args.action == "stop":
        stop_services(args.target)
        if args.target == "all" and not keep_data:
            stop_data_platform()
    elif args.action == "restart":
        stop_services(args.target)
        if args.target == "all" and not keep_data:
            stop_data_platform()
        time.sleep(1)
        if args.target == "all":
            start_data_platform()
        else:
            start_data_platform_if_needed()
        start_services(args.target, foreground=args.foreground)
    elif args.action == "status":
        status()
    elif args.action == "clean":
        clean_application(start_after=args.start_after_clean)
    elif args.action == "start-data":
        start_data_platform()
    elif args.action == "stop-data":
        stop_data_platform()
    elif args.action == "start-qdrant":
        start_qdrant()
    elif args.action == "stop-qdrant":
        stop_qdrant()


if __name__ == "__main__":
    main()
