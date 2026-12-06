"""Run the local and CI verification checks."""
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
UV_RUN = ["uv", "run", "--locked"]
CHECKS = (
    ("Dependency lock", ["uv", "lock", "--check"]),
    ("Architecture model", ["node", "docs/architecture/check.mjs"]),
    ("Lint", UV_RUN + ["ruff", "check", "src", "scripts", "tests", "main.py", "bench.py"]),
    ("Types", UV_RUN + ["mypy", "src", "scripts"]),
    ("Types on Windows", UV_RUN + ["mypy", "--platform", "win32", "src", "scripts"]),
    ("Tests", UV_RUN + ["pytest", "-q"]),
    ("Bundled dataset", UV_RUN + ["python", "-m", "testbench.dataset_format"]),
)


def main() -> None:
    failed = []
    for name, command in CHECKS:
        print(f"\n{name}", flush=True)
        try:
            result = subprocess.run(command, cwd=ROOT, check=False)
        except OSError as error:
            print(error)
            failed.append(name)
        else:
            if result.returncode:
                failed.append(name)
    if failed:
        raise SystemExit("Failed checks: " + ", ".join(failed))


if __name__ == "__main__":
    main()
