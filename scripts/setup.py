"""Prepare the locked Nimbus environment on Linux or Windows."""
import argparse
import os
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--yes", action="store_true", help="Use the example settings without prompting.")
    args = parser.parse_args()

    for command in ("uv", "node"):
        if not shutil.which(command):
            parser.exit(1, f"Install {command} and add it to PATH. See README.md.\n")
    node_major = int(subprocess.check_output(["node", "-p", "process.versions.node.split('.')[0]"], text=True))
    if node_major < 22:
        parser.exit(1, "Install Node.js 22 or newer.\n")

    settings = ROOT / ".env"
    if not settings.exists():
        if not args.yes:
            print("Nimbus needs the model IDs from your model server's /v1/models endpoint.")
            print("Enter those IDs in .env after setup.")
        with os.fdopen(
            os.open(settings, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb"
        ) as output:
            output.write((ROOT / ".env.example").read_bytes())

    subprocess.run(["uv", "sync", "--locked", "--group", "dev"], cwd=ROOT, check=True)
    subprocess.run(
        ["uv", "run", "--locked", "python", "scripts/nimbusctl.py", "--help"],
        cwd=ROOT, check=True,
    )
    print("Start Docker and your model server. Set the model IDs in .env.")
    print("Start the RAG app and the test bench with uv run --locked python scripts/nimbusctl.py start.")
    print("The app runs at http://127.0.0.1:8000. The test bench runs at http://127.0.0.1:8102.")
    print("Run a first experiment in the test bench, or use scripts/run_experiment.py.")


if __name__ == "__main__":
    main()
