import shutil
import subprocess
from pathlib import Path

import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js is required for frontend renderer tests")
def test_shared_markdown_renderer() -> None:
    subprocess.run(
        ["node", "--test", "tests/frontend_renderer.test.mjs"],
        cwd=PROJECT_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
