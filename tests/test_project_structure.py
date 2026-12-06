from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = PROJECT_ROOT / "src"


def test_source_layers_are_flat_and_explicit() -> None:
    expected = {
        "api",
        "bench_api",
        "application",
        "chunking",
        "config",
        "connections",
        "domain",
        "ingestion",
        "pipelines",
        "llm",
        "prompts",
        "recipes",
        "retrieval",
        "storage",
        "testbench",
        "tooling",
    }
    actual = {path.name for path in SOURCE_ROOT.iterdir() if path.is_dir() and not path.name.endswith(".egg-info")}
    assert actual == expected
    assert not (SOURCE_ROOT / "nimbus").exists()


def test_root_entry_point_uses_flat_api_package() -> None:
    source = (PROJECT_ROOT / "main.py").read_text(encoding="utf-8")
    assert "from api.server import main" in source
    assert "nimbus." not in source
