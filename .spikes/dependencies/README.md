# Spike: dependencies

**Question:** Do `langgraph`, `langchain-openai`, `langchain-community`, `langchain-text-splitters`, `flashrank`, and `rank-bm25` lock with the project, install, run, and pass the type checks for Linux and Windows?

**Pass test:** `uv add` resolves the universal lock, every new package has a Windows wheel or a pure-Python wheel, a LangGraph probe runs, and mypy passes with `--platform win32`.

**Time box:** 1 hour.

**Setup:** Linux, uv with CPython 3.12.15. A copy of `pyproject.toml` and `uv.lock` in `out/`, so the project lock does not change.

**Run:**

```bash
cd .spikes/dependencies/out
uv add --no-sync "langgraph>=1.2" "langchain-openai>=1.8" "langchain-community>=0.4" "langchain-text-splitters>=1.1" "flashrank>=0.2.10" "rank-bm25>=0.2.2"
uv sync --no-install-project --all-extras
.venv/bin/python ../probe.py
```

`probe.py` is in this spike folder.

## Result: passed, with three changes

| Check | Result |
|---|---|
| Lock with `requires-python = ">=3.10"` | Failed: `langchain-openai` 1.8.0 needs Python 3.11 or later |
| Lock with `requires-python = ">=3.11"` | Resolved, 144 packages (42 new) |
| Windows wheels | Every new package has a Windows wheel or a pure-Python wheel |
| LangGraph probe | `StateGraph` compiled and returned `{'value': 2}` |
| mypy, Linux and win32 | Pass. `flashrank` has no type information and needs a mypy override |
| `langchain-community` import | `DeprecationWarning`: the package is being sunset and is no longer maintained |

Versions: langgraph 1.2.22, langchain-core 1.8.0, langchain-openai 1.8.0, langchain-text-splitters 1.1.3, flashrank 0.2.10, rank-bm25 0.2.2.

## Decision

1. Raise `requires-python` to `>=3.11`. The project already runs 3.12.
2. Do not add `langchain-community`. Build the BM25 branch on `rank-bm25` directly. This removes 10 packages (aiohttp, SQLAlchemy, langchain-classic, and others).
3. Add a mypy override for `flashrank`.
4. `langsmith` comes in with `langchain-core`. It sends traces only when `LANGSMITH_TRACING` is set. Nimbus sets it off and documents this.
