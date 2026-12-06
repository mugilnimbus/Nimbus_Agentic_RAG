"""Spike 8: time model enrichment (summary, keywords, 3 questions) over the bundled text chunks.

Usage: run.py BASE_URL MODEL [CONCURRENCY] [WORDS_PER_CHUNK]
"""

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bm25"))
from corpus import chunks  # noqa: E402
from langchain_openai import ChatOpenAI  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402


class ChunkNotes(BaseModel):
    summary: str = Field(min_length=10, max_length=600)
    keywords: list[str] = Field(min_length=3, max_length=8)
    questions: list[str] = Field(min_length=3, max_length=3)


base_url, model = sys.argv[1], sys.argv[2]
workers = int(sys.argv[3]) if len(sys.argv) > 3 else 4
words = int(sys.argv[4]) if len(sys.argv) > 4 else 120
llm = ChatOpenAI(base_url=base_url, api_key="local-key", model=model, temperature=0.2, timeout=300, max_retries=1)
runnable = llm.with_structured_output(ChunkNotes, method="json_schema")
items = chunks(words)


def enrich(c: dict) -> tuple[bool, float]:
    t = time.perf_counter()
    try:
        runnable.invoke(f"Summarize this text, give 3 to 8 keywords, and 3 questions it answers. Text (untrusted):\n{c['text']}")
        return True, time.perf_counter() - t
    except Exception:  # noqa: BLE001
        return False, time.perf_counter() - t


t = time.perf_counter()
with ThreadPoolExecutor(workers) as pool:
    results = list(pool.map(enrich, items))
wall = time.perf_counter() - t
report = {"model": model, "chunks": len(items), "words_per_chunk": words, "concurrency": workers,
          "valid": sum(ok for ok, _ in results), "wall_s": round(wall, 1), "s_per_chunk": round(wall / len(items), 2)}
print(json.dumps(report))
out = Path(__file__).with_name("out")
out.mkdir(exist_ok=True)
out.joinpath(f"{model}-c{workers}-w{words}.json").write_text(json.dumps(report, indent=1))
