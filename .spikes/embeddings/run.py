"""Spike 3: OpenAIEmbeddings against the raw openai client that Nimbus uses today.

Usage: run.py BASE_URL MODEL [MODEL ...]
"""

import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bm25"))
from corpus import chunks  # noqa: E402
from langchain_openai import OpenAIEmbeddings  # noqa: E402
from openai import OpenAI  # noqa: E402


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    return dot / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)))


base_url, models = sys.argv[1], sys.argv[2:]
texts = [c["text"] for c in chunks(120)] + ["Which port does Orchid Relay use?", "ü ñ 中文 emoji 🙂 test"]
raw = OpenAI(base_url=base_url, api_key="local-key")
report: dict = {"base_url": base_url, "texts": len(texts)}
for model in models:
    t = time.perf_counter()
    first = raw.embeddings.create(model=model, input=texts[:1], encoding_format="float")
    load_s = time.perf_counter() - t
    t = time.perf_counter()
    expected = [row.embedding for row in sorted(raw.embeddings.create(model=model, input=texts, encoding_format="float").data, key=lambda r: r.index)]
    raw_s = time.perf_counter() - t
    lc = OpenAIEmbeddings(base_url=base_url, api_key="local-key", model=model, check_embedding_ctx_length=False, chunk_size=64)
    t = time.perf_counter()
    got = lc.embed_documents(texts)
    query = lc.embed_query(texts[-2])
    lc_s = time.perf_counter() - t
    sims = [cosine(a, b) for a, b in zip(expected, got)]
    report[model] = {
        "dimensions": len(got[0]),
        "first_call_s": round(load_s, 2),
        "raw_s": round(raw_s, 2),
        "langchain_s": round(lc_s, 2),
        "min_cosine": round(min(sims), 6),
        "query_cosine": round(cosine(query, expected[-2]), 6),
    }
    print(model, report[model])
out = Path(__file__).with_name("out")
out.mkdir(exist_ok=True)
out.joinpath("result.json").write_text(json.dumps(report, indent=1))
