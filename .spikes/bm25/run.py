"""Spike: BM25 with rank-bm25 over the bundled dataset."""

import json
import sys
import time
from pathlib import Path

from rank_bm25 import BM25Okapi

sys.path.insert(0, str(Path(__file__).parent))
from corpus import chunks, questions, tokens  # noqa: E402

docs = chunks()
started = time.perf_counter()
index = BM25Okapi([tokens(d["text"]) for d in docs])
build_ms = (time.perf_counter() - started) * 1000
rows, query_ms = [], []
for q in questions():
    t = time.perf_counter()
    scores = index.get_scores(tokens(q["question"]))
    query_ms.append((time.perf_counter() - t) * 1000)
    order = sorted(range(len(docs)), key=lambda i: -scores[i])
    rank = next((r + 1 for r, i in enumerate(order[:40]) if docs[i]["source"] in q["expected_sources"]), 0)
    rows.append({"id": q["id"], "tags": q.get("tags", []), "rank": rank})
exact = [r for r in rows if "exact_fact" in r["tags"]]
summary = {
    "chunks": len(docs), "sources": len({d["source"] for d in docs}), "build_ms": round(build_ms, 2),
    "query_ms_max": round(max(query_ms), 2), "questions": len(rows),
    "hit_at_1": sum(r["rank"] == 1 for r in rows), "mrr": round(sum(1 / r["rank"] for r in rows if r["rank"]) / len(rows), 3),
    "exact_fact_questions": len(exact), "exact_fact_first": sum(r["rank"] == 1 for r in exact),
}
Path(__file__).with_name("out").joinpath("result.json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=1))
print(json.dumps(summary, indent=1))

# Scale: build time and query time at sizes a larger dataset could reach.
scale = {}
for size in (10_000, 50_000):
    corpus = [tokens(docs[i % len(docs)]["text"]) + [f"doc{i}"] for i in range(size)]
    t = time.perf_counter()
    big = BM25Okapi(corpus)
    built = time.perf_counter() - t
    t = time.perf_counter()
    big.get_scores(tokens("Which port and health endpoint does Orchid Relay use by default?"))
    scale[size] = {"build_s": round(built, 2), "query_ms": round((time.perf_counter() - t) * 1000, 1)}
print(json.dumps(scale, indent=1))
Path(__file__).with_name("out").joinpath("scale.json").write_text(json.dumps(scale, indent=1))
