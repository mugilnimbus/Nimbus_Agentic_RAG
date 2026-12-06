"""Spike: FlashRank local cross-encoder over BM25 candidates from the bundled dataset."""

import json
import statistics
import sys
import time
from pathlib import Path

from flashrank import Ranker, RerankRequest
from rank_bm25 import BM25Okapi

sys.path.insert(0, str(Path(__file__).parents[1] / "bm25"))
from corpus import chunks, questions, tokens  # noqa: E402

OUT = Path(__file__).with_name("out")
docs = chunks(60)
index = BM25Okapi([tokens(d["text"]) for d in docs])
pool = min(40, len(docs))


def rank_of(order: list[int], expected: list[str]) -> int:
    return next((r + 1 for r, i in enumerate(order) if docs[i]["source"] in expected), 0)


report = {"chunks": len(docs), "pool": pool}
for model in ("ms-marco-TinyBERT-L-2-v2", "ms-marco-MiniLM-L-12-v2"):
    t = time.perf_counter()
    ranker = Ranker(model_name=model, cache_dir=str(OUT / "models"))
    load_s = time.perf_counter() - t
    times, before, after = [], [], []
    for q in questions():
        scores = index.get_scores(tokens(q["question"]))
        order = sorted(range(len(docs)), key=lambda i: -scores[i])[:pool]
        passages = [{"id": i, "text": docs[i]["text"]} for i in order]
        t = time.perf_counter()
        ranked = ranker.rerank(RerankRequest(query=q["question"], passages=passages))
        times.append(time.perf_counter() - t)
        before.append(rank_of(order, q["expected_sources"]))
        after.append(rank_of([int(p["id"]) for p in ranked], q["expected_sources"]))
    mrr = lambda ranks: round(sum(1 / r for r in ranks if r) / len(ranks), 3)  # noqa: E731
    report[model] = {
        "load_s": round(load_s, 2), "rerank_s_median": round(statistics.median(times), 3),
        "rerank_s_max": round(max(times), 3), "mrr_bm25": mrr(before), "mrr_reranked": mrr(after),
        "hit1_bm25": sum(r == 1 for r in before), "hit1_reranked": sum(r == 1 for r in after),
    }
size = sum(f.stat().st_size for f in (OUT / "models").rglob("*") if f.is_file())
report["download_mb"] = round(size / 1e6, 1)
(OUT / "result.json").write_text(json.dumps(report, indent=1))
print(json.dumps(report, indent=1))
