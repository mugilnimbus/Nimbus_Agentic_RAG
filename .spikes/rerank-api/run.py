"""Spike 13: the app's ApiReranker against a real cross-encoder behind a Cohere-style POST /rerank.

The server here wraps the FlashRank TinyBERT cross-encoder (already cached in var/flashrank). It speaks the
request and reply format that llama.cpp --reranking, Infinity, and Jina use. Run from the project root:
    .venv/bin/python .spikes/rerank-api/run.py
"""

from __future__ import annotations

import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from flashrank import Ranker, RerankRequest  # noqa: E402

from retrieval.reranker import ApiReranker  # noqa: E402

RANKER = Ranker(model_name="ms-marco-TinyBERT-L-2-v2", cache_dir=str(ROOT / "var" / "flashrank"))
SEEN: list[dict] = []


class Rerank(BaseHTTPRequestHandler):
    def do_POST(self) -> None:  # noqa: N802 - http.server names it
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        SEEN.append({"path": self.path, "auth": self.headers.get("Authorization"), "keys": sorted(body)})
        if self.headers.get("Authorization") != "Bearer spike-key":
            self.send_response(401); self.end_headers(); self.wfile.write(b'{"error":"bad key"}'); return
        passages = [{"id": index, "text": text} for index, text in enumerate(body["documents"])]
        rows = RANKER.rerank(RerankRequest(query=body["query"], passages=passages))
        reply = {"results": [{"index": int(row["id"]), "relevance_score": float(row["score"])} for row in rows][: body["top_n"]]}
        data = json.dumps(reply).encode()
        self.send_response(200); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(data))); self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args) -> None:  # noqa: ANN002
        pass


def main() -> None:
    server = ThreadingHTTPServer(("127.0.0.1", 0), Rerank)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_address[1]}"
    dataset = json.loads((ROOT / "eval_data" / "questions.json").read_text(encoding="utf-8"))
    cases = (dataset["cases"] if isinstance(dataset, dict) else dataset)[:10]
    sources = {path.name: path.read_text(encoding="utf-8", errors="replace")[:1500]
               for path in sorted((ROOT / "eval_data").rglob("*")) if path.suffix in {".md", ".txt"} and path.name != "README.md"}
    candidates = [{"unit_id": name, "content": text} for name, text in sources.items()]
    reranker = ApiReranker(url, "ms-marco-TinyBERT-L-2-v2", "spike-key")
    hits, latencies = 0, []
    for case in cases:
        started = time.perf_counter()
        ranked = reranker.rerank(case["question"], candidates)
        latencies.append(time.perf_counter() - started)
        direct = RANKER.rerank(RerankRequest(query=case["question"], passages=[{"id": i, "text": c["content"][:4000]} for i, c in enumerate(candidates)]))
        hits += [item["unit_id"] for item in ranked] == [candidates[int(row["id"])]["unit_id"] for row in direct]
    print(f"candidates: {len(candidates)}, questions: {len(cases)}")
    print(f"API order equals the direct cross-encoder order: {hits} of {len(cases)}")
    print(f"latency p50 {sorted(latencies)[len(latencies) // 2] * 1000:.1f} ms, max {max(latencies) * 1000:.1f} ms")
    print(f"request: path {SEEN[0]['path']}, keys {SEEN[0]['keys']}, bearer sent: {SEEN[0]['auth'] == 'Bearer spike-key'}")
    try:
        ApiReranker(url, "m", "wrong").rerank("q", candidates[:2])
    except RuntimeError as exc:
        print(f"wrong key: {exc}")
    try:
        ApiReranker("http://127.0.0.1:9", "m", "", timeout=2).rerank("q", candidates[:2])
    except Exception as exc:  # noqa: BLE001
        print(f"server down: {type(exc).__name__}")
    server.shutdown()


main()
