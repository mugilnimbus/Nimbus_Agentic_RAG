"""Spike 5: change the embedding size after Clear DBs, with Nimbus's own QdrantProjection.

Uses a throwaway collection. Model A is a real LM Studio model; model B is a second real
model through the same OpenAI-compatible path, or a 384-dimension stand-in when no
second size is installed (the store path is the risk, not the model).

Usage: run.py QDRANT_URL BASE_URL MODEL_A [MODEL_B]
"""

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / ".spikes" / "bm25"))
from corpus import chunks  # noqa: E402
from langchain_openai import OpenAIEmbeddings  # noqa: E402
from storage.metadata import QdrantProjection  # noqa: E402

qdrant_url, base_url, model_a = sys.argv[1:4]
model_b = sys.argv[4] if len(sys.argv) > 4 else None


def real(model: str):
    lc = OpenAIEmbeddings(base_url=base_url, api_key="local-key", model=model, check_embedding_ctx_length=False)
    return lc.embed_query


def stand_in(text: str) -> list[float]:
    digest = hashlib.sha256(text.encode()).digest() * 12
    return [b / 255 - 0.5 for b in digest[:384]]


items = [(f"u{i}", c["text"], {"source": c["source"]}) for i, c in enumerate(chunks(120))]
report: dict = {}
embed = {"fn": real(model_a)}
store = QdrantProjection(qdrant_url, "spike_dimension_change", lambda text: embed["fn"](text))
store.clear()
report["ingest_a"] = {"model": model_a, "upserted": store.upsert(items), "dimension": store.existing_dimension()}
report["search_a_hits"] = len(store.search("Which port does Orchid Relay use?", 3))
embed["fn"] = real(model_b) if model_b else stand_in
try:
    store.upsert(items[:1])
    report["without_clear"] = "no error: WRONG"
except RuntimeError as error:
    report["without_clear"] = f"refused as expected: {str(error)[:120]}"
store.clear()  # what Clear DBs calls for each eval collection
report["ingest_b"] = {"model": model_b or "384-dimension stand-in", "upserted": store.upsert(items), "dimension": store.existing_dimension()}
report["search_b_hits"] = len(store.search("Orchid port", 3))
store.clear()
report["cleaned_up"] = store.status()["status"]
print(json.dumps(report, indent=1))
out = Path(__file__).with_name("out")
out.mkdir(exist_ok=True)
out.joinpath("result.json").write_text(json.dumps(report, indent=1))
