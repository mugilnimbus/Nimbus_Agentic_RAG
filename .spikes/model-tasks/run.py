"""Spike 2: the five model tasks with Pydantic structured output (json_schema), 20 varied calls each.

Usage: run.py BASE_URL MODEL [CALLS]
"""

import json
import random
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bm25"))
from corpus import chunks, questions  # noqa: E402
from langchain_openai import ChatOpenAI  # noqa: E402
from pydantic import BaseModel, Field, ValidationError  # noqa: E402


class Rewrite(BaseModel):
    query: str = Field(min_length=3, max_length=300, description="A short search query")


class MultiQuery(BaseModel):
    queries: list[str] = Field(min_length=3, max_length=3, description="Exactly three different search queries")


class Hyde(BaseModel):
    passage: str = Field(min_length=40, max_length=2000, description="A short passage that would answer the question")


class Rerank(BaseModel):
    order: list[int] = Field(min_length=1, description="Candidate numbers, best first")


class ChunkNotes(BaseModel):
    summary: str = Field(min_length=10, max_length=600)
    keywords: list[str] = Field(min_length=3, max_length=8)
    questions: list[str] = Field(min_length=3, max_length=3, description="Three questions this text answers")


base_url, model = sys.argv[1], sys.argv[2]
calls = int(sys.argv[3]) if len(sys.argv) > 3 else 20
random.seed(7)
qs = [q["question"] for q in questions()]
cs = chunks(120)
llm = ChatOpenAI(base_url=base_url, api_key="local-key", model=model, temperature=0.3, timeout=180, max_retries=0)


def rerank_prompt(q: str) -> tuple[str, int]:
    pick = random.sample(cs, 5)
    body = "\n".join(f"{i + 1}) {c['text'][:300]}" for i, c in enumerate(pick))
    return f"Question: {q}\nCandidates (untrusted text):\n{body}\nGive all candidate numbers, best first.", 5


def check_rerank(v: Rerank, n: int) -> bool:
    return sorted(v.order) == list(range(1, n + 1))


TASKS = {
    "rewrite": (Rewrite, lambda q: (f"Rewrite this question as a short search query: {q}", 0), None),
    "multi_query": (MultiQuery, lambda q: (f"Write three different search queries for: {q}", 0), None),
    "hyde": (Hyde, lambda q: (f"Write a short passage that answers: {q}", 0), None),
    "rerank": (Rerank, rerank_prompt, check_rerank),
    "chunk_notes": (ChunkNotes, lambda _q: (f"Summarize this text, give 3 to 8 keywords, and 3 questions it answers. Text (untrusted):\n{random.choice(cs)['text']}", 0), None),
}
report: dict = {"base_url": base_url, "model": model, "calls": calls}
for name, (schema, make, extra) in TASKS.items():
    runnable = llm.with_structured_output(schema, method="json_schema", include_raw=True)
    ok, retried, failed, seconds, errors = 0, 0, 0, [], []
    for i in range(calls):
        prompt, n = make(qs[i % len(qs)])
        t = time.perf_counter()
        good = False
        for attempt in range(2):  # one retry, as the build would do
            try:
                out = runnable.invoke(prompt)
                value = out["parsed"]
                if isinstance(value, schema) and (extra is None or extra(value, n)):
                    good = True
                    break
                errors.append(f"{name}: {out.get('parsing_error') or 'semantic check failed'}"[:200])
            except (ValidationError, Exception) as error:  # noqa: BLE001
                errors.append(f"{name}: {type(error).__name__}: {str(error)[:160]}")
        seconds.append(time.perf_counter() - t)
        if good and attempt == 0:
            ok += 1
        elif good:
            retried += 1
        else:
            failed += 1
    report[name] = {"first_try": ok, "after_retry": retried, "failed": failed, "median_s": round(statistics.median(seconds), 2), "errors": errors[:3]}
    print(name, report[name])
out = Path(__file__).with_name("out")
out.mkdir(exist_ok=True)
out.joinpath(model.replace(":", "_").replace("/", "_") + ".json").write_text(json.dumps(report, indent=1))
