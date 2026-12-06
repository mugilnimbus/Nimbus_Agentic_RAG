"""Spike: Pydantic structured output through langchain-openai, with each method, on any OpenAI-compatible endpoint.

Usage: run.py BASE_URL MODEL [CALLS]
"""

import json
import sys
import time
from pathlib import Path

from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field


class Rewrite(BaseModel):
    query: str = Field(description="The rewritten search query")


class Variants(BaseModel):
    queries: list[str] = Field(description="Three different search queries")


class Ranking(BaseModel):
    order: list[int] = Field(description="Candidate numbers, best first")


TASKS = [
    (Rewrite, "Rewrite this question as a short search query: Which port and health endpoint does Orchid Relay use by default?"),
    (Variants, "Write three different search queries for: How long are Northwind audit logs kept?"),
    (Ranking, "Question: What is the Orchid Relay port? Candidates: 1) Pump torque values. 2) Orchid Relay listens on port 7443. 3) Lunch menu. Give the candidate numbers, best first."),
]
base_url, model = sys.argv[1], sys.argv[2]
calls = int(sys.argv[3]) if len(sys.argv) > 3 else 5
llm = ChatOpenAI(base_url=base_url, api_key="local-key", model=model, temperature=0, timeout=120, max_retries=0)
report: dict = {"base_url": base_url, "model": model, "calls_per_task": calls}
for method in ("json_schema", "json_mode", "function_calling"):
    ok, errors, seconds = 0, [], []
    for schema, prompt in TASKS:
        runnable = llm.with_structured_output(schema, method=method)
        text = prompt if method != "json_mode" else prompt + f" Reply only with JSON matching this schema: {json.dumps(schema.model_json_schema())}"
        for _ in range(calls):
            t = time.perf_counter()
            try:
                value = runnable.invoke(text)
                if isinstance(value, schema):
                    ok += 1
                else:
                    errors.append(f"{schema.__name__}: got {type(value).__name__}")
            except Exception as error:  # noqa: BLE001 - the spike records every failure
                errors.append(f"{schema.__name__}: {type(error).__name__}: {str(error)[:160]}")
            seconds.append(time.perf_counter() - t)
    report[method] = {"valid": ok, "total": calls * len(TASKS), "median_s": round(sorted(seconds)[len(seconds) // 2], 2), "errors": errors[:4]}
    print(method, report[method]["valid"], "/", report[method]["total"], report[method]["median_s"], "s", errors[:2])
name = model.replace(":", "_").replace("/", "_")
Path(__file__).with_name("out").joinpath(f"{name}.json").write_text(json.dumps(report, indent=1))
