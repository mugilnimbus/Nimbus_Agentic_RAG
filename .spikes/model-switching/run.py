"""Spike 4: two chat models and two embedding models in one run; LM Studio loads each on demand.

Usage: run.py BASE_URL CHAT_A CHAT_B EMBED_A EMBED_B
"""

import json
import sys
import time
from pathlib import Path

from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from pydantic import BaseModel


class Answer(BaseModel):
    answer: str


base_url, chat_a, chat_b, embed_a, embed_b = sys.argv[1:6]
steps = [("chat", chat_a), ("embed", embed_a), ("chat", chat_b), ("embed", embed_b), ("chat", chat_a), ("chat", chat_b)]
report = []
for kind, model in steps:
    t = time.perf_counter()
    if kind == "chat":
        llm = ChatOpenAI(base_url=base_url, api_key="local-key", model=model, temperature=0, timeout=600, max_retries=0)
        value = llm.with_structured_output(Answer, method="json_schema").invoke("In one word: what colour is the sky on a clear day?").answer
    else:
        value = str(len(OpenAIEmbeddings(base_url=base_url, api_key="local-key", model=model, check_embedding_ctx_length=False).embed_query("hello"))) + " dims"
    row = {"kind": kind, "model": model, "seconds": round(time.perf_counter() - t, 2), "value": value[:40]}
    report.append(row)
    print(row, flush=True)
out = Path(__file__).with_name("out")
out.mkdir(exist_ok=True)
out.joinpath("result.json").write_text(json.dumps(report, indent=1))
