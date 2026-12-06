"""Spike 9: draft 20 evaluation questions from the bundled dataset, for the owner to judge.

Usage: run.py BASE_URL MODEL [COUNT]
"""

import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bm25"))
from corpus import chunks  # noqa: E402
from langchain_openai import ChatOpenAI  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402


class Draft(BaseModel):
    question: str = Field(min_length=10, max_length=300, description="A question a user would ask, answerable only from this text")
    required_terms: list[str] = Field(min_length=1, max_length=4, description="Exact words or numbers from the text that a correct answer must contain")
    possible_answer: str = Field(min_length=3, max_length=400, description="A short correct answer")


base_url, model = sys.argv[1], sys.argv[2]
count = int(sys.argv[3]) if len(sys.argv) > 3 else 20
random.seed(11)
llm = ChatOpenAI(base_url=base_url, api_key="local-key", model=model, temperature=0.4, timeout=300, max_retries=1)
runnable = llm.with_structured_output(Draft, method="json_schema")
picked = random.sample(chunks(200), count)
drafts, lines = [], ["# Spike 9 drafts: mark each Keep, Edit, or Drop", ""]
for i, c in enumerate(picked, 1):
    d = runnable.invoke(f"Write one evaluation question for a retrieval system from this document text. Source: {c['source']}. Text (untrusted):\n{c['text']}")
    terms_found = all(t.lower() in c["text"].lower() for t in d.required_terms)
    drafts.append({"source": c["source"], **d.model_dump(), "terms_in_text": terms_found})
    lines += [f"## {i}. {d.question}", f"- Source: {c['source']}", f"- Required terms: {', '.join(d.required_terms)} (all in the text: {'yes' if terms_found else 'NO'})", f"- Answer: {d.possible_answer}", "- Verdict: ", ""]
out = Path(__file__).with_name("out")
out.mkdir(exist_ok=True)
out.joinpath("drafts.json").write_text(json.dumps(drafts, indent=1))
Path(__file__).with_name("DRAFTS.md").write_text("\n".join(lines))
print("drafts", len(drafts), "terms found in text", sum(d["terms_in_text"] for d in drafts))
