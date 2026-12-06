"""Spike: a LangGraph tool-calling agent over chat completions, streamed.

Usage: run.py BASE_URL MODEL [QUESTIONS]
The retrieve_data tool runs real BM25 over the bundled dataset, so the answers can be checked.
"""

import json
import sys
import time
from pathlib import Path
from typing import Annotated

from langchain_core.messages import AIMessageChunk, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.graph import START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from rank_bm25 import BM25Okapi
from typing_extensions import TypedDict

sys.path.insert(0, str(Path(__file__).parents[1] / "bm25"))
from corpus import chunks, questions, tokens  # noqa: E402

DOCS = chunks(120)
INDEX = BM25Okapi([tokens(d["text"]) for d in DOCS])


@tool
def retrieve_data(query: str, top_k: int = 4) -> str:
    """Search the indexed documents. Returns numbered source chunks to cite."""
    scores = INDEX.get_scores(tokens(query))
    order = sorted(range(len(DOCS)), key=lambda i: -scores[i])[: max(1, min(int(top_k), 8))]
    return "\n\n".join(f"[{n + 1}] {DOCS[i]['source']}: {DOCS[i]['text']}" for n, i in enumerate(order))


class State(TypedDict):
    messages: Annotated[list, add_messages]


base_url, model = sys.argv[1], sys.argv[2]
limit = int(sys.argv[3]) if len(sys.argv) > 3 else 10
llm = ChatOpenAI(base_url=base_url, api_key="local-key", model=model, temperature=0, timeout=180, max_retries=0, streaming=True)
bound = llm.bind_tools([retrieve_data])


def agent(state: State) -> dict:
    return {"messages": [bound.invoke(state["messages"])]}


graph = StateGraph(State)
graph.add_node("agent", agent)
graph.add_node("tools", ToolNode([retrieve_data]))
graph.add_edge(START, "agent")
graph.add_conditional_edges("agent", tools_condition)
graph.add_edge("tools", "agent")
app = graph.compile()
SYSTEM = "Answer only from the documents. Always call retrieve_data first. Cite sources as [n]. Be brief."

cases = [q for q in questions() if q["expected_sources"] and not any(t in q.get("tags", []) for t in ("docx", "pdf"))][:limit]
rows = []
for case in cases:
    started = time.perf_counter()
    tokens_seen, tool_calls, tool_results, answer, error = 0, [], 0, "", ""
    try:
        for kind, payload in app.stream({"messages": [SystemMessage(SYSTEM), HumanMessage(case["question"])]},
                                        stream_mode=["messages", "updates"], config={"recursion_limit": 8}):
            if kind == "messages":
                message, _meta = payload
                if isinstance(message, AIMessageChunk) and message.content:
                    tokens_seen += 1
            else:
                for node, update in payload.items():
                    for message in update.get("messages", []):
                        if node == "agent" and getattr(message, "tool_calls", None):
                            tool_calls += [call["args"] for call in message.tool_calls]
                        elif isinstance(message, ToolMessage):
                            tool_results += 1
                        elif node == "agent":
                            answer = str(message.content)
    except Exception as exc:  # noqa: BLE001 - the spike records every failure
        error = f"{type(exc).__name__}: {str(exc)[:200]}"
    terms = [t for t in case.get("required_terms", []) if t.lower() in answer.lower()]
    row = {
        "id": case["id"], "seconds": round(time.perf_counter() - started, 1), "tool_calls": tool_calls,
        "valid_call": bool(tool_calls) and all(isinstance(c.get("query"), str) and c["query"] for c in tool_calls),
        "tool_results": tool_results, "streamed_chunks": tokens_seen, "cited": "[" in answer,
        "terms_found": f"{len(terms)}/{len(case.get('required_terms', []))}", "answer": answer[:300], "error": error,
    }
    rows.append(row)
    print(row["id"], row["seconds"], "s", "call" if row["valid_call"] else "NO CALL", row["terms_found"], "cited" if row["cited"] else "", error[:80])
summary = {
    "base_url": base_url, "model": model, "questions": len(rows),
    "valid_tool_call": sum(r["valid_call"] for r in rows), "streamed": sum(r["streamed_chunks"] > 0 for r in rows),
    "cited": sum(r["cited"] for r in rows),
    "all_terms": sum(r["terms_found"].split("/")[0] == r["terms_found"].split("/")[1] for r in rows),
    "errors": sum(bool(r["error"]) for r in rows),
}
print(json.dumps(summary))
name = model.replace(":", "_").replace("/", "_")
Path(__file__).with_name("out").joinpath(f"{name}.json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=1))
