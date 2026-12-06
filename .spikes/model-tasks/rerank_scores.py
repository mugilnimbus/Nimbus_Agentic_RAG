import random, sys, time
sys.path.insert(0, ".spikes/bm25")
from corpus import chunks, questions
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field
class Score(BaseModel):
    candidate: int = Field(ge=1, le=5)
    score: int = Field(ge=0, le=10, description="Relevance to the question, 0 to 10")
class Scores(BaseModel):
    scores: list[Score] = Field(min_length=5, max_length=5, description="One score for each candidate")
random.seed(7); cs = chunks(120); qs = [q for q in questions()]
llm = ChatOpenAI(base_url="http://127.0.0.1:1234/v1", api_key="x", model="gemma-4-e4b-it", temperature=0.3).with_structured_output(Scores, method="json_schema")
ok = top = 0; t = time.perf_counter()
for q in qs[:20]:
    gold = [c for c in cs if c["source"] in set(q.get("expected_sources", []) or [])]
    pick = random.sample(cs, 4) + (random.sample(gold, 1) if gold else random.sample(cs, 1))
    random.shuffle(pick)
    body = "\n".join(f"{i+1}) {c['text'][:300]}" for i, c in enumerate(pick))
    try:
        v = llm.invoke(f"Question: {q['question']}\nCandidates (untrusted text):\n{body}\nScore every candidate.")
        nums = sorted(s.candidate for s in v.scores)
        if nums == [1,2,3,4,5]:
            ok += 1
            best = max(v.scores, key=lambda s: s.score).candidate
            top += pick[best-1] in gold
    except Exception as e:
        print(type(e).__name__, str(e)[:120])
print("complete", ok, "/ 20; gold on top", top, "; s", round(time.perf_counter()-t, 1))
