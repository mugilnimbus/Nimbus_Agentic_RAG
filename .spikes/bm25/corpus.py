"""Load the bundled dataset as word-window chunks, for the BM25 and FlashRank spikes."""

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "eval_data"
TEXT = {".txt", ".md", ".json", ".csv", ".py", ".sql", ".yaml", ".yml", ".html", ".xml", ".log", ".ts", ".js", ".jsonl"}


def chunks(words_per_chunk: int = 120) -> list[dict]:
    manifest = json.loads((ROOT / "manifest.json").read_text(encoding="utf-8"))
    out = []
    for source in manifest["sources"]:
        path = ROOT / source["path"]
        if path.suffix.lower() not in TEXT:
            continue
        words = path.read_text(encoding="utf-8", errors="replace").split()
        for start in range(0, max(1, len(words)), words_per_chunk):
            out.append({"source": source["name"], "text": " ".join(words[start:start + words_per_chunk])})
    return out


def questions() -> list[dict]:
    return json.loads((ROOT / "questions.json").read_text(encoding="utf-8"))


def tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9_./-]+", text.lower())
