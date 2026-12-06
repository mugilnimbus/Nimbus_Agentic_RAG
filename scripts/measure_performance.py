"""Measure the running Nimbus stack: chat turn latency, ingestion time, health and page load, and memory.

Runs against the live app and test bench and writes one JSON file of raw numbers to var/perf/.

    uv run python scripts/measure_performance.py chat --label loaded
    uv run python scripts/measure_performance.py search --label before --count 61
    uv run python scripts/measure_performance.py ingest --label before
    uv run python scripts/measure_performance.py pages --label before
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import subprocess
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "var" / "perf"
APP = "http://127.0.0.1:8099"
BENCH = "http://127.0.0.1:8102"


def request(method: str, url: str, payload: dict | None = None, timeout: float = 600) -> tuple[float, bytes]:
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data=data, method=method, headers={"Content-Type": "application/json"})
    started = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as response:
        body = response.read()
    return time.perf_counter() - started, body


def summary(values: list[float]) -> dict:
    ordered = sorted(values)
    p95_index = max(0, round(0.95 * len(ordered) + 0.5) - 1)
    return {
        "count": len(ordered),
        "p50": round(statistics.median(ordered), 4),
        "p95": round(ordered[min(p95_index, len(ordered) - 1)], 4),
        "mean": round(statistics.fmean(ordered), 4),
        "min": round(ordered[0], 4),
        "max": round(ordered[-1], 4),
    }


def questions(count: int) -> list[str]:
    items = json.loads((ROOT / "eval_data" / "questions.json").read_text(encoding="utf-8"))
    return [item["question"] for item in items[:count]]


def measure_chat(count: int) -> dict:
    turns: list[dict] = []
    for question in questions(count):
        # A fresh session per question keeps the history the same for every turn.
        _, body = request("POST", f"{APP}/api/sessions", {"title": "perf"})
        session_id = json.loads(body)["session"]["id"]
        try:
            seconds, body = request("POST", f"{APP}/api/sessions/{session_id}/chat", {"message": question})
        finally:
            # A failed or timed-out turn must not leave a "perf" session in the owner's list.
            request("DELETE", f"{APP}/api/sessions/{session_id}")
        answer = str(json.loads(body).get("message", {}).get("content") or "")
        turns.append({"question": question, "seconds": round(seconds, 3), "answer_chars": len(answer)})
    return {"turns": turns, "seconds": summary([float(turn["seconds"]) for turn in turns])}


def measure_search(count: int) -> dict:
    """Retrieval only through the app's /api/search, one bundled question after another."""
    import urllib.parse

    seconds = [request("GET", f"{APP}/api/search?q={urllib.parse.quote(text)}")[0] for text in questions(count)]
    return {"seconds": summary(seconds)}


def clear_assets() -> int:
    assets = json.loads(request("GET", f"{APP}/api/assets")[1])["assets"]
    for asset in assets:
        request("DELETE", f"{APP}/api/assets/{asset['asset_id']}")
    return len(assets)


def measure_ingest() -> dict:
    """Deletes the app's assets, then ingests the bundled sources, one job per file, as an upload would."""
    cleared = clear_assets()
    sources = sorted((ROOT / "eval_data" / "sources").iterdir())
    started = time.perf_counter()
    job_ids = [json.loads(request("POST", f"{APP}/api/assets", {"path": str(path)})[1])["job_id"] for path in sources]
    pending = set(job_ids)
    statuses: dict[int, str] = {}
    while pending:
        time.sleep(0.5)
        for job_id in list(pending):
            job = json.loads(request("GET", f"{APP}/api/jobs/{job_id}")[1])["job"]
            if job["status"] not in {"queued", "running"}:
                statuses[job_id] = job["status"]
                pending.discard(job_id)
    return {"cleared": cleared, "files": len(sources), "seconds": round(time.perf_counter() - started, 3),
            "statuses": statuses}


APP_START_CALLS = ["/api/system", "/api/jobs?limit=5", "/api/logs?limit=8", "/api/sessions", "/api/settings",
                   "/api/chunking-strategies"]
BENCH_START_CALLS = ["/api/health", "/api/testbench/experiments", "/api/testbench/recipes",
                     "/api/testbench/datasets", "/api/testbench/catalog", "/api/model-connections"]


def page_load(url: str, calls: list[str]) -> float:
    """Seconds to fetch a page, the scripts and stylesheets it links, and its start-up API calls, one after another."""
    seconds, body = request("GET", url)
    for ref in re.findall(r'(?:src|href)="(/[^"]+\.(?:js|css)(?:\?[^"]*)?)"', body.decode("utf-8", "replace")):
        seconds += request("GET", url.rstrip("/") + ref)[0]
    for call in calls:
        seconds += request("GET", url.rstrip("/") + call)[0]
    return seconds


def rss_mb(port: int) -> float | None:
    out = subprocess.run(["lsof", "-t", f"-iTCP:{port}", "-sTCP:LISTEN"], capture_output=True, text=True).stdout.split()
    if not out:
        return None
    status = Path(f"/proc/{out[0]}/status").read_text()
    return round(int(re.search(r"VmRSS:\s+(\d+)", status).group(1)) / 1024, 1)  # type: ignore[union-attr]


def measure_pages(repeats: int) -> dict:
    health = [request("GET", f"{APP}/api/health")[0] for _ in range(repeats)]
    app_page = [page_load(f"{APP}/", APP_START_CALLS) for _ in range(repeats)]
    bench_page = [page_load(f"{BENCH}/", BENCH_START_CALLS) for _ in range(repeats)]
    sessions = [request("GET", f"{APP}/api/sessions")[0] for _ in range(repeats)]
    return {"health": summary(health), "app_page": summary(app_page), "bench_page": summary(bench_page),
            "app_sessions_call": summary(sessions),
            "rss_mb": {"app": rss_mb(8099), "bench": rss_mb(8102)}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=["chat", "search", "ingest", "pages"])
    parser.add_argument("--label", required=True, help="Name of this run, used in the output file name.")
    parser.add_argument("--count", type=int, default=10, help="Chat questions, or page repeats.")
    args = parser.parse_args()
    if args.what == "chat":
        result = measure_chat(args.count)
    elif args.what == "search":
        result = measure_search(args.count)
    elif args.what == "ingest":
        result = measure_ingest()
    else:
        result = measure_pages(args.count)
    result["rss_mb_after"] = {"app": rss_mb(8099), "bench": rss_mb(8102)}
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{args.what}-{args.label}-{time.strftime('%Y%m%d-%H%M%S')}.json"
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "turns"}, indent=2))
    print(f"Saved {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
