"""Destructive live verification for every chunking strategy/database combination."""

from __future__ import annotations

import argparse
import base64
import json
import mimetypes
import sys
import time
import urllib.error
import urllib.request
from itertools import combinations
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
FIXTURES = sorted((ROOT / "tests" / "fixtures" / "chunking").iterdir())
STRATEGIES = [
    "fixed_size", "sentence", "paragraph", "recursive", "semantic", "structure_aware",
    "sliding_window", "parent_child", "agentic", "query_aware", "no_chunking",
]
DATABASE_COMBINATIONS = [
    list(values)
    for size in range(1, 4)
    for values in combinations(["vector", "graph", "sql"], size)
]


def request(base_url: str, method: str, path: str, payload: dict | None = None) -> dict:
    body = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(
        base_url.rstrip("/") + path, data=body, method=method,
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=240) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"{method} {path} failed: HTTP {exc.code}: {detail}") from exc


def wait_job(base_url: str, job_id: int, timeout_seconds: int = 600) -> dict:
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        job = request(base_url, "GET", f"/api/jobs/{job_id}")["job"]
        if job["status"] in {"complete", "failed"}:
            if job["status"] == "failed":
                raise RuntimeError(f"Job {job_id} failed: {job.get('error')}")
            return job
        time.sleep(0.25)
    raise TimeoutError(f"Job {job_id} did not complete within {timeout_seconds} seconds")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--reset", action="store_true", help="Clear every live Nimbus store before running.")
    args = parser.parse_args()
    if len(FIXTURES) < 7:
        raise RuntimeError("The matrix requires at least seven varied fixture datasets.")
    if args.reset:
        request(args.base_url, "POST", "/api/reset", {"confirm": True})
        print("Reset complete", flush=True)

    expected_units = 0
    expected_details = {"vector": 0, "graph": 0, "sql": 0}
    results: list[dict] = []
    total = len(STRATEGIES) * len(DATABASE_COMBINATIONS)
    for index, (strategy, databases) in enumerate(
        ((strategy, databases) for strategy in STRATEGIES for databases in DATABASE_COMBINATIONS), 1
    ):
        fixture = FIXTURES[(index - 1) % len(FIXTURES)]
        raw = fixture.read_bytes()
        marker = f"\n\nMatrix marker: strategy={strategy}; databases={','.join(databases)}; case={index}.\n".encode()
        source_name = fixture.name
        payload = {
            "chunking_strategy": strategy,
            "databases": databases,
            "query_patterns": ["How is this configured?", "What happened and why?"] if strategy == "query_aware" else [],
            "name": f"Matrix {index:02d} · {strategy} · {'+'.join(databases)} · {fixture.stem}",
            "source_name": source_name,
            "mime_type": mimetypes.guess_type(source_name)[0] or "text/plain",
            "file_type": "text",
            "file_data": base64.b64encode(raw + marker).decode("ascii"),
        }
        queued = request(args.base_url, "POST", "/api/assets", payload)
        job = wait_job(args.base_url, int(queued["job_id"]))
        result = job["result"]
        manifest = request(args.base_url, "GET", f"/api/assets/{result['asset_id']}/manifest")
        units = manifest.get("units") or []
        if manifest.get("chunking_strategy") != strategy or sorted(manifest.get("databases") or []) != sorted(databases):
            raise AssertionError(f"Case {index} manifest contract mismatch")
        for unit in units:
            refs = sorted((unit.get("store_refs") or {}).keys())
            if refs != sorted(databases):
                raise AssertionError(f"Case {index} store refs {refs} != {databases}")
            if unit.get("chunking_strategy") != strategy:
                raise AssertionError(f"Case {index} unit strategy mismatch")
        expected_units += len(units)
        for database in databases:
            expected_details[database] += len(units)
        results.append({
            "case": index, "strategy": strategy, "databases": databases,
            "fixture": fixture.name, "asset_id": result["asset_id"], "units": len(units),
        })
        print(f"[{index:02d}/{total}] {strategy:16} {'+'.join(databases):16} {len(units):3d} chunks", flush=True)

    sys.path.insert(0, str(ROOT / "src"))
    from config.environment import load_env_file
    load_env_file(ROOT / ".env")
    from storage.connections import DataServices

    services = DataServices()
    with services.pg() as connection:
        asset_count = int(connection.execute("SELECT count(*) AS count FROM nimbus_assets").fetchone()["count"])
        sql_metadata = int(connection.execute("SELECT count(*) AS count FROM nimbus_units").fetchone()["count"])
        sql_details = int(connection.execute("SELECT count(*) AS count FROM nimbus_detail_chunks").fetchone()["count"])
    with services.neo4j_session() as session:
        graph_metadata = int(session.run("MATCH (n:MetadataUnit) RETURN count(n) AS count").single()["count"])
        graph_details = int(session.run("MATCH (n:DetailUnit) RETURN count(n) AS count").single()["count"])
    health = request(args.base_url, "GET", "/api/health")
    vector_metadata = int(health["metadata"]["vector"]["points_count"])
    vector_details = int(health["metadata"]["detail_vector"]["points_count"])
    objects = [item.object_name for item in services.minio().list_objects(services.minio_bucket, recursive=True)]
    originals = sum(name.startswith("originals/") for name in objects)
    manifests = sum(name.startswith("metadata/") and name.endswith("/manifest.json") for name in objects)
    observed = {
        "assets": asset_count,
        "metadata": {"vector": vector_metadata, "graph": graph_metadata, "sql": sql_metadata},
        "details": {"vector": vector_details, "graph": graph_details, "sql": sql_details},
        "minio": {"originals": originals, "manifests": manifests},
    }
    expected = {
        "assets": total,
        "metadata": {"vector": expected_units, "graph": expected_units, "sql": expected_units},
        "details": expected_details,
        "minio": {"originals": total, "manifests": total},
    }
    if observed != expected:
        raise AssertionError(f"Live store totals differ. Expected {expected}; observed {observed}")
    report = {
        "status": "passed", "cases": total, "strategies": len(STRATEGIES),
        "database_combinations": len(DATABASE_COMBINATIONS), "fixtures": [path.name for path in FIXTURES],
        "expected": expected, "observed": observed, "results": results,
    }
    report_path = ROOT / "data" / "chunking-matrix-report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({key: report[key] for key in ("status", "cases", "fixtures", "observed")}, indent=2), flush=True)
    print(f"Report: {report_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
