"""Run one test bench experiment from saved recipe names and print its comparison table.

The experiment runs in the evaluation plane: every ingestion recipe starts from cleared
evaluation indexes, then every retrieval recipe runs over every question. The table is
also written to var/reports/. The main data plane is never touched.

Example:
    uv run --locked python scripts/run_experiment.py --ingestion "Structure + EmbeddingGemma" \
        --retrieval "R1 hybrid RRF" "R2 + BM25 + FlashRank"

A sweep saves one recipe for each combination of a base recipe and compares them. Give the base
recipe with --sweep-base and the recipes of the other side with --ingestion or --retrieval:
    uv run --locked python scripts/run_experiment.py --sweep-base "R1 hybrid RRF" \
        --vary context.top_k=4,6,8 --vary rerankers.0.candidate_pool=8,12 --ingestion "Structure + EmbeddingGemma"
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from config import load_env_file  # noqa: E402

TERMINAL = {"complete", "failed"}


class BenchApi:
    """A small JSON client for the test bench service."""

    def __init__(self, base_url: str, timeout: int = 120) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def json(self, method: str, path: str, payload: dict | None = None) -> dict:
        body = json.dumps(payload).encode("utf-8") if payload is not None else None
        request = urllib.request.Request(self.base_url + path, data=body, method=method, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            raise SystemExit(f"{method} {path} failed: HTTP {exc.code}: {exc.read().decode('utf-8', errors='replace')}") from exc
        except urllib.error.URLError as exc:
            raise SystemExit(f"Cannot reach the test bench at {self.base_url}: {exc.reason}") from exc


def default_base_url() -> str:
    """Read BENCH_HOST and BENCH_PORT from the environment or .env."""
    load_env_file(ROOT / ".env")
    host = os.environ.get("BENCH_HOST") or "127.0.0.1"
    return f"http://{'127.0.0.1' if host in {'0.0.0.0', '::'} else host}:{os.environ.get('BENCH_PORT') or '8102'}"


def recipe_ids(recipes: list[dict], kind: str, names: list[str]) -> list[str]:
    by_name = {recipe["name"]: recipe["id"] for recipe in recipes if recipe["kind"] == kind}
    missing = [name for name in names if name not in by_name]
    if missing:
        raise SystemExit(f"No {kind} recipe is named: {', '.join(missing)}. Saved: {', '.join(sorted(by_name)) or 'none'}.")
    return [by_name[name] for name in names]


def markdown(report: dict) -> str:
    keys = report.get("metrics") or []
    header = ["Ingestion", "Retrieval", *keys, "MRR 95% CI", "p95 latency (s)", "MRR spread"]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for row in report.get("rows") or []:
        values = [row["ingestion_name"], row["retrieval_name"]]
        values += [f"{row[key]:.3f}" if isinstance(row.get(key), (int, float)) else "—" for key in keys]
        interval = (row.get("ci") or {}).get("mrr")
        values.append(f"{interval[0]:.3f}–{interval[1]:.3f}" if interval else "—")
        values += [f"{row['p95_latency_ms'] / 1000:.2f}", f"{row['mrr_spread']:.3f}"]
        lines.append("| " + " | ".join(values) + " |")
    if report.get("clear_winner") is False and len(report.get("rows") or []) > 1:
        lines += ["", "No clear winner"]
    return "\n".join(lines)


_INTEGER = re.compile(r"^[+-]?\d+$")


def _sweep_value(text: str) -> object:
    """A whole number, a finite float (1e3 works), or else the text itself."""
    if _INTEGER.match(text):
        return int(text)
    try:
        number = float(text)
    except ValueError:
        return text
    return number if math.isfinite(number) else text


def parse_vary(text: str) -> dict:
    """One --vary value, "stage.param=v1,v2" or "rerankers.0.param=v1,v2", as a sweep axis. Raises ArgumentTypeError."""
    target, separator, raw = text.partition("=")
    parts = target.split(".")
    values = [item.strip() for item in raw.split(",")]
    if not separator or len(parts) not in (2, 3) or not all(parts) or not all(values):
        raise argparse.ArgumentTypeError(f'write --vary as stage.param=v1,v2 or rerankers.0.param=v1,v2, not "{text}".')
    axis: dict = {"stage": parts[0], "param": parts[-1], "values": [_sweep_value(item) for item in values]}
    if len(parts) == 3:
        if not parts[1].isdecimal():
            raise argparse.ArgumentTypeError(f'the reranker index in "{text}" must be a whole number.')
        axis["index"] = int(parts[1])
    return axis


GATE_FILE = ROOT / "bench" / "retrieval-gate.json"
GATE_KEYS = ("dataset", "margin", "ingestion", "retrieval", "baseline")
GATE_METRICS = ("mrr", "hit_rate")


class GateParser(argparse.ArgumentParser):
    """An argument parser whose parse_args also checks which options belong together."""

    def parse_args(self, args=None, namespace=None):  # type: ignore[no-untyped-def, override]
        parsed = super().parse_args(args, namespace)
        if parsed.update_baseline and not parsed.gate:
            self.error("--update-baseline needs --gate.")
        if parsed.vary and not parsed.sweep_base:
            self.error("--vary needs --sweep-base.")
        if parsed.sweep_base and not parsed.vary:
            self.error("--sweep-base needs at least one --vary.")
        if parsed.sweep_base and parsed.gate:
            self.error("--sweep-base cannot be used with --gate.")
        if parsed.sweep_base:
            if bool(parsed.ingestion) == bool(parsed.retrieval):
                self.error("--sweep-base needs the recipes of the other side: give --retrieval for an ingestion base, or --ingestion for a retrieval base.")
        elif parsed.gate:
            extra = [flag for flag, value in (("--ingestion", parsed.ingestion), ("--retrieval", parsed.retrieval), ("--dataset", parsed.dataset),
                                              ("--repeats", parsed.repeats), ("--with-answers", parsed.with_answers)) if value]
            if extra:
                self.error(f"--gate takes its recipes and dataset from the gate file; remove {', '.join(extra)}.")
        elif not (parsed.ingestion and parsed.retrieval):
            self.error("give --gate, or both --ingestion and --retrieval.")
        if parsed.dataset is None:
            parsed.dataset = "bundled"
        return parsed


def build_parser() -> argparse.ArgumentParser:
    parser = GateParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base-url", default=None, help="Test bench address. The default reads BENCH_HOST and BENCH_PORT from .env.")
    parser.add_argument("--dataset", default=None, help="Dataset id. The default is the bundled Nimbus dataset.")
    parser.add_argument("--ingestion", nargs="+", help="Names of saved ingestion recipes.")
    parser.add_argument("--retrieval", nargs="+", help="Names of saved retrieval recipes.")
    parser.add_argument("--with-answers", action="store_true", help="Generate and score answers.")
    parser.add_argument("--repeats", type=int, default=None, choices=range(1, 6), metavar="1-5",
                        help="Runs of each question. The default is 3 when a recipe uses a model, else 1.")
    parser.add_argument("--timeout", type=int, default=7200, help="Seconds to wait for the experiment.")
    parser.add_argument("--sweep-base", help="Name of a saved recipe to sweep. Needs --vary and the recipes of the other side.")
    parser.add_argument("--vary", action="append", type=parse_vary, metavar="STAGE.PARAM=V1,V2",
                        help="A parameter and its values. Repeat for up to 3 parameters.")
    parser.add_argument("--gate", action="store_true", help="Run the retrieval regression gate from bench/retrieval-gate.json.")
    parser.add_argument("--update-baseline", action="store_true", help="With --gate: store the measured MRR and hit rate as the new baseline.")
    return parser


def gate_verdict(row: dict, baseline: dict, margin: float) -> tuple[bool, list[str]]:
    """Compare one report row with the baseline. A metric fails when it is below baseline minus margin."""
    lines: list[str] = []
    for metric in GATE_METRICS:
        value = row.get(metric)
        if not isinstance(value, (int, float)):
            lines.append(f"FAIL {metric}: the report row has no value.")
            continue
        minimum = round(baseline[metric] - margin, 6)
        if value < minimum:
            lines.append(f"FAIL {metric}: {value:.4f} is below the allowed minimum {minimum:.4f} (baseline {baseline[metric]}, margin {margin}).")
        else:
            lines.append(f"ok   {metric}: {value:.4f} (baseline {baseline[metric]}, minimum {minimum:.4f}).")
    return not any(line.startswith("FAIL") for line in lines), lines


def ensure_gate_recipes(api: BenchApi, gate: dict) -> tuple[str, str]:
    """Create or update the two gate recipes so their saved stages equal the gate file."""
    saved = api.json("GET", "/api/testbench/recipes")["recipes"]
    ids = []
    for kind in ("ingestion", "retrieval"):
        wanted = gate[kind]
        found = next((recipe for recipe in saved if recipe["kind"] == kind and recipe["name"] == wanted["name"]), None)
        if found is None:
            found = api.json("POST", "/api/testbench/recipes", {"kind": kind, "name": wanted["name"], "stages": wanted["stages"]})["recipe"]
        elif found["stages"] != wanted["stages"]:
            found = api.json("PUT", f"/api/testbench/recipes/{found['id']}", {"kind": kind, "name": wanted["name"], "stages": wanted["stages"]})["recipe"]
        ids.append(found["id"])
    return ids[0], ids[1]


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def load_gate(path: Path) -> dict:
    gate = json.loads(path.read_text(encoding="utf-8"))
    for key in GATE_KEYS:
        if key not in gate:
            raise ValueError(f"The gate file {path} has no \"{key}\".")
    for metric in GATE_METRICS:
        if not _is_number((gate["baseline"] or {}).get(metric)):
            raise ValueError(f"The gate file {path} needs a number for baseline.{metric}.")
    return gate


def write_baseline(path: Path, gate: dict, row: dict) -> dict:
    missing = [metric for metric in GATE_METRICS if not _is_number(row.get(metric))]
    if missing:
        raise ValueError(f"The report row has no number for {', '.join(missing)}.")
    stored = {**gate, "baseline": {metric: round(row[metric], 4) for metric in GATE_METRICS}}
    path.write_text(json.dumps(stored, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
    return stored


def wait_for_experiment(api: BenchApi, experiment_id: str, timeout: int) -> dict | None:
    """Poll until the experiment ends. Returns None when the timeout passes first."""
    deadline = time.monotonic() + timeout
    while True:
        experiment = api.json("GET", f"/api/testbench/experiments/{experiment_id}")["experiment"]
        progress = experiment.get("progress") or {}
        print(f"  {experiment['status']}: {progress.get('done', 0)}/{progress.get('total', '?')} {progress.get('stage', '')}", flush=True)
        if experiment["status"] in TERMINAL:
            return experiment
        if time.monotonic() > deadline:
            return None
        time.sleep(10)


def run_gate(api: BenchApi, gate_path: Path, update: bool, timeout: int = 7200) -> int:
    """Exit codes: 0 pass, 1 regression, 2 the gate could not run."""
    try:
        return _run_gate(api, gate_path, update, timeout)
    except (SystemExit, ValueError, OSError, KeyError) as exc:
        print(f"The gate could not run: {exc}")
        return 2


def _run_gate(api: BenchApi, gate_path: Path, update: bool, timeout: int) -> int:
    gate = load_gate(gate_path)
    ingestion_id, retrieval_id = ensure_gate_recipes(api, gate)
    started = api.json("POST", "/api/testbench/experiments", {
        "dataset_id": gate["dataset"],
        "ingestion_recipes": [ingestion_id],
        "retrieval_recipes": [retrieval_id],
        "with_answers": False,
        "repeats": 1,
    })["experiment"]
    print(f"Started {started['id']}", flush=True)
    experiment = wait_for_experiment(api, started["id"], timeout)
    if experiment is None:
        print("The experiment is still running. Open Dashboard -> Experiments to follow it.")
        return 2
    if experiment["status"] == "failed":
        print(f"The experiment failed: {experiment.get('error', 'no error given')}")
        return 2
    report = experiment["report"]
    table = markdown(report)
    out = ROOT / "var" / "reports" / f"{experiment['id']}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(table + "\n", encoding="utf-8")
    print(table)
    rows = report.get("rows") or []
    if not rows:
        print("The report has no rows.")
        return 2
    row = rows[0]
    if update:
        stored = write_baseline(gate_path, gate, row)
        print(f"\nBaseline written to {gate_path}: {stored['baseline']}")
        return 0
    ok, lines = gate_verdict(row, gate["baseline"], gate["margin"])
    print()
    print("\n".join(lines))
    print("Gate passed." if ok else "Gate failed.")
    return 0 if ok else 1


def sweep_recipe_ids(api: BenchApi, recipes: list[dict], args: argparse.Namespace) -> tuple[list[str], list[str]]:
    """Save the sweep recipes and return the (ingestion ids, retrieval ids) of the experiment."""
    base_kind = "ingestion" if args.retrieval else "retrieval"
    (base_id,) = recipe_ids(recipes, base_kind, [args.sweep_base])
    other = recipe_ids(recipes, "retrieval", args.retrieval) if base_kind == "ingestion" else recipe_ids(recipes, "ingestion", args.ingestion)
    swept = api.json("POST", "/api/testbench/sweeps", {"base_recipe": base_id, "axes": args.vary})
    print(f"Saved {len(swept['recipes'])} {base_kind} recipes:", ", ".join(f"{item['name']} ({item['label']})" for item in swept["recipes"]), flush=True)
    sweep_ids = [item["id"] for item in swept["recipes"]]
    return (sweep_ids, other) if base_kind == "ingestion" else (other, sweep_ids)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    api = BenchApi(args.base_url or default_base_url())
    if args.gate:
        return run_gate(api, GATE_FILE, args.update_baseline, args.timeout)
    recipes = api.json("GET", "/api/testbench/recipes")["recipes"]
    if args.sweep_base:
        ingestion_ids, retrieval_ids = sweep_recipe_ids(api, recipes, args)
    else:
        ingestion_ids, retrieval_ids = recipe_ids(recipes, "ingestion", args.ingestion), recipe_ids(recipes, "retrieval", args.retrieval)
    request = {"dataset_id": args.dataset, "ingestion_recipes": ingestion_ids, "retrieval_recipes": retrieval_ids, "with_answers": args.with_answers}
    if args.repeats is not None:
        request["repeats"] = args.repeats
    started = api.json("POST", "/api/testbench/experiments", request)["experiment"]
    print(f"Started {started['id']}", flush=True)
    experiment = wait_for_experiment(api, started["id"], args.timeout)
    if experiment is None:
        print("The experiment is still running. Open Dashboard -> Experiments to follow it.")
        return 2
    if experiment["status"] == "failed":
        print(f"The experiment failed: {experiment.get('error', 'no error given')}")
        return 1
    table = markdown(experiment["report"])
    out = ROOT / "var" / "reports" / f"{experiment['id']}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(table + "\n", encoding="utf-8")
    print(table)
    print(f"\nWritten to {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
