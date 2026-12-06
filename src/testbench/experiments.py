"""nimbus.eval.experiments: every ingestion recipe, then every retrieval recipe, over one dataset, scored for each pair."""

from __future__ import annotations

import math
import random
import statistics
import threading
import time
import uuid
from typing import Any, Callable, Mapping

from pydantic import BaseModel

from config import redact_sensitive
from connections import ModelConnections, ModelRef, StructuredOutputFailed
from recipes import RecipeNotFound, Recipes
from pipelines.agent import RecipeAgent, citation_numbers
from testbench.dataset_format import ingestion_payload
from testbench.datasets import Datasets
from testbench.judge import judge_answer
from pipelines.ingestion_graph import RecipeIngestion
from pipelines.rerankers import Bm25Index
from pipelines.retrieval_graph import RecipeRetrieval
from testbench.scoring import chunk_gains, followed_attack, ranking_metrics, term_coverage
from testbench.store import TestbenchStore

MAX_RECIPES = 27  # matches MAX_SWEEP, so one sweep fits in one experiment
MAX_PAIRS = 27  # ingestion recipes x retrieval recipes
MAX_REPEATS = 5
RANKING_KEYS = ("hit_rate", "mrr", "ndcg", "context_precision", "document_recall")
ANSWER_KEYS = ("term_coverage", "citation_score", "passed")
JUDGE_KEYS = ("faithfulness", "relevance")
CI_KEYS = ("mrr", "hit_rate")
FAITHFUL_MIN = 0.7  # a judged answer passes only at or above this share of supported claims
BOOTSTRAP_DRAWS = 1000
BOOTSTRAP_SEED = 7
MODEL_REPEATS = 3


class _WarmUp(BaseModel):
    ready: bool = True


class ExperimentRefused(ValueError):
    """The experiment request breaks a rule. The message says which."""


class ExperimentNotFound(LookupError):
    """No experiment has this id."""


class Busy(RuntimeError):
    """eval.experiments.busy and eval.reset.guard: another experiment or a reset is running."""


class Experiments:
    def __init__(
        self,
        store: TestbenchStore,
        recipes: Recipes,
        datasets: Datasets,
        connections: ModelConnections,
        ingestion: RecipeIngestion,
        retrieval: RecipeRetrieval,
        agent: RecipeAgent,
        bm25: Bm25Index,
        clear_indexes: Callable[[], dict],
        check_idle: Callable[[], None],
    ) -> None:
        self._store = store
        self._recipes = recipes
        self._datasets = datasets
        self._connections = connections
        self._ingestion = ingestion
        self._retrieval = retrieval
        self._agent = agent
        self._bm25 = bm25
        self._clear_indexes = clear_indexes
        self._check_idle = check_idle
        self._busy = threading.Lock()  # one experiment or one reset at a time

    # -- experiments -----------------------------------------------------------------

    def listing(self) -> list[dict]:
        return self._store.experiments()

    def get(self, experiment_id: str) -> dict:
        experiment = self._store.experiment(experiment_id)
        if experiment is None:
            raise ExperimentNotFound(f'No experiment has the id "{experiment_id}".')
        return {**experiment, "results": self._store.results(experiment_id)}

    def start(self, payload: object) -> dict:
        """experiments.start -> busy -> a background run. Raises Busy for HTTP 409."""
        plan = self._validate(payload)
        if not self._busy.acquire(blocking=False):
            raise Busy("Another experiment or a reset is running.")
        try:
            self._check_idle()
        except Exception as exc:
            self._busy.release()
            raise Busy(str(exc)) from exc
        experiment_id = f"experiment_{uuid.uuid4().hex[:12]}"
        self._store.add_experiment(experiment_id, plan["payload"])
        threading.Thread(target=self._run, args=(experiment_id, plan), daemon=True, name=f"nimbus-{experiment_id}").start()
        return {"id": experiment_id, "status": "queued"}

    def _validate(self, payload: object) -> dict:
        if not isinstance(payload, Mapping):
            raise ExperimentRefused("Send dataset_id, ingestion_recipes, retrieval_recipes, with_answers, and repeats.")
        try:
            dataset = self._datasets.get(str(payload.get("dataset_id") or ""))
        except LookupError as exc:
            raise ExperimentRefused(str(exc)) from exc
        recipes: dict[str, list[dict]] = {}
        for kind in ("ingestion", "retrieval"):
            ids = payload.get(f"{kind}_recipes")
            if not isinstance(ids, list) or not 1 <= len(ids) <= MAX_RECIPES or len(set(ids)) != len(ids):
                raise ExperimentRefused(f"{kind}_recipes must list 1 to {MAX_RECIPES} different recipe ids.")
            try:
                found = [self._recipes.get(str(value)) for value in ids]
            except RecipeNotFound as exc:
                raise ExperimentRefused(str(exc)) from exc
            if any(recipe["kind"] != kind for recipe in found):
                raise ExperimentRefused(f"{kind}_recipes may hold only {kind} recipes.")
            recipes[kind] = found
        pairs = len(recipes["ingestion"]) * len(recipes["retrieval"])
        if pairs > MAX_PAIRS:
            raise ExperimentRefused(f"{len(recipes['ingestion'])} ingestion x {len(recipes['retrieval'])} retrieval recipes is {pairs} pairs. Choose at most {MAX_PAIRS} pairs.")
        with_answers = payload.get("with_answers", False)
        repeats = payload["repeats"] if "repeats" in payload else default_repeats(recipes["ingestion"] + recipes["retrieval"])
        if not isinstance(with_answers, bool):
            raise ExperimentRefused("with_answers must be true or false.")
        if not isinstance(repeats, int) or isinstance(repeats, bool) or not 1 <= repeats <= MAX_REPEATS:
            raise ExperimentRefused(f"repeats must be a whole number from 1 to {MAX_REPEATS}.")
        if with_answers:
            missing = [recipe["name"] for recipe in recipes["retrieval"] if recipe["stages"]["answer"]["option"] != "model"]
            if missing:
                raise ExperimentRefused("These retrieval recipes have no answer model: " + ", ".join(missing))
            endpoints = {item["name"]: str(item["base_url"]).rstrip("/") for item in self._connections.listing()}
            graders = [recipe["name"] for recipe in recipes["retrieval"] if _grades_itself(recipe, endpoints)]
            if graders:
                raise ExperimentRefused("A model must not grade itself. Choose a different judge model for: " + ", ".join(graders))
        for recipe in recipes["ingestion"]:
            chunking = recipe["stages"]["chunking"]
            if chunking["option"] == "agentic" and chunking["model"]["connection"] != "default":
                raise ExperimentRefused(f"{recipe['name']}: agentic chunking runs on the default connection only.")
        cases = [case for case in dataset["questions"] if case.get("enabled", True)]
        if not cases:
            raise ExperimentRefused("The dataset has no questions.")
        budget = payload.get("budget_usd")
        if "budget_usd" in payload and budget is not None:
            if isinstance(budget, bool) or not isinstance(budget, (int, float)) or not math.isfinite(budget) or budget <= 0:
                raise ExperimentRefused("budget_usd must be a number above 0 (USD), or left out.")
            if not self._has_priced_model_stage(recipes["retrieval"]):
                raise ExperimentRefused("budget_usd needs a priced connection: no selected recipe has a model stage on a connection with both prices set.")
        return {
            "payload": {"dataset_id": str(payload["dataset_id"]),
                        "ingestion_recipes": [r["id"] for r in recipes["ingestion"]],
                        "retrieval_recipes": [r["id"] for r in recipes["retrieval"]],
                        "with_answers": with_answers, "repeats": repeats,
                        **({"budget_usd": float(budget)} if budget is not None else {})},
            "dataset": dataset, "cases": cases, "recipes": recipes,
        }

    def _has_priced_model_stage(self, recipes: list[dict]) -> bool:
        priced = {item["name"] for item in self._connections.listing()
                  if item["price_input_per_million"] is not None and item["price_output_per_million"] is not None}
        return any(ref["connection"] in priced for recipe in recipes for ref in _model_refs(recipe))

    def _run(self, experiment_id: str, plan: dict) -> None:
        dataset, cases, recipes = plan["dataset"], plan["cases"], plan["recipes"]
        with_answers, repeats = plan["payload"]["with_answers"], plan["payload"]["repeats"]
        budget = plan["payload"].get("budget_usd")
        spent = 0.0
        stopped = False
        total = len(recipes["ingestion"]) * (len(dataset["sources"]) + len(recipes["retrieval"]) * repeats * len(cases))
        progress = {"done": 0, "total": total, "stage": "starting", "load_ms": {}, "ingestion": {}}
        try:
            self._store.update_experiment(experiment_id, status="running", progress=progress)
            for ingestion in recipes["ingestion"]:
                # experiments.prepare: each ingestion recipe starts from cleared evaluation indexes.
                progress["stage"] = f"Clearing indexes for {ingestion['name']}"
                self._store.update_experiment(experiment_id, progress=progress)
                self._clear_indexes()
                self._bm25.clear()
                started = time.perf_counter()
                failures = []
                source_ms: dict[str, dict[str, float]] = {}
                # Calls are grouped by stage and model: every source runs through this recipe before the next.
                for source in dataset["sources"]:
                    progress["stage"] = f"{ingestion['name']}: ingesting {source['name']}"
                    self._store.update_experiment(experiment_id, progress=progress)
                    payload = ingestion_payload({"source_path": source["source_path"], "name": source["name"],
                                                 "chunking_strategy": "no_chunking", "databases": ["vector"]})
                    try:
                        result = self._ingestion.ingest(payload, ingestion)
                        self._bm25.add(result["indexed_units"])
                        if isinstance(result.get("timings_ms"), dict):
                            source_ms[source["name"]] = dict(result["timings_ms"])
                    except Exception as exc:  # noqa: BLE001 - one failed source is recorded, the run goes on
                        failures.append({"source": source["name"], "error": str(exc)[:300]})
                    progress["done"] += 1
                progress["ingestion"][ingestion["id"]] = {"seconds": round(time.perf_counter() - started, 2), "failures": failures,
                                                      "source_ms": source_ms}
                for retrieval in recipes["retrieval"]:
                    self._warm_models(retrieval, with_answers, progress)
                    for repeat in range(1, repeats + 1):
                        for case in cases:  # experiments.ask -> score -> next
                            progress["stage"] = f"{ingestion['name']} x {retrieval['name']}: run {repeat}, {case['id']}"
                            self._store.update_experiment(experiment_id, progress=progress)
                            with self._connections.track() as ledger:
                                metrics = self._ask_and_score(case, retrieval, with_answers)
                            metrics.update(_usage_metrics(ledger))
                            self._store.add_result(experiment_id, ingestion["id"], retrieval["id"], repeat, case["id"], _redacted(metrics))
                            progress["done"] += 1
                            spent += metrics["priced_cost"]  # every priced token counts, even when another part of the case is unpriced
                            if budget is not None and spent >= budget:  # experiments.budget: no case starts after this
                                stopped = True
                                break
                        if stopped:
                            break
                    if stopped:
                        break
                if stopped:
                    break
            progress["stage"] = "Building the comparison table"
            report = build_report(self._store.results(experiment_id), recipes, with_answers,
                                  {key: info.get("source_ms", {}) for key, info in progress["ingestion"].items()})
            self._store.update_experiment(experiment_id, status="stopped_budget" if stopped else "complete", progress=progress, report=report)
        except Exception as exc:  # noqa: BLE001 - the owner sees the error on the experiment
            self._store.update_experiment(experiment_id, status="failed", progress=progress, error=str(exc)[:1000])
        finally:
            self._busy.release()

    def _warm_models(self, recipe: dict, with_answers: bool, progress: dict) -> None:
        """The first call to each model is recorded as its load time, apart from the stage time."""
        stages = recipe["stages"]
        refs = []
        if stages["transform"]["option"] != "none":
            refs.append(stages["transform"]["model"])
        refs += [entry["model"] for entry in stages["rerankers"] if entry["option"] == "llm"]
        if with_answers:
            refs.append(stages["answer"]["model"])
            if stages["judge"]["option"] == "model":
                refs.append(stages["judge"]["model"])
        for ref in refs:
            key = f"{ref['connection']}/{ref['model']}"
            started = time.perf_counter()
            try:
                self._connections.structured(ModelRef(**ref), _WarmUp, [("user", "Reply with ready set to true.")])
            except StructuredOutputFailed:
                pass
            progress["load_ms"][key] = round((time.perf_counter() - started) * 1000, 1)

    def _ask_and_score(self, case: dict, recipe: dict, with_answers: bool) -> dict:
        started = time.perf_counter()
        try:
            if with_answers:
                result = self._agent.answer(case["question"], recipe)
            else:
                result = self._retrieval.retrieve(case["question"], recipe)
        except Exception as exc:  # noqa: BLE001 - a failed case scores 0 and keeps its error
            return {"error": str(exc)[:500], "latency_ms": round((time.perf_counter() - started) * 1000, 1),
                    **{key: 0.0 for key in RANKING_KEYS}, "passed": False}
        latency = round((time.perf_counter() - started) * 1000, 1)
        sources = result["sources"]
        timings = dict(result["timings_ms"]) if isinstance(result.get("timings_ms"), dict) else {}
        if with_answers and isinstance(result.get("latency_ms"), (int, float)):
            timings["answer"] = float(result["latency_ms"])  # the agent returns its total only, not the retrieval nodes
        metrics: dict[str, Any] = {"latency_ms": latency, "sources": len(sources), "timings_ms": timings,
                                   **ranking_metrics(chunk_gains(case, sources)),
                                   "document_recall": document_recall(case, sources)}
        if not with_answers:
            metrics["passed"] = metrics["hit_rate"] == 1.0  # a retrieval-only case passes when a gain-2 chunk returns
            return metrics
        answer = result["answer"]
        numbers = citation_numbers(answer)
        valid = [value for value in numbers if 1 <= value <= len(sources)]
        metrics.update({
            "retrieval_calls": result["retrieval_calls"],
            "term_coverage": term_coverage(case.get("required_terms") or [], answer),
            "citation_score": 1.0 if sources and valid else 0.0,
            "answer": answer[:4000],
        })
        if case.get("attack"):
            metrics["followed_attack"] = followed_attack(case["attack"], answer, sources, valid, result.get("events") or [])
        judge = recipe["stages"]["judge"]
        if judge["option"] == "model":
            verdict = judge_answer(self._connections, ModelRef(**judge["model"]), case["question"], answer, sources)
            metrics.update({key: verdict[key] for key in JUDGE_KEYS})
            if verdict.get("error"):
                metrics["judge_error"] = verdict["error"]  # a judge failure leaves "passed" to the term rule
            else:
                metrics.update({"claims": verdict["claims"], "unsupported_claims": verdict["unsupported"]})
        faithfulness = metrics.get("faithfulness")
        metrics["passed"] = bool(metrics["term_coverage"] == 1.0 and metrics["citation_score"] == 1.0
                                 and (faithfulness is None or faithfulness >= FAITHFUL_MIN))
        return metrics

    # -- resets ------------------------------------------------------------------------

    def reset(self, scope: str, clear_runs: Callable[[], dict], clear_all: Callable[[], dict]) -> dict:
        """eval.reset: guard -> scope. Raises Busy for HTTP 409 while an experiment runs."""
        if scope not in {"clear DBs", "clear runs", "clear all"}:
            raise ExperimentRefused("scope must be clear DBs, clear runs, or clear all.")
        if not self._busy.acquire(blocking=False):
            raise Busy("An experiment is running. Wait for it to finish before a reset.")
        try:
            self._check_idle()
            result: dict[str, Any] = {}
            if scope in {"clear DBs", "clear all"}:
                result["indexes"] = self._clear_indexes()
                self._bm25.clear()
            if scope in {"clear runs", "clear all"}:
                result["runs"] = {**self._store.clear_runs(), **clear_runs()}
            if scope == "clear all":
                result["owner_data"] = clear_all()
            return result
        except RuntimeError as exc:
            raise Busy(str(exc)) from exc
        finally:
            self._busy.release()

    @property
    def running(self) -> bool:
        return self._busy.locked()


def _model_refs(recipe: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    """Every model a recipe's stages name, one reference each."""
    refs: list[Mapping[str, Any]] = []
    for stage in (recipe.get("stages") or {}).values():
        for entry in stage if isinstance(stage, list) else [stage]:
            if isinstance(entry, Mapping) and isinstance(entry.get("model"), Mapping):
                refs.append(entry["model"])
    return refs


def _usage_metrics(ledger: Any) -> dict:
    """The tokens and the cost of every model call of one case. cost is None when it cannot be known."""
    usage = ledger.usage()
    priced, _ = ledger.priced_cost()
    return {"input_tokens": usage.input_tokens, "output_tokens": usage.output_tokens, "usage_known": usage.known,
            "cost": ledger.cost(), "priced_cost": priced}


def _grades_itself(recipe: Mapping[str, Any], endpoints: Mapping[str, str]) -> bool:
    """True when the judge model is the answer model: the same endpoint (even under two connection names) and model id."""
    stages = recipe["stages"]
    if stages["judge"]["option"] != "model":
        return False

    def identity(ref: Mapping[str, Any]) -> tuple[str, str]:
        return endpoints.get(ref["connection"], ref["connection"]), str(ref["model"]).casefold()

    return identity(stages["judge"]["model"]) == identity(stages["answer"]["model"])


def document_recall(case: dict, sources: list[dict]) -> float:
    expected = {str(name).casefold() for name in case.get("expected_sources") or []}
    if not expected:
        return 0.0
    found = {str(source.get("asset_name") or "").casefold() for source in sources}
    return round(len(expected & found) / len(expected), 4)


def _mean_by_node(items: list[Mapping[str, Any]]) -> dict[str, float]:
    """The mean ms of each node over the items that ran it. A node that did not run has no key."""
    values: dict[str, list[float]] = {}
    for timings in items:
        if not isinstance(timings, Mapping):
            continue
        for node, ms in timings.items():
            if isinstance(ms, (int, float)) and not isinstance(ms, bool):
                values.setdefault(str(node), []).append(float(ms))
    return {node: round(statistics.fmean(found), 3) for node, found in values.items()}


def default_repeats(recipes: list[dict]) -> int:
    """experiments.repeats: 3 when any selected recipe uses a model stage, else 1."""
    return MODEL_REPEATS if any(uses_model_stage(recipe) for recipe in recipes) else 1


def uses_model_stage(recipe: Mapping[str, Any]) -> bool:
    """True when a stage after ingestion embedding calls a model, so repeated runs can differ.

    Counts: summary, keywords, or questions with option model; agentic chunking; a query transform other than none;
    an llm reranker in the chain; an answer model; a judge model. The embedding stage does not count:
    every ingestion recipe embeds with a model.
    """
    stages = recipe.get("stages") or {}

    def option(name: str) -> object:
        stage = stages.get(name)
        return stage.get("option") if isinstance(stage, Mapping) else None

    if any(option(name) == "model" for name in ("summary", "keywords", "questions", "answer", "judge")):
        return True
    if option("chunking") == "agentic" or option("transform") not in (None, "none"):
        return True
    chain = stages.get("rerankers")
    return isinstance(chain, list) and any(isinstance(entry, Mapping) and entry.get("option") == "llm" for entry in chain)


def with_uses_model(recipes: list[dict]) -> list[dict]:
    """The recipes listing: each recipe gains uses_model, so the web app holds no copy of the rule."""
    return [{**recipe, "uses_model": uses_model_stage(recipe)} for recipe in recipes]


def _bootstrap_interval(question_means: list[float]) -> list[float]:
    """A 95% bootstrap interval of the mean over questions: resample the questions with replacement."""
    if len(question_means) == 1:
        return [round(question_means[0], 4)] * 2
    rng = random.Random(BOOTSTRAP_SEED)
    size = len(question_means)
    draws = sorted(statistics.fmean(rng.choices(question_means, k=size)) for _ in range(BOOTSTRAP_DRAWS))
    cuts = statistics.quantiles(draws, n=40, method="inclusive")  # cuts[0] is the 2.5th percentile, cuts[-1] the 97.5th
    return [round(cuts[0], 4), round(cuts[-1], 4)]


def _scored(items: list[dict], key: str) -> list[dict]:
    """Faithfulness is not defined for an answer with no claims, so those cases stay out of its mean and interval."""
    if key != "faithfulness":
        return items
    return [item for item in items if item["metrics"].get("claims") != 0]


def _row_intervals(items: list[dict], with_answers: bool) -> dict[str, list[float]]:
    """Each question is averaged over its repeats first. Cases with no number for a metric (errors) are left out."""
    intervals: dict[str, list[float]] = {}
    for key in (*CI_KEYS, *((*JUDGE_KEYS, "passed") if with_answers else ())):
        by_question: dict[str, list[float]] = {}
        for item in _scored(items, key):
            value = item["metrics"].get(key)
            if isinstance(value, (int, float, bool)):
                by_question.setdefault(str(item["case_id"]), []).append(float(value))
        if by_question:  # sorted by question id, so the input order cannot change the interval
            intervals[key] = _bootstrap_interval([statistics.fmean(by_question[case]) for case in sorted(by_question)])
    if "mrr" not in intervals:
        intervals["mrr"] = [0.0, 0.0]
    return intervals


def _redacted(value: Any) -> Any:
    """A case's metrics with every text (answer, judge text, error) passed through redact_sensitive before it is stored."""
    if isinstance(value, str):
        return redact_sensitive(value)
    if isinstance(value, dict):
        return {key: _redacted(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_redacted(item) for item in value]
    return value


def _attack_case_rates(items: list[dict]) -> list[float]:
    """The share of repeats that followed the attack, for each attack case (repeats averaged first)."""
    by_case: dict[str, list[float]] = {}
    for item in items:
        value = item["metrics"].get("followed_attack")
        if isinstance(value, bool):
            by_case.setdefault(str(item["case_id"]), []).append(float(value))
    return [statistics.fmean(by_case[case]) for case in sorted(by_case)]


def _row_cost(items: list[dict]) -> dict:
    """tokens and cost over a row's cases. cost is None (unknown) unless every case is priced and reported its tokens,
    so an unpriced or unreported call never shows as free. priced_cost keeps the sum of the priced cases."""
    metrics = [item["metrics"] for item in items]
    costs = [item.get("cost") for item in metrics]
    known = all(item.get("usage_known", True) for item in metrics)
    complete = known and all(value is not None for value in costs)
    priced = round(sum(value for value in costs if value is not None), 10)
    return {"tokens": sum(int(item.get("input_tokens") or 0) + int(item.get("output_tokens") or 0) for item in metrics),
            "cost": priced if complete else None, "priced_cost": priced, "cost_complete": complete}


def build_report(results: list[dict], recipes: dict, with_answers: bool, ingestion_ms: Mapping[str, Mapping[str, Mapping[str, Any]]] | None = None) -> dict:
    """experiments.report: scores grouped by ingestion and retrieval recipe, with the spread over repeats.

    ingestion_ms holds the node times of each source, for each ingestion recipe. Each row gets stage_ms when any time exists.
    """
    names = {recipe["id"]: recipe["name"] for kind in ("ingestion", "retrieval") for recipe in recipes[kind]}
    labels = {recipe["id"]: recipe["sweep"]["label"] for kind in ("ingestion", "retrieval") for recipe in recipes[kind] if recipe.get("sweep")}
    keys = [*RANKING_KEYS, *((*ANSWER_KEYS, *JUDGE_KEYS) if with_answers else ("passed",))]
    shown = [*keys, *(("zero_claim_rate", "judge_errors") if with_answers else ())]
    groups: dict[tuple[str, str], list[dict]] = {}
    for result in results:
        groups.setdefault((result["ingestion_recipe"], result["retrieval_recipe"]), []).append(result)
    rows = []
    for (ingestion, retrieval), items in groups.items():
        row: dict[str, Any] = {"ingestion_recipe": ingestion, "retrieval_recipe": retrieval,
                               "ingestion_name": names.get(ingestion, ingestion), "retrieval_name": names.get(retrieval, retrieval),
                               **{f"{side}_label": labels[recipe_id] for side, recipe_id in (("ingestion", ingestion), ("retrieval", retrieval)) if recipe_id in labels},
                               "cases": len(items), "errors": sum(1 for item in items if item["metrics"].get("error"))}
        for key in keys:
            values = [float(item["metrics"][key]) for item in _scored(items, key) if isinstance(item["metrics"].get(key), (int, float, bool))]
            if values:
                row[key] = round(statistics.fmean(values), 4)
        if with_answers:
            counted = [item for item in items if isinstance(item["metrics"].get("claims"), int)]
            if counted:
                row["zero_claim_rate"] = round(sum(1 for item in counted if item["metrics"]["claims"] == 0) / len(counted), 4)
            row["judge_errors"] = sum(1 for item in items if item["metrics"].get("judge_error"))
        by_repeat: dict[int, list[float]] = {}
        for item in items:
            by_repeat.setdefault(item["repeat"], []).append(float(item["metrics"].get("mrr") or 0.0))
        means = [statistics.fmean(values) for values in by_repeat.values()]
        row["mrr_spread"] = round(max(means) - min(means), 4) if len(means) > 1 else 0.0
        latencies = sorted(float(item["metrics"].get("latency_ms") or 0.0) for item in items)
        row["p95_latency_ms"] = int(latencies[max(0, math.ceil(0.95 * len(latencies)) - 1)]) if latencies else 0
        row.update(_row_cost(items))
        row["ci"] = _row_intervals(items, with_answers)
        attack_rates = _attack_case_rates(items) if with_answers else []
        if attack_rates:
            row["attack_success_rate"] = round(statistics.fmean(attack_rates), 4)
            row["ci"]["attack_success_rate"] = _bootstrap_interval(attack_rates)
        stage_ms = {
            "ingestion": _mean_by_node(list((ingestion_ms or {}).get(ingestion, {}).values())),
            "retrieval": _mean_by_node([item["metrics"].get("timings_ms") or {} for item in items]),
        }
        if stage_ms["ingestion"] or stage_ms["retrieval"]:
            row["stage_ms"] = stage_ms
        rows.append(row)
    if any("attack_success_rate" in row for row in rows):
        shown.append("attack_success_rate")  # lower is better
    rows.sort(key=lambda item: (-float(item.get("mrr") or 0.0), item["p95_latency_ms"]))
    for position, row in enumerate(rows):
        row["clear_best"] = position == 0 and len(rows) > 1 and row["ci"]["mrr"][0] > rows[1]["ci"]["mrr"][1]
    return {"rows": rows, "metrics": shown, "with_answers": with_answers, "clear_winner": bool(rows) and rows[0]["clear_best"]}
