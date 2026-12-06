"""The evaluation test bench: datasets, drafted questions, experiments, and resets over the evaluation plane."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Sequence

from config import app_version, embedding_endpoint, env_str
from connections import (
    ModelConnection,
    ModelConnections,
    ModelRef,
    OpenAICompatibleEndpoint,
    SqliteConnectionStore,
    StructuredOutputMethod,
    log_model_load_retry,
    price_from_env,
    resolve_host,
)
from prompts import PromptRepository
from recipes import Recipes, RecipeStore
from retrieval.reranker import ApiReranker
from pipelines.agent import RecipeAgent
from testbench.dataset_format import resolve_evaluation_dataset_root
from testbench.datasets import BUNDLED_ID, DatasetNotFound, DatasetRefused, Datasets
from testbench.experiments import Busy, ExperimentNotFound, ExperimentRefused, Experiments, with_uses_model
from pipelines.ingestion_graph import RecipeIngestion
from testbench.plane import BenchPlane
from testbench.sweeps import Sweeps
from pipelines.rerankers import Bm25Index, FlashRankReranker
from pipelines.retrieval_graph import RecipeRetrieval
from testbench.store import TestbenchStore


class RecipeEmbedder:
    """Embeds with the embedding model of one ingestion recipe. The store calls embed_text and embed_texts."""

    def __init__(self, connections: ModelConnections, ref: ModelRef) -> None:
        self.connections = connections
        self.ref = ref

    def embed_text(self, text: str) -> list[float]:
        return self.connections.embed(self.ref, [text])[0]

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        return self.connections.embed(self.ref, list(texts))


class Testbench:
    """The test bench service: its own plane, connections, recipes, datasets, experiments, and resets.

    It shares the database containers with the RAG app, in its own namespaces, and never reads the app data.
    """

    def __init__(self, root: Path) -> None:
        self.root = root
        self.prompts = PromptRepository(override_root=root / "data" / "prompt-overrides")
        self._plane = BenchPlane(root, self.prompts)
        database = root / "data" / "testbench.sqlite"
        embedding = embedding_endpoint()
        self.connections = ModelConnections(
            SqliteConnectionStore(database), OpenAICompatibleEndpoint(), os.environ, resolve_host,
            ModelConnection(
                name="default",
                base_url=env_str("OPENAI_BASE_URL").rstrip("/"),
                api_key_env="OPENAI_API_KEY" if os.environ.get("OPENAI_API_KEY") else "",
                structured_output=StructuredOutputMethod.AUTO,
                price_input_per_million=price_from_env(os.environ.get("OPENAI_PRICE_INPUT_PER_MILLION"), "OPENAI_PRICE_INPUT_PER_MILLION"),
                price_output_per_million=price_from_env(os.environ.get("OPENAI_PRICE_OUTPUT_PER_MILLION"), "OPENAI_PRICE_OUTPUT_PER_MILLION"),
            ),
            embedding_default=embedding,
            on_retry=log_model_load_retry,
            on_call=self._plane._record_llm_event,
        )
        self.recipes = Recipes(RecipeStore(database), self.connections.models, self.connections.listing)
        connections, plane = self.connections, self._plane
        self.sweeps = Sweeps(self.recipes, self.connections.models)
        self.store = TestbenchStore(database)
        self.bm25 = Bm25Index()
        self.datasets = Datasets(self.store, resolve_evaluation_dataset_root(root), root / "data" / "testbench" / "datasets", connections)
        self.ingestion = RecipeIngestion(plane.ingestion, connections, self.use_embedding)
        self.retrieval = RecipeRetrieval(
            plane.retriever, plane.metadata_store, connections, self.bm25,
            FlashRankReranker(root / "var" / "flashrank"), ApiReranker(),
        )
        self.agent = RecipeAgent(connections, self.retrieval.retrieve)
        self.experiments = Experiments(
            self.store, self.recipes, self.datasets, connections, self.ingestion, self.retrieval, self.agent,
            self.bm25, plane.clear_data, plane.require_idle,
        )

    @property
    def runtime(self):
        return self._plane.runtime

    def recipe_listing(self, kind: str | None = None) -> list[dict]:
        """GET /api/testbench/recipes: the saved recipes, each with uses_model."""
        return with_uses_model(self.recipes.list(kind))

    def health(self) -> dict:
        app_host = os.environ.get("HOST") or "127.0.0.1"
        return {**self._plane.health(), "version": app_version(), "experiment_running": self.experiments.running,
                "app_url": f"http://{app_host}:{os.environ.get('PORT') or '8000'}"}

    def close(self) -> None:
        self._plane.close()

    def use_embedding(self, ref: ModelRef) -> None:
        """ingest.index: the evaluation stores embed with the recipe model. Retrieval then uses the same model."""
        embedder = self._plane.metadata_embedder
        embedder.primary = RecipeEmbedder(self.connections, ref).embed_text
        embedder.fallback_enabled = False  # a test bench result must never mix in feature-hash vectors
        embedder.locked_mode = None

    def export_pipeline(self, ingestion_id: str, retrieval_id: str) -> dict:
        """A recipe pair and the connections it names, for the browser to send to the RAG app. Holds no key."""
        ingestion, retrieval = self.recipes.get(ingestion_id), self.recipes.get(retrieval_id)
        if ingestion["kind"] != "ingestion" or retrieval["kind"] != "retrieval":
            raise ValueError("Choose one ingestion recipe and one retrieval recipe.")
        names = named_connections(ingestion["stages"]) | named_connections(retrieval["stages"])
        return {
            "ingestion": {"name": ingestion["name"], "stages": ingestion["stages"]},
            "retrieval": {"name": retrieval["name"], "stages": retrieval["stages"]},
            "connections": [item for item in self.connections.listing() if item["name"] in names and item["name"] != "default"],
            "source": f"{ingestion['name']} x {retrieval['name']}",
        }

    def reset(self, scope: str) -> dict:
        return self.experiments.reset(scope, self._plane.clear_history, self._clear_owner_data)

    def _clear_owner_data(self) -> dict:
        return {**self.datasets.clear_owner_data(), "recipes": self.recipes.clear_all()}


def named_connections(value: object) -> set[str]:
    """Every connection named by a model reference inside recipe stages."""
    if isinstance(value, list):
        return {name for item in value for name in named_connections(item)}
    if not isinstance(value, dict):
        return set()
    found = {str(value["connection"])} if "connection" in value and "model" in value else set()
    return found | {name for item in value.values() for name in named_connections(item)}


__all__ = ["BUNDLED_ID", "Busy", "DatasetNotFound", "DatasetRefused", "ExperimentNotFound", "ExperimentRefused", "Testbench"]
