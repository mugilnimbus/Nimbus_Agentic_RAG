"""The test bench's own SQLite tables: owner datasets, drafts, accepted cases, experiments, and results."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS datasets (
    id TEXT PRIMARY KEY, name TEXT NOT NULL, root TEXT NOT NULL, created_at REAL NOT NULL);
CREATE TABLE IF NOT EXISTS drafts (
    id TEXT PRIMARY KEY, dataset_id TEXT NOT NULL, source_name TEXT NOT NULL, case_json TEXT NOT NULL,
    model TEXT NOT NULL, nearest_json TEXT NOT NULL, created_at REAL NOT NULL);
CREATE TABLE IF NOT EXISTS accepted_cases (
    id TEXT PRIMARY KEY, dataset_id TEXT NOT NULL, case_json TEXT NOT NULL, created_at REAL NOT NULL);
CREATE TABLE IF NOT EXISTS experiments (
    id TEXT PRIMARY KEY, payload_json TEXT NOT NULL, status TEXT NOT NULL, progress_json TEXT NOT NULL,
    report_json TEXT NOT NULL DEFAULT '{}', error TEXT NOT NULL DEFAULT '', created_at REAL NOT NULL,
    finished_at REAL);
CREATE TABLE IF NOT EXISTS experiment_results (
    experiment_id TEXT NOT NULL, ingestion_recipe TEXT NOT NULL, retrieval_recipe TEXT NOT NULL,
    repeat INTEGER NOT NULL, case_id TEXT NOT NULL, metrics_json TEXT NOT NULL, created_at REAL NOT NULL);
"""


class TestbenchStore:
    __test__ = False  # not a pytest test class

    def __init__(self, path: Path) -> None:
        self._path = Path(path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        with self._connect() as db:
            db.executescript(SCHEMA)
            # An experiment that was running when Nimbus stopped cannot resume.
            db.execute("UPDATE experiments SET status = 'failed', error = 'Nimbus stopped during the experiment.' "
                       "WHERE status IN ('queued', 'running')")

    # -- datasets and cases --------------------------------------------------

    def datasets(self) -> list[dict]:
        return [dict(row) for row in self._rows("SELECT * FROM datasets ORDER BY created_at")]

    def add_dataset(self, dataset_id: str, name: str, root: str) -> None:
        self._write("INSERT INTO datasets(id, name, root, created_at) VALUES (?, ?, ?, ?)", (dataset_id, name, root, time.time()))

    def delete_dataset(self, dataset_id: str) -> None:
        for table, column in (("datasets", "id"), ("drafts", "dataset_id"), ("accepted_cases", "dataset_id")):
            self._write(f"DELETE FROM {table} WHERE {column} = ?", (dataset_id,))

    def accepted_cases(self, dataset_id: str) -> list[dict]:
        return [json.loads(row["case_json"]) for row in self._rows(
            "SELECT case_json FROM accepted_cases WHERE dataset_id = ? ORDER BY created_at", (dataset_id,))]

    def add_case(self, case_id: str, dataset_id: str, case: dict) -> None:
        self._write("INSERT INTO accepted_cases(id, dataset_id, case_json, created_at) VALUES (?, ?, ?, ?)",
                    (case_id, dataset_id, json.dumps(case), time.time()))

    # -- drafts ----------------------------------------------------------------

    def drafts(self, dataset_id: str) -> list[dict]:
        return [self._draft(row) for row in self._rows("SELECT * FROM drafts WHERE dataset_id = ? ORDER BY created_at", (dataset_id,))]

    def draft(self, draft_id: str) -> dict | None:
        rows = self._rows("SELECT * FROM drafts WHERE id = ?", (draft_id,))
        return self._draft(rows[0]) if rows else None

    def add_draft(self, draft_id: str, dataset_id: str, source_name: str, case: dict, model: str, nearest: dict) -> None:
        self._write("INSERT INTO drafts(id, dataset_id, source_name, case_json, model, nearest_json, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (draft_id, dataset_id, source_name, json.dumps(case), model, json.dumps(nearest), time.time()))

    def delete_draft(self, draft_id: str) -> bool:
        return self._write("DELETE FROM drafts WHERE id = ?", (draft_id,)) > 0

    # -- experiments -------------------------------------------------------------

    def add_experiment(self, experiment_id: str, payload: dict) -> None:
        self._write("INSERT INTO experiments(id, payload_json, status, progress_json, created_at) VALUES (?, ?, 'queued', '{}', ?)",
                    (experiment_id, json.dumps(payload), time.time()))

    def update_experiment(self, experiment_id: str, *, status: str | None = None, progress: dict | None = None,
                          report: dict | None = None, error: str | None = None) -> None:
        sets: list[str] = []
        values: list[object] = []
        for column, value in (("status", status), ("progress_json", None if progress is None else json.dumps(progress)),
                              ("report_json", None if report is None else json.dumps(report)), ("error", error)):
            if value is not None:
                sets.append(f"{column} = ?")
                values.append(value)
        if status in {"complete", "failed", "stopped_budget"}:
            sets.append("finished_at = ?")
            values.append(time.time())
        if sets:
            self._write(f"UPDATE experiments SET {', '.join(sets)} WHERE id = ?", (*values, experiment_id))

    def experiments(self, limit: int = 50) -> list[dict]:
        return [self._experiment(row) for row in self._rows("SELECT * FROM experiments ORDER BY created_at DESC LIMIT ?", (limit,))]

    def experiment(self, experiment_id: str) -> dict | None:
        rows = self._rows("SELECT * FROM experiments WHERE id = ?", (experiment_id,))
        return self._experiment(rows[0]) if rows else None

    def add_result(self, experiment_id: str, ingestion: str, retrieval: str, repeat: int, case_id: str, metrics: dict) -> None:
        self._write("INSERT INTO experiment_results VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (experiment_id, ingestion, retrieval, repeat, case_id, json.dumps(metrics), time.time()))

    def results(self, experiment_id: str) -> list[dict]:
        return [{**{key: row[key] for key in ("ingestion_recipe", "retrieval_recipe", "repeat", "case_id")},
                 "metrics": json.loads(row["metrics_json"])}
                for row in self._rows("SELECT * FROM experiment_results WHERE experiment_id = ? ORDER BY rowid", (experiment_id,))]

    # -- resets ------------------------------------------------------------------

    def clear_runs(self) -> dict:
        return {"experiments": self._write("DELETE FROM experiments"), "results": self._write("DELETE FROM experiment_results")}

    def clear_owner_data(self) -> dict:
        return {
            "datasets": self._write("DELETE FROM datasets"),
            "drafts": self._write("DELETE FROM drafts"),
            "accepted_cases": self._write("DELETE FROM accepted_cases"),
        }

    # -- helpers -----------------------------------------------------------------

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self._path, timeout=30)
        connection.row_factory = sqlite3.Row
        return connection

    def _rows(self, query: str, args: tuple = ()) -> list[sqlite3.Row]:
        with self._connect() as db:
            return db.execute(query, args).fetchall()

    def _write(self, query: str, args: tuple = ()) -> int:
        with self._lock, self._connect() as db:
            return db.execute(query, args).rowcount

    @staticmethod
    def _draft(row: sqlite3.Row) -> dict[str, Any]:
        return {"id": row["id"], "dataset_id": row["dataset_id"], "source_name": row["source_name"],
                "case": json.loads(row["case_json"]), "model": row["model"], "nearest": json.loads(row["nearest_json"])}

    @staticmethod
    def _experiment(row: sqlite3.Row) -> dict[str, Any]:
        return {"id": row["id"], "payload": json.loads(row["payload_json"]), "status": row["status"],
                "progress": json.loads(row["progress_json"]), "report": json.loads(row["report_json"]),
                "error": row["error"], "created_at": row["created_at"], "finished_at": row["finished_at"]}
