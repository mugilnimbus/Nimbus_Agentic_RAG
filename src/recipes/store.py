"""nimbus.eval.recipes.write: saves recipes under their name, in their own SQLite table."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid
from pathlib import Path


class RecipeStore:
    def __init__(self, path: Path) -> None:
        self._path = Path(path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        with self._connect() as db:
            db.execute(
                """CREATE TABLE IF NOT EXISTS testbench_recipes (
                    id TEXT PRIMARY KEY,
                    kind TEXT NOT NULL,
                    name TEXT NOT NULL,
                    stages_json TEXT NOT NULL,
                    updated_at REAL NOT NULL,
                    UNIQUE(kind, name)
                )"""
            )
            columns = {row["name"] for row in db.execute("PRAGMA table_info(testbench_recipes)")}
            if "sweep_json" not in columns:  # migration: recipes saved before sweeps have no sweep
                db.execute("ALTER TABLE testbench_recipes ADD COLUMN sweep_json TEXT")

    def all(self, kind: str | None = None) -> list[dict]:
        query, args = "SELECT * FROM testbench_recipes", []
        if kind:
            query, args = query + " WHERE kind = ?", [kind]
        with self._connect() as db:
            rows = db.execute(query + " ORDER BY kind, name", args).fetchall()
        return [self._row(row) for row in rows]

    def get(self, recipe_id: str) -> dict | None:
        with self._connect() as db:
            row = db.execute("SELECT * FROM testbench_recipes WHERE id = ?", (recipe_id,)).fetchone()
        return self._row(row) if row else None

    def name_taken(self, kind: str, name: str, except_id: str | None = None) -> bool:
        with self._connect() as db:
            row = db.execute(
                "SELECT id FROM testbench_recipes WHERE kind = ? AND name = ? AND id != ?",
                (kind, name, except_id or ""),
            ).fetchone()
        return row is not None

    def insert(self, kind: str, name: str, stages: dict) -> dict:
        recipe_id = f"recipe_{uuid.uuid4().hex[:12]}"
        with self._lock, self._connect() as db:
            db.execute(
                "INSERT INTO testbench_recipes(id, kind, name, stages_json, updated_at) VALUES (?, ?, ?, ?, ?)",
                (recipe_id, kind, name, json.dumps(stages, sort_keys=True), time.time()),
            )
        return self.get(recipe_id) or {}

    def update(self, recipe_id: str, name: str, stages: dict) -> dict:
        with self._lock, self._connect() as db:
            db.execute(
                # A hand edit makes the recipe the owner's: it leaves its sweep, so a later sweep never overwrites it.
                "UPDATE testbench_recipes SET name = ?, stages_json = ?, sweep_json = NULL, updated_at = ? WHERE id = ?",
                (name, json.dumps(stages, sort_keys=True), time.time(), recipe_id),
            )
        return self.get(recipe_id) or {}

    def apply_sweep(self, writes: list[dict], delete_ids: list[str]) -> list[dict]:
        """Deletes, updates, and inserts the recipes of one sweep in one transaction. Any failure saves nothing.

        Each write holds kind, name, stages, sweep, and recipe_id (None to insert). Raises sqlite3.IntegrityError on a name clash.
        """
        saved_ids = []
        with self._lock, self._connect() as db:
            for recipe_id in delete_ids:
                db.execute("DELETE FROM testbench_recipes WHERE id = ?", (recipe_id,))
            for write in writes:
                stages, sweep, now = json.dumps(write["stages"], sort_keys=True), json.dumps(write["sweep"], sort_keys=True), time.time()
                recipe_id = write["recipe_id"]
                if recipe_id:
                    db.execute("UPDATE testbench_recipes SET name = ?, stages_json = ?, sweep_json = ?, updated_at = ? WHERE id = ?",
                               (write["name"], stages, sweep, now, recipe_id))
                else:
                    recipe_id = f"recipe_{uuid.uuid4().hex[:12]}"
                    db.execute("INSERT INTO testbench_recipes(id, kind, name, stages_json, sweep_json, updated_at) VALUES (?, ?, ?, ?, ?, ?)",
                               (recipe_id, write["kind"], write["name"], stages, sweep, now))
                saved_ids.append(recipe_id)
        return [self.get(recipe_id) or {} for recipe_id in saved_ids]

    def delete(self, recipe_id: str) -> bool:
        with self._lock, self._connect() as db:
            return db.execute("DELETE FROM testbench_recipes WHERE id = ?", (recipe_id,)).rowcount > 0

    def clear(self) -> int:
        with self._lock, self._connect() as db:
            return db.execute("DELETE FROM testbench_recipes").rowcount

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self._path, timeout=30)
        connection.row_factory = sqlite3.Row
        return connection

    @staticmethod
    def _row(row: sqlite3.Row) -> dict:
        return {
            "id": row["id"],
            "kind": row["kind"],
            "name": row["name"],
            "stages": json.loads(row["stages_json"]),
            "updated_at": row["updated_at"],
            "sweep": json.loads(row["sweep_json"]) if row["sweep_json"] else None,
        }
