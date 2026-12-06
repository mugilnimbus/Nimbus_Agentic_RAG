"""Test bench recipes: the stage catalog, and saved ingestion and retrieval recipes."""

from __future__ import annotations

import sqlite3
from typing import Callable, List

from recipes.catalog import describe_catalog
from recipes.store import RecipeStore
from recipes.validation import NAME_PATTERN, ModelLookup, RecipeRefused, receive_draft, validate_stages


class RecipeNotFound(LookupError):
    """No saved recipe has this id."""


class Recipes:
    """nimbus.eval.recipes: catalog -> save -> valid -> write."""

    def __init__(self, store: RecipeStore, models: ModelLookup, connections: Callable[[], list[dict]]) -> None:
        self._store = store
        self._models = models
        self._connections = connections

    def catalog(self) -> dict:
        return describe_catalog(self._connections())

    def list(self, kind: str | None = None) -> list[dict]:
        return self._store.all(kind)

    def get(self, recipe_id: str) -> dict:
        recipe = self._store.get(recipe_id)
        if recipe is None:
            raise RecipeNotFound(f'No recipe has the id "{recipe_id}".')
        return recipe

    def create(self, payload: object) -> dict:
        draft = receive_draft(payload)
        stages = validate_stages(draft.kind, draft.stages, self._models)
        if self._store.name_taken(draft.kind, draft.name):
            raise RecipeRefused(f'An {draft.kind} recipe named "{draft.name}" exists.')
        return self._store.insert(draft.kind, draft.name, stages)

    def update(self, recipe_id: str, payload: object) -> dict:
        current = self.get(recipe_id)
        draft = receive_draft(payload)
        if draft.kind != current["kind"]:
            raise RecipeRefused("A recipe cannot change its kind. Save a new recipe.")
        stages = validate_stages(draft.kind, draft.stages, self._models)
        if self._store.name_taken(draft.kind, draft.name, except_id=recipe_id):
            raise RecipeRefused(f'An {draft.kind} recipe named "{draft.name}" exists.')
        return self._store.update(recipe_id, draft.name, stages)

    def save_sweep(self, kind: str, writes: List[dict], delete_ids: List[str]) -> List[dict]:
        """Saves the recipes of one sweep and deletes its leftovers in one transaction: all or nothing.

        Each write holds name, stages, sweep, and recipe_id (None for a new recipe). Raises RecipeRefused.
        """
        checked = []
        for write in writes:
            if not NAME_PATTERN.match(write["name"]):
                raise RecipeRefused(f'"{write["name"]}" is not a valid recipe name.')
            checked.append({**write, "kind": kind, "stages": validate_stages(kind, write["stages"], self._models)})
        try:
            return self._store.apply_sweep(checked, delete_ids)
        except sqlite3.IntegrityError as exc:
            raise RecipeRefused(f"The sweep recipes clash with an existing recipe name: {exc}") from exc

    def clear_all(self) -> int:
        """Clear all: every saved recipe."""
        return self._store.clear()

    def delete(self, recipe_id: str) -> None:
        if not self._store.delete(recipe_id):
            raise RecipeNotFound(f'No recipe has the id "{recipe_id}".')


__all__ = ["RecipeNotFound", "RecipeRefused", "RecipeStore", "Recipes"]
