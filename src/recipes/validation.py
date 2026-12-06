"""nimbus.eval.recipes.valid: every stage option and parameter is in the stage catalog and inside its limits."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

from recipes.catalog import STAGES, Option, Param, Stage

NAME_PATTERN = re.compile(r"^[\w .,()+-]{1,60}$")
# A connection name returns its model ids, an empty tuple when the endpoint has no list, or None when unknown.
ModelLookup = Callable[[str], Sequence[str] | None]


class RecipeRefused(ValueError):
    """The recipe breaks a catalog rule. The message names the stage and the parameter."""


@dataclass(frozen=True)
class RecipeDraft:
    kind: str
    name: str
    stages: dict[str, Any]


def receive_draft(payload: object) -> RecipeDraft:
    """nimbus.eval.recipes.save: read a recipe draft from untrusted input."""
    if not isinstance(payload, Mapping):
        raise RecipeRefused("Send a JSON object with kind, name, and stages.")
    kind = str(payload.get("kind") or "").strip()
    if kind not in STAGES:
        raise RecipeRefused("kind must be ingestion or retrieval.")
    name = str(payload.get("name") or "").strip()
    if not NAME_PATTERN.match(name):
        raise RecipeRefused("name must be 1 to 60 letters, digits, spaces, or . , ( ) + - _")
    stages = payload.get("stages") or {}
    if not isinstance(stages, Mapping):
        raise RecipeRefused("stages must be an object with one entry for each stage.")
    return RecipeDraft(kind, name, dict(stages))


def validate_stages(kind: str, stages: Mapping[str, Any], models: ModelLookup) -> dict[str, Any]:
    """Returns the complete recipe: every stage present, defaults filled. Refuses anything outside the catalog."""
    catalog = STAGES[kind]
    known = {stage.id for stage in catalog}
    unknown = sorted(set(stages) - known)
    if unknown:
        raise RecipeRefused(f"Unknown {kind} stage: {', '.join(unknown)}.")
    result: dict[str, Any] = {}
    for stage in catalog:
        value = stages.get(stage.id)
        if stage.max_items > 1:
            result[stage.id] = _chain(stage, value, models)
        else:
            result[stage.id] = _entry(stage, value, models, stage.id)
    return result


def _chain(stage: Stage, value: object, models: ModelLookup) -> list[dict]:
    items = [] if value is None else value
    if not isinstance(items, list):
        raise RecipeRefused(f"{stage.id} must be a list.")
    if len(items) > stage.max_items:
        raise RecipeRefused(f"{stage.id} holds at most {stage.max_items} entries.")
    return [_entry(stage, item, models, f"{stage.id}[{index}]") for index, item in enumerate(items)]


def _entry(stage: Stage, value: object, models: ModelLookup, where: str) -> dict:
    entry = {"option": stage.default} if value is None else value
    if not isinstance(entry, Mapping):
        raise RecipeRefused(f"{where} must be an object with an option.")
    option_id = str(entry.get("option") or stage.default or "")
    option = stage.option(option_id)
    if option is None:
        allowed = ", ".join(item.id for item in stage.options)
        raise RecipeRefused(f"{where}: option must be one of {allowed}.")
    extra = sorted(set(entry) - {"option"} - {param.name for param in option.params})
    if extra:
        raise RecipeRefused(f"{where}: {option.id} has no parameter {', '.join(extra)}.")
    out: dict[str, Any] = {"option": option.id}
    for param in option.params:
        out[param.name] = _param(param, entry.get(param.name), models, f"{where}.{param.name}")
    _cross_rules(option, out, where)
    return out


def _param(param: Param, value: object, models: ModelLookup, where: str) -> Any:
    if value is None:
        if param.required:
            raise RecipeRefused(f"{where} is required.")
        return list(param.default) if isinstance(param.default, list) else param.default
    if param.kind == "bool":
        if not isinstance(value, bool):
            raise RecipeRefused(f"{where} must be true or false.")
        return value
    if param.kind in {"int", "float"}:
        return _number(param, value, where)
    if param.kind == "choice":
        if value not in param.choices:
            raise RecipeRefused(f"{where} must be one of {', '.join(param.choices)}.")
        return value
    if param.kind == "set":
        if not isinstance(value, list) or not value or any(item not in param.choices for item in value):
            raise RecipeRefused(f"{where} must be a non-empty list of {', '.join(param.choices)}.")
        return [item for item in param.choices if item in value]
    if param.kind == "model":
        return _model_ref(value, models, where)
    raise RecipeRefused(f"{where} has an unknown parameter kind.")  # pragma: no cover - catalog guard


def _number(param: Param, value: object, where: str) -> int | float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RecipeRefused(f"{where} must be a number.")
    if param.kind == "int" and int(value) != value:
        raise RecipeRefused(f"{where} must be a whole number.")
    number: int | float = int(value) if param.kind == "int" else float(value)
    if param.low is not None and param.high is not None and not param.low <= number <= param.high:
        raise RecipeRefused(f"{where} must be from {param.low:g} to {param.high:g}.")
    return number


def _model_ref(value: object, models: ModelLookup, where: str) -> dict:
    if not isinstance(value, Mapping):
        raise RecipeRefused(f"{where} must be an object with connection and model.")
    connection = str(value.get("connection") or "").strip()
    model = str(value.get("model") or "").strip()
    if not connection or not model or len(model) > 200:
        raise RecipeRefused(f"{where} needs a connection and a model id.")
    listed = models(connection)
    if listed is None:
        raise RecipeRefused(f'{where}: no connection is named "{connection}".')
    if listed and model not in listed:
        raise RecipeRefused(f'{where}: the connection "{connection}" has no model "{model}".')
    return {"connection": connection, "model": model}


def _cross_rules(option: Option, values: dict, where: str) -> None:
    for size, overlap in (("size_words", "overlap_words"), ("size_tokens", "overlap_tokens")):
        if size in values and overlap in values and values[overlap] >= values[size]:
            raise RecipeRefused(f"{where}: {overlap} must be smaller than {size}.")
