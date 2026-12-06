"""nimbus.eval.sweeps: one base recipe and 1 to 3 varied number parameters -> one saved recipe for each combination."""

from __future__ import annotations

import copy
import itertools
from math import prod
from typing import Any, Mapping, Sequence

from recipes import Recipes
from recipes.validation import ModelLookup, RecipeRefused, validate_stages

MAX_SWEEP = 27
MAX_AXES = 3
MIN_VALUES = 2
MAX_VALUES = 10
NAME_LIMIT = 60


class SweepRefused(ValueError):
    """The sweep breaks a rule. The message names the axis and the value."""


def _axis_name(axis: Mapping[str, Any]) -> str:
    index = axis.get("index")
    middle = f"{index}." if index is not None else ""
    return f"{axis.get('stage')}.{middle}{axis.get('param')}"


def _check_axis(axis: object, base_stages: Mapping[str, Any]) -> None:
    if not isinstance(axis, Mapping):
        raise SweepRefused("Each axis must be an object with stage, param, and values.")
    name = _axis_name(axis)
    stage, param, values, index = axis.get("stage"), axis.get("param"), axis.get("values"), axis.get("index")
    if not isinstance(stage, str) or not isinstance(param, str) or not stage or not param:
        raise SweepRefused(f"{name}: send stage and param as text.")
    if stage not in base_stages:
        raise SweepRefused(f"{name}: the recipe has no stage {stage}.")
    if not isinstance(values, list) or not MIN_VALUES <= len(values) <= MAX_VALUES:
        raise SweepRefused(f"{name}: give {MIN_VALUES} to {MAX_VALUES} values.")
    if any(isinstance(value, bool) or not isinstance(value, (int, float)) for value in values):
        raise SweepRefused(f"{name}: a sweep varies number parameters, so every value must be a number.")
    entry = _entry(base_stages[stage], index, stage, name)
    if param not in entry or param == "option":
        raise SweepRefused(f"{name}: the base recipe's {stage} option {entry.get('option')} has no parameter {param}.")


def _entry(stage_value: Any, index: object, stage: str, name: str) -> Mapping[str, Any]:
    if isinstance(stage_value, list):
        if isinstance(index, bool) or not isinstance(index, int):
            raise SweepRefused(f"{name}: {stage} is a chain, so send the index of the entry.")
        if not 0 <= index < len(stage_value):
            raise SweepRefused(f"{name}: the base recipe's {stage} chain has {len(stage_value)} entries, none at index {index}.")
        return stage_value[index]
    if index is not None:
        raise SweepRefused(f"{name}: {stage} is not a chain, so send no index.")
    return stage_value


def _with_value(base_stages: Mapping[str, Any], axis: Mapping[str, Any], value: Any) -> dict[str, Any]:
    changed = copy.deepcopy(dict(base_stages))
    stage_value = changed[axis["stage"]]
    target = stage_value[axis["index"]] if isinstance(stage_value, list) else stage_value
    target[axis["param"]] = value
    return changed


def _validated_values(kind: str, base_stages: Mapping[str, Any], axis: Mapping[str, Any], name: str, lookup: ModelLookup) -> list[Any]:
    """The values of one axis as the catalog keeps them (4.0 becomes 4 for a whole-number parameter). Each is checked alone."""
    kept = []
    for value in axis["values"]:
        try:
            stages = validate_stages(kind, _with_value(base_stages, axis, value), lookup)
        except RecipeRefused as exc:
            raise SweepRefused(f"{name}={value}: {exc}") from exc
        kept.append(_entry(stages[axis["stage"]], axis.get("index"), axis["stage"], name)[axis["param"]])
    if len(set(kept)) != len(kept):
        raise SweepRefused(f"{name}: the values must all differ.")
    return kept


def expand_sweep(kind: str, base_stages: Mapping[str, Any], axes: Sequence[Mapping[str, Any]], lookup: ModelLookup) -> list[dict]:
    """Every combination as {"stages", "label"}. The first axis changes slowest. Refuses before returning any."""
    if not isinstance(axes, (list, tuple)) or not 1 <= len(axes) <= MAX_AXES:
        raise SweepRefused(f"Send 1 to {MAX_AXES} axes.")
    for axis in axes:
        _check_axis(axis, base_stages)
    names = [_axis_name(axis) for axis in axes]
    if len(set(names)) != len(names):
        raise SweepRefused("Two axes vary the same parameter: " + ", ".join(names) + ".")
    total = prod(len(axis["values"]) for axis in axes)
    if total > MAX_SWEEP:
        raise SweepRefused(f"{', '.join(names)}: {total} combinations, at most {MAX_SWEEP}.")
    kept = [_validated_values(kind, base_stages, axis, name, lookup) for axis, name in zip(axes, names)]
    combinations = []
    for values in itertools.product(*kept):
        stages: Mapping[str, Any] = base_stages
        for axis, value in zip(axes, values):
            stages = _with_value(stages, axis, value)
        label = ", ".join(f"{name}={value}" for name, value in zip(names, values))
        try:
            combinations.append({"stages": validate_stages(kind, stages, lookup), "label": label})
        except RecipeRefused as exc:
            raise SweepRefused(f"{label}: {exc}") from exc
    return combinations


def sweep_name(base: Mapping[str, Any], number: int) -> str:
    """"<base> sweep 3". A base name that is too long is cut and gets the tail of its id, so two long bases never share names."""
    suffix = f" sweep {number}"
    if len(base["name"]) + len(suffix) <= NAME_LIMIT:
        return base["name"] + suffix
    tag = "-" + base["id"][-4:]
    return base["name"][: NAME_LIMIT - len(suffix) - len(tag)].rstrip() + tag + suffix


class Sweeps:
    """Saves each combination of a sweep as a normal recipe of the base recipe's kind. A sweep recipe records its base, number, and label."""

    def __init__(self, recipes: Recipes, lookup: ModelLookup) -> None:
        self._recipes = recipes
        self._lookup = lookup

    def create(self, payload: object) -> dict:
        """Checks every combination and name first, then saves all in one transaction.

        A re-run updates the recipes this base already owns and deletes the ones above the new count.
        It refuses a name that another recipe holds, the base recipe included.
        """
        if not isinstance(payload, Mapping) or not isinstance(payload.get("base_recipe"), str):
            raise SweepRefused("Send base_recipe and axes.")
        axes = payload.get("axes")
        if not isinstance(axes, list):
            raise SweepRefused("axes must be a list of 1 to 3 objects.")
        base = self._recipes.get(payload["base_recipe"])
        kind = base["kind"]
        combinations = expand_sweep(kind, base["stages"], axes, self._lookup)
        existing = {recipe["name"]: recipe for recipe in self._recipes.list(kind)}
        owned = {recipe["sweep"]["n"]: recipe for recipe in existing.values() if (recipe.get("sweep") or {}).get("base") == base["id"]}
        writes = []
        for number, combination in enumerate(combinations, start=1):
            name, own = sweep_name(base, number), owned.get(number)
            holder = existing.get(name)
            if holder is not None and (own is None or holder["id"] != own["id"]):
                raise SweepRefused(f'A recipe named "{name}" exists and is not part of this sweep. Rename that recipe, then sweep again.')
            writes.append({"recipe_id": own["id"] if own else None, "name": name, "stages": combination["stages"],
                           "sweep": {"base": base["id"], "n": number, "label": combination["label"]}})
        leftovers = [recipe["id"] for number, recipe in owned.items() if number > len(combinations)]
        try:
            saved = self._recipes.save_sweep(kind, writes, leftovers)
        except RecipeRefused as exc:
            raise SweepRefused(str(exc)) from exc
        return {"kind": kind, "base_recipe": base["id"],
                "recipes": [{"id": recipe["id"], "name": recipe["name"], "label": recipe["sweep"]["label"]} for recipe in saved]}
