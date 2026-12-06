"""Durable conversation state and configurable agent mode budgets."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum

from domain.retrieval import RetrievedUnit


class AgentMode(str, Enum):
    FAST = "fast"
    BALANCED = "balanced"
    DEEP = "deep"

    @classmethod
    def parse(cls, value: object) -> "AgentMode":
        try:
            return cls(str(value or cls.BALANCED.value).strip().lower())
        except ValueError as exc:
            raise ValueError("Agent mode must be fast, balanced, or deep.") from exc


@dataclass(frozen=True, slots=True)
class AgentModePolicy:
    mode: AgentMode
    max_retrieval_calls: int
    max_detail_fallbacks: int


def mode_policy(value: object, deep_max_steps: int = 6) -> AgentModePolicy:
    mode = AgentMode.parse(value)
    if mode is AgentMode.FAST:
        return AgentModePolicy(mode, max_retrieval_calls=1, max_detail_fallbacks=0)
    if mode is AgentMode.BALANCED:
        return AgentModePolicy(mode, max_retrieval_calls=2, max_detail_fallbacks=1)
    return AgentModePolicy(
        mode,
        max_retrieval_calls=max(2, min(int(deep_max_steps), 12)),
        max_detail_fallbacks=max(2, min(int(deep_max_steps), 12)),
    )


@dataclass(slots=True)
class ConversationState:
    """The durable state of a conversation, and its concise recovery context."""

    schema_version: int = 2
    revision: int = 0
    turn_count: int = 0
    active_topic: str = ""
    intent: str = ""
    entities: list[str] = field(default_factory=list)
    goals: list[str] = field(default_factory=list)
    constraints: list[str] = field(default_factory=list)
    resolved_references: dict[str, str] = field(default_factory=dict)
    last_user_message: str = ""
    last_standalone_question: str = ""
    last_route: str = ""
    last_answer_summary: str = ""
    source_asset_ids: list[str] = field(default_factory=list)
    source_asset_names: list[str] = field(default_factory=list)
    previous_response_id: str = ""
    last_mode: str = AgentMode.BALANCED.value
    last_tool_calls: list[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, value: dict | None) -> "ConversationState":
        data = value if isinstance(value, dict) else {}
        return cls(
            schema_version=max(2, int(data.get("schema_version") or 2)),
            revision=max(0, int(data.get("revision") or 0)),
            turn_count=max(0, int(data.get("turn_count") or 0)),
            active_topic=clean_text(data.get("active_topic"), 300),
            intent=clean_text(data.get("intent"), 300),
            entities=clean_list(data.get("entities"), 16, 200),
            goals=clean_list(data.get("goals"), 12, 500),
            constraints=clean_list(data.get("constraints"), 12, 500),
            resolved_references=clean_mapping(data.get("resolved_references"), 16, 200),
            last_user_message=clean_text(data.get("last_user_message"), 2000),
            last_standalone_question=clean_text(data.get("last_standalone_question"), 2000),
            last_route=clean_text(data.get("last_route"), 40),
            last_answer_summary=clean_text(data.get("last_answer_summary"), 1200),
            source_asset_ids=clean_list(data.get("source_asset_ids"), 20, 200),
            source_asset_names=clean_list(data.get("source_asset_names"), 20, 300),
            previous_response_id=clean_text(data.get("previous_response_id"), 300),
            last_mode=clean_text(data.get("last_mode"), 20) or AgentMode.BALANCED.value,
            last_tool_calls=clean_list(data.get("last_tool_calls"), 20, 100),
        )

    def to_dict(self) -> dict:
        return asdict(self)

    def complete_response(
        self,
        question: str,
        answer: str,
        response_id: str,
        mode: AgentMode,
        tool_calls: list[str],
        units: list[RetrievedUnit],
    ) -> "ConversationState":
        next_state = ConversationState.from_dict(self.to_dict())
        next_state.turn_count += 1
        next_state.last_user_message = clean_text(question, 2000)
        next_state.last_standalone_question = clean_text(question, 2000)
        next_state.last_route = "agentic_tools" if tool_calls else "direct_llm"
        next_state.last_answer_summary = clean_text(answer, 1200)
        next_state.source_asset_ids = unique_strings(unit.asset_id for unit in units)[:20]
        next_state.source_asset_names = unique_strings(unit.asset_name for unit in units)[:20]
        next_state.previous_response_id = clean_text(response_id, 300)
        next_state.last_mode = mode.value
        next_state.last_tool_calls = clean_list(tool_calls, 20, 100)
        return next_state


def clean_text(value: object, limit: int) -> str:
    return str(value or "").strip()[:limit]


def clean_list(value: object, limit: int, item_limit: int) -> list[str]:
    if not isinstance(value, list):
        return []
    return unique_strings(clean_text(item, item_limit) for item in value if clean_text(item, item_limit))[:limit]


def clean_mapping(value: object, limit: int, item_limit: int) -> dict[str, str]:
    if not isinstance(value, dict):
        return {}
    result: dict[str, str] = {}
    for key, item in value.items():
        clean_key, clean_value = clean_text(key, item_limit), clean_text(item, item_limit)
        if clean_key and clean_value:
            result[clean_key] = clean_value
        if len(result) >= limit:
            break
    return result


def unique_strings(values) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        clean = str(value or "").strip()
        key = clean.casefold()
        if clean and key not in seen:
            seen.add(key)
            result.append(clean)
    return result
