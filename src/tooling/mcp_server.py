"""A two-tool local MCP boundary for retrieval and ingestion."""

from __future__ import annotations

import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable

from domain.agent import AgentMode, AgentModePolicy, mode_policy
from domain.retrieval import RetrievedUnit


EventSink = Callable[[dict], None]


@dataclass(slots=True)
class ToolCallContext:
    """Per-turn budgets and collected evidence; never exposed to the model."""

    mode_policy: AgentModePolicy
    execution_id: str | None = None
    event_sink: EventSink | None = None
    retrieval_databases: tuple[str, ...] = ("vector", "graph", "sql")
    retrieval_settings: dict = field(default_factory=dict)
    retrieval_calls: int = 0
    detail_fallbacks: int = 0
    units: list[RetrievedUnit] = field(default_factory=list)
    metadata: list[dict] = field(default_factory=list)


class NimbusMCPServer:
    """Own the only two LLM-facing tool contracts and their local dispatch."""

    def __init__(
        self,
        retrieve_handler: Callable[[str, ToolCallContext], dict],
        ingest_handler: Callable[[dict], dict],
        default_mode: Callable[[], str] | None = None,
        default_databases: Callable[[], tuple[str, ...] | list[str]] | None = None,
        interaction: Callable | None = None,
    ) -> None:
        self.retrieve_handler = retrieve_handler
        self.ingest_handler = ingest_handler
        self.default_mode = default_mode or (lambda: AgentMode.BALANCED.value)
        self.default_databases = default_databases or (
            lambda: ("vector", "graph", "sql")
        )
        self.interaction = interaction
        self._http_thread: threading.Thread | None = None
        self._fast_mcp: Any = None

    @staticmethod
    def response_tools() -> list[dict]:
        """Return OpenAI Responses function definitions from the MCP contracts."""
        return [
            {
                "type": "function",
                "name": "retrieve_data",
                "description": (
                    "Search the configured indexed metadata stores, follow their detailed-store references, and return grounded evidence. "
                    "This is the default tool for definitions, explanations, how-to requests, technical questions, "
                    "comparisons, factual questions, ambiguous terms, and questions about the user's indexed or "
                    "private knowledge. Prefer it over answering knowledge questions from model memory."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "A precise, standalone search query."},
                    },
                    "required": ["query"],
                    "additionalProperties": False,
                },
                "strict": True,
            },
            {
                "type": "function",
                "name": "ingest_data",
                "description": (
                    "Queue a local path or pasted text for ingestion when the user explicitly asks. "
                    "Chunking strategy controls boundaries; databases independently control detail placement."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "chunking_strategy": {
                            "type": "string",
                            "enum": [
                                "fixed_size", "sentence", "paragraph", "recursive", "semantic",
                                "structure_aware", "sliding_window", "parent_child", "agentic",
                                "query_aware", "no_chunking",
                            ],
                        },
                        "databases": {
                            "type": "array", "items": {"type": "string", "enum": ["vector", "graph", "sql"]},
                            "minItems": 1, "uniqueItems": True,
                        },
                        "source_type": {"type": "string", "enum": ["path", "text"]},
                        "source": {"type": "string", "description": "Local filesystem path or pasted text."},
                        "name": {"type": "string", "description": "Display name; use an empty string when omitted."},
                        "query_patterns": {
                            "type": "array", "items": {"type": "string"},
                            "description": "Optional expected queries used only by query-aware chunking.",
                        },
                    },
                    "required": ["chunking_strategy", "databases", "source_type", "source", "name", "query_patterns"],
                    "additionalProperties": False,
                },
                "strict": True,
            },
        ]

    def call(self, name: str, arguments: dict, context: ToolCallContext | None = None) -> dict:
        if context is not None:
            return self._dispatch(name, arguments, context)
        interaction_id = f"mcp_http_{uuid.uuid4().hex}"
        started = time.perf_counter()
        self._audit_http_tool(
            name, "started", interaction_id, arguments, status="running"
        )
        try:
            result = self._dispatch(name, arguments, None)
        except Exception as exc:
            self._audit_http_tool(
                name,
                "completed",
                interaction_id,
                arguments,
                duration_ms=(time.perf_counter() - started) * 1000,
                status="error",
                result={"error": str(exc)},
            )
            raise
        self._audit_http_tool(
            name,
            "completed",
            interaction_id,
            arguments,
            duration_ms=(time.perf_counter() - started) * 1000,
            status="success",
            result=result,
        )
        return result

    def _dispatch(
        self, name: str, arguments: dict, context: ToolCallContext | None
    ) -> dict:
        if name == "retrieve_data":
            query = str(arguments.get("query") or "").strip()
            if not query:
                raise ValueError("retrieve_data requires a query.")
            active = context or ToolCallContext(
                mode_policy(self.default_mode()),
                retrieval_databases=tuple(self.default_databases()),
            )
            if active.retrieval_calls >= active.mode_policy.max_retrieval_calls:
                return {
                    "status": "budget_exhausted",
                    "mode": active.mode_policy.mode.value,
                    "message": "The retrieval-call budget for this mode has been used.",
                    "sources": [],
                }
            active.retrieval_calls += 1
            return self.retrieve_handler(query, active)
        if name == "ingest_data":
            source_type = str(arguments.get("source_type") or "").strip().lower()
            source = str(arguments.get("source") or "").strip()
            if source_type not in {"path", "text"}:
                raise ValueError("ingest_data source_type must be path or text.")
            if not source:
                raise ValueError("ingest_data requires a source.")
            payload = {
                "chunking_strategy": str(arguments.get("chunking_strategy") or "").strip(),
                "databases": list(arguments.get("databases") or []),
                "query_patterns": list(arguments.get("query_patterns") or []),
                "name": str(arguments.get("name") or "").strip(),
            }
            payload["path" if source_type == "path" else "text"] = source
            return self.ingest_handler(payload)
        raise ValueError(f"Unknown MCP tool: {name}")

    def _audit_http_tool(
        self,
        name: str,
        event: str,
        interaction_id: str,
        arguments: dict,
        *,
        duration_ms: float | None = None,
        status: str,
        result: dict | None = None,
    ) -> None:
        if not self.interaction:
            return
        try:
            self.interaction(
                category="tool",
                subcategory=name or "unknown",
                source_component="mcp_http_client",
                target_component="mcp",
                event=f"tool_{event}",
                message=f"HTTP MCP {name or 'unknown'} {event}",
                duration_ms=duration_ms,
                status=status,
                context={
                    "origin": "streamable_http",
                    "arguments": self._safe_arguments(arguments),
                    "results": len((result or {}).get("sources") or []),
                    "job_id": (result or {}).get("job_id"),
                    "error": (result or {}).get("error"),
                },
                interaction_id=interaction_id,
            )
        except Exception:
            pass

    @staticmethod
    def _safe_arguments(arguments: dict) -> dict:
        safe = dict(arguments or {})
        source_type = str(safe.get("source_type") or "")
        if "source" in safe:
            source = str(safe.pop("source") or "")
            safe["source_summary"] = (
                {"type": "text", "characters": len(source)}
                if source_type == "text"
                else {"type": "path", "value": source[:500]}
            )
        if "query" in safe:
            safe["query"] = str(safe["query"])[:2000]
        if "query_patterns" in safe:
            safe["query_patterns"] = [str(value)[:500] for value in list(safe["query_patterns"] or [])[:25]]
        return safe

    def start_http(self, host: str = "127.0.0.1", port: int = 8100) -> str:
        """Start a standards-compliant local Streamable HTTP MCP server."""
        if self._http_thread and self._http_thread.is_alive():
            return f"http://{host}:{port}/mcp"

        from mcp.server.fastmcp import FastMCP

        server = FastMCP(
            "Nimbus Local Knowledge Tools",
            instructions="Two local tools only: retrieve_data and ingest_data.",
            host=host,
            port=port,
            stateless_http=True,
            json_response=True,
        )

        @server.tool(name="retrieve_data", description=self.response_tools()[0]["description"])
        def retrieve_data(query: str) -> dict:
            return self.call("retrieve_data", {"query": query})

        @server.tool(name="ingest_data", description=self.response_tools()[1]["description"])
        def ingest_data(
            chunking_strategy: str, databases: list[str], source_type: str, source: str,
            name: str = "", query_patterns: list[str] | None = None,
        ) -> dict:
            return self.call(
                "ingest_data",
                {
                    "chunking_strategy": chunking_strategy, "databases": databases,
                    "source_type": source_type, "source": source, "name": name,
                    "query_patterns": query_patterns or [],
                },
            )

        self._fast_mcp = server
        self._http_thread = threading.Thread(
            target=lambda: server.run(transport="streamable-http"),
            name="nimbus-mcp",
            daemon=True,
        )
        self._http_thread.start()
        return f"http://{host}:{port}/mcp"
