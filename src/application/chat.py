"""Chat: the agent's questions and answers, search, sessions, and the tools the agent calls."""

from __future__ import annotations

import base64
import binascii
import threading
import time
from contextvars import ContextVar
from queue import Queue
from typing import Sequence

from application.adopted import unit_from_source
from application.parts import ApplicationParts
from domain.agent import AgentModePolicy, ConversationState, mode_policy
from domain.metadata import StorageTarget
from tooling import ToolCallContext

# The user's own words for the turn that runs now. A tool argument that the model copied from a retrieved document
# is not in them, so it cannot pass the path check below.
_TURN_MESSAGE: ContextVar[str] = ContextVar("nimbus_turn_message", default="")


def refuse_unnamed_path(arguments: dict, user_message: str) -> None:
    """AI-08: the model may ingest a file only when the user's message names that exact path."""
    if str(arguments.get("source_type") or "").strip().lower() != "path":
        return
    source = str(arguments.get("source") or "").strip()
    if not source or source not in user_message:
        raise ValueError("Refused: ingest a file only when the user's message names its exact path. Ask the user to name it.")


class ChatUseCases(ApplicationParts):
    def start_mcp(self, host: str = "127.0.0.1", port: int = 8100) -> str:
        self.mcp_url = self.mcp.start_http(host, port)
        self.runtime.log(
            "info", "mcp", "started", "Local MCP Streamable HTTP server started",
            context={"url": self.mcp_url, "tools": ["retrieve_data", "ingest_data"]},
        )
        return self.mcp_url

    def _chat_tools(self) -> tuple[dict, ...]:
        """The chat agent binds retrieve_data itself. This adds ingest_data from the MCP contract."""
        tools = []
        for tool in self.mcp.response_tools():
            if tool["name"] != "ingest_data":
                continue
            # Strict mode lists every field as required. Without strict mode, a model would ask the user for the optional patterns.
            required = [name for name in tool["parameters"]["required"] if name != "query_patterns"]
            tools.append({"type": "function", "function": {
                "name": tool["name"], "description": tool["description"],
                "parameters": {**tool["parameters"], "required": required},
            }})
        return tuple(tools)

    def _call_chat_tool(self, name: str, arguments: dict) -> dict:
        if name == "ingest_data":
            refuse_unnamed_path(arguments, _TURN_MESSAGE.get())
        return self.mcp.call(name, arguments, self._tool_context())

    def _tool_context(self) -> ToolCallContext:
        return ToolCallContext(mode_policy(self.runtime.settings()["retrieval"].get("default_mode")))

    def _agent_instructions(
        self, policy: AgentModePolicy, databases: Sequence[str], memory: str, conversation_state: dict | None,
    ) -> str:
        """The owner's editable prompts, with the session context of this turn."""
        state = ConversationState.from_dict(conversation_state)
        context = [memory.strip()[:5000]] if memory.strip() else []
        if state.last_user_message or state.last_answer_summary:
            context.append(f"Previous user message: {state.last_user_message}\n"
                           f"Previous answer summary: {state.last_answer_summary}")
        routing = self.prompts.render(
            "assistant/stateful_agent_routing",
            mode=policy.mode.value,
            max_retrieval_calls=policy.max_retrieval_calls,
            max_detail_fallbacks=policy.max_detail_fallbacks,
            retrieval_databases=", ".join(name.upper() if name == "sql" else name.title() for name in databases),
            session_context="\n\n".join(context) or "None",
        )
        return f"{self.prompts.system()}\n\n{routing}"

    def _retrieve_tool(self, query: str, context: ToolCallContext) -> dict:
        settings = context.retrieval_settings or self.runtime.settings()["retrieval"]
        allow_detail_fallback = (
            bool(settings.get("micro_query", True))
            and context.detail_fallbacks < context.mode_policy.max_detail_fallbacks
        )
        result = self.pipeline.retrieve(
            query, mode=context.mode_policy.mode.value, databases=context.retrieval_databases,
            detail_fallback=allow_detail_fallback,
        )
        if any(step.get("stage") == "detailed_store_query" for step in result["trace"]):
            context.detail_fallbacks += 1
        max_chars = max(1000, min(int(settings.get("source_max_chars", 12000)), 100000))
        citation_by_unit = {unit.unit_id: index for index, unit in enumerate(context.units, start=1)}
        sources = []
        for source in result["sources"]:
            unit = unit_from_source(source)
            if unit.unit_id not in citation_by_unit:
                context.units.append(unit)
                citation_by_unit[unit.unit_id] = len(context.units)
            item = self.unit_payload(unit)
            item["citation"] = f"[{citation_by_unit[unit.unit_id]}]"
            item["text"] = item["text"][:max_chars]
            sources.append(item)
        return {
            "status": "success", "mode": context.mode_policy.mode.value, "query": query,
            "search_number": context.retrieval_calls,
            "searches_remaining": context.mode_policy.max_retrieval_calls - context.retrieval_calls,
            "detail_fallbacks_remaining": context.mode_policy.max_detail_fallbacks - context.detail_fallbacks,
            "sources": sources, "timeline": result["trace"],
        }

    def ask(
        self,
        question: str,
        top_k: int = 6,
        mode: str | None = None,
        retrieval_databases: tuple[str, ...] | list[str] | None = None,
    ) -> dict:
        clean = str(question or "").strip()
        if not clean:
            raise ValueError("Question is required.")
        settings = self.runtime.settings()
        settings["retrieval"]["top_k"] = max(1, min(int(top_k), 20))
        if retrieval_databases is not None:
            settings["retrieval"]["databases"] = list(
                StorageTarget.parse_many(retrieval_databases)
            )
        selected_databases = list(settings["retrieval"]["databases"])
        execution_id = self.runtime.start_execution(
            "retrieval",
            clean,
            metadata={
                "source": "ask",
                "top_k": top_k,
                "databases": selected_databases,
            },
        )
        try:
            result = self.pipeline.run(
                clean,
                "",
                settings,
                mode=mode,
                execution_id=execution_id,
                retrieval_databases=tuple(selected_databases),
            )
        except Exception as exc:
            self.runtime.complete_execution(execution_id, status="failed", summary={"error": str(exc)})
            raise
        self.runtime.complete_execution(
            execution_id,
            summary={
                "source": "ask", "sources": len(result["units"]),
                "route": result.get("route") or "retrieval",
                "databases": selected_databases,
            },
        )
        return {
            "answer": result["answer"],
            "sources": [self.unit_payload(unit) for unit in result["units"]],
            "agent_trace": result["agent_trace"],
            "execution_id": execution_id,
            "mode": result["mode"],
        }

    def chat(
        self,
        session_id: str,
        question: str,
        image_data: str | None = None,
        image_mime: str | None = None,
        image_name: str | None = None,
        mode: str | None = None,
        event_sink=None,
    ) -> dict:
        clean = str(question or "").strip()
        attachment = None
        image_data_url = None
        if image_data:
            encoded, mime, name = self.validate_query_image(image_data, image_mime, image_name)
            clean = clean or self.prompts.text("chat/image_analysis_default_query")
            attachment = {"kind": "image", "name": name, "mime_type": mime, "data": encoded}
            image_data_url = f"data:{mime};base64,{encoded}"
        if not clean:
            raise ValueError("A message or image is required.")
        session = self.runtime.session(session_id)
        memory = self.runtime.memory(session_id)
        conversation_state = self.runtime.agent_state(session_id)
        selected_mode = str(mode or self.runtime.settings()["retrieval"].get("default_mode", "balanced"))
        selected_databases = list(
            StorageTarget.parse_many(
                self.runtime.settings()["retrieval"].get(
                    "databases", ["vector", "graph", "sql"]
                )
            )
        )
        execution_id = self.runtime.start_execution(
            "retrieval", clean, session_id=session_id,
            metadata={
                "source": "chat",
                "has_image": bool(attachment),
                "mode": selected_mode,
                "databases": selected_databases,
            },
        )
        try:
            user_metadata = {"attachment": attachment} if attachment else {}
            user_message = self.runtime.add_message(session_id, "user", clean, user_metadata)
            if session.get("title") == "New session" and len(self.runtime.messages(session_id, 3)) == 1:
                self.runtime.rename_session(session_id, clean[:72])
            self.runtime.log("info", "chat", "message", "User message received", session_id=session_id)
            turn = _TURN_MESSAGE.set(clean)
            try:
                result = self.pipeline.run(
                    clean, memory, self.runtime.settings(), mode=selected_mode,
                    execution_id=execution_id, image_data_url=image_data_url,
                    conversation_state=conversation_state,
                    retrieval_databases=tuple(selected_databases),
                    event_sink=event_sink,
                )
            finally:
                _TURN_MESSAGE.reset(turn)
            state_started_at = time.time()
            state_started = time.perf_counter()
            persisted_state = self.runtime.save_agent_state(
                session_id, result["conversation_state"],
                expected_revision=int(conversation_state.get("revision") or 0),
            )
            result["conversation_state"] = persisted_state
            self.runtime.record_execution_step(
                execution_id, "agent", "state_commit",
                round((time.perf_counter() - state_started) * 1000, 3),
                detail="Commit the durable semantic conversation state",
                metadata={
                    "revision": persisted_state["revision"],
                    "turn_count": persisted_state.get("turn_count", 0),
                    "active_topic": persisted_state.get("active_topic", ""),
                    "entities": persisted_state.get("entities", []),
                },
                started_at=state_started_at,
            )
        except Exception as exc:
            self.runtime.complete_execution(execution_id, status="failed", summary={"error": str(exc)})
            self.runtime.log("error", "chat", "failed", str(exc), session_id=session_id)
            raise
        self.runtime.complete_execution(
            execution_id,
            summary={
                "source": "chat", "sources": len(result["units"]),
                "route": result.get("route") or "retrieval", "has_image": bool(attachment),
                "mode": result["mode"], "response_id": result["response_id"],
                "databases": selected_databases,
            },
        )
        metadata = {
            "sources": [self.unit_payload(unit) for unit in result["units"]],
            "agent_trace": result["agent_trace"],
            "agent_state": result["conversation_state"],
            "mode": result["mode"],
            "response_id": result["response_id"],
            "retrieval_databases": selected_databases,
            "usage": result["usage"],
        }
        assistant_message = self.runtime.add_message(
            session_id, "assistant", result["answer"], metadata
        )
        memory_limit = int(self.runtime.settings()["retrieval"].get("memory_messages", 16))
        self.runtime.refresh_memory(session_id, memory_limit)
        self.runtime.log(
            "info", "chat", "answered", "Assistant response stored",
            context={"sources": len(result["units"])}, session_id=session_id,
        )
        return {"user_message": user_message, "message": assistant_message, "execution_id": execution_id, **metadata}

    def chat_stream(
        self,
        session_id: str,
        question: str,
        image_data: str | None = None,
        image_mime: str | None = None,
        image_name: str | None = None,
        mode: str | None = None,
    ):
        """Yield ordered events while the synchronous agent runs in a worker thread."""
        events: Queue = Queue()
        finished = object()

        def worker() -> None:
            try:
                result = self.chat(
                    session_id, question, image_data, image_mime, image_name, mode,
                    event_sink=events.put,
                )
                events.put({"type": "stream.completed", "result": result})
            except Exception as exc:
                events.put({"type": "stream.error", "error": str(exc)})
            finally:
                events.put(finished)

        threading.Thread(target=worker, name="nimbus-chat-stream", daemon=True).start()
        while True:
            event = events.get()
            if event is finished:
                return
            yield event

    def search(self, query: str, top_k: int = 6) -> dict:
        clean = str(query or "").strip()
        if not clean:
            raise ValueError("Query is required.")
        execution_id = self.runtime.start_execution(
            "retrieval",
            clean,
            metadata={
                "source": "search",
                "top_k": top_k,
                "databases": self.runtime.settings()["retrieval"].get(
                    "databases", ["vector", "graph", "sql"]
                ),
            },
        )
        try:
            selected_databases = StorageTarget.parse_many(
                self.runtime.settings()["retrieval"].get(
                    "databases", ["vector", "graph", "sql"]
                )
            )
            result = self.pipeline.retrieve(clean, top_k, databases=selected_databases)
        except Exception as exc:
            self.runtime.complete_execution(execution_id, status="failed", summary={"error": str(exc)})
            raise
        self.runtime.complete_execution(
            execution_id,
            summary={
                "source": "search", "sources": len(result["sources"]),
                "pipeline": self.pipeline.active,
                "databases": list(selected_databases),
            },
        )
        self.runtime.log(
            "info", "retrieval", "query", clean,
            context={"query": clean, "top_k": top_k, "results": len(result["sources"]), "trace": result["trace"]},
        )
        return {
            "metadata": [],
            "sources": [self.unit_payload(unit_from_source(source)) for source in result["sources"]],
            "fallback_trace": result["trace"],
            "execution_id": execution_id,
        }

    def sessions(self) -> list[dict]:
        return self.runtime.sessions()

    def create_session(self, title: str = "New session") -> dict:
        return self.runtime.create_session(title)

    def session_state(self, session_id: str) -> dict:
        return self.runtime.agent_state(session_id)

    def rename_session(self, session_id: str, title: str) -> dict:
        return self.runtime.rename_session(session_id, title)

    def delete_session(self, session_id: str) -> None:
        self.runtime.delete_session(session_id)

    def messages(self, session_id: str) -> list[dict]:
        return self.runtime.messages(session_id)

    def save_feedback(self, message_id: int, rating: str, note: str = "") -> dict:
        return self.runtime.save_feedback(message_id, rating, note)

    def feedback(self, rating: str | None = None, limit: int = 200) -> list[dict]:
        return self.runtime.feedback(rating, limit)

    @staticmethod
    def validate_query_image(image_data: str, mime_type: str | None, image_name: str | None):
        mime = str(mime_type or "").lower()
        allowed = {"image/png", "image/jpeg", "image/webp", "image/gif", "image/bmp"}
        if mime not in allowed:
            raise ValueError("Query image must be PNG, JPEG, WebP, GIF, or BMP.")
        encoded = str(image_data or "")
        try:
            raw = base64.b64decode(encoded, validate=True)
        except (ValueError, binascii.Error) as exc:
            raise ValueError("Query image data is invalid.") from exc
        if not raw or len(raw) > 10 * 1024 * 1024:
            raise ValueError("Query image must be between 1 byte and 10 MB.")
        return encoded, mime, str(image_name or "query-image")[:180]

    @staticmethod
    def unit_payload(unit) -> dict:
        return {
            "unit_id": unit.unit_id,
            "asset_id": unit.asset_id,
            "asset_name": unit.asset_name,
            "chunking_strategy": unit.chunking_strategy,
            "unit_type": unit.unit_type,
            "title": unit.title,
            "text": unit.text,
            "score": round(unit.score, 4),
        }
