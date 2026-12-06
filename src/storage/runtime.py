"""Single local SQLite store for runtime state, memory, settings, jobs, and logs."""

from __future__ import annotations

import json
import sqlite3
import sys
import threading
import time
import uuid
import weakref
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from config import env_int, redact_secrets, redact_sensitive


DEFAULT_LOG_RETENTION_DAYS = 30
CORRECTION_WINDOW = 50  # AI-11: the latest ratings that the correction rate counts
CORRECTION_THRESHOLD = 0.2  # above this share of thumbs-down, the owner reviews the prompts and the recipe
DEFAULT_SETTINGS: dict[str, dict[str, Any]] = {
    "models": {
        "chat_model": "",
        "image_model": "",
        "embedding_model": "",
        "reasoning_effort": "none",
        "inference_concurrency": 4,
        "context_length": 65536,
    },
    "generation": {
        "response_temperature": 0.6,
        "answer_max_tokens": 1800,
        "log_content_max_chars": 200000,
    },
    "ingestion": {
        "ocr_enabled": True,
        "whisper_model": "base",
        "whisper_language": "",
        "tesseract_language": "eng",
        "ingestion_concurrency": 4,
        "max_queued_ingestions": 100,
        "extraction_workers": 8,
        "storage_writer_concurrency": 3,
        "embedding_concurrency": 2,
        "embedding_batch_size": 64,
        "max_file_mb": 220,
        "extract_embedded_drawings": True,
        "max_embedded_drawings": 20,
        "fixed_size_words": 260,
        "sentence_max_words": 220,
        "paragraph_max_words": 320,
        "recursive_max_words": 260,
        "semantic_similarity_threshold": 0.62,
        "semantic_max_words": 300,
        "structure_max_words": 360,
        "sliding_window_words": 260,
        "sliding_window_overlap": 60,
        "parent_chunk_words": 700,
        "child_chunk_words": 180,
        "agentic_max_chunks": 24,
        "query_aware_max_words": 300,
        "contextual_chunk_headers": False,
    },
    "retrieval": {
        "default_mode": "balanced",
        "databases": ["vector", "graph", "sql"],
        "top_k": 6,
        "search_scope": "hybrid",
        "query_transform": "none",
        "multi_query_count": 3,
        "fusion": "rrf",
        "rrf_k": 60,
        "graph_expansion": "auto",
        "context_expansion": "none",
        "micro_query": True,
        "max_agent_steps": 6,
        "memory_messages": 16,
        "source_max_chars": 12000,
        "metadata_embedding_fallback": True,
        "reranker": "none",
        "mmr_lambda": 0.7,
        "reranker_model": "",
        "reranker_candidate_pool": 12,
        "reranker_max_tokens": 700,
        "reranker_temperature": 0.0,
    },
}


MODEL_CONTENT_NAMES = {"llm", "tool", "agent"}


def _scrub(value: Any, full: bool) -> Any:
    """The value with every text and string key inside it masked. full: redact_sensitive (model content);
    otherwise redact_secrets, so a model error logged under any component cannot leak a key."""
    mask = redact_sensitive if full else redact_secrets
    if isinstance(value, str):
        return mask(value)
    if isinstance(value, dict):
        return {(mask(key) if isinstance(key, str) else key): _scrub(item, full) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_scrub(item, full) for item in value]
    return value


def _is_model_content(*names: object) -> bool:
    return any(str(name or "").strip().lower() in MODEL_CONTENT_NAMES for name in names)


# In WAL mode NORMAL syncs at checkpoints, not at every commit: a crash of the app loses nothing and the file
# cannot be corrupted; only a power cut or an operating system crash can lose the last few commits. FULL (the
# SQLite default) spent about 3 ms on an fsync for every log line, which was most of the time of a small API call.
SYNCHRONOUS_PRAGMA = "PRAGMA synchronous=NORMAL"


class RuntimeStore:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._write_lock = threading.RLock()
        self._sqlite_telemetry_enabled = False
        self.initialize()
        self._sqlite_telemetry_enabled = True
        # Each call opens its own connection. When the last connection to a WAL database closes, SQLite checkpoints
        # the whole log and syncs the file, about 9 ms for every write. This idle connection stays open, so a
        # close is never the last one; it holds no transaction, so it never blocks a writer or a checkpoint.
        self._anchor: sqlite3.Connection | None = sqlite3.connect(self.path, check_same_thread=False)
        self._anchor.execute("SELECT 1 FROM sqlite_master LIMIT 1").fetchall()
        weakref.finalize(self, self._anchor.close)

    def close(self) -> None:
        """Closes the idle connection, so the files can be moved or deleted."""
        if self._anchor is not None:
            self._anchor.close()
            self._anchor = None

    @contextmanager
    def connect(self, operation: str = ""):
        started = time.perf_counter()
        status = "success"
        inferred_operation = operation
        if not inferred_operation:
            try:
                inferred_operation = sys._getframe(2).f_code.co_name
            except (AttributeError, ValueError):
                inferred_operation = "transaction"
        connection = sqlite3.connect(self.path, timeout=60)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys=ON")
        connection.execute("PRAGMA busy_timeout=60000")
        connection.execute(SYNCHRONOUS_PRAGMA)
        try:
            yield connection
            connection.commit()
        except Exception:
            status = "error"
            connection.rollback()
            raise
        finally:
            connection.close()
            if self._sqlite_telemetry_enabled:
                self._append_sqlite_interaction(
                    inferred_operation,
                    (time.perf_counter() - started) * 1000,
                    status,
                )

    def initialize(self) -> None:
        with self._write_lock, self.connect() as connection:
            connection.execute("PRAGMA journal_mode=WAL")
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
                    role TEXT NOT NULL CHECK(role IN ('user','assistant','system','tool')),
                    content TEXT NOT NULL,
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    created_at REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_messages_session ON messages(session_id,id);
                CREATE TABLE IF NOT EXISTS message_feedback (
                    message_id INTEGER PRIMARY KEY REFERENCES messages(id) ON DELETE CASCADE,
                    rating TEXT NOT NULL CHECK(rating IN ('up','down')),
                    note TEXT NOT NULL DEFAULT '',
                    created_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS session_memory (
                    session_id TEXT PRIMARY KEY REFERENCES sessions(id) ON DELETE CASCADE,
                    summary TEXT NOT NULL DEFAULT '',
                    updated_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS session_agent_state (
                    session_id TEXT PRIMARY KEY REFERENCES sessions(id) ON DELETE CASCADE,
                    revision INTEGER NOT NULL DEFAULT 0,
                    state_json TEXT NOT NULL DEFAULT '{}',
                    updated_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS settings (
                    section TEXT PRIMARY KEY,
                    value_json TEXT NOT NULL,
                    updated_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS jobs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    type TEXT NOT NULL,
                    status TEXT NOT NULL,
                    stage TEXT NOT NULL DEFAULT '',
                    detail TEXT NOT NULL DEFAULT '',
                    error TEXT NOT NULL DEFAULT '',
                    result TEXT NOT NULL DEFAULT '{}',
                    progress_current INTEGER NOT NULL DEFAULT 0,
                    progress_total INTEGER NOT NULL DEFAULT 100,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp REAL NOT NULL,
                    level TEXT NOT NULL,
                    component TEXT NOT NULL,
                    event TEXT NOT NULL,
                    message TEXT NOT NULL,
                    context_json TEXT NOT NULL DEFAULT '{}',
                    session_id TEXT,
                    job_id INTEGER,
                    category TEXT NOT NULL DEFAULT 'internal',
                    subcategory TEXT NOT NULL DEFAULT '',
                    source_component TEXT NOT NULL DEFAULT '',
                    target_component TEXT NOT NULL DEFAULT '',
                    interaction_id TEXT NOT NULL DEFAULT '',
                    duration_ms REAL,
                    status TEXT NOT NULL DEFAULT ''
                );
                CREATE INDEX IF NOT EXISTS idx_logs_timestamp ON logs(timestamp DESC);
                CREATE INDEX IF NOT EXISTS idx_logs_job ON logs(job_id,id);
                CREATE TABLE IF NOT EXISTS timings (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp REAL NOT NULL,
                    component TEXT NOT NULL,
                    operation TEXT NOT NULL,
                    duration_ms REAL NOT NULL,
                    status TEXT NOT NULL,
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    session_id TEXT,
                    job_id INTEGER
                );
                CREATE INDEX IF NOT EXISTS idx_timings_timestamp ON timings(timestamp DESC);
                CREATE INDEX IF NOT EXISTS idx_timings_operation ON timings(component,operation,timestamp DESC);
                CREATE TABLE IF NOT EXISTS execution_runs (
                    id TEXT PRIMARY KEY,
                    kind TEXT NOT NULL CHECK(kind IN ('ingestion','retrieval')),
                    label TEXT NOT NULL,
                    status TEXT NOT NULL,
                    subject_id TEXT NOT NULL DEFAULT '',
                    started_at REAL NOT NULL,
                    completed_at REAL,
                    duration_ms REAL,
                    summary_json TEXT NOT NULL DEFAULT '{}',
                    session_id TEXT,
                    job_id INTEGER
                );
                CREATE INDEX IF NOT EXISTS idx_execution_runs_kind ON execution_runs(kind,id DESC);
                CREATE INDEX IF NOT EXISTS idx_execution_runs_started ON execution_runs(started_at DESC);
                CREATE TABLE IF NOT EXISTS execution_steps (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    execution_id TEXT NOT NULL REFERENCES execution_runs(id) ON DELETE CASCADE,
                    sequence INTEGER NOT NULL,
                    component TEXT NOT NULL,
                    name TEXT NOT NULL,
                    detail TEXT NOT NULL DEFAULT '',
                    status TEXT NOT NULL,
                    started_at REAL NOT NULL,
                    completed_at REAL NOT NULL,
                    duration_ms REAL NOT NULL,
                    metadata_json TEXT NOT NULL DEFAULT '{}'
                );
                CREATE UNIQUE INDEX IF NOT EXISTS idx_execution_steps_sequence ON execution_steps(execution_id,sequence);
                CREATE INDEX IF NOT EXISTS idx_execution_steps_run ON execution_steps(execution_id,id);
                """
            )
            self._ensure_job_columns(connection)
            self._ensure_log_columns(connection)
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_logs_category "
                "ON logs(category,subcategory,timestamp DESC)"
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_logs_interaction "
                "ON logs(interaction_id,id)"
            )
            now = time.time()
            connection.execute(
                """
                INSERT OR IGNORE INTO session_agent_state(session_id,revision,state_json,updated_at)
                SELECT id,0,'{}',? FROM sessions
                """,
                (now,),
            )
            connection.execute(
                """
                UPDATE execution_runs
                SET status='interrupted', completed_at=?, duration_ms=(?-started_at)*1000
                WHERE status='running'
                """,
                (now, now),
            )
            # The retired evaluation tables and the evaluation settings row are removed.
            connection.executescript(
                """
                DROP TABLE IF EXISTS evaluation_results;
                DROP TABLE IF EXISTS evaluation_runs;
                DROP TABLE IF EXISTS evaluation_cases;
                DROP TABLE IF EXISTS ingestion_evaluation_results;
                DROP TABLE IF EXISTS ingestion_evaluation_runs;
                DELETE FROM settings WHERE section = 'evaluation';
                """
            )
            for section, value in DEFAULT_SETTINGS.items():
                connection.execute(
                    "INSERT OR IGNORE INTO settings(section,value_json,updated_at) VALUES(?,?,?)",
                    (section, json.dumps(value), now),
                )
            self._prune_telemetry(connection, env_int("LOG_RETENTION_DAYS", DEFAULT_LOG_RETENTION_DAYS), now)

    @staticmethod
    def _prune_telemetry(connection, days: int, now: float) -> int:
        """Delete logs, model-call records, timings, and finished executions older than `days`. 0 keeps all."""
        if days <= 0:
            return 0
        cutoff = now - days * 86400
        removed = connection.execute("DELETE FROM logs WHERE timestamp < ?", (cutoff,)).rowcount
        removed += connection.execute("DELETE FROM timings WHERE timestamp < ?", (cutoff,)).rowcount
        old_runs = "SELECT id FROM execution_runs WHERE started_at < ? AND status != 'running'"
        connection.execute(f"DELETE FROM execution_steps WHERE execution_id IN ({old_runs})", (cutoff,))
        removed += connection.execute(f"DELETE FROM execution_runs WHERE id IN ({old_runs})", (cutoff,)).rowcount
        return removed

    @staticmethod
    def _ensure_job_columns(connection) -> None:
        columns = {row["name"] for row in connection.execute("PRAGMA table_info(jobs)")}
        migrations = {
            "stage": "stage TEXT NOT NULL DEFAULT ''",
            "progress_current": "progress_current INTEGER NOT NULL DEFAULT 0",
            "progress_total": "progress_total INTEGER NOT NULL DEFAULT 100",
        }
        for name, definition in migrations.items():
            if name not in columns:
                connection.execute(f"ALTER TABLE jobs ADD COLUMN {definition}")

    @classmethod
    def _ensure_log_columns(cls, connection) -> None:
        columns = {row["name"] for row in connection.execute("PRAGMA table_info(logs)")}
        migrations = {
            "category": "category TEXT NOT NULL DEFAULT 'internal'",
            "subcategory": "subcategory TEXT NOT NULL DEFAULT ''",
            "source_component": "source_component TEXT NOT NULL DEFAULT ''",
            "target_component": "target_component TEXT NOT NULL DEFAULT ''",
            "interaction_id": "interaction_id TEXT NOT NULL DEFAULT ''",
            "duration_ms": "duration_ms REAL",
            "status": "status TEXT NOT NULL DEFAULT ''",
        }
        for name, definition in migrations.items():
            if name not in columns:
                connection.execute(f"ALTER TABLE logs ADD COLUMN {definition}")
        rows = connection.execute(
            "SELECT id,component,event,level FROM logs "
            "WHERE subcategory='' OR source_component='' OR status=''"
        ).fetchall()
        for row in rows:
            category, subcategory, source, target = cls._classify_log(
                str(row["component"]), str(row["event"])
            )
            connection.execute(
                """
                UPDATE logs SET
                    category=CASE WHEN category='' OR category='internal' THEN ? ELSE category END,
                    subcategory=CASE WHEN subcategory='' THEN ? ELSE subcategory END,
                    source_component=CASE WHEN source_component='' THEN ? ELSE source_component END,
                    target_component=CASE WHEN target_component='' THEN ? ELSE target_component END,
                    status=CASE WHEN status='' THEN ? ELSE status END
                WHERE id=?
                """,
                (
                    category,
                    subcategory,
                    source,
                    target,
                    "error" if str(row["level"]).lower() == "error" else "success",
                    int(row["id"]),
                ),
            )

    # -- sessions and memory ---------------------------------------------
    def create_session(self, title: str = "New session") -> dict:
        session_id = f"session_{uuid.uuid4().hex}"
        now = time.time()
        with self._write_lock, self.connect() as connection:
            connection.execute(
                "INSERT INTO sessions(id,title,created_at,updated_at) VALUES(?,?,?,?)",
                (session_id, title.strip() or "New session", now, now),
            )
            connection.execute(
                "INSERT INTO session_memory(session_id,summary,updated_at) VALUES(?,?,?)",
                (session_id, "", now),
            )
            connection.execute(
                "INSERT INTO session_agent_state(session_id,revision,state_json,updated_at) VALUES(?,0,'{}',?)",
                (session_id, now),
            )
        self.log("info", "session", "created", f"Created session {session_id}", session_id=session_id)
        return self.session(session_id)

    def sessions(self) -> list[dict]:
        with self.connect() as connection:
            rows = connection.execute(
                """
                SELECT s.*, (SELECT count(*) FROM messages m WHERE m.session_id=s.id) AS message_count
                FROM sessions s ORDER BY s.updated_at DESC
                """
            ).fetchall()
        return [dict(row) for row in rows]

    def session(self, session_id: str) -> dict:
        with self.connect() as connection:
            row = connection.execute("SELECT * FROM sessions WHERE id=?", (session_id,)).fetchone()
        if row is None:
            raise ValueError("Session not found.")
        return dict(row)

    def rename_session(self, session_id: str, title: str) -> dict:
        clean = title.strip()
        if not clean:
            raise ValueError("Session title is required.")
        with self._write_lock, self.connect() as connection:
            cursor = connection.execute(
                "UPDATE sessions SET title=?,updated_at=? WHERE id=?", (clean, time.time(), session_id)
            )
        if cursor.rowcount == 0:
            raise ValueError("Session not found.")
        return self.session(session_id)

    def delete_session(self, session_id: str) -> None:
        with self._write_lock, self.connect() as connection:
            cursor = connection.execute("DELETE FROM sessions WHERE id=?", (session_id,))
        if cursor.rowcount == 0:
            raise ValueError("Session not found.")
        self.log("info", "session", "deleted", f"Deleted session {session_id}")

    def add_message(self, session_id: str, role: str, content: str, metadata: dict | None = None) -> dict:
        if role not in {"user", "assistant", "system", "tool"}:
            raise ValueError("Invalid message role.")
        now = time.time()
        with self._write_lock, self.connect() as connection:
            cursor = connection.execute(
                "INSERT INTO messages(session_id,role,content,metadata_json,created_at) VALUES(?,?,?,?,?)",
                (session_id, role, content, json.dumps(metadata or {}, ensure_ascii=False), now),
            )
            connection.execute("UPDATE sessions SET updated_at=? WHERE id=?", (now, session_id))
            row = connection.execute("SELECT * FROM messages WHERE id=?", (cursor.lastrowid,)).fetchone()
        return self._message_payload(row)

    def save_feedback(self, message_id: int, rating: str, note: str = "") -> dict:
        """Mark one assistant answer right ("up") or wrong ("down"); a second mark replaces the first."""
        if rating not in {"up", "down"}:
            raise ValueError('rating must be "up" or "down".')
        with self._write_lock, self.connect() as connection:
            row = connection.execute("SELECT id FROM messages WHERE id=? AND role='assistant'", (message_id,)).fetchone()
            if row is None:
                raise LookupError(f"Message {message_id} not found.")
            connection.execute(
                """
                INSERT INTO message_feedback(message_id,rating,note,created_at) VALUES(?,?,?,?)
                ON CONFLICT(message_id) DO UPDATE SET rating=excluded.rating,note=excluded.note,created_at=excluded.created_at
                """,
                (message_id, rating, str(note or "")[:2000], time.time()),
            )
        return self.feedback_item(message_id)

    def feedback_item(self, message_id: int) -> dict:
        items = self._feedback_rows("WHERE f.message_id=?", (message_id,))
        if not items:
            raise LookupError(f"Message {message_id} not found.")
        return items[0]

    def feedback(self, rating: str | None = None, limit: int = 200) -> list[dict]:
        """Marked answers, newest first, with the question before each and the sources it cited (no chunk text)."""
        if rating not in {None, "up", "down"}:
            raise ValueError('rating must be "up" or "down".')
        where, args = ("WHERE f.rating=?", (rating,)) if rating else ("", ())
        return self._feedback_rows(where, args, max(1, min(int(limit), 1000)))

    def correction_rate(self, window: int = CORRECTION_WINDOW) -> dict:
        """AI-11: the share of the latest rated answers that the owner marked down, against the review threshold."""
        with self.connect() as connection:
            ratings = [row[0] for row in connection.execute(
                "SELECT rating FROM message_feedback ORDER BY created_at DESC, message_id DESC LIMIT ?", (max(1, int(window)),))]
        down = ratings.count("down")
        rate = round(down / len(ratings), 4) if ratings else None
        return {"rated": len(ratings), "down": down, "rate": rate, "window": window,
                "threshold": CORRECTION_THRESHOLD, "review_needed": rate is not None and rate > CORRECTION_THRESHOLD}

    def _feedback_rows(self, where: str, args: tuple, limit: int = 1) -> list[dict]:
        with self.connect() as connection:
            rows = connection.execute(
                f"""
                SELECT f.message_id, f.rating, f.note, f.created_at, m.session_id, m.content AS answer,
                       m.metadata_json,
                       (SELECT q.content FROM messages q WHERE q.session_id=m.session_id AND q.id<m.id AND q.role='user'
                        ORDER BY q.id DESC LIMIT 1) AS question
                FROM message_feedback f JOIN messages m ON m.id=f.message_id
                {where} ORDER BY f.created_at DESC, f.message_id DESC LIMIT ?
                """,
                (*args, limit),
            ).fetchall()
        items = []
        for row in rows:
            cited = json.loads(row["metadata_json"] or "{}").get("sources") or []
            items.append({
                "message_id": row["message_id"], "session_id": row["session_id"], "rating": row["rating"],
                "note": row["note"], "question": row["question"] or "", "answer": row["answer"],
                "sources": [{key: source.get(key) for key in ("asset_id", "asset_name", "unit_id", "title")}
                            for source in cited if isinstance(source, dict)],
                "created_at": row["created_at"],
            })
        return items

    def messages(self, session_id: str, limit: int = 200) -> list[dict]:
        self.session(session_id)
        with self.connect() as connection:
            rows = connection.execute(
                "SELECT m.*, f.rating AS rating FROM messages m LEFT JOIN message_feedback f ON f.message_id=m.id "
                "WHERE m.session_id=? ORDER BY m.id DESC LIMIT ?",
                (session_id, max(1, min(int(limit), 1000))),
            ).fetchall()
        return [self._message_payload(row) for row in reversed(rows)]

    def memory(self, session_id: str) -> str:
        with self.connect() as connection:
            row = connection.execute(
                "SELECT summary FROM session_memory WHERE session_id=?", (session_id,)
            ).fetchone()
        return str(row["summary"] or "") if row else ""

    def refresh_memory(self, session_id: str, message_limit: int = 16, max_chars: int = 7000) -> str:
        messages = self.messages(session_id, message_limit)
        summary = "\n".join(
            f"{item['role'].title()}: {item['content']}" for item in messages if item["role"] in {"user", "assistant"}
        )[-max_chars:]
        with self._write_lock, self.connect() as connection:
            connection.execute(
                """
                INSERT INTO session_memory(session_id,summary,updated_at) VALUES(?,?,?)
                ON CONFLICT(session_id) DO UPDATE SET summary=excluded.summary,updated_at=excluded.updated_at
                """,
                (session_id, summary, time.time()),
            )
        return summary

    def agent_state(self, session_id: str) -> dict:
        self.session(session_id)
        with self.connect() as connection:
            row = connection.execute(
                "SELECT revision,state_json FROM session_agent_state WHERE session_id=?", (session_id,)
            ).fetchone()
        if row is None:
            return {"revision": 0}
        try:
            state = json.loads(row["state_json"] or "{}")
        except json.JSONDecodeError:
            state = {}
        if not isinstance(state, dict):
            state = {}
        state["revision"] = int(row["revision"] or 0)
        return state

    def save_agent_state(self, session_id: str, state: dict, expected_revision: int) -> dict:
        """Commit semantic session state with optimistic concurrency control."""
        clean_state = dict(state or {})
        clean_state.pop("revision", None)
        next_revision = max(0, int(expected_revision)) + 1
        now = time.time()
        with self._write_lock, self.connect() as connection:
            cursor = connection.execute(
                """
                UPDATE session_agent_state
                SET revision=?,state_json=?,updated_at=?
                WHERE session_id=? AND revision=?
                """,
                (
                    next_revision, json.dumps(clean_state, ensure_ascii=False), now,
                    session_id, max(0, int(expected_revision)),
                ),
            )
            if cursor.rowcount == 0:
                if connection.execute("SELECT 1 FROM sessions WHERE id=?", (session_id,)).fetchone() is None:
                    raise ValueError("Session not found.")
                raise RuntimeError("Session state changed while this turn was running; retry the message.")
        return {**clean_state, "revision": next_revision}

    @staticmethod
    def _message_payload(row) -> dict:
        item = dict(row)
        try:
            item["metadata"] = json.loads(item.pop("metadata_json") or "{}")
        except json.JSONDecodeError:
            item["metadata"] = {}
        return item

    # -- settings ---------------------------------------------------------
    def settings(self) -> dict:
        with self.connect() as connection:
            rows = connection.execute("SELECT section,value_json FROM settings").fetchall()
        values = {row["section"]: json.loads(row["value_json"]) for row in rows}
        return {
            section: {
                key: values.get(section, {}).get(key, default)
                for key, default in defaults.items()
            }
            for section, defaults in DEFAULT_SETTINGS.items()
        }

    def update_settings(self, payload: dict) -> dict:
        current = self.settings()
        now = time.time()
        with self._write_lock, self.connect() as connection:
            for section in DEFAULT_SETTINGS:
                changes = payload.get(section)
                if not isinstance(changes, dict):
                    continue
                merged = {**current[section], **changes}
                connection.execute(
                    """
                    INSERT INTO settings(section,value_json,updated_at) VALUES(?,?,?)
                    ON CONFLICT(section) DO UPDATE SET value_json=excluded.value_json,updated_at=excluded.updated_at
                    """,
                    (section, json.dumps(merged), now),
                )
        self.log("info", "settings", "updated", "Runtime settings updated", context=payload)
        return self.settings()

    # -- jobs -------------------------------------------------------------
    def create_job(self, job_type: str, detail: str) -> int:
        now = time.time()
        with self._write_lock, self.connect() as connection:
            cursor = connection.execute(
                """
                INSERT INTO jobs(type,status,stage,detail,progress_current,progress_total,created_at,updated_at)
                VALUES(?,'queued','queued',?,0,100,?,?)
                """,
                (job_type, detail, now, now),
            )
            return int(cursor.lastrowid)

    def update_job(
        self,
        job_id: int,
        status: str,
        *,
        stage: str | None = None,
        detail: str | None = None,
        error: str | None = None,
        result: dict | None = None,
        progress_current: int | None = None,
        progress_total: int | None = None,
    ) -> None:
        fields = ["status=?", "updated_at=?"]
        values: list[Any] = [status, time.time()]
        for column, value in (("stage", stage), ("detail", detail), ("error", error)):
            if value is not None:
                fields.append(f"{column}=?")
                values.append(str(value))
        if result is not None:
            fields.append("result=?")
            values.append(json.dumps(result, ensure_ascii=False))
        if progress_current is not None:
            fields.append("progress_current=?")
            values.append(max(0, int(progress_current)))
        if progress_total is not None:
            fields.append("progress_total=?")
            values.append(max(1, int(progress_total)))
        values.append(int(job_id))
        with self._write_lock, self.connect() as connection:
            connection.execute(f"UPDATE jobs SET {', '.join(fields)} WHERE id=?", values)

    def jobs(self, limit: int = 100) -> list[dict]:
        with self.connect() as connection:
            rows = connection.execute(
                "SELECT * FROM jobs ORDER BY id DESC LIMIT ?", (max(1, min(int(limit), 1000)),)
            ).fetchall()
        return [self._job_payload(row) for row in rows]

    def job(self, job_id: int) -> dict:
        with self.connect() as connection:
            row = connection.execute("SELECT * FROM jobs WHERE id=?", (int(job_id),)).fetchone()
        if row is None:
            raise ValueError("Job not found.")
        return self._job_payload(row)

    @staticmethod
    def _job_payload(row) -> dict:
        item = dict(row)
        try:
            item["result"] = json.loads(item.get("result") or "{}")
        except json.JSONDecodeError:
            item["result"] = {}
        total = max(1, int(item.get("progress_total") or 100))
        item["progress_percent"] = round(min(100, (int(item.get("progress_current") or 0) / total) * 100), 1)
        return item

    # -- logs -------------------------------------------------------------
    def log(
        self,
        level: str,
        component: str,
        event: str,
        message: str,
        *,
        context: dict | None = None,
        session_id: str | None = None,
        job_id: int | None = None,
        category: str | None = None,
        subcategory: str | None = None,
        source_component: str | None = None,
        target_component: str | None = None,
        interaction_id: str | None = None,
        duration_ms: float | None = None,
        status: str | None = None,
    ) -> int:
        default_category, default_subcategory, default_source, default_target = (
            self._classify_log(component, event)
        )
        category = str(category or default_category)
        full = _is_model_content(category, component, source_component, target_component)
        message, context = _scrub(message, full), _scrub(context, full)
        with self._write_lock, self.connect() as connection:
            cursor = connection.execute(
                """
                INSERT INTO logs(
                    timestamp,level,component,event,message,context_json,session_id,job_id,
                    category,subcategory,source_component,target_component,interaction_id,
                    duration_ms,status
                )
                VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                """,
                (
                    time.time(),
                    level.lower(),
                    component,
                    event,
                    message,
                    json.dumps(context or {}, default=str),
                    session_id,
                    job_id,
                    category,
                    str(subcategory or default_subcategory),
                    str(source_component or default_source),
                    str(target_component or default_target),
                    str(interaction_id or ""),
                    None if duration_ms is None else max(0.0, float(duration_ms)),
                    str(
                        status
                        or ("error" if level.lower() == "error" else "success")
                    ),
                ),
            )
            return int(cursor.lastrowid)

    def log_interaction(
        self,
        *,
        category: str,
        subcategory: str,
        source_component: str,
        target_component: str,
        event: str,
        message: str,
        duration_ms: float | None = None,
        status: str = "success",
        context: dict | None = None,
        interaction_id: str = "",
        execution_id: str | None = None,
        session_id: str | None = None,
        job_id: int | None = None,
        level: str | None = None,
    ) -> int:
        values = dict(context or {})
        if execution_id:
            values.setdefault("execution_id", execution_id)
            with self.connect() as connection:
                run = connection.execute(
                    "SELECT session_id,job_id FROM execution_runs WHERE id=?",
                    (execution_id,),
                ).fetchone()
            if run:
                session_id = session_id or run["session_id"]
                job_id = job_id if job_id is not None else run["job_id"]
        return self.log(
            level or ("error" if status == "error" else "info"),
            source_component,
            event,
            message,
            context=values,
            session_id=session_id,
            job_id=job_id,
            category=category,
            subcategory=subcategory,
            source_component=source_component,
            target_component=target_component,
            interaction_id=interaction_id,
            duration_ms=duration_ms,
            status=status,
        )

    def logs(
        self,
        limit: int = 500,
        *,
        level: str | None = None,
        component: str | None = None,
        category: str | None = None,
        subcategory: str | None = None,
        source_component: str | None = None,
        target_component: str | None = None,
        status: str | None = None,
        interaction_id: str | None = None,
        job_id: int | None = None,
        search: str | None = None,
        summary: bool = False,
    ) -> list[dict]:
        clauses, values = [], []
        for column, value in (
            ("level", level),
            ("component", component),
            ("category", category),
            ("subcategory", subcategory),
            ("source_component", source_component),
            ("target_component", target_component),
            ("status", status),
            ("interaction_id", interaction_id),
            ("job_id", job_id),
        ):
            if value not in {None, ""}:
                clauses.append(f"{column}=?")
                values.append(value)
        if search:
            clauses.append(
                "(message LIKE ? OR event LIKE ? OR context_json LIKE ? "
                "OR source_component LIKE ? OR target_component LIKE ? "
                "OR interaction_id LIKE ?)"
            )
            pattern = f"%{search}%"
            values.extend([pattern] * 6)
        where = "WHERE " + " AND ".join(clauses) if clauses else ""
        values.append(max(1, min(int(limit), 5000)))
        with self.connect() as connection:
            rows = connection.execute(
                f"SELECT * FROM logs {where} ORDER BY id DESC LIMIT ?", values
            ).fetchall()
        result = []
        for row in rows:
            item = dict(row)
            try:
                raw_context = item.pop("context_json") or "{}"
                parsed = json.loads(raw_context)
                item["context"] = (
                    {"keys": list(parsed)[:30], "characters": len(raw_context)} if summary and parsed else parsed
                )
                item["context_summary"] = bool(summary and parsed)
            except json.JSONDecodeError:
                item["context"] = {}
            result.append(item)
        return result

    def log_facets(self) -> dict:
        with self.connect() as connection:
            rows = connection.execute(
                """
                SELECT category,subcategory,source_component,target_component,component,status
                FROM logs
                GROUP BY category,subcategory,source_component,target_component,component,status
                ORDER BY category,subcategory,source_component,target_component,component,status
                """
            ).fetchall()
        categories: set[str] = set()
        components: set[str] = set()
        sources: set[str] = set()
        targets: set[str] = set()
        statuses: set[str] = set()
        subcategories: dict[str, set[str]] = {}
        for row in rows:
            category = str(row["category"] or "internal")
            subcategory = str(row["subcategory"] or "")
            categories.add(category)
            if subcategory:
                subcategories.setdefault(category, set()).add(subcategory)
            if row["component"]:
                components.add(str(row["component"]))
            if row["source_component"]:
                sources.add(str(row["source_component"]))
            if row["target_component"]:
                targets.add(str(row["target_component"]))
            if row["status"]:
                statuses.add(str(row["status"]))
        return {
            "categories": sorted(categories),
            "subcategories": {
                key: sorted(values) for key, values in sorted(subcategories.items())
            },
            "components": sorted(components),
            "sources": sorted(sources),
            "targets": sorted(targets),
            "statuses": sorted(statuses),
        }

    @staticmethod
    def _classify_log(component: str, event: str) -> tuple[str, str, str, str]:
        name = str(component or "system").strip().lower()
        action = str(event or "event").strip().lower()
        databases = {"postgres", "postgresql", "neo4j", "qdrant", "minio", "sqlite"}
        if name == "llm":
            return "llm", action, "application", "lmstudio"
        if name == "http":
            return "frontend_api", "api", "frontend", "api"
        if action.startswith("mcp_") or name in {"mcp", "tool"}:
            tool = action.removeprefix("mcp_") or name
            return "tool", tool, "lmstudio", "mcp"
        if name in databases:
            return "database", name, "storage", name
        return "internal", name, name, "runtime"

    def _append_sqlite_interaction(
        self, operation: str, duration_ms: float, status: str
    ) -> None:
        try:
            connection = sqlite3.connect(self.path, timeout=10)
            connection.execute(SYNCHRONOUS_PRAGMA)
            connection.execute(
                """
                INSERT INTO logs(
                    timestamp,level,component,event,message,context_json,session_id,job_id,
                    category,subcategory,source_component,target_component,interaction_id,
                    duration_ms,status
                )
                VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                """,
                (
                    time.time(),
                    "error" if status == "error" else "info",
                    "sqlite",
                    str(operation or "transaction"),
                    f"Runtime SQLite {operation or 'transaction'} {status} in {duration_ms:.2f} ms",
                    json.dumps({"database": self.path.name}, ensure_ascii=False),
                    None,
                    None,
                    "database",
                    "sqlite",
                    "runtime_store",
                    f"sqlite:{self.path.name}",
                    "",
                    max(0.0, float(duration_ms)),
                    status,
                ),
            )
            connection.commit()
            connection.close()
        except Exception:
            pass

    def log_entry(self, log_id: int) -> dict:
        with self.connect() as connection:
            row = connection.execute("SELECT * FROM logs WHERE id=?", (int(log_id),)).fetchone()
        if row is None:
            raise ValueError("Log entry not found.")
        item = dict(row)
        try:
            item["context"] = json.loads(item.pop("context_json") or "{}")
        except json.JSONDecodeError:
            item["context"] = {}
        return item

    # -- ingestion and retrieval executions ------------------------------
    def start_execution(
        self,
        kind: str,
        label: str,
        *,
        subject_id: str = "",
        session_id: str | None = None,
        job_id: int | None = None,
        metadata: dict | None = None,
    ) -> str:
        if kind not in {"ingestion", "retrieval"}:
            raise ValueError("Execution kind must be ingestion or retrieval.")
        execution_id = f"{kind}_{uuid.uuid4().hex}"
        started_at = time.time()
        with self._write_lock, self.connect() as connection:
            connection.execute(
                """
                INSERT INTO execution_runs(
                    id,kind,label,status,subject_id,started_at,summary_json,session_id,job_id
                ) VALUES(?,?,?,?,?,?,?,?,?)
                """,
                (
                    execution_id, kind, str(label or kind)[:500], "running", str(subject_id or "")[:500],
                    started_at, json.dumps(metadata or {}, ensure_ascii=False, default=str), session_id, job_id,
                ),
            )
        return execution_id

    def record_execution_step(
        self,
        execution_id: str,
        component: str,
        name: str,
        duration_ms: float,
        *,
        status: str = "success",
        detail: str = "",
        metadata: dict | None = None,
        started_at: float | None = None,
        category: str | None = None,
        subcategory: str | None = None,
        source_component: str | None = None,
        target_component: str | None = None,
        interaction_id: str = "",
        mirror_log: bool = True,
    ) -> int:
        duration = max(0.0, float(duration_ms))
        completed_at = time.time()
        started = float(started_at) if started_at is not None else completed_at - (duration / 1000)
        default_category, default_subcategory, default_source, default_target = (
            self._classify_log(component, name)
        )
        full = _is_model_content(category or default_category, component, source_component, target_component)
        detail = _scrub(detail, full)
        metadata = _scrub(metadata or {}, full)
        context = {
            "execution_id": execution_id,
            "duration_ms": round(duration, 3),
            "status": status,
            **metadata,
        }
        encoded = json.dumps(context, ensure_ascii=False, default=str)
        with self._write_lock, self.connect() as connection:
            run = connection.execute(
                "SELECT kind,session_id,job_id FROM execution_runs WHERE id=?", (execution_id,)
            ).fetchone()
            if run is None:
                raise ValueError("Execution not found.")
            sequence = int(connection.execute(
                "SELECT COALESCE(MAX(sequence),0)+1 AS value FROM execution_steps WHERE execution_id=?",
                (execution_id,),
            ).fetchone()["value"])
            cursor = connection.execute(
                """
                INSERT INTO execution_steps(
                    execution_id,sequence,component,name,detail,status,started_at,completed_at,duration_ms,metadata_json
                ) VALUES(?,?,?,?,?,?,?,?,?,?)
                """,
                (
                    execution_id, sequence, component, name, detail, status, started,
                    completed_at, duration, json.dumps(metadata, ensure_ascii=False, default=str),
                ),
            )
            connection.execute(
                """
                INSERT INTO timings(timestamp,component,operation,duration_ms,status,metadata_json,session_id,job_id)
                VALUES(?,?,?,?,?,?,?,?)
                """,
                (completed_at, component, name, duration, status, encoded, run["session_id"], run["job_id"]),
            )
            if mirror_log:
                connection.execute(
                    """
                    INSERT INTO logs(
                        timestamp,level,component,event,message,context_json,session_id,job_id,
                        category,subcategory,source_component,target_component,interaction_id,
                        duration_ms,status
                    )
                    VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                    """,
                    (
                        completed_at,
                        "info" if status == "success" else "error",
                        component,
                        name,
                        _scrub(f"{detail or name} {status} in {duration:.2f} ms", full),
                        encoded,
                        run["session_id"],
                        run["job_id"],
                        str(category or default_category),
                        str(subcategory or default_subcategory),
                        str(source_component or default_source),
                        str(target_component or default_target),
                        str(interaction_id or ""),
                        duration,
                        status,
                    ),
                )
            return int(cursor.lastrowid)

    def complete_execution(
        self,
        execution_id: str,
        *,
        status: str = "complete",
        subject_id: str | None = None,
        summary: dict | None = None,
    ) -> dict:
        completed_at = time.time()
        with self._write_lock, self.connect() as connection:
            row = connection.execute(
                "SELECT started_at,subject_id,summary_json FROM execution_runs WHERE id=?", (execution_id,)
            ).fetchone()
            if row is None:
                raise ValueError("Execution not found.")
            existing = json.loads(row["summary_json"] or "{}")
            existing.update(summary or {})
            connection.execute(
                """
                UPDATE execution_runs
                SET status=?, subject_id=?, completed_at=?, duration_ms=?, summary_json=?
                WHERE id=?
                """,
                (
                    status, str(subject_id if subject_id is not None else row["subject_id"])[:500],
                    completed_at, max(0.0, (completed_at - float(row["started_at"])) * 1000),
                    json.dumps(existing, ensure_ascii=False, default=str), execution_id,
                ),
            )
        return self.execution(execution_id)

    def executions(
        self,
        kind: str,
        limit: int = 200,
        *,
        status: str | None = None,
        search: str | None = None,
    ) -> list[dict]:
        if kind not in {"ingestion", "retrieval"}:
            raise ValueError("Execution kind must be ingestion or retrieval.")
        clauses = ["r.kind=?"]
        values: list[Any] = [kind]
        if status:
            clauses.append("r.status=?")
            values.append(status)
        if search:
            clauses.append("(r.label LIKE ? OR r.subject_id LIKE ? OR r.summary_json LIKE ?)")
            pattern = f"%{search}%"
            values.extend([pattern, pattern, pattern])
        values.append(max(1, min(int(limit), 2000)))
        with self.connect() as connection:
            rows = connection.execute(
                f"""
                SELECT r.*, count(s.id) AS step_count
                FROM execution_runs r LEFT JOIN execution_steps s ON s.execution_id=r.id
                WHERE {' AND '.join(clauses)}
                GROUP BY r.id ORDER BY r.started_at DESC LIMIT ?
                """,
                values,
            ).fetchall()
        return [self._execution_payload(row) for row in rows]

    def execution(self, execution_id: str) -> dict:
        with self.connect() as connection:
            row = connection.execute(
                """
                SELECT r.*, count(s.id) AS step_count
                FROM execution_runs r LEFT JOIN execution_steps s ON s.execution_id=r.id
                WHERE r.id=? GROUP BY r.id
                """,
                (execution_id,),
            ).fetchone()
            if row is None:
                raise ValueError("Execution not found.")
            steps = connection.execute(
                "SELECT * FROM execution_steps WHERE execution_id=? ORDER BY sequence,id", (execution_id,)
            ).fetchall()
        result = self._execution_payload(row)
        result["steps"] = [self._execution_step_payload(step) for step in steps]
        return result

    @staticmethod
    def _execution_payload(row) -> dict:
        item = dict(row)
        try:
            item["summary"] = json.loads(item.pop("summary_json") or "{}")
        except json.JSONDecodeError:
            item["summary"] = {}
        return item

    @staticmethod
    def _execution_step_payload(row) -> dict:
        item = dict(row)
        try:
            item["metadata"] = json.loads(item.pop("metadata_json") or "{}")
        except json.JSONDecodeError:
            item["metadata"] = {}
        return item

    # -- performance telemetry ------------------------------------------
    def record_timing(
        self,
        component: str,
        operation: str,
        duration_ms: float,
        *,
        status: str = "success",
        metadata: dict | None = None,
        session_id: str | None = None,
        job_id: int | None = None,
        category: str | None = None,
        subcategory: str | None = None,
        source_component: str | None = None,
        target_component: str | None = None,
        interaction_id: str = "",
        mirror_log: bool = True,
    ) -> int:
        timestamp = time.time()
        duration = max(0.0, float(duration_ms))
        default_category, default_subcategory, default_source, default_target = (
            self._classify_log(component, operation)
        )
        full = _is_model_content(category or default_category, component, source_component, target_component)
        context = {"duration_ms": round(duration, 3), "status": status, **_scrub(metadata or {}, full)}
        encoded = json.dumps(context, ensure_ascii=False, default=str)
        with self._write_lock, self.connect() as connection:
            cursor = connection.execute(
                """
                INSERT INTO timings(timestamp,component,operation,duration_ms,status,metadata_json,session_id,job_id)
                VALUES(?,?,?,?,?,?,?,?)
                """,
                (timestamp, component, operation, duration, status, encoded, session_id, job_id),
            )
            if mirror_log:
                connection.execute(
                    """
                    INSERT INTO logs(
                        timestamp,level,component,event,message,context_json,session_id,job_id,
                        category,subcategory,source_component,target_component,interaction_id,
                        duration_ms,status
                    )
                    VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                    """,
                    (
                        timestamp,
                        "info" if status == "success" else "error",
                        component,
                        "timing",
                        _scrub(f"{operation} {status} in {duration:.2f} ms", full),
                        encoded,
                        session_id,
                        job_id,
                        str(category or default_category),
                        str(subcategory or default_subcategory),
                        str(source_component or default_source),
                        str(target_component or default_target),
                        str(interaction_id or ""),
                        duration,
                        status,
                    ),
                )
            return int(cursor.lastrowid)

    def timings(
        self,
        limit: int = 1000,
        *,
        component: str | None = None,
        operation: str | None = None,
        window_minutes: int = 60,
    ) -> list[dict]:
        clauses = ["timestamp>=?"]
        values: list[Any] = [time.time() - max(1, int(window_minutes)) * 60]
        if component:
            clauses.append("component=?")
            values.append(component)
        if operation:
            clauses.append("operation=?")
            values.append(operation)
        values.append(max(1, min(int(limit), 10000)))
        with self.connect() as connection:
            rows = connection.execute(
                f"SELECT * FROM timings WHERE {' AND '.join(clauses)} ORDER BY id DESC LIMIT ?", values
            ).fetchall()
        result = []
        for row in rows:
            item = dict(row)
            try:
                item["metadata"] = json.loads(item.pop("metadata_json") or "{}")
            except json.JSONDecodeError:
                item["metadata"] = {}
            result.append(item)
        return result

    def performance_summary(self, window_minutes: int = 60, limit: int = 5000) -> dict:
        rows = self.timings(limit=limit, window_minutes=window_minutes)
        grouped: dict[tuple[str, str], list[float]] = {}
        for row in rows:
            grouped.setdefault((row["component"], row["operation"]), []).append(float(row["duration_ms"]))
        groups = []
        for (component, operation), durations in grouped.items():
            stats = self._duration_stats(durations)
            groups.append({"component": component, "operation": operation, **stats})
        groups.sort(key=lambda item: item["p95_ms"], reverse=True)
        llm_usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        for row in rows:
            if row.get("component") != "llm":
                continue
            usage = (row.get("metadata") or {}).get("usage") or {}
            # LangChain usage names the counts input_tokens and output_tokens; the OpenAI form says prompt and completion.
            llm_usage["prompt_tokens"] += int(usage.get("input_tokens") or usage.get("prompt_tokens") or 0)
            llm_usage["completion_tokens"] += int(usage.get("output_tokens") or usage.get("completion_tokens") or 0)
            llm_usage["total_tokens"] += int(usage.get("total_tokens") or 0)
        return {
            "window_minutes": max(1, int(window_minutes)),
            "overall": self._duration_stats([float(row["duration_ms"]) for row in rows]),
            "groups": groups,
            "recent": rows[:200],
            "llm_usage": llm_usage,
            "correction": self.correction_rate(),
        }

    @staticmethod
    def _duration_stats(values: list[float]) -> dict:
        if not values:
            return {"count": 0, "avg_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0, "max_ms": 0.0}
        ordered = sorted(values)
        percentile = lambda fraction: ordered[min(len(ordered) - 1, max(0, round((len(ordered) - 1) * fraction)))]
        return {
            "count": len(ordered),
            "avg_ms": round(sum(ordered) / len(ordered), 2),
            "p50_ms": round(percentile(0.50), 2),
            "p95_ms": round(percentile(0.95), 2),
            "max_ms": round(ordered[-1], 2),
        }

    def clear_operational_data(self) -> None:
        with self._write_lock, self.connect() as connection:
            connection.execute("DELETE FROM messages")
            connection.execute("DELETE FROM session_memory")
            connection.execute("DELETE FROM sessions")
            connection.execute("DELETE FROM jobs")
            connection.execute("DELETE FROM logs")
            connection.execute("DELETE FROM timings")
            connection.execute("DELETE FROM execution_steps")
            connection.execute("DELETE FROM execution_runs")
