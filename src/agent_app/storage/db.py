from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import closing, contextmanager
from datetime import UTC, datetime
from decimal import Decimal
import json
import os
from pathlib import Path
import shutil
import sqlite3
from typing import TypedDict, Unpack
from uuid import uuid4

from agent_app.runtime_core.profile import (
    PROFILE_VERSION, normalize_published_at_column, normalize_text_columns, profile_cache_version,
)
from agent_app.runtime_core.tabular import validate_header_row
from agent_app.schemas import Dataset


_SCHEMA = """
CREATE TABLE IF NOT EXISTS datasets (
    session_id TEXT NOT NULL,
    dataset_id TEXT NOT NULL,
    version INTEGER NOT NULL CHECK (version > 0),
    sha256 TEXT NOT NULL,
    sheet TEXT,
    created_at_utc TEXT NOT NULL,
    PRIMARY KEY (session_id, dataset_id, version)
);

CREATE TABLE IF NOT EXISTS profile_cache (
    sha256 TEXT NOT NULL,
    sheet_key TEXT NOT NULL,
    parser_profile_id TEXT NOT NULL,
    profile_version TEXT NOT NULL,
    profile_json TEXT NOT NULL,
    created_at_utc TEXT NOT NULL,
    PRIMARY KEY (sha256, sheet_key, parser_profile_id, profile_version)
);

CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY NOT NULL,
    session_id TEXT NOT NULL,
    dataset_id TEXT,
    dataset_version INTEGER,
    status TEXT NOT NULL CHECK (
        status IN ('RUNNING', 'SUCCEEDED', 'FAILED', 'CANCELLED', 'INTERRUPTED')
    ),
    attempt INTEGER NOT NULL CHECK (attempt > 0),
    container_id TEXT,
    staging_dir TEXT,
    published_dir TEXT,
    error_code TEXT,
    error_hint TEXT,
    created_at_utc TEXT NOT NULL,
    updated_at_utc TEXT NOT NULL,
    finished_at_utc TEXT,
    CHECK ((dataset_id IS NULL) = (dataset_version IS NULL)),
    FOREIGN KEY (session_id, dataset_id, dataset_version)
        REFERENCES datasets (session_id, dataset_id, version)
);

CREATE TABLE IF NOT EXISTS artifacts (
    run_id TEXT NOT NULL REFERENCES runs (run_id),
    name TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    size_bytes INTEGER NOT NULL CHECK (size_bytes >= 0),
    path TEXT NOT NULL,
    created_at_utc TEXT NOT NULL,
    PRIMARY KEY (run_id, name)
);

CREATE TABLE IF NOT EXISTS run_dataset_refs (
    run_id TEXT NOT NULL REFERENCES runs (run_id),
    dataset_id TEXT NOT NULL,
    PRIMARY KEY (run_id, dataset_id)
);

CREATE TABLE IF NOT EXISTS sessions (
    session_id TEXT PRIMARY KEY,
    thread_id TEXT UNIQUE NOT NULL,
    title TEXT,
    created_at_utc TEXT NOT NULL,
    updated_at_utc TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS run_events (
    run_id TEXT NOT NULL REFERENCES runs (run_id),
    event_seq INTEGER NOT NULL CHECK (event_seq > 0),
    event_type TEXT NOT NULL,
    state TEXT,
    status TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    created_at_utc TEXT NOT NULL,
    PRIMARY KEY (run_id, event_seq)
);

CREATE TABLE IF NOT EXISTS pending_interrupts (
    thread_id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL,
    interrupt_id TEXT UNIQUE NOT NULL,
    checkpoint_id TEXT NOT NULL,
    source_run_id TEXT NOT NULL REFERENCES runs (run_id),
    status TEXT NOT NULL CHECK (status IN ('PENDING', 'RESUMING', 'RESOLVED', 'CANCELLED')),
    resume_run_id TEXT,
    question TEXT NOT NULL,
    dataset_refs_json TEXT NOT NULL,
    prompt_json TEXT NOT NULL,
    rag_enabled INTEGER NOT NULL DEFAULT 0 CHECK (rag_enabled IN (0, 1)),
    created_at_utc TEXT NOT NULL,
    updated_at_utc TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS session_metrics (
    session_id TEXT NOT NULL REFERENCES sessions (session_id),
    metric_id TEXT NOT NULL,
    definition_json TEXT NOT NULL,
    created_at_utc TEXT NOT NULL,
    updated_at_utc TEXT NOT NULL,
    PRIMARY KEY (session_id, metric_id)
);

CREATE TABLE IF NOT EXISTS workspace_preferences (
    profile_key TEXT PRIMARY KEY,
    preferences_json TEXT NOT NULL,
    updated_at_utc TEXT NOT NULL
);
"""

_MODEL_USAGE_TABLE = """
CREATE TABLE IF NOT EXISTS model_usage (
    usage_id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    utc_day TEXT NOT NULL,
    stage TEXT NOT NULL CHECK (stage IN ('PLAN', 'CODEGEN', 'SELF_HEAL', 'NARRATE')),
    attempt INTEGER NOT NULL CHECK (attempt > 0),
    transport_retry INTEGER NOT NULL CHECK (transport_retry IN (0, 1)),
    provider TEXT NOT NULL,
    model_alias TEXT NOT NULL,
    prompt_version TEXT NOT NULL,
    schema_version TEXT NOT NULL,
    pricing_version TEXT NOT NULL,
    usage_source TEXT NOT NULL CHECK (usage_source IN ('provider', 'estimated', 'offline_fixture')),
    input_tokens INTEGER NOT NULL CHECK (input_tokens >= 0),
    output_tokens INTEGER NOT NULL CHECK (output_tokens >= 0),
    cached_input_tokens INTEGER NOT NULL DEFAULT 0 CHECK (cached_input_tokens >= 0),
    input_tokens_observed INTEGER NOT NULL CHECK (input_tokens_observed IN (0, 1)),
    output_tokens_observed INTEGER NOT NULL CHECK (output_tokens_observed IN (0, 1)),
    cost_usd TEXT NOT NULL,
    billed INTEGER NOT NULL CHECK (billed IN (0, 1)),
    status TEXT NOT NULL CHECK (status IN ('reserved', 'succeeded', 'failed', 'uncertain')),
    created_at_utc TEXT NOT NULL
);
"""

_MODEL_USAGE_INDEXES = (
    "CREATE INDEX IF NOT EXISTS idx_model_usage_utc_day ON model_usage (utc_day)",
    "CREATE INDEX IF NOT EXISTS idx_model_usage_run_id ON model_usage (run_id)",
)

_DATASET_METADATA = {
    "stored_path": "TEXT",
    "byte_size": "INTEGER CHECK (byte_size >= 0)",
    "media_type": "TEXT",
    "original_name": "TEXT",
    "parser_profile_id": "TEXT NOT NULL DEFAULT 'csv_utf8_v1'",
    "header_row": "INTEGER NOT NULL DEFAULT 1 CHECK (header_row >= 1 AND header_row <= 100)",
    "text_columns_json": "TEXT NOT NULL DEFAULT '[]'",
    "published_at_column": "TEXT",
}

_RUN_METADATA_COLUMNS = (
    "published_dir", "thread_id", "question", "parent_run_id", "route",
    "verification_level", "outcome_kind", "answer_json", "trace_path", "rag_sources_json",
    "narration_json", "input_refs_json", "failure_stage",
)


class InterruptConflictError(RuntimeError):
    """The requested interrupt is stale or does not allow the requested transition."""


class DatasetInUseError(RuntimeError):
    """An unfinished run or a concurrent update conflicts with the dataset change."""


class SessionInUseError(RuntimeError):
    """An unfinished run still belongs to the session."""


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def _encode_model_cost(cost_usd: Decimal) -> str:
    if not cost_usd.is_finite() or cost_usd < 0:
        raise ValueError("Model usage cost must be finite and non-negative")
    cost = format(cost_usd, "f") if cost_usd else "0"
    return cost.rstrip("0").rstrip(".") if "." in cost else cost


class ModelUsageSummary(TypedDict):
    rows: list[sqlite3.Row]
    call_count: int
    input_tokens: int
    output_tokens: int
    cached_input_tokens: int
    observed_input_tokens: int | None
    observed_output_tokens: int | None
    cost_usd: Decimal
    transport_retries: int
    heal_round_calls: dict[int, int]
    billed_calls: int
    usage_sources: list[str]


class RunMetadata(TypedDict, total=False):
    route: str | None
    verification_level: str | None
    outcome_kind: str | None
    answer_json: str | None
    trace_path: str | Path | None
    rag_sources_json: str | None
    narration_json: str | None
    input_refs_json: str | None
    failure_stage: str | None


class RunStore:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        with closing(sqlite3.connect(self.path)) as connection:
            connection.row_factory = sqlite3.Row
            connection.execute("PRAGMA foreign_keys = ON")
            with connection:
                yield connection

    def init_db(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as connection:
            connection.executescript("BEGIN IMMEDIATE;\n" + _SCHEMA + _MODEL_USAGE_TABLE)
            columns = {row["name"] for row in connection.execute("PRAGMA table_info(datasets)")}
            for name, declaration in _DATASET_METADATA.items():
                if name not in columns:
                    connection.execute(f"ALTER TABLE datasets ADD COLUMN {name} {declaration}")
            run_columns = {row["name"] for row in connection.execute("PRAGMA table_info(runs)")}
            for name in _RUN_METADATA_COLUMNS:
                if name not in run_columns:
                    connection.execute(f"ALTER TABLE runs ADD COLUMN {name} TEXT")
            interrupt_columns = {row["name"] for row in connection.execute("PRAGMA table_info(pending_interrupts)")}
            if "rag_enabled" not in interrupt_columns:
                connection.execute(
                    "ALTER TABLE pending_interrupts ADD COLUMN rag_enabled INTEGER NOT NULL DEFAULT 0 "
                    "CHECK (rag_enabled IN (0, 1))"
                )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_runs_session_id ON runs (session_id, created_at_utc, run_id)"
            )
            usage_columns = {row["name"] for row in connection.execute("PRAGMA table_info(model_usage)")}
            usage_ddl_row = connection.execute(
                "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'model_usage'"
            ).fetchone()
            usage_ddl = usage_ddl_row["sql"] if usage_ddl_row is not None else ""
            if "input_tokens_observed" not in usage_columns or "'NARRATE'" not in usage_ddl:
                connection.execute("ALTER TABLE model_usage RENAME TO model_usage_legacy")
                connection.execute(_MODEL_USAGE_TABLE)
                if "input_tokens_observed" in usage_columns:
                    connection.execute(
                        """
                        INSERT INTO model_usage (
                            usage_id, run_id, utc_day, stage, attempt, transport_retry, provider, model_alias,
                            prompt_version, schema_version, pricing_version, usage_source, input_tokens,
                            output_tokens, input_tokens_observed, output_tokens_observed, cost_usd,
                            billed, status, created_at_utc
                        )
                        SELECT usage_id, run_id, utc_day, stage, attempt, transport_retry, provider, model_alias,
                               prompt_version, schema_version, pricing_version, usage_source, input_tokens,
                               output_tokens, input_tokens_observed, output_tokens_observed, cost_usd,
                               billed, status, created_at_utc
                        FROM model_usage_legacy
                        """
                    )
                else:
                    connection.execute(
                        """
                        INSERT INTO model_usage (
                            usage_id, run_id, utc_day, stage, attempt, transport_retry, provider, model_alias,
                            prompt_version, schema_version, pricing_version, usage_source, input_tokens,
                            output_tokens, input_tokens_observed, output_tokens_observed, cost_usd,
                            billed, status, created_at_utc
                        )
                        SELECT usage_id, run_id, utc_day, stage, attempt, transport_retry, provider, model_alias,
                               prompt_version, schema_version, pricing_version, usage_source, input_tokens,
                               output_tokens, observed, observed, cost_usd, billed, status, created_at_utc
                        FROM (
                            SELECT *, status != 'uncertain' AND (
                                usage_source IN ('provider', 'offline_fixture')
                                OR (status = 'failed' AND billed = 0 AND input_tokens = 0 AND output_tokens = 0)
                            ) AS observed
                            FROM model_usage_legacy
                        )
                        """
                    )
                connection.execute("DROP TABLE model_usage_legacy")
            usage_columns = {row["name"] for row in connection.execute("PRAGMA table_info(model_usage)")}
            if "cached_input_tokens" not in usage_columns:
                connection.execute(
                    "ALTER TABLE model_usage ADD COLUMN cached_input_tokens INTEGER NOT NULL DEFAULT 0 "
                    "CHECK (cached_input_tokens >= 0)"
                )
            for statement in _MODEL_USAGE_INDEXES:
                connection.execute(statement)

    def create_or_get_session(
        self, session_id: str, *, thread_id: str | None = None, title: str | None = None,
    ) -> sqlite3.Row:
        now = _utc_now()
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            existing = connection.execute(
                "SELECT * FROM sessions WHERE session_id = ?", (session_id,),
            ).fetchone()
            if existing is not None:
                if thread_id is not None and existing["thread_id"] != thread_id:
                    raise PermissionError("Thread does not belong to this session")
                return existing
            new_thread_id = thread_id if thread_id is not None else f"thread_{uuid4().hex}"
            row = connection.execute(
                """
                INSERT INTO sessions (session_id, thread_id, title, created_at_utc, updated_at_utc)
                VALUES (?, ?, ?, ?, ?) ON CONFLICT (thread_id) DO NOTHING RETURNING *
                """,
                (session_id, new_thread_id, title, now, now),
            ).fetchone()
            if row is None:
                raise PermissionError("Thread belongs to another session")
            return row

    def get_session(self, session_id: str) -> sqlite3.Row | None:
        with self._connect() as connection:
            return connection.execute(
                "SELECT * FROM sessions WHERE session_id = ?", (session_id,),
            ).fetchone()

    def get_session_by_thread(self, thread_id: str) -> sqlite3.Row | None:
        with self._connect() as connection:
            return connection.execute(
                "SELECT * FROM sessions WHERE thread_id = ?", (thread_id,),
            ).fetchone()

    def list_sessions(self) -> list[sqlite3.Row]:
        with self._connect() as connection:
            return connection.execute(
                "SELECT * FROM sessions ORDER BY created_at_utc ASC, rowid ASC",
            ).fetchall()

    def rename_session(
        self, session_id: str, title: str | None, *, expected_thread_id: str | None = None,
    ) -> sqlite3.Row:
        normalized = title.strip() if title is not None else None
        if normalized == "":
            normalized = None
        now = _utc_now()
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            if expected_thread_id is not None:
                row = connection.execute(
                    """
                    UPDATE sessions
                    SET title = ?, updated_at_utc = ?
                    WHERE session_id = ? AND thread_id = ?
                    RETURNING *
                    """,
                    (normalized, now, session_id, expected_thread_id),
                ).fetchone()
            else:
                row = connection.execute(
                    """
                    UPDATE sessions
                    SET title = ?, updated_at_utc = ?
                    WHERE session_id = ?
                    RETURNING *
                    """,
                    (normalized, now, session_id),
                ).fetchone()
            if row is None:
                raise LookupError("Session was not found")
            return row

    def delete_session(
        self, session_id: str, *, active_run_id: str | None = None,
    ) -> tuple[str, list[tuple[Path, str]]]:
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            session = connection.execute(
                "SELECT session_id, thread_id FROM sessions WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            if session is None:
                raise LookupError("Session was not found")
            if connection.execute(
                """
                SELECT 1 FROM runs
                WHERE session_id = ? AND (status = 'RUNNING' OR run_id = ?)
                LIMIT 1
                """,
                (session_id, active_run_id),
            ).fetchone() is not None:
                raise SessionInUseError("A running analysis belongs to this session")
            if connection.execute(
                "SELECT 1 FROM pending_interrupts WHERE session_id = ? AND status = 'RESUMING' LIMIT 1",
                (session_id,),
            ).fetchone() is not None:
                raise SessionInUseError("A clarification resume is in progress for this session")
            run_rows = connection.execute(
                "SELECT run_id, published_dir, trace_path FROM runs WHERE session_id = ?",
                (session_id,),
            ).fetchall()
            connection.execute(
                """
                DELETE FROM pending_interrupts
                WHERE session_id = ? OR source_run_id IN (SELECT run_id FROM runs WHERE session_id = ?)
                """,
                (session_id, session_id),
            )
            connection.execute(
                "DELETE FROM run_events WHERE run_id IN (SELECT run_id FROM runs WHERE session_id = ?)",
                (session_id,),
            )
            connection.execute(
                "DELETE FROM run_dataset_refs WHERE run_id IN (SELECT run_id FROM runs WHERE session_id = ?)",
                (session_id,),
            )
            artifacts = connection.execute(
                "DELETE FROM artifacts WHERE run_id IN (SELECT run_id FROM runs WHERE session_id = ?) RETURNING path",
                (session_id,),
            ).fetchall()
            connection.execute("DELETE FROM runs WHERE session_id = ?", (session_id,))
            dataset_rows = connection.execute(
                "DELETE FROM datasets WHERE session_id = ? RETURNING stored_path, sha256",
                (session_id,),
            ).fetchall()
            connection.execute("DELETE FROM session_metrics WHERE session_id = ?", (session_id,))
            connection.execute("DELETE FROM sessions WHERE session_id = ?", (session_id,))
            thread_id = str(session["thread_id"])
        for artifact in artifacts:
            Path(artifact["path"]).unlink(missing_ok=True)
        for run_row in run_rows:
            if run_row["trace_path"]:
                Path(run_row["trace_path"]).unlink(missing_ok=True)
            if run_row["published_dir"]:
                pub_dir = Path(run_row["published_dir"])
                if pub_dir.name == run_row["run_id"]:
                    shutil.rmtree(pub_dir, ignore_errors=True)
        snapshots = list(
            dict.fromkeys(
                (Path(row["stored_path"]), row["sha256"])
                for row in dataset_rows
                if row["stored_path"]
            )
        )
        return thread_id, snapshots

    def save_pending_interrupt(
        self,
        *,
        thread_id: str,
        session_id: str,
        interrupt_id: str,
        checkpoint_id: str,
        source_run_id: str,
        question: str,
        dataset_refs: list[dict[str, object]],
        prompt: dict[str, object],
        rag_enabled: bool = False,
    ) -> None:
        now = _utc_now()
        dataset_refs_json = json.dumps(dataset_refs, ensure_ascii=False, allow_nan=False)
        prompt_json = json.dumps(prompt, ensure_ascii=False, allow_nan=False)
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            source = self._require_run(connection, source_run_id, session_id)
            if source["thread_id"] is not None and source["thread_id"] != thread_id:
                raise PermissionError("Source run belongs to another thread")
            owner = connection.execute(
                "SELECT session_id FROM sessions WHERE thread_id = ?", (thread_id,),
            ).fetchone()
            if owner is not None and owner["session_id"] != session_id:
                raise PermissionError("Thread belongs to another session")
            existing = self._read_interrupt(connection, thread_id, session_id)
            if existing is not None and existing["status"] in {"PENDING", "RESUMING"}:
                raise InterruptConflictError("Thread already has an active interrupt")
            connection.execute(
                """
                INSERT INTO pending_interrupts (
                    thread_id, session_id, interrupt_id, checkpoint_id, source_run_id,
                    status, question, dataset_refs_json, prompt_json, rag_enabled, created_at_utc, updated_at_utc
                ) VALUES (?, ?, ?, ?, ?, 'PENDING', ?, ?, ?, ?, ?, ?)
                ON CONFLICT (thread_id) DO UPDATE SET
                    interrupt_id = excluded.interrupt_id, checkpoint_id = excluded.checkpoint_id,
                    source_run_id = excluded.source_run_id, status = excluded.status, resume_run_id = NULL,
                    question = excluded.question, dataset_refs_json = excluded.dataset_refs_json,
                    prompt_json = excluded.prompt_json, rag_enabled = excluded.rag_enabled,
                    created_at_utc = excluded.created_at_utc,
                    updated_at_utc = excluded.updated_at_utc
                """,
                (
                    thread_id, session_id, interrupt_id, checkpoint_id, source_run_id,
                    question, dataset_refs_json, prompt_json, int(rag_enabled), now, now,
                ),
            )

    @staticmethod
    def _read_interrupt(
        connection: sqlite3.Connection, thread_id: str, session_id: str | None = None,
    ) -> sqlite3.Row | None:
        row = connection.execute(
            "SELECT * FROM pending_interrupts WHERE thread_id = ?", (thread_id,),
        ).fetchone()
        if row is not None and session_id is not None and row["session_id"] != session_id:
            raise PermissionError("Interrupt belongs to another session")
        return row

    @classmethod
    def _require_interrupt(
        cls,
        connection: sqlite3.Connection,
        thread_id: str,
        interrupt_id: str | None,
        *,
        status: str,
        session_id: str | None = None,
    ) -> sqlite3.Row:
        row = cls._read_interrupt(connection, thread_id, session_id)
        if row is None:
            raise LookupError("Thread has no interrupt")
        if interrupt_id is not None and row["interrupt_id"] != interrupt_id:
            raise InterruptConflictError("Interrupt ID does not match the current interrupt")
        if row["status"] != status:
            raise InterruptConflictError(f"Interrupt is {row['status']}, expected {status}")
        return row

    def get_pending_interrupt(self, thread_id: str, *, session_id: str | None = None) -> sqlite3.Row | None:
        with self._connect() as connection:
            return self._read_interrupt(connection, thread_id, session_id)

    def claim_interrupt_resume(
        self,
        thread_id: str,
        *,
        session_id: str,
        interrupt_id: str,
        resume_run_id: str,
    ) -> sqlite3.Row:
        now = _utc_now()
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = self._require_interrupt(
                connection, thread_id, interrupt_id, status="PENDING", session_id=session_id,
            )
            if resume_run_id == row["source_run_id"]:
                raise InterruptConflictError("Resuming requires a new run ID")
            inserted = connection.execute(
                """
                INSERT INTO runs (
                    run_id, session_id, status, attempt, thread_id, question, parent_run_id,
                    created_at_utc, updated_at_utc
                ) VALUES (?, ?, 'RUNNING', 1, ?, ?, ?, ?, ?)
                ON CONFLICT (run_id) DO NOTHING
                """,
                (resume_run_id, session_id, thread_id, row["question"], row["source_run_id"], now, now),
            )
            if inserted.rowcount != 1:
                run = self._require_run(connection, resume_run_id, session_id)
                if (
                    run["status"] != "RUNNING" or run["thread_id"] not in {None, thread_id}
                    or run["parent_run_id"] not in {None, row["source_run_id"]}
                    or run["attempt"] != 1 or run["staging_dir"] is not None or run["container_id"] is not None
                ):
                    raise InterruptConflictError("Resume run ID is already in use")
                connection.execute(
                    """UPDATE runs SET thread_id = ?, question = ?, parent_run_id = ?, updated_at_utc = ?
                    WHERE run_id = ?""",
                    (thread_id, row["question"], row["source_run_id"], now, resume_run_id),
                )
            self._register_run_dataset_refs(
                connection, resume_run_id, (ref["dataset_id"] for ref in json.loads(row["dataset_refs_json"])),
            )
            connection.execute(
                """UPDATE sessions SET updated_at_utc = ? WHERE session_id = ? AND thread_id = ?""",
                (now, session_id, thread_id),
            )
            return connection.execute(
                """
                UPDATE pending_interrupts SET status = 'RESUMING', resume_run_id = ?, updated_at_utc = ?
                WHERE thread_id = ? RETURNING *
                """,
                (resume_run_id, now, thread_id),
            ).fetchone()

    def resolve_interrupt(self, thread_id: str, interrupt_id: str, *, status: str = "RESOLVED") -> None:
        if status not in {"RESOLVED", "CANCELLED"}:
            raise ValueError("An interrupt must resolve to RESOLVED or CANCELLED")
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            self._require_interrupt(connection, thread_id, interrupt_id, status="RESUMING")
            connection.execute(
                "UPDATE pending_interrupts SET status = ?, updated_at_utc = ? WHERE thread_id = ?",
                (status, _utc_now(), thread_id),
            )

    def cancel_pending_interrupt(
        self, thread_id: str, *, session_id: str, interrupt_id: str | None = None,
    ) -> None:
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            self._require_interrupt(connection, thread_id, interrupt_id, status="PENDING", session_id=session_id)
            connection.execute(
                "UPDATE pending_interrupts SET status = 'CANCELLED', updated_at_utc = ? WHERE thread_id = ?",
                (_utc_now(), thread_id),
            )

    def list_resuming_interrupts(self) -> list[sqlite3.Row]:
        with self._connect() as connection:
            return connection.execute(
                "SELECT * FROM pending_interrupts WHERE status = 'RESUMING' ORDER BY thread_id",
            ).fetchall()

    def restore_pending_interrupt(self, thread_id: str, interrupt_id: str) -> None:
        now = _utc_now()
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = self._require_interrupt(connection, thread_id, interrupt_id, status="RESUMING")
            connection.execute(
                """UPDATE pending_interrupts SET status = 'PENDING', resume_run_id = NULL, updated_at_utc = ?
                WHERE thread_id = ?""",
                (now, thread_id),
            )
            connection.execute(
                """UPDATE runs SET status = 'INTERRUPTED', error_code = 'INTERRUPTED',
                    updated_at_utc = ?, finished_at_utc = ?
                WHERE run_id = ? AND status = 'RUNNING'""",
                (now, now, row["resume_run_id"]),
            )

    def register_dataset(
        self,
        session_id: str,
        dataset_id: str,
        sha256: str,
        stored_path: str | Path,
        byte_size: int,
        original_name: str,
        *,
        parser_profile_id: str = "csv_utf8_v1",
        sheet: str | None = None,
        media_type: str = "text/csv",
        header_row: int = 1,
        text_columns: Sequence[str] = (),
        published_at_column: str | None = None,
        prepare_snapshot: Callable[[], None] | None = None,
        require_session: bool = False,
        expected_version: int | None = None,
        profile_json: str | None = None,
    ) -> int:
        validate_header_row(header_row)
        published_at_column = normalize_published_at_column(published_at_column)
        text_columns_json = json.dumps(list(normalize_text_columns(text_columns)), separators=(",", ":"))
        with self._connect() as connection:
            if require_session or prepare_snapshot is not None:
                connection.execute("BEGIN IMMEDIATE")
            if require_session and connection.execute(
                "SELECT 1 FROM sessions WHERE session_id = ?", (session_id,),
            ).fetchone() is None:
                raise LookupError("Session was not found")
            if prepare_snapshot is not None:
                prepare_snapshot()
            row = connection.execute(
                """
                INSERT INTO datasets (
                    session_id, dataset_id, version, sha256, sheet, created_at_utc,
                    stored_path, byte_size, original_name, parser_profile_id, media_type,
                    header_row, text_columns_json, published_at_column
                )
                SELECT ?, ?, COALESCE(MAX(version), 0) + 1, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
                FROM datasets WHERE session_id = ? AND dataset_id = ?
                HAVING ? IS NULL OR MAX(version) = ?
                RETURNING version
                """,
                (
                    session_id, dataset_id, sha256, sheet, _utc_now(), str(stored_path),
                    byte_size, original_name, parser_profile_id, media_type,
                    header_row, text_columns_json, published_at_column,
                    session_id, dataset_id, expected_version, expected_version,
                ),
            ).fetchone()
            if row is None:
                raise DatasetInUseError("Dataset version changed while updating import options")
            if profile_json is not None:
                self._put_cached_profile(
                    connection, sha256, profile_json, sheet, parser_profile_id,
                    profile_cache_version(header_row, text_columns),
                )
            return row["version"]

    def cleanup_unreferenced_snapshot(self, stored_path: Path, *, sha256: str | None = None) -> None:
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            query = "SELECT stored_path FROM datasets WHERE stored_path IS NOT NULL"
            rows = (
                connection.execute(query + " AND sha256 = ?", (sha256,))
                if sha256 is not None else connection.execute(query)
            )
            canonical_path = os.path.normcase(os.path.realpath(stored_path))
            for row in rows:
                registered_path = row["stored_path"]
                try:
                    same_snapshot = os.path.samefile(stored_path, registered_path)
                except OSError:
                    same_snapshot = os.path.normcase(os.path.realpath(registered_path)) == canonical_path
                if same_snapshot:
                    return
            stored_path.unlink(missing_ok=True)

    def get_dataset(
        self, session_id: str, dataset_id: str, version: int | None = None
    ) -> sqlite3.Row | None:
        query = "SELECT * FROM datasets WHERE session_id = ? AND dataset_id = ?"
        with self._connect() as connection:
            if version is not None:
                return connection.execute(query + " AND version = ?", (session_id, dataset_id, version)).fetchone()
            return connection.execute(query + " ORDER BY version DESC LIMIT 1", (session_id, dataset_id)).fetchone()

    @staticmethod
    def _require_dataset(
        connection: sqlite3.Connection, session_id: str, dataset_id: str, version: int | None = None,
    ) -> sqlite3.Row:
        query = "SELECT * FROM datasets WHERE session_id = ? AND dataset_id = ?"
        if version is None:
            row = connection.execute(query + " ORDER BY version DESC LIMIT 1", (session_id, dataset_id)).fetchone()
        else:
            row = connection.execute(query + " AND version = ?", (session_id, dataset_id, version)).fetchone()
        if row is not None:
            return row
        owners = connection.execute(
            "SELECT DISTINCT session_id FROM datasets WHERE dataset_id = ?", (dataset_id,),
        ).fetchall()
        if owners and all(owner["session_id"] != session_id for owner in owners):
            raise PermissionError("Dataset belongs to another session")
        raise LookupError("Dataset version was not found")

    def get_dataset_for_session(
        self, session_id: str, dataset_id: str, version: int | None = None,
    ) -> sqlite3.Row:
        with self._connect() as connection:
            return self._require_dataset(connection, session_id, dataset_id, version)

    def list_latest_datasets_for_session(self, session_id: str) -> list[sqlite3.Row]:
        with self._connect() as connection:
            return connection.execute(
                """
                SELECT d.* FROM datasets d JOIN (
                    SELECT dataset_id, MAX(version) AS version FROM datasets
                    WHERE session_id = ? GROUP BY dataset_id
                ) latest USING (dataset_id, version)
                WHERE d.session_id = ? ORDER BY d.dataset_id
                """,
                (session_id, session_id),
            ).fetchall()

    _DATASET_RUNS = """
        WITH direct AS (
            SELECT run_id FROM runs r WHERE session_id = ? AND (
                dataset_id = ? OR EXISTS (
                    SELECT 1 FROM run_dataset_refs ref WHERE ref.run_id = r.run_id AND ref.dataset_id = ?
                )
            )
        ), affected AS (
            SELECT run_id FROM direct UNION
            SELECT run_id FROM runs WHERE session_id = ? AND route = 'row_followup'
                AND parent_run_id IN (SELECT run_id FROM direct)
        )
    """

    def _require_dataset_deletable(
        self, connection: sqlite3.Connection, session_id: str, dataset_id: str, active_run_id: str | None,
    ) -> None:
        self._require_dataset(connection, session_id, dataset_id)
        if connection.execute(
            self._DATASET_RUNS + """
            SELECT 1 FROM runs JOIN affected USING (run_id)
            WHERE status = 'RUNNING' OR run_id = ? LIMIT 1
            """,
            (session_id, dataset_id, dataset_id, session_id, active_run_id),
        ).fetchone() is not None:
            raise DatasetInUseError("A running analysis references this dataset")

    def require_dataset_deletable(self, session_id: str, dataset_id: str, *, active_run_id: str) -> None:
        with self._connect() as connection:
            self._require_dataset_deletable(connection, session_id, dataset_id, active_run_id)

    def delete_dataset_for_session(
        self, session_id: str, dataset_id: str, *, active_run_id: str | None = None,
    ) -> list[tuple[Path, str]]:
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            self._require_dataset_deletable(connection, session_id, dataset_id, active_run_id)
            params = (session_id, dataset_id, dataset_id, session_id)
            artifacts = connection.execute(
                self._DATASET_RUNS + "DELETE FROM artifacts WHERE run_id IN (SELECT run_id FROM affected) RETURNING path",
                params,
            ).fetchall()
            connection.execute(
                self._DATASET_RUNS + """
                UPDATE runs SET answer_json = NULL, published_dir = NULL
                WHERE run_id IN (SELECT run_id FROM affected)
                """,
                params,
            )
            # Old runs retain a foreign key to the first input. Keep their history while detaching it.
            connection.execute(
                "UPDATE runs SET dataset_id = NULL, dataset_version = NULL WHERE session_id = ? AND dataset_id = ?",
                (session_id, dataset_id),
            )
            rows = connection.execute(
                "DELETE FROM datasets WHERE session_id = ? AND dataset_id = ? RETURNING stored_path, sha256",
                (session_id, dataset_id),
            ).fetchall()
        for artifact in artifacts:
            Path(artifact["path"]).unlink(missing_ok=True)
        return list(dict.fromkeys((Path(row["stored_path"]), row["sha256"]) for row in rows if row["stored_path"]))

    def get_dataset_version(self, session_id: str, dataset: Dataset) -> int | None:
        text_columns_json = json.dumps(list(normalize_text_columns(dataset.text_columns)), separators=(",", ":"))
        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT version FROM datasets
                WHERE session_id = ? AND dataset_id = ? AND sha256 = ?
                    AND sheet IS ? AND parser_profile_id = ? AND header_row = ? AND text_columns_json = ?
                    AND published_at_column IS ?
                ORDER BY version DESC LIMIT 1
                """,
                (
                    session_id, dataset.id, dataset.sha256, dataset.sheet, dataset.parser_profile_id,
                    dataset.header_row, text_columns_json, dataset.published_at_column,
                ),
            ).fetchone()
        return row["version"] if row is not None else None

    def delete_dataset_version(self, session_id: str, dataset_id: str, version: int) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                DELETE FROM datasets
                WHERE session_id = ? AND dataset_id = ? AND version = ?
                    AND NOT EXISTS (
                        SELECT 1 FROM runs
                        WHERE session_id = datasets.session_id AND dataset_id = datasets.dataset_id
                            AND dataset_version = datasets.version
                    )
                """,
                (session_id, dataset_id, version),
            )

    def get_cached_profile(
        self,
        sha256: str,
        *,
        sheet: str | None = None,
        parser_profile_id: str = "csv_utf8_v1",
        profile_version: str = PROFILE_VERSION,
    ) -> str | None:
        sheet_key = "" if sheet is None else f":{sheet}"
        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT profile_json FROM profile_cache
                WHERE sha256 = ? AND sheet_key = ? AND parser_profile_id = ? AND profile_version = ?
                """,
                (sha256, sheet_key, parser_profile_id, profile_version),
            ).fetchone()
            return row["profile_json"] if row is not None else None

    def get_cached_profile_for_header(self, dataset: Dataset) -> str | None:
        version = profile_cache_version(dataset.header_row)
        prefix = f"{PROFILE_VERSION}:h{dataset.header_row}:t"
        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT profile_json FROM profile_cache
                WHERE sha256 = ? AND sheet_key = ? AND parser_profile_id = ?
                  AND (profile_version = ? OR profile_version GLOB ?)
                LIMIT 1
                """,
                (dataset.sha256, "" if dataset.sheet is None else f":{dataset.sheet}",
                 dataset.parser_profile_id, version, f"{prefix}*"),
            ).fetchone()
            return row["profile_json"] if row is not None else None

    def put_cached_profile(
        self,
        sha256: str,
        profile_json: str,
        *,
        sheet: str | None = None,
        parser_profile_id: str = "csv_utf8_v1",
        profile_version: str = PROFILE_VERSION,
    ) -> None:
        with self._connect() as connection:
            self._put_cached_profile(connection, sha256, profile_json, sheet, parser_profile_id, profile_version)

    @staticmethod
    def _put_cached_profile(
        connection: sqlite3.Connection, sha256: str, profile_json: str, sheet: str | None,
        parser_profile_id: str, profile_version: str,
    ) -> None:
        connection.execute(
            """
            INSERT INTO profile_cache (
                sha256, sheet_key, parser_profile_id, profile_version, profile_json, created_at_utc
            ) VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT (sha256, sheet_key, parser_profile_id, profile_version)
            DO UPDATE SET profile_json = excluded.profile_json, created_at_utc = excluded.created_at_utc
            """,
            (sha256, "" if sheet is None else f":{sheet}", parser_profile_id,
             profile_version, profile_json, _utc_now()),
        )

    def create_run(
        self,
        run_id: str,
        *,
        session_id: str,
        dataset_id: str | None = None,
        dataset_version: int | None = None,
        attempt: int = 1,
        staging_dir: str | Path | None = None,
        thread_id: str | None = None,
        question: str | None = None,
        parent_run_id: str | None = None,
        route: str | None = None,
        verification_level: str | None = None,
        outcome_kind: str | None = None,
        dataset_ids: Iterable[str] = (),
    ) -> None:
        now = _utc_now()
        with self._connect() as connection:
            update = connection.execute(
                """
                INSERT INTO runs (
                    run_id, session_id, dataset_id, dataset_version, status,
                    attempt, staging_dir, created_at_utc, updated_at_utc,
                    thread_id, question, parent_run_id, route, verification_level, outcome_kind
                ) VALUES (?, ?, ?, ?, 'RUNNING', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT (run_id) DO UPDATE SET
                    dataset_id = excluded.dataset_id, dataset_version = excluded.dataset_version,
                    staging_dir = excluded.staging_dir, updated_at_utc = excluded.updated_at_utc
                WHERE runs.thread_id IS NOT NULL AND excluded.thread_id IS NULL
                    AND runs.status = 'RUNNING' AND runs.attempt = excluded.attempt
                    AND runs.container_id IS NULL AND runs.staging_dir IS NULL AND excluded.staging_dir IS NOT NULL
                    AND runs.session_id = excluded.session_id
                    AND (runs.dataset_id IS NULL OR (
                        runs.dataset_id IS excluded.dataset_id AND runs.dataset_version IS excluded.dataset_version
                    ))
                """,
                (
                    run_id, session_id, dataset_id, dataset_version, attempt,
                    str(staging_dir) if staging_dir is not None else None, now, now,
                    thread_id, question, parent_run_id, route, verification_level, outcome_kind,
                ),
            )
            if update.rowcount != 1:
                raise sqlite3.IntegrityError("UNIQUE constraint failed: runs.run_id")
            self._register_run_dataset_refs(connection, run_id, dataset_ids)
            if thread_id is not None:
                connection.execute(
                    "UPDATE sessions SET updated_at_utc = ? WHERE session_id = ? AND thread_id = ?",
                    (now, session_id, thread_id),
                )

    def create_guidance_run(
        self, run_id: str, *, session_id: str, thread_id: str, question: str, guidance: str,
    ) -> None:
        now = _utc_now()
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO runs (
                    run_id, session_id, thread_id, question, status, outcome_kind, answer_json,
                    attempt, created_at_utc, updated_at_utc, finished_at_utc
                ) VALUES (?, ?, ?, ?, 'SUCCEEDED', 'guidance', ?, 1, ?, ?, ?)
                """,
                (run_id, session_id, thread_id, question, json.dumps(guidance, ensure_ascii=False), now, now, now),
            )
            connection.execute(
                """
                INSERT INTO run_events (run_id, event_seq, event_type, status, payload_json, created_at_utc)
                VALUES (?, 1, 'terminal', 'SUCCEEDED', ?, ?)
                """,
                (run_id, json.dumps({
                    "outcome_kind": "guidance", "model_call_count": 0, "container_triggered": False,
                }), now),
            )
            connection.execute(
                "UPDATE sessions SET updated_at_utc = ? WHERE session_id = ? AND thread_id = ?",
                (now, session_id, thread_id),
            )

    @staticmethod
    def _register_run_dataset_refs(
        connection: sqlite3.Connection, run_id: str, dataset_ids: Iterable[str],
    ) -> None:
        connection.executemany(
            "INSERT OR IGNORE INTO run_dataset_refs (run_id, dataset_id) VALUES (?, ?)",
            ((run_id, dataset_id) for dataset_id in dataset_ids),
        )

    def record_failed_run(
        self, run_id: str, *, session_id: str, error_code: str, error_hint: str, attempt: int = 1,
    ) -> None:
        now = _utc_now()
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO runs (
                    run_id, session_id, status, attempt, error_code, error_hint,
                    created_at_utc, updated_at_utc, finished_at_utc
                ) VALUES (?, ?, 'FAILED', ?, ?, ?, ?, ?, ?)
                """,
                (run_id, session_id, attempt, error_code, error_hint, now, now, now),
            )

    def start_run_attempt(
        self,
        run_id: str,
        *,
        session_id: str,
        dataset_id: str | None = None,
        dataset_version: int | None = None,
        attempt: int = 1,
        staging_dir: str | Path | None = None,
    ) -> None:
        now = _utc_now()
        staging = str(staging_dir) if staging_dir is not None else None
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            update = connection.execute(
                """
                INSERT INTO runs (
                    run_id, session_id, dataset_id, dataset_version, status,
                    attempt, staging_dir, created_at_utc, updated_at_utc
                ) VALUES (?, ?, ?, ?, 'RUNNING', ?, ?, ?, ?)
                ON CONFLICT (run_id) DO UPDATE SET
                    status = 'RUNNING', attempt = excluded.attempt, container_id = NULL,
                    dataset_id = excluded.dataset_id, dataset_version = excluded.dataset_version,
                    staging_dir = excluded.staging_dir, published_dir = NULL,
                    error_code = NULL, error_hint = NULL, finished_at_utc = NULL,
                    updated_at_utc = excluded.updated_at_utc
                WHERE runs.session_id = excluded.session_id AND (
                    (runs.status = 'FAILED' AND runs.attempt < excluded.attempt
                        AND runs.dataset_id IS excluded.dataset_id
                        AND runs.dataset_version IS excluded.dataset_version)
                    OR (runs.thread_id IS NOT NULL AND runs.status = 'RUNNING'
                        AND runs.attempt <= excluded.attempt AND runs.container_id IS NULL AND runs.staging_dir IS NULL
                        AND excluded.staging_dir IS NOT NULL AND (runs.dataset_id IS NULL OR (
                            runs.dataset_id IS excluded.dataset_id AND runs.dataset_version IS excluded.dataset_version
                        )))
                    )
                    AND NOT EXISTS (SELECT 1 FROM artifacts a WHERE a.run_id = runs.run_id)
                """,
                (run_id, session_id, dataset_id, dataset_version, attempt, staging, now, now),
            )
            if update.rowcount != 1:
                raise ValueError(f"Run {run_id} cannot start attempt {attempt}")

    def record_completed_decision_run(
        self, run_id: str, *, session_id: str, dataset_id: str | None = None, dataset_version: int | None = None,
        **metadata: Unpack[RunMetadata],
    ) -> None:
        now = _utc_now()
        with self._connect() as connection:
            update = connection.execute(
                """
                INSERT INTO runs (
                    run_id, session_id, dataset_id, dataset_version, status, attempt,
                    created_at_utc, updated_at_utc, finished_at_utc
                ) VALUES (?, ?, ?, ?, 'SUCCEEDED', 1, ?, ?, ?)
                ON CONFLICT (run_id) DO UPDATE SET
                    status = excluded.status, dataset_id = excluded.dataset_id, dataset_version = excluded.dataset_version,
                    updated_at_utc = excluded.updated_at_utc, finished_at_utc = excluded.finished_at_utc
                WHERE runs.thread_id IS NOT NULL AND runs.status = 'RUNNING'
                    AND runs.container_id IS NULL AND runs.staging_dir IS NULL
                    AND runs.session_id = excluded.session_id AND (runs.dataset_id IS NULL OR (
                        runs.dataset_id IS excluded.dataset_id AND runs.dataset_version IS excluded.dataset_version
                    ))
                """,
                (run_id, session_id, dataset_id, dataset_version, now, now, now),
            )
            if update.rowcount != 1:
                raise sqlite3.IntegrityError("UNIQUE constraint failed: runs.run_id")
            if metadata:
                self._write_run_metadata(connection, run_id, **metadata)

    def attach_container(
        self, run_id: str, container_id: str, staging_dir: str | Path
    ) -> None:
        with self._connect() as connection:
            update = connection.execute(
                """
                UPDATE runs SET container_id = ?, staging_dir = ?, updated_at_utc = ?
                WHERE run_id = ? AND status = 'RUNNING' AND container_id IS NULL
                """,
                (container_id, str(staging_dir), _utc_now(), run_id),
            )
            if update.rowcount != 1:
                raise ValueError(f"Run {run_id} cannot attach a container")

    def attach_publication(
        self, run_id: str, published_dir: str | Path, *, expected_attempt: int | None = None,
    ) -> None:
        with self._connect() as connection:
            update = connection.execute(
                """UPDATE runs SET published_dir = ?, updated_at_utc = ?
                WHERE run_id = ? AND status = 'RUNNING' AND (? IS NULL OR attempt = ?)""",
                (str(published_dir), _utc_now(), run_id, expected_attempt, expected_attempt),
            )
            if update.rowcount != 1:
                raise ValueError(f"Run {run_id} cannot attach a publication")

    def clear_publication_dir(self, run_id: str, *, expected_attempt: int | None = None) -> None:
        with self._connect() as connection:
            connection.execute(
                """UPDATE runs SET published_dir = NULL, updated_at_utc = ?
                WHERE run_id = ? AND status != 'SUCCEEDED'
                    AND (? IS NULL OR attempt = ?)
                    AND NOT EXISTS (SELECT 1 FROM artifacts a WHERE a.run_id = runs.run_id)""",
                (_utc_now(), run_id, expected_attempt, expected_attempt),
            )

    def finish_run(
        self,
        run_id: str,
        status: str,
        error_code: str | None = None,
        error_hint: str | None = None,
    ) -> None:
        if status == "RUNNING":
            raise ValueError("A finished run requires a terminal status")
        now = _utc_now()
        with self._connect() as connection:
            update = connection.execute(
                """
                UPDATE runs SET
                    status = ?, error_code = ?, error_hint = ?,
                    updated_at_utc = ?, finished_at_utc = ?
                WHERE run_id = ? AND status = 'RUNNING'
                """,
                (status, error_code, error_hint, now, now, run_id),
            )
            if update.rowcount != 1:
                raise ValueError(f"Run {run_id} is not unfinished")

    def update_run_outcome(
        self,
        run_id: str,
        status: str,
        error_code: str | None = None,
        error_hint: str | None = None,
        *,
        expected_status: str | None = None,
        expected_attempt: int | None = None,
    ) -> None:
        if status == "RUNNING":
            raise ValueError("A finished run requires a terminal status")
        now = _utc_now()
        with self._connect() as connection:
            update = connection.execute(
                """
                UPDATE runs SET status = ?, error_code = ?, error_hint = ?,
                    updated_at_utc = ?, finished_at_utc = COALESCE(finished_at_utc, ?)
                WHERE run_id = ? AND (
                    (? IS NULL AND finished_at_utc IS NOT NULL) OR status = ?
                ) AND (? IS NULL OR attempt = ?)
                """,
                (
                    status, error_code, error_hint, now, now, run_id, expected_status, expected_status,
                    expected_attempt, expected_attempt,
                ),
            )
            if update.rowcount != 1:
                raise ValueError(f"Run {run_id} is not {expected_status or 'finished'}")

    def record_terminal_failure(
        self, run_id: str, *, attempt: int, error_code: str, error_hint: str,
    ) -> None:
        now = _utc_now()
        with self._connect() as connection:
            connection.execute(
                """
                UPDATE runs SET status = 'FAILED', attempt = MAX(attempt, ?),
                    error_code = ?, error_hint = ?, updated_at_utc = ?,
                    finished_at_utc = COALESCE(finished_at_utc, ?)
                WHERE run_id = ? AND status != 'SUCCEEDED'
                    AND NOT EXISTS (SELECT 1 FROM artifacts a WHERE a.run_id = runs.run_id)
                """,
                (attempt, error_code, error_hint, now, now, run_id),
            )

    def get_run(self, run_id: str) -> sqlite3.Row | None:
        with self._connect() as connection:
            return connection.execute(
                "SELECT * FROM runs WHERE run_id = ?", (run_id,)
            ).fetchone()

    @staticmethod
    def _require_run(connection: sqlite3.Connection, run_id: str, session_id: str) -> sqlite3.Row:
        row = connection.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()
        if row is None:
            raise LookupError(f"Unknown run {run_id}")
        if row["session_id"] != session_id:
            raise PermissionError("Run belongs to another session")
        return row

    def get_run_for_session(self, run_id: str, session_id: str) -> sqlite3.Row:
        with self._connect() as connection:
            return self._require_run(connection, run_id, session_id)

    def list_runs_for_session(self, session_id: str) -> list[sqlite3.Row]:
        with self._connect() as connection:
            return connection.execute(
                "SELECT * FROM runs WHERE session_id = ? ORDER BY created_at_utc DESC, run_id",
                (session_id,),
            ).fetchall()

    def update_run_metadata(
        self, run_id: str, **metadata: Unpack[RunMetadata],
    ) -> None:
        with self._connect() as connection:
            self._write_run_metadata(connection, run_id, **metadata)

    @staticmethod
    def _write_run_metadata(
        connection: sqlite3.Connection,
        run_id: str,
        *,
        route: str | None = None,
        verification_level: str | None = None,
        outcome_kind: str | None = None,
        answer_json: str | None = None,
        trace_path: str | Path | None = None,
        rag_sources_json: str | None = None,
        narration_json: str | None = None,
        input_refs_json: str | None = None,
        failure_stage: str | None = None,
    ) -> None:
        update = connection.execute(
            """
            UPDATE runs SET route = COALESCE(?, route), verification_level = COALESCE(?, verification_level),
                outcome_kind = COALESCE(?, outcome_kind), answer_json = COALESCE(?, answer_json),
                trace_path = COALESCE(?, trace_path), rag_sources_json = COALESCE(?, rag_sources_json),
                narration_json = COALESCE(?, narration_json), input_refs_json = COALESCE(?, input_refs_json),
                failure_stage = COALESCE(?, failure_stage),
                updated_at_utc = ?
            WHERE run_id = ?
            """,
            (route, verification_level, outcome_kind, answer_json,
             str(trace_path) if trace_path is not None else None, rag_sources_json, narration_json,
             input_refs_json, failure_stage, _utc_now(), run_id),
        )
        if update.rowcount != 1:
            raise LookupError(f"Unknown run {run_id}")

    def append_run_event(
        self,
        run_id: str,
        *,
        event_type: str,
        state: str | None,
        status: str,
        payload: dict[str, object],
    ) -> int:
        payload_json = json.dumps(payload, ensure_ascii=False, allow_nan=False)
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                """
                INSERT INTO run_events (run_id, event_seq, event_type, state, status, payload_json, created_at_utc)
                SELECT ?, COALESCE(MAX(event_seq), 0) + 1, ?, ?, ?, ?, ? FROM run_events WHERE run_id = ?
                RETURNING event_seq
                """,
                (run_id, event_type, state, status, payload_json, _utc_now(), run_id),
            ).fetchone()
            return row["event_seq"]

    def list_run_events(self, run_id: str, *, session_id: str, after_seq: int = 0) -> list[dict]:
        with self._connect() as connection:
            self._require_run(connection, run_id, session_id)
            rows = connection.execute(
                "SELECT * FROM run_events WHERE run_id = ? AND event_seq > ? ORDER BY event_seq",
                (run_id, after_seq),
            )
            events = []
            for row in rows:
                event = dict(row)
                event["payload"] = json.loads(event.pop("payload_json"))
                events.append(event)
            return events

    def reserve_model_usage(
        self, *, run_id: str, stage: str, attempt: int,
        transport_retry: bool, provider: str, model_alias: str, prompt_version: str,
        schema_version: str, pricing_version: str, input_tokens: int, output_tokens: int,
        upper_cost: Decimal, billed: bool, enforce_daily_for_unbilled: bool,
        check_budget: Callable[[ModelUsageSummary, tuple[int, Decimal]], None],
        clock: Callable[[], datetime],
    ) -> tuple[int, str]:
        cost = _encode_model_cost(upper_cost)
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            now = clock()
            utc_day = now.date().isoformat()
            run_usage = self._get_run_model_usage(connection, run_id)
            daily_usage = (
                self._get_daily_model_usage(connection, utc_day, billed_only=not enforce_daily_for_unbilled)
                if billed or enforce_daily_for_unbilled else (0, Decimal(0))
            )
            check_budget(run_usage, daily_usage)
            row = connection.execute(
                """
                INSERT INTO model_usage (
                    run_id, utc_day, stage, attempt, transport_retry, provider, model_alias,
                    prompt_version, schema_version, pricing_version, usage_source, input_tokens,
                    output_tokens, input_tokens_observed, output_tokens_observed, cost_usd, billed,
                    status, created_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'estimated', ?, ?, 0, 0, ?, ?, 'reserved', ?)
                RETURNING usage_id
                """,
                (
                    run_id, utc_day, stage, attempt, transport_retry, provider, model_alias,
                    prompt_version, schema_version, pricing_version, input_tokens,
                    output_tokens, cost, billed, now.isoformat(),
                ),
            ).fetchone()
            return row["usage_id"], utc_day

    def finalize_model_usage(
        self, usage_id: int, *, run_id: str, input_tokens: int, output_tokens: int,
        input_tokens_observed: bool, output_tokens_observed: bool, cost_usd: Decimal,
        billed: bool, usage_source: str, status: str, cached_input_tokens: int = 0,
    ) -> None:
        if status not in {"succeeded", "failed", "uncertain"}:
            raise ValueError("Invalid final model usage status")
        safe_cached = max(0, int(cached_input_tokens))
        with self._connect() as connection:
            updated = connection.execute(
                """
                UPDATE model_usage
                SET input_tokens = ?, output_tokens = ?, cached_input_tokens = ?,
                    input_tokens_observed = ?, output_tokens_observed = ?,
                    cost_usd = ?, billed = ?, usage_source = ?, status = ?
                WHERE usage_id = ? AND run_id = ? AND status = 'reserved'
                """,
                (
                    input_tokens, output_tokens, safe_cached, input_tokens_observed, output_tokens_observed,
                    _encode_model_cost(cost_usd), billed, usage_source, status, usage_id, run_id,
                ),
            ).rowcount
            if updated != 1:
                raise ValueError("Model usage reservation was not found")

    def cancel_model_usage(self, usage_id: int, *, run_id: str) -> None:
        with self._connect() as connection:
            removed = connection.execute(
                "DELETE FROM model_usage WHERE usage_id = ? AND run_id = ? AND status = 'reserved'",
                (usage_id, run_id),
            ).rowcount
            if removed != 1:
                raise ValueError("Model usage reservation was not found")

    def recover_orphaned_model_reservations(self) -> list[str]:
        now = _utc_now()
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            recovered = connection.execute(
                """
                SELECT run_id, MAX(CASE WHEN stage = 'SELF_HEAL' THEN attempt + 1 ELSE attempt END) AS attempt
                FROM model_usage
                WHERE status = 'reserved' GROUP BY run_id ORDER BY run_id
                """
            ).fetchall()
            connection.execute(
                """
                UPDATE model_usage SET status = 'uncertain', usage_source = 'estimated',
                    input_tokens_observed = 0, output_tokens_observed = 0
                WHERE status = 'reserved'
                """
            )
            # Reservations have no session ID. A model-only run has no dataset or session to recover.
            connection.executemany(
                """
                INSERT INTO runs (
                    run_id, session_id, status, attempt, error_code, error_hint,
                    created_at_utc, updated_at_utc, finished_at_utc
                ) VALUES (?, '', 'INTERRUPTED', ?, 'INTERRUPTED', 'Host exited during model request', ?, ?, ?)
                ON CONFLICT (run_id) DO UPDATE SET
                    status = 'INTERRUPTED', attempt = MAX(runs.attempt, excluded.attempt),
                    error_code = 'INTERRUPTED', error_hint = excluded.error_hint,
                    updated_at_utc = excluded.updated_at_utc, finished_at_utc = excluded.finished_at_utc
                WHERE runs.status != 'SUCCEEDED'
                    AND NOT EXISTS (SELECT 1 FROM artifacts a WHERE a.run_id = runs.run_id)
                """,
                ((row["run_id"], row["attempt"], now, now, now) for row in recovered),
            )
        return [row["run_id"] for row in recovered]

    def get_daily_model_usage(self, utc_day: str, *, billed_only: bool = True) -> tuple[int, Decimal]:
        with self._connect() as connection:
            return self._get_daily_model_usage(connection, utc_day, billed_only=billed_only)

    @staticmethod
    def _get_daily_model_usage(
        connection: sqlite3.Connection, utc_day: str, *, billed_only: bool,
    ) -> tuple[int, Decimal]:
        query = "SELECT cost_usd FROM model_usage WHERE utc_day = ?"
        if billed_only:
            query += " AND billed = 1"
        rows = connection.execute(query, (utc_day,)).fetchall()
        return len(rows), sum((Decimal(row["cost_usd"]) for row in rows), Decimal(0))

    def get_run_model_usage(self, run_id: str) -> ModelUsageSummary:
        with self._connect() as connection:
            return self._get_run_model_usage(connection, run_id)

    @staticmethod
    def _get_run_model_usage(connection: sqlite3.Connection, run_id: str) -> ModelUsageSummary:
        rows = connection.execute(
            "SELECT * FROM model_usage WHERE run_id = ? ORDER BY usage_id", (run_id,),
        ).fetchall()
        input_tokens = sum(row["input_tokens"] for row in rows)
        output_tokens = sum(row["output_tokens"] for row in rows)
        cached_input_tokens = sum(int(row["cached_input_tokens"] or 0) for row in rows)
        return {
            "call_count": len(rows),
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "cached_input_tokens": cached_input_tokens,
            "observed_input_tokens": input_tokens if all(row["input_tokens_observed"] for row in rows) else None,
            "observed_output_tokens": output_tokens if all(row["output_tokens_observed"] for row in rows) else None,
            "cost_usd": sum((Decimal(row["cost_usd"]) for row in rows), Decimal(0)),
            "transport_retries": sum(row["transport_retry"] for row in rows),
            "heal_round_calls": dict(Counter(row["attempt"] for row in rows if row["stage"] == "SELF_HEAL")),
            "billed_calls": sum(row["billed"] for row in rows),
            "usage_sources": sorted({row["usage_source"] for row in rows}),
            "rows": rows,
        }

    def list_runs_for_observability(
        self,
        *,
        session_id: str | None = None,
        since_utc: str | None = None,
        limit: int = 500,
    ) -> list[sqlite3.Row]:
        clauses: list[str] = []
        params: list[object] = []
        if session_id is not None:
            clauses.append("session_id = ?")
            params.append(session_id)
        if since_utc is not None:
            clauses.append("created_at_utc >= ?")
            params.append(since_utc)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(max(1, min(int(limit), 2000)))
        with self._connect() as connection:
            return connection.execute(
                f"""
                SELECT run_id, session_id, status, attempt, route, verification_level, outcome_kind,
                       question, error_code, error_hint, failure_stage, trace_path,
                       created_at_utc, updated_at_utc, finished_at_utc
                FROM runs
                {where}
                ORDER BY created_at_utc DESC, run_id DESC
                LIMIT ?
                """,
                params,
            ).fetchall()

    def list_model_usage_for_runs(self, run_ids: Iterable[str]) -> list[sqlite3.Row]:
        ids = list(dict.fromkeys(run_ids))
        if not ids:
            return []
        rows: list[sqlite3.Row] = []
        with self._connect() as connection:
            for start in range(0, len(ids), 400):
                chunk = ids[start:start + 400]
                placeholders = ",".join("?" for _ in chunk)
                rows.extend(
                    connection.execute(
                        f"SELECT * FROM model_usage WHERE run_id IN ({placeholders}) ORDER BY usage_id",
                        chunk,
                    ).fetchall()
                )
        return rows

    def register_artifacts(
        self, run_id: str, artifacts: Iterable[tuple[str, str, int, Path]]
    ) -> None:
        """Register the published files as a single immutable batch."""
        now = _utc_now()
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            run = connection.execute(
                "SELECT status FROM runs WHERE run_id = ?", (run_id,)
            ).fetchone()
            if run is None or run["status"] != "SUCCEEDED":
                raise ValueError("Artifacts require a successful run")
            connection.executemany(
                """
                INSERT INTO artifacts (run_id, name, sha256, size_bytes, path, created_at_utc)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                ((run_id, name, sha256, size, str(path), now) for name, sha256, size, path in artifacts),
            )

    def publish_run_artifacts(
        self, run_id: str, artifacts: Iterable[tuple[str, str, int, Path | str]],
        *, expected_attempt: int | None = None, **metadata: Unpack[RunMetadata],
    ) -> None:
        now = _utc_now()
        with self._connect() as connection:
            update = connection.execute(
                """
                UPDATE runs SET status = 'SUCCEEDED', error_code = NULL, error_hint = NULL,
                    updated_at_utc = ?, finished_at_utc = ?
                WHERE run_id = ? AND status = 'RUNNING' AND (? IS NULL OR attempt = ?)
                """,
                (now, now, run_id, expected_attempt, expected_attempt),
            )
            if update.rowcount != 1:
                raise ValueError(f"Run {run_id} is not running")
            connection.executemany(
                """
                INSERT INTO artifacts (run_id, name, sha256, size_bytes, path, created_at_utc)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                ((run_id, name, sha256, size, str(path), now) for name, sha256, size, path in artifacts),
            )
            if metadata:
                self._write_run_metadata(connection, run_id, **metadata)

    def revoke_run_artifacts(
        self, run_id: str, error_code: str, error_hint: str, *, expected_attempt: int | None = None,
    ) -> None:
        now = _utc_now()
        with self._connect() as connection:
            update = connection.execute(
                """
                UPDATE runs SET status = 'FAILED', error_code = ?, error_hint = ?, updated_at_utc = ?,
                    answer_json = NULL, verification_level = NULL, outcome_kind = NULL
                WHERE run_id = ? AND status = 'SUCCEEDED' AND (? IS NULL OR attempt = ?)
                """,
                (error_code, error_hint, now, run_id, expected_attempt, expected_attempt),
            )
            if update.rowcount != 1:
                raise ValueError(f"Run {run_id} is not successful")
            connection.execute("DELETE FROM artifacts WHERE run_id = ?", (run_id,))

    def list_artifacts(self, run_id: str) -> list[sqlite3.Row]:
        with self._connect() as connection:
            return connection.execute(
                "SELECT * FROM artifacts WHERE run_id = ? ORDER BY name", (run_id,)
            ).fetchall()

    def get_artifact_for_session(self, run_id: str, artifact_name: str, session_id: str) -> sqlite3.Row | None:
        with self._connect() as connection:
            self._require_run(connection, run_id, session_id)
            return connection.execute(
                "SELECT * FROM artifacts WHERE run_id = ? AND name = ?", (run_id, artifact_name),
            ).fetchone()

    def list_artifacts_for_session(self, run_id: str, session_id: str) -> list[sqlite3.Row]:
        with self._connect() as connection:
            self._require_run(connection, run_id, session_id)
            return connection.execute(
                "SELECT * FROM artifacts WHERE run_id = ? ORDER BY name", (run_id,),
            ).fetchall()

    def list_unfinished_runs(self) -> list[sqlite3.Row]:
        with self._connect() as connection:
            return connection.execute(
                "SELECT * FROM runs WHERE status = 'RUNNING'"
            ).fetchall()

    def mark_runs_interrupted(
        self, run_ids: Iterable[str], *, expected_attempt: int | None = None,
    ) -> None:
        now = _utc_now()
        with self._connect() as connection:
            connection.executemany(
                """
                UPDATE runs SET
                    status = 'INTERRUPTED', error_code = 'INTERRUPTED',
                    updated_at_utc = ?, finished_at_utc = ?
                WHERE run_id = ? AND status = 'RUNNING' AND (? IS NULL OR attempt = ?)
                """,
                ((now, now, run_id, expected_attempt, expected_attempt) for run_id in run_ids),
            )

    def list_finished_staging(self) -> list[sqlite3.Row]:
        with self._connect() as connection:
            return connection.execute(
                """SELECT run_id, staging_dir FROM runs
                WHERE status != 'RUNNING' AND staging_dir IS NOT NULL"""
            ).fetchall()

    def clear_finished_staging(self, run_ids: Iterable[str]) -> None:
        now = _utc_now()
        with self._connect() as connection:
            connection.executemany(
                """UPDATE runs SET staging_dir = NULL, updated_at_utc = ?
                WHERE run_id = ? AND status != 'RUNNING' AND staging_dir IS NOT NULL""",
                ((now, run_id) for run_id in run_ids),
            )

    def list_succeeded_publications(self) -> list[sqlite3.Row]:
        with self._connect() as connection:
            return connection.execute(
                """
                SELECT run_id, published_dir FROM runs
                WHERE status = 'SUCCEEDED' AND published_dir IS NOT NULL
                """
            ).fetchall()

    def list_interrupted_publications(self) -> list[sqlite3.Row]:
        with self._connect() as connection:
            return connection.execute(
                """SELECT run_id, published_dir FROM runs
                WHERE status IN ('INTERRUPTED', 'FAILED') AND published_dir IS NOT NULL
                    AND NOT EXISTS (SELECT 1 FROM artifacts a WHERE a.run_id = runs.run_id)"""
            ).fetchall()

    def clear_interrupted_publications(self, run_ids: Iterable[str]) -> None:
        now = _utc_now()
        with self._connect() as connection:
            connection.executemany(
                """UPDATE runs SET published_dir = NULL, updated_at_utc = ?
                WHERE run_id = ? AND status IN ('INTERRUPTED', 'FAILED') AND published_dir IS NOT NULL
                    AND NOT EXISTS (SELECT 1 FROM artifacts a WHERE a.run_id = runs.run_id)""",
                ((now, run_id) for run_id in run_ids),
            )

    def list_session_metrics(self, session_id: str) -> list[dict]:
        with self._connect() as connection:
            if connection.execute("SELECT 1 FROM sessions WHERE session_id = ?", (session_id,)).fetchone() is None:
                raise LookupError("Session was not found")
            rows = connection.execute(
                """
                SELECT metric_id, definition_json, updated_at_utc
                FROM session_metrics
                WHERE session_id = ?
                ORDER BY updated_at_utc DESC, metric_id ASC
                """,
                (session_id,),
            ).fetchall()
        results: list[dict] = []
        for row in rows:
            data = json.loads(row["definition_json"])
            data["metric_id"] = row["metric_id"]
            data["scope"] = "session"
            data["updated_at_utc"] = row["updated_at_utc"]
            results.append(data)
        return results

    def upsert_session_metric(self, session_id: str, metric_id: str, definition: dict) -> dict:
        now = _utc_now()
        payload = {k: v for k, v in definition.items() if k not in {"updated_at_utc", "scope"}}
        payload["metric_id"] = metric_id
        encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            if connection.execute("SELECT 1 FROM sessions WHERE session_id = ?", (session_id,)).fetchone() is None:
                raise LookupError("Session was not found")
            exists = connection.execute(
                "SELECT 1 FROM session_metrics WHERE session_id = ? AND metric_id = ?",
                (session_id, metric_id),
            ).fetchone()
            if exists is None:
                count_row = connection.execute(
                    "SELECT COUNT(*) AS cnt FROM session_metrics WHERE session_id = ?",
                    (session_id,),
                ).fetchone()
                if count_row is not None and int(count_row["cnt"]) >= 32:
                    raise ValueError("Session metric limit (32) reached")
            connection.execute(
                """
                INSERT INTO session_metrics (session_id, metric_id, definition_json, created_at_utc, updated_at_utc)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(session_id, metric_id) DO UPDATE SET
                    definition_json = excluded.definition_json,
                    updated_at_utc = excluded.updated_at_utc
                """,
                (session_id, metric_id, encoded, now, now),
            )
        return {**payload, "scope": "session", "updated_at_utc": now}

    def delete_session_metric(self, session_id: str, metric_id: str) -> bool:
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            if connection.execute("SELECT 1 FROM sessions WHERE session_id = ?", (session_id,)).fetchone() is None:
                raise LookupError("Session was not found")
            cursor = connection.execute(
                "DELETE FROM session_metrics WHERE session_id = ? AND metric_id = ?",
                (session_id, metric_id),
            )
            return cursor.rowcount > 0

    def get_workspace_preferences(self, profile_key: str = "default") -> dict | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT preferences_json, updated_at_utc FROM workspace_preferences WHERE profile_key = ?",
                (profile_key,),
            ).fetchone()
        if row is None:
            return None
        data = json.loads(row["preferences_json"])
        data["updated_at_utc"] = row["updated_at_utc"]
        return data

    def save_workspace_preferences(self, preferences: dict, profile_key: str = "default") -> dict:
        now = _utc_now()
        payload = {k: v for k, v in preferences.items() if k != "updated_at_utc"}
        encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            connection.execute(
                """
                INSERT INTO workspace_preferences (profile_key, preferences_json, updated_at_utc)
                VALUES (?, ?, ?)
                ON CONFLICT(profile_key) DO UPDATE SET
                    preferences_json = excluded.preferences_json,
                    updated_at_utc = excluded.updated_at_utc
                """,
                (profile_key, encoded, now),
            )
        return {**payload, "updated_at_utc": now}
