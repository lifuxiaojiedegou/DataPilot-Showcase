from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from contextlib import closing, contextmanager
from datetime import UTC, datetime
from decimal import Decimal
import os
from pathlib import Path
import sqlite3
from typing import TypedDict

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
"""

_MODEL_USAGE_TABLE = """
CREATE TABLE IF NOT EXISTS model_usage (
    usage_id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    utc_day TEXT NOT NULL,
    stage TEXT NOT NULL CHECK (stage IN ('PLAN', 'CODEGEN', 'SELF_HEAL')),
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
}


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
    observed_input_tokens: int | None
    observed_output_tokens: int | None
    cost_usd: Decimal
    transport_retries: int
    heal_round_calls: dict[int, int]
    billed_calls: int
    usage_sources: list[str]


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
            if "published_dir" not in run_columns:
                connection.execute("ALTER TABLE runs ADD COLUMN published_dir TEXT")
            usage_columns = {row["name"] for row in connection.execute("PRAGMA table_info(model_usage)")}
            if "input_tokens_observed" not in usage_columns:
                connection.execute("ALTER TABLE model_usage RENAME TO model_usage_legacy")
                connection.execute(_MODEL_USAGE_TABLE)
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
            for statement in _MODEL_USAGE_INDEXES:
                connection.execute(statement)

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
        prepare_snapshot: Callable[[], None] | None = None,
    ) -> int:
        with self._connect() as connection:
            if prepare_snapshot is not None:
                connection.execute("BEGIN IMMEDIATE")
                prepare_snapshot()
            row = connection.execute(
                """
                INSERT INTO datasets (
                    session_id, dataset_id, version, sha256, sheet, created_at_utc,
                    stored_path, byte_size, original_name, parser_profile_id, media_type
                )
                SELECT ?, ?, COALESCE(MAX(version), 0) + 1, ?, ?, ?, ?, ?, ?, ?, ?
                FROM datasets WHERE session_id = ? AND dataset_id = ?
                RETURNING version
                """,
                (
                    session_id, dataset_id, sha256, sheet, _utc_now(), str(stored_path),
                    byte_size, original_name, parser_profile_id, media_type,
                    session_id, dataset_id,
                ),
            ).fetchone()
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

    def get_dataset_version(self, session_id: str, dataset: Dataset) -> int | None:
        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT version FROM datasets
                WHERE session_id = ? AND dataset_id = ? AND sha256 = ?
                    AND sheet IS ? AND parser_profile_id = ?
                ORDER BY version DESC LIMIT 1
                """,
                (session_id, dataset.id, dataset.sha256, dataset.sheet, dataset.parser_profile_id),
            ).fetchone()
        return row["version"] if row is not None else None

    def get_cached_profile(
        self,
        sha256: str,
        *,
        sheet: str | None = None,
        parser_profile_id: str = "csv_utf8_v1",
        profile_version: str = "v1",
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

    def put_cached_profile(
        self,
        sha256: str,
        profile_json: str,
        *,
        sheet: str | None = None,
        parser_profile_id: str = "csv_utf8_v1",
        profile_version: str = "v1",
    ) -> None:
        sheet_key = "" if sheet is None else f":{sheet}"
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO profile_cache (
                    sha256, sheet_key, parser_profile_id, profile_version, profile_json, created_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT (sha256, sheet_key, parser_profile_id, profile_version)
                DO UPDATE SET profile_json = excluded.profile_json, created_at_utc = excluded.created_at_utc
                """,
                (sha256, sheet_key, parser_profile_id, profile_version, profile_json, _utc_now()),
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
    ) -> None:
        now = _utc_now()
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO runs (
                    run_id, session_id, dataset_id, dataset_version, status,
                    attempt, staging_dir, created_at_utc, updated_at_utc
                ) VALUES (?, ?, ?, ?, 'RUNNING', ?, ?, ?, ?)
                """,
                (
                    run_id, session_id, dataset_id, dataset_version, attempt,
                    str(staging_dir) if staging_dir is not None else None, now, now,
                ),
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
                    staging_dir = excluded.staging_dir, published_dir = NULL,
                    error_code = NULL, error_hint = NULL, finished_at_utc = NULL,
                    updated_at_utc = excluded.updated_at_utc
                WHERE runs.status = 'FAILED' AND runs.attempt < excluded.attempt
                    AND runs.session_id = excluded.session_id
                    AND runs.dataset_id IS excluded.dataset_id
                    AND runs.dataset_version IS excluded.dataset_version
                    AND NOT EXISTS (SELECT 1 FROM artifacts a WHERE a.run_id = runs.run_id)
                """,
                (run_id, session_id, dataset_id, dataset_version, attempt, staging, now, now),
            )
            if update.rowcount != 1:
                raise ValueError(f"Run {run_id} cannot start attempt {attempt}")

    def record_completed_decision_run(
        self, run_id: str, *, session_id: str, dataset_id: str | None = None, dataset_version: int | None = None,
    ) -> None:
        now = _utc_now()
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO runs (
                    run_id, session_id, dataset_id, dataset_version, status, attempt,
                    created_at_utc, updated_at_utc, finished_at_utc
                ) VALUES (?, ?, ?, ?, 'SUCCEEDED', 1, ?, ?, ?)
                """,
                (run_id, session_id, dataset_id, dataset_version, now, now, now),
            )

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
        billed: bool, usage_source: str, status: str,
    ) -> None:
        if status not in {"succeeded", "failed", "uncertain"}:
            raise ValueError("Invalid final model usage status")
        with self._connect() as connection:
            updated = connection.execute(
                """
                UPDATE model_usage
                SET input_tokens = ?, output_tokens = ?, input_tokens_observed = ?, output_tokens_observed = ?,
                    cost_usd = ?, billed = ?, usage_source = ?, status = ?
                WHERE usage_id = ? AND run_id = ? AND status = 'reserved'
                """,
                (
                    input_tokens, output_tokens, input_tokens_observed, output_tokens_observed,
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
        return {
            "call_count": len(rows),
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "observed_input_tokens": input_tokens if all(row["input_tokens_observed"] for row in rows) else None,
            "observed_output_tokens": output_tokens if all(row["output_tokens_observed"] for row in rows) else None,
            "cost_usd": sum((Decimal(row["cost_usd"]) for row in rows), Decimal(0)),
            "transport_retries": sum(row["transport_retry"] for row in rows),
            "heal_round_calls": dict(Counter(row["attempt"] for row in rows if row["stage"] == "SELF_HEAL")),
            "billed_calls": sum(row["billed"] for row in rows),
            "usage_sources": sorted({row["usage_source"] for row in rows}),
            "rows": rows,
        }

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
        *, expected_attempt: int | None = None,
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

    def revoke_run_artifacts(
        self, run_id: str, error_code: str, error_hint: str, *, expected_attempt: int | None = None,
    ) -> None:
        now = _utc_now()
        with self._connect() as connection:
            update = connection.execute(
                """
                UPDATE runs SET status = 'FAILED', error_code = ?, error_hint = ?, updated_at_utc = ?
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
