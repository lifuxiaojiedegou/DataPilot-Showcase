from collections.abc import Iterable, Iterator
from contextlib import closing, contextmanager
from datetime import UTC, datetime
from pathlib import Path
import sqlite3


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


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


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
            connection.executescript("BEGIN;\n" + _SCHEMA + "\nCOMMIT;")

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

    def get_run(self, run_id: str) -> sqlite3.Row | None:
        with self._connect() as connection:
            return connection.execute(
                "SELECT * FROM runs WHERE run_id = ?", (run_id,)
            ).fetchone()

    def list_unfinished_runs(self) -> list[sqlite3.Row]:
        with self._connect() as connection:
            return connection.execute(
                "SELECT * FROM runs WHERE status = 'RUNNING'"
            ).fetchall()

    def mark_runs_interrupted(self, run_ids: Iterable[str]) -> None:
        now = _utc_now()
        with self._connect() as connection:
            connection.executemany(
                """
                UPDATE runs SET
                    status = 'INTERRUPTED', error_code = 'INTERRUPTED',
                    updated_at_utc = ?, finished_at_utc = ?
                WHERE run_id = ? AND status = 'RUNNING'
                """,
                ((now, now, run_id) for run_id in run_ids),
            )

    def list_interrupted_staging(self) -> list[sqlite3.Row]:
        with self._connect() as connection:
            return connection.execute(
                """SELECT run_id, staging_dir FROM runs
                WHERE status = 'INTERRUPTED' AND staging_dir IS NOT NULL"""
            ).fetchall()

    def clear_interrupted_staging(self, run_ids: Iterable[str]) -> None:
        now = _utc_now()
        with self._connect() as connection:
            connection.executemany(
                """UPDATE runs SET staging_dir = NULL, updated_at_utc = ?
                WHERE run_id = ? AND status = 'INTERRUPTED'""",
                ((now, run_id) for run_id in run_ids),
            )
