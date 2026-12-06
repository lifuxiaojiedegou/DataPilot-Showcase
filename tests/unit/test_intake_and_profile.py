import hashlib
import json
import os
import sqlite3
from contextlib import closing
from pathlib import Path
from unittest.mock import Mock

import pytest

from agent_app import config
from agent_app.runtime_core import profile as profiler
from agent_app.sandbox.collector import CollectedOutput
from agent_app.sandbox.executor import RunResult, SandboxExecutor
from agent_app.sandbox.profile_runner import (
    ProfileExecutionError,
    project_columns_for_plan,
    run_profile_dataset,
)
from agent_app.schemas import Column, ProfileOut
from agent_app.storage.db import RunStore
from agent_app.storage.intake import (
    IntakeError,
    ingest_csv,
    ingest_dataset,
    load_authorized_dataset_bytes,
)


@pytest.fixture
def store(tmp_path):
    db = RunStore(tmp_path / "db.sqlite")
    db.init_db()
    return db


@pytest.mark.parametrize(
    ("name", "data", "message"),
    [
        pytest.param("data.csv", b"", "Input file is empty", id="empty"),
        pytest.param("data.csv", b"\x7fELFpayload", None, id="elf"),
        pytest.param("data.csv", b"MZ\x90\x00payload", None, id="pe"),
        pytest.param("data.csv", b"\x89PNG\r\n\x1a\n", None, id="png"),
        pytest.param("data.csv", b"\xff\xd8\xffpayload", None, id="jpeg"),
        pytest.param("data.csv", b"GIF87apayload", None, id="gif87a"),
        pytest.param("data.csv", b"GIF89apayload", None, id="gif89a"),
        pytest.param("data.csv", b"PK\x03\x04", None, id="zip-local"),
        pytest.param("data.csv", b"PK\x05\x06", None, id="zip-empty"),
        pytest.param("data.csv", b"PK\x07\x08", None, id="zip-spanned"),
        pytest.param("data.csv", b"%PDF-1.7\n", None, id="pdf"),
        pytest.param("data.csv", b"\x1f\x8bpayload", None, id="gzip"),
        pytest.param("data.csv", b"SQLite format 3\x00", None, id="sqlite"),
        pytest.param("data.csv", b"a" * 511 + b"\x00", None, id="nul-at-header-edge"),
        pytest.param("data.XLSX", b"name\natlas\n", "scheduled for M2", id="xlsx"),
    ],
)
def test_intake_rejects_invalid_files(store, tmp_path, name, data, message):
    source = tmp_path / name
    source.write_bytes(data)
    inputs = tmp_path / "inputs"
    with pytest.raises(IntakeError, match=message) as error:
        ingest_csv(source, store, inputs, session_id="session")

    assert error.value.code == "INPUT_INVALID"
    assert not inputs.exists() or not list(inputs.iterdir())


def test_intake_rejects_missing_files_directories_and_invalid_dataset_id(store, tmp_path):
    source = tmp_path / "data.csv"
    source.write_bytes(b"name\natlas\n")
    inputs = tmp_path / "inputs"
    for path, dataset_id in (
        (tmp_path / "missing.csv", None),
        (tmp_path, None),
        (source, "../invalid"),
    ):
        with pytest.raises(IntakeError) as error:
            ingest_csv(path, store, inputs, session_id="session", dataset_id=dataset_id)
        assert error.value.code == "INPUT_INVALID"


def test_intake_rejects_unsupported_parser_profile(store, tmp_path):
    source = tmp_path / "data.csv"
    source.write_bytes(b"name\natlas\n")
    inputs = tmp_path / "inputs"

    with pytest.raises(IntakeError, match="Unsupported parser profile ID") as error:
        ingest_csv(source, store, inputs, session_id="alice", parser_profile_id="other")

    assert error.value.code == "INPUT_INVALID"
    assert not inputs.exists()


def test_intake_accepts_mz_csv_header(store, tmp_path):
    source = tmp_path / "data.csv"
    data = b"MZ_score,val\n1,2\n"
    source.write_bytes(data)

    record = ingest_csv(source, store, tmp_path / "inputs", session_id="alice")

    assert record.stored_path.read_bytes() == data


def test_xlsx_default_dataset_id_includes_selected_sheet(store, tmp_path):
    workbook = tmp_path / "book.xlsx"
    workbook.write_bytes(b"PK\x03\x04opaque workbook data")
    inputs = tmp_path / "inputs"
    checksum = hashlib.sha256(workbook.read_bytes()).hexdigest()

    default = ingest_dataset(workbook, store, inputs, session_id="alice")
    first = ingest_dataset(workbook, store, inputs, session_id="alice", sheet="First")
    second = ingest_dataset(workbook, store, inputs, session_id="alice", sheet="Second")
    explicit = ingest_dataset(workbook, store, inputs, session_id="alice", dataset_id="custom", sheet="Second")

    assert default.dataset_id == f"ds_{checksum[:12]}"
    for record in (first, second):
        digest = hashlib.sha256(f"{checksum}\x00{record.sheet}".encode("utf-8")).hexdigest()
        assert record.dataset_id == f"ds_{digest[:12]}"
        assert store.get_dataset("alice", record.dataset_id)["sheet"] == record.sheet
        assert record.version == 1
    assert first.dataset_id != second.dataset_id and explicit.dataset_id == "custom"
    assert list(inputs.iterdir()) == [default.stored_path]


@pytest.mark.parametrize("existing_snapshot", [False, True])
def test_intake_rolls_back_new_snapshot_on_db_failure(store, tmp_path, monkeypatch, existing_snapshot):
    source = tmp_path / "data.csv"
    source.write_bytes(b"name\natlas\n")
    inputs = tmp_path / "inputs"
    expected = []
    if existing_snapshot:
        record = ingest_csv(source, store, inputs, session_id="alice")
        expected = [record.stored_path]
    register = store.register_dataset

    def fail_after_snapshot(*args, prepare_snapshot, **kwargs):
        def prepare_and_fail():
            prepare_snapshot()
            raise sqlite3.OperationalError("DB failure")

        return register(*args, prepare_snapshot=prepare_and_fail, **kwargs)

    monkeypatch.setattr(store, "register_dataset", fail_after_snapshot)

    with pytest.raises(sqlite3.OperationalError, match="DB failure"):
        ingest_csv(source, store, inputs, session_id="bob")

    assert list(inputs.iterdir()) == expected


def test_intake_rollback_keeps_a_snapshot_committed_by_another_session(store, tmp_path, monkeypatch):
    source = tmp_path / "data.csv"
    content = b"name\natlas\n"
    source.write_bytes(content)
    inputs = tmp_path / "inputs"
    concurrent = RunStore(store.path)
    with closing(sqlite3.connect(store.path)) as db, db:
        db.execute(
            """
            CREATE TRIGGER reject_alice BEFORE INSERT ON datasets
            WHEN NEW.session_id = 'alice'
            BEGIN SELECT RAISE(ABORT, 'alice insert failed'); END
            """
        )
    cleanup = store.cleanup_unreferenced_snapshot

    def commit_other_session_before_cleanup(stored_path, *, sha256):
        # Bob sees the hard link after Alice's transaction fails, before it is cleaned up.
        assert stored_path.is_file()
        legacy_path = inputs.with_name("INPUTS") / stored_path.name
        if not legacy_path.is_file():
            legacy_path = inputs / ".." / inputs.name / stored_path.name
        assert str(legacy_path) != str(stored_path)
        concurrent.register_dataset("bob", "shared", sha256, legacy_path, len(content), source.name)
        cleanup(stored_path, sha256=sha256)

    monkeypatch.setattr(store, "cleanup_unreferenced_snapshot", commit_other_session_before_cleanup)

    with pytest.raises(sqlite3.IntegrityError, match="alice insert failed"):
        ingest_csv(source, store, inputs, session_id="alice", dataset_id="shared")

    row = concurrent.get_dataset("bob", "shared")
    assert Path(row["stored_path"]).read_bytes() == content
    assert list(inputs.iterdir()) == [inputs.resolve() / Path(row["stored_path"]).name]
    assert store.get_dataset("alice", "shared") is None


def test_intake_and_authorized_load_reject_reparse_inputs_root(store, tmp_path):
    source = tmp_path / "data.csv"
    source.write_bytes(b"name\natlas\n")
    inputs = tmp_path / "inputs"
    record = ingest_csv(source, store, inputs, session_id="alice")
    physical = inputs.rename(tmp_path / "physical")
    if os.name == "nt":
        import _winapi

        _winapi.CreateJunction(str(physical), str(inputs))
    else:
        inputs.symlink_to(physical, target_is_directory=True)

    with pytest.raises(IntakeError, match="Could not store the input snapshot") as error:
        ingest_csv(source, store, inputs, session_id="bob")
    assert error.value.code == "INFRA_ERROR"
    assert list(physical.iterdir()) == [physical / record.stored_path.name]

    with pytest.raises(IntakeError, match="Dataset integrity mismatch") as error:
        load_authorized_dataset_bytes(store, session_id="alice", dataset_id=record.dataset.id)
    assert error.value.code == "INFRA_ERROR"


def test_authorized_load_rejects_snapshot_outside_configured_inputs_root(store, tmp_path):
    source = tmp_path / "data.csv"
    source.write_bytes(b"name\natlas\n")
    inputs = tmp_path / "inputs"
    record = ingest_csv(source, store, inputs, session_id="alice")
    other_root = tmp_path / "other"
    other_root.mkdir()

    _, raw = load_authorized_dataset_bytes(
        store, session_id="alice", dataset_id=record.dataset.id, inputs_root=inputs,
    )
    assert raw == source.read_bytes()
    with pytest.raises(IntakeError, match="Dataset integrity mismatch") as error:
        load_authorized_dataset_bytes(
            store, session_id="alice", dataset_id=record.dataset.id, inputs_root=other_root,
        )
    assert error.value.code == "INFRA_ERROR"


def test_intake_stops_at_size_limit_and_removes_temp_file(store, tmp_path):
    source = tmp_path / "large.csv"
    with source.open("wb") as stream:
        stream.write(b"name\n" + b"a" * 512)
        stream.seek(config.INPUT_MAX_BYTES)
        stream.write(b"\n")
    inputs = tmp_path / "inputs"
    with pytest.raises(IntakeError, match="Input file exceeds 64 MiB") as error:
        ingest_csv(source, store, inputs, session_id="session")
    assert error.value.code == "RESOURCE_LIMIT"
    assert not list(inputs.iterdir())


def test_snapshot_deduplication_versions_and_session_authorization(store, tmp_path):
    source = tmp_path / "data.csv"
    inputs = tmp_path / "inputs"
    original = b"name\natlas\n"
    source.write_bytes(original)
    first = ingest_csv(source, store, inputs, session_id="alice")
    digest = hashlib.sha256(original).hexdigest()
    assert first.dataset.sha256 == digest
    assert first.stored_path == inputs / f"{digest}.csv"
    assert first.byte_size == len(original)

    retry = ingest_csv(source, store, inputs, session_id="alice")
    assert retry.dataset == first.dataset
    assert (first.version, retry.version) == (1, 2)
    assert list(inputs.iterdir()) == [first.stored_path]

    changed = b"name\nbeacon\n"
    source.write_bytes(changed)
    third = ingest_csv(
        source, store, inputs, session_id="alice", dataset_id=first.dataset.id,
    )
    assert third.version == 3
    assert third.stored_path != first.stored_path
    assert first.stored_path.read_bytes() == original
    latest, latest_bytes = load_authorized_dataset_bytes(
        store, session_id="alice", dataset_id=first.dataset.id,
    )
    pinned, pinned_bytes = load_authorized_dataset_bytes(
        store, session_id="alice", dataset_id=first.dataset.id, version=1,
    )
    assert (latest.version, latest_bytes) == (3, changed)
    assert (pinned.version, pinned_bytes) == (1, original)

    for version in (None, 1):
        with pytest.raises(IntakeError, match="Dataset not authorized for session") as error:
            load_authorized_dataset_bytes(
                store, session_id="bob", dataset_id=first.dataset.id, version=version,
            )
        assert error.value.code == "POLICY_DENIED"


@pytest.mark.parametrize("remove", [False, True], ids=["changed", "missing"])
def test_authorized_load_checks_snapshot_integrity(store, tmp_path, remove):
    source = tmp_path / "data.csv"
    source.write_bytes(b"column\n123\n")
    inputs = tmp_path / "inputs"
    record = ingest_csv(source, store, inputs, session_id="alice")
    if remove:
        record.stored_path.unlink()
    else:
        record.stored_path.write_bytes(b"column\n456\n")

    with pytest.raises(IntakeError, match="Dataset integrity mismatch") as error:
        load_authorized_dataset_bytes(store, session_id="alice", dataset_id=record.dataset.id)
    assert error.value.code == "INFRA_ERROR"
    if not remove:
        with pytest.raises(IntakeError) as error:
            ingest_csv(source, store, inputs, session_id="alice")
        assert error.value.code == "INFRA_ERROR"
        assert record.stored_path.read_bytes() == b"column\n456\n"
        assert list(inputs.iterdir()) == [record.stored_path]


def test_store_migrates_existing_datasets_and_keeps_version_history(tmp_path):
    path = tmp_path / "old.sqlite"
    sha256 = "a" * 64
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("""
            CREATE TABLE datasets (
                session_id TEXT NOT NULL,
                dataset_id TEXT NOT NULL,
                version INTEGER NOT NULL CHECK (version > 0),
                sha256 TEXT NOT NULL,
                sheet TEXT,
                created_at_utc TEXT NOT NULL,
                PRIMARY KEY (session_id, dataset_id, version)
            )
        """)
        db.execute(
            "INSERT INTO datasets VALUES ('alice', 'orders', 1, ?, NULL, '2000-01-01')",
            (sha256,),
        )

    store = RunStore(path)
    store.init_db()
    store.init_db()
    assert store.get_dataset("alice", "orders", 1)["sha256"] == sha256
    file_path = tmp_path / "orders.csv"
    version = store.register_dataset("alice", "orders", sha256, str(file_path), 20, "orders.csv")
    assert version == 2
    latest = store.get_dataset("alice", "orders")
    assert (latest["version"], latest["stored_path"], latest["byte_size"]) == (2, str(file_path), 20)
    assert (latest["original_name"], latest["parser_profile_id"], latest["media_type"]) == (
        "orders.csv", "csv_utf8_v1", "text/csv",
    )
    assert store.get_dataset("bob", "orders") is None


def test_profile_cache_separates_hash_sheet_parser_and_version(store):
    sha256 = "a" * 64
    alternate_version = "test-profile-version"
    store.put_cached_profile(sha256, '{"value":1}')
    store.put_cached_profile(sha256, '{"value":2}', sheet="sheet_a")
    store.put_cached_profile(sha256, '{"value":3}', parser_profile_id="custom")
    store.put_cached_profile(sha256, '{"value":4}', profile_version=alternate_version)
    store.put_cached_profile(sha256, '{"value":5}')

    assert store.get_cached_profile(sha256) == '{"value":5}'
    assert store.get_cached_profile(sha256, sheet="sheet_a") == '{"value":2}'
    assert store.get_cached_profile(sha256, parser_profile_id="custom") == '{"value":3}'
    assert store.get_cached_profile(sha256, profile_version=alternate_version) == '{"value":4}'
    assert store.get_cached_profile("b" * 64) is None


def test_csv_profiler_infers_types_over_all_rows_and_keeps_zero(tmp_path):
    path = tmp_path / "types.csv"
    path.write_text(
        "day,instant,indicator,quantity,amount,enabled,note,unknown,mixed,locked\n"
        "2024-03-01,2024-03-01T03:01:00Z,0,+9,0.00,TRUE,unique-secret-a,,2020-01-01,2019-01-01\n"
        "2024-03-02,2024-03-02 03:01:00+08:00,1,0,2e-4,false,unique-secret-b,  ,tail-secret,2019-01-02\n"
        "2024-02-29,2024-02-29T03:01:00,0,-2,0.0,True,unique-secret-c,,17,2019-01-03\n",
        encoding="utf-8-sig",
    )

    result = profiler.profile_dataset_path(path, dataset_id="types", profile_id="prof_types", text_columns=("c10",))
    profile = ProfileOut.model_validate(result)
    assert (profile.dataset_id, profile.profile_id, profile.row_count) == ("types", "prof_types", 3)
    assert [column.id for column in profile.columns] == [f"c{i:02d}" for i in range(1, 11)]
    assert [column.kind for column in profile.columns] == [
        "date", "timestamp", "integer", "integer", "decimal", "boolean", "text", "unknown", "text", "text",
    ]
    assert [column.null_count for column in profile.columns] == [0, 0, 0, 0, 0, 0, 0, 3, 0, 0]
    assert [column.nullable for column in profile.columns] == [False] * 7 + [True, False, False]
    assert all(column.parse_errors == 0 for column in profile.columns)
    assert profile.issue_codes == []
    assert [(column.min_date, column.max_date) for column in profile.columns[:2]] == [
        ("2024-02-29", "2024-03-02"), ("2024-02-29", "2024-03-02"),
    ]
    assert all({"min_date", "max_date"}.isdisjoint(column) for column in result["columns"][2:])
    assert profile.model_dump(mode="json") == result
    assert "secret" not in json.dumps(result)


def test_csv_profiler_reports_ragged_duplicate_blank_and_non_finite(tmp_path):
    path = tmp_path / "issues.csv"
    long_label = "x" * 130
    path.write_text(
        f'dup,dup," \t ","a\tb\nc",{long_label},nonfinite\n'
        "1,2, ,4,5,NaN\n"
        "3,4\n"
        "5,6,7,8,9,-Inf,additional-secret\n"
        "7,8,9,10,11,+inf\n"
        "9,10,11,12,13,Infinity\n"
        "11,12,13,14,15,-Infinity\n",
        encoding="utf-8",
        newline="",
    )
    result = profiler.profile_csv_path(path, dataset_id="issues", profile_id="prof_issues")
    profile = ProfileOut.model_validate(result)
    assert profile.issue_codes == [
        "blank_header", "duplicate_headers", "non_finite_values", "ragged_rows",
    ]
    assert profile.row_count == 6
    assert [column.label for column in profile.columns] == [
        "dup", "dup", "", "a b c", long_label[:128], "nonfinite",
    ]
    assert [column.parse_errors for column in profile.columns] == [0, 0, 1, 1, 1, 7]
    assert [column.null_count for column in profile.columns] == [0, 0, 2, 1, 1, 6]
    assert profile.columns[-1].kind == "unknown"
    assert "additional-secret" not in json.dumps(result)


def test_csv_profiler_preserves_types_with_whitespace_and_invalid_values(tmp_path):
    path = tmp_path / "invalid_values.csv"
    path.write_text(
        "quantity,amount,day,instant\n"
        " 0 , NaN ,2025-02-28,2025-02-28T16:00:00\n"
        " 42 ,7, 2025-02-30 ,2025-02-28 26:00:00\n",
        encoding="utf-8",
    )

    result = profiler.profile_csv_path(path, dataset_id="values", profile_id="prof_values")
    profile = ProfileOut.model_validate(result)
    assert profile.issue_codes == ["invalid_dates", "non_finite_values"]
    assert [column.kind for column in profile.columns] == ["integer", "integer", "date", "timestamp"]
    assert [column.parse_errors for column in profile.columns] == [0, 1, 1, 1]
    assert [column.null_count for column in profile.columns] == [0, 1, 1, 1]
    assert [column.nullable for column in profile.columns] == [False, True, True, True]
    assert [(column.min_date, column.max_date) for column in profile.columns[2:]] == [("2025-02-28", "2025-02-28")] * 2


def test_csv_profiler_accepts_headers_without_data(tmp_path):
    path = tmp_path / "empty_dataset.csv"
    path.write_bytes(b"name,value\n")
    result = profiler.profile_csv_path(path, dataset_id="empty", profile_id="prof_empty")
    assert result["row_count"] == 0
    assert result["issue_codes"] == ["empty_dataset"]
    assert [column["kind"] for column in result["columns"]] == ["unknown", "unknown"]


@pytest.mark.parametrize("data", [b"", b"\n1,2\n", b"column\n\xff\n"])
def test_csv_profiler_rejects_missing_header_and_invalid_utf8(tmp_path, data):
    path = tmp_path / "invalid.csv"
    path.write_bytes(data)
    expected = "CSV is not valid UTF-8" if b"\xff" in data else None
    with pytest.raises(profiler.ProfileInputError, match=expected):
        profiler.profile_csv_path(path, dataset_id="invalid", profile_id="prof_invalid")


@pytest.mark.parametrize(
    ("col_count", "field_count", "row_count", "message"),
    [
        (51, 51, 0, "Column count exceeds 50"),
        (1, 51, 1, "Row field count exceeds 50"),
        (1, 1, 200_001, "Row count exceeds 200000"),
        (50, 50, 40_001, "Total cells exceed 2000000"),
        (1, 50, 40_001, "Total cells exceed 2000000"),
    ],
)
def test_csv_profiler_enforces_resource_limits(tmp_path, col_count, field_count, row_count, message):
    path = tmp_path / "over_limit.csv"
    header = ",".join(f"col_{i}" for i in range(col_count))
    row = ",".join("0" for _ in range(field_count))
    path.write_bytes(f"{header}\n".encode() + f"{row}\n".encode() * row_count)
    with pytest.raises(profiler.ProfileLimitError, match=message):
        profiler.profile_csv_path(path, dataset_id="large", profile_id="prof_large")


def test_profile_runner_authorizes_and_verifies_before_cache_lookup(store, tmp_path):
    source = tmp_path / "sales.csv"
    raw = b"amount\n120\n"
    source.write_bytes(raw)
    record = ingest_csv(source, store, tmp_path / "inputs", session_id="alice", dataset_id="sales")
    executor = Mock(spec=SandboxExecutor)
    image_id = "sha256:image"

    def run(ticket, **kwargs):
        assert ticket["mode"] == "profile"
        assert ticket["dataset_id"] == record.dataset.id
        assert ticket["parser_profile_id"] == record.dataset.parser_profile_id
        assert kwargs == {
            "image_id": image_id, "inputs": {"dataset.csv": raw},
            "session_id": "alice", "dataset_id": "sales", "dataset_version": record.version,
            "timeout": config.TIMEOUT_PROFILE_SEC, "deadline_monotonic": None,
        }
        profile = profiler.profile_csv_path(
            source, dataset_id=ticket["dataset_id"], profile_id=ticket["profile_id"],
        )
        data = json.dumps(profile).encode()
        return RunResult(
            run_id="run", image_digest=image_id, exit_code=0, container_triggered=True,
            outputs={"result.json": CollectedOutput(data, hashlib.sha256(data).hexdigest(), profile)},
        )

    executor.run_container.side_effect = run
    miss = run_profile_dataset(
        executor, store, image_id, session_id="alice", dataset_id="sales", dataset_version=record.version,
    )
    assert (miss.cache_hit, miss.container_triggered, miss.run_id) == (False, True, "run")
    assert miss.profile.columns[0].kind == "integer"
    hit = run_profile_dataset(executor, store, image_id, session_id="alice", dataset_id="sales")
    assert (hit.cache_hit, hit.container_triggered, hit.run_id) == (True, False, None)
    assert hit.profile == miss.profile

    with pytest.raises(IntakeError) as error:
        run_profile_dataset(executor, store, image_id, session_id="bob", dataset_id="sales")
    assert error.value.code == "POLICY_DENIED"

    ingest_csv(source, store, tmp_path / "inputs", session_id="bob", dataset_id="alias")
    alias = run_profile_dataset(executor, store, image_id, session_id="bob", dataset_id="alias")
    assert alias.cache_hit and not alias.container_triggered
    assert alias.profile.dataset_id == alias.profile.columns[0].dataset_id == "alias"
    assert alias.profile.profile_id == miss.profile.profile_id
    assert miss.profile.dataset_id == miss.profile.columns[0].dataset_id == "sales"

    record.stored_path.write_bytes(b"amount\n240\n")
    with pytest.raises(IntakeError) as error:
        run_profile_dataset(executor, store, image_id, session_id="alice", dataset_id="sales")
    assert error.value.code == "INFRA_ERROR"
    executor.run_container.assert_called_once()


@pytest.mark.parametrize(
    ("exit_code", "executor_code", "profile_code"),
    [
        (2, "EXEC_ERROR", "INPUT_INVALID"),
        (3, "EXEC_ERROR", "RESOURCE_LIMIT"),
        (2, "RESOURCE_LIMIT", "RESOURCE_LIMIT"),
        (2, "TIMEOUT", "TIMEOUT"),
        (3, "CANCELLED", "CANCELLED"),
        (2, "POLICY_DENIED", "POLICY_DENIED"),
        (3, "INFRA_ERROR", "INFRA_ERROR"),
    ],
)
def test_profile_runner_maps_container_failure(store, tmp_path, exit_code, executor_code, profile_code):
    source = tmp_path / "data.csv"
    source.write_bytes(b"amount\n1\n")
    record = ingest_csv(source, store, tmp_path / "inputs", session_id="alice")
    status = "CANCELLED" if executor_code == "CANCELLED" else "FAILED"
    store.create_run("run", session_id="alice", dataset_id=record.dataset_id, dataset_version=record.version)
    store.finish_run("run", status, executor_code, "Execution failed")
    executor = Mock(spec=SandboxExecutor)
    executor.run_container.return_value = RunResult(
        run_id="run", image_digest="sha256:image", exit_code=exit_code,
        error_code=executor_code, error_hint="Execution failed",
        stderr=(
            f"Other stderr\nPROFILE_ERROR:{profile_code}:Detailed failure\nSANDBOX_METRIC:python_import_ms=2.5\n".encode()
            if executor_code == "EXEC_ERROR" else b""
        ),
    )
    with pytest.raises(ProfileExecutionError) as error:
        run_profile_dataset(executor, store, "sha256:image", session_id="alice", dataset_id=record.dataset.id)
    assert error.value.code == profile_code
    assert error.value.hint == ("Detailed failure" if executor_code == "EXEC_ERROR" else "Execution failed")
    row = store.get_run("run")
    assert (row["status"], row["error_code"], row["error_hint"]) == (status, profile_code, error.value.hint)
    assert store.get_cached_profile(record.dataset.sha256) is None


@pytest.mark.parametrize(
    ("output_kind", "expected_code"),
    [
        ("missing", "MISSING_OUTPUT"),
        ("invalid", "SCHEMA_INVALID"),
        ("wrong_dataset", "SCHEMA_INVALID"),
    ],
)
def test_profile_runner_records_rejected_output(store, tmp_path, output_kind, expected_code):
    source = tmp_path / "data.csv"
    source.write_bytes(b"amount\n1\n")
    record = ingest_csv(source, store, tmp_path / "inputs", session_id="alice")
    store.create_run("run", session_id="alice", dataset_id=record.dataset_id, dataset_version=record.version)
    store.finish_run("run", "SUCCEEDED")
    executor = Mock(spec=SandboxExecutor)
    outputs = {}
    if output_kind != "missing":
        payload = profiler.profile_csv_path(source, dataset_id="other_dataset", profile_id="prof_out")
        if output_kind == "invalid":
            payload["columns"][0]["nullable"] = True
        data = json.dumps(payload).encode()
        outputs["result.json"] = CollectedOutput(data, hashlib.sha256(data).hexdigest(), payload)
    executor.run_container.return_value = RunResult(
        run_id="run", image_digest="sha256:image", exit_code=0, outputs=outputs,
    )

    with pytest.raises(ProfileExecutionError) as error:
        run_profile_dataset(executor, store, "sha256:image", session_id="alice", dataset_id=record.dataset_id)

    assert error.value.code == expected_code
    row = store.get_run("run")
    assert (row["status"], row["error_code"], row["error_hint"]) == ("FAILED", expected_code, error.value.hint)
    assert store.get_cached_profile(record.sha256) is None


def test_profile_runner_rejects_inconsistent_cache_before_rebinding(store, tmp_path):
    source = tmp_path / "data.csv"
    source.write_bytes(b"amount\n1\n")
    record = ingest_csv(source, store, tmp_path / "inputs", session_id="alice")
    payload = profiler.profile_csv_path(source, dataset_id="cached_dataset", profile_id="prof_out")
    payload["columns"][0]["dataset_id"] = "unrelated_dataset"
    store.put_cached_profile(record.sha256, json.dumps(payload), profile_version=profiler.PROFILE_VERSION)
    executor = Mock(spec=SandboxExecutor)

    with pytest.raises(ProfileExecutionError, match="Cached profile failed validation") as error:
        run_profile_dataset(executor, store, "sha256:image", session_id="alice", dataset_id=record.dataset_id)

    assert error.value.code == "SCHEMA_INVALID"
    executor.run_container.assert_not_called()


def test_project_columns_prioritizes_matches_and_caps_result():
    columns = [
        Column(
            id=f"c{i:02d}", label="Net Revenue" if i == 32 else f"Field {i}",
            kind="integer", nullable=False, null_count=0, parse_errors=0, dataset_id="orders",
        )
        for i in range(1, 36)
    ]
    question = "Compare NET REVENUE with C35"
    assert project_columns_for_plan(columns, question) == [columns[31], columns[34], *columns[:22]]
    assert project_columns_for_plan(columns, question, max_columns=35) == [
        columns[31], columns[34], *columns[:22],
    ]
    assert project_columns_for_plan(columns, "unmatched", max_columns=3) == columns[:3]
