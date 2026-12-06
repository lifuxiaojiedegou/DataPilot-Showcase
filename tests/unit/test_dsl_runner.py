import csv
import json
import sys
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from unittest.mock import Mock

import pytest

from agent_app import config
from agent_app.dsl.validator import validate_plan
from agent_app import runtime_core
from agent_app.runtime_core import dsl_engine, profile as core_profile
from agent_app.runtime_core.profile import profile_csv_path
from agent_app.sandbox import dsl_runner
from agent_app.sandbox.dsl_runner import DslRunnerError, _verify_snapshot_profile, run_dsl_plan
from agent_app.sandbox.executor import RunResult, SandboxExecutor, _python_import_ms
from agent_app.schemas import Context, PlanOut, ProfileOut
from agent_app.storage.db import RunStore
from agent_app.storage.intake import ingest_csv


IMAGE_ID = "sha256:" + "a" * 64


@pytest.fixture
def frozen_run(tmp_path):
    store = RunStore(tmp_path / "db.sqlite")
    store.init_db()
    inputs = tmp_path / "inputs"
    source = tmp_path / "tiny.csv"
    source.write_bytes(b"name,amount\natlas,1\n")
    record = ingest_csv(source, store, inputs, session_id="alice", dataset_id="tiny")
    profile = ProfileOut.model_validate(profile_csv_path(
        record.stored_path, dataset_id="tiny", profile_id="prof_tiny",
    ))
    ctx = Context(
        run_id="run_tiny", datasets=[record.dataset], policy_id="m1",
        remaining_ms=60_000, plan_retry_count=0, heal_count=0,
    )
    plan = PlanOut.model_validate({
        "route": "dsl", "boundary": None,
        "steps": [{
            "id": "s1", "op": "aggregate", "inputs": ["tiny"], "columns": [],
            "options": {"group_by": [], "aggregations": [{
                "output": "row_count", "reducer": "count", "column": None,
                "count_mode": "rows", "filters": [], "quantile": None,
            }]},
        }],
        "result": {
            "kind": "scalar", "source": "s1", "fields": [{
                "field": "row_count", "source_field": "row_count", "type": "integer",
                "unit": "count", "nullable": False,
            }], "key_columns": [], "order_by": [], "chart": None,
        },
    })
    profiles = {"tiny": profile}
    args = {
        "session_id": "alice", "ctx": ctx, "validated": validate_plan(plan, ctx=ctx, profiles=profiles),
        "profiles": profiles, "inputs_root": inputs,
    }
    return store, source, record, args


def test_dsl_runner_sends_original_authorized_snapshot_once(frozen_run):
    store, source, record, args = frozen_run
    source.write_bytes(b"name\nnew\n")
    ingest_csv(source, store, args["inputs_root"], session_id="alice", dataset_id="tiny")
    executor = Mock(spec=SandboxExecutor)
    executor.run_container.return_value = RunResult(args["ctx"].run_id, IMAGE_ID, exit_code=0)

    result = run_dsl_plan(executor, store, IMAGE_ID, **args)

    assert result.run_id == args["ctx"].run_id
    assert result.plan_sha256 == args["validated"].plan_sha256
    assert result.dataset_identities == ((record.dataset, record.version),)
    executor.run_container.assert_called_once()
    call = executor.run_container.call_args
    ticket, = call.args
    assert ticket["run_id"] == result.run_id and ticket["mode"] == "dsl_run"
    assert ticket["plan_sha256"] == args["validated"].plan_sha256
    assert ticket["datasets"] == [record.dataset.model_dump(mode="json")]
    assert call.kwargs["timeout"] == config.TIMEOUT_EXEC_SEC
    assert call.kwargs["finalize_on_success"] is False
    assert sha256(call.kwargs["inputs"]["tiny.csv"]).hexdigest() == record.sha256


def test_dsl_runner_closed_admission_does_not_trigger_container(frozen_run, tmp_path):
    store, _, _, args = frozen_run
    client = Mock()
    executor = SandboxExecutor(client, store, tmp_path / "staging")

    with pytest.raises(DslRunnerError, match="DSL sandbox is unavailable") as error:
        run_dsl_plan(executor, store, IMAGE_ID, **args)

    assert error.value.code == "INFRA_ERROR"
    assert not error.value.container_triggered
    client.containers.create.assert_not_called()


@pytest.mark.parametrize("mode", ["wrong_session", "tampered"])
def test_dsl_runner_checks_authorization_and_snapshot_before_container(frozen_run, mode):
    store, _, record, args = frozen_run
    if mode == "wrong_session":
        args["session_id"] = "bob"
        expected = "POLICY_DENIED"
    else:
        record.stored_path.write_bytes(b"name\nother\n")
        expected = "INFRA_ERROR"
    executor = Mock(spec=SandboxExecutor)

    with pytest.raises(DslRunnerError) as error:
        run_dsl_plan(executor, store, IMAGE_ID, **args)

    assert error.value.code == expected
    executor.run_container.assert_not_called()


def test_dsl_runner_checks_deadline_after_snapshot_verification(frozen_run, monkeypatch):
    store, _, _, args = frozen_run
    executor = Mock(spec=SandboxExecutor)
    clock = Mock(return_value=10.0)

    def verify_snapshot(*snapshot_args):
        _verify_snapshot_profile(*snapshot_args)
        clock.return_value = 12.0

    monkeypatch.setattr(dsl_runner, "monotonic", clock)
    monkeypatch.setattr(dsl_runner, "_verify_snapshot_profile", verify_snapshot)

    with pytest.raises(DslRunnerError, match="Execution budget exhausted before container start") as error:
        run_dsl_plan(executor, store, IMAGE_ID, deadline_monotonic=11.0, **args)

    assert error.value.code == "BUDGET_EXHAUSTED"
    assert error.value.container_triggered is False
    executor.run_container.assert_not_called()


def test_dsl_runner_rejects_stale_profile_for_reordered_snapshot(frozen_run):
    store, source, _, args = frozen_run
    source.write_bytes(b"amount,name\n1,atlas\n")
    new_record = ingest_csv(source, store, args["inputs_root"], session_id="alice", dataset_id="tiny")
    ctx = args["ctx"].model_copy(update={"datasets": [new_record.dataset]})
    args.update(ctx=ctx, validated=validate_plan(args["validated"].plan, ctx=ctx, profiles=args["profiles"]))
    executor = Mock(spec=SandboxExecutor)

    with pytest.raises(DslRunnerError, match="Profile does not match the frozen dataset header") as error:
        run_dsl_plan(executor, store, IMAGE_ID, **args)

    assert error.value.code == "SCHEMA_INVALID"
    executor.run_container.assert_not_called()


def test_dsl_runner_rejects_kind_mismatch_with_cached_profile(frozen_run):
    store, _, record, args = frozen_run
    cached = args["profiles"]["tiny"].model_dump()
    cached["columns"][1]["kind"] = "text"
    store.put_cached_profile(record.sha256, ProfileOut.model_validate(cached).model_dump_json())
    executor = Mock(spec=SandboxExecutor)

    with pytest.raises(DslRunnerError, match="Profile does not match the frozen dataset header") as error:
        run_dsl_plan(executor, store, IMAGE_ID, **args)

    assert error.value.code == "SCHEMA_INVALID"
    executor.run_container.assert_not_called()


def test_dsl_runner_preflights_header_larger_than_default_csv_field_limit(frozen_run):
    store, _, record, args = frozen_run
    long_header = "n" * 131_073
    raw = f"{long_header},amount\natlas,1\n".encode()
    profile = args["profiles"]["tiny"]
    profile.columns[0].label = long_header[:128]
    previous_limit = csv.field_size_limit(131_072)
    try:
        _verify_snapshot_profile(store, record.dataset, profile, raw)
        assert csv.field_size_limit() >= config.INPUT_MAX_BYTES
    finally:
        csv.field_size_limit(previous_limit)


@pytest.mark.parametrize(
    ("exit_code", "error_code", "expected"),
    [(2, "EXEC_ERROR", "EXEC_ERROR"), (3, "EXEC_ERROR", "RESOURCE_LIMIT"), (3, "TIMEOUT", "TIMEOUT")],
)
def test_dsl_runner_maps_interpreter_exits_only_after_exec_error(frozen_run, exit_code, error_code, expected):
    store, _, _, args = frozen_run
    run_id = args["ctx"].run_id
    store.create_run(run_id, session_id="alice")
    store.finish_run(run_id, "FAILED", error_code)
    executor = Mock(spec=SandboxExecutor)
    executor.run_container.return_value = RunResult(run_id, IMAGE_ID, exit_code=exit_code, error_code=error_code)

    with pytest.raises(DslRunnerError) as error:
        run_dsl_plan(executor, store, IMAGE_ID, **args)

    assert error.value.code == expected
    assert store.get_run(run_id)["error_code"] == expected


def test_dsl_runner_records_corrupt_gb18030_as_input_invalid(frozen_run, tmp_path, monkeypatch, capsys):
    store, source, _, args = frozen_run
    source.write_bytes(b"name,amount\natlas,\xff\n")
    record = ingest_csv(
        source, store, args["inputs_root"], session_id="alice", dataset_id="tiny",
        parser_profile_id="csv_gb18030_v1",
    )
    ctx = args["ctx"].model_copy(update={"datasets": [record.dataset]})
    args.update(ctx=ctx, validated=validate_plan(args["validated"].plan, ctx=ctx, profiles=args["profiles"]))

    monkeypatch.setitem(sys.modules, "runtime_core", runtime_core)
    monkeypatch.setitem(sys.modules, "runtime_core.dsl_engine", dsl_engine)
    monkeypatch.setitem(sys.modules, "runtime_core.profile", core_profile)
    entrypoint_path = Path(__file__).resolve().parents[2] / "docker" / "sandbox" / "entrypoint.py"
    spec = spec_from_file_location("sandbox_entrypoint", entrypoint_path)
    entrypoint = module_from_spec(spec)
    spec.loader.exec_module(entrypoint)
    sandbox_dir = tmp_path / "sandbox"
    sandbox_dir.mkdir()
    for name in ("JOB_DIR", "IN_DIR", "OUT_DIR"):
        monkeypatch.setattr(entrypoint, name, sandbox_dir)

    def run_entrypoint(ticket, *, inputs, run_id, **_):
        for name, raw in inputs.items():
            (sandbox_dir / name).write_bytes(raw)
        (sandbox_dir / "ticket.json").write_text(json.dumps(ticket), encoding="utf-8")
        with pytest.raises(dsl_engine.DslInputError, match="CSV is not valid GB18030"):
            dsl_engine.execute_dsl_job(ticket, sandbox_dir, sandbox_dir)
        previous_limit = csv.field_size_limit()
        try:
            with pytest.raises(SystemExit) as status:
                entrypoint.main()
        finally:
            csv.field_size_limit(previous_limit)
        assert status.value.code == 4
        stderr = capsys.readouterr().err.encode()
        message, metric = stderr.splitlines()
        assert message == b"DSL_ERROR:INPUT_INVALID:CSV is not valid GB18030"
        import_ms = _python_import_ms(metric)
        assert import_ms is not None and import_ms >= 0
        store.create_run(run_id, session_id="alice")
        store.finish_run(run_id, "FAILED", "EXEC_ERROR")
        return RunResult(
            run_id, IMAGE_ID, exit_code=status.value.code, error_code="EXEC_ERROR",
            stderr=stderr, container_triggered=True, python_import_ms=import_ms,
        )

    executor = Mock(spec=SandboxExecutor)
    executor.run_container.side_effect = run_entrypoint
    hint = "DSL input could not be decoded or parsed"
    with pytest.raises(DslRunnerError, match=hint) as error:
        run_dsl_plan(executor, store, IMAGE_ID, **args)

    assert error.value.code == "INPUT_INVALID"
    assert error.value.container_triggered
    assert error.value.python_import_ms is not None
    run = store.get_run(ctx.run_id)
    assert (run["status"], run["error_code"], run["error_hint"]) == ("FAILED", "INPUT_INVALID", hint)
