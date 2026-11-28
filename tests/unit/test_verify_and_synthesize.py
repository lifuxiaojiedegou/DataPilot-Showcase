from contextlib import closing
from dataclasses import replace
from hashlib import sha256
import json
import shutil
import sqlite3
import struct
from unittest.mock import Mock
import zlib

import pytest

from agent_app.dsl.validator import validate_plan
from agent_app.eval_adapter import build_attempt_from_bundle, extract_extra_claims
from agent_app.runtime_core import dsl_engine
from agent_app.runtime_core.profile import profile_csv_path
from agent_app.sandbox.collector import CollectedOutput, collect_outputs
from agent_app.sandbox.dsl_runner import DslRunOutcome
from agent_app.sandbox.executor import SandboxExecutor, SandboxInfraError
from agent_app.schemas import CompletedAnswer, Context, PlanOut, ProfileOut
from agent_app.storage.db import RunStore
from agent_app.storage.intake import ingest_csv
from agent_app.synthesize.templates import synthesize_answer
from agent_app.verify.verifier import VerificationError, verify_and_publish


def _render_test_png(_plot, path):
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    path.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 0, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(b"\0\0"))
        + chunk(b"IEND", b"")
    )


def _digest(value):
    return sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


@pytest.fixture
def executed(tmp_path, monkeypatch):
    def make(kind, *, empty_sample=False, timestamp_order=False):
        store = RunStore(tmp_path / "runs.sqlite")
        store.init_db()
        in_dir, out_dir = tmp_path / "in", tmp_path / "out"
        in_dir.mkdir()
        out_dir.mkdir()
        csv = in_dir / "data.csv"
        csv_data = (
            "category,amount\n2026-01-01T00:30:00Z,1.00\n2026-01-01T01:00:00+02:00,2.50\n"
            if timestamp_order else "category,amount\n文具,1.00\n书籍,2.50\n"
        )
        csv.write_text(csv_data, encoding="utf-8")
        record = ingest_csv(csv, store, tmp_path / "snapshots", session_id="session", dataset_id="data")
        context = Context(
            run_id="run_verify", datasets=[record.dataset], policy_id="m1",
            remaining_ms=100_000, plan_retry_count=0, heal_count=0,
        )
        profile = ProfileOut.model_validate(profile_csv_path(csv, dataset_id="data", profile_id="profile"))
        steps = [
            {"id": "s1", "op": "filter", "inputs": ["data"], "columns": [],
             "options": {"filters": [{"column_id": "c02", "operator": "gt", "value": 0}]}},
            {"id": "s2", "op": "aggregate", "inputs": ["s1"], "columns": [], "options": {
                "group_by": [] if kind == "scalar" else ["c01"],
                "aggregations": [{"output": "total", "reducer": "sum", "column": "c02",
                                  "count_mode": None, "filters": [], "quantile": None}],
            }},
        ]
        fields = [
            {"field": "total_amount", "source_field": "total", "type": "decimal",
             "unit": "CNY", "nullable": False},
        ]
        if empty_sample:
            steps[0]["options"]["filters"][0]["value"] = 100
            steps[1]["options"]["aggregations"] = [
                {"output": "average", "reducer": "mean", "column": "c02",
                 "count_mode": None, "filters": [], "quantile": None},
                {"output": "rows", "reducer": "count", "column": None,
                 "count_mode": "rows", "filters": [], "quantile": None},
            ]
            fields = [
                {"field": "average_amount_cny", "source_field": "average", "type": "number",
                 "unit": "CNY", "nullable": True},
                {"field": "row_count", "source_field": "rows", "type": "integer",
                 "unit": None, "nullable": False},
            ]
        if kind != "scalar":
            fields.insert(0, {"field": "category", "source_field": "c01", "type": "string",
                              "unit": None, "nullable": False})
        chart = {"kind": "bar", "step_id": "s2", "x": "c01", "y": "total"} if kind == "chart" else None
        order_by = [{"column_id": "category", "direction": "asc"}] if timestamp_order else []
        plan = PlanOut.model_validate({
            "route": "dsl", "steps": steps, "boundary": None,
            "result": {"kind": kind, "source": "s2", "fields": fields, "chart": chart,
                       "key_columns": [] if kind == "scalar" else ["category"], "order_by": order_by},
        })
        validated = validate_plan(plan, ctx=context, profiles={"data": profile})
        monkeypatch.setattr(dsl_engine, "_render_bar", _render_test_png)
        dsl_engine.execute_dsl_job({
            "mode": "dsl_run", "run_id": context.run_id, "plan": plan.model_dump(mode="json"),
            "plan_sha256": validated.plan_sha256, "basis_card": validated.basis_card.model_dump(mode="json"),
            "datasets": [record.dataset.model_dump(mode="json")],
            "profiles": {"data": profile.model_dump(mode="json")},
        }, in_dir, out_dir)
        store.create_run(context.run_id, session_id="session", dataset_id="data", dataset_version=record.version)
        outcome = DslRunOutcome(
            context.run_id, "sha256:" + "b" * 64, collect_outputs(out_dir, tmp_path),
            20.0, 5.0, 10.0, 2.0, 3.0,
            plan_sha256=validated.plan_sha256, dataset_identities=((record.dataset, record.version),),
        )
        return outcome, dict(validated=validated, dataset_records=[record],
                             published_root=tmp_path / "published", store=store)

    return make


def _replace_json(outcome, name, value):
    data = json.dumps(value, ensure_ascii=False).encode("utf-8")
    outcome.outputs[name] = CollectedOutput(data, sha256(data).hexdigest(), value)


@pytest.mark.parametrize("kind", ["scalar", "table", "chart"])
def test_synthesizes_verified_and_published_evidence(executed, kind):
    outcome, options = executed(kind)
    candidate = {**outcome.outputs["result.json"].json_value,
                 "run_id": "spoof", "dataset_hashes": [], "engine_digest": "untrusted",
                 "basis_card": None, "schema_version": "other",
                 "verification_level": "sandbox_audited"}
    _replace_json(outcome, "result.json", candidate)
    assert options["store"].get_run(outcome.run_id)["status"] == "RUNNING"
    bundle = verify_and_publish(outcome, **options)
    assert options["store"].get_run(outcome.run_id)["status"] == "SUCCEEDED"
    answer = synthesize_answer(bundle)
    assert CompletedAnswer.model_validate_json(answer.model_dump_json()) == answer
    assert answer.status == "completed"
    assert answer.published.verification_level == "verified_dsl"
    assert answer.published.basis_card == options["validated"].basis_card
    assert bundle.manifest.run_id == outcome.run_id
    assert bundle.manifest.dataset_hashes == [options["dataset_records"][0].sha256]
    assert bundle.manifest.engine_digest == "b" * 64
    assert bundle.manifest.plan_sha256 == options["validated"].plan_sha256
    assert "verified_dsl" in answer.blocks[0].text
    assert "c02 > 0" in answer.blocks[0].text
    assert ("全表汇总" if kind == "scalar" else "c01") in answer.blocks[0].text
    assert [ref.artifact_id for ref in answer.blocks[0].evidence] == ["result", "replay"]

    filenames = bundle.replay_manifest["artifact_ids"]
    rows = options["store"].list_artifacts(outcome.run_id)
    assert {row["name"] for row in rows} == set(filenames.values())
    assert {path.name for path in bundle.published_dir.iterdir()} == set(filenames.values())
    for row in rows:
        data = (bundle.published_dir / row["name"]).read_bytes()
        assert row["sha256"] == sha256(data).hexdigest()
        assert row["size_bytes"] == len(data)
    for block in answer.blocks:
        for ref in block.evidence:
            assert ref.run_id == outcome.run_id
            data = (bundle.published_dir / filenames[ref.artifact_id]).read_bytes()
            assert ref.artifact_sha256 == sha256(data).hexdigest()
    summary = answer.blocks[1]
    if kind == "scalar":
        assert bundle.scalar_fields == {"total_amount": {"value": "3.50", "unit": "CNY"}}
        assert "3.50 CNY" in summary.text
        assert [ref.entry_id for ref in summary.evidence] == ["total_amount"]
    elif kind == "table":
        assert bundle.table_data["table_sha256"] == _digest(bundle.table_data["rows"])
        assert "2 行" in summary.text and "category" in summary.text
        assert [ref.artifact_id for ref in summary.evidence] == ["table"]
    else:
        assert bundle.chart_data["source_points_sha256"] == _digest(bundle.chart_data["points"])
        assert bundle.chart_data["chart_sha256"] == outcome.outputs["chart.png"].sha256
        assert "2 个数据点" in summary.text and "total_amount" in summary.text
        assert [ref.artifact_id for ref in summary.evidence] == ["plot_data", "chart"]


@pytest.mark.parametrize(
    ("kind", "fault", "expected"),
    [
        ("scalar", "missing_result", "MISSING_OUTPUT"),
        ("scalar", "wrong_type", "SCHEMA_INVALID"),
        ("scalar", "metric_disagreement", "INVARIANT_VIOLATION"),
        ("scalar", "candidate_plan_hash", "INVARIANT_VIOLATION"),
        ("scalar", "sample_size_disagreement", "INVARIANT_VIOLATION"),
        ("table", "duplicate_keys", "INVARIANT_VIOLATION"),
        ("table", "tampered_hash", "INVARIANT_VIOLATION"),
        ("chart", "missing_image", "MISSING_OUTPUT"),
    ],
)
def test_verify_rejects_invalid_output(executed, kind, fault, expected):
    outcome, options = executed(kind)
    if fault == "missing_result":
        del outcome.outputs["result.json"]
    elif fault == "missing_image":
        del outcome.outputs["chart.png"]
    elif fault in {"wrong_type", "metric_disagreement"}:
        candidate = outcome.outputs["result.json"].json_value
        value = 3.50 if fault == "wrong_type" else "4.50"
        candidate["output"]["fields"]["total_amount"]["value"] = value
        _replace_json(outcome, "result.json", candidate)
    else:
        candidate = outcome.outputs["result.json"].json_value
        if fault == "candidate_plan_hash":
            candidate["plan_sha256"] = "0" * 64
        elif fault == "sample_size_disagreement":
            candidate["metrics"][0]["row_count"] += 1
        elif fault == "duplicate_keys":
            data = outcome.outputs["table.json"].json_value
            data["rows"][1]["category"] = data["rows"][0]["category"]
            _replace_json(outcome, "table.json", data)
            collected = outcome.outputs["table.json"]
            candidate["tables"][0].update(bytes=len(collected.data), sha256=collected.sha256)
        else:
            candidate["tables"][0]["sha256"] = "0" * 64
        _replace_json(outcome, "result.json", candidate)
    with pytest.raises(VerificationError) as error:
        verify_and_publish(outcome, **options)
    assert error.value.code == expected
    assert not (options["published_root"] / outcome.run_id).exists()
    row = options["store"].get_run(outcome.run_id)
    assert (row["status"], row["error_code"]) == ("FAILED", expected)
    assert options["store"].list_artifacts(outcome.run_id) == []


@pytest.mark.parametrize("cleanup_fails", [False, True])
def test_publish_rolls_back_files_and_artifact_transaction(executed, monkeypatch, cleanup_fails):
    outcome, options = executed("table")
    store = options["store"]
    with closing(sqlite3.connect(store.path)) as connection, connection:
        connection.execute("""
            CREATE TRIGGER reject_replay BEFORE INSERT ON artifacts
            WHEN NEW.name = 'replay.json'
            BEGIN SELECT RAISE(ABORT, 'simulated publish failure'); END
        """)

    publish = store.publish_run_artifacts
    rolled_back = []

    def check_transaction(run_id, artifacts):
        try:
            publish(run_id, artifacts)
        except sqlite3.IntegrityError:
            rolled_back.append((store.get_run(run_id)["status"], store.list_artifacts(run_id)))
            raise

    monkeypatch.setattr(store, "publish_run_artifacts", check_transaction)
    destination = options["published_root"] / outcome.run_id
    if cleanup_fails:
        remove_tree = shutil.rmtree

        def fail_cleanup(path, *args, **kwargs):
            if path == destination:
                raise PermissionError("simulated cleanup failure")
            return remove_tree(path, *args, **kwargs)

        monkeypatch.setattr(shutil, "rmtree", fail_cleanup)
    with pytest.raises(VerificationError) as error:
        verify_and_publish(outcome, **options)
    assert error.value.code == "INFRA_ERROR"
    assert rolled_back == [("RUNNING", [])]
    assert destination.exists() == cleanup_fails
    assert store.list_artifacts(outcome.run_id) == []
    row = store.get_run(outcome.run_id)
    assert (row["status"], row["error_code"]) == ("FAILED", "INFRA_ERROR")


@pytest.mark.parametrize("cleanup_fails", [False, True])
def test_startup_recovers_crash_after_publication_rename(executed, monkeypatch, tmp_path, cleanup_fails):
    class PublicationCrash(BaseException):
        pass

    outcome, options = executed("scalar")
    store = options["store"]
    destination = options["published_root"] / outcome.run_id
    monkeypatch.setattr(store, "publish_run_artifacts", Mock(side_effect=PublicationCrash))

    with pytest.raises(PublicationCrash):
        verify_and_publish(outcome, **options)
    assert (destination / "manifest.json").is_file()
    row = store.get_run(outcome.run_id)
    assert (row["status"], row["published_dir"]) == ("RUNNING", str(destination))
    assert store.list_artifacts(outcome.run_id) == []

    stale = destination.parent / ".publish-stale"
    stale.mkdir()
    sibling_file = destination.parent / ".publish-file"
    sibling_file.touch()
    client = Mock()
    client.containers.list.return_value = []
    staging_root = tmp_path / "staging"
    lock_path = tmp_path / "sandbox.lock"
    if cleanup_fails:
        with SandboxExecutor(client, store, staging_root, lock_path=lock_path) as executor:
            monkeypatch.setattr(executor, "_remove_publication", Mock(side_effect=PermissionError("blocked")))
            with pytest.raises(SandboxInfraError, match="Startup cleanup failed: blocked"):
                executor.startup_cleanup(run_preflight=False)
            assert not executor.admission_open
            row = store.get_run(outcome.run_id)
            assert (row["status"], row["published_dir"]) == ("INTERRUPTED", str(destination))
            assert destination.is_dir() and stale.is_dir()

    with SandboxExecutor(client, store, staging_root, lock_path=lock_path) as executor:
        executor.startup_cleanup(run_preflight=False)
        assert executor.admission_open
    row = store.get_run(outcome.run_id)
    assert (row["status"], row["published_dir"]) == ("INTERRUPTED", None)
    assert store.list_artifacts(outcome.run_id) == []
    assert not destination.exists()
    assert not stale.exists()
    assert sibling_file.is_file()


def test_rejects_outcome_from_a_different_validated_plan(executed):
    outcome, options = executed("scalar")
    original = options["validated"]
    record, = options["dataset_records"]
    profile = ProfileOut.model_validate(profile_csv_path(record.stored_path, dataset_id="data", profile_id="profile"))
    context = Context(run_id=outcome.run_id, datasets=[record.dataset], policy_id="m1",
                      remaining_ms=100_000, plan_retry_count=0, heal_count=0)
    other_plan = original.plan.model_copy(deep=True)
    other_plan.steps[0].options.filters[0].value = 1
    options["validated"] = validate_plan(other_plan, ctx=context, profiles={"data": profile})
    with pytest.raises(VerificationError, match="Executed plan hash") as error:
        verify_and_publish(outcome, **options)
    assert error.value.code == "INVARIANT_VIOLATION"


@pytest.mark.parametrize("empty", [False, True])
def test_rejects_missing_or_wrong_dataset_versions(executed, empty):
    outcome, options = executed("scalar")
    record, = options["dataset_records"]
    if empty:
        outcome = replace(outcome, dataset_identities=())
    else:
        options["dataset_records"] = [replace(record, version=record.version + 1)]
    with pytest.raises(VerificationError) as error:
        verify_and_publish(outcome, **options)
    assert error.value.code == "INVARIANT_VIOLATION"


def test_empty_l1_06_sample_publishes_and_renders_unavailable_mean(executed):
    outcome, options = executed("scalar", empty_sample=True)
    bundle = verify_and_publish(outcome, **options)
    answer = synthesize_answer(bundle)
    assert bundle.scalar_fields == {
        "average_amount_cny": {"value": None, "unit": "CNY"},
        "row_count": {"value": 0, "unit": None},
    }
    fact = bundle.manifest.metrics[0]
    assert (fact.row_count, fact.status, fact.canonical_value) == (0, "unavailable", None)
    assert "average_amount_cny 不可用（原因：no_valid_rows）" in answer.blocks[1].text
    assert any("row_count 为 0" in block.text for block in answer.blocks)
    ref = answer.blocks[1].evidence[0]
    assert (ref.entry_id, ref.artifact_sha256) == (fact.metric_id, bundle.published.result_sha256)
    attempt = build_attempt_from_bundle(bundle, task_id="L1-06", submission_dir=bundle.published_dir.parent)
    assert extract_extra_claims(answer, attempt["result"], bundle) == []


def test_count_value_must_match_its_sample_size(executed):
    outcome, options = executed("scalar", empty_sample=True)
    candidate = outcome.outputs["result.json"].json_value
    candidate["output"]["fields"]["row_count"]["row_count"] = 1
    candidate["metrics"][1]["row_count"] = 1
    _replace_json(outcome, "result.json", candidate)
    with pytest.raises(VerificationError, match="row count disagrees") as error:
        verify_and_publish(outcome, **options)
    assert error.value.code == "INVARIANT_VIOLATION"


def test_timestamp_output_order_is_audited_by_instant(executed):
    outcome, options = executed("table", timestamp_order=True)
    bundle = verify_and_publish(outcome, **options)
    assert [row["category"] for row in bundle.table_data["rows"]] == [
        "2026-01-01T01:00:00+02:00", "2026-01-01T00:30:00+00:00",
    ]


@pytest.mark.parametrize("kind", ["scalar", "table", "chart"])
def test_synthesis_uses_verified_disk_data(executed, kind):
    outcome, options = executed(kind)
    bundle = verify_and_publish(outcome, **options)
    original = synthesize_answer(bundle)
    bundle.manifest.basis_card.filters.clear()
    bundle.replay_manifest.clear()
    if kind == "scalar":
        bundle.manifest.metrics[0].canonical_value = "99"
        bundle.scalar_fields["total_amount"].update(value="99", unit="USD")
        filename = "manifest.json"
    elif kind == "table":
        bundle.table_data["total_rows"] = 99
        filename = "table.json"
    else:
        bundle.chart_data["points"].clear()
        filename = "plot-data.json"
    assert synthesize_answer(bundle) == original
    path = bundle.published_dir / filename
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(VerificationError, match="hash check") as error:
        synthesize_answer(bundle)
    assert error.value.code == "INVARIANT_VIOLATION"


def test_existing_publication_remains_immutable(executed):
    outcome, options = executed("table")
    bundle = verify_and_publish(outcome, **options)
    saved = (bundle.published_dir / "manifest.json").read_bytes()
    with pytest.raises(VerificationError) as error:
        verify_and_publish(replace(outcome, outputs={}), **options)
    assert error.value.code == "INFRA_ERROR"
    assert (bundle.published_dir / "manifest.json").read_bytes() == saved
    assert options["store"].get_run(outcome.run_id)["status"] == "SUCCEEDED"
