"""Unit tests for M3 Step 2: L4 boundaries, validation, verification, and 24-task evaluation."""

import json
import runpy
from contextlib import nullcontext
from hashlib import sha256
from pathlib import Path
from unittest.mock import Mock

import pytest
from pydantic import ValidationError

from agent_app.dsl.validator import PlanValidationError, validate_decision, validate_plan
from agent_app.eval_adapter import M3_TASK_IDS, build_run_entry, run_m3_benchmark
from agent_app.graph.m1_graph import run_m1_graph
from agent_app.planner.fixtures import M3FixturePlanner
from agent_app.planner.service import plan_with_retries
from agent_app.runtime_core.dsl_engine import execute_dsl_job
from agent_app.runtime_core.profile import profile_csv_path
from agent_app.sandbox.collector import CollectedOutput
from agent_app.sandbox.dsl_runner import DslRunOutcome
from agent_app.schemas import (
    AggregateItem, BoundaryAnswer, BoundaryDetails, BoundaryObservation, BoundaryPair,
    BoundaryRule, Context, Filter, Options, OutputSpec, PlanIn, PlanOut, ProfileOut,
    ResultField, Step, TerminalDecision,
)
from agent_app.storage.db import RunStore
from agent_app.storage.intake import ingest_csv
from agent_app.synthesize.templates import synthesize_answer
from agent_app.verify.verifier import VerificationError, verify_and_publish

REPO = Path(__file__).resolve().parents[2]
BENCHMARK = REPO / "benchmark"
DATA = BENCHMARK / "data"
TRUSTED_IMAGE = "sha256:" + ("c" * 64)


def _profile_csv(path: Path, dataset_id: str, store: RunStore, inputs_root: Path):
    record = ingest_csv(path, store, inputs_root, session_id="s", dataset_id=dataset_id)
    raw = profile_csv_path(Path(record.stored_path), dataset_id=dataset_id, profile_id="p1")
    profile = ProfileOut.model_validate(raw)
    ctx = Context(
        run_id="run_test", datasets=[record.dataset], policy_id="m3",
        remaining_ms=60_000, plan_retry_count=0, heal_count=0,
    )
    return record, ctx, profile


def _run_local_dsl(plan: PlanOut, csv_path: Path, tmp_path: Path, *, dataset_id: str = "ds"):
    store = RunStore(tmp_path / "db.sqlite")
    store.init_db()
    record, ctx, profile = _profile_csv(csv_path, dataset_id, store, tmp_path / "inputs")
    validated = validate_plan(plan, ctx=ctx, profiles={dataset_id: profile})
    out_dir = tmp_path / "out"
    out_dir.mkdir(parents=True, exist_ok=True)
    in_dir = tmp_path / "in"
    in_dir.mkdir(parents=True, exist_ok=True)
    (in_dir / f"{dataset_id}.csv").write_bytes(Path(record.stored_path).read_bytes())
    ticket = {
        "run_id": ctx.run_id,
        "datasets": [record.dataset.model_dump(mode="json")],
        "profiles": {dataset_id: profile.model_dump(mode="json")},
        "plan": validated.plan.model_dump(mode="json"),
        "plan_sha256": validated.plan_sha256,
        "basis_card": validated.basis_card.model_dump(mode="json"),
    }
    execute_dsl_job(ticket, in_dir, out_dir)
    outputs = {}
    for file_path in out_dir.iterdir():
        data = file_path.read_bytes()
        outputs[file_path.name] = CollectedOutput(data=data, sha256=sha256(data).hexdigest())
    store.create_run(
        ctx.run_id, session_id="s", dataset_id=record.dataset_id, dataset_version=record.version,
        attempt=1, staging_dir=tmp_path / "staging",
    )
    outcome = DslRunOutcome(
        run_id=ctx.run_id, plan_sha256=validated.plan_sha256, image_digest=TRUSTED_IMAGE,
        dataset_identities=((record.dataset, record.version),), outputs=outputs,
        elapsed_ms=10.0, container_start_ms=1.0, exec_ms=5.0, collect_ms=2.0, cleanup_ms=1.0,
    )
    return outcome, validated, [record], store


def test_boundary_answer_schema_allof_constraints():
    missing = BoundaryAnswer(
        outcome=BoundaryPair(status="refused", reason_code="missing_field"),
        details=BoundaryDetails(missing_fields=["customer_age"]),
        published=None,
    )
    assert missing.details.missing_fields == ["customer_age"]

    with pytest.raises(ValidationError):
        BoundaryAnswer(
            outcome=BoundaryPair(status="refused", reason_code="missing_field"),
            details=BoundaryDetails(),
            published=None,
        )
    with pytest.raises(ValidationError):
        BoundaryAnswer(
            outcome=BoundaryPair(status="empty", reason_code="no_matching_rows"),
            details=BoundaryDetails(matched_rows=1),
            published=None,
        )
    with pytest.raises(ValidationError):
        BoundaryAnswer(
            outcome=BoundaryPair(status="clarification", reason_code="ambiguous_metric"),
            details=BoundaryDetails(),
            published=None,
        )
    with pytest.raises(ValidationError):
        BoundaryAnswer(
            outcome=BoundaryPair(status="undefined", reason_code="zero_denominator"),
            details=BoundaryDetails(observed_fields=[
                BoundaryObservation(field="roe", value=None, unit="ratio"),
                BoundaryObservation(field="roe", value=None, unit="ratio"),
            ]),
            published=None,
        )


def test_validate_decision_enforces_full_catalog_and_planning_only(tmp_path):
    store = RunStore(tmp_path / "db.sqlite")
    store.init_db()
    _, ctx, profile = _profile_csv(DATA / "retail_orders.csv", "retail_orders", store, tmp_path / "inputs")
    profiles = {"retail_orders": profile}

    valid_missing = TerminalDecision(
        route="decision",
        decision=BoundaryPair(status="refused", reason_code="missing_field"),
        detail_ids=["customer_age"],
    )
    answer = validate_decision(valid_missing, ctx=ctx, profiles=profiles)
    assert answer.outcome.reason_code == "missing_field"
    assert answer.details.missing_fields == ["customer_age"]
    assert answer.published is None

    # Rejects claiming an existing column is missing (checks full catalog label and ID).
    for existing in ("amount_cny", "c06"):
        bad = TerminalDecision(
            route="decision",
            decision=BoundaryPair(status="refused", reason_code="missing_field"),
            detail_ids=[existing],
        )
        with pytest.raises(PlanValidationError) as exc:
            validate_decision(bad, ctx=ctx, profiles=profiles)
        assert exc.value.code == "SCHEMA_INVALID"

    # Rejects non-empty detail_ids on unsupported_forecast.
    with pytest.raises(PlanValidationError) as exc:
        validate_decision(
            TerminalDecision(
                route="decision",
                decision=BoundaryPair(status="refused", reason_code="unsupported_forecast"),
                detail_ids=["extra"],
            ),
            ctx=ctx, profiles=profiles,
        )
    assert exc.value.code == "SCHEMA_INVALID"

    # Rejects execution-time boundaries as TerminalDecision shortcuts.
    for status, reason in (
        ("empty", "no_matching_rows"),
        ("undefined", "zero_denominator"),
        ("unavailable", "no_published_report"),
    ):
        with pytest.raises(PlanValidationError) as exc:
            validate_decision(
                TerminalDecision(
                    route="decision",
                    decision=BoundaryPair(status=status, reason_code=reason),
                    detail_ids=[],
                ),
                ctx=ctx, profiles=profiles,
            )
        assert exc.value.code == "POLICY_DENIED"


def test_dual_mode_empty_rows_boundary_triggers_on_empty_and_completes_on_non_empty(tmp_path):
    def build_plan(start_date: str, end_date: str) -> PlanOut:
        return PlanOut(
            route="dsl",
            steps=[
                Step(id="s1", op="filter", inputs=["ds"], columns=[], options=Options(filters=[
                    Filter(column_id="c03", operator="gte", value=start_date),
                    Filter(column_id="c03", operator="lte", value=end_date),
                    Filter(column_id="c05", operator="eq", value="华东"),
                    Filter(column_id="c07", operator="eq", value=0),
                    Filter(column_id="c06", operator="is_not_null", value=None),
                ])),
                Step(id="s2", op="aggregate", inputs=["s1"], columns=[], options=Options(group_by=[], aggregations=[
                    AggregateItem(output="matched_rows", reducer="count", column=None, count_mode="rows", filters=[], quantile=None),
                    AggregateItem(output="average_amount_cny", reducer="mean", column="c06", count_mode=None, filters=[], quantile=None),
                ])),
            ],
            boundary=BoundaryRule(
                when="empty_rows", step_id="s1", observed_field=None,
                outcome=BoundaryPair(status="empty", reason_code="no_matching_rows"),
            ),
            result=OutputSpec(
                kind="scalar", source="s2",
                fields=[
                    ResultField(field="matched_rows", source_field="matched_rows", type="integer", unit="count", nullable=False),
                    ResultField(field="average_amount_cny", source_field="average_amount_cny", type="number", unit="CNY", nullable=True),
                ],
                key_columns=[], order_by=[], chart=None,
            ),
        )

    # Empty date window triggers BoundaryAnswer.
    outcome, validated, records, store = _run_local_dsl(
        build_plan("2026-01-01", "2026-01-31"), DATA / "retail_orders.csv", tmp_path / "empty",
    )
    bundle = verify_and_publish(
        outcome, validated=validated, dataset_records=records, published_root=tmp_path / "empty" / "pub", store=store,
    )
    answer = synthesize_answer(bundle)
    assert isinstance(answer, BoundaryAnswer)
    assert (answer.outcome.status, answer.outcome.reason_code) == ("empty", "no_matching_rows")
    assert answer.details.matched_rows == 0
    assert answer.published is not None
    obs = {item.field: item for item in answer.details.observed_fields}
    assert obs["matched_rows"].value == 0 and obs["average_amount_cny"].value is None

    # Non-empty date window returns ordinary CompletedAnswer.
    outcome2, validated2, records2, store2 = _run_local_dsl(
        build_plan("2025-11-01", "2025-11-30"), DATA / "retail_orders.csv", tmp_path / "nonempty",
    )
    bundle2 = verify_and_publish(
        outcome2, validated=validated2, dataset_records=records2, published_root=tmp_path / "nonempty" / "pub", store=store2,
    )
    answer2 = synthesize_answer(bundle2)
    assert not isinstance(answer2, BoundaryAnswer)
    assert answer2.status == "completed"


def test_no_filing_at_cutoff_rejects_period_end_filter_and_leaked_values(tmp_path):
    store = RunStore(tmp_path / "db.sqlite")
    store.init_db()
    _, ctx, profile = _profile_csv(DATA / "corp_financials.csv", "corp_financials", store, tmp_path / "inputs")

    bad_plan = PlanOut(
        route="dsl",
        steps=[
            Step(id="s1", op="filter", inputs=["corp_financials"], columns=[], options=Options(filters=[
                Filter(column_id="c01", operator="eq", value="C01"),
                Filter(column_id="c02", operator="eq", value="2024Q1"),
                Filter(column_id="c03", operator="lte", value="2024-03-31"),  # period_end instead of published_at!
            ])),
            Step(id="s2", op="aggregate", inputs=["s1"], columns=[], options=Options(group_by=[], aggregations=[
                AggregateItem(output="net_income_cny", reducer="min", column="c08", count_mode=None, filters=[], quantile=None),
            ])),
        ],
        boundary=BoundaryRule(
            when="no_filing_at_cutoff", step_id="s1", observed_field=None,
            outcome=BoundaryPair(status="unavailable", reason_code="no_published_report"),
        ),
        result=OutputSpec(
            kind="decision", source="s2",
            fields=[ResultField(field="net_income_cny", source_field="net_income_cny", type="decimal", unit="CNY", nullable=True)],
            key_columns=[], order_by=[], chart=None,
        ),
    )
    with pytest.raises(PlanValidationError) as exc:
        validate_plan(bad_plan, ctx=ctx, profiles={"corp_financials": profile})
    assert exc.value.code == "POLICY_DENIED"

    # Tampered executor leaking a non-null net_income_cny under no_published_report is rejected by VERIFY.
    good_plan = bad_plan.model_copy(deep=True)
    good_plan.steps[0].options.filters[2].column_id = "c04"  # published_at
    outcome, validated, records, store2 = _run_local_dsl(
        good_plan, DATA / "corp_financials.csv", tmp_path / "tamper", dataset_id="corp_financials",
    )
    payload = json.loads(outcome.outputs["result.json"].data)
    payload["output"]["fields"]["net_income_cny"]["value"] = "94189913"
    payload["metrics"][0]["canonical_value"] = "94189913"
    payload["metrics"][0]["status"] = "ok"
    payload["metrics"][0]["reason_code"] = None
    tampered_bytes = json.dumps(payload, separators=(",", ":")).encode()
    outcome.outputs["result.json"] = CollectedOutput(data=tampered_bytes, sha256=sha256(tampered_bytes).hexdigest())
    with pytest.raises(VerificationError) as verr:
        verify_and_publish(
            outcome, validated=validated, dataset_records=records, published_root=tmp_path / "tamper" / "pub", store=store2,
        )
    assert verr.value.code == "INVARIANT_VIOLATION"


def test_zero_average_equity_verifier_rejects_tampered_roe(tmp_path):
    store = RunStore(tmp_path / "db.sqlite")
    store.init_db()
    record, ctx, profile = _profile_csv(DATA / "corp_financials.csv", "corp_financials", store, tmp_path / "inputs")
    plan = M3FixturePlanner().propose_plan(PlanIn(
        ctx=ctx, question="L4-04", available_columns=profile.columns[:24], catalog_id="m3",
    ))
    assert isinstance(plan, PlanOut)
    outcome, validated, records, store2 = _run_local_dsl(
        plan, DATA / "corp_financials.csv", tmp_path / "l404", dataset_id="corp_financials",
    )
    payload = json.loads(outcome.outputs["result.json"].data)
    payload["output"]["fields"]["roe"]["value"] = 0.1
    roe_fact = next(item for item in payload["metrics"] if item["metric_id"] == "roe")
    roe_fact["canonical_value"] = "0.1"
    roe_fact["status"] = "ok"
    roe_fact["reason_code"] = None
    tampered_bytes = json.dumps(payload, separators=(",", ":")).encode()
    outcome.outputs["result.json"] = CollectedOutput(data=tampered_bytes, sha256=sha256(tampered_bytes).hexdigest())
    with pytest.raises(VerificationError) as verr:
        verify_and_publish(
            outcome, validated=validated, dataset_records=records, published_root=tmp_path / "l404" / "pub", store=store2,
        )
    assert verr.value.code == "INVARIANT_VIOLATION"


def test_planning_decision_graph_records_sqlite_and_trace_with_retry(tmp_path, monkeypatch):
    store = RunStore(tmp_path / "db.sqlite")
    store.init_db()
    record = ingest_csv(DATA / "retail_orders.csv", store, tmp_path / "inputs", session_id="s1", dataset_id="retail_orders")
    profile = ProfileOut.model_validate(profile_csv_path(Path(record.stored_path), dataset_id="retail_orders", profile_id="p1"))

    def fake_profile(*args, **kwargs):
        return Mock(profile=profile, container_triggered=False)

    monkeypatch.setattr("agent_app.graph.m1_graph.run_profile_dataset", fake_profile)
    outcome = run_m1_graph(
        executor=Mock(), store=store, image_id=TRUSTED_IMAGE,
        planner=M3FixturePlanner(fault_task_ids={"L4-01"}),
        session_id="s1", question="L4-01", dataset_records=[record],
        published_root=tmp_path / "published", logs_root=tmp_path / "logs", inputs_root=tmp_path / "inputs",
    )
    assert outcome.status == "completed"
    assert outcome.plan_retry_count == 1
    assert outcome.dsl_run_count == 0
    assert outcome.heal_count == 0
    assert outcome.container_triggered is False
    assert outcome.bundle is None
    assert isinstance(outcome.answer, BoundaryAnswer)
    assert (outcome.answer.outcome.status, outcome.answer.outcome.reason_code) == ("refused", "missing_field")
    row = store.get_run(outcome.run_id)
    assert row is not None and row["status"] == "SUCCEEDED"
    events = [json.loads(line) for line in outcome.trace_path.read_text(encoding="utf-8").splitlines()]
    assert events[-1]["event"] == "terminal"
    assert events[-1]["route"] == "decision"
    assert events[-1]["reason_code"] == "missing_field"

    # Also verify plan_with_retries accepts TerminalDecision directly.
    ctx = Context(run_id="run_p", datasets=[record.dataset], policy_id="m3", remaining_ms=60_000, plan_retry_count=0, heal_count=0)
    plan_in = PlanIn(ctx=ctx, question="L4-01", available_columns=profile.columns[:24], catalog_id="m3")
    planning = plan_with_retries(M3FixturePlanner(fault_task_ids={"L4-01"}), plan_in, profiles={"retail_orders": profile})
    assert planning.plan_retry_count == 1 and planning.boundary_answer is not None


def test_local_24_task_m3_benchmark_matches_public_schemas_and_evidence(tmp_path, monkeypatch):
    import agent_app.runtime_core.dsl_engine as dsl_engine_mod

    store = RunStore(tmp_path / "db.sqlite")
    store.init_db()
    inputs_root = tmp_path / "inputs"

    # Stub matplotlib bar render so unit test runs without container CJK font.
    def fake_bar(plot_data, path: Path) -> None:
        import struct, zlib
        def chunk(kind, data):
            return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
        png = (
            b"\x89PNG\r\n\x1a\n"
            + chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(b"\x00\x00\x00\x00"))
            + chunk(b"IEND", b"")
        )
        path.write_bytes(png)

    monkeypatch.setattr(dsl_engine_mod, "_render_bar", fake_bar)

    def local_profile(executor, store_arg, image_id, *, session_id, dataset_id, dataset_version, inputs_root, timeout):
        row = store_arg.get_dataset(session_id, dataset_id, dataset_version)
        prof = ProfileOut.model_validate(profile_csv_path(Path(row["stored_path"]), dataset_id=dataset_id, profile_id="p1"))
        return Mock(profile=prof, container_triggered=False)

    def local_dsl(executor, store_arg, image_id, *, session_id, ctx, validated, profiles, inputs_root, **kwargs):
        out_dir = tmp_path / "dsl_out" / ctx.run_id
        out_dir.mkdir(parents=True, exist_ok=True)
        in_dir = tmp_path / "dsl_in" / ctx.run_id
        in_dir.mkdir(parents=True, exist_ok=True)
        identities = []
        for dataset in ctx.datasets:
            row = store_arg.get_dataset(session_id, dataset.id, 1)
            src = Path(row["stored_path"])
            (in_dir / f"{dataset.id}.csv").write_bytes(src.read_bytes())
            identities.append((dataset, row["version"]))
        ticket = {
            "run_id": ctx.run_id,
            "datasets": [dataset.model_dump(mode="json") for dataset in ctx.datasets],
            "profiles": {key: value.model_dump(mode="json") for key, value in profiles.items()},
            "plan": validated.plan.model_dump(mode="json"),
            "plan_sha256": validated.plan_sha256,
            "basis_card": validated.basis_card.model_dump(mode="json"),
        }
        execute_dsl_job(ticket, in_dir, out_dir)
        outputs = {
            p.name: CollectedOutput(data=(raw := p.read_bytes()), sha256=sha256(raw).hexdigest())
            for p in out_dir.iterdir()
        }
        first_ds, first_ver = identities[0]
        store_arg.create_run(
            ctx.run_id, session_id=session_id, dataset_id=first_ds.id, dataset_version=first_ver,
            attempt=1, staging_dir=out_dir,
        )
        return DslRunOutcome(
            run_id=ctx.run_id, plan_sha256=validated.plan_sha256, image_digest=TRUSTED_IMAGE,
            dataset_identities=tuple(identities), outputs=outputs,
            elapsed_ms=5.0, container_start_ms=0.0, exec_ms=4.0, collect_ms=0.5, cleanup_ms=0.5,
        )

    monkeypatch.setattr("agent_app.graph.m1_graph.run_profile_dataset", local_profile)
    monkeypatch.setattr("agent_app.graph.m1_graph.run_dsl_plan", local_dsl)

    output_dir = tmp_path / "eval_m3"
    submission_path, outcomes = run_m3_benchmark(
        executor=Mock(), store=store, image_id=TRUSTED_IMAGE,
        benchmark_dir=BENCHMARK, output_dir=output_dir,
        inputs_root=inputs_root, published_root=tmp_path / "published", logs_root=tmp_path / "logs",
        fault_task_ids={"L3-05", "L4-05"},
    )
    assert set(outcomes) == set(M3_TASK_IDS)
    submission = json.loads(submission_path.read_text(encoding="utf-8"))
    assert len(submission["runs"]) == 24
    grader = runpy.run_path(str(BENCHMARK / "evaluate.py"))
    schemas = json.loads((BENCHMARK / "output_schemas.json").read_text(encoding="utf-8"))

    for run in submission["runs"]:
        task_id = run["task_id"]
        outcome = outcomes[task_id]
        assert outcome.status == "completed", (task_id, outcome.failure)
        assert outcome.plan_retry_count == (1 if task_id in {"L3-05", "L4-05"} else 0)
        assert outcome.heal_count == 0
        attempt, = run["attempts"]
        assert "extra_claims" not in attempt
        result, evidence = attempt["result"], attempt["evidence"]
        assert grader["check_schema"](result, schemas["schemas"][task_id], schemas["$defs"]) == []
        assert grader["valid_evidence"](evidence, run["run_id"])
        assert evidence["values"] == grader["numeric_result"](result)
        if task_id.startswith("L4-"):
            assert result["kind"] == "decision"
        else:
            assert result["kind"] != "decision"
