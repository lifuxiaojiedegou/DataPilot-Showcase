"""Route B contracts, audits, and healing without Docker."""

import csv
import json
import runpy
import struct
import zlib
from collections.abc import Sequence
from contextlib import redirect_stderr
from dataclasses import dataclass
from hashlib import sha256
from io import StringIO
from pathlib import Path
from typing import Callable
from uuid import uuid4

import pytest
from pydantic import TypeAdapter, ValidationError

from agent_app.dsl.validator import PlanValidationError, validate_python_intent
from agent_app.eval_adapter import build_run_entry
from agent_app.graph.m1_graph import run_m1_graph
from agent_app.planner.python_fixtures import ScriptedCodegenProvider
from agent_app.runtime_core.profile import PROFILE_VERSION, profile_dataset_path
from agent_app.sandbox.collector import collect_outputs
from agent_app.sandbox.executor import RunResult
from agent_app.sandbox.python_check import PythonShapeError, check_python_candidate
from agent_app.sandbox.python_runner import make_failure, sanitize_and_fingerprint_error
from agent_app.schemas import (
    Alignment, BasisCard, Candidate, ChartSpec, CodegenIn, CompletedAnswer, Context, HealIn,
    OutputSpec, PlanDecision, ProfileOut, PythonIntent, ResultField, RunIn,
)
from agent_app.storage.db import RunStore
from agent_app.storage.intake import DatasetRecord, ingest_csv


IMAGE = "sha256:" + "a" * 64
APPROVALS = frozenset({"approved"})
ENTRYPOINT = Path(__file__).resolve().parents[2] / "docker" / "sandbox" / "entrypoint.py"
RUNTIME = Path(__file__).resolve().parents[2] / "src" / "agent_app"
NO_AUDIT = object()


def intent(*invariants, table=False, alignment=None, approval_id="approved"):
    fields = [ResultField(field="value", source_field="units", type="decimal", unit="count", nullable=False)]
    if table:
        fields.insert(0, ResultField(
            field="company_id", source_field="company_id", type="string", unit=None, nullable=False,
        ))
    return PythonIntent(
        route="python", goal="Compute a custom statistic", outside_dsl_reason="custom_statistic",
        approval_id=approval_id,
        result=OutputSpec(kind="table" if table else "scalar", source="statistic", fields=fields,
                          key_columns=["company_id"] if table else [], order_by=[], chart=None),
        basis_card=BasisCard(filters=[], deduplication=None, alignment=alignment, denominator=None,
                             annualization_k=None, warning_codes=[]),
        invariants=list(invariants or ("finite_numbers",)),
    )


def alignment():
    return Alignment(mode="asof_backward", left_time="as_of_date", right_time="published_at",
                     left_keys=["company_id"], right_keys=["company_id"], keep_unmatched=False,
                     tolerance_calendar_days=3, period_end_override_id=None)


def write_candidate(output, *, audit=NO_AUDIT, artifacts=None, **metadata):
    result = {"output": output, **metadata}
    if audit is not NO_AUDIT:
        result["disclosure_audit"] = audit
    files = {"result.json": result, **(artifacts or {})}
    return Candidate(python=(
        "import json\n"
        "def run(in_dir, out_dir, context):\n"
        "    assert context['intent']['route'] == 'python'\n"
        "    assert context['basis_card'] == context['intent']['basis_card']\n"
        "    assert (in_dir / 'facts.csv').is_file()\n"
        f"    for filename, payload in {files!r}.items():\n"
        "        if isinstance(payload, bytes):\n"
        "            (out_dir / filename).write_bytes(payload)\n"
        "        else:\n"
        "            (out_dir / filename).write_text(json.dumps(payload), encoding='utf-8')\n"
    ))


def scalar_candidate(value="1", **metadata):
    return write_candidate({"kind": "scalar", "status": "ok", "fields": {
        "value": {"value": value, "unit": "count", "row_count": 2},
    }}, **metadata)


def table_candidate(rows, *, audit=NO_AUDIT):
    return write_candidate({"kind": "table", "status": "ok", "total_rows": len(rows), "truncated": False},
                           audit=audit, artifacts={"table.json": {
                               "columns": {"company_id": {"type": "string"},
                                           "value": {"type": "decimal", "unit": "count"}},
                               "key_columns": ["company_id"], "units": {"value": "count"},
                               "total_rows": len(rows), "truncated": False,
                               "rows": [{"company_id": key, "value": value} for key, value in rows],
                           }})


SYNTAX_BUG = Candidate(python="def run(in_dir, out_dir, context)\n    pass\n")
KEY_ERROR = Candidate(python="def run(in_dir, out_dir, context):\n    {}['missing']\n")


@dataclass
class LocalExecutor:
    store: RunStore
    root: Path
    entry: Callable[[], None]
    attempts: list[int]
    forced_error: str | None = None

    def run_container(self, ticket, *, image_id, inputs, session_id, dataset_id, dataset_version,
                      attempt, finalize_on_success, run_id, timeout=None):
        assert ticket["mode"] == "python_run" and not finalize_on_success
        assert ticket["run_id"] == run_id and ticket["attempt"] == attempt
        self.attempts.append(attempt)
        staging = self.root / f"attempt_{attempt}"
        in_dir, job_dir, out_dir = (staging / name for name in ("in", "job", "out"))
        for path in (in_dir, job_dir, out_dir):
            path.mkdir(parents=True)
        for name, payload in inputs.items():
            (in_dir / name).write_bytes(payload)
        (job_dir / "ticket.json").write_text(json.dumps(ticket), encoding="utf-8")
        self.store.start_run_attempt(run_id, session_id=session_id, dataset_id=dataset_id,
                                     dataset_version=dataset_version, attempt=attempt, staging_dir=staging)
        result = RunResult(run_id=run_id, image_digest=image_id, staging_dir=staging,
                           container_id=uuid4().hex, exit_code=0)
        self.store.attach_container(run_id, result.container_id, staging)
        if self.forced_error is not None:
            result.error_code = "EXEC_ERROR" if self.forced_error == "OOM" else self.forced_error
            result.exit_code = 137 if self.forced_error == "OOM" else None
            result.oom = self.forced_error == "OOM"
        else:
            stderr = StringIO()
            self.entry.__globals__.update(IN_DIR=in_dir, JOB_DIR=job_dir, OUT_DIR=out_dir)
            csv_limit = csv.field_size_limit()
            try:
                with redirect_stderr(stderr):
                    self.entry()
            except SystemExit as exc:
                result.exit_code = exc.code
                result.error_code = "EXEC_ERROR"
            finally:
                csv.field_size_limit(csv_limit)
            result.stderr = stderr.getvalue().encode()
        if result.error_code is not None:
            self.store.finish_run(run_id, "FAILED", result.error_code, result.error_hint)
        else:
            result.outputs = collect_outputs(out_dir, staging)
        return result


@dataclass
class Scenario:
    root: Path
    executor: LocalExecutor
    record: DatasetRecord
    profile: ProfileOut

    @property
    def store(self):
        return self.executor.store

    def run(self, plan, *, first=None, heals: Sequence[Candidate] = (), **options):
        provider = ScriptedCodegenProvider(first or scalar_candidate(), heals)
        return run_m1_graph(
            executor=self.executor, store=self.store, image_id=IMAGE, session_id="session",
            planner=FixedPlanner(plan), question="Compute a custom statistic", dataset_records=[self.record],
            published_root=self.root / "published", logs_root=self.root / "logs", inputs_root=self.root / "inputs",
            codegen=provider, authorized_python_approvals=options.pop("approvals", APPROVALS), **options,
        ), provider

    def context(self):
        return Context(run_id="run_test", datasets=[self.record.dataset], policy_id="local",
                       remaining_ms=60_000, plan_retry_count=0, heal_count=0)


@dataclass
class FixedPlanner:
    plan: PythonIntent

    def propose_plan(self, plan_in, **kwargs):
        return self.plan


@pytest.fixture
def scenario(tmp_path, monkeypatch):
    store = RunStore(tmp_path / "runs.sqlite")
    store.init_db()
    source = tmp_path / "facts.csv"
    source.write_text(
        "company_id,period_end,published_at,units\n"
        "A,2024-03-31,2024-04-15,1\n"
        "B,2024-03-31,2024-04-20,2\n", encoding="utf-8",
    )
    record = ingest_csv(source, store, tmp_path / "inputs", session_id="session", dataset_id="facts")
    profile = ProfileOut.model_validate(profile_dataset_path(
        Path(record.stored_path), dataset_id="facts", profile_id="profile_test",
        parser_profile_id=record.parser_profile_id,
    ))
    store.put_cached_profile(record.sha256, profile.model_dump_json(), sheet=record.sheet,
                             parser_profile_id=record.parser_profile_id, profile_version=PROFILE_VERSION)
    monkeypatch.syspath_prepend(str(RUNTIME))
    entry = runpy.run_path(str(ENTRYPOINT))["main"]
    monkeypatch.setitem(entry.__globals__, "prepare_matplotlib", lambda: None)
    return Scenario(tmp_path, LocalExecutor(store, tmp_path, entry, []), record, profile)


def test_python_contracts(scenario):
    ctx, plan, candidate = scenario.context(), intent(), scalar_candidate()
    assert TypeAdapter(PlanDecision).validate_python(plan.model_dump()) == plan
    codegen = CodegenIn(ctx=ctx, plan=plan, sdk_version="sandbox_py_v1")
    assert CodegenIn.model_validate_json(codegen.model_dump_json()) == codegen
    failure = make_failure("SYNTAX_ERROR", "CODEGEN", "Invalid syntax")
    heal = HealIn(ctx=ctx, plan=plan, previous_candidate=candidate, failure=failure)
    assert HealIn.model_validate_json(heal.model_dump_json()) == heal
    assert HealIn(ctx=ctx, plan=plan, previous_candidate=None, failure=failure).previous_candidate is None
    run = RunIn(ctx=ctx, attempt=3, plan_sha256="a" * 64, code_id="code_test")
    assert RunIn.model_validate_json(run.model_dump_json()) == run
    for attempt in (0, 4, "2", True):
        with pytest.raises(ValidationError):
            RunIn.model_validate({**run.model_dump(), "attempt": attempt})
    for contract in (plan, candidate, codegen, heal, run):
        with pytest.raises(ValidationError):
            type(contract).model_validate({**contract.model_dump(), "extra": 1})
    with pytest.raises(ValidationError):
        PythonIntent.model_validate({**plan.model_dump(), "invariants": []})
    incomplete = plan.model_dump()
    del incomplete["approval_id"]
    with pytest.raises(ValidationError):
        TypeAdapter(PlanDecision).validate_python(incomplete)


@pytest.mark.parametrize("source", ["", "a" * 12289, "界" * 4097, "é" * 6145])
def test_candidate_schema_rejects_overlength_source(source):
    with pytest.raises(ValidationError):
        Candidate(python=source)


def test_candidate_schema_accepts_exact_utf8_byte_limit():
    assert len(Candidate(python="界" * 4096).python.encode("utf-8")) == 12288


@pytest.mark.parametrize("source,code", [
    (SYNTAX_BUG.python, "SYNTAX_ERROR"),
    ("print('private source')", "SCHEMA_INVALID"),
    ("def run(in_dir, out_dir): pass", "SCHEMA_INVALID"),
    ("def run(in_dir, out_dir, context, *, required): pass", "SCHEMA_INVALID"),
    ("async def run(in_dir, out_dir, context): pass", "SCHEMA_INVALID"),
])
def test_candidate_ast_rejects_invalid_entrypoint(source, code):
    with pytest.raises(PythonShapeError) as exc:
        check_python_candidate(Candidate(python=source))
    assert exc.value.code == code
    assert "private source" not in exc.value.hint


def test_candidate_ast_allows_imports_and_positional_only_arguments():
    source = "import os\ndef run(in_dir, /, out_dir, context, *, option=None): pass\n"
    checked = check_python_candidate(Candidate(python=source))
    assert checked.python == source
    assert checked.code_sha256 == sha256(source.encode()).hexdigest()
    assert checked.code_id == f"code_{checked.code_sha256[:16]}"


def test_failure_sanitization_and_fingerprint():
    def raw(path, line, address, run, value):
        return f"KeyError: {path} line {line} address {address} run_{run} '{value}'"

    first = raw(r"C:\private\file.py", 123, "0xdeadbeef", "a" * 32, "private customer")
    second = raw("/in/candidate.py", 9, "0x123abc", "b" * 32, "another customer")
    hint, fingerprint = sanitize_and_fingerprint_error("COLUMN_MISMATCH", "SANDBOX_RUN", first)
    assert "KeyError" in hint
    assert not any(value in hint for value in ("private", "line 123", "deadbeef", "a" * 32))
    assert sanitize_and_fingerprint_error("COLUMN_MISMATCH", "SANDBOX_RUN", second)[1] == fingerprint
    assert sanitize_and_fingerprint_error("COLUMN_MISMATCH", "VERIFY", second)[1] != fingerprint
    assert len(sanitize_and_fingerprint_error("TYPE_ERROR", "SANDBOX_RUN", "x! " * 200)[0]) <= 240


@pytest.mark.parametrize("approved,plan", [
    (frozenset(), intent()),
    (APPROVALS, intent(approval_id="other")),
    (APPROVALS, intent("unregistered")),
    (APPROVALS, intent(alignment=alignment())),
])
def test_python_policy_rejects_before_codegen_or_container(scenario, approved, plan):
    outcome, provider = scenario.run(plan, approvals=approved)
    assert outcome.failure.code == "POLICY_DENIED"
    assert not outcome.container_triggered and outcome.python_run_count == 0
    assert not scenario.executor.attempts and not provider.generate_calls and not provider.heal_calls


def test_intent_requires_matching_authorized_profiles(scenario):
    unrelated = scenario.profile.model_copy(update={"dataset_id": "other"})
    with pytest.raises(PlanValidationError):
        validate_python_intent(intent(), ctx=scenario.context(), profiles={"facts": unrelated},
                               authorized_python_approvals=APPROVALS)


def assert_published(scenario, outcome, plan, candidate, *, attempt):
    assert outcome.status == "completed", outcome.failure
    assert outcome.dsl_run_count == 0
    assert isinstance(outcome.answer, CompletedAnswer)
    basis = next(block for block in outcome.answer.blocks if block.claim_id == "basis")
    assert "验证级别 sandbox_audited" in basis.text
    assert "公式与数值未经独立复算" in basis.text
    assert "已检不变量" in basis.text
    assert all(name in basis.text for name in plan.invariants)
    assert any(block.evidence for block in outcome.answer.blocks if block.claim_id != "basis")
    bundle = outcome.bundle
    assert bundle.manifest.verification_level == outcome.answer.published.verification_level == "sandbox_audited"
    assert bundle.manifest.run_id == outcome.run_id
    assert bundle.manifest.dataset_hashes == [scenario.record.sha256]
    assert bundle.manifest.engine_digest == IMAGE.removeprefix("sha256:")
    replay = json.loads((bundle.published_dir / "replay.json").read_bytes())
    assert replay["route"] == "python" and replay["intent"] == plan.model_dump(mode="json")
    assert replay["invariants_checked"] == plan.invariants
    assert replay["code_sha256"] == sha256(candidate.python.encode()).hexdigest()
    assert replay["plan_sha256"] == bundle.manifest.plan_sha256
    assert [(entry["attempt"], entry["status"]) for entry in replay["attempts"]] == [
        *((number, "failed") for number in range(1, attempt)), (attempt, "succeeded"),
    ]
    row = scenario.store.get_run(outcome.run_id)
    assert (row["status"], row["attempt"], row["error_code"]) == ("SUCCEEDED", attempt, None)
    assert {row["name"] for row in scenario.store.list_artifacts(outcome.run_id)} == {
        path.name for path in bundle.published_dir.iterdir()
    }
    return replay


def test_sandbox_happy_path_with_audited_evidence(scenario):
    plan, candidate = intent(), scalar_candidate()
    outcome, provider = scenario.run(plan, first=candidate)
    assert outcome.heal_count == 0 and outcome.python_run_count == 1
    assert scenario.executor.attempts == [1]
    assert provider.generate_calls[0].sdk_version == "sandbox_py_v1" and not provider.heal_calls
    replay = assert_published(scenario, outcome, plan, candidate, attempt=1)
    assert replay["scalar_fields"]["value"]["value"] == "1"
    metric, = outcome.bundle.manifest.metrics
    assert (metric.canonical_value, metric.function_version) == ("1", "sandbox_py_v1")


@pytest.mark.parametrize("initial,error,stage,attempts", [
    (SYNTAX_BUG, "SYNTAX_ERROR", "CODEGEN", [2]),
    (KEY_ERROR, "COLUMN_MISMATCH", "SANDBOX_RUN", [1, 2]),
    (scalar_candidate("-1"), "INVARIANT_VIOLATION", "VERIFY", [1, 2]),
])
def test_heals_syntax_runtime_and_verify_failures(scenario, initial, error, stage, attempts):
    plan, healed = intent("non_negative"), scalar_candidate()
    outcome, provider = scenario.run(plan, first=initial, heals=[healed])
    assert outcome.heal_count == 1 and outcome.python_run_count == len(attempts)
    assert scenario.executor.attempts == attempts
    replay = assert_published(scenario, outcome, plan, healed, attempt=2)
    first = replay["attempts"][0]
    assert (first["error_code"], first["stage"]) == (error, stage)
    heal, = provider.heal_calls
    assert heal.plan == plan and heal.previous_candidate == initial and heal.ctx.heal_count == 1
    assert heal.failure.code == error and heal.failure.digest == first["error_fingerprint"]
    events = [json.loads(line) for line in outcome.trace_path.read_text(encoding="utf-8").splitlines()]
    retry, = [event for event in events if event["state"] == "SELF_HEAL" and event["event"] == "retry"]
    assert (retry["attempt"], retry["heal_count"], retry["reason_code"], retry["error_fingerprint"]) == (
        2, 1, error, heal.failure.digest,
    )
    entry = build_run_entry(outcome, task_id="python_case", repeat=1, submission_dir=scenario.root / "eval")
    assert entry["heal_count"] == 1
    failed, succeeded = entry["attempts"]
    assert failed == {"result": None, "evidence": None}
    assert succeeded["evidence"]["verification_level"] == "sandbox_audited"


def test_two_distinct_failures_can_heal_to_attempt_three(scenario):
    plan, healed = intent("non_negative"), scalar_candidate()
    outcome, provider = scenario.run(plan, first=KEY_ERROR, heals=[scalar_candidate("-1"), healed])
    assert outcome.heal_count == 2 and outcome.python_run_count == 3
    assert [call.failure.code for call in provider.heal_calls] == ["COLUMN_MISMATCH", "INVARIANT_VIOLATION"]
    assert scenario.executor.attempts == [1, 2, 3]
    assert_published(scenario, outcome, plan, healed, attempt=3)


@pytest.mark.parametrize("first,code", [
    (SYNTAX_BUG, "SYNTAX_ERROR"), (KEY_ERROR, "COLUMN_MISMATCH"),
    (scalar_candidate("-1"), "INVARIANT_VIOLATION"),
])
def test_repeated_fingerprint_stops_before_second_heal(scenario, first, code):
    outcome, provider = scenario.run(intent("non_negative"), first=first, heals=[first, scalar_candidate()])
    assert outcome.failure.code == code and outcome.heal_count == 1
    assert len(provider.heal_calls) == 1
    assert [entry["error_fingerprint"] for entry in outcome.attempts] == [outcome.failure.digest] * 2
    assert not scenario.store.list_artifacts(outcome.run_id)
    row = scenario.store.get_run(outcome.run_id)
    assert (row["status"], row["attempt"], row["error_code"]) == ("FAILED", 2, code)


@pytest.mark.parametrize("executor_code,expected", [
    ("TIMEOUT", "TIMEOUT"), ("OOM", "RESOURCE_LIMIT"), ("POLICY_DENIED", "POLICY_DENIED"),
    ("INFRA_ERROR", "INFRA_ERROR"),
])
def test_non_retriable_errors_terminate(scenario, executor_code, expected):
    scenario.executor.forced_error = executor_code
    outcome, provider = scenario.run(intent(), heals=[scalar_candidate()])
    assert outcome.status == "failed" and outcome.failure.code == expected
    assert outcome.heal_count == 0 and not provider.heal_calls and scenario.executor.attempts == [1]
    row = scenario.store.get_run(outcome.run_id)
    assert (row["status"], row["attempt"], row["error_code"]) == ("FAILED", 1, expected)
    assert not scenario.store.list_artifacts(outcome.run_id)


def test_max_heals_zero_disables_healing(scenario):
    outcome, provider = scenario.run(intent(), first=KEY_ERROR, heals=[scalar_candidate()], max_heals=0)
    assert outcome.failure.code == "COLUMN_MISMATCH" and outcome.heal_count == 0
    assert scenario.executor.attempts == [1] and not provider.heal_calls


@pytest.mark.parametrize("invariant,valid,invalid", [
    ("non_negative", "0", "-0.01"),
    ("bounded_0_1", "1", "1.0001"),
    ("bounded_neg1_1", "-1", "-1.0001"),
    ("sum_equals_one", "0.9999995", "0.99999"),
])
def test_numeric_invariants(scenario, invariant, valid, invalid):
    plan = intent(invariant)
    outcome, _ = scenario.run(plan, first=scalar_candidate(invalid), heals=[scalar_candidate(valid)])
    assert outcome.status == "completed" and outcome.heal_count == 1
    assert outcome.attempts[0]["error_code"] == "INVARIANT_VIOLATION"


@pytest.mark.parametrize("invariant,bad_rows,good_rows", [
    ("monotonic_non_decreasing", [("A", "2"), ("B", "1")], [("A", "1"), ("B", "2")]),
    ("row_keys_in_source", [("fabricated", "1")], [("A", "1")]),
    ("sum_equals_one", [("A", "0.4"), ("B", "0.4")], [("A", "0.4"), ("B", "0.6")]),
])
def test_table_invariants(scenario, invariant, bad_rows, good_rows):
    plan, good = intent(invariant, table=True), table_candidate(good_rows)
    outcome, _ = scenario.run(plan, first=table_candidate(bad_rows), heals=[good])
    assert outcome.attempts[0]["error_code"] == "INVARIANT_VIOLATION"
    assert_published(scenario, outcome, plan, good, attempt=2)
    assert (outcome.bundle.published_dir / "table.json").is_file()


def test_chart_verifies_units_axes_points_and_png(scenario):
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 0, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(b"\0\0")) + chunk(b"IEND", b""))
    plan = intent("bounded_0_1", table=True)
    plan.result.kind = "chart"
    plan.result.chart = ChartSpec(kind="bar", step_id="statistic", x="company_id", y="units")
    output = {"kind": "chart", "status": "ok", "type": "bar", "x": "company_id", "y": "value", "point_count": 1}
    plot = {"type": "bar", "x": "company_id", "y": "value", "series_column": None,
            "unit": "count", "points": [{"company_id": "A", "value": "1"}]}
    good = write_candidate(output, artifacts={"chart.png": png, "plot-data.json": plot})
    bad = write_candidate(output, artifacts={"chart.png": png, "plot-data.json": {**plot, "unit": "ratio"}})
    outcome, _ = scenario.run(plan, first=bad, heals=[good])
    assert outcome.heal_count == 1 and outcome.attempts[0]["error_code"] in {"SCHEMA_INVALID", "INVARIANT_VIOLATION"}
    assert_published(scenario, outcome, plan, good, attempt=2)
    assert (outcome.bundle.published_dir / "chart.png").read_bytes() == png
    assert outcome.bundle.manifest.charts[0].sha256 == sha256(png).hexdigest()


DISCLOSURE = {"company_id": "A", "period_end": "2024-03-31", "published_at": "2024-04-15",
              "as_of_date": "2024-04-17", "source_row_index": 1}


@pytest.mark.parametrize("bad_audit", [
    NO_AUDIT, [], [{**DISCLOSURE, "as_of_date": "2024-04-14"}],
    [{**DISCLOSURE, "as_of_date": "2024-04-19"}], [{**DISCLOSURE, "source_row_index": 3}],
    [{**DISCLOSURE, "source_row_index": 2}],
])
def test_financial_disclosure_checks_frozen_row_and_cutoff(scenario, bad_audit):
    plan = intent("published_at_alignment", table=True, alignment=alignment())
    rows = [("A", "1")]
    good = table_candidate(rows, audit=[DISCLOSURE])
    outcome, _ = scenario.run(plan, first=table_candidate(rows, audit=bad_audit), heals=[good])
    assert outcome.attempts[0]["error_code"] == "INVARIANT_VIOLATION"
    assert_published(scenario, outcome, plan, good, attempt=2)


def test_financial_disclosure_covers_every_published_company(scenario):
    plan = intent("published_at_alignment", table=True, alignment=alignment())
    outcome, _ = scenario.run(plan, first=table_candidate([("A", "1"), ("B", "2")], audit=[DISCLOSURE]),
                              max_heals=0)
    assert outcome.failure.code == "INVARIANT_VIOLATION"
    assert not scenario.store.list_artifacts(outcome.run_id)


def test_candidate_cannot_spoof_verified_dsl_metadata(scenario):
    outcome, _ = scenario.run(intent(), first=scalar_candidate(verification_level="verified_dsl"), max_heals=0)
    assert outcome.failure.code == "SCHEMA_INVALID"
    assert outcome.bundle is None and not scenario.store.list_artifacts(outcome.run_id)
