"""Route B contracts, audits, and healing without Docker."""

import csv
import json
import runpy
import struct
import zlib
import zipfile
from collections.abc import Sequence
from contextlib import redirect_stderr
from dataclasses import dataclass, replace
from hashlib import sha256
from io import StringIO
from pathlib import Path
from typing import Callable
from uuid import uuid4

import pytest
from pydantic import TypeAdapter, ValidationError

from agent_app.budget import offline_model_metadata
from agent_app.config import TIMEOUT_PROFILE_SEC
from agent_app.dsl.validator import PlanValidationError, ValidatedPythonIntent, validate_python_intent
from agent_app.eval_adapter import build_attempt_from_bundle, build_run_entry
from agent_app.eval_route_b import _APPROVAL, _CODE, _QUESTION, _SCENARIOS, _PortfolioPlanner, _grade_run, _summarize
from agent_app.graph import m1_graph
from agent_app.graph.m1_graph import run_m1_graph
from agent_app.planner.python_fixtures import ScriptedCodegenProvider
from agent_app.runtime_core.profile import PROFILE_VERSION, profile_cache_version, profile_dataset_path
from agent_app.runtime_core.tabular import TabularCell
from agent_app.sandbox.collector import collect_outputs
from agent_app.sandbox.executor import RunResult
from agent_app.sandbox.python_check import PythonShapeError, check_python_candidate
from agent_app.sandbox.python_runner import PythonRunOutcome, make_failure, sanitize_and_fingerprint_error
from agent_app.schemas import (
    Alignment, BasisCard, Candidate, ChartSpec, CodegenIn, CompletedAnswer, Context, Filter, HealIn,
    OutputSpec, PlanDecision, ProfileOut, PythonIntent, ResultField, RunIn,
)
from agent_app.storage.db import RunStore
from agent_app.storage.intake import DatasetRecord, ingest_csv, ingest_dataset
from agent_app.verify.verifier import VerificationError, _open_audit_source, verify_and_publish_python

from test_m2_formats import _build_xlsx, _inline, _worksheet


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
                      attempt=None, finalize_on_success, run_id=None, timeout=None, deadline_monotonic=None):
        if ticket["mode"] == "audit_source" or "xlsx_disclosure_audit" in ticket:
            assert finalize_on_success and run_id is None
            run_id = uuid4().hex
            staging = self.root / f"audit_{run_id}"
        else:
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
        result = RunResult(run_id=run_id, image_digest=image_id, staging_dir=staging, exit_code=0)
        if ticket["mode"] == "python_run":
            self.store.start_run_attempt(run_id, session_id=session_id, dataset_id=dataset_id,
                                         dataset_version=dataset_version, attempt=attempt, staging_dir=staging)
            result.container_id = uuid4().hex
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
        if result.error_code is not None and ticket["mode"] == "python_run":
            self.store.finish_run(run_id, "FAILED", result.error_code, result.error_hint)
        elif result.error_code is None:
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
        records = [self.record, *options.pop("extra_records", ())]
        return run_m1_graph(
            executor=self.executor, store=self.store, image_id=IMAGE, session_id="session",
            planner=FixedPlanner(plan), question="Compute a custom statistic", dataset_records=records,
            published_root=self.root / "published", logs_root=self.root / "logs", inputs_root=self.root / "inputs",
            codegen=provider, authorized_python_approvals=options.pop("approvals", APPROVALS), **options,
        ), provider

    def context(self):
        return Context(run_id="run_test", datasets=[self.record.dataset], policy_id="local",
                       remaining_ms=60_000, plan_retry_count=0, heal_count=0)


@dataclass
class FixedPlanner:
    plan: PythonIntent
    model_metadata = staticmethod(offline_model_metadata)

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


def test_python_period_end_override_rejects_published_at_alignment(scenario):
    override = "approved_period_end"
    policy = alignment().model_copy(update={"period_end_override_id": override})
    plan = intent("published_at_alignment", alignment=policy)
    plan = plan.model_copy(update={
        "basis_card": plan.basis_card.model_copy(update={"warning_codes": ["look_ahead_override"]}),
    })

    outcome, provider = scenario.run(plan, authorized_period_end_overrides=frozenset({override}))

    assert outcome.failure.code == "POLICY_DENIED"
    assert outcome.failure.hint == "period_end_override_id applies only to period_end asof_backward alignment"
    assert not provider.generate_calls and not scenario.executor.attempts


def assert_published(scenario, outcome, plan, candidate, *, attempt, extra_records=()):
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
    assert bundle.manifest.dataset_hashes == [record.sha256 for record in (scenario.record, *extra_records)]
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


def test_eval_preserves_large_integer_number(scenario):
    plan = intent()
    plan.result.fields[0] = plan.result.fields[0].model_copy(update={"type": "number"})
    value = 9007199254740993
    outcome, _ = scenario.run(plan, first=scalar_candidate(value))
    assert outcome.status == "completed", outcome.failure
    attempt = build_attempt_from_bundle(outcome.bundle, task_id="large_integer", submission_dir=scenario.root)
    actual = attempt["result"]["fields"]["value"]["value"]
    assert type(actual) is int and actual == value
    assert attempt["evidence"]["values"]["/fields/value/value"] == value


@pytest.mark.parametrize("delta, evidence_change, grading_error, bad, total", [
    ("0.0000001", None, None, 0, 2),
    ("0.00001", None, "portfolio_weights", 2, 2),
    ("0", "missing", "unverified_claims", 1, 3),
    ("0", "misbound", "unverified_claims", 1, 3),
])
def test_route_b_grades_ratio_tolerance_and_visible_evidence(scenario, delta, evidence_change, grading_error, bad, total):
    case = _SCENARIOS[0]
    source = scenario.root / "portfolio.csv"
    source.write_text("asset,position\n" + "".join(f"{asset},{position}\n" for asset, position in case.inputs), encoding="utf-8")
    record = ingest_csv(source, scenario.store, scenario.root / "inputs", session_id="session", dataset_id="portfolio")
    profile = ProfileOut.model_validate(profile_dataset_path(
        Path(record.stored_path), dataset_id="portfolio", profile_id="portfolio_profile",
        parser_profile_id=record.parser_profile_id,
    ))
    scenario.store.put_cached_profile(record.sha256, profile.model_dump_json(), sheet=record.sheet,
                                      parser_profile_id=record.parser_profile_id, profile_version=PROFILE_VERSION)
    candidate = Candidate(python=_CODE.format(fault=f"    weights[0] += Decimal({delta!r})\n    weights[1] -= Decimal({delta!r})\n"))
    outcome = run_m1_graph(
        executor=scenario.executor, store=scenario.store, image_id=IMAGE, session_id="session",
        planner=_PortfolioPlanner(), question=_QUESTION, dataset_records=[record],
        published_root=scenario.root / "published", logs_root=scenario.root / "logs", inputs_root=scenario.root / "inputs",
        codegen=ScriptedCodegenProvider(candidate), authorized_python_approvals=frozenset({_APPROVAL}),
    )
    assert outcome.status == "completed", outcome.failure
    assert isinstance(outcome.answer, CompletedAnswer)
    if evidence_change:
        summary = next(block for block in outcome.answer.blocks if block.claim_id == "table_summary")
        evidence = ([] if evidence_change == "missing"
                    else [summary.evidence[0].model_copy(update={"entry_id": "wrong_entry"})])
        blocks = [summary.model_copy(update={"evidence": evidence}) if block is summary else block
                  for block in outcome.answer.blocks]
        outcome = replace(outcome, answer=outcome.answer.model_copy(update={"blocks": blocks}))

    graded = _grade_run(outcome, case, 1, scenario.root / "submission", scenario.store)
    assert graded["grading_errors"] == ([grading_error] if grading_error else [])
    assert graded["first_pass_attempt"] == (None if grading_error else 1)
    if evidence_change:
        assert graded["attempts"][0]["extra_claims"] == [
            {"claim_id": "table_summary", "reason": "invalid_evidence", "value": "2"},
        ]
    stats = _summarize([graded])["numeric_hallucination"]
    assert stats["tasks"] == {"bad": int(bad > 0), "total": 1, "rate": float(bad > 0)}
    assert stats["claims"] == {"bad": bad, "total": total, "rate": bad / total}


def test_terminal_syntax_error_replaces_container_failure(scenario):
    outcome, provider = scenario.run(intent(), first=KEY_ERROR, heals=[SYNTAX_BUG], max_heals=1)
    assert outcome.status == "failed"
    assert outcome.failure.code == "SYNTAX_ERROR"
    assert outcome.heal_count == len(provider.heal_calls) == 1
    assert [(entry["attempt"], entry["error_code"]) for entry in outcome.attempts] == [
        (1, "COLUMN_MISMATCH"), (2, "SYNTAX_ERROR"),
    ]
    assert scenario.executor.attempts == [1]
    row = scenario.store.get_run(outcome.run_id)
    assert (row["status"], row["attempt"], row["error_code"], row["error_hint"]) == (
        "FAILED", 2, "SYNTAX_ERROR", outcome.failure.hint,
    )


def test_synthesis_failure_revokes_publication_and_failed_attempt(scenario, monkeypatch):
    def render(bundle):
        assert bundle.published_dir.is_dir()
        assert scenario.store.list_artifacts(bundle.run_id)
        raise ValueError("Injected template failure")

    monkeypatch.setattr(m1_graph, "synthesize_answer", render)
    outcome, _ = scenario.run(intent())
    assert outcome.status == "failed" and outcome.bundle is None and outcome.answer is None
    assert outcome.failure.code == "INFRA_ERROR"
    attempt, = outcome.attempts
    assert (attempt["status"], attempt["stage"], attempt["error_code"], attempt["error_fingerprint"]) == (
        "failed", "SYNTHESIZE", outcome.failure.code, outcome.failure.digest,
    )
    row = scenario.store.get_run(outcome.run_id)
    assert (row["status"], row["attempt"], row["error_code"], row["published_dir"]) == (
        "FAILED", 1, "INFRA_ERROR", None,
    )
    assert not scenario.store.list_artifacts(outcome.run_id)
    assert not (scenario.root / "published" / outcome.run_id).exists()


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


@pytest.mark.parametrize("errno_name", ["EFBIG", "ENOSPC"])
def test_candidate_resource_errno_terminates_without_healing(scenario, errno_name):
    candidate = Candidate(python=(
        "import errno\n"
        "def run(in_dir, out_dir, context):\n"
        f"    raise OSError(errno.{errno_name}, 'private resource details')\n"
    ))
    outcome, provider = scenario.run(intent(), first=candidate, heals=[scalar_candidate()])
    assert outcome.status == "failed" and outcome.failure.code == "RESOURCE_LIMIT"
    assert outcome.failure.hint == "OSError: Candidate exceeded a sandbox resource limit"
    assert outcome.heal_count == 0 and not provider.heal_calls and scenario.executor.attempts == [1]
    assert outcome.attempts[0]["exit_code"] == 3


def test_distinct_mapping_keys_can_heal_to_attempt_three(scenario):
    gross = Candidate(python="def run(in_dir, out_dir, context):\n    {}['gross_total']\n")
    net = Candidate(python="def run(in_dir, out_dir, context):\n    {}['net_total']\n")
    plan, healed = intent(), scalar_candidate()
    outcome, provider = scenario.run(plan, first=gross, heals=[net, healed])
    assert outcome.heal_count == 2 and outcome.python_run_count == 3
    failures = [call.failure for call in provider.heal_calls]
    assert [failure.code for failure in failures] == ["COLUMN_MISMATCH"] * 2
    assert [failure.hint for failure in failures] == [
        "KeyError: Required mapping key gross_total is missing",
        "KeyError: Required mapping key net_total is missing",
    ]
    assert failures[0].digest != failures[1].digest
    assert_published(scenario, outcome, plan, healed, attempt=3)


def test_identical_mapping_keys_stop_before_second_heal(scenario):
    gross = Candidate(python="def run(in_dir, out_dir, context):\n    {}['gross_total']\n")
    outcome, provider = scenario.run(intent(), first=gross, heals=[gross, scalar_candidate()])
    assert outcome.status == "failed" and outcome.failure.code == "COLUMN_MISMATCH"
    assert outcome.heal_count == 1 and len(provider.heal_calls) == 1
    assert [entry["error_fingerprint"] for entry in outcome.attempts] == [outcome.failure.digest] * 2


def test_mapping_key_from_dataset_is_hashed(scenario):
    candidate = Candidate(python=(
        "def run(in_dir, out_dir, context):\n"
        "    key = (in_dir / 'facts.csv').read_text(encoding='utf-8').splitlines()[1].split(',')[0]\n"
        "    {}[key]\n"
    ))
    outcome, _ = scenario.run(intent(), first=candidate, max_heals=0)
    assert outcome.failure.code == "COLUMN_MISMATCH"
    tag = sha256(b"str:'A'").hexdigest()[:12]
    assert outcome.failure.hint == f"KeyError: Required mapping key key#{tag} is missing"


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


@pytest.mark.parametrize("invariant,bad_rows,good_rows,header_row", [
    ("monotonic_non_decreasing", [("A", "2"), ("B", "1")], [("A", "1"), ("B", "2")], 1),
    ("row_keys_in_source", [("fabricated", "1")], [("A", "1")], 1),
    ("row_keys_in_source", [("Monthly report", "1")], [("A", "1")], 2),
    ("sum_equals_one", [("A", "0.4"), ("B", "0.4")], [("A", "0.4"), ("B", "0.6")], 1),
])
def test_table_invariants(scenario, invariant, bad_rows, good_rows, header_row):
    if header_row == 2:
        source = scenario.root / "facts.csv"
        source.write_text(
            "Monthly report;;;\n" + scenario.record.stored_path.read_text(encoding="utf-8").replace(",", ";"),
            encoding="utf-8",
        )
        record = ingest_dataset(
            source, scenario.store, scenario.root / "inputs", session_id="session", dataset_id="facts",
            parser_profile_id="csv_auto_v1", header_row=header_row, text_columns=["c01"],
        )
        profile = ProfileOut.model_validate(profile_dataset_path(
            record.stored_path, dataset_id=record.dataset_id, profile_id="profile_report",
            parser_profile_id=record.parser_profile_id, header_row=header_row, text_columns=record.text_columns,
        ))
        scenario.store.put_cached_profile(
            record.sha256, profile.model_dump_json(), sheet=record.sheet, parser_profile_id=record.parser_profile_id,
            profile_version=profile_cache_version(header_row, record.text_columns),
        )
        scenario.record, scenario.profile = record, profile
    plan, good = intent(invariant, table=True), table_candidate(good_rows)
    outcome, _ = scenario.run(plan, first=table_candidate(bad_rows), heals=[good])
    assert outcome.attempts[0]["error_code"] == "INVARIANT_VIOLATION"
    replay = assert_published(scenario, outcome, plan, good, attempt=2)
    assert replay["datasets"][0]["header_row"] == header_row
    assert replay["datasets"][0]["text_columns"] == scenario.record.text_columns
    assert (outcome.bundle.published_dir / "table.json").is_file()


@pytest.mark.parametrize("extension", ["csv", "xlsx"])
@pytest.mark.parametrize("key_type,source_field,key_value", [
    ("integer", "c01", 123),
    ("number", "store_id", 123),
    ("decimal", "store_id", "123"),
])
def test_numeric_row_keys_rejected_for_frozen_text(scenario, extension, key_type, source_field, key_value):
    source = scenario.root / f"stores.{extension}"
    if extension == "csv":
        source.write_text("Report\nStore_ID,units\n00123,10\n123,20\n", encoding="utf-8")
    else:
        _build_xlsx(source, {"Data": _worksheet(
            f'<row r="1">{_inline("Report")}</row>',
            f'<row r="2">{_inline("Store_ID")}{_inline("units")}</row>',
            f'<row r="3">{_inline("00123")}<c><v>10</v></c></row>',
            f'<row r="4">{_inline("123")}<c><v>20</v></c></row>',
        )})
    record = ingest_dataset(
        source, scenario.store, scenario.root / "inputs", session_id="session", dataset_id="stores",
        header_row=2, text_columns=["c01"],
    )
    profile = ProfileOut.model_validate(profile_dataset_path(
        record.stored_path, dataset_id=record.dataset_id, profile_id="profile_stores",
        parser_profile_id=record.parser_profile_id, header_row=record.header_row, text_columns=record.text_columns,
    ))
    assert profile.columns[0].kind == "text"
    profiles = {record.dataset_id: profile}
    scenario.record = record

    plan = intent("row_keys_in_source", table=True)
    plan.result.fields[0] = ResultField(
        field="store_id", source_field=source_field, type=key_type, unit=None, nullable=False,
    )
    plan.result.key_columns = ["store_id"]
    with pytest.raises(PlanValidationError, match="Text key column") as validation:
        validate_python_intent(plan, ctx=scenario.context(), profiles=profiles, authorized_python_approvals=APPROVALS)
    assert validation.value.code == "SCHEMA_INVALID"

    # Bypass plan validation to exercise the independent publication check.
    plan_json = json.dumps(plan.model_dump(mode="json"), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    plan_hash = sha256(plan_json.encode("utf-8")).hexdigest()
    validated = ValidatedPythonIntent(plan, plan_hash, plan.basis_card, (record.dataset_id,), tuple(plan.invariants))
    output_dir = scenario.root / "fake-output"
    output_dir.mkdir()
    summary = {"kind": "table", "status": "ok", "total_rows": 1, "truncated": False}
    (output_dir / "result.json").write_text(json.dumps({"output": summary}), encoding="utf-8")
    (output_dir / "table.json").write_text(json.dumps({
        "columns": {"store_id": {"type": key_type}, "value": {"type": "decimal", "unit": "count"}},
        "key_columns": ["store_id"], "units": {"value": "count"}, "total_rows": 1, "truncated": False,
        "rows": [{"store_id": key_value, "value": "30"}],
    }), encoding="utf-8")
    def _make_running(run_id: str) -> PythonRunOutcome:
        scenario.store.start_run_attempt(run_id, session_id="session", dataset_id=record.dataset_id,
                                         dataset_version=record.version)
        return PythonRunOutcome(
            run_id=run_id, attempt=1, image_digest=IMAGE, outputs=collect_outputs(output_dir, scenario.root),
            elapsed_ms=0, container_start_ms=0, exec_ms=0, collect_ms=0, cleanup_ms=0, plan_sha256=plan_hash,
            code_sha256="a" * 64, code_id="code_" + "a" * 16, dataset_identities=((record.dataset, record.version),),
            exit_code=0,
        )

    with pytest.raises(VerificationError, match="Text key column cannot be audited") as verification:
        verify_and_publish_python(
            _make_running("run_numeric_key"), validated=validated, profiles=profiles, dataset_records=[record],
            store=scenario.store, inputs_root=scenario.root / "inputs", published_root=scenario.root / "published",
            executor=scenario.executor, image_id=IMAGE,
        )
    assert verification.value.code == "INVARIANT_VIOLATION"

    # Direct publication omitting optional profiles must also refuse numeric audit of text keys.
    with pytest.raises(VerificationError, match="Text key column|frozen dataset profile") as without_profiles:
        verify_and_publish_python(
            _make_running("run_numeric_key_no_profiles"), validated=validated, profiles=None,
            dataset_records=[record], store=scenario.store, inputs_root=scenario.root / "inputs",
            published_root=scenario.root / "published", executor=scenario.executor, image_id=IMAGE,
        )
    assert without_profiles.value.code == "INVARIANT_VIOLATION"

    scenario.store.put_cached_profile(
        record.sha256, profile.model_dump_json(), sheet=record.sheet,
        parser_profile_id=record.parser_profile_id,
        profile_version=profile_cache_version(record.header_row, record.text_columns),
    )
    with pytest.raises(VerificationError, match="Text key column cannot be audited") as from_cache:
        verify_and_publish_python(
            _make_running("run_numeric_key_from_cache"), validated=validated, profiles=None,
            dataset_records=[record], store=scenario.store, inputs_root=scenario.root / "inputs",
            published_root=scenario.root / "published", executor=scenario.executor, image_id=IMAGE,
        )
    assert from_cache.value.code == "INVARIANT_VIOLATION"


@pytest.mark.parametrize("invariant,invalid,valid", [
    ("non_negative", [0.5, -0.2], [0.5, 0.2]),
    ("bounded_0_1", [0.5, -0.2], [0.5, 0.2]),
    ("monotonic_non_decreasing", [0.5, 0.2], [0.2, None, True, "label", 0.5]),
    ("sum_equals_one", [0.5, 0.2], [0.5, True, 0.5]),
])
def test_array_invariants_inspect_numeric_elements(scenario, invariant, invalid, valid):
    plan = intent(invariant)
    plan.result.fields[0] = plan.result.fields[0].model_copy(update={"type": "array", "unit": None})

    def array_candidate(values):
        return write_candidate({"kind": "scalar", "status": "ok", "fields": {
            "value": {"value": values, "unit": None, "row_count": 2},
        }})

    outcome, _ = scenario.run(plan, first=array_candidate(invalid), heals=[array_candidate(valid)])
    assert outcome.attempts[0]["error_code"] == "INVARIANT_VIOLATION"
    assert outcome.status == "completed" and outcome.heal_count == 1


@pytest.mark.parametrize("value", [[{"bad": 1}], [[0.5], 0.5]])
def test_array_fields_reject_objects_and_nested_lists(scenario, value):
    plan = intent("finite_numbers")
    plan.result.fields[0] = plan.result.fields[0].model_copy(update={"type": "array", "unit": None})
    candidate = write_candidate({"kind": "scalar", "status": "ok", "fields": {
        "value": {"value": value, "unit": None, "row_count": 2},
    }})
    outcome, _ = scenario.run(plan, first=candidate, max_heals=0)
    assert outcome.failure.code == "SCHEMA_INVALID"


@pytest.mark.parametrize("invariant", [
    "finite_numbers", "non_negative", "bounded_0_1", "bounded_neg1_1",
    "monotonic_non_decreasing", "sum_equals_one",
])
def test_numeric_invariants_require_numbers_in_text_only_table(scenario, invariant):
    plan = intent(invariant, table=True)
    plan.result.fields.pop()
    candidate = write_candidate(
        {"kind": "table", "status": "ok", "total_rows": 1, "truncated": False},
        artifacts={"table.json": {
            "columns": {"company_id": {"type": "string"}},
            "key_columns": ["company_id"], "units": {}, "total_rows": 1, "truncated": False,
            "rows": [{"company_id": "A"}],
        }},
    )
    outcome, _ = scenario.run(plan, first=candidate, max_heals=0)
    assert outcome.failure.code == "INVARIANT_VIOLATION"
    if invariant not in {"monotonic_non_decreasing", "sum_equals_one"}:
        assert outcome.failure.hint == f"No numeric values available to verify {invariant}"


@pytest.mark.parametrize("preview_sum", ["0.9", "1"])
def test_sum_equals_one_rejects_truncated_preview(scenario, preview_sum):
    candidate = Candidate(python=(
        "import json\n"
        "def run(in_dir, out_dir, context):\n"
        "    result = {'kind': 'table', 'status': 'ok', 'total_rows': 1001, 'truncated': True}\n"
        "    (out_dir / 'result.json').write_text(json.dumps({'output': result}), encoding='utf-8')\n"
        "    table = {'total_rows': 1001, 'truncated': True, 'key_columns': ['company_id'],\n"
        "             'columns': {'company_id': {'type': 'string'},\n"
        "                         'value': {'type': 'decimal', 'unit': 'count'}},\n"
        "             'units': {'value': 'count'}}\n"
        "    table['rows'] = [{'company_id': str(index),\n"
        f"                      'value': {preview_sum!r} if index == 0 else '0'}} for index in range(1000)]\n"
        "    (out_dir / 'table.json').write_text(json.dumps(table), encoding='utf-8')\n"
    ))
    outcome, _ = scenario.run(intent("sum_equals_one", table=True), first=candidate, max_heals=0)
    assert outcome.failure.code == "INVARIANT_VIOLATION"
    assert outcome.failure.hint == "sum_equals_one cannot be verified on a truncated table preview"


def _one_pixel_png(pixel):
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 0, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(bytes((0, pixel)))) + chunk(b"IEND", b""))


@pytest.mark.parametrize("bad_output, expected", [
    ("unit", "SCHEMA_INVALID"), ("axes", "SCHEMA_INVALID"), ("points", "INVARIANT_VIOLATION"),
    ("chart.png", "SCHEMA_INVALID"),
])
def test_chart_verifies_units_axes_points_and_png(scenario, monkeypatch, bad_output, expected):
    png = _one_pixel_png(255)
    plan = intent("bounded_0_1", table=True)
    plan.result.kind = "chart"
    plan.result.chart = ChartSpec(kind="bar", step_id="statistic", x="company_id", y="units")
    output = {"kind": "chart", "status": "ok", "type": "bar", "x": "company_id", "y": "value", "point_count": 1}
    plot = {"type": "bar", "x": "company_id", "y": "value", "series_column": None,
            "unit": "count", "points": [{"company_id": "A", "value": "1"}]}
    good = write_candidate(output, artifacts={"plot-data.json": plot})
    bad_artifacts = {
        "unit": {"plot-data.json": {**plot, "unit": "ratio"}},
        "axes": {"plot-data.json": {**plot, "x": "value"}},
        "points": {"plot-data.json": {**plot, "points": [{"company_id": "A", "value": "2"}]}},
        "chart.png": {"plot-data.json": plot, "chart.png": _one_pixel_png(0)},
    }
    bad = write_candidate(output, artifacts=bad_artifacts[bad_output])
    renders = []
    run_container = scenario.executor.run_container
    entry = scenario.executor.entry

    def render(verified_plot, path):
        renders.append(verified_plot)
        path.write_bytes(png)

    def capture(ticket, **kwargs):
        if ticket["mode"] != "render_chart":
            return run_container(ticket, **kwargs)
        assert set(ticket) == {"mode", "plot_data"}
        assert "inputs" not in kwargs and "run_id" not in kwargs
        assert kwargs["deadline_monotonic"] is not None
        staging = scenario.root / "render"
        for name in ("in", "job", "out"):
            (staging / name).mkdir(parents=True)
        (staging / "job" / "ticket.json").write_text(json.dumps(ticket), encoding="utf-8")
        entry.__globals__.update(IN_DIR=staging / "in", JOB_DIR=staging / "job", OUT_DIR=staging / "out")
        entry()
        outputs = collect_outputs(staging / "out", staging)
        return RunResult(run_id=uuid4().hex, image_digest=IMAGE, exit_code=0, outputs=outputs)

    monkeypatch.setitem(entry.__globals__, "render_bar_chart", render)
    monkeypatch.setattr(scenario.executor, "run_container", capture)
    if bad_output == "axes":
        def render_without_container(verified_plot):
            renders.append(verified_plot)
            return png

        def verify_without_renderer_container(run_outcome, *, executor, image_id, **kwargs):
            return verify_and_publish_python(run_outcome, render_chart=render_without_container, **kwargs)

        monkeypatch.setattr(m1_graph, "verify_and_publish_python", verify_without_renderer_container)
    outcome, _ = scenario.run(plan, first=bad, heals=[good])
    assert outcome.heal_count == 1 and outcome.attempts[0]["error_code"] == expected
    assert renders == [plot]
    assert_published(scenario, outcome, plan, good, attempt=2)
    assert (outcome.bundle.published_dir / "chart.png").read_bytes() == png
    assert outcome.bundle.manifest.charts[0].sha256 == sha256(png).hexdigest()


DISCLOSURE = {"company_id": "A", "period_end": "2024-03-31", "published_at": "2024-04-15",
              "as_of_date": "2024-04-17", "source_row_index": 1}


@pytest.mark.parametrize("use_excel", [False, True])
@pytest.mark.parametrize("date_matches", [False, True])
def test_disclosure_requires_frozen_left_company_date(scenario, monkeypatch, use_excel, date_matches):
    matching_date = " 2024-04-17T08:00:00+0800 "
    left_rows = [("A", matching_date if date_matches else "2024-04-14T00:00:00Z"), ("B", matching_date)]
    columns = ["ticker", "observed_on"]
    source = scenario.root / "observations.csv"
    source.write_text(",".join(columns) + "\n" + "\n".join(",".join(row) for row in left_rows), encoding="utf-8")
    profile = ProfileOut.model_validate(profile_dataset_path(
        source, dataset_id="observations", profile_id="profile_observations", parser_profile_id="csv_utf8_v1",
    ))
    if use_excel:
        source = source.with_suffix(".xlsx")
        source.write_bytes(b"PK\x03\x04frozen workbook")

        def forbid_zip(*args, **kwargs):
            pytest.fail("VERIFY parsed the workbook on the host")

        monkeypatch.setattr(zipfile, "ZipFile", forbid_zip)
    record = ingest_dataset(source, scenario.store, scenario.root / "inputs", session_id="session",
                            dataset_id="observations")
    scenario.store.put_cached_profile(record.sha256, profile.model_dump_json(), sheet=record.sheet,
                                      parser_profile_id=record.parser_profile_id, profile_version=PROFILE_VERSION)
    run_container = scenario.executor.run_container
    audit_calls = []

    def capture(ticket, **kwargs):
        if ticket["mode"] != "audit_source" or "dataset.xlsx" not in kwargs["inputs"]:
            return run_container(ticket, **kwargs)
        assert use_excel and kwargs["inputs"] == {"dataset.xlsx": source.read_bytes()}
        assert ticket["action"] == "row_keys"
        assert ticket["key_specs"] == [
            {"source_field": "c01", "type": "string"},
            {"source_field": "c02", "type": "disclosure_instant"},
        ]
        assert list(map(json.loads, ticket["targets"])) == [["A", "2024-04-17T00:00:00+00:00"]]
        audit_calls.append(ticket)
        staging = scenario.root / "observations_audit"
        out = staging / "out"
        out.mkdir(parents=True)
        entry = scenario.executor.entry

        def sandbox_rows(*args, **kwargs):
            yield columns
            for row in left_rows:
                yield [TabularCell(value) for value in row]

        with monkeypatch.context() as patch:
            patch.setitem(entry.__globals__, "OUT_DIR", out)
            patch.setitem(entry.__globals__, "iter_tabular_rows", sandbox_rows)
            entry.__globals__["audit_source"](ticket)
        return RunResult(run_id=uuid4().hex, image_digest=IMAGE, exit_code=0, outputs=collect_outputs(out, staging))

    monkeypatch.setattr(scenario.executor, "run_container", capture)
    policy = alignment().model_copy(update={"left_keys": ["c01"], "left_time": "c02", "right_keys": ["c01"]})
    plan = intent("published_at_alignment", table=True, alignment=policy)
    candidate = table_candidate([("A", "1")], audit=[DISCLOSURE])
    outcome, _ = scenario.run(plan, first=candidate, max_heals=0, extra_records=[record])
    assert len(audit_calls) == int(use_excel)
    if date_matches:
        assert_published(scenario, outcome, plan, candidate, attempt=1, extra_records=[record])
    else:
        assert outcome.failure.code == "INVARIANT_VIOLATION"
        assert "frozen left input" in outcome.failure.hint


def test_single_financial_source_enforces_approved_disclosure_cutoff(scenario):
    plan = intent("published_at_alignment", table=True, alignment=alignment())
    plan.basis_card.filters = [Filter(column_id="c03", operator="lte", value="2024-04-16")]
    bad = table_candidate([("A", "1")], audit=[DISCLOSURE])
    good = table_candidate([("A", "1")], audit=[{**DISCLOSURE, "as_of_date": "2024-04-16"}])
    outcome, _ = scenario.run(plan, first=bad, heals=[good])
    assert outcome.attempts[0]["error_code"] == "INVARIANT_VIOLATION"
    assert_published(scenario, outcome, plan, good, attempt=2)


@pytest.mark.parametrize("operator, cutoff, observed, accepted", [
    ("lt", "2024-04-17", "2024-04-17", False),
    ("lt", "2024-04-15", "2024-04-15", False),
    ("lt", "2024-04-18", "2024-04-17", True),
    ("eq", "2024-04-17", "2024-04-17", False),
    ("eq", "2024-04-15", "2024-04-15", True),
    ("in", ["2024-04-14", "2024-04-17"], "2024-04-17", False),
    ("in", ["2024-04-15", "2024-04-17"], "2024-04-17", True),
])
def test_single_financial_source_applies_approved_filter_operator(scenario, operator, cutoff, observed, accepted):
    plan = intent("published_at_alignment", table=True, alignment=alignment())
    plan.basis_card.filters = [Filter(column_id="c03", operator=operator, value=cutoff)]
    candidate = table_candidate([("A", "1")], audit=[{**DISCLOSURE, "as_of_date": observed}])
    outcome, _ = scenario.run(plan, first=candidate, max_heals=0)
    if accepted:
        assert_published(scenario, outcome, plan, candidate, attempt=1)
    else:
        assert outcome.failure.code == "INVARIANT_VIOLATION"
        assert "approved disclosure filter" in outcome.failure.hint


def _register_disclosure_source(scenario, dataset_id, columns, rows, *, use_excel=False):
    source = scenario.root / f"{dataset_id}_composite.csv"
    with source.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        writer.writerows(rows)
    profile = profile_dataset_path(
        source, dataset_id=dataset_id, profile_id=f"profile_{dataset_id}_composite", parser_profile_id="csv_utf8_v1",
    )
    if use_excel:
        source = source.with_suffix(".xlsx")
        source.write_bytes(b"PK\x03\x04frozen workbook")
    record = ingest_dataset(source, scenario.store, scenario.root / "inputs", session_id="session",
                            dataset_id=dataset_id)
    scenario.store.put_cached_profile(record.sha256, json.dumps(profile), sheet=record.sheet,
                                      parser_profile_id=record.parser_profile_id, profile_version=PROFILE_VERSION)
    return record


def _composite_disclosure_plan(scenario, *, right_currency="CNY", use_excel=False, currency_label="currency"):
    header = ["company_id", "period_end", "published_at", "units", currency_label]
    right_row = ["A", "2024-03-31", "2024-04-15", "1", right_currency]
    scenario.record = _register_disclosure_source(scenario, "facts", header, [right_row], use_excel=use_excel)
    left = _register_disclosure_source(
        scenario, "observations", ["ticker", "Observed_On", "settlement"], [["A", "2024-04-17", "CNY"]],
    )
    policy = alignment().model_copy(update={
        "left_keys": ["c01", "c03"], "left_time": "c02", "right_keys": ["c01", "c05"], "right_time": "c03",
    })
    plan = intent("published_at_alignment", table=True, alignment=policy)
    return plan, left, header, right_row


@pytest.mark.parametrize("observed_on", ["2024-04-14", "2024-04-17"])
def test_chart_points_match_verified_disclosure_date(scenario, monkeypatch, observed_on):
    plan, left, _, _ = _composite_disclosure_plan(scenario)
    plan.result.kind = "chart"
    plan.result.key_columns = ["observed_on"]
    plan.result.chart = ChartSpec(kind="bar", step_id="statistic", x="observed_on", y="units")
    plan.result.fields.append(ResultField(
        field="observed_on", source_field="observed_on", type="string", unit=None, nullable=False,
    ))
    axes = {"type": "bar", "x": "observed_on", "y": "value"}
    plot = {**axes, "series_column": None, "unit": "count", "points": [{"observed_on": observed_on, "value": "1"}]}
    candidate = write_candidate(
        {"kind": "chart", "status": "ok", "point_count": 1, **axes},
        audit=[{**DISCLOSURE, "left_key_values": ["A", "CNY"]}], artifacts={"plot-data.json": plot},
    )

    def verify_with_test_renderer(run_outcome, **kwargs):
        return verify_and_publish_python(run_outcome, render_chart=lambda _: _one_pixel_png(255), **kwargs)

    monkeypatch.setattr(m1_graph, "verify_and_publish_python", verify_with_test_renderer)
    outcome, _ = scenario.run(plan, first=candidate, max_heals=0, extra_records=[left])
    if observed_on == DISCLOSURE["as_of_date"]:
        assert_published(scenario, outcome, plan, candidate, attempt=1, extra_records=[left])
    else:
        assert outcome.failure.code == "INVARIANT_VIOLATION"
        assert "lacks verified disclosure evidence" in outcome.failure.hint
        assert not scenario.store.list_artifacts(outcome.run_id)


@pytest.mark.parametrize("right_currency", ["CNY", "USD", None])
def test_disclosure_requires_a_distinct_right_financial_source(scenario, right_currency):
    dates = ["period_end", "published_at"] if right_currency is not None else ["trade_period", "value_date"]
    scenario.record = _register_disclosure_source(
        scenario, "facts", ["company_id", *dates, "units", "currency"],
        [["A", "2024-03-31", "2024-04-15", "1", right_currency or "CNY"]],
    )
    left = _register_disclosure_source(
        scenario, "observations", ["company_id", "observed_on", "settlement", "period_end", "currency", "published_at"],
        [["A", "2024-04-17", "CNY", "2024-03-31", "CNY", "2024-04-15"]],
    )
    policy = alignment().model_copy(update={
        "left_keys": ["c01", "c03"], "left_time": "observed_on", "right_keys": ["c01", "c05"], "right_time": "c03",
    })
    plan = intent("published_at_alignment", table=True, alignment=policy)
    candidate = table_candidate([("A", "1")], audit=[{**DISCLOSURE, "left_key_values": ["A", "CNY"]}])
    outcome, _ = scenario.run(plan, first=candidate, max_heals=0, extra_records=[left])
    if right_currency == "CNY":
        assert_published(scenario, outcome, plan, candidate, attempt=1, extra_records=[left])
    else:
        assert outcome.failure.code == "INVARIANT_VIOLATION"
        if right_currency is None:
            assert "distinct from the left observation dataset" in outcome.failure.hint
        else:
            assert "disagrees with the frozen input" in outcome.failure.hint
        assert not scenario.store.list_artifacts(outcome.run_id)


@pytest.mark.parametrize("field, source_field, verified_value, forged_value", [
    ("observed_on", "observed_on", "2024-04-17", "2024-04-14"),
    ("trade_date", "c02", "2024-04-17", "2024-04-14"),
    ("period_end", "c02", "2024-03-31", "2024-04-14"),
    ("left_currency", "settlement", "CNY", "USD"),
    ("right_currency", "currency", "CNY", "USD"),
    ("currency_code", "c05", "CNY", "USD"),
])
def test_published_rows_match_every_visible_approved_disclosure_field(
    scenario, field, source_field, verified_value, forged_value,
):
    plan, left, _, _ = _composite_disclosure_plan(scenario)
    plan.result.fields.append(ResultField(field=field, source_field=source_field, type="string",
                                          unit=None, nullable=False))
    audit = [{**DISCLOSURE, "left_key_values": ["A", "CNY"]}]

    def candidate(shown):
        return write_candidate(
            {"kind": "table", "status": "ok", "total_rows": 1, "truncated": False}, audit=audit,
            artifacts={"table.json": {
                "columns": {"company_id": {"type": "string"}, "value": {"type": "decimal", "unit": "count"},
                            field: {"type": "string"}},
                "key_columns": ["company_id"], "units": {"value": "count"}, "total_rows": 1, "truncated": False,
                "rows": [{"company_id": "A", "value": "1", field: shown}],
            }},
        )

    good = candidate(verified_value)
    outcome, _ = scenario.run(plan, first=candidate(forged_value), heals=[good], extra_records=[left])
    assert outcome.attempts[0]["error_code"] == "INVARIANT_VIOLATION"
    assert_published(scenario, outcome, plan, good, attempt=2, extra_records=[left])


@pytest.mark.parametrize("use_excel, right_currency, currency_label", [
    (False, "USD", "currency"), (False, "CNY", "currency"),
    (True, "USD", "currency"), (True, "CNY", "currency"),
    (False, "CNY", "c04"), (True, "CNY", "source_row_index"),
])
def test_disclosure_checks_composite_keys_at_frozen_right_row(
    scenario, monkeypatch, use_excel, right_currency, currency_label,
):
    plan, left, right_header, right_row = _composite_disclosure_plan(
        scenario, right_currency=right_currency, use_excel=use_excel, currency_label=currency_label,
    )
    candidate = table_candidate([("A", "1")], audit=[{**DISCLOSURE, "left_key_values": ["A", "CNY"]}])
    audit_calls = []
    if use_excel:
        candidate = Candidate(python=candidate.python.replace("facts.csv", "facts.xlsx"))

        def forbid_zip(*args, **kwargs):
            pytest.fail("VERIFY tried to open the Excel ZIP on the host")

        monkeypatch.setattr(zipfile, "ZipFile", forbid_zip)
        run_container = scenario.executor.run_container

        def capture(ticket, **kwargs):
            if ticket["mode"] != "audit_source" or "dataset.xlsx" not in kwargs["inputs"]:
                return run_container(ticket, **kwargs)
            assert kwargs["inputs"] == {"dataset.xlsx": Path(scenario.record.stored_path).read_bytes()}
            assert ticket["action"] == "disclosures"
            field = "c05" if currency_label == "source_row_index" else currency_label
            assert ticket["fields"] == ["company_id", "period_end", "published_at", field]
            assert ticket["pending"][0][field] == "CNY"
            audit_calls.append(ticket)
            staging = scenario.root / "composite_audit"
            out = staging / "out"
            out.mkdir(parents=True)

            def sandbox_rows(*args, **kwargs):
                yield right_header
                yield [TabularCell(value) for value in right_row]

            entry = scenario.executor.entry
            with monkeypatch.context() as patch:
                patch.setitem(entry.__globals__, "OUT_DIR", out)
                patch.setitem(entry.__globals__, "iter_tabular_rows", sandbox_rows)
                entry.__globals__["audit_source"](ticket)
            return RunResult(run_id=uuid4().hex, image_digest=IMAGE, exit_code=0, outputs=collect_outputs(out, staging))

        monkeypatch.setattr(scenario.executor, "run_container", capture)

    outcome, _ = scenario.run(plan, first=candidate, max_heals=0, extra_records=[left])
    assert len(audit_calls) == int(use_excel)
    if right_currency == "CNY":
        assert_published(scenario, outcome, plan, candidate, attempt=1, extra_records=[left])
    else:
        assert outcome.failure.code == "INVARIANT_VIOLATION"
        assert "disagrees with the frozen input" in outcome.failure.hint


def test_published_observation_date_matches_disclosure_even_for_key_only_table(scenario):
    plan = intent("published_at_alignment", table=True, alignment=alignment())
    plan.result.fields[1] = ResultField(
        field="as_of_date", source_field="as_of_date", type="string", unit=None, nullable=False,
    )
    plan.result.key_columns.append("as_of_date")
    candidate = write_candidate(
        {"kind": "table", "status": "ok", "total_rows": 1, "truncated": False}, audit=[DISCLOSURE],
        artifacts={"table.json": {
            "columns": {"company_id": {"type": "string"}, "as_of_date": {"type": "string"}},
            "key_columns": ["company_id", "as_of_date"], "units": {}, "total_rows": 1, "truncated": False,
            "rows": [{"company_id": "A", "as_of_date": "2024-04-14"}],
        }},
    )
    outcome, _ = scenario.run(plan, first=candidate, max_heals=0)
    assert outcome.failure.code == "INVARIANT_VIOLATION"
    assert "lacks verified disclosure evidence" in outcome.failure.hint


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


@pytest.mark.parametrize("as_of_date, succeeds", [("2024-04-17", False), ("2024-04-15", True)])
def test_exact_disclosure_requires_same_date(scenario, as_of_date, succeeds):
    policy = alignment().model_copy(update={"mode": "exact", "tolerance_calendar_days": None})
    plan = intent("published_at_alignment", table=True, alignment=policy)
    candidate = table_candidate([("A", "1")], audit=[{**DISCLOSURE, "as_of_date": as_of_date}])
    outcome, _ = scenario.run(plan, first=candidate, max_heals=0)
    if succeeds:
        assert outcome.status == "completed"
    else:
        assert outcome.failure.code == "INVARIANT_VIOLATION"
        assert outcome.failure.hint == "Exact alignment requires published_at to equal as_of_date"


@pytest.mark.parametrize("with_executor", [True, False])
def test_excel_source_audits_require_a_trusted_sandbox(scenario, monkeypatch, with_executor):
    def forbid_zip(*args, **kwargs):
        pytest.fail("VERIFY tried to open the Excel ZIP on the host")

    monkeypatch.setattr(zipfile, "ZipFile", forbid_zip)
    source = scenario.root / "facts.xlsx"
    frozen = b"PK\x03\x04frozen workbook"
    source.write_bytes(frozen)
    record = scenario.record = ingest_dataset(
        source, scenario.store, scenario.root / "inputs", session_id="session", dataset_id="facts",
        sheet="Disclosures",
    )
    scenario.store.put_cached_profile(
        record.sha256, scenario.profile.model_dump_json(), sheet=record.sheet,
        parser_profile_id=record.parser_profile_id, profile_version=PROFILE_VERSION,
    )
    plan = intent("row_keys_in_source", "published_at_alignment", table=True, alignment=alignment())
    candidate = table_candidate([("A", "1")], audit=[DISCLOSURE])
    candidate = Candidate(python=candidate.python.replace("facts.csv", "facts.xlsx"))

    def sandbox_tabular_rows(path, *, parser_profile_id, sheet):
        assert path.name == "dataset.xlsx" and path.read_bytes() == frozen
        assert (parser_profile_id, sheet) == (record.parser_profile_id, record.sheet)
        yield ["company_id", "period_end", "published_at", "units"]
        yield [TabularCell(value) for value in ("A", "2024-03-31", "2024-04-15", "1")]
        yield [TabularCell(value) for value in ("B", "2024-03-31", "2024-04-20", "2")]

    audit_calls = []
    run_container = scenario.executor.run_container
    entry = scenario.executor.entry

    def capture(ticket, **kwargs):
        if ticket["mode"] != "audit_source":
            return run_container(ticket, **kwargs)
        assert kwargs["inputs"] == {"dataset.xlsx": frozen}
        assert kwargs["finalize_on_success"] and "run_id" not in kwargs
        assert 0 < kwargs["timeout"] <= TIMEOUT_PROFILE_SEC
        audit_calls.append(ticket["action"])
        staging = scenario.root / f"audit_{ticket['action']}"
        for name in ("in", "job", "out"):
            (staging / name).mkdir(parents=True)
        (staging / "in" / "dataset.xlsx").write_bytes(frozen)
        (staging / "job" / "ticket.json").write_text(json.dumps(ticket), encoding="utf-8")
        entry.__globals__.update(
            IN_DIR=staging / "in", JOB_DIR=staging / "job", OUT_DIR=staging / "out",
            iter_tabular_rows=sandbox_tabular_rows,
        )
        entry()
        outputs = collect_outputs(staging / "out", staging)
        assert outputs["result.json"].json_value == {"header_matched": True, "matched_indices": [0]}
        return RunResult(run_id=uuid4().hex, image_digest=IMAGE, exit_code=0, outputs=outputs)

    monkeypatch.setattr(scenario.executor, "run_container", capture)
    if not with_executor:
        def verify_without_executor(run_outcome, *, executor, image_id, deadline_monotonic, **kwargs):
            return verify_and_publish_python(run_outcome, **kwargs)

        monkeypatch.setattr("agent_app.graph.m1_graph.verify_and_publish_python", verify_without_executor)
    outcome, _ = scenario.run(plan, first=candidate, max_heals=0)
    if with_executor:
        assert outcome.status == "completed", outcome.failure
        assert audit_calls == ["row_keys", "disclosures"]
    else:
        assert outcome.failure.code == "INFRA_ERROR"
        assert outcome.failure.hint == "Excel source auditing requires a trusted sandbox executor"
        assert not audit_calls

    with pytest.raises(VerificationError, match="Excel source auditing must run inside the sandbox") as blocked:
        with _open_audit_source(
            record, dataset_bytes={"facts": frozen}, inputs_root=None, store=scenario.store, session_id="session",
        ):
            pytest.fail("The CSV audit reader accepted an Excel parser profile")
    assert blocked.value.code == "POLICY_DENIED"
