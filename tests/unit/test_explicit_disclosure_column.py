import json
from dataclasses import replace

import pytest

from agent_app.dsl.validator import PlanValidationError, validate_plan, validate_python_intent
from agent_app.runtime_core.dsl_engine import DslExecutionError, execute_dsl_job
from agent_app.runtime_core.profile import PROFILE_VERSION, ProfileInputError, profile_dataset_path
from agent_app.sandbox.python_runner import PythonRunOutcome
from agent_app.schemas import BoundaryPair, BoundaryRule, Context, Dataset, ProfileOut, ResultField
from agent_app.storage.intake import ingest_dataset, prepare_dataset_options, register_dataset_options
from agent_app.verify.verifier import VerificationError, _audit_disclosures, verify_and_publish_python
from test_m2_formats import _build_xlsx, _inline, _worksheet
from test_m3_financial_metrics import _align, _field, _filter, _plan, _shift, _single_row, _step
from test_m3_route_b import APPROVALS, alignment, intent, scalar_candidate, scenario, table_candidate, write_candidate
from test_m4_step2_api import _error, _events, _ok, _session, _submit, _upload, api, setup


HEADERS = ("published_at", "disclosure_date", "公告日")
HISTORICAL_QUESTION = "用当时已披露的财报计算 Q2 期初权益"
OPENING_QUESTIONS = (
    "仅使用2025年7月10日前公布的信息计算第二季度期初净资产",
    "Using only information published before 2025-07-10, compute Q2 opening equity",
)
FILINGS_ID = "facts"


def _filings(header, prior_disclosed="2025-08-01"):
    return (
        f"company_id,period_end,equity,{header}\n"
        f"A,2025-03-31,80.0,{prior_disclosed}\n"
        "A,2025-06-30,100.0,2025-07-10\n"
    )


def _opening_equity_plan(dataset_id=FILINGS_ID):
    return _plan([
        _shift(dataset_id, aliases=["opening_equity"]),
        _filter("shifted", "2025-06-30"),
    ], [
        _field("company_id", "string", source="c01"),
        _field("opening_equity", nullable=True),
    ], keys=["company_id"])


def _dataset_profile(path, dataset_id=FILINGS_ID, *, role=None, parser="csv_utf8_v1"):
    return ProfileOut.model_validate(profile_dataset_path(
        path, dataset_id=dataset_id, profile_id=f"profile_{dataset_id}", parser_profile_id=parser,
        published_at_column=role,
    ))


def _context(*datasets):
    return Context(run_id="run_disclosure", datasets=list(datasets), policy_id="m3",
                   remaining_ms=60_000, plan_retry_count=0, heal_count=0)


def _disclosure_reasons(payload):
    return [
        item["reason_code"] for entry in payload["step_audit"] if entry["op"] == "metric_diagnostics"
        for item in entry["unavailable_cells"] if item["field"] == "opening_equity"
    ]


@pytest.mark.parametrize("header", HEADERS)
@pytest.mark.parametrize(("role", "prior_date"), [
    (None, "2025-08-01"), ("c04", "2025-08-01"), ("c04", "2025-04-30"),
])
def test_opening_equity_in_process(tmp_path, header, role, prior_date):
    source = tmp_path / "facts.csv"
    source.write_text(_filings(header, prior_date), encoding="utf-8")
    profile = _dataset_profile(source, role=role)
    dataset = Dataset(id=FILINGS_ID, sha256="a" * 64, sheet=None, parser_profile_id="csv_utf8_v1",
                      published_at_column=role)
    frozen = dataset.model_dump(mode="json")
    assert ("published_at_column" in frozen) == (role is not None)
    plan = _opening_equity_plan()
    validated = validate_plan(plan, ctx=_context(dataset), profiles={FILINGS_ID: profile})
    execute_dsl_job({
        "run_id": "run_disclosure", "plan": plan.model_dump(mode="json"),
        "plan_sha256": validated.plan_sha256, "basis_card": validated.basis_card.model_dump(mode="json"),
        "datasets": [frozen], "profiles": {FILINGS_ID: profile.model_dump(mode="json")},
    }, tmp_path, tmp_path)
    blocked = prior_date == "2025-08-01" and (role is not None or header == "published_at")
    assert json.loads((tmp_path / "table.json").read_bytes())["rows"] == [
        {"company_id": "A", "opening_equity": None if blocked else "80.0"},
    ]
    result = json.loads((tmp_path / "result.json").read_bytes())
    assert _disclosure_reasons(result) == (["unpublished_prior_period"] if blocked else [])


@pytest.fixture
def filing_api(api, monkeypatch):
    client, app, store, executor = api
    session, headers = _session(client)
    planned_datasets = []

    def propose(plan_in, **kwargs):
        dataset, = plan_in.ctx.datasets
        planned_datasets.append(dataset)
        return _opening_equity_plan(dataset.id)

    monkeypatch.setattr(app.state.runtime.planner, "propose_plan", propose)
    dataset_url = f"/api/sessions/{session['session_id']}/datasets/{FILINGS_ID}"
    return client, session, headers, dataset_url, store, executor, planned_datasets


def _upload_filings(client, headers, header, prior_date="2025-08-01"):
    return _ok(_upload(client, headers, _filings(header, prior_date).encode("utf-8"),
                       dataset_id=FILINGS_ID, filename="facts.csv"), 201)


def _run_id(client, headers, question):
    return _ok(_submit(client, headers, question, [FILINGS_ID]), 202)["run_id"]


def _verified_opening_equity(client, headers, run_id, *, blocked):
    events = _events(client, run_id, headers)
    assert events[-1]["status"] == "SUCCEEDED", events
    assert all(event["event_type"] != "clarification" for event in events)
    run_url = f"/api/runs/{run_id}"
    detail = _ok(client.get(run_url, headers=headers))
    assert detail["verification_level"] == "verified_dsl"
    rows = _ok(client.get(f"{run_url}/table", headers=headers))["rows"]
    assert rows == [{"company_id": "A", "opening_equity": None if blocked else "80.0", "row_key": "A"}]
    replay = _ok(client.get(f"{run_url}/artifacts/replay.json", headers=headers))
    assert _disclosure_reasons(replay) == (["unpublished_prior_period"] if blocked else [])
    return detail["replay_summary"]["datasets"][0]


@pytest.mark.parametrize("header", HEADERS)
@pytest.mark.parametrize("prior_date", ["2025-08-01", "2025-04-30"])
def test_opening_equity_through_api(filing_api, header, prior_date):
    client, _, headers, dataset_url, _, executor, planned_datasets = filing_api
    _upload_filings(client, headers, header, prior_date)

    response = _ok(client.patch(f"{dataset_url}/options", headers=headers, json={"published_at_column": "c04"}))
    assert (response["dataset"]["version"], response["dataset"]["published_at_column"]) == (2, "c04")
    run_id = _run_id(client, headers, HISTORICAL_QUESTION)
    frozen = _verified_opening_equity(client, headers, run_id, blocked=prior_date == "2025-08-01")
    assert (frozen["version"], frozen["published_at_column"]) == (2, "c04")
    assert planned_datasets[-1].published_at_column == "c04"
    dsl_ticket, = [ticket for mode, ticket_run, ticket in executor.tickets if mode == "dsl_run" and ticket_run == run_id]
    assert dsl_ticket["datasets"][0]["published_at_column"] == "c04"


def test_replay_keeps_disclosure_column_frozen_after_clear(filing_api):
    client, session, headers, dataset_url, store, _, planned_datasets = filing_api
    _upload_filings(client, headers, "公告日")
    _ok(client.post(f"{dataset_url}/profile", headers=headers))
    bound = _ok(client.patch(f"{dataset_url}/options", headers=headers, json={
        "published_at_column": "c04", "auto_profile": False,
    }))["dataset"]
    assert (bound["version"], bound["published_at_column"]) == (2, "c04")
    original_id = _run_id(client, headers, HISTORICAL_QUESTION)
    original = _verified_opening_equity(client, headers, original_id, blocked=True)
    cleared = _ok(client.patch(f"{dataset_url}/options", headers=headers, json={
        "published_at_column": None, "auto_profile": False,
    }))["dataset"]
    assert (cleared["version"], cleared["published_at_column"]) == (3, None)
    assert store.get_dataset(session["session_id"], FILINGS_ID, 2)["published_at_column"] == "c04"
    assert _ok(client.get(f"/api/runs/{original_id}", headers=headers))["stale_inputs"] is True
    replay = _ok(client.post(f"/api/runs/{original_id}/replay", headers=headers), 202)
    frozen = _verified_opening_equity(client, headers, replay["run_id"], blocked=True)
    assert frozen == original
    assert len(planned_datasets) == 1


@pytest.mark.parametrize("auto_profile", [True, False])
@pytest.mark.parametrize("options", [
    {"published_at_column": "c02"}, {"published_at_column": "c03"}, {"published_at_column": "c99"},
    {"published_at_column": "c04", "text_columns": ["c04"]},
    {"published_at_column": ""}, {"published_at_column": "c100"},
])
def test_invalid_disclosure_options_do_not_publish_version(filing_api, auto_profile, options):
    client, session, headers, dataset_url, store, _, _ = filing_api
    _upload_filings(client, headers, "disclosure_date")
    _ok(client.post(f"{dataset_url}/profile", headers=headers))
    original = store.get_dataset(session["session_id"], FILINGS_ID)
    _error(client.patch(f"{dataset_url}/options", headers=headers, json={
        "auto_profile": auto_profile, **options,
    }), 400, "INPUT_INVALID")
    assert store.get_dataset(session["session_id"], FILINGS_ID) == original
    assert store.get_dataset(session["session_id"], FILINGS_ID, 2) is None


def test_preserving_disclosure_role_requires_profile_for_candidate_import_options(filing_api):
    client, session, headers, dataset_url, store, _, _ = filing_api
    _upload_filings(client, headers, "disclosure_date")
    _ok(client.patch(f"{dataset_url}/options", headers=headers, json={"published_at_column": "c04"}))
    url = f"{dataset_url}/options"
    options = {"text_columns": ["c01"]}
    _error(client.patch(url, headers=headers, json={**options, "auto_profile": False}), 400, "INPUT_INVALID")
    assert store.get_dataset(session["session_id"], FILINGS_ID, 3) is None
    candidate = _ok(client.patch(url, headers=headers, json=options))["dataset"]
    assert (candidate["version"], candidate["published_at_column"], candidate["text_columns"]) == (3, "c04", ["c01"])


@pytest.mark.parametrize("selection", ["c04", "no_disclosure_constraint"])
@pytest.mark.parametrize("question", OPENING_QUESTIONS)
def test_clarification_binds_date_or_remembers_skip(filing_api, question, selection):
    client, session, headers, dataset_url, store, executor, planned_datasets = filing_api
    _upload_filings(client, headers, "disclosure_date")
    _ok(client.post(f"{dataset_url}/profile", headers=headers))
    previous_tickets = list(executor.tickets)
    paused_id = _run_id(client, headers, question)
    events = _events(client, paused_id, headers)
    assert events[-1]["status"] == "PAUSED", events
    assert [dataset.id for dataset in planned_datasets] == [FILINGS_ID]
    assert executor.tickets == previous_tickets
    prompt, = [event["payload"] for event in events if event["event_type"] == "clarification"]
    assert prompt["clarification_fields"] == ["published_at_column"]
    assert prompt["prompt_text"] == "检测到历史时点或跨期财报分析，请选择哪一列表示当时已公开的披露日期："
    assert {option["id"]: option["label"] for option in prompt["options"]} == {
        "c04": "disclosure_date (c04)",
        "no_disclosure_constraint": "无需按披露日期约束",
    }

    resumed = _ok(client.post(f"/api/threads/{session['thread_id']}/resume", headers=headers, json={
        "interrupt_id": prompt["interrupt_id"], "selected_option": selection,
    }), 202)
    bound = selection == "c04"
    frozen = _verified_opening_equity(client, headers, resumed["run_id"], blocked=bound)
    expected = (2, "c04") if bound else (1, None)
    assert (frozen["version"], frozen.get("published_at_column")) == expected
    stored = store.get_dataset(session["session_id"], FILINGS_ID)
    assert (stored["version"], stored["published_at_column"]) == expected

    if not bound:
        state = _ok(client.get(f"/api/sessions/{session['session_id']}/state", headers=headers))
        assert state["summary"]["confirmed_clarifications"]["published_at_column"] == selection
        followup = _run_id(client, headers, HISTORICAL_QUESTION)
        _verified_opening_equity(client, headers, followup, blocked=False)


def test_literal_published_at_does_not_trigger_clarification(filing_api):
    client, _, headers, dataset_url, _, _, _ = filing_api
    _upload_filings(client, headers, "published_at")
    _ok(client.post(f"{dataset_url}/profile", headers=headers))
    run_id = _run_id(client, headers, HISTORICAL_QUESTION)
    frozen = _verified_opening_equity(client, headers, run_id, blocked=True)
    assert (frozen["version"], frozen.get("published_at_column")) == (1, None)


def test_align_does_not_clarify_report_date_on_left_observation_table(api, monkeypatch):
    client, app, _, executor = api
    session, headers = _session(client)
    _upload_filings(client, headers, "disclosure_date")
    _ok(client.patch(f"/api/sessions/{session['session_id']}/datasets/{FILINGS_ID}/options", headers=headers,
                     json={"published_at_column": "c04"}))
    _ok(_upload(client, headers, b"company_id,report_date\nA,2025-07-15\n",
                dataset_id="observations", filename="observations.csv"), 201)
    plan = _plan([
        _align("observations", FILINGS_ID, ["c03"], mode="asof_backward", time="c02", right_time="c04", keys=["c01"]),
    ], [_field("company_id", "string", source="c01"), _field("equity", source="right__c03")], keys=["company_id"])
    monkeypatch.setattr(app.state.runtime.planner, "propose_plan", lambda *args, **kwargs: plan)
    handle = _ok(_submit(client, headers, HISTORICAL_QUESTION, ["observations", FILINGS_ID]), 202)
    run_id = handle["run_id"]
    events = _events(client, run_id, headers)
    assert events[-1]["status"] == "SUCCEEDED", events
    assert all(event["event_type"] != "clarification" for event in events)
    assert any(mode == "dsl_run" and owner == run_id for mode, owner, _ in executor.tickets)


def test_unbound_disclosure_cutoff_clarifies_after_plan_retries(api, monkeypatch):
    client, app, _, executor = api
    session, headers = _session(client)
    _upload_filings(client, headers, "disclosure_date")
    _ok(client.post(f"/api/sessions/{session['session_id']}/datasets/{FILINGS_ID}/profile", headers=headers))
    previous_tickets = list(executor.tickets)
    plan = _plan([
        _step("visible", "filter", FILINGS_ID, filters=[{"column_id": "c04", "operator": "lte", "value": "2025-03-31"}]),
        _single_row("visible", equity="c03"),
    ], [_field("equity", nullable=True)])
    plan.boundary = BoundaryRule(
        when="no_filing_at_cutoff", step_id="visible", observed_field=None,
        outcome=BoundaryPair(status="unavailable", reason_code="no_published_report"),
    )
    retries = []

    def propose(plan_in, *, retry_index, **kwargs):
        retries.append(retry_index)
        return plan

    monkeypatch.setattr(app.state.runtime.planner, "propose_plan", propose)
    run_id = _run_id(client, headers, HISTORICAL_QUESTION)
    events = _events(client, run_id, headers)
    assert events[-1]["status"] == "PAUSED", events
    assert retries[0] == 0 and retries[-1] > 0
    assert executor.tickets == previous_tickets
    prompt, = [event["payload"] for event in events if event["event_type"] == "clarification"]
    assert [option["id"] for option in prompt["options"]] == ["c04", "no_disclosure_constraint"]


def test_forged_period_end_role_is_rejected_by_profile_validator_and_dsl_engine(tmp_path):
    source = tmp_path / "facts.csv"
    source.write_text(_filings("disclosure_date").replace("period_end", " PeRiOd_EnD "), encoding="utf-8")
    with pytest.raises(ProfileInputError, match="Disclosure date column cannot be period_end"):
        _dataset_profile(source, role="c02")
    profile = _dataset_profile(source)
    dataset = Dataset(id=FILINGS_ID, sha256="a" * 64, sheet=None, parser_profile_id="csv_utf8_v1")
    plan = _opening_equity_plan()
    profiles = {FILINGS_ID: profile}
    valid = validate_plan(plan, ctx=_context(dataset), profiles=profiles)
    forged = dataset.model_copy(update={"published_at_column": "c02"})
    with pytest.raises(PlanValidationError, match="Disclosure date column cannot be period_end") as denied:
        validate_plan(plan, ctx=_context(forged), profiles=profiles)
    assert denied.value.code == "POLICY_DENIED"
    with pytest.raises(DslExecutionError, match="Frozen disclosure date column cannot be period_end"):
        execute_dsl_job({
            "run_id": "run_disclosure", "plan": plan.model_dump(mode="json"), "plan_sha256": valid.plan_sha256,
            "basis_card": valid.basis_card.model_dump(mode="json"), "datasets": [forged.model_dump(mode="json")],
            "profiles": {FILINGS_ID: profile.model_dump(mode="json")},
        }, tmp_path, tmp_path)


def test_python_audit_rejects_forged_period_end_role(scenario):
    forged = replace(scenario.record, dataset=scenario.record.dataset.model_copy(update={"published_at_column": "c02"}))
    policy = alignment().model_copy(update={"right_time": "c02"})
    validated = validate_python_intent(
        intent("published_at_alignment", table=True, alignment=policy), ctx=scenario.context(),
        profiles={FILINGS_ID: scenario.profile}, authorized_python_approvals=APPROVALS,
    )
    evidence = {
        "company_id": "A", "period_end": "2024-03-31", "published_at": "2024-03-31",
        "as_of_date": "2024-04-01", "source_row_index": 1,
    }

    def unexpected_source_read(*args):
        pytest.fail("Disclosure auditing tried to read a source with a forged period_end role")

    with pytest.raises(VerificationError, match="Disclosure date column cannot be period_end") as denied:
        _audit_disclosures(
            [evidence], validated, None, None, [forged], unexpected_source_read, unexpected_source_read,
            None, {FILINGS_ID: scenario.profile},
        )
    assert denied.value.code == "INVARIANT_VIOLATION"


@pytest.mark.parametrize("header", HEADERS[1:])
def test_validator_enforces_explicit_column_on_alignment_and_boundary(tmp_path, header):
    filings_path, observations_path = tmp_path / "facts.csv", tmp_path / "observations.csv"
    filings_path.write_text(_filings(header), encoding="utf-8")
    observations_path.write_text("company_id,as_of\nA,2025-07-15\n", encoding="utf-8")
    dataset = Dataset(id=FILINGS_ID, sha256="a" * 64, sheet=None, parser_profile_id="csv_utf8_v1",
                      published_at_column="c04")
    observations = Dataset(id="observations", sha256="b" * 64, sheet=None, parser_profile_id="csv_utf8_v1")
    profiles = {FILINGS_ID: _dataset_profile(filings_path), "observations": _dataset_profile(observations_path, "observations")}
    plan = _plan([
        _align("observations", FILINGS_ID, ["c03"], mode="asof_backward", time="c02", right_time="c04", keys=["c01"]),
    ], [_field("company_id", "string", source="c01"), _field("equity", source="right__c03")], keys=["company_id"])
    validate_plan(plan, ctx=_context(observations, dataset), profiles=profiles)
    plan.steps[0].options.alignment.right_time = "c02"
    with pytest.raises(PlanValidationError) as error:
        validate_plan(plan, ctx=_context(observations, dataset), profiles=profiles)
    assert error.value.code == "POLICY_DENIED"
    plan.steps[0].options.alignment.period_end_override_id = "override_period_end"
    authorized = validate_plan(
        plan, ctx=_context(observations, dataset), profiles=profiles,
        authorized_period_end_overrides=frozenset({"override_period_end"}),
    )
    assert authorized.basis_card.warning_codes == ["look_ahead_override"]

    boundary_plan = _plan([
        _step("visible", "filter", FILINGS_ID, filters=[{"column_id": "c04", "operator": "lte", "value": "2025-03-31"}]),
        _single_row("visible", equity="c03"),
    ], [_field("equity", nullable=True)])
    boundary_plan.boundary = BoundaryRule(
        when="no_filing_at_cutoff", step_id="visible", observed_field=None,
        outcome=BoundaryPair(status="unavailable", reason_code="no_published_report"),
    )
    validate_plan(boundary_plan, ctx=_context(dataset), profiles={FILINGS_ID: profiles[FILINGS_ID]})
    boundary_plan.steps[0].options.filters[0].column_id = "c02"
    with pytest.raises(PlanValidationError) as error:
        validate_plan(boundary_plan, ctx=_context(dataset), profiles={FILINGS_ID: profiles[FILINGS_ID]})
    assert error.value.code == "POLICY_DENIED"


@pytest.mark.parametrize(("header", "extension"), [("disclosure_date", "csv"), ("公告日", "xlsx")])
@pytest.mark.parametrize("published", ["2025-07-10", "2025-07-09"])
def test_python_disclosure_audits_frozen_source(scenario, header, extension, published):
    scenario.record = _register_disclosure_input(scenario, FILINGS_ID, _filings(header), extension, role="c04")
    policy = alignment().model_copy(update={"right_time": header if header.isascii() else "c04"})
    plan = intent("published_at_alignment", table=True, alignment=policy)
    evidence = {
        "company_id": "A", "period_end": "2025-06-30", "published_at": published,
        "as_of_date": "2025-07-10", "source_row_index": 2,
    }
    candidate = table_candidate([("A", "100")], audit=[evidence])
    candidate = candidate.model_copy(update={"python": candidate.python.replace("facts.csv", f"facts.{extension}")})
    outcome, _ = scenario.run(plan, first=candidate, max_heals=0)
    if published == "2025-07-10":
        assert outcome.status == "completed", outcome.failure
    else:
        assert outcome.failure.code == "INVARIANT_VIOLATION"
        assert "disagrees with the frozen input" in outcome.failure.hint


def _register_disclosure_input(scenario, dataset_id, data, extension, *, role=None):
    # The CSV twin supplies the fixture profile without opening the workbook on the host.
    source = scenario.root / f"{dataset_id}_audit.csv"
    source.write_text(data, encoding="utf-8")
    profile = _dataset_profile(source, dataset_id, role=role)
    if extension == "xlsx":
        source = source.with_suffix(".xlsx")
        _build_xlsx(source, {"Data": _worksheet(*(
            f'<row r="{index}">{"".join(_inline(value) for value in line.split(","))}</row>'
            for index, line in enumerate(data.splitlines(), 1)
        ))})
    record = ingest_dataset(
        source, scenario.store, scenario.root / "inputs", session_id="session", dataset_id=dataset_id,
    )
    if role is not None:
        options = prepare_dataset_options(
            scenario.store, session_id="session", dataset_id=dataset_id, published_at_column=role,
        )
        return register_dataset_options(scenario.store, session_id="session", candidate=options, profile=profile)
    scenario.store.put_cached_profile(
        record.sha256, profile.model_dump_json(), sheet=record.sheet,
        parser_profile_id=record.parser_profile_id, profile_version=PROFILE_VERSION,
    )
    return record


@pytest.mark.parametrize(("extension", "header", "role"), [
    ("csv", "disclosure_date", "c04"),
    ("xlsx", "disclosure_date", "c04"),
    ("xlsx", "published_at", None),
])
@pytest.mark.parametrize("source_published", ["2025-07-10T10:00:00+0800", " 2025-07-10T10:00:00+08:00 "])
@pytest.mark.parametrize("evidence_form", ["raw", "utc", "wrong"])
def test_python_disclosure_audits_equivalent_timestamp_forms(scenario, extension, header, role,
                                                            source_published, evidence_form):
    source_observed = " 2025-07-10T12:00:00+0800 "
    utc_published, utc_observed = "2025-07-10T02:00:00+00:00", "2025-07-10T04:00:00+00:00"
    published = {
        "raw": source_published,
        "utc": utc_published,
        "wrong": "2025-07-10T01:00:00+00:00",
    }[evidence_form]
    data = _filings(header, "2025-08-01T10:00:00+08:00").replace("2025-07-10\n", f"{source_published}\n")
    scenario.record = _register_disclosure_input(scenario, FILINGS_ID, data, extension, role=role)
    left = _register_disclosure_input(scenario, "observations", f"company_id,as_of_date\nA,{source_observed}\n", extension)
    policy = alignment().model_copy(update={"right_time": header})
    plan = intent("published_at_alignment", table=True, alignment=policy)
    plan.result.fields.append(ResultField(
        field="published_at", source_field=header, type="string", unit=None, nullable=False,
    ))
    evidence = {
        "company_id": "A", "period_end": "2025-06-30", "published_at": published,
        "as_of_date": utc_observed, "source_row_index": 2,
    }
    shown_date = utc_published if evidence_form == "raw" else source_published
    candidate = write_candidate(
        {"kind": "table", "status": "ok", "total_rows": 1, "truncated": False},
        audit=[evidence], artifacts={"table.json": {
            "columns": {"company_id": {"type": "string"}, "value": {"type": "decimal", "unit": "count"},
                        "published_at": {"type": "string"}},
            "key_columns": ["company_id"], "units": {"value": "count"}, "total_rows": 1, "truncated": False,
            "rows": [{"company_id": "A", "value": "100", "published_at": shown_date}],
        }},
    )
    candidate = candidate.model_copy(update={"python": candidate.python.replace("facts.csv", f"facts.{extension}", 1)})
    outcome, _ = scenario.run(plan, first=candidate, max_heals=0, extra_records=[left])
    if evidence_form == "wrong":
        assert outcome.failure.code == "INVARIANT_VIOLATION"
        assert "disagrees with the frozen input" in outcome.failure.hint
    else:
        assert outcome.status == "completed", outcome.failure


@pytest.mark.parametrize("reauthorize", [False, True])
def test_python_disclosure_resume_requires_fresh_run_approval(api, monkeypatch, reauthorize):
    client, app, _, executor = api
    session, headers = _session(client)
    _upload_filings(client, headers, "disclosure_date")
    planner_approvals, codegen_runs = {}, []
    runtime = app.state.runtime

    def propose(plan_in, *, authorized_python_approvals, **kwargs):
        run_id = plan_in.ctx.run_id
        planner_approvals[run_id] = authorized_python_approvals
        policy = alignment().model_copy(update={"right_time": "c04"})
        return intent("published_at_alignment", table=True, alignment=policy, approval_id=f"approval_{run_id}")

    evidence = {
        "company_id": "A", "period_end": "2025-06-30", "published_at": "2025-07-10",
        "as_of_date": "2025-07-10", "source_row_index": 2,
    }

    def generate(codegen_in):
        codegen_runs.append(codegen_in.ctx.run_id)
        return table_candidate([("A", "100")], audit=[evidence])

    monkeypatch.setattr(runtime.planner, "propose_plan", propose)
    monkeypatch.setattr(runtime._graph_options["codegen"], "generate_code", generate)
    paused = _ok(_submit(client, headers, HISTORICAL_QUESTION, [FILINGS_ID], authorize_python=True), 202)
    paused_id = paused["run_id"]
    events = _events(client, paused_id, headers)
    assert events[-1]["status"] == "PAUSED", events
    prompt, = [event["payload"] for event in events if event["event_type"] == "clarification"]
    assert prompt["clarification_fields"] == ["published_at_column"]
    assert prompt["authorize_python_requested"] is True
    assert planner_approvals[paused_id] == frozenset({f"approval_{paused_id}"})
    assert codegen_runs == []

    response = {"interrupt_id": prompt["interrupt_id"], "selected_option": "c04"}
    if reauthorize:
        response["authorize_python"] = True
    resumed = _ok(client.post(f"/api/threads/{session['thread_id']}/resume", headers=headers, json=response), 202)
    resumed_id = resumed["run_id"]
    assert resumed_id != paused_id
    events = _events(client, resumed_id, headers)
    tickets = [(run_id, ticket) for mode, run_id, ticket in executor.tickets if mode == "python_run"]
    if reauthorize:
        assert events[-1]["status"] == "SUCCEEDED", events
        assert planner_approvals[resumed_id] == frozenset({f"approval_{resumed_id}"})
        assert codegen_runs == [resumed_id]
        (run_id, ticket), = tickets
        assert run_id == resumed_id
        assert ticket["intent"]["approval_id"] == f"approval_{resumed_id}"
    else:
        assert events[-1]["status"] == "FAILED", events
        assert _ok(client.get(f"/api/runs/{resumed_id}", headers=headers))["error_code"] == "POLICY_DENIED"
        assert planner_approvals[resumed_id] == frozenset()
        assert not codegen_runs and not tickets


@pytest.mark.parametrize("period_header", ["period end", "period-end", " Period_End "])
def test_period_end_variants_rejected_as_disclosure_column(filing_api, period_header):
    client, session, headers, dataset_url, store, _, _ = filing_api
    body = (
        f"company_id,{period_header},equity,disclosure_date\n"
        "A,2025-03-31,80.0,2025-08-01\n"
        "A,2025-06-30,100.0,2025-07-10\n"
    ).encode("utf-8")
    _ok(_upload(client, headers, body, dataset_id=FILINGS_ID, filename="facts.csv"), 201)
    _error(client.patch(f"{dataset_url}/options", headers=headers, json={
        "published_at_column": "c02", "auto_profile": True,
    }), 400, "INPUT_INVALID")
    assert store.get_dataset(session["session_id"], FILINGS_ID)["version"] == 1


def test_same_column_cannot_be_both_period_shift_period_and_disclosure_column(tmp_path):
    source = tmp_path / "facts.csv"
    source.write_text(
        "company_id,reporting_period,equity,disclosure_date\n"
        "A,2025-03-31,80.0,2025-08-01\n"
        "A,2025-06-30,100.0,2025-07-10\n",
        encoding="utf-8",
    )
    profile = _dataset_profile(source, role="c02")
    dataset = Dataset(id=FILINGS_ID, sha256="a" * 64, sheet=None, parser_profile_id="csv_utf8_v1",
                      published_at_column="c02")
    plan = _opening_equity_plan()
    with pytest.raises(PlanValidationError) as error:
        validate_plan(plan, ctx=_context(dataset), profiles={FILINGS_ID: profile})
    assert error.value.code == "POLICY_DENIED"
    with pytest.raises(DslExecutionError, match="period_column"):
        execute_dsl_job({
            "run_id": "run_same_col", "plan": plan.model_dump(mode="json"),
            "plan_sha256": "0" * 64, "basis_card": {"filters": [], "warning_codes": []},
            "datasets": [dataset.model_dump(mode="json")],
            "profiles": {FILINGS_ID: profile.model_dump(mode="json")},
        }, tmp_path, tmp_path)


def test_route_b_unconditionally_rejects_illegal_frozen_disclosure_binding(scenario):
    record = _register_disclosure_input(scenario, FILINGS_ID, _filings("disclosure_date"), "csv")
    profile = _dataset_profile(record.stored_path, parser=record.parser_profile_id)
    bad_dataset = record.dataset.model_copy(update={"published_at_column": "c02"})
    scalar_intent = intent("finite_numbers", table=False)
    with pytest.raises(PlanValidationError) as err:
        validate_python_intent(
            scalar_intent, ctx=_context(bad_dataset), profiles={FILINGS_ID: profile},
            authorized_python_approvals=APPROVALS,
        )
    assert err.value.code == "POLICY_DENIED"

    validated = validate_python_intent(
        scalar_intent, ctx=_context(record.dataset), profiles={FILINGS_ID: profile},
        authorized_python_approvals=APPROVALS,
    )
    tampered_record = replace(record, dataset=bad_dataset)
    # Even bypassing validate_python_intent, verify_and_publish_python rejects an illegal frozen binding.
    scenario.store.create_run("run_tampered", session_id="session", dataset_id=FILINGS_ID, dataset_version=record.version)
    tampered_outcome = PythonRunOutcome(
        run_id="run_tampered", attempt=1, image_digest="sha256:" + "a" * 64, outputs={},
        elapsed_ms=1.0, container_start_ms=0.5, exec_ms=0.5, collect_ms=0.1, cleanup_ms=0.1,
        plan_sha256=validated.plan_sha256, code_sha256="b" * 64, code_id=f"code_{'b' * 16}",
        dataset_identities=((bad_dataset, record.version),), exit_code=0,
    )
    with pytest.raises(VerificationError) as verr:
        verify_and_publish_python(
            tampered_outcome,
            validated=validated,
            dataset_records=[tampered_record],
            inputs_root=scenario.root / "inputs",
            published_root=scenario.root / "published",
            store=scenario.store,
            profiles={FILINGS_ID: profile},
        )
    assert verr.value.code == "INVARIANT_VIOLATION"


def test_filter_then_exact_align_with_left_financial_table_pauses(api, monkeypatch):
    client, app, _, executor = api
    _, headers = _session(client)
    _upload_filings(client, headers, "disclosure_date")
    _ok(_upload(client, headers, b"company_id,as_of_date\nA,2025-07-10\n", dataset_id="obs", filename="obs.csv"), 201)

    def propose(plan_in, **kwargs):
        return _plan([
            _step("filtered", "filter", FILINGS_ID, filters=[{"column_id": "c02", "operator": "eq", "value": "2025-06-30"}]),
            _align("filtered", "obs", ["c02"], mode="exact", time="c04", right_time="c02", keys=["c01"]),
        ], [
            _field("company_id", "string", source="c01"),
            _field("equity", source="c03", nullable=True),
        ], keys=["company_id"])

    monkeypatch.setattr(app.state.runtime.planner, "propose_plan", propose)
    run_id = _ok(_submit(client, headers, "仅使用2025年7月10日前公布的信息查询权益", [FILINGS_ID, "obs"]), 202)["run_id"]
    events = _events(client, run_id, headers)
    assert events[-1]["status"] == "PAUSED", events
    assert not [mode for mode, rid, _ in executor.tickets if rid == run_id and mode == "dsl_run"]


def test_route_b_scalar_finite_numbers_only_pauses_before_codegen(api, monkeypatch):
    client, app, _, executor = api
    _, headers = _session(client)
    _upload_filings(client, headers, "disclosure_date")
    codegen_calls = []

    def propose(plan_in, *, authorized_python_approvals, **kwargs):
        return intent("finite_numbers", table=False, approval_id=next(iter(authorized_python_approvals)))

    def generate(codegen_in):
        codegen_calls.append(codegen_in.ctx.run_id)
        return write_candidate({"kind": "scalar", "status": "ok", "fields": {"total": {"value": "20", "unit": "count", "row_count": 1}}})

    monkeypatch.setattr(app.state.runtime.planner, "propose_plan", propose)
    monkeypatch.setattr(app.state.runtime._graph_options["codegen"], "generate_code", generate)
    run_id = _ok(_submit(
        client, headers, "Compute equity change using cutoff 2025-07-10", [FILINGS_ID], authorize_python=True,
    ), 202)["run_id"]
    events = _events(client, run_id, headers)
    assert events[-1]["status"] == "PAUSED", events
    prompt, = [event["payload"] for event in events if event["event_type"] == "clarification"]
    assert prompt["clarification_fields"] == ["published_at_column"]
    assert prompt["authorize_python_requested"] is True
    assert codegen_calls == []
    assert not [mode for mode, rid, _ in executor.tickets if rid == run_id and mode == "python_run"]
