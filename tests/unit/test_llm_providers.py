"""Live provider integration over mock HTTP and the local sandbox entrypoint."""

import json
import re
import runpy
from decimal import Decimal
from pathlib import Path
from threading import Event, Thread

import httpx
import pytest
from fastapi.testclient import TestClient

from agent_app.api import app as api_module
from agent_app.api.scenarios import InteractiveDemoPlanner
from agent_app.budget import MAX_CALL_INPUT_TOKENS, BudgetExhaustedError, estimate_tokens_upper_bound
from agent_app.dsl.validator import PlanValidationError
from agent_app.interactive.refinement import filter_followup_value
from agent_app.interactive.schemas import DynamicTurnContext, TurnMemory
from agent_app.llm import LlmSettings, OpenAICompatibleClient, OpenAICompatiblePlanner
from agent_app.llm.planner import parse_plan_proposal
from agent_app.planner.service import safe_plan_feedback
from agent_app.runtime_core.profile import profile_csv_path
from agent_app.sandbox.profile_runner import project_columns_for_plan
from agent_app.schemas import Column, Context, Dataset, PlanIn, PlanOut
from agent_app.storage.db import RunStore

from test_m4_step2_api import IMAGE, REPO, LocalExecutor, _events, _ok, _session, _submit, _upload


SECRET_CELL = "SECRET_CUSTOMER_NAME_42"
API_KEY = "sk-mock-providers-credentials"
CUSTOM_CSV = f"customer_name,amount\n{SECRET_CELL},14\nsecond_customer,32\n".encode()
PYTHON_CODE = """\
import csv
import json

def run(in_dir, out_dir, context):
    with (in_dir / 'custom_sales.csv').open(encoding='utf-8-sig', newline='') as source:
        amounts = [int(row['amount']) for row in csv.DictReader(source)]
    spread = max(amounts) - min(amounts)
    output = {'kind': 'scalar', 'status': 'ok', 'fields': {
        'spread': {'value': spread, 'unit': None, 'row_count': len(amounts)},
    }}
    (out_dir / 'result.json').write_text(json.dumps({'output': output}), encoding='utf-8')
"""


def _output(source, field, source_field):
    return {
        "kind": "scalar", "source": source, "key_columns": [], "order_by": [], "chart": None,
        "fields": [{
            "field": field, "source_field": source_field, "type": "integer", "unit": None, "nullable": False,
        }],
    }


def _dsl_plan(column="c02"):
    return {
        "route": "dsl",
        "steps": [{
            "id": "totals", "op": "aggregate", "inputs": ["custom_sales"], "columns": [column],
            "options": {"group_by": [], "aggregations": [{
                "output": "total", "reducer": "sum", "column": column,
                "count_mode": None, "filters": [], "quantile": None,
            }]},
        }],
        "result": _output("totals", "total", "total"),
        "boundary": None,
    }


def _python_intent(approval):
    return {
        "route": "python", "goal": "Compute the observed range of amount.",
        "outside_dsl_reason": "custom_spread_calculation", "approval_id": approval,
        "result": _output("custom_sales", "spread", "amount"),
        "basis_card": {
            "filters": [], "deduplication": None, "alignment": None, "denominator": None,
            "annualization_k": None, "warning_codes": [],
        },
        "invariants": ["finite_numbers", "non_negative"],
    }


@pytest.fixture
def harness(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(REPO / "src" / "agent_app"))
    entry = runpy.run_path(str(REPO / "docker" / "sandbox" / "entrypoint.py"))["main"]
    monkeypatch.setitem(entry.__globals__, "prepare_matplotlib", lambda: None)
    store = RunStore(tmp_path / "runs.sqlite")
    executor = LocalExecutor(store, tmp_path, entry)
    calls, clients = [], []
    settings = LlmSettings(
        enabled=True,
        api_key=API_KEY,
        model="test-plan",
        codegen_model="test-code",
        narrate=False,
        input_price_per_1m_usd=Decimal("0.30"),
        output_price_per_1m_usd=Decimal("1.20"),
    )

    def create(handler, *, llm_settings=settings, raw_handler=None):
        def send(request):
            assert request.headers["Authorization"] == f"Bearer {API_KEY}"
            raw = request.content.decode()
            assert SECRET_CELL not in raw
            assert API_KEY not in raw
            body = json.loads(raw)
            data = json.loads(body["messages"][-1]["content"])
            calls.append((body, data))
            if raw_handler is not None:
                return raw_handler(body, data)
            reply = handler(body, data)
            return httpx.Response(200, json={
                "choices": [{"message": {"content": json.dumps(reply)}}],
                "usage": {"prompt_tokens": 321, "completion_tokens": 79},
            })

        def make_client(effective):
            client = OpenAICompatibleClient(effective, transport=httpx.MockTransport(send))
            clients.append(client)
            return client

        monkeypatch.setattr(api_module, "OpenAICompatibleClient", make_client)
        return api_module.create_app(
            store=store, executor=executor, data_root=tmp_path, image_id=IMAGE,
            enable_mcp=False, enable_rag=False, llm_settings=llm_settings,
        )

    yield create, store, calls, clients
    for path in tmp_path.glob("*.sqlite*"):
        assert API_KEY.encode() not in path.read_bytes()


def _upload_custom(client):
    session, headers = _session(client)
    _ok(_upload(client, headers, CUSTOM_CSV, dataset_id="custom_sales", filename="custom_sales.csv"), 201)
    return session, headers


def _assert_published(client, headers, run_id, level):
    terminal = _events(client, run_id, headers)[-1]
    assert terminal["status"] == "SUCCEEDED", terminal
    detail = _ok(client.get(f"/api/runs/{run_id}", headers=headers))
    assert detail["verification_level"] == detail["manifest"]["verification_level"] == level
    return detail


def _assert_usage(store, run_id, stages):
    rows = store.get_run_model_usage(run_id)["rows"]
    assert [row["stage"] for row in rows] == stages
    for row in rows:
        assert (row["usage_source"], row["input_tokens"], row["output_tokens"]) == ("provider", 321, 79)


def test_custom_csv_publishes_verified_dsl_with_provider_usage(harness):
    create, store, calls, _ = harness

    def plan(body, data):
        assert body["model"] == "test-plan"
        assert estimate_tokens_upper_bound(json.dumps(body["messages"], ensure_ascii=False)) < MAX_CALL_INPUT_TOKENS
        assert data["question"] == "Sum the amount."
        assert "amount" in {column["label"] for column in data["available_columns"]}
        return _dsl_plan()

    with TestClient(create(plan)) as client:
        _, headers = _upload_custom(client)
        run = _ok(_submit(client, headers, "Sum the amount.", ["custom_sales"]), 202)
        detail = _assert_published(client, headers, run["run_id"], "verified_dsl")
        assert detail["manifest"]["metrics"][0]["canonical_value"] == "46"
    assert len(calls) == 1
    _assert_usage(store, run["run_id"], ["PLAN"])


def test_filter_only_followup_keeps_verified_grouping_total_and_refund_scope(harness):
    create, store, calls, _ = harness
    initial_question = "按品类汇总销售额，退款订单排除"
    followup_question = "那只看华东呢？"
    switch_question = "那就只统计华南"
    after_tamper = "那只看华北呢？"
    contents = (
        "category,region,sales,refunded\n"
        "食品,华东,120,0\n数码,华东,300,0\n食品,华南,80,0\n"
        f"{SECRET_CELL},华东,50,1\n"
    ).encode()
    initial_plan = _dsl_plan("c03")
    grouped = initial_plan["steps"][0]
    grouped["options"]["group_by"] = ["c01"]
    grouped["inputs"] = ["not_refunded"]
    initial_plan["steps"].insert(0, {
        "id": "not_refunded", "op": "filter", "inputs": ["custom_sales"], "columns": [],
        "options": {"filters": [{"column_id": "c04", "operator": "eq", "value": 0}]},
    })
    initial_plan["result"].update(kind="table", key_columns=["category"])
    initial_plan["result"]["fields"].insert(0, {
        "field": "category", "source_field": "c01", "type": "string", "unit": None, "nullable": False,
    })

    def propose(body, data):
        if data["question"] == initial_question:
            assert "filter_refinement" not in data
            return initial_plan
        if data["question"] == switch_question:
            assert data["filter_refinement"] == {"value": "华南", "previous_output_kind": "table"}
            return {"route": "refine", "column_id": "c02"}
        if data["question"] == after_tamper:
            assert "filter_refinement" not in data and "previous_verified_plan" not in data
            return {"route": "refine", "column_id": "c02"}
        assert data["question"] == followup_question
        assert "JSON object" in body["messages"][0]["content"]
        assert data["filter_refinement"] == {"value": "华东", "previous_output_kind": "table"}
        previous = data["previous_verified_plan"]
        assert previous["steps"][1]["options"]["group_by"] == ["c01"]
        assert previous["steps"][1]["options"]["aggregations"][0]["column"] == "c03"
        assert previous["steps"][0]["options"]["filters"][0]["value"] == 0
        if "retry_feedback" not in data:
            return _dsl_plan("c03")  # A fresh whole-table aggregation must be rejected.
        assert "Use refine to preserve" in data["retry_feedback"]
        return {"route": "refine", "column_id": "c02"}

    with TestClient(create(propose)) as client:
        session, headers = _session(client)
        _ok(_upload(client, headers, contents, dataset_id="custom_sales", filename="custom_sales.csv"), 201)
        first = _ok(_submit(client, headers, initial_question, ["custom_sales"]), 202)
        baseline = _assert_published(client, headers, first["run_id"], "verified_dsl")["replay_summary"]["plan"]
        second = _ok(_submit(client, headers, followup_question, ["custom_sales"]), 202)
        _events(client, second["run_id"], headers)
        detail = _ok(client.get(f"/api/runs/{second['run_id']}", headers=headers))
        assert detail["verification_level"] == "verified_dsl", (detail["error_code"], detail["error_hint"])
        result = detail["replay_summary"]["plan"]
        narrowing, original_filter, aggregation = result["steps"]
        assert narrowing["options"]["filters"] == [{"column_id": "c02", "operator": "eq", "value": "华东"}]
        assert original_filter == {**baseline["steps"][0], "inputs": [narrowing["id"]]}
        assert aggregation == baseline["steps"][1] and result["result"] == baseline["result"]
        table = _ok(client.get(f"/api/runs/{second['run_id']}/table", headers=headers))
        assert {row["category"]: row["total"] for row in table["rows"]} == {"食品": 120, "数码": 300}
        third = _ok(_submit(client, headers, switch_question, ["custom_sales"]), 202)
        switched = _assert_published(client, headers, third["run_id"], "verified_dsl")["replay_summary"]["plan"]
        assert switched["steps"][0]["options"]["filters"] == [{"column_id": "c02", "operator": "eq", "value": "华南"}]
        assert switched["steps"][1:] == result["steps"][1:] and switched["result"] == result["result"]
        switched_table = _ok(client.get(f"/api/runs/{third['run_id']}/table", headers=headers))
        assert {row["category"]: row["total"] for row in switched_table["rows"]} == {"食品": 80}
        replay = store.get_artifact_for_session(third["run_id"], "replay.json", session["session_id"])
        with Path(replay["path"]).open("ab") as file:
            file.write(b"\n")
        fourth = _ok(_submit(client, headers, after_tamper, ["custom_sales"]), 202)
        terminal = _events(client, fourth["run_id"], headers)[-1]
        assert terminal["status"] == "FAILED" and terminal["payload"]["reason_code"] == "SCHEMA_INVALID"
        assert len(calls) == 7
    _assert_usage(store, second["run_id"], ["PLAN", "PLAN"])


@pytest.mark.parametrize(("question", "predicate", "expected_total"), [
    ("只看上个月", {"column_id": "c01", "operator": "lt", "value": "2025-03-01"}, "12"),
    ("只看金额大于10的订单", {"column_id": "c02", "operator": "gt", "value": 10}, "26"),
    ("那只看退款订单呢", {"column_id": "c03", "operator": "eq", "value": True}, "14"),
    ("只看食品", None, "26"),
])
def test_followup_uses_normal_dsl_with_verified_prior_plan(harness, question, predicate, expected_total):
    create, _, _, _ = harness
    contents = (
        "order_date,sales,refunded"
        + (",region\n2025-02-28,12,false,华东\n2025-03-01,14,true,华南\n" if predicate else
           "\n2025-02-28,12,false\n2025-03-01,14,true\n")
    ).encode()

    def propose(_body, data):
        plan = _dsl_plan()
        assert "filter_refinement" not in data
        context = data["turn_context"]
        if data["question"] != question:
            assert "previous_verified_plan" not in context
            return plan
        previous, = context["previous_verified_plan"]["steps"]
        assert previous["op"] == "aggregate" and previous["inputs"] == ["custom_sales"]
        assert previous["options"]["aggregations"][0]["column"] == "c02"
        if predicate:
            plan["steps"][0]["inputs"] = ["scope"]
            plan["steps"].insert(0, {
                "id": "scope", "op": "filter", "inputs": ["custom_sales"], "columns": [],
                "options": {"filters": [predicate]},
            })
        return plan

    with TestClient(create(propose)) as client:
        _, headers = _session(client)
        _ok(_upload(client, headers, contents, dataset_id="custom_sales", filename="custom_sales.csv"), 201)
        first = _ok(_submit(client, headers, "汇总销售额", ["custom_sales"]), 202)
        _assert_published(client, headers, first["run_id"], "verified_dsl")
        followup = _ok(_submit(client, headers, question, ["custom_sales"]), 202)
        detail = _assert_published(client, headers, followup["run_id"], "verified_dsl")
        assert detail["manifest"]["metrics"][0]["canonical_value"] == expected_total


@pytest.mark.parametrize(("question", "value"), [
    ("那只看华东呢？", "华东"),
    ("只看食品", "食品"),
    ("只看2025年", None),
    ("只看前3名", None),
    ("只看金额大于100", None),
    ("只看华东、华南", None),
    ("只看非退款订单", None),
])
def test_filter_followup_value_requires_simple_text_equality(question, value):
    assert filter_followup_value(question) == value


def test_previous_verified_plan_respects_context_and_message_byte_limits():
    plan_in = PlanIn(
        ctx=Context(
            run_id="run_context_budget", policy_id="m1", remaining_ms=60_000, plan_retry_count=0, heal_count=0,
            datasets=[Dataset(id="custom_sales", sha256="a" * 64, sheet=None, parser_profile_id="csv_utf8_v1")],
        ),
        question="只看上个月",
        catalog_id="m1",
        available_columns=[],
    )
    previous = PlanOut.model_validate(_dsl_plan())
    medium = previous.model_copy(update={"steps": previous.steps * 8})
    oversized = previous.model_copy(update={"steps": previous.steps * 20})
    turns = [
        TurnMemory(question=f"问题 {i}", status="completed", output_kind="scalar", summary="销售额" * 100)
        for i in range(5)
    ] + [TurnMemory(question="最新问题", status="completed", output_kind="chart")]
    context = DynamicTurnContext(session_id="session", thread_id="thread", prior_plan=previous, recent_turns=turns)
    settings = LlmSettings()
    with OpenAICompatibleClient(settings) as client:
        planner = OpenAICompatiblePlanner(client, settings)
        for prior in (previous, medium, oversized):
            request = planner.serialized_request_for_budget(
                plan_in, turn_context=context.model_copy(update={"prior_plan": prior}),
            )
            assert MAX_CALL_INPUT_TOKENS < estimate_tokens_upper_bound(request) < settings.max_input_tokens
            messages = json.loads(request)
            assert len(messages) == 2 + 2 * len(turns)
            assert [m["content"] for m in messages[1:-1:2]] == [turn.question for turn in turns]
            assert all(m["role"] == "assistant" for m in messages[2:-1:2])
            payload = json.loads(messages[-1]["content"])["turn_context"]
            assert ("previous_verified_plan" in payload) is (prior is not oversized)
            assert "recent_turns" not in payload

    narrow = LlmSettings(max_input_tokens=MAX_CALL_INPUT_TOKENS)
    with OpenAICompatibleClient(narrow) as client:
        planner = OpenAICompatiblePlanner(client, narrow)
        request = planner.serialized_request_for_budget(plan_in, turn_context=context)
        assert estimate_tokens_upper_bound(request) < MAX_CALL_INPUT_TOKENS
        messages = json.loads(request)
        payload = json.loads(messages[-1]["content"])["turn_context"]
        assert "previous_verified_plan" not in payload
        remaining = [m["content"] for m in messages[1:-1:2]]
        assert 0 < len(remaining) < len(turns)
        assert remaining == [turn.question for turn in turns[-len(remaining):]]


def test_non_interactive_planner_rejects_prompts_above_rfc_limit():
    plan_in = PlanIn(
        ctx=Context(
            run_id="run_context_budget", policy_id="m1", remaining_ms=60_000, plan_retry_count=0, heal_count=0,
            datasets=[Dataset(id="custom_sales", sha256="a" * 64, sheet=None, parser_profile_id="csv_utf8_v1")],
        ),
        question="数" * 2000,
        catalog_id="m1",
        available_columns=[],
    )
    settings = LlmSettings()
    with OpenAICompatibleClient(settings) as client:
        planner = OpenAICompatiblePlanner(client, settings)
        with pytest.raises(BudgetExhaustedError, match="RFC input token budget"):
            planner.serialized_request_for_budget(plan_in)
        request = planner.serialized_request_for_budget(
            plan_in, turn_context=DynamicTurnContext(session_id="session", thread_id="thread"),
        )
    assert MAX_CALL_INPUT_TOKENS < estimate_tokens_upper_bound(request) < settings.max_input_tokens


def test_vague_time_clarification_resumes_with_anchored_dates(harness):
    create, _, calls, _ = harness

    def propose(body, data):
        assert "Anchor relative ranges" in body["messages"][0]["content"]
        columns = {column["label"]: column for column in data["available_columns"]}
        assert columns["order_date"]["date_range"] == ["2025-01-01", "2025-03-01"]
        assert "date_range" not in columns["销售额"]
        if len(calls) == 1:
            return {
                "route": "decision", "decision": {"status": "clarification", "reason_code": "ambiguous_metric"},
                "detail_ids": ["time_range"],
            }
        assert data["turn_context"]["confirmed_clarifications"] == {"time_range": "最近 30 天"}
        plan = _dsl_plan()
        plan["steps"][0]["inputs"] = ["scope"]
        plan["steps"].insert(0, {
            "id": "scope", "op": "filter", "inputs": ["custom_sales"], "columns": [],
            "options": {"filters": [
                {"column_id": "c01", "operator": "gte", "value": "2025-01-31"},
                {"column_id": "c01", "operator": "lte", "value": "2025-03-01"},
            ]},
        })
        return plan

    with TestClient(create(propose)) as client:
        session, headers = _session(client)
        contents = "order_date,销售额\n2025-01-01,10\n2025-01-31,12\n2025-03-01,14\n".encode()
        _ok(_upload(client, headers, contents, dataset_id="custom_sales", filename="custom_sales.csv"), 201)
        run = _ok(_submit(client, headers, "帮我看看最近销售额怎么样", ["custom_sales"]), 202)
        events = _events(client, run["run_id"], headers)
        assert events[-1]["status"] == "PAUSED"
        prompt, = [event["payload"] for event in events if event["event_type"] == "clarification"]
        assert prompt["clarification_fields"] == ["time_range"]
        assert "按表内最新日期回溯" in prompt["prompt_text"]
        assert "2025-01-01 至 2025-03-01" in prompt["prompt_text"]
        resumed = _ok(client.post(f"/api/threads/{session['thread_id']}/resume", headers=headers, json={
            "interrupt_id": prompt["interrupt_id"], "clarifications": {"time_range": "最近 30 天"},
        }), 202)
        detail = _assert_published(client, headers, resumed["run_id"], "verified_dsl")
        assert detail["manifest"]["metrics"][0]["canonical_value"] == "26"


def test_interactive_filtered_scalar_has_empty_rows_boundary():
    proposed = _dsl_plan()
    proposed["steps"][0]["inputs"] = ["scope"]
    proposed["steps"].insert(0, {
        "id": "scope", "op": "filter", "inputs": ["custom_sales"], "columns": [],
        "options": {"filters": [{"column_id": "c01", "operator": "gte", "value": "2026-03-12"}]},
    })
    offline, _ = parse_plan_proposal(proposed)
    interactive, _ = parse_plan_proposal(proposed, allow_table_overview=True)
    assert offline.boundary is None
    assert interactive.boundary.model_dump() == {
        "when": "empty_rows", "step_id": "scope", "observed_field": None,
        "outcome": {"status": "empty", "reason_code": "no_matching_rows"},
    }
    assert interactive.result.fields[0].nullable is True


@pytest.mark.parametrize(("failure", "expected", "offending_id"), [
    ("unknown_input", "Plan references columns outside the input schema", "c99"),
    ("duplicate_output",
     "[duplicate_aggregate_output] at steps[0].options.aggregations[1].output. "
     "Give this aggregation a unique output name that does not collide with group_by or earlier aggregations in the same step.",
     "secret_col"),
    ("group_by_collision",
     "[duplicate_aggregate_output] at steps[0].options.aggregations[0].output. "
     "Give this aggregation a unique output name that does not collide with group_by or earlier aggregations in the same step.",
     "c01"),
    ("dsl_order_by", "[result_order_by_unknown_field] at result.order_by[0].column_id. "
     "Reference an output field name declared in result.fields (not a raw input column ID or dropped step column).", "c99"),
    ("python_order_by", "[result_order_by_unknown_field] at result.order_by[0].column_id. "
     "Reference an output field name declared in result.fields (not a raw input column ID or dropped step column).", "c99"),
])
def test_invalid_plan_retries_with_feedback(harness, failure, expected, offending_id):
    create, store, calls, _ = harness
    python = failure == "python_order_by"
    markers = (offending_id, SECRET_CELL, "customer_name", "custom_sales")

    def respond(body, data):
        if body["model"] == "test-code":
            assert python
            return {"python": PYTHON_CODE}
        proposal = _python_intent(data["python_approval_id"]) if python else _dsl_plan()
        if len(calls) == 1:
            assert not data.get("retry_feedback")
            if failure == "unknown_input":
                return _dsl_plan(offending_id)
            if failure in {"duplicate_output", "group_by_collision"}:
                options = proposal["steps"][0]["options"]
                options["aggregations"][0]["output"] = offending_id
                if failure == "duplicate_output":
                    options["aggregations"].append(options["aggregations"][0].copy())
                else:
                    options["group_by"] = [offending_id]
            else:
                proposal["result"]["order_by"] = [{"column_id": offending_id, "direction": "asc"}]
            return proposal
        assert data["retry_index"] == 1
        feedback = data["retry_feedback"]
        assert feedback == f"COLUMN_MISMATCH: {expected}"
        assert len(feedback) <= 256
        assert all(marker not in feedback for marker in markers)
        return proposal

    with TestClient(create(respond)) as client:
        session, headers = _upload_custom(client)
        question = "Compute the range of amount via Python." if python else "Sum the amount."
        run = _ok(_submit(client, headers, question, ["custom_sales"], authorize_python=python), 202)
        _assert_published(client, headers, run["run_id"], "sandbox_audited" if python else "verified_dsl")
    assert len(calls) == 2 + int(python)
    _assert_usage(store, run["run_id"], ["PLAN", "PLAN", "CODEGEN"] if python else ["PLAN", "PLAN"])
    stored_run = store.get_run_for_session(run["run_id"], session["session_id"])
    trace = Path(stored_run["trace_path"]).read_text(encoding="utf-8")
    for marker in markers:
        # Short column IDs can occur incidentally inside an opaque trace ID or digest.
        assert not re.search(rf"\b{re.escape(marker)}\b", trace)


@pytest.mark.parametrize(("change", "reason", "location"), [
    ({"fields": []}, "length_out_of_range", "steps[0].options.metrics[0].fields"),
    ({"fields": 1}, "wrong_type", "steps[0].options.metrics[0].fields"),
    ({"name": SECRET_CELL}, "invalid_enum", "steps[0].options.metrics[0].name"),
    ({SECRET_CELL: SECRET_CELL}, "unknown_field", "steps[0].options.metrics[0].<extra>"),
])
def test_schema_feedback_only_exposes_contract_keys(change, reason, location):
    plan = _dsl_plan()
    plan["steps"][0].update(op="metric", options={"metrics": [{
        "output": "metric", "name": "mean", "fields": ["c02"], **change,
    }]})
    with pytest.raises(PlanValidationError) as caught:
        parse_plan_proposal(plan)
    err = caught.value
    assert (err.code, err.feedback.reason, err.feedback.location) == ("SCHEMA_INVALID", reason, location)
    feedback = safe_plan_feedback(err.code, detail=err.feedback)
    assert SECRET_CELL not in feedback and len(feedback.encode("utf-8")) <= 160


@pytest.mark.parametrize(("failure", "expected"), [
    ("missing", "[missing_field] at result.fields[0].source_field"),
    ("length", "[output_truncated] at $"),
    ("stop", "[invalid_json] at $"),
])
def test_schema_error_retries_in_live_graph(harness, failure, expected):
    create, _, calls, _ = harness

    def respond(body, data):
        plan = _dsl_plan()
        if len(calls) == 1:
            if failure == "missing":
                del plan["result"]["fields"][0]["source_field"]
                content = json.dumps(plan)
                finish_reason = "stop"
            else:
                content = '{"route":"dsl","steps":['
                finish_reason = failure
        else:
            assert data["retry_index"] == 1
            assert expected in data["retry_feedback"]
            content, finish_reason = json.dumps(plan), "stop"
        return httpx.Response(200, json={
            "choices": [{"finish_reason": finish_reason, "message": {"content": content}}],
            "usage": {"prompt_tokens": 321, "completion_tokens": 79},
        })

    with TestClient(create(None, raw_handler=respond)) as client:
        _, headers = _upload_custom(client)
        run = _ok(_submit(client, headers, "Sum the amount.", ["custom_sales"]), 202)
        _assert_published(client, headers, run["run_id"], "verified_dsl")
    assert len(calls) == 2


def test_clarification_interrupt_resumes_with_selected_option(harness):
    create, store, calls, _ = harness
    options = [{"id": "total", "label": "Total", "impact": "Use the sum of observed amounts."}]

    def plan(_body, data):
        if len(calls) == 1:
            return {
                "route": "decision", "decision": {"status": "clarification", "reason_code": "ambiguous_metric"},
                "detail_ids": ["metric"], "clarification_options": options,
            }
        assert data["turn_context"]["confirmed_clarifications"] == {"metric": "total"}
        return _dsl_plan()

    with TestClient(create(plan)) as client:
        session, headers = _upload_custom(client)
        run = _ok(_submit(client, headers, "Which is best?", ["custom_sales"]), 202)
        events = _events(client, run["run_id"], headers)
        assert events[-1]["status"] == "PAUSED"
        prompt, = [event["payload"] for event in events if event["event_type"] == "clarification"]
        assert prompt["options"] == options
        resumed = _ok(client.post(f"/api/threads/{session['thread_id']}/resume", headers=headers, json={
            "interrupt_id": prompt["interrupt_id"], "selected_option": "total",
        }), 202)
        _assert_published(client, headers, resumed["run_id"], "verified_dsl")
    assert len(calls) == 2
    _assert_usage(store, resumed["run_id"], ["PLAN"])


@pytest.mark.parametrize("invalid_draft", [
    {"dataset_id": "other_dataset", "column_ids": ["c01"]},
    {"dataset_id": "custom_sales", "column_ids": ["c99"]},
    {"dataset_id": "custom_sales", "column_ids": []},
])
def test_live_table_overview_is_grounded_and_publishes_no_analysis(harness, invalid_draft):
    create, store, calls, _ = harness

    def plan(body, data):
        assert "table_overview" in body["messages"][0]["content"]
        assert {column["label"] for column in data["available_columns"]} == {"customer_name", "amount"}
        selected = invalid_draft if len(calls) == 1 else {"dataset_id": "custom_sales", "column_ids": ["c01", "c02"]}
        return {"route": "table_overview", **selected}

    with TestClient(create(plan)) as client:
        _, headers = _upload_custom(client)
        run = _ok(_submit(client, headers, "这张表能帮我看出什么？", ["custom_sales"]), 202)
        events = _events(client, run["run_id"], headers)
        exits = [event for event in events if event["event_type"] == "exit"]
        assert [event["state"] for event in exits] == ["PROFILE", "PLAN", "PLAN"]
        assert exits[1]["payload"]["reason_code"] in {"COLUMN_MISMATCH", "SCHEMA_INVALID"}
        terminal = events[-1]
        assert terminal["status"] == "SUCCEEDED" and terminal["payload"]["outcome_kind"] == "guidance"
        detail = _ok(client.get(f"/api/runs/{run['run_id']}", headers=headers))
        assert terminal["payload"]["guidance"] == detail["guidance"]
        assert all(text in detail["guidance"] for text in ("2 行", "customer_name", "amount", "分布"))
        assert SECRET_CELL not in detail["guidance"]
        assert detail["manifest"] is detail["answer"] is detail["verification_level"] is None
        assert detail["artifacts"] == []
    _assert_usage(store, run["run_id"], ["PLAN", "PLAN"])


def test_live_clarification_asks_for_metric_and_time_with_no_column_ids(harness):
    create, _, _, _ = harness

    def plan(_body, _data):
        return {
            "route": "decision", "decision": {"status": "clarification", "reason_code": "ambiguous_metric"},
            "detail_ids": ["c02", "c01"],
        }

    with TestClient(create(plan)) as client:
        _, headers = _session(client)
        data = b"order_date,amount\n2025-01-01,12\n2025-02-01,14\n"
        _ok(_upload(client, headers, data, dataset_id="sales"), 201)
        run = _ok(_submit(client, headers, "帮我看看最近表现怎么样", ["sales"]), 202)
        events = _events(client, run["run_id"], headers)
        assert events[-1]["status"] == "PAUSED"
        prompt, = [event["payload"] for event in events if event["event_type"] == "clarification"]
        assert prompt["clarification_fields"] == ["metric", "time_range"]
        assert "哪个指标" in prompt["prompt_text"] and "时间范围" in prompt["prompt_text"]
        assert "c01" not in prompt["prompt_text"] and "c02" not in prompt["prompt_text"]


def test_python_codegen_heals_without_leaking_runtime_cell_values(harness):
    create, store, calls, _ = harness
    buggy = (
        "def run(in_dir, out_dir, context):\n"
        "    with (in_dir / 'custom_sales.csv').open(encoding='utf-8') as source:\n"
        "        source.readline()\n"
        "        raise ValueError(source.readline())\n"
    )

    def respond(body, data):
        if body["model"] == "test-plan":
            assert data["python_approval_id"].startswith("approval_run_")
            return _python_intent(data["python_approval_id"])
        assert body["model"] == "test-code"
        assert data["intent"]["result"]["fields"][0]["field"] == "spread"
        if len(calls) == 2:
            return {"python": buggy}
        assert data["previous_python"] == buggy
        assert data["error_code"] == "TYPE_ERROR"
        assert data["diagnostic"]
        return {"python": PYTHON_CODE}

    with TestClient(create(respond)) as client:
        _, headers = _upload_custom(client)
        run = _ok(_submit(client, headers, "Compute the range of amount via Python.", ["custom_sales"],
                          authorize_python=True), 202)
        detail = _assert_published(client, headers, run["run_id"], "sandbox_audited")
        assert detail["manifest"]["metrics"][0]["canonical_value"] == "18"
    assert len(calls) == 3
    _assert_usage(store, run["run_id"], ["PLAN", "CODEGEN", "SELF_HEAL"])


def test_live_health_is_public_and_http_client_closes(harness, caplog):
    create, _, calls, clients = harness
    with TestClient(create(lambda *_: pytest.fail("Health must not call the model"))) as client:
        response = client.get("/api/health")
        llm = _ok(response)["llm"]
        assert llm["mode"] == "live_llm"
        assert llm["model"] == "test-plan"
        assert llm["codegen_model"] == "test-code"
        assert llm["has_api_key"] is True
        assert "api_key" not in llm
        assert API_KEY not in response.text
    llm_client, = clients
    assert llm_client._client.is_closed
    assert calls == []
    assert API_KEY not in caplog.text


def test_explicitly_disabled_environment_keeps_offline_providers(harness, monkeypatch):
    create, _, calls, clients = harness
    monkeypatch.setenv("AGENT_LLM_ENABLED", "false")
    app = create(lambda *_: pytest.fail("Offline app must not call the model"), llm_settings=None)
    with TestClient(app) as client:
        assert _ok(client.get("/api/health"))["llm"]["mode"] == "offline_demo"
        assert isinstance(app.state.runtime.planner, InteractiveDemoPlanner)
    assert calls == clients == []


def test_compat_fallback_enforces_daily_budget_and_deadline(harness):
    create, store, calls, _ = harness

    # H1a: daily_max_calls=1 blocks second POST on HTTP 400 compat fallback
    def compat_400(body, _data):
        if "thinking" in body:
            return httpx.Response(400, json={"error": {"message": "unknown field: thinking"}})
        return httpx.Response(200, json={
            "choices": [{"message": {"content": json.dumps(_dsl_plan())}}],
            "usage": {"prompt_tokens": 200, "completion_tokens": 60},
        })

    one_call_settings = LlmSettings(
        enabled=True,
        api_key=API_KEY,
        model="deepseek-flash",
        narrate=False,
        daily_max_calls=1,
    )
    with TestClient(create(None, llm_settings=one_call_settings, raw_handler=compat_400)) as client:
        _, headers = _upload_custom(client)
        run = _ok(_submit(client, headers, "Sum the amount.", ["custom_sales"]), 202)
        terminal = _events(client, run["run_id"], headers)[-1]
        assert terminal["status"] == "FAILED"
        assert terminal["payload"]["reason_code"] == "BUDGET_EXHAUSTED"
    assert len(calls) == 1
    assert len(store.get_run_model_usage(run["run_id"])["rows"]) == 1

    # H1b: delayed HTTP 400 past timeout never dispatches a second POST after unblocking
    calls.clear()
    release = Event()
    entered = Event()

    def delayed_400(body, _data):
        entered.set()
        release.wait(timeout=5.0)
        return httpx.Response(400, json={"error": {"message": "unknown field: thinking"}})

    fast_timeout_settings = LlmSettings(
        enabled=True,
        api_key=API_KEY,
        model="deepseek-flash",
        narrate=False,
        timeout_sec=0.2,
        daily_max_calls=10,
    )
    with TestClient(create(None, llm_settings=fast_timeout_settings, raw_handler=delayed_400)) as client:
        _, headers = _upload_custom(client)
        run = _ok(_submit(client, headers, "Sum the amount.", ["custom_sales"]), 202)
        assert entered.wait(timeout=3.0)
        terminal = _events(client, run["run_id"], headers)[-1]
        assert terminal["status"] == "FAILED"
        release.set()
    assert len(calls) == 1


def test_budget_precheck_counts_full_serialized_prompt_messages(harness):
    create, _, calls, _ = harness
    # The same wide schema overruns an explicitly configured 6,000-token live budget.
    wide_cols = [f"very_long_business_metric_column_name_{i:02d}" for i in range(45)]
    wide_csv = (",".join(wide_cols) + "\n" + ",".join("1" for _ in wide_cols) + "\n").encode()
    settings = LlmSettings(
        enabled=True, api_key=API_KEY, model="deepseek-flash", narrate=False, max_input_tokens=MAX_CALL_INPUT_TOKENS,
    )

    with TestClient(create(
        lambda *_: pytest.fail("Oversized prompt must be blocked before HTTP"), llm_settings=settings,
    )) as client:
        _, headers = _session(client)
        _ok(_upload(client, headers, wide_csv, dataset_id="wide_sales", filename="wide_sales.csv"), 201)
        run = _ok(_submit(client, headers, "Sum column 1.", ["wide_sales"]), 202)
        terminal = _events(client, run["run_id"], headers)[-1]
        assert terminal["status"] == "FAILED"
        assert terminal["payload"]["reason_code"] == "BUDGET_EXHAUSTED"
    assert calls == []


def test_multi_field_clarification_omits_single_select_options_and_resumes(harness):
    create, _, calls, _ = harness

    def plan(_body, data):
        if len(calls) == 1:
            return {
                "route": "decision",
                "decision": {"status": "clarification", "reason_code": "ambiguous_metric"},
                "detail_ids": ["metric_a", "metric_b"],
                "clarification_options": [{"id": "opt1", "label": "Single", "impact": "Invalid for 2 fields"}],
            }
        assert data["turn_context"]["confirmed_clarifications"] == {"metric_a": "gross", "metric_b": "net"}
        return _dsl_plan()

    with TestClient(create(plan)) as client:
        session, headers = _upload_custom(client)
        run = _ok(_submit(client, headers, "Which is best?", ["custom_sales"]), 202)
        events = _events(client, run["run_id"], headers)
        assert events[-1]["status"] == "PAUSED"
        prompt, = [e["payload"] for e in events if e["event_type"] == "clarification"]
        assert prompt["clarification_fields"] == ["metric_a", "metric_b"]
        assert prompt["options"] == []
        resumed = _ok(client.post(f"/api/threads/{session['thread_id']}/resume", headers=headers, json={
            "interrupt_id": prompt["interrupt_id"],
            "clarifications": {"metric_a": "gross", "metric_b": "net"},
        }), 202)
        _assert_published(client, headers, resumed["run_id"], "verified_dsl")


def test_stale_timed_out_plan_cannot_overwrite_new_run_clarification_options():
    # M7: Late response from run_old must not overwrite run_new's options for identical (question, fields)
    settings = LlmSettings(
        enabled=True,
        base_url="http://127.0.0.1:11434/v1",
        model="local-plan",
        narrate=False,
    )
    old_entered = Event()
    release_old = Event()

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode())
        data = json.loads(body["messages"][1]["content"])
        ds_id = data["datasets"][0]["id"]
        if ds_id == "ds_old":
            old_entered.set()
            release_old.wait(timeout=5.0)
            opts = [{"id": "old_opt", "label": "Old", "impact": "Stale"}]
        else:
            opts = [{"id": "new_opt", "label": "New", "impact": "Fresh"}]
        return httpx.Response(200, json={
            "choices": [{"message": {"content": json.dumps({
                "route": "decision",
                "decision": {"status": "clarification", "reason_code": "ambiguous_metric"},
                "detail_ids": ["metric"],
                "clarification_options": opts,
            })}}],
        })

    def make_plan_in(run_id: str, ds_id: str) -> PlanIn:
        return PlanIn(
            ctx=Context(
                run_id=run_id,
                datasets=[Dataset(id=ds_id, sha256="a" * 64, sheet=None, parser_profile_id="csv_utf8_v1")],
                policy_id="m1",
                remaining_ms=10_000,
                plan_retry_count=0,
                heal_count=0,
            ),
            question="Which metric?",
            catalog_id="cat",
            available_columns=[
                Column(id="c01", label="amount", kind="decimal", dataset_id=ds_id, nullable=False, null_count=0, parse_errors=0),
            ],
        )

    with OpenAICompatibleClient(settings, transport=httpx.MockTransport(handler)) as client:
        planner = OpenAICompatiblePlanner(client, settings)
        t_old = Thread(target=planner.propose_plan, args=(make_plan_in("run_old", "ds_old"),))
        t_old.start()
        assert old_entered.wait(timeout=3.0)
        planner.propose_plan(make_plan_in("run_new", "ds_new"))
        release_old.set()
        t_old.join(timeout=3.0)
        new_opts = planner.clarification_options("Which metric?", ["metric"], run_id="run_new")
        old_opts = planner.clarification_options("Which metric?", ["metric"], run_id="run_old")
    assert [o.id for o in new_opts] == ["new_opt"]
    assert [o.id for o in old_opts] == ["old_opt"]


def test_codegen_malformed_json_enters_self_heal_instead_of_provider_error(harness):
    # M8: Malformed JSON in CODEGEN maps to SCHEMA_INVALID -> SELF_HEAL
    create, store, calls, _ = harness

    def raw_respond(body, data):
        if body["model"] == "test-plan":
            return httpx.Response(200, json={
                "choices": [{"message": {"content": json.dumps(_python_intent(data["python_approval_id"]))}}],
                "usage": {"prompt_tokens": 321, "completion_tokens": 79},
            })
        if len(calls) == 2:
            return httpx.Response(200, json={
                "choices": [{"message": {"content": "not valid json {broken"}}],
                "usage": {"prompt_tokens": 321, "completion_tokens": 79},
            })
        assert data["error_code"] == "SCHEMA_INVALID"
        return httpx.Response(200, json={
            "choices": [{"message": {"content": json.dumps({"python": PYTHON_CODE})}}],
            "usage": {"prompt_tokens": 321, "completion_tokens": 79},
        })

    with TestClient(create(None, raw_handler=raw_respond)) as client:
        _, headers = _upload_custom(client)
        run = _ok(_submit(client, headers, "Compute the range of amount via Python.", ["custom_sales"],
                          authorize_python=True), 202)
        detail = _assert_published(client, headers, run["run_id"], "sandbox_audited")
        assert detail["manifest"]["metrics"][0]["canonical_value"] == "18"
    assert len(calls) == 3
    _assert_usage(store, run["run_id"], ["PLAN", "CODEGEN", "SELF_HEAL"])


def test_provider_json_object_wrapper_key_is_stripped_for_planner_and_codegen(harness):
    create, store, calls, _ = harness

    def respond(body, data):
        if body["model"] == "test-plan":
            return {"type": "json_object", **_python_intent(data["python_approval_id"])}
        return {"type": "json_object", "python": PYTHON_CODE}

    with TestClient(create(respond)) as client:
        _, headers = _upload_custom(client)
        run = _ok(_submit(client, headers, "Compute the range of amount via Python.", ["custom_sales"],
                          authorize_python=True), 202)
        detail = _assert_published(client, headers, run["run_id"], "sandbox_audited")
        assert detail["manifest"]["metrics"][0]["canonical_value"] == "18"
    assert len(calls) == 2
    _assert_usage(store, run["run_id"], ["PLAN", "CODEGEN"])


def test_two_table_financial_prompt_stays_within_rfc_6000_byte_cap():
    settings = LlmSettings(
        enabled=True,
        base_url="http://127.0.0.1:11434/v1",
        model="local-plan",
        narrate=False,
    )
    ds_nav = Dataset(id="nav_daily", sha256="a" * 64, sheet=None, parser_profile_id="csv_utf8_v1")
    ds_fin = Dataset(
        id="corp_financials", sha256="b" * 64, sheet=None, parser_profile_id="csv_utf8_v1",
        published_at_column="c03",
    )
    nav_cols = [
        Column(id=f"c{i:02d}", label=name, kind="text", dataset_id="nav_daily", nullable=False, null_count=0, parse_errors=0)
        for i, name in enumerate(("date", "asset_id", "company_id", "nav", "benchmark_close", "risk_free_daily", "currency"), 1)
    ]
    nav_cols[0] = nav_cols[0].model_copy(update={
        "kind": "date", "min_date": "2025-01-01", "max_date": "2025-12-31",
    })
    fin_cols = [
        Column(id=f"c{i:02d}", label=name, kind="decimal", dataset_id="corp_financials", nullable=False, null_count=0, parse_errors=0)
        for i, name in enumerate((
            "company_id", "quarter", "published_at", "period_end", "sector", "revenue_cny",
            "net_income_cny", "operating_cashflow_cny", "total_assets_cny", "total_liabilities_cny",
            "equity_cny", "currency",
        ), 1)
    ]
    plan_in = PlanIn(
        ctx=Context(
            run_id="run_two_table",
            datasets=[ds_nav, ds_fin],
            policy_id="m1",
            remaining_ms=60_000,
            plan_retry_count=0,
            heal_count=0,
        ),
        question="Match A01 and A02 daily observations to latest published financials within 30 calendar days.",
        catalog_id="m1",
        available_columns=nav_cols + fin_cols,
    )
    with OpenAICompatibleClient(settings) as client:
        planner = OpenAICompatiblePlanner(client, settings)
        serialized = planner.serialized_request_for_budget(plan_in)
        interactive = planner.serialized_request_for_budget(
            plan_in, turn_context=DynamicTurnContext(session_id="session", thread_id="thread"),
        )
    assert estimate_tokens_upper_bound(serialized) < MAX_CALL_INPUT_TOKENS
    messages = json.loads(serialized)
    data = json.loads(messages[1]["content"])
    assert "python_invariants" not in data
    assert "python_approval_id" not in data
    assert data["datasets"][1]["published_at_column"] == "c03"
    assert len(data["datasets"][0]["columns"]) == 7
    assert len(data["datasets"][1]["columns"]) == 12
    assert "date_range" not in data["datasets"][0]["columns"][0]
    interactive_data = json.loads(json.loads(interactive)[1]["content"])
    assert interactive_data["datasets"][0]["columns"][0]["date_range"] == ["2025-01-01", "2025-12-31"]


def test_l2_06_schema_retry_budget(monkeypatch):
    monkeypatch.syspath_prepend(str(REPO))
    from scripts.live_eval_m3 import BenchmarkSchemaPlanner, extract_task_public_schema

    bench = REPO / "benchmark"
    tasks = json.loads((bench / "tasks.json").read_text(encoding="utf-8"))["tasks"]
    task = next(task for task in tasks if task["id"] == "L2-06")
    schemas = json.loads((bench / "output_schemas.json").read_text(encoding="utf-8"))
    datasets, columns = [], []
    for filename in task["datasets"]:
        dataset_id = Path(filename).stem
        datasets.append(Dataset(id=dataset_id, sha256="f" * 64, sheet=None, parser_profile_id="csv_utf8_v1"))
        profile = profile_csv_path(bench / "data" / filename, dataset_id=dataset_id, profile_id="prof_test")
        columns.extend(Column.model_validate(value) for value in profile["columns"])
    plan_in = PlanIn(
        ctx=Context(run_id="run_check", datasets=datasets, policy_id="m1", remaining_ms=60_000,
                    plan_retry_count=1, heal_count=0),
        question=task["question"], catalog_id="m1",
        available_columns=project_columns_for_plan(columns, task["question"]),
    )
    settings = LlmSettings(enabled=False)
    feedback = "SCHEMA_INVALID: ".ljust(160, "x")
    with OpenAICompatibleClient(settings) as client:
        contract = extract_task_public_schema(schemas, task["id"])
        planner = BenchmarkSchemaPlanner(client, settings, contract)
        legacy = BenchmarkSchemaPlanner(client, settings, contract, feedback_mode="legacy")
        request = planner.serialized_request_for_budget(plan_in, retry_feedback=feedback, retry_index=2)
        before = legacy.serialized_request_for_budget(plan_in, retry_feedback=feedback, retry_index=2)
    assert before == request.replace(feedback, safe_plan_feedback("SCHEMA_INVALID"))
    assert estimate_tokens_upper_bound(request) <= MAX_CALL_INPUT_TOKENS


def test_interactive_unauthorized_python_route_requests_explicit_approval(harness):
    create, _store, calls, _ = harness

    def plan(body, data):
        assert data["python_approval_id"] == "python_approval_required"
        assert "finite_numbers" in data["python_invariants"]
        assert "route=python" in body["messages"][0]["content"]
        return _python_intent(data["python_approval_id"])

    with TestClient(create(plan)) as client:
        _, headers = _upload_custom(client)
        run = _ok(
            _submit(client, headers, "各品类销售额占总销售额的百分比是多少？", ["custom_sales"], authorize_python=False),
            202,
        )
        terminal = _events(client, run["run_id"], headers)[-1]
        assert terminal["status"] == "FAILED"
        detail = _ok(client.get(f"/api/runs/{run['run_id']}", headers=headers))
    assert detail["status"] == "FAILED"
    assert detail["error_code"] == "POLICY_DENIED"
    assert "Python route requires explicit run-bound approval" in (detail.get("error_hint") or "")
    assert len(calls) == 1
