import hashlib
import json

import pytest

from agent_app.dsl.validator import (
    PlanFeedbackDetail, PlanValidationError, validate_decision, validate_plan, validate_python_intent,
)
from agent_app.planner.fixtures import L1FixturePlanner
from agent_app.planner.service import plan_with_retries, safe_plan_feedback
from agent_app.schemas import (
    BoundaryPair, Column, Context, Dataset, PlanIn, PlanOut, ProfileOut, PythonIntent, TerminalDecision,
)


@pytest.fixture
def planning_inputs():
    dataset_id = "ds_orders"
    schema = [
        ("ingest_seq", "integer"), ("order_id", "text"), ("order_date", "date"),
        ("category", "text"), ("region", "text"), ("amount_cny", "decimal"),
        ("is_refunded", "integer"), ("flag", "boolean"), ("untyped", "unknown"),
    ]
    columns = [
        Column(id=f"c{index:02d}", label=label, kind=kind, nullable=False, null_count=0,
               parse_errors=0, dataset_id=dataset_id)
        for index, (label, kind) in enumerate(schema, 1)
    ]
    ctx = Context(
        run_id="run_fixture", datasets=[Dataset(id=dataset_id, sha256="a" * 64, sheet=None,
                                               parser_profile_id="csv_utf8_v1")],
        policy_id="local_m1", remaining_ms=30000, plan_retry_count=0, heal_count=0,
    )
    profile = ProfileOut(profile_id="prof_fixture", row_count=10, columns=columns, issue_codes=[], dataset_id=dataset_id)
    question = "2025 年 11 月未退款明细中, 有金额的记录是多少行? 这些行的平均金额是多少元? 按原始明细行算, 金额空值不进分母。"
    return PlanIn(ctx=ctx, question=question, available_columns=columns, catalog_id="m1"), {dataset_id: profile}


def _dump_plan(plan_in, task_id="L1-02"):
    return L1FixturePlanner(task_id=task_id).propose_plan(plan_in).model_dump()


@pytest.mark.parametrize(
    ("question", "fields", "time_kind", "allowed"),
    [
        pytest.param("帮我看看最近销售额表现怎么样", ["time_range"], "date", True, id="concrete-column"),
        pytest.param("帮我看看最近营收怎么样", ["start_date", "end_date"], "timestamp", True, id="concrete-metric"),
        pytest.param("How has revenue looked recently?", ["date_range"], "date", True, id="english"),
        pytest.param("最近30天销售额", ["time_range"], "date", False, id="explicit-relative-range"),
        pytest.param("最近一个月销售额", ["period"], "date", False, id="explicit-numeral-range"),
        pytest.param("近期2025/11的销售额", ["period"], "date", False, id="explicit-calendar-range"),
        pytest.param("最近销售额", ["time_range"], "text", False, id="no-time-column"),
        pytest.param("销售额怎么样", ["time_range"], "date", False, id="no-time-intent"),
        pytest.param("最近销售额表现怎么样", ["metric", "time_range"], "date", False, id="metric-still-specified"),
    ],
)
def test_validate_time_range_clarification(planning_inputs, question, fields, time_kind, allowed):
    plan_in, profiles = planning_inputs
    profile = profiles["ds_orders"]
    profile.columns[2] = profile.columns[2].model_copy(update={"kind": time_kind})
    profile.columns[5] = profile.columns[5].model_copy(update={"label": "销售额"})
    decision = TerminalDecision(
        route="decision", decision=BoundaryPair(status="clarification", reason_code="ambiguous_metric"),
        detail_ids=fields,
    )

    if allowed:
        answer = validate_decision(decision, ctx=plan_in.ctx, profiles=profiles, question=question)
        assert answer.details.clarification_fields == fields
    else:
        with pytest.raises(PlanValidationError) as error:
            validate_decision(decision, ctx=plan_in.ctx, profiles=profiles, question=question)
        assert error.value.code == "POLICY_DENIED"
        if fields == ["metric", "time_range"]:
            assert error.value.feedback == PlanFeedbackDetail(
                reason="clarify_time_only",
                location="detail_ids",
                fix_hint='Metric is clear; use detail_ids ["time_range"] only.',
            )


@pytest.mark.parametrize(
    ("question", "allowed"),
    [
        ("我要整张表的数据图", True),
        ("画个图看看", True),
        ("做个趋势图", True),
        ("帮我分析一下数据", True),
        ("看看各地区情况", True),
        ("chart", True),
        ("plot", True),
        ("graph", True),
        ("analyze", True),
        ("统计订单总行数", False),
        ("按订单总行数，哪个地区最好？", False),
        ("Which order is best by AMOUNT_CNY?", False),
        ("我需要整张表的销售额的图", False),
        ("Plot AMOUNT_CNY", False),
    ],
)
def test_validate_metric_clarification_for_chart_or_analysis(planning_inputs, question, allowed):
    plan_in, profiles = planning_inputs
    decision = TerminalDecision(
        route="decision", decision=BoundaryPair(status="clarification", reason_code="ambiguous_metric"),
        detail_ids=["metric"],
    )

    if allowed:
        answer = validate_decision(decision, ctx=plan_in.ctx, profiles=profiles, question=question)
        assert answer.details.clarification_fields == ["metric"]
    else:
        with pytest.raises(PlanValidationError) as error:
            validate_decision(decision, ctx=plan_in.ctx, profiles=profiles, question=question)
        assert error.value.code == "POLICY_DENIED"


@pytest.mark.parametrize(
    ("path", "replacement", "code"),
    [
        pytest.param(("steps", 0, "options", "filters", 0, "column_id"), "c99", "COLUMN_MISMATCH", id="unknown-filter-column"),
        pytest.param(("steps", 0, "inputs", 0), "s2", "SCHEMA_INVALID", id="dependency-cycle"),
        pytest.param(("steps", 0, "inputs", 0), "ds_other", "POLICY_DENIED", id="unauthorized-input"),
        pytest.param(("steps", 0, "id"), "ds_orders", "SCHEMA_INVALID", id="dataset-step-id-collision"),
        pytest.param(("steps", 1, "id"), "s1", "SCHEMA_INVALID", id="duplicate-step-id"),
        pytest.param(("steps", 1, "options", "aggregations", 1, "column"), "c04", "TYPE_ERROR", id="sum-text"),
        pytest.param(("steps", 1, "options", "aggregations", 1, "column"), "c99", "COLUMN_MISMATCH", id="unknown-aggregate-column"),
        pytest.param(("steps", 1, "options", "aggregations", 0, "filters"), [
            {"column_id": "c99", "operator": "is_null", "value": None},
        ], "COLUMN_MISMATCH", id="unknown-local-filter-column"),
        pytest.param(("steps", 0, "options", "filters", 0, "value"), "2025-02-29", "TYPE_ERROR", id="invalid-date"),
        pytest.param(("steps", 0, "options", "filters", 2, "value"), False, "TYPE_ERROR", id="boolean-is-not-an-integer"),
        pytest.param(("steps", 0, "options", "filters", 0), {
            "column_id": "c08", "operator": "lt", "value": True,
        }, "TYPE_ERROR", id="boolean-order"),
        pytest.param(("steps", 0, "options", "filters", 0), {
            "column_id": "c09", "operator": "lt", "value": "x",
        }, "TYPE_ERROR", id="unknown-order"),
        pytest.param(("steps", 0, "options", "filters", 0), {
            "column_id": "c07", "operator": "in", "value": [0, "1"],
        }, "TYPE_ERROR", id="mixed-in-list"),
        pytest.param(("steps", 2, "options", "order_by", 0, "column_id"), "c07", "COLUMN_MISMATCH", id="unavailable-sort-column"),
        pytest.param(("steps", 0, "columns"), ["c99"], "COLUMN_MISMATCH", id="filter-columns"),
        pytest.param(("steps", 1, "columns"), ["c99"], "COLUMN_MISMATCH", id="aggregate-columns"),
        pytest.param(("steps", 2, "columns"), ["c99"], "COLUMN_MISMATCH", id="sort-columns"),
        pytest.param(("steps", 1, "options", "group_by"), ["c99"], "COLUMN_MISMATCH", id="unknown-group-column"),
        pytest.param(("result", "source"), "ds_orders", "SCHEMA_INVALID", id="result-must-reference-step"),
        pytest.param(("result", "fields", 1, "field"), "category", "COLUMN_MISMATCH", id="duplicate-result-field"),
        pytest.param(("result", "fields", 1, "source_field"), "c99", "COLUMN_MISMATCH", id="unknown-result-source-field"),
        pytest.param(("result", "fields", 1, "type"), "boolean", "TYPE_ERROR", id="incompatible-result-field-type"),
        pytest.param(("result", "key_columns"), [], "SCHEMA_INVALID", id="table-needs-key"),
        pytest.param(("result", "fields"), [], "SCHEMA_INVALID", id="required-fields"),
    ],
)
def test_plan_semantic_rejection(planning_inputs, path, replacement, code):
    plan_in, profiles = planning_inputs
    payload = _dump_plan(plan_in)
    target = payload
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = replacement

    with pytest.raises(PlanValidationError) as error:
        validate_plan(PlanOut.model_validate(payload), ctx=plan_in.ctx, profiles=profiles)

    assert error.value.code == code
    assert error.value.feedback is None
    if code == "COLUMN_MISMATCH":
        assert safe_plan_feedback(code, detail=error.value.feedback) == (
            "COLUMN_MISMATCH: Plan references columns outside the input schema"
        )


@pytest.mark.parametrize(("columns", "code"), [([], "SCHEMA_INVALID"), (["c99"], "COLUMN_MISMATCH")])
def test_select_columns(planning_inputs, columns, code):
    plan_in, profiles = planning_inputs
    payload = _dump_plan(plan_in)
    payload["steps"][1].update(op="select", columns=columns, options={})
    with pytest.raises(PlanValidationError) as error:
        validate_plan(PlanOut.model_validate(payload), ctx=plan_in.ctx, profiles=profiles)
    assert error.value.code == code
    assert error.value.feedback is None
    if code == "COLUMN_MISMATCH":
        assert safe_plan_feedback(code, detail=error.value.feedback) == (
            "COLUMN_MISMATCH: Plan references columns outside the input schema"
        )


@pytest.mark.parametrize("collision", ["secret_col", "c04"], ids=["earlier-aggregation", "group-by"])
def test_duplicate_aggregate_feedback_and_retry(planning_inputs, collision):
    plan_in, profiles = planning_inputs
    payload = _dump_plan(plan_in)
    aggregations = payload["steps"][1]["options"]["aggregations"]
    if collision == "secret_col":
        aggregations[0]["output"] = collision
    aggregations[1]["output"] = collision
    invalid = PlanOut.model_validate(payload)
    valid = PlanOut.model_validate(_dump_plan(plan_in))
    expected = PlanFeedbackDetail(
        reason="duplicate_aggregate_output",
        location="steps[1].options.aggregations[1].output",
        fix_hint="Give this aggregation a unique output name that does not collide with "
        "group_by or earlier aggregations in the same step.",
    )
    with pytest.raises(PlanValidationError, match="Aggregate output columns must be unique") as error:
        validate_plan(invalid, ctx=plan_in.ctx, profiles=profiles)
    assert error.value.code == "COLUMN_MISMATCH"
    assert error.value.feedback == expected

    class InvalidOnce:
        def propose_plan(self, current, *, retry_feedback, retry_index):
            if retry_index == 0:
                assert retry_feedback is None
                return invalid
            assert retry_index == current.ctx.plan_retry_count == 1
            assert retry_feedback == f"COLUMN_MISMATCH: [{expected.reason}] at {expected.location}. {expected.fix_hint}"
            assert collision not in retry_feedback
            return valid

    planner = InvalidOnce()
    outcome = plan_with_retries(planner, plan_in, profiles=profiles)
    assert outcome.plan_retry_count == 1
    assert outcome.retry_errors == (safe_plan_feedback("COLUMN_MISMATCH", detail=expected),)
    with pytest.raises(PlanValidationError) as exhausted:
        plan_with_retries(planner, plan_in, profiles=profiles, max_retries=0)
    assert exhausted.value.feedback == expected


@pytest.mark.parametrize("route", ["dsl", "python"])
@pytest.mark.parametrize(
    ("bad_key", "bad_order", "reason", "location", "fix_hint"),
    [
        (False, True, "result_order_by_unknown_field", "result.order_by[0].column_id",
         "Reference an output field name declared in result.fields (not a raw input column ID or dropped step column)."),
        (True, False, "result_key_columns_unknown_field", "result.key_columns[1]",
         "Reference output field names declared in result.fields (not raw input column IDs or dropped step columns)."),
        (True, True, "result_keys_and_order_unknown_field", "result.key_columns, result.order_by",
         "Ensure every entry in result.key_columns and result.order_by matches a field name declared in result.fields."),
    ],
)
def test_result_field_reference_feedback(planning_inputs, route, bad_key, bad_order, reason, location, fix_hint):
    plan_in, profiles = planning_inputs
    payload = _dump_plan(plan_in)
    result = payload["result"]
    if bad_order:
        result["order_by"] = [{"column_id": "c99", "direction": "asc"}, *result["order_by"]]
    if bad_key:
        result["key_columns"].extend(["secret_col", "c99"])

    with pytest.raises(PlanValidationError, match="Result keys and order must refer to output field names") as error:
        if route == "dsl":
            validate_plan(PlanOut.model_validate(payload), ctx=plan_in.ctx, profiles=profiles)
        else:
            intent = PythonIntent(
                route="python", goal="Compute category totals", outside_dsl_reason="custom_statistic",
                approval_id="review_approved", result=result, invariants=["finite_numbers"],
                basis_card={
                    "filters": [], "deduplication": None, "alignment": None, "denominator": None,
                    "annualization_k": None, "warning_codes": [],
                },
            )
            validate_python_intent(
                intent, ctx=plan_in.ctx, profiles=profiles,
                authorized_python_approvals=frozenset({"review_approved"}),
            )
    assert error.value.code == "COLUMN_MISMATCH"
    assert error.value.feedback == PlanFeedbackDetail(reason=reason, location=location, fix_hint=fix_hint)
    feedback = safe_plan_feedback(error.value.code, detail=error.value.feedback)
    assert feedback == f"COLUMN_MISMATCH: [{reason}] at {location}. {fix_hint}"
    assert len(feedback) <= 256
    assert "c99" not in feedback and "secret_col" not in feedback


@pytest.mark.parametrize(
    ("op", "options"),
    [
        ("clean", {"cleaning": {"clean_rule": "flag_iqr", "action": "mark"}}),
        ("metric", {"metrics": [{"output": "total", "name": "sum", "fields": ["c06"], "auxiliary_outputs": []}]}),
    ],
)
def test_operations_outside_audited_allowlist_are_denied(planning_inputs, op, options):
    plan_in, profiles = planning_inputs
    payload = _dump_plan(plan_in)
    payload["steps"][0].update(op=op, options=options)
    with pytest.raises(PlanValidationError) as error:
        validate_plan(PlanOut.model_validate(payload), ctx=plan_in.ctx, profiles=profiles)
    assert error.value.code == "POLICY_DENIED"


@pytest.mark.parametrize(
    ("updates", "code"),
    [({"y": "c04"}, "TYPE_ERROR"), ({"y": "c99"}, "COLUMN_MISMATCH"),
     ({"x": "refunded_rows"}, "SCHEMA_INVALID"),
     ({"kind": "line"}, "POLICY_DENIED"), ({"step_id": "s2"}, "SCHEMA_INVALID")],
)
def test_chart_semantics(planning_inputs, updates, code):
    plan_in, profiles = planning_inputs
    payload = _dump_plan(plan_in, "L1-03")
    payload["result"]["chart"].update(updates)
    with pytest.raises(PlanValidationError) as error:
        validate_plan(PlanOut.model_validate(payload), ctx=plan_in.ctx, profiles=profiles)
    assert error.value.code == code


def test_chart_axes_must_be_mapped(planning_inputs):
    plan_in, profiles = planning_inputs
    payload = _dump_plan(plan_in, "L1-03")
    payload["result"]["fields"].pop(1)
    payload["result"]["order_by"].pop(0)
    with pytest.raises(PlanValidationError) as error:
        validate_plan(PlanOut.model_validate(payload), ctx=plan_in.ctx, profiles=profiles)
    assert error.value.code == "COLUMN_MISMATCH"


def test_chart_axes_cannot_map_to_two_output_fields(planning_inputs):
    plan_in, profiles = planning_inputs
    payload = _dump_plan(plan_in, "L1-03")
    fields = payload["result"]["fields"]
    fields.append({**fields[0], "field": "alias"})
    with pytest.raises(PlanValidationError) as error:
        validate_plan(PlanOut.model_validate(payload), ctx=plan_in.ctx, profiles=profiles)
    assert error.value.code == "COLUMN_MISMATCH"


@pytest.mark.parametrize("index_field", ["key_columns", "order_by"])
def test_chart_index_fields_must_be_plotted(planning_inputs, index_field):
    plan_in, profiles = planning_inputs
    payload = _dump_plan(plan_in, "L1-03")
    options = payload["steps"][1]["options"]
    options["aggregations"].append({**options["aggregations"][0], "output": "unplotted_rows"})
    fields = payload["result"]["fields"]
    fields.append({**fields[1], "field": "unplotted_rows", "source_field": "unplotted_rows"})
    payload["result"][index_field] = (
        ["unplotted_rows"] if index_field == "key_columns" else [{"column_id": "unplotted_rows", "direction": "asc"}]
    )
    with pytest.raises(PlanValidationError) as error:
        validate_plan(PlanOut.model_validate(payload), ctx=plan_in.ctx, profiles=profiles)
    assert error.value.code == "COLUMN_MISMATCH"


def test_nonnumeric_scalar_fields_cannot_declare_units(planning_inputs):
    plan_in, profiles = planning_inputs
    payload = _dump_plan(plan_in)
    payload["result"].update(kind="scalar", fields=payload["result"]["fields"][:1], key_columns=[], order_by=[])
    payload["result"]["fields"][0]["unit"] = "category"
    with pytest.raises(PlanValidationError) as error:
        validate_plan(PlanOut.model_validate(payload), ctx=plan_in.ctx, profiles=profiles)
    assert error.value.code == "TYPE_ERROR"


@pytest.mark.parametrize("grouped", [False, True], ids=["select-from-dataset", "grouped-aggregate"])
def test_scalar_result_rejects_sources_that_can_produce_multiple_rows(planning_inputs, grouped):
    plan_in, profiles = planning_inputs
    payload = _dump_plan(plan_in, "L1-01")
    step = payload["steps"][1]
    if grouped:
        step["options"]["group_by"] = ["c05"]
    else:
        step.update(op="select", columns=["c01"], options={})
        payload["result"]["fields"][0]["source_field"] = "c01"

    with pytest.raises(PlanValidationError, match="Scalar output requires a whole-table aggregate or metric without group_by") as error:
        validate_plan(PlanOut.model_validate(payload), ctx=plan_in.ctx, profiles=profiles)
    assert error.value.code == "SCHEMA_INVALID"


def test_scalar_result_allows_select_and_sort_after_whole_table_aggregate(planning_inputs):
    plan_in, profiles = planning_inputs
    payload = _dump_plan(plan_in, "L1-01")
    payload["steps"].extend([
        {"id": "s3", "op": "select", "inputs": ["s2"], "columns": ["row_count"], "options": {}},
        {"id": "s4", "op": "sort", "inputs": ["s3"], "columns": [],
         "options": {"order_by": [{"column_id": "row_count", "direction": "asc"}]}},
    ])
    payload["result"]["source"] = "s4"

    validated = validate_plan(PlanOut.model_validate(payload), ctx=plan_in.ctx, profiles=profiles)
    assert validated.step_schemas["s4"] == {"row_count": "integer"}


def test_profile_keys_and_dataset_id_must_be_authorized(planning_inputs):
    plan_in, profiles = planning_inputs
    plan = L1FixturePlanner().propose_plan(plan_in)
    profile = profiles["ds_orders"]
    with pytest.raises(PlanValidationError) as error:
        validate_plan(plan, ctx=plan_in.ctx, profiles={**profiles, "ds_other": profile})
    assert error.value.code == "POLICY_DENIED"


def test_plan_digest_basis_and_step_schema(planning_inputs):
    plan_in, profiles = planning_inputs
    payload = _dump_plan(plan_in, "L1-06")
    local_filter = {"column_id": "c05", "operator": "eq", "value": "华东"}
    payload["steps"][1]["options"]["aggregations"][1]["filters"] = [local_filter]
    plan = PlanOut.model_validate(payload)
    validated = validate_plan(plan, ctx=plan_in.ctx, profiles=profiles)

    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    assert validated.plan_sha256 == hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    assert validated.used_dataset_ids == ("ds_orders",)
    assert validated.step_schemas["s2"] == {"row_count": "integer", "average_amount_cny": "decimal"}
    basis = validated.basis_card.model_dump()
    assert basis["step_id"] == "s2"
    assert basis["filters"] == payload["steps"][0]["options"]["filters"]
    assert basis["per_item_filters"] == [{"output": "average_amount_cny", "filters": [local_filter]}]
    assert basis["denominator"] == "valid_non_null_rows"
    assert basis["deduplication"] is basis["alignment"] is basis["annualization_k"] is None
    assert basis["warning_codes"] == []


def test_basis_card_uses_reachable_steps_in_execution_order(planning_inputs):
    plan_in, profiles = planning_inputs
    payload = _dump_plan(plan_in, "L1-01")
    initial, result = payload["steps"]
    active_filter = {"column_id": "c04", "operator": "eq", "value": "文具"}
    dead_filter = {**active_filter, "value": "家具"}
    payload["steps"] = [
        {**initial, "id": "dead_filter", "options": {"filters": [dead_filter] * 12}},
        initial,
        {**initial, "id": "active", "inputs": ["s1"], "options": {"filters": [active_filter]}},
        {**result, "inputs": ["active"]},
        {**result, "id": "dead_mean", "inputs": ["dead_filter"], "options": {"group_by": [], "aggregations": [
            {"reducer": "mean", "output": "average", "column": "c06", "count_mode": None,
             "quantile": None, "filters": [dead_filter]},
        ]}},
    ]

    basis = validate_plan(PlanOut.model_validate(payload), ctx=plan_in.ctx, profiles=profiles).basis_card.model_dump()
    assert basis["filters"] == [*initial["options"]["filters"], active_filter]
    assert "per_item_filters" not in basis
    assert basis["denominator"] is None


@pytest.mark.parametrize("per_item", [False, True], ids=["top-level", "per-item"])
def test_basis_card_rejects_more_than_twelve_reachable_filters(planning_inputs, per_item):
    plan_in, profiles = planning_inputs
    payload = _dump_plan(plan_in, "L1-01")
    initial, result = payload["steps"]
    predicate = {"column_id": "c07", "operator": "eq", "value": 0}
    if per_item:
        count = result["options"]["aggregations"][0]
        result["options"]["aggregations"] = [
            {**count, "output": f"count_{index}", "filters": [predicate]} for index in range(12)
        ]
        payload["steps"].append({**result, "id": "s3", "inputs": ["s2"], "options": {
            "group_by": [], "aggregations": [
                {**count, "filters": [{**predicate, "column_id": "count_0"}]},
            ],
        }})
        payload["result"]["source"] = "s3"
    else:
        initial["options"]["filters"] = [predicate] * 12
        payload["steps"].insert(1, {**initial, "id": "extra", "inputs": ["s1"],
                                    "options": {"filters": [predicate]}})
        result["inputs"] = ["extra"]

    with pytest.raises(PlanValidationError, match="Reachable filters exceed BasisCard limit of 12") as error:
        validate_plan(PlanOut.model_validate(payload), ctx=plan_in.ctx, profiles=profiles)
    assert error.value.code == "SCHEMA_INVALID"


@pytest.mark.parametrize("faults", [set(), {"L1-06"}])
def test_planning_succeeds_with_zero_or_one_retry(planning_inputs, faults):
    plan_in, profiles = planning_inputs
    outcome = plan_with_retries(L1FixturePlanner(fault_task_ids=faults), plan_in, profiles=profiles)
    assert outcome.plan_retry_count == len(faults)
    assert len(outcome.retry_errors) == len(faults)
    assert all(error.startswith("COLUMN_MISMATCH: ") and "c99" not in error for error in outcome.retry_errors)
    assert outcome.validated.plan.steps[0].options.filters[0].column_id == "c03"


def test_planning_exhausts_two_retries(planning_inputs):
    plan_in, profiles = planning_inputs
    with pytest.raises(PlanValidationError) as error:
        plan_with_retries(L1FixturePlanner(always_invalid_task_ids={"L1-06"}), plan_in, profiles=profiles)
    assert error.value.code == "COLUMN_MISMATCH"
    assert error.value.plan_retry_count == 2


@pytest.mark.parametrize("failure", ["schema", "provider"])
def test_provider_errors_have_sanitized_retry_feedback(planning_inputs, failure):
    plan_in, profiles = planning_inputs

    class MalformedOnce:
        def propose_plan(self, plan_in, *, retry_feedback, retry_index):
            if retry_index == 0:
                if failure == "provider":
                    raise RuntimeError('failure at "/private/dataset.csv"\nwith control characters')
                return PlanOut.model_validate({"steps": "sensitive raw input"})
            assert retry_feedback == "SCHEMA_INVALID: Plan failed schema validation"
            return L1FixturePlanner().propose_plan(plan_in)

    outcome = plan_with_retries(MalformedOnce(), plan_in, profiles=profiles)
    assert outcome.plan_retry_count == 1
    assert outcome.retry_errors == ("SCHEMA_INVALID: Plan failed schema validation",)


@pytest.mark.parametrize(("starting_count", "expected_indices"), [(1, [1, 2]), (2, [2])])
def test_planning_respects_consumed_retries(planning_inputs, starting_count, expected_indices):
    plan_in, profiles = planning_inputs
    plan_in.ctx.plan_retry_count = starting_count
    attempts = []

    class AlwaysInvalid:
        def propose_plan(self, current, *, retry_feedback, retry_index):
            attempts.append((current.ctx.plan_retry_count, retry_index))
            return L1FixturePlanner(always_invalid_task_ids={"L1-06"}).propose_plan(current)

    with pytest.raises(PlanValidationError) as error:
        plan_with_retries(AlwaysInvalid(), plan_in, profiles=profiles)
    assert error.value.code == "COLUMN_MISMATCH"
    assert error.value.plan_retry_count == 2
    assert attempts == [(index, index) for index in expected_indices]
    assert plan_in.ctx.plan_retry_count == starting_count


def test_planning_rejects_exhausted_time_budget_before_proposal(planning_inputs):
    plan_in, profiles = planning_inputs
    plan_in.ctx.remaining_ms = 0

    class Uncalled:
        def propose_plan(self, *args, **kwargs):
            pytest.fail("The planner ran with an exhausted budget")

    with pytest.raises(PlanValidationError, match="Remaining execution time budget is exhausted") as error:
        plan_with_retries(Uncalled(), plan_in, profiles=profiles)
    assert error.value.code == "BUDGET_EXHAUSTED"
