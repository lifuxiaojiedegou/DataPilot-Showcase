from typing import get_args

import pytest
from pydantic import TypeAdapter, ValidationError

from agent_app import schemas as s


SHA = "a" * 64
DATASET = {"id": "orders", "sha256": SHA, "sheet": None, "parser_profile_id": "csv_utf8_v1"}
CTX = {
    "run_id": "run_a", "datasets": [DATASET], "policy_id": "local", "remaining_ms": 100,
    "plan_retry_count": 0, "heal_count": 0,
}
COLUMN = {
    "id": "c01", "label": "Amount", "kind": "decimal", "nullable": False,
    "null_count": 0, "parse_errors": 0, "dataset_id": "orders",
}
PROFILE = {
    "profile_id": "prof_1", "dataset_id": "orders", "row_count": 3,
    "columns": [COLUMN], "issue_codes": [],
}
BASIS = {
    "filters": [], "deduplication": None, "alignment": None, "denominator": None,
    "annualization_k": None, "warning_codes": [],
}
RESULT_FIELD = {
    "field": "amount", "source_field": "c01", "type": "decimal", "unit": "CNY",
    "nullable": False,
}
CHART = {"kind": "bar", "step_id": "sample", "x": "c01", "y": None}
OUTPUT = {
    "kind": "chart", "source": "sample", "fields": [RESULT_FIELD], "key_columns": [],
    "order_by": [], "chart": CHART,
}
STEP = {"id": "sample", "op": "select", "inputs": ["orders"], "columns": ["c01"], "options": {}}
PLAN = {"route": "dsl", "steps": [STEP], "result": OUTPUT, "boundary": None}
AGGREGATE = {
    "output": "total", "reducer": "sum", "column": "c01", "count_mode": None,
    "filters": [], "quantile": None,
}
METRIC = {
    "metric_id": "total", "function_version": "v1", "canonical_value": "0.00",
    "unit": "currency", "currency": "CNY", "period": None, "row_count": 3,
    "basis_id": "basis", "source_step_id": "sample", "status": "ok", "reason_code": None,
}
ARTIFACT = {
    "id": "table", "sha256": SHA, "bytes": 5, "media_type": "application/json",
    "source_step_id": "sample",
}
MANIFEST = {
    "schema_version": "rfc_0_2", "run_id": "run_a", "dataset_hashes": [SHA],
    "plan_sha256": SHA, "engine_digest": SHA, "metrics": [METRIC], "tables": [ARTIFACT],
    "charts": [], "warnings": [], "verification_level": "verified_dsl", "basis_card": BASIS,
    "boundary": None,
}
PUBLISHED = {
    "result_id": "result", "result_sha256": SHA, "metric_ids": ["total"],
    "table_ids": ["table"], "chart_ids": [], "replay_id": "replay", "warning_codes": [],
    "verification_level": "verified_dsl", "basis_card": BASIS,
}
EVIDENCE = {"run_id": "run_a", "artifact_id": "table", "artifact_sha256": SHA, "entry_id": "row_1"}
BLOCK = {"claim_id": "claim", "text": "The amount was zero.", "evidence": [EVIDENCE]}
RUN = {"candidate_manifest_id": "manifest", "log_id": "log", "exit_code": 0, "source": "dsl"}
VERIFY = {
    "ctx": CTX, "plan_sha256": SHA, "candidate_manifest_id": "manifest",
    "basis_card": BASIS, "source": "dsl",
}
SORT = {"column_id": "c01", "direction": "desc"}
ALIGNMENT = {
    "mode": "exact", "left_time": "c01", "right_time": "c01", "left_keys": [],
    "right_keys": [], "keep_unmatched": False, "tolerance_calendar_days": None,
    "period_end_override_id": None,
}
PERIOD_SHIFT = {
    "period_column": "q", "group_keys": [], "unit": "quarter", "direction": "previous",
    "offset": 1, "columns": ["c01"], "aliases": ["prev"], "keep_unmatched": False,
}
CALENDAR = {"source_step": "sample", "date_column": "c01"}


@pytest.mark.parametrize(("model", "payload"), [
    (s.Dataset, DATASET),
    (s.Context, CTX),
    (s.Column, COLUMN),
    (s.Failure, {"code": "TIMEOUT", "hint": "", "digest": SHA}),
    (s.ProfileIn, {"ctx": CTX, "dataset_id": "orders"}),
    (s.ProfileOut, PROFILE),
    (s.Filter, {"column_id": "c01", "operator": "in", "value": [True, 0, 1.5, "a"]}),
    (s.SortKey, SORT),
    (s.AggregateItem, AGGREGATE),
    (s.ChartSpec, CHART),
    (s.Options, {"start": "2024-02-29", "order_by": [SORT]}),
    (s.Step, STEP),
    (s.ResultField, RESULT_FIELD),
    (s.OutputSpec, OUTPUT),
    (s.BasisCard, BASIS),
    (s.PlanIn, {"ctx": CTX, "question": "Total amount?", "available_columns": [COLUMN], "catalog_id": "cat"}),
    (s.PlanOut, PLAN),
    (s.DslRunIn, {"ctx": CTX, "plan": PLAN, "plan_sha256": SHA, "basis_card": BASIS}),
    (s.RunOut, RUN),
    (s.VerifyIn, VERIFY),
    (s.MetricFact, METRIC),
    (s.ArtifactRecord, ARTIFACT),
    (s.ResultManifest, MANIFEST),
    (s.Published, PUBLISHED),
    (s.EvidenceRef, EVIDENCE),
    (s.AnswerBlock, BLOCK),
    (s.CompletedAnswer, {"status": "completed", "blocks": [BLOCK], "published": PUBLISHED}),
    (s.SynthesisIn, {"ctx": CTX, "published": PUBLISHED}),
])
def test_contract_round_trip_and_forbidden_extra_properties(model, payload):
    instance = model.model_validate(payload)
    assert instance.model_dump(mode="json", warnings="error") == payload
    assert model.model_validate_json(instance.model_dump_json()) == instance
    with pytest.raises(ValidationError, match="extra_forbidden"):
        model.model_validate({**payload, "extra": 1})


def test_common_types():
    for alias, value in [
        (s.IdStr, "0data"), (s.IdStr, "Data"), (s.IdStr, "a" * 65),
        (s.Sha256Str, "A" * 64), (s.Sha256Str, "a" * 63),
        (s.DecimalStr, "+1"), (s.DecimalStr, "01.4"), (s.DecimalStr, "1e2"),
        (s.DecimalStr, "2."), (s.Kind, "string"), (s.VerificationLevel, "unverified"),
    ]:
        with pytest.raises(ValidationError):
            TypeAdapter(alias).validate_python(value)
    assert set(get_args(s.FailureCode)) == {
        "INPUT_INVALID", "DATA_AMBIGUOUS", "SCHEMA_INVALID", "SYNTAX_ERROR",
        "COLUMN_MISMATCH", "TYPE_ERROR", "MISSING_OUTPUT", "POLICY_DENIED",
        "TIMEOUT", "RESOURCE_LIMIT", "BUDGET_EXHAUSTED", "PROVIDER_ERROR",
        "INFRA_ERROR", "CANCELLED", "INTERRUPTED", "INVARIANT_VIOLATION",
    }


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf"), "a" * 129, []])
def test_field_value_rejects_invalid_values(value):
    with pytest.raises(ValidationError):
        TypeAdapter(s.FieldValue).validate_python(value)


@pytest.mark.parametrize(("operator", "value"), [
    ("in", 1), ("in", []), ("in", [None]), ("in", [0] * 101), ("in", [float("nan")]),
    ("is_null", 0), ("is_not_null", [1]), ("eq", None), ("lt", [0]),
])
def test_filter_rejects_incompatible_operands(operator, value):
    with pytest.raises(ValidationError):
        s.Filter(column_id="c01", operator=operator, value=value)


def test_filter_keeps_scalar_types_and_valid_boundaries():
    for operator, value in [("is_null", None), ("is_not_null", None), ("eq", 0), ("eq", "0"), ("in", [0] * 100)]:
        item = s.Filter(column_id="c01", operator=operator, value=value)
        assert type(item.value) is type(value)
        assert item.value == value


def test_context_and_profile_bounds():
    for patch in [
        {"datasets": []}, {"datasets": [DATASET] * 3}, {"plan_retry_count": 3},
        {"heal_count": -1}, {"remaining_ms": True},
    ]:
        with pytest.raises(ValidationError):
            s.Context.model_validate(CTX | patch)
    for patch in [
        {"row_count": -1}, {"row_count": 200_001}, {"columns": []}, {"columns": [COLUMN] * 51},
        {"columns": [COLUMN, COLUMN | {"label": "Duplicate ID"}]},
        {"issue_codes": [f"issue_{index}" for index in range(33)]},
        {"issue_codes": ["ragged_rows", "ragged_rows"]},
    ]:
        with pytest.raises(ValidationError):
            s.ProfileOut.model_validate(PROFILE | patch)
    assert s.ProfileOut.model_validate(PROFILE | {"row_count": 200_000}).row_count == 200_000
    with pytest.raises(ValidationError):
        s.PlanIn(ctx=CTX, question="Q", available_columns=[COLUMN] * 25, catalog_id="cat")


def test_context_rejects_duplicate_dataset_ids():
    with pytest.raises(ValidationError, match="Dataset IDs must be unique"):
        s.Context.model_validate(CTX | {"datasets": [DATASET, DATASET | {"sha256": "b" * 64}]})


def test_profile_in_requires_known_dataset():
    with pytest.raises(ValidationError, match="dataset_id must reference"):
        s.ProfileIn(ctx=CTX, dataset_id="unknown")


@pytest.mark.parametrize(("column_patch", "message"), [
    ({"dataset_id": "unknown"}, "dataset_id must match"),
    ({"null_count": 4, "nullable": True}, "null_count must not exceed"),
    ({"null_count": 1}, "nullable must match"),
    ({"nullable": True}, "nullable must match"),
])
def test_profile_out_requires_consistent_columns(column_patch, message):
    with pytest.raises(ValidationError, match=message):
        s.ProfileOut.model_validate(PROFILE | {"columns": [COLUMN | column_patch]})


def test_plan_in_requires_known_datasets_and_unique_column_pairs():
    second_column = COLUMN | {"dataset_id": "others"}
    with pytest.raises(ValidationError, match="dataset_id must reference"):
        s.PlanIn(ctx=CTX, question="Q", available_columns=[second_column], catalog_id="cat")
    with pytest.raises(ValidationError, match="Column IDs must be unique"):
        s.PlanIn(ctx=CTX, question="Q", available_columns=[COLUMN, COLUMN], catalog_id="cat")
    ctx = CTX | {"datasets": [DATASET, DATASET | {"id": "others"}]}
    s.PlanIn(ctx=ctx, question="Q", available_columns=[COLUMN, second_column], catalog_id="cat")


@pytest.mark.parametrize(("reducer", "count_mode", "quantile"), [
    ("count", None, None), ("sum", "rows", None), ("sum", None, 0.5),
    ("quantile", None, None), ("quantile", None, -0.01), ("quantile", None, 1.01),
    ("quantile", None, True),
])
def test_aggregate_rejects_incompatible_options(reducer, count_mode, quantile):
    with pytest.raises(ValidationError):
        s.AggregateItem.model_validate(AGGREGATE | {
            "reducer": reducer, "count_mode": count_mode, "quantile": quantile,
        })


def test_aggregate_count_and_quantile_valid_at_boundaries():
    s.AggregateItem.model_validate(AGGREGATE | {"reducer": "count", "count_mode": "rows", "column": None})
    s.AggregateItem.model_validate(AGGREGATE | {"reducer": "count", "count_mode": "non_null"})
    for quantile in (0, 1):
        s.AggregateItem.model_validate(AGGREGATE | {"reducer": "quantile", "quantile": quantile})


@pytest.mark.parametrize(("reducer", "count_mode"), [("sum", None), ("count", "non_null")])
def test_aggregate_requires_column_unless_counting_rows(reducer, count_mode):
    with pytest.raises(ValidationError, match="column is required"):
        s.AggregateItem.model_validate(AGGREGATE | {
            "reducer": reducer, "count_mode": count_mode, "column": None,
        })


def test_paired_fields_require_equal_lengths():
    with pytest.raises(ValidationError, match="left_keys and right_keys must have equal lengths"):
        s.Alignment.model_validate(ALIGNMENT | {"left_keys": ["c01"]})
    with pytest.raises(ValidationError, match="columns and aliases must have equal lengths"):
        s.PeriodShift.model_validate(PERIOD_SHIFT | {"columns": ["c01", "c02"]})


@pytest.mark.parametrize(("op", "options"), [
    ("filter", {"filters": []}),
    ("sort", {"order_by": [SORT]}),
    ("clean", {"cleaning": {"clean_rule": "drop_missing", "action": "remove"}}),
    ("align", {"alignment": ALIGNMENT}),
    ("aggregate", {"aggregations": [AGGREGATE], "group_by": []}),
    ("metric", {"metrics": [{"output": "total", "name": "sum", "fields": ["c01"], "auxiliary_outputs": []}]}),
    ("deduplicate", {"deduplicate": {"keys": ["c01"], "order_by": [SORT], "keep": "last"}}),
    ("fillna", {"fill": [{"column_id": "c01", "value": 0}]}),
    ("calendar_diff", {"calendar": CALENDAR, "date_column": "c01", "group_by": []}),
    ("period_shift", {"period_shift": PERIOD_SHIFT}),
])
def test_step_requires_operation_options_and_input_count(op, options):
    inputs = ["orders", "others"] if op == "align" else ["orders"]
    step = STEP | {"op": op, "inputs": inputs, "options": options}
    assert s.Step.model_validate(step).model_dump(warnings="error") == step
    for key in options:
        with pytest.raises(ValidationError):
            s.Step.model_validate(step | {"options": {k: v for k, v in options.items() if k != key}})
    with pytest.raises(ValidationError):
        s.Step.model_validate(step | {"inputs": ["orders", "others"] if len(inputs) == 1 else ["orders"]})


def test_select_rejects_extra_inputs_duplicate_columns_and_unknown_op():
    for patch in [
        {"inputs": ["orders", "others"]},
        {"columns": ["c01", "c01"]},
        {"op": "join"},
        {"options": {"filters": None}},
    ]:
        with pytest.raises(ValidationError):
            s.Step.model_validate(STEP | patch)


def test_boundaries_and_nested_plan_constraints():
    boundary = {
        "when": "empty_rows", "step_id": "sample", "observed_field": None,
        "outcome": {"status": "empty", "reason_code": "no_matching_rows"},
    }
    s.PlanOut.model_validate(PLAN | {"boundary": boundary})
    with pytest.raises(ValidationError):
        s.PlanOut.model_validate(PLAN | {"boundary": boundary | {"outcome": {
            "status": "refused", "reason_code": "no_matching_rows",
        }}})
    with pytest.raises(ValidationError):
        s.Options(start="2025-02-29")
    with pytest.raises(ValidationError):
        s.Alignment.model_validate(ALIGNMENT | {"mode": "asof_backward"})
    with pytest.raises(ValidationError):
        s.Cleaning(clean_rule="calendar_neighbor_spike", action="normalize")
    s.Cleaning(clean_rule="calendar_neighbor_spike", action="mark", calendar=CALENDAR,
               date_column="c01", group_by=[], multiplier=2)
    s.Alignment.model_validate(ALIGNMENT | {"mode": "asof_backward", "tolerance_calendar_days": 0})


def test_manifest_and_metric_status_constraints():
    unavailable = METRIC | {"status": "unavailable", "canonical_value": None, "reason_code": "empty"}
    s.MetricFact.model_validate(unavailable)
    for patch in [
        {"canonical_value": None}, {"reason_code": "empty"}, {"status": "unavailable"},
        {"canonical_value": "1" * 65}, {"canonical_value": "01"}, {"currency": "cny"},
    ]:
        with pytest.raises(ValidationError):
            s.MetricFact.model_validate(METRIC | patch)
    with pytest.raises(ValidationError):
        s.MetricFact.model_validate(unavailable | {"reason_code": None})
    for patch in [{"schema_version": "rfc_0_1"}, {"dataset_hashes": []}, {"charts": [ARTIFACT] * 2}]:
        with pytest.raises(ValidationError):
            s.ResultManifest.model_validate(MANIFEST | patch)
    for exit_code in (1, False, "0"):
        with pytest.raises(ValidationError):
            s.RunOut.model_validate(RUN | {"exit_code": exit_code})
