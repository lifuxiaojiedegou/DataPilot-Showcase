"""Paired evaluation of authorized Route B fixtures on synthetic portfolio data."""

import csv
from collections import Counter
from dataclasses import dataclass
from decimal import Decimal
from hashlib import sha256
from pathlib import Path
from time import monotonic
from uuid import uuid4

from agent_app.budget import BudgetConfig, offline_model_metadata
from agent_app.eval_adapter import (
    _evaluation_run_details, _experiment_manifest, _latency_summary, _paired_mean_delta, _paired_rounds, _rate,
    _usage_deltas, _usage_summary, _validate_repeats, _write_json,
    build_run_entry, canonical_digest, numeric_result,
)
from agent_app.graph.m1_graph import GraphRunOutcome, run_m1_graph
from agent_app.planner.python_fixtures import ScriptedCodegenProvider
from agent_app.sandbox.executor import SandboxExecutor
from agent_app.sandbox.python_runner import RETRIABLE_PYTHON_CODES
from agent_app.schemas import BasisCard, Candidate, CompletedAnswer, OutputSpec, PythonIntent, ResultField
from agent_app.storage.db import RunStore
from agent_app.storage.intake import ingest_csv


_VARIANTS = {"self_heal_off": 0, "self_heal_on": 2}
_APPROVAL = "route_b_eval"
_QUESTION = "Compute portfolio weights by dividing each position by the total position and keep source row order."
_UNITS = {"weight": "ratio"}
_RATIO_TOLERANCE = Decimal("1e-6")
_CODE = """\
import csv
import json
from decimal import Decimal

def run(in_dir, out_dir, context):
    with (in_dir / 'portfolio.csv').open(encoding='utf-8', newline='') as stream:
        positions = list(csv.DictReader(stream))
    amounts = [Decimal(row['position']) for row in positions]
    weights = [amount / sum(amounts) for amount in amounts]
{fault}    rows = [
        {{'asset': row['asset'], 'weight': format(weight, 'f')}}
        for row, weight in zip(positions, weights)
    ]
    output = {{'kind': 'table', 'status': 'ok', 'total_rows': len(rows), 'truncated': False}}
    table = {{
        'columns': {{'asset': {{'type': 'string'}}, 'weight': {{'type': 'decimal', 'unit': 'ratio'}}}},
        'key_columns': ['asset'], 'units': {{'weight': 'ratio'}}, 'rows': rows,
        'total_rows': len(rows), 'truncated': False,
    }}
    (out_dir / 'result.json').write_text(json.dumps({{'output': output}}), encoding='utf-8')
    (out_dir / 'table.json').write_text(json.dumps(table), encoding='utf-8')
"""
_GOOD = Candidate(python=_CODE.format(fault=""))
_SYNTAX = Candidate(python="def run(in_dir, out_dir, context)\n    pass\n")
_MISSING_COLUMN = Candidate(python=_GOOD.python.replace("row['position']", "row['market_value']"))
_NEGATIVE = Candidate(python=_CODE.format(fault="    weights[1] += 2 * weights[0]\n    weights[0] = -weights[0]\n"))
_RESOURCE = Candidate(python="""\
import errno

def run(in_dir, out_dir, context):
    raise OSError(errno.EFBIG, 'injected file-size limit')
""")


@dataclass(frozen=True)
class _Scenario:
    scenario_id: str
    name: str
    inputs: tuple[tuple[str, int], ...]
    expected_weights: tuple[str, ...]
    initial: Candidate
    heals: tuple[Candidate, ...] = ()


_SCENARIOS = (
    _Scenario("RB-01", "clean_normalization", (("equity", 2), ("bonds", 6)), ("0.25", "0.75"), _GOOD),
    _Scenario("RB-02", "syntax_error", (("gold", 3), ("cash", 5)), ("0.375", "0.625"), _SYNTAX, (_GOOD,)),
    _Scenario("RB-03", "missing_column", (("equity", 7), ("cash", 1)), ("0.875", "0.125"), _MISSING_COLUMN, (_GOOD,)),
    _Scenario(
        "RB-04", "missing_column_then_negative_weight", (("gold", 1), ("equity", 2), ("cash", 5)),
        ("0.125", "0.25", "0.625"), _MISSING_COLUMN, (_NEGATIVE, _GOOD),
    ),
    _Scenario(
        "RB-05", "duplicate_missing_column", (("bonds", 4), ("cash", 4)), ("0.5", "0.5"),
        _MISSING_COLUMN, (_MISSING_COLUMN, _GOOD),
    ),
    _Scenario("RB-06", "file_size_limit", (("gold", 3), ("bonds", 1)), ("0.75", "0.25"), _RESOURCE, (_GOOD,)),
)


class _PortfolioPlanner:
    model_metadata = staticmethod(offline_model_metadata)

    def propose_plan(self, plan_in, *, retry_feedback=None, retry_index=0) -> PythonIntent:
        return PythonIntent(
            route="python", goal=_QUESTION, outside_dsl_reason="portfolio_normalization", approval_id=_APPROVAL,
            result=OutputSpec(
                kind="table", source="portfolio", key_columns=["asset"], order_by=[], chart=None,
                fields=[
                    ResultField(field="asset", source_field="asset", type="string", unit=None, nullable=False),
                    ResultField(field="weight", source_field="position", type="decimal", unit="ratio", nullable=False),
                ],
            ),
            basis_card=BasisCard(
                filters=[], deduplication=None, alignment=None, denominator="Total portfolio position",
                annualization_k=None, warning_codes=[],
            ),
            invariants=["non_negative", "sum_equals_one", "row_keys_in_source"],
        )


def _grade_run(outcome: GraphRunOutcome, scenario: _Scenario, repeat: int, output_dir: Path, store: RunStore) -> dict:
    entry = build_run_entry(outcome, task_id=scenario.scenario_id, repeat=repeat, submission_dir=output_dir)
    details = _evaluation_run_details(outcome, store)
    final = entry["attempts"][-1]
    result, evidence = final["result"], final["evidence"]
    errors = []
    expected_keys = [asset for asset, _ in scenario.inputs]
    expected_values = {f"/rows/{index}/weight": Decimal(value) for index, value in enumerate(scenario.expected_weights)}
    values = numeric_result(result) if result is not None else {}
    valid_evidence = False
    keys_match = False
    units_match = False
    if result is not None and result["kind"] == "table" and result["status"] == "ok":
        keys_match = [row.get("asset") for row in result["rows"]] == expected_keys
        units_match = result["units"] == _UNITS
        if evidence is not None:
            body = {key: value for key, value in evidence.items() if key != "sha256"}
            valid_evidence = (
                evidence["run_id"] == outcome.run_id
                and evidence["verification_level"] == "sandbox_audited"
                and evidence["table_sha256"] == canonical_digest(result["rows"])
                and evidence["values"] == values
                and evidence["sha256"] == canonical_digest(body)
            )
    correct = set()
    if keys_match and units_match and valid_evidence:
        for path, expected in expected_values.items():
            tolerance = max(_RATIO_TOLERANCE, _RATIO_TOLERANCE * abs(expected))
            if path in values and abs(Decimal(str(values[path])) - expected) <= tolerance:
                correct.add(path)
    extra_claims = final.get("extra_claims", [])
    extras = {canonical_digest(claim) for claim in extra_claims}
    disclosure = isinstance(outcome.answer, CompletedAnswer) and any(
        block.claim_id == "basis" and "公式与数值未经独立复算" in block.text for block in outcome.answer.blocks
    )
    attempts = outcome.attempts
    if len(entry["attempts"]) != outcome.heal_count + 1 or len(attempts) != outcome.heal_count + 1:
        errors.append("attempt_count")
    if result is None:
        errors.append("missing_output")
        if details["artifacts"]:
            errors.append("unexpected_publication")
    else:
        if not (valid_evidence and details["verification_level"] == "sandbox_audited"):
            errors.append("sandbox_audited_evidence")
        if not disclosure:
            errors.append("missing_disclosure")
        if correct != expected_values.keys() or len(values) != len(correct):
            errors.append("portfolio_weights")
        if extra_claims:
            errors.append("unverified_claims")
    passed = not errors and outcome.status == "completed"
    enriched_attempts = [
        {**attempt, "attempt_index": index, "reason_code": attempt.get("error_code"),
         "passed": passed and index == len(attempts)}
        for index, attempt in enumerate(attempts, 1)
    ]
    first_error = attempts[0].get("error_code") if attempts else None
    return {
        **entry, **details, "scenario_id": scenario.scenario_id,
        "first_pass_attempt": outcome.heal_count + 1 if passed else None,
        "first_round_retriable": first_error in RETRIABLE_PYTHON_CODES,
        "attempt_history": enriched_attempts,
        "disclosure_present": disclosure,
        "grading_errors": errors,
        "numeric_claims": len(values) + len(extras),
        "bad_numeric_claims": len(values) - len(correct) + len(extras),
        "required_numeric_claims": len(expected_values),
        "covered_numeric_claims": len(correct),
    }


def _summarize(runs: list[dict]) -> dict:
    n = len(runs)
    pass_at_1 = sum(run["first_pass_attempt"] == 1 for run in runs)
    pass_at_3 = sum(run["first_pass_attempt"] is not None for run in runs)
    first_retriable = [run for run in runs if run["first_round_retriable"]]
    recovered = sum(run["first_pass_attempt"] is not None for run in first_retriable)
    tasks_bad = sum(run["bad_numeric_claims"] > 0 for run in runs)
    claims_bad = sum(run["bad_numeric_claims"] for run in runs)
    claim_n = sum(run["numeric_claims"] for run in runs)
    covered = sum(run["covered_numeric_claims"] for run in runs)
    required = sum(run["required_numeric_claims"] for run in runs)
    return {
        "pass_at_1": {"passed": pass_at_1, "rate": _rate(pass_at_1, n)},
        "pass_at_3": {"passed": pass_at_3, "rate": _rate(pass_at_3, n)},
        "recovery_rate": {"recovered": recovered, "total": len(first_retriable), "rate": _rate(recovered, len(first_retriable))},
        "numeric_hallucination": {
            "tasks": {"bad": tasks_bad, "total": n, "rate": _rate(tasks_bad, n)},
            "claims": {"bad": claims_bad, "total": claim_n, "rate": _rate(claims_bad, claim_n)},
            "coverage": {"covered": covered, "total": required, "rate": _rate(covered, required)},
        },
        "average_heals": _rate(sum(run["heal_count"] for run in runs), n),
        "latency_ms": _latency_summary(runs),
        "tokens_and_cost": _usage_summary(runs),
        "verification_levels": {
            "sandbox_audited": sum(run["verification_level"] == "sandbox_audited" for run in runs),
        },
        "unresolved_failure_categories": dict(Counter(
            run["audit_failure_category"] or "grading"
            for run in runs if run["first_pass_attempt"] is None
        )),
        "runs": runs,
    }


def run_route_b_paired_eval(
    *,
    executor: SandboxExecutor,
    store: RunStore,
    image_id: str,
    output_dir: Path,
    inputs_root: Path,
    published_root: Path,
    logs_root: Path,
    repeats: int = 1,
    budget_config: BudgetConfig | None = None,
) -> tuple[Path, dict]:
    """Run both heal settings over the independent controlled-fault scenarios."""
    _validate_repeats(repeats)
    n = len(_SCENARIOS) * repeats
    report_path = output_dir / "route_b_paired_report.json"
    report = {
        "manifest": {
            **_experiment_manifest(executor, image_id, budget_config),
            "variants": {variant: {"max_heals": cap, "max_plan_retries": 2} for variant, cap in _VARIANTS.items()},
        },
        "denominator": {"independent_of_24_task_benchmark": True, "scenarios": len(_SCENARIOS), "repeats": repeats, "n": n},
        "status": "complete",
    }
    inputs = output_dir / "fixtures"
    inputs.mkdir(parents=True, exist_ok=True)
    for scenario in _SCENARIOS:
        with (inputs / f"{scenario.scenario_id}.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(("asset", "position"))
            writer.writerows(scenario.inputs)
    report["manifest"]["scenarios"] = {
        scenario.scenario_id: {
            "name": scenario.name, "data_sha256": sha256((inputs / f"{scenario.scenario_id}.csv").read_bytes()).hexdigest(),
            "contract_sha256": canonical_digest(scenario.expected_weights),
        }
        for scenario in _SCENARIOS
    }

    variants = {variant: [] for variant in _VARIANTS}
    try:
        for repeat, variant in _paired_rounds(tuple(_VARIANTS), repeats):
            for scenario in _SCENARIOS:
                started = monotonic()
                session = f"route_b_{uuid4().hex}"
                record = ingest_csv(
                    inputs / f"{scenario.scenario_id}.csv", store, inputs_root,
                    session_id=session, dataset_id="portfolio",
                )
                outcome = run_m1_graph(
                    executor=executor, store=store, image_id=image_id, planner=_PortfolioPlanner(),
                    codegen=ScriptedCodegenProvider(scenario.initial, scenario.heals),
                    session_id=session, question=_QUESTION, dataset_records=[record],
                    inputs_root=inputs_root, published_root=published_root, logs_root=logs_root,
                    started_monotonic=started, authorized_python_approvals=frozenset({_APPROVAL}),
                    max_heals=_VARIANTS[variant], budget_config=budget_config,
                )
                variants[variant].append(_grade_run(outcome, scenario, repeat, output_dir / variant, store))
    except (Exception, KeyboardInterrupt):
        report["status"] = "incomplete"
        report["progress"] = {
            variant: {"tested": len(runs), "untested": n - len(runs)}
            for variant, runs in variants.items()
        }
        report["variants"] = {variant: {"runs": runs} for variant, runs in variants.items()}
        _write_json(report_path, report)
        raise

    report["variants"] = {variant: _summarize(runs) for variant, runs in variants.items()}
    before, after = (report["variants"][variant] for variant in _VARIANTS)
    before_recovery, after_recovery = (variant["recovery_rate"] for variant in (before, after))
    report["paired_deltas"] = {
        "pass_at_3_pp_delta": (after["pass_at_3"]["passed"] - before["pass_at_3"]["passed"]) * 100 / n,
        "recovery_rate_pp_delta": (
            (after_recovery["rate"] - before_recovery["rate"]) * 100
            if before_recovery["total"] and after_recovery["total"] else None
        ),
        "mean_elapsed_ms_delta": _paired_mean_delta(before["runs"], after["runs"], "elapsed_ms"),
        **_usage_deltas(before["runs"], after["runs"]),
    }
    _write_json(report_path, report)
    return report_path, report
