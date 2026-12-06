"""Reuse verified single-table calculations when a follow-up narrows the rows."""

import json
import re
from hashlib import sha256
from typing import Literal

from pydantic import ValidationError

from agent_app.schemas.common import Contract, IdStr
from agent_app.schemas.plan import Filter, Options, PlanOut, Step
from agent_app.schemas.result import ResultManifest
from agent_app.storage.db import RunStore
from agent_app.verify.verifier import VerificationError

from .evidence import _json_object, _read_verified
from .schemas import DatasetPointer, SessionSummary

_FILTER_FOLLOWUP = re.compile(
    r"(?:那(?:么|就)?[，,\s]*)?(?:只|仅)(?:看|统计|分析)\s*[“「\"]?([\w-]{1,24}?)[”」\"]?\s*(?:呢)?[？?。！!]*",
)
_MULTI_FILTER_FOLLOWUP = re.compile(
    r"(?:那(?:么|就)?[，,\s]*)?(?:只|仅)(?:看|统计|分析)\s*(.{2,80}?)\s*(?:呢)?[？?。！!]*",
)
_VALUE_SPLIT = re.compile(r"\s*(?:和|与|及|、|,|，)\s*")
_SINGLE_TOKEN = re.compile(r"^[“「\"]?([\w-]{1,24})[”」\"]?$")
_NON_EQUALITY_VALUE = re.compile(
    r"[和与或及、,，/]|并|同时|比较|改按|改为|大于|小于|超过|以上|以下|不|非|排除|等于|[前后最<>=]"
    r"|[上本下]个?月|这个月|[今明去]年|[上下本这]周|[今昨明]天|近期|过去|季度|半年"
    r"|\d+[年月日天周]|\d{4}-\d{1,2}|q[1-4]|^\d+$"
    r"|退款|退货|取消|已支付|未支付|已完成|待处理|\b(?:refund(?:ed)?|cancel(?:led|ed)?|unpaid)\b",
    re.IGNORECASE,
)
_ROW_PIPELINE = {"select", "filter", "date_trunc", "aggregate", "sort"}


class FilterRefinement(Contract):
    route: Literal["refine"]
    column_id: IdStr


def filter_followup_value(question: str) -> str | None:
    match = _FILTER_FOLLOWUP.fullmatch(question.strip())
    if match is None:
        return None
    value = match[1]
    return None if _NON_EQUALITY_VALUE.search(value) else value


def filter_followup_values(question: str) -> list[str] | None:
    single = filter_followup_value(question)
    if single is not None:
        return [single]
    match = _MULTI_FILTER_FOLLOWUP.fullmatch(question.strip())
    if match is None:
        return None
    parts = [part for part in _VALUE_SPLIT.split(match[1].strip()) if part]
    if not 2 <= len(parts) <= 6:
        return None
    values: list[str] = []
    for part in parts:
        token_match = _SINGLE_TOKEN.fullmatch(part)
        if token_match is None:
            return None
        token = token_match[1]
        if _NON_EQUALITY_VALUE.search(token):
            return None
        if token not in values:
            values.append(token)
    return values if len(values) >= 2 else None


def load_prior_plan(store: RunStore, summary: SessionSummary) -> PlanOut | None:
    if len(summary.active_datasets) != 1:
        return None
    pointer = next((item for item in summary.published_artifacts if item.run_id == summary.last_basis_run_id), None)
    if pointer is None or pointer.verification_level != "verified_dsl":
        return None

    try:
        run = store.get_run_for_session(pointer.run_id, summary.session_id)
        if run["status"] != "SUCCEEDED" or run["thread_id"] != summary.thread_id:
            return None
        artifacts = {
            item["name"]: item for item in store.list_artifacts_for_session(pointer.run_id, summary.session_id)
        }
        manifest_entry, replay_entry = artifacts.get("manifest.json"), artifacts.get("replay.json")
        if manifest_entry is None or replay_entry is None or manifest_entry["sha256"] != pointer.result_sha256:
            return None
        manifest = ResultManifest.model_validate_json(_read_verified(run, manifest_entry))
        replay = _json_object(_read_verified(run, replay_entry))
        if (
            manifest.run_id != pointer.run_id or replay.get("run_id") != pointer.run_id
            or manifest.verification_level != "verified_dsl"
            or replay.get("dataset_hashes") != manifest.dataset_hashes
            or replay.get("plan_sha256") != manifest.plan_sha256
        ):
            return None
        entries = replay.get("datasets")
        if not isinstance(entries, list) or not all(isinstance(entry, dict) for entry in entries):
            return None
        frozen = [
            DatasetPointer.model_validate({
                "dataset_id" if name == "id" else name: value for name, value in entry.items()
            })
            for entry in entries
        ]
        if frozen != summary.active_datasets or [ref.sha256 for ref in frozen] != manifest.dataset_hashes:
            return None
        plan = PlanOut.model_validate(replay["plan"])
        canonical = json.dumps(plan.model_dump(mode="json"), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        if sha256(canonical.encode("utf-8")).hexdigest() != manifest.plan_sha256:
            return None
    except (KeyError, LookupError, PermissionError, TypeError, ValidationError, VerificationError):
        return None

    return plan


def can_narrow_plan(plan: PlanOut, dataset_id: str) -> bool:
    if len(plan.steps) >= 20 or plan.result.kind == "decision":
        return False
    source = dataset_id
    for step in plan.steps:
        if step.op not in _ROW_PIPELINE or step.inputs != [source]:
            return False
        source = step.id
    return plan.result.source == source


def narrow_plan(plan: PlanOut, dataset_id: str, predicate: Filter) -> PlanOut:
    steps = list(plan.steps)
    replaced = False
    for index, step in enumerate(plan.steps):
        if step.op == "aggregate":
            break
        if step.op == "filter" and any(
            old.operator in {"eq", "in"} and old.column_id == predicate.column_id for old in step.options.filters
        ):
            filters = [
                predicate if old.operator in {"eq", "in"} and old.column_id == predicate.column_id else old
                for old in step.options.filters
            ]
            steps[index] = step.model_copy(update={"options": step.options.model_copy(update={"filters": filters})})
            replaced = True
    if replaced:
        return plan.model_copy(update={"steps": steps})

    taken = {step.id for step in plan.steps} | {dataset_id}
    step_id = next(f"narrow_{index}" for index in range(1, len(taken) + 2) if f"narrow_{index}" not in taken)
    narrowed = Step(id=step_id, op="filter", inputs=[dataset_id], columns=[], options=Options(filters=[predicate]))
    first, *remaining = plan.steps
    return plan.model_copy(update={"steps": [narrowed, first.model_copy(update={"inputs": [step_id]}), *remaining]})
