"""Read verified publications and build client-facing result views."""

import csv
import io
import json
from sqlite3 import Row

from pydantic import ValidationError

from agent_app.interactive.evidence import _json_object, _read_verified
from agent_app.interactive.guidance import cached_dataset_profile
from agent_app.interactive.schemas import DatasetPointer
from agent_app.runtime_core.profile import PROFILE_VERSION, profile_cache_version
from agent_app.schemas.plan import PlanOut, PythonIntent
from agent_app.schemas.profile import ProfileOut
from agent_app.schemas.result import ResultManifest
from agent_app.storage.db import RunStore
from agent_app.verify.verifier import VerificationError

ARTIFACT_MEDIA_TYPES = {
    "manifest.json": "application/json",
    "replay.json": "application/json",
    "table.json": "application/json",
    "plot-data.json": "application/json",
    "chart.png": "image/png",
}

RUN_SUMMARY_FIELDS = (
    "run_id", "session_id", "thread_id", "parent_run_id", "question", "status", "outcome_kind", "route",
    "verification_level", "error_code", "error_hint", "created_at_utc", "updated_at_utc", "finished_at_utc",
)

_ADDITIVE_LABELS = {
    "销售额", "销售金额", "成交金额", "订单金额", "实付金额", "营业收入",
    "sales_amount", "amount_cny", "revenue_cny", "sales amount",
}
_GROUP_LABELS = {
    "品类", "类别", "地区", "区域", "城市", "门店", "店铺",
    "category", "region", "city", "store",
}


def run_summary(run: Row) -> dict:
    view = {key: run[key] for key in RUN_SUMMARY_FIELDS}
    if run["outcome_kind"] == "clarification" and run["status"] == "SUCCEEDED":
        view["status"] = "PAUSED"
    if run["outcome_kind"] == "guidance":
        view["guidance"] = json.loads(run["answer_json"]) if run["answer_json"] else None
    if run["outcome_kind"] == "investigation":
        view["investigation"] = json.loads(run["answer_json"]) if run["answer_json"] else None
    if run["failure_stage"] is not None:
        view["failure_stage"] = run["failure_stage"]
    return view


def artifact_bytes(run: Row, artifact: Row) -> bytes:
    if artifact["name"] not in ARTIFACT_MEDIA_TYPES or not run["published_dir"]:
        raise LookupError("Artifact is not a published result")
    return _read_verified(run, artifact)


class Publication:
    def __init__(self, store: RunStore, run: Row):
        self.run = run
        self.artifacts = {
            item["name"]: item for item in store.list_artifacts_for_session(run["run_id"], run["session_id"])
            if item["name"] in ARTIFACT_MEDIA_TYPES
        }

    def read(self, name: str) -> bytes:
        record = self.artifacts.get(name)
        if record is None:
            raise LookupError("Artifact is not a registered result")
        return artifact_bytes(self.run, record)

    def manifest(self) -> ResultManifest:
        result = ResultManifest.model_validate_json(self.read("manifest.json"))
        if result.run_id != self.run["run_id"]:
            raise VerificationError("INVARIANT_VIOLATION", "Manifest belongs to a different run")
        return result

    def replay(self, manifest: ResultManifest) -> dict:
        replay = _json_object(self.read("replay.json"))
        if (
            replay.get("run_id") != self.run["run_id"]
            or replay.get("dataset_hashes") != manifest.dataset_hashes
            or replay.get("plan_sha256") != manifest.plan_sha256
        ):
            raise VerificationError("INVARIANT_VIOLATION", "Replay does not match its result manifest")
        return replay

    def _verified_table(self, artifact_id: str | None) -> tuple[str, object, list[str], dict]:
        manifest = self.manifest()
        artifact_id = artifact_id or next((item.id for item in manifest.tables), "table")
        record = next((item for item in manifest.tables if item.id == artifact_id), None)
        if record is None:
            raise LookupError("Table is not listed in the result manifest")
        replay = self.replay(manifest)
        name = replay.get("artifact_ids", {}).get(artifact_id)
        if name not in {"table.json", "plot-data.json"} or name not in self.artifacts:
            raise LookupError("Table is not a registered artifact")
        registered = self.artifacts[name]
        if registered["sha256"] != record.sha256 or registered["size_bytes"] != record.bytes:
            raise VerificationError("INVARIANT_VIOLATION", "Table does not match its result manifest")
        data = _json_object(self.read(name))
        if name == "plot-data.json":
            x, y = data["x"], data["y"]
            keys = (replay.get("plan") or replay["intent"])["result"]["key_columns"]
            data = {
                "columns": [x, y], "key_columns": keys or ([x] if "plan" in replay else []),
                "units": {} if data.get("unit") is None else {y: data["unit"]},
                "total_rows": len(data["points"]), "truncated": False, "rows": data["points"],
            }
        columns = list(data["columns"].keys()) if isinstance(data["columns"], dict) else list(data["columns"])
        return artifact_id, record, columns, data

    def table(self, artifact_id: str | None, page: int, page_size: int) -> dict:
        artifact_id, record, columns, data = self._verified_table(artifact_id)
        start = (page - 1) * page_size
        key_columns = data["key_columns"]
        rows, row_key_tokens = [], []
        for row in data["rows"][start:start + page_size]:
            key = _row_key(row, key_columns)
            row_key_tokens.append(
                "" if key is None else json.dumps(key, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
            )
            # Keep any existing row_key business field intact.
            rows.append({**row, "row_key": key} if key_columns and "row_key" not in row else row)
        return {
            **data, "columns": columns, "rows": rows, "row_key_tokens": row_key_tokens,
            **_table_metadata(data),
            "run_id": self.run["run_id"], "artifact_id": artifact_id,
            "artifact_sha256": record.sha256, "page": page, "page_size": page_size,
        }

    def table_csv(self, artifact_id: str | None) -> tuple[str, bytes]:
        artifact_id, content, _ = self.table_csv_info(artifact_id)
        return artifact_id, content

    def table_csv_info(self, artifact_id: str | None) -> tuple[str, bytes, dict]:
        artifact_id, _, columns, data = self._verified_table(artifact_id)
        buffer = io.StringIO(newline="")
        writer = csv.writer(buffer, lineterminator="\r\n")
        writer.writerow(columns)
        for row in data["rows"]:
            formatted = []
            for column in columns:
                value = row.get(column)
                if value is None:
                    formatted.append("")
                elif isinstance(value, (dict, list)):
                    formatted.append(json.dumps(value, ensure_ascii=False, separators=(",", ":")))
                else:
                    formatted.append(str(value))
            writer.writerow(formatted)
        content = ("\ufeff" + buffer.getvalue()).encode("utf-8")
        return artifact_id, content, _table_metadata(data)


def _table_metadata(data: dict) -> dict:
    published_rows = len(data["rows"])
    total_rows = int(data.get("total_rows", published_rows))
    return {
        "published_rows": published_rows,
        "total_rows": total_rows,
        "truncated": bool(data.get("truncated", False) or published_rows < total_rows),
    }


def _row_key(row: dict, key_columns: list[str]) -> str | list | None:
    if not key_columns:
        key = row.get("row_key")
        return key if isinstance(key, str) and key else None
    values = [row[column] for column in key_columns]
    return values[0] if len(values) == 1 and isinstance(values[0], str) and values[0] else values


def replay_datasets(replay: dict, manifest: ResultManifest) -> list[DatasetPointer]:
    pointers = [
        DatasetPointer(
            dataset_id=entry["id"], version=entry["version"], sha256=entry["sha256"],
            sheet=entry["sheet"], parser_profile_id=entry["parser_profile_id"],
            header_row=entry.get("header_row", 1), text_columns=entry.get("text_columns", []),
            published_at_column=entry.get("published_at_column"),
        )
        for entry in replay["datasets"]
    ]
    if [item.sha256 for item in pointers] != manifest.dataset_hashes:
        raise VerificationError("INVARIANT_VIOLATION", "Replay inputs do not match the result manifest")
    return pointers


def replay_plan(replay: dict) -> PlanOut | PythonIntent:
    if "plan" in replay:
        return PlanOut.model_validate(replay["plan"])
    return PythonIntent.model_validate(replay["intent"])


def _column_labels(store: RunStore, datasets: list[DatasetPointer]) -> dict[str, str]:
    labels: dict[str, str] = {}
    bare_labels: dict[str, str | None] = {}
    for dataset in datasets:
        for version in (PROFILE_VERSION, "v2", "v1"):
            cached = store.get_cached_profile(
                dataset.sha256, sheet=dataset.sheet, parser_profile_id=dataset.parser_profile_id,
                profile_version=profile_cache_version(
                    dataset.header_row, dataset.text_columns, base_version=version,
                ),
            )
            if cached is not None:
                break
        if cached is None:
            continue
        try:
            profile = ProfileOut.model_validate_json(cached)
        except ValidationError:
            continue
        for column in profile.columns:
            if column.label.strip():
                labels[f"{dataset.dataset_id}.{column.id}"] = column.label
                if bare_labels.setdefault(column.id, column.label) != column.label:
                    bare_labels[column.id] = None
    labels.update({column_id: label for column_id, label in bare_labels.items() if label is not None})
    return labels


def _parent_replay_datasets(store: RunStore, run: Row) -> list[DatasetPointer]:
    try:
        parent_run = store.get_run_for_session(run["parent_run_id"], run["session_id"])
        parent = Publication(store, parent_run)
        manifest = parent.manifest()
        return replay_datasets(parent.replay(manifest), manifest)
    except (LookupError, PermissionError, TypeError, ValidationError, VerificationError):
        return []


def _failure_suggestions(store: RunStore, run: Row) -> list[str]:
    if (
        run["status"] != "FAILED" or run["failure_stage"] != "PLAN"
        or run["error_code"] not in {"SCHEMA_INVALID", "COLUMN_MISMATCH", "TYPE_ERROR"}
    ):
        return []
    if not run["input_refs_json"]:
        return []
    refs = json.loads(run["input_refs_json"])
    if len(refs) != 1:
        return []
    profile = cached_dataset_profile(store, DatasetPointer.model_validate(refs[0]))
    if profile is None or profile.row_count == 0:
        return []
    labels = [column.label.strip().casefold() for column in profile.columns]
    columns = [
        column for column, label in zip(profile.columns, labels, strict=True)
        if labels.count(label) == 1 and column.parse_errors == 0 and column.null_count < profile.row_count
    ]
    amount = next((
        column.label.strip() for column in columns
        if column.kind in {"integer", "decimal"} and column.label.strip().casefold() in _ADDITIVE_LABELS
    ), None)
    if amount is None:
        return []
    group = next((
        column.label.strip() for column in columns
        if column.kind == "text" and column.label.strip().casefold() in _GROUP_LABELS
    ), None)
    return [f"按{group}汇总{amount}", f"汇总{amount}"] if group else [f"汇总{amount}"]


def run_detail(store: RunStore, run: Row, pending_interrupt: dict | None) -> dict:
    publication = Publication(store, run)
    manifest = replay = None
    datasets: list[DatasetPointer] = []
    stale = False
    if "manifest.json" in publication.artifacts:
        manifest = publication.manifest()
        replay = publication.replay(manifest)
        datasets = replay_datasets(replay, manifest)
        active = {row["dataset_id"]: row for row in store.list_latest_datasets_for_session(run["session_id"])}
        stale = any(
            (current := active.get(pointer.dataset_id)) is None
            or (current["sha256"], current["sheet"], current["parser_profile_id"])
            != (pointer.sha256, pointer.sheet, pointer.parser_profile_id)
            or current["header_row"] != pointer.header_row
            or json.loads(current["text_columns_json"]) != pointer.text_columns
            or current["published_at_column"] != pointer.published_at_column
            for pointer in datasets
        )
        replay = {
            key: replay[key] for key in (
                "run_id", "schema_version", "datasets", "dataset_hashes", "plan", "intent", "plan_sha256",
                "verification_level", "image_digest", "engine_digest", "code_sha256", "invariants_checked",
            ) if key in replay
        }
        replay.setdefault("route", run["route"])
    elif run["outcome_kind"] == "row_followup" and run["parent_run_id"]:
        datasets = _parent_replay_datasets(store, run)
    answer = (
        json.loads(run["answer_json"])
        if run["answer_json"] and run["outcome_kind"] not in {"guidance", "investigation"}
        else None
    )
    investigation = (
        json.loads(run["answer_json"])
        if run["answer_json"] and run["outcome_kind"] == "investigation"
        else None
    )
    evidence = answer if run["outcome_kind"] == "row_followup" else None
    rag_sources = json.loads(run["rag_sources_json"]) if run["rag_sources_json"] else []
    narration = json.loads(run["narration_json"]) if run["narration_json"] else None
    basis_card = (
        manifest.basis_card.model_dump(mode="json") if manifest else (
            dict(evidence["basis_card"]) if evidence is not None else None
        )
    )
    return {
        **run_summary(run), "answer": evidence["answer"] if evidence is not None else answer,
        "investigation": investigation,
        "row_evidence": evidence, "pending_interrupt": pending_interrupt,
        "manifest": manifest.model_dump(mode="json") if manifest else None,
        "basis_card": basis_card,
        "column_labels": _column_labels(store, datasets),
        "failure_suggestions": _failure_suggestions(store, run),
        "rag_sources": rag_sources,
        "narration": narration,
        "replay_summary": replay,
        "artifacts": [
            {key: item[key] for key in ("name", "sha256", "size_bytes")}
            for item in publication.artifacts.values()
        ],
        "stale_inputs": stale,
    }
