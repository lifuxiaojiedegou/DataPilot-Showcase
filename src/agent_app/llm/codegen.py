"""Live Python generation for the existing Route B sandbox and verifier."""

from agent_app.budget import ModelCallMetadata, ModelStage
from agent_app.runtime_core.tabular import XLSX_PARSER_PROFILES
from agent_app.schemas import Candidate, CodegenIn, HealIn
from agent_app.schemas.common import Dataset, Failure

from ._provider import _Provider
from .client import LlmResponseFormatError

_SYSTEM_PROMPT = (
    "Generate sandbox Python implementing PythonIntent. Return only JSON {python:<source>}.\n"
    "Define sync def run(in_dir, out_dir, context) with Path args. Each ds in context['datasets'] has keys id, sha256, sheet, parser_profile_id and may include header_row and text_columns. "
    "file path is in_dir / (ds['id'] + ('.xlsx' if ds['parser_profile_id']=='xlsx_ooxml_v1' else '.csv')). "
    "Write only under out_dir; no network/subprocess; use stdlib, numpy, or pandas (NEVER import matplotlib or write chart.png; the verifier renders chart.png). "
    "Raw headers use human labels (e.g. 'city','status'), NEVER c01/c08: ALWAYS read via "
    "from runtime_core.tabular import iter_tabular_rows, source_column, source_value "
    "(iter_tabular_rows(path, parser_profile_id=ds['parser_profile_id'], sheet=ds['sheet'], header_row=ds.get('header_row', 1)) yields header then TabularCell rows; "
    "source_column(header,'c08') resolves cNN or label to 0-based idx; source_value(cells,idx) returns text|None). "
    "Use context['profiles'] for column kinds and preserve ds.get('text_columns', []) values as strings. "
    "Use ds['published_at_column'] as the disclosure date column ID when present. "
    "context holds run_id, attempt, datasets, profiles, intent, basis_card.\n"
    "Implement goal, basis_card, result, invariants; when business_definitions are given, strictly follow their formulas, filters, and units; use result field names as JSON keys; match each field's declared type EXACTLY: type='decimal' => fixed-point string (e.g. '45.05', NOT float), type='number' => JSON float/int (NOT string), type='integer' => int, type='string' => str. "
    "If invariants includes sum_equals_one or bounded_0_1, output proportions in [0,1] summing to 1.0 (not 0..100). "
    "Write UTF-8 result.json={output:summary} (+disclosure_audit for published_at_alignment or disclosure_dates_verified).\n"
    "scalar: summary={kind:'scalar',status:'ok',fields:{f:{value,unit,row_count}}} (unit=null if unspecified).\n"
    "table: summary={kind:'table',status:'ok',total_rows,truncated}; write table.json={columns:{f:{type,unit?}},key_columns,units,rows,total_rows,truncated} (<=1000 rows, set truncated if >1000, omit null units).\n"
    "chart: summary={kind:'chart',status:'ok',type:'bar',x:x_field,y:y_field,point_count}; write ONLY result.json and plot-data.json={type:'bar',x:x_field,y:y_field,series_column:null,unit,points} where EACH point dict uses the ACTUAL output field names {x_field: val, y_field: val} (e.g. {'category':'A','pct':'45.05'} — NEVER literal keys 'x'/'y'; if y_field.type=='decimal' value MUST be fixed-point string, NOT float; NEVER write chart.png or table.json).\n"
    "If previous_python & error_code are given, repair without changing intent."
)

_REPAIR_DIAGNOSTICS = {
    "SYNTAX_ERROR": "Check Python syntax and unresolved names in the candidate.",
    "SCHEMA_INVALID": "Check run signature, exact declared field types (type='decimal' MUST be fixed-point string like '45.05', NOT float; type='number' must be float/int), exact point keys using actual output field names (e.g. {'category':...,'pct':...}, NEVER literal 'x'/'y'), and write ONLY required files (never chart.png).",
    "COLUMN_MISMATCH": "Check mapping keys against the declared fields and the sandbox column metadata.",
    "TYPE_ERROR": "Check operand types, numeric conversions, and handling of missing values.",
    "MISSING_OUTPUT": "Write every required artifact under out_dir.",
    "INVARIANT_VIOLATION": "Recheck the computed values and rows against all intent invariants.",
}
_SAFE_FAILURE_HINTS = frozenset({
    "Candidate did not write result.json",
    "Candidate requires a top-level run function",
    "NameError: Invalid syntax or unresolved name",
    "Provider candidate failed schema validation",
    "Python expression exceeds parser depth",
    "Required file is missing",
    "SyntaxError: expected <token>",
    "SyntaxError: invalid syntax",
    "The Python result does not match the output intent",
    "run must accept three positional arguments",
})


def _datasets(datasets: list[Dataset]) -> list[dict[str, str | int | list[str] | None]]:
    return [
        {
            "id": dataset.id,
            "parser_profile_id": dataset.parser_profile_id,
            "sheet": dataset.sheet,
            **({"header_row": dataset.header_row} if dataset.header_row != 1 else {}),
            **({"text_columns": dataset.text_columns} if dataset.text_columns else {}),
            **({"published_at_column": dataset.published_at_column} if dataset.published_at_column is not None else {}),
        }
        for dataset in datasets
    ]


def _repair_diagnostic(failure: Failure, previous_source: str | None) -> str:
    # Sandbox diagnostics can originate in candidate stderr and contain source cells.
    if failure.hint in _SAFE_FAILURE_HINTS:
        return failure.hint
    if failure.code == "COLUMN_MISMATCH" and previous_source:
        key = failure.hint.removeprefix("KeyError: Required mapping key ").removesuffix(" is missing")
        if key and key in previous_source and failure.hint == f"KeyError: Required mapping key {key} is missing":
            return failure.hint
    return _REPAIR_DIAGNOSTICS.get(failure.code, "Review the candidate against the intent and sandbox contract.")


class OpenAICompatibleCodegen(_Provider):
    def model_metadata(self, stage: ModelStage) -> ModelCallMetadata:
        return ModelCallMetadata(
            provider=self.settings.provider_name,
            model_alias=self.settings.effective_codegen_model,
            prompt_version="llm_heal_v1" if stage == "SELF_HEAL" else "llm_codegen_v1",
            schema_version="rfc_0_2",
            max_output_tokens=self.settings.max_output_tokens,
            usage_source="estimated",
        )

    def _build_request_messages(self, request: CodegenIn | HealIn) -> list[dict[str, str]]:
        if isinstance(request, HealIn):
            failure = request.failure
            previous_source = request.previous_candidate.python if request.previous_candidate is not None else None
            data = {
                "intent": request.plan.model_dump(mode="json"),
                "datasets": _datasets(request.ctx.datasets),
                "previous_python": previous_source,
                "error_code": failure.code,
                "diagnostic": _repair_diagnostic(failure, previous_source),
                **({"business_definitions": request.business_definitions} if request.business_definitions else {}),
            }
        else:
            data = {
                "intent": request.plan.model_dump(mode="json"),
                "datasets": _datasets(request.ctx.datasets),
                "sdk_version": request.sdk_version,
                **({"business_definitions": request.business_definitions} if request.business_definitions else {}),
            }
        return self._build_chat_messages(_SYSTEM_PROMPT, data)

    def serialized_request_for_budget(self, request: CodegenIn | HealIn) -> str:
        return self._serialize_messages(self._build_request_messages(request))

    def _generate(self, messages: list[dict[str, str]]) -> Candidate:
        try:
            payload = self._chat_json_messages(messages, model=self.settings.effective_codegen_model)
        except LlmResponseFormatError:
            # Map malformed JSON responses into the bounded SCHEMA_INVALID self-heal path.
            return Candidate.model_validate({})
        if payload.get("type") == "json_object" and "python" in payload:
            payload.pop("type", None)
        source = payload.get("python")
        if isinstance(source, str) and not source.strip():
            payload["python"] = ""
        return Candidate.model_validate(payload)

    def generate_code(self, codegen_in: CodegenIn) -> Candidate:
        return self._generate(self._build_request_messages(codegen_in))

    def heal_code(self, heal_in: HealIn) -> Candidate:
        return self._generate(self._build_request_messages(heal_in))
