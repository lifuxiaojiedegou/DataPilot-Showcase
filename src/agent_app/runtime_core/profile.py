"""Bounded tabular profiling shared by the sandbox image and host tests."""

import re
from collections.abc import Mapping, Sequence
from contextlib import closing
from dataclasses import dataclass
from datetime import date, datetime, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path

from .tabular import (
    CSV_PARSER_PROFILES as CSV_PARSER_PROFILES,
    MAX_CELLS as MAX_CELLS,
    MAX_COLUMNS as MAX_COLUMNS,
    MAX_ROWS as MAX_ROWS,
    SUPPORTED_PARSER_PROFILES as SUPPORTED_PARSER_PROFILES,
    XLSX_PARSER_PROFILES as XLSX_PARSER_PROFILES,
    TabularInputError,
    TabularLimitError,
    _HEADER_CONTROLS,
    iter_tabular_rows,
)

PROFILE_VERSION = "v3"

_INTEGER = re.compile(r"[+-]?(0|[1-9][0-9]*)")
_LEADING_ZERO_CODE = re.compile(r"[+-]?0[0-9]+")
_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")
_TIMESTAMP = re.compile(r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}")
_NUMERIC_KINDS = {"integer", "decimal"}
_COLUMN_ID = re.compile(r"c(0[1-9]|[1-9][0-9]*)")


class ProfileInputError(ValueError):
    """The tabular input could not be parsed."""


class ProfileLimitError(ValueError):
    """The input exceeded a profiling limit."""


def normalize_text_columns(text_columns: Sequence[str] | None) -> tuple[str, ...]:
    if text_columns is None:
        return ()
    if not isinstance(text_columns, Sequence) or isinstance(text_columns, (str, bytes)):
        raise ProfileInputError("Text columns must be a sequence of column IDs")
    if len(text_columns) > 64:
        raise ProfileInputError("Text columns must contain at most 64 column IDs")
    if any(not isinstance(value, str) or not _COLUMN_ID.fullmatch(value) for value in text_columns):
        raise ProfileInputError("Invalid text column ID")
    def index_key(value: str) -> tuple[int, str, str]:
        digits = value[1:].lstrip("0")
        return len(digits), digits, value

    return tuple(sorted(set(text_columns), key=index_key))


def normalize_published_at_column(value: str | None) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or len(value) != 3 or not _COLUMN_ID.fullmatch(value):
        raise ProfileInputError("Invalid disclosure date column ID")
    return value


_PERIOD_END_SEP = re.compile(r"[\s_-]+")


def is_period_end_label(label: object) -> bool:
    return isinstance(label, str) and _PERIOD_END_SEP.sub("_", label.strip().casefold()) == "period_end"


def validate_published_at_column_override(
    published_at_column: str | None,
    columns: Sequence[Mapping[str, object]],
    text_columns: Sequence[str] = (),
) -> None:
    if published_at_column is None:
        return
    column_id = normalize_published_at_column(published_at_column)
    normalized_text_columns = normalize_text_columns(text_columns)
    column = next((column for column in columns if column.get("id") == column_id), None)
    if column is None:
        raise ProfileInputError(f"Unknown disclosure date column: {column_id}")
    if is_period_end_label(column.get("label")):
        raise ProfileInputError("Disclosure date column cannot be period_end")
    if column_id in normalized_text_columns:
        raise ProfileInputError("Disclosure date column cannot also be locked as text")
    if column.get("kind") not in ("date", "timestamp"):
        raise ProfileInputError("Disclosure date column must have date or timestamp kind")


def resolve_disclosure_column(
    columns: Sequence[Mapping[str, object]] | Sequence[object],
    explicit_column: str | None = None,
) -> str | None:
    for column in columns:
        if isinstance(column, Mapping):
            label, column_id = column.get("label"), column.get("id")
        else:
            label, column_id = getattr(column, "label", None), getattr(column, "id", None)
        if explicit_column is not None:
            if column_id == explicit_column:
                return None if is_period_end_label(label) else explicit_column
        elif isinstance(label, str) and label.strip().casefold() == "published_at" and isinstance(column_id, str):
            return column_id
    return explicit_column


def parse_disclosure_instant(value: object) -> datetime:
    """Parse a profiled date or timestamp into a UTC-normalized datetime."""
    if not isinstance(value, str):
        raise ValueError("Invalid disclosure date")
    stripped = value.strip()
    if _DATE.fullmatch(stripped):
        parsed_date = date.fromisoformat(stripped)
        return datetime(parsed_date.year, parsed_date.month, parsed_date.day, tzinfo=timezone.utc)
    if _TIMESTAMP.match(stripped):
        parsed_dt = datetime.fromisoformat(stripped)
        return parsed_dt.replace(tzinfo=timezone.utc) if parsed_dt.tzinfo is None else parsed_dt.astimezone(timezone.utc)
    raise ValueError("Invalid disclosure date")


def canonical_disclosure_value(value: object) -> str | None:
    if value is None:
        return None
    try:
        return parse_disclosure_instant(value).isoformat()
    except (OverflowError, ValueError):
        return None


def profile_cache_version(
    header_row: int = 1,
    text_columns: Sequence[str] | None = None,
    *,
    base_version: str = PROFILE_VERSION,
) -> str:
    normalized = normalize_text_columns(text_columns)
    if header_row == 1 and not normalized:
        return base_version
    return f"{base_version}:h{header_row}:t{','.join(normalized)}"


def validate_text_column_overrides(text_columns: Sequence[str], column_count: int) -> None:
    valid_ids = {f"c{index:02d}" for index in range(1, column_count + 1)}
    unknown = [column_id for column_id in text_columns if column_id not in valid_ids]
    if unknown:
        raise ProfileInputError(f"Unknown text column override: {', '.join(unknown)}")


def _classify_cell(cell: str) -> tuple[str, str | None]:
    if _INTEGER.fullmatch(cell):
        return "integer", None
    if _LEADING_ZERO_CODE.fullmatch(cell):
        return "text", None
    if _DATE.fullmatch(cell):
        try:
            date.fromisoformat(cell)
        except ValueError:
            return "unknown", "invalid_dates"
        return "date", None
    if _TIMESTAMP.match(cell):
        try:
            datetime.fromisoformat(cell)
        except ValueError:
            return "unknown", "invalid_dates"
        return "timestamp", None
    if cell.lower() in {"true", "false"}:
        return "boolean", None
    try:
        number = Decimal(cell)
    except InvalidOperation:
        return "text", None
    return ("decimal", None) if number.is_finite() else ("unknown", "non_finite_values")


@dataclass
class _ColumnStats:
    label: str
    forced_text: bool = False
    null_count: int = 0
    parse_errors: int = 0
    kind: str = "unknown"
    min_date: str | None = None
    max_date: str | None = None

    def add(self, cell: str, issues: set[str]) -> None:
        stripped = cell.strip()
        if not stripped:
            self.null_count += 1
            return
        if self.forced_text:
            return
        kind, issue = _classify_cell(stripped)
        if issue is not None:
            self.parse_errors += 1
            self.null_count += 1
            issues.add(issue)
        elif self.kind == "unknown" or self.kind == kind:
            self.kind = kind
        elif self.kind in _NUMERIC_KINDS and kind in _NUMERIC_KINDS:
            self.kind = "decimal"
        else:
            self.kind = "text"

        if kind in ("date", "timestamp"):
            # Classification already validated the ISO date prefix, including on timestamps.
            calendar_date = stripped[:10]
            if self.min_date is None or calendar_date < self.min_date:
                self.min_date = calendar_date
            if self.max_date is None or calendar_date > self.max_date:
                self.max_date = calendar_date


def profile_dataset_path(
    path: Path,
    *,
    dataset_id: str,
    profile_id: str,
    parser_profile_id: str = "csv_utf8_v1",
    sheet: str | None = None,
    header_row: int = 1,
    text_columns: Sequence[str] = (),
    published_at_column: str | None = None,
) -> dict:
    normalized_text_columns = normalize_text_columns(text_columns)
    issues: set[str] = set()
    row_count = 0
    total_cells = 0
    try:
        with closing(iter_tabular_rows(
            path, parser_profile_id=parser_profile_id, sheet=sheet, header_row=header_row,
        )) as reader:
            header = next(reader, None)
            if not header:
                raise ProfileInputError("CSV header is missing or empty")
            col_count = len(header)
            if col_count > MAX_COLUMNS:
                raise ProfileLimitError(f"Column count exceeds {MAX_COLUMNS}")
            validate_text_column_overrides(normalized_text_columns, col_count)
            if len(set(header)) != col_count:
                issues.add("duplicate_headers")
            columns = []
            for index, label in enumerate(header, 1):
                forced_text = f"c{index:02d}" in normalized_text_columns
                columns.append(_ColumnStats(
                    _HEADER_CONTROLS.sub(" ", label).strip()[:128],
                    forced_text=forced_text, kind="text" if forced_text else "unknown",
                ))
            if any(not column.label for column in columns):
                issues.add("blank_header")

            for row in reader:
                if row_count >= MAX_ROWS:
                    raise ProfileLimitError(f"Row count exceeds {MAX_ROWS}")
                field_count = len(row)
                if field_count > MAX_COLUMNS:
                    raise ProfileLimitError(f"Row field count exceeds {MAX_COLUMNS}")
                total_cells += max(col_count, field_count)
                if total_cells > MAX_CELLS:
                    raise ProfileLimitError(f"Total cells exceed {MAX_CELLS}")
                row_count += 1
                if field_count != col_count:
                    issues.add("ragged_rows")
                    if field_count > col_count:
                        columns[-1].parse_errors += field_count - col_count
                        issues.update(cell.issue for cell in row[col_count:] if cell.issue is not None)
                    else:
                        for column in columns[field_count:]:
                            column.null_count += 1
                            column.parse_errors += 1
                for column, cell in zip(columns, row):
                    if cell.issue is None:
                        column.add(cell.text, issues)
                    else:
                        column.null_count += 1
                        column.parse_errors += 1
                        issues.add(cell.issue)
    except TabularInputError as exc:
        raise ProfileInputError(str(exc)) from exc
    except TabularLimitError as exc:
        raise ProfileLimitError(str(exc)) from exc

    if row_count == 0:
        issues.add("empty_dataset")
    profiled_columns = []
    for index, column in enumerate(columns, 1):
        profiled_column = {
            "id": f"c{index:02d}",
            "label": column.label,
            "kind": column.kind,
            "nullable": column.null_count > 0,
            "null_count": column.null_count,
            "parse_errors": column.parse_errors,
            "dataset_id": dataset_id,
        }
        if column.kind in ("date", "timestamp") and column.min_date is not None and column.max_date is not None:
            profiled_column.update(min_date=column.min_date, max_date=column.max_date)
        profiled_columns.append(profiled_column)
    validate_published_at_column_override(published_at_column, profiled_columns, normalized_text_columns)
    return {
        "profile_id": profile_id,
        "dataset_id": dataset_id,
        "row_count": row_count,
        "columns": profiled_columns,
        "issue_codes": sorted(issues)[:32],
    }


def profile_csv_path(csv_path: Path, *, dataset_id: str, profile_id: str) -> dict:
    return profile_dataset_path(
        csv_path, dataset_id=dataset_id, profile_id=profile_id, parser_profile_id="csv_utf8_v1",
    )
