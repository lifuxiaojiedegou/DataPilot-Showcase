"""Deterministic tabular execution for the audited DSL operations."""

import json
import math
import operator
import re
from bisect import bisect_right
from collections import Counter
from collections.abc import Callable
from contextlib import closing
from dataclasses import dataclass, replace
from datetime import date, datetime, time, timezone
from decimal import MAX_EMAX, MIN_EMIN, Context, Decimal, InvalidOperation, ROUND_HALF_EVEN, localcontext
from hashlib import sha256
from pathlib import Path
from typing import TypeVar

from .metrics import (
    DSL_ENGINE_VERSION as DSL_ENGINE_VERSION,
    METRIC_REGISTRY,
    MetricPrecisionError,
    calculate_row,
    calculate_series,
    metric_output_kind,
)
from .profile import (
    _HEADER_CONTROLS,
    _INTEGER,
    ProfileInputError,
    _classify_cell,
    canonical_disclosure_value,
    is_period_end_label,
    resolve_disclosure_column,
    validate_published_at_column_override,
)
from .tabular import (
    MAX_CELLS,
    MAX_COLUMNS,
    MAX_ROWS,
    XLSX_PARSER_PROFILES,
    TabularCell,
    TabularInputError,
    TabularLimitError,
    format_timestamp,
    iter_tabular_rows,
    source_column,
    source_value,
)


MAX_OUTPUT_ROWS = 1_000
render_bar_chart: Callable[[dict, Path], None] | None = None
_DATASET_ID = re.compile(r"[a-z][a-z0-9_-]{0,63}")
_UNAVAILABLE_PRIOR_REASONS = {"unpublished_prior_period", "currency_mismatch"}
_PERIOD_PATTERNS = {
    "quarter": re.compile(r"([0-9]{4})-?Q([1-4])"),
    "month": re.compile(r"([0-9]{4})-(0[1-9]|1[0-2])"),
    "year": re.compile(r"([0-9]{4})"),
}
_COMPARISONS = {
    "eq": operator.eq, "ne": operator.ne, "lt": operator.lt,
    "lte": operator.le, "gt": operator.gt, "gte": operator.ge,
    "in": lambda value, choices: value in choices,
}

Cell = int | Decimal | str | date | datetime | bool | None
_SortableRow = TypeVar("_SortableRow")


class DslExecutionError(ValueError):
    """The ticket or source data could not be executed."""


class DslInputError(DslExecutionError):
    """The input dataset could not be decoded or parsed."""


class DslLimitError(DslExecutionError):
    """Execution exceeded an audited limit."""


class _ExcelTimestamp(datetime):
    """A datetime that retains the source format for output serialization."""

    __slots__ = ()


@dataclass(slots=True)
class _Row:
    cells: dict[str, Cell]
    sample_sizes: dict[str, int] | None = None
    source_key: tuple[str, int] | None = None
    reason_codes: dict[str, str] | None = None
    published_at: date | datetime | None = None
    entity_id: Cell = None
    currency: Cell = None


@dataclass(slots=True)
class _Table:
    kinds: dict[str, str]
    rows: list[_Row]
    removed_rows: tuple[_Row, ...] = ()
    has_published_at: bool = False
    has_period_end: bool = False
    has_company_id: bool = False
    has_currency: bool = False
    published_at_columns: frozenset[str] = frozenset()


def _parse_cell(cell: str, kind: str, *, is_xlsx: bool = False, forced_text: bool = False) -> Cell:
    stripped = cell.strip()
    if not stripped or kind == "unknown":
        return None
    if kind == "text" and forced_text:
        return cell
    if kind == "integer" and _INTEGER.fullmatch(stripped):
        return int(stripped)
    if kind == "decimal":
        try:
            value = Decimal(stripped)
        except InvalidOperation:
            pass
        else:
            return value if value.is_finite() else None
    try:
        if kind == "date":
            value = date.fromisoformat(stripped)
            if value.isoformat() == stripped:
                return value
        if kind == "timestamp":
            timestamp_type = _ExcelTimestamp if is_xlsx else datetime
            return timestamp_type.fromisoformat(stripped)
    except ValueError:
        return None
    if kind == "boolean" and stripped.lower() in {"true", "false"}:
        return stripped.lower() == "true"
    if _classify_cell(stripped)[1] is not None:
        return None
    if kind == "text":
        return cell
    raise DslExecutionError("Input cell does not match its frozen kind")


def _load_dataset(
    in_dir: Path, dataset: dict, profile: dict, *, cell_budget_remaining: int,
) -> tuple[_Table, int]:
    dataset_id = dataset["id"]
    if not _DATASET_ID.fullmatch(dataset_id) or profile["dataset_id"] != dataset_id:
        raise DslExecutionError("Invalid frozen dataset identifier")
    kinds = {item["id"]: item["kind"] for item in profile["columns"]}
    text_columns = set(dataset.get("text_columns") or ())
    label_columns = {item["label"].strip().casefold(): item["id"] for item in profile["columns"]}
    explicit_column = dataset.get("published_at_column")
    if explicit_column is not None:
        try:
            validate_published_at_column_override(explicit_column, profile["columns"], tuple(text_columns))
        except ProfileInputError as exc:
            message = str(exc)
            raise DslExecutionError(f"Frozen {message[0].lower()}{message[1:]}" if message else "Invalid frozen disclosure date column") from exc
    published_column = resolve_disclosure_column(profile["columns"], explicit_column)
    period_end_column = next((item["id"] for item in profile["columns"] if is_period_end_label(item["label"])), None)
    company_column = label_columns.get("company_id")
    currency_column = label_columns.get("currency")
    if list(kinds) != [f"c{index:02d}" for index in range(1, len(kinds) + 1)]:
        raise DslExecutionError("Frozen profile column positions are invalid")
    parser_profile_id = dataset["parser_profile_id"]
    is_xlsx = parser_profile_id in XLSX_PARSER_PROFILES
    extension = "xlsx" if is_xlsx else "csv"
    source_name = "Worksheet" if is_xlsx else "CSV"
    rows = []
    cells_consumed = 0
    try:
        reader = iter_tabular_rows(
            in_dir / f"{dataset_id}.{extension}",
            parser_profile_id=parser_profile_id,
            sheet=dataset.get("sheet"),
            header_row=dataset.get("header_row", 1),
        )
        with closing(reader):
            header = next(reader, None)
            if header and len(header) > MAX_COLUMNS:
                raise DslLimitError(f"Column count exceeds {MAX_COLUMNS}")
            labels = [_HEADER_CONTROLS.sub(" ", label).strip()[:128] for label in header or ()]
            if not header or labels != [column["label"] for column in profile["columns"]]:
                raise DslExecutionError(f"{source_name} header does not match the frozen profile")
            for row_index, cells in enumerate(reader):
                cells_consumed += max(len(kinds), len(cells))
                if len(rows) >= MAX_ROWS or cells_consumed > cell_budget_remaining:
                    raise DslLimitError(f"{source_name} exceeds the execution row or cell limit")
                if len(cells) > MAX_COLUMNS:
                    raise DslLimitError(f"Row field count exceeds {MAX_COLUMNS}")
                if len(cells) > len(kinds):
                    raise DslExecutionError(f"{source_name} row does not match the frozen profile width")
                cells.extend([TabularCell("")] * (len(kinds) - len(cells)))
                parsed = {
                    column: _parse_cell(
                        cell.text, kind, is_xlsx=is_xlsx, forced_text=column in text_columns,
                    ) if cell.issue is None else None
                    for (column, kind), cell in zip(kinds.items(), cells)
                }
                published_at = parsed.get(published_column)
                rows.append(_Row(
                    parsed, source_key=(dataset_id, row_index),
                    published_at=published_at if isinstance(published_at, date) else None,
                    entity_id=parsed.get(company_column), currency=parsed.get(currency_column),
                ))
    except TabularInputError as exc:
        raise DslInputError(str(exc)) from exc
    except TabularLimitError as exc:
        raise DslLimitError(str(exc)) from exc
    if len(rows) != profile["row_count"]:
        raise DslExecutionError(f"{source_name} row count does not match the frozen profile")
    return _Table(
        kinds, rows, has_published_at=published_column is not None, has_period_end=period_end_column is not None,
        has_company_id=company_column is not None, has_currency=currency_column is not None,
        published_at_columns=frozenset({published_column}) if published_column is not None else frozenset(),
    ), cells_consumed


def _operand(value, kind: str):
    if kind in {"integer", "decimal"}:
        return Decimal(str(value))
    if kind == "date":
        return date.fromisoformat(value)
    if kind == "timestamp":
        return datetime.fromisoformat(value)
    return value


def _predicates(filters: list[dict], kinds: dict[str, str]) -> list[tuple]:
    predicates = []
    for item in filters:
        column, op, value = item["column_id"], item["operator"], item["value"]
        kind = kinds[column]
        if op == "in":
            value = tuple(_normalize_cell_key(_operand(choice, kind)) for choice in value)
        elif value is not None:
            value = _normalize_cell_key(_operand(value, kind))
        predicates.append((column, op, value))
    return predicates


def _matches(row: _Row, predicates: list[tuple]) -> bool:
    for column, op, operand in predicates:
        value = row.cells[column]
        if op == "is_null":
            matched = value is None
        elif op == "is_not_null":
            matched = value is not None
        else:
            matched = value is not None and _COMPARISONS[op](_normalize_cell_key(value), operand)
        if not matched:
            return False
    return True


def _format_decimal(value: Decimal) -> str:
    if not value.is_finite():
        raise DslExecutionError("Cannot encode a non-finite decimal")
    # Check the expanded plain representation before allocating it.
    exponent = value.as_tuple().exponent
    if value.is_zero() and (value.is_signed() or not -62 <= exponent <= 0):
        return "0"
    size = max(1, value.adjusted() + 1) + max(0, -exponent) + (exponent < 0) + value.is_signed()
    if size > 64:
        raise DslLimitError("Plain decimal exceeds 64 characters")
    return format(value, "f")


def _canonical_decimal_for_metric(value: Decimal) -> str:
    if not value.is_finite():
        raise DslExecutionError("Cannot encode a non-finite decimal")
    if value.is_zero():
        return "0"
    whole_digits = max(1, value.adjusted() + 1)
    fractional_limit = 64 - whole_digits - value.is_signed() - 1
    if whole_digits + value.is_signed() > 64:
        raise DslLimitError("Plain decimal exceeds 64 characters")
    exponent = value.as_tuple().exponent
    if exponent < 0 and -exponent > fractional_limit:
        fractional_digits = max(0, fractional_limit)
        with localcontext(Context(prec=65, rounding=ROUND_HALF_EVEN)):
            value = value.quantize(Decimal(1).scaleb(-fractional_digits)).normalize()
            # Rounding may carry into the integer part.
            if not value.is_zero() and value.adjusted() + 1 > whole_digits:
                value = value.quantize(Decimal(1).scaleb(-max(0, fractional_digits - 1))).normalize()
    return "0" if value.is_zero() else _format_decimal(value)


def _decimal_reduce(values: list[Cell], reducer: str, quantile: float | None) -> Decimal:
    numbers = [Decimal(value) for value in values]
    exponent = min(value.as_tuple().exponent for value in numbers)
    adjusted = max(value.adjusted() for value in numbers)
    digits = adjusted - exponent + len(str(len(numbers))) + 1
    precision = max(digits, adjusted + 1, -exponent, 1) + 32
    if precision > 4096:
        raise DslLimitError("Decimal precision exceeds the execution limit")
    with localcontext(Context(prec=precision, rounding=ROUND_HALF_EVEN)):
        if reducer == "sum":
            return sum(numbers, Decimal(0))
        if reducer == "mean":
            mean = (sum(numbers, Decimal(0)) / Decimal(len(numbers))).normalize()
            # Keep the plain representation within 64 characters when its nonzero digits fit.
            fractional_limit = 63 - max(1, mean.adjusted() + 1) - mean.is_signed()
            if -mean.adjusted() <= fractional_limit < -mean.as_tuple().exponent:
                mean = mean.quantize(Decimal(1).scaleb(-fractional_limit)).normalize()
            return mean
        numbers.sort()
        fraction = Decimal("0.5") if reducer == "median" else Decimal(str(quantile))
        rank = fraction * (len(numbers) - 1)
        lower = int(rank)
        if rank == lower:
            return numbers[lower]
        return numbers[lower] + (numbers[lower + 1] - numbers[lower]) * (rank - lower)


def _reduce(rows: list[_Row], item: dict, predicates: list[tuple], *, column_kind: str | None = None) -> tuple[Cell, int]:
    matched = [row for row in rows if _matches(row, predicates)]
    reducer, column = item["reducer"], item["column"]
    if reducer == "count" and item["count_mode"] == "rows":
        return len(matched), len(matched)
    values = [row.cells[column] for row in matched if row.cells[column] is not None]
    sample_size = len(values)
    if reducer == "count":
        return sample_size, sample_size
    if reducer == "count_distinct":
        return len({_normalize_cell_key(value) for value in values}), sample_size
    if not values:
        return None, 0
    if reducer == "min":
        return min(values, key=_normalize_cell_key), sample_size
    if reducer == "max":
        return max(values, key=_normalize_cell_key), sample_size
    if reducer == "sum" and column_kind == "integer":
        return sum(int(value) for value in values), sample_size
    return _decimal_reduce(values, reducer, item["quantile"]), sample_size


def _aggregate(table: _Table, options: dict, *, group_limit: int) -> _Table:
    group_by = options["group_by"]
    group_limit = min(group_limit, MAX_CELLS // (len(group_by) + len(options["aggregations"])))
    groups = {} if group_by else {(): []}
    for row in table.rows:
        key = _group_key(row, group_by)
        groups.setdefault(key, []).append(row)
        if len(groups) > group_limit:
            raise DslLimitError(f"Aggregate exceeds {group_limit} groups")
    items = [(item, _predicates(item["filters"], table.kinds)) for item in options["aggregations"]]
    kinds = {column: table.kinds[column] for column in group_by}
    for item, _ in items:
        reducer = item["reducer"]
        if reducer in {"count", "count_distinct"}:
            kind = "integer"
        elif reducer in {"sum", "min", "max"}:
            kind = table.kinds[item["column"]]
        else:
            kind = "decimal"
        kinds[item["output"]] = kind
    result = []
    for rows in groups.values():
        cells = {column: rows[0].cells[column] for column in group_by}
        sizes = dict.fromkeys(group_by, len(rows))
        for item, predicates in items:
            output = item["output"]
            column_kind = table.kinds[item["column"]] if item["column"] is not None else None
            cells[output], sizes[output] = _reduce(rows, item, predicates, column_kind=column_kind)
        result.append(_Row(cells, sizes, **_group_metadata(table, rows)))
    return replace(
        table, kinds=kinds, rows=result, removed_rows=(),
        published_at_columns=table.published_at_columns & frozenset(group_by),
    )


def timestamp_sort_key(value: datetime) -> datetime:
    """Normalize timestamps to UTC, interpreting timestamps without offsets as UTC."""
    return value.replace(tzinfo=timezone.utc) if value.tzinfo is None else value.astimezone(timezone.utc)


def _normalize_cell_key(value: Cell) -> Cell:
    return timestamp_sort_key(value) if isinstance(value, datetime) else value


def _sort_rows(
    rows: list[_SortableRow], order_by: list[dict], cell_for: Callable[[_SortableRow, str], Cell | float],
) -> list[_SortableRow]:
    for key in reversed(order_by):
        column = key["column_id"]
        present, missing = [], []
        for row in rows:
            value = cell_for(row, column)
            if value is None:
                missing.append(row)
            else:
                if isinstance(value, datetime):
                    value = timestamp_sort_key(value)
                present.append((value, row))
        present.sort(key=lambda pair: pair[0], reverse=key["direction"] == "desc")
        rows = [row for _, row in present] + missing
    return rows


def _deduplicate(table: _Table, options: dict) -> _Table:
    keys, order_by = options["keys"], options["order_by"]
    groups = {}
    for index, row in enumerate(table.rows):
        key = _group_key(row, keys)
        groups.setdefault(key, []).append((index, row))
    keep_index = 0 if options["keep"] == "first" else -1

    def source_order(entry: tuple[int, _Row]) -> tuple[str, int]:
        index, row = entry
        return row.source_key if row.source_key is not None else ("", index)

    retained = [
        _sort_rows(sorted(rows, key=source_order), order_by, lambda entry, column: entry[1].cells[column])[keep_index]
        for rows in groups.values()
    ]
    retained.sort(key=source_order)
    return replace(table, rows=[row for _, row in retained])


def _fillna(table: _Table, rules: list[dict]) -> tuple[_Table, int, dict[str, int]]:
    replacements = {}
    for rule in rules:
        column, value = rule["column_id"], rule["value"]
        kind = table.kinds[column]
        replacements[column] = int(value) if kind == "integer" else _operand(value, kind)
    affected_rows = 0
    per_column_filled = dict.fromkeys(replacements, 0)

    def fill(row: _Row, *, audit: bool) -> _Row:
        nonlocal affected_rows
        cells = row.cells.copy()
        filled = False
        for column, value in replacements.items():
            if cells[column] is None:
                cells[column] = value
                if audit:
                    per_column_filled[column] += 1
                    filled = True
        affected_rows += filled
        reasons = {column: reason for column, reason in (row.reason_codes or {}).items() if cells[column] is None}
        return replace(row, cells=cells, reason_codes=reasons or None)

    result = replace(
        table, rows=[fill(row, audit=True) for row in table.rows],
        removed_rows=tuple(fill(row, audit=False) for row in table.removed_rows),
    )
    return result, affected_rows, per_column_filled


def _truncate_date_value(value: Cell, unit: str) -> str | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        day = value.date()
    elif type(value) is date:
        day = value
    else:
        raise DslExecutionError("date_trunc requires date or timestamp values")
    if unit == "year":
        return f"{day.year:04d}"
    if unit == "quarter":
        return f"{day.year:04d}-Q{(day.month - 1) // 3 + 1}"
    if unit == "month":
        return f"{day.year:04d}-{day.month:02d}"
    if unit == "week":
        iso_year, iso_week, _ = day.isocalendar()
        return f"{iso_year:04d}-W{iso_week:02d}"
    raise DslExecutionError("Unsupported date_trunc unit")


def _date_trunc(table: _Table, options: dict) -> _Table:
    column_id = options["column_id"]
    unit = options["unit"]
    output = options["output"]
    if output in table.kinds:
        raise DslExecutionError("date_trunc output column already exists")
    if table.kinds.get(column_id) not in {"date", "timestamp"}:
        raise DslExecutionError("date_trunc requires a date or timestamp column")

    def augment(row: _Row) -> _Row:
        return replace(
            row,
            cells={**row.cells, output: _truncate_date_value(row.cells[column_id], unit)},
        )

    return replace(
        table,
        kinds={**table.kinds, output: "text"},
        rows=[augment(row) for row in table.rows],
        removed_rows=tuple(augment(row) for row in table.removed_rows),
    )


def _period_index(value: Cell, unit: str) -> int:
    if type(value) is date:
        year, month = value.year, value.month
        if unit == "quarter":
            return year * 4 + (month - 1) // 3
        if unit == "month":
            return year * 12 + month - 1
        return year
    if type(value) is int and unit == "year" and 1 <= value <= 9999:
        return value
    if isinstance(value, str) and (match := _PERIOD_PATTERNS[unit].fullmatch(value)):
        year = int(match[1])
        if unit == "year":
            return year
        return year * (4 if unit == "quarter" else 12) + int(match[2]) - 1
    raise DslExecutionError("Invalid period format for period_shift")


def _group_key(row: _Row, columns: list[str]) -> tuple[Cell, ...]:
    return tuple(_normalize_cell_key(row.cells[column]) for column in columns)


def _disclosure_key(value: date | datetime) -> datetime:
    return timestamp_sort_key(value if isinstance(value, datetime) else datetime.combine(value, time.min))


def _latest_disclosure(values: list[date | datetime | None]) -> date | datetime | None:
    if not values or None in values:
        return None
    return max(values, key=_disclosure_key)


def _common_cell(values: list[Cell]) -> Cell:
    if values and values[0] is not None and all(value == values[0] for value in values):
        return values[0]
    return None


def _group_metadata(table: _Table, rows: list[_Row]) -> dict:
    return {
        "published_at": _latest_disclosure([row.published_at for row in rows]) if table.has_published_at else None,
        "entity_id": _common_cell([row.entity_id for row in rows]) if table.has_company_id else None,
        "currency": _common_cell([row.currency for row in rows]) if table.has_currency else None,
    }


def _append_aliases(
    row: _Row, prior: _Row | None, aliases: dict[str, str], *, unavailable_reason: str | None = None,
) -> _Row:
    cells = {**row.cells, **{alias: prior.cells[column] if prior else None for alias, column in aliases.items()}}
    sizes = dict(row.sample_sizes or {})
    reasons = dict(row.reason_codes or {})
    if prior is not None:
        prior_sizes, prior_reasons = prior.sample_sizes or {}, prior.reason_codes or {}
        sizes.update({alias: prior_sizes[column] for alias, column in aliases.items() if column in prior_sizes})
        reasons.update({alias: prior_reasons[column] for alias, column in aliases.items() if column in prior_reasons})
    elif unavailable_reason is not None:
        reasons.update(dict.fromkeys(aliases, unavailable_reason))
    return replace(row, cells=cells, sample_sizes=sizes or None, reason_codes=reasons or None)


def _published_by(prior: date | datetime | None, current: date | datetime | None) -> bool:
    if prior is None or current is None:
        return False
    return _disclosure_key(prior) <= _disclosure_key(current)


def _period_shift(table: _Table, options: dict) -> _Table:
    period_column, unit = options["period_column"], options["unit"]
    if period_column in table.published_at_columns:
        raise DslExecutionError("period_shift period_column cannot also be the disclosure date column")
    group_keys, offset = options["group_keys"], options["offset"]
    index, keys = {}, []
    for row in table.rows:
        value = row.cells[period_column]
        period = _period_index(value, unit) if value is not None else None
        group = _group_key(row, group_keys)
        if period is None or None in group:
            keys.append(None)
            continue
        key = group, period
        if key in index:
            raise DslExecutionError("Duplicate group and period in period_shift")
        index[key] = row
        keys.append(key)

    aliases = dict(zip(options["aliases"], options["columns"]))
    kinds = {**table.kinds, **{alias: table.kinds[column] for alias, column in aliases.items()}}
    row_limit = min(MAX_ROWS, MAX_CELLS // len(kinds))
    rows = []
    for row, key in zip(table.rows, keys):
        prior = index.get((key[0], key[1] - offset)) if key is not None else None
        reason = None
        if prior is not None:
            if table.has_company_id and (row.entity_id is None or prior.entity_id != row.entity_id):
                raise DslExecutionError("period_shift cannot match rows across different companies")
            if table.has_published_at and not _published_by(prior.published_at, row.published_at):
                reason = "unpublished_prior_period"
            elif table.has_currency and (row.currency is None or prior.currency != row.currency):
                reason = "currency_mismatch"
            if reason is not None:
                prior = None
        if prior is not None or options["keep_unmatched"]:
            if len(rows) >= row_limit:
                raise DslLimitError("Period shift exceeds the execution row or cell limit")
            rows.append(_append_aliases(row, prior, aliases, unavailable_reason=reason))
    return replace(table, kinds=kinds, rows=rows, removed_rows=())


def _calendar_dates(calendar: dict, tables: dict[str, _Table]) -> list[date]:
    table = tables[calendar["source_step"]]
    column = calendar["date_column"]
    return sorted({row.cells[column] for row in table.rows if row.cells[column] is not None})


def _calendar_diff(table: _Table, options: dict, tables: dict[str, _Table]) -> _Table:
    calendar_dates = _calendar_dates(options["calendar"], tables)
    group_by, date_column = options["group_by"], options["date_column"]
    grouped_rows = {}
    for row in table.rows:
        grouped_rows.setdefault(_group_key(row, group_by), []).append(row)
    kinds = {column: table.kinds[column] for column in group_by} | {date_column: "date"}
    row_limit = min(MAX_ROWS, MAX_CELLS // len(kinds))
    rows = []
    for source_rows in grouped_rows.values():
        present = {row.cells[date_column] for row in source_rows}
        group_cells = {column: source_rows[0].cells[column] for column in group_by}
        metadata = _group_metadata(table, source_rows)
        for day in calendar_dates:
            if day not in present:
                if len(rows) >= row_limit:
                    raise DslLimitError("Calendar difference exceeds the execution row or cell limit")
                rows.append(_Row({**group_cells, date_column: day}, **metadata))
    return replace(
        table, kinds=kinds, rows=rows, removed_rows=(),
        published_at_columns=table.published_at_columns & frozenset(kinds),
    )


def _serialize_audit_value(value: Cell) -> int | str | bool | None:
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, Decimal):
        return str(value)
    return value


def _clean(
    table: _Table, options: dict, value_column: str, tables: dict[str, _Table],
) -> tuple[_Table, int, list[dict]]:
    dates = _calendar_dates(options["calendar"], tables)
    positions = {day: position for position, day in enumerate(dates)}
    multiplier = Decimal(str(options["multiplier"]))
    multiplier_digits = len(multiplier.as_tuple().digits)
    date_column, group_by = options["date_column"], options["group_by"]
    observations = {}
    for row in table.rows:
        position = positions.get(row.cells[date_column])
        value = row.cells[value_column]
        if position is None or value is None:
            continue
        key = _group_key(row, group_by)
        group = observations.setdefault(key, {})
        if position in group:
            raise DslExecutionError("Duplicate observations for the same group and date in spike cleaning")
        observed = Decimal(value)
        precision = max(1, len(observed.as_tuple().digits)) + multiplier_digits
        context = Context(prec=precision, Emax=MAX_EMAX, Emin=MIN_EMIN)
        group[position] = context.multiply(observed, multiplier)
    mark = options["action"] == "mark"
    rows = []
    removed = []
    removed_row_keys = []
    for row in table.rows:
        position = positions.get(row.cells[date_column])
        value = row.cells[value_column]
        is_spike = False
        if position is not None and value is not None:
            key = _group_key(row, group_by)
            group = observations[key]
            previous, following = group.get(position - 1), group.get(position + 1)
            observed = Decimal(value)
            is_spike = previous is not None and following is not None and observed > previous and observed > following
        if mark:
            rows.append(replace(row, cells={**row.cells, "is_spike": is_spike}))
        elif is_spike:
            removed.append(row)
            if len(removed_row_keys) < 100:
                removed_row_keys.append({
                    **{column: _serialize_audit_value(row.cells[column]) for column in group_by},
                    date_column: row.cells[date_column].isoformat(),
                    "source_row": row.source_key[1] if row.source_key is not None else None,
                })
        else:
            rows.append(row)
    kinds = {**table.kinds, "is_spike": "boolean"} if mark else table.kinds
    removed_rows = table.removed_rows + tuple(removed)
    if mark:
        removed_rows = tuple(
            replace(row, cells={**row.cells, "is_spike": None})
            for row in removed_rows
        )
    return replace(table, kinds=kinds, rows=rows, removed_rows=removed_rows), len(removed), removed_row_keys


def _join_key(row: _Row, keys: list[str], time: str) -> tuple[tuple[Cell, ...], date] | None:
    values = _group_key(row, keys)
    when = row.cells[time]
    if when is None or None in values:
        return None
    # Python hashes and compares int and Decimal by exact numeric value.
    return values, timestamp_sort_key(when) if isinstance(when, datetime) else when


def _aligned_metadata(left: _Table, right: _Table, left_row: _Row, right_row: _Row | None) -> dict:
    def values(name: str, left_has_column: bool, right_has_column: bool) -> list[Cell]:
        cells = [getattr(left_row, name)] if left_has_column else []
        if right_has_column:
            cells.append(getattr(right_row, name) if right_row is not None else None)
        return cells

    return {
        "published_at": _latest_disclosure(values("published_at", left.has_published_at, right.has_published_at)),
        "entity_id": _common_cell(values("entity_id", left.has_company_id, right.has_company_id)),
        "currency": _common_cell(values("currency", left.has_currency, right.has_currency)),
    }


def _align(left: _Table, right: _Table, columns: list[str], options: dict) -> tuple[_Table, int]:
    columns = columns or list(right.kinds)
    right_columns = {column: f"right__{column}" for column in columns}
    kinds = {**left.kinds, **{target: right.kinds[source] for source, target in right_columns.items()}}
    row_limit = min(MAX_ROWS, MAX_CELLS // len(kinds))
    right_keys, right_time = options["right_keys"], options["right_time"]
    asof = options["mode"] == "asof_backward"
    enforce_disclosure = (
        right.has_published_at and right.has_period_end and options.get("period_end_override_id") is None
    )
    exact_index, grouped_index = {}, {}
    for row in right.rows:
        if enforce_disclosure and not _published_by(row.published_at, row.cells[right_time]):
            continue
        match_key = _join_key(row, right_keys, right_time)
        if match_key is None:
            continue
        keys, when = match_key
        if asof:
            group = grouped_index.setdefault(keys, {})
            if when in group:
                raise DslExecutionError("Ambiguous right rows at identical as-of time")
            group[when] = row
        else:
            if match_key in exact_index:
                raise DslExecutionError("Exact align matched multiple right rows")
            exact_index[match_key] = row
    if asof:
        sorted_groups = {keys: tuple(zip(*sorted(group.items()))) for keys, group in grouped_index.items()}
        grouped_index.clear()
        tolerance = options["tolerance_calendar_days"]

    left_keys, left_time = options["left_keys"], options["left_time"]
    aliases = {target: source for source, target in right_columns.items()}
    rows = []
    matched_rows = 0
    has_right_metadata = right.has_published_at or right.has_company_id or right.has_currency
    for left_row in left.rows:
        match_key = _join_key(left_row, left_keys, left_time)
        right_row = None
        if match_key is not None:
            if asof:
                keys, when = match_key
                times, matches = sorted_groups.get(keys, ((), ()))
                position = bisect_right(times, when) - 1
                if position >= 0 and times[position] <= when:
                    prior_time = times[position]
                    day_diff = (
                        (when.date() - prior_time.date()).days
                        if isinstance(when, datetime)
                        else (when - prior_time).days
                    )
                    if 0 <= day_diff <= tolerance:
                        right_row = matches[position]
            else:
                right_row = exact_index.get(match_key)
        matched_rows += right_row is not None
        if right_row is None and not options["keep_unmatched"]:
            continue
        if len(rows) >= row_limit:
            raise DslLimitError("Alignment exceeds the execution row or cell limit")
        row = _append_aliases(left_row, right_row, aliases)
        if has_right_metadata:
            row = replace(row, **_aligned_metadata(left, right, left_row, right_row))
        rows.append(row)
    return replace(
        left, kinds=kinds, rows=rows, removed_rows=(),
        has_published_at=left.has_published_at or right.has_published_at,
        has_period_end=left.has_period_end or right.has_period_end,
        has_company_id=left.has_company_id or right.has_company_id,
        has_currency=left.has_currency or right.has_currency,
        published_at_columns=(
            (left.published_at_columns & frozenset(kinds))
            | frozenset(f"right__{col}" for col in right.published_at_columns if f"right__{col}" in kinds)
        ),
    ), matched_rows


def _match_coverage(matched_rows: int, total_left_rows: int) -> str:
    if total_left_rows == 0:
        return "0"
    with localcontext(Context(prec=28, rounding=ROUND_HALF_EVEN)):
        coverage = Decimal(matched_rows) / Decimal(total_left_rows)
        return _format_decimal(coverage.quantize(Decimal("0.000000000001")).normalize())


def _dated_rows(rows: list[_Row], date_column: str, positions: dict | None) -> dict[date, _Row]:
    observations = {}
    for row in rows:
        day = row.cells[date_column]
        if day is None:
            continue
        if positions is not None and day not in positions:
            raise DslExecutionError("Observation date is outside the metric calendar")
        if day in observations:
            raise DslExecutionError("Duplicate observations for the same group and date in metric")
        observations[day] = row
    return observations


def _write_metric_cells(cells, sizes, reasons, call, result, samples) -> None:
    output = call["output"]
    cells[output], sizes[output] = result.value, samples
    if result.reason is not None:
        reasons[output] = result.reason
    for alias, value in zip(call["auxiliary_outputs"], result.auxiliary):
        cells[alias] = value


def _row_metrics(table, columns, calls, kinds, group_by, date_column, dates, positions) -> _Table:
    if len(table.rows) * len(kinds) > MAX_CELLS:
        raise DslLimitError("Row metrics exceed the execution cell limit")
    groups = {}
    if date_column:
        grouped_rows = {}
        for row in table.rows:
            grouped_rows.setdefault(_group_key(row, group_by), []).append(row)
        groups = {key: _dated_rows(rows, date_column, positions) for key, rows in grouped_rows.items()}

    def project(row: _Row) -> _Row:
        cells = {column: row.cells[column] for column in columns}
        input_sizes, input_reasons = row.sample_sizes or {}, row.reason_codes or {}
        sizes = {column: input_sizes[column] for column in columns if column in input_sizes}
        reasons = {column: input_reasons[column] for column in columns if column in input_reasons}
        for call in calls:
            name, fields = call["name"], call["fields"]
            values = tuple(row.cells[column] for column in fields)
            unavailable = next((
                input_reasons[column] for column, value in zip(fields, values)
                if value is None and input_reasons.get(column) in _UNAVAILABLE_PRIOR_REASONS
            ), None)
            if name == "period_return":
                day = row.cells[date_column]
                position = positions.get(day)
                observations = groups.get(_group_key(row, group_by), {})
                prior = observations.get(dates[position - 1]) if position else None
                values = (values[0] if day is not None else None, prior.cells[fields[0]] if prior else None)
                if unavailable is None and prior is not None and values[1] is None:
                    prior_reason = (prior.reason_codes or {}).get(fields[0])
                    if prior_reason in _UNAVAILABLE_PRIOR_REASONS:
                        unavailable = prior_reason
            result = calculate_row(name, values)
            if unavailable is not None:
                result = replace(result, reason=unavailable)
            samples = max(input_sizes.get(column, 1) for column in fields) if result.value is not None else 0
            _write_metric_cells(cells, sizes, reasons, call, result, samples)
        return replace(row, cells=cells, sample_sizes=sizes, reason_codes=reasons or None)

    return replace(
        table, kinds=kinds, rows=[project(row) for row in table.rows],
        removed_rows=tuple(map(project, table.removed_rows)),
        published_at_columns=table.published_at_columns & frozenset(columns),
    )


def _series_metrics(table, calls, kinds, group_by, date_column, dates, positions, group_limit) -> _Table:
    group_limit = min(group_limit, MAX_CELLS // len(kinds))
    groups = {} if group_by else {(): []}
    for row in table.rows:
        groups.setdefault(_group_key(row, group_by), []).append(row)
        if len(groups) > group_limit:
            raise DslLimitError(f"Series metric exceeds {group_limit} groups")

    removed_groups = {}
    if date_column and any(call["name"] in {"cumulative_return", "annualized_return"} for call in calls):
        for row in table.removed_rows:
            removed_groups.setdefault(_group_key(row, group_by), []).append(row)
    output = []
    for key, rows in groups.items():
        cells = {column: rows[0].cells[column] for column in group_by}
        sizes, reasons = {}, {}
        observations = _dated_rows(rows, date_column, positions) if date_column else {}
        removed = removed_groups.get(key, ())
        removed_dates = {row.cells[date_column] for row in removed}
        for call in calls:
            name, fields = call["name"], call["fields"]
            if name == "pearson_correlation":
                x, y = fields
                result = calculate_series(name, pairs=((row.cells[x], row.cells[y]) for row in rows))
            else:
                column = fields[0]
                risk_free = call.get("risk_free")
                rate_column = risk_free["column"] if risk_free is not None else None
                result = calculate_series(
                    name, observations={day: row.cells[column] for day, row in observations.items()},
                    dates=dates, positions=positions, removed_dates=removed_dates, removed_count=len(removed),
                    k=call.get("periods_per_year"), risk_free=risk_free["method"] if risk_free else None,
                    rates={day: row.cells[rate_column] for day, row in observations.items()} if rate_column else None,
                    nonpositive=any(
                        row.cells[column] is not None and row.cells[column] <= 0 for row in observations.values()
                    ),
                )
            _write_metric_cells(cells, sizes, reasons, call, result, result.samples)
        output.append(_Row(cells, sizes, reason_codes=reasons or None, **_group_metadata(table, rows)))
    return replace(
        table, kinds=kinds, rows=output, removed_rows=(),
        published_at_columns=table.published_at_columns & frozenset(group_by),
    )


def _metrics(table: _Table, columns: list[str], options: dict, tables: dict[str, _Table], *, group_limit: int) -> _Table:
    calls = options["metrics"]
    mode = METRIC_REGISTRY[calls[0]["name"]].mode
    group_by, date_column = options.get("group_by", []), options.get("date_column")
    calendar = options.get("calendar")
    dates = _calendar_dates(calendar, tables) if calendar is not None else []
    positions = {day: position for position, day in enumerate(dates)} if calendar is not None else None
    kinds = {column: table.kinds[column] for column in (columns if mode == "row" else group_by)}
    for call in calls:
        name = call["name"]
        kinds[call["output"]] = metric_output_kind(name, (table.kinds[column] for column in call["fields"]))
        kinds.update(zip(call["auxiliary_outputs"], METRIC_REGISTRY[name].aux_kinds))
    try:
        if mode == "row":
            return _row_metrics(table, columns, calls, kinds, group_by, date_column, dates, positions)
        return _series_metrics(table, calls, kinds, group_by, date_column, dates, positions, group_limit)
    except MetricPrecisionError as exc:
        raise DslLimitError(str(exc)) from exc


def _run_step(
    tables: dict[str, _Table], step: dict, *, aggregate_group_limit: int, step_audit: list[dict] | None,
) -> _Table:
    op, options = step["op"], step["options"]
    table = tables[step["inputs"][0]]
    if op == "filter":
        predicates = _predicates(options["filters"], table.kinds)
        return replace(
            table, rows=[row for row in table.rows if _matches(row, predicates)],
            removed_rows=tuple(row for row in table.removed_rows if _matches(row, predicates)),
        )
    if op == "select":
        columns = step["columns"]

        def project(row: _Row) -> _Row:
            sizes = {column: size for column, size in (row.sample_sizes or {}).items() if column in kinds}
            reasons = {column: reason for column, reason in (row.reason_codes or {}).items() if column in kinds}
            return replace(row, cells={column: row.cells[column] for column in columns},
                           sample_sizes=sizes or None, reason_codes=reasons or None)

        kinds = {column: table.kinds[column] for column in columns}
        return replace(
            table, kinds=kinds, rows=[project(row) for row in table.rows],
            removed_rows=tuple(map(project, table.removed_rows)),
            published_at_columns=table.published_at_columns & frozenset(columns),
        )
    if op == "sort":
        return replace(
            table, rows=_sort_rows(table.rows, options["order_by"], lambda row, column: row.cells[column]),
        )
    if op == "aggregate":
        return _aggregate(table, options, group_limit=aggregate_group_limit)
    if op == "deduplicate":
        return _deduplicate(table, options["deduplicate"])
    if op == "period_shift":
        return _period_shift(table, options["period_shift"])
    if op == "date_trunc":
        return _date_trunc(table, options["date_trunc"])
    if op == "fillna":
        result, affected_rows, per_column_filled = _fillna(table, options["fill"])
        if step_audit is not None:
            step_audit.append({
                "step_id": step["id"], "op": op, "affected_rows": affected_rows,
                "per_column_filled": per_column_filled,
            })
        return result
    if op == "calendar_diff":
        return _calendar_diff(table, options, tables)
    if op == "clean":
        cleaning = options["cleaning"]
        result, removed_count, removed_row_keys = _clean(table, cleaning, step["columns"][0], tables)
        if step_audit is not None and cleaning["action"] == "remove":
            step_audit.append({
                "step_id": step["id"], "op": op, "action": "remove",
                "removed_count": removed_count, "removed_row_keys": removed_row_keys,
            })
        return result
    if op == "align":
        alignment = options["alignment"]
        result, matched_rows = _align(table, tables[step["inputs"][1]], step["columns"], alignment)
        if step_audit is not None and alignment["mode"] == "asof_backward":
            total_left_rows = len(table.rows)
            step_audit.append({
                "step_id": step["id"], "op": op, "mode": "asof_backward",
                "total_left_rows": total_left_rows, "matched_rows": matched_rows,
                "unmatched_rows": total_left_rows - matched_rows,
                "match_coverage": _match_coverage(matched_rows, total_left_rows),
            })
        return result
    if op == "metric":
        return _metrics(table, step["columns"], options, tables, group_limit=aggregate_group_limit)
    raise DslExecutionError("Unsupported DSL operation")


def _field_value(value: Cell, field: dict, *, canonical: str | None = None):
    if value is None:
        if not field["nullable"]:
            raise DslExecutionError("Non-nullable output field has no value")
        return None
    kind = field["type"]
    if kind == "integer" and type(value) is int:
        return value
    if kind == "decimal" and type(value) in {int, Decimal}:
        return canonical if canonical is not None else _format_decimal(Decimal(value))
    if kind == "number" and type(value) in {int, Decimal}:
        number = float(canonical) if canonical is not None else float(value)
        if math.isfinite(number):
            return number
    if kind == "string":
        if isinstance(value, str):
            return value
        if isinstance(value, _ExcelTimestamp):
            return format_timestamp(value)
        if isinstance(value, date):
            return value.isoformat()
    if kind == "boolean" and type(value) is bool:
        return value
    raise DslExecutionError("Computed value does not match its output field type")


def _write_json(path: Path, data: dict) -> None:
    path.write_bytes(json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode())


def _artifact(path: Path, artifact_id: str, source_step_id: str, **details) -> dict:
    payload = path.read_bytes()
    return {
        "id": artifact_id, "sha256": sha256(payload).hexdigest(), "bytes": len(payload),
        "media_type": "image/png" if path.suffix == ".png" else "application/json",
        "source_step_id": source_step_id, **details,
    }


def _metric(row: _Row, field: dict, source: str, *, default_reason: str = "no_valid_rows") -> dict:
    column = field["source_field"]
    value = row.cells[column]
    if value is not None and type(value) not in {int, Decimal}:
        raise DslExecutionError("Scalar metrics require numeric fields")
    format_value = _canonical_decimal_for_metric if field["type"] == "number" else _format_decimal
    unit = field["unit"]
    return {
        "metric_id": field["field"], "function_version": DSL_ENGINE_VERSION,
        "canonical_value": None if value is None else format_value(Decimal(value)),
        "unit": "unitless" if unit is None else unit.lower(),
        "currency": "CNY" if unit == "CNY" else None, "period": None,
        "row_count": (row.sample_sizes or {}).get(column, int(value is not None)),
        "basis_id": "basis", "source_step_id": source,
        "status": "unavailable" if value is None else "ok",
        "reason_code": (row.reason_codes or {}).get(column, default_reason) if value is None else None,
    }


def _write_outputs(
    ticket: dict,
    result: dict,
    table: _Table,
    out_dir: Path,
    step_audit: list[dict],
    *,
    boundary_outcome: dict | None = None,
    render_chart: Callable[[dict, Path], None] | None = None,
) -> None:
    source, kind, fields = result["source"], result["kind"], result["fields"]
    if boundary_outcome is None and kind == "decision":
        raise DslExecutionError("Boundary rule did not trigger for decision output")
    effective_kind = "decision" if boundary_outcome is not None else kind
    output = (
        {"kind": "decision", "status": boundary_outcome["status"], "reason_code": boundary_outcome["reason_code"]}
        if boundary_outcome is not None else {"kind": kind, "status": "ok"}
    )
    metrics, tables, charts = [], [], []
    total = len(table.rows)
    rows = table.rows
    if effective_kind in {"table", "chart"} and result["order_by"]:
        fields_by_name = {field["field"]: field for field in fields}

        def output_sort_value(row: _Row, name: str) -> Cell | float:
            field = fields_by_name[name]
            value = row.cells[field["source_field"]]
            return _field_value(value, field) if field["type"] == "number" else value

        rows = _sort_rows(rows, result["order_by"], output_sort_value)
    if effective_kind in {"scalar", "decision"}:
        scalar = {}
        if fields:
            if total != 1:
                raise DslExecutionError("Scalar or decision result with fields requires exactly one row")
            row = rows[0]
            default_reason = boundary_outcome["reason_code"] if boundary_outcome is not None else "no_valid_rows"
            for field in fields:
                column = field["source_field"]
                value = row.cells[column]
                canonical = None
                row_count = (row.sample_sizes or {}).get(column, int(value is not None))
                if field["type"] in {"integer", "decimal", "number"}:
                    fact = _metric(row, field, source, default_reason=default_reason)
                    metrics.append(fact)
                    canonical = fact["canonical_value"]
                scalar[field["field"]] = {
                    "value": _field_value(value, field, canonical=canonical), "unit": field["unit"], "row_count": row_count,
                }
        output["fields"] = scalar
    elif effective_kind == "table":
        output.update(total_rows=total, truncated=total > MAX_OUTPUT_ROWS)
        path = out_dir / "table.json"
        units = {field["field"]: field["unit"] for field in fields if field["unit"] is not None}
        published_rows = []
        diagnostics = []
        for index, row in enumerate(rows[:MAX_OUTPUT_ROWS]):
            values = {field["field"]: _field_value(row.cells[field["source_field"]], field) for field in fields}
            published_rows.append(values)
            if row.reason_codes:
                for field in fields:
                    name = field["field"]
                    reason = row.reason_codes.get(field["source_field"])
                    if values[name] is None and reason is not None:
                        diagnostics.append({
                            "row_index": index, "key": {key: values[key] for key in result["key_columns"]},
                            "field": name, "reason_code": reason,
                        })
        if diagnostics:
            step_audit.append({"step_id": source, "op": "metric_diagnostics", "unavailable_cells": diagnostics})
        _write_json(path, {
            "columns": {
                field["field"]: {"type": field["type"], **({"unit": field["unit"]} if field["unit"] is not None else {})}
                for field in fields
            },
            "key_columns": result["key_columns"], "units": units,
            "total_rows": total, "truncated": output["truncated"],
            "rows": published_rows,
        })
        tables.append(_artifact(path, "table", source))
    elif effective_kind == "chart":
        if total > MAX_OUTPUT_ROWS:
            raise DslLimitError("Bar chart exceeds 1000 points")
        chart = result["chart"]
        if not total or chart["kind"] != "bar":
            raise DslExecutionError("M1 charts require non-empty bar data")
        x_field, y_field = (
            next(field for field in fields if field["source_field"] == chart[axis])
            for axis in ("x", "y")
        )
        x, y = x_field["field"], y_field["field"]
        points = [
            {x: _field_value(row.cells[chart["x"]], x_field), y: _field_value(row.cells[chart["y"]], y_field)}
            for row in rows
        ]
        if any(point[x] is None or point[y] is None for point in points):
            raise DslExecutionError("Bar chart requires non-null coordinates")
        plot_data = {"type": "bar", "x": x, "y": y, "series_column": None, "unit": y_field["unit"], "points": points}
        plot_path, image_path = out_dir / "plot-data.json", out_dir / "chart.png"
        renderer = render_chart if render_chart is not None else render_bar_chart
        if renderer is None:
            raise DslExecutionError("Bar charts require a renderer")
        renderer(plot_data, image_path)
        _write_json(plot_path, plot_data)
        output.update(type="bar", x=x, y=y, point_count=total)
        tables.append(_artifact(plot_path, "plot_data", source))
        charts.append(_artifact(image_path, "chart", source, source_table_id="plot_data", chart_spec=chart))
    else:
        raise DslExecutionError("Unsupported DSL result kind")
    _write_json(out_dir / "result.json", {
        "schema_version": "rfc_0_2", "run_id": ticket["run_id"],
        "dataset_hashes": [dataset["sha256"] for dataset in ticket["datasets"]],
        "plan_sha256": ticket["plan_sha256"], "engine_digest": "0" * 64,
        "metrics": metrics, "tables": tables, "charts": charts,
        "warnings": list(ticket["basis_card"].get("warning_codes", [])),
        "verification_level": "verified_dsl", "basis_card": ticket["basis_card"],
        "boundary": boundary_outcome, "output": output, "step_audit": step_audit,
    })


def _step_sources(step: dict) -> list[str]:
    sources = list(step["inputs"])
    if step["op"] == "calendar_diff" or (step["op"] == "metric" and "calendar" in step["options"]):
        sources.append(step["options"]["calendar"]["source_step"])
    elif step["op"] == "clean":
        sources.append(step["options"]["cleaning"]["calendar"]["source_step"])
    return sources


def reachable_source_ids(plan: dict) -> set[str]:
    sources = {plan["result"]["source"]}
    for step in reversed(plan["steps"]):
        if step["id"] in sources:
            sources.update(_step_sources(step))
    return sources


def _is_row_preserving_post_aggregate(step: dict) -> bool:
    op, options = step["op"], step["options"]
    if op == "metric":
        return METRIC_REGISTRY[options["metrics"][0]["name"]].mode == "row"
    if op == "period_shift":
        return options["period_shift"]["keep_unmatched"]
    return op in {"select", "sort", "fillna", "date_trunc"} or (op == "clean" and options["cleaning"]["action"] == "mark")


def _published_source(plan: dict) -> str | None:
    result = plan["result"]
    if result["kind"] not in {"table", "chart"}:
        return None
    source = result["source"]
    for step in reversed(plan["steps"]):
        if step["id"] == source:
            if not _is_row_preserving_post_aggregate(step):
                break
            source = step["inputs"][0]
    return source


def _write_xlsx_disclosure_audit(ticket: dict, in_dir: Path, out_dir: Path) -> None:
    dataset, = ticket["datasets"]
    audit = ticket["xlsx_disclosure_audit"]
    fields = audit["fields"]
    date_fields = {"period_end", "published_at"}
    pending = {}
    for index, entry in enumerate(audit["pending"]):
        values = tuple(canonical_disclosure_value(entry[name]) if name in date_fields else entry[name] for name in fields)
        if None not in values:
            pending.setdefault(entry["source_row_index"], []).append((index, values))
    matched = []
    try:
        with closing(iter_tabular_rows(
            in_dir / "dataset.xlsx", parser_profile_id=dataset["parser_profile_id"],
            sheet=dataset.get("sheet"), header_row=dataset.get("header_row", 1),
        )) as rows:
            header = next(rows)
            indices = [
                source_column(header, dataset["published_at_column"] if name == "published_at" else name)
                for name in fields
            ]
            header_matched = None not in indices
            for row_index, cells in enumerate(rows, 1):
                if row_index > MAX_ROWS:
                    raise DslLimitError("Source audit row limit exceeded")
                if header_matched and row_index in pending:
                    observed = tuple(
                        canonical_disclosure_value(value) if name in date_fields else value
                        for name, value in zip(fields, (source_value(cells, column) for column in indices))
                    )
                    matched.extend(index for index, values in pending[row_index] if values == observed)
    except TabularInputError as exc:
        raise DslInputError("Could not parse the frozen audit dataset") from exc
    except TabularLimitError as exc:
        raise DslLimitError("The audit dataset exceeds parser limits") from exc
    _write_json(out_dir / "result.json", {"header_matched": header_matched, "matched_indices": sorted(matched)})


def execute_dsl_job(
    ticket: dict, in_dir: Path, out_dir: Path, *, render_chart: Callable[[dict, Path], None] | None = None,
) -> None:
    """Execute the frozen ticket. The host independently audits all output artifacts."""
    try:
        if "xlsx_disclosure_audit" in ticket:
            _write_xlsx_disclosure_audit(ticket, in_dir, out_dir)
            return
        plan = ticket["plan"]
        sources_by_step = {step["id"]: _step_sources(step) for step in plan["steps"]}
        remaining = Counter(source for sources in sources_by_step.values() for source in sources)
        remaining[plan["result"]["source"]] += 1
        published_source = _published_source(plan)
        reachable = reachable_source_ids(plan)
        step_audit: list[dict] = []
        tables = {}
        cell_budget_remaining = MAX_CELLS
        for dataset in ticket["datasets"]:
            dataset_id = dataset["id"]
            tables[dataset_id], cells_consumed = _load_dataset(
                in_dir, dataset, ticket["profiles"][dataset_id],
                cell_budget_remaining=cell_budget_remaining,
            )
            cell_budget_remaining -= cells_consumed
            if not remaining[dataset_id]:
                del tables[dataset_id]
        boundary = plan.get("boundary")
        boundary_outcome = None
        for step in plan["steps"]:
            step_id = step["id"]
            group_limit = MAX_OUTPUT_ROWS if step_id == published_source else MAX_ROWS
            tables[step_id] = _run_step(
                tables, step, aggregate_group_limit=group_limit,
                step_audit=step_audit if step_id in reachable else None,
            )
            if boundary is not None and step_id == boundary["step_id"]:
                target = tables[step_id]
                when = boundary["when"]
                observed_value = None
                if when in {"empty_rows", "no_filing_at_cutoff"}:
                    triggered = len(target.rows) == 0
                else:
                    field_name = boundary["observed_field"]
                    raw = target.rows[0].cells[field_name] if len(target.rows) == 1 else None
                    triggered = raw is not None and Decimal(raw) == 0
                    if raw is not None:
                        observed_value = _format_decimal(Decimal(raw))
                step_audit.append({
                    "step_id": step_id, "op": "boundary", "when": when, "triggered": triggered,
                    "step_row_count": len(target.rows), "observed_value": observed_value,
                })
                if triggered:
                    boundary_outcome = boundary["outcome"]
            if not remaining[step_id]:
                del tables[step_id]
            for source in sources_by_step[step_id]:
                remaining[source] -= 1
                if remaining[source] == 0:
                    del tables[source]
        _write_outputs(
            ticket, plan["result"], tables.pop(plan["result"]["source"]), out_dir, step_audit,
            boundary_outcome=boundary_outcome, render_chart=render_chart,
        )
    except DslExecutionError:
        raise
    except (ArithmeticError, ImportError, KeyError, OSError, StopIteration, TypeError, ValueError):
        raise DslExecutionError("Frozen ticket, tabular data or result could not be processed") from None
