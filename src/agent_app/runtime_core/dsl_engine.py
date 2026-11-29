"""Deterministic tabular execution for the audited DSL operations."""

import json
import math
import operator
import re
import warnings
from bisect import bisect_right
from collections import Counter
from collections.abc import Callable
from contextlib import closing
from dataclasses import dataclass
from datetime import date, datetime, timezone
from decimal import MAX_EMAX, MIN_EMIN, Context, Decimal, InvalidOperation, ROUND_HALF_EVEN, localcontext
from hashlib import sha256
from pathlib import Path
from typing import TypeVar

from .profile import _HEADER_CONTROLS, _INTEGER, _classify_cell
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
)


DSL_ENGINE_VERSION = "dsl_m2_v1"
MAX_OUTPUT_ROWS = 1_000
CJK_FONT = "WenQuanYi Zen Hei"
_DATASET_ID = re.compile(r"[a-z][a-z0-9_-]{0,63}")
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


@dataclass(slots=True)
class _Table:
    kinds: dict[str, str]
    rows: list[_Row]


def _parse_cell(cell: str, kind: str, *, is_xlsx: bool = False) -> Cell:
    stripped = cell.strip()
    if not stripped or kind == "unknown":
        return None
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
                rows.append(_Row({
                    column: _parse_cell(cell.text, kind, is_xlsx=is_xlsx) if cell.issue is None else None
                    for (column, kind), cell in zip(kinds.items(), cells)
                }, source_key=(dataset_id, row_index)))
    except TabularInputError as exc:
        raise DslInputError(str(exc)) from exc
    except TabularLimitError as exc:
        raise DslLimitError(str(exc)) from exc
    if len(rows) != profile["row_count"]:
        raise DslExecutionError(f"{source_name} row count does not match the frozen profile")
    return _Table(kinds, rows), cells_consumed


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
            value = tuple(_operand(choice, kind) for choice in value)
            if kind == "timestamp":
                value = tuple(timestamp_sort_key(choice) for choice in value)
        elif value is not None:
            value = _operand(value, kind)
            if kind == "timestamp":
                value = timestamp_sort_key(value)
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
            if isinstance(value, datetime):
                value = timestamp_sort_key(value)
            matched = value is not None and _COMPARISONS[op](value, operand)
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
        return len(set(values)), sample_size
    if not values:
        return None, 0
    if reducer == "min":
        return min(values), sample_size
    if reducer == "max":
        return max(values), sample_size
    if reducer == "sum" and column_kind == "integer":
        return sum(int(value) for value in values), sample_size
    return _decimal_reduce(values, reducer, item["quantile"]), sample_size


def _aggregate(table: _Table, options: dict, *, group_limit: int) -> _Table:
    group_by = options["group_by"]
    group_limit = min(group_limit, MAX_CELLS // (len(group_by) + len(options["aggregations"])))
    groups = {} if group_by else {(): []}
    for row in table.rows:
        key = tuple(row.cells[column] for column in group_by)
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
    for key, rows in groups.items():
        cells = dict(zip(group_by, key))
        sizes = dict.fromkeys(group_by, len(rows))
        for item, predicates in items:
            output = item["output"]
            column_kind = table.kinds[item["column"]] if item["column"] is not None else None
            cells[output], sizes[output] = _reduce(rows, item, predicates, column_kind=column_kind)
        result.append(_Row(cells, sizes))
    return _Table(kinds, result)


def timestamp_sort_key(value: datetime) -> datetime:
    """Normalize timestamps to UTC, interpreting timestamps without offsets as UTC."""
    return value.replace(tzinfo=timezone.utc) if value.tzinfo is None else value.astimezone(timezone.utc)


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
        key = tuple(row.cells[column] for column in keys)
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
    return _Table(table.kinds, [row for _, row in retained])


def _fillna(table: _Table, rules: list[dict]) -> tuple[_Table, int, dict[str, int]]:
    replacements = {}
    for rule in rules:
        column, value = rule["column_id"], rule["value"]
        kind = table.kinds[column]
        replacements[column] = int(value) if kind == "integer" else _operand(value, kind)
    rows = []
    affected_rows = 0
    per_column_filled = dict.fromkeys(replacements, 0)
    for row in table.rows:
        cells = row.cells.copy()
        affected = False
        for column, value in replacements.items():
            if cells[column] is None:
                cells[column] = value
                per_column_filled[column] += 1
                affected = True
        affected_rows += affected
        rows.append(_Row(cells, row.sample_sizes, row.source_key))
    return _Table(table.kinds, rows), affected_rows, per_column_filled


def _calendar_dates(calendar: dict, tables: dict[str, _Table]) -> list[date]:
    table = tables[calendar["source_step"]]
    column = calendar["date_column"]
    return sorted({row.cells[column] for row in table.rows if row.cells[column] is not None})


def _calendar_diff(table: _Table, options: dict, tables: dict[str, _Table]) -> _Table:
    calendar_dates = _calendar_dates(options["calendar"], tables)
    group_by, date_column = options["group_by"], options["date_column"]
    present_by_group = {}
    for row in table.rows:
        key = tuple(row.cells[column] for column in group_by)
        present = present_by_group.setdefault(key, set())
        if row.cells[date_column] is not None:
            present.add(row.cells[date_column])
    kinds = {column: table.kinds[column] for column in group_by} | {date_column: "date"}
    row_limit = min(MAX_ROWS, MAX_CELLS // len(kinds))
    rows = []
    for key, present in present_by_group.items():
        group_cells = dict(zip(group_by, key))
        for day in calendar_dates:
            if day not in present:
                if len(rows) >= row_limit:
                    raise DslLimitError("Calendar difference exceeds the execution row or cell limit")
                rows.append(_Row({**group_cells, date_column: day}))
    return _Table(kinds, rows)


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
        key = tuple(row.cells[column] for column in group_by)
        group = observations.setdefault(key, {})
        if position in group:
            raise DslExecutionError("Duplicate observations for the same group and date in spike cleaning")
        observed = Decimal(value)
        precision = max(1, len(observed.as_tuple().digits)) + multiplier_digits
        context = Context(prec=precision, Emax=MAX_EMAX, Emin=MIN_EMIN)
        group[position] = context.multiply(observed, multiplier)
    mark = options["action"] == "mark"
    rows = []
    removed_count = 0
    removed_row_keys = []
    for row in table.rows:
        position = positions.get(row.cells[date_column])
        value = row.cells[value_column]
        is_spike = False
        if position is not None and value is not None:
            key = tuple(row.cells[column] for column in group_by)
            group = observations[key]
            previous, following = group.get(position - 1), group.get(position + 1)
            observed = Decimal(value)
            is_spike = previous is not None and following is not None and observed > previous and observed > following
        if mark:
            rows.append(_Row({**row.cells, "is_spike": is_spike}, row.sample_sizes, row.source_key))
        elif is_spike:
            removed_count += 1
            if len(removed_row_keys) < 100:
                removed_row_keys.append({
                    **{column: _serialize_audit_value(row.cells[column]) for column in group_by},
                    date_column: row.cells[date_column].isoformat(),
                    "source_row": row.source_key[1] if row.source_key is not None else None,
                })
        else:
            rows.append(row)
    kinds = {**table.kinds, "is_spike": "boolean"} if mark else table.kinds
    return _Table(kinds, rows), removed_count, removed_row_keys


def _join_key(row: _Row, keys: list[str], time: str) -> tuple[tuple[Cell, ...], date] | None:
    values = tuple(row.cells[column] for column in keys)
    when = row.cells[time]
    if when is None or None in values:
        return None
    # Python hashes and compares int and Decimal by exact numeric value.
    return values, timestamp_sort_key(when) if isinstance(when, datetime) else when


def _align(left: _Table, right: _Table, columns: list[str], options: dict) -> tuple[_Table, int]:
    columns = columns or list(right.kinds)
    right_columns = {column: f"right__{column}" for column in columns}
    kinds = {**left.kinds, **{target: right.kinds[source] for source, target in right_columns.items()}}
    row_limit = min(MAX_ROWS, MAX_CELLS // len(kinds))
    right_keys, right_time = options["right_keys"], options["right_time"]
    asof = options["mode"] == "asof_backward"
    exact_index, grouped_index = {}, {}
    for row in right.rows:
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
    unmatched_cells = dict.fromkeys(right_columns.values())
    rows = []
    matched_rows = 0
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
        right_cells = unmatched_cells if right_row is None else {
            target: right_row.cells[source] for source, target in right_columns.items()
        }
        sizes = left_row.sample_sizes
        if right_row is not None and right_row.sample_sizes:
            sizes = {
                **(sizes or {}),
                **{target: right_row.sample_sizes[source] for source, target in right_columns.items()
                   if source in right_row.sample_sizes},
            }
        rows.append(_Row({**left_row.cells, **right_cells}, sizes, left_row.source_key))
    return _Table(kinds, rows), matched_rows


def _match_coverage(matched_rows: int, total_left_rows: int) -> str:
    if total_left_rows == 0:
        return "0"
    with localcontext(Context(prec=28, rounding=ROUND_HALF_EVEN)):
        coverage = Decimal(matched_rows) / Decimal(total_left_rows)
        return _format_decimal(coverage.quantize(Decimal("0.000000000001")).normalize())


def _difference(left: Cell, right: Cell, kind: str) -> int | Decimal:
    if kind == "integer":
        return int(left) - int(right)
    a, b = Decimal(left), Decimal(right)
    precision = max(a.adjusted(), b.adjusted()) - min(a.as_tuple().exponent, b.as_tuple().exponent) + 2
    if precision > 4096:
        raise DslLimitError("Decimal precision exceeds the execution limit")
    return Context(prec=precision, Emax=MAX_EMAX, Emin=MIN_EMIN).subtract(a, b)


def _metrics(table: _Table, columns: list[str], calls: list[dict]) -> _Table:
    kinds = {column: table.kinds[column] for column in columns}
    differences = []
    for call in calls:
        output = call["output"]
        left, right = call["fields"]
        kind = "integer" if table.kinds[left] == table.kinds[right] == "integer" else "decimal"
        kinds[output] = kind
        differences.append((output, left, right, kind))
    rows = []
    for row in table.rows:
        cells = {column: row.cells[column] for column in columns}
        input_sizes = row.sample_sizes or {}
        sizes = {column: input_sizes[column] for column in columns if column in input_sizes}
        for output, left, right, kind in differences:
            a, b = row.cells[left], row.cells[right]
            if a is None or b is None:
                cells[output], sizes[output] = None, 0
            else:
                cells[output] = _difference(a, b, kind)
                sizes[output] = max(input_sizes.get(left, 1), input_sizes.get(right, 1))
        rows.append(_Row(cells, sizes, row.source_key))
    return _Table(kinds, rows)


def _run_step(
    tables: dict[str, _Table], step: dict, *, aggregate_group_limit: int, step_audit: list[dict] | None,
) -> _Table:
    op, options = step["op"], step["options"]
    table = tables[step["inputs"][0]]
    if op == "filter":
        predicates = _predicates(options["filters"], table.kinds)
        return _Table(table.kinds, [row for row in table.rows if _matches(row, predicates)])
    if op == "select":
        columns = step["columns"]
        return _Table(
            {column: table.kinds[column] for column in columns},
            [
                _Row({column: row.cells[column] for column in columns}, row.sample_sizes, row.source_key)
                for row in table.rows
            ],
        )
    if op == "sort":
        return _Table(table.kinds, _sort_rows(table.rows, options["order_by"], lambda row, column: row.cells[column]))
    if op == "aggregate":
        return _aggregate(table, options, group_limit=aggregate_group_limit)
    if op == "deduplicate":
        return _deduplicate(table, options["deduplicate"])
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
        return _metrics(table, step["columns"], options["metrics"])
    raise DslExecutionError("Unsupported DSL operation")


def _field_value(value: Cell, field: dict):
    if value is None:
        if not field["nullable"]:
            raise DslExecutionError("Non-nullable output field has no value")
        return None
    kind = field["type"]
    if kind == "integer" and type(value) is int:
        return value
    if kind == "decimal" and type(value) in {int, Decimal}:
        return _format_decimal(Decimal(value))
    if kind == "number" and type(value) in {int, Decimal}:
        number = float(value)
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


def _metric(row: _Row, field: dict, source: str) -> dict:
    column = field["source_field"]
    value = row.cells[column]
    if value is not None and type(value) not in {int, Decimal}:
        raise DslExecutionError("Scalar metrics require numeric fields")
    unit = field["unit"]
    return {
        "metric_id": field["field"], "function_version": DSL_ENGINE_VERSION,
        "canonical_value": None if value is None else _format_decimal(Decimal(value)),
        "unit": "unitless" if unit is None else unit.lower(),
        "currency": "CNY" if unit == "CNY" else None, "period": None,
        "row_count": (row.sample_sizes or {}).get(column, int(value is not None)),
        "basis_id": "basis", "source_step_id": source,
        "status": "unavailable" if value is None else "ok",
        "reason_code": "no_valid_rows" if value is None else None,
    }


def _render_bar(plot_data: dict, path: Path) -> None:
    with warnings.catch_warnings(record=True) as plot_warnings:
        warnings.simplefilter("always")
        import matplotlib
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure
        from matplotlib.font_manager import findfont

        findfont(CJK_FONT, fallback_to_default=False)
        x, y = plot_data["x"], plot_data["y"]
        points = plot_data["points"]
        positions = range(len(points))
        stride = max(1, math.ceil(len(points) / 25))
        ticks = positions[::stride]
        with matplotlib.rc_context({"font.family": CJK_FONT, "text.usetex": False, "text.parse_math": False}):
            figure = Figure(figsize=(8, 4.5), dpi=120, layout="constrained")
            canvas = FigureCanvasAgg(figure)
            axes = figure.subplots()
            axes.bar(positions, [float(point[y]) for point in points])
            axes.set_xticks(ticks, [str(points[index][x]) for index in ticks], rotation=30 if len(ticks) > 8 else 0)
            axes.set(xlabel=x, ylabel=y)
            canvas.print_png(path)
    if plot_warnings:
        raise DslExecutionError("Bar chart renderer emitted warnings")


def _write_outputs(ticket: dict, result: dict, table: _Table, out_dir: Path, step_audit: list[dict]) -> None:
    source, kind, fields = result["source"], result["kind"], result["fields"]
    output = {"kind": kind, "status": "ok"}
    metrics, tables, charts = [], [], []
    total = len(table.rows)
    rows = table.rows
    if kind in {"table", "chart"} and result["order_by"]:
        fields_by_name = {field["field"]: field for field in fields}

        def output_sort_value(row: _Row, name: str) -> Cell | float:
            field = fields_by_name[name]
            value = row.cells[field["source_field"]]
            return _field_value(value, field) if field["type"] == "number" else value

        rows = _sort_rows(rows, result["order_by"], output_sort_value)
    if kind == "scalar":
        if total != 1:
            raise DslExecutionError("Scalar result requires exactly one row")
        row = rows[0]
        metrics = [_metric(row, field, source) for field in fields]
        output["fields"] = {
            field["field"]: {
                "value": _field_value(row.cells[field["source_field"]], field),
                "unit": field["unit"], "row_count": metric["row_count"],
            }
            for field, metric in zip(fields, metrics)
        }
    elif kind == "table":
        output.update(total_rows=total, truncated=total > MAX_OUTPUT_ROWS)
        path = out_dir / "table.json"
        units = {field["field"]: field["unit"] for field in fields if field["unit"] is not None}
        _write_json(path, {
            "columns": {
                field["field"]: {"type": field["type"], **({"unit": field["unit"]} if field["unit"] is not None else {})}
                for field in fields
            },
            "key_columns": result["key_columns"], "units": units,
            "total_rows": total, "truncated": output["truncated"],
            "rows": [
                {field["field"]: _field_value(row.cells[field["source_field"]], field) for field in fields}
                for row in rows[:MAX_OUTPUT_ROWS]
            ],
        })
        tables.append(_artifact(path, "table", source))
    elif kind == "chart":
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
        _render_bar(plot_data, image_path)
        _write_json(plot_path, plot_data)
        output.update(type="bar", x=x, y=y, point_count=total)
        tables.append(_artifact(plot_path, "plot_data", source))
        charts.append(_artifact(image_path, "chart", source, source_table_id="plot_data", chart_spec=chart))
    else:
        raise DslExecutionError("Unsupported M1 result kind")
    _write_json(out_dir / "result.json", {
        "schema_version": "rfc_0_2", "run_id": ticket["run_id"],
        "dataset_hashes": [dataset["sha256"] for dataset in ticket["datasets"]],
        "plan_sha256": ticket["plan_sha256"], "engine_digest": "0" * 64,
        "metrics": metrics, "tables": tables, "charts": charts,
        "warnings": list(ticket["basis_card"].get("warning_codes", [])),
        "verification_level": "verified_dsl", "basis_card": ticket["basis_card"],
        "boundary": None, "output": output, "step_audit": step_audit,
    })


def _step_sources(step: dict) -> list[str]:
    sources = list(step["inputs"])
    if step["op"] == "calendar_diff":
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


def _is_row_preserving_post_aggregate(op: str, *, cleaning_action: str | None = None) -> bool:
    return op in {"select", "sort", "metric", "fillna"} or (op == "clean" and cleaning_action == "mark")


def _published_source(plan: dict) -> str | None:
    result = plan["result"]
    if result["kind"] not in {"table", "chart"}:
        return None
    source = result["source"]
    for step in reversed(plan["steps"]):
        if step["id"] == source:
            op = step["op"]
            cleaning_action = step["options"]["cleaning"]["action"] if op == "clean" else None
            if not _is_row_preserving_post_aggregate(op, cleaning_action=cleaning_action):
                break
            source = step["inputs"][0]
    return source


def execute_dsl_job(ticket: dict, in_dir: Path, out_dir: Path) -> None:
    """Execute the frozen ticket. The host independently audits all output artifacts."""
    try:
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
        for step in plan["steps"]:
            step_id = step["id"]
            group_limit = MAX_OUTPUT_ROWS if step_id == published_source else MAX_ROWS
            tables[step_id] = _run_step(
                tables, step, aggregate_group_limit=group_limit,
                step_audit=step_audit if step_id in reachable else None,
            )
            if not remaining[step_id]:
                del tables[step_id]
            for source in sources_by_step[step_id]:
                remaining[source] -= 1
                if remaining[source] == 0:
                    del tables[source]
        _write_outputs(ticket, plan["result"], tables.pop(plan["result"]["source"]), out_dir, step_audit)
    except DslExecutionError:
        raise
    except (ArithmeticError, ImportError, KeyError, OSError, StopIteration, TypeError, ValueError):
        raise DslExecutionError("Frozen ticket, tabular data or result could not be processed") from None
