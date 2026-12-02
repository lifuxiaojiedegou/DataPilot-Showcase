"""Stream CSV and OOXML tabular data inside the sandbox."""

import codecs
import csv
import json
import posixpath
import re
import sys
import xml.etree.ElementTree as ET
import zipfile
import zlib
from collections.abc import Iterator
from contextlib import closing, contextmanager
from copy import copy
from dataclasses import dataclass
from datetime import datetime, timedelta
from decimal import (
    Decimal,
    DecimalException,
    InvalidOperation,
    ROUND_FLOOR,
    ROUND_HALF_UP,
    localcontext,
)
from itertools import chain, islice
from pathlib import Path
from typing import BinaryIO

CSV_PARSER_PROFILES = frozenset({"csv_utf8_v1", "csv_gb18030_v1", "csv_auto_v1"})
XLSX_PARSER_PROFILES = frozenset({"xlsx_ooxml_v1"})
SUPPORTED_PARSER_PROFILES = CSV_PARSER_PROFILES | XLSX_PARSER_PROFILES
MAX_ROWS = 200_000
MAX_COLUMNS = 50
MAX_CELLS = 2_000_000
MAX_XLSX_UNCOMPRESSED_BYTES = 48 * 1024 * 1024
MAX_XLSX_MEMBERS = 256
_XLSX_WORKSHEET_COLUMNS = 16_384

_CHUNK_SIZE = 64 * 1024
_UNSAFE_XML = re.compile(rb"<!DOCTYPE|<!ENTITY", re.IGNORECASE)
_CELL_REF = re.compile(r"([A-Z]+)[1-9][0-9]*")
_HEADER_CONTROLS = re.compile(r"[\x00-\x1f\x7f]")
NUMERIC_KEY_TYPES = frozenset({"integer", "decimal", "number"})
_FORMAT_LITERALS = re.compile(r'"[^"]*"|\\.|\[[^\]]*\]|[_*].')
_DATE_FORMATS = {14, 15, 16, 17, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 50, 51, 52, 53, 54, 55, 56, 57, 58}
_DATETIME_FORMATS = {18, 19, 20, 21, 22, 45, 46, 47}
_UTF8_TWO_BYTE = re.compile(r"[\u0080-\u07ff]")
_UTF8_UNCOMMON_THREE_BYTE = re.compile(
    r"[\u0800-\u1fff\u2070-\u2fff\u4dc0-\u4dff\ua000-\uabff\ud7b0-\uf8ff\ufb00-\uffff]"
)
_GB18030_CJK_OR_FULLWIDTH = re.compile(r"[\u3000-\u9fff\uff00-\uffef]")
_NON_TEXT = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\ue000-\uf8ff\U000f0000-\U0010fffd]")


class TabularInputError(ValueError):
    """The dataset is malformed, unsafe, or unreadable."""


class TabularLimitError(ValueError):
    """The dataset exceeded a parsing limit."""


@dataclass(frozen=True, slots=True)
class TabularCell:
    text: str
    issue: str | None = None


_EMPTY_CELL = TabularCell("")


def _detect_csv_encoding(path: Path) -> str:
    with path.open("rb") as stream:
        has_bom = stream.read(len(codecs.BOM_UTF8)) == codecs.BOM_UTF8
        stream.seek(0)
        utf8 = "utf-8-sig" if has_bom else "utf-8"
        encodings = (utf8,) if has_bom else (utf8, "gb18030", "gb2312")
        decoders = {encoding: codecs.getincrementaldecoder(encoding)() for encoding in encodings}
        has_non_ascii = False
        utf8_two_byte = utf8_uncommon = False
        gb_cjk = gb_non_text = gb_common = False
        chunks = iter(lambda: stream.read(_CHUNK_SIZE), b"")
        for chunk in chain(chunks, (b"",)):
            if chunk and not chunk.isascii():
                has_non_ascii = True
            for encoding in encodings:
                decoder = decoders.get(encoding)
                if decoder is None:
                    continue
                try:
                    decoded = decoder.decode(chunk, final=not chunk)
                except UnicodeDecodeError:
                    del decoders[encoding]
                    continue
                if not has_bom and encoding == utf8:
                    utf8_two_byte = utf8_two_byte or bool(_UTF8_TWO_BYTE.search(decoded))
                    utf8_uncommon = utf8_uncommon or bool(_UTF8_UNCOMMON_THREE_BYTE.search(decoded))
                elif encoding == "gb18030" and utf8 in decoders:
                    gb_cjk = gb_cjk or bool(_GB18030_CJK_OR_FULLWIDTH.search(decoded))
                    gb_non_text = gb_non_text or bool(_NON_TEXT.search(decoded))
                    if not gb_non_text and not gb_common:
                        gb_common = not decoded.encode("gb2312", errors="ignore").isascii()
            if not decoders:
                raise TabularInputError("CSV encoding is invalid or corrupted")

    if has_bom or not has_non_ascii:
        return "utf-8-sig"
    if utf8 not in decoders:
        return "gb18030"
    # Prefer ordinary UTF-8 Chinese over a GBK extension interpretation of the same bytes.
    # Use csv_gb18030_v1 explicitly for GBK text that shares those bytes (e.g. 鍖椾含 / 北京).
    if "gb18030" in decoders and (
        (gb_cjk and (utf8_two_byte or "gb2312" in decoders))
        or (utf8_uncommon and not gb_non_text and gb_common)
    ):
        raise TabularInputError(
            "CSV encoding is ambiguous between UTF-8 and GB18030; "
            "specify csv_utf8_v1 or csv_gb18030_v1 explicitly"
        )
    return "utf-8-sig"


def resolve_csv_format(path: Path, parser_profile_id: str, *, header_row: int = 1) -> tuple[str, str]:
    validate_header_row(header_row)
    if parser_profile_id == "csv_utf8_v1":
        return "utf-8-sig", ","
    if parser_profile_id == "csv_gb18030_v1":
        return "gb18030", ","
    if parser_profile_id != "csv_auto_v1":
        raise TabularInputError("Unsupported CSV parser profile")

    encoding = _detect_csv_encoding(path)
    best_delimiter, best_score = ",", (0, 0)
    for delimiter in (",", ";", "\t"):
        widths = []
        try:
            with path.open(encoding=encoding, newline="") as stream:
                reader = csv.reader(stream, delimiter=delimiter, strict=True)
                for row in islice(reader, header_row - 1, None):
                    if any(cell.strip() for cell in row):
                        widths.append(len(row))
                        if len(widths) == 20:
                            break
        except csv.Error:
            continue
        if not widths:
            continue
        if widths[0] >= 2:
            score = (1, widths.count(widths[0]))
        elif header_row == 1 and len(widths) > 1 and widths[1] >= 2 and widths.count(widths[1]) == len(widths) - 1:
            score = (0, len(widths) - 1)
        else:
            continue
        if score > best_score:
            best_delimiter, best_score = delimiter, score
    return encoding, best_delimiter


def validate_header_row(header_row: int) -> None:
    if not isinstance(header_row, int) or isinstance(header_row, bool) or not 1 <= header_row <= 100:
        raise TabularInputError("Header row must be between 1 and 100")


@contextmanager
def _open_csv_rows(
    path: Path, parser_profile_id: str, *, header_row: int = 1,
) -> Iterator[tuple[Iterator[list[str]], str, str]]:
    encoding = None
    try:
        encoding, delimiter = resolve_csv_format(path, parser_profile_id, header_row=header_row)
        with path.open(encoding=encoding, newline="") as stream:
            yield csv.reader(stream, delimiter=delimiter, strict=True), encoding, delimiter
    except UnicodeDecodeError:
        if encoding == "utf-8-sig":
            raise TabularInputError("CSV is not valid UTF-8") from None
        if encoding == "gb18030":
            raise TabularInputError("CSV is not valid GB18030") from None
        raise TabularInputError("CSV encoding is invalid or corrupted") from None
    except csv.Error:
        raise TabularInputError("CSV could not be parsed") from None


def _csv_rows(
    path: Path, parser_profile_id: str, *, header_row: int = 1
) -> Iterator[list[str] | list[TabularCell]]:
    validate_header_row(header_row)
    with _open_csv_rows(path, parser_profile_id, header_row=header_row) as (reader, _, _):
        header = next(islice(reader, header_row - 1, None), None)
        if not header or not any(cell.strip() for cell in header):
            raise TabularInputError("CSV header row is empty")
        yield header
        for row in reader:
            yield [TabularCell(text) for text in row]


class _XmlReader:
    def __init__(self, stream: BinaryIO, budget: "_WorkbookZip", expected_size: int):
        self.stream = stream
        self.budget = budget
        self.expected_size = expected_size
        self.size = 0
        self.tail = b""

    def read(self, size: int) -> bytes:
        chunk = self.stream.read(min(size, _CHUNK_SIZE))
        self.size += len(chunk)
        self.budget.total_uncompressed += len(chunk)
        if self.budget.total_uncompressed > MAX_XLSX_UNCOMPRESSED_BYTES:
            raise TabularLimitError("Excel uncompressed size exceeds 48 MiB")
        if not chunk and self.size != self.expected_size:
            raise TabularInputError("Excel ZIP member size does not match its contents")

        # Removing NUL padding also catches the ASCII markers in UTF-16/32 XML.
        scanned = self.tail + chunk.replace(b"\x00", b"")
        if _UNSAFE_XML.search(scanned):
            raise TabularInputError("Unsafe XML declaration in workbook")
        self.tail = scanned[-8:]
        return chunk


class _WorkbookZip:
    def __init__(self, archive: zipfile.ZipFile):
        self.archive = archive
        self.members: dict[str, zipfile.ZipInfo] = {}
        self.total_uncompressed = 0
        infos = archive.infolist()
        if len(infos) > MAX_XLSX_MEMBERS:
            raise TabularLimitError(f"Excel ZIP member count exceeds {MAX_XLSX_MEMBERS}")
        for info in infos:
            name = info.orig_filename
            if info.flag_bits & 1:
                raise TabularInputError("Encrypted ZIP member in workbook")
            if (
                name.startswith("/")
                or "\\" in name
                or ":" in name
                or "\x00" in name
                or ".." in name.split("/")
                or (info.external_attr >> 16) & 0o170000 == 0o120000
            ):
                raise TabularInputError("Unsafe ZIP member in workbook")
            if name in self.members:
                raise TabularInputError("Duplicate ZIP member in workbook")
            self.members[name] = info

    def elements(self, name: str, *paths: tuple[str, ...]) -> Iterator[ET.Element]:
        info = self.members.get(name)
        if info is None:
            raise TabularInputError(f"Missing workbook member: {name}")
        if info.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
            raise TabularInputError("Unsupported ZIP compression in workbook")

        # ZipExtFile truncates at the declared size. Let it read through to the
        # compressed stream's end, while _XmlReader enforces the actual budget.
        readable_info = copy(info)
        readable_info.file_size = sys.maxsize
        with self.archive.open(readable_info) as stream:
            reader = _XmlReader(stream, self, info.file_size)
            yield from _xml_elements(reader, paths)


def _local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _xml_elements(
    reader: _XmlReader, paths: tuple[tuple[str, ...], ...]
) -> Iterator[ET.Element]:
    """Keep only the matched subtree and the open ancestors in memory."""
    stack: list[ET.Element] = []
    names: list[str] = []
    depths = {len(path) for path in paths}
    selected_depth = 0
    try:
        for event, element in ET.iterparse(reader, events=("start", "end")):
            if event == "start":
                stack.append(element)
                names.append(_local_name(element.tag))
                if len(stack) == 1 and names[0] != paths[0][0]:
                    raise TabularInputError("Unexpected XML root in workbook")
                if not selected_depth and len(stack) in depths and tuple(names) in paths:
                    selected_depth = len(stack)
                continue

            if len(stack) == selected_depth:
                yield element
                selected_depth = 0
            stack.pop()
            names.pop()
            if not selected_depth:
                element.clear()
                if stack:
                    stack[-1].remove(element)
    except (TabularInputError, TabularLimitError):
        raise
    except (ET.ParseError, LookupError, ValueError):
        raise TabularInputError("Workbook XML could not be parsed") from None


def _worksheet(workbook: _WorkbookZip, sheet: str | None) -> tuple[str, bool, str, list[str]]:
    selected = None
    sheets = []
    date1904 = False
    for element in workbook.elements(
        "xl/workbook.xml", ("workbook", "workbookPr"), ("workbook", "sheets", "sheet")
    ):
        if _local_name(element.tag) == "workbookPr":
            date1904 = element.get("date1904") in {"1", "true"}
        else:
            sheet_name = element.get("name")
            if sheet_name is not None:
                sheets.append(sheet_name)
            if selected is None and (sheet is None or sheet_name == sheet):
                selected = dict(element.attrib)
    if selected is None:
        if sheet is not None:
            raise TabularInputError(f"Worksheet not found: {sheet}")
        raise TabularInputError("Workbook has no worksheets")
    relation_id = next(
        (value for key, value in selected.items() if _local_name(key) == "id"), None
    )
    target = None
    for relation in workbook.elements(
        "xl/_rels/workbook.xml.rels", ("Relationships", "Relationship")
    ):
        if relation_id is None or relation.get("Id") != relation_id:
            continue
        target = relation.get("Target")
        if not target or relation.get("TargetMode") == "External" or "\\" in target or ":" in target:
            raise TabularInputError("Unsafe worksheet relationship target")
    if target is None:
        raise TabularInputError("Worksheet relationship is missing")
    name = posixpath.normpath(target[1:] if target.startswith("/") else f"xl/{target}")
    if not name.startswith("xl/"):
        raise TabularInputError("Unsafe worksheet relationship target")
    if name not in workbook.members:
        raise TabularInputError("Worksheet ZIP member is missing")
    return name, date1904, selected.get("name", ""), sheets


def _rich_text(element: ET.Element | None) -> str:
    if element is None:
        return ""
    parts = []
    for child in element:
        name = _local_name(child.tag)
        if name == "t":
            parts.append(child.text or "")
        elif name == "r":
            parts.extend(node.text or "" for node in child if _local_name(node.tag) == "t")
    return "".join(parts)


def _date_styles(workbook: _WorkbookZip) -> dict[int, bool]:
    if "xl/styles.xml" not in workbook.members:
        return {}
    formats: dict[int, bool] = {}
    xfs = []
    for element in workbook.elements(
        "xl/styles.xml",
        ("styleSheet", "numFmts", "numFmt"),
        ("styleSheet", "cellXfs", "xf"),
    ):
        try:
            fmt_id = int(element.get("numFmtId", "0"))
        except ValueError:
            raise TabularInputError("Invalid workbook number format ID") from None
        if _local_name(element.tag) == "xf":
            xfs.append(fmt_id)
        else:
            cleaned = _FORMAT_LITERALS.sub("", element.get("formatCode", "")).lower()
            if re.search("[ymdhs]", cleaned):
                formats[fmt_id] = bool(re.search("[hs]", cleaned))
    formats.update(dict.fromkeys(_DATE_FORMATS, False))
    formats.update(dict.fromkeys(_DATETIME_FORMATS, True))
    return {index: formats[fmt] for index, fmt in enumerate(xfs) if fmt in formats}


def format_timestamp(value: datetime) -> str:
    if value.microsecond == 0:
        return value.isoformat(timespec="seconds")
    if value.microsecond % 1000 == 0:
        return value.isoformat(timespec="milliseconds")
    return value.isoformat(timespec="microseconds")


def _excel_datetime(value: Decimal, raw: str, *, date1904: bool, has_time: bool) -> str:
    try:
        with localcontext() as context:
            context.prec = max(context.prec, len(value.as_tuple().digits) + 8)
            days = value.to_integral_value(rounding=ROUND_FLOOR)
            # Bound the integer conversion before datetime checks its year range.
            if not -4_000_000 <= days <= 4_000_000:
                return raw
            fraction = value - days
            microseconds = int((fraction * 86_400_000_000).to_integral_value(rounding=ROUND_HALF_UP))
        if date1904:
            epoch = datetime(1904, 1, 1)
        elif days == 60:
            return "1900-02-29"
        else:
            epoch = datetime(1899, 12, 31 if days < 60 else 30)
        result = epoch + timedelta(days=int(days), microseconds=microseconds)
    except (DecimalException, OverflowError):
        return raw
    if not has_time and fraction == 0:
        return result.date().isoformat()
    return format_timestamp(result)


def _xlsx_cell(
    element: ET.Element, strings: list[str], date_styles: dict[int, bool], date1904: bool
) -> TabularCell:
    kind = element.get("t", "n")
    children = {_local_name(child.tag): child for child in element}
    cached = children.get("v")
    raw = (cached.text or "") if cached is not None else ""
    if "f" in children and (cached is None or (kind != "str" and not raw)):
        return TabularCell("", "excel_formula_cache_missing")
    if kind == "e":
        return TabularCell("", "excel_formula_error")
    if kind == "s":
        try:
            index = int(raw)
            if index < 0:
                raise IndexError
            return TabularCell(strings[index])
        except (ValueError, IndexError):
            raise TabularInputError("Invalid workbook shared string index") from None
    if kind == "inlineStr":
        return TabularCell(_rich_text(children.get("is")))
    if kind == "b":
        if raw in {"1", "true"}:
            return TabularCell("true")
        if raw in {"0", "false"}:
            return TabularCell("false")
        raise TabularInputError("Invalid workbook boolean value")
    if kind != "n" or not raw:
        return TabularCell(raw)

    try:
        value = Decimal(raw)
    except InvalidOperation:
        return TabularCell(raw)
    if not value.is_finite():
        return TabularCell(raw)
    try:
        style = int(element.get("s", "0"))
    except ValueError:
        raise TabularInputError("Invalid worksheet cell style index") from None
    if style in date_styles:
        return TabularCell(_excel_datetime(value, raw, date1904=date1904, has_time=date_styles[style]))

    # Compact exponents must not cause unbounded allocation during expansion.
    exponent = value.as_tuple().exponent
    if max(value.adjusted() + 1, -exponent) > max(400, len(raw)):
        raise TabularLimitError("Excel number exceeds the decimal expansion limit")
    return TabularCell(format(value, "f"))


def _xlsx_cells(
    row: ET.Element, strings: list[str], date_styles: dict[int, bool], date1904: bool, *, max_columns: int,
) -> dict[int, TabularCell]:
    cells = {}
    column = -1
    for element in row:
        if _local_name(element.tag) != "c":
            continue
        reference = element.get("r")
        if reference is None:
            column += 1
        else:
            match = _CELL_REF.fullmatch(reference)
            if not match:
                raise TabularInputError("Invalid worksheet cell reference")
            letters = match[1]
            if len(letters) > 3:
                raise TabularLimitError(f"Column count exceeds {max_columns}")
            column = 0
            for letter in letters:
                column = 26 * column + ord(letter) - ord("A") + 1
            column -= 1
        if column >= max_columns:
            raise TabularLimitError(f"Column count exceeds {max_columns}")
        if column in cells:
            raise TabularInputError("Duplicate worksheet cell reference")
        cells[column] = _xlsx_cell(element, strings, date_styles, date1904)
    return cells


def _xlsx_sheet_rows(
    workbook: _WorkbookZip, sheet_path: str, date1904: bool, *, max_columns: int,
) -> Iterator[tuple[int, dict[int, TabularCell] | None, bool]]:
    strings = []
    if "xl/sharedStrings.xml" in workbook.members:
        strings = [
            _rich_text(item)
            for item in workbook.elements("xl/sharedStrings.xml", ("sst", "si"))
        ]
    date_styles = _date_styles(workbook)
    last_phys_row = 0
    for element in workbook.elements(sheet_path, ("worksheet", "sheetData", "row")):
        reference = element.get("r")
        if reference is None:
            number = last_phys_row + 1
        else:
            try:
                number = int(reference) if reference.isascii() and reference.isdecimal() else 0
            except ValueError:
                raise TabularInputError("Invalid worksheet row number") from None
            if number <= last_phys_row:
                raise TabularInputError("Invalid or out-of-order worksheet row number")
        last_phys_row = number
        cells = _xlsx_cells(element, strings, date_styles, date1904, max_columns=max_columns)
        element.clear()
        populated = {index: cell for index, cell in cells.items() if cell.text or cell.issue}
        yield number, populated if cells else None, reference is None


@contextmanager
def _open_xlsx_rows(
    path: Path, sheet: str | None, *, max_columns: int = MAX_COLUMNS,
) -> Iterator[tuple[Iterator[tuple[int, dict[int, TabularCell] | None, bool]], str, list[str]]]:
    try:
        with zipfile.ZipFile(path, "r") as archive:
            workbook = _WorkbookZip(archive)
            sheet_path, date1904, resolved_sheet, sheets = _worksheet(workbook, sheet)
            with closing(_xlsx_sheet_rows(workbook, sheet_path, date1904, max_columns=max_columns)) as reader:
                yield reader, resolved_sheet, sheets
    except (zipfile.BadZipFile, OSError, EOFError, NotImplementedError, zlib.error):
        raise TabularInputError("Excel ZIP could not be read") from None


def _xlsx_rows(
    path: Path, sheet: str | None, *, header_row: int = 1
) -> Iterator[list[str] | list[TabularCell]]:
    validate_header_row(header_row)
    with _open_xlsx_rows(path, sheet) as (reader, _, _):
        number, header, implicit = next((row for row in reader if row[0] >= header_row), (0, None, False))
        if number != header_row:
            raise TabularInputError("Worksheet header row is empty")
        # Legacy sheets can begin with an unnumbered <row/> before their unnumbered header.
        if header_row == 1:
            while implicit and header is None:
                next_number, header, implicit = next(reader, (0, None, False))
                if not implicit or next_number != number + 1:
                    raise TabularInputError("Worksheet header row is empty")
                number = next_number
        if not header:
            raise TabularInputError("Worksheet header row is empty")
        if any(cell.issue is not None for cell in header.values()):
            raise TabularInputError("Worksheet header contains an uncached or error formula")
        if not any(cell.text.strip() for cell in header.values()):
            raise TabularInputError("Worksheet header row is empty")
        width = 1 + max(index for index, cell in header.items() if cell.text)
        yield [header.get(index, _EMPTY_CELL).text for index in range(width)]
        for _, cells, _ in reader:
            if cells:
                yield [cells.get(index, _EMPTY_CELL) for index in range(max(width, max(cells) + 1))]


def iter_tabular_rows(
    path: Path, *, parser_profile_id: str, sheet: str | None = None, header_row: int = 1
) -> Iterator[list[str] | list[TabularCell]]:
    """Yield the header first, followed by the decoded data rows."""
    validate_header_row(header_row)
    if not isinstance(parser_profile_id, str) or parser_profile_id not in SUPPORTED_PARSER_PROFILES:
        raise TabularInputError("Unsupported parser profile")
    if parser_profile_id in XLSX_PARSER_PROFILES:
        yield from _xlsx_rows(path, sheet, header_row=header_row)
    else:
        if sheet is not None:
            raise TabularInputError("CSV inputs do not support worksheet selection")
        yield from _csv_rows(path, parser_profile_id, header_row=header_row)


def preview_tabular_path(
    path: Path, *, parser_profile_id: str, sheet: str | None = None,
    max_rows: int = 15, max_cols: int = 30,
) -> dict:
    """Return a bounded sample before assigning header and data roles."""
    if type(max_rows) is not int or not 1 <= max_rows <= 30:
        raise TabularInputError("Preview row count must be between 1 and 30")
    if type(max_cols) is not int or not 1 <= max_cols <= 40:
        raise TabularInputError("Preview column count must be between 1 and 40")
    if not isinstance(parser_profile_id, str) or parser_profile_id not in SUPPORTED_PARSER_PROFILES:
        raise TabularInputError("Unsupported parser profile")

    rows = []
    truncated_cols = False
    resolved_sheet, sheets = None, []
    encoding = delimiter = None
    if parser_profile_id in XLSX_PARSER_PROFILES:
        with _open_xlsx_rows(path, sheet, max_columns=_XLSX_WORKSHEET_COLUMNS) as (reader, resolved_sheet, sheets):
            for number, cells, _ in reader:
                rows.extend(
                    {"row_number": gap, "cells": []}
                    for gap in range(len(rows) + 1, min(number, max_rows + 1))
                )
                if number > max_rows:
                    break
                cells = cells or {}
                width = max(cells, default=-1) + 1
                truncated_cols |= width > max_cols
                values = [cells.get(index, _EMPTY_CELL).text[:120] for index in range(min(width, max_cols))]
                rows.append({"row_number": number, "cells": values})
                if number == max_rows:
                    break
    else:
        if sheet is not None:
            raise TabularInputError("CSV inputs do not support worksheet selection")
        with _open_csv_rows(path, parser_profile_id) as (reader, encoding, delimiter):
            for number, cells in enumerate(islice(reader, max_rows), 1):
                truncated_cols |= len(cells) > max_cols
                rows.append({"row_number": number, "cells": [cell[:120] for cell in cells[:max_cols]]})
    return {
        "parser_profile_id": parser_profile_id,
        "resolved_sheet": resolved_sheet,
        "sheets": sheets,
        "resolved_encoding": encoding,
        "resolved_delimiter": delimiter,
        "rows": rows,
        "total_preview_rows": len(rows),
        "truncated_cols": truncated_cols,
    }


def source_column(header: list[str], name: str) -> int | None:
    for index in range(len(header)):
        if name == f"c{index + 1:02d}":
            return index
    labels = [_HEADER_CONTROLS.sub(" ", label).strip()[:128].casefold() for label in header]
    matches = [index for index, label in enumerate(labels) if name == label]
    return matches[0] if len(matches) == 1 else None


def source_value(cells: list[TabularCell], index: int) -> str | None:
    if index >= len(cells) or cells[index].issue is not None:
        return None
    return cells[index].text


def result_key(value: object, field_type: str) -> object:
    if field_type == "disclosure_instant":
        from .profile import canonical_disclosure_value

        return canonical_disclosure_value(value)
    if value is not None and field_type in NUMERIC_KEY_TYPES:
        return Decimal(str(value))
    if value is not None and field_type == "array":
        return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return value


def source_key(value: str | None, field_type: str) -> object:
    if field_type == "disclosure_instant":
        normalized = result_key(value, field_type)
        if normalized is None:
            raise ValueError("Invalid disclosure date source key")
        return normalized
    if value is None or not value.strip():
        return None
    if field_type == "string":
        return value
    if field_type in NUMERIC_KEY_TYPES:
        parsed = Decimal(value)
        if not parsed.is_finite() or (field_type == "integer" and parsed != parsed.to_integral_value()):
            raise ValueError("Invalid numeric source key")
        return parsed
    if field_type == "boolean" and value.strip().casefold() in {"true", "false"}:
        return value.strip().casefold() == "true"
    if field_type == "array":
        parsed = json.loads(value)
        if isinstance(parsed, list):
            return result_key(parsed, field_type)
    raise ValueError("Invalid source key")
