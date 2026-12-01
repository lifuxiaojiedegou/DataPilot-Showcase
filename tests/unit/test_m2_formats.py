import codecs
import json
import struct
import zipfile
from hashlib import sha256
from unittest.mock import Mock
from xml.sax.saxutils import escape, quoteattr

import pytest

from agent_app.dsl.validator import validate_plan
from agent_app.runtime_core import dsl_engine
from agent_app.runtime_core.profile import ProfileInputError, ProfileLimitError, profile_dataset_path
from agent_app.runtime_core.tabular import (
    MAX_XLSX_UNCOMPRESSED_BYTES,
    TabularInputError,
    iter_tabular_rows,
    resolve_csv_format,
)
from agent_app.sandbox.dsl_runner import run_dsl_plan
from agent_app.sandbox.executor import RunResult, SandboxExecutor
from agent_app.schemas import Context, Dataset, PlanOut, ProfileOut
from agent_app.storage.db import RunStore
from agent_app.storage.intake import IntakeError, ingest_dataset


SHEET_NS = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
OFFICE_REL_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
PACKAGE_REL_NS = "http://schemas.openxmlformats.org/package/2006/relationships"
IMAGE_ID = "sha256:" + "a" * 64
CSV_TEXT = "类别,金额\n股票,10.25\n股票,20.75\n债券,3.50\n"


def _worksheet(*rows):
    return f'<worksheet xmlns="{SHEET_NS}"><sheetData>{"".join(rows)}</sheetData></worksheet>'


def _inline(text, coordinate=""):
    reference = f' r="{coordinate}"' if coordinate else ""
    return f'<c{reference} t="inlineStr"><is><t>{escape(text)}</t></is></c>'


def _build_xlsx(path, sheets, *, date1904=False, shared_strings=None, styles=None, extra_members=()):
    items = list(sheets.items())
    sheet_declarations = [
        f'<sheet name={quoteattr(name)} sheetId="{index}" r:id="rId{index}"/>'
        for index, (name, _) in enumerate(items, start=1)
    ]
    relationships = []
    for index in range(1, len(items) + 1):
        target = "/xl/worksheets/sheet2.xml" if index == 2 else f"worksheets/sheet{index}.xml"
        relationships.append(f'<Relationship Id="rId{index}" Type="{OFFICE_REL_NS}/worksheet" Target="{target}"/>')
    content_types = [
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>',
        '<Default Extension="xml" ContentType="application/xml"/>',
        '<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>',
    ]
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(
            "_rels/.rels",
            f'<Relationships xmlns="{PACKAGE_REL_NS}"><Relationship Id="rId1" Type="{OFFICE_REL_NS}/officeDocument"'
            ' Target="xl/workbook.xml"/></Relationships>',
        )
        for index, (_, xml) in enumerate(items, start=1):
            part = f"xl/worksheets/sheet{index}.xml"
            content_types.append(
                f'<Override PartName="/{part}" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
            )
            archive.writestr(part, xml)
        for part, root, xml in (("sharedStrings", "sst", shared_strings), ("styles", "styleSheet", styles)):
            if xml is not None:
                archive.writestr(f"xl/{part}.xml", f'<{root} xmlns="{SHEET_NS}">{xml}</{root}>')
                content_types.append(
                    f'<Override PartName="/xl/{part}.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.{part}+xml"/>'
                )
                relationships.append(
                    f'<Relationship Id="{part}" Type="{OFFICE_REL_NS}/{part}" Target="{part}.xml"/>'
                )
        archive.writestr(
            "[Content_Types].xml",
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            f'{"".join(content_types)}</Types>',
        )
        archive.writestr(
            "xl/workbook.xml",
            f'<workbook xmlns="{SHEET_NS}" xmlns:r="{OFFICE_REL_NS}">'
            f'<workbookPr date1904="{int(date1904)}"/><sheets>{"".join(sheet_declarations)}</sheets></workbook>',
        )
        archive.writestr(
            "xl/_rels/workbook.xml.rels",
            f'<Relationships xmlns="{PACKAGE_REL_NS}">{"".join(relationships)}</Relationships>',
        )
        for info, data in extra_members:
            archive.writestr(info, data)
    return path


def _formula_workbook(path):
    return _build_xlsx(path, {
        "交易": _worksheet(
            f'<row>{_inline("类别")}{_inline("金额")}{_inline("无缓存")}</row>',
            f'<row>{_inline("股票")}<c><f>10+20</f><v>30</v></c></row>',
            f'<row>{_inline("股票")}<c><f>10+20</f></c></row>',
            f'<row>{_inline("债券")}<c t="e"><f>1/0</f><v>#DIV/0!</v></c></row>',
            '<row><c r="C5"><f>SUM(B2:B4)</f></c></row>',
            '<row><c r="C6"/></row>',
        ),
    })


def _profile(path, profile_name="xlsx_ooxml_v1", sheet=None):
    return ProfileOut.model_validate(profile_dataset_path(
        path, dataset_id=path.stem, profile_id="prof_format", parser_profile_id=profile_name, sheet=sheet,
    ))


def _sum_plan(source):
    return PlanOut.model_validate({
        "route": "dsl", "boundary": None,
        "steps": [
            {"id": "s1", "op": "filter", "inputs": [source], "columns": [], "options": {
                "filters": [{"column_id": "c01", "operator": "eq", "value": "股票"}],
            }},
            {"id": "s2", "op": "aggregate", "inputs": ["s1"], "columns": [], "options": {
                "group_by": [],
                "aggregations": [
                    {"output": "row_count", "reducer": "count", "column": None,
                     "count_mode": "rows", "filters": [], "quantile": None},
                    {"output": "total", "reducer": "sum", "column": "c02",
                     "count_mode": None, "filters": [], "quantile": None},
                ],
            }},
        ],
        "result": {
            "kind": "scalar", "source": "s2", "key_columns": [], "order_by": [], "chart": None,
            "fields": [
                {"field": "row_count", "source_field": "row_count", "type": "integer",
                 "unit": None, "nullable": False},
                {"field": "total", "source_field": "total", "type": "decimal",
                 "unit": None, "nullable": True},
            ],
        },
    })


def _context(*datasets):
    return Context(
        run_id="run_format", datasets=list(datasets), policy_id="m1", remaining_ms=20_000,
        plan_retry_count=0, heal_count=0,
    )


def _dataset(path, profile, parser_profile_id, sheet=None):
    return Dataset(
        id=profile.dataset_id, sha256=sha256(path.read_bytes()).hexdigest(), sheet=sheet,
        parser_profile_id=parser_profile_id,
    )


def _ticket(ctx, plan, *profiles):
    profiles = {profile.dataset_id: profile for profile in profiles}
    validated = validate_plan(plan, ctx=ctx, profiles=profiles)
    return {
        "mode": "dsl_run", "run_id": ctx.run_id,
        "datasets": [dataset.model_dump(mode="json") for dataset in ctx.datasets],
        "profiles": {dataset_id: profile.model_dump(mode="json") for dataset_id, profile in profiles.items()},
        "plan": plan.model_dump(mode="json"), "plan_sha256": validated.plan_sha256,
        "basis_card": validated.basis_card.model_dump(mode="json"),
    }


def _execute(path, profile, parser_profile_id, *, sheet=None):
    dataset = _dataset(path, profile, parser_profile_id, sheet)
    ticket = _ticket(_context(dataset), _sum_plan(dataset.id), profile)
    dsl_engine.execute_dsl_job(ticket, path.parent, path.parent)
    return json.loads((path.parent / "result.json").read_bytes())["output"]["fields"]


def _intake_store(tmp_path):
    store = RunStore(tmp_path / "db.sqlite")
    store.init_db()
    return store, tmp_path / "inputs"


def test_xlsx_strings_numbers_dates_and_sheet_selection(tmp_path):
    path = _build_xlsx(
        tmp_path / "sample.xlsx",
        {
            "主表": _worksheet(
                "<row/>",
                f'<row><c t="s"><v>0</v></c>{_inline("数量")}{_inline("价格")}'
                f'{_inline("可用")}{_inline("日期")}{_inline("时间")}<c r="G2"/></row>',
                f'<row><c t="s"><v>1</v></c><c><v>10</v></c>'
                '<c><v>12345678901234567890.1234567890123456789</v></c><c t="b"><v>1</v></c>'
                '<c s="1"><v>59</v></c><c s="2"><v>61.5</v></c></row>',
                f'<row>{_inline("债券")}<c><v>0</v></c><c><v>2.25</v></c><c t="b"><v>false</v></c>'
                '<c s="1"><v>60</v></c><c s="1"><v>61.9999999</v></c></row>',
            ),
            "另一个表": _worksheet(f'<row>{_inline("编号")}</row>', '<row><c><v>1</v></c></row>'),
        },
        shared_strings="<si><t>资产</t></si><si><r><t>股</t></r><r><t>票</t></r></si>",
        styles=(
            '<numFmts count="1"><numFmt numFmtId="164" formatCode="[Red]yyyy-mm-dd&quot;T&quot;hh:mm:ss"/></numFmts>'
            '<cellXfs count="3"><xf numFmtId="0"/><xf numFmtId="14"/><xf numFmtId="164"/></cellXfs>'
        ),
    )

    header, *rows = iter_tabular_rows(path, parser_profile_id="xlsx_ooxml_v1")
    assert header == ["资产", "数量", "价格", "可用", "日期", "时间"]
    assert [[cell.text for cell in row] for row in rows] == [
        ["股票", "10", "12345678901234567890.1234567890123456789", "true",
         "1900-02-28", "1900-03-01T12:00:00"],
        ["债券", "0", "2.25", "false", "1900-02-29", "1900-03-01T23:59:59.991360"],
    ]
    profile = _profile(path)
    assert [column.kind for column in profile.columns] == [
        "text", "integer", "decimal", "boolean", "date", "timestamp",
    ]
    assert profile.issue_codes == ["invalid_dates"]
    assert profile.columns[4].null_count == profile.columns[4].parse_errors == 1
    assert [column.label for column in _profile(path, sheet="另一个表").columns] == ["编号"]
    with pytest.raises(ProfileInputError, match="Worksheet not found: 不存在"):
        _profile(path, sheet="不存在")


def test_xlsx_1904_epoch(tmp_path):
    path = _build_xlsx(
        tmp_path / "epoch.xlsx",
        {"Data": _worksheet(f'<row>{_inline("date")}{_inline("timestamp")}</row>',
                            '<row><c s="0"><v>0</v></c><c s="1"><v>1.5</v></c></row>')},
        date1904=True,
        styles='<cellXfs count="2"><xf numFmtId="14"/><xf numFmtId="22"/></cellXfs>',
    )
    _, row = iter_tabular_rows(path, parser_profile_id="xlsx_ooxml_v1")
    assert [cell.text for cell in row] == ["1904-01-01", "1904-01-02T12:00:00"]


@pytest.mark.parametrize(("date1904", "serial"), [(False, 45292), (True, 43830)])
def test_xlsx_localized_builtin_date_formats(tmp_path, date1904, serial):
    path = _build_xlsx(
        tmp_path / "localized.xlsx",
        {"Data": _worksheet(
            f'<row>{_inline("date27")}{_inline("date50")}</row>',
            f'<row><c s="0"><v>{serial}</v></c><c s="1"><v>{serial}</v></c></row>',
        )},
        date1904=date1904,
        styles='<cellXfs count="2"><xf numFmtId="27"/><xf numFmtId="50"/></cellXfs>',
    )

    _, row = iter_tabular_rows(path, parser_profile_id="xlsx_ooxml_v1")
    assert [cell.text for cell in row] == ["2024-01-01", "2024-01-01"]
    assert [column.kind for column in _profile(path).columns] == ["date", "date"]


def test_xlsx_subsecond_timestamps_in_profile_and_dsl(tmp_path):
    path = _build_xlsx(
        tmp_path / "timestamps.xlsx",
        {"Data": _worksheet(
            f'<row>{_inline("timestamp")}</row>',
            '<row><c><v>45292.5000011574074</v></c></row>',
            '<row><c><v>45292.5000023148148</v></c></row>',
            '<row><c><v>45292.5000011574190</v></c></row>',
        )},
        styles=(
            '<numFmts count="1"><numFmt numFmtId="164" formatCode="yyyy-mm-dd hh:mm:ss.000"/></numFmts>'
            '<cellXfs count="1"><xf numFmtId="164"/></cellXfs>'
        ),
    )
    expected = ["2024-01-01T12:00:00.100", "2024-01-01T12:00:00.200", "2024-01-01T12:00:00.100001"]
    _, *rows = iter_tabular_rows(path, parser_profile_id="xlsx_ooxml_v1")
    assert [row[0].text for row in rows] == expected
    profile = _profile(path)
    assert profile.row_count == 3
    assert profile.columns[0].kind == "timestamp"
    assert profile.columns[0].parse_errors == 0

    dataset = _dataset(path, profile, "xlsx_ooxml_v1")
    plan = PlanOut.model_validate({
        "route": "dsl", "boundary": None,
        "steps": [{"id": "s1", "op": "select", "inputs": [dataset.id], "columns": ["c01"], "options": {}}],
        "result": {
            "kind": "table", "source": "s1", "key_columns": ["timestamp"], "order_by": [], "chart": None,
            "fields": [{"field": "timestamp", "source_field": "c01", "type": "string",
                        "unit": None, "nullable": False}],
        },
    })
    dsl_engine.execute_dsl_job(_ticket(_context(dataset), plan, profile), tmp_path, tmp_path)
    table = json.loads((tmp_path / "table.json").read_bytes())
    assert [row["timestamp"] for row in table["rows"]] == expected


def test_xlsx_shared_string_ignores_phonetic_runs(tmp_path):
    path = _build_xlsx(
        tmp_path / "phonetics.xlsx",
        {"Data": _worksheet(f'<row>{_inline("asset")}</row>', '<row><c t="s"><v>0</v></c></row>')},
        shared_strings=(
            '<si><r><t>株</t></r><r><t>式</t></r>'
            '<rPh sb="0" eb="2"><t>カブシキ</t></rPh><phoneticPr fontId="0"/></si>'
        ),
    )

    _, row = iter_tabular_rows(path, parser_profile_id="xlsx_ooxml_v1")
    assert row[0].text == "株式"


@pytest.mark.parametrize("formula", ['<c r="A1"><f>1+1</f></c>', '<c r="A1" t="e"><f>1/0</f><v>#DIV/0!</v></c>'])
def test_xlsx_rejects_uncached_or_error_formula_header(tmp_path, formula):
    path = _build_xlsx(
        tmp_path / "formula_header.xlsx",
        {"Data": _worksheet(
            f'<row r="1">{formula}</row>',
            '<row r="2"><c r="A2"><v>7</v></c></row>',
            '<row r="3"><c r="A3"><v>3</v></c></row>',
        )},
    )

    with pytest.raises(ProfileInputError, match="Worksheet header contains an uncached or error formula"):
        _profile(path)


def test_xlsx_formula_issues_preserve_kind_and_dsl_uses_null(tmp_path):
    path = _formula_workbook(tmp_path / "formulas.xlsx")
    profile = _profile(path, sheet="交易")
    assert profile.row_count == 4
    assert profile.issue_codes == ["excel_formula_cache_missing", "excel_formula_error"]
    amount, unavailable = profile.columns[1:]
    assert (amount.kind, amount.nullable, amount.null_count, amount.parse_errors) == ("integer", True, 3, 2)
    assert (unavailable.kind, unavailable.nullable, unavailable.null_count, unavailable.parse_errors) == (
        "unknown", True, 4, 1,
    )
    fields = _execute(path, profile, "xlsx_ooxml_v1", sheet="交易")
    assert fields["row_count"]["value"] == 2
    assert fields["total"]["value"] == "30"
    assert fields["total"]["row_count"] == 1


def test_dsl_cell_budget_is_shared_across_input_formats(tmp_path, monkeypatch):
    csv_path = tmp_path / "prices.csv"
    csv_path.write_bytes("类别,金额\n股票,10\n".encode("gb18030"))
    xlsx_path = _build_xlsx(
        tmp_path / "trades.xlsx",
        {"Data": _worksheet(f'<row>{_inline("类别")}{_inline("金额")}</row>',
                            f'<row>{_inline("债券")}<c><v>20</v></c></row>')},
    )
    csv_profile = _profile(csv_path, "csv_gb18030_v1")
    xlsx_profile = _profile(xlsx_path)
    ctx = _context(
        _dataset(csv_path, csv_profile, "csv_gb18030_v1"),
        _dataset(xlsx_path, xlsx_profile, "xlsx_ooxml_v1"),
    )
    ticket = _ticket(ctx, _sum_plan(csv_profile.dataset_id), csv_profile, xlsx_profile)
    monkeypatch.setattr(dsl_engine, "MAX_CELLS", 3)

    with pytest.raises(dsl_engine.DslLimitError, match="cell limit"):
        dsl_engine.execute_dsl_job(ticket, tmp_path, tmp_path)


def test_xlsx_intake_checks_magic_and_leaves_inner_xml_to_container(tmp_path, monkeypatch):
    store, inputs = _intake_store(tmp_path)
    path = tmp_path / "bad.xlsx"
    path.write_bytes(b"%PDF-1.7\n")
    with pytest.raises(IntakeError, match=r"must start with a ZIP signature") as error:
        ingest_dataset(path, store, inputs, session_id="test")
    assert error.value.code == "INPUT_INVALID"

    _build_xlsx(path, {"Data": "<worksheet><"})
    expected = path.read_bytes()
    with monkeypatch.context() as patch:
        patch.setattr(zipfile, "ZipFile", Mock(side_effect=AssertionError("Host opened a workbook")))
        record = ingest_dataset(path, store, inputs, session_id="test", sheet="Data")
    assert record.parser_profile_id == "xlsx_ooxml_v1"
    assert record.sheet == "Data"
    assert record.stored_path.suffix == ".xlsx"
    assert record.stored_path.read_bytes() == expected
    assert store.get_dataset("test", record.dataset_id)["media_type"] == (
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    )
    with pytest.raises(ProfileInputError):
        _profile(path)


@pytest.mark.parametrize("member", ["../outside.xml", "/absolute.xml", "C:/drive.xml", "xl\\unsafe.xml", "xl/symlink.xml"])
def test_xlsx_rejects_unsafe_zip_members(tmp_path, member):
    info = zipfile.ZipInfo(member.replace("\\", "/"))
    if member.endswith("symlink.xml"):
        info.create_system = 3
        info.external_attr = 0o120777 << 16
    path = _build_xlsx(
        tmp_path / "unsafe.xlsx", {"Data": _worksheet(f'<row>{_inline("name")}</row>')},
        extra_members=[(info, b"unused")],
    )
    if "\\" in member:
        # ZipInfo normalizes Windows separators when creating the fixture.
        raw = path.read_bytes()
        normalized = info.filename.encode()
        assert raw.count(normalized) == 2
        path.write_bytes(raw.replace(normalized, member.encode()))
    with pytest.raises(ProfileInputError):
        _profile(path)


def test_xlsx_rejects_encrypted_zip_member(tmp_path):
    path = _build_xlsx(tmp_path / "encrypted.xlsx", {"Data": _worksheet(f'<row>{_inline("name")}</row>')})
    raw = bytearray(path.read_bytes())
    first_central = raw.index(b"PK\x01\x02")
    for flag_offset in (6, first_central + 8):
        flags, = struct.unpack_from("<H", raw, flag_offset)
        struct.pack_into("<H", raw, flag_offset, flags | 1)
    path.write_bytes(raw)
    with pytest.raises(ProfileInputError):
        _profile(path)


@pytest.mark.parametrize("encoding", ["utf-8", "utf-16"])
def test_xlsx_rejects_xml_declarations(tmp_path, encoding):
    xml = (
        '<!DOCTYPE worksheet [<!ENTITY sample "entity content">]>'
        '<worksheet><sheetData><row><c t="inlineStr"><is><t>&sample;</t></is></c></row></sheetData></worksheet>'
    )
    path = _build_xlsx(tmp_path / "unsafe.xlsx", {"Data": xml.encode(encoding)})
    with pytest.raises(ProfileInputError, match="Unsafe XML declaration in workbook"):
        _profile(path)


@pytest.mark.parametrize("spoof_size", [False, True], ids=["declared-size", "spoofed-size"])
def test_xlsx_streams_actual_uncompressed_bytes(tmp_path, spoof_size):
    path = _build_xlsx(tmp_path / "large.xlsx", {"Data": _worksheet(f'<row>{_inline("value")}</row>')})
    with zipfile.ZipFile(path, "a", compression=zipfile.ZIP_DEFLATED) as archive:
        with archive.open("xl/sharedStrings.xml", "w") as member:
            member.write(b"<sst>")
            for _ in range(MAX_XLSX_UNCOMPRESSED_BYTES // (64 * 1024)):
                member.write(b" " * (64 * 1024))
            member.write(b"</sst>")
    if spoof_size:
        raw = bytearray(path.read_bytes())
        central_header = raw.rindex(b"xl/sharedStrings.xml") - 46
        assert raw[central_header:central_header + 4] == b"PK\x01\x02"
        struct.pack_into("<I", raw, central_header + 24, 11)
        path.write_bytes(raw)
    with pytest.raises(ProfileLimitError, match="Excel uncompressed size exceeds 48 MiB"):
        _profile(path)


def test_xlsx_rejects_column_past_excel_column_ax(tmp_path):
    path = _build_xlsx(
        tmp_path / "wide.xlsx",
        {"Data": _worksheet(f'<row>{_inline("name")}</row>', '<row><c r="AY2"><v>1</v></c></row>')},
    )
    with pytest.raises(ProfileLimitError, match="Column count exceeds 50"):
        _profile(path)


@pytest.mark.parametrize(
    ("encoding", "parser", "delimiter"),
    [("gb18030", "csv_gb18030_v1", ","), ("gb18030", "csv_auto_v1", ","), ("utf-8", "csv_auto_v1", ";")],
)
def test_csv_formats_match_utf8_profiles_and_aggregates(tmp_path, encoding, parser, delimiter):
    path = tmp_path / "data.csv"
    path.write_bytes(CSV_TEXT.encode("utf-8"))
    control = _profile(path, "csv_utf8_v1")
    control_fields = _execute(path, control, "csv_utf8_v1")
    path.write_bytes(CSV_TEXT.replace(",", delimiter).encode(encoding))
    actual = _profile(path, parser)
    assert actual == control
    assert _execute(path, actual, parser) == control_fields


def test_csv_auto_rejects_gb18030_character_that_collides_with_utf8(tmp_path):
    path = tmp_path / "ambiguous.csv"
    path.write_bytes(b"\xd2\xbb\n7\n")
    with pytest.raises(TabularInputError, match="CSV encoding is ambiguous between UTF-8 and GB18030"):
        resolve_csv_format(path, "csv_auto_v1")
    explicit_gb18030 = _profile(path, "csv_gb18030_v1")
    assert explicit_gb18030.columns[0].label == "一"

    path.write_bytes("一\n7\n".encode("utf-8"))
    assert _profile(path, "csv_utf8_v1") == explicit_gb18030

    path.write_bytes("һ\n7\n".encode("utf-8-sig"))
    assert _profile(path, "csv_auto_v1").columns[0].label == "һ"


@pytest.mark.parametrize("content", ["上海\n7\n", "北京\n7\n", "记录\n7\n", "地区,品类\n华东,电子"])
def test_csv_auto_prefers_ordinary_utf8_chinese(tmp_path, content):
    path = tmp_path / "ordinary.csv"
    path.write_bytes(content.encode("utf-8"))

    assert resolve_csv_format(path, "csv_auto_v1") == ("utf-8-sig", ",")
    assert _profile(path, "csv_auto_v1") == _profile(path, "csv_utf8_v1")


def test_csv_explicit_gb18030_resolves_gbk_extension_collision(tmp_path):
    path = tmp_path / "gbk_extension.csv"
    content = "鍖椾含\n7\n".encode("gb18030")
    assert content == "北京\n7\n".encode("utf-8")
    path.write_bytes(content)

    assert _profile(path, "csv_auto_v1").columns[0].label == "北京"
    assert _profile(path, "csv_gb18030_v1").columns[0].label == "鍖椾含"


def test_csv_auto_rejects_corrupt_utf8_bom_even_when_gb18030_can_decode(tmp_path):
    path = tmp_path / "bom.csv"
    content = codecs.BOM_UTF8 + "金额A\n1\n".encode("gb18030")
    assert content.decode("gb18030")
    path.write_bytes(content)

    with pytest.raises(TabularInputError, match="CSV encoding is invalid or corrupted"):
        list(iter_tabular_rows(path, parser_profile_id="csv_auto_v1"))


@pytest.mark.parametrize(("text", "encoding", "also_utf8"), [
    ("璁扮被", "gb2312", "记类"),
    ("酄佷腑", "gb18030", "\u0801中"),
])
def test_csv_auto_rejects_chinese_text_with_valid_three_byte_utf8(tmp_path, text, encoding, also_utf8):
    path = tmp_path / "ambiguous.csv"
    content = f"{text}\n7\n".encode(encoding)
    assert content.decode("utf-8") == f"{also_utf8}\n7\n"
    path.write_bytes(content)

    with pytest.raises(TabularInputError, match="CSV encoding is ambiguous between UTF-8 and GB18030"):
        list(iter_tabular_rows(path, parser_profile_id="csv_auto_v1"))


def test_csv_auto_samples_complete_multiline_records(tmp_path):
    path = tmp_path / "multiline.csv"
    path.write_text('id;note\n' + '1;plain\n' * 18 + '2;"first\nsecond"\n3;last\n', encoding="ascii", newline="")

    profile = _profile(path, "csv_auto_v1")
    assert [column.label for column in profile.columns] == ["id", "note"]
    assert profile.row_count == 20
    _, *rows = iter_tabular_rows(path, parser_profile_id="csv_auto_v1")
    assert [[cell.text for cell in row] for row in rows[-2:]] == [["2", "first\nsecond"], ["3", "last"]]


@pytest.mark.parametrize(
    ("parser", "message"),
    [("csv_gb18030_v1", "GB18030"), ("csv_auto_v1", "CSV encoding is invalid or corrupted")],
)
def test_corrupt_csv_errors_preserve_snapshot(tmp_path, parser, message):
    path = tmp_path / "corrupt.csv"
    content = "类别,金额\n股票,10\n".encode("gb18030") + b"\xff\n"
    path.write_bytes(content)
    store, inputs = _intake_store(tmp_path)
    record = ingest_dataset(path, store, inputs, session_id="test", parser_profile_id=parser)
    with pytest.raises(ProfileInputError, match=message):
        _profile(record.stored_path, parser)
    assert path.read_bytes() == record.stored_path.read_bytes() == content


@pytest.mark.parametrize("parser", ["xlsx_ooxml_v1", "csv_gb18030_v1", "csv_auto_v1"])
def test_host_dsl_runner_dispatches_workbook_and_gb18030(tmp_path, monkeypatch, parser):
    is_xlsx = parser == "xlsx_ooxml_v1"
    path = tmp_path / ("data.xlsx" if is_xlsx else "data.csv")
    if is_xlsx:
        _formula_workbook(path)
    else:
        path.write_bytes(CSV_TEXT.encode("gb18030"))
    sheet = "交易" if is_xlsx else None
    profile = _profile(path, parser, sheet)
    profiles = {profile.dataset_id: profile}
    store, inputs = _intake_store(tmp_path)
    record = ingest_dataset(
        path, store, inputs, session_id="test", dataset_id=path.stem, parser_profile_id=parser, sheet=sheet,
    )
    store.put_cached_profile(record.sha256, profile.model_dump_json(), sheet=sheet, parser_profile_id=parser)
    ctx = _context(record.dataset)
    validated = validate_plan(_sum_plan(record.dataset_id), ctx=ctx, profiles=profiles)
    executor = Mock(spec=SandboxExecutor)
    executor.run_container.return_value = RunResult(ctx.run_id, IMAGE_ID, exit_code=0)
    monkeypatch.setattr(zipfile, "ZipFile", Mock(side_effect=AssertionError("Host opened a workbook")))

    run_dsl_plan(
        executor, store, IMAGE_ID, session_id="test", ctx=ctx, validated=validated,
        profiles=profiles, inputs_root=inputs,
    )

    executor.run_container.assert_called_once()
    call = executor.run_container.call_args
    assert call.args[0]["datasets"] == [record.dataset.model_dump(mode="json")]
    assert call.kwargs["inputs"] == {path.name: path.read_bytes()}
