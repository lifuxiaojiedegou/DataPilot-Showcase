import json
from hashlib import sha256

import pytest

from agent_app.api.publications import Publication, replay_datasets
from agent_app.runtime_core.dsl_engine import execute_dsl_job
from agent_app.runtime_core.profile import PROFILE_VERSION, ProfileInputError, profile_cache_version, profile_dataset_path
from agent_app.runtime_core.tabular import TabularInputError, iter_tabular_rows, preview_tabular_path
from agent_app.schemas import Dataset, PlanOut, ProfileOut

from test_m2_formats import _build_xlsx, _context, _inline, _ticket, _worksheet
from test_m4_step2_api import (
    RETAIL, _error, _events, _ok, _scenario_question, _session, _submit, _upload, api, setup,
)


def _sales_workbook(path):
    merged = _worksheet(
        f'<row r="1">{_inline("销售月报", "A1")}</row>',
        f'<row r="2">{_inline("门店", "A2")}{_inline("销售额", "B2")}</row>',
        f'<row r="3">{_inline("甲店", "A3")}<c r="B3"><v>1200</v></c></row>',
    ).replace("</worksheet>", '<mergeCells count="1"><mergeCell ref="A1:B1"/></mergeCells></worksheet>')
    return _build_xlsx(path, {"销售": merged, "说明": _worksheet(f'<row>{_inline("说明")}</row>')})


def _profile(path, **options):
    return ProfileOut.model_validate(profile_dataset_path(
        path, dataset_id=path.stem, profile_id="prof_preview", **options,
    ))


def _run_aggregate(path, profile, *, parser_profile_id="csv_utf8_v1", header_row=1, text_columns=(), grouped=False):
    dataset = Dataset(
        id=path.stem, sha256=sha256(path.read_bytes()).hexdigest(), sheet=None,
        parser_profile_id=parser_profile_id, header_row=header_row, text_columns=list(text_columns),
    )
    fields = [{"field": "total", "source_field": "total", "type": "decimal", "unit": None, "nullable": True}]
    if grouped:
        fields.insert(0, {"field": "store", "source_field": "c01", "type": "string", "unit": None, "nullable": False})
    plan = PlanOut.model_validate({
        "route": "dsl", "boundary": None,
        "steps": [{"id": "s1", "op": "aggregate", "inputs": [dataset.id], "columns": [], "options": {
            "group_by": ["c01"] if grouped else [],
            "aggregations": [{"output": "total", "reducer": "sum", "column": "c02",
                              "count_mode": None, "filters": [], "quantile": None}],
        }}],
        "result": {
            "kind": "table" if grouped else "scalar", "source": "s1", "fields": fields,
            "key_columns": ["store"] if grouped else [], "order_by": [], "chart": None,
        },
    })
    execute_dsl_job(_ticket(_context(dataset), plan, profile), path.parent, path.parent)


def test_merged_title_preview_profile_and_dsl(tmp_path):
    path = _sales_workbook(tmp_path / "sales.xlsx")
    options = {"parser_profile_id": "xlsx_ooxml_v1"}
    assert preview_tabular_path(path, **options) == {
        **options, "resolved_sheet": "销售", "sheets": ["销售", "说明"],
        "resolved_encoding": None, "resolved_delimiter": None, "total_preview_rows": 3,
        "truncated_cols": False, "rows": [
            {"row_number": 1, "cells": ["销售月报"]},
            {"row_number": 2, "cells": ["门店", "销售额"]},
            {"row_number": 3, "cells": ["甲店", "1200"]},
        ],
    }
    assert [column.label for column in _profile(path, **options).columns] == ["销售月报"]
    profile = _profile(path, **options, header_row=2)
    assert profile.row_count == 1
    assert [column.label for column in profile.columns] == ["门店", "销售额"]
    _run_aggregate(path, profile, **options, header_row=2)
    result = json.loads((tmp_path / "result.json").read_bytes())["output"]
    assert result["fields"]["total"]["value"] == "1200"


@pytest.mark.parametrize("ids", [("101", "102"), ("00123", "123")])
def test_text_override_preserves_distinct_group_keys(tmp_path, ids):
    path = tmp_path / "sales.csv"
    path.write_text(f"store,amount\n{ids[0]},10\n{ids[1]},20\n", encoding="utf-8")
    profile = _profile(path, text_columns=["c01"])
    assert profile.columns[0].kind == "text"
    assert profile.columns[0].parse_errors == 0
    _run_aggregate(path, profile, text_columns=["c01"], grouped=True)
    table = json.loads((tmp_path / "table.json").read_bytes())
    assert {row["store"]: row["total"] for row in table["rows"]} == {ids[0]: "10", ids[1]: "20"}


def test_profile_versions_and_csv_preview_limits(tmp_path):
    assert profile_cache_version(1, []) == PROFILE_VERSION
    assert profile_cache_version(2, []) == f"{PROFILE_VERSION}:h2:t"
    assert profile_cache_version(2, ["c10", "c01", "c10", "c02"]) == f"{PROFILE_VERSION}:h2:tc01,c02,c10"
    with pytest.raises(ProfileInputError):
        profile_cache_version(1, ["c00"])
    path = tmp_path / "preamble.csv"
    path.write_text(f"report\n\nstore,amount,extra\n{'a' * 130},1200,0\n", encoding="utf-8")
    options = {"parser_profile_id": "csv_utf8_v1"}
    preview = preview_tabular_path(path, **options, max_rows=4, max_cols=2)
    assert preview["rows"] == [
        {"row_number": 1, "cells": ["report"]}, {"row_number": 2, "cells": []},
        {"row_number": 3, "cells": ["store", "amount"]}, {"row_number": 4, "cells": ["a" * 120, "1200"]},
    ]
    assert preview["truncated_cols"] is True
    assert preview["resolved_delimiter"] == ","
    assert next(iter_tabular_rows(path, **options, header_row=3)) == ["store", "amount", "extra"]
    for invalid in (True, 0, 2, 5, 101):
        with pytest.raises(TabularInputError):
            next(iter_tabular_rows(path, **options, header_row=invalid))


def test_xlsx_preview_clips_wide_rows_and_keeps_empty_rows(tmp_path):
    path = _build_xlsx(tmp_path / "wide.xlsx", {"Data": _worksheet(
        '<row r="1"><c r="A1"/></row>',
        f'<row r="2">{_inline("header", "A2")}<c r="XFD2"/></row>',
        f'<row r="3">{_inline("value", "A3")}{_inline("beyond limit", "XFD3")}</row>',
    )})
    preview = preview_tabular_path(path, parser_profile_id="xlsx_ooxml_v1", max_cols=2)
    assert preview["rows"] == [
        {"row_number": 1, "cells": []},
        {"row_number": 2, "cells": ["header"]},
        {"row_number": 3, "cells": ["value", ""]},
    ]
    assert preview["truncated_cols"] is True


def test_preview_uses_current_or_explicit_default_sheet(api, tmp_path):
    client, _, store, executor = api
    session, headers = _session(client)
    workbook = _sales_workbook(tmp_path / "sales.xlsx")
    _ok(_upload(client, headers, workbook.read_bytes(), dataset_id="sales", filename="sales.xlsx", sheet="说明"), 201)
    url = f"/api/sessions/{session['session_id']}/datasets/sales/preview"
    chosen = _ok(client.post(url, headers=headers))
    assert chosen["resolved_sheet"] == "说明"
    preview = _ok(client.post(url, headers=headers, json={"sheet": None, "max_rows": 2}))
    assert preview["dataset_id"] == "sales"
    assert preview["version"] == 1
    assert preview["resolved_sheet"] == "销售"
    assert preview["sheets"] == ["销售", "说明"]
    assert preview["rows"][-1] == {"row_number": 2, "cells": ["门店", "销售额"]}
    assert store.get_dataset(session["session_id"], "sales")["sheet"] == "说明"
    _error(client.post(url, headers=headers, json={"sheet": "missing"}), 400, "INPUT_INVALID")
    assert [mode for mode, _, _ in executor.tickets] == ["preview", "preview", "preview"]


def test_preview_returns_full_bounded_unicode_payload(api):
    client, _, _, _ = api
    session, headers = _session(client)
    cell = "销售" * 60
    row = ",".join([cell] * 30) + "\n"
    _ok(_upload(client, headers, (row * 30).encode(), dataset_id="wide"), 201)
    url = f"/api/sessions/{session['session_id']}/datasets/wide/preview"
    preview = _ok(client.post(url, headers=headers, json={"max_rows": 30}))
    assert preview["total_preview_rows"] == 30
    assert preview["truncated_cols"] is False
    assert preview["rows"][-1] == {"row_number": 30, "cells": [cell] * 30}


def test_options_version_rollback_and_frozen_replay(api):
    client, _, store, _ = api
    session, headers = _session(client)
    sid = session["session_id"]
    original = _ok(_upload(client, headers, "销售月报\n".encode() + RETAIL), 201)
    url = f"/api/sessions/{sid}/datasets/retail_orders/options"
    updated = _ok(client.patch(url, headers=headers, json={"header_row": 2, "text_columns": ["c01"]}))
    assert updated["dataset"]["version"] == 2
    assert updated["dataset"]["sha256"] == original["sha256"]
    assert updated["dataset"]["header_row"] == 2
    assert updated["dataset"]["text_columns"] == ["c01"]
    assert updated["profile"]["row_count"] == 3
    v1, v2 = (store.get_dataset(sid, "retail_orders", version) for version in (1, 2))
    assert v1["stored_path"] == v2["stored_path"]
    assert v1["header_row"] == 1
    _error(client.patch(url, headers=headers, json={"header_row": 100}), 400, "INPUT_INVALID")
    assert store.get_dataset(sid, "retail_orders", 3) is None
    assert store.get_dataset(sid, "retail_orders")["version"] == 2

    question = _scenario_question(client, "orders_category_summary")
    run_id = _ok(_submit(client, headers, question, ["retail_orders"]), 202)["run_id"]
    terminal = _events(client, run_id, headers)[-1]
    assert terminal["status"] == "SUCCEEDED", terminal
    publication = Publication(store, store.get_run_for_session(run_id, sid))
    manifest = publication.manifest()
    frozen, = replay_datasets(publication.replay(manifest), manifest)
    assert (frozen.version, frozen.header_row, frozen.text_columns) == (2, 2, ["c01"])
    run_url = f"/api/runs/{run_id}"
    assert _ok(client.get(run_url, headers=headers))["stale_inputs"] is False

    changed = _ok(client.patch(url, headers=headers, json={"text_columns": [], "auto_profile": False}))
    assert changed["dataset"]["version"] == 3
    assert changed["profile"] is None
    assert changed["dataset"]["cached_profile"] is None
    assert _ok(client.get(run_url, headers=headers))["stale_inputs"] is True
    restored = _ok(client.patch(url, headers=headers, json={"text_columns": ["c01"], "auto_profile": False}))
    assert restored["dataset"]["version"] == 4
    assert restored["dataset"]["cached_profile"] == updated["profile"]
    replay_id = _ok(client.post(f"{run_url}/replay", headers=headers), 202)["run_id"]
    terminal = _events(client, replay_id, headers)[-1]
    assert terminal["status"] == "SUCCEEDED", terminal
    detail = _ok(client.get(f"/api/runs/{replay_id}", headers=headers))
    assert detail["replay_summary"]["datasets"][0] == frozen.model_dump(by_alias=True, exclude={"dataset_id"}) | {
        "id": "retail_orders",
    }
