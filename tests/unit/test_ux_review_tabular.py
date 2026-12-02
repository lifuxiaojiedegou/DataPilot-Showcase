import pytest

from agent_app.runtime_core.profile import profile_dataset_path
from agent_app.runtime_core.tabular import preview_tabular_path

from test_m2_formats import _build_xlsx, _inline, _worksheet
from test_m4_step2_api import _error, _ok, _session, _upload, api, setup


@pytest.mark.parametrize("blank_row", ["", '<row r="2"/>'])
def test_xlsx_preview_and_options_use_physical_header_rows(api, tmp_path, blank_row):
    client, _, _, _ = api
    path = _build_xlsx(tmp_path / "sales.xlsx", {"Sales": _worksheet(
        f'<row r="1">{_inline("Report", "A1")}</row>',
        blank_row,
        f'<row r="3">{_inline("store", "A3")}{_inline("sales", "B3")}</row>',
        f'<row>{_inline("甲店", "A4")}<c r="B4"><v>1200</v></c></row>',
    )})
    session, headers = _session(client)
    _ok(_upload(client, headers, path.read_bytes(), dataset_id="sales", filename=path.name), 201)
    url = f"/api/sessions/{session['session_id']}/datasets/sales"

    preview = _ok(client.post(f"{url}/preview", headers=headers))
    assert preview["rows"] == [
        {"row_number": 1, "cells": ["Report"]},
        {"row_number": 2, "cells": []},
        {"row_number": 3, "cells": ["store", "sales"]},
        {"row_number": 4, "cells": ["甲店", "1200"]},
    ]
    _error(client.patch(f"{url}/options", headers=headers, json={"header_row": 2}), 400, "INPUT_INVALID")
    updated = _ok(client.patch(f"{url}/options", headers=headers, json={"header_row": 3}))
    assert [column["label"] for column in updated["profile"]["columns"]] == ["store", "sales"]
    assert updated["profile"]["row_count"] == 1


def test_csv_rejects_an_all_empty_header(api):
    client, _, _, _ = api
    session, headers = _session(client)
    _ok(_upload(client, headers, b",,\n1,2,3\n", dataset_id="blank"), 201)
    url = f"/api/sessions/{session['session_id']}/datasets/blank/profile"
    _error(client.post(url, headers=headers), 400, "INPUT_INVALID")


@pytest.mark.parametrize(("title", "preview_delimiter", "preview_cells"), [
    ("Report", ";", [["Report"], ["store", "sales"], ["甲店", "1200"]]),
    ("Report,by store", ",", [["Report", "by store"], ["store;sales"], ["甲店;1200"]]),
])
def test_csv_auto_delimiter_uses_selected_header_and_previews_title_row(tmp_path, title, preview_delimiter, preview_cells):
    path = tmp_path / "sales.csv"
    path.write_text(f"{title}\nstore;sales\n甲店;1200\n", encoding="utf-8")
    options = {"parser_profile_id": "csv_auto_v1"}

    preview = preview_tabular_path(path, **options)
    assert preview["resolved_delimiter"] == preview_delimiter
    assert [row["cells"] for row in preview["rows"]] == preview_cells
    profile = profile_dataset_path(path, dataset_id="sales", profile_id="prof_sales", header_row=2, **options)
    assert [column["label"] for column in profile["columns"]] == ["store", "sales"]
    assert profile["row_count"] == 1
