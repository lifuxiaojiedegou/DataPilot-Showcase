"""The offline Python demo runs with the uploaded dataset's frozen import options."""

import pytest

from test_m4_step2_api import (
    RETAIL, _events, _ok, _scenario_question, _session, _submit, _upload, api, setup,
)


@pytest.mark.parametrize(
    ("parser_profile_id", "header_row", "delimiter", "encoding"),
    [
        ("csv_auto_v1", 1, ";", "utf-8-sig"),
        ("csv_utf8_v1", 2, ",", "utf-8"),
        ("csv_gb18030_v1", 1, ",", "gb18030"),
    ],
)
def test_offline_python_demo_uses_frozen_csv_options(api, parser_profile_id, header_row, delimiter, encoding):
    client, _, _, executor = api
    session, headers = _session(client)
    rows = RETAIL.decode() + "order_4,4,2025-10-05,数码,东,,0\n"
    csv_text = rows.replace(",", delimiter)
    if header_row == 2:
        csv_text = "销售月报\n" + csv_text
    dataset = _ok(_upload(client, headers, csv_text.encode(encoding), parser_profile_id=parser_profile_id), 201)
    dataset_id = dataset["dataset_id"]
    if header_row != 1:
        url = f"/api/sessions/{session['session_id']}/datasets/{dataset_id}/options"
        _ok(client.patch(url, headers=headers, json={"header_row": header_row}))

    question = _scenario_question(client, "python_audited_demo")
    run_id = _ok(_submit(client, headers, question, [dataset_id], authorize_python=True), 202)["run_id"]
    terminal = _events(client, run_id, headers)[-1]
    assert terminal["status"] == "SUCCEEDED", terminal
    detail = _ok(client.get(f"/api/runs/{run_id}", headers=headers))
    assert detail["verification_level"] == "sandbox_audited"
    metric, = detail["manifest"]["metrics"]
    assert (metric["metric_id"], metric["canonical_value"], metric["row_count"]) == (
        "median_absolute_deviation", "10", 3,
    )
    assert detail["basis_card"]["filters"][0]["column_id"] == "c06"
    ticket, = [ticket for mode, owner, ticket in executor.tickets if mode == "python_run" and owner == run_id]
    frozen, = ticket["datasets"]
    assert (frozen["parser_profile_id"], frozen.get("header_row", 1)) == (parser_profile_id, header_row)
