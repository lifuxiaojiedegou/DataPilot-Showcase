import json
from concurrent.futures import ThreadPoolExecutor, TimeoutError
from contextlib import contextmanager
from threading import Event

import pytest

from agent_app.api.publications import _column_labels
from agent_app.interactive.schemas import DatasetPointer
from agent_app.runtime_core.profile import PROFILE_VERSION
from agent_app.sandbox.profile_runner import run_profile_dataset

from test_m4_step2_api import IMAGE, _error, _ok, _session, _upload, api, setup
from test_ux_round2_import_preview import _profile, _run_aggregate


def test_legacy_profile_is_display_only_and_historical_snapshot_is_reprofiled(api, tmp_path):
    client, _, store, executor = api
    session, headers = _session(client)
    session_id = session["session_id"]
    path = tmp_path / "sales.csv"
    path.write_bytes(b"store_id,sales\n00123,10\n123,20\n")
    uploaded = _ok(_upload(client, headers, path.read_bytes(), dataset_id="sales"), 201)
    pointer = DatasetPointer(
        dataset_id="sales", version=1, sha256=uploaded["sha256"], sheet=None,
        parser_profile_id=uploaded["parser_profile_id"],
    )
    legacy = _profile(path).model_dump(mode="json")
    legacy["columns"][0].update(kind="decimal", label="legacy store ID")
    store.put_cached_profile(pointer.sha256, json.dumps(legacy), parser_profile_id=pointer.parser_profile_id,
                             profile_version="v1")
    assert _column_labels(store, [pointer])["sales.c01"] == "legacy store ID"
    assert _column_labels(store, [pointer.model_copy(update={"text_columns": ["c01"]})]) == {}
    opt_pointer = pointer.model_copy(update={"header_row": 2, "text_columns": ["c01"]})
    store.put_cached_profile(
        opt_pointer.sha256, json.dumps(legacy), parser_profile_id=opt_pointer.parser_profile_id,
        profile_version="v1:h2:tc01",
    )
    assert _column_labels(store, [opt_pointer])["sales.c01"] == "legacy store ID"
    legacy["columns"][0]["label"] = "v2 store ID"
    store.put_cached_profile(pointer.sha256, json.dumps(legacy), parser_profile_id=pointer.parser_profile_id,
                             profile_version="v2")
    assert _column_labels(store, [pointer])["sales.c01"] == "v2 store ID"

    _ok(client.patch(f"/api/sessions/{session_id}/datasets/sales/options", headers=headers,
                     json={"auto_profile": False, "text_columns": ["c02"]}))
    result = run_profile_dataset(executor, store, IMAGE, session_id=session_id, dataset_id="sales",
                                 dataset_version=pointer.version)
    assert not result.cache_hit
    assert [ticket[0] for ticket in executor.tickets] == ["profile"]
    assert result.profile.columns[0].kind == "text"
    assert store.get_cached_profile(pointer.sha256, parser_profile_id=pointer.parser_profile_id,
                                    profile_version=PROFILE_VERSION) == result.profile.model_dump_json()
    assert _column_labels(store, [pointer])["sales.c01"] == "store_id"
    _run_aggregate(path, result.profile, parser_profile_id=pointer.parser_profile_id, grouped=True)
    rows = json.loads((tmp_path / "table.json").read_bytes())["rows"]
    assert {row["store"]: row["total"] for row in rows} == {"00123": "10", "123": "20"}


@pytest.mark.parametrize("auto_profile", [True, False])
def test_options_reject_unknown_text_override_without_publishing(api, auto_profile):
    client, _, store, _ = api
    session, headers = _session(client)
    session_id = session["session_id"]
    _ok(_upload(client, headers, b"Report\nstore,sales\nA,10\n", dataset_id="sales"), 201)
    url = f"/api/sessions/{session_id}/datasets/sales/options"
    if not auto_profile:
        # Cache header 2 with another override, then make header 1 current again.
        _ok(client.patch(url, headers=headers, json={"header_row": 2, "text_columns": ["c01"]}))
        _ok(client.patch(url, headers=headers, json={"header_row": 1, "auto_profile": False}))
    original = store.get_dataset(session_id, "sales")
    response = client.patch(url, headers=headers, json={
        "header_row": 2, "text_columns": ["c99"], "auto_profile": auto_profile,
    })
    _error(response, 400, "INPUT_INVALID")
    assert store.get_dataset(session_id, "sales") == original
    assert store.get_dataset(session_id, "sales", original["version"] + 1) is None


def test_options_wait_for_failed_profile_without_inheriting_unpublished_header(api, monkeypatch):
    client, app, store, executor = api
    session, headers = _session(client)
    session_id = session["session_id"]
    _ok(_upload(client, headers, b"store,sales\nA,10\n", dataset_id="sales"), 201)
    url = f"/api/sessions/{session_id}/datasets/sales/options"
    profile_entered, finish_profile, second_entered = Event(), Event(), Event()
    run_container = executor.run_container
    options_lock = app.state.runtime.dataset_options_lock

    def pause_profile(ticket, **kwargs):
        assert ticket["header_row"] == 9
        profile_entered.set()
        assert finish_profile.wait(10)
        return run_container(ticket, **kwargs)

    @contextmanager
    def observe_options_lock(*args):
        if profile_entered.is_set():
            second_entered.set()
        with options_lock(*args):
            yield

    monkeypatch.setattr(executor, "run_container", pause_profile)
    monkeypatch.setattr(app.state.runtime, "dataset_options_lock", observe_options_lock)
    with ThreadPoolExecutor(2) as requests:
        bad = requests.submit(client.patch, url, headers=headers, json={"header_row": 9})
        try:
            assert profile_entered.wait(10)
            good = requests.submit(client.patch, url, headers=headers, json={"auto_profile": False})
            assert second_entered.wait(10)
            assert store.get_dataset(session_id, "sales")["version"] == 1
            with pytest.raises(TimeoutError):
                good.result(timeout=0.2)
        finally:
            finish_profile.set()
        _error(bad.result(timeout=10), 400, "INPUT_INVALID")
        saved = _ok(good.result(timeout=10))["dataset"]
    assert (saved["version"], saved["header_row"]) == (2, 1)
    assert store.get_dataset(session_id, "sales")["header_row"] == 1
    assert store.get_dataset(session_id, "sales", 3) is None
