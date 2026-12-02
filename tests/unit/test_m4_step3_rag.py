"""M4 Step 3 tests: offline SHA-256-verified Chroma dictionary RAG (RFC §5.3 & §7)."""

from __future__ import annotations

import json
import runpy
import shutil
import socket
import sqlite3
import urllib.request
from contextlib import closing
from hashlib import sha256
from pathlib import Path
from unittest.mock import call, patch

import pytest
from fastapi.testclient import TestClient

from agent_app.api.app import create_app
from agent_app.api.scenarios import InteractiveDemoPlanner
from agent_app.rag.dictionary import (
    DEFAULT_ASSETS_DIR,
    DEFAULT_INDEX_DIR,
    DictionaryRetriever,
    RagHit,
    RagQueryError,
    RagStartupError,
    _import_chromadb,
)
_import_chromadb()
from chromadb.api.models.Collection import Collection
from agent_app.storage.db import RunStore
from test_m4_step2_api import (
    IMAGE,
    REPO,
    LocalExecutor,
    _error,
    _events,
    _ok,
    _scenario,
    _scenario_question,
    _session,
    _submit,
    _upload,
)


@pytest.fixture
def rag_setup(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(REPO / "src" / "agent_app"))
    entry = runpy.run_path(str(REPO / "docker" / "sandbox" / "entrypoint.py"))["main"]
    monkeypatch.setitem(entry.__globals__, "prepare_matplotlib", lambda: None)
    store = RunStore(tmp_path / "runs.sqlite")
    executor = LocalExecutor(store, tmp_path, entry)

    def app_factory(**kwargs):
        return create_app(store=store, executor=executor, data_root=tmp_path, image_id=IMAGE, enable_mcp=False, **kwargs)

    return app_factory, store, executor


@pytest.fixture
def copied_rag(tmp_path):
    assets = tmp_path / "assets"
    index = tmp_path / "chroma_index"
    shutil.copytree(DEFAULT_ASSETS_DIR, assets, ignore=shutil.ignore_patterns("chroma_index"))
    shutil.copytree(DEFAULT_INDEX_DIR, index)
    return assets, index


def _index_hashes(index):
    return {path.relative_to(index).as_posix(): sha256(path.read_bytes()).hexdigest()
            for path in index.rglob("*") if path.is_file()}


def _retail_inputs(client, headers):
    dataset = _ok(_upload(client, headers), 201)
    return _scenario_question(client, "orders_category_summary"), [dataset["dataset_id"]]


def _hit(document_id, text):
    return RagHit(document_id=document_id, title="Test dictionary", category="test", text=text, score=1.0)


def _observe_planner(monkeypatch):
    contexts = []
    base = InteractiveDemoPlanner()

    class ObservedPlanner:
        clarification_options = staticmethod(base.clarification_options)

        def model_metadata(self, stage):
            return base.model_metadata(stage)

        def propose_plan(self, plan_in, *, retry_feedback=None, retry_index=0, turn_context=None):
            contexts.append(turn_context)
            return base.propose_plan(
                plan_in, retry_feedback=retry_feedback, retry_index=retry_index, turn_context=turn_context,
            )

    monkeypatch.setattr("agent_app.api.app.InteractiveDemoPlanner", ObservedPlanner)
    return contexts


def test_offline_load_and_recall_with_network_blocked_and_empty_cache(tmp_path: Path, monkeypatch):
    empty_cache = tmp_path / "empty_cache"
    empty_cache.mkdir()
    monkeypatch.setenv("XDG_CACHE_HOME", str(empty_cache))
    monkeypatch.setenv("CHROMA_CACHE_DIR", str(empty_cache))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")

    def _forbid_network(*args, **kwargs):
        raise AssertionError("Offline RAG must never access the network")

    with patch.object(socket, "create_connection", side_effect=_forbid_network), patch.object(
        urllib.request, "urlopen", side_effect=_forbid_network
    ), closing(DictionaryRetriever.load(DEFAULT_ASSETS_DIR, DEFAULT_INDEX_DIR)) as retriever:
        sharpe_hits = retriever.retrieve("计算 A03 的年化夏普比率与无风险利率对齐", top_k=3)
        disclosure_hits = retriever.retrieve("按 published_at 匹配已披露财报，防止前视偏差", top_k=3)
        c10_hits = retriever.retrieve("计算 C10 单季 ROE 平均权益为零", top_k=3)

    assert sharpe_hits[0].document_id == "finance.sharpe.v1"
    assert disclosure_hits[0].document_id == "finance.disclosure-asof.v1"
    assert "finance.roe.v1" in {hit.document_id for hit in c10_hits}
    assert "corp.c10.footnote.v1" in {hit.document_id for hit in c10_hits}
    assert list(empty_cache.iterdir()) == []


def test_fail_closed_on_tampered_corpus_model_or_missing_index(tmp_path: Path, copied_rag):
    assets, index = copied_rag

    # Baseline copy loads cleanly
    with closing(DictionaryRetriever.load(assets, index)) as loaded:
        assert loaded.manifest.document_count >= 10

    # 1. Missing index directory fails closed (no silent rebuild)
    missing_index = tmp_path / "missing_index"
    with pytest.raises(RagStartupError, match="missing"):
        DictionaryRetriever.load(assets, missing_index)
    assert not missing_index.exists()

    # 2. Tampered corpus fails SHA-256 check
    corpus_path = assets / "corpus.json"
    original_corpus = corpus_path.read_bytes()
    corpus_path.write_bytes(original_corpus + b"\n")
    with pytest.raises(RagStartupError, match="corpus SHA-256"):
        DictionaryRetriever.load(assets, index)
    corpus_path.write_bytes(original_corpus)

    # 3. Tampered local embedding model fails SHA-256 check
    model_path = assets / "vocab_model.json"
    original_model = model_path.read_bytes()
    model_path.write_bytes(original_model + b"\n")
    with pytest.raises(RagStartupError, match="model SHA-256"):
        DictionaryRetriever.load(assets, index)
    model_path.write_bytes(original_model)

    # 4. Tampered manifest index_version fails closed
    manifest_path = assets / "manifest.json"
    manifest_raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest_raw["index_version"] = "tampered_v999"
    manifest_path.write_text(json.dumps(manifest_raw), encoding="utf-8")
    with pytest.raises(RagStartupError, match="fingerprint"):
        DictionaryRetriever.load(assets, index)


@pytest.mark.parametrize("damage", ["missing_header", "changed_sqlite", "changed_hnsw", "extra_file"])
def test_index_file_integrity_fails_before_chroma_opens(copied_rag, damage):
    assets, index = copied_rag
    if damage == "missing_header":
        next(index.rglob("header.bin")).unlink()
    elif damage == "changed_sqlite":
        with (index / "chroma.sqlite3").open("ab") as stream:
            stream.write(b"corruption")
    elif damage == "changed_hnsw":
        with next(index.rglob("data_level0.bin")).open("ab") as stream:
            stream.write(b"corruption")
    else:
        (index / "unexpected.bin").touch()

    with patch("chromadb.PersistentClient") as open_chroma, pytest.raises(RagStartupError):
        DictionaryRetriever.load(assets, index)
    open_chroma.assert_not_called()


@pytest.mark.parametrize("explicit_runtime", [False, True])
def test_retrieval_preserves_all_shipped_index_file_hashes(tmp_path, explicit_runtime):
    before = _index_hashes(DEFAULT_INDEX_DIR)
    expected = json.loads((DEFAULT_ASSETS_DIR / "manifest.json").read_text(encoding="utf-8"))["index_files"]
    assert before == expected
    kwargs = {"runtime_index_dir": tmp_path / "runtime_index"} if explicit_runtime else {}
    with closing(DictionaryRetriever.load(DEFAULT_ASSETS_DIR, DEFAULT_INDEX_DIR, **kwargs)) as retriever:
        assert retriever.retrieve("Sharpe ratio", top_k=1)[0].document_id == "finance.sharpe.v1"
        assert _index_hashes(DEFAULT_INDEX_DIR) == before
    assert _index_hashes(DEFAULT_INDEX_DIR) == before


@pytest.mark.parametrize("corrupt_record", ["ids", "documents", "title", "category"])
def test_startup_validates_actual_collection_records(monkeypatch, corrupt_record):
    get = Collection.get

    def get_corrupted(collection, *args, **kwargs):
        records = get(collection, *args, **kwargs)
        if corrupt_record in {"ids", "documents"}:
            records[corrupt_record][0] = "corrupted"
        else:
            records["metadatas"][0][corrupt_record] = "corrupted"
        return records

    monkeypatch.setattr(Collection, "get", get_corrupted)
    with pytest.raises(RagStartupError):
        DictionaryRetriever.load(DEFAULT_ASSETS_DIR, DEFAULT_INDEX_DIR)


@pytest.mark.parametrize("invalid", [
    {"embedding_dim": 10 ** 100},
    {"embedding_dim": True},
    {"document_count": "14"},
    {"manifest_version": "rag_manifest_v2"},
    {"index_files": {"../chroma.sqlite3": "0" * 64}},
    {"index_files": {"C:/chroma.sqlite3": "0" * 64}},
    None,
], ids=["overflow", "boolean", "numeric-string", "unknown-version", "traversal", "absolute", "permission"])
def test_invalid_manifest_or_unreadable_assets_prevent_api_startup(copied_rag, rag_setup, monkeypatch, invalid):
    assets, index = copied_rag
    app_factory, _, _ = rag_setup
    if invalid is None:
        original_open = Path.open

        def denied(path, *args, **kwargs):
            if path == assets / "corpus.json":
                raise PermissionError("Injected read failure")
            return original_open(path, *args, **kwargs)

        monkeypatch.setattr(Path, "open", denied)
    else:
        manifest_path = assets / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest_path.write_text(json.dumps({**manifest, **invalid}), encoding="utf-8")

    with pytest.raises(RagStartupError):
        DictionaryRetriever.load(assets, index)
    with pytest.raises(RagStartupError), TestClient(app_factory(rag_assets_dir=assets, rag_index_dir=index)):
        pytest.fail("The API started with invalid offline RAG assets")


def test_zero_feature_queries_skip_chroma():
    with closing(DictionaryRetriever.load(DEFAULT_ASSETS_DIR, DEFAULT_INDEX_DIR)) as retriever:
        with patch.object(retriever._collection, "query") as query:
            for question in ("。！？", "🙂", "αβγ"):
                assert retriever.retrieve(question) == []
        query.assert_not_called()


@pytest.mark.parametrize("damage", ["exception", "document"])
def test_rag_query_failure_returns_structured_503(rag_setup, damage):
    app_factory, store, _ = rag_setup
    app = app_factory()
    with TestClient(app) as client:
        session, headers = _session(client)
        question, datasets = _retail_inputs(client, headers)
        collection = app.state.runtime.rag_retriever._collection
        query = collection.query

        def bad_query(*args, **kwargs):
            if damage == "exception":
                raise RuntimeError("Injected Chroma failure")
            result = query(*args, **kwargs)
            result["documents"][0][0] = "a document that differs from the verified corpus"
            return result

        with patch.object(collection, "query", side_effect=bad_query):
            _error(_submit(client, headers, question, datasets, rag_enabled=True), 503, "INFRA_ERROR")
        assert store.list_runs_for_session(session["session_id"]) == []
        assert _ok(client.get("/api/health"))["slot_busy"] is False


def _assert_sources(client, store, session, headers, run_id, events, sources):
    url = f"/api/runs/{run_id}"
    detail = _ok(client.get(url, headers=headers))
    manifest = _ok(client.get(f"{url}/artifacts/manifest.json", headers=headers))
    records = _ok(client.get(f"{url}/trace", headers=headers))["trace_records"]
    terminal_trace, = (record for record in records if record["event"] == "terminal")
    plan_traces = [record for record in records if record["state"] == "PLAN" and record["event"] == "exit"]
    plan_events = [event["payload"] for event in events if event["state"] == "PLAN" and event["event_type"] == "exit"]
    assert events[-1]["status"] == "SUCCEEDED"
    assert plan_events and plan_traces
    assert detail["rag_sources"] == sources
    run = store.get_run_for_session(run_id, session["session_id"])
    assert (json.loads(run["rag_sources_json"]) if run["rag_sources_json"] else None) == (sources or None)
    payloads = [manifest["basis_card"], detail["manifest"]["basis_card"], detail["basis_card"],
                events[-1]["payload"], terminal_trace, *plan_events, *plan_traces]
    for payload in payloads:
        if sources:
            assert payload["rag_sources"] == sources
        else:
            assert "rag_sources" not in payload


def test_rag_toggle_preserves_verified_sources_in_all_publication_views(rag_setup, monkeypatch):
    app_factory, store, _ = rag_setup
    observed_contexts = _observe_planner(monkeypatch)
    app = app_factory()
    with TestClient(app) as client:
        health = _ok(client.get("/api/health"))
        assert health["rag_available"] is True
        assert health["rag_enabled_default"] is False
        dictionary = _ok(client.get("/api/rag/dictionary"))
        assert dictionary["available"] is True
        assert dictionary["manifest"]["model_version"] == "local_lexhash_v1"
        assert len(dictionary["documents"]) == dictionary["manifest"]["document_count"]

        session, headers = _session(client)
        question, datasets = _retail_inputs(client, headers)
        retriever = app.state.runtime.rag_retriever
        with patch.object(retriever, "retrieve", wraps=retriever.retrieve) as spy_retrieve:
            run_off = _ok(_submit(client, headers, question, datasets, rag_enabled=False), 202)["run_id"]
            events_off = _events(client, run_off, headers)
        spy_retrieve.assert_not_called()
        assert observed_contexts[-1].rag_excerpts == []
        _assert_sources(client, store, session, headers, run_off, events_off, [])

        run_on = _ok(_submit(client, headers, question, datasets, rag_enabled=True), 202)["run_id"]
        events_on = _events(client, run_on, headers)
        sources = [excerpt.document_id for excerpt in observed_contexts[-1].rag_excerpts]
        assert "business.net-revenue.v1" in sources
        _assert_sources(client, store, session, headers, run_on, events_on, sources)
        row = _ok(client.get(
            f"/api/runs/{run_on}/row-evidence", headers=headers, params={"artifact_id": "table", "row_key": "数码"},
        ))
        assert row["basis_card"]["rag_sources"] == sources


@pytest.mark.parametrize("legacy_db", [False, True])
def test_resume_preserves_rag_enabled_and_retrieves_fresh_excerpts(rag_setup, monkeypatch, legacy_db):
    app_factory, store, _ = rag_setup
    observed_contexts = _observe_planner(monkeypatch)
    stale = _hit("test.stale", "STALE_EXCERPT_NEVER_PERSISTED")
    fresh = _hit("test.fresh", "FRESH_EXCERPT_NEVER_PERSISTED")
    app = app_factory()
    with TestClient(app) as client:
        session, headers = _session(client)
        scenario = _scenario(client, headers, "clarify_best_asset")
        question = scenario["question"]
        datasets = [dataset["dataset_id"] for dataset in scenario["datasets"]]
        with patch.object(app.state.runtime.rag_retriever, "retrieve", return_value=[stale]) as retrieve:
            run = _ok(_submit(client, headers, question, datasets, rag_enabled=not legacy_db), 202)["run_id"]
            events = _events(client, run, headers)
        assert retrieve.call_args_list == ([] if legacy_db else [call(question, top_k=3)])
        assert events[-1]["status"] == "PAUSED"
        assert [excerpt.model_dump() for excerpt in observed_contexts[-1].rag_excerpts] == (
            [] if legacy_db else [stale.to_excerpt()]
        )
        pending = store.get_pending_interrupt(session["thread_id"], session_id=session["session_id"])
        assert pending["rag_enabled"] == int(not legacy_db)

    if legacy_db:
        with sqlite3.connect(store.path) as db:
            db.execute("ALTER TABLE pending_interrupts DROP COLUMN rag_enabled")

    restarted = app_factory()
    url = f'/api/threads/{session["thread_id"]}/resume'
    body = {"interrupt_id": pending["interrupt_id"], "selected_option": "cumulative_return"}
    if legacy_db:
        body["rag_enabled"] = True
    with TestClient(restarted) as client:
        session_id = session["session_id"]
        surviving = store.get_pending_interrupt(session["thread_id"], session_id=session_id)
        assert dict(surviving) == dict(pending)
        existing_runs = [row["run_id"] for row in store.list_runs_for_session(session_id)]
        with patch.object(
            restarted.state.runtime.rag_retriever, "retrieve",
            side_effect=[RagQueryError("Injected resume retrieval failure"), [fresh]],
        ) as retrieve:
            _error(client.post(url, headers=headers, json=body), 503, "INFRA_ERROR")
            assert store.get_pending_interrupt(session["thread_id"], session_id=session_id)["status"] == "PENDING"
            assert [row["run_id"] for row in store.list_runs_for_session(session_id)] == existing_runs
            resumed = _ok(client.post(url, headers=headers, json=body), 202)["run_id"]
            resumed_events = _events(client, resumed, headers)
        assert retrieve.call_args_list == [call(question, top_k=3), call(question, top_k=3)]
        assert observed_contexts[-1].rag_excerpts[0].model_dump() == fresh.to_excerpt()
        _assert_sources(client, store, session, headers, resumed, resumed_events, [fresh.document_id])

        for path, tables in (
            (restarted.state.runtime.checkpoint_db_path, ("checkpoints", "writes")),
            (store.path, ("runs", "pending_interrupts", "run_events")),
        ):
            with sqlite3.connect(path) as db:
                for table in tables:
                    rows = db.execute(f"SELECT * FROM {table}").fetchall()
                    assert rows, table
                    for row in rows:
                        for value in row:
                            data = value if isinstance(value, bytes) else str(value).encode("utf-8")
                            assert stale.text.encode() not in data, table
                            assert fresh.text.encode() not in data, table


@pytest.mark.parametrize("supports_context", [False, True])
def test_only_delivered_sources_are_reported_once_in_first_seen_order(rag_setup, monkeypatch, supports_context):
    app_factory, store, _ = rag_setup
    if supports_context:
        _observe_planner(monkeypatch)
    else:
        base = InteractiveDemoPlanner()

        class PlannerWithoutContext:
            def model_metadata(self, stage):
                return base.model_metadata(stage)

            def propose_plan(self, plan_in, *, retry_feedback=None, retry_index=0):
                return base.propose_plan(plan_in, retry_feedback=retry_feedback, retry_index=retry_index)

        monkeypatch.setattr("agent_app.api.app.InteractiveDemoPlanner", PlannerWithoutContext)

    app = app_factory()
    with TestClient(app) as client:
        session, headers = _session(client)
        question, datasets = _retail_inputs(client, headers)
        hits = [_hit("test.z", "first hit"), _hit("test.a", "second hit"), _hit("test.z", "duplicate id")]
        with patch.object(app.state.runtime.rag_retriever, "retrieve", return_value=hits):
            run_id = _ok(_submit(client, headers, question, datasets, rag_enabled=True), 202)["run_id"]
            events = _events(client, run_id, headers)
        _assert_sources(client, store, session, headers, run_id, events, ["test.z", "test.a"] if supports_context else [])


def test_backfilled_terminal_includes_persisted_sources(rag_setup):
    app_factory, store, _ = rag_setup
    store.init_db()
    session = store.create_or_get_session("session_backfill")
    session_id, thread_id = session["session_id"], session["thread_id"]
    run_id = "run_backfill_rag"
    sources = ["test.first", "test.second"]
    store.create_run(run_id, session_id=session_id, thread_id=thread_id, route="dsl", outcome_kind="completed")
    store.update_run_metadata(run_id, rag_sources_json=json.dumps(sources))
    store.finish_run(run_id, "SUCCEEDED")

    with TestClient(app_factory()) as client:
        terminal, = _events(client, run_id, {"X-Session-Id": session_id})
        assert terminal["event_type"] == "terminal"
        assert terminal["payload"]["rag_sources"] == sources
