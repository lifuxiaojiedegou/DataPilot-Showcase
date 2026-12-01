"""M4 Step 3 tests: offline SHA-256-verified Chroma dictionary RAG (RFC §5.3 & §7)."""

from __future__ import annotations

import json
import runpy
import shutil
import socket
import urllib.request
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from agent_app.api.app import create_app
from agent_app.api.scenarios import InteractiveDemoPlanner
from agent_app.interactive.runtime import InteractiveRuntime
from agent_app.rag.dictionary import (
    DEFAULT_ASSETS_DIR,
    DEFAULT_INDEX_DIR,
    DictionaryRetriever,
    RagStartupError,
)
from agent_app.storage.db import RunStore
from test_m4_step2_api import IMAGE as _IMAGE_ID, LocalExecutor, REPO, RETAIL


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
    ):
        retriever = DictionaryRetriever.load(DEFAULT_ASSETS_DIR, DEFAULT_INDEX_DIR)
        sharpe_hits = retriever.retrieve("计算 A03 的年化夏普比率与无风险利率对齐", top_k=3)
        disclosure_hits = retriever.retrieve("按 published_at 匹配已披露财报，防止前视偏差", top_k=3)
        c10_hits = retriever.retrieve("计算 C10 单季 ROE 平均权益为零", top_k=3)

    assert sharpe_hits[0].document_id == "finance.sharpe.v1"
    assert disclosure_hits[0].document_id == "finance.disclosure-asof.v1"
    assert "finance.roe.v1" in {hit.document_id for hit in c10_hits}
    assert "corp.c10.footnote.v1" in {hit.document_id for hit in c10_hits}
    assert list(empty_cache.iterdir()) == []


def test_fail_closed_on_tampered_corpus_model_or_missing_index(tmp_path: Path):
    assets = tmp_path / "assets"
    index = tmp_path / "chroma_index"
    shutil.copytree(DEFAULT_ASSETS_DIR, assets, ignore=shutil.ignore_patterns("chroma_index"))
    shutil.copytree(DEFAULT_INDEX_DIR, index)

    # Baseline copy loads cleanly
    loaded = DictionaryRetriever.load(assets, index)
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


def test_rag_toggle_records_sources_in_trace_and_api_and_skips_when_disabled(tmp_path: Path, monkeypatch):
    monkeypatch.syspath_prepend(str(REPO / "src" / "agent_app"))
    store = RunStore(tmp_path / "db.sqlite")
    store.init_db()
    entry = runpy.run_path(str(REPO / "docker" / "sandbox" / "entrypoint.py"))["main"]
    executor = LocalExecutor(store, tmp_path, entry)
    retriever = DictionaryRetriever.load(DEFAULT_ASSETS_DIR, DEFAULT_INDEX_DIR)

    observed_contexts = []
    base_planner = InteractiveDemoPlanner()

    class _SpyPlanner:
        def model_metadata(self, stage):
            return base_planner.model_metadata(stage)

        def propose_plan(self, plan_in, *, retry_feedback=None, retry_index=0, turn_context=None):
            observed_contexts.append(turn_context)
            return base_planner.propose_plan(
                plan_in, retry_feedback=retry_feedback, retry_index=retry_index, turn_context=turn_context,
            )

    runtime = InteractiveRuntime(
        executor=executor,
        store=store,
        image_id=_IMAGE_ID,
        planner=_SpyPlanner(),
        checkpoint_db_path=tmp_path / "checkpoints.sqlite",
        published_root=tmp_path / "published",
        logs_root=tmp_path / "logs",
        inputs_root=tmp_path / "inputs",
        rag_retriever=retriever,
    )
    app = create_app(runtime=runtime, data_root=tmp_path, image_id=_IMAGE_ID)

    csv_path = tmp_path / "orders.csv"
    csv_path.write_bytes(RETAIL)
    question = "按品类统计 2025 年第四季度未退款明细的行数和金额合计（元）。按原始行计，跳过品类或金额为空的行。"

    with TestClient(app) as client:
        health = client.get("/api/health").json()
        assert health["rag_available"] is True
        assert health["rag_enabled_default"] is False

        dictionary = client.get("/api/rag/dictionary").json()
        assert dictionary["available"] is True
        assert dictionary["manifest"]["model_version"] == "local_lexhash_v1"
        assert len(dictionary["documents"]) == dictionary["manifest"]["document_count"]

        session = client.post("/api/sessions", json={"title": "RAG Session"}).json()
        sid = session["session_id"]
        headers = {"X-Session-Id": sid}

        with csv_path.open("rb") as handle:
            upload = client.post(
                f"/api/sessions/{sid}/datasets",
                headers=headers,
                files={"file": ("retail_orders.csv", handle, "text/csv")},
            )
        assert upload.status_code == 201
        ds_id = upload.json()["dataset_id"]

        # 1. RAG OFF: retriever MUST NOT be called
        with patch.object(retriever, "retrieve", wraps=retriever.retrieve) as spy_retrieve:
            resp_off = client.post(
                "/api/runs",
                headers=headers,
                json={"question": question, "dataset_ids": [ds_id], "rag_enabled": False},
            )
            assert resp_off.status_code == 202
            run_off = resp_off.json()["run_id"]
            with client.stream("GET", f"/api/runs/{run_off}/events", headers=headers) as stream:
                for _ in stream.iter_lines():
                    pass
            assert spy_retrieve.call_count == 0

        detail_off = client.get(f"/api/runs/{run_off}", headers=headers).json()
        assert detail_off["rag_sources"] == []
        assert "rag_sources" not in (detail_off["basis_card"] or {})
        assert observed_contexts[-1].rag_excerpts == []

        # 2. RAG ON: retriever runs before PLAN, sources appear in DynamicTurnContext, BasisCard, and Trace
        resp_on = client.post(
            "/api/runs",
            headers=headers,
            json={"question": question, "dataset_ids": [ds_id], "rag_enabled": True},
        )
        assert resp_on.status_code == 202
        run_on = resp_on.json()["run_id"]
        with client.stream("GET", f"/api/runs/{run_on}/events", headers=headers) as stream:
            for _ in stream.iter_lines():
                pass

        detail_on = client.get(f"/api/runs/{run_on}", headers=headers).json()
        assert len(detail_on["rag_sources"]) == 3
        assert "business.net-revenue.v1" in detail_on["rag_sources"]
        assert detail_on["basis_card"]["rag_sources"] == detail_on["rag_sources"]
        assert [e.document_id for e in observed_contexts[-1].rag_excerpts] == detail_on["rag_sources"]

        trace_resp = client.get(f"/api/runs/{run_on}/trace", headers=headers).json()
        terminal_traces = [r for r in trace_resp["trace_records"] if r.get("event") == "terminal"]
        assert terminal_traces and terminal_traces[-1]["rag_sources"] == detail_on["rag_sources"]
