"""Offline unit tests for live LLM config loading, budget wiring, and OpenAI-compatible client."""

from __future__ import annotations

import json
import os
import shutil
import ssl
import urllib.request
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from agent_app.budget import (
    BudgetExhaustedError,
    BudgetGuard,
    DeliveryUncertainError,
    ModelCallMetadata,
    TransportRetryableError,
)
from agent_app.llm import (
    LlmClientError,
    LlmCompatRetryError,
    LlmConfigError,
    LlmResponseFormatError,
    LlmSettings,
    OpenAICompatibleClient,
    build_budget_config,
    extract_json_object,
    load_llm_settings,
    parse_dotenv,
)
from agent_app.llm.client import LlmOutputTruncatedError
from agent_app.storage.db import RunStore


def test_parse_dotenv_and_env_override(tmp_path: Path):
    dotenv = tmp_path / ".env"
    dotenv.write_text(
        "\ufeff# comment\n"
        "AGENT_LLM_ENABLED=true\n"
        'export AGENT_LLM_BASE_URL="https://api.deepseek.com/v1"\n'
        "AGENT_LLM_API_KEY='sk-from-dotenv-secret'\n"
        "AGENT_LLM_MODEL=deepseek-chat # inline comment\n",
        encoding="utf-8",
    )
    parsed = parse_dotenv(dotenv)
    assert parsed["AGENT_LLM_BASE_URL"] == "https://api.deepseek.com/v1"
    assert parsed["AGENT_LLM_MODEL"] == "deepseek-chat"

    settings = load_llm_settings(
        env={"AGENT_LLM_MODEL": "deepseek-reasoner"},
        env_file=dotenv,
    )
    assert settings.enabled is True
    assert settings.model == "deepseek-reasoner"
    assert settings.effective_codegen_model == "deepseek-reasoner"
    assert settings.api_key == "sk-from-dotenv-secret"
    # Secret must never leak into repr, str, or public metadata
    assert "sk-from-dotenv-secret" not in repr(settings)
    assert "sk-from-dotenv-secret" not in str(settings)
    public = settings.to_public_dict()
    assert public["mode"] == "live_llm"
    assert public["model"] == "deepseek-reasoner"
    assert public["has_api_key"] is True
    assert "sk-from-dotenv-secret" not in json.dumps(public)


@pytest.mark.parametrize("use_process_env", [False, True])
def test_explicitly_disabled_settings_do_not_open_dotenv(tmp_path, monkeypatch, use_process_env):
    dotenv = tmp_path / ".env"
    dotenv.write_text("AGENT_LLM_ENABLED=true\n", encoding="utf-8")
    original_open = Path.open

    def guard_dotenv_open(path, *args, **kwargs):
        assert path != dotenv
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guard_dotenv_open)
    if use_process_env:
        monkeypatch.setenv("AGENT_LLM_ENABLED", "false")
        env = None
    else:
        monkeypatch.setenv("AGENT_LLM_ENABLED", "true")
        env = {"AGENT_LLM_ENABLED": "false"}
    assert load_llm_settings(env=env, env_file=dotenv).enabled is False


def test_offline_app_chroma_and_fastmcp_never_open_repo_dotenv(tmp_path: Path, monkeypatch):
    """With AGENT_LLM_ENABLED=false, neither LLM config, FastMCP, nor Chroma opens cwd .env."""
    import builtins
    import io
    import os

    from agent_app.api.app import create_app
    from agent_app.rag.dictionary import DictionaryRetriever

    repo_root = Path(__file__).resolve().parents[2]
    monkeypatch.chdir(repo_root)
    monkeypatch.setenv("AGENT_LLM_ENABLED", "false")

    blocked: list[str] = []
    orig_open = builtins.open

    def guarded_open(file, *args, **kwargs):
        if isinstance(file, (str, bytes, os.PathLike)):
            text = os.fsdecode(file)
            if os.path.basename(text) == ".env":
                blocked.append(text)
                raise AssertionError(f"Unexpected .env open: {text}")
        return orig_open(file, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", guarded_open)
    monkeypatch.setattr(io, "open", guarded_open)

    app = create_app(data_root=tmp_path / "app_data", enable_rag=False, enable_mcp=True)
    assert app is not None

    retriever = DictionaryRetriever.load(runtime_index_dir=tmp_path / "rag_runtime")
    try:
        assert retriever.manifest.document_count > 0
    finally:
        retriever.close()

    assert blocked == []


def test_validation_and_local_ollama_without_api_key(tmp_path: Path):
    missing_env = tmp_path / "missing.env"
    # Disabled by default works without API key
    offline = load_llm_settings(env={}, env_file=missing_env)
    assert offline.enabled is False
    assert offline.to_public_dict()["mode"] == "offline_demo"

    # Remote enabled without API key fails fast
    with pytest.raises(LlmConfigError, match="AGENT_LLM_API_KEY"):
        load_llm_settings(
            env={"AGENT_LLM_ENABLED": "true", "AGENT_LLM_BASE_URL": "https://api.deepseek.com/v1"},
            env_file=missing_env,
        )

    # Local Ollama loopback endpoint allows empty API key and defaults to unbilled
    ollama = load_llm_settings(
        env={
            "AGENT_LLM_ENABLED": "true",
            "AGENT_LLM_BASE_URL": "http://127.0.0.1:11434/v1",
            "AGENT_LLM_MODEL": "qwen2.5:14b",
        },
        env_file=missing_env,
    )
    assert ollama.is_local_endpoint is True
    budget_cfg = build_budget_config(ollama)
    price = budget_cfg.pricing[(ollama.provider_name, "qwen2.5:14b")]
    assert price.billed is False
    assert price.input_per_1m_usd == Decimal(0)


@pytest.mark.parametrize(("overrides", "expected"), [
    ({}, (24_000, 3_200, 200_000, 24_000)),
    ({"AGENT_LLM_MAX_INPUT_TOKENS": "6000", "AGENT_LLM_MAX_OUTPUT_TOKENS": "1"}, (6_000, 1, 200_000, 24_000)),
    ({"AGENT_LLM_MAX_INPUT_TOKENS": "64000", "AGENT_LLM_MAX_OUTPUT_TOKENS": "8192"}, (64_000, 8_192, 384_000, 49_152)),
])
def test_live_budget_settings_and_reservations(tmp_path, overrides, expected):
    settings = load_llm_settings(
        env={"AGENT_LLM_ENABLED": "true", "AGENT_LLM_BASE_URL": "http://localhost:11434/v1", **overrides},
        env_file=tmp_path / "missing.env",
    )
    budget = build_budget_config(settings)
    assert (settings.max_input_tokens, settings.max_output_tokens) == expected[:2]
    assert (
        budget.max_call_input_tokens, budget.max_call_output_tokens, budget.max_run_input_tokens, budget.max_run_output_tokens,
    ) == expected


@pytest.mark.parametrize(("name", "value"), [
    ("AGENT_LLM_MAX_INPUT_TOKENS", "5999"),
    ("AGENT_LLM_MAX_INPUT_TOKENS", "64001"),
    ("AGENT_LLM_MAX_OUTPUT_TOKENS", "0"),
    ("AGENT_LLM_MAX_OUTPUT_TOKENS", "8193"),
])
def test_live_budget_rejects_out_of_range_limits(tmp_path, name, value):
    with pytest.raises(LlmConfigError, match=name):
        load_llm_settings(
            env={"AGENT_LLM_ENABLED": "true", "AGENT_LLM_BASE_URL": "http://localhost:11434/v1", name: value},
            env_file=tmp_path / "missing.env",
        )


def test_budget_config_integrates_with_budget_guard(tmp_path: Path):
    settings = LlmSettings(
        enabled=True,
        base_url="https://api.deepseek.com/v1",
        api_key="sk-test-secret",
        model="deepseek-chat",
    )
    budget_cfg = build_budget_config(settings)
    price = budget_cfg.pricing[(settings.provider_name, "deepseek-chat")]
    assert price.billed is True
    assert price.input_per_1m_usd == Decimal("0.28")
    assert price.output_per_1m_usd == Decimal("0.42")

    store = RunStore(tmp_path / "db.sqlite")
    store.init_db()
    store.create_or_get_session("sess_llm_1")
    store.create_run("run_llm_1", session_id="sess_llm_1", question="q")
    guard = BudgetGuard(store, run_id="run_llm_1", config=budget_cfg)
    meta = ModelCallMetadata(
        provider=settings.provider_name,
        model_alias=settings.model,
        prompt_version="llm_plan_v1",
        schema_version="rfc_0_2",
        max_output_tokens=1000,
    )
    res = guard.reserve_call(stage="PLAN", route="dsl", metadata=meta, estimated_input_tokens=500)
    usage = guard.finalize_call(
        res,
        metadata=ModelCallMetadata(
            provider=settings.provider_name,
            model_alias=settings.model,
            prompt_version="llm_plan_v1",
            schema_version="rfc_0_2",
            input_tokens=420,
            output_tokens=180,
            usage_source="provider",
        ),
    )
    assert usage.usage_source == "provider"
    assert usage.input_tokens == 420
    assert usage.output_tokens == 180
    assert usage.cost_usd > Decimal(0)


def test_extract_json_object_variants():
    assert extract_json_object('{"route":"dsl","steps":[]}') == {"route": "dsl", "steps": []}
    fenced = 'Here is your plan:\n```json\n{"route": "dsl", "note": "a } b"}\n```\nDone.'
    assert extract_json_object(fenced) == {"route": "dsl", "note": "a } b"}
    prose = 'Analysis complete: {"ok": true, "nested": {"x": "{}"}} thanks!'
    assert extract_json_object(prose) == {"ok": True, "nested": {"x": "{}"}}

    with pytest.raises(LlmResponseFormatError):
        extract_json_object("[1, 2, 3]")
    with pytest.raises(LlmResponseFormatError):
        extract_json_object("no json here")


def test_client_chat_json_and_usage_extraction():
    captured: list[tuple[str, dict, dict]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append((str(request.url), dict(request.headers), json.loads(request.content.decode())))
        return httpx.Response(
            200,
            json={
                "model": "deepseek-chat",
                "choices": [
                    {
                        "message": {"role": "assistant", "content": '{"route": "dsl", "steps": []}'},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 321, "completion_tokens": 99, "total_tokens": 420,
                    "prompt_cache_hit_tokens": 0, "prompt_cache_miss_tokens": 321,
                },
            },
        )

    settings = LlmSettings(
        enabled=True,
        base_url="https://api.deepseek.com/v1",
        api_key="sk-live-secret-999",
        model="deepseek-chat",
    )
    with OpenAICompatibleClient(settings, transport=httpx.MockTransport(handler)) as client:
        data, resp = client.chat_json([{"role": "user", "content": "hi"}])

    assert data == {"route": "dsl", "steps": []}
    assert resp.usage.prompt_tokens == 321
    assert resp.usage.completion_tokens == 99
    assert resp.usage.prompt_cache_hit_tokens == 0
    assert resp.usage.prompt_cache_miss_tokens == 321
    assert resp.usage.is_observed is True
    assert captured[0][0] == "https://api.deepseek.com/v1/chat/completions"
    assert captured[0][1]["authorization"] == "Bearer sk-live-secret-999"
    assert captured[0][2]["response_format"] == {"type": "json_object"}


@pytest.mark.parametrize(
    "content,finish_reason,error",
    [
        ('{"steps":[', "length", LlmOutputTruncatedError),
        ('{"steps":[', "stop", LlmResponseFormatError),
        ('{"steps":[]}', "length", None),
    ],
)
def test_json_output_limit_and_optional_cache_usage(content, finish_reason, error):
    def handler(request):
        return httpx.Response(200, json={
            "choices": [{"message": {"content": content}, "finish_reason": finish_reason}],
            "usage": {"prompt_tokens": 17, "completion_tokens": 9, "prompt_cache_hit_tokens": False},
        })

    settings = LlmSettings(enabled=True, base_url="http://localhost:11434/v1", model="local-model")
    with OpenAICompatibleClient(settings, transport=httpx.MockTransport(handler)) as client:
        response = client.chat([{"role": "user", "content": "plan"}], json_mode=True)
    assert response.usage.is_observed
    assert response.usage.prompt_cache_hit_tokens is None
    assert response.usage.prompt_cache_miss_tokens is None
    if error is None:
        assert response.json_object() == {"steps": []}
    else:
        with pytest.raises(error) as caught:
            response.json_object()
        assert type(caught.value) is error


def test_client_falls_back_when_response_format_unsupported():
    calls: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode())
        calls.append(body)
        if "response_format" in body:
            return httpx.Response(400, json={"error": {"message": "response_format json_object is not supported"}})
        return httpx.Response(
            200,
            json={
                "model": "local-model",
                "choices": [{"message": {"content": '```json\n{"route": "decision"}\n```'}}],
            },
        )

    settings = LlmSettings(
        enabled=True,
        base_url="http://127.0.0.1:11434/v1",
        model="local-model",
    )
    with OpenAICompatibleClient(settings, transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(LlmCompatRetryError):
            client.chat_json([{"role": "user", "content": "plan"}])
        assert len(calls) == 1
        assert "response_format" in calls[0]
        data, _ = client.chat_json([{"role": "user", "content": "plan"}])

    assert len(calls) == 2
    assert "response_format" not in calls[1]
    assert data == {"route": "decision"}


def test_client_error_classification_and_secret_redaction():
    secret = "sk-super-secret-xyz"
    settings = LlmSettings(
        enabled=True,
        base_url="https://api.deepseek.com/v1",
        api_key=secret,
        model="deepseek-chat",
    )

    def connect_fail(_request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectTimeout("timed out before connect")

    with OpenAICompatibleClient(settings, transport=httpx.MockTransport(connect_fail)) as client:
        with pytest.raises(TransportRetryableError):
            client.chat([{"role": "user", "content": "hi"}])

    # M1: WriteTimeout and WriteError can happen after partial dispatch -> DeliveryUncertainError
    def write_timeout(_request: httpx.Request) -> httpx.Response:
        raise httpx.WriteTimeout("timed out while writing request")

    with OpenAICompatibleClient(settings, transport=httpx.MockTransport(write_timeout)) as client:
        with pytest.raises(DeliveryUncertainError):
            client.chat([{"role": "user", "content": "hi"}])

    def write_error(_request: httpx.Request) -> httpx.Response:
        raise httpx.WriteError("connection reset while writing request")

    with OpenAICompatibleClient(settings, transport=httpx.MockTransport(write_error)) as client:
        with pytest.raises(DeliveryUncertainError):
            client.chat([{"role": "user", "content": "hi"}])

    def read_fail(_request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out waiting for response")

    with OpenAICompatibleClient(settings, transport=httpx.MockTransport(read_fail)) as client:
        with pytest.raises(DeliveryUncertainError):
            client.chat([{"role": "user", "content": "hi"}])

    def rate_limit(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, json={"error": {"message": "rate limited"}})

    with OpenAICompatibleClient(settings, transport=httpx.MockTransport(rate_limit)) as client:
        with pytest.raises(DeliveryUncertainError):
            client.chat([{"role": "user", "content": "hi"}])

    def bad_request(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(400, json={"error": {"message": f"invalid key {secret}"}})

    with OpenAICompatibleClient(settings, transport=httpx.MockTransport(bad_request)) as client:
        with pytest.raises(LlmClientError) as exc_info:
            client.chat([{"role": "user", "content": "hi"}])
    assert secret not in str(exc_info.value)
    assert "[REDACTED]" in str(exc_info.value)


@pytest.fixture
def proxy_env(monkeypatch):
    env = {
        "http_proxy": "http-proxy.invalid:7891",
        "https_proxy": "http://https-proxy.invalid:7890",
        "all_proxy": "http://all-proxy.invalid:7892",
    }
    # Isolate registry and OS environment differences. urllib still applies its actual precedence rules.
    monkeypatch.setattr(urllib.request, "os", SimpleNamespace(environ=env))
    return env


def _selected_proxy(client: httpx.Client, target: str) -> str | None:
    selected = client._transport_for_url(httpx.URL(target))
    return None if selected is client._transport else selected._pool._proxy_url.host.decode("ascii")


@pytest.mark.parametrize(
    ("no_proxy", "targets"),
    [
        ("localhost:8443", {
            "https://dev.localhost:8443": None,
            "https://localhost:8443": None,
            "https://dev.localhost:8444": "https-proxy.invalid",
        }),
        ("localhost", {"http://localhost": None, "http://dev.localhost": "http-proxy.invalid"}),
        ("a.invalid;b.invalid", {
            "https://a.invalid": "https-proxy.invalid",
            "https://b.invalid": "https-proxy.invalid",
            "https://a.invalid;b.invalid": None,
        }),
        (".fixture.invalid", {"https://fixture.invalid": "https-proxy.invalid", "https://sub.fixture.invalid": None}),
        ("fixture.invalid", {"https://fixture.invalid": None, "https://sub.fixture.invalid": None}),
        ("https://port.invalid:8443", {
            "https://port.invalid:8443": None,
            "https://port.invalid": "https-proxy.invalid",
            "http://port.invalid:8443": "http-proxy.invalid",
        }),
        (" 127.0.0.1 , 2001:db8::1 ", {
            "http://127.0.0.1:11434": None,
            "http://127.0.0.10:11434": "http-proxy.invalid",
            "https://[2001:db8::1]:8443": None,
            "https://[2001:db8::2]:8443": "https-proxy.invalid",
        }),
        ("*,.fixture.invalid", {"https://fixture.invalid": None, "http://remote.invalid": None}),
        ("", {"ftp://remote.invalid": "all-proxy.invalid"}),
    ],
)
def test_client_no_proxy_fallback_matches_native_httpx(proxy_env, no_proxy, targets):
    proxy_env["no_proxy"] = f"::1,{no_proxy}"
    targets = {**targets, "http://[::1]:11434": None}
    with httpx.Client() as native:
        assert {target: _selected_proxy(native, target) for target in targets} == targets

    proxy_env["no_proxy"] = f"[::1],{no_proxy}"
    settings = LlmSettings(enabled=True, base_url="http://[::1]:11434/v1", model="local-model")
    with OpenAICompatibleClient(settings) as client:
        # Native HTTPX already handles '*' without falling back.
        assert client._client.trust_env is ("*" in no_proxy.split(","))
        assert {target: _selected_proxy(client._client, target) for target in targets} == targets


def test_client_normalizes_bracketed_ipv6_port_and_obeys_proxy_precedence(proxy_env):
    proxy_env.update({
        "NO_PROXY": "remote.invalid",
        "HTTPS_PROXY": "http://wrong-proxy.invalid:7899",
        "HTTP_PROXY": "http://wrong-proxy.invalid:7899",
        "http_proxy": "",
        "no_proxy": "all://[::1]:8080,2001:db8::1",
    })
    targets = {
        "http://[::1]:8080": None,
        "http://[::1]:11434": "all-proxy.invalid",
        "https://[2001:db8::1]": None,
        "https://remote.invalid": "https-proxy.invalid",
    }
    with httpx.Client() as native:
        assert {target: _selected_proxy(native, target) for target in targets} == targets

    proxy_env["no_proxy"] = "[::1]:8080,[2001:db8::1]"
    original_env = dict(os.environ)
    original_proxy_env = dict(proxy_env)
    settings = LlmSettings(enabled=True, base_url="http://[::1]:11434/v1", model="local-model")
    with OpenAICompatibleClient(settings) as client:
        assert not client._client.trust_env
        assert {target: _selected_proxy(client._client, target) for target in targets} == targets
    assert dict(os.environ) == original_env
    assert proxy_env == original_proxy_env


def test_client_proxy_fallback_preserves_invalid_non_ipv6_rule(proxy_env):
    proxy_env["no_proxy"] = "fixture.invalid:bad-port"
    with pytest.raises(httpx.InvalidURL) as native_error:
        httpx.Client()

    proxy_env["no_proxy"] = "[::1],fixture.invalid:bad-port"
    settings = LlmSettings(enabled=True, base_url="http://[::1]:11434/v1", model="local-model")
    with pytest.raises(httpx.InvalidURL) as fallback_error:
        OpenAICompatibleClient(settings)
    assert str(fallback_error.value) == str(native_error.value)


def test_client_proxy_fallback_keeps_tls_verification_and_environment_ca(proxy_env, monkeypatch, tmp_path):
    import certifi

    proxy_env["no_proxy"] = "[::1]"
    ca_file = str(shutil.copyfile(certifi.where(), tmp_path / "ca-bundle.pem"))
    monkeypatch.setenv("SSL_CERT_FILE", ca_file)
    original_create_context = ssl.create_default_context
    cafiles = []

    def capture_create_context(*args, **kwargs):
        cafiles.append(kwargs.get("cafile"))
        return original_create_context(*args, **kwargs)

    monkeypatch.setattr(ssl, "create_default_context", capture_create_context)
    settings = LlmSettings(enabled=True, base_url="http://[::1]:11434/v1", model="local-model")
    with OpenAICompatibleClient(settings) as client:
        direct = client._client._transport_for_url(httpx.URL("http://[::1]:11434"))
        proxied = client._client._transport_for_url(httpx.URL("https://remote.invalid"))
        assert _selected_proxy(client._client, "https://remote.invalid") == "https-proxy.invalid"
        for transport in (direct, proxied):
            assert transport._pool._ssl_context.verify_mode == ssl.CERT_REQUIRED
            assert transport._pool._ssl_context.check_hostname
    assert cafiles and set(cafiles) == {ca_file}


def test_client_custom_transport_ignores_bracketed_no_proxy(proxy_env):
    proxy_env["no_proxy"] = "[::1]"

    settings = LlmSettings(
        enabled=True,
        base_url="https://api.deepseek.com/v1",
        api_key="sk-proxy-test",
        model="deepseek-flash",
    )

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"model": "deepseek-flash", "choices": [{"message": {"content": "{}"}}]})

    with OpenAICompatibleClient(settings, transport=httpx.MockTransport(handler)) as client:
        data, resp = client.chat_json([{"role": "user", "content": "ping"}])
    assert data == {}
    assert resp.model == "deepseek-flash"


def test_client_disables_thinking_for_deepseek_and_falls_back_if_rejected():
    sent: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode())
        sent.append(body)
        if "thinking" in body:
            return httpx.Response(400, json={"error": {"message": "unknown field: thinking"}})
        return httpx.Response(200, json={"model": "deepseek-flash", "choices": [{"message": {"content": "{\"ok\": true}"}}]})

    settings = LlmSettings(
        enabled=True,
        base_url="https://api.deepseek.com/v1",
        api_key="sk-ds-test",
        model="deepseek-flash",
    )
    assert settings.should_disable_thinking is True
    with OpenAICompatibleClient(settings, transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(LlmCompatRetryError):
            client.chat_json([{"role": "user", "content": "hi"}])
        assert len(sent) == 1
        assert sent[0]["thinking"] == {"type": "disabled"}
        data, _ = client.chat_json([{"role": "user", "content": "hi"}])
    assert len(sent) == 2
    assert "thinking" not in sent[1]
    assert data == {"ok": True}


def test_zero_cost_limits_unknown_pricing_plaintext_http_and_disabled_config(tmp_path: Path):
    missing_env = tmp_path / "missing.env"

    # L1: Disabled LLM ignores malformed live env settings
    disabled = load_llm_settings(
        env={"AGENT_LLM_ENABLED": "false", "AGENT_LLM_TIMEOUT_SEC": "not-a-float", "AGENT_LLM_BASE_URL": "bad"},
        env_file=missing_env,
    )
    assert disabled.enabled is False

    # M3: Explicit zero cost caps must be preserved (not coerced to defaults)
    zero_cap = load_llm_settings(
        env={
            "AGENT_LLM_ENABLED": "true",
            "AGENT_LLM_API_KEY": "sk-zero-cap",
            "AGENT_LLM_MODEL": "deepseek-flash",
            "AGENT_LLM_MAX_RUN_COST_USD": "0",
            "AGENT_LLM_DAILY_MAX_COST_USD": "0.00",
        },
        env_file=missing_env,
    )
    assert zero_cap.max_run_cost_usd == Decimal("0")
    assert zero_cap.daily_max_cost_usd == Decimal("0.00")

    # M3: Unknown remote model without explicit pricing is NOT registered and denied by BudgetGuard
    unknown_remote = load_llm_settings(
        env={
            "AGENT_LLM_ENABLED": "true",
            "AGENT_LLM_API_KEY": "sk-unknown",
            "AGENT_LLM_MODEL": "unknown-remote-model-v99",
        },
        env_file=missing_env,
    )
    unknown_budget = build_budget_config(unknown_remote)
    assert (unknown_remote.provider_name, "unknown-remote-model-v99") not in unknown_budget.pricing
    store = RunStore(tmp_path / "unknown.sqlite")
    store.init_db()
    store.create_or_get_session("s1")
    store.create_run("r1", session_id="s1", question="q")
    guard = BudgetGuard(store, run_id="r1", config=unknown_budget)
    with pytest.raises(BudgetExhaustedError, match="Unknown model pricing"):
        guard.reserve_call(
            stage="PLAN",
            route="dsl",
            metadata=ModelCallMetadata(
                provider=unknown_remote.provider_name,
                model_alias="unknown-remote-model-v99",
                prompt_version="llm_plan_v1",
                schema_version="rfc_0_2",
                max_output_tokens=100,
            ),
            estimated_input_tokens=100,
        )

    # M5: Non-loopback plaintext http:// is rejected
    with pytest.raises(LlmConfigError, match="https://"):
        load_llm_settings(
            env={
                "AGENT_LLM_ENABLED": "true",
                "AGENT_LLM_BASE_URL": "http://api.example.com/v1",
                "AGENT_LLM_API_KEY": "sk-plaintext",
                "AGENT_LLM_MODEL": "deepseek-flash",
            },
            env_file=missing_env,
        )
