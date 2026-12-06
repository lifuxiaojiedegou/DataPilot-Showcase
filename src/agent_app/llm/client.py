"""Thin OpenAI-compatible Chat Completions HTTP client with BudgetGuard error mapping."""

from __future__ import annotations

import ipaddress
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from threading import Lock
from time import monotonic
from typing import Any
from urllib.parse import urlparse
from urllib.request import getproxies

import httpx
from httpx._utils import is_ipv4_hostname, is_ipv6_hostname

from agent_app.budget import (
    BudgetExhaustedError,
    CompatRetryableError,
    DeliveryUncertainError,
    TransportRetryableError,
    bind_call_deadline,
    get_active_call_deadline,
)

from .config import LlmSettings

_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.IGNORECASE)
_BRACKETED_IPV6_RE = re.compile(r"\[([^\[\]]+)\](?::[0-9]+)?")


class LlmClientError(RuntimeError):
    """Non-retryable client or provider error (never includes raw API keys)."""


class LlmResponseFormatError(LlmClientError):
    """Provider returned a response that could not be parsed as the expected JSON object."""


class LlmOutputTruncatedError(LlmResponseFormatError):
    """The provider hit its output limit without delivering a usable JSON object."""


class LlmCompatRetryError(LlmClientError, CompatRetryableError):
    """Provider rejected an optional parameter; client recorded fallback for the next budgeted call."""


def contains_secret(text: str, secret: str) -> bool:
    """Return True if a configured API secret appears raw or JSON-escaped in text."""
    candidate = secret.strip()
    if not candidate or not text:
        return False
    if candidate in text:
        return True
    escaped = json.dumps(candidate, ensure_ascii=False)[1:-1]
    return bool(escaped) and escaped in text


def _effective_deadline(explicit: float | None) -> float | None:
    bound = get_active_call_deadline()
    if explicit is None:
        return bound
    if bound is None:
        return explicit
    return min(explicit, bound)


def _normalize_ipv6_no_proxy_entry(hostname: str) -> str | None:
    """Normalize bracketed IPv6 NO_PROXY entries (e.g. '[::1]' or '[::1]:8080') to HTTPX URLPattern keys."""
    match = _BRACKETED_IPV6_RE.fullmatch(hostname)
    if match is None:
        return None
    try:
        ipaddress.IPv6Address(match[1])
    except ValueError:
        return None
    return f"all://{hostname}"


def _build_sanitized_proxy_map(proxy_info: Mapping[str, str]) -> dict[str, str | None]:
    """Mirror httpx._utils.get_environment_proxies() while normalizing bracketed IPv6 NO_PROXY entries."""
    mounts: dict[str, str | None] = {}
    for scheme in ("http", "https", "all"):
        if proxy_info.get(scheme):
            hostname = proxy_info[scheme]
            mounts[f"{scheme}://"] = hostname if "://" in hostname else f"http://{hostname}"

    no_proxy_raw = proxy_info.get("no", "")
    no_proxy_hosts = [host.strip() for host in no_proxy_raw.split(",")]
    for hostname in no_proxy_hosts:
        if hostname == "*":
            return {}
        if not hostname:
            continue
        ipv6_mount = _normalize_ipv6_no_proxy_entry(hostname)
        if ipv6_mount is not None:
            mounts[ipv6_mount] = None
            continue
        if "://" in hostname:
            key = hostname
        elif is_ipv4_hostname(hostname):
            key = f"all://{hostname}"
        elif is_ipv6_hostname(hostname):
            key = f"all://[{hostname}]"
        elif hostname.lower() == "localhost":
            key = f"all://{hostname}"
        else:
            key = f"all://*{hostname}"
        mounts[key] = None
    return mounts


@dataclass(frozen=True)
class LlmUsage:
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    prompt_cache_hit_tokens: int | None = None
    prompt_cache_miss_tokens: int | None = None

    @property
    def is_observed(self) -> bool:
        return (
            isinstance(self.prompt_tokens, int)
            and self.prompt_tokens >= 0
            and isinstance(self.completion_tokens, int)
            and self.completion_tokens >= 0
        )


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments_raw: str

    def arguments_object(self) -> dict[str, Any]:
        return extract_json_object(self.arguments_raw)


@dataclass(frozen=True)
class LlmResponse:
    content: str
    model: str
    finish_reason: str | None
    usage: LlmUsage
    tool_calls: tuple[ToolCall, ...] = ()

    def first_tool_call(self) -> ToolCall | None:
        return self.tool_calls[0] if self.tool_calls else None

    def json_object(self) -> dict[str, Any]:
        try:
            return extract_json_object(self.content)
        except LlmResponseFormatError:
            if self.finish_reason == "length":
                raise LlmOutputTruncatedError("Model hit the output limit before returning a JSON object") from None
            raise


def _extract_balanced_object(text: str) -> str | None:
    start = text.find("{")
    if start < 0:
        return None
    depth = 0
    in_string = False
    escaped = False
    for idx in range(start, len(text)):
        ch = text[idx]
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start:idx + 1]
    return None


def extract_json_object(text: str) -> dict[str, Any]:
    """Extract a JSON object from raw model text or markdown code fences."""
    cleaned = text.strip()
    if not cleaned:
        raise LlmResponseFormatError("Model returned an empty response")

    candidates: list[str] = [cleaned]
    for match in _FENCE_RE.finditer(cleaned):
        block = match.group(1).strip()
        if block:
            candidates.append(block)
    balanced = _extract_balanced_object(cleaned)
    if balanced:
        candidates.append(balanced)

    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            return parsed
        raise LlmResponseFormatError("Model returned valid JSON that is not an object")

    raise LlmResponseFormatError("Model response did not contain a valid JSON object")


def _extract_text_content(message: dict[str, Any]) -> str:
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text" and isinstance(item.get("text"), str):
                parts.append(item["text"])
        return "".join(parts)
    return ""


def _extract_tool_calls(message: dict[str, Any]) -> tuple[ToolCall, ...]:
    raw_calls = message.get("tool_calls")
    if not isinstance(raw_calls, list) or not raw_calls:
        return ()
    parsed: list[ToolCall] = []
    for idx, item in enumerate(raw_calls):
        if not isinstance(item, dict):
            continue
        fn = item.get("function")
        if not isinstance(fn, dict):
            continue
        name = fn.get("name")
        if not isinstance(name, str) or not name.strip():
            continue
        call_id = item.get("id")
        safe_id = call_id if isinstance(call_id, str) and call_id.strip() else f"call_{idx}"
        raw_args = fn.get("arguments")
        if isinstance(raw_args, str):
            args_str = raw_args
        elif isinstance(raw_args, dict):
            args_str = json.dumps(raw_args, ensure_ascii=False, separators=(",", ":"))
        else:
            args_str = "{}"
        parsed.append(ToolCall(id=safe_id, name=name.strip(), arguments_raw=args_str))
    return tuple(parsed)


def _parse_usage(payload: dict[str, Any]) -> LlmUsage:
    raw = payload.get("usage")
    if not isinstance(raw, dict):
        return LlmUsage()

    def _nonneg_int(val: Any) -> int | None:
        return val if type(val) is int and val >= 0 else None

    cache_hit = _nonneg_int(raw.get("prompt_cache_hit_tokens"))
    if cache_hit is None and isinstance(raw.get("prompt_tokens_details"), dict):
        cache_hit = _nonneg_int(raw["prompt_tokens_details"].get("cached_tokens"))
    return LlmUsage(
        prompt_tokens=_nonneg_int(raw.get("prompt_tokens")),
        completion_tokens=_nonneg_int(raw.get("completion_tokens")),
        total_tokens=_nonneg_int(raw.get("total_tokens")),
        prompt_cache_hit_tokens=cache_hit,
        prompt_cache_miss_tokens=_nonneg_int(raw.get("prompt_cache_miss_tokens")),
    )


def _safe_error_detail(response: httpx.Response, *, secret: str) -> str:
    detail = ""
    try:
        parsed = response.json()
        if isinstance(parsed, dict):
            err = parsed.get("error")
            if isinstance(err, dict) and isinstance(err.get("message"), str):
                detail = err["message"]
            elif isinstance(parsed.get("message"), str):
                detail = parsed["message"]
    except ValueError:
        detail = response.text
    if secret and secret in detail:
        detail = detail.replace(secret, "[REDACTED]")
    return detail.strip().replace("\r", " ").replace("\n", " ")[:240]


class OpenAICompatibleClient:
    """Synchronous OpenAI-compatible Chat Completions client."""

    def __init__(
        self,
        settings: LlmSettings,
        *,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        settings.validate()
        self.settings = settings
        self._compat_lock = Lock()
        self._unsupported_params: dict[tuple[str, str], set[str]] = {}
        timeout = httpx.Timeout(
            connect=min(10.0, settings.timeout_sec),
            read=settings.timeout_sec,
            write=min(10.0, settings.timeout_sec),
            pool=min(10.0, settings.timeout_sec),
        )
        try:
            self._client = httpx.Client(timeout=timeout, transport=transport)
        except httpx.InvalidURL:
            if transport is not None:
                raise
            # Keep HTTPX's CA configuration while applying the proxy mounts explicitly.
            verify = httpx.create_ssl_context()
            proxy_map = _build_sanitized_proxy_map(getproxies())
            sanitized_mounts = {
                key: None if proxy_url is None else httpx.HTTPTransport(
                    verify=verify, trust_env=False, proxy=proxy_url,
                )
                for key, proxy_url in proxy_map.items()
            }
            self._client = httpx.Client(
                timeout=timeout,
                verify=verify,
                trust_env=False,
                mounts=sanitized_mounts,
            )

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> OpenAICompatibleClient:
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()

    @property
    def chat_completions_url(self) -> str:
        base = self.settings.base_url.rstrip("/")
        if base.endswith("/chat/completions"):
            return base
        return f"{base}/chat/completions"

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if self.settings.api_key:
            parsed = urlparse(self.chat_completions_url)
            if parsed.scheme != "https" and not self.settings.is_local_endpoint:
                raise LlmClientError("Refusing to send Bearer credentials over non-HTTPS non-loopback endpoint")
            headers["Authorization"] = f"Bearer {self.settings.api_key}"
        return headers

    def _post_payload(
        self, payload: dict[str, Any], *, deadline_monotonic: float | None = None,
    ) -> httpx.Response:
        request_kwargs: dict[str, Any] = {}
        effective_deadline = _effective_deadline(deadline_monotonic)
        if effective_deadline is not None:
            remaining = effective_deadline - monotonic()
            if remaining <= 0:
                raise BudgetExhaustedError("Remaining model request time budget is exhausted")
            bounded = min(self.settings.timeout_sec, remaining)
            request_kwargs["timeout"] = httpx.Timeout(
                connect=min(10.0, bounded),
                read=bounded,
                write=min(10.0, bounded),
                pool=min(10.0, bounded),
            )
        try:
            return self._client.post(
                self.chat_completions_url,
                headers=self._headers(),
                json=payload,
                **request_kwargs,
            )
        except (
            httpx.ConnectTimeout,
            httpx.ConnectError,
            httpx.ProxyError,
            httpx.PoolTimeout,
        ) as exc:
            raise TransportRetryableError(f"LLM endpoint unreachable before delivery: {type(exc).__name__}") from None
        except (
            httpx.WriteTimeout,
            httpx.WriteError,
            httpx.ReadTimeout,
            httpx.ReadError,
            httpx.RemoteProtocolError,
        ) as exc:
            raise DeliveryUncertainError(f"LLM request/response delivery uncertain: {type(exc).__name__}") from None
        except httpx.HTTPError as exc:
            raise DeliveryUncertainError(f"LLM HTTP transport error: {type(exc).__name__}") from None

    def chat(
        self,
        messages: Sequence[dict[str, Any]],
        *,
        model: str | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        json_mode: bool = False,
        tools: Sequence[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        parallel_tool_calls: bool | None = None,
        deadline_monotonic: float | None = None,
    ) -> LlmResponse:
        target_model = model or self.settings.model
        compat_key = (self.chat_completions_url, target_model)
        with self._compat_lock:
            unsupported = set(self._unsupported_params.get(compat_key, ()))

        payload: dict[str, Any] = {
            "model": target_model,
            "messages": list(messages),
            "temperature": self.settings.temperature if temperature is None else temperature,
            "max_tokens": self.settings.max_output_tokens if max_tokens is None else max_tokens,
        }
        using_tools = bool(tools) and "tools" not in unsupported
        if using_tools:
            payload["tools"] = list(tools)
            if tool_choice is not None and "tool_choice" not in unsupported:
                payload["tool_choice"] = tool_choice
            if parallel_tool_calls is not None and "parallel_tool_calls" not in unsupported:
                payload["parallel_tool_calls"] = parallel_tool_calls
        elif json_mode and "response_format" not in unsupported:
            payload["response_format"] = {"type": "json_object"}
        if self.settings.should_disable_thinking and "thinking" not in unsupported:
            payload["thinking"] = {"type": "disabled"}

        response = self._post_payload(payload, deadline_monotonic=deadline_monotonic)
        if response.status_code == 400 and (
            "response_format" in payload
            or "thinking" in payload
            or "tools" in payload
            or "tool_choice" in payload
            or "parallel_tool_calls" in payload
        ):
            detail_lower = _safe_error_detail(response, secret=self.settings.api_key).lower()
            newly_unsupported: set[str] = set()
            if "response_format" in payload and ("response_format" in detail_lower or "json_object" in detail_lower):
                newly_unsupported.add("response_format")
            if "thinking" in payload and "thinking" in detail_lower:
                newly_unsupported.add("thinking")
            if "parallel_tool_calls" in payload and "parallel_tool_calls" in detail_lower:
                newly_unsupported.add("parallel_tool_calls")
            if "tool_choice" in payload and "tool_choice" in detail_lower:
                newly_unsupported.add("tool_choice")
            if "tools" in payload and (
                "tools" in detail_lower or "function calling" in detail_lower or "tool_calls" in detail_lower
            ) and "parallel_tool_calls" not in newly_unsupported and "tool_choice" not in newly_unsupported:
                newly_unsupported.add("tools")
            if newly_unsupported:
                with self._compat_lock:
                    self._unsupported_params.setdefault(compat_key, set()).update(newly_unsupported)
                raise LlmCompatRetryError(
                    f"LLM endpoint rejected optional parameter(s): {', '.join(sorted(newly_unsupported))}"
                )

        if response.status_code in {401, 403}:
            raise LlmClientError("LLM provider rejected credentials (check AGENT_LLM_API_KEY)")
        if response.status_code == 429 or response.status_code >= 500:
            raise DeliveryUncertainError(f"LLM provider returned transient HTTP {response.status_code}")
        if response.status_code >= 400:
            detail = _safe_error_detail(response, secret=self.settings.api_key)
            raise LlmClientError(f"LLM request failed with HTTP {response.status_code}: {detail}")

        try:
            body = response.json()
        except ValueError:
            raise LlmResponseFormatError("LLM provider returned non-JSON HTTP body") from None
        if not isinstance(body, dict):
            raise LlmResponseFormatError("LLM provider returned unexpected JSON body")

        choices = body.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            raise LlmResponseFormatError("LLM provider response is missing choices")
        first = choices[0]
        message = first.get("message")
        if not isinstance(message, dict):
            raise LlmResponseFormatError("LLM provider response choice is missing message")

        content = _extract_text_content(message)
        tool_calls = _extract_tool_calls(message)
        raw_model = body.get("model")
        safe_model = (
            raw_model
            if isinstance(raw_model, str)
            and raw_model.strip()
            and not contains_secret(raw_model, self.settings.api_key)
            else target_model
        )
        return LlmResponse(
            content=content,
            model=safe_model,
            finish_reason=first.get("finish_reason") if isinstance(first.get("finish_reason"), str) else None,
            usage=_parse_usage(body),
            tool_calls=tool_calls,
        )

    def chat_json(
        self,
        messages: Sequence[dict[str, str]],
        *,
        model: str | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        deadline_monotonic: float | None = None,
    ) -> tuple[dict[str, Any], LlmResponse]:
        response = self.chat(
            messages,
            model=model,
            max_tokens=max_tokens,
            temperature=temperature,
            json_mode=True,
            deadline_monotonic=deadline_monotonic,
        )
        return response.json_object(), response
