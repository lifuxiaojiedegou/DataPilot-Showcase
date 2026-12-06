"""Environment and .env configuration for optional OpenAI-compatible LLM providers."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from pathlib import Path
from urllib.parse import urlparse

from agent_app.budget import (
    DEFAULT_PRICING,
    MAX_CALL_INPUT_TOKENS,
    MAX_RUN_INPUT_TOKENS,
    MAX_RUN_OUTPUT_TOKENS,
    BudgetConfig,
    ModelPrice,
)

DEFAULT_BASE_URL = "https://api.deepseek.com/v1"
DEFAULT_MODEL = "deepseek-chat"
DEFAULT_PROVIDER_NAME = "openai_compatible"
DEFAULT_LIVE_MAX_INPUT_TOKENS = 24_000
MAX_LIVE_INPUT_TOKENS = 64_000
DEFAULT_LIVE_MAX_OUTPUT_TOKENS = 3_200
MAX_LIVE_OUTPUT_TOKENS = 8_192
DEFAULT_LIVE_RUN_CALLS_DSL = 10
DEFAULT_LIVE_RUN_CALLS_PYTHON = 16
DEFAULT_LIVE_RUN_INPUT_TOKENS = 200_000
DEFAULT_LIVE_RUN_OUTPUT_TOKENS = 24_000
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})

# Reference USD pricing per 1M tokens (conservative upper bounds when provider prices vary).
_MODEL_PRICE_PRESETS: dict[str, tuple[Decimal, Decimal]] = {
    "deepseek-flash": (Decimal("0.30"), Decimal("1.20")),
    "deepseek-v4-flash": (Decimal("0.30"), Decimal("1.20")),
    "deepseek-v4-pro": (Decimal("0.60"), Decimal("2.40")),
    "deepseek-chat": (Decimal("0.28"), Decimal("0.42")),
    "deepseek-reasoner": (Decimal("0.55"), Decimal("2.19")),
    "gpt-4o-mini": (Decimal("0.15"), Decimal("0.60")),
    "gpt-4o": (Decimal("2.50"), Decimal("10.00")),
    "qwen-plus": (Decimal("0.40"), Decimal("1.20")),
    "qwen-turbo": (Decimal("0.10"), Decimal("0.30")),
}


class LlmConfigError(ValueError):
    """Raised when live LLM configuration is invalid or incomplete."""


def parse_dotenv(path: Path) -> dict[str, str]:
    """Parse a local .env file without mutating os.environ."""
    if not path.is_file():
        return {}
    values: dict[str, str] = {}
    for raw_line in path.read_text(encoding="utf-8-sig").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export "):].strip()
        if "=" not in line:
            continue
        key, raw_val = line.split("=", 1)
        key = key.strip()
        if not key:
            continue
        val = raw_val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in {"'", '"'}:
            quote = val[0]
            val = val[1:-1]
            if quote == '"':
                val = val.replace(r"\n", "\n").replace(r'\"', '"').replace(r"\\", "\\")
        elif " #" in val:
            val = val.split(" #", 1)[0].rstrip()
        values[key] = val
    return values


def _parse_bool(raw: str | None, default: bool) -> bool:
    if raw is None or not raw.strip():
        return default
    lowered = raw.strip().lower()
    if lowered in {"1", "true", "yes", "on"}:
        return True
    if lowered in {"0", "false", "no", "off"}:
        return False
    raise LlmConfigError(f"Invalid boolean setting value: {raw!r}")


def _parse_float(raw: str | None, default: float, name: str) -> float:
    if raw is None or not raw.strip():
        return default
    try:
        return float(raw.strip())
    except ValueError as exc:
        raise LlmConfigError(f"Invalid float value for {name}") from exc


def _parse_int(raw: str | None, default: int, name: str) -> int:
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw.strip())
    except ValueError as exc:
        raise LlmConfigError(f"Invalid integer value for {name}") from exc


def _parse_decimal(raw: str | None, default: Decimal | None, name: str) -> Decimal | None:
    if raw is None or not raw.strip():
        return default
    try:
        return Decimal(raw.strip())
    except InvalidOperation as exc:
        raise LlmConfigError(f"Invalid decimal value for {name}") from exc


def _is_loopback_url(url: str) -> bool:
    parsed = urlparse(url)
    return (parsed.hostname or "").lower() in _LOOPBACK_HOSTS


@dataclass(frozen=True)
class LlmSettings:
    enabled: bool = False
    provider_name: str = DEFAULT_PROVIDER_NAME
    base_url: str = DEFAULT_BASE_URL
    api_key: str = field(default="", repr=False)
    model: str = DEFAULT_MODEL
    codegen_model: str | None = None
    narrate: bool = True
    disable_thinking: bool | None = None
    temperature: float = 0.0
    timeout_sec: float = 60.0
    max_input_tokens: int = DEFAULT_LIVE_MAX_INPUT_TOKENS
    max_output_tokens: int = DEFAULT_LIVE_MAX_OUTPUT_TOKENS
    input_price_per_1m_usd: Decimal | None = None
    output_price_per_1m_usd: Decimal | None = None
    max_run_cost_usd: Decimal = Decimal("1.00")
    daily_max_cost_usd: Decimal | None = None
    daily_max_calls: int | None = None
    fallback_demo: bool = False
    use_tool_calling: bool = True

    @property
    def effective_codegen_model(self) -> str:
        return self.codegen_model or self.model

    @property
    def is_local_endpoint(self) -> bool:
        return _is_loopback_url(self.base_url)

    @property
    def base_url_host(self) -> str:
        return urlparse(self.base_url).netloc.rsplit("@", 1)[-1]

    @property
    def should_disable_thinking(self) -> bool:
        if self.disable_thinking is not None:
            return self.disable_thinking
        host = self.base_url_host.lower()
        model = self.model.lower()
        return "deepseek" in host and "reasoner" not in model

    def validate(self) -> None:
        if not self.enabled:
            return
        parsed = urlparse(self.base_url)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise LlmConfigError("AGENT_LLM_BASE_URL must be a valid http(s) URL")
        if parsed.scheme == "http" and not self.is_local_endpoint:
            raise LlmConfigError(
                "Non-local AGENT_LLM_BASE_URL must use https:// (plain http:// is only allowed for loopback endpoints)"
            )
        if not self.model.strip():
            raise LlmConfigError("AGENT_LLM_MODEL must be non-empty when AGENT_LLM_ENABLED=true")
        if not self.api_key.strip() and not self.is_local_endpoint:
            raise LlmConfigError(
                "AGENT_LLM_API_KEY is required for non-local endpoints when AGENT_LLM_ENABLED=true"
            )
        if self.timeout_sec <= 0 or self.timeout_sec > 300:
            raise LlmConfigError("AGENT_LLM_TIMEOUT_SEC must be between 0 and 300")
        if not MAX_CALL_INPUT_TOKENS <= self.max_input_tokens <= MAX_LIVE_INPUT_TOKENS:
            raise LlmConfigError(
                f"AGENT_LLM_MAX_INPUT_TOKENS must be between {MAX_CALL_INPUT_TOKENS} and {MAX_LIVE_INPUT_TOKENS}"
            )
        if not 1 <= self.max_output_tokens <= MAX_LIVE_OUTPUT_TOKENS:
            raise LlmConfigError(
                f"AGENT_LLM_MAX_OUTPUT_TOKENS must be between 1 and {MAX_LIVE_OUTPUT_TOKENS}"
            )
        if not 0.0 <= self.temperature <= 2.0:
            raise LlmConfigError("AGENT_LLM_TEMPERATURE must be between 0.0 and 2.0")
        if (
            self.max_run_cost_usd < 0
            or (self.daily_max_cost_usd is not None and self.daily_max_cost_usd < 0)
            or (self.daily_max_calls is not None and self.daily_max_calls < 1)
        ):
            raise LlmConfigError("Budget limits must be non-negative (daily_max_calls >= 1)")
        if (self.input_price_per_1m_usd is not None and self.input_price_per_1m_usd < 0) or (
            self.output_price_per_1m_usd is not None and self.output_price_per_1m_usd < 0
        ):
            raise LlmConfigError("Custom model pricing must be non-negative")

    def to_public_dict(self) -> dict[str, object]:
        """Return safe non-secret metadata suitable for /api/health and UI status popovers."""
        return {
            "enabled": self.enabled,
            "mode": "live_llm" if self.enabled else "offline_demo",
            "provider": self.provider_name if self.enabled else "offline",
            "model": self.model if self.enabled else None,
            "codegen_model": self.effective_codegen_model if self.enabled else None,
            "narrate": self.narrate if self.enabled else False,
            "base_url_host": self.base_url_host if self.enabled else None,
            "has_api_key": bool(self.api_key.strip()),
            "tool_calling": self.use_tool_calling if self.enabled else False,
        }


def load_llm_settings(
    *,
    env: Mapping[str, str] | None = None,
    env_file: Path | None = None,
) -> LlmSettings:
    """Load LLM settings from optional .env file overlaid by process environment variables."""
    source_env = os.environ if env is None else env
    if "AGENT_LLM_ENABLED" in source_env and not _parse_bool(source_env.get("AGENT_LLM_ENABLED"), False):
        return LlmSettings(enabled=False)
    dotenv_path = env_file if env_file is not None else Path(__file__).resolve().parents[3] / ".env"
    merged: dict[str, str] = parse_dotenv(dotenv_path)
    for key, value in source_env.items():
        if key.startswith("AGENT_LLM_"):
            merged[key] = value

    enabled = _parse_bool(merged.get("AGENT_LLM_ENABLED"), False)
    if not enabled:
        return LlmSettings(enabled=False)
    base_url = (merged.get("AGENT_LLM_BASE_URL") or DEFAULT_BASE_URL).strip().rstrip("/")
    model = (merged.get("AGENT_LLM_MODEL") or DEFAULT_MODEL).strip()
    codegen_raw = (merged.get("AGENT_LLM_CODEGEN_MODEL") or "").strip()
    provider_raw = (merged.get("AGENT_LLM_PROVIDER") or DEFAULT_PROVIDER_NAME).strip() or DEFAULT_PROVIDER_NAME

    max_run_cost_usd = _parse_decimal(
        merged.get("AGENT_LLM_MAX_RUN_COST_USD"), Decimal("1.00"), "AGENT_LLM_MAX_RUN_COST_USD",
    )
    daily_max_cost_usd = _parse_decimal(
        merged.get("AGENT_LLM_DAILY_MAX_COST_USD"), None, "AGENT_LLM_DAILY_MAX_COST_USD",
    )
    assert max_run_cost_usd is not None
    raw_daily_calls = (merged.get("AGENT_LLM_DAILY_MAX_CALLS") or "").strip()
    daily_max_calls = (
        _parse_int(raw_daily_calls, 1, "AGENT_LLM_DAILY_MAX_CALLS") if raw_daily_calls else None
    )

    settings = LlmSettings(
        enabled=enabled,
        provider_name=provider_raw,
        base_url=base_url,
        api_key=(merged.get("AGENT_LLM_API_KEY") or "").strip(),
        model=model,
        codegen_model=codegen_raw or None,
        narrate=_parse_bool(merged.get("AGENT_LLM_NARRATE"), True),
        disable_thinking=(
            _parse_bool(merged.get("AGENT_LLM_DISABLE_THINKING"), False)
            if (merged.get("AGENT_LLM_DISABLE_THINKING") or "").strip()
            else None
        ),
        temperature=_parse_float(merged.get("AGENT_LLM_TEMPERATURE"), 0.0, "AGENT_LLM_TEMPERATURE"),
        timeout_sec=_parse_float(merged.get("AGENT_LLM_TIMEOUT_SEC"), 60.0, "AGENT_LLM_TIMEOUT_SEC"),
        max_input_tokens=_parse_int(
            merged.get("AGENT_LLM_MAX_INPUT_TOKENS"), DEFAULT_LIVE_MAX_INPUT_TOKENS, "AGENT_LLM_MAX_INPUT_TOKENS",
        ),
        max_output_tokens=_parse_int(
            merged.get("AGENT_LLM_MAX_OUTPUT_TOKENS"), DEFAULT_LIVE_MAX_OUTPUT_TOKENS, "AGENT_LLM_MAX_OUTPUT_TOKENS",
        ),
        input_price_per_1m_usd=_parse_decimal(
            merged.get("AGENT_LLM_INPUT_PRICE_PER_1M_USD"), None, "AGENT_LLM_INPUT_PRICE_PER_1M_USD",
        ),
        output_price_per_1m_usd=_parse_decimal(
            merged.get("AGENT_LLM_OUTPUT_PRICE_PER_1M_USD"), None, "AGENT_LLM_OUTPUT_PRICE_PER_1M_USD",
        ),
        max_run_cost_usd=max_run_cost_usd,
        daily_max_cost_usd=daily_max_cost_usd,
        daily_max_calls=daily_max_calls,
        fallback_demo=_parse_bool(merged.get("AGENT_LLM_FALLBACK_DEMO"), False),
        use_tool_calling=_parse_bool(merged.get("AGENT_LLM_TOOL_CALLING"), True),
    )
    settings.validate()
    return settings


def _price_for_model(settings: LlmSettings, model_name: str) -> ModelPrice | None:
    if settings.is_local_endpoint and settings.input_price_per_1m_usd is None and settings.output_price_per_1m_usd is None:
        return ModelPrice("local_llm_v1", Decimal(0), Decimal(0), billed=False)
    preset = _MODEL_PRICE_PRESETS.get(model_name.lower())
    in_price = settings.input_price_per_1m_usd if settings.input_price_per_1m_usd is not None else (
        preset[0] if preset is not None else None
    )
    out_price = settings.output_price_per_1m_usd if settings.output_price_per_1m_usd is not None else (
        preset[1] if preset is not None else None
    )
    if in_price is None or out_price is None:
        return None
    return ModelPrice("live_llm_v1", in_price, out_price, billed=True)


def build_budget_config(settings: LlmSettings) -> BudgetConfig:
    """Build a BudgetConfig with pricing entries registered for configured live models."""
    pricing = dict(DEFAULT_PRICING)
    if settings.enabled:
        for alias in {settings.model, settings.effective_codegen_model}:
            price = _price_for_model(settings, alias)
            if price is not None:
                pricing[(settings.provider_name, alias)] = price
    return BudgetConfig(
        max_call_input_tokens=settings.max_input_tokens,
        max_run_input_tokens=max(MAX_RUN_INPUT_TOKENS, DEFAULT_LIVE_RUN_INPUT_TOKENS, settings.max_input_tokens * 6),
        max_call_output_tokens=settings.max_output_tokens,
        max_run_output_tokens=max(MAX_RUN_OUTPUT_TOKENS, DEFAULT_LIVE_RUN_OUTPUT_TOKENS, settings.max_output_tokens * 6),
        max_run_calls_dsl=DEFAULT_LIVE_RUN_CALLS_DSL,
        max_run_calls_python=DEFAULT_LIVE_RUN_CALLS_PYTHON,
        max_run_cost_usd=settings.max_run_cost_usd,
        daily_max_cost_usd=settings.daily_max_cost_usd,
        daily_max_calls=settings.daily_max_calls,
        model_http_timeout_sec=settings.timeout_sec,
        pricing=pricing,
    )
