"""Local per-request accounting and budget checks for model providers."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from decimal import Decimal
from inspect import getattr_static
import math
from typing import Literal

from agent_app.storage.db import RunStore


MAX_CALL_INPUT_TOKENS = 6_000
MAX_CALL_OUTPUT_TOKENS = 1_800
MAX_RUN_INPUT_TOKENS = 24_000
MAX_RUN_OUTPUT_TOKENS = 6_000
MAX_RUN_CALLS_DSL = 4
MAX_RUN_CALLS_PYTHON = 7
DEFAULT_MAX_RUN_COST_USD = Decimal("0.10")
DEFAULT_DAILY_MAX_CALLS = 100
DEFAULT_DAILY_MAX_COST_USD = Decimal("1.00")
MODEL_HTTP_TIMEOUT_SEC = 15.0

ModelStage = Literal["PLAN", "CODEGEN", "SELF_HEAL"]
UsageSource = Literal["provider", "estimated", "offline_fixture"]
CallStatus = Literal["succeeded", "failed", "uncertain"]


class BudgetExhaustedError(RuntimeError):
    code: Literal["BUDGET_EXHAUSTED"] = "BUDGET_EXHAUSTED"
    hint: str

    def __init__(self, hint: str) -> None:
        super().__init__(hint)
        self.hint = hint


class TransportRetryableError(RuntimeError):
    """The request was confirmed undelivered before server receipt."""


class DeliveryUncertainError(RuntimeError):
    """The request may have reached the provider and may have been billed."""


@dataclass(frozen=True)
class ModelPrice:
    pricing_version: str
    input_per_1m_usd: Decimal
    output_per_1m_usd: Decimal
    billed: bool = True


@dataclass(frozen=True)
class ModelCallMetadata:
    provider: str
    model_alias: str
    prompt_version: str
    schema_version: str
    max_output_tokens: int = MAX_CALL_OUTPUT_TOKENS
    input_tokens: int | None = None
    output_tokens: int | None = None
    usage_source: UsageSource = "offline_fixture"


@dataclass(frozen=True)
class ModelCallUsage:
    usage_id: int
    provider: str
    model_alias: str
    prompt_version: str
    schema_version: str
    pricing_version: str
    input_tokens: int
    output_tokens: int
    usage_source: UsageSource
    cost_usd: Decimal
    billed: bool
    status: CallStatus


DEFAULT_PRICING = {
    ("offline", "fixture"): ModelPrice("offline_v1", Decimal(0), Decimal(0), billed=False),
    ("local_priced", "standard"): ModelPrice("local_pricing_v1", Decimal("1.50"), Decimal("6.00")),
}


@dataclass(frozen=True)
class BudgetConfig:
    max_call_input_tokens: int = MAX_CALL_INPUT_TOKENS
    max_call_output_tokens: int = MAX_CALL_OUTPUT_TOKENS
    max_run_input_tokens: int = MAX_RUN_INPUT_TOKENS
    max_run_output_tokens: int = MAX_RUN_OUTPUT_TOKENS
    max_run_calls_dsl: int = MAX_RUN_CALLS_DSL
    max_run_calls_python: int = MAX_RUN_CALLS_PYTHON
    max_run_cost_usd: Decimal = DEFAULT_MAX_RUN_COST_USD
    daily_max_calls: int = DEFAULT_DAILY_MAX_CALLS
    daily_max_cost_usd: Decimal = DEFAULT_DAILY_MAX_COST_USD
    model_http_timeout_sec: float = MODEL_HTTP_TIMEOUT_SEC
    pricing: Mapping[tuple[str, str], ModelPrice] = field(default_factory=DEFAULT_PRICING.copy)
    enforce_daily_for_unbilled: bool = False


def estimate_tokens_upper_bound(payload_text: str, *, protocol_overhead: int = 128) -> int:
    return math.ceil(len(payload_text.encode("utf-8")) / 2) + protocol_overhead


def compute_cost_usd(price: ModelPrice, input_tokens: int, output_tokens: int) -> Decimal:
    return (
        Decimal(input_tokens) * price.input_per_1m_usd
        + Decimal(output_tokens) * price.output_per_1m_usd
    ) / Decimal(1_000_000)


def get_model_metadata(provider: object, stage: ModelStage) -> ModelCallMetadata:
    if getattr_static(provider, "model_metadata", None) is not None:
        return provider.model_metadata(stage)
    return ModelCallMetadata("offline", "fixture", "offline_v1", "rfc_0_2", input_tokens=0, output_tokens=0)


def consume_model_usage(provider: object, metadata: ModelCallMetadata) -> ModelCallMetadata:
    if getattr_static(provider, "consume_last_usage", None) is None:
        return metadata
    input_tokens, output_tokens, source = provider.consume_last_usage()
    return replace(
        metadata,
        input_tokens=input_tokens if input_tokens is not None else metadata.input_tokens,
        output_tokens=output_tokens if output_tokens is not None else metadata.output_tokens,
        usage_source=source if source in ("provider", "estimated", "offline_fixture") else metadata.usage_source,
    )


class BudgetGuard:
    def __init__(
        self, store: RunStore, *, run_id: str, config: BudgetConfig | None = None,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self.store = store
        self.run_id = run_id
        self.config = config if config is not None else BudgetConfig()
        self.clock = clock if clock is not None else lambda: datetime.now(UTC)
        self._request_utc_day: str | None = None

    def _utc_now(self) -> datetime:
        now = self.clock()
        return now.astimezone(UTC) if now.tzinfo is not None else now.replace(tzinfo=UTC)

    def check_before_request(
        self, *, stage: ModelStage | Literal["SYNTHESIZE"], route: Literal["dsl", "python"] | None,
        provider: str, model_alias: str, estimated_input_tokens: int, max_output_tokens: int,
        attempt: int = 1, is_transport_retry: bool = False,
    ) -> ModelPrice:
        config = self.config
        self._request_utc_day = None
        if stage == "SYNTHESIZE":
            raise BudgetExhaustedError("SYNTHESIZE forbids model calls")
        price = config.pricing.get((provider, model_alias))
        if price is None:
            raise BudgetExhaustedError("Unknown model pricing denies billed calls")

        usage = self.store.get_run_model_usage(self.run_id)
        if is_transport_retry:
            if stage not in {"PLAN", "CODEGEN"}:
                raise BudgetExhaustedError("Transport retry is only allowed for PLAN or CODEGEN")
            if usage["transport_retries"] >= 1:
                raise BudgetExhaustedError("Per-run transport retry budget is exhausted")
        if stage == "SELF_HEAL" and usage["heal_round_calls"].get(attempt, 0) >= 1:
            raise BudgetExhaustedError("SELF_HEAL allows at most one model call per round")

        if not 0 <= estimated_input_tokens <= config.max_call_input_tokens:
            raise BudgetExhaustedError("Per-call input token budget is exhausted")
        if not 0 <= max_output_tokens <= config.max_call_output_tokens:
            raise BudgetExhaustedError("Per-call output token budget is exhausted")
        max_calls = config.max_run_calls_python if route == "python" else config.max_run_calls_dsl
        if usage["call_count"] + 1 > max_calls:
            raise BudgetExhaustedError("Per-run model call budget is exhausted")
        if usage["input_tokens"] + estimated_input_tokens > config.max_run_input_tokens:
            raise BudgetExhaustedError("Per-run input token budget is exhausted")
        if usage["output_tokens"] + max_output_tokens > config.max_run_output_tokens:
            raise BudgetExhaustedError("Per-run output token budget is exhausted")

        utc_day = self._utc_now().date().isoformat()
        if price.billed or config.enforce_daily_for_unbilled:
            upper_cost = compute_cost_usd(price, estimated_input_tokens, max_output_tokens)
            if usage["cost_usd"] + upper_cost > config.max_run_cost_usd:
                raise BudgetExhaustedError("Per-run cost budget is exhausted")
            daily_calls, daily_cost = self.store.get_daily_model_usage(
                utc_day, billed_only=not config.enforce_daily_for_unbilled,
            )
            if daily_calls + 1 > config.daily_max_calls:
                raise BudgetExhaustedError("UTC daily model call budget is exhausted")
            if daily_cost + upper_cost > config.daily_max_cost_usd:
                raise BudgetExhaustedError("UTC daily cost budget is exhausted")
        self._request_utc_day = utc_day
        return price

    def record_call(
        self, *, stage: ModelStage, metadata: ModelCallMetadata, price: ModelPrice,
        estimated_input_tokens: int, estimated_output_tokens: int | None = None, attempt: int = 1,
        is_transport_retry: bool = False, status: CallStatus = "succeeded", undelivered: bool = False,
    ) -> ModelCallUsage:
        source = metadata.usage_source
        if undelivered:
            input_tokens = output_tokens = 0
            source = "estimated" if price.billed else source
        elif status == "uncertain":
            input_tokens, output_tokens = estimated_input_tokens, metadata.max_output_tokens
            source = "estimated"
        elif not price.billed and source == "offline_fixture":
            input_tokens, output_tokens = metadata.input_tokens or 0, metadata.output_tokens or 0
        elif metadata.input_tokens is not None and metadata.output_tokens is not None:
            input_tokens, output_tokens = metadata.input_tokens, metadata.output_tokens
            source = "estimated" if source == "estimated" else "provider"
        else:
            input_tokens = estimated_input_tokens
            output_tokens = metadata.max_output_tokens if estimated_output_tokens is None else estimated_output_tokens
            source = "estimated"

        billed = price.billed and not undelivered
        cost = compute_cost_usd(price, input_tokens, output_tokens) if billed else Decimal(0)
        now = self._utc_now()
        utc_day = self._request_utc_day or now.date().isoformat()
        usage_id = self.store.record_model_usage(
            run_id=self.run_id, utc_day=utc_day, stage=stage, attempt=attempt,
            transport_retry=is_transport_retry, provider=metadata.provider, model_alias=metadata.model_alias,
            prompt_version=metadata.prompt_version, schema_version=metadata.schema_version,
            pricing_version=price.pricing_version, usage_source=source, input_tokens=input_tokens,
            output_tokens=output_tokens, cost_usd=cost, billed=billed, status=status, created_at_utc=now.isoformat(),
        )
        self._request_utc_day = None
        return ModelCallUsage(
            usage_id, metadata.provider, metadata.model_alias, metadata.prompt_version, metadata.schema_version,
            price.pricing_version, input_tokens, output_tokens, source, cost, billed, status,
        )
