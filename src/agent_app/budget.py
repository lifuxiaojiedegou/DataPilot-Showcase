"""Local per-request accounting and budget checks for model providers."""

from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from decimal import Decimal
from inspect import getattr_static
from threading import local
from typing import Literal

from agent_app.storage.db import ModelUsageSummary, RunStore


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

ModelStage = Literal["PLAN", "CODEGEN", "SELF_HEAL", "NARRATE"]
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


class CompatRetryableError(RuntimeError):
    """Provider rejected an optional request parameter and recorded a compatibility fallback."""


_ACTIVE_CALL_DEADLINE = local()


@contextmanager
def bind_call_deadline(deadline_monotonic: float | None) -> Iterator[None]:
    """Bind an absolute monotonic deadline for outgoing model requests on the current thread."""
    previous = getattr(_ACTIVE_CALL_DEADLINE, "value", None)
    _ACTIVE_CALL_DEADLINE.value = deadline_monotonic
    try:
        yield
    finally:
        _ACTIVE_CALL_DEADLINE.value = previous


def get_active_call_deadline() -> float | None:
    return getattr(_ACTIVE_CALL_DEADLINE, "value", None)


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
    cached_input_tokens: int = 0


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
    input_tokens_observed: bool
    output_tokens_observed: bool
    usage_source: UsageSource
    cost_usd: Decimal
    billed: bool
    status: CallStatus
    utc_day: str
    cached_input_tokens: int = 0


@dataclass(frozen=True)
class ModelCallReservation:
    usage_id: int
    utc_day: str
    metadata: ModelCallMetadata
    price: ModelPrice
    estimated_input_tokens: int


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
    daily_max_calls: int | None = DEFAULT_DAILY_MAX_CALLS
    daily_max_cost_usd: Decimal | None = DEFAULT_DAILY_MAX_COST_USD
    model_http_timeout_sec: float = MODEL_HTTP_TIMEOUT_SEC
    pricing: Mapping[tuple[str, str], ModelPrice] = field(default_factory=DEFAULT_PRICING.copy)
    enforce_daily_for_unbilled: bool = False


def estimate_tokens_upper_bound(payload_text: str, *, protocol_overhead: int = 128) -> int:
    return len(payload_text.encode("utf-8")) + protocol_overhead


def compute_cost_usd(price: ModelPrice, input_tokens: int, output_tokens: int) -> Decimal:
    return (
        Decimal(input_tokens) * price.input_per_1m_usd
        + Decimal(output_tokens) * price.output_per_1m_usd
    ) / Decimal(1_000_000)


def offline_model_metadata(_stage: ModelStage) -> ModelCallMetadata:
    return ModelCallMetadata(
        "offline", "fixture", "offline_v1", "rfc_0_2",
        max_output_tokens=0, input_tokens=0, output_tokens=0, usage_source="offline_fixture",
    )


def get_model_metadata(provider: object, stage: ModelStage) -> ModelCallMetadata:
    if getattr_static(provider, "model_metadata", None) is None:
        raise BudgetExhaustedError("Model provider is missing pricing metadata")
    hook = getattr(provider, "model_metadata")
    metadata = hook(stage) if callable(hook) else None
    if not isinstance(metadata, ModelCallMetadata):
        raise BudgetExhaustedError("Model provider is missing pricing metadata")
    return metadata


def consume_model_usage(provider: object, metadata: ModelCallMetadata) -> ModelCallMetadata:
    cached_tokens = 0
    if getattr_static(provider, "consume_last_usage_detail", None) is not None:
        input_tokens, output_tokens, source, raw_cached = getattr(provider, "consume_last_usage_detail")()
        cached_tokens = raw_cached if type(raw_cached) is int and raw_cached >= 0 else 0
    elif getattr_static(provider, "consume_last_usage", None) is not None:
        raw_usage = getattr(provider, "consume_last_usage")()
        if len(raw_usage) >= 4:
            input_tokens, output_tokens, source, raw_cached = raw_usage[:4]
            cached_tokens = raw_cached if type(raw_cached) is int and raw_cached >= 0 else 0
        else:
            input_tokens, output_tokens, source = raw_usage
    else:
        if (metadata.provider, metadata.model_alias) == ("offline", "fixture"):
            return metadata
        return replace(metadata, input_tokens=None, output_tokens=None, usage_source="estimated", cached_input_tokens=0)
    return replace(
        metadata,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        usage_source=source if source in ("provider", "estimated", "offline_fixture") else "estimated",
        cached_input_tokens=cached_tokens,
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

    def _utc_now(self) -> datetime:
        now = self.clock()
        return now.astimezone(UTC) if now.tzinfo is not None else now.replace(tzinfo=UTC)

    def reserve_call(
        self, *, stage: ModelStage | Literal["SYNTHESIZE"], route: Literal["dsl", "python"] | None,
        metadata: ModelCallMetadata, estimated_input_tokens: int,
        attempt: int = 1, is_transport_retry: bool = False,
    ) -> ModelCallReservation:
        config = self.config
        if stage == "SYNTHESIZE":
            raise BudgetExhaustedError("SYNTHESIZE forbids model calls")
        price = config.pricing.get((metadata.provider, metadata.model_alias))
        if price is None:
            raise BudgetExhaustedError("Unknown model pricing denies billed calls")

        if type(estimated_input_tokens) is not int or not 0 <= estimated_input_tokens <= config.max_call_input_tokens:
            raise BudgetExhaustedError("Per-call input token budget is exhausted")
        max_output_tokens = metadata.max_output_tokens
        if type(max_output_tokens) is not int or not 0 <= max_output_tokens <= config.max_call_output_tokens:
            raise BudgetExhaustedError("Per-call output token budget is exhausted")
        if is_transport_retry and stage not in {"PLAN", "CODEGEN"}:
            raise BudgetExhaustedError("Transport retry is only allowed for PLAN or CODEGEN")

        upper_cost = compute_cost_usd(price, estimated_input_tokens, max_output_tokens) if price.billed else Decimal(0)
        max_calls = config.max_run_calls_python if route == "python" else config.max_run_calls_dsl

        def check_budget(usage: ModelUsageSummary, daily_usage: tuple[int, Decimal]) -> None:
            if is_transport_retry and usage["transport_retries"] >= 1:
                raise BudgetExhaustedError("Per-run transport retry budget is exhausted")
            if stage == "SELF_HEAL" and usage["heal_round_calls"].get(attempt, 0) >= 1:
                raise BudgetExhaustedError("SELF_HEAL allows at most one model call per round")
            if usage["call_count"] + 1 > max_calls:
                raise BudgetExhaustedError("Per-run model call budget is exhausted")
            if usage["input_tokens"] + estimated_input_tokens > config.max_run_input_tokens:
                raise BudgetExhaustedError("Per-run input token budget is exhausted")
            if usage["output_tokens"] + max_output_tokens > config.max_run_output_tokens:
                raise BudgetExhaustedError("Per-run output token budget is exhausted")
            if usage["cost_usd"] + upper_cost > config.max_run_cost_usd:
                raise BudgetExhaustedError("Per-run cost budget is exhausted")
            if price.billed or config.enforce_daily_for_unbilled:
                daily_calls, daily_cost = daily_usage
                if config.daily_max_calls is not None and daily_calls + 1 > config.daily_max_calls:
                    raise BudgetExhaustedError("UTC daily model call budget is exhausted")
                if config.daily_max_cost_usd is not None and daily_cost + upper_cost > config.daily_max_cost_usd:
                    raise BudgetExhaustedError("UTC daily cost budget is exhausted")

        usage_id, utc_day = self.store.reserve_model_usage(
            run_id=self.run_id, stage=stage, attempt=attempt, transport_retry=is_transport_retry,
            provider=metadata.provider, model_alias=metadata.model_alias, prompt_version=metadata.prompt_version,
            schema_version=metadata.schema_version, pricing_version=price.pricing_version,
            input_tokens=estimated_input_tokens, output_tokens=max_output_tokens, upper_cost=upper_cost,
            billed=price.billed, enforce_daily_for_unbilled=config.enforce_daily_for_unbilled,
            check_budget=check_budget, clock=self._utc_now,
        )
        return ModelCallReservation(usage_id, utc_day, metadata, price, estimated_input_tokens)

    def cancel_reservation(self, reservation: ModelCallReservation) -> None:
        self.store.cancel_model_usage(reservation.usage_id, run_id=self.run_id)

    def finalize_call(
        self, reservation: ModelCallReservation, *, metadata: ModelCallMetadata | None = None,
        status: CallStatus = "succeeded", undelivered: bool = False,
    ) -> ModelCallUsage:
        requested = reservation.metadata
        price = reservation.price
        input_tokens, output_tokens = reservation.estimated_input_tokens, requested.max_output_tokens
        input_observed = output_observed = False
        source: UsageSource = "estimated"
        if undelivered:
            input_tokens = output_tokens = 0
            input_observed = output_observed = True
            if not price.billed and requested.usage_source == "offline_fixture":
                source = "offline_fixture"
        elif status != "uncertain":
            if not price.billed and requested.usage_source == "offline_fixture":
                report = metadata if metadata is not None else requested
                input_tokens, output_tokens = report.input_tokens or 0, report.output_tokens or 0
                input_observed = output_observed = True
                source = "offline_fixture"
            elif metadata is not None and metadata.usage_source != "estimated":
                if type(metadata.input_tokens) is int and metadata.input_tokens >= 0:
                    input_tokens = metadata.input_tokens
                    input_observed = True
                if type(metadata.output_tokens) is int and metadata.output_tokens >= 0:
                    output_tokens = metadata.output_tokens
                    output_observed = True
                if input_observed and output_observed:
                    source = "provider"

        cached_input_tokens = 0
        if (
            not undelivered
            and status != "uncertain"
            and metadata is not None
            and type(metadata.cached_input_tokens) is int
            and metadata.cached_input_tokens > 0
        ):
            cached_input_tokens = min(input_tokens, metadata.cached_input_tokens)

        billed = price.billed and not undelivered
        cost = compute_cost_usd(price, input_tokens, output_tokens) if billed else Decimal(0)
        self.store.finalize_model_usage(
            reservation.usage_id, run_id=self.run_id, input_tokens=input_tokens, output_tokens=output_tokens,
            input_tokens_observed=input_observed, output_tokens_observed=output_observed,
            cost_usd=cost, billed=billed, usage_source=source, status=status,
            cached_input_tokens=cached_input_tokens,
        )
        return ModelCallUsage(
            reservation.usage_id, requested.provider, requested.model_alias, requested.prompt_version,
            requested.schema_version, price.pricing_version, input_tokens, output_tokens, input_observed,
            output_observed, source, cost, billed, status, reservation.utc_day, cached_input_tokens,
        )

    def check_after_request(self, usage: ModelCallUsage) -> None:
        config = self.config
        if usage.input_tokens > config.max_call_input_tokens:
            raise BudgetExhaustedError("Per-call input token budget is exhausted")
        if usage.output_tokens > config.max_call_output_tokens:
            raise BudgetExhaustedError("Per-call output token budget is exhausted")
        run_usage = self.store.get_run_model_usage(self.run_id)
        if run_usage["input_tokens"] > config.max_run_input_tokens:
            raise BudgetExhaustedError("Per-run input token budget is exhausted")
        if run_usage["output_tokens"] > config.max_run_output_tokens:
            raise BudgetExhaustedError("Per-run output token budget is exhausted")
        if run_usage["cost_usd"] > config.max_run_cost_usd:
            raise BudgetExhaustedError("Per-run cost budget is exhausted")
        if (usage.billed or config.enforce_daily_for_unbilled) and config.daily_max_cost_usd is not None:
            _, daily_cost = self.store.get_daily_model_usage(
                usage.utc_day, billed_only=not config.enforce_daily_for_unbilled,
            )
            if daily_cost > config.daily_max_cost_usd:
                raise BudgetExhaustedError("UTC daily cost budget is exhausted")
