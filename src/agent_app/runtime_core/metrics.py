"""Audited financial metric definitions and deterministic Decimal calculations."""

from dataclasses import asdict, dataclass
from datetime import date
from decimal import MAX_EMAX, MIN_EMIN, Context, Decimal, ROUND_HALF_EVEN, localcontext
from typing import Literal


DSL_ENGINE_VERSION = "dsl_m3_v1"
_CONTEXT = Context(prec=28, rounding=ROUND_HALF_EVEN)
_MIN_STD = Decimal("1e-12")
_INTERVAL_AUX = ("integer", "integer", "integer")
_COVERAGE_AUX = ("integer", "decimal")
_PRICE_FAILURES = ("nonpositive_price", "insufficient_samples")
_RATIO_FAILURES = ("missing_input", "zero_denominator", "nonpositive_denominator")


@dataclass(frozen=True)
class MetricSpec:
    name: str
    function_version: str
    mode: Literal["row", "series"]
    field_count: int
    aux_kinds: tuple[str, ...]
    min_aux: int
    max_aux: int
    requires_calendar: bool
    requires_date_column: bool
    allows_calendar: bool
    allows_group_by: bool
    requires_frequency: bool
    requires_periods_per_year: bool
    requires_risk_free: bool
    min_samples: int
    missing_policy: str
    tolerance: dict
    failure_reasons: tuple[str, ...]
    denominator_label: str | None

    def accepts_auxiliary_count(self, count: int) -> bool:
        """Auxiliary outputs can be omitted or requested in the allowed range."""
        return count == 0 or self.min_aux <= count <= self.max_aux


def _spec(
    name, field_count, failure_reasons, *, series=False, auxiliary=(), min_aux=0, calendar=False,
    dated=False, annualized=False, risk_free=False, min_samples=1, missing_policy="propagate_null",
    denominator=None,
) -> MetricSpec:
    tolerance = 0 if name == "difference" else 1e-6
    return MetricSpec(
        name=name, function_version=DSL_ENGINE_VERSION, mode="series" if series else "row",
        field_count=field_count, aux_kinds=auxiliary, min_aux=min_aux, max_aux=len(auxiliary),
        requires_calendar=calendar, requires_date_column=dated or calendar, allows_calendar=dated or calendar,
        allows_group_by=series or calendar, requires_frequency=annualized, requires_periods_per_year=annualized,
        requires_risk_free=risk_free, min_samples=min_samples, missing_policy=missing_policy,
        tolerance={"abs_tol": tolerance, "rel_tol": tolerance}, failure_reasons=failure_reasons,
        denominator_label=denominator,
    )


METRIC_REGISTRY: dict[str, MetricSpec] = {
    spec.name: spec for spec in (
        _spec("difference", 2, ("missing_input",)),
        _spec("relative_change", 2, ("missing_input", "nonpositive_base"), denominator="base value"),
        _spec("roe", 3, ("missing_input", "zero_denominator", "nonpositive_equity"),
              auxiliary=("decimal",), denominator="average opening and closing equity"),
        _spec("current_ratio", 2, _RATIO_FAILURES, denominator="current liabilities"),
        _spec("debt_asset_ratio", 2, _RATIO_FAILURES, denominator="total assets"),
        _spec("net_margin", 2, _RATIO_FAILURES, denominator="revenue"),
        _spec("period_return", 1, ("missing_input", "missing_adjacent_price", "nonpositive_price"),
              calendar=True, min_samples=2, missing_policy="calendar_adjacent_prices",
              denominator="previous trading day price"),
        _spec("cumulative_return", 1, _PRICE_FAILURES, series=True, calendar=True, min_samples=2,
              auxiliary=_INTERVAL_AUX, missing_policy="skip_missing_prices", denominator="starting price"),
        _spec("annualized_return", 1, _PRICE_FAILURES, series=True, calendar=True, annualized=True, min_samples=2,
              auxiliary=_INTERVAL_AUX, missing_policy="skip_missing_prices", denominator="starting price and calendar span"),
        _spec("max_drawdown", 1, _PRICE_FAILURES, series=True, dated=True, auxiliary=("date", "date"), min_aux=2,
              missing_policy="skip_missing_prices", denominator="running peak price"),
        _spec("sharpe", 1, (*_PRICE_FAILURES, "invalid_risk_free", "zero_volatility"), series=True,
              calendar=True, annualized=True, risk_free=True, auxiliary=_COVERAGE_AUX, min_samples=2,
              missing_policy="calendar_adjacent_prices_and_risk_free", denominator="sample standard deviation of excess returns"),
        _spec("annual_volatility", 1, _PRICE_FAILURES, series=True, calendar=True, annualized=True, min_samples=2,
              auxiliary=_COVERAGE_AUX, missing_policy="calendar_adjacent_prices", denominator="sample variance uses n - 1"),
        _spec("pearson_correlation", 2, ("insufficient_samples", "zero_variance"), series=True,
              auxiliary=("integer",), min_samples=2, missing_policy="pairwise_complete",
              denominator="product of centered sums of squares, square rooted"),
    )
}


def list_financial_metrics() -> list[dict]:
    """Return independent JSON metadata in registry order."""
    return [
        {**asdict(spec), "aux_kinds": list(spec.aux_kinds), "failure_reasons": list(spec.failure_reasons)}
        for spec in METRIC_REGISTRY.values()
    ]


def metric_output_kind(name: str, field_kinds) -> str:
    return "integer" if name == "difference" and tuple(field_kinds) == ("integer", "integer") else "decimal"


@dataclass(frozen=True)
class MetricResult:
    value: int | Decimal | None = None
    reason: str | None = None
    auxiliary: tuple[int | Decimal | date | None, ...] = ()
    samples: int = 0


class MetricPrecisionError(ValueError):
    """Exact arithmetic exceeds the execution precision limit."""


def _exact_context(a: Decimal, b: Decimal, *, extra_digits: int = 0) -> Context:
    precision = max(a.adjusted(), b.adjusted()) - min(a.as_tuple().exponent, b.as_tuple().exponent) + 2 + extra_digits
    if precision > 4096:
        raise MetricPrecisionError("Decimal precision exceeds the execution limit")
    return Context(prec=precision, rounding=ROUND_HALF_EVEN, Emax=MAX_EMAX, Emin=MIN_EMIN)


def _difference(left, right) -> int | Decimal:
    if type(left) is type(right) is int:
        return left - right
    a, b = Decimal(left), Decimal(right)
    return _exact_context(a, b).subtract(a, b)


def calculate_row(name: str, values: tuple) -> MetricResult:
    """Calculate a row metric from its operands, including the prior price for period_return."""
    with localcontext(_CONTEXT):
        if name == "roe":
            net_income, opening, closing = values
            if opening is None or closing is None:
                return MetricResult(reason="missing_input", auxiliary=(None,))
            opening, closing = Decimal(opening), Decimal(closing)
            exact = _exact_context(opening, closing, extra_digits=1)
            average = exact.divide(exact.add(opening, closing), Decimal(2))
            if average == 0:
                return MetricResult(reason="zero_denominator", auxiliary=(average,))
            if opening <= 0 or closing <= 0:
                return MetricResult(reason="nonpositive_equity", auxiliary=(average,))
            if net_income is None:
                return MetricResult(reason="missing_input", auxiliary=(average,))
            return MetricResult(Decimal(net_income) / average, auxiliary=(average,))

        left, right = values
        if left is None or (right is None and name != "period_return"):
            return MetricResult(reason="missing_input")
        if name == "difference":
            return MetricResult(_difference(left, right))
        if name == "period_return":
            if right is None:
                return MetricResult(reason="missing_adjacent_price")
            if left <= 0 or right <= 0:
                return MetricResult(reason="nonpositive_price")
            return MetricResult(Decimal(left) / Decimal(right) - 1)
        if name == "relative_change":
            if right <= 0:
                return MetricResult(reason="nonpositive_base")
            return MetricResult((Decimal(left) - Decimal(right)) / Decimal(right))
        if right == 0:
            return MetricResult(reason="zero_denominator")
        if right < 0:
            return MetricResult(reason="nonpositive_denominator")
        return MetricResult(Decimal(left) / Decimal(right))


def _endpoint_return(name, prices, positions, removed_dates, removed_count, k, nonpositive) -> MetricResult:
    samples = len(prices)
    if samples >= 2:
        first, last = min(prices), max(prices)
        start, end = positions[first], positions[last]
        intervals = end - start
        removed_in_span = sum(
            day in positions and start <= positions[day] <= end and day not in prices for day in removed_dates
        )
        missing = intervals + 1 - samples - removed_in_span
    else:
        intervals = 0
        missing = len(positions) - samples - sum(day in positions and day not in prices for day in removed_dates)
    aux = (intervals, missing, removed_count)
    if nonpositive:
        return MetricResult(reason="nonpositive_price", auxiliary=aux, samples=samples)
    if intervals <= 0:
        return MetricResult(reason="insufficient_samples", auxiliary=aux, samples=samples)
    ratio = prices[last] / prices[first]
    value = ratio - 1 if name == "cumulative_return" else ((Decimal(k) / intervals) * ratio.ln()).exp() - 1
    return MetricResult(value, auxiliary=aux, samples=samples)


def _max_drawdown(prices, nonpositive) -> MetricResult:
    samples = len(prices)
    if nonpositive or not prices:
        return MetricResult(
            reason="nonpositive_price" if nonpositive else "insufficient_samples", auxiliary=(None, None),
            samples=samples,
        )
    ordered = sorted(prices.items())
    peak_day, peak = ordered[0]
    best_peak_day = best_trough_day = peak_day
    best_peak = best_trough = peak
    # A product of two prices needs at most the sum of their coefficient lengths.
    precision = 2 * max(len(price.as_tuple().digits) for price in prices.values())
    if precision > 4096:
        raise MetricPrecisionError("Decimal precision exceeds the execution limit")
    exact = Context(prec=precision, Emax=MAX_EMAX, Emin=MIN_EMIN)
    for day, price in ordered[1:]:
        if price > peak:
            peak_day, peak = day, price
        if exact.multiply(price, best_peak) < exact.multiply(best_trough, peak):
            best_peak_day, best_trough_day = peak_day, day
            best_peak, best_trough = peak, price
    value = Decimal(1) - best_trough / best_peak
    if value.is_zero():
        best_peak_day = best_trough_day = ordered[0][0]
    return MetricResult(value, auxiliary=(best_peak_day, best_trough_day), samples=samples)


def _return_statistics(prices, dates, positions, k, risk_free, rates, nonpositive) -> MetricResult:
    returns = []
    invalid_risk_free = False
    if not nonpositive:
        for day in sorted(prices):
            position = positions[day]
            previous = prices.get(dates[position - 1]) if position else None
            if previous is None:
                continue
            periodic = Decimal(0)
            if risk_free not in {None, "explicit_zero"}:
                rate = rates.get(day)
                if rate is None:
                    continue
                periodic = Decimal(rate)
                if risk_free == "annual_simple":
                    periodic /= k
                elif risk_free == "annual_compound":
                    if rate <= -1:
                        invalid_risk_free = True
                        continue
                    periodic = ((Decimal(1) + periodic).ln() / k).exp() - 1
            returns.append((prices[day] / previous - 1) - periodic)
    n = len(returns)
    intervals = len(dates) - 1
    aux = (n, Decimal(n) / intervals if intervals > 0 else None)
    if nonpositive:
        return MetricResult(reason="nonpositive_price", auxiliary=aux)
    if invalid_risk_free:
        return MetricResult(reason="invalid_risk_free", auxiliary=aux, samples=n)
    if n < 2:
        return MetricResult(reason="insufficient_samples", auxiliary=aux, samples=n)
    mean = sum(returns, Decimal(0)) / n
    sd = (sum((value - mean) ** 2 for value in returns) / (n - 1)).sqrt()
    if risk_free and sd <= _MIN_STD:
        return MetricResult(reason="zero_volatility", auxiliary=aux, samples=n)
    annual_factor = Decimal(k).sqrt()
    value = annual_factor * mean / sd if risk_free else sd * annual_factor
    return MetricResult(value, auxiliary=aux, samples=n)


def _pearson(pairs) -> MetricResult:
    pairs = [(Decimal(x), Decimal(y)) for x, y in pairs if x is not None and y is not None]
    n = len(pairs)
    if n < 2:
        return MetricResult(reason="insufficient_samples", auxiliary=(n,), samples=n)
    mean_x = sum(x for x, _ in pairs) / n
    mean_y = sum(y for _, y in pairs) / n
    centered = [(x - mean_x, y - mean_y) for x, y in pairs]
    sxx = sum(x * x for x, _ in centered)
    syy = sum(y * y for _, y in centered)
    if sxx <= 0 or syy <= 0 or (sxx / (n - 1)).sqrt() <= _MIN_STD or (syy / (n - 1)).sqrt() <= _MIN_STD:
        return MetricResult(reason="zero_variance", auxiliary=(n,), samples=n)
    sxy = sum(x * y for x, y in centered)
    value = sxy / (sxx * syy).sqrt()
    return MetricResult(max(Decimal(-1), min(Decimal(1), value)), auxiliary=(n,), samples=n)


def calculate_series(
    name: str, *, observations: dict | None = None, pairs=(), dates=(), positions=None,
    removed_dates=(), removed_count=0, k=None, risk_free=None, rates=None, nonpositive=False,
) -> MetricResult:
    """Calculate a summary from validated observations and their calendar."""
    with localcontext(_CONTEXT):
        if name == "pearson_correlation":
            return _pearson(pairs)
        prices = {day: Decimal(value) for day, value in observations.items() if value is not None}
        if name in {"cumulative_return", "annualized_return"}:
            return _endpoint_return(name, prices, positions, removed_dates, removed_count, k, nonpositive)
        if name == "max_drawdown":
            return _max_drawdown(prices, nonpositive)
        return _return_statistics(prices, dates, positions, k, risk_free, rates, nonpositive)
