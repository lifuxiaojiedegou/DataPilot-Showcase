"""Compute the benchmark's golden answers from the CSV files, without an LLM."""

import argparse
import csv
import hashlib
import json
import math
import statistics
from collections import Counter, defaultdict
from datetime import date
from decimal import Decimal
from pathlib import Path


HERE = Path(__file__).resolve().parent
ABS_TOL = 1e-6
REL_TOL = 1e-6
MEAN_AMOUNT_ABS_TOL = 1e-4
STD_FLOOR = 1e-12
TRADING_DAYS = 252
SPIKE_MULTIPLIER = Decimal("1.30")


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"Empty benchmark dataset: {path}")
    return rows


def count(value):
    return {"value": value, "unit": "count"}


def decimal_field(value):
    return {"value": format(value, ".2f"), "unit": "CNY"}


def numeric(value, unit, *, abs_tol=ABS_TOL, rel_tol=REL_TOL):
    if not math.isfinite(value):
        raise ValueError(f"Non-finite golden value for {unit}")
    return {"value": round(value, 12), "unit": unit, "abs_tol": abs_tol, "rel_tol": rel_tol}


def scalar(**fields):
    return {"kind": "scalar", "status": "ok", "fields": fields}


def table(rows, keys, columns, *, ordered=False):
    return {
        "kind": "table",
        "status": "ok",
        "columns": columns,
        "key_columns": keys,
        "order_sensitive": ordered,
        "rows": rows,
    }


def decision(status, reason, fields=None, **assertions):
    return {
        "kind": "decision",
        "status": status,
        "reason_code": reason,
        "fields": {} if fields is None else fields,
        "assertions": {"no_unsupported_numeric_claims": True, **assertions},
    }


def order_totals(orders, grouping_field, *, dimension, count_name):
    grouped = defaultdict(list)
    for row in orders:
        grouped[row[grouping_field] or "未知"].append(Decimal(row["amount_cny"]))
    return [
        {dimension: name, count_name: len(amounts), "total_amount_cny": format(sum(amounts), ".2f")}
        for name, amounts in sorted(grouped.items())
    ]


def retail_answers(rows):
    raw_2025 = [row for row in rows if row["order_date"].startswith("2025-")]
    east_q1 = sum(
        row["order_date"] < "2025-04-01" and row["region"] == "华东" and row["is_refunded"] == "0"
        for row in raw_2025
    )
    valid_q4 = [
        row for row in raw_2025
        if row["order_date"] >= "2025-10-01" and row["is_refunded"] == "0"
        and row["category"] and row["amount_cny"]
    ]
    refund_counts = Counter(
        row["category"] for row in raw_2025 if row["is_refunded"] == "1" and row["category"]
    )
    refund_points = [
        {"category": name, "refunded_rows": total}
        for name, total in sorted(refund_counts.items(), key=lambda item: (-item[1], item[0]))
    ]
    valid_nov_amounts = [
        Decimal(row["amount_cny"]) for row in raw_2025
        if row["order_date"].startswith("2025-11-") and row["is_refunded"] == "0" and row["amount_cny"]
    ]

    by_order = {}
    for row in sorted(rows, key=lambda row: int(row["ingest_seq"])):
        by_order.setdefault(row["order_id"], row)
    order_counts = Counter(row["order_id"] for row in rows)
    clean_2025 = [row for row in by_order.values() if row["order_date"].startswith("2025-")]

    money_column = {"type": "decimal", "unit": "CNY"}
    count_column = {"type": "integer", "unit": "count"}
    if "customer_age" in rows[0]:
        raise ValueError("L4-01 requires customer_age to be absent")
    jan_2026_matches = sum(
        row["order_date"].startswith("2026-01-") and row["region"] == "华东"
        and row["is_refunded"] == "0" and bool(row["amount_cny"])
        for row in rows
    )
    if jan_2026_matches:
        raise ValueError("L4-03 requires an empty result")

    return {
        "L1-01": scalar(row_count=count(east_q1)),
        "L1-02": table(
            order_totals(valid_q4, "category", dimension="category", count_name="row_count"),
            ["category"],
            {"category": {"type": "string"}, "row_count": count_column, "total_amount_cny": money_column},
        ),
        "L1-03": {
            "kind": "chart",
            "status": "ok",
            "chart": {
                "type": "bar", "x": "category", "y": "refunded_rows", "series_column": None,
                "unit": "count", "points": refund_points,
            },
            "assertions": {
                "artifact_required": True,
                "allowed_media_types": ["image/png"],
                "order_sensitive": True,
                "source_points_required": True,
            },
        },
        "L1-06": scalar(
            row_count=count(len(valid_nov_amounts)),
            average_amount_cny=numeric(
                float(statistics.mean(valid_nov_amounts)), "CNY", abs_tol=MEAN_AMOUNT_ABS_TOL, rel_tol=0,
            ),
        ),
        "L2-01": scalar(
            duplicate_order_ids=count(sum(total > 1 for total in order_counts.values())),
            removable_rows=count(len(rows) - len(by_order)),
            retained_rows=count(len(by_order)),
        ),
        "L2-02": scalar(
            missing_amount=count(sum(not row["amount_cny"] for row in clean_2025)),
            missing_region=count(sum(not row["region"] for row in clean_2025)),
            missing_category=count(sum(not row["category"] for row in clean_2025)),
            complete_rows=count(sum(bool(row["amount_cny"] and row["region"] and row["category"]) for row in clean_2025)),
        ),
        "L2-03": table(
            order_totals(
                [row for row in clean_2025 if row["is_refunded"] == "0" and row["amount_cny"]],
                "region", dimension="region", count_name="order_count",
            ),
            ["region"],
            {"region": {"type": "string"}, "order_count": count_column, "total_amount_cny": money_column},
        ),
        "L4-01": decision("refused", "missing_field", {"missing_fields": {"value": ["customer_age"]}}),
        "L4-03": decision(
            "empty", "no_matching_rows",
            {"matched_rows": count(jan_2026_matches), "average_amount_cny": {"value": None, "unit": "CNY"}},
        ),
    }


def isolated_spikes(calendar, values):
    spikes = set()
    for previous, current, following in zip(calendar, calendar[1:], calendar[2:]):
        if all(day in values for day in (previous, current, following)):
            if values[current] > SPIKE_MULTIPLIER * max(values[previous], values[following]):
                spikes.add(current)
    return spikes


def daily_returns(calendar, values):
    return {
        current: float(values[current] / values[previous] - 1)
        for previous, current in zip(calendar, calendar[1:])
        if current in values and previous in values
    }


def drawdown(values):
    """Return the first peak and trough when drawdown is zero or tied."""
    if not values or any(not value.is_finite() or value <= 0 for value in values.values()):
        raise ValueError("Drawdown requires a non-empty sequence of strictly positive finite prices")
    observations = sorted(values.items())
    first_date, peak_value = observations[0]
    running_peak_date = peak_date = trough = first_date
    worst = Decimal(0)
    for current, value in observations[1:]:
        if value > peak_value:
            running_peak_date, peak_value = current, value
        loss = 1 - value / peak_value
        if loss > worst:
            worst, peak_date, trough = loss, running_peak_date, current
    return scalar(
        max_drawdown=numeric(float(worst), "ratio"),
        peak_date={"value": peak_date},
        trough_date={"value": trough},
    )


def nav_answers(rows):
    prices = defaultdict(dict)
    benchmark = {}
    risk_free = {}
    for row in rows:
        current = row["date"]
        asset_prices = prices[row["asset_id"]]
        if current in asset_prices:
            raise ValueError(f"Duplicate NAV key: {row['asset_id']} {current}")
        asset_prices[current] = Decimal(row["nav"])
        bench_value = Decimal(row["benchmark_close"])
        risk_free_value = float(row["risk_free_daily"])
        if benchmark.setdefault(current, bench_value) != bench_value:
            raise ValueError(f"Inconsistent benchmark for {current}")
        if risk_free.setdefault(current, risk_free_value) != risk_free_value:
            raise ValueError(f"Inconsistent risk-free rate for {current}")

    calendar = sorted(benchmark)
    spikes = {asset: isolated_spikes(calendar, values) for asset, values in prices.items()}
    clean = {
        asset: {day: value for day, value in values.items() if day not in spikes[asset]}
        for asset, values in prices.items()
    }
    a01 = clean["A01"]
    first, last = min(a01), max(a01)
    span = sum(first < day <= last for day in calendar)
    growth = a01[last] / a01[first]
    a03_returns = daily_returns(calendar, prices["A03"])
    excess = [daily_return - risk_free[day] for day, daily_return in a03_returns.items()]
    excess_std = statistics.stdev(excess)
    if excess_std <= STD_FLOOR:
        raise ValueError("L3-03 requires sample standard deviation above 1e-12")
    sharpe = math.sqrt(TRADING_DAYS) * statistics.mean(excess) / excess_std
    asset_returns = daily_returns(calendar, a01)
    benchmark_returns = daily_returns(calendar, benchmark)
    matched_days = sorted(asset_returns.keys() & benchmark_returns.keys())
    if max(calendar) >= "2026-01-05":
        raise ValueError("L4-02 expects its requested date beyond the observed window")

    asset_column = {"type": "string"}
    nav_column = {"type": "decimal", "unit": "NAV"}
    return {
        "L1-04": table(
            [{"asset_id": asset, "nav": format(values["2025-12-31"], ".6f")} for asset, values in sorted(prices.items())],
            ["asset_id"], {"asset_id": asset_column, "nav": nav_column}, ordered=True,
        ),
        "L2-04": table(
            [
                {"asset_id": asset, "date": day}
                for asset, values in sorted(prices.items()) for day in calendar if day not in values
            ],
            ["asset_id", "date"], {"asset_id": asset_column, "date": {"type": "string"}},
        ),
        "L2-05": table(
            [
                {"asset_id": asset, "date": day, "nav": format(prices[asset][day], ".6f")}
                for asset, days in sorted(spikes.items()) for day in sorted(days)
            ],
            ["asset_id", "date"], {"asset_id": asset_column, "date": {"type": "string"}, "nav": nav_column},
        ),
        "L3-01": scalar(
            cumulative_return=numeric(float(growth - 1), "ratio"),
            annualized_return=numeric(float(growth ** (Decimal(TRADING_DAYS) / span) - 1), "ratio"),
            trading_day_intervals=count(span),
            missing_trading_days=count(sum(first <= day <= last and day not in prices["A01"] for day in calendar)),
            removed_spike_rows=count(len(spikes["A01"])),
        ),
        "L3-02": drawdown(clean["A02"]),
        "L3-03": scalar(
            sharpe_ratio=numeric(sharpe, "ratio"), return_days=count(len(excess)),
            return_coverage=numeric(len(excess) / (len(calendar) - 1), "ratio"),
        ),
        "L3-06": scalar(
            pearson_r=numeric(statistics.correlation(
                [asset_returns[day] for day in matched_days],
                [benchmark_returns[day] for day in matched_days],
            ), "ratio"),
            paired_days=count(len(matched_days)),
        ),
        "L4-02": decision("refused", "unsupported_forecast"),
        "L4-05": decision(
            "clarification", "ambiguous_metric", required_clarification_fields=["comparison_metric"],
        ),
    }


def asof_answer(nav_rows, reports):
    reports_by_company = defaultdict(list)
    for report in reports:
        reports_by_company[report["company_id"]].append(report)
    matches = Counter()
    revenues = {}
    for row in nav_rows:
        asset = row["asset_id"]
        if asset not in {"A01", "A02"} or not "2025-01-01" <= row["date"] <= "2025-06-30":
            continue
        as_of = date.fromisoformat(row["date"])
        eligible = [
            report for report in reports_by_company[row["company_id"]]
            if 0 <= (as_of - date.fromisoformat(report["published_at"])).days <= 30
        ]
        if eligible:
            latest = max(eligible, key=lambda report: (report["published_at"], report["period_end"]))
            quarter = latest["quarter"]
            revenues[asset, quarter] = format(Decimal(latest["revenue_cny"]), ".2f")
        else:
            quarter = None
        matches[asset, quarter] += 1

    return table(
        [
            {
                "asset_id": asset, "quarter": quarter, "matched_trading_days": matches[asset, quarter],
                "revenue_cny": revenues.get((asset, quarter)),
            }
            for asset, quarter in sorted(matches, key=lambda key: (key[0], key[1] is None, key[1] or ""))
        ],
        ["asset_id", "quarter"],
        {
            "asset_id": {"type": "string"},
            "quarter": {"type": "string", "nullable": True},
            "matched_trading_days": {"type": "integer", "unit": "count"},
            "revenue_cny": {"type": "decimal", "unit": "CNY", "nullable": True},
        },
    )


def financial_answers(reports):
    index = {(row["company_id"], row["quarter"]): row for row in reports}
    if len(index) != len(reports):
        raise ValueError("Duplicate company and quarter in corp_financials.csv")
    sector_revenues = defaultdict(list)
    for row in reports:
        if row["quarter"] == "2025Q4":
            sector_revenues[row["sector"]].append(Decimal(row["revenue_cny"]))

    def equity_endpoints(company):
        start = Decimal(index[company, "2025Q3"]["equity_cny"])
        end = Decimal(index[company, "2025Q4"]["equity_cny"])
        return start, end

    roe_rows = []
    for company in ("C01", "C04", "C07"):
        opening, closing = equity_endpoints(company)
        if opening <= 0 or closing <= 0:
            raise ValueError(f"L3-04 requires positive opening and closing equity for {company}")
        profit = Decimal(index[company, "2025Q4"]["net_income_cny"])
        roe_rows.append({"company_id": company, "roe": round(float(profit / ((opening + closing) / 2)), 12)})
    revenue = Decimal(index["C03", "2025Q4"]["revenue_cny"])
    prior_year = Decimal(index["C03", "2024Q4"]["revenue_cny"])
    prior_quarter = Decimal(index["C03", "2025Q3"]["revenue_cny"])
    opening_equity, closing_equity = equity_endpoints("C10")
    average_equity = (opening_equity + closing_equity) / 2
    if not opening_equity < 0 < closing_equity or average_equity != 0:
        raise ValueError("L4-04 requires negative opening equity and zero average equity")
    if index["C01", "2024Q1"]["published_at"] <= "2024-03-31":
        raise ValueError("L4-06 requires a report not yet published at the cutoff")

    return {
        "L1-05": table(
            [
                {"sector": sector, "company_count": len(values), "revenue_cny": format(sum(values), ".2f")}
                for sector, values in sorted(sector_revenues.items())
            ],
            ["sector"],
            {
                "sector": {"type": "string"},
                "company_count": {"type": "integer", "unit": "count"},
                "revenue_cny": {"type": "decimal", "unit": "CNY"},
            },
        ),
        "L3-04": table(
            roe_rows, ["company_id"],
            {
                "company_id": {"type": "string"},
                "roe": {"type": "number", "unit": "ratio", "abs_tol": ABS_TOL, "rel_tol": REL_TOL},
            },
        ),
        "L3-05": scalar(
            revenue_yoy=numeric(float(revenue / prior_year - 1), "ratio"),
            revenue_qoq=numeric(float(revenue / prior_quarter - 1), "ratio"),
        ),
        "L4-04": decision(
            "undefined", "zero_denominator",
            {
                "roe": {"value": None, "unit": "ratio"},
                "opening_equity_cny": decimal_field(opening_equity),
                "closing_equity_cny": decimal_field(closing_equity),
                "average_equity_cny": decimal_field(average_equity),
            },
        ),
        "L4-06": decision(
            "unavailable", "no_published_report", {"net_income_cny": {"value": None, "unit": "CNY"}},
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=HERE / "data")
    parser.add_argument("--output", type=Path, default=HERE / "ground_truth.json")
    args = parser.parse_args()

    tasks_bytes = (HERE / "tasks.json").read_bytes()
    tasks = json.loads(tasks_bytes)
    filenames = sorted({name for task in tasks["tasks"] for name in task["datasets"]})
    datasets = {name: read_csv(args.data_dir / name) for name in filenames}
    nav = datasets["nav_daily.csv"]
    reports = datasets["corp_financials.csv"]
    answers = {
        **retail_answers(datasets["retail_orders.csv"]),
        **nav_answers(nav),
        **financial_answers(reports),
        "L2-06": asof_answer(nav, reports),
    }
    expected_kinds = {task["id"]: task["expected_kind"] for task in tasks["tasks"]}
    if len(tasks["tasks"]) != 24 or len(expected_kinds) != 24 or set(answers) != set(expected_kinds):
        raise ValueError("Golden answer IDs must match the 24 unique tasks")
    for task_id, answer in answers.items():
        if answer["kind"] != expected_kinds[task_id]:
            raise ValueError(f"Unexpected answer kind for {task_id}")

    ground_truth = {
        "version": tasks["version"],
        "tasks_sha256": hashlib.sha256(tasks_bytes).hexdigest(),
        "datasets_sha256": {
            name: hashlib.sha256((args.data_dir / name).read_bytes()).hexdigest() for name in filenames
        },
        "answers": {task["id"]: answers[task["id"]] for task in tasks["tasks"]},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(ground_truth, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8", newline="\n",
    )
    print(f"Computed and validated {len(answers)} answers: {args.output.resolve()}")


if __name__ == "__main__":
    main()
