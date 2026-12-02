import csv
import json
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path

import pytest


_BENCHMARK = Path(__file__).resolve().parents[1] / "benchmark"


@pytest.fixture(autouse=True)
def _isolate_tests_from_local_dotenv(monkeypatch):
    """Prevent a developer's local .env with AGENT_LLM_ENABLED=true from leaking into offline tests."""
    monkeypatch.setenv("AGENT_LLM_ENABLED", "false")


@pytest.fixture(scope="session")
def public_benchmark_tasks():
    tasks = json.loads((_BENCHMARK / "tasks.json").read_text(encoding="utf-8"))["tasks"]
    return {task["id"]: task for task in tasks}


def _table(key, rows, **numeric_columns):
    return {
        "kind": "table", "status": "ok", "key_columns": [key], "rows": rows,
        "columns": {
            key: {"type": "string"},
            **{name: {"type": kind, "unit": unit} for name, (kind, unit) in numeric_columns.items()},
        },
    }


@pytest.fixture(scope="session")
def l1_csv_expectations(public_benchmark_tasks):
    """Compute L1 expectations from public task criteria and raw CSV rows."""
    datasets = {}
    for task_id, task in public_benchmark_tasks.items():
        if task_id.startswith("L1-"):
            filename, = task["datasets"]
            if filename not in datasets:
                with (_BENCHMARK / "data" / filename).open(encoding="utf-8-sig", newline="") as stream:
                    datasets[filename] = list(csv.DictReader(stream))
    orders = datasets["retail_orders.csv"]
    east_q1 = [row for row in orders if "2025-01-01" <= row["order_date"] <= "2025-03-31"
               and row["region"] == "华东" and row["is_refunded"] == "0"]
    order_groups = defaultdict(list)
    for row in orders:
        if (row["order_date"].startswith(("2025-10-", "2025-11-", "2025-12-"))
                and row["is_refunded"] == "0" and row["category"].strip() and row["amount_cny"].strip()):
            order_groups[row["category"]].append(Decimal(row["amount_cny"]))
    refunds = Counter(row["category"] for row in orders if row["order_date"].startswith("2025-")
                      and row["is_refunded"] == "1" and row["category"].strip())
    nav_rows = sorted(
        ({"asset_id": row["asset_id"], "nav": row["nav"]} for row in datasets["nav_daily.csv"]
         if row["date"] == "2025-12-31"),
        key=lambda row: row["asset_id"],
    )
    sector_groups = defaultdict(list)
    for row in datasets["corp_financials.csv"]:
        if row["quarter"] == "2025Q4":
            sector_groups[row["sector"]].append(row)
    november_amounts = [
        Decimal(row["amount_cny"]) for row in orders if row["order_date"].startswith("2025-11-")
        and row["is_refunded"] == "0" and row["amount_cny"].strip()
    ]

    return {
        "L1-01": {"kind": "scalar", "status": "ok", "fields": {
            "row_count": {"value": len(east_q1), "unit": "count"},
        }},
        "L1-02": _table("category", [
            {"category": category, "row_count": len(amounts), "total_amount_cny": str(sum(amounts))}
            for category, amounts in sorted(order_groups.items())
        ], row_count=("integer", "count"), total_amount_cny=("decimal", "CNY")),
        "L1-03": {"kind": "chart", "status": "ok", "chart": {
            "type": "bar", "x": "category", "y": "refunded_rows", "series_column": None, "unit": "count",
            "points": [{"category": category, "refunded_rows": count}
                       for category, count in sorted(refunds.items(), key=lambda item: (-item[1], item[0]))],
        }},
        "L1-04": _table("asset_id", nav_rows, nav=("decimal", "NAV")),
        "L1-05": _table("sector", [
            {"sector": sector, "company_count": len({row["company_id"] for row in rows}),
             "revenue_cny": str(sum(Decimal(row["revenue_cny"]) for row in rows))}
            for sector, rows in sorted(sector_groups.items())
        ], company_count=("integer", "count"), revenue_cny=("decimal", "CNY")),
        "L1-06": {"kind": "scalar", "status": "ok", "fields": {
            "row_count": {"value": len(november_amounts), "unit": "count"},
            "average_amount_cny": {"value": float(sum(november_amounts) / len(november_amounts)), "unit": "CNY"},
        }},
    }
