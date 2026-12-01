from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import UTC, datetime
from decimal import Decimal
import sqlite3
from threading import Barrier

import pytest

from agent_app.budget import BudgetConfig, BudgetExhaustedError, BudgetGuard, ModelCallMetadata, ModelPrice
from agent_app.storage.db import RunStore


PRICED = ModelCallMetadata("local_priced", "standard", "test_prompt", "test_schema", max_output_tokens=128)
UTC_DAY = "2026-06-01"


def reserve(guard, *, metadata=PRICED, input_tokens=500):
    return guard.reserve_call(
        stage="PLAN", route="dsl", metadata=metadata, estimated_input_tokens=input_tokens,
    )


@pytest.mark.parametrize(("call_cap", "cost_cap", "expected"), [
    (2, Decimal("1"), "UTC daily model call"),
    (100, Decimal("0.02"), "UTC daily cost"),
])
def test_concurrent_runs_include_inflight_reservations_in_daily_budget(tmp_path, call_cap, cost_cap, expected):
    config = BudgetConfig(
        daily_max_calls=call_cap, daily_max_cost_usd=cost_cap,
        pricing={("local_priced", "standard"): ModelPrice("test", Decimal(10), Decimal(0))},
    )
    db_path = tmp_path / "ledger.sqlite"
    store = RunStore(db_path)
    store.init_db()

    def guard(run_id):
        return BudgetGuard(
            RunStore(db_path), run_id=run_id, config=config,
            clock=lambda: datetime(2026, 6, 1, 23, 59, tzinfo=UTC),
        )

    prior = guard("finished")
    prior.finalize_call(reserve(prior, input_tokens=1000))
    start = Barrier(2)

    def try_reserve(run_id):
        current = guard(run_id)
        start.wait(timeout=5)
        try:
            reservation = reserve(current, input_tokens=600)
        except BudgetExhaustedError as exc:
            assert expected in exc.hint
            return None
        return current, reservation

    # Both threads finish admission before either can finalize its request.
    with ThreadPoolExecutor(max_workers=2) as pool:
        outcomes = list(pool.map(try_reserve, ("left", "right")))

    (admitted, reservation), = [outcome for outcome in outcomes if outcome is not None]
    row, = store.get_run_model_usage(admitted.run_id)["rows"]
    assert row["usage_id"] == reservation.usage_id
    assert row["status"] == "reserved"
    assert (row["input_tokens"], row["output_tokens"], row["cost_usd"]) == (600, 128, "0.006")
    assert store.get_daily_model_usage(UTC_DAY) == (2, Decimal("0.016"))

    admitted.finalize_call(reservation, status="failed", undelivered=True)
    row, = store.get_run_model_usage(admitted.run_id)["rows"]
    assert (row["status"], row["billed"], row["input_tokens"], row["output_tokens"], row["cost_usd"]) == (
        "failed", 0, 0, 0, "0",
    )
    assert store.get_daily_model_usage(UTC_DAY) == (1, Decimal("0.01"))


def test_partial_provider_usage_preserves_actual_count_and_blocks_overrun(tmp_path):
    store = RunStore(tmp_path / "ledger.sqlite")
    store.init_db()
    guard = BudgetGuard(store, run_id="run_partial")

    reservation = reserve(guard)
    usage = guard.finalize_call(
        reservation, metadata=replace(PRICED, input_tokens=6001, usage_source="provider"),
    )
    assert (usage.input_tokens, usage.output_tokens, usage.usage_source) == (6001, 128, "estimated")
    assert usage.input_tokens_observed and not usage.output_tokens_observed
    assert usage.cost_usd == Decimal("0.0097695")
    with pytest.raises(BudgetExhaustedError, match="Per-call input token"):
        guard.check_after_request(usage)
    run_usage = store.get_run_model_usage("run_partial")
    row, = run_usage["rows"]
    assert row["usage_id"] == reservation.usage_id and row["status"] == "succeeded"
    assert run_usage["observed_input_tokens"] == 6001
    assert run_usage["observed_output_tokens"] is None


def test_legacy_usage_migration_preserves_charges_and_restores_observability(tmp_path):
    path = tmp_path / "legacy.sqlite"
    with sqlite3.connect(path) as connection:
        connection.executescript(
            """
            CREATE TABLE model_usage (
                usage_id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id TEXT NOT NULL,
                utc_day TEXT NOT NULL,
                stage TEXT NOT NULL,
                attempt INTEGER NOT NULL,
                transport_retry INTEGER NOT NULL,
                provider TEXT NOT NULL,
                model_alias TEXT NOT NULL,
                prompt_version TEXT NOT NULL,
                schema_version TEXT NOT NULL,
                pricing_version TEXT NOT NULL,
                usage_source TEXT NOT NULL,
                input_tokens INTEGER NOT NULL,
                output_tokens INTEGER NOT NULL,
                cost_usd TEXT NOT NULL,
                billed INTEGER NOT NULL,
                status TEXT NOT NULL CHECK (status IN ('succeeded', 'failed', 'uncertain')),
                created_at_utc TEXT NOT NULL
            );
            CREATE INDEX idx_model_usage_utc_day ON model_usage (utc_day);
            CREATE INDEX idx_model_usage_run_id ON model_usage (run_id);
            INSERT INTO model_usage VALUES
                (7, 'observed', '2026-06-01', 'PLAN', 1, 0, 'local_priced', 'standard',
                 'v1', 'v1', 'v1', 'provider', 10, 6, '0.004', 1, 'succeeded', '2026-06-01T01:00:00+00:00'),
                (8, 'unknown', '2026-06-01', 'PLAN', 1, 0, 'local_priced', 'standard',
                 'v1', 'v1', 'v1', 'estimated', 20, 8, '0.006', 1, 'uncertain', '2026-06-01T01:00:00+00:00');
            """
        )

    store = RunStore(path)
    store.init_db()
    store.init_db()
    assert store.get_daily_model_usage(UTC_DAY) == (2, Decimal("0.010"))
    assert store.get_run_model_usage("observed")["observed_input_tokens"] == 10
    assert store.get_run_model_usage("observed")["observed_output_tokens"] == 6
    assert store.get_run_model_usage("unknown")["observed_input_tokens"] is None
    assert store.get_run_model_usage("unknown")["observed_output_tokens"] is None

    guard = BudgetGuard(store, run_id="fresh")
    reservation = reserve(guard)
    assert reservation.usage_id > 8
    guard.cancel_reservation(reservation)
    assert store.get_run_model_usage("fresh")["rows"] == []
