import shutil
import sqlite3
from contextlib import closing
from pathlib import Path
from uuid import uuid4

import pytest
from docker.errors import NotFound

from agent_app import config
from agent_app.sandbox.executor import SandboxExecutor
from agent_app.sandbox.profile_runner import ProfileExecutionError, run_profile_dataset
from agent_app.sandbox.smoke import docker_client, resolve_trusted_image
from agent_app.storage.db import RunStore
from agent_app.storage.intake import ingest_csv


BENCHMARK_DATA = Path(__file__).resolve().parents[2] / "benchmark" / "data"


@pytest.fixture(scope="module")
def sandbox():
    root = config.RUNTIME_ROOT / f"integration-profile-{uuid4().hex}"
    store = RunStore(root / "db.sqlite")
    with closing(docker_client()) as client:
        image = resolve_trusted_image(client)
        with SandboxExecutor(client, store, root / "staging") as executor:
            executor.startup_cleanup(image_id=image.id)
            try:
                yield executor, image.id, store, root / "inputs"
            finally:
                if executor.admission_open and not store.list_unfinished_runs():
                    shutil.rmtree(root)


@pytest.mark.parametrize(
    ("dataset", "row_count", "columns"),
    [
        (
            "retail_orders", 20_120,
            [
                ("ingest_seq", "integer", False),
                ("order_id", "text", False),
                ("order_date", "date", False),
                ("category", "text", True),
                ("region", "text", True),
                ("amount_cny", "decimal", True),
                ("is_refunded", "integer", False),
            ],
        ),
        (
            "nav_daily", 1_563,
            [
                ("date", "date", False),
                ("asset_id", "text", False),
                ("company_id", "text", False),
                ("nav", "decimal", False),
                ("benchmark_id", "text", False),
                ("benchmark_close", "decimal", False),
                ("risk_free_daily", "decimal", False),
            ],
        ),
        (
            "corp_financials", 80,
            [
                ("company_id", "text", False),
                ("quarter", "text", False),
                ("period_end", "date", False),
                ("published_at", "date", False),
                ("sector", "text", False),
                ("currency", "text", False),
                ("revenue_cny", "integer", False),
                ("net_income_cny", "integer", False),
                ("assets_cny", "integer", False),
                ("liabilities_cny", "integer", False),
                ("equity_cny", "integer", False),
                ("operating_cash_flow_cny", "integer", False),
            ],
        ),
    ],
)
def test_live_docker_profiles_benchmark_csv(sandbox, dataset, row_count, columns):
    executor, image_id, store, inputs = sandbox
    record = ingest_csv(
        BENCHMARK_DATA / f"{dataset}.csv", store, inputs, session_id="benchmark", dataset_id=dataset,
    )
    result = run_profile_dataset(
        executor, store, image_id, session_id="benchmark",
        dataset_id=dataset, dataset_version=record.version,
    )
    assert result.container_triggered and not result.cache_hit
    assert result.run_id
    assert store.get_run(result.run_id)["status"] == "SUCCEEDED"
    assert result.profile.dataset_id == dataset
    assert result.profile.row_count == row_count
    assert len(result.profile.columns) == len(columns)
    assert [(col.id, col.label, col.kind, col.nullable) for col in result.profile.columns] == [
        (f"c{i:02d}", *column) for i, column in enumerate(columns, start=1)
    ]

    cached = run_profile_dataset(
        executor, store, image_id, session_id="benchmark",
        dataset_id=dataset, dataset_version=record.version,
    )
    assert cached.cache_hit and not cached.container_triggered
    assert cached.run_id is None
    assert cached.profile == result.profile


@pytest.mark.parametrize("wide_data_row", [False, True], ids=["wide-header", "wide-data-row"])
def test_live_docker_profile_column_limit_cleans_container_and_staging(sandbox, tmp_path, wide_data_row):
    executor, image_id, store, inputs = sandbox
    dataset_id = "wide_data_row" if wide_data_row else "wide_header"
    wide_csv = tmp_path / f"{dataset_id}.csv"
    csv_text = (
        "value\n" + ",".join(["1"] * 51) + "\n"
        if wide_data_row else ",".join(f"col_{i}" for i in range(51)) + "\n"
    )
    wide_csv.write_text(csv_text, encoding="utf-8")
    record = ingest_csv(wide_csv, store, inputs, session_id="profile_limit", dataset_id=dataset_id)

    with pytest.raises(ProfileExecutionError) as error:
        run_profile_dataset(executor, store, image_id, session_id="profile_limit", dataset_id=dataset_id)
    assert error.value.code == "RESOURCE_LIMIT"
    assert store.get_cached_profile(record.dataset.sha256) is None

    with closing(sqlite3.connect(store.path)) as connection:
        (status, error_code, container_id, staging_dir), = connection.execute(
            "SELECT status, error_code, container_id, staging_dir FROM runs WHERE session_id = ? AND dataset_id = ?",
            ("profile_limit", dataset_id),
        ).fetchall()
    assert (status, error_code) == ("FAILED", "RESOURCE_LIMIT")
    assert container_id
    with pytest.raises(NotFound):
        executor.client.containers.get(container_id)
    assert not executor.client.containers.list(
        all=True, filters={"label": f"{config.APP_LABEL_KEY}={config.APP_LABEL_VALUE}"}
    )
    assert not Path(staging_dir).exists()
    assert list(executor.staging_root.iterdir()) == []
