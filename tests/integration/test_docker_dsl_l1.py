import json
import shutil
import struct
from contextlib import closing
from decimal import Decimal
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

import pytest
from docker.errors import NotFound

from agent_app import config
from agent_app.planner.fixtures import L1FixturePlanner
from agent_app.planner.service import plan_with_retries
from agent_app.sandbox.dsl_runner import run_dsl_plan
from agent_app.sandbox.executor import SandboxExecutor
from agent_app.sandbox.profile_runner import run_profile_dataset
from agent_app.sandbox.smoke import docker_client, resolve_trusted_image
from agent_app.schemas import Context, PlanIn
from agent_app.storage.db import RunStore
from agent_app.storage.intake import ingest_csv
from agent_app.synthesize.templates import synthesize_answer
from agent_app.verify.verifier import verify_and_publish


BENCHMARK = Path(__file__).resolve().parents[2] / "benchmark"


@pytest.fixture(scope="module")
def sandbox():
    root = config.RUNTIME_ROOT / f"integration-dsl-{uuid4().hex}"
    store = RunStore(root / "db.sqlite")
    with closing(docker_client()) as client:
        image = resolve_trusted_image(client)
        with SandboxExecutor(client, store, root / "staging") as executor:
            executor.startup_cleanup(image_id=image.id)
            try:
                yield executor, image.id, store, root
            finally:
                if executor.admission_open and not store.list_unfinished_runs():
                    shutil.rmtree(root)


@pytest.fixture(scope="module")
def benchmark():
    tasks = json.loads((BENCHMARK / "tasks.json").read_text(encoding="utf-8"))["tasks"]
    answers = json.loads((BENCHMARK / "ground_truth.json").read_text(encoding="utf-8"))["answers"]
    return {task["id"]: task for task in tasks}, answers


@pytest.mark.parametrize("task_id", [f"L1-{index:02d}" for index in range(1, 7)])
def test_live_docker_dsl_l1(sandbox, benchmark, task_id):
    executor, image_id, store, root = sandbox
    tasks, answers = benchmark
    task, expected = tasks[task_id], answers[task_id]
    session_id = task_id.lower()
    filename, = task["datasets"]
    record = ingest_csv(
        BENCHMARK / "data" / filename, store, root / "inputs",
        session_id=session_id, dataset_id=Path(filename).stem,
    )
    profile = run_profile_dataset(
        executor, store, image_id, session_id=session_id,
        dataset_id=record.dataset_id, dataset_version=record.version,
    ).profile
    profiles = {record.dataset_id: profile}
    ctx = Context(
        run_id=f"run_{uuid4().hex}", datasets=[record.dataset], policy_id="m1",
        remaining_ms=60_000, plan_retry_count=0, heal_count=0,
    )
    plan_in = PlanIn(ctx=ctx, question=task["question"], available_columns=profile.columns, catalog_id="m1")
    planner = L1FixturePlanner(fault_task_ids={"L1-01"})
    with patch.object(executor, "run_container", wraps=executor.run_container) as run_container:
        planning = plan_with_retries(planner, plan_in, profiles=profiles)
        assert planning.plan_retry_count == (1 if task_id == "L1-01" else 0)
        run_container.assert_not_called()
        outcome = run_dsl_plan(
            executor, store, image_id, session_id=session_id, ctx=ctx,
            validated=planning.validated, profiles=profiles, inputs_root=root / "inputs",
        )
        assert run_container.call_count == 1
        assert run_container.call_args.args[0]["mode"] == "dsl_run"

    bundle = verify_and_publish(
        outcome, validated=planning.validated, dataset_records=[record],
        published_root=root / "published", store=store,
    )
    answer = synthesize_answer(bundle)
    assert bundle.run_id == ctx.run_id and ctx.heal_count == 0
    assert answer.status == "completed"
    assert answer.published.verification_level == bundle.manifest.verification_level == "verified_dsl"
    assert bundle.manifest.engine_digest == image_id.removeprefix("sha256:")
    assert bundle.manifest.dataset_hashes == [record.sha256]
    assert bundle.output_kind == expected["kind"]

    artifacts = {"manifest.json", "replay.json"}
    if bundle.output_kind == "scalar":
        assert bundle.scalar_fields.keys() == expected["fields"].keys()
        for field, expected_entry in expected["fields"].items():
            actual = bundle.scalar_fields[field]
            assert actual["unit"] == expected_entry["unit"]
            if field == "average_amount_cny":
                assert type(actual["value"]) is float
                assert actual["value"] == pytest.approx(expected_entry["value"], abs=1e-4, rel=0)
            else:
                assert type(actual["value"]) is int
                assert actual["value"] == expected_entry["value"]
    elif bundle.output_kind == "table":
        artifacts.add("table.json")
        table = bundle.table_data
        assert table["columns"] == expected["columns"]
        assert table["key_columns"] == expected["key_columns"]
        assert not table["truncated"] and table["total_rows"] == len(expected["rows"])
        for actual, reference in zip(table["rows"], expected["rows"], strict=True):
            assert actual.keys() == reference.keys()
            for field, value in reference.items():
                assert type(actual[field]) is type(value)
                if expected["columns"][field]["type"] == "decimal":
                    assert Decimal(actual[field]) == Decimal(value)
                    if field == "nav":
                        assert Decimal(actual[field]).as_tuple().exponent == -6
                else:
                    assert actual[field] == value
    else:
        artifacts.update({"chart.png", "plot-data.json"})
        assert {key: bundle.chart_data[key] for key in expected["chart"]} == expected["chart"]
        image_bytes = (bundle.published_dir / "chart.png").read_bytes()
        assert image_bytes.startswith(b"\x89PNG\r\n\x1a\n")
        width, height = struct.unpack_from(">II", image_bytes, 16)
        assert 0 < width * height <= config.PNG_MAX_PIXELS
        assert not bundle.manifest.warnings

    registered = store.list_artifacts(bundle.run_id)
    assert {row["name"] for row in registered} == artifacts
    assert {path.name for path in bundle.published_dir.iterdir()} == artifacts
    for row in registered:
        path = Path(row["path"])
        assert path == bundle.published_dir / row["name"]
        data = path.read_bytes()
        assert (sha256(data).hexdigest(), len(data)) == (row["sha256"], row["size_bytes"])

    run = store.get_run(bundle.run_id)
    assert run["status"] == "SUCCEEDED" and run["attempt"] == 1 and run["container_id"]
    with pytest.raises(NotFound):
        executor.client.containers.get(run["container_id"])
    assert not executor.client.containers.list(
        all=True, filters={"label": f"{config.APP_LABEL_KEY}={config.APP_LABEL_VALUE}"},
    )
    assert not list(executor.staging_root.iterdir())
