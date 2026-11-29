"""Live Route B gates for the rebuilt and re-locked sandbox image."""

import json
import shutil
import zipfile
from contextlib import closing
from unittest.mock import patch
from uuid import uuid4

import pytest
from docker.errors import NotFound
from test_docker_m2_formats import _write_xlsx

from agent_app import config
from agent_app.graph.m1_graph import run_m1_graph
from agent_app.planner.python_fixtures import ScriptedCodegenProvider
from agent_app.sandbox.executor import SandboxExecutor
from agent_app.sandbox.smoke import docker_client, resolve_trusted_image
from agent_app.schemas import BasisCard, Candidate, OutputSpec, PythonIntent, ResultField
from agent_app.storage.db import RunStore
from agent_app.storage.intake import ingest_csv, ingest_dataset


GOOD = Candidate(python="""\
import csv
import json

def run(in_dir, out_dir, context):
    with (in_dir / 'observations.csv').open(encoding='utf-8', newline='') as stream:
        values = [int(row['n']) for row in csv.DictReader(stream)]
    fields = {'total': {'value': sum(values), 'unit': 'count', 'row_count': len(values)}}
    result = {'output': {'kind': 'scalar', 'status': 'ok', 'fields': fields}}
    (out_dir / 'result.json').write_text(json.dumps(result), encoding='utf-8')
""")
BAD = Candidate(python="""\
import csv

def run(in_dir, out_dir, context):
    with (in_dir / 'observations.csv').open(encoding='utf-8', newline='') as stream:
        next(csv.DictReader(stream))['missing']
""")
SLOW = Candidate(python="""\
import time

def run(in_dir, out_dir, context):
    time.sleep(30)
""")


class PythonPlanner:
    def propose_plan(self, plan_in, *, retry_feedback=None, retry_index=0):
        return PythonIntent(
            route="python", goal="Sum the observed values in the approved script",
            outside_dsl_reason="custom_python_test", approval_id="live_approval",
            result=OutputSpec(
                kind="scalar", source="script", key_columns=[], order_by=[], chart=None,
                fields=[ResultField(field="total", source_field="n", type="integer", unit="count", nullable=False)],
            ),
            basis_card=BasisCard(filters=[], deduplication=None, alignment=None, denominator=None,
                                 annualization_k=None, warning_codes=[]),
            invariants=["non_negative"],
        )


@pytest.fixture(scope="module")
def sandbox():
    root = config.RUNTIME_ROOT / f"integration-route-b-{uuid4().hex}"
    store = RunStore(root / "db.sqlite")
    with closing(docker_client()) as client:
        image = resolve_trusted_image(client)
        with SandboxExecutor(client, store, root / "staging") as executor:
            executor.startup_cleanup(image_id=image.id)
            try:
                yield executor, store, image.id, root
            finally:
                if executor.admission_open and not store.list_unfinished_runs():
                    shutil.rmtree(root)


@pytest.mark.parametrize("initial,heals,expected_heals,expected_error,expected_runs", [
    pytest.param(GOOD, [], 0, None, 1, id="happy"),
    pytest.param(BAD, [GOOD], 1, None, 2, id="heal"),
    pytest.param(BAD, [BAD, GOOD], 1, "COLUMN_MISMATCH", 2, id="duplicate"),
    pytest.param(SLOW, [GOOD], 0, "TIMEOUT", 1, id="timeout"),
])
def test_live_python_route(sandbox, initial, heals, expected_heals, expected_error, expected_runs):
    executor, store, image_id, root = sandbox
    session = f"session_{uuid4().hex}"
    source = root / "observations.csv"
    source.write_bytes(b"n\n2\n5\n")
    record = ingest_csv(source, store, root / "inputs", session_id=session, dataset_id="observations")
    provider = ScriptedCodegenProvider(initial, heals)
    calls = []
    run_container = executor.run_container

    def capture(ticket, **kwargs):
        if ticket["mode"] != "python_run":
            return run_container(ticket, **kwargs)
        if expected_error == "TIMEOUT":
            kwargs["timeout"] = 2.0
        result = run_container(ticket, **kwargs)
        calls.append((kwargs["attempt"], result))
        return result

    with patch.object(executor, "run_container", side_effect=capture):
        outcome = run_m1_graph(
            executor=executor, store=store, image_id=image_id, planner=PythonPlanner(), codegen=provider,
            session_id=session, question="Run the approved custom calculation", dataset_records=[record],
            inputs_root=root / "inputs", published_root=root / "published", logs_root=root / "logs",
            authorized_python_approvals=frozenset({"live_approval"}),
        )

    assert outcome.heal_count == len(provider.heal_calls) == expected_heals
    assert outcome.python_run_count == len(calls) == expected_runs and outcome.dsl_run_count == 0
    assert [attempt for attempt, _ in calls] == list(range(1, expected_runs + 1))
    ids = {result.container_id for _, result in calls}
    assert None not in ids and len(ids) == expected_runs
    for container_id in ids:
        with pytest.raises(NotFound):
            executor.client.containers.get(container_id)
    assert not executor.client.containers.list(
        all=True, filters={"label": f"{config.APP_LABEL_KEY}={config.APP_LABEL_VALUE}"},
    )
    assert not list(executor.staging_root.iterdir())

    row = store.get_run(outcome.run_id)
    assert (row["attempt"], row["container_id"]) == (expected_runs, calls[-1][1].container_id)
    assert row["error_code"] == expected_error
    if expected_error is None:
        assert outcome.status == "completed", outcome.failure
        assert row["status"] == "SUCCEEDED"
        assert outcome.bundle.published.verification_level == "sandbox_audited"
        basis = next(block for block in outcome.answer.blocks if block.claim_id == "basis")
        assert "公式与数值未经独立复算" in basis.text
        replay = json.loads((outcome.bundle.published_dir / "replay.json").read_bytes())
        assert replay["scalar_fields"]["total"]["value"] == 7
        assert [entry["status"] for entry in replay["attempts"]] == ["failed"] * expected_heals + ["succeeded"]
        assert {artifact["name"] for artifact in store.list_artifacts(outcome.run_id)} == {
            "manifest.json", "replay.json",
        }
    else:
        assert outcome.status == "failed" and outcome.failure.code == expected_error
        assert row["status"] == "FAILED" and not store.list_artifacts(outcome.run_id)
        if expected_error == "COLUMN_MISMATCH":
            assert [entry["error_fingerprint"] for entry in outcome.attempts] == [outcome.failure.digest] * 2
        else:
            assert calls[0][1].error_code == "TIMEOUT"


def test_live_python_audits_excel_row_keys_inside_sandbox(sandbox, monkeypatch):
    executor, store, image_id, root = sandbox
    source = root / "securities.xlsx"
    _write_xlsx(source)

    def forbid_zip(*args, **kwargs):
        pytest.fail("The host opened the Excel ZIP")

    monkeypatch.setattr(zipfile, "ZipFile", forbid_zip)
    session = f"session_{uuid4().hex}"
    record = ingest_dataset(source, store, root / "inputs", session_id=session, dataset_id="securities", sheet="交易")

    class ExcelPlanner(PythonPlanner):
        def propose_plan(self, plan_in, **kwargs):
            plan = super().propose_plan(plan_in, **kwargs)
            plan.result = OutputSpec(
                kind="table", source="script", key_columns=["category"], order_by=[], chart=None,
                fields=[ResultField(field="category", source_field="c01", type="string", unit=None, nullable=False)],
            )
            plan.invariants = ["row_keys_in_source"]
            return plan

    candidate = Candidate(python="""\
import json

def run(in_dir, out_dir, context):
    output = {'kind': 'table', 'status': 'ok', 'total_rows': 1, 'truncated': False}
    table = {'columns': {'category': {'type': 'string'}}, 'key_columns': ['category'],
             'units': {}, 'total_rows': 1, 'truncated': False, 'rows': [{'category': '股票'}]}
    (out_dir / 'result.json').write_text(json.dumps({'output': output}), encoding='utf-8')
    (out_dir / 'table.json').write_text(json.dumps(table), encoding='utf-8')
""")
    audits = []
    run_container = executor.run_container

    def capture(ticket, **kwargs):
        result = run_container(ticket, **kwargs)
        if ticket["mode"] == "audit_source":
            assert ticket["action"] == "row_keys"
            assert set(kwargs["inputs"]) == {"dataset.xlsx"}
            audits.append(result)
        return result

    monkeypatch.setattr(executor, "run_container", capture)
    outcome = run_m1_graph(
        executor=executor, store=store, image_id=image_id, planner=ExcelPlanner(),
        codegen=ScriptedCodegenProvider(candidate, []), session_id=session,
        question="Verify the category from the workbook", dataset_records=[record],
        inputs_root=root / "inputs", published_root=root / "published", logs_root=root / "logs",
        authorized_python_approvals=frozenset({"live_approval"}),
    )

    assert outcome.status == "completed", outcome.failure
    assert outcome.python_run_count == 1
    audit, = audits
    assert audit.run_id != outcome.run_id and audit.container_id
    assert store.get_run(audit.run_id)["status"] == "SUCCEEDED"
    assert audit.outputs["result.json"].json_value == {"header_matched": True, "matched_indices": [0]}
    with pytest.raises(NotFound):
        executor.client.containers.get(audit.container_id)
