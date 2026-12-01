import shutil
import sqlite3
import zipfile
from contextlib import closing
from pathlib import Path
from uuid import uuid4

import pytest
from docker.errors import NotFound

from agent_app import config
from agent_app.dsl.validator import validate_plan
from agent_app.sandbox.dsl_runner import run_dsl_plan
from agent_app.sandbox.executor import SandboxExecutor
from agent_app.sandbox.profile_runner import ProfileExecutionError, run_profile_dataset
from agent_app.sandbox.smoke import docker_client, resolve_trusted_image
from agent_app.schemas import Context, PlanOut
from agent_app.storage.db import RunStore
from agent_app.storage.intake import ingest_dataset
from agent_app.verify.verifier import verify_and_publish


SESSION_ID = "m2_formats"
SHEET_NS = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
OFFICE_REL_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
PACKAGE_REL_NS = "http://schemas.openxmlformats.org/package/2006/relationships"


@pytest.fixture(scope="module")
def sandbox():
    root = config.RUNTIME_ROOT / f"integration-m2-formats-{uuid4().hex}"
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


def _write_xlsx(path, *, oversized=False):
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(
            "[Content_Types].xml",
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            '<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
            '<Override PartName="/xl/worksheets/sheet1.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
            '</Types>',
        )
        archive.writestr(
            "_rels/.rels",
            f'<Relationships xmlns="{PACKAGE_REL_NS}"><Relationship Id="rId1" '
            f'Type="{OFFICE_REL_NS}/officeDocument" Target="xl/workbook.xml"/></Relationships>',
        )
        archive.writestr(
            "xl/workbook.xml",
            f'<workbook xmlns="{SHEET_NS}" xmlns:r="{OFFICE_REL_NS}">'
            '<sheets><sheet name="交易" sheetId="1" r:id="rId1"/></sheets></workbook>',
        )
        archive.writestr(
            "xl/_rels/workbook.xml.rels",
            f'<Relationships xmlns="{PACKAGE_REL_NS}"><Relationship Id="rId1" '
            f'Type="{OFFICE_REL_NS}/worksheet" Target="worksheets/sheet1.xml"/></Relationships>',
        )
        with archive.open("xl/worksheets/sheet1.xml", "w") as sheet:
            sheet.write(f'<worksheet xmlns="{SHEET_NS}"><sheetData>'.encode())
            sheet.write(
                '<row><c t="inlineStr"><is><t>类别</t></is></c>'
                '<c t="inlineStr"><is><t>金额</t></is></c></row>'
                '<row><c t="inlineStr"><is><t>股票</t></is></c><c><f>10+20</f><v>30</v></c></row>'
                '<row><c t="inlineStr"><is><t>债券</t></is></c><c><f>10+20</f></c></row>'
                .encode("utf-8"),
            )
            if oversized:
                for _ in range(49 * 16):
                    sheet.write(b" " * (64 * 1024))
            sheet.write(b"</sheetData></worksheet>")


def _ingest(sandbox, path, **options):
    _, _, store, root = sandbox
    return ingest_dataset(path, store, root / "inputs", session_id=SESSION_ID, **options)


def _profile(sandbox, record):
    executor, image_id, store, root = sandbox
    return run_profile_dataset(
        executor, store, image_id, session_id=SESSION_ID, dataset_id=record.dataset_id,
        dataset_version=record.version, inputs_root=root / "inputs",
    )


def _aggregate(sandbox, record, profile):
    executor, image_id, store, root = sandbox
    ctx = Context(
        run_id=f"run_{uuid4().hex}", datasets=[record.dataset], policy_id="m1",
        remaining_ms=30_000, plan_retry_count=0, heal_count=0,
    )
    plan = PlanOut.model_validate({
        "route": "dsl", "boundary": None,
        "steps": [{
            "id": "s1", "op": "aggregate", "inputs": [record.dataset_id], "columns": [],
            "options": {"group_by": [], "aggregations": [
                {"output": "total", "reducer": "sum", "column": "c02",
                 "count_mode": None, "filters": [], "quantile": None},
                {"output": "valid_count", "reducer": "count", "column": "c02",
                 "count_mode": "non_null", "filters": [], "quantile": None},
            ]},
        }],
        "result": {
            "kind": "scalar", "source": "s1", "key_columns": [], "order_by": [], "chart": None,
            "fields": [
                {"field": "total", "source_field": "total", "type": "decimal", "unit": None, "nullable": True},
                {"field": "valid_count", "source_field": "valid_count", "type": "integer",
                 "unit": None, "nullable": False},
            ],
        },
    })
    profiles = {record.dataset_id: profile}
    validated = validate_plan(plan, ctx=ctx, profiles=profiles)
    outcome = run_dsl_plan(
        executor, store, image_id, session_id=SESSION_ID, ctx=ctx, validated=validated,
        profiles=profiles, inputs_root=root / "inputs",
    )
    return verify_and_publish(
        outcome, validated=validated, dataset_records=[record], published_root=root / "published", store=store,
    )


def test_live_docker_xlsx_uncached_formula_remains_null(sandbox, tmp_path):
    path = tmp_path / "formulas.xlsx"
    _write_xlsx(path)
    record = _ingest(sandbox, path, sheet="交易")

    profiled = _profile(sandbox, record)
    profile = profiled.profile
    assert profiled.container_triggered
    assert profile.row_count == 2
    assert profile.issue_codes == ["excel_formula_cache_missing"]
    assert [(col.label, col.kind, col.nullable, col.null_count, col.parse_errors) for col in profile.columns] == [
        ("类别", "text", False, 0, 0), ("金额", "integer", True, 1, 1),
    ]
    bundle = _aggregate(sandbox, record, profile)
    assert bundle.scalar_fields["valid_count"]["value"] == 1
    assert bundle.scalar_fields["total"]["value"] == "30"
    total = next(metric for metric in bundle.manifest.metrics if metric.metric_id == "total")
    assert total.row_count == 1


def test_live_docker_xlsx_uncompressed_limit_cleans_container_and_staging(sandbox, tmp_path):
    executor, _, store, _ = sandbox
    path = tmp_path / "oversized.xlsx"
    _write_xlsx(path, oversized=True)
    record = _ingest(sandbox, path)

    with pytest.raises(ProfileExecutionError) as error:
        _profile(sandbox, record)
    assert error.value.container_triggered
    assert error.value.code == "RESOURCE_LIMIT"
    assert error.value.hint == "Excel uncompressed size exceeds 48 MiB"
    assert store.get_cached_profile(record.sha256, parser_profile_id=record.parser_profile_id) is None

    with closing(sqlite3.connect(store.path)) as connection:
        status, code, container_id, staging_dir = connection.execute(
            "SELECT status, error_code, container_id, staging_dir FROM runs WHERE session_id = ? AND dataset_id = ?",
            (SESSION_ID, record.dataset_id),
        ).fetchone()
    assert (status, code) == ("FAILED", "RESOURCE_LIMIT")
    assert container_id
    with pytest.raises(NotFound):
        executor.client.containers.get(container_id)
    assert not Path(staging_dir).exists()
    assert not list(executor.staging_root.iterdir())


def test_live_docker_gb18030_matches_utf8_and_rejects_corruption(sandbox, tmp_path):
    path = tmp_path / "data.csv"
    content = "类别,金额\n股票,10.25\n债券,20.75\n"
    path.write_bytes(content.encode("utf-8"))
    control_record = _ingest(sandbox, path, dataset_id="data")
    control = _profile(sandbox, control_record).profile
    expected_fields = _aggregate(sandbox, control_record, control).scalar_fields
    path.write_bytes(content.encode("gb18030"))

    for parser in ("csv_auto_v1", "csv_gb18030_v1"):
        record = _ingest(sandbox, path, dataset_id="data", parser_profile_id=parser)
        profiled = _profile(sandbox, record)
        assert profiled.container_triggered
        assert profiled.profile.model_dump(exclude={"profile_id"}) == control.model_dump(exclude={"profile_id"})
        assert _aggregate(sandbox, record, profiled.profile).scalar_fields == expected_fields

    corrupted = content.encode("gb18030") + b"\xff\n"
    path.write_bytes(corrupted)
    for parser in ("csv_auto_v1", "csv_gb18030_v1"):
        record = _ingest(sandbox, path, dataset_id="data", parser_profile_id=parser)
        with pytest.raises(ProfileExecutionError) as error:
            _profile(sandbox, record)
        assert error.value.container_triggered
        assert error.value.code == "INPUT_INVALID"
        assert error.value.python_import_ms is not None
        assert "encoding" in error.value.hint or "GB18030" in error.value.hint
        assert record.stored_path.read_bytes() == corrupted
