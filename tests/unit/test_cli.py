import io
import json
import sys
from unittest.mock import MagicMock, Mock

from agent_app import cli
from agent_app.runtime_core.profile import profile_csv_path
from agent_app.sandbox.profile_runner import ProfileRunResult
from agent_app.schemas import ProfileOut
from agent_app.storage.db import RunStore


def test_profile_cli_writes_emoji_header_as_utf8(tmp_path, monkeypatch):
    label = "sales \U0001f4c8"
    source = tmp_path / "sales.csv"
    source.write_text(f"{label}\n42\n", encoding="utf-8")
    profile = ProfileOut.model_validate(
        profile_csv_path(source, dataset_id="sales", profile_id="prof_cli"),
    )
    RunStore(tmp_path / "db.sqlite").init_db()
    monkeypatch.setattr(cli.config, "RUNTIME_ROOT", tmp_path)
    monkeypatch.setattr(cli, "docker_client", Mock())
    monkeypatch.setattr(cli, "resolve_trusted_image", Mock())
    monkeypatch.setattr(cli, "SandboxExecutor", MagicMock())
    monkeypatch.setattr(cli, "run_profile_dataset", Mock(return_value=ProfileRunResult(
        profile=profile, cache_hit=False, run_id="run", container_triggered=True, elapsed_ms=0,
    )))
    monkeypatch.setattr(sys, "argv", ["agent_app", "profile", str(source)])

    with (
        io.TextIOWrapper(io.BytesIO(), encoding="gbk") as stdout,
        io.TextIOWrapper(io.BytesIO(), encoding="gbk") as stderr,
        monkeypatch.context() as streams,
    ):
        streams.setattr(sys, "stdout", stdout)
        streams.setattr(sys, "stderr", stderr)
        assert cli.main() == 0
        stdout.flush()
        output = stdout.buffer.getvalue()

    assert label.encode("utf-8") in output
    assert json.loads(output.decode("utf-8"))["profile"]["columns"][0]["label"] == label
