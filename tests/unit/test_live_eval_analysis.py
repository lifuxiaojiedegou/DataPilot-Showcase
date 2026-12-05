import json
from hashlib import sha256
from pathlib import Path

import httpx
import pytest


def test_same_classifier_measures_repairs_and_repeats_in_both_feedback_arms(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    from analyze_live_eval import analyze_round

    grade = {"first_pass_attempt": 1, "level": "L4", "task_id": "L4-01"}
    report = {"summary": {"pass_at_1": {"passed": 1, "rate": 1}, "latency_and_cost": {}}, "runs": [grade]}
    task_dir = tmp_path / "tasks" / "L4-01"
    task_dir.mkdir(parents=True)
    (tmp_path / "report.json").write_text(json.dumps(report))
    decision = {"status": "refused", "reason_code": "unsupported_forecast"}
    complete = {"route": "decision", "decision": decision, "detail_ids": []}
    invalid = {**complete, "unrecognized_key": "untrusted"}
    rows = [
        {"retry_index": i, "proposal_text": json.dumps(plan), "finish_reason": "stop",
         "error_code": error, "usage": usage, "retry_feedback": feedback}
        for i, (plan, error, usage, feedback) in enumerate([
            (invalid, "SCHEMA_INVALID", {}, None),
            (invalid, "SCHEMA_INVALID", {"prompt_cache_hit_tokens": 0, "prompt_cache_miss_tokens": 100}, "generic"),
            (complete, None, {"prompt_cache_hit_tokens": 50, "prompt_cache_miss_tokens": 50}, "generic"),
        ])
    ]
    for mode in ("legacy", "field"):
        manifest = {"status": "complete", "mode": "live", "round": 1, "feedback_mode": mode}
        if mode == "field":
            rows[1]["retry_feedback"] = rows[2]["retry_feedback"] = "detailed"
        calls = [*rows[:1], {**rows[1], "proposal_text": None, "usage": None, "error_code": "TRANSPORT_RETRY"}, *rows[1:]]
        (task_dir / "attempts.json").write_text(json.dumps(calls))
        manifest["report_sha256"] = sha256((tmp_path / "report.json").read_bytes()).hexdigest()
        manifest["tasks"] = {"L4-01": {"attempts_sha256": sha256((task_dir / "attempts.json").read_bytes()).hexdigest()}}
        (tmp_path / "manifest.json").write_text(json.dumps(manifest))
        metrics = analyze_round(tmp_path)
        assert metrics["same_schema_error_on_next_proposal"] == {"comparable_pairs": 2, "repeated": 1}
        assert metrics["tasks_with_field_error"] == {
            "tasks": 1, "with_next_observed": 1, "next_schema_valid": 0, "ultimately_passed": 1,
        }
        assert metrics["cache"]["initial"]["hit_fraction"] is None
        assert metrics["cache"]["retry"]["hit_fraction"] == 0.25
    (task_dir / "attempts.json").write_text("[]")
    with pytest.raises(ValueError, match="checksum"):
        analyze_round(tmp_path)


def test_archive_records_raw_truncation_and_withholds_a_credential_echo(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    from live_eval_m3 import Attempts, RecordingClient
    from agent_app.llm.client import OpenAICompatibleClient
    from agent_app.llm.config import LlmSettings

    settings = LlmSettings(enabled=True, api_key="synthetic-eval-key")
    replies = iter([('{"route":', "length"), (json.dumps({"echo": settings.api_key}), "stop")])

    def reply(request):
        text, stop = next(replies)
        return httpx.Response(200, json={
            "choices": [{"message": {"content": text}, "finish_reason": stop}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 2, "prompt_cache_hit_tokens": 0,
                      "prompt_cache_miss_tokens": 10},
        })

    path = tmp_path / "attempts.json"
    with OpenAICompatibleClient(settings, transport=httpx.MockTransport(reply)) as client:
        recording = RecordingClient(client, Attempts(path), settings.api_key)
        for index in (0, 1):
            messages = [{"role": "system", "content": "plan"}, {"role": "user", "content": json.dumps({"retry_index": index})}]
            recording.chat(messages, model=settings.model, max_tokens=100, json_mode=True)
    raw = path.read_text(encoding="utf-8")
    first, second = json.loads(raw)
    assert (first["proposal_text"], first["finish_reason"]) == ('{"route":', "length")
    assert first["usage"]["prompt_cache_hit_tokens"] == 0
    assert second["proposal_text"] is None and second["response_state"] == "redacted"
    assert settings.api_key not in raw
