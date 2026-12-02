import json
from hashlib import sha256

import pytest

from agent_app.api.publications import run_detail
from agent_app.runtime_core.profile import PROFILE_VERSION
from agent_app.storage.db import RunStore


@pytest.fixture
def publication(tmp_path):
    store = RunStore(tmp_path / "runs.sqlite")
    store.init_db()

    def publish(*dataset_labels):
        datasets = []
        for index, labels in enumerate(dataset_labels, 1):
            dataset_id = f"dataset_{index}"
            entry = {
                "id": dataset_id, "version": 1, "sha256": str(index) * 64,
                "sheet": "Original Sheet", "parser_profile_id": "xlsx_ooxml_v1",
            }
            datasets.append(entry)
            if labels is not None:
                profile = {
                    "profile_id": "cached_profile", "row_count": 1, "issue_codes": [],
                    "dataset_id": "cached_dataset",
                    "columns": [
                        {"id": f"c{number:02d}", "label": label, "kind": "text", "nullable": False,
                         "null_count": 0, "parse_errors": 0, "dataset_id": "cached_dataset"}
                        for number, label in enumerate(labels, 1)
                    ],
                }
                store.put_cached_profile(
                    entry["sha256"], json.dumps(profile), sheet=entry["sheet"],
                    parser_profile_id=entry["parser_profile_id"], profile_version=PROFILE_VERSION,
                )

        replay = {
            "run_id": "published_run", "schema_version": "rfc_0_2",
            "dataset_hashes": [entry["sha256"] for entry in datasets],
            "plan_sha256": "a" * 64, "datasets": datasets,
        }
        manifest = {
            **{key: replay[key] for key in ("run_id", "schema_version", "dataset_hashes", "plan_sha256")},
            "engine_digest": "b" * 64, "verification_level": "verified_dsl", "boundary": None,
            "metrics": [], "tables": [], "charts": [], "warnings": [],
            "basis_card": {
                "filters": [], "deduplication": None, "alignment": None,
                "denominator": None, "annualization_k": None, "warning_codes": [],
            },
        }
        store.create_run("published_run", session_id="session", route="dsl")
        store.attach_publication("published_run", tmp_path)
        artifacts = []
        for name, payload in (("manifest.json", manifest), ("replay.json", replay)):
            path = tmp_path / name
            content = json.dumps(payload).encode("utf-8")
            path.write_bytes(content)
            artifacts.append((name, sha256(content).hexdigest(), len(content), path))
        store.publish_run_artifacts("published_run", artifacts)
        return store.get_run_for_session("published_run", "session")

    return store, publish


@pytest.mark.parametrize(
    ("profiles", "expected"),
    [
        ((["Store", "  "],), {"dataset_1.c01": "Store", "c01": "Store"}),
        ((["Store", "Amount"], ["Region", "Amount"]), {
            "dataset_1.c01": "Store", "dataset_2.c01": "Region",
            "dataset_1.c02": "Amount", "dataset_2.c02": "Amount", "c02": "Amount",
        }),
        ((None,), {}),
    ],
    ids=["single-dataset", "conflicting-and-matching-labels", "missing-profile"],
)
def test_run_detail_resolves_column_labels(publication, profiles, expected):
    store, publish = publication
    assert run_detail(store, publish(*profiles), None)["column_labels"] == expected


@pytest.mark.parametrize("parent_exists", [True, False])
def test_row_followup_uses_column_labels_from_parent_replay(publication, parent_exists):
    store, publish = publication
    if parent_exists:
        publish(["Store"])
    store.create_run(
        "followup", session_id="session", parent_run_id="published_run", outcome_kind="row_followup",
    )
    followup = store.get_run_for_session("followup", "session")
    detail = run_detail(store, followup, None)
    assert detail["replay_summary"] is None
    assert detail["column_labels"] == ({"dataset_1.c01": "Store", "c01": "Store"} if parent_exists else {})
