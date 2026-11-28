"""Local MVP command line."""

import argparse
import json
import sys
from contextlib import closing
from pathlib import Path

from agent_app import config
from agent_app.sandbox.executor import SandboxExecutor
from agent_app.sandbox.profile_runner import ProfileExecutionError, run_profile_dataset
from agent_app.sandbox.smoke import SMOKE_GATES, docker_client, resolve_trusted_image
from agent_app.storage.db import RunStore
from agent_app.storage.intake import IntakeError, ingest_csv


def smoke() -> int:
    root = config.RUNTIME_ROOT
    try:
        with closing(docker_client()) as client:
            image = resolve_trusted_image(client)
            print(f"IMAGE {image.id}", flush=True)
            for name in ("inputs", "published"):
                (root / name).mkdir(parents=True, exist_ok=True)
            with SandboxExecutor(client, RunStore(root / "db.sqlite"), root / "staging") as executor:
                executor.startup_cleanup(image_id=image.id)
                failed = False
                for name, gate in SMOKE_GATES.items():
                    if not executor.admission_open:
                        print(f"FAIL {name} | Admission closed by previous failure", file=sys.stderr, flush=True)
                        return 1
                    try:
                        print(f"PASS {name} | {gate(executor, image.id)}", flush=True)
                    except Exception as exc:
                        print(f"FAIL {name} | {exc}", file=sys.stderr, flush=True)
                        failed = True
                return int(failed)
    except Exception as exc:
        print(f"FAIL smoke setup | INFRA_ERROR | {exc}", file=sys.stderr, flush=True)
        return 1


def profile(csv_path: Path, session_id: str) -> int:
    root = config.RUNTIME_ROOT
    store = RunStore(root / "db.sqlite")
    try:
        with closing(docker_client()) as client:
            image = resolve_trusted_image(client)
            with SandboxExecutor(client, store, root / "staging") as executor:
                executor.startup_cleanup(image_id=image.id)
                record = ingest_csv(csv_path, store, root / "inputs", session_id=session_id)
                result = run_profile_dataset(
                    executor, store, image.id, session_id=session_id,
                    dataset_id=record.dataset_id, dataset_version=record.version,
                )
        print(json.dumps({
            "dataset_id": record.dataset_id,
            "sha256": record.sha256,
            "cache_hit": result.cache_hit,
            "container_triggered": result.container_triggered,
            "profile": result.profile.model_dump(mode="json"),
        }, ensure_ascii=False))
        return 0
    except (IntakeError, ProfileExecutionError) as exc:
        print(f"FAIL profile | {exc.code} | {exc}", file=sys.stderr)
    except Exception as exc:
        print(f"FAIL profile | INFRA_ERROR | {exc}", file=sys.stderr)
    return 1


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(prog="agent_app")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("smoke")
    profile_parser = commands.add_parser("profile")
    profile_parser.add_argument("csv_path", type=Path)
    profile_parser.add_argument("--session-id", default="local")
    args = parser.parse_args()
    if args.command == "smoke":
        return smoke()
    return profile(args.csv_path, args.session_id)


if __name__ == "__main__":
    raise SystemExit(main())
