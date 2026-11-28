"""Local MVP command line."""

import argparse
import sys
from contextlib import closing

from agent_app import config
from agent_app.sandbox.executor import SandboxExecutor
from agent_app.sandbox.smoke import SMOKE_GATES, docker_client, resolve_trusted_image
from agent_app.storage.db import RunStore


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


def main() -> int:
    parser = argparse.ArgumentParser(prog="agent_app")
    parser.add_argument("command", choices=["smoke"])
    parser.parse_args()
    return smoke()


if __name__ == "__main__":
    raise SystemExit(main())
