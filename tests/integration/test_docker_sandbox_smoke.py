import shutil
from contextlib import closing
from uuid import uuid4

import pytest

from agent_app import config
from agent_app.sandbox.executor import SandboxExecutor
from agent_app.sandbox.smoke import SMOKE_GATES, docker_client, resolve_trusted_image
from agent_app.storage.db import RunStore


@pytest.fixture(scope="module")
def sandbox():
    root = config.RUNTIME_ROOT / f"integration-{uuid4().hex}"
    with closing(docker_client()) as client:
        image = resolve_trusted_image(client)
        with SandboxExecutor(client, RunStore(root / "db.sqlite"), root / "staging") as executor:
            executor.startup_cleanup(image_id=image.id)
            try:
                yield executor, image.id
            finally:
                if executor.admission_open and not executor.store.list_unfinished_runs():
                    shutil.rmtree(root)


@pytest.mark.parametrize("gate", SMOKE_GATES.values(), ids=SMOKE_GATES.keys())
def test_live_docker_sandbox_gate(sandbox, gate):
    executor, image_id = sandbox
    print(gate(executor, image_id))
