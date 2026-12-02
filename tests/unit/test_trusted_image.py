import json
from unittest.mock import Mock

import pytest
from docker.errors import ImageNotFound

from agent_app import config
from agent_app.sandbox.executor import SandboxInfraError
from agent_app.sandbox.smoke import resolve_trusted_image


@pytest.mark.parametrize("lock_data", [{"image_id": ""}, {}], ids=["empty", "missing"])
def test_trusted_image_requires_image_id(tmp_path, lock_data):
    lock = tmp_path / "image-lock.json"
    lock.write_text(json.dumps(lock_data), encoding="utf-8")
    client = Mock()

    with pytest.raises(SandboxInfraError, match="Sandbox image digest does not match") as error:
        resolve_trusted_image(client, lock_path=lock)

    assert error.value.code == "INFRA_ERROR"
    assert client.mock_calls == []


@pytest.mark.parametrize("tag_missing", [False, True], ids=["retagged", "tag-missing"])
def test_trusted_image_lock_mismatch_is_infra_error(tmp_path, tag_missing):
    image_id = "sha256:" + "a" * 64
    lock = tmp_path / "image-lock.json"
    lock.write_text(
        json.dumps({"image": config.SANDBOX_IMAGE, "image_id": image_id}),
        encoding="utf-8",
    )
    client = Mock()

    def get_image(target):
        if target == image_id:
            return Mock(id=image_id)
        assert target == config.SANDBOX_IMAGE
        if tag_missing:
            raise ImageNotFound(target)
        return Mock(id="sha256:" + "b" * 64)

    client.images.get.side_effect = get_image
    with pytest.raises(
        SandboxInfraError, match=r"^Sandbox image digest does not match docker/sandbox/image-lock\.json$",
    ) as error:
        resolve_trusted_image(client, lock_path=lock)

    assert error.value.code == "INFRA_ERROR"
    client.images.get.assert_any_call(image_id)
    client.images.get.assert_any_call(config.SANDBOX_IMAGE)


def test_trusted_image_accepts_utf8_bom_lock_file(tmp_path):
    image_id = "sha256:" + "b" * 64
    lock = tmp_path / "image-lock.json"
    lock.write_text(
        json.dumps({"image": config.SANDBOX_IMAGE, "image_id": image_id}),
        encoding="utf-8-sig",
    )
    expected = Mock(id=image_id)
    client = Mock()
    client.images.get.return_value = expected

    assert resolve_trusted_image(client, lock_path=lock) is expected
    client.images.get.assert_any_call(image_id)
    client.images.get.assert_any_call(config.SANDBOX_IMAGE)
