import hashlib
import stat
import struct
import zlib
from pathlib import Path, PureWindowsPath
from types import SimpleNamespace

import pytest

from agent_app import config
from agent_app.sandbox.collector import (
    OutQuotaExceeded,
    OutputRejected,
    UnsafeOutputEntry,
    collect_outputs,
    scan_out_dir_limits,
)
from agent_app.sandbox.policy import PolicyDenied, container_kwargs, verify_container_config


@pytest.fixture
def docker_config():
    image = "sha256:resolved"
    mounts = {
        target: PureWindowsPath("E:/work/tmp/runtime/staging/run") / target[1:]
        for target in ("/in", "/job", "/out")
    }
    kwargs = container_kwargs(image, mounts, {"app": "agent-sandbox"})
    attrs = {
        "Image": image,
        "Config": {
            "User": "10001:10001",
            "Tty": False,
            "Entrypoint": ["python", "/app/entrypoint.py"],
            "Cmd": None,
            "Env": [
                "PATH=/usr/local/bin:/usr/bin",
                *(f"{key}={value}" for key, value in kwargs["environment"].items()),
            ],
        },
        "HostConfig": {
            "NetworkMode": "none",
            "PortBindings": {},
            "ReadonlyRootfs": True,
            "CapDrop": ["ALL"],
            "SecurityOpt": ["no-new-privileges"],
            "Init": True,
            "IpcMode": "private",
            "NanoCpus": 1_000_000_000,
            "Memory": 1024**3,
            "MemorySwap": 1024**3,
            "PidsLimit": 64,
            "ShmSize": 16 * 1024**2,
            "Tmpfs": kwargs["tmpfs"],
            "Ulimits": [
                {"Name": name, "Soft": value, "Hard": value}
                for name, value in {"nofile": 256, "fsize": 8 * 1024**2, "core": 0}.items()
            ],
        },
        "Mounts": [
            {
                "Type": "bind",
                "Destination": target,
                "Source": "/run/desktop/mnt/host/e/work/tmp/runtime/staging/run" + target,
                "RW": target == "/out",
                "Propagation": "rprivate",
            }
            for target in mounts
        ],
    }
    return attrs, image, mounts, kwargs


def test_policy_accepts_desktop_source_alias_and_clears_proxies(docker_config):
    attrs, image, mounts, kwargs = docker_config
    assert kwargs["use_config_proxy"] is False
    assert all(kwargs["environment"][key] == "" for key in config.PROXY_ENV_KEYS)
    verify_container_config(attrs, image, mounts)
    for mount in attrs["Mounts"]:
        mount["Source"] = str(mounts[mount["Destination"]])
    verify_container_config(attrs, image, mounts)


@pytest.mark.parametrize("key", config.PROXY_ENV_KEYS)
def test_policy_rejects_nonempty_proxy(docker_config, key):
    attrs, image, mounts, _ = docker_config
    env = attrs["Config"]["Env"]
    env[env.index(f"{key}=")] = f"{key}=http://proxy.invalid"
    with pytest.raises(PolicyDenied, match=key):
        verify_container_config(attrs, image, mounts)


@pytest.mark.parametrize(
    ("section", "key", "value"),
    [
        ("Config", "User", "0:0"),
        ("Config", "Tty", True),
        ("Config", "Entrypoint", ["python", "/app/other.py"]),
        ("Config", "Cmd", ["unexpected-argument"]),
        ("HostConfig", "NetworkMode", "bridge"),
        ("HostConfig", "PortBindings", {"80/tcp": [{"HostPort": "80"}]}),
        ("HostConfig", "ReadonlyRootfs", False),
        ("HostConfig", "Init", False),
        ("HostConfig", "SecurityOpt", ["no-new-privileges", "seccomp=unconfined"]),
        ("HostConfig", "PidsLimit", 65),
        ("HostConfig", "MemorySwap", 2 * 1024**3),
        ("HostConfig", "Tmpfs", {}),
    ],
)
def test_policy_rejects_incorrect_inspect_settings(docker_config, section, key, value):
    attrs, image, mounts, _ = docker_config
    attrs[section][key] = value
    with pytest.raises(PolicyDenied):
        verify_container_config(attrs, image, mounts)


def test_policy_rejects_missing_or_extra_environment(docker_config):
    attrs, image, mounts, _ = docker_config
    env = attrs["Config"]["Env"]
    env.remove("HTTP_PROXY=")
    with pytest.raises(PolicyDenied, match="HTTP_PROXY"):
        verify_container_config(attrs, image, mounts)
    env += ["HTTP_PROXY=", "API_KEY=unexpected"]
    with pytest.raises(PolicyDenied, match="unexpected"):
        verify_container_config(attrs, image, mounts)


def test_policy_rejects_extra_bind_and_incorrect_source(docker_config):
    attrs, image, mounts, _ = docker_config
    attrs["Mounts"].append({
        "Type": "bind",
        "Source": "/var/run/docker.sock",
        "Destination": "/var/run/docker.sock",
        "RW": True,
    })
    with pytest.raises(PolicyDenied, match="mount"):
        verify_container_config(attrs, image, mounts)
    attrs["Mounts"].pop()
    attrs["Mounts"][0]["Source"] += "-different"
    with pytest.raises(PolicyDenied, match="mount"):
        verify_container_config(attrs, image, mounts)


def test_policy_rejects_host_user_path_before_create(docker_config):
    _, image, mounts, _ = docker_config
    mounts["/in"] = PureWindowsPath("C:/Users/me/private")
    with pytest.raises(PolicyDenied, match="Prohibited"):
        container_kwargs(image, mounts, {})


@pytest.fixture
def staging(tmp_path):
    out = tmp_path / "attempt" / "out"
    out.mkdir(parents=True)
    return out, tmp_path


def test_collector_reads_whitelist_and_hashes_data(staging):
    out, root = staging
    data = b'{"ok":true}'
    (out / "result.json").write_bytes(data)
    outputs = collect_outputs(out, root)
    assert outputs["result.json"].data == data
    assert outputs["result.json"].json_value == {"ok": True}
    assert outputs["result.json"].sha256 == hashlib.sha256(data).hexdigest()


@pytest.mark.parametrize(
    "payload",
    [b'{"a":{"x":0,"x":1}}', b"[NaN]", b"[Infinity]", b"[-Infinity]", b"[1e999]", b'"\xff"'],
)
def test_collector_rejects_invalid_json(staging, payload):
    out, root = staging
    (out / "result.json").write_bytes(payload)
    with pytest.raises(OutputRejected):
        collect_outputs(out, root)


def test_collector_rejects_unexpected_names_and_subdirectories(staging):
    out, root = staging
    extra = out / "extra.txt"
    extra.touch()
    with pytest.raises(OutputRejected, match="filename"):
        collect_outputs(out, root)
    extra.unlink()
    (out / "result.json").mkdir()
    with pytest.raises(OutputRejected, match="Non-regular"):
        collect_outputs(out, root)


def test_collector_rejects_oversized_file(staging):
    out, root = staging
    (out / "result.json").write_bytes(b" " * (config.OUTPUT_FILE_LIMITS["result.json"] + 1))
    with pytest.raises(OutputRejected, match="exceeds"):
        collect_outputs(out, root)


@pytest.mark.parametrize("mode,attributes", [
    (stat.S_IFLNK, 0),
    (stat.S_IFDIR, stat.FILE_ATTRIBUTE_REPARSE_POINT),
])
def test_collector_rejects_unsafe_output_directory(staging, monkeypatch, mode, attributes):
    out, root = staging
    real_lstat = Path.lstat

    def fake_lstat(path):
        if path == out:
            return SimpleNamespace(st_mode=mode, st_file_attributes=attributes)
        return real_lstat(path)

    monkeypatch.setattr(Path, "lstat", fake_lstat)
    with pytest.raises(UnsafeOutputEntry):
        scan_out_dir_limits(out)
    with pytest.raises(OutputRejected):
        collect_outputs(out, root)


def test_collector_rejects_outputs_outside_staging(staging):
    out, root = staging
    other = root / "other"
    other.mkdir()
    with pytest.raises(OutputRejected, match="outside"):
        collect_outputs(out, other)


def test_live_scan_counts_nested_entries_and_bytes(staging):
    out, _ = staging
    directory = out / "nested"
    directory.mkdir()
    (directory / "data").write_bytes(b"abc")
    scan_out_dir_limits(out, max_entries=2, max_bytes=3)
    with pytest.raises(OutQuotaExceeded, match="entries"):
        scan_out_dir_limits(out, max_entries=1)
    with pytest.raises(OutQuotaExceeded, match="bytes"):
        scan_out_dir_limits(out, max_bytes=2)


def _chunk(kind, payload):
    return struct.pack(">I", len(payload)) + kind + payload + struct.pack(
        ">I", zlib.crc32(kind + payload)
    )


def _png(width=1, height=1, image_data=zlib.compress(b"\x00\x00"), end=b""):
    return (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0))
        + _chunk(b"IDAT", image_data)
        + _chunk(b"IEND", end)
    )


def test_collector_accepts_structurally_valid_png(staging):
    out, root = staging
    png = _png()
    (out / "chart.png").write_bytes(png)
    assert collect_outputs(out, root)["chart.png"].data == png


@pytest.mark.parametrize(
    "png",
    [
        _png(0, 10),
        _png(2000, 1001),
        _png()[:-1],
        _png()[:-1] + b"\x00",
        _png() + b"extra",
        _png(image_data=b""),
        _png(end=b"\x00"),
    ],
)
def test_collector_rejects_invalid_png(staging, png):
    out, root = staging
    (out / "chart.png").write_bytes(png)
    with pytest.raises(OutputRejected, match="PNG"):
        collect_outputs(out, root)
