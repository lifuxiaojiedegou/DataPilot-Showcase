import re
from collections.abc import Mapping
from pathlib import Path, PureWindowsPath

from docker.types import Mount, Ulimit

from .. import config

_USER = f"{config.SANDBOX_UID}:{config.SANDBOX_GID}"
_ENTRYPOINT = ["python", "/app/entrypoint.py"]
_NANO_CPUS = int(config.CPUS * 10**9)
_SHM_BYTES = int(config.TMPFS_SHM_SIZE.removesuffix("m")) * 1024**2
_TMPFS = {"/tmp": f"rw,nosuid,nodev,size={config.TMPFS_TMP_SIZE},mode=1777"}
_ULIMITS = {
    "nofile": config.NOFILE_LIMIT,
    "fsize": config.FSIZE_LIMIT,
    "core": config.CORE_LIMIT,
}
_BIND_WRITE = {"/in": False, "/job": False, "/out": True}
_RUNTIME_ENV = {
    "OPENBLAS_NUM_THREADS": "1",
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "PYTHONDONTWRITEBYTECODE": "1",
    "PYTHONUNBUFFERED": "1",
}
_IMAGE_ENV = {"PATH", "LANG", "GPG_KEY", "PYTHON_VERSION", "PYTHON_SHA256"}
_PROXY_ENV = dict.fromkeys(config.PROXY_ENV_KEYS, "")
_ALLOWED_ENV = _IMAGE_ENV | _RUNTIME_ENV.keys() | _PROXY_ENV.keys()
_DESKTOP_PATH = re.compile(r"^/(?:run/desktop/mnt/host|host_mnt|mnt/host|mnt)/([a-zA-Z])/(.*)$")


class PolicyDenied(ValueError):
    pass


def _windows_path(source: str) -> PureWindowsPath | None:
    desktop_path = _DESKTOP_PATH.fullmatch(source)
    if desktop_path:
        drive, tail = desktop_path.groups()
        return PureWindowsPath(f"{drive}:/{tail}")
    path = PureWindowsPath(source)
    return path if path.is_absolute() else None


def _validate_sources(expected_mounts: Mapping[str, Path]) -> None:
    if expected_mounts.keys() != _BIND_WRITE.keys():
        raise PolicyDenied("Expected exactly the /in, /job and /out bind mounts")
    for target, source in expected_mounts.items():
        windows = _windows_path(str(source))
        if windows and (
            not re.fullmatch(r"[a-zA-Z]:", windows.drive)
            or len(windows.parts) == 1
            or windows.parts[1].casefold() == "users"
            or ".." in windows.parts
        ):
            raise PolicyDenied(f"Prohibited host mount source for {target}")
        if not windows and (not Path(source).is_absolute() or ".." in Path(source).parts):
            raise PolicyDenied(f"Mount source for {target} must be an absolute path")


def _same_source(actual: str, expected: Path) -> bool:
    if str(expected) == actual:
        return True
    windows = _windows_path(str(expected))
    return windows is not None and windows == _windows_path(actual)


def container_kwargs(
    expected_image_id: str,
    expected_mounts: Mapping[str, Path],
    labels: Mapping[str, str],
) -> dict:
    _validate_sources(expected_mounts)
    return {
        "image": expected_image_id,
        "labels": dict(labels),
        "user": _USER,
        "network_mode": "none",
        "read_only": True,
        "cap_drop": ["ALL"],
        "security_opt": ["no-new-privileges"],
        "init": True,
        "ipc_mode": "private",
        "nano_cpus": _NANO_CPUS,
        "mem_limit": config.MEMORY_BYTES,
        "memswap_limit": config.MEMORY_BYTES,
        "pids_limit": config.PIDS_LIMIT,
        "ulimits": [
            Ulimit(name=name, soft=value, hard=value)
            for name, value in _ULIMITS.items()
        ],
        "tmpfs": _TMPFS.copy(),
        "shm_size": _SHM_BYTES,
        "environment": _RUNTIME_ENV | _PROXY_ENV,
        "use_config_proxy": False,
        "mounts": [
            Mount(target=target, source=str(source), type="bind", read_only=not _BIND_WRITE[target])
            for target, source in expected_mounts.items()
        ],
        "tty": False,
    }


def _verify_environment(values: list[str]) -> None:
    supplied = {}
    for value in values:
        key, separator, content = value.partition("=")
        if not separator or key in supplied or key not in _ALLOWED_ENV:
            raise PolicyDenied("Container environment contains an unexpected or duplicate key")
        supplied[key] = content
    for key, expected in (_RUNTIME_ENV | _PROXY_ENV).items():
        if supplied.get(key) != expected:
            raise PolicyDenied(f"Container environment violates policy for {key}")


def verify_container_config(
    attrs: Mapping,
    expected_image_id: str,
    expected_mounts: Mapping[str, Path],
) -> None:
    _validate_sources(expected_mounts)
    docker_config = attrs.get("Config") or {}
    host = attrs.get("HostConfig") or {}
    if attrs.get("Image") != expected_image_id:
        raise PolicyDenied("Unexpected container image ID")
    if docker_config.get("Entrypoint") != _ENTRYPOINT or docker_config.get("Cmd"):
        raise PolicyDenied("Unexpected container entrypoint or command")
    if docker_config.get("User") != _USER or docker_config.get("Tty") is not False:
        raise PolicyDenied("Unexpected container identity or terminal configuration")
    for key in ("ReadonlyRootfs", "Init"):
        if host.get(key) is not True:
            raise PolicyDenied(f"Unexpected Docker HostConfig.{key}")
    required_host = {
        "NetworkMode": "none",
        "IpcMode": "private",
        "NanoCpus": _NANO_CPUS,
        "Memory": config.MEMORY_BYTES,
        "MemorySwap": config.MEMORY_BYTES,
        "PidsLimit": config.PIDS_LIMIT,
        "ShmSize": _SHM_BYTES,
        "Tmpfs": _TMPFS,
    }
    for key, expected in required_host.items():
        if host.get(key) != expected:
            raise PolicyDenied(f"Unexpected Docker HostConfig.{key}")
    for key in (
        "PortBindings", "PublishAllPorts", "Privileged", "CapAdd",
        "Devices", "DeviceRequests", "DeviceCgroupRules", "PidMode",
        "UTSMode", "UsernsMode", "Binds", "VolumesFrom", "AutoRemove",
    ):
        if host.get(key):
            raise PolicyDenied(f"Prohibited Docker HostConfig.{key}")
    if "ALL" not in (host.get("CapDrop") or []):
        raise PolicyDenied("Container capabilities were not dropped")
    security_options = host.get("SecurityOpt") or []
    if len(security_options) != 1 or security_options[0] not in {
        "no-new-privileges", "no-new-privileges:true", "no-new-privileges=true",
    }:
        raise PolicyDenied("Unexpected security options or missing no-new-privileges")

    ulimits = host.get("Ulimits") or []
    actual_ulimits = {
        limit.get("Name"): (limit.get("Soft"), limit.get("Hard")) for limit in ulimits
    }
    if len(ulimits) != len(_ULIMITS) or actual_ulimits != {
        name: (value, value) for name, value in _ULIMITS.items()
    }:
        raise PolicyDenied("Unexpected container ulimits")
    _verify_environment(docker_config.get("Env") or [])

    seen = set()
    for mount in attrs.get("Mounts") or []:
        target = mount.get("Destination")
        kind = mount.get("Type")
        if kind == "tmpfs" and target == "/tmp":
            if target in seen or mount.get("RW") is not True:
                raise PolicyDenied("Unexpected /tmp mount")
        elif (
            kind != "bind"
            or target not in expected_mounts
            or target in seen
            or mount.get("RW") is not _BIND_WRITE[target]
            or not _same_source(mount.get("Source") or "", expected_mounts[target])
            or mount.get("Propagation") not in (None, "", "rprivate")
        ):
            raise PolicyDenied("Unexpected container mount")
        seen.add(target)
    if not expected_mounts.keys() <= seen:
        raise PolicyDenied("Container is missing required bind mounts")
