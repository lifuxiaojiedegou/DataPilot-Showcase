from pathlib import Path

from .runtime_core import PROXY_ENV_KEYS as PROXY_ENV_KEYS

APP_LABEL_KEY = "app"
APP_LABEL_VALUE = "agent-sandbox"
SANDBOX_IMAGE = "agent-sandbox:m1"
IMAGE_LOCK_PATH = Path(__file__).resolve().parents[2] / "docker" / "sandbox" / "image-lock.json"
SANDBOX_UID = 10001
SANDBOX_GID = 10001
CONTAINER_ENETUNREACH = 101  # Linux errno, including when the Docker host is Windows.

CPUS = 1.0
MEMORY_BYTES = 1024**3
PIDS_LIMIT = 64
NOFILE_LIMIT = 256
FSIZE_LIMIT = 8 * 1024 * 1024
CORE_LIMIT = 0
TMPFS_TMP_SIZE = "48m"
TMPFS_SHM_SIZE = "16m"
OUT_MAX_ENTRIES = 16
OUT_MAX_BYTES = 24 * 1024 * 1024
INPUT_MAX_BYTES = 64 * 1024 * 1024
LOG_STREAM_HEAD_TAIL_BYTES = 16 * 1024
LOG_TOTAL_MAX_BYTES = 1024 * 1024
TIMEOUT_PROFILE_SEC = 25.0
TIMEOUT_EXEC_SEC = 20.0
TIMEOUT_COLLECT_SEC = 3.0
TIMEOUT_CLEANUP_SEC = 5.0
OUTPUT_FILE_LIMITS = {
    "result.json": 256 * 1024,
    "table.json": 4 * 1024 * 1024,
    "plot-data.json": 4 * 1024 * 1024,
    "chart.png": 8 * 1024 * 1024,
}
PNG_MAX_PIXELS = 2_000_000

RUNTIME_ROOT = Path(__file__).resolve().parents[2] / "tmp" / "runtime"
SANDBOX_LOCK_PATH = RUNTIME_ROOT / ".sandbox.lock"
