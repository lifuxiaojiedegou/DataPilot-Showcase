import hashlib
import json
import math
import os
import stat
import struct
import time
import zlib
from dataclasses import dataclass
from pathlib import Path

from ..config import OUT_MAX_BYTES, OUT_MAX_ENTRIES, OUTPUT_FILE_LIMITS, PNG_MAX_PIXELS

_PREVIEW_RESULT_MAX_BYTES = 1024 * 1024
_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_PNG_BIT_DEPTHS = {
    0: {1, 2, 4, 8, 16},
    2: {8, 16},
    3: {1, 2, 4, 8},
    4: {8, 16},
    6: {8, 16},
}


class OutQuotaExceeded(ValueError):
    pass


class UnsafeOutputEntry(OutQuotaExceeded):
    pass


class OutputRejected(ValueError):
    pass


class InvalidOutputFormat(OutputRejected):
    pass


@dataclass(frozen=True)
class CollectedOutput:
    data: bytes
    sha256: str
    json_value: object = None


def is_link_or_reparse(info: os.stat_result) -> bool:
    return stat.S_ISLNK(info.st_mode) or bool(
        getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    )


def scan_out_dir_limits(
    out_dir: Path,
    max_entries: int = OUT_MAX_ENTRIES,
    max_bytes: int = OUT_MAX_BYTES,
) -> None:
    out_dir = Path(out_dir)
    entries = total_bytes = 0
    pending = [out_dir]
    while pending:
        directory = pending.pop()
        try:
            info = directory.lstat()
            if is_link_or_reparse(info) or not stat.S_ISDIR(info.st_mode):
                raise UnsafeOutputEntry(f"Unsafe output directory: {directory.name}")
            with os.scandir(directory) as children:
                for child in children:
                    entries += 1
                    if entries > max_entries:
                        raise OutQuotaExceeded(f"Output exceeds {max_entries} entries")
                    try:
                        info = child.stat(follow_symlinks=False)
                    except FileNotFoundError:
                        # The running container may unlink an entry during enumeration.
                        continue
                    if is_link_or_reparse(info):
                        raise UnsafeOutputEntry(f"Output link or reparse point: {child.name}")
                    if stat.S_ISDIR(info.st_mode):
                        pending.append(Path(child.path))
                    elif stat.S_ISREG(info.st_mode):
                        total_bytes += info.st_size
                        if total_bytes > max_bytes:
                            raise OutQuotaExceeded(f"Output exceeds {max_bytes} bytes")
                    else:
                        raise UnsafeOutputEntry(f"Non-regular output entry: {child.name}")
        except FileNotFoundError:
            if directory == out_dir:
                raise


def _check_deadline(deadline: float | None) -> None:
    if deadline is not None and time.monotonic() >= deadline:
        raise TimeoutError("Output collection exceeded its deadline")


def _unique_object(items: list[tuple[str, object]]) -> dict:
    result = {}
    for key, value in items:
        if key in result:
            raise InvalidOutputFormat("JSON contains a duplicate key")
        result[key] = value
    return result


def _reject_nonfinite(_value: str) -> None:
    raise InvalidOutputFormat("JSON contains a non-finite number")


def _finite_float(value: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        _reject_nonfinite(value)
    return number


def _parse_json(data: bytes, name: str) -> object:
    try:
        return json.loads(
            data.decode("utf-8", errors="strict"),
            object_pairs_hook=_unique_object,
            parse_constant=_reject_nonfinite,
            parse_float=_finite_float,
        )
    except OutputRejected:
        raise
    except (ValueError, RecursionError) as exc:
        raise InvalidOutputFormat(f"Invalid UTF-8 JSON in {name}") from exc


def _verify_ihdr(payload: memoryview) -> int:
    if len(payload) != 13:
        raise InvalidOutputFormat("Invalid PNG IHDR length")
    width, height, depth, color, compression, filtering, interlace = struct.unpack(
        ">IIBBBBB", payload
    )
    if not (width and height):
        raise InvalidOutputFormat("Invalid PNG dimensions")
    if width * height > PNG_MAX_PIXELS:
        raise OutputRejected("PNG dimensions exceed policy")
    if (
        depth not in _PNG_BIT_DEPTHS.get(color, set())
        or compression != 0
        or filtering != 0
        or interlace not in (0, 1)
    ):
        raise InvalidOutputFormat("Invalid PNG IHDR fields")
    return color


def _verify_png(data: bytes, deadline: float | None) -> None:
    if not data.startswith(_PNG_SIGNATURE):
        raise InvalidOutputFormat("Invalid PNG signature")
    raw = memoryview(data)
    offset = len(_PNG_SIGNATURE)
    color = None
    has_palette = False
    has_idat = False
    has_image_data = False
    idat_finished = False
    while offset + 12 <= len(data):
        _check_deadline(deadline)
        length, kind = struct.unpack_from(">I4s", raw, offset)
        end = offset + 8 + length
        if end + 4 > len(data) or not kind.isalpha() or not kind[2:3].isupper():
            raise InvalidOutputFormat("Invalid PNG chunk structure")
        crc = struct.unpack_from(">I", raw, end)[0]
        if zlib.crc32(raw[offset + 4:end]) != crc:
            raise InvalidOutputFormat("Invalid PNG chunk CRC")
        payload = raw[offset + 8:end]
        if color is None:
            if kind != b"IHDR":
                raise InvalidOutputFormat("PNG must start with IHDR")
            color = _verify_ihdr(payload)
        elif kind == b"IHDR":
            raise InvalidOutputFormat("PNG contains multiple IHDR chunks")
        elif kind == b"PLTE":
            if has_palette or has_idat or color in (0, 4) or not (0 < length <= 768 and length % 3 == 0):
                raise InvalidOutputFormat("Invalid PNG palette")
            has_palette = True
        elif kind == b"IDAT":
            if idat_finished or (color == 3 and not has_palette):
                raise InvalidOutputFormat("Invalid PNG IDAT order")
            has_idat = True
            has_image_data |= length > 0
        elif kind == b"IEND":
            if length != 0 or end + 4 != len(data) or not has_image_data:
                raise InvalidOutputFormat("Invalid PNG IEND or missing image data")
            return
        elif kind[0:1].isupper():
            raise InvalidOutputFormat("Unknown critical PNG chunk")
        if has_idat and kind != b"IDAT":
            idat_finished = True
        offset = end + 4
    raise InvalidOutputFormat("PNG is missing IEND")


def _validated_directory(out_dir: Path, staging_root: Path) -> Path:
    info = out_dir.lstat()
    if is_link_or_reparse(info) or not stat.S_ISDIR(info.st_mode):
        raise OutputRejected("Output directory is not a regular directory")
    root = staging_root.resolve(strict=True)
    resolved = out_dir.resolve(strict=True)
    if resolved == root or not resolved.is_relative_to(root):
        raise OutputRejected("Output directory is outside the staging root")
    return resolved


def collect_outputs(
    out_dir: Path, staging_root: Path, *, deadline: float | None = None, preview: bool = False,
) -> dict[str, CollectedOutput]:
    _check_deadline(deadline)
    files = {}
    try:
        directory = _validated_directory(Path(out_dir), Path(staging_root))
        with os.scandir(directory) as children:
            for child in children:
                _check_deadline(deadline)
                info = child.stat(follow_symlinks=False)
                if is_link_or_reparse(info) or not stat.S_ISREG(info.st_mode):
                    raise OutputRejected(f"Non-regular output file: {child.name}")
                limit = (
                    _PREVIEW_RESULT_MAX_BYTES if preview and child.name == "result.json"
                    else OUTPUT_FILE_LIMITS.get(child.name)
                )
                if limit is None:
                    raise OutputRejected(f"Unexpected output filename: {child.name}")
                path = Path(child.path)
                if path.resolve(strict=True).parent != directory:
                    raise OutputRejected(f"Output file escapes its directory: {child.name}")
                if info.st_size > limit:
                    raise OutputRejected(f"Output file exceeds {limit} bytes: {child.name}")
                with path.open("rb") as stream:
                    data = stream.read(limit + 1)
                if len(data) > limit:
                    raise OutputRejected(f"Output file exceeds {limit} bytes: {child.name}")
                _check_deadline(deadline)
                if child.name == "chart.png":
                    _verify_png(data, deadline)
                    value = None
                else:
                    value = _parse_json(data, child.name)
                files[child.name] = CollectedOutput(data, hashlib.sha256(data).hexdigest(), value)
    except TimeoutError:
        raise
    except (OSError, RuntimeError) as exc:
        raise OutputRejected("Could not read output files safely") from exc
    _check_deadline(deadline)
    return files
