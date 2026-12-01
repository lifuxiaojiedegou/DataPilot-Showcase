"""Content-addressed dataset snapshots and session-scoped access."""

import os
import sqlite3
import stat
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager, suppress
from dataclasses import dataclass
from hashlib import sha256
from io import BufferedReader
from pathlib import Path
from tempfile import NamedTemporaryFile

from pydantic import ValidationError

from agent_app import config
from agent_app.runtime_core.tabular import CSV_PARSER_PROFILES, XLSX_PARSER_PROFILES
from agent_app.sandbox.collector import is_link_or_reparse
from agent_app.schemas import Dataset, FailureCode
from agent_app.storage.db import RunStore

_CHUNK_SIZE = 64 * 1024
_XLSX_MEDIA_TYPE = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
_BINARY_SIGNATURES = (
    b"\x7fELF", b"\x89PNG\r\n\x1a\n", b"\xff\xd8\xff",
    b"GIF87a", b"GIF89a", b"%PDF-", b"PK\x03\x04", b"PK\x05\x06",
    b"PK\x07\x08", b"\x1f\x8b", b"SQLite format 3\x00",
)


class IntakeError(ValueError):
    def __init__(self, code: FailureCode, message: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class DatasetRecord:
    dataset: Dataset
    version: int
    stored_path: Path
    byte_size: int

    @property
    def dataset_id(self) -> str:
        return self.dataset.id

    @property
    def sha256(self) -> str:
        return self.dataset.sha256

    @property
    def sheet(self) -> str | None:
        return self.dataset.sheet

    @property
    def parser_profile_id(self) -> str:
        return self.dataset.parser_profile_id


@contextmanager
def _open_regular_file(path: Path) -> Iterator[BufferedReader]:
    before = path.lstat()
    if is_link_or_reparse(before) or not stat.S_ISREG(before.st_mode):
        raise OSError("File must be regular and cannot be a link or reparse point")

    def opener(name, flags):
        return os.open(name, flags | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0))

    with open(path, "rb", opener=opener) as stream:
        opened = os.fstat(stream.fileno())
        if not stat.S_ISREG(opened.st_mode) or not os.path.samestat(before, opened):
            raise OSError("File changed before it could be opened")
        yield stream


def _check_header(header: bytes) -> None:
    # The NUL check also catches PE DOS headers, while allowing CSV headers that start with MZ.
    if b"\x00" in header or header.startswith(_BINARY_SIGNATURES):
        raise IntakeError("INPUT_INVALID", "File header contains a binary signature or NUL byte")


def _check_inputs_root(path: Path) -> None:
    info = path.lstat()
    if is_link_or_reparse(info) or not stat.S_ISDIR(info.st_mode) or path.resolve(strict=True) != path:
        raise OSError("Inputs root must be a physical directory")


def _read_snapshot(
    path: Path, expected_hash: str, expected_size: int, *, inputs_root: str | Path | None = None,
) -> bytes:
    try:
        _check_inputs_root(path.parent.absolute())
        if inputs_root is not None:
            root = Path(inputs_root).absolute()
            _check_inputs_root(root)
            if path.resolve(strict=True).parent != root:
                raise OSError("Snapshot is outside the inputs root")
        with _open_regular_file(path) as stream:
            if os.fstat(stream.fileno()).st_size != expected_size:
                raise OSError("Snapshot size changed")
            raw = stream.read(min(expected_size, config.INPUT_MAX_BYTES) + 1)
        if len(raw) != expected_size or sha256(raw).hexdigest() != expected_hash:
            raise OSError("Snapshot contents changed")
    except OSError as exc:
        raise IntakeError("INFRA_ERROR", "Dataset integrity mismatch") from exc
    return raw


def ingest_dataset(
    source_path: str | Path,
    store: RunStore,
    inputs_root: str | Path,
    *,
    session_id: str,
    dataset_id: str | None = None,
    parser_profile_id: str | None = None,
    sheet: str | None = None,
    require_session: bool = False,
) -> DatasetRecord:
    source_path = Path(source_path)
    extension = source_path.suffix.lower()
    if extension == ".csv":
        profiles, default_profile = CSV_PARSER_PROFILES, "csv_utf8_v1"
        if sheet is not None:
            raise IntakeError("INPUT_INVALID", "CSV does not support sheet selection")
    elif extension == ".xlsx":
        profiles, default_profile = XLSX_PARSER_PROFILES, "xlsx_ooxml_v1"
        if sheet is not None and (
            not isinstance(sheet, str) or not 1 <= len(sheet) <= 128
            or any(ord(char) < 32 or char == "\x7f" for char in sheet)
        ):
            raise IntakeError("INPUT_INVALID", "Invalid worksheet name")
    else:
        raise IntakeError("INPUT_INVALID", "Input file must have a .csv or .xlsx extension")
    if parser_profile_id is None:
        parser_profile_id = default_profile
    if not isinstance(parser_profile_id, str) or parser_profile_id not in profiles:
        raise IntakeError("INPUT_INVALID", "Unsupported parser profile ID for input format")
    return _ingest_snapshot(
        source_path, store, inputs_root, session_id=session_id, dataset_id=dataset_id,
        parser_profile_id=parser_profile_id, sheet=sheet, require_session=require_session,
    )


def ingest_csv(
    source_path: str | Path,
    store: RunStore,
    inputs_root: str | Path,
    *,
    session_id: str,
    dataset_id: str | None = None,
    parser_profile_id: str = "csv_utf8_v1",
) -> DatasetRecord:
    if not isinstance(parser_profile_id, str) or parser_profile_id not in CSV_PARSER_PROFILES:
        raise IntakeError("INPUT_INVALID", "Unsupported parser profile ID")
    source_path = Path(source_path)
    extension = source_path.suffix.lower()
    if extension == ".xlsx":
        raise IntakeError("INPUT_INVALID", "Excel (.xlsx) intake is scheduled for M2")
    if extension == ".csv":
        return ingest_dataset(
            source_path, store, inputs_root, session_id=session_id, dataset_id=dataset_id,
            parser_profile_id=parser_profile_id,
        )
    # M1 callers could pass CSV content under a different filename.
    return _ingest_snapshot(
        source_path, store, inputs_root, session_id=session_id, dataset_id=dataset_id,
        parser_profile_id=parser_profile_id, sheet=None,
    )


def _ingest_snapshot(
    source_path: Path,
    store: RunStore,
    inputs_root: str | Path,
    *,
    session_id: str,
    dataset_id: str | None,
    parser_profile_id: str,
    sheet: str | None,
    require_session: bool = False,
) -> DatasetRecord:
    is_xlsx = parser_profile_id in XLSX_PARSER_PROFILES
    extension = ".xlsx" if is_xlsx else ".csv"
    media_type = _XLSX_MEDIA_TYPE if is_xlsx else "text/csv"
    inputs_root = Path(inputs_root).absolute()
    digest = sha256()
    byte_size = 0
    temp_path = None
    created_snapshot = False
    try:
        with ExitStack() as stack:
            try:
                source = stack.enter_context(_open_regular_file(source_path))
            except OSError as exc:
                raise IntakeError("INPUT_INVALID", "Could not open input as a regular file") from exc
            chunk = source.read(_CHUNK_SIZE)
            if is_xlsx:
                if chunk[:4] != b"PK\x03\x04":
                    raise IntakeError("INPUT_INVALID", "Excel (.xlsx) file must start with a ZIP signature")
            else:
                if not chunk:
                    raise IntakeError("INPUT_INVALID", "Input file is empty")
                _check_header(chunk[:512])

            inputs_root.mkdir(parents=True, exist_ok=True)
            _check_inputs_root(inputs_root)
            inputs_root = inputs_root.resolve(strict=True)
            temp = stack.enter_context(NamedTemporaryFile(dir=inputs_root, delete=False))
            temp_path = Path(temp.name)
            while chunk:
                byte_size += len(chunk)
                if byte_size > config.INPUT_MAX_BYTES:
                    raise IntakeError("RESOURCE_LIMIT", "Input file exceeds 64 MiB")
                temp.write(chunk)
                digest.update(chunk)
                chunk = source.read(_CHUNK_SIZE)

        checksum = digest.hexdigest()
        if dataset_id is None:
            identity_hash = checksum if sheet is None else sha256(f"{checksum}\x00{sheet}".encode("utf-8")).hexdigest()
            dataset_id = f"ds_{identity_hash[:12]}"
        try:
            dataset = Dataset(
                id=dataset_id,
                sha256=checksum,
                sheet=sheet,
                parser_profile_id=parser_profile_id,
            )
        except ValidationError as exc:
            raise IntakeError("INPUT_INVALID", "Invalid dataset ID or parser profile ID") from exc

        stored_path = inputs_root / f"{checksum}{extension}"

        def prepare_snapshot() -> None:
            nonlocal created_snapshot
            # Keep the write lock through registration so a rollback cannot remove this snapshot.
            try:
                os.link(temp_path, stored_path)
                created_snapshot = True
            except FileExistsError:
                _read_snapshot(stored_path, checksum, byte_size)

        try:
            version = store.register_dataset(
                session_id, dataset.id, checksum, stored_path, byte_size, source_path.name,
                parser_profile_id=parser_profile_id, sheet=sheet, media_type=media_type,
                prepare_snapshot=prepare_snapshot, require_session=require_session,
            )
        except BaseException:
            if created_snapshot:
                with suppress(OSError, sqlite3.Error):
                    store.cleanup_unreferenced_snapshot(stored_path, sha256=checksum)
            raise
        return DatasetRecord(dataset, version, stored_path, byte_size)
    except OSError as exc:
        raise IntakeError("INFRA_ERROR", "Could not store the input snapshot") from exc
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def load_authorized_dataset_bytes(
    store: RunStore,
    *,
    session_id: str,
    dataset_id: str,
    version: int | None = None,
    inputs_root: str | Path | None = None,
) -> tuple[DatasetRecord, bytes]:
    row = store.get_dataset(session_id, dataset_id, version)
    if row is None:
        raise IntakeError("POLICY_DENIED", "Dataset not authorized for session")
    if row["stored_path"] is None or row["byte_size"] is None:
        raise IntakeError("INFRA_ERROR", "Dataset integrity mismatch")
    try:
        dataset = Dataset(
            id=row["dataset_id"], sha256=row["sha256"], sheet=row["sheet"],
            parser_profile_id=row["parser_profile_id"],
        )
    except ValidationError as exc:
        raise IntakeError("INFRA_ERROR", "Dataset integrity mismatch") from exc
    path = Path(row["stored_path"])
    size = row["byte_size"]
    record = DatasetRecord(dataset, row["version"], path, size)
    return record, _read_snapshot(path, dataset.sha256, size, inputs_root=inputs_root)
