"""Content-addressed dataset snapshots and session-scoped access."""

import json
import os
import sqlite3
import stat
from collections.abc import Iterator, Sequence
from contextlib import ExitStack, contextmanager, suppress
from dataclasses import dataclass
from hashlib import sha256
from io import BufferedReader
from pathlib import Path
from tempfile import NamedTemporaryFile
from types import EllipsisType

from pydantic import ValidationError

from agent_app import config
from agent_app.runtime_core.profile import (
    ProfileInputError, normalize_published_at_column, normalize_text_columns, profile_cache_version,
    validate_published_at_column_override, validate_text_column_overrides,
)
from agent_app.runtime_core.tabular import (
    CSV_PARSER_PROFILES, XLSX_PARSER_PROFILES, TabularInputError, validate_header_row,
)
from agent_app.sandbox.collector import is_link_or_reparse
from agent_app.schemas import Dataset, FailureCode, ProfileOut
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

    @property
    def header_row(self) -> int:
        return self.dataset.header_row

    @property
    def text_columns(self) -> list[str]:
        return self.dataset.text_columns

    @property
    def published_at_column(self) -> str | None:
        return self.dataset.published_at_column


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


def validate_parser_options(extension: str, parser_profile_id: str | None, sheet: str | None) -> str:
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
    return parser_profile_id


def _normalize_import_options(header_row: int, text_columns: Sequence[str]) -> list[str]:
    try:
        validate_header_row(header_row)
        return list(normalize_text_columns(text_columns))
    except (TabularInputError, ProfileInputError) as exc:
        raise IntakeError("INPUT_INVALID", str(exc)) from exc


def ingest_dataset(
    source_path: str | Path,
    store: RunStore,
    inputs_root: str | Path,
    *,
    session_id: str,
    dataset_id: str | None = None,
    parser_profile_id: str | None = None,
    sheet: str | None = None,
    header_row: int = 1,
    text_columns: Sequence[str] = (),
    require_session: bool = False,
) -> DatasetRecord:
    source_path = Path(source_path)
    parser_profile_id = validate_parser_options(source_path.suffix.lower(), parser_profile_id, sheet)
    return _ingest_snapshot(
        source_path, store, inputs_root, session_id=session_id, dataset_id=dataset_id,
        parser_profile_id=parser_profile_id, sheet=sheet, header_row=header_row,
        text_columns=text_columns, require_session=require_session,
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
    header_row: int = 1,
    text_columns: Sequence[str] = (),
    require_session: bool = False,
) -> DatasetRecord:
    normalized_text_columns = _normalize_import_options(header_row, text_columns)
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
                header_row=header_row,
                text_columns=normalized_text_columns,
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
                header_row=dataset.header_row, text_columns=dataset.text_columns,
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


def _dataset_record(row: sqlite3.Row) -> DatasetRecord:
    if row["stored_path"] is None or row["byte_size"] is None:
        raise IntakeError("INFRA_ERROR", "Dataset integrity mismatch")
    try:
        dataset = Dataset(
            id=row["dataset_id"], sha256=row["sha256"], sheet=row["sheet"],
            parser_profile_id=row["parser_profile_id"],
            header_row=row["header_row"], text_columns=json.loads(row["text_columns_json"]),
            published_at_column=row["published_at_column"],
        )
    except ValueError as exc:
        raise IntakeError("INFRA_ERROR", "Dataset integrity mismatch") from exc
    return DatasetRecord(dataset, row["version"], Path(row["stored_path"]), row["byte_size"])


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
    record = _dataset_record(row)
    return record, _read_snapshot(record.stored_path, record.sha256, record.byte_size, inputs_root=inputs_root)


def prepare_dataset_options(
    store: RunStore,
    *,
    session_id: str,
    dataset_id: str,
    parser_profile_id: str | None = None,
    sheet: str | None | EllipsisType = ...,
    header_row: int | None = None,
    text_columns: Sequence[str] | None = None,
    published_at_column: str | None | EllipsisType = ...,
) -> DatasetRecord:
    row = store.get_dataset_for_session(session_id, dataset_id)
    current = _dataset_record(row)
    effective_sheet = current.sheet if sheet is ... else sheet
    effective_profile = validate_parser_options(
        current.stored_path.suffix.lower(),
        current.parser_profile_id if parser_profile_id is None else parser_profile_id,
        effective_sheet,
    )
    effective_header = current.header_row if header_row is None else header_row
    normalized_text_columns = _normalize_import_options(
        effective_header, current.text_columns if text_columns is None else text_columns,
    )
    try:
        disclosure_column = normalize_published_at_column(
            current.published_at_column if published_at_column is ... else published_at_column,
        )
    except ProfileInputError as exc:
        raise IntakeError("INPUT_INVALID", str(exc)) from exc
    if disclosure_column in normalized_text_columns:
        raise IntakeError("INPUT_INVALID", "Disclosure date column cannot also be locked as text")
    try:
        dataset = Dataset(
            id=dataset_id, sha256=current.sha256, sheet=effective_sheet, parser_profile_id=effective_profile,
            header_row=effective_header, text_columns=normalized_text_columns,
            published_at_column=disclosure_column,
        )
    except ValidationError as exc:
        raise IntakeError("INPUT_INVALID", "Invalid dataset import options") from exc
    return DatasetRecord(dataset, current.version, current.stored_path, current.byte_size)


def register_dataset_options(
    store: RunStore, *, session_id: str, candidate: DatasetRecord, profile: ProfileOut | None = None,
) -> DatasetRecord:
    dataset = candidate.dataset
    if dataset.published_at_column is not None:
        disclosure_profile = profile
        if disclosure_profile is None:
            cached = store.get_cached_profile(
                dataset.sha256, sheet=dataset.sheet, parser_profile_id=dataset.parser_profile_id,
                profile_version=profile_cache_version(dataset.header_row, dataset.text_columns),
            )
            if cached is None:
                raise IntakeError("INPUT_INVALID", "A matching profile is required to bind a disclosure date column")
            try:
                disclosure_profile = ProfileOut.model_validate_json(cached)
            except ValidationError as exc:
                raise IntakeError("SCHEMA_INVALID", "Cached profile failed validation") from exc
        try:
            validate_published_at_column_override(
                dataset.published_at_column, [column.model_dump() for column in disclosure_profile.columns],
                dataset.text_columns,
            )
        except ProfileInputError as exc:
            raise IntakeError("INPUT_INVALID", str(exc)) from exc
    elif profile is None and dataset.text_columns:
        cached = store.get_cached_profile_for_header(dataset)
        if cached is not None:
            try:
                validate_text_column_overrides(dataset.text_columns, len(ProfileOut.model_validate_json(cached).columns))
            except ProfileInputError as exc:
                raise IntakeError("INPUT_INVALID", str(exc)) from exc
            except ValidationError as exc:
                raise IntakeError("SCHEMA_INVALID", "Cached profile failed validation") from exc

    row = store.get_dataset_for_session(session_id, dataset.id, candidate.version)
    version = store.register_dataset(
        session_id, dataset.id, dataset.sha256, candidate.stored_path, candidate.byte_size, row["original_name"],
        parser_profile_id=dataset.parser_profile_id, sheet=dataset.sheet, media_type=row["media_type"],
        header_row=dataset.header_row, text_columns=dataset.text_columns, expected_version=candidate.version,
        published_at_column=dataset.published_at_column,
        profile_json=profile.model_dump_json() if profile is not None else None,
    )
    return DatasetRecord(dataset, version, candidate.stored_path, candidate.byte_size)
