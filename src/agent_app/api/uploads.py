"""Stream multipart files to an isolated temporary directory before intake."""

import ntpath
import os
from pathlib import Path, PureWindowsPath
from tempfile import TemporaryDirectory
from typing import BinaryIO

from fastapi import Request
from fastapi.concurrency import run_in_threadpool
from python_multipart import MultipartParser
from python_multipart.exceptions import MultipartParseError
from python_multipart.multipart import parse_options_header
from starlette.requests import ClientDisconnect

from agent_app import config
from agent_app.storage.db import RunStore
from agent_app.storage.intake import DatasetRecord, ingest_dataset


class UploadTooLarge(ValueError):
    pass


class _MultipartUpload:
    fields = {"dataset_id", "parser_profile_id", "sheet"}

    def __init__(self, directory: Path):
        self.directory = directory
        self.path: Path | None = None
        self.file: BinaryIO | None = None
        self.file_size = 0
        self.values: dict[str, str] = {}
        self.headers: dict[bytes, bytes] = {}
        self._header_field = bytearray()
        self._header_value = bytearray()
        self.part_value = bytearray()
        self.part_name = ""
        self.part_count = 0
        self.finished = False

    def parser(self, boundary: bytes) -> MultipartParser:
        callbacks = {
            f"on_{name}": getattr(self, name)
            for name in ("part_begin", "header_field", "header_value", "header_end",
                         "headers_finished", "part_data", "part_end", "end")
        }
        return MultipartParser(boundary, callbacks)

    def part_begin(self) -> None:
        self.part_count += 1
        if self.part_count > 4:
            raise ValueError("Unexpected multipart parts")
        self.headers.clear()
        self.part_value.clear()

    @staticmethod
    def append_limited(target: bytearray, data: bytes, start: int, end: int) -> None:
        if len(target) + end - start > 4096:
            raise ValueError("Multipart header or form field is too long")
        target.extend(data[start:end])

    def header_field(self, data: bytes, start: int, end: int) -> None:
        self.append_limited(self._header_field, data, start, end)

    def header_value(self, data: bytes, start: int, end: int) -> None:
        self.append_limited(self._header_value, data, start, end)

    def header_end(self) -> None:
        if len(self.headers) >= 16:
            raise ValueError("Too many multipart part headers")
        self.headers[bytes(self._header_field).lower()] = bytes(self._header_value)
        self._header_field.clear()
        self._header_value.clear()

    def headers_finished(self) -> None:
        disposition, options = parse_options_header(self.headers.get(b"content-disposition", b""))
        if disposition != b"form-data" or b"name" not in options:
            raise ValueError("Invalid multipart Content-Disposition")
        self.part_name = options[b"name"].decode("utf-8")
        if self.part_name != "file":
            if self.part_name not in self.fields or self.part_name in self.values or b"filename" in options:
                raise ValueError("Unexpected multipart form field")
            return
        if self.path is not None or b"filename" not in options:
            raise ValueError("Provide one file")
        name = options[b"filename"].decode("utf-8").replace("\\", "/").rsplit("/", 1)[-1]
        if not name or len(name.encode("utf-8")) > 180:
            raise ValueError("File name is too long")
        if Path(name).suffix.lower() not in {".csv", ".xlsx"}:
            raise ValueError("Input file must have a .csv or .xlsx extension")
        is_reserved = (
            os.path.isreserved(name) if hasattr(os.path, "isreserved")
            else ntpath.isreserved(name) if hasattr(ntpath, "isreserved")
            else PureWindowsPath(name).is_reserved()
        )
        if is_reserved or any(ord(c) < 32 or c in '<>:"|?*' for c in name):
            raise ValueError("Invalid file name")
        self.path = self.directory / name
        self.file = self.path.open("xb")

    def part_data(self, data: bytes, start: int, end: int) -> None:
        if self.file is None:
            self.append_limited(self.part_value, data, start, end)
            return
        self.file_size += end - start
        if self.file_size > config.INPUT_MAX_BYTES:
            raise UploadTooLarge("Input file exceeds 64 MiB")
        self.file.write(data[start:end])

    def part_end(self) -> None:
        if self.file is not None:
            self.close()
        else:
            self.values[self.part_name] = self.part_value.decode("utf-8")

    def end(self) -> None:
        self.finished = True

    def close(self) -> None:
        if self.file is not None:
            self.file.close()
            self.file = None


async def receive_dataset(
    request: Request, *, store: RunStore, session_id: str, inputs_root: Path, upload_root: Path,
) -> DatasetRecord:
    media_type, options = parse_options_header(request.headers.get("Content-Type", ""))
    boundary = options.get(b"boundary", b"")
    if media_type != b"multipart/form-data" or not 1 <= len(boundary) <= 70:
        raise ValueError("Expected multipart/form-data with a valid boundary")
    upload_root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=upload_root) as directory:
        upload = _MultipartUpload(Path(directory))
        parser = upload.parser(boundary)
        try:
            async for chunk in request.stream():
                for offset in range(0, len(chunk), 256 * 1024):
                    await run_in_threadpool(parser.write, chunk[offset:offset + 256 * 1024])
            parser.finalize()
            if not upload.finished or upload.path is None:
                raise ValueError("Missing file or incomplete multipart request")
            return await run_in_threadpool(
                ingest_dataset, upload.path, store, inputs_root, session_id=session_id,
                require_session=True, **upload.values,
            )
        except (MultipartParseError, ClientDisconnect) as exc:
            raise ValueError("Invalid or incomplete multipart request") from exc
        finally:
            upload.close()
