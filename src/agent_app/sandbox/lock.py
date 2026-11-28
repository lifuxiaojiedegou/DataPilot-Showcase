"""Non-blocking file lock held for the sandbox executor's lifetime."""

import errno
import os
from pathlib import Path
from typing import BinaryIO

if os.name == "nt":
    import msvcrt
else:
    import fcntl


class SandboxProcessLock:
    def __init__(self, path: Path):
        self.path = path
        self._file: BinaryIO | None = None

    def acquire(self) -> None:
        if self._file is not None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        file = self.path.open("a+b")
        try:
            if os.name == "nt":
                file.seek(0)
                msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                fcntl.flock(file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BaseException as exc:
            file.close()
            if isinstance(exc, OSError) and exc.errno in (errno.EACCES, errno.EAGAIN):
                raise BlockingIOError(exc.errno, str(exc)) from exc
            raise
        self._file = file

    def close(self) -> None:
        if self._file is not None:
            # Closing releases the OS lock. Keep the file so every process locks the same inode.
            self._file.close()
            self._file = None
