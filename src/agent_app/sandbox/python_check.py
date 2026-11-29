"""Check Python syntax and entrypoint shape before container execution."""

import ast
import re
from dataclasses import dataclass
from hashlib import sha256
from typing import Literal

from agent_app.schemas import Candidate


class PythonShapeError(ValueError):
    def __init__(self, code: Literal["SYNTAX_ERROR", "SCHEMA_INVALID"], hint: str) -> None:
        self.code = code
        self.hint = hint
        super().__init__(hint)


@dataclass(frozen=True)
class CheckedCandidate:
    python: str
    code_sha256: str
    code_id: str


def check_python_candidate(candidate: Candidate) -> CheckedCandidate:
    try:
        raw = candidate.python.encode("utf-8")
    except UnicodeError:
        raise PythonShapeError("SCHEMA_INVALID", "Candidate must be valid UTF-8") from None
    if not 1 <= len(raw) <= 12288:
        raise PythonShapeError("SCHEMA_INVALID", "Candidate must fit within 12 KiB of UTF-8")
    try:
        tree = ast.parse(candidate.python)
    except SyntaxError as exc:
        # Use the parser diagnostic without source lines or quoted tokens.
        message = re.sub(r"""(['"]).*?\1""", "<token>", exc.msg.splitlines()[0])
        message = " ".join(message.split())[:160]
        raise PythonShapeError("SYNTAX_ERROR", f"{type(exc).__name__}: {message}") from None
    except RecursionError:
        raise PythonShapeError("SYNTAX_ERROR", "Python expression exceeds parser depth") from None
    definitions = [
        node for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == "run"
    ]
    if not definitions or not isinstance(definitions[-1], ast.FunctionDef):
        raise PythonShapeError("SCHEMA_INVALID", "Candidate requires a top-level run function")
    args = definitions[-1].args
    positional = len(args.posonlyargs) + len(args.args)
    if not (
        positional - len(args.defaults) <= 3
        and (positional >= 3 or args.vararg is not None)
        and all(default is not None for default in args.kw_defaults)
    ):
        raise PythonShapeError("SCHEMA_INVALID", "run must accept three positional arguments")
    digest = sha256(raw).hexdigest()
    return CheckedCandidate(candidate.python, digest, f"code_{digest[:16]}")
