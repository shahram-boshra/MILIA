"""Known-failure baseline of the contract tests.

``contract_known_failures.json`` lists every contract case that fails on ``main`` today: the
exception it raises, its first line and the change that removes it. Each listed case runs as a
strict ``xfail`` with that exception type, so a case that starts passing fails until its entry is
removed, a listed case failing for another reason fails, and an unlisted failure fails.
"""

from __future__ import annotations

import builtins
import importlib
import json
import os
import re
from pathlib import Path
from typing import Any

import pytest

BASELINE = Path(__file__).with_name("contract_known_failures.json")
# The changes that remove today's known failures; an entry owned by anything else is refused
OWNERS = frozenset(f"F{number}" for number in range(165, 175))
# Set to a file path to record every contract outcome as one JSON line (baseline maintenance)
REPORT_ENV = "MILIA_CONTRACT_REPORT"

_ADDRESS = re.compile(r"0x[0-9a-fA-F]+")
_TEMPORARY = re.compile(r"/tmp/[^\s'\"]+")


class AfterFailure(AssertionError):
    """A property not checked because an earlier property of the same case failed."""


class WorkerFailure(RuntimeError):
    """A failure in the contract worker process whose exception pickle cannot carry back: its
    type, message and traceback as text."""


def load() -> dict[str, Any]:
    return json.loads(BASELINE.read_text(encoding="utf-8"))


def exception_type(name: str) -> type[BaseException]:
    """``RuntimeError`` (a builtin) or ``package.module.Class``."""
    if "." not in name:
        found = getattr(builtins, name, None)
        if isinstance(found, type) and issubclass(found, BaseException):
            return found
        raise ValueError(f"unknown builtin exception {name!r}")
    module, _, attribute = name.rpartition(".")
    found = getattr(importlib.import_module(module), attribute)
    if not (isinstance(found, type) and issubclass(found, BaseException)):
        raise ValueError(f"{name!r} is not an exception type")
    return found


def type_name(error: BaseException) -> str:
    cls = type(error)
    if getattr(builtins, cls.__name__, None) is cls:
        return cls.__name__
    return f"{cls.__module__}.{cls.__qualname__}"


def reason(error: BaseException) -> str:
    """First line of the message, without addresses or temporary paths (stable across runs)."""
    text = str(error).strip().splitlines()[0] if str(error).strip() else ""
    return _TEMPORARY.sub("<tmp>", _ADDRESS.sub("<addr>", text))[:200]


def marks(case_id: str, known: dict[str, dict[str, str]]) -> list:
    entry = known.get(case_id)
    if entry is None:
        return []
    return [
        pytest.mark.xfail(
            strict=True,
            raises=exception_type(entry["raises"]),
            reason=f"{entry['owner']}: {entry['reason']}",
        )
    ]


def record(case_id: str, error: BaseException | None, skipped: str | None = None) -> None:
    """Append the outcome to the report file when ``MILIA_CONTRACT_REPORT`` names one."""
    target = os.environ.get(REPORT_ENV)
    if not target:
        return
    line = {"case": case_id, "outcome": "passed"}
    if skipped is not None:
        line = {"case": case_id, "outcome": "skipped", "reason": skipped}
    elif error is not None:
        line = {
            "case": case_id,
            "outcome": "failed",
            "raises": type_name(error),
            "reason": reason(error),
        }
    with open(target, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(line, sort_keys=True) + "\n")
