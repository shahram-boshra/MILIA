"""Every deprecation names one removal release, and that release is still ahead.

``milia_pipeline._deprecation_policy.REMOVAL_VERSION`` is the release that removes MILIA's deprecated
functionality (Semantic Versioning 2.0.0 FAQ: removal in a major release after at least one minor
release that carries the deprecation). A module's own ``*_REMOVAL_VERSION`` constant must take its
value from it, and no warning, help text, comment or document may promise a removal in a release
the running version has already reached: shipping that release without the removal would leave a
false promise.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest
from packaging.version import Version

import milia_pipeline
from milia_pipeline._deprecation_policy import REMOVAL_VERSION

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "milia_pipeline"
# Texts that state removal releases to users (the changelog records history and is left out)
DOCUMENTS = [
    *sorted(PACKAGE.rglob("*.py")),
    *sorted(PACKAGE.rglob("*.md")),
    *sorted((ROOT / "configs").rglob("*.yaml")),
    *sorted((ROOT / "docs").rglob("*.md")),
    ROOT / "README.md",
    ROOT / "QUICKSTART.md",
    ROOT / "osv-scanner.toml",
]
# "removed in MILIA 3.0.0", "removal in 3.0.0", "until 3.0.0", "from MILIA 3.0.0 ..."
PROMISE = re.compile(
    r"\b(?:removed|removal|remove|until|from)\s+(?:in\s+)?(?:MILIA\s+)?v?(\d+\.\d+\.\d+)\b",
    re.IGNORECASE,
)


def test_the_removal_release_is_a_later_major_release():
    removal, running = Version(REMOVAL_VERSION), Version(milia_pipeline.__version__)
    assert removal.major > running.major, (REMOVAL_VERSION, milia_pipeline.__version__)
    assert (removal.minor, removal.micro) == (0, 0)


def _removal_constants() -> list[tuple[Path, int, ast.expr]]:
    found = []
    for path in sorted(PACKAGE.rglob("*.py")):
        if path.name == "_deprecation_policy.py":
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name) and target.id.endswith("REMOVAL_VERSION"):
                        found.append((path, node.lineno, node.value))
    return found


def test_every_removal_constant_reads_the_policy():
    constants = _removal_constants()
    assert constants, "no *_REMOVAL_VERSION constant found"
    literal = [
        f"{path.relative_to(ROOT)}:{line}"
        for path, line, value in constants
        if not isinstance(value, ast.Name)
    ]
    assert not literal, f"set from a literal instead of the policy's REMOVAL_VERSION: {literal}"


@pytest.mark.parametrize("path", DOCUMENTS, ids=lambda p: str(p.relative_to(ROOT)))
def test_no_text_promises_a_removal_in_a_reached_release(path):
    running = Version(milia_pipeline.__version__)
    stale = [
        f"{number}: {match.group(0)}"
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
        for match in PROMISE.finditer(line)
        if Version(match.group(1)) <= running
    ]
    assert not stale, stale
