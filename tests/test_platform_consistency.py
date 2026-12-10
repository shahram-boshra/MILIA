"""The torch / PyG platform is declared once and repeated consistently.

The accelerator extras pin torch and its compiled PyG companions; each extra resolves them from its own
PyTorch index and PyG wheel page; Dependabot must reach the same PyG pages; docker-publish builds only
declared variants. (The Dockerfile's ``ACCEL`` default is not read here: ``.dockerignore`` keeps the
Dockerfile out of the test image, and ``uv sync --locked --extra ${ACCEL}`` plus ``verify_build.py --accel``
already fail the build for an undeclared or mismatched variant.) A torch upgrade that misses one of
these places locks or builds against the wrong wheels, so every copy is checked against the extras.

PyG names its wheel page after the minor's ``.0`` release for every patch of it ("PyTorch 2.12.*:
``${TORCH}=2.12.0``", PyG installation docs).
"""

from __future__ import annotations

import json
import re
import tomllib
from pathlib import Path

import pytest
import yaml
from packaging.requirements import Requirement

REPO = Path(__file__).resolve().parents[1]
PYPROJECT = tomllib.loads((REPO / "pyproject.toml").read_text())
COMPILED_STACK = {"torch", "pyg-lib", "torch-scatter", "torch-sparse"}


def _accelerators() -> list[str]:
    (group,) = PYPROJECT["tool"]["uv"]["conflicts"]
    return [entry["extra"] for entry in group]


def _pins(extra: str) -> dict[str, str]:
    pins = {}
    for line in PYPROJECT["project"]["optional-dependencies"][extra]:
        requirement = Requirement(line)
        (specifier,) = requirement.specifier
        assert specifier.operator == "==", line
        pins[requirement.name] = specifier.version
    return pins


def _torch_minor() -> str:
    major, minor, _ = _pins("cpu")["torch"].split(".")
    return f"{major}.{minor}"


def _index_urls() -> dict[str, str]:
    return {index["name"]: index["url"] for index in PYPROJECT["tool"]["uv"]["index"]}


ACCELERATORS = _accelerators()


def test_accelerators_are_cpu_and_cuda_variants():
    assert ACCELERATORS[0] == "cpu"
    assert all(re.fullmatch(r"cu\d{3}", accel) for accel in ACCELERATORS[1:])


@pytest.mark.parametrize("accel", ACCELERATORS)
def test_every_accelerator_pins_the_same_compiled_stack(accel):
    assert _pins(accel) == _pins("cpu")
    assert set(_pins(accel)) == COMPILED_STACK


def test_lock_wide_torch_constraint_matches_the_extras():
    # A sync without an accelerator extra resolves torch from PyPI through torchmetrics; the
    # constraint keeps that resolution on the same release as the extras.
    assert PYPROJECT["tool"]["uv"]["constraint-dependencies"] == [f"torch=={_pins('cpu')['torch']}"]


def test_index_urls_follow_the_torch_pin():
    expected = {}
    for accel in ACCELERATORS:
        expected[f"pytorch-{accel}"] = f"https://download.pytorch.org/whl/{accel}"
        expected[f"pyg-{accel}"] = f"https://data.pyg.org/whl/torch-{_torch_minor()}.0+{accel}.html"
    assert _index_urls() == expected


def test_each_compiled_package_comes_from_its_accelerator_index():
    sources = PYPROJECT["tool"]["uv"]["sources"]
    for package in COMPILED_STACK:
        prefix = "pytorch" if package == "torch" else "pyg"
        assert sources[package] == [
            {"index": f"{prefix}-{accel}", "extra": accel} for accel in ACCELERATORS
        ], package


def test_dependabot_reaches_exactly_the_pyg_indexes():
    dependabot = yaml.safe_load((REPO / ".github" / "dependabot.yml").read_text())
    pyg_urls = {name: url for name, url in _index_urls().items() if name.startswith("pyg-")}
    registries = {name: entry["url"] for name, entry in dependabot["registries"].items()}
    assert registries == pyg_urls
    (uv_update,) = [u for u in dependabot["updates"] if u["package-ecosystem"] == "uv"]
    assert sorted(uv_update["registries"]) == sorted(pyg_urls)
    ignored = {entry["dependency-name"] for entry in uv_update["ignore"]}
    assert COMPILED_STACK | {"torch-geometric"} <= ignored


def test_docker_publish_builds_only_declared_variants():
    workflow = (REPO / ".github" / "workflows" / "docker-publish.yml").read_text()
    lists = re.findall(r"echo '(?:accel|gpu)=(\[[^']*\])'", workflow)
    assert lists, "variant lists not found in docker-publish.yml"
    built = {accel for found in lists for accel in json.loads(found)}
    assert built <= set(ACCELERATORS)
    assert set(ACCELERATORS) <= built


UV_WORKFLOWS = ("ci.yml", "release.yml")
DOCKERFILE = REPO / "Dockerfile"


def _uv_floor() -> str:
    floor = PYPROJECT["tool"]["uv"]["required-version"]
    assert floor.startswith(">="), floor
    return floor.removeprefix(">=")


@pytest.mark.parametrize("workflow", UV_WORKFLOWS)
def test_workflows_pin_the_uv_that_writes_the_lock(workflow):
    text = (REPO / ".github" / "workflows" / workflow).read_text()
    versions = re.findall(r'^\s*version:\s*"([^"]+)"', text, flags=re.MULTILINE)
    assert versions, f"no setup-uv version in {workflow}"
    assert set(versions) == {_uv_floor()}


@pytest.mark.skipif(
    not DOCKERFILE.exists(), reason=".dockerignore keeps the Dockerfile out of the test image"
)
def test_dockerfile_pins_the_uv_that_writes_the_lock():
    match = re.search(r"^ARG UV_VERSION=(\S+)", DOCKERFILE.read_text(), flags=re.MULTILINE)
    assert match and match.group(1) == _uv_floor()


def _dev_pin(name: str) -> str:
    for line in PYPROJECT["project"]["optional-dependencies"]["dev"]:
        requirement = Requirement(line)
        if requirement.name == name:
            (specifier,) = requirement.specifier
            assert specifier.operator == "==", line
            return specifier.version
    raise AssertionError(f"{name} is not pinned in the dev extra")


def test_ruff_is_one_version_in_the_dev_extra_pre_commit_and_ci():
    # Dependabot bumps the dev-extra pin alone; local hooks, CI's lint job and the extra must run the
    # same Ruff, or a format change passes in one place and fails in another.
    pin = _dev_pin("ruff")
    hooks = yaml.safe_load((REPO / ".pre-commit-config.yaml").read_text())
    (rev,) = [repo["rev"] for repo in hooks["repos"] if repo["repo"].endswith("/ruff-pre-commit")]
    assert rev == f"v{pin}"
    ci = (REPO / ".github" / "workflows" / "ci.yml").read_text()
    versions = re.findall(r"uvx ruff@(\S+)", ci)
    assert versions, "no uvx ruff@<version> in ci.yml"
    assert set(versions) == {pin}
