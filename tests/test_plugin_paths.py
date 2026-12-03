"""Plugin directories follow one rule in every plugin system, from any working directory.

The built-in container of each system (transform, descriptor, model) is package-relative and
added by ``include_builtin``; a configured path is ``~``-expanded, absolute as given, else
relative to the configuration root; a former resolution (the working directory for transform
and model plugins, the directory holding the package for descriptor plugins) still works with a
``DeprecationWarning`` until 2.0.0; an entry naming the built-in container is dropped
(``milia_pipeline.plugins._plugin_paths``). Each system is run from a working directory that is
not the project root.
"""

from __future__ import annotations

import logging
import warnings
from pathlib import Path

import pytest

import main
from milia_pipeline.config import config_accessors
from milia_pipeline.plugins import (
    get_descriptor_plugins_directory,
    get_model_plugins_directory,
    get_transform_plugins_directory,
)
from milia_pipeline.plugins._plugin_paths import (
    package_parent_base,
    package_parent_directory,
    resolve_plugin_paths,
    working_directory_base,
)

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def elsewhere(tmp_path, monkeypatch):
    """A working directory that is not the project root, and a configuration root beside it."""
    config_root = tmp_path / "project" / "configs"
    config_root.mkdir(parents=True)
    (config_root.parent / "my_plugins").mkdir()
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    monkeypatch.chdir(run_dir)
    return config_root


def test_a_relative_path_resolves_against_the_configuration_root(elsewhere):
    builtin = get_transform_plugins_directory()
    paths = resolve_plugin_paths(["../my_plugins"], elsewhere, builtin=builtin, kind="transform")
    assert paths == [builtin.resolve(), (elsewhere.parent / "my_plugins").resolve()]


def test_without_a_configuration_root_a_relative_path_uses_the_working_directory(elsewhere):
    (Path.cwd() / "here").mkdir()
    builtin = get_transform_plugins_directory()
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        paths = resolve_plugin_paths(["here"], None, builtin=builtin, include_builtin=False)
    assert paths == [(Path.cwd() / "here").resolve()]


def test_an_entry_naming_the_builtin_container_is_dropped(elsewhere, caplog):
    builtin = get_descriptor_plugins_directory()
    with caplog.at_level(logging.INFO):
        paths = resolve_plugin_paths([str(builtin)], elsewhere, builtin=builtin, kind="descriptor")
    assert paths == [builtin.resolve()]
    assert "names the built-in container" in caplog.text


def test_the_descriptor_former_base_warns_and_still_resolves(elsewhere):
    relative = get_descriptor_plugins_directory().resolve().relative_to(package_parent_directory())
    with pytest.warns(DeprecationWarning, match="the directory holding the milia_pipeline package"):
        paths = resolve_plugin_paths(
            [str(relative)],
            elsewhere,
            builtin=get_descriptor_plugins_directory(),
            include_builtin=False,
            legacy_bases=(package_parent_base(),),
            kind="descriptor",
        )
    assert paths == [get_descriptor_plugins_directory().resolve()]


def test_the_working_directory_former_base_warns_and_still_resolves(elsewhere):
    (Path.cwd() / "old_plugins").mkdir()
    with pytest.warns(DeprecationWarning, match="relative to the working directory"):
        paths = resolve_plugin_paths(
            ["old_plugins"],
            elsewhere,
            builtin=get_model_plugins_directory(),
            include_builtin=False,
            legacy_bases=(working_directory_base(),),
            kind="model",
        )
    assert paths == [(Path.cwd() / "old_plugins").resolve()]


def test_transform_discovery_from_another_directory_scans_the_builtin_and_user_paths(
    elsewhere, monkeypatch
):
    from milia_pipeline.config import config_loader

    config = {
        "plugins": {
            "enabled": True,
            "include_builtin": True,
            "plugin_paths": ["../my_plugins", "missing"],
            "auto_discover": True,
            "auto_validate": False,
        }
    }
    monkeypatch.setattr(config_loader, "load_config", lambda *a, **k: config)
    monkeypatch.setattr(config_loader, "get_config_root", lambda config_path=None: elsewhere)
    seen = {}

    def discover(paths, auto_validate=False):
        seen["paths"] = list(paths)
        return []

    monkeypatch.setattr(main.PluginRegistry, "discover_plugins", staticmethod(discover))
    main._discover_and_register_plugins(logging.getLogger("transform-plugins"))
    assert seen["paths"] == [
        get_transform_plugins_directory().resolve(),
        (elsewhere.parent / "my_plugins").resolve(),
    ]


def test_descriptor_discovery_from_another_directory_scans_the_builtin_and_user_paths(
    elsewhere, monkeypatch
):
    from milia_pipeline.config import config_loader
    from milia_pipeline.descriptors import descriptor_plugin_system

    monkeypatch.setattr(config_loader, "get_config_root", lambda config_path=None: elsewhere)
    monkeypatch.setattr(config_accessors, "_DESCRIPTOR_PLUGINS_DISCOVERED", False)
    seen = {}

    def discover(paths=None, auto_validate=False):
        seen["paths"] = list(paths)
        return []

    monkeypatch.setattr(descriptor_plugin_system, "discover_plugins", discover)
    config_accessors.ensure_descriptor_plugins_discovered(
        {"plugins": {"enabled": True, "include_builtin": True, "plugin_paths": ["../my_plugins"]}}
    )
    assert seen["paths"] == [
        get_descriptor_plugins_directory().resolve(),
        (elsewhere.parent / "my_plugins").resolve(),
    ]


def test_the_shipped_configurations_use_the_builtin_containers():
    import yaml

    transforms = yaml.safe_load((ROOT / "configs" / "plugins.yaml").read_text())["plugins"]
    descriptors = yaml.safe_load((ROOT / "configs" / "descriptors.yaml").read_text())[
        "molecular_descriptors"
    ]["plugins"]
    for section in (transforms, descriptors):
        assert section["include_builtin"] is True and section["plugin_paths"] == []
