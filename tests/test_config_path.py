"""One configuration per run: ``--config`` is the configuration every reader reads.

``main`` parses ``--config`` and the command line's overrides into ``CLIManager.config``; the rest
of MILIA (the accessors, the configuration constants, ``load_config()`` without a path) reads the
configuration of ``config_loader._get_default_config_path``. The two are one:

- ``--config`` sets the process's configuration (``config_loader.set_config_path``), so every
  reader reads it, not ``./configs``;
- a configuration has one cache entry whatever its spelling (``configs``, ``configs/``,
  ``./configs``, absolute), so the command line's overrides change the dictionary every reader gets;
- setting it clears what was read before (configuration and constants).

The configuration modules are imported in each test: a test elsewhere in the run may remove or
reload them, and the readers checked here are the ones a run imports now.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from milia_pipeline.exceptions import ConfigurationError

REPO_CONFIGS = Path(__file__).resolve().parents[1] / "configs"


@pytest.fixture(autouse=True)
def _restore_the_process_configuration(monkeypatch):
    """Each test starts and ends with no configuration set and empty caches."""
    from milia_pipeline.config.config_loader import set_config_path

    monkeypatch.chdir(REPO_CONFIGS.parent)
    set_config_path(None)
    yield
    set_config_path(None)


@pytest.fixture
def other_configs(tmp_path):
    """A copy of the shipped configuration whose dataset and Hartree factor differ."""
    configs = tmp_path / "other" / "configs"
    shutil.copytree(REPO_CONFIGS, configs)
    main_yaml = configs / "main.yaml"
    text = main_yaml.read_text()
    assert "dataset_type:" in text and "har2ev:" in text
    lines = []
    for line in text.splitlines():
        if line.startswith("dataset_type:"):
            line = 'dataset_type: "QM9"'
        elif line.strip().startswith("har2ev:"):
            line = line.split("har2ev:")[0] + "har2ev: 27.0"
        lines.append(line)
    main_yaml.write_text("\n".join(lines) + "\n")
    return configs


def test_every_reader_reads_the_configuration_set_for_the_run(other_configs):
    from milia_pipeline.config.config_accessors import get_dataset_type
    from milia_pipeline.config.config_constants import get_har2ev
    from milia_pipeline.config.config_loader import load_config, set_config_path

    assert get_dataset_type() == "DFT"  # ./configs, read before
    assert get_har2ev() != 27.0
    set_config_path(other_configs)
    assert load_config()["dataset_type"] == "QM9"
    assert get_dataset_type() == "QM9"  # the accessors
    assert get_har2ev() == 27.0  # the constants: what was read before is forgotten


def test_a_configuration_has_one_dictionary_whatever_its_spelling():
    from milia_pipeline.config.config_loader import load_config

    spellings = ["configs", "configs/", "./configs", str(REPO_CONFIGS)]
    loaded = [load_config(path) for path in spellings] + [load_config()]
    assert all(config is loaded[0] for config in loaded)


def test_the_command_lines_configuration_and_overrides_reach_every_reader(other_configs):
    from milia_pipeline.cli_manager import parse_cli_args
    from milia_pipeline.config.config_accessors import get_dataset_type
    from milia_pipeline.config.config_loader import load_config

    args, cli = parse_cli_args(["--config", str(other_configs), "--validate-config"])
    config = cli.load_and_merge_config(args)
    assert config is load_config()  # one dictionary: an override is seen by every reader
    assert get_dataset_type() == "QM9"


def test_a_configuration_that_does_not_exist_is_refused_when_read(tmp_path):
    from milia_pipeline.config.config_loader import load_config, set_config_path

    set_config_path(tmp_path / "missing")
    with pytest.raises(ConfigurationError, match="not found"):
        load_config()
    set_config_path(None)
    assert load_config()["dataset_type"] == "DFT"  # None returns to ./configs
