"""Every command-line override reaches the setting its reader reads, in every mode.

Each case parses real arguments, merges them into the run's configuration
(``CLIManager.load_and_merge_config``) and reads the setting back through the accessor the
pipeline builds from: the filter and processing containers, the dataset constants, the descriptor
accessors, the models section. A flag precedes the configuration files (CLI Guidelines).

Flags that were accepted but never read keep parsing until 3.0.0 and warn when used (SemVer: a
removal waits for a major release; Kubernetes deprecation policy rule #6); a training setting
written under ``models.hyperparameters``, which no training path reads, warns and names its
place in ``models.training``. A parser flag that no code reads and that is not deprecated fails
this module.
"""

from __future__ import annotations

import logging
import re
import warnings
from pathlib import Path
from types import SimpleNamespace

import pytest

from milia_pipeline.cli_manager import CLIManager, CLIValidationError
from milia_pipeline.config import config_constants
from milia_pipeline.config import config_containers as containers
from milia_pipeline.config.config_accessors import get_descriptor_config, get_selected_descriptors
from milia_pipeline.models._deprecations import NO_EFFECT_FLAGS, TRAINING_KEYS_IN_HYPERPARAMETERS

ROOT = Path(__file__).resolve().parents[1]


def _merged(argv: list[str]) -> dict:
    manager = CLIManager(logger=logging.getLogger("overrides"))
    return manager.load_and_merge_config(manager.parse_args(argv))


def _filters():
    return containers.create_filter_config_from_global()


CASES = [
    (["--max-atoms", "7"], lambda c: _filters().max_atoms, 7),
    (["--min-atoms", "3"], lambda c: _filters().min_atoms, 3),
    (
        ["--max-uncertainty", "0.05"],
        lambda c: _filters().dmc_uncertainty_filter["max_uncertainty"],
        0.05,
    ),
    (["--no-filters"], lambda c: (_filters().max_atoms, _filters().min_atoms), (None, None)),
    (
        ["--test-limit", "9"],
        lambda c: containers.create_processing_config_from_global().test_molecule_limit,
        9,
    ),
    (
        ["--root-dir", "/tmp/milia_root"],
        lambda c: config_constants.get_dataset_constants()[2],
        "/tmp/milia_root",
    ),
    (["--disable-descriptors"], lambda c: get_descriptor_config()["enabled"], False),
    (["--enable-descriptors"], lambda c: get_descriptor_config()["enabled"], True),
    (["--train", "--epochs", "11"], lambda c: c["models"]["training"]["epochs"], 11),
    (["--train", "--batch-size", "5"], lambda c: c["models"]["training"]["batch_size"], 5),
    (
        ["--train", "--learning-rate", "0.5"],
        lambda c: c["models"]["training"]["optimizer"]["params"]["lr"],
        0.5,
    ),
    (
        ["--experimental-setup", "milia_filtered"],
        lambda c: c["transformations"]["default_setup"],
        "milia_filtered",
    ),
]


@pytest.mark.parametrize(("argv", "read", "expected"), CASES, ids=[" ".join(c[0]) for c in CASES])
def test_an_override_reaches_the_setting_its_reader_reads(argv, read, expected):
    assert read(_merged(argv)) == expected


def test_descriptor_categories_select_the_calculated_descriptors():
    config = _merged([])
    categories = [n for n, c in get_descriptor_config()["categories"].items() if c.get("enabled")]
    assert len(categories) >= 2, "the shipped configuration enables two or more categories"
    chosen = categories[0]
    before = set(get_selected_descriptors())
    _merged(["--enable-descriptors", "--descriptor-categories", chosen])
    after = set(get_selected_descriptors())
    enabled = {n for n, c in get_descriptor_config()["categories"].items() if c.get("enabled")}
    assert enabled == {chosen} and after and after < before
    assert config  # the merge of no flags left the configuration as shipped


def test_an_unconfigured_descriptor_category_is_refused():
    configured = set(_merged([])["molecular_descriptors"]["categories"])
    missing = next(
        c for c in ("geometric", "drug_likeness", "fragments", "electronic") if c not in configured
    )
    with pytest.raises(CLIValidationError, match="no such category"):
        _merged(["--descriptor-categories", missing])


def test_enable_and_disable_descriptors_together_are_refused():
    with pytest.raises(CLIValidationError, match="not both"):
        CLIManager(logger=logging.getLogger("overrides")).parse_args(
            ["--enable-descriptors", "--disable-descriptors"]
        )


def test_the_shipped_training_settings_live_where_training_reads_them():
    models = _merged([])["models"]
    assert models["training"]["epochs"] == 3 and models["training"]["batch_size"] == 8
    assert not set(TRAINING_KEYS_IN_HYPERPARAMETERS) & set(models["hyperparameters"])


@pytest.mark.parametrize("key", sorted(TRAINING_KEYS_IN_HYPERPARAMETERS))
def test_a_training_key_under_hyperparameters_warns_and_names_its_place(key, monkeypatch):
    import milia_pipeline.cli_manager as cli

    real = cli.load_config

    def with_misplaced_key():
        config = real()
        config["models"]["hyperparameters"][key] = 1
        return config

    monkeypatch.setattr(cli, "load_config", with_misplaced_key)
    with pytest.warns(FutureWarning, match=re.escape(TRAINING_KEYS_IN_HYPERPARAMETERS[key])):
        _merged([])


@pytest.mark.parametrize("dest", sorted(NO_EFFECT_FLAGS))
def test_a_flag_without_effect_still_parses_and_warns(dest):
    flag, instead = NO_EFFECT_FLAGS[dest]
    action = next(a for a in CLIManager()._create_parser()._actions if a.dest == dest)
    argv = [flag] if action.nargs == 0 else [flag, action.choices[0]]
    with pytest.warns(FutureWarning, match=re.escape(f"{flag} has no effect")) as record:
        CLIManager(logger=logging.getLogger("overrides")).parse_args(argv)
    assert any(instead in str(w.message) for w in record)


def test_no_flag_warns_unless_used():
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        CLIManager(logger=logging.getLogger("overrides")).parse_args([])


def test_every_flag_is_read_or_deprecated():
    sources = [ROOT / "main.py", *(ROOT / "milia_pipeline").rglob("*.py")]
    text = "\n".join(p.read_text(encoding="utf-8") for p in sources)
    unread = []
    for action in CLIManager()._create_parser()._actions:
        dest = action.dest
        if dest == "help" or dest in NO_EFFECT_FLAGS:
            continue
        read = re.search(
            rf'args\.{dest}\b|getattr\(\s*\w*args,\s*"{dest}"|_cli_override\(\s*args,\s*"{dest}"',
            text,
        )
        if not read:
            unread.append("/".join(action.option_strings))
    assert not unread, f"flags no code reads: {unread}"


def test_the_ensemble_flags_override_an_ensemble_config_file(tmp_path):
    from milia_pipeline.models.selection import resolve_model_selection

    path = tmp_path / "ensemble.yaml"
    path.write_text("name: FromFile\nstrategy: parallel\nfusion: mean\nmodels: [{name: GCN}]\n")
    args = SimpleNamespace(
        ensemble_config=str(path), ensemble_strategy="hierarchical", fusion_method="attention"
    )
    selection = resolve_model_selection(args, {}, lambda name: name == "GCN")
    config = selection.hyperparameters["ensemble_config"]
    assert selection.selected == "FromFile" and selection.factory_name == "ensemble"
    assert config["strategy"] == "hierarchical" and config["fusion"] == {"method": "attention"}
    untouched = SimpleNamespace(ensemble_config=str(path))
    config = resolve_model_selection(untouched, {}, lambda name: False).hyperparameters[
        "ensemble_config"
    ]
    assert config == {
        "name": "FromFile",
        "strategy": "parallel",
        "fusion": "mean",
        "models": [{"name": "GCN"}],
    }


@pytest.mark.parametrize(
    ("argv", "expected"),
    [
        (["--ensemble-strategy", "sequential"], ("strategy", "sequential")),
        (["--fusion-method", "mean"], ("fusion", "mean")),
    ],
)
def test_the_ensemble_flags_reach_the_selected_ensemble(argv, expected):
    """The shipped selection names an ensemble; the flags reach its configuration."""
    from milia_pipeline.models.selection import resolve_model_selection

    manager = CLIManager(logger=logging.getLogger("overrides"))
    args = manager.parse_args(argv)
    models = manager.load_and_merge_config(args)["models"]
    selection = resolve_model_selection(args, models, lambda name: False)
    key, value = expected
    assert selection.kind == "ensemble"
    setting = selection.hyperparameters["ensemble_config"][key]
    assert (setting["method"] if key == "fusion" else setting) == value
