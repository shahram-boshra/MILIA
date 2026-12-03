"""The uncertainty threshold excludes a molecule in the filter stage, from the run's configuration.

DMC's ``std`` is the statistical error bar of ``Etot`` in Hartree (VQM24, Table III). The dataset's
``dmc_config.uncertainty_handling`` section reaches the pipeline's dataset configuration, so the
handler stores each molecule's ``uncertainty``; ``filter_config.dmc_uncertainty_filter.max_uncertainty``
(``--max-uncertainty``) excludes a molecule above it as a filtered molecule (``pre_filter``
semantics), whatever ``use_for_loss_weighting`` says. The former
``uncertainty_handling.max_uncertainty_threshold`` applies through the same filter with a
``FutureWarning`` until 2.0.0; both set and different is refused. A dataset without a per-molecule
uncertainty ignores the setting with one warning.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import pytest
import torch
from torch_geometric.data import Data

from milia_pipeline.cli_manager import CLIManager
from milia_pipeline.config import config_containers as containers
from milia_pipeline.config.config_containers import DatasetConfig, FilterConfig
from milia_pipeline.exceptions import ConfigurationError, MoleculeFilterRejectedError
from milia_pipeline.models import _deprecations
from milia_pipeline.molecules import molecule_filters
from milia_pipeline.molecules.molecule_filters import (
    apply_pre_filters,
    apply_uncertainty_threshold_filter,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_handler_impl_dmc_unit import _make_dataset_config, _make_handler  # noqa: E402

LOG = logging.getLogger("uncertainty-filter")
UNCERTAINTY = {"uncertainty_field_name": "std", "uncertainty_weighting": "inverse_variance"}
DMC = DatasetConfig(dataset_type="DMC", uncertainty_config=UNCERTAINTY)


def _graph(std: float | None) -> Data:
    data = Data(x=torch.zeros(5, 1), edge_index=torch.zeros((2, 0), dtype=torch.long))
    data.num_nodes = 5
    if std is not None:
        data.uncertainty = torch.tensor([std])
    return data


def _filter(threshold: float | None) -> FilterConfig:
    return FilterConfig(dmc_uncertainty_filter={"max_uncertainty": threshold})


def test_a_molecule_above_the_threshold_is_excluded_as_filtered():
    with pytest.raises(MoleculeFilterRejectedError) as rejected:
        apply_uncertainty_threshold_filter(_graph(2e-3), DMC, _filter(1e-3), LOG)
    assert rejected.value.filter_name == "max_uncertainty"
    apply_uncertainty_threshold_filter(_graph(1e-3), DMC, _filter(1e-3), LOG)  # at it: kept
    apply_uncertainty_threshold_filter(_graph(4e-4), DMC, _filter(1e-3), LOG)


@pytest.mark.parametrize("std", [None, float("nan")])
def test_an_uncertainty_that_cannot_be_compared_is_excluded(std):
    with pytest.raises(MoleculeFilterRejectedError, match="no finite uncertainty"):
        apply_uncertainty_threshold_filter(_graph(std), DMC, _filter(1e-3), LOG)


def test_without_a_threshold_nothing_is_excluded():
    apply_uncertainty_threshold_filter(_graph(1.0), DMC, FilterConfig(), LOG)
    apply_uncertainty_threshold_filter(_graph(1.0), DMC, _filter(None), LOG)


def test_the_dmc_handler_s_uncertainty_is_filtered_by_the_pre_filters():
    """The probe of F131 Step 0: on main this molecule passed every filter."""
    handler = _make_handler(
        dataset_config=_make_dataset_config(
            is_uncertainty_enabled=True, uncertainty_config=UNCERTAINTY
        )
    )
    raw = {"Etot": -40.0, "std": 0.2, "inchi": "InChI=1S/CH4/h1H4"}
    graph = _graph(None)
    graph.y = torch.tensor([[-40.0]])
    handler.add_dataset_extras(graph, raw, 0, raw["inchi"])
    with pytest.raises(MoleculeFilterRejectedError, match="exceeds max_uncertainty=0.05"):
        apply_pre_filters(graph, DMC, _filter(0.05), LOG, handler)


def test_a_threshold_is_not_a_validity_check_in_the_handler():
    config = {**UNCERTAINTY, "max_uncertainty_threshold": 1e-3}
    handler = _make_handler(
        dataset_config=_make_dataset_config(is_uncertainty_enabled=True, uncertainty_config=config)
    )
    handler._validate_uncertainty_data({"std": 2e-3}, 0, "InChI=1S/CH4/h1H4")  # no error


def test_a_dataset_without_uncertainty_warns_once_that_the_setting_has_no_effect(caplog):
    molecule_filters._NO_EFFECT_WARNED.clear()
    dft = DatasetConfig(dataset_type="DFT")
    with caplog.at_level(logging.WARNING):
        for _ in range(3):
            molecule_filters.validate_filter_configuration(dft, _filter(1e-3), LOG)
            apply_uncertainty_threshold_filter(_graph(1.0), dft, _filter(1e-3), LOG)
    assert caplog.text.count("max_uncertainty has no effect") == 1


def test_the_uncertainty_is_kept_whether_or_not_it_weights_the_loss():
    config = DatasetConfig(
        dataset_type="DMC", uncertainty_config={**UNCERTAINTY, "use_for_loss_weighting": False}
    )
    assert config.is_uncertainty_enabled is True
    assert config.validate_handler_compatibility() == (True, [])


@pytest.fixture
def dmc_run():
    """The run's configuration (one dictionary for every reader) switched to DMC."""

    def merged(argv: list[str], **uncertainty) -> dict:
        _deprecations._WARNED.clear()
        manager = CLIManager(logger=LOG)
        config = manager.load_and_merge_config(manager.parse_args(argv))
        config["dataset_type"] = "DMC"
        config.setdefault("dmc_config", {})["uncertainty_handling"] = {**UNCERTAINTY, **uncertainty}
        return config

    return merged


def test_the_pipeline_dataset_configuration_reads_the_dmc_uncertainty_section(dmc_run):
    dmc_run([], use_for_loss_weighting=False)
    config = containers.create_dataset_config_from_global()
    assert config.dataset_type == "DMC"
    assert config.uncertainty_config["uncertainty_field_name"] == "std"
    assert config.is_uncertainty_enabled is True


def test_max_uncertainty_from_the_command_line_reaches_the_filter(dmc_run):
    dmc_run(["--max-uncertainty", "0.002"])
    assert containers.create_filter_config_from_global().dmc_uncertainty_filter == {
        "max_uncertainty": 0.002
    }


def test_the_deprecated_dataset_threshold_applies_through_the_filter_and_warns_once(dmc_run):
    dmc_run([], max_uncertainty_threshold=0.003)
    with pytest.warns(FutureWarning, match="max_uncertainty_threshold"):
        first = containers.create_filter_config_from_global()
    assert first.dmc_uncertainty_filter == {"max_uncertainty": 0.003}
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        again = containers.create_filter_config_from_global()  # once per process
    assert again.dmc_uncertainty_filter == {"max_uncertainty": 0.003}


def test_two_different_thresholds_are_refused(dmc_run):
    dmc_run(["--max-uncertainty", "0.002"], max_uncertainty_threshold=0.003)
    with pytest.warns(FutureWarning), pytest.raises(ConfigurationError, match="Two uncertainty"):
        containers.create_filter_config_from_global()
