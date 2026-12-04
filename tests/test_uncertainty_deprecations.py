"""The uncertainty leftovers keep working with a deprecation until 2.0.0.

The filter stage (``filter_config.dmc_uncertainty_filter.max_uncertainty``) is the one way to exclude
a molecule by its uncertainty, and ``models.training.loss.sample_weighting`` the one way to weight by
it. ``FilterByDMCUncertainty``, ``detect_dmc_statistical_outliers`` and
``calculate_dmc_uncertainty_weights`` keep their behaviour and emit a ``FutureWarning`` naming the
replacement and the removal version (SemVer, PEP 387, scikit-learn's policy); the DMC handler still
stores ``uncertainty_weight``, ``relative_uncertainty`` and ``high_uncertainty``; the shipped
``milia_filtered`` setup no longer lists the transform, which never acted.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
import yaml
from torch_geometric.data import Data

ROOT = Path(__file__).resolve().parents[1]


def test_filter_by_dmc_uncertainty_warns_and_keeps_its_behaviour():
    from milia_pipeline.transformations.custom_transforms import FilterByDMCUncertainty

    with pytest.warns(
        FutureWarning, match="FilterByDMCUncertainty is deprecated.*2.0.0.*max_uncertainty"
    ):
        transform = FilterByDMCUncertainty(max_uncertainty=0.1, remove=False)
    graph = Data(x=torch.ones(3, 1), num_nodes=3, uncertainty=torch.tensor([0.5]))
    result = transform(graph)  # reads dmc_uncertainty, which no dataset sets: passes through
    assert not hasattr(result, "is_high_uncertainty")
    assert torch.equal(result.uncertainty, graph.uncertainty)


def test_detect_dmc_statistical_outliers_warns():
    from milia_pipeline.config.config_containers import DatasetConfig
    from milia_pipeline.config.data_refining import detect_dmc_statistical_outliers

    config = DatasetConfig(dataset_type="DMC", uncertainty_config={"uncertainty_field_name": "std"})
    with pytest.warns(
        FutureWarning, match="detect_dmc_statistical_outliers\\(\\) is deprecated.*2.0.0"
    ):
        result = detect_dmc_statistical_outliers(-40.0, 0.001, 0, dataset_config=config)
    assert "relative_uncertainty" in result


def test_calculate_dmc_uncertainty_weights_warns():
    from milia_pipeline.config.config_containers import DatasetConfig
    from milia_pipeline.config.data_refining import calculate_dmc_uncertainty_weights

    config = DatasetConfig(dataset_type="DMC", uncertainty_config={"uncertainty_field_name": "std"})
    with pytest.warns(FutureWarning, match="sample_weighting"):
        weights = calculate_dmc_uncertainty_weights([0.001, 0.002], dataset_config=config)
    assert len(weights) == 2


def test_the_handler_still_stores_the_deprecated_attributes():
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from test_handler_impl_dmc_unit import _make_dataset_config, _make_handler

    handler = _make_handler(
        dataset_config=_make_dataset_config(
            is_uncertainty_enabled=True, uncertainty_config={"uncertainty_field_name": "std"}
        )
    )
    graph = Data(x=torch.zeros(5, 1), y=torch.tensor([[-40.0]]))
    handler.add_dataset_extras(graph, {"std": 0.001}, 0, "InChI=1S/CH4/h1H4")
    for name in ("uncertainty", "uncertainty_weight", "relative_uncertainty", "high_uncertainty"):
        assert hasattr(graph, name), name


def test_no_shipped_setup_uses_the_deprecated_transform():
    setups = yaml.safe_load((ROOT / "configs" / "transformations.yaml").read_text())
    names = [
        step.get("name")
        for setup in setups["transformations"]["experimental_setups"].values()
        for step in (setup.get("transforms") or [])
    ]
    assert names and "FilterByDMCUncertainty" not in names
