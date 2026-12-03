"""Per-molecule loss weights from each label's uncertainty weigh the training loss only.

``models.training.loss.sample_weighting`` (off by default): molecule i weighs 1/(σᵢ² + τ²) and each
batch's loss is the weighted mean Σwᵢlᵢ/Σwᵢ (scale-free); ``val_loss`` and the metrics stay
unweighted. Scope: graph regression, one target, ``mse`` or ``rmse``, a dataset with a per-molecule
uncertainty; anything else is refused before training. The dataset keys
``use_for_loss_weighting`` and ``uncertainty_weighting`` never took effect: they warn and are never
mapped onto the training setting.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import pytest
import torch
import yaml
from torch import nn
from torch_geometric.data import Batch, Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import global_mean_pool

from milia_pipeline.exceptions import ConfigurationError
from milia_pipeline.models.training.loss_functions import RMSELoss
from milia_pipeline.models.training.sample_weighting import (
    SampleWeighting,
    resolve_sample_weighting,
)
from milia_pipeline.models.training.trainer import Trainer

ROOT = Path(__file__).resolve().parents[1]
SIGMA = [0.0002, 0.0005, 0.001, 0.005]  # Hartree, the span of the DMC file's std


def _graphs(sigma=SIGMA):
    return [
        Data(
            x=torch.tensor([[float(i)]]),
            edge_index=torch.zeros((2, 0), dtype=torch.long),
            y=torch.tensor([float(2 * i)]),
            uncertainty=torch.tensor([s]),
        )
        for i, s in enumerate(sigma)
    ]


def _batch(sigma=SIGMA):
    return Batch.from_data_list(_graphs(sigma))


OUT = torch.tensor([[1.0], [1.0], [1.0], [1.0]])
TARGET = torch.tensor([[0.0], [2.0], [4.0], [6.0]])


def test_the_loss_is_the_batch_weighted_mean_of_squared_errors():
    weighting = SampleWeighting("inverse_variance", 0.0, root=False)
    w = 1.0 / torch.tensor(SIGMA, dtype=torch.float64) ** 2
    squared = ((OUT - TARGET) ** 2).reshape(-1).double()
    expected = float((w * squared).sum() / w.sum())
    assert float(weighting.loss(OUT, TARGET, _batch())) == pytest.approx(expected, rel=1e-6)
    root = SampleWeighting("inverse_variance", 0.0, root=True)
    assert float(root.loss(OUT, TARGET, _batch())) == pytest.approx(expected**0.5, rel=1e-6)


def test_the_weighted_mean_does_not_depend_on_the_uncertainty_s_units():
    weighting = SampleWeighting("inverse_variance", 0.0, root=False)
    in_hartree = weighting.loss(OUT, TARGET, _batch())
    in_millihartree = weighting.loss(OUT, TARGET, _batch([s * 1000 for s in SIGMA]))
    assert float(in_hartree) == pytest.approx(float(in_millihartree), rel=1e-5)


def test_additional_variance_keeps_small_uncertainties_from_dominating():
    unweighted = float(nn.MSELoss()(OUT, TARGET))
    pure = float(SampleWeighting("inverse_variance", 0.0, root=False).loss(OUT, TARGET, _batch()))
    flat = float(SampleWeighting("inverse_variance", 1.0, root=False).loss(OUT, TARGET, _batch()))
    assert pure < 1.5  # dominated by the molecule with the smallest σ (squared error 1)
    assert flat == pytest.approx(unweighted, rel=1e-4)  # σ² ≤ 2.5e-5 against τ² = 1


class _Pooled(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(1, 1)

    def forward(self, x, edge_index, batch=None):
        return self.linear(global_mean_pool(x, batch))


def test_the_training_loss_is_weighted_and_val_loss_is_not():
    loader = DataLoader(_graphs(), batch_size=4)

    def trainer(weighting):
        torch.manual_seed(0)
        model = _Pooled()
        return Trainer(
            model=model,
            train_loader=loader,
            val_loader=loader,
            loss_fn=nn.MSELoss(),
            optimizer=torch.optim.SGD(model.parameters(), lr=0.0),
            model_info={"task_type": "graph_regression", "out_channels": 1},
            device="cpu",
            sample_weighting=weighting,
        )

    weighted = trainer(SampleWeighting("inverse_variance", 0.0, root=False))
    plain = trainer(None)
    train_weighted, train_plain = weighted._train_epoch(), plain._train_epoch()
    assert train_weighted["train_loss"] != pytest.approx(train_plain["train_loss"])
    val_weighted, val_plain = weighted._validate_epoch(), plain._validate_epoch()
    assert val_weighted["val_loss"] == pytest.approx(val_plain["val_loss"])


def _resolve(**overrides):
    arguments = {
        "training_config": {"loss": {"name": "mse", "sample_weighting": {"enabled": True}}},
        "loss_fn": nn.MSELoss(),
        "task_type": "graph_regression",
        "out_channels": 1,
        "dataset_type": "DMC",
        "sample_graph": _graphs()[0],
    }
    arguments.update(overrides)
    return resolve_sample_weighting(**arguments)


def test_weighting_is_off_unless_enabled():
    assert _resolve(training_config={"loss": {"name": "mse"}}) is None
    assert _resolve(training_config={"loss": {"sample_weighting": {"enabled": False}}}) is None


def test_an_enabled_weighting_in_scope_resolves():
    weighting = _resolve()
    assert weighting == SampleWeighting("inverse_variance", 0.0, root=False)
    assert _resolve(loss_fn=RMSELoss()).root is True
    assert weighting.record()["applies_to"] == "training loss"


@pytest.mark.parametrize(
    ("overrides", "reason"),
    [
        ({"task_type": "graph_classification"}, "not graph-level regression"),
        ({"task_type": "node_regression"}, "not graph-level regression"),
        ({"out_channels": 2}, "more than one target column"),
        ({"loss_fn": nn.L1Loss()}, "the loss is L1Loss"),
        ({"loss_fn": nn.HuberLoss()}, "the loss is HuberLoss"),
        ({"dataset_type": "DFT"}, "no per-molecule uncertainty"),
        ({"sample_graph": Data(x=torch.zeros(1, 1))}, "carry no 'uncertainty'"),
    ],
)
def test_weighting_outside_its_scope_is_refused_with_the_reason(overrides, reason):
    with pytest.raises(ConfigurationError, match=reason):
        _resolve(**overrides)


@pytest.mark.parametrize(
    "section",
    [
        {"enabled": True, "strategy": "uniform"},
        {"enabled": True, "additional_variance": -1.0},
        {"enabled": True, "additional_variance": True},
    ],
)
def test_an_invalid_setting_is_refused(section):
    with pytest.raises(ConfigurationError):
        _resolve(training_config={"loss": {"sample_weighting": section}})


def test_the_dataset_s_loss_weighting_keys_warn_once_and_never_switch_weighting_on(monkeypatch):
    from milia_pipeline.config import config_accessors
    from milia_pipeline.config import config_containers as containers
    from milia_pipeline.models import _deprecations

    _deprecations._WARNED.clear()
    section = {"uncertainty_field_name": "std", "use_for_loss_weighting": True}
    monkeypatch.setattr(config_accessors, "get_uncertainty_config", lambda *a, **k: section)
    with pytest.warns(FutureWarning, match="use_for_loss_weighting"):
        containers.create_dataset_config_from_global()
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        containers.create_dataset_config_from_global()  # once per process
    assert _resolve(training_config={"loss": {"name": "mse"}}) is None


def test_the_shipped_configurations():
    models = yaml.safe_load((ROOT / "configs" / "models.yaml").read_text())["models"]
    assert models["training"]["loss"]["sample_weighting"] == {
        "enabled": False,
        "strategy": "inverse_variance",
        "additional_variance": 0.0,
    }
    dmc = yaml.safe_load((ROOT / "configs" / "datasets" / "dmc.yaml").read_text())
    section = dmc["dmc_config"]["uncertainty_handling"]
    assert "use_for_loss_weighting" not in section and "uncertainty_weighting" not in section
    assert section["uncertainty_field_name"] == "std"
