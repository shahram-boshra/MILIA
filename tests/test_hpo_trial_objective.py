"""An HPO trial trains as standard training does, and a study keeps one training objective.

A trial's configuration is the run's ``models`` section with the trial's parameters applied by
category (``best_params.apply_best_params``, the final model's rule); the loss, optimizer, scheduler,
target scaling and sample weighting are built from its training section by
``training/components.py``, as standard training builds them (W&B Sweeps, KerasTuner, Ray Tune and
Hydra's sweepers keep the user's configuration and replace only the searched values). Cross-
validation folds build their model with the target selection, as standard training does. A study
records the training objective's definition (``milia.objective``) and refuses another, or finished
trials measured before it was recorded.
"""

from __future__ import annotations

import optuna
import pytest
import torch
from torch import nn
from torch_geometric.data import Data

from milia_pipeline.exceptions import HPOConfigurationError
from milia_pipeline.models.hpo import hpo_manager
from milia_pipeline.models.hpo.backends.optuna_backend import OptunaBackend
from milia_pipeline.models.hpo.hpo_config import HPOConfig
from milia_pipeline.models.hpo.hpo_manager import HPOManager
from milia_pipeline.models.training.components import (
    build_loss,
    build_optimizer,
    build_scheduler,
    objective_definition,
)

MODELS = {
    "hyperparameters": {"hidden_channels": 8, "num_layers": 2},
    "training": {
        "loss": {"name": "huber", "params": {"delta": 1.0}},
        "optimizer": {"name": "sgd", "params": {"lr": 0.05, "momentum": 0.9}},
        "scheduler": {"enabled": True, "name": "step_lr", "params": {"step_size": 5, "gamma": 0.5}},
        "target_scaling": "standard",
    },
}
SEARCH = {
    "optimizer": {"lr": {"type": "float", "low": 0.001, "high": 0.01, "log": True}},
    "loss": {"delta": {"type": "float", "low": 0.5, "high": 2.0}},
}


def _graphs(n=12):
    torch.manual_seed(0)
    return [
        Data(
            x=torch.randn(3, 4),
            edge_index=torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]]),
            y=torch.tensor([float(i)]),
        )
        for i in range(n)
    ]


def test_the_shared_builders_build_the_configured_components():
    training = MODELS["training"]
    model = nn.Linear(2, 1)
    optimizer = build_optimizer(model, training)
    assert isinstance(optimizer, torch.optim.SGD) and optimizer.defaults["momentum"] == 0.9
    assert isinstance(build_scheduler(optimizer, training), torch.optim.lr_scheduler.StepLR)
    loss = build_loss(training, "graph_regression")
    assert isinstance(loss, nn.HuberLoss) and loss.delta == 1.0


def test_the_objective_definition_excludes_searched_parameters():
    definition = objective_definition(MODELS, SEARCH)
    assert definition["loss"] == {"name": "huber", "params": {}}  # delta is searched
    assert definition["optimizer"] == {"name": "sgd", "params": {"momentum": 0.9}}
    assert definition["scheduler"]["name"] == "step_lr"
    assert definition["target_scaling"] == "standard"
    assert definition["sample_weighting"] is None


def test_a_search_space_category_standard_training_does_not_read_is_refused_before_trials():
    with pytest.raises(HPOConfigurationError, match="no place in standard training"):
        hpo_manager._check_search_space_categories({"model": {"hidden_channels": {}}})
    hpo_manager._check_search_space_categories(SEARCH)


def _optimize(monkeypatch, cv_folds=0):
    seen = []
    real_trainer = hpo_manager.Trainer

    def recording_trainer(**kwargs):
        seen.append(kwargs)
        return real_trainer(**kwargs)

    monkeypatch.setattr(hpo_manager, "Trainer", recording_trainer)
    monkeypatch.setattr(hpo_manager, "_configured_dataset_type", lambda: None)
    config = HPOConfig.from_dict(
        {
            "enabled": True,
            "n_trials": 1,
            "cv_folds": cv_folds,
            "pruner": {"type": "none"},
            "sampler": {"type": "random", "seed": 0},
            "study": {"study_name": "trial_objective", "direction": "minimize"},
            "task_type": "graph_regression",
            "search_space": SEARCH,
        }
    )
    manager = HPOManager(config)
    manager.optimize(
        model_name="GCN",
        dataset=_graphs(),
        base_hyperparameters=dict(MODELS["hyperparameters"]),
        trainer_kwargs={"max_epochs": 1, "batch_size": 4},
        config_dict=MODELS,
    )
    return manager, seen


@pytest.mark.parametrize("cv_folds", [0, 2])
def test_a_trial_trains_with_the_configured_components_and_its_values(monkeypatch, cv_folds):
    manager, seen = _optimize(monkeypatch, cv_folds)
    assert seen
    trial = manager.study.trials[0]
    for kwargs in seen:  # the trial, or each fold
        assert isinstance(kwargs["optimizer"], torch.optim.SGD)
        assert kwargs["optimizer"].defaults["momentum"] == 0.9  # configured, not searched
        assert kwargs["optimizer"].defaults["lr"] == pytest.approx(trial.params["optimizer.lr"])
        assert isinstance(kwargs["scheduler"], torch.optim.lr_scheduler.StepLR)
        assert isinstance(kwargs["loss_fn"], nn.HuberLoss)
        assert kwargs["loss_fn"].delta == pytest.approx(trial.params["loss.delta"])
        assert kwargs["target_scaling"] == "standard"
    assert manager.study.user_attrs["milia.objective"] == objective_definition(MODELS, SEARCH)


def test_folds_build_their_model_with_the_target_selection(monkeypatch):
    factory = hpo_manager.get_factory()
    calls = []
    real = factory.create_model_with_info

    def recording(**kwargs):
        calls.append(kwargs)
        return real(**kwargs)

    monkeypatch.setattr(factory, "create_model_with_info", recording)
    monkeypatch.setattr(hpo_manager, "get_factory", lambda: factory)
    _optimize(monkeypatch, cv_folds=2)
    assert calls and all("target_selection_config" in call for call in calls)


def _study_with_a_finished_trial(storage, name):
    study = optuna.create_study(study_name=name, storage=storage, direction="minimize")
    study.add_trial(
        optuna.trial.create_trial(
            params={"x": 0.5},
            distributions={"x": optuna.distributions.FloatDistribution(0, 1)},
            value=1.0,
        )
    )
    return study


def test_a_study_records_its_objective_and_refuses_another():
    storage = optuna.storages.InMemoryStorage()
    backend = OptunaBackend()
    definition = objective_definition(MODELS, SEARCH)
    study = backend.create_study("one", "minimize", storage=storage, objective=definition)
    assert study.user_attrs["milia.objective"] == definition
    backend.create_study("one", "minimize", storage=storage, objective=definition)  # same: ok
    other = objective_definition(
        {**MODELS, "training": {**MODELS["training"], "target_scaling": None}}
    )
    with pytest.raises(HPOConfigurationError, match="another training objective"):
        backend.create_study("one", "minimize", storage=storage, objective=other)


def test_finished_trials_measured_before_the_record_are_refused():
    storage = optuna.storages.InMemoryStorage()
    _study_with_a_finished_trial(storage, "old")
    with pytest.raises(HPOConfigurationError, match="records no training objective"):
        OptunaBackend().create_study(
            "old", "minimize", storage=storage, objective=objective_definition(MODELS)
        )
