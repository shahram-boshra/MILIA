"""An HPO study's final model is trained by standard training with the best parameters.

``milia --train --hpo`` applies the study's best parameters (``<category>.<name>``) to a copy of the
configuration where standard training reads each category (``best_params.apply_best_params``) and
runs ``_run_standard_training``: the final checkpoint records what any training records. A failed
final training fails the run. ``HPOManager.train_final_model`` (a second training path) is
deprecated until 3.0.0.
"""

from __future__ import annotations

from unittest.mock import MagicMock, Mock, patch

import pytest

from milia_pipeline.exceptions import HPOConfigurationError, HPOError
from milia_pipeline.models.hpo.best_params import BEST_PARAM_TARGETS, apply_best_params

MODELS = {
    "hyperparameters": {"hidden_channels": 64, "dropout": 0.1},
    "training": {
        "epochs": 3,
        "batch_size": 8,
        "optimizer": {"name": "adam", "params": {"lr": 0.001, "weight_decay": 0.0001}},
        "scheduler": {"name": "reduce_on_plateau", "params": {"factor": 0.5}},
    },
}


def test_each_category_lands_where_standard_training_reads_it():
    final = apply_best_params(
        MODELS,
        {
            "hyperparameters.hidden_channels": 128,
            "optimizer.lr": 0.01,
            "scheduler.factor": 0.2,
            "loss.delta": 2.0,
            "training.batch_size": 16,
        },
    )
    assert final["hyperparameters"] == {"hidden_channels": 128, "dropout": 0.1}
    assert final["training"]["optimizer"]["params"] == {"lr": 0.01, "weight_decay": 0.0001}
    assert final["training"]["scheduler"]["params"] == {"factor": 0.2}
    assert final["training"]["loss"]["params"] == {"delta": 2.0}
    assert final["training"]["batch_size"] == 16 and final["training"]["epochs"] == 3


def test_the_run_configuration_is_not_modified():
    apply_best_params(MODELS, {"optimizer.lr": 0.5, "training.epochs": 9})
    assert MODELS["training"]["optimizer"]["params"]["lr"] == 0.001
    assert MODELS["training"]["epochs"] == 3


def test_final_training_epochs_sets_the_final_model_epochs():
    assert apply_best_params(MODELS, {}, final_epochs=7)["training"]["epochs"] == 7
    assert apply_best_params(MODELS, {})["training"]["epochs"] == 3


@pytest.mark.parametrize("key", ["architecture.depth", "lr"])
def test_a_parameter_standard_training_does_not_read_is_refused(key):
    with pytest.raises(HPOConfigurationError, match="no place in standard training"):
        apply_best_params(MODELS, {key: 1})
    assert "hyperparameters" in BEST_PARAM_TARGETS


def _hpo_run(final_status: int, model_name: str = "GCN", models: dict | None = None):
    import main
    from milia_pipeline.models.hpo.hpo_config import StudyConfig

    args = Mock(
        model_name=model_name,
        resume_study=None,
        hpo_worker=None,
        hpo_finalize=False,
        mode=None,  # the model selection flags (default None, cli_manager.py)
        ensemble_config=None,
        ensemble_strategy=None,
        fusion_method=None,
        architecture_config=None,
    )
    manager = MagicMock()
    manager.optimize.return_value = {"optimizer.lr": 0.01}
    manager.best_params = {"optimizer.lr": 0.01, "hyperparameters.hidden_channels": 32}
    manager.get_best_value.return_value = 0.1
    config = {"models": {"hpo": {}, "training": {"final_training_epochs": 5}, **(models or {})}}
    with (
        patch("main.HPOConfig") as hpo_config_cls,
        patch("main.HPOManager", return_value=manager),
        patch("main._save_hpo_results"),
        patch("main._run_standard_training", return_value=final_status) as standard,
    ):
        hpo_config_cls.from_dict.return_value = Mock(n_trials=2, study=StudyConfig())
        status = main._run_hpo_training(args, Mock(), Mock(), config)
    return status, standard, manager, config


def test_the_final_model_is_trained_by_standard_training_with_the_best_parameters():
    status, standard, manager, config = _hpo_run(0)
    assert status == 0
    standard.assert_called_once()
    final = standard.call_args.args[3]["models"]
    assert final["training"]["optimizer"]["params"]["lr"] == 0.01
    assert final["hyperparameters"]["hidden_channels"] == 32
    assert final["training"]["epochs"] == 5
    assert "optimizer" not in config["models"]["training"]  # the run's configuration is unchanged
    manager.train_final_model.assert_not_called()


def test_the_final_model_is_the_best_trials_model():
    """A single model takes the best model parameters as its own hyperparameters."""
    _, standard, _, _ = _hpo_run(0)
    selection = standard.call_args.kwargs["model_selection"]
    assert (selection.kind, selection.selected) == ("model", "GCN")
    assert selection.hyperparameters["hidden_channels"] == 32


def test_the_final_ensemble_gives_each_member_the_best_parameters_it_accepts():
    """The trials' rule (selection.tuned_hyperparameters): before, the best model parameters went
    to models.hyperparameters, which an ensemble's training does not read."""
    pair = {"models": [{"name": "GCN"}, {"name": "GAT", "hyperparameters": {"dropout": 0.2}}]}
    _, standard, _, _ = _hpo_run(0, "Pair", {"ensembles": {"Pair": pair}})
    selection = standard.call_args.kwargs["model_selection"]
    assert (selection.kind, selection.selected) == ("ensemble", "Pair")
    gcn, gat = selection.hyperparameters["ensemble_config"]["models"]
    assert gcn["hyperparameters"] == {"hidden_channels": 32}
    assert gat["hyperparameters"] == {"dropout": 0.2, "hidden_channels": 32}


def test_a_failed_final_training_fails_the_run():
    status, _, _, _ = _hpo_run(1)
    assert status == 1


def test_train_final_model_is_deprecated():
    from milia_pipeline.models.hpo.hpo_manager import HPOManager

    manager = HPOManager.__new__(HPOManager)
    manager.best_params = None
    with (
        pytest.warns(FutureWarning, match="train_final_model\\(\\) is deprecated"),
        pytest.raises(HPOError),
    ):
        manager.train_final_model(dataset=Mock(), model_name="GCN")


def _manager(search_space: dict):
    from milia_pipeline.models.hpo.hpo_config import HPOConfig
    from milia_pipeline.models.hpo.hpo_manager import HPOManager

    return HPOManager(
        HPOConfig.from_dict(
            {"enabled": True, "task_type": "graph_regression", "search_space": search_space}
        )
    )


ENSEMBLE = {"ensemble_config": {"models": [{"name": "GCN"}, {"name": "GraphSAGE"}]}}
SPACE = {
    "hyperparameters": {
        "hidden_channels": {"type": "int", "low": 8, "high": 16},
        "no_member_takes_this": {"type": "int", "low": 1, "high": 2},
    }
}


def test_an_ensembles_search_space_keeps_what_a_member_accepts():
    manager = _manager(SPACE)
    filtered = manager._filter_search_space_for_model(
        model_name="ensemble",
        search_space=manager.config.search_space,
        task_type="graph_regression",
        base_hyperparameters=ENSEMBLE,
    )
    assert set(filtered["hyperparameters"]) == {"hidden_channels"}


def test_a_searched_parameter_a_member_sets_is_refused_before_any_trial():
    manager = _manager(SPACE)
    base = {
        "ensemble_config": {"models": [{"name": "GCN", "hyperparameters": {"hidden_channels": 8}}]}
    }
    with pytest.raises(HPOConfigurationError, match="GCN.hidden_channels: set by the ensemble"):
        manager.optimize(model_name="ensemble", dataset=[MagicMock()], base_hyperparameters=base)


@pytest.mark.parametrize(
    ("training", "kwargs", "expected"),
    [
        ({"epochs": 3, "batch_size": 8}, {}, (3, 8)),  # as the final model trains
        ({"epochs": 3, "batch_size": 8}, {"max_epochs": 1, "batch_size": 2}, (1, 2)),
        ({}, {}, (100, 32)),  # standard training's defaults
    ],
)
def test_trials_read_epochs_and_batch_size_as_standard_training_does(training, kwargs, expected):
    from milia_pipeline.models.hpo.hpo_manager import _epochs_and_batch

    assert _epochs_and_batch(training, kwargs) == expected
