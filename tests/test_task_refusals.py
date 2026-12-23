"""Every model is offered only the tasks it can serve; the others are refused with their reason.

A refusal is a declaration (``ModelCapabilities.refusals``): the registry stops offering the task,
the factory, the HPO candidate list and the configuration validation name the reason, and a
plugin manifest cannot list a task its class refuses. That every (model, task) the registry offers
builds and predicts one row per atom, molecule, bond or link pair is checked by the contract matrix
(``test_contract_model_calls.py``), which enumerates the registry at run time.
"""

from __future__ import annotations

import argparse

import pytest

from milia_pipeline.exceptions import ModelValidationError, PluginModelError
from milia_pipeline.models.capabilities import (
    EVERY_TASK,
    TASK_TYPES,
    ModelCapabilities,
    ModelCapabilityError,
    OutputSpec,
    get_model_capabilities,
    refusal_reason,
    supported_tasks,
)
from milia_pipeline.models.factory.model_factory import ModelFactory
from milia_pipeline.models.hpo.search_spaces.search_space_builder import SearchSpaceBuilder

_FACTORY = ModelFactory()

_REFUSED = {
    "InnerProductDecoder": TASK_TYPES,
    "LabelPropagation": TASK_TYPES,
    "CorrectAndSmooth": TASK_TYPES,
    "MaskLabel": TASK_TYPES,
    "SignedGCN": TASK_TYPES,
    "LPFormer": TASK_TYPES,
    "GPSE": TASK_TYPES,
    "GPSENodeEncoder": TASK_TYPES,
    "DeepGCNLayer": TASK_TYPES,
    "JumpingKnowledge": TASK_TYPES,
    "HeteroJumpingKnowledge": TASK_TYPES,
    "GroupAddRev": TASK_TYPES,
    "MetaLayer": TASK_TYPES,
    "LINKX": TASK_TYPES,
    "LightGCN": TASK_TYPES,
    "Node2Vec": TASK_TYPES,
    "MetaPath2Vec": TASK_TYPES,
    "RENet": TASK_TYPES,
    "TGNMemory": TASK_TYPES,
    "DeepGraphInfomax": TASK_TYPES,
    "ARLinkPredictor": (
        "node_classification",
        "node_regression",
        "graph_classification",
        "graph_regression",
    ),
}


@pytest.mark.parametrize(("name", "tasks"), sorted(_REFUSED.items()))
def test_refused_tasks_are_not_offered_and_name_their_reason(name, tasks):
    if not _FACTORY.registry.has_model(name):
        pytest.skip(f"{name} is not in this PyG version")
    reason = refusal_reason(get_model_capabilities(_FACTORY.registry.get_model(name), {}), tasks[0])
    assert reason
    for task in tasks:
        assert task not in _FACTORY.registry.get_metadata(name).supported_tasks
        assert name not in _FACTORY.registry.list_available_models(task_type=task)
        assert name not in SearchSpaceBuilder.list_available_models(task)
        with pytest.raises(ModelValidationError, match=f"'{name}' cannot serve task '{task}': "):
            _FACTORY.create_model(name, {"hidden_channels": 16}, task)


def test_ar_link_predictor_still_serves_link_and_edge_tasks():
    served = _FACTORY.registry.get_metadata("ARLinkPredictor").supported_tasks
    assert {"link_prediction", "edge_regression", "edge_classification"} <= set(served)


def test_an_unknown_task_type_or_an_empty_reason_is_refused_when_declared():
    features = (OutputSpec("features", "node", "features"),)
    with pytest.raises(ModelCapabilityError, match="unknown task types"):
        ModelCapabilities(outputs=features, refusals={"graph": "why"})
    with pytest.raises(ModelCapabilityError, match="needs a reason"):
        ModelCapabilities(outputs=features, refusals={"graph_regression": " "})


def test_refusals_remove_tasks_and_every_task_removes_all():
    features = (OutputSpec("features", "node", "features"),)
    one = ModelCapabilities(outputs=features, refusals={"graph_regression": "why"})
    assert "graph_regression" not in supported_tasks(one)
    assert "graph_classification" in supported_tasks(one)
    assert refusal_reason(one, "graph_regression") == "why"
    assert refusal_reason(one, "node_regression") is None
    everything = ModelCapabilities(outputs=features, refusals={EVERY_TASK: "why"})
    assert supported_tasks(everything) == ()
    assert refusal_reason(everything, "link_prediction") == "why"


def test_an_ensemble_with_a_refused_member_is_refused_naming_the_member():
    config = {"strategy": "parallel", "models": [{"name": "GCN"}, {"name": "LINKX"}]}
    with pytest.raises(ModelValidationError, match="ensemble member 'LINKX' cannot serve it: "):
        _FACTORY.create_model(
            "ensemble", {"ensemble_config": config, "out_channels": 1}, "graph_regression"
        )


def test_a_manifest_listing_a_refused_task_is_refused_when_the_plugin_loads():
    from torch_geometric.nn.models import InnerProductDecoder

    from milia_pipeline.models.model_plugin_system import ModelDeclaration, _plugin_model_metadata

    declaration = ModelDeclaration(
        name="Decoder",
        class_name="InnerProductDecoder",
        module_path="torch_geometric.nn.models",
        category="general",
        description="",
        supported_tasks=["link_prediction"],
        hyperparameters={},
        plugin_name="test_plugin",
    )
    with pytest.raises(PluginModelError, match="'link_prediction': a decoder"):
        _plugin_model_metadata(declaration, InnerProductDecoder, "x:InnerProductDecoder", "")


def test_a_declared_task_is_refused_before_any_dataset_is_processed(caplog):
    import main

    args = argparse.Namespace(task_type="graph_regression", mode="single", model_name="LINKX")
    with pytest.raises(SystemExit) as stop:
        main._validated_declared_task({"models": {}}, args, main.logger)
    assert stop.value.code == 1
    assert "model 'LINKX' cannot serve task 'graph_regression': transductive" in caplog.text


def test_a_refusal_set_by_the_models_hyperparameters_is_refused_before_any_dataset(caplog):
    # the check sees the hyperparameters the model is built with (models.hyperparameters)
    import main

    args = argparse.Namespace(task_type="graph_regression", mode="single", model_name="ViSNet")
    models = {"hyperparameters": {"derivative": True}}
    with pytest.raises(SystemExit) as stop:
        main._validated_declared_task({"models": models}, args, main.logger)
    assert stop.value.code == 1
    assert "model 'ViSNet' cannot serve task 'graph_regression': derivative=True" in caplog.text
    caplog.clear()
    main._validated_declared_task(
        {"models": {"hyperparameters": {"derivative": False}}}, args, main.logger
    )
    assert "cannot serve" not in caplog.text


def test_no_declared_task_leaves_the_check_to_inference():
    import main

    args = argparse.Namespace(task_type=None, mode="single", model_name="LINKX")
    main._validated_declared_task({"models": {"selection": {}}}, args, main.logger)


@pytest.mark.parametrize(
    ("models", "message"),
    [
        (
            {"training": {"loss": {"name": "cross_entropy"}}},
            "models.training.loss: loss 'cross_entropy' is a classification loss",
        ),
        (
            {"evaluation": {"metrics": ["mae", "accuracy"]}},
            "models.evaluation.metrics: metrics ['accuracy'] are classification metrics",
        ),
    ],
)
def test_a_loss_or_metric_the_declared_task_cannot_use_is_refused(models, message, caplog):
    """A configured loss or metric is checked against the task, never replaced by another."""
    import main

    args = argparse.Namespace(task_type="graph_regression", model_name="GCN")
    with pytest.raises(SystemExit) as stop:
        main._validated_declared_task({"models": models}, args, main.logger)
    assert stop.value.code == 1
    assert message in caplog.text


def test_null_loss_and_metrics_take_the_task_defaults():
    import main

    models = {"training": {"loss": {"name": None}}, "evaluation": {"metrics": None}}
    assert main._loss_metrics_refusal(models, "graph_classification") is None


def test_an_unresolvable_model_selection_is_refused_without_a_task(caplog):
    import main

    args = argparse.Namespace(task_type=None, model_name="NoSuchModel")
    with pytest.raises(SystemExit) as stop:
        main._validated_declared_task({"models": {"selection": {}}}, args, main.logger)
    assert stop.value.code == 1
    assert "model selection: model_name 'NoSuchModel' is neither" in caplog.text
