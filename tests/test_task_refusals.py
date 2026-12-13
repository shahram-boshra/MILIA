"""Every model is offered only the tasks it can serve; the others are refused with their reason.

A refusal is a declaration (``ModelCapabilities.refusals``): the registry stops offering the task,
the factory, the HPO candidate list and the configuration validation name the reason, and a
plugin manifest cannot list a task its class refuses. The completeness check enumerates the
registry at run time (PyG discovery, plugins, ``register_model``): every (model, task) the registry
offers builds with a sample graph and predicts one row per atom, molecule or bond, so a class added
by a future PyG release cannot be offered for every task unverified.
"""

from __future__ import annotations

import argparse

import pytest
import torch
import torch_geometric.typing as pyg_typing
from torch_geometric.data import Batch

from milia_pipeline.exceptions import ModelValidationError, PluginModelError
from milia_pipeline.models._batch_input import position_routing
from milia_pipeline.models.capabilities import (
    EVERY_TASK,
    TASK_TYPES,
    ModelCapabilities,
    ModelCapabilityError,
    OutputSpec,
    get_model_capabilities,
    output_level,
    refusal_reason,
    supported_tasks,
)
from milia_pipeline.models.factory.model_factory import ModelFactory
from milia_pipeline.models.hpo.search_spaces.search_space_builder import SearchSpaceBuilder
from milia_pipeline.models.post_training import convert_to_pyg
from milia_pipeline.models.post_training.inference.predictor import Predictor

_FACTORY = ModelFactory()

# The scalar settings a user gives in the configuration for models whose constructor requires them
# (the probe gives them to every model; each takes the ones it has)
_CONFIGURATION = {
    "hidden_channels": 16,
    "out_channels": 2,
    "num_layers": 2,
    "num_timesteps": 2,
    "depth": 2,
    "mode": "cat",
    "alpha": 0.9,
}
_TASK_SETTINGS = {
    "graph_classification": {"out_channels": 3, "num_classes": 3},
    "node_classification": {"out_channels": 3, "num_classes": 3},
    "edge_classification": {"num_classes": 3},
}
# Known defects of models MILIA serves, each with its backlog row (never silenced)
_KNOWN = {
    ("VGAE", "node_embedding"): "F159: the encoder returns (mu, logstd)",
    ("ARGVA", "node_embedding"): "F159: the encoder returns (mu, logstd)",
}


def _molecules():
    graphs = [convert_to_pyg(s, format="smiles") for s in ("CCO", "c1ccccc1O", "CC(=O)O")]
    gen = torch.Generator().manual_seed(0)
    for graph in graphs:
        graph.z = torch.randint(1, 9, (graph.num_nodes,), generator=gen)
        graph.pos = torch.randn(graph.num_nodes, 3, generator=gen) * 1.5
        graph.edge_y = torch.randn(graph.edge_index.size(1), 1, generator=gen)
    return graphs


def _rows(task: str, batch: Batch) -> int:
    level = output_level(task) or "node"
    return {"graph": batch.num_graphs, "node": batch.num_nodes, "edge": batch.edge_index.size(1)}[
        level
    ]


def _offered_pairs():
    registry = _FACTORY.registry
    for name in sorted(registry.list_available_models()):
        for task in registry.get_metadata(name).supported_tasks:
            yield name, task


def test_every_offered_model_and_task_builds_and_predicts():
    """Read at run time; a model offered a task it cannot serve fails here (declare a refusal)."""
    graphs = _molecules()
    batch = Batch.from_data_list(graphs)
    hyperparameters = {**_CONFIGURATION, "in_channels": graphs[0].x.size(1)}
    failures, checked, known, needs_radius = [], [], [], []
    for name, task in _offered_pairs():
        model_class = _FACTORY.registry.get_model(name)
        if (
            get_model_capabilities(model_class, {}).requires_positions
            and not pyg_typing.WITH_RADIUS
        ):
            needs_radius.append((name, task))
            continue
        settings = {**hyperparameters, **_TASK_SETTINGS.get(task, {})}
        if _FACTORY.registry.get_metadata(name).hyperparameters.get("edge_dim", {}).get("required"):
            # A model whose constructor requires edge_dim gets the data's edge-feature width, as
            # its configuration must give it (AttentiveFP; the registry default does not fit)
            settings["edge_dim"] = graphs[0].edge_attr.size(1)
        try:
            torch.manual_seed(0)
            model = _FACTORY.create_model(name, settings, task, graphs[0])
            predictor = object.__new__(Predictor)
            predictor.model = model.eval()
            predictor._position_routing = position_routing(model)
            with torch.no_grad():
                out = predictor._forward(batch)
            good = torch.is_tensor(out) and out.dim() >= 1 and out.size(0) == _rows(task, batch)
            outcome = None if good else f"output {getattr(out, 'shape', type(out).__name__)}"
        except Exception as error:  # every failure is reported, with its pair
            outcome = f"{type(error).__name__}: {str(error).splitlines()[0][:160]}"
        if (name, task) in _KNOWN:
            known.append((name, task, outcome))
        elif outcome is not None:
            failures.append((name, task, outcome))
        else:
            checked.append((name, task))

    assert not failures, "\n".join(f"{n} {t}: {o}" for n, t, o in failures)
    # A known defect that passes now: remove it from _KNOWN (its row is done)
    assert all(outcome is not None for _, _, outcome in known), known
    assert {("GCN", "graph_regression"), ("GAE", "link_prediction")} <= set(checked)
    if not pyg_typing.WITH_RADIUS:
        assert {name for name, _ in needs_radius} >= {"SchNet", "ViSNet"}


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


def test_no_declared_task_leaves_the_check_to_inference():
    import main

    args = argparse.Namespace(task_type=None, mode="single", model_name="LINKX")
    main._validated_declared_task({"models": {"selection": {}}}, args, main.logger)
