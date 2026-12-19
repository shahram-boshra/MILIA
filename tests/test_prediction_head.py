"""Prediction heads: declared per network, proved on the network, built and recorded by the factory.

Every class the model registry discovers in PyG either declares no head or is built here and its
declared reason proved on the network without the head (``check_model_capabilities``), so a class
PyG adds later is classified by this file without an edit to MILIA's code. Declared networks are
then built by the factory for every task type they support, trained one step, and rebuilt from
their record.
"""

from __future__ import annotations

import copy
import inspect
import logging
import pickle

import pytest
import torch
from torch import nn
from torch_geometric.data import Batch, Data
from torch_geometric.nn import models as pyg_models

from milia_pipeline.models.capabilities import (
    HEAD_LOG_PROBABILITIES,
    HEAD_NARROW_LAST_LAYER,
    HEAD_REASONS,
    HEAD_SOFTMAX_READOUT,
    REGRESSION_TASKS,
    ModelCapabilities,
    ModelCapabilityError,
    OutputSpec,
    attached_capabilities,
    check_model_capabilities,
    get_model_capabilities,
)
from milia_pipeline.models.factory.model_factory import ModelFactory
from milia_pipeline.models.post_training import convert_to_pyg
from milia_pipeline.models.post_training.inference.model_loader import _warn_bounded_output
from milia_pipeline.models.prediction_head import (
    HEAD_KEY,
    HEAD_MODULE,
    as_trained_head,
    attach_prediction_head,
    headed_parameters,
    prediction_head_reason,
    unheaded_networks,
)
from milia_pipeline.models.registry.pyg_introspector import discover_pyg_models
from milia_pipeline.models.representation import (
    molecule_blocks,
    recording_representation,
    representation_sites,
    representation_unavailable_reason,
)

H = {"hidden_channels": 16, "out_channels": 2}
_DISCOVERED = sorted(discover_pyg_models())
# What a class declares is read with these (heads that depend on hyperparameters need out_channels)
_PROBE = {"in_channels": 9, "num_layers": 2, **H}
# What a configuration gives a factory build besides the class's own arguments: Polynormer's warm-up
# before its global phase (objectives.py); PyG's constructor takes no such argument
_CONFIGURATION = {"local_epochs": 1}


@pytest.fixture(scope="module")
def molecules() -> list[Data]:
    generator = torch.Generator().manual_seed(0)
    graphs = [convert_to_pyg(s, format="smiles") for s in ("CCO", "c1ccccc1O", "CC(=O)O")]
    for graph in graphs:
        graph.z = torch.randint(1, 10, (graph.num_nodes,), generator=generator)
        graph.pos = torch.randn(graph.num_nodes, 3, generator=generator) * 1.5
    return graphs


def _headed(molecules: list[Data]) -> dict[str, dict]:
    """Hyperparameters of every PyG class that declares a head, for its verification."""
    basic = {"in_channels": molecules[0].x.size(1), "num_layers": 2, **H}
    return {
        "GIN": basic,
        "EdgeCNN": basic,
        "NeuralFingerprint": basic,
        "SGFormer": {"in_channels": basic["in_channels"], **H},
        "Polynormer": {
            "in_channels": basic["in_channels"],
            "local_layers": 2,
            "global_layers": 1,
            **H,
        },
    }


_REASON = {
    "GIN": HEAD_NARROW_LAST_LAYER,
    "EdgeCNN": HEAD_NARROW_LAST_LAYER,
    "NeuralFingerprint": HEAD_SOFTMAX_READOUT,
    "SGFormer": HEAD_LOG_PROBABILITIES,
    "Polynormer": HEAD_LOG_PROBABILITIES,
}


# --- declarations --------------------------------------------------------------------------------
@pytest.mark.parametrize("name", _DISCOVERED)
def test_every_discovered_class_declares_no_head_or_proves_it(name, molecules):
    model_class = getattr(pyg_models, name)
    declared = get_model_capabilities(model_class, _PROBE).head
    table = _headed(molecules)
    if declared is None:
        assert name not in table
        return
    assert name in table, f"{name} declares a head ({declared}) but is not verified here"
    torch.manual_seed(0)
    caps = check_model_capabilities(model_class, table[name], molecules)
    assert caps.head == declared == _REASON[name]


def test_the_verified_table_names_only_discovered_classes(molecules):
    assert set(_headed(molecules)) <= set(_DISCOVERED)


@pytest.mark.parametrize("name", ["GIN", "EdgeCNN"])
def test_jumping_knowledge_needs_no_head(name):
    # With jk every conv emits hidden_channels and `lin` maps to out_channels
    caps = get_model_capabilities(getattr(pyg_models, name), {**_PROBE, "jk": "cat"})
    assert caps.head is None


def test_an_unknown_head_reason_is_refused():
    with pytest.raises(ModelCapabilityError, match="head must be None or one of"):
        ModelCapabilities(outputs=(OutputSpec("features", "node", "features"),), head="bounded")


class _Linear(nn.Module):
    """A node model whose last layer is linear, declaring each reason in turn."""

    reason: str | None = None

    def __init__(self, in_channels: int = 9, hidden_channels: int = 8, out_channels: int = 2):
        super().__init__()
        self.lin1 = nn.Linear(in_channels, hidden_channels)
        self.lin2 = nn.Linear(hidden_channels, out_channels)

    @classmethod
    def milia_capabilities(cls, hyperparameters):
        return ModelCapabilities(
            outputs=(OutputSpec("features", "node", "features"),), head=cls.reason
        )

    def forward(self, x, edge_index):
        return self.lin2(self.lin1(x).tanh())


@pytest.mark.parametrize(
    ("reason", "message"),
    [
        (HEAD_LOG_PROBABILITIES, "not log-probabilities"),
        (HEAD_SOFTMAX_READOUT, "row sums depend on the weights"),
        (HEAD_NARROW_LAST_LAYER, "no output row is cut off from its inputs"),
    ],
)
def test_check_refuses_a_head_the_model_does_not_show(reason, message, molecules):
    model_class = type("Declared", (_Linear,), {"reason": reason})
    with pytest.raises(ModelCapabilityError, match=message):
        check_model_capabilities(model_class, {"in_channels": molecules[0].x.size(1)}, molecules)


def test_headed_parameters_need_integer_widths():
    with pytest.raises(ValueError, match="needs hidden_channels as a positive integer"):
        headed_parameters({"out_channels": 2}, "GIN")
    assert headed_parameters({"hidden_channels": 16, "out_channels": 2}, "GIN") == {
        "hidden_channels": 16,
        "out_channels": 16,
    }


# --- the headed network --------------------------------------------------------------------------
FEATURES = 6  # atom features of convert_to_pyg's graphs (the `molecules` fixture)


def _gin(**overrides) -> nn.Module:
    torch.manual_seed(0)
    params = {"in_channels": FEATURES, "hidden_channels": 16, "num_layers": 2, "out_channels": 16}
    model = pyg_models.GIN(**{**params, **overrides})
    attach_prediction_head(model, HEAD_NARROW_LAST_LAYER, 16, 3)
    return model


def test_a_headed_network_keeps_its_class_name_and_signature():
    model = _gin()
    assert type(model).__name__ == "GIN" and isinstance(model, pyg_models.GIN)
    assert inspect.signature(model.forward) == inspect.signature(pyg_models.GIN(9, 4, 2).forward)
    assert model.out_channels == 3 and prediction_head_reason(model) == HEAD_NARROW_LAST_LAYER
    assert type(model) is type(_gin())  # one subclass per network class
    with pytest.raises(ValueError, match="already has a prediction head"):
        attach_prediction_head(model, HEAD_NARROW_LAST_LAYER, 3, 3)


def test_a_headed_network_applies_its_head_and_serializes_by_state_dict(molecules):
    model = _gin().eval()
    batch = Batch.from_data_list(molecules)
    with torch.no_grad():
        output = model(batch.x, batch.edge_index)
        hidden = pyg_models.GIN.forward(model, batch.x, batch.edge_index)
        assert torch.equal(output, getattr(model, HEAD_MODULE)(hidden))
    assert output.shape == (batch.num_nodes, 3)
    assert {f"{HEAD_MODULE}.weight", f"{HEAD_MODULE}.bias"} <= set(model.state_dict())
    clone = copy.deepcopy(model)
    with torch.no_grad():
        assert torch.equal(clone(batch.x, batch.edge_index), output)
    with pytest.raises((pickle.PicklingError, AttributeError)):
        pickle.dumps(model)


def test_reset_parameters_resets_the_head():
    model = _gin()
    head = getattr(model, HEAD_MODULE)
    with torch.no_grad():
        head.weight.zero_()
    model.reset_parameters()
    assert head.weight.abs().sum() > 0


def test_a_headed_network_exports_with_its_head(molecules):
    model = _gin().eval()
    batch = Batch.from_data_list(molecules)
    exported = torch.export.export(model, (batch.x, batch.edge_index))
    with torch.no_grad():
        assert torch.allclose(
            exported.module()(batch.x, batch.edge_index), model(batch.x, batch.edge_index)
        )


# --- the factory, every task type a declared network supports ------------------------------------
_TASK_SETTINGS = {
    "edge_regression": {"edge_out_channels": 2},
    "edge_classification": {"num_classes": 3},
}


def _call(model, batch, task_type):
    if task_type in ("link_prediction", "edge_regression", "edge_classification"):
        return model(
            x=batch.x,
            edge_index=batch.edge_index,
            edge_label_index=batch.edge_index,
            batch=batch.batch,
        )
    return model(batch.x, batch.edge_index, batch=batch.batch)


_FACTORY_CASES = [
    (name, task)
    for name in sorted(_REASON)
    for task in sorted(ModelFactory().registry.get_metadata(name).supported_tasks)
]


@pytest.mark.parametrize(("name", "task_type"), _FACTORY_CASES)
def test_the_factory_builds_a_declared_network_with_its_head(name, task_type, molecules):
    params = {**_headed(molecules)[name], **_TASK_SETTINGS.get(task_type, {}), **_CONFIGURATION}
    torch.manual_seed(0)
    model, info = ModelFactory().create_model_with_info(
        name, params, task_type, sample_data=Batch.from_data_list(molecules[:1])
    )
    networks = [m for m in model.modules() if attached_capabilities(m) is not None]
    assert len(networks) == 1 and prediction_head_reason(networks[0]) == _REASON[name]
    assert info["hyperparameters_values"][HEAD_KEY] == _REASON[name]
    assert info["hyperparameters_values"]["out_channels"] == params["out_channels"]

    batch = Batch.from_data_list(molecules)
    output = _call(model.train(), batch, task_type)
    output.float().pow(2).mean().backward()
    head = getattr(networks[0], HEAD_MODULE)
    assert head.weight.grad is not None and head.weight.grad.abs().sum() > 0
    assert head.in_features == params["hidden_channels"]


@pytest.mark.parametrize("name", sorted(_REASON))
def test_a_rebuild_from_the_record_builds_the_same_network(name, molecules):
    factory = ModelFactory()
    torch.manual_seed(0)
    model, info = factory.create_model_with_info(
        name, {**_headed(molecules)[name], **_CONFIGURATION}, "graph_regression", molecules[0]
    )
    record = info["hyperparameters_values"]
    rebuilt, _ = factory.create_model_with_info(name, dict(record), "graph_regression")
    rebuilt.load_state_dict(model.state_dict(), strict=True)

    # A record from before prediction heads rebuilds without one, as it was trained
    old_record = {k: v for k, v in record.items() if k != HEAD_KEY}
    hyperparameters, predates = as_trained_head(old_record)
    assert predates and hyperparameters[HEAD_KEY] is None
    old, old_info = factory.create_model_with_info(name, hyperparameters, "graph_regression")
    assert not any(key.split(".")[-2] == HEAD_MODULE for key in old.state_dict() if "." in key)
    assert old_info["hyperparameters_values"][HEAD_KEY] is None
    assert [n for n, _ in unheaded_networks(old)] == [name]


def test_a_recorded_head_is_validated(molecules):
    with pytest.raises(Exception, match="is not a recorded prediction head"):
        ModelFactory().create_model(
            "GIN", {**_headed(molecules)["GIN"], HEAD_KEY: "bounded"}, "graph_regression"
        )


def test_an_ensemble_records_its_members_heads_in_build_order(molecules):
    config = {
        "name": "E",
        "strategy": "parallel",
        "fusion": {"method": "mean"},
        "models": [
            {"name": "GIN", "hyperparameters": {"hidden_channels": 16, "num_layers": 2}},
            {"name": "GCN", "hyperparameters": {"hidden_channels": 16, "num_layers": 2}},
        ],
    }
    factory = ModelFactory()
    torch.manual_seed(0)
    params = {"ensemble_config": config, "in_channels": molecules[0].x.size(1), "out_channels": 2}
    model, info = factory.create_model_with_info(
        "ensemble", params, "graph_regression", sample_data=molecules[0]
    )
    record = info["hyperparameters_values"]
    assert record[HEAD_KEY] == [HEAD_NARROW_LAST_LAYER, None]
    rebuilt, _ = factory.create_model_with_info("ensemble", dict(record), "graph_regression")
    rebuilt.load_state_dict(model.state_dict(), strict=True)

    old, _ = factory.create_model_with_info(
        "ensemble",
        {**{k: v for k, v in record.items() if k != HEAD_KEY}, HEAD_KEY: None},
        "graph_regression",
    )
    assert [n for n, _ in unheaded_networks(old)] == ["GIN"]


def test_a_sequential_ensemble_chains_the_head_width(molecules):
    config = {
        "name": "S",
        "strategy": "sequential",
        "fusion": {"method": "mean"},
        "models": [
            {
                "name": "GIN",
                "hyperparameters": {"hidden_channels": 16, "num_layers": 2, "out_channels": 5},
            },
            {"name": "GCN", "hyperparameters": {"hidden_channels": 16, "num_layers": 2}},
        ],
    }
    torch.manual_seed(0)
    model = ModelFactory().create_model(
        "ensemble",
        {"ensemble_config": config, "out_channels": 2},
        "graph_regression",
        sample_data=molecules[0],
    )
    batch = Batch.from_data_list(molecules)
    assert model(batch.x, batch.edge_index, batch=batch.batch).shape == (len(molecules), 2)


# --- representation (applicability domain) -------------------------------------------------------
def test_neural_fingerprint_with_its_head_has_a_graph_level_representation(molecules):
    torch.manual_seed(0)
    model = ModelFactory().create_model(
        "NeuralFingerprint",
        _headed(molecules)["NeuralFingerprint"],
        "graph_regression",
        sample_data=molecules[0],
    )
    (site,) = representation_sites(model)
    assert (site.spec.module, site.spec.site, site.spec.level) == (HEAD_MODULE, "input", "graph")
    batch = Batch.from_data_list(molecules)
    with recording_representation(model) as recorder, torch.no_grad():
        recorder.model(batch.x, batch.edge_index, batch=batch.batch)
        (block,) = molecule_blocks(recorder.take(), batch.batch, len(molecules))
    assert block.shape == (len(molecules), H["hidden_channels"])


_HEAD_INPUT = (HEAD_MODULE, "input")
# The site of each declared network by layer count (None: the class has no num_layers): the
# declared site first; failing that, the head's input at the primary output's level
_EXPECTED_SITES = {
    ("GIN", 1): (*_HEAD_INPUT, "node"),
    ("GIN", 2): ("convs.-1", "input", "node"),
    ("EdgeCNN", 1): (*_HEAD_INPUT, "node"),
    ("EdgeCNN", 2): ("convs.-1", "input", "node"),
    ("NeuralFingerprint", 1): (*_HEAD_INPUT, "graph"),
    ("NeuralFingerprint", 2): (*_HEAD_INPUT, "graph"),
    ("Polynormer", None): ("pred_local", "input", "node"),
    ("SGFormer", None): ("fc", "input", "node"),
}


def _with_layers(name: str, layers: int | None, molecules) -> dict:
    params = dict(_headed(molecules)[name])
    if layers is not None:
        params["num_layers"] = layers
    return params


def test_the_site_table_covers_every_declared_network_and_layer_count(molecules):
    table = _headed(molecules)
    expected = {
        (name, layers)
        for name, params in table.items()
        for layers in ((1, 2) if "num_layers" in params else (None,))
    }
    assert set(_EXPECTED_SITES) == expected


@pytest.mark.parametrize(("name", "layers"), sorted(_EXPECTED_SITES, key=str))
def test_the_site_follows_the_declaration_then_the_head_input(name, layers, molecules):
    params = _with_layers(name, layers, molecules)
    # The derived site passes the checks of a declared one (once per forward, finite, 2-D, not x)
    torch.manual_seed(0)
    check_model_capabilities(getattr(pyg_models, name), params, molecules)
    torch.manual_seed(0)
    model = ModelFactory().create_model(
        name, {**params, **_CONFIGURATION}, "graph_regression", sample_data=molecules[0]
    )
    (site,) = representation_sites(model)
    assert (site.spec.module, site.spec.site, site.spec.level) == _EXPECTED_SITES[(name, layers)]
    batch = Batch.from_data_list(molecules)
    with recording_representation(model) as recorder, torch.no_grad():
        recorder.model(batch.x, batch.edge_index, batch=batch.batch)
        (block,) = molecule_blocks(recorder.take(), batch.batch, len(molecules))
    assert block.shape[0] == len(molecules) and bool(torch.isfinite(block).all())


@pytest.mark.parametrize("name", ["GCN", "GAT"])
def test_a_one_layer_network_without_a_head_still_has_no_site(name, molecules):
    model = ModelFactory().create_model(
        name,
        {"in_channels": molecules[0].x.size(1), "num_layers": 1, **H},
        "graph_regression",
        sample_data=molecules[0],
    )
    assert prediction_head_reason(model.model) is None
    assert (
        representation_unavailable_reason(model) == f"{name} (at model) declares no representation"
    )


@pytest.mark.parametrize(
    ("name", "module"), [("Polynormer", "pred_local"), ("SGFormer", "fc"), ("GIN", "convs.-1")]
)
def test_networks_with_their_own_site_keep_it(name, module, molecules):
    torch.manual_seed(0)
    model = ModelFactory().create_model(
        name, {**_headed(molecules)[name], **_CONFIGURATION}, "graph_regression", molecules[0]
    )
    (site,) = representation_sites(model)
    assert site.spec.module == module


# --- loading a checkpoint from before prediction heads -------------------------------------------
@pytest.mark.parametrize(
    "task_type", sorted({*REGRESSION_TASKS, "link_prediction", "graph_classification"})
)
def test_loading_an_unheaded_declared_network_warns_for_unbounded_tasks(
    task_type, caplog, molecules
):
    factory = ModelFactory()
    params = {**_headed(molecules)["SGFormer"], HEAD_KEY: None, **_TASK_SETTINGS.get(task_type, {})}
    model = factory.create_model(
        "SGFormer", params, task_type, sample_data=Batch.from_data_list(molecules[:1])
    )
    with caplog.at_level(logging.WARNING):
        _warn_bounded_output(model, "SGFormer", task_type)
    warned = "Retrain it" in caplog.text
    assert warned == (task_type != "graph_classification")
    if warned:
        assert HEAD_LOG_PROBABILITIES in caplog.text


def test_every_reason_is_declared_by_some_pyg_class():
    assert set(_REASON.values()) == set(HEAD_REASONS)
