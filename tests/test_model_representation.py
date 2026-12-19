"""Representations: declared per model, verified against the model, taken while it predicts.

Every class the model registry discovers in PyG is either verified here (its declared site runs
once per forward and gives a learned, 2-D tensor of the declared level) or declares none, so a
class PyG adds later is classified by this file without an edit to MILIA's code.
"""

from __future__ import annotations

import pytest
import torch
from torch import nn
from torch_geometric import typing as pyg_typing
from torch_geometric.data import Batch, Data
from torch_geometric.nn import models as pyg_models

from milia_pipeline.models.builders.model_composer import (
    HierarchicalComposition,
    ModelSpec,
    ParallelEnsemble,
    SequentialStack,
)
from milia_pipeline.models.capabilities import (
    _REPRESENTATION_PROVIDERS,
    ModelCapabilities,
    ModelCapabilityError,
    OutputSpec,
    RepresentationSpec,
    attach_capabilities,
    check_model_capabilities,
    get_model_capabilities,
)
from milia_pipeline.models.factory.model_factory import ModelFactory
from milia_pipeline.models.post_training import convert_to_pyg
from milia_pipeline.models.registry.pyg_introspector import discover_pyg_models
from milia_pipeline.models.representation import (
    ROOT_LABEL,
    RepresentationUnavailableError,
    molecule_blocks,
    recording_representation,
    representation_sites,
    representation_unavailable_reason,
    resolve_submodule,
)

NEEDS_RADIUS = pytest.mark.skipif(
    not pyg_typing.WITH_RADIUS, reason="radius_graph needs pyg-lib with the radius op"
)
H = {"hidden_channels": 16, "out_channels": 2}


@pytest.fixture(scope="module")
def molecules() -> list[Data]:
    generator = torch.Generator().manual_seed(0)
    graphs = [convert_to_pyg(s, format="smiles") for s in ("CCO", "c1ccccc1O", "CC(=O)O")]
    for graph in graphs:
        graph.z = torch.randint(1, 10, (graph.num_nodes,), generator=generator)
        graph.pos = torch.randn(graph.num_nodes, 3, generator=generator) * 1.5
    return graphs


def _verified(molecules: list[Data]) -> dict[str, dict]:
    """Hyperparameters of every PyG class that declares a representation, for its verification."""
    features = molecules[0].x.size(1)
    edge_dim = molecules[0].edge_attr.size(1)
    basic = {"in_channels": features, "num_layers": 2, **H}
    return {
        "GCN": basic,
        "GraphSAGE": basic,
        "GIN": basic,
        "GAT": basic,
        "EdgeCNN": basic,
        "PNA": {
            **basic,
            "aggregators": ["mean"],
            "scalers": ["identity"],
            "deg": torch.tensor([0, 2, 3, 1]),
            "edge_dim": edge_dim,
        },
        "MLP": basic,
        "AttentiveFP": {**basic, "num_timesteps": 2, "edge_dim": edge_dim},
        "GraphUNet": {"in_channels": features, "depth": 1, **H},
        "SGFormer": {"in_channels": features, **H},
        "Polynormer": {"in_channels": features, "local_layers": 2, "global_layers": 1, **H},
        "RECT_L": {"in_channels": features, "hidden_channels": 16},
        "SchNet": {"hidden_channels": 16, "num_filters": 16, "num_interactions": 2},
        "ViSNet": {"hidden_channels": 16, "num_layers": 2},
    }


_THREE_D = {"SchNet", "ViSNet"}
_DISCOVERED = sorted(discover_pyg_models())


# --- declarations --------------------------------------------------------------------------------
def test_every_representation_provider_names_an_existing_class():
    import importlib

    for key in _REPRESENTATION_PROVIDERS:
        module_name, _, class_name = key.rpartition(".")
        assert isinstance(getattr(importlib.import_module(module_name), class_name), type), key


@pytest.mark.parametrize(
    "arguments",
    [
        ("", "input", "node", 0),
        ("lin..x", "input", "node", 0),
        ("lin", "inside", "node", 0),
        ("lin", "input", "edge", 0),
        ("lin", "input", "node", -1),
        ("lin", "input", "node", True),
    ],
)
def test_invalid_representation_spec_is_rejected(arguments):
    with pytest.raises(ModelCapabilityError):
        RepresentationSpec(*arguments)


def test_capabilities_reject_a_representation_that_is_not_a_spec():
    with pytest.raises(ModelCapabilityError, match="RepresentationSpec or None"):
        ModelCapabilities(
            outputs=(OutputSpec("features", "node", "features"),), representation="lin"
        )


@pytest.mark.parametrize("name", _DISCOVERED)
def test_every_discovered_class_is_verified_or_declares_none(name, molecules):
    """The registry's PyG classes, each classified: declared and verified below, or none."""
    verified = _verified(molecules)
    model_class = getattr(pyg_models, name)
    hyperparameters = verified.get(name, {"num_layers": 3, "in_channels": 4, **H})
    declared = get_model_capabilities(model_class, hyperparameters).representation
    assert (declared is not None) == (name in verified), name


def test_the_verified_table_names_only_discovered_classes(molecules):
    assert set(_verified(molecules)) <= set(_DISCOVERED)


@pytest.mark.parametrize(
    "name",
    [
        pytest.param(name, marks=NEEDS_RADIUS if name in _THREE_D else ())
        for name in [
            "GCN",
            "GraphSAGE",
            "GIN",
            "GAT",
            "EdgeCNN",
            "PNA",
            "MLP",
            "AttentiveFP",
            "GraphUNet",
            "SGFormer",
            "Polynormer",
            "RECT_L",
            "SchNet",
            "ViSNet",
        ]
    ],
)
def test_declared_representation_matches_the_model(name, molecules):
    torch.manual_seed(0)
    hyperparameters = _verified(molecules)[name]
    capabilities = check_model_capabilities(getattr(pyg_models, name), hyperparameters, molecules)
    assert capabilities.representation is not None


@pytest.mark.parametrize(
    ("name", "hyperparameters", "expected"),
    [
        ("GCN", {"num_layers": 2}, ("convs.-1", "input")),
        ("GCN", {"num_layers": 1}, None),  # the input of the only layer is the raw features
        ("GCN", {}, None),  # layer count unknown: fail closed
        ("GCN", {"num_layers": 1, "jk": "max"}, ("lin", "input")),
        ("GAT", {"num_layers": 3, "jk": "cat"}, ("lin", "input")),
        ("MLP", {"num_layers": 1}, None),
        ("MLP", {"channel_list": [4, 8, 2]}, ("lins.-1", "input")),
        ("MLP", {"channel_list": [4, 2]}, None),
        ("ViSNet", {}, ("representation_model", "output")),
        ("DimeNet", {}, None),
        ("DimeNetPlusPlus", {}, None),
        ("NeuralFingerprint", {"num_layers": 2}, None),
        ("PMLP", {"num_layers": 2}, None),
        ("GNNFF", {}, None),
        ("LINKX", {"num_layers": 2}, None),
    ],
)
def test_declaration_follows_the_hyperparameters(name, hyperparameters, expected):
    spec = get_model_capabilities(getattr(pyg_models, name), hyperparameters).representation
    assert (spec and (spec.module, spec.site)) == expected


def test_own_capabilities_declaration_wins():
    spec = RepresentationSpec("head", "input", "graph")

    class Declared(nn.Module):
        @classmethod
        def milia_capabilities(cls, hyperparameters):
            return ModelCapabilities(
                outputs=(OutputSpec("property", "graph", "property"),), representation=spec
            )

        @classmethod
        def milia_representation(cls, hyperparameters):  # not reached
            raise AssertionError

    assert get_model_capabilities(Declared).representation == spec


def test_milia_representation_must_return_a_spec():
    class Wrong(nn.Module):
        @classmethod
        def milia_representation(cls, hyperparameters):
            return "lin"

    with pytest.raises(ModelCapabilityError, match="RepresentationSpec or None"):
        get_model_capabilities(Wrong)


# --- verification refuses what does not hold -----------------------------------------------------
class _Toy(nn.Module):
    """A node model whose representation declaration a test chooses."""

    spec: RepresentationSpec | None = None

    def __init__(self, in_channels: int = 9, hidden_channels: int = 8, out_channels: int = 2):
        super().__init__()
        self.hidden = nn.Linear(in_channels, hidden_channels)
        self.head = nn.Linear(hidden_channels, out_channels)
        self.unused = nn.Linear(hidden_channels, out_channels)

    @classmethod
    def milia_representation(cls, hyperparameters):
        return cls.spec

    def forward(self, x, edge_index):
        return self.head(self.hidden(x).relu())


class _Twice(_Toy):
    def forward(self, x, edge_index):
        hidden = self.hidden(x).relu()
        return self.head(hidden) + self.head(hidden)


@pytest.mark.parametrize(
    ("model_class", "spec", "message"),
    [
        (_Toy, RepresentationSpec("missing", "input", "node"), "not found"),
        (_Toy, RepresentationSpec("unused", "input", "node"), "ran 0 times"),
        (_Twice, RepresentationSpec("head", "input", "node"), "ran 2 times"),
        (_Toy, RepresentationSpec("hidden", "input", "node"), "equals the input features"),
        (_Toy, RepresentationSpec("head", "input", "graph"), "declared graph-level"),
        (_Toy, RepresentationSpec("head", "output", "node", index=1), "not a tuple"),
    ],
)
def test_check_refuses_a_wrong_representation(model_class, spec, message, molecules):
    model_class.spec = spec
    try:
        with pytest.raises(ModelCapabilityError, match=message):
            check_model_capabilities(
                model_class, {"in_channels": molecules[0].x.size(1)}, molecules
            )
    finally:
        model_class.spec = None


def test_check_accepts_a_right_representation(molecules):
    _Toy.spec = RepresentationSpec("head", "input", "node")
    try:
        caps = check_model_capabilities(_Toy, {"in_channels": molecules[0].x.size(1)}, molecules)
    finally:
        _Toy.spec = None
    assert caps.representation.module == "head"


def test_resolve_submodule_indexes_module_lists():
    root = nn.Module()
    root.convs = nn.ModuleList([nn.Linear(1, 1), nn.Linear(1, 2)])
    assert resolve_submodule(root, "convs.-1") is root.convs[1]
    assert resolve_submodule(root, "convs.0") is root.convs[0]
    with pytest.raises(RepresentationUnavailableError, match="indexes 2 of 2"):
        resolve_submodule(root, "convs.2")


# --- capture on built models ---------------------------------------------------------------------
def _build(name, hyperparameters, task_type, sample):
    torch.manual_seed(0)
    # A configuration also gives Polynormer its warm-up before its global phase (objectives.py)
    params = {"local_epochs": 1, **hyperparameters}
    return ModelFactory().create_model(name, params, task_type, sample_data=sample)


def _forward(model, batch):
    return model(batch.x, batch.edge_index, batch=batch.batch)


@pytest.mark.parametrize(
    "task_type", ["graph_regression", "node_regression", "graph_classification"]
)
def test_a_wrapped_network_gives_one_block_per_molecule(task_type, molecules):
    hyperparameters = {"hidden_channels": 16, "num_layers": 2, "out_channels": 2}
    model = _build("GCN", hyperparameters, task_type, molecules[0]).eval()
    batch = Batch.from_data_list(molecules)
    with recording_representation(model) as recorder, torch.no_grad():
        _forward(recorder.model, batch)
        (block,) = recorder.take()
    assert block.network == "GCN" and block.level == "node"
    assert block.values.shape == (batch.num_nodes, 16)
    (per_molecule,) = molecule_blocks([block], batch.batch, batch.num_graphs)
    first = block.values[batch.batch == 0].mean(dim=0)
    assert per_molecule.shape == (batch.num_graphs, 16)
    assert torch.allclose(per_molecule[0], first)


def test_an_edge_level_network_gives_its_representation(molecules):
    graphs = []
    for graph in molecules:
        graph = graph.clone()
        graph.edge_y = torch.randn(graph.edge_index.size(1), 1)
        graphs.append(graph)
    model = _build(
        "GCN", {"hidden_channels": 16, "num_layers": 2}, "edge_regression", graphs[0]
    ).eval()
    batch = Batch.from_data_list(graphs)
    with recording_representation(model) as recorder, torch.no_grad():
        recorder.model(batch.x, batch.edge_index, batch=batch.batch)
        (block,) = recorder.take()
    assert block.values.size(0) == batch.num_nodes


def test_a_one_layer_network_is_not_available(molecules):
    model = _build(
        "GCN",
        {"hidden_channels": 16, "num_layers": 1, "out_channels": 2},
        "graph_regression",
        molecules[0],
    )
    assert representation_unavailable_reason(model) == "GCN (at model) declares no representation"
    with pytest.raises(RepresentationUnavailableError), recording_representation(model):
        pass


def test_a_module_without_capabilities_is_not_available():
    reason = representation_unavailable_reason(nn.Linear(2, 2))
    assert reason.startswith(f"Linear (at {ROOT_LABEL}) is neither")


def _ensemble_config(strategy, members):
    return {
        "name": f"E_{strategy}",
        "strategy": strategy,
        "fusion": {"method": "mean"},
        "models": members,
    }


def test_parallel_ensemble_gives_one_block_per_member(molecules):
    members = [
        {"name": "GCN", "hyperparameters": {"hidden_channels": 16, "num_layers": 2}},
        {"name": "GraphSAGE", "hyperparameters": {"hidden_channels": 8, "num_layers": 2}},
    ]
    model = _build(
        "ensemble",
        {"ensemble_config": _ensemble_config("parallel", members), "out_channels": 2},
        "graph_regression",
        molecules[0],
    ).eval()
    batch = Batch.from_data_list(molecules)
    with recording_representation(model) as recorder, torch.no_grad():
        _forward(recorder.model, batch)
        blocks = recorder.take()
    assert [b.network for b in blocks] == ["GCN", "GraphSAGE"]
    assert len({b.label for b in blocks}) == 2
    widths = [t.size(1) for t in molecule_blocks(blocks, batch.batch, batch.num_graphs)]
    assert widths == [16, 8]


@pytest.mark.parametrize("strategy", ["sequential", "hierarchical"])
def test_chained_ensembles_take_the_last_stage(strategy, molecules):
    members = [
        {"name": "GCN", "level": 0, "hyperparameters": {"hidden_channels": 16, "num_layers": 2}},
        {
            "name": "GraphSAGE",
            "level": 1,
            "hyperparameters": {"hidden_channels": 8, "num_layers": 2},
        },
    ]
    model = _build(
        "ensemble",
        {"ensemble_config": _ensemble_config(strategy, members), "out_channels": 2},
        "graph_regression",
        molecules[0],
    ).eval()
    batch = Batch.from_data_list(molecules)
    with recording_representation(model) as recorder, torch.no_grad():
        _forward(recorder.model, batch)
        blocks = recorder.take()
    assert [b.network for b in blocks] == ["GraphSAGE"]


def test_an_ensemble_with_an_undeclared_member_is_not_available(molecules):
    members = [
        {"name": "GCN", "hyperparameters": {"hidden_channels": 16, "num_layers": 2}},
        {"name": "GraphSAGE", "hyperparameters": {"hidden_channels": 8, "num_layers": 1}},
    ]
    model = _build(
        "ensemble",
        {"ensemble_config": _ensemble_config("parallel", members), "out_channels": 2},
        "graph_regression",
        molecules[0],
    )
    reason = representation_unavailable_reason(model)
    assert reason is not None and reason.startswith("GraphSAGE (at ")


def test_composition_parts_follow_each_strategy():
    class PerNode(nn.Linear):
        def forward(self, x):
            return super().forward(x)

    def network(width):
        module = PerNode(width, width)
        attach_capabilities(
            module,
            ModelCapabilities(
                outputs=(OutputSpec("features", "node", "features"),),
                uses_graph_structure=False,
                representation=RepresentationSpec("weight", "input", "node"),
            ),
        )
        return module

    a, b, c = network(2), network(2), network(2)
    parallel = ParallelEnsemble(
        models=[a, b], weights=[0.5, 0.5], fusion="mean", task_type="node_regression"
    )
    sequential = SequentialStack(models=[a, c], task_type="node_regression")
    hierarchy = HierarchicalComposition(
        levels_dict={
            0: [ModelSpec(model=a, weight=1.0)],
            1: [ModelSpec(model=b), ModelSpec(model=c)],
        },
        fusion="mean",
        task_type="node_regression",
    )
    assert parallel.representation_parts() == (a, b)
    assert sequential.representation_parts() == (c,)
    assert hierarchy.representation_parts() == (hierarchy.level_ensembles[-1],)


def test_a_compiled_model_is_recorded_through_its_eager_module(molecules):
    model = _build(
        "GCN",
        {"hidden_channels": 16, "num_layers": 2, "out_channels": 2},
        "graph_regression",
        molecules[0],
    ).eval()
    compiled = torch.compile(model, backend="eager")
    batch = Batch.from_data_list(molecules)
    with recording_representation(compiled) as recorder, torch.no_grad():
        assert recorder.model is model
        _forward(recorder.model, batch)
        (block,) = recorder.take()
    assert block.values.shape == (batch.num_nodes, 16)


def test_every_forward_is_checked_and_hooks_are_removed(molecules):
    """A site not reached in one forward (Polynormer's run-time `_global` head) is refused for
    that forward; the hooks leave with the context."""
    features = molecules[0].x.size(1)
    model = _build(
        "Polynormer",
        {"in_channels": features, "local_layers": 2, "global_layers": 1, **H},
        "node_regression",
        molecules[0],
    ).eval()
    batch = Batch.from_data_list(molecules)
    with recording_representation(model) as recorder, torch.no_grad():
        recorder.model(batch.x, batch.edge_index, batch=batch.batch)
        assert len(recorder.take()) == 1
        model._global = True
        recorder.model(batch.x, batch.edge_index, batch=batch.batch)
        with pytest.raises(RepresentationUnavailableError, match="ran 0 times"):
            recorder.take()
        model._global = False
    site = representation_sites(model)[0].module
    assert not site._forward_pre_hooks and not site._forward_hooks


def test_molecule_blocks_refuses_rows_of_another_level(molecules):
    batch = Batch.from_data_list(molecules)
    model = _build(
        "GCN",
        {"hidden_channels": 16, "num_layers": 2, "out_channels": 2},
        "node_regression",
        molecules[0],
    ).eval()
    with recording_representation(model) as recorder, torch.no_grad():
        _forward(recorder.model, batch)
        (block,) = recorder.take()
    with pytest.raises(RepresentationUnavailableError, match="rows for"):
        molecule_blocks([block], batch.batch[:-1], batch.num_graphs)


def test_the_example_plugin_declares_and_passes(molecules):
    from milia_pipeline.plugins.models.example_models.model import ExampleGNN

    hyperparameters = {
        "in_channels": molecules[0].x.size(1),
        "hidden_channels": 8,
        "out_channels": 2,
    }
    caps = check_model_capabilities(ExampleGNN, hyperparameters, molecules)
    assert caps.representation == RepresentationSpec("readout", "input", "node")
