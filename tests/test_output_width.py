"""The output width is resolved when the model is built, and its projections exist before training.

A projection created in ``forward`` is missing from an optimizer built before the first batch, so
it is never trained (PyTorch builds the optimizer from the parameters that exist). These tests
build models the way MILIA trains them (``ModelFactory.create_model``, then the optimizer) and
prove: the projection exists after construction, the optimizer holds it, a step changes it,
``forward`` adds no module, and a state dict saved by the lazy implementation loads strict.
"""

from __future__ import annotations

import uuid

import pytest
import torch
import torch_geometric.typing as pyg_typing
from torch import nn
from torch_geometric.data import Batch, Data

from milia_pipeline.exceptions import ModelInstantiationError
from milia_pipeline.models.capabilities import ModelCapabilities, OutputSpec
from milia_pipeline.models.factory.model_factory import (
    EdgeLevelModelWrapper,
    GraphLevelModelWrapper,
    ModelFactory,
)
from milia_pipeline.models.output_width import (
    built_out_channels,
    measure_output_width,
    output_width,
    record_output_width,
    resolve_output_width,
)
from milia_pipeline.models.registry import model_registry
from milia_pipeline.models.registry.pyg_introspector import build_metadata_for_class

IN_CHANNELS = 4
TARGETS = 3


class UndeclaredScalarNet(nn.Module):
    """One value per node whatever the task, no ``out_channels`` and no declared width."""

    def __init__(self, in_channels: int = IN_CHANNELS, hidden_channels: int = 8):
        super().__init__()
        self.lin1 = nn.Linear(in_channels, hidden_channels)
        self.lin2 = nn.Linear(hidden_channels, 1)

    def forward(self, x, edge_index, batch=None):
        return self.lin2(torch.relu(self.lin1(x)))


class DeclaredScalarNet(UndeclaredScalarNet):
    """The same network declaring its width, as SchNet and ViSNet do in MILIA's registry."""

    @classmethod
    def milia_capabilities(cls, hyperparameters):
        return ModelCapabilities(outputs=(OutputSpec("features", "node", "features", width=1),))


def _graphs(n: int = 2) -> list[Data]:
    gen = torch.Generator().manual_seed(0)
    graphs = []
    for nodes in range(3, 3 + n):
        ring = torch.arange(nodes)
        edge_index = torch.stack([ring, (ring + 1) % nodes])
        graphs.append(
            Data(
                x=torch.randn(nodes, IN_CHANNELS, generator=gen),
                edge_index=edge_index,
                y=torch.randn(1, TARGETS, generator=gen),
            )
        )
    return graphs


@pytest.fixture
def registered():
    """Register the two test networks; remove them afterwards."""
    registry = model_registry.registry
    names = {}
    for cls in (UndeclaredScalarNet, DeclaredScalarNet):
        name = f"{cls.__name__}{uuid.uuid4().hex[:8]}"
        metadata = build_metadata_for_class(name, cls, f"{__name__}:{cls.__name__}")
        assert registry.register_model(
            name, cls, metadata.model_copy(update={"supported_tasks": ["graph_regression"]})
        )
        names[cls] = name
    yield names
    for name in names.values():
        registry.unregister_model(name)


def _create(name, sample_data=None, **hyperparameters):
    return ModelFactory().create_model(
        name=name,
        hyperparameters={"in_channels": IN_CHANNELS, "out_channels": TARGETS, **hyperparameters},
        task_type="graph_regression",
        sample_data=sample_data,
    )


def _step(model, optimizer, batch):
    out = model(batch.x, batch.edge_index, batch=batch.batch)
    torch.nn.functional.mse_loss(out, batch.y).backward()
    optimizer.step()
    return out


def _parameter_ids(optimizer):
    return {id(p) for group in optimizer.param_groups for p in group["params"]}


# --- resolution order -----------------------------------------------------------------------------
def test_declared_width_wins():
    model = UndeclaredScalarNet()
    assert resolve_output_width(model, 1, {"out_channels": 7}, None, model) == 1


def test_built_out_channels_then_attribute():
    model = UndeclaredScalarNet()
    assert built_out_channels(model, {"out_channels": 7}) == 7
    model.out_channels = 5
    assert built_out_channels(model, {}) == 5
    assert built_out_channels(model, {"out_channels": None}) == 5
    assert built_out_channels(model, {"out_channels": True}) == 5  # a bool is not a width


def test_measured_on_sample_when_neither(registered):
    model = UndeclaredScalarNet().train()
    width = resolve_output_width(
        model, None, {}, _graphs(1)[0], lambda b: model(b.x, b.edge_index, b.batch)
    )
    assert width == 1
    assert model.training  # mode restored


def test_unknown_without_sample():
    assert resolve_output_width(UndeclaredScalarNet(), None, {}, None, None) is None


def test_measure_collates_a_single_graph():
    seen = []
    model = UndeclaredScalarNet()

    def forward(batch):
        seen.append(batch)
        return model(batch.x, batch.edge_index, batch.batch)

    assert measure_output_width(model, _graphs(1)[0], forward) == 1
    assert isinstance(seen[0], Batch) and seen[0].num_graphs == 1


def test_recorded_width_is_read_through_a_compiled_wrapper():
    model = UndeclaredScalarNet()
    record_output_width(model, 1)
    holder = nn.Module()
    holder._orig_mod = model
    assert output_width(holder) == 1


def test_edge_wrapper_measures_with_the_shared_function():
    """The edge wrapper's measurement is the shared one (one collation rule)."""
    import inspect

    source = inspect.getsource(EdgeLevelModelWrapper._measure_model_out_channels)
    assert "measure_output_width(" in source


# --- the factory builds the projection before training ------------------------------------------
@pytest.mark.parametrize("declared", [True, False], ids=["declared", "measured"])
def test_projection_is_built_trained_and_stable(registered, declared):
    torch.manual_seed(0)
    graphs = _graphs()
    name = registered[DeclaredScalarNet if declared else UndeclaredScalarNet]
    model = _create(name, sample_data=None if declared else graphs[0])
    assert isinstance(model, GraphLevelModelWrapper)

    projection = model.output_projection
    assert (projection.in_features, projection.out_features) == (1, TARGETS)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    assert {id(p) for p in projection.parameters()} <= _parameter_ids(optimizer)
    modules = {name for name, _ in model.named_modules()}
    before = projection.weight.detach().clone()

    out = _step(model, optimizer, Batch.from_data_list(graphs))

    assert out.shape == (len(graphs), TARGETS)
    assert not torch.equal(projection.weight, before)
    assert {name for name, _ in model.named_modules()} == modules


def test_undeclared_width_without_sample_is_refused(registered):
    with pytest.raises(ModelInstantiationError, match="declares no output width"):
        _create(registered[UndeclaredScalarNet])


def test_model_built_at_the_target_width_has_no_projection():
    model = _create("GCN", hidden_channels=8, num_layers=2)
    assert model.output_projection is None


def test_lazy_checkpoint_loads_strict_into_a_rebuilt_model(registered):
    """A state dict saved after the lazy projection was created loads strict, no sample."""
    torch.manual_seed(0)
    name = registered[DeclaredScalarNet]
    trained = _create(name)
    saved = trained.state_dict()
    assert {"output_projection.weight", "output_projection.bias"} <= set(saved)

    rebuilt = _create(name)
    rebuilt.load_state_dict(saved, strict=True)
    assert torch.equal(rebuilt.output_projection.weight, saved["output_projection.weight"])


def test_wrapper_forward_refuses_a_width_it_was_not_built_for():
    wrapper = GraphLevelModelWrapper(
        UndeclaredScalarNet(), "graph_regression", out_channels=TARGETS
    )
    batch = Batch.from_data_list(_graphs())
    with pytest.raises(ValueError, match="built without its width"):
        wrapper(batch.x, batch.edge_index, batch=batch.batch)


# --- heterogeneous ensembles ----------------------------------------------------------------------
def _ensemble(members, sample_data=None):
    config = {"strategy": "parallel", "fusion": "mean", "models": members}
    return ModelFactory().create_model(
        name="ensemble",
        hyperparameters={"ensemble_config": config, "out_channels": TARGETS},
        task_type="graph_regression",
        sample_data=sample_data,
    )


def _check_ensemble(model, graphs):
    ensemble = model.model
    projections = dict(ensemble._output_projections)
    assert projections, "a heterogeneous ensemble aligns its members at construction"
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    trained = [*projections.values()] + (
        [model.output_projection] if model.output_projection is not None else []
    )
    for projection in trained:
        assert {id(p) for p in projection.parameters()} <= _parameter_ids(optimizer)
    before = [p.weight.detach().clone() for p in trained]
    modules = {name for name, _ in model.named_modules()}

    _step(model, optimizer, Batch.from_data_list(graphs))

    assert all(not torch.equal(p.weight, b) for p, b in zip(trained, before, strict=True))
    assert {name for name, _ in model.named_modules()} == modules
    return projections


def test_heterogeneous_ensemble_projections_exist_before_training(registered):
    torch.manual_seed(0)
    graphs = _graphs()
    members = [
        {"name": registered[DeclaredScalarNet], "hyperparameters": {"in_channels": IN_CHANNELS}},
        {
            "name": "GCN",
            "hyperparameters": {"in_channels": IN_CHANNELS, "hidden_channels": 8, "num_layers": 2},
        },
    ]
    model = _ensemble(members, graphs[0])
    projections = _check_ensemble(model, graphs)

    # The rebuilt ensemble (no sample, as the loader rebuilds) loads the trained state strict
    rebuilt = _ensemble(members)
    assert set(rebuilt.model._output_projections) == set(projections)
    rebuilt.load_state_dict(model.state_dict(), strict=True)


NEEDS_RADIUS = pytest.mark.skipif(
    not pyg_typing.WITH_RADIUS, reason="radius_graph needs pyg-lib with the radius op"
)


def _molecules(n: int = 3) -> list[Data]:
    from milia_pipeline.models.post_training import convert_to_pyg

    gen = torch.Generator().manual_seed(0)
    graphs = [convert_to_pyg(s, format="smiles") for s in ("CCO", "c1ccccc1O", "CC(=O)N")[:n]]
    for g in graphs:
        g.z = torch.randint(1, 10, (g.num_nodes,), generator=gen)
        g.pos = torch.randn(g.num_nodes, 3, generator=gen) * 1.5
        g.y = torch.randn(1, TARGETS, generator=gen)
    return graphs


@NEEDS_RADIUS
def test_schnet_projection_exists_before_training():
    torch.manual_seed(0)
    graphs = _molecules()
    model = ModelFactory().create_model(
        name="SchNet",
        hyperparameters={
            "hidden_channels": 16,
            "num_filters": 16,
            "num_interactions": 2,
            "out_channels": TARGETS,
        },
        task_type="graph_regression",
    )
    assert (model.output_projection.in_features, model.output_projection.out_features) == (
        1,
        TARGETS,
    )
    projection = model.output_projection
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    assert {id(p) for p in projection.parameters()} <= _parameter_ids(optimizer)
    before = projection.weight.detach().clone()
    batch = Batch.from_data_list(graphs)

    out = model(z=batch.z, pos=batch.pos, batch=batch.batch)
    torch.nn.functional.mse_loss(out, batch.y).backward()
    optimizer.step()

    assert out.shape == (len(graphs), TARGETS)
    assert not torch.equal(projection.weight, before)


# --- the model is called to measure it only where a projection may need its width -----------------
class CountingNet(UndeclaredScalarNet):
    """Undeclared width, no ``out_channels``: counts the calls made to it."""

    calls = 0

    def forward(self, x, edge_index, batch=None):
        type(self).calls += 1
        return super().forward(x, edge_index, batch)


@pytest.fixture
def counting():
    name = f"CountingNet{uuid.uuid4().hex[:8]}"
    tasks = ["node_regression", "graph_regression", "link_prediction"]
    metadata = build_metadata_for_class(name, CountingNet, f"{__name__}:CountingNet")
    assert model_registry.registry.register_model(
        name, CountingNet, metadata.model_copy(update={"supported_tasks": tasks})
    )
    CountingNet.calls = 0
    yield name
    model_registry.registry.unregister_model(name)


def test_edge_tasks_never_call_the_model_to_measure_it(counting):
    graph = _graphs(1)[0]
    model = ModelFactory().create_model(
        name=counting,
        hyperparameters={"in_channels": IN_CHANNELS},
        task_type="link_prediction",
        sample_data=graph,
    )
    assert CountingNet.calls - 1 == 0  # the edge wrapper's own measurement of the embeddings
    assert output_width(getattr(model, "model", model)) is None


def test_a_node_task_measures_a_width_the_network_does_not_declare(counting):
    # A node task's rows are the network's own: an undeclared width is measured once, so a
    # network whose width differs from the task's gets its prediction head (HEAD_TASK_WIDTH)
    graph = _graphs(1)[0]
    model = ModelFactory().create_model(
        name=counting,
        hyperparameters={"in_channels": IN_CHANNELS, "out_channels": 1},
        task_type="node_regression",
        sample_data=graph,
    )
    assert CountingNet.calls == 1
    assert output_width(model) == 1


def test_the_graph_level_wrapper_measures_once(counting):
    model = _create(counting, sample_data=_graphs(1)[0])
    assert CountingNet.calls == 1
    assert model.output_projection.in_features == 1


def test_a_composition_member_is_measured(counting):
    model = _ensemble(
        [
            {"name": counting, "hyperparameters": {"in_channels": IN_CHANNELS}},
            {
                "name": "GCN",
                "hyperparameters": {
                    "in_channels": IN_CHANNELS,
                    "hidden_channels": 8,
                    "num_layers": 2,
                },
            },
        ],
        _graphs(1)[0],
    )
    assert CountingNet.calls == 1
    assert list(model.model._output_projections) == [f"proj_0_1_to_{TARGETS}"]


@pytest.mark.parametrize("name", ["GAE", "VGAE", "ARGA", "ARGVA"])
@pytest.mark.parametrize("task", ["link_prediction"])
def test_graph_autoencoders_build_with_a_sample_graph(name, task):
    """main and HPO pass a sample graph: an autoencoder's forward cannot be called on it."""
    model = ModelFactory().create_model(
        name=name,
        hyperparameters={"in_channels": IN_CHANNELS, "hidden_channels": 16, "out_channels": 8},
        task_type=task,
        sample_data=_graphs(1)[0],
    )
    assert isinstance(model, nn.Module)
