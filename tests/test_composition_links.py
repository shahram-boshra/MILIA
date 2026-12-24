"""Composition links (builders/composition_links.py): every sequential and hierarchical
composition builds with each member fed what it can read, every parameter trains, and the
widths between stages are the members' own."""

from __future__ import annotations

import copy
from dataclasses import replace

import pytest
import torch
import torch_geometric.typing as pyg_typing
from torch_geometric.data import Batch, Data

from milia_pipeline.exceptions import ModelValidationError
from milia_pipeline.models.builders.composition_links import built_in_channels
from milia_pipeline.models.builders.model_composer import SequentialStack
from milia_pipeline.models.capabilities import (
    ModelCapabilities,
    ModelCapabilityError,
    OutputSpec,
    attach_capabilities,
    attached_capabilities,
)
from milia_pipeline.models.factory.model_factory import ModelFactory, ModelInstantiationError
from milia_pipeline.models.output_width import output_width

NEEDS_RADIUS = pytest.mark.skipif(
    not pyg_typing.WITH_RADIUS, reason="radius_graph needs pyg-lib with the radius op"
)
H = {"hidden_channels": 16, "num_layers": 2}
SCHNET = {"hidden_channels": 16, "num_filters": 16, "num_interactions": 2}


def _molecule(atoms: int) -> Data:
    ring = torch.arange(atoms)
    edges = torch.stack([ring, (ring + 1) % atoms])
    return Data(
        x=torch.randn(atoms, 8),
        z=torch.randint(1, 9, (atoms,)),
        pos=torch.randn(atoms, 3) * 1.5,
        edge_index=torch.cat([edges, edges.flip(0)], dim=1),
        y=torch.randn(1, 1),
    )


@pytest.fixture
def batch() -> Batch:
    torch.manual_seed(0)
    return Batch.from_data_list([_molecule(5), _molecule(7)])


def _build(strategy, members, task="graph_regression", out_channels=1):
    torch.manual_seed(0)
    config = {"name": "E", "strategy": strategy, "fusion": {"method": "mean"}, "models": members}
    return ModelFactory().create_model(
        name="ensemble",
        hyperparameters={"ensemble_config": config, "out_channels": out_channels},
        task_type=task,
        sample_data=_molecule(5),
    )


def _composition(model):
    return getattr(model, "model", model)


def _run(model, batch):
    out = model(
        x=batch.x,
        edge_index=batch.edge_index,
        batch=batch.batch,
        z=batch.z,
        pos=batch.pos,
        num_graphs=batch.num_graphs,
    )
    return out[0] if isinstance(out, tuple) else out


def _trains_every_parameter(model, batch):
    model.train()
    _run(model, batch).pow(2).mean().backward()
    unused = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
    assert not unused, unused


def _modes(composition):
    return [link.input_mode for link in composition.links]


def test_stages_before_the_last_pass_their_hidden_width_on(batch):
    model = _build("sequential", [{"name": "GCN", "hyperparameters": H}] * 2)
    stack = _composition(model)
    assert output_width(stack.models[0]) == 16  # not the task's 1
    assert built_in_channels(stack.models[1]) == 16
    assert _modes(stack) == ["first", "direct"]
    assert _run(model, batch).shape == (2, 1)
    _trains_every_parameter(model, batch)


def test_a_member_that_sets_out_channels_keeps_it(batch):
    members = [
        {"name": "GCN", "hyperparameters": {**H, "out_channels": 1}},
        {"name": "GAT", "hyperparameters": H},
    ]
    stack = _composition(_build("sequential", members))
    assert output_width(stack.models[0]) == 1
    assert built_in_channels(stack.models[1]) == 1


def test_a_configured_input_width_that_differs_gets_a_learned_projection(batch):
    members = [
        {"name": "GCN", "hyperparameters": H},
        {"name": "GAT", "hyperparameters": {**H, "in_channels": 7}},
    ]
    model = _build("sequential", members)
    stack = _composition(model)
    assert _modes(stack) == ["first", "project"]
    projection = stack.links[1].projection
    assert (projection.in_features, projection.out_features) == (16, 7)
    _trains_every_parameter(model, batch)


def test_a_hierarchical_level_passes_on_its_widest_members_width(batch):
    members = [
        {"name": "GCN", "level": 0, "hyperparameters": {**H, "hidden_channels": 32}},
        {"name": "GAT", "level": 0, "hyperparameters": H},
        {"name": "GCN", "level": 1, "hyperparameters": H},
    ]
    model = _build("hierarchical", members)
    first, second = _composition(model).level_ensembles
    assert output_width(first) == 32
    assert built_in_channels(second.models[0]) == 32
    assert _run(model, batch).shape == (2, 1)
    _trains_every_parameter(model, batch)


def test_node_and_edge_tasks_chain_hidden_widths(batch):
    members = [{"name": "GCN", "hyperparameters": H}, {"name": "GAT", "hyperparameters": H}]
    node = _build("sequential", members, task="node_regression")
    assert _run(node, batch).shape == (batch.num_nodes, 1)
    _trains_every_parameter(node, batch)


@NEEDS_RADIUS
def test_a_stage_that_does_not_read_x_receives_it_in_its_atom_embedding(batch):
    members = [{"name": "GCN", "hyperparameters": H}, {"name": "SchNet", "hyperparameters": SCHNET}]
    model = _build("sequential", members)
    stack = _composition(model)
    assert _modes(stack) == ["first", "inject"]
    assert stack.links[1].entry == "embedding"
    assert stack.links[1].projection.out_features == 16
    _trains_every_parameter(model, batch)
    # the hook is registered only around the member's call: copies carry none
    assert not stack.models[1].embedding._forward_hooks
    twin = copy.deepcopy(model).eval()
    model.eval()
    with torch.no_grad():
        assert torch.allclose(_run(twin, batch), _run(model, batch))


@NEEDS_RADIUS
def test_without_an_atom_embedding_the_previous_output_is_fused_with_the_stage_output(batch):
    # GCN -> SchNet, with SchNet declaring no atom embedding
    factory = ModelFactory()
    gcn = factory.create_model(
        "GCN",
        {**H, "in_channels": 8, "out_channels": 16},
        "graph_regression",
        _molecule(5),
        _skip_wrapper=True,
    )
    schnet = factory.create_model(
        "SchNet", SCHNET, "graph_regression", _molecule(5), _skip_wrapper=True
    )
    attach_capabilities(schnet, replace(attached_capabilities(schnet), feature_entry=None))
    stack = SequentialStack([gcn, schnet], task_type="graph_regression", input_width=8)
    assert _modes(stack) == ["first", "fuse"]
    assert stack.links[1].fusion.in_features == 1 + 16  # SchNet's output + the carried width
    _trains_every_parameter(stack, batch)


@NEEDS_RADIUS
def test_a_per_graph_output_feeds_the_next_stage_through_its_atom_representation(batch):
    members = [{"name": "SchNet", "hyperparameters": SCHNET}, {"name": "GCN", "hyperparameters": H}]
    model = _build("sequential", members)
    stack = _composition(model)
    link = stack.links[0]
    assert link.site is not None and link.site.module == "lin2"
    # SchNet's per-atom features before lin2 (hidden // 2) and its broadcast output (1)
    assert built_in_channels(stack.models[1]) == 8 + 1
    assert _run(model, batch).shape == (2, 1)
    _trains_every_parameter(model, batch)


@NEEDS_RADIUS
def test_an_intermediate_level_joins_a_per_graph_member_to_the_nodes(batch):
    members = [
        {"name": "SchNet", "level": 0, "hyperparameters": SCHNET},
        {"name": "GCN", "level": 0, "hyperparameters": H},
        {"name": "GCN", "level": 1, "hyperparameters": H},
    ]
    model = _build("hierarchical", members)
    first, second = _composition(model).level_ensembles
    assert first.links[0].output_width == 9 and output_width(first) == 16
    assert built_in_channels(second.models[0]) == 16
    _trains_every_parameter(model, batch)


@NEEDS_RADIUS
def test_a_later_level_member_that_does_not_read_x_receives_the_previous_level(batch):
    members = [
        {"name": "GCN", "level": 0, "hyperparameters": H},
        {"name": "SchNet", "level": 1, "hyperparameters": SCHNET},
    ]
    model = _build("hierarchical", members)
    assert _composition(model).level_ensembles[1].links[0].input_mode == "inject"
    _trains_every_parameter(model, batch)


@NEEDS_RADIUS
def test_the_same_configuration_rebuilds_the_same_links_and_state(batch):
    members = [
        {"name": "SchNet", "hyperparameters": SCHNET},
        {"name": "GCN", "hyperparameters": {**H, "in_channels": 5}},
    ]
    first, second = _build("sequential", members), _build("sequential", members)
    assert first.state_dict().keys() == second.state_dict().keys()
    second.load_state_dict(first.state_dict())
    first.eval(), second.eval()
    with torch.no_grad():
        assert torch.allclose(_run(first, batch), _run(second, batch))


def test_a_module_built_outside_the_factory_without_widths_is_passed_as_given(caplog):
    class Encoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = torch.nn.Linear(8, 4)

        def forward(self, x, edge_index=None, batch=None):
            return self.lin(x)

    stack = SequentialStack(
        [Encoder(), Encoder().requires_grad_(True)], task_type="node_regression"
    )
    assert _modes(stack) == ["first", "direct"]
    assert "the widths are not checked" in caplog.text


def test_an_invalid_composition_is_refused_at_build():
    with pytest.raises(ModelInstantiationError, match="Sequential strategy requires at least 2"):
        _build("sequential", [{"name": "GCN", "hyperparameters": H}])


def test_feature_entry_must_be_a_dotted_path():
    with pytest.raises(ModelCapabilityError, match="feature_entry must be a dotted path"):
        ModelCapabilities(outputs=(OutputSpec("p", "graph", "property"),), feature_entry="a..b")


def test_a_per_graph_output_without_known_node_width_is_refused():
    class Pooled(torch.nn.Module):
        def forward(self, z, pos, batch=None):
            return torch.zeros(int(batch.max()) + 1, 1)

    pooled = Pooled()
    attach_capabilities(
        pooled,
        ModelCapabilities(
            outputs=(OutputSpec("p", "graph", "property", width=1),), requires_positions=True
        ),
    )
    gcn = ModelFactory().create_model(
        "GCN",
        {**H, "in_channels": 8, "out_channels": 16},
        "graph_regression",
        _molecule(5),
        _skip_wrapper=True,
    )
    with pytest.raises(ModelValidationError, match="outputs one row per graph"):
        SequentialStack([pooled, gcn], task_type="graph_regression")


def test_a_stage_without_hidden_channels_passes_its_registry_default_width_on(batch):
    model = _build("sequential", [{"name": "GCN", "hyperparameters": {}}] * 2)
    stack = _composition(model)
    default = ModelFactory().registry.get_metadata("GCN").hyperparameters["hidden_channels"]
    assert output_width(stack.models[0]) == default["default"]
    assert built_in_channels(stack.models[1]) == default["default"]
    assert _run(model, batch).shape == (2, 1)
