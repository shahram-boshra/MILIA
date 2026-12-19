"""One call plan per built model decides its inputs in training, at serving and in export.

``call_plan.call_plan`` (resolved once per model, from declarations) is the only place that
decides which data inputs a model gets: the Trainer, the Predictor, the wrappers and compositions
(per member) and export read it alike (Google's Rules of ML #32: reuse code between training and
serving; #37: the same example gets the same score). These tests build models as MILIA does and
prove: the Predictor's output equals the Trainer's forward for every composition with a 3D
member, for direct 3D models and for networks that take edge features only as built (PyG ``GAT``
and ``PNA`` with ``edge_dim``); data without an input the plan names is refused before the call,
naming it; a model's own error surfaces unchanged after one call; the class name of a
composition plays no part; every registry network is planned as it declares; the plan is
recorded, compared at load, and derived from the record for a checkpoint written before plans.
"""

from __future__ import annotations

import uuid

import pytest
import torch
import torch_geometric.typing as pyg_typing
from torch import nn
from torch_geometric.data import Batch, Data
from torch_geometric.loader import DataLoader

from milia_pipeline.models.call_plan import call_plan, network_plan
from milia_pipeline.models.capabilities import (
    ModelCapabilities,
    ModelCapabilityError,
    OutputSpec,
    attach_capabilities,
    get_model_capabilities,
)
from milia_pipeline.models.factory.model_factory import ModelFactory
from milia_pipeline.models.post_training.inference.predictor import Predictor
from milia_pipeline.models.registry import model_registry
from milia_pipeline.models.registry.model_registry import get_model, list_models
from milia_pipeline.models.registry.pyg_introspector import build_metadata_for_class
from milia_pipeline.models.training.trainer import Trainer

FEATURES = 4
TARGETS = 3


class Toy3D(nn.Module):
    """A 3D network as SchNet is called (``forward(z, pos, batch)``), declared, no radius op."""

    def __init__(self, hidden_channels: int = 8):
        super().__init__()
        self.embedding = nn.Embedding(20, hidden_channels)
        self.lin = nn.Linear(hidden_channels + 3, 1)

    def forward(self, z, pos, batch=None):
        return self.lin(torch.cat([self.embedding(z), pos], dim=-1))

    @classmethod
    def milia_capabilities(cls, hyperparameters):
        return ModelCapabilities(
            outputs=(OutputSpec("features", "node", "features", width=1),),
            requires_positions=True,
            uses_graph_structure=False,
        )


class Blend(nn.Module):
    """A plugin-style composition whose class name says nothing about composing."""

    def __init__(self, member: nn.Module):
        super().__init__()
        self.member = member

    def forward(self, x, edge_index, batch=None, **kwargs):
        return self.member(kwargs["z"], kwargs["pos"], batch)


def _graphs(n: int = 3) -> list[Data]:
    gen = torch.Generator().manual_seed(0)
    graphs = []
    for nodes in range(3, 3 + n):
        ring = torch.arange(nodes)
        graphs.append(
            Data(
                x=torch.randn(nodes, FEATURES, generator=gen),
                edge_index=torch.stack([ring, (ring + 1) % nodes]),
                z=torch.randint(1, 9, (nodes,), generator=gen),
                pos=torch.randn(nodes, 3, generator=gen),
                y=torch.randn(1, TARGETS, generator=gen),
            )
        )
    return graphs


@pytest.fixture
def toy3d():
    """Register ``Toy3D`` for graph regression; remove it afterwards."""
    name = f"Toy3D{uuid.uuid4().hex[:8]}"
    metadata = build_metadata_for_class(name, Toy3D, f"{__name__}:Toy3D")
    assert model_registry.registry.register_model(
        name, Toy3D, metadata.model_copy(update={"supported_tasks": ["graph_regression"]})
    )
    yield name
    model_registry.registry.unregister_model(name)


def _pair(model, tmp_path):
    """The Trainer and the Predictor built on ``model`` as MILIA builds them."""
    graphs = _graphs()
    trainer = Trainer(
        model=model,
        train_loader=DataLoader(graphs, batch_size=len(graphs)),
        optimizer=torch.optim.SGD(model.parameters(), lr=0.1),
        device=torch.device("cpu"),
    )
    predictor = Predictor(model=model, working_root_dir=tmp_path, device=torch.device("cpu"))
    return trainer, predictor, Batch.from_data_list(graphs)


def _same_outputs(model, tmp_path):
    trainer, predictor, batch = _pair(model, tmp_path)
    model.eval()
    with torch.no_grad():
        trained = trainer._forward_pass(batch)
        served = predictor._forward(batch)
    assert served.shape == trained.shape
    torch.testing.assert_close(served, trained, rtol=0, atol=0)
    return trainer, predictor, served


def _ensemble(strategy, members):
    return ModelFactory().create_model(
        name="ensemble",
        hyperparameters={
            "ensemble_config": {"strategy": strategy, "fusion": "mean", "models": members},
            "out_channels": TARGETS,
        },
        task_type="graph_regression",
        sample_data=_graphs(1)[0],
    )


def _gcn(in_channels: int = FEATURES, **extra):
    return {
        "name": "GCN",
        "hyperparameters": {"in_channels": in_channels, "hidden_channels": 8, "num_layers": 2},
        **extra,
    }


# --- compositions with a 3D member ----------------------------------------------------------------
@pytest.mark.parametrize("strategy", ["parallel", "sequential", "hierarchical"])
def test_composition_with_a_3d_member_serves_what_it_trains(toy3d, strategy, tmp_path):
    toy = {"name": toy3d, "hyperparameters": {}}
    members = {
        "parallel": [_gcn(), toy],
        "sequential": [toy, _gcn(in_channels=1)],
        "hierarchical": [_gcn(level=0), {**toy, "level": 1}],
    }[strategy]
    model = _ensemble(strategy, members)

    trainer, predictor, served = _same_outputs(model, tmp_path)

    assert served.shape == (3, TARGETS)
    assert predictor.call_plan == trainer.call_plan
    # Node features from the data unless only a later stage takes them (as the previous output)
    assert {"z", "pos"} <= set(trainer.call_plan.inputs)
    assert ("x" in trainer.call_plan.inputs) is (strategy != "sequential")


def test_composition_is_routed_by_declaration_not_class_name(tmp_path):
    model = Blend(Toy3D())
    trainer, predictor, served = _same_outputs(model, tmp_path)
    assert {"z", "pos"} <= set(trainer.call_plan.inputs)
    assert served.shape == (sum(g.num_nodes for g in _graphs()), 1)


def test_a_class_name_alone_routes_nothing():
    class ParallelEnsemble(nn.Module):
        def forward(self, x, edge_index, **kwargs):
            return x

    assert call_plan(ParallelEnsemble()).inputs == ("x", "edge_index")


# --- direct 3D models -----------------------------------------------------------------------------
def test_direct_3d_model_is_called_by_keyword(toy3d, tmp_path):
    model = ModelFactory().create_model(
        name=toy3d, hyperparameters={"out_channels": TARGETS}, task_type="graph_regression"
    )
    trainer, predictor, served = _same_outputs(model, tmp_path)
    batch = Batch.from_data_list(_graphs())
    with torch.no_grad():
        direct = model(z=batch.z, pos=batch.pos, batch=batch.batch)
    torch.testing.assert_close(served, direct, rtol=0, atol=0)
    assert predictor.call_plan.inputs == ("z", "pos", "batch", "num_graphs")


NEEDS_RADIUS = pytest.mark.skipif(
    not pyg_typing.WITH_RADIUS, reason="radius_graph needs pyg-lib with the radius op"
)


@NEEDS_RADIUS
@pytest.mark.parametrize("name", ["SchNet", "ViSNet"])
def test_pyg_3d_models_serve_what_they_train(name, tmp_path):
    hyperparameters = {"hidden_channels": 16, "num_layers": 2, "out_channels": TARGETS}
    if name == "SchNet":
        hyperparameters = {
            "hidden_channels": 16,
            "num_filters": 16,
            "num_interactions": 2,
            "out_channels": TARGETS,
        }
    model = ModelFactory().create_model(
        name=name, hyperparameters=hyperparameters, task_type="graph_regression"
    )
    _, predictor, served = _same_outputs(model, tmp_path)
    assert served.shape == (3, TARGETS)
    assert {"z", "pos"} <= set(predictor.call_plan.inputs) and "x" not in predictor.call_plan.inputs


# --- refusals and errors --------------------------------------------------------------------------
@pytest.mark.parametrize("missing", ["z", "pos"])
def test_data_without_positions_is_refused_naming_it(missing, tmp_path):
    trainer, predictor, batch = _pair(Blend(Toy3D()), tmp_path)
    delattr(batch, missing)
    for forward in (trainer._forward_pass, predictor._forward):
        with pytest.raises(ValueError, match=f"the data has no '{missing}'"):
            forward(batch)


def test_a_model_error_surfaces_after_one_call(tmp_path):
    class Failing(Blend):
        def forward(self, x, edge_index, batch=None, **kwargs):
            raise ValueError("member failed")

    _, predictor, batch = _pair(Failing(Toy3D()), tmp_path)
    calls = []
    with pytest.raises(ValueError, match="member failed"):
        predictor._forward(batch, before_call=lambda: calls.append(1))
    assert calls == [1]


def test_a_model_that_requires_positions_must_accept_them():
    class Closed(nn.Module):
        def __init__(self):
            super().__init__()
            self.member = Toy3D()

        def forward(self, x, edge_index, batch=None):
            return x

    with pytest.raises(ValueError, match="accepts no such keyword"):
        call_plan(Closed())


def test_no_positions_without_a_declaration():
    class GNN(nn.Module):
        def forward(self, x, edge_index, pos=None):
            return x

    plan = call_plan(GNN())
    assert plan.inputs == ("x", "edge_index")
    assert set(plan.kwargs(_graphs(1)[0])) == {"x", "edge_index"}


# --- every registry network is routed as it declares ------------------------------------------
def test_every_registry_network_is_planned_as_it_declares():
    """Read at run time (the registry's contents at collection depend on what was imported)."""
    checked, mismatched = [], []
    for name in list_models():
        model_class = get_model(name)
        if not (isinstance(model_class, type) and issubclass(model_class, nn.Module)):
            continue
        capabilities = get_model_capabilities(model_class, {})
        network = model_class.__new__(model_class)
        nn.Module.__init__(network)
        attach_capabilities(network, capabilities)
        try:
            plan = network_plan(network)
        except ModelCapabilityError:
            # A refused class whose forward takes other inputs (labels, masks), or an entry point
            # whose inputs come from a submodule the bare instance lacks; never a 3D network
            assert not capabilities.requires_positions, name
            continue
        checked.append(name)
        if capabilities.requires_positions != ({"z", "pos"} <= set(plan.inputs)):
            mismatched.append((name, plan, capabilities.requires_positions))
        if capabilities.requires_positions and "x" in plan.inputs:
            mismatched.append((name, plan, "takes node features"))
    assert not mismatched
    # The PyG 3D networks of the registry are among those checked, and require positions
    three_d = {"SchNet", "DimeNet", "DimeNetPlusPlus", "ViSNet", "GNNFF"}
    assert three_d <= set(checked)
    assert all(get_model_capabilities(get_model(name), {}).requires_positions for name in three_d)


# --- edge features as built --------------------------------------------------------------------
def _edge_graphs() -> list[Data]:
    graphs = _graphs()
    for graph in graphs:
        graph.edge_attr = torch.randn(graph.edge_index.size(1), 3)
    return graphs


def _built(name: str, task: str = "graph_regression", **extra):
    torch.manual_seed(0)
    return ModelFactory().create_model(
        name=name,
        hyperparameters={"hidden_channels": 8, "num_layers": 2, "out_channels": TARGETS, **extra},
        task_type=task,
        sample_data=_edge_graphs()[0],
    )


@pytest.mark.parametrize(
    ("name", "extra", "takes"),
    [
        ("GCN", {}, False),
        ("GAT", {}, False),
        ("GAT", {"edge_dim": 3}, True),
        ("PNA", {"edge_dim": 3}, True),
    ],
    ids=["GCN", "GAT", "GAT-edge_dim", "PNA-edge_dim"],
)
def test_edge_features_reach_a_network_only_as_built(name, extra, takes, tmp_path):
    model = _built(name, **extra)
    assert call_plan(model).takes("edge_attr") is takes
    graphs = _edge_graphs()
    trainer = Trainer(
        model=model,
        train_loader=DataLoader(graphs, batch_size=len(graphs)),
        optimizer=torch.optim.SGD(model.parameters(), lr=0.1),
        device=torch.device("cpu"),
    )
    predictor = Predictor(model=model, working_root_dir=tmp_path, device=torch.device("cpu"))
    batch = Batch.from_data_list(graphs)
    model.eval()
    with torch.no_grad():
        torch.testing.assert_close(predictor._forward(batch), trainer._forward_pass(batch))
    if takes:  # every edge-feature parameter takes part in the loss
        model.train()
        trainer._forward_pass(batch).sum().backward()
        edge_parameters = [
            p for n, p in model.named_parameters() if "edge" in n and p.requires_grad
        ]
        assert edge_parameters and all(p.grad is not None for p in edge_parameters)


def test_gcn_keeps_its_self_loops_with_edge_features_in_the_data():
    """GCN is defined with self-loops (A + I); the factory no longer switches them off."""
    model = _built("GCN", add_self_loops=True)
    convs = [m for m in model.modules() if type(m).__name__ == "GCNConv"]
    assert convs and all(conv.add_self_loops for conv in convs)
    out = call_plan(model).call(model, Batch.from_data_list(_edge_graphs()))
    assert out.shape == (3, TARGETS)


# --- the plan a checkpoint runs with ----------------------------------------------------------
def test_a_recorded_plan_must_match_the_rebuilt_model():
    from milia_pipeline.exceptions import CheckpointError
    from milia_pipeline.models.post_training.inference.model_loader import _as_trained_call_plan

    model = _built("GCN")
    recorded = call_plan(model).to_record()
    assert _as_trained_call_plan(model, {"call_plan": recorded}, "GCN") == call_plan(model)
    other = {**recorded, "inputs": [*recorded["inputs"], "edge_attr"]}
    with pytest.raises(CheckpointError, match="trained with the call plan"):
        _as_trained_call_plan(model, {"call_plan": other}, "GCN")
    with pytest.raises(CheckpointError, match="version"):
        _as_trained_call_plan(model, {"call_plan": {**recorded, "version": 99}}, "GCN")


def test_a_checkpoint_before_plans_runs_as_its_record_says(caplog):
    from milia_pipeline.models.post_training.inference.model_loader import _as_trained_call_plan

    # Optional edge features (GAT built with edge_dim) were withheld in training: withheld now
    gat = _built("GAT", edge_dim=3)
    plan = _as_trained_call_plan(gat, {"uses_edge_features": False}, "GAT")
    assert not plan.takes("edge_attr") and call_plan(gat) == plan
    assert "trained without edge features" in caplog.text
    # Required ones (AttentiveFP) reached the network in training: kept
    afp = _built("AttentiveFP", edge_dim=3, num_timesteps=2)
    assert _as_trained_call_plan(afp, {"uses_edge_features": False}, "AttentiveFP").takes(
        "edge_attr"
    )
    # Without the record key, the rebuilt model's plan applies
    assert _as_trained_call_plan(_built("GAT", edge_dim=3), {}, "GAT").takes("edge_attr")


# --- fine-tuning freezes the encoder by declared structure ------------------------------------
def test_the_encoder_frozen_is_what_computes_the_representation(tmp_path):
    from milia_pipeline.models.post_training.transfer_learning.fine_tuner import (
        FineTuner,
        FreezeStrategy,
    )

    model = _built("GCN")
    tuner = FineTuner(model=model, hyper_parameters={}, working_root_dir=tmp_path)
    tuner.prepare_for_finetuning(freeze_strategy=FreezeStrategy.ENCODER)
    frozen = {n for n, p in model.named_parameters() if not p.requires_grad}
    # GCN's representation is the input of its last convolution: that convolution trains
    assert frozen and all(n.startswith("model.convs.0.") for n in frozen)
    assert all(p.requires_grad for n, p in model.named_parameters() if "convs.1." in n)


def test_a_model_without_a_representation_has_no_encoder_to_freeze(tmp_path):
    from milia_pipeline.models.post_training.transfer_learning.fine_tuner import (
        FineTuner,
        FreezeStrategy,
    )

    model = _built("MLP", num_layers=1)
    tuner = FineTuner(model=model, hyper_parameters={}, working_root_dir=tmp_path)
    with pytest.raises(ValueError, match="needs the model's representation"):
        tuner.prepare_for_finetuning(freeze_strategy=FreezeStrategy.ENCODER)
