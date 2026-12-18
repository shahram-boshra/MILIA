"""Edge-level output widths follow the edge targets the trainer uses."""

from __future__ import annotations

import pytest
import torch
from torch_geometric.data import Batch, Data

from milia_pipeline.exceptions import DataCompatibilityError
from milia_pipeline.models.factory.model_factory import ModelFactory
from milia_pipeline.models.output_width import task_output_width

NUM_NODES = 5
EDGE_INDEX = torch.tensor([[0, 1, 2, 3, 4], [1, 2, 3, 4, 0]])
NUM_EDGES = EDGE_INDEX.size(1)


def _data(**edge_fields) -> Data:
    return Data(
        x=torch.randn(NUM_NODES, 4),
        edge_index=EDGE_INDEX,
        edge_attr=torch.randn(NUM_EDGES, 3),
        **edge_fields,
    )


@pytest.mark.parametrize(
    ("fields", "width"),
    [
        # edge_y: data preparation writes the selected edge targets there (an edge_value the
        # data may also carry is not a target of the task's specification)
        ({"edge_value": torch.randn(NUM_EDGES, 2), "edge_y": torch.randn(NUM_EDGES, 1)}, 1),
        ({"edge_y": torch.randn(NUM_EDGES, 1)}, 1),
        ({"edge_y": torch.randn(NUM_EDGES, 3)}, 3),
        ({"edge_y": torch.randn(NUM_EDGES)}, 1),
    ],
    ids=["edge_y-not-edge_value", "edge_y", "edge_y-3", "edge_y-1d"],
)
def test_edge_regression_width_follows_the_trainer_target(fields, width):
    assert task_output_width("edge_regression", _data(**fields)) == width


@pytest.mark.parametrize(
    "data",
    [None, Data(x=torch.randn(3, 4)), _data(edge_value=torch.randn(NUM_EDGES, 2)), _data()],
    ids=["no-sample", "no-edges", "edge_value-only", "no-edge-target"],
)
def test_edge_regression_width_without_an_edge_target(data):
    # An input (edge_attr) or another attribute is never a target: no width, refused
    with pytest.raises(DataCompatibilityError, match="edge_y"):
        task_output_width("edge_regression", data)


def _ensemble() -> dict:
    return {
        "ensemble_config": {
            "name": "EdgeEnsemble",
            "strategy": "parallel",
            "fusion": {"method": "mean"},
            "models": [
                {"name": "GCN", "hyperparameters": {"hidden_channels": 16}},
                {"name": "GraphSAGE", "hyperparameters": {"hidden_channels": 16}},
            ],
        }
    }


@pytest.mark.parametrize("mode", ["single", "ensemble"])
@pytest.mark.parametrize("target_width", [1, 2])
def test_edge_regression_outputs_one_column_per_target(mode, target_width):
    """Three edge features, ``target_width`` selected targets: the model outputs the targets."""
    sample = _data(edge_y=torch.randn(NUM_EDGES, target_width))
    factory = ModelFactory()
    if mode == "single":
        model = factory.create_model("GCN", {"hidden_channels": 16}, "edge_regression", sample)
    else:
        model = factory.create_model("ensemble", _ensemble(), "edge_regression", sample)

    batch = Batch.from_data_list([sample])
    out = model(batch.x, batch.edge_index, batch=batch.batch)
    assert out.size(0) == NUM_EDGES
    assert (out.size(-1) if out.dim() > 1 else 1) == target_width


def test_edge_classification_without_num_classes_is_refused():
    """No class count, no head: a default of 10 classes would train a head whose width is not
    the data's classes (cross-entropy accepts any width above the largest label)."""
    sample = _data(edge_y=torch.randint(0, 3, (NUM_EDGES,)))
    with pytest.raises(DataCompatibilityError, match="no class count"):
        ModelFactory().create_model("GCN", {"hidden_channels": 16}, "edge_classification", sample)


def test_edge_classification_with_num_classes_override():
    sample = _data(edge_y=torch.randint(0, 4, (NUM_EDGES,)))
    model, _ = ModelFactory().create_model_with_info(
        "GCN", {"hidden_channels": 16}, "edge_classification", sample, num_classes_override=4
    )
    assert model(sample.x, sample.edge_index).shape == (NUM_EDGES, 4)


def test_an_edge_regression_selection_is_sized_on_the_edge_targets_not_the_graph_targets():
    """The data carries graph targets too (as every registered dataset does: ``y`` with its
    names); a selection of all targets resolved for ``edge_regression`` (``edge_y``, as the trainer
    reads it) sizes the decoder on the edge targets. Before, it was sized on ``y`` (7 graph
    targets against a 1-column bond target)."""
    from milia_pipeline.models.factory.target_selection_config import TargetSelectionConfig

    sample = _data(edge_y=torch.randn(NUM_EDGES, 1), y=torch.randn(1, 7))
    sample.y_property_names = ["Etot", "U0", "zpves", "gap", "Eee", "Exc", "Edisp"]
    selection = TargetSelectionConfig.from_config(None).resolve_for_task("edge_regression", sample)
    assert selection.resolved_source_attr == "edge_y"
    model, info = ModelFactory().create_model_with_info(
        "GCN", {"hidden_channels": 16}, "edge_regression", sample, target_selection_config=selection
    )
    batch = Batch.from_data_list([sample])
    out = model(batch.x, batch.edge_index, batch=batch.batch)
    assert out.shape == (NUM_EDGES, 1)
