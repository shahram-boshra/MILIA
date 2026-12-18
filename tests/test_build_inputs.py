"""A checkpoint records every build input derived from the data, so a strict reload reproduces it.

The factory derives some constructor inputs from the sample graph: PyG ``PNA``'s degree histogram
(``deg``), the edge-feature width a network requires (``edge_dim``, PyG ``AttentiveFP``), the
width of an output a network does not declare (measured, PyG ``RECT_L``) and the widths of the
members of a sequential or hierarchical ensemble (chained). A checkpoint is rebuilt without a
sample graph: each input is recorded where it is derived (``models/build_inputs.py``) and the
rebuild, from ``hyperparameters_values`` alone, must load the trained weights strictly and give the
same predictions. The library helper ``create_training_pipeline`` records the build record and the
run's lineage when it is given the model's record.
"""

from __future__ import annotations

import logging

import pytest
import torch
from torch_geometric.data import Batch

from milia_pipeline.exceptions import ModelInstantiationError, ModelValidationError
from milia_pipeline.models.build_inputs import MEMBERS_KEY, OUTPUT_WIDTH_KEY, recorded_build_inputs
from milia_pipeline.models.call_plan import call_plan
from milia_pipeline.models.factory.model_factory import ModelFactory
from milia_pipeline.models.post_training import convert_to_pyg

SMILES = ("CCO", "c1ccccc1O", "CC(=O)O", "CCN", "CCCl", "OCCO", "c1ccncc1", "CC(C)O")


def _molecules():
    generator = torch.Generator().manual_seed(0)
    graphs = []
    for text in SMILES:
        graph = convert_to_pyg(text, format="smiles")
        graph.y = torch.randn(1, 2, generator=generator)
        graphs.append(graph)
    return graphs


def _built_and_rebuilt(name, hyperparameters, task_type="graph_regression"):
    graphs = _molecules()
    torch.manual_seed(0)
    factory = ModelFactory()
    model, info = factory.create_model_with_info(
        name=name, hyperparameters=dict(hyperparameters), task_type=task_type, sample_data=graphs[0]
    )
    recorded = info["hyperparameters_values"]
    rebuilt, _ = factory.create_model_with_info(
        name=name, hyperparameters=dict(recorded), task_type=task_type, sample_data=None
    )
    rebuilt.load_state_dict(model.state_dict(), strict=True)
    batch = Batch.from_data_list(graphs)
    model.eval()
    rebuilt.eval()
    with torch.no_grad():
        torch.testing.assert_close(
            call_plan(rebuilt).call(rebuilt, batch), call_plan(model).call(model, batch)
        )
    return recorded


@pytest.mark.parametrize("task_type", ["graph_regression", "link_prediction"])
def test_pna_records_its_degree_histogram(task_type):
    width = _molecules()[0].edge_attr.size(-1)
    recorded = _built_and_rebuilt(
        "PNA",
        {"hidden_channels": 8, "num_layers": 2, "out_channels": 2, "edge_dim": width},
        task_type,
    )
    assert isinstance(recorded["deg"], list) and all(isinstance(n, int) for n in recorded["deg"])


@pytest.mark.parametrize("strategy", ["sequential", "hierarchical"])
def test_an_ensemble_records_each_member_s_widths(strategy):
    members = [
        {"name": "GCN", "hyperparameters": {"hidden_channels": 8, "num_layers": 2}, "level": 0},
        {
            "name": "GAT",
            "hyperparameters": {"hidden_channels": 16, "num_layers": 2},
            "level": 1 if strategy == "hierarchical" else 0,
        },
    ]
    config = {"strategy": strategy, "fusion": "mean", "models": members}
    recorded = _built_and_rebuilt("ensemble", {"ensemble_config": config, "out_channels": 2})
    assert len(recorded[MEMBERS_KEY]) == 2
    # The second member's input width is the first member's output width (chained)
    first, second = recorded[MEMBERS_KEY]
    assert second["in_channels"] == first["out_channels"]


def test_an_ensemble_record_must_list_every_member():
    config = {
        "strategy": "sequential",
        "fusion": "mean",
        "models": [{"name": "GCN", "hyperparameters": {"hidden_channels": 8}}] * 2,
    }
    with pytest.raises(ModelInstantiationError, match="build inputs for 1 members"):
        ModelFactory().create_model_with_info(
            name="ensemble",
            hyperparameters={"ensemble_config": config, MEMBERS_KEY: [{}], "out_channels": 2},
            task_type="graph_regression",
            sample_data=None,
        )


def test_a_measured_output_width_is_recorded():
    recorded = _built_and_rebuilt("RECT_L", {"hidden_channels": 8})
    assert recorded[OUTPUT_WIDTH_KEY] == _molecules()[0].x.size(-1)


def test_a_required_edge_dim_is_the_data_s_edge_feature_width():
    graphs = _molecules()
    model = ModelFactory().create_model(
        name="AttentiveFP",
        hyperparameters={
            "hidden_channels": 8,
            "num_layers": 2,
            "num_timesteps": 2,
            "out_channels": 2,
        },
        task_type="graph_regression",
        sample_data=graphs[0],
    )
    network = model.model
    assert recorded_build_inputs(network)["edge_dim"] == graphs[0].edge_attr.size(-1)
    _built_and_rebuilt(
        "AttentiveFP",
        {"hidden_channels": 8, "num_layers": 2, "num_timesteps": 2, "out_channels": 2},
    )


def test_a_required_edge_dim_without_data_or_value_is_refused():
    with pytest.raises(ModelValidationError, match="requires edge_dim"):
        ModelFactory().create_model(
            name="AttentiveFP",
            hyperparameters={
                "in_channels": 6,
                "hidden_channels": 8,
                "num_layers": 2,
                "num_timesteps": 2,
                "out_channels": 2,
            },
            task_type="graph_regression",
            sample_data=None,
        )


# --- the library helper ------------------------------------------------------------------------
def test_the_library_helper_records_the_build_record_and_lineage(tmp_path):
    from milia_pipeline.models.checkpoint_io import load_checkpoint_file
    from milia_pipeline.models.post_training.inference.predictor import Predictor
    from milia_pipeline.models.training import create_training_pipeline

    graphs = _molecules() * 3
    for graph in graphs:
        graph.y = graph.y[:, :1]
    model, info = ModelFactory().create_model_with_info(
        name="PNA",
        hyperparameters={"hidden_channels": 8, "num_layers": 2, "out_channels": 1},
        task_type="graph_regression",
        sample_data=graphs[0],
    )
    trainer, _ = create_training_pipeline(
        model,
        graphs,
        max_epochs=1,
        enable_early_stopping=False,
        checkpoint_dir=str(tmp_path / "checkpoints"),
        model_info=info,
    )
    trainer.fit()
    best = tmp_path / "checkpoints" / "best.pt"
    checkpoint = load_checkpoint_file(best)
    assert checkpoint["run_info"]["task_type"] == "graph_regression"
    assert checkpoint["input_reference"] is not None
    predictor = Predictor.from_checkpoint(
        best, working_root_dir=tmp_path, device=torch.device("cpu")
    )
    assert predictor.call_plan == call_plan(model)


def test_the_library_helper_warns_without_the_model_record(caplog):
    from milia_pipeline.models.training import create_training_pipeline

    model = ModelFactory().create_model(
        name="GCN",
        hyperparameters={"hidden_channels": 8, "num_layers": 2, "out_channels": 1},
        task_type="graph_regression",
        sample_data=_molecules()[0],
    )
    with caplog.at_level(logging.WARNING):
        create_training_pipeline(model, _molecules() * 2, max_epochs=1, enable_checkpointing=False)
    assert "cannot be reloaded" in caplog.text
