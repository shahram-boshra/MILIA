"""Prediction outputs named by the model's targets, and the output level the server answers.

* ``milia --predict`` writes its columns under the names the training run recorded
  (``run_info.targets.names``), interval columns as ``lower_<name>``; without usable names the
  columns stay ``prediction_<i>``.
* The server answers per molecule (one row, or one row per atom), so it serves graph- and
  node-level models and refuses to start for edge-level ones and a task type naming no level.
"""

from __future__ import annotations

import json
import logging

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn
from checkpoint_records import IDENTIFIER_DATA_INFO

from milia_pipeline.exceptions import DeploymentError
from milia_pipeline.models.deployment.serving import output_level_refusal
from milia_pipeline.models.post_training.inference.predictor import Predictor

NAMES = ["Etot", "gap"]
PREDICTIONS = np.array([[1.0, 2.0], [3.0, 4.0]])


def _predictor(tmp_path, names=None):
    return Predictor(model=nn.Identity(), working_root_dir=tmp_path, output_names=names)


# ----------------------------------------------------------------------------- --predict files


def test_csv_columns_and_interval_columns_are_named_by_target(tmp_path):
    intervals = {"lower": PREDICTIONS - 1, "upper": PREDICTIONS + 1, "alpha": 0.1}
    path = _predictor(tmp_path, NAMES).save_predictions(
        PREDICTIONS,
        "p.csv",
        include_inputs=True,
        input_identifiers=["CCO", "CCN"],
        intervals=intervals,
    )
    frame = pd.read_csv(path)
    assert list(frame.columns) == [
        "input",
        "Etot",
        "gap",
        "lower_Etot",
        "lower_gap",
        "upper_Etot",
        "upper_gap",
    ]
    np.testing.assert_allclose(frame[["Etot", "gap"]].to_numpy(), PREDICTIONS)
    np.testing.assert_allclose(frame["upper_gap"].to_numpy(), [3.0, 5.0])


def test_a_single_named_output_names_its_column(tmp_path):
    path = _predictor(tmp_path, ["Etot"]).save_predictions(np.array([1.0, 2.0]), "p.csv")
    assert list(pd.read_csv(path).columns) == ["Etot"]


def test_json_records_the_output_names(tmp_path):
    path = _predictor(tmp_path, NAMES).save_predictions(PREDICTIONS, "p.json", format="json")
    data = json.loads(path.read_text())
    assert data["output_names"] == NAMES
    assert data["predictions"] == PREDICTIONS.tolist()
    unnamed = _predictor(tmp_path).save_predictions(PREDICTIONS, "u.json", format="json")
    assert "output_names" not in json.loads(unnamed.read_text())


def test_without_names_the_columns_keep_their_positions(tmp_path):
    intervals = {"lower": PREDICTIONS - 1, "upper": PREDICTIONS + 1}
    path = _predictor(tmp_path).save_predictions(PREDICTIONS, "p.csv", intervals=intervals)
    assert list(pd.read_csv(path).columns) == [
        "prediction_0",
        "prediction_1",
        "lower_0",
        "lower_1",
        "upper_0",
        "upper_1",
    ]


@pytest.mark.parametrize(
    "names",
    [
        ["Etot"],  # one name for two columns (a classifier's class index is one column)
        ["Etot", "Etot"],  # duplicated
        ["input", "gap"],  # the identifier column's name
    ],
)
def test_names_that_cannot_name_the_columns_leave_them_unnamed(tmp_path, names, caplog):
    with caplog.at_level(logging.WARNING):
        path = _predictor(tmp_path, names).save_predictions(PREDICTIONS, "p.csv")
    assert list(pd.read_csv(path).columns) == ["prediction_0", "prediction_1"]
    assert "columns unnamed" in caplog.text


def test_binary_formats_are_unchanged(tmp_path):
    path = _predictor(tmp_path, NAMES).save_predictions(PREDICTIONS, "p.npy", format="npy")
    np.testing.assert_allclose(np.load(path), PREDICTIONS)


def _checkpoint(tmp_path, task_type="graph_regression", names=("a", "b")):
    from milia_pipeline.models.factory.model_factory import ModelFactory
    from milia_pipeline.models.post_training import convert_to_pyg
    from milia_pipeline.models.post_training.checkpoint.checkpoint_manager import (
        CheckpointManager,
    )

    torch.manual_seed(0)
    model, info = ModelFactory().create_model_with_info(
        name="GCN",
        hyperparameters={
            "in_channels": convert_to_pyg("CCO", format="smiles").x.shape[1],
            "hidden_channels": 8,
            "out_channels": 2,
            "num_layers": 2,
            # an edge regression's two targets are its edge decoder's outputs
            **({"edge_out_channels": 2} if task_type == "edge_regression" else {}),
        },
        task_type=task_type,
    )
    path = tmp_path / "checkpoints" / "best.pt"
    CheckpointManager(working_root_dir=tmp_path).save(
        path,
        model,
        data_info=IDENTIFIER_DATA_INFO,
        hyper_parameters={
            "model_name": "GCN",
            "task_type": task_type,
            "hyperparameters": info["hyperparameters_values"],
            "model_info": info,
        },
    )
    checkpoint = torch.load(path, weights_only=False)
    checkpoint["run_info"] = {
        "input_example": ["CCO"],
        "targets": {"names": list(names) if names else None, "count": 2},
    }
    torch.save(checkpoint, path)
    return path


def test_from_checkpoint_reads_the_recorded_target_names(tmp_path):
    named = Predictor.from_checkpoint(_checkpoint(tmp_path), working_root_dir=tmp_path)
    assert named.output_names == ["a", "b"]
    other = tmp_path / "unnamed"
    unnamed = Predictor.from_checkpoint(_checkpoint(other, names=None), working_root_dir=other)
    assert unnamed.output_names is None


# ----------------------------------------------------------------------------- output level


@pytest.mark.parametrize(
    "task_type",
    [
        "graph_regression",
        "graph_classification",
        "Graph_Regression",
        "node_regression",
        "node_embedding",
        "edge_regression",
        "edge_classification",
        "link_prediction",
    ],
)
def test_graph_node_and_edge_level_models_are_served(task_type):
    assert output_level_refusal(task_type) is None


@pytest.mark.parametrize(
    ("task_type", "reason"),
    [
        ("regression", "names no output level"),
        (None, "names no output level"),
    ],
)
def test_a_task_type_naming_no_level_is_refused_with_the_reason(task_type, reason):
    assert reason in output_level_refusal(task_type)


def test_an_edge_level_package_is_served_one_row_per_atom_pair(tmp_path):
    """Per instance: its bonds (``i < j``, a bond's two directions combined), one row each with
    the model's outputs, its atomic numbers; no intervals without a calibration."""
    from milia_pipeline.models.deployment.package import package_checkpoint
    from milia_pipeline.models.deployment.serving import PackagedPredictor, require_servable

    package = package_checkpoint(_checkpoint(tmp_path, "edge_regression"), tmp_path / "package")
    require_servable(package)
    served = PackagedPredictor.from_package(package)
    assert served.unservable_reason() is None and served.output_level == "edge"
    rows, intervals, atomic_numbers, pairs = served.predict_edge_response(["CCO", "CC"])
    graphs = served.featurize(["CCO", "CC"], observe=False)
    for graph, instance_rows, instance_pairs, numbers in zip(
        graphs, rows, pairs, atomic_numbers, strict=True
    ):
        bonds = {tuple(sorted(edge)) for edge in graph.edge_index.t().tolist()}
        assert sorted(map(tuple, instance_pairs)) == sorted(bonds)
        assert all(i < j for i, j in instance_pairs)
        assert len(instance_rows) == len(bonds) and all(len(row) == 2 for row in instance_rows)
        assert numbers == graph.z.tolist()
    assert intervals is None and served.output_names == ["a", "b"]
    assert served.predict_instances(["CCO"]) == rows[:1]


def test_the_registry_says_why_it_does_not_take_an_edge_level_package(tmp_path):
    pytest.importorskip("mlflow")
    from milia_pipeline.models.deployment.mlflow_pyfunc import pyfunc_signature
    from milia_pipeline.models.deployment.package import package_checkpoint, verify_package

    package = package_checkpoint(_checkpoint(tmp_path, "edge_regression"), tmp_path / "package")
    with pytest.raises(DeploymentError, match="one row per atom pair, which the MILIA server"):
        pyfunc_signature(verify_package(package)[1])


def _pairs_reason(task_type, pairs, built=(8, 1, 1), requested=(8, 1, 1)):
    from torch_geometric.data import Data

    from milia_pipeline.models.deployment.serving import PackagedPredictor

    graph = Data(z=torch.tensor(built), edge_index=torch.tensor([[0, 1], [1, 0]]))
    served = PackagedPredictor(predictor=None, manifest={"task_type": task_type})
    instance = {"atomic_numbers": list(requested), "coordinates": [[0.0] * 3] * len(requested)}
    return served._name_pairs(graph, pairs, instance), graph


def test_a_link_prediction_instance_scores_the_atom_pairs_it_names():
    reason, graph = _pairs_reason("link_prediction", [[1, 2], [0, 1]])
    assert reason is None
    assert graph.edge_label_index.tolist() == [[1, 0], [2, 1]]


@pytest.mark.parametrize(
    ("task_type", "pairs", "built", "reason"),
    [
        ("edge_regression", [[0, 1]], (8, 1, 1), "scores the molecule's bonds"),
        ("link_prediction", [[0, 0], [0, 3]], (8, 1, 1), "not pairs of two different atoms"),
        ("link_prediction", [[0, 1]], (1, 8, 1), "another atom order"),
    ],
)
def test_atom_pairs_are_refused_with_the_reason(task_type, pairs, built, reason):
    assert reason in _pairs_reason(task_type, pairs, built=built)[0]


def test_a_graph_level_package_is_served_with_its_output_names(tmp_path):
    from milia_pipeline.models.deployment.package import package_checkpoint
    from milia_pipeline.models.deployment.serving import PackagedPredictor

    served = PackagedPredictor.from_package(
        package_checkpoint(_checkpoint(tmp_path), tmp_path / "package")
    )
    assert served.unservable_reason() is None
    assert served.output_names == ["a", "b"]
    assert len(served.predict_instances(["CCO", "CCN"])) == 2
