"""A classifier says what its classes are: from the data preparation to the server.

A classification classifies one target: integer targets are its classes; float targets are
discretized into bins fitted on the training split (``DiscretizeTargets``). The data preparation
describes them (``data_preparation.class_record``: the classified target, the strategy, the
fitted edges and each class's value range ``(lower, upper]``, the first and last open-ended, as
``torch.bucketize(value, edges[1:-1])`` assigns them); the run records it
(``run_info.targets.classes``), the package carries it (``signature.outputs.classes``, and its
family names the classified target), the model card lists the ranges, and the server answers
with it. A classifier's served row is its class, one value: the signature and the family count
it so, so the server starts and the gate finds the family's published versions.
"""

from __future__ import annotations

import logging

import pytest
import torch
from checkpoint_records import IDENTIFIER_DATA_INFO
from torch_geometric.data import Data

from milia_pipeline.models.training.data_preparation import TaskDataPreparer, class_record

LOG = logging.getLogger("classes")
NAMES = ["homo", "lumo", "gap"]


def _graphs(n: int, seed: int) -> list[Data]:
    generator = torch.Generator().manual_seed(seed)
    graphs = []
    for _ in range(n):
        graph = Data(
            x=torch.randn(3, 4, generator=generator),
            edge_index=torch.tensor([[0, 1], [1, 0]]),
            y=torch.randn(1, 3, generator=generator),
        )
        graph.y_property_names = NAMES
        graphs.append(graph)
    return graphs


def _selection(name: str):
    from milia_pipeline.models.factory.target_selection_config import TargetSelectionConfig

    return TargetSelectionConfig.from_config({"properties": [name]})


def test_a_discretized_classification_records_its_target_and_ranges():
    record: dict = {}
    train, _, _, count = TaskDataPreparer.prepare_for_task(
        _graphs(40, 1),
        _graphs(10, 2),
        _graphs(10, 3),
        "graph_classification",
        LOG,
        _selection("gap"),
        {"n_bins": 4, "strategy": "uniform"},
        record=record,
    )
    classes = record["classes"]
    assert count == 4 == classes["count"]
    assert classes["target"] == {"level": "graph", "attribute": "y", "column": 2, "name": "gap"}
    assert classes["kind"] == "discretized" and classes["strategy"] == "uniform"
    edges, ranges = classes["edges"], classes["ranges"]
    assert len(edges) == 5 and [r["class"] for r in ranges] == [0, 1, 2, 3]
    assert ranges[0]["lower"] is None and ranges[-1]["upper"] is None
    assert [r["upper"] for r in ranges[:-1]] == edges[1:-1] == [r["lower"] for r in ranges[1:]]
    for graph in _graphs(40, 1):  # each training value falls in the range of its class
        value = float(graph.y.reshape(-1)[2])
        label = int(torch.bucketize(torch.tensor([value]), torch.tensor(edges[1:-1]))[0])
        low, high = ranges[label]["lower"], ranges[label]["upper"]
        assert (low is None or value > low) and (high is None or value <= high)
    assert all(int(g.y.reshape(-1)[0]) in range(4) for g in train)


def test_integer_classes_record_their_target_and_no_ranges():
    graphs = _graphs(20, 4)
    for i, graph in enumerate(graphs):
        graph.y = torch.tensor([[i % 3, 0, 1]])
    record: dict = {}
    TaskDataPreparer.prepare_for_task(
        graphs,
        graphs[:5],
        graphs[:5],
        "graph_classification",
        LOG,
        _selection("homo"),
        record=record,
    )
    assert record["classes"] == {
        "target": {"level": "graph", "attribute": "y", "column": 0, "name": "homo"},
        "count": 3,
        "kind": "integer",
        "values": [0, 1, 2],
    }


def test_the_run_records_the_classes():
    from milia_pipeline.models.training.run_info import collect_run_info

    classes = class_record("graph", "y", 2, "gap", 2, strategy="quantile", edges=[0.0, 1.0, 2.0])
    run_info = collect_run_info(
        {"dataset_type": "DFT"},
        task_type="graph_classification",
        out_channels=2,
        target_names=None,
        data_split=None,
        classes=classes,
    )
    assert run_info["targets"]["classes"] == classes


def _classifier(tmp_path, classes):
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
            "num_layers": 2,
        },
        task_type="graph_classification",
        num_classes_override=3,
    )
    path = tmp_path / "checkpoints" / "best.pt"
    CheckpointManager(working_root_dir=tmp_path).save(
        path,
        model,
        data_info=IDENTIFIER_DATA_INFO,
        hyper_parameters={
            "model_name": "GCN",
            "task_type": "graph_classification",
            "hyperparameters": info["hyperparameters_values"],
            "model_info": info,
        },
    )
    checkpoint = torch.load(path, weights_only=False)
    checkpoint["run_info"] = {
        "input_example": ["CCO"],
        "targets": {"names": None, "count": 3, "classes": classes},
        "dataset": {"type": "DFT"},
    }
    torch.save(checkpoint, path)
    return path


CLASSES = class_record("graph", "y", 2, "gap", 3, strategy="quantile", edges=[0.1, 0.2, 0.3, 0.4])


def test_the_package_card_and_server_say_what_the_classes_are(tmp_path):
    import json

    from milia_pipeline.models.deployment.package import (
        PACKAGE_MANIFEST,
        checkpoint_family,
        manifest_family,
        package_checkpoint,
    )
    from milia_pipeline.models.deployment.serving import PackagedPredictor

    checkpoint = _classifier(tmp_path, CLASSES)
    package = package_checkpoint(checkpoint, tmp_path / "package")
    manifest = json.loads((package / PACKAGE_MANIFEST).read_text())
    outputs = manifest["signature"]["outputs"]
    assert outputs["classes"] == CLASSES and outputs["count"] == 1  # one class per molecule
    family = manifest_family(manifest)
    assert family["key"]["targets"]["classes"]["target"]["name"] == "gap"
    assert checkpoint_family(torch.load(checkpoint, weights_only=False)) == family  # the gate's
    card = (package / "MODEL_CARD.md").read_text()
    assert "- Classes: 3 classes of gap" in card
    assert "class 0: (−∞, 0.2]" in card and "class 2: (0.3, +∞]" in card
    served = PackagedPredictor.from_package(package)  # the signature check passes
    assert served.classes == CLASSES
    rows = served.predict_instances(["CCO", "CC"])
    assert all(len(row) == 1 and int(row[0]) in range(3) for row in rows)


def test_a_regressor_keeps_its_family():
    from milia_pipeline.models.deployment.package import model_family

    common = {"dataset_type": "DFT", "task_type": "graph_regression", "target_names": ["gap"]}
    assert model_family(**common, target_count=1) == model_family(
        **common, target_count=1, classes=None
    )
    assert "classes" not in model_family(**common, target_count=1)["key"]["targets"]


@pytest.mark.parametrize("task_type", ["graph_classification", "node_classification"])
def test_a_classifier_serves_one_value_per_row(task_type):
    from milia_pipeline.models.deployment.package import served_output_count

    hyper = {"task_type": task_type, "model_info": {"out_channels": 10}}
    assert served_output_count(hyper) == 1
    assert served_output_count({**hyper, "task_type": "graph_regression"}) == 10
