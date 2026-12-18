"""The task specification: one place per task type, and the behaviour every reader takes from it.

Covers the specification table (``models/task_spec.py``), the output-width rule
(``output_width.task_output_width``), integer-valued classes (one per value, from the full
dataset, recorded and predicted as values), the prediction convention (``predict`` returns values
or classes, ``predict_proba`` probabilities), the task-width head of a network whose width is not
settable, the custom architecture's output layer, and callbacks after a failed run.
"""

from __future__ import annotations

import logging

import pytest
import torch
from torch_geometric.data import Batch, Data

from milia_pipeline.exceptions import DataCompatibilityError, ModelValidationError, TrainingError
from milia_pipeline.models import capabilities
from milia_pipeline.models.factory.model_factory import ModelFactory
from milia_pipeline.models.output_width import task_output_width
from milia_pipeline.models.post_training.inference.predictor import Predictor
from milia_pipeline.models.prediction_head import HEAD_KEY, prediction_head_reason
from milia_pipeline.models.task_spec import TASK_SPECS, UnknownTaskError, task_names, task_spec
from milia_pipeline.models.training.callbacks import EarlyStopping, ModelCheckpoint, ProgressBar
from milia_pipeline.models.training.data_preparation import TaskDataPreparer
from milia_pipeline.models.training.trainer import Trainer

EDGE_INDEX = torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]])


def _graph(**fields) -> Data:
    return Data(x=torch.randn(3, 4), edge_index=EDGE_INDEX, **fields)


# --- the specification table -------------------------------------------------------------------


def test_every_task_type_is_specified_once_and_the_lists_derive_from_it():
    assert tuple(TASK_SPECS) == capabilities.TASK_TYPES
    assert "node_embedding" not in TASK_SPECS
    assert task_names(level="node") == capabilities.NODE_TASKS
    assert task_names(level="graph") == capabilities.GRAPH_TASKS
    assert task_names(level="edge") == capabilities.EDGE_TASKS
    assert task_names(kind="regression") == capabilities.REGRESSION_TASKS
    assert (
        *task_names(kind="classification"),
        *task_names(kind="binary"),
    ) == capabilities.LABEL_TASKS
    for name, spec in TASK_SPECS.items():
        assert capabilities.output_level(name) == spec.level
        assert hasattr(TaskDataPreparer, spec.preparer)


@pytest.mark.parametrize("name", ["node_embedding", "graph_ranking", None, ""])
def test_an_unknown_task_type_is_refused_naming_the_known_ones(name):
    with pytest.raises(UnknownTaskError, match="graph_regression"):
        task_spec(name)
    assert capabilities.output_level(name) is None


def test_the_kind_decides_width_activation_scaling_and_intervals():
    for spec in TASK_SPECS.values():
        assert spec.width == {"regression": "targets", "classification": "classes"}.get(
            spec.kind, "one"
        )
        assert spec.activation == {"classification": "softmax", "binary": "sigmoid"}.get(spec.kind)
        assert spec.scales_targets == spec.conformal == spec.is_regression
        assert spec.decodes_pairs == (spec.level == "edge")
    assert task_spec("LINK_PREDICTION").default_loss == "bce_with_logits"
    assert task_spec("graph_classification").default_metrics[-1] == "auroc"


# --- the output width --------------------------------------------------------------------------


def test_the_width_comes_from_the_task_and_the_data():
    assert task_output_width("link_prediction", configured=7) == 1
    assert task_output_width("graph_classification", classes=4) == 4
    assert task_output_width("graph_regression", _graph(y=torch.randn(1, 3))) == 3
    assert task_output_width("graph_regression", _graph(y=torch.randn(1, 3)), selected=1) == 1
    # A node task reads node targets: the graph-level y of an unprepared molecule is not taken
    node = _graph(y=torch.randn(1, 5), node_y=torch.randn(3, 2))
    assert task_output_width("node_regression", node) == 2
    assert task_output_width("edge_regression", _graph(edge_y=torch.randn(4))) == 1
    # Configured only where the data cannot tell
    assert task_output_width("node_regression", _graph(), configured=2) == 2


def test_a_configured_width_the_data_contradicts_is_refused():
    with pytest.raises(ModelValidationError, match="leave it unset"):
        task_output_width("graph_regression", _graph(y=torch.randn(1, 3)), configured=32)
    with pytest.raises(ModelValidationError):
        task_output_width("node_classification", classes=3, configured=5)


def test_an_unknown_width_is_refused():
    with pytest.raises(DataCompatibilityError, match="class count"):
        task_output_width("node_classification", _graph())
    with pytest.raises(DataCompatibilityError, match="no 'y' targets"):
        task_output_width("graph_regression", _graph())


def test_the_factory_refuses_an_out_channels_that_differs_from_the_targets():
    sample = _graph(y=torch.randn(1, 2))
    with pytest.raises(ModelValidationError, match="leave it unset"):
        ModelFactory().create_model_with_info(
            "GCN",
            {"hidden_channels": 8, "num_layers": 2, "out_channels": 32},
            "graph_regression",
            sample,
        )
    _, info = ModelFactory().create_model_with_info(
        "GCN", {"hidden_channels": 8, "num_layers": 2}, "graph_regression", sample
    )
    assert info["out_channels"] == 2


def test_an_edge_task_network_embeds_at_hidden_channels():
    model, info = ModelFactory().create_model_with_info(
        "GCN",
        {"hidden_channels": 8, "num_layers": 2},
        "edge_regression",
        _graph(edge_y=torch.randn(4, 2)),
    )
    assert info["out_channels"] == 2
    assert model.embedding_channels == 8


# --- integer-valued classes (Q9) ---------------------------------------------------------------


def _molecules(values: list[float]) -> list[Data]:
    return [_graph(y=torch.tensor([[value]])) for value in values]


def test_integer_valued_targets_get_one_class_per_value_of_the_full_dataset():
    record: dict = {}
    train, val, test, count = TaskDataPreparer.prepare_for_task(
        _molecules([3.0, -1.0, 3.0]),
        _molecules([7.0]),  # seen only in validation: it still has a class
        _molecules([-1.0]),
        "graph_classification",
        record=record,
    )
    assert count == 3
    assert record["classes"]["kind"] == "integer"
    assert record["classes"]["values"] == [-1, 3, 7]
    assert [int(g.y) for g in train] == [1, 0, 1]
    assert [int(g.y) for g in val] == [2]
    assert [int(g.y) for g in test] == [0]


def test_real_valued_targets_keep_quantile_bins():
    record: dict = {}
    *_, count = TaskDataPreparer.prepare_for_task(
        _molecules([0.1 * i + 0.05 for i in range(20)]),
        _molecules([0.33]),
        _molecules([0.77]),
        "graph_classification",
        discretize_config={"n_bins": 4},
        record=record,
    )
    assert count == 4
    assert record["classes"]["kind"] == "discretized"
    assert "values" not in record["classes"]


# --- the prediction convention (P1) ------------------------------------------------------------


class _Scores(torch.nn.Module):
    """Returns fixed scores per graph, whatever the input."""

    def __init__(self, scores: torch.Tensor):
        super().__init__()
        self.register_buffer("scores", scores)

    def forward(self, x, edge_index, batch):
        return self.scores


def _predictor(task: str, scores: torch.Tensor, tmp_path, classes=None) -> Predictor:
    from milia_pipeline.models.call_plan import CallPlan, attach_call_plan

    model = _Scores(scores)
    attach_call_plan(model, CallPlan(("x", "edge_index", "batch"), "forward", None, "network"))
    return Predictor(model, tmp_path, torch.device("cpu"), task_type=task, classes=classes)


def _batch(n: int = 2) -> Batch:
    return Batch.from_data_list([_graph() for _ in range(n)])


def test_a_classifier_predicts_its_class_values_and_their_probabilities(tmp_path):
    scores = torch.tensor([[0.1, 2.0, 0.0], [3.0, 0.0, 0.0]])
    classes = {"kind": "integer", "count": 3, "values": [-1, 3, 7]}
    predictor = _predictor("graph_classification", scores, tmp_path, classes)
    assert predictor.predict(_batch()).tolist() == [3, -1]
    probabilities = predictor.predict_proba(_batch())
    assert probabilities.shape == (2, 3)
    assert torch.allclose(probabilities.sum(dim=-1), torch.ones(2))
    # A discretized target's class is its index (its value range is recorded)
    binned = _predictor("graph_classification", scores, tmp_path, {"kind": "discretized"})
    assert binned.predict(_batch()).tolist() == [1, 0]


def test_a_binary_task_predicts_labels_at_probability_one_half(tmp_path):
    predictor = _predictor("link_prediction", torch.tensor([[0.3], [-0.2]]), tmp_path)
    assert predictor.predict(_batch()).tolist() == [1, 0]
    probabilities = predictor.predict_proba(_batch())
    assert probabilities.shape == (2, 2)
    assert torch.allclose(probabilities[:, 1], torch.tensor([0.3, -0.2]).sigmoid())


def test_a_regression_predicts_values_and_has_no_probabilities(tmp_path):
    predictor = _predictor("graph_regression", torch.tensor([[1.5], [-2.0]]), tmp_path)
    assert predictor.predict(_batch()).tolist() == [[1.5], [-2.0]]
    with pytest.raises(ValueError, match="predict_proba"):
        predictor.predict_proba(_batch())


# --- networks whose width is not the task's -----------------------------------------------------


def test_a_fixed_width_network_gets_a_recorded_head_to_a_node_tasks_width():
    sample = _graph(y=torch.randn(3, 1))
    factory = ModelFactory()
    model, info = factory.create_model_with_info(
        "RECT_L", {"hidden_channels": 8}, "node_regression", sample
    )
    assert prediction_head_reason(model) == capabilities.HEAD_TASK_WIDTH
    assert model(sample.x, sample.edge_index).shape == (3, 1)
    rebuilt, _ = factory.create_model_with_info(
        "RECT_L", info["hyperparameters_values"], "node_regression", None
    )
    rebuilt.load_state_dict(model.state_dict())  # strict: the same modules
    assert info["hyperparameters_values"][HEAD_KEY] == capabilities.HEAD_TASK_WIDTH


def test_a_custom_architecture_gets_an_output_layer_its_rebuild_keeps():
    layers = [
        {"type": "GCNConv", "params": {"out_channels": 16}},
        {"type": "ReLU", "params": {}},
    ]
    factory = ModelFactory()
    settings = {"architecture_config": {"name": "C", "layers": layers}}
    model, info = factory.create_model_with_info(
        "custom", settings, "node_classification", _graph(), num_classes_override=3
    )
    assert [type(m).__name__ for m in model.layers_list][-1] == "Linear"
    assert layers[-1]["type"] == "ReLU"  # the caller's configuration is not changed
    rebuilt, _ = factory.create_model_with_info(
        "custom", info["hyperparameters_values"], "node_classification", None
    )
    rebuilt.load_state_dict(model.state_dict())


# --- callbacks after a failed run (T9) ---------------------------------------------------------


def test_callbacks_write_no_summary_of_a_failed_run(tmp_path, caplog):
    class _Broken(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = torch.nn.Linear(4, 1)

        def forward(self, x, edge_index, batch):
            raise RuntimeError("the real error")

    from torch_geometric.loader import DataLoader

    from milia_pipeline.models.call_plan import CallPlan, attach_call_plan

    model = _Broken()
    attach_call_plan(model, CallPlan(("x", "edge_index", "batch"), "forward", None, "network"))
    loader = DataLoader([_graph(y=torch.randn(1, 1)) for _ in range(4)], batch_size=2)
    trainer = Trainer(
        model=model,
        train_loader=loader,
        val_loader=loader,
        optimizer=torch.optim.SGD(model.parameters(), lr=0.1),
        loss_fn=torch.nn.MSELoss(),
        max_epochs=1,
        device="cpu",
        callbacks=[EarlyStopping(), ProgressBar(), ModelCheckpoint(dirpath=tmp_path)],
        model_info={"task_type": "graph_regression", "out_channels": 1},
    )
    with caplog.at_level(logging.WARNING), pytest.raises(TrainingError, match="the real error"):
        trainer.fit()
    assert trainer.failed
    assert not [r for r in caplog.records if "on_train_end failed" in r.getMessage()]
    assert not (tmp_path / "last.pt").exists()
