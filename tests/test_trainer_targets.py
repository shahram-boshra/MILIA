"""Targets have the shape the task kind needs: regression any number (one included), classification
one class index per row, link prediction one label per scored pair.

Each graph stores its graph-level targets as ``y`` of shape ``(T,)``; PyG concatenates them to
``[batch * T]``. The trainer shapes them to ``[batch, T]``, the shape of the model's output, for
every ``T >= 1``: a ``[batch]`` target against a ``[batch, 1]`` output would broadcast in an
element-wise loss to ``[batch, batch]`` (every prediction compared with every target of its batch,
which pulls each prediction to the batch mean). A regression whose output and target shapes still
differ is refused, never broadcast. Checked with a real model through training, validation and
test, for every regression loss in the loss registry.
"""

from __future__ import annotations

import warnings

import pytest
import torch
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

from milia_pipeline.exceptions import TrainingError
from milia_pipeline.models.factory.model_factory import ModelFactory
from milia_pipeline.models.training.loss_functions import LossRegistry, get_loss
from milia_pipeline.models.training.metrics import get_metrics_for_task
from milia_pipeline.models.training.trainer import Trainer

FEATURES = 4
REGRESSION_LOSSES = sorted(LossRegistry._regression_losses & set(LossRegistry._losses))


def _graph(seed: int, task: str, targets: int) -> Data:
    generator = torch.Generator().manual_seed(seed)
    atoms = 3 + seed % 3
    ring = torch.arange(atoms)
    edge_index = torch.cat(
        [torch.stack([ring, (ring + 1) % atoms]), torch.stack([(ring + 1) % atoms, ring])], 1
    )
    x = torch.randn(atoms, FEATURES, generator=generator)
    if task == "graph_regression":  # (T,), as the property pipeline stores graph targets
        y = torch.randn(targets, generator=generator)
    else:  # (atoms, T), as per-atom targets are stored
        y = torch.randn(atoms, targets, generator=generator)
    return Data(x=x, edge_index=edge_index, y=y)


def _loader(task: str, targets: int, seed: int) -> DataLoader:
    return DataLoader([_graph(seed + i, task, targets) for i in range(8)], batch_size=4)


def _trainer(task: str, targets: int, loss: str = "mse") -> Trainer:
    torch.manual_seed(0)
    model, info = ModelFactory().create_model_with_info(
        name="GCN",
        hyperparameters={
            "in_channels": FEATURES,
            "hidden_channels": 8,
            "out_channels": targets,
            "num_layers": 2,
        },
        task_type=task,
        sample_data=_graph(0, task, targets),
    )
    return Trainer(
        model=model,
        train_loader=_loader(task, targets, 0),
        val_loader=_loader(task, targets, 100),
        test_loader=_loader(task, targets, 200),
        loss_fn=get_loss(loss),
        optimizer=torch.optim.SGD(model.parameters(), lr=1e-3),
        device=torch.device("cpu"),
        max_epochs=1,
        model_info=info,
        metrics=get_metrics_for_task(task),
    )


def test_the_registry_has_regression_losses():
    assert {"mse", "mae", "huber"} <= set(REGRESSION_LOSSES)


@pytest.mark.parametrize("loss", REGRESSION_LOSSES)
@pytest.mark.parametrize("targets", [1, 2])
@pytest.mark.parametrize("task", ["graph_regression", "node_regression"])
def test_a_regression_trains_validates_and_tests_without_broadcasting(task, targets, loss):
    trainer = _trainer(task, targets, loss)
    with warnings.catch_warnings():
        # PyTorch warns when an element-wise loss broadcasts a target of another size
        warnings.filterwarnings("error", message=".*target size.*different to the input size")
        results = trainer.fit()
    batch = next(iter(trainer.val_loader))
    target = trainer._get_target(batch)
    assert tuple(target.shape) == (
        batch.num_graphs if task == "graph_regression" else batch.num_nodes,
        targets,
    )
    assert trainer.metrics_history["val_mae"]  # validation metrics computed
    assert "test_loss" in results["test_metrics"]


def test_a_single_graph_target_is_learned_per_graph_not_as_the_batch_mean():
    """With [batch, 1] against [batch, 1], the loss of a perfect predictor is zero."""
    trainer = _trainer("graph_regression", 1)
    batch = next(iter(trainer.train_loader))
    target = trainer._get_target(batch)
    assert float(trainer._loss(target.clone(), target)) == 0.0


def test_a_regression_output_of_another_shape_is_refused():
    trainer = _trainer("graph_regression", 1)
    with pytest.raises(TrainingError, match=r"output has shape \[4\] and the target \[4, 1\]"):
        trainer._loss(torch.zeros(4), torch.zeros(4, 1))


def _bare_trainer(task: str, classes: int | None = None) -> Trainer:
    trainer = _trainer("graph_regression", 1)
    trainer._task_type = task
    trainer.model_info = {**trainer.model_info, "num_classes_override": classes}
    return trainer


@pytest.mark.parametrize(
    ("output", "target", "refused_with"),
    [
        (torch.zeros(4), torch.zeros(4, dtype=torch.long), r"\[rows, classes\] scores"),
        (torch.zeros(4, 3), torch.zeros(4), r"\[rows\] class indices"),
        (torch.zeros(4, 3), torch.zeros(5, dtype=torch.long), r"\[rows\] class indices"),
        (torch.zeros(4, 7), torch.zeros(4, dtype=torch.long), "the data has 3 classes"),
    ],
)
def test_a_classification_takes_class_scores_and_class_indices(output, target, refused_with):
    trainer = _bare_trainer("node_classification", classes=3)
    trainer.loss_fn = torch.nn.CrossEntropyLoss()
    with pytest.raises(TrainingError, match=refused_with):
        trainer._loss(output, target)
    assert float(trainer._loss(torch.zeros(4, 3), torch.zeros(4, dtype=torch.long))) > 0


def test_a_link_prediction_scores_each_labelled_pair():
    trainer = _bare_trainer("link_prediction")
    trainer.loss_fn = torch.nn.BCEWithLogitsLoss()
    with pytest.raises(TrainingError, match=r"shape \[60\] and the target \[48\]"):
        trainer._loss(torch.zeros(60), torch.zeros(48))  # message-passing edges, not the pairs
    trainer._loss(torch.zeros(48), torch.zeros(48))


def test_a_trainer_without_a_recorded_task_trains_one_target_per_graph():
    """A Trainer built without model_info (the public API's create_training_pipeline): one
    float target per graph ([batch]) takes the [batch, 1] output's shape, so the loss is never
    broadcast (the suite turns PyTorch's broadcasting warning into an error)."""
    torch.manual_seed(0)
    model, _ = ModelFactory().create_model_with_info(
        name="GCN",
        hyperparameters={"in_channels": FEATURES, "hidden_channels": 8, "out_channels": 1},
        task_type="graph_regression",
        sample_data=_graph(0, "graph_regression", 1),
    )
    trainer = Trainer(
        model=model,
        train_loader=_loader("graph_regression", 1, 0),
        val_loader=_loader("graph_regression", 1, 100),
        loss_fn=get_loss("mse"),
        optimizer=torch.optim.SGD(model.parameters(), lr=1e-3),
        device=torch.device("cpu"),
        max_epochs=1,
    )
    assert trainer._task_type is None
    trainer.fit()
    assert trainer.metrics_history["val_loss"]


def test_a_trainer_without_a_recorded_task_refuses_other_shapes():
    trainer = _bare_trainer(None)
    with pytest.raises(TrainingError, match="compared element by element"):
        trainer._loss(torch.zeros(4, 2), torch.zeros(4))
    with pytest.raises(TrainingError, match="class indices take"):
        trainer._loss(torch.zeros(4), torch.zeros(4, dtype=torch.long))
