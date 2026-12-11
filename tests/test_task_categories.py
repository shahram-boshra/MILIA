"""Each task type has one declared category, read by the loss, the metrics, the Trainer and the rows.

``capabilities.LABEL_TASKS`` (outputs checked against class labels: the classification tasks and
link prediction) and ``REGRESSION_TASKS`` (against values) partition the task types. Every site
that decides a task's category reads them, so the loss selection cannot disagree with the loss
compatibility check: before, ``LossRegistry.get_loss_for_task`` kept a configured ``mse`` for
link prediction while ``is_loss_compatible_with_task`` refused it.
"""

from __future__ import annotations

import logging

import pytest
import torch
from torch import nn

from milia_pipeline.models.capabilities import (
    BINARY_TASKS,
    CLASSIFICATION_TASKS,
    EDGE_TASKS,
    GRAPH_TASKS,
    LABEL_TASKS,
    NODE_TASKS,
    REGRESSION_TASKS,
)
from milia_pipeline.models.edge_rows import is_probability_task
from milia_pipeline.models.training.loss_functions import LossRegistry
from milia_pipeline.models.training.metrics import MetricsRegistry

TASKS = sorted({*NODE_TASKS, *GRAPH_TASKS, *EDGE_TASKS})
LOSSES = sorted(LossRegistry._classification_losses | LossRegistry._regression_losses)


def test_label_and_regression_tasks_partition_the_task_types():
    assert set(LABEL_TASKS) | set(REGRESSION_TASKS) == set(TASKS)
    assert not set(LABEL_TASKS) & set(REGRESSION_TASKS)
    assert set(LABEL_TASKS) == set(CLASSIFICATION_TASKS) | set(BINARY_TASKS)


@pytest.mark.parametrize("task", TASKS)
@pytest.mark.parametrize("loss", LOSSES)
def test_the_selected_loss_is_the_configured_one_exactly_when_it_is_compatible(task, loss):
    selected = LossRegistry.get_loss_for_task(task, loss)
    configured = LossRegistry.get_loss(loss)
    kept = type(selected) is type(configured)
    assert kept == LossRegistry.is_loss_compatible_with_task(loss, task)


@pytest.mark.parametrize("loss", sorted(LossRegistry._regression_losses))
def test_link_prediction_never_trains_with_a_regression_loss(loss, caplog):
    with caplog.at_level(logging.WARNING):
        selected = LossRegistry.get_loss_for_task("link_prediction", loss)
    assert isinstance(selected, nn.BCEWithLogitsLoss)
    assert "is classification but loss" in caplog.text


def test_the_shipped_configuration_trains_link_prediction_with_binary_cross_entropy():
    # configs/models.yaml: training.loss.name "mse"
    selected = LossRegistry.get_loss_for_task("link_prediction", "mse")
    logits, labels = torch.tensor([3.0, -3.0]), torch.tensor([1.0, 0.0])
    assert isinstance(selected, nn.BCEWithLogitsLoss)
    assert float(selected(logits, labels)) < float(selected(-logits, labels))


@pytest.mark.parametrize("task", TASKS)
def test_metrics_and_rows_read_the_same_category(task):
    for metric in sorted(MetricsRegistry._regression_metrics):
        assert MetricsRegistry.is_metric_compatible_with_task(metric, task) == (
            task not in LABEL_TASKS
        )
    assert is_probability_task(task) == (task in LABEL_TASKS)
