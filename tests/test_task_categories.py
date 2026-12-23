"""Each task type has one declared category, read by the loss, the metrics, the Trainer and the rows.

``capabilities.LABEL_TASKS`` (outputs checked against class labels: the classification tasks and
link prediction) and ``REGRESSION_TASKS`` (against values) partition the task types. Every site
that decides a task's category reads them, so the loss selection cannot disagree with the loss
compatibility check: before, ``LossRegistry.get_loss_for_task`` kept a configured ``mse`` for
link prediction while ``is_loss_compatible_with_task`` refused it.
"""

from __future__ import annotations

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
def test_the_configured_loss_is_used_when_compatible_and_refused_otherwise(task, loss):
    if LossRegistry.is_loss_compatible_with_task(loss, task):
        selected = LossRegistry.get_loss_for_task(task, loss)
        assert type(selected) is type(LossRegistry.get_loss(loss))
    else:
        with pytest.raises(ValueError, match=f"loss '{loss}' is a"):
            LossRegistry.get_loss_for_task(task, loss)


@pytest.mark.parametrize("loss", sorted(LossRegistry._regression_losses))
def test_link_prediction_never_trains_with_a_regression_loss(loss):
    with pytest.raises(ValueError, match="is a regression loss, but task 'link_prediction'"):
        LossRegistry.get_loss_for_task("link_prediction", loss)


def test_the_shipped_configuration_trains_link_prediction_with_binary_cross_entropy():
    from milia_pipeline.config.config_loader import load_config

    # configs/models.yaml: training.loss.name null, the task's default
    name = load_config("configs")["models"]["training"]["loss"]["name"]
    assert name is None
    selected = LossRegistry.get_loss_for_task("link_prediction", name)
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
