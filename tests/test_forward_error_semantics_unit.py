"""PA-5 (F44): one forward call, and evaluation error semantics.

The model is called once, as its call plan says (``models/call_plan.py``): no calling convention is
tried after another, so an exception raised inside the model surfaces unmasked, and a model whose
forward takes none of the plan's inputs by keyword is refused when its plan is resolved. Evaluation
loops fail like the training loop instead of skipping batches or returning a fabricated
``val_loss = inf``.
"""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

from milia_pipeline.exceptions import TrainingError
from milia_pipeline.models.capabilities import ModelCapabilityError
from milia_pipeline.models.training.trainer import Trainer

MODEL_INFO = {"task_type": "graph_regression", "out_channels": 1}


# --- trainer integration ------------------------------------------------------------------------
def _loader():
    gen = torch.Generator().manual_seed(0)
    ei = torch.tensor([[0, 1, 2], [1, 2, 0]])
    graphs = [
        Data(x=torch.randn(3, 4, generator=gen), edge_index=ei, y=torch.randn(1, 1, generator=gen))
        for _ in range(4)
    ]
    return DataLoader(graphs, batch_size=2)


class FailsInside(nn.Module):
    """Accepts the standard convention, then fails during computation (like a compile error)."""

    def __init__(self) -> None:
        super().__init__()
        self.lin = nn.Linear(4, 1)

    def forward(self, x, edge_index, batch=None):
        raise RuntimeError("backend failed inside forward")


class NeedsBatchObject(nn.Module):
    """A forward that takes the batch object: none of the plan's inputs by keyword."""

    def __init__(self) -> None:
        super().__init__()
        self.lin = nn.Linear(4, 1)

    def forward(self, data):
        from torch_geometric.nn import global_mean_pool

        return global_mean_pool(self.lin(data.x), data.batch)


def _trainer(model, **loaders):
    return Trainer(
        model=model,
        train_loader=_loader(),
        optimizer=torch.optim.SGD(model.parameters(), lr=0.0),
        device=torch.device("cpu"),
        max_epochs=1,
        model_info=MODEL_INFO,
        **loaders,
    )


def test_inside_model_error_surfaces_from_forward_pass():
    trainer = _trainer(FailsInside())
    with pytest.raises(RuntimeError, match="backend failed inside forward"):
        trainer._forward_pass(next(iter(_loader())))


def test_the_model_is_called_once_with_its_plan(monkeypatch):
    calls = []
    model = FailsInside()
    monkeypatch.setattr(model, "forward", lambda x, edge_index, batch=None: calls.append(1))
    trainer = _trainer(FailsInside())
    trainer.model = model
    trainer._forward_pass(next(iter(_loader())))
    assert calls == [1]


def test_a_forward_taking_the_batch_object_is_refused_when_planned():
    with pytest.raises(ModelCapabilityError, match="accepts no such keyword"):
        _trainer(NeedsBatchObject())


def test_data_without_a_planned_input_is_refused_before_the_call():
    trainer = _trainer(FailsInside())
    batch = next(iter(_loader()))
    del batch.edge_index
    with pytest.raises(ValueError, match="the data has no 'edge_index'"):
        trainer._forward_pass(batch)


def test_validation_fails_with_original_cause():
    trainer = _trainer(FailsInside(), val_loader=_loader())
    with pytest.raises(TrainingError, match="Validation batch failed") as exc_info:
        trainer._validate_epoch()
    assert "backend failed inside forward" in str(exc_info.value.__cause__)


def test_test_loop_fails_with_original_cause():
    trainer = _trainer(FailsInside(), test_loader=_loader())
    with pytest.raises(TrainingError, match="Test batch failed") as exc_info:
        trainer.test()
    assert "backend failed inside forward" in str(exc_info.value.__cause__)
