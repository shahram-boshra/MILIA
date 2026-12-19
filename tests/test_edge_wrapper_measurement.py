"""The edge wrapper measures its embedding width on the inputs training gives the model.

``main.py`` builds a model from one training graph (a ``Data``); training feeds it collated
mini-batches (``Batch``: ``batch``, ``ptr``, ``num_graphs``). The width measured when an
edge-level model is built must not depend on which of the two it was given. The cases are every
registry model whose ``forward`` takes ``batch`` without a default (read with
``inspect.signature``), for every edge task it supports, so a model added later is tested
without an edit.
"""

from __future__ import annotations

import inspect

import pytest
import torch
from torch_geometric.data import Batch, Data
from torch_geometric.loader import DataLoader

from milia_pipeline.models.factory.model_factory import ModelFactory
from milia_pipeline.models.post_training import convert_to_pyg

_FACTORY = ModelFactory()
_EDGE_TASKS = ("link_prediction", "edge_regression", "edge_classification")
_TASK_SETTINGS = {
    "edge_regression": {"edge_out_channels": 2},
    "edge_classification": {"num_classes": 3},
}


def _requires_batch(model_class: type) -> bool:
    try:
        parameter = inspect.signature(model_class.forward).parameters.get("batch")
    except (TypeError, ValueError):
        return False
    return parameter is not None and parameter.default is inspect.Parameter.empty


_CASES = [
    (name, task)
    for name in sorted(_FACTORY.registry.list_available_models())
    if _requires_batch(_FACTORY.registry.get_model(name))
    for task in _EDGE_TASKS
    if task in _FACTORY.registry.get_metadata(name).supported_tasks
]


def test_the_cases_cover_models_that_require_batch():
    assert {"Polynormer", "SGFormer"} <= {name for name, _ in _CASES}


@pytest.fixture(scope="module")
def molecules() -> list[Data]:
    return [convert_to_pyg(s, format="smiles") for s in ("CCO", "c1ccccc1O", "CC(=O)O")]


def _build(name: str, task: str, sample) -> torch.nn.Module:
    torch.manual_seed(0)
    # local_epochs: Polynormer's warm-up before its global phase (objectives.py)
    params = {"hidden_channels": 16, "out_channels": 8, "local_epochs": 1}
    params.update(_TASK_SETTINGS.get(task, {}))
    params["in_channels"] = sample.x.size(1)
    return _FACTORY.create_model(name, params, task, sample_data=sample)


@pytest.mark.parametrize(("name", "task"), _CASES)
def test_a_single_graph_measures_the_width_training_gives(name, task, molecules):
    collated = _build(name, task, Batch.from_data_list(molecules[:1]))
    model = _build(name, task, molecules[0])  # main.py's sample: one training graph

    assert model.embedding_channels == collated.embedding_channels
    batch = next(iter(DataLoader(molecules, batch_size=len(molecules))))
    model.eval()
    with torch.no_grad():
        z = model.encode(batch.x, batch.edge_index, None, batch.batch)
    assert model.embedding_channels == z.size(-1)


@pytest.mark.parametrize("name", ["GPSE", "LPFormer"])
@pytest.mark.parametrize("task", _EDGE_TASKS)
def test_models_that_cannot_be_built_from_a_batch_are_refused_with_their_reason(name, task):
    """Formerly skipped here: they are not offered for edge tasks, and asking names the reason."""
    from milia_pipeline.exceptions import ModelValidationError

    assert task not in _FACTORY.registry.get_metadata(name).supported_tasks
    with pytest.raises(ModelValidationError, match=f"'{name}' cannot serve task '{task}': "):
        _FACTORY.create_model(name, {"hidden_channels": 16}, task)
