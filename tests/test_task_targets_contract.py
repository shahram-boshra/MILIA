"""Contract: every task type trains on its own targets, through MILIA's real training path.

Rows come from ``TaskDataPreparer.list_supported_tasks()`` and the task kinds of
``milia_pipeline.models.capabilities``, so a task added later is covered without edits. Each task
runs ``main._run_standard_training`` (data preparation, the model factory, ``Trainer``) for one
epoch on synthetic molecules that carry what processing stores: graph targets ``y`` (T,) named by
``y_property_names``, per-atom targets ``node_y`` (atoms, T) named by ``node_y_property_names``,
per-bond targets ``edge_y`` (bonds, T). One molecule has as many atoms as graph targets, the
coincidence that used to make graph targets per-atom targets.

- regression (graph, node, edge): any number of selected targets, one included; the model has one
  output per selected target and is trained on them;
- classification (graph, node, edge): exactly one selected target; its classes are the model's
  outputs; a wider selection is refused naming the columns;
- link prediction: whether a bond exists; a target selection is refused;
- no element-wise loss broadcasts a target of another size (PyTorch warns when it does);
- in every model mode (a single model and an ensemble): the selection applied and recorded alike;
- every trained model rebuilds from its checkpoint alone (no sample graph) with the weights it
  trained, the edge decoder included.
"""

from __future__ import annotations

import argparse
import copy
import logging
import warnings
from pathlib import Path

import pytest
import torch
from torch_geometric.data import Data, InMemoryDataset

import main
from milia_pipeline.config.config_loader import load_config
from milia_pipeline.models.capabilities import (
    CLASSIFICATION_TASKS,
    EDGE_TASKS,
    REGRESSION_TASKS,
)
from milia_pipeline.models.checkpoint_io import load_checkpoint_file
from milia_pipeline.models.post_training.inference.model_loader import ModelLoader
from milia_pipeline.models.training.data_preparation import TaskDataPreparer

pytestmark = pytest.mark.contract

TASKS = TaskDataPreparer.list_supported_tasks()
T = 3  # targets stored per molecule, per atom and per bond
ATOMS = [3, 4, 5, 6]  # a ring of 3 atoms has as many atoms as graph targets


class _Molecules(InMemoryDataset):
    def __init__(self, graphs):
        super().__init__(None)
        self.data, self.slices = self.collate(graphs)


def _molecule(i: int) -> Data:
    generator = torch.Generator().manual_seed(i)
    n = ATOMS[i % len(ATOMS)]
    ring = torch.arange(n)
    edge_index = torch.cat(
        [torch.stack([ring, (ring + 1) % n]), torch.stack([(ring + 1) % n, ring])], 1
    )
    return Data(
        x=torch.randn(n, 4, generator=generator),
        edge_index=edge_index,
        edge_attr=torch.randn(edge_index.size(1), 2, generator=generator),
        y=torch.randn(T, generator=generator),
        y_property_names=[f"g{k}" for k in range(T)],
        node_y=torch.randn(n, T, generator=generator),
        node_y_property_names=[f"a{k}" for k in range(T)],
        edge_y=torch.randn(edge_index.size(1), T, generator=generator),
    )


DATASET = _Molecules([_molecule(i) for i in range(40)])


# Every model mode standard training builds (custom architectures are deprecated)
MODES = ("single", "ensemble")


def _cases(tasks):
    """(task, mode) for every task and mode."""
    return [pytest.param(task, mode) for task in tasks for mode in MODES]


def _rebuilds(tmp_path: Path, checkpoint: dict, task: str) -> None:
    """The checkpoint rebuilds its model alone, with every trained weight (strict loading)."""
    model, _ = ModelLoader.load_from_checkpoint(
        tmp_path / "checkpoints" / "best.pt", working_root_dir=tmp_path
    )
    trained = checkpoint["model_state_dict"]
    rebuilt = model.state_dict()
    assert set(rebuilt) == set(trained)
    assert all(torch.equal(rebuilt[k], trained[k]) for k in trained)
    if task in EDGE_TASKS:  # the edge decoder's settings are recorded for the rebuild
        recorded = checkpoint["hyper_parameters"]["model_info"]["hyperparameters_values"]
        assert recorded["embedding_channels"] == model.embedding_channels


def _train(tmp_path: Path, task: str, indices: list[int] | None, mode: str = "single"):
    config = copy.deepcopy(load_config("configs"))
    config["global_paths"]["working_root_dir"] = str(tmp_path)
    models = config["models"]
    # A single model, or the shipped ensemble (selected by its name, models.ensembles)
    ensemble = models["selection"]["model_name"]
    assert ensemble in models["ensembles"]
    selected = "GCN" if mode == "single" else ensemble
    models["selection"].update(model_name=selected, task_type=task)
    models["selection"]["target_selection"].update(
        properties=None, indices=indices, target_source="auto"
    )
    models["training"].update(epochs=1, batch_size=8)
    models["deployment"]["enabled"] = False
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        code = main._run_standard_training(
            argparse.Namespace(), logging.getLogger("contract"), DATASET, config
        )
    broadcasts = [w for w in caught if "target size" in str(w.message)]
    best = tmp_path / "checkpoints" / "best.pt"
    checkpoint = load_checkpoint_file(best, weights_only=False) if best.exists() else None
    return code, checkpoint, broadcasts


def test_every_task_has_a_kind():
    assert set(TASKS) == set(REGRESSION_TASKS) | set(CLASSIFICATION_TASKS) | {"link_prediction"}


@pytest.mark.parametrize("width", [1, 2])
@pytest.mark.parametrize(("task", "mode"), _cases([t for t in TASKS if t in REGRESSION_TASKS]))
def test_a_regression_trains_on_each_selected_target(tmp_path, task, mode, width):
    code, checkpoint, broadcasts = _train(tmp_path, task, list(range(width)), mode)
    assert code == 0 and checkpoint is not None and not broadcasts
    info = checkpoint["hyper_parameters"]["model_info"]
    assert info["out_channels"] == width
    assert len(info["target_selection"]["resolved_indices"]) == width  # recorded, as applied
    assert checkpoint["metrics_history"]["val_loss"]
    _rebuilds(tmp_path, checkpoint, task)


@pytest.mark.parametrize(("task", "mode"), _cases([t for t in TASKS if t in CLASSIFICATION_TASKS]))
def test_a_classification_trains_on_one_selected_target(tmp_path, task, mode):
    code, checkpoint, broadcasts = _train(tmp_path, task, [1], mode)
    assert code == 0 and checkpoint is not None and not broadcasts
    info = checkpoint["hyper_parameters"]["model_info"]
    assert info["out_channels"] == info["num_classes_override"] == 10  # the classes made
    _rebuilds(tmp_path, checkpoint, task)


@pytest.mark.parametrize("task", [t for t in TASKS if t in CLASSIFICATION_TASKS])
def test_a_classification_of_several_targets_is_refused(tmp_path, task, caplog):
    with caplog.at_level(logging.ERROR):
        code, checkpoint, _ = _train(tmp_path, task, [0, 1])
    assert code == 1 and checkpoint is None
    assert "classifies one target" in caplog.text


@pytest.mark.parametrize(("task", "mode"), _cases(["link_prediction"]))
def test_link_prediction_trains_on_whether_a_bond_exists(tmp_path, task, mode):
    code, checkpoint, broadcasts = _train(tmp_path, task, None, mode)
    assert code == 0 and checkpoint is not None and not broadcasts
    info = checkpoint["hyper_parameters"]["model_info"]
    assert info["out_channels"] == 1 and info["target_selection"] is None  # one score per pair
    _rebuilds(tmp_path, checkpoint, task)


def test_link_prediction_refuses_a_target_selection(tmp_path, caplog):
    with caplog.at_level(logging.ERROR):
        code, checkpoint, _ = _train(tmp_path, "link_prediction", [0])
    assert code == 1 and checkpoint is None
    assert "takes no target_selection" in caplog.text


def test_per_atom_targets_are_never_the_graph_targets():
    """A molecule with as many atoms as graph targets: its per-atom targets are node_y."""
    molecule = _molecule(0)
    assert molecule.num_nodes == molecule.y.numel()  # the coincidence
    (prepared,), _, _, _ = TaskDataPreparer.prepare_for_task(
        [molecule], [], [], "node_regression", logging.getLogger("contract")
    )
    assert torch.equal(prepared.y, molecule.node_y)
