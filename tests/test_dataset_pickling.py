"""The dataset crosses into DataLoader workers started by ``spawn`` or ``forkserver``.

Such a worker receives the dataset through pickle (PyTorch ``torch.utils.data``: platform-specific
behaviors); ``forkserver`` is Python 3.14's default start method on Linux, ``spawn`` the default
on macOS and Windows. The descriptor calculator (RDKit descriptor functions defined as lambdas)
is left out of the pickled state and rebuilt on unpickling; PyG's subsets (``copy.copy``) still
share it.
"""

from __future__ import annotations

import copy
import multiprocessing
import pickle
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from torch_geometric.data import Data, InMemoryDataset
from torch_geometric.loader import DataLoader

from milia_pipeline.config.config_containers import DatasetConfig, FilterConfig, ProcessingConfig
from milia_pipeline.datasets import milia_dataset
from milia_pipeline.datasets.milia_dataset import miliaDataset

pytest.importorskip("rdkit")

MODULE = "milia_pipeline.datasets.milia_dataset"
COMPUTATION = {"cache_results": False, "fallback_on_error": True, "generate_conformers": False}


def _molecules() -> list[Data]:
    return [
        Data(
            x=torch.full((atoms, 3), float(index)),
            edge_index=torch.tensor([[0, 1], [1, 0]]),
            pos=torch.arange(atoms * 3, dtype=torch.float).reshape(atoms, 3),
            y=torch.tensor([[float(index)]]),
        )
        for index, atoms in enumerate((2, 3, 4, 2, 3, 5))
    ]


def _dataset(root: Path) -> miliaDataset:
    """A dataset holding six graphs, built with descriptors enabled as configured."""
    with (
        patch.object(miliaDataset, "_download", return_value=None),
        patch.object(miliaDataset, "_process", return_value=None),
        patch(f"{MODULE}.is_descriptors_enabled", return_value=True),
        patch(f"{MODULE}.get_descriptor_config", return_value={"computation": COMPUTATION}),
        patch(f"{MODULE}.get_selected_descriptors", return_value=["MolWt", "NumHDonors"]),
    ):
        dataset = miliaDataset(
            root=str(root),
            dataset_config=DatasetConfig(dataset_type="DFT"),
            filter_config=FilterConfig(),
            processing_config=ProcessingConfig(scalar_graph_targets=[]),
        )
    dataset.data, dataset.slices = InMemoryDataset.collate(_molecules())
    return dataset


def _assert_same_graphs(left, right) -> None:
    assert len(left) == len(right)
    for first, second in zip(left, right, strict=True):
        assert first.keys() == second.keys()
        for key in first.keys():  # noqa: SIM118 (Data.keys is a method)
            assert torch.equal(first[key], second[key]), key


def test_descriptors_are_enabled_with_their_settings_recorded(tmp_path):
    dataset = _dataset(tmp_path)
    assert dataset._descriptor_enabled
    assert dataset._descriptor_calculator is not None
    assert dataset._descriptor_computation == COMPUTATION


def test_the_calculator_itself_cannot_be_pickled(tmp_path):
    """What the dataset leaves out of its state: RDKit's lambda descriptor functions."""
    with pytest.raises((pickle.PicklingError, AttributeError, TypeError)):
        pickle.dumps(_dataset(tmp_path)._descriptor_calculator)


def test_a_pickled_dataset_keeps_its_graphs_and_rebuilds_its_calculator(tmp_path):
    dataset = _dataset(tmp_path)
    restored = pickle.loads(pickle.dumps(dataset))

    _assert_same_graphs(restored, dataset)
    assert restored._descriptor_enabled
    assert restored._descriptor_computation == COMPUTATION
    assert restored._descriptor_calculator is not None
    assert restored._descriptor_calculator is not dataset._descriptor_calculator
    assert dataset._descriptor_calculator is not None  # the original is untouched


def test_a_pickled_dataset_without_descriptors_has_no_calculator(tmp_path):
    with (
        patch(f"{MODULE}.is_descriptors_enabled", return_value=False),
        patch.object(miliaDataset, "_download", return_value=None),
        patch.object(miliaDataset, "_process", return_value=None),
    ):
        dataset = miliaDataset(
            root=str(tmp_path),
            dataset_config=DatasetConfig(dataset_type="DFT"),
            filter_config=FilterConfig(),
            processing_config=ProcessingConfig(scalar_graph_targets=[]),
        )
    restored = pickle.loads(pickle.dumps(dataset))
    assert not restored._descriptor_enabled
    assert restored._descriptor_calculator is None


def test_subsets_share_the_calculator_as_before(tmp_path):
    dataset = _dataset(tmp_path)
    subset = dataset[[1, 3, 5]]
    assert subset._descriptor_calculator is dataset._descriptor_calculator
    assert copy.copy(dataset)._descriptor_calculator is dataset._descriptor_calculator
    _assert_same_graphs(subset, [dataset[1], dataset[3], dataset[5]])


@pytest.mark.parametrize("start_method", ["forkserver", "spawn"])
def test_a_loader_with_workers_yields_the_batches_of_a_loader_without(tmp_path, start_method):
    if start_method not in multiprocessing.get_all_start_methods():
        pytest.skip(f"{start_method} is not available on this platform")
    dataset = _dataset(tmp_path)[[0, 2, 4, 1, 3, 5]]
    expected = list(DataLoader(dataset, batch_size=2, shuffle=False))
    with_workers = list(
        DataLoader(
            dataset,
            batch_size=2,
            shuffle=False,
            num_workers=2,
            multiprocessing_context=start_method,
        )
    )
    assert len(with_workers) == len(expected) == 3
    for batch, reference in zip(with_workers, expected, strict=True):
        for key in ("x", "edge_index", "pos", "y", "batch"):
            assert torch.equal(batch[key], reference[key]), key


def test_the_module_imports_the_calculator_it_rebuilds():
    assert milia_dataset.DESCRIPTORS_AVAILABLE
