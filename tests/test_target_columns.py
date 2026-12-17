"""The names of a dataset's target columns are held by the dataset, never by its molecules.

PyG takes a list attribute whose length equals a molecule's bond (atom) count for a per-bond
(per-atom) attribute, so a molecule carrying its target names as a list broke
``RandomLinkSplit`` whenever it had as many bonds as targets.
"""

from __future__ import annotations

import json
import logging

import pytest
import torch
from torch.utils.data import Subset
from torch_geometric.data import Data
from torch_geometric.data.collate import collate

from milia_pipeline.datasets.milia_dataset import miliaDataset
from milia_pipeline.datasets.target_columns import (
    SIDECAR_NAME,
    GraphsWithTargetColumns,
    absorb_target_names,
    detach_collated_target_names,
    holding_target_columns,
    merged_target_columns,
    read_target_columns,
    target_columns_of,
    write_target_columns,
)
from milia_pipeline.exceptions import DataCompatibilityError
from milia_pipeline.models.training.data_preparation import TaskDataPreparer

NAMES = ["Etot", "gap"]


def _molecule(atoms: int = 3, names=NAMES, node_names=("q",)) -> Data:
    """A chain of ``atoms`` atoms (both directions of each bond), named as conversion names it."""
    bonds = torch.tensor([[i, i + 1] for i in range(atoms - 1)]).t()
    graph = Data(
        x=torch.randn(atoms, 4),
        edge_index=torch.cat([bonds, bonds.flip(0)], dim=1),
        y=torch.randn(1, len(names)),
        node_y=torch.randn(atoms, len(node_names)),
    )
    graph.y_property_names = list(names)
    graph.node_y_property_names = list(node_names)
    return graph


def test_a_molecule_hands_its_names_to_the_dataset_and_keeps_none():
    columns: dict = {}
    graph = _molecule()
    absorb_target_names(graph, columns, "molecule 0")
    assert columns == {"y": ("Etot", "gap"), "node_y": ("q",)}
    assert not [key for key in list(graph.keys()) if key.endswith("_property_names")]


def test_a_molecule_naming_its_columns_otherwise_is_refused():
    columns = {"y": ("Etot", "gap")}
    with pytest.raises(DataCompatibilityError, match="molecule 7 names the columns of 'y'"):
        absorb_target_names(_molecule(names=["gap", "Etot"]), columns, "molecule 7")


def test_a_store_processed_before_has_its_names_taken_off_every_molecule():
    graphs = [_molecule(atoms) for atoms in (2, 3, 4)]
    data, slices, _ = collate(Data, graphs, increment=False, add_batch=False)
    columns = detach_collated_target_names(data, slices)
    assert columns == {"y": ("Etot", "gap"), "node_y": ("q",)}
    assert "y_property_names" not in data and "y_property_names" not in slices
    assert "node_y_property_names" not in slices


def test_a_store_whose_molecules_disagree_is_refused():
    graphs = [_molecule(), _molecule(names=["U0", "gap"])]
    data, slices, _ = collate(Data, graphs, increment=False, add_batch=False)
    with pytest.raises(DataCompatibilityError, match="molecule 1"):
        detach_collated_target_names(data, slices)


class _Held(list):
    """A dataset holding its names, as a loaded miliaDataset does."""

    target_columns = {"y": ("Etot", "gap")}


def test_the_names_come_from_the_dataset_a_split_or_the_molecules():
    held = _Held([Data(x=torch.zeros(2, 1))])
    assert target_columns_of(held) == {"y": ("Etot", "gap")}
    assert target_columns_of(Subset(held, [0])) == {"y": ("Etot", "gap")}
    graphs = [_molecule(), _molecule()]
    assert target_columns_of(graphs) == {"y": ("Etot", "gap"), "node_y": ("q",)}
    assert target_columns_of(graphs) == {}  # taken off: the molecules no longer carry them


def test_molecules_built_in_memory_keep_their_names_through_every_split():
    dataset = holding_target_columns([_molecule() for _ in range(6)])
    assert isinstance(dataset, GraphsWithTargetColumns)
    for _ in range(3):  # HPO trials, folds and the final model split again and again
        train, val = Subset(dataset, [0, 1, 2]), Subset(dataset, [3, 4])
        assert merged_target_columns(train, val) == {"y": ("Etot", "gap"), "node_y": ("q",)}
    assert dataset[1:3].target_columns == dataset.target_columns
    assert holding_target_columns(dataset) is dataset


def test_a_dataset_object_keeps_itself_and_its_attributes_and_loses_its_stored_lists():
    """``main`` reads e.g. ``structural_features_config`` from the dataset it is given."""
    from torch_geometric.data import InMemoryDataset

    class Molecules(InMemoryDataset):
        def __init__(self):
            super().__init__(None)
            self.data, self.slices = self.collate([_molecule(), _molecule(4)])
            self.structural_features_config = {"atom": ["Z"]}

    dataset = Molecules()
    dataset[0]  # a molecule separated (and cached) before the names are taken off
    held = holding_target_columns(dataset)
    assert held is dataset and held.structural_features_config == {"atom": ["Z"]}
    assert held.target_columns == {"y": ("Etot", "gap"), "node_y": ("q",)}
    assert not [key for key in list(dataset[0].keys()) if key.endswith("_property_names")]
    assert merged_target_columns(Subset(dataset, [0]), Subset(dataset, [1])) == held.target_columns


def test_the_names_file_round_trips_and_a_malformed_one_is_refused(tmp_path):
    assert read_target_columns(tmp_path) is None
    write_target_columns(tmp_path, {"y": ("Etot", "gap"), "node_y": ("q",)})
    assert read_target_columns(tmp_path) == {"node_y": ("q",), "y": ("Etot", "gap")}
    (tmp_path / SIDECAR_NAME).write_text(json.dumps({"y": "Etot"}), encoding="utf-8")
    with pytest.raises(DataCompatibilityError, match="does not map"):
        read_target_columns(tmp_path)


def test_link_prediction_splits_a_molecule_with_as_many_bonds_as_targets():
    """A 2-atom molecule has 2 directed bonds; with 2 target names PyG took the names for a
    per-bond attribute and RandomLinkSplit failed. The names are now the selection's."""
    molecules = [_molecule(atoms) for atoms in (2, 2, 3, 4, 5, 6)]
    train, val, test, _ = TaskDataPreparer.prepare_for_task(
        molecules[:4], molecules[4:5], molecules[5:], "link_prediction", logging.getLogger("t")
    )
    assert all(hasattr(graph, "edge_label_index") for graph in list(train) + list(val))
    assert not [key for key in list(train[0].keys()) if key.endswith("_property_names")]


def test_a_selection_resolves_against_the_dataset_names():
    from milia_pipeline.models.factory.target_selection_config import TargetSelectionConfig

    selection = TargetSelectionConfig.from_config({"properties": ["gap"]})
    molecules = [_molecule() for _ in range(4)]
    TaskDataPreparer.prepare_for_task(
        molecules[:2],
        molecules[2:3],
        molecules[3:],
        "graph_regression",
        logging.getLogger("t"),
        selection,
    )
    assert selection.column_names == {"y": ("Etot", "gap"), "node_y": ("q",)}


class _LoadedStore:
    """What ``miliaDataset._load_target_columns`` reads: the loaded store and the logger."""

    def __init__(self, graphs):
        self._data, self.slices, _ = collate(Data, graphs, increment=False, add_batch=False)
        self.logger = logging.getLogger("t")


def test_a_dataset_processed_before_loads_without_reprocessing(tmp_path):
    store = _LoadedStore([_molecule(), _molecule(4)])
    columns = miliaDataset._load_target_columns(store, str(tmp_path / "data.pt"))
    assert columns == {"y": ("Etot", "gap"), "node_y": ("q",)}
    assert "y_property_names" not in store.slices


def test_a_dataset_reads_its_names_beside_the_processed_file(tmp_path):
    write_target_columns(tmp_path, {"y": ("Etot", "gap")})
    graph = _molecule()
    del graph.y_property_names, graph.node_y_property_names
    store = _LoadedStore([graph, graph.clone()])
    assert miliaDataset._load_target_columns(store, str(tmp_path / "data.pt")) == {
        "y": ("Etot", "gap")
    }


def test_names_beside_the_file_that_contradict_its_molecules_are_refused(tmp_path):
    write_target_columns(tmp_path, {"y": ("U0", "gap")})
    store = _LoadedStore([_molecule(), _molecule()])
    with pytest.raises(DataCompatibilityError, match="target_columns.json"):
        miliaDataset._load_target_columns(store, str(tmp_path / "data.pt"))
