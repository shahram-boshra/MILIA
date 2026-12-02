"""Edge-level outputs in ``--predict`` files: one row per atom pair, mapped to its molecule.

An edge-level model (``edge_regression``, ``edge_classification``, ``link_prediction``) scores
directed atom pairs: a molecule's bonds (``edge_index``, each bond in both directions) or the
pairs the data names (``edge_label_index``, which may or may not be bonds). A bond or pair
property is one value per unordered pair, so ``Predictor.predict_edges`` combines the two
directions (regression: their mean; a classifier: the argmax of the mean class probabilities; a
binary output: the mean probability) and maps each pair to its molecule by its source atom.
The CSV has one row per pair (molecule, atoms and their atomic numbers); the JSON one entry per
molecule, with its pairs.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn
from torch_geometric.data import Data

from milia_pipeline.models.post_training.inference.predictor import Predictor

BONDS = torch.tensor([[0, 1, 0, 2], [1, 0, 2, 0]])  # two bonds, both directions


class _PairScorer(nn.Module):
    """Scores each directed pair from its two atoms' first feature; asymmetric on purpose, so
    the two directions of a bond give different values."""

    def __init__(self, task_type: str):
        super().__init__()
        self.task_type = task_type

    def forward(self, x, edge_index, edge_label_index=None, batch=None):
        pairs = edge_label_index if edge_label_index is not None else edge_index
        source, target = x[pairs[0], 0], x[pairs[1], 0]
        if self.task_type == "edge_regression":
            return torch.stack((2 * source + target, source - target), dim=1)
        if self.task_type == "edge_classification":
            return torch.stack((source, target, torch.zeros_like(source)), dim=1)
        return (source * target).unsqueeze(1)  # link prediction: one logit


def _molecules() -> list[Data]:
    """Three three-atom molecules (atom features 1, 2, 3 scaled by the molecule's number)."""
    graphs = []
    for i in range(3):
        x = torch.tensor([[1.0], [2.0], [3.0]]) * (i + 1)
        graphs.append(Data(x=x, edge_index=BONDS, z=torch.tensor([8, 1, 1])))
    return graphs


def _predictor(tmp_path, task_type: str) -> Predictor:
    return Predictor(model=_PairScorer(task_type), working_root_dir=tmp_path, task_type=task_type)


def test_a_bond_is_one_row_with_its_two_directions_averaged(tmp_path):
    rows = _predictor(tmp_path, "edge_regression").predict_edges(_molecules(), batch_size=2)
    assert len(rows) == 3  # molecules mapped across batches
    for i, molecule in enumerate(rows):
        x = np.array([1.0, 2.0, 3.0]) * (i + 1)
        np.testing.assert_array_equal(molecule["pairs"], [[0, 1], [0, 2]])  # i < j, first scored
        expected = [[1.5 * (x[0] + x[j]), 0.0] for j in (1, 2)]  # mean of (2a+b, a-b), (2b+a, b-a)
        np.testing.assert_allclose(molecule["values"], expected, rtol=1e-6)


def test_a_classifier_reports_the_class_of_the_averaged_probabilities(tmp_path):
    rows = _predictor(tmp_path, "edge_classification").predict_edges(_molecules())
    for molecule in rows:
        # logits (a, b, 0) and (b, a, 0): equal mean probability of classes 0 and 1, argmax 0
        np.testing.assert_array_equal(molecule["values"], [0, 0])


def test_link_prediction_scores_the_pairs_the_data_names(tmp_path):
    graphs = _molecules()
    for graph in graphs:  # a non-bonded pair (1, 2) and a bond given once
        graph.edge_label_index = torch.tensor([[1, 0], [2, 1]])
    rows = _predictor(tmp_path, "link_prediction").predict_edges(graphs, batch_size=2)
    for i, molecule in enumerate(rows):
        x = np.array([1.0, 2.0, 3.0]) * (i + 1)
        np.testing.assert_array_equal(molecule["pairs"], [[1, 2], [0, 1]])
        expected = 1 / (1 + np.exp(-np.array([x[1] * x[2], x[0] * x[1]])))  # probabilities
        np.testing.assert_allclose(molecule["values"][:, 0], expected, rtol=1e-6)


def test_a_model_that_does_not_give_one_row_per_scored_pair_is_refused(tmp_path):
    class _PerAtom(nn.Module):
        def forward(self, x, edge_index, batch=None):
            return x

    predictor = Predictor(model=_PerAtom(), working_root_dir=tmp_path, task_type="edge_regression")
    with pytest.raises(ValueError, match="gives 9 rows for the 12 atom pairs it scores"):
        predictor.predict_edges(_molecules(), batch_size=3)
    graph_level = Predictor(
        model=_PerAtom(), working_root_dir=tmp_path, task_type="graph_regression"
    )
    with pytest.raises(ValueError, match="needs an edge-level model"):
        graph_level.predict_edges(_molecules())


def _files(tmp_path, format):
    predictor = _predictor(tmp_path, "edge_regression")
    rows = predictor.predict_edges(_molecules()[:2])
    return predictor.save_predictions(
        np.concatenate([r["values"] for r in rows]),
        f"p.{format}",
        format=format,
        include_inputs=True,
        input_identifiers=["O", "[OH2]"],
        molecule_atoms=[[8, 1, 1], [8, 1, 1]],
        edge_pairs=[r["pairs"] for r in rows],
    )


def test_an_edge_level_csv_has_one_row_per_atom_pair(tmp_path):
    frame = pd.read_csv(_files(tmp_path, "csv"))
    assert list(frame.columns) == [
        "input",
        "molecule",
        "atom_i",
        "atom_j",
        "atomic_number_i",
        "atomic_number_j",
        "prediction_0",
        "prediction_1",
    ]
    assert frame["input"].tolist() == ["O", "O", "[OH2]", "[OH2]"]
    assert frame["molecule"].tolist() == [0, 0, 1, 1]
    assert frame[["atom_i", "atom_j"]].values.tolist() == [[0, 1], [0, 2]] * 2
    assert frame[["atomic_number_i", "atomic_number_j"]].values.tolist() == [[8, 1]] * 4


def test_an_edge_level_json_has_one_entry_per_molecule(tmp_path):
    data = json.loads(_files(tmp_path, "json").read_text())
    assert data["output_level"] == "edge"
    assert data["atom_pairs"] == [[[0, 1], [0, 2]]] * 2
    assert data["atomic_numbers"] == [[8, 1, 1]] * 2
    assert [len(molecule) for molecule in data["predictions"]] == [2, 2]


def test_edge_level_files_need_the_pairs_of_each_molecule(tmp_path):
    predictor = _predictor(tmp_path, "edge_regression")
    rows = np.zeros((4, 2), dtype=np.float32)
    with pytest.raises(ValueError, match="pass edge_pairs"):
        predictor.save_predictions(rows, "p.csv", molecule_atoms=[[8, 1, 1]])
    with pytest.raises(ValueError, match="4 prediction rows for 2 atom pairs in 1 molecules"):
        predictor.save_predictions(
            rows, "p.csv", molecule_atoms=[[8, 1, 1]], edge_pairs=[[[0, 1], [0, 2]]]
        )
