"""Edge-level outputs in ``--predict`` files: one row per atom pair, mapped to its molecule.

An edge-level model (``edge_regression``, ``edge_classification``, ``link_prediction``) scores
directed atom pairs: a molecule's bonds (``edge_index``, each bond in both directions) or the
pairs the data names (``edge_label_index``, which may or may not be bonds). A bond or pair
property is one value per unordered pair, so ``Predictor.predict_edges`` combines the two
directions (regression: their mean; a classifier: the argmax of the mean class probabilities; a
binary output: the mean probability) and maps each pair to its molecule by its source atom.
The CSV has one row per pair (molecule, atoms and their atomic numbers); the JSON one entry per
molecule, with its pairs. ``edge_regression`` is calibrated per molecule on these rows (a
molecule's bonds are not exchangeable calibration points; molecules are), and each row carries
its interval.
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
        # predict_edges follows predict: the label (probability 0.5 or more), and the
        # probabilities [P(0), P(1)] beside it
        np.testing.assert_allclose(molecule["probabilities"][:, 1], expected, rtol=1e-6)
        np.testing.assert_array_equal(molecule["values"], (expected >= 0.5).astype(np.int64))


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


# ----------------------------------------------------------------------------- calibration


class _EdgeRegressor(nn.Module):
    """One value per directed pair from its two atoms (order-dependent, as a real decoder)."""

    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(2, 1)

    def forward(self, x, edge_index, batch=None):
        return self.lin(torch.cat((x[edge_index[0]], x[edge_index[1]]), dim=1))


def _bond_graphs(n: int, seed: int) -> list[Data]:
    """Molecules of 3–5 atoms in a chain; a bond's target is the sum of its atoms' features
    (one value per bond, stored on both directions, as a bond-level dataset gives it)."""
    generator = torch.Generator().manual_seed(seed)
    graphs = []
    for i in range(n):
        atoms = 3 + i % 3
        x = torch.randn(atoms, 1, generator=generator)
        chain = torch.arange(atoms - 1)
        edge_index = torch.cat(
            (torch.stack((chain, chain + 1)), torch.stack((chain + 1, chain))), dim=1
        )
        edge_y = x[edge_index[0]] + x[edge_index[1]]
        graphs.append(Data(x=x, edge_index=edge_index, edge_y=edge_y, z=torch.ones(atoms).long()))
    return graphs


def _edge_trainer(tmp_path):
    from torch_geometric.loader import DataLoader

    from milia_pipeline.models.training.callbacks import ModelCheckpoint
    from milia_pipeline.models.training.trainer import Trainer

    model = _EdgeRegressor()
    return Trainer(
        model=model,
        train_loader=DataLoader(_bond_graphs(16, 1), batch_size=4),
        val_loader=DataLoader(_bond_graphs(19, 2), batch_size=4),
        test_loader=DataLoader(_bond_graphs(8, 3), batch_size=4),
        loss_fn=nn.MSELoss(),
        optimizer=torch.optim.SGD(model.parameters(), lr=1e-2),
        device=torch.device("cpu"),
        callbacks=[ModelCheckpoint(dirpath=tmp_path / "checkpoints", verbose=False)],
        model_info={"task_type": "edge_regression"},
        max_epochs=2,
        calibration_alpha=0.1,
    )


def test_an_edge_level_model_is_calibrated_per_molecule_on_its_bond_rows(tmp_path):
    """Molecules, not bonds, are the calibration points (a molecule's bonds are not
    exchangeable), and the residuals are those of the rows the files report (one per bond)."""
    from milia_pipeline.models.checkpoint_io import load_checkpoint_file
    from milia_pipeline.models.post_training.conformal import conformal_quantiles
    from milia_pipeline.models.training.target_scaling import unscale_outputs

    torch.manual_seed(0)
    trainer = _edge_trainer(tmp_path)
    calibration = trainer.fit()["calibration"]
    assert calibration["scope"] == "molecule"
    assert calibration["n"] == 19  # molecules, not their 2-4 bonds each (or 4-8 directed edges)
    best = load_checkpoint_file(tmp_path / "checkpoints" / "best.pt", map_location="cpu")
    assert best["calibration"] == calibration

    trainer.model.load_state_dict(best["model_state_dict"])
    trainer.model.eval()
    rows, truth, groups = [], [], []
    with torch.no_grad():
        for m, graph in enumerate(_bond_graphs(19, 2)):  # by hand: per bond, directions averaged
            out = unscale_outputs(trainer.model(graph.x, graph.edge_index), trainer.target_scaler)
            bonds = graph.edge_index.size(1) // 2
            rows.append((out[:bonds] + out[bonds:]) / 2)
            truth.append(graph.edge_y[:bonds])
            groups += [m] * bonds
    expected = conformal_quantiles(
        torch.cat(truth), torch.cat(rows), alpha=0.1, groups=torch.tensor(groups)
    )
    np.testing.assert_allclose(calibration["quantiles"], expected["quantiles"], rtol=1e-5)


def test_edge_rows_carry_the_interval_of_their_calibration(tmp_path):
    from milia_pipeline.models.post_training.conformal import CALIBRATION_METHODS

    predictor = _predictor(tmp_path, "edge_regression")
    predictor.calibration = {
        "method": CALIBRATION_METHODS[0],
        "alpha": 0.1,
        "n": 19,
        "quantiles": [0.5, 2.0],
        "scope": "molecule",
    }
    rows = predictor.predict_edges(_molecules(), intervals=True)
    for molecule in rows:
        np.testing.assert_allclose(molecule["lower"], molecule["values"] - [0.5, 2.0])
        np.testing.assert_allclose(molecule["upper"], molecule["values"] + [0.5, 2.0])
    predictor.calibration = {**predictor.calibration, "scope": None}
    with pytest.raises(ValueError, match="calibration per molecule"):
        predictor.predict_edges(_molecules(), intervals=True)


def test_a_built_link_predictor_scores_the_pairs_the_data_names(tmp_path):
    """MILIA's own link-prediction model (``EdgeLevelModelWrapper`` around a GCN) gets the pairs
    to score from the data (``edge_label_index``), as training gives them, not only its bonds."""
    from milia_pipeline.models.factory.model_factory import ModelFactory

    graphs = _molecules()
    model, _ = ModelFactory().create_model_with_info(
        "GCN",
        {"in_channels": 1, "hidden_channels": 8, "num_layers": 2},
        "link_prediction",
        graphs[0],
    )
    for graph in graphs:
        graph.edge_label_index = torch.tensor([[1, 0, 1], [2, 1, 0]])  # (1, 2) is no bond
    predictor = Predictor(model=model, working_root_dir=tmp_path, task_type="link_prediction")
    for molecule in predictor.predict_edges(graphs, batch_size=2):
        np.testing.assert_array_equal(molecule["pairs"], [[1, 2], [0, 1]])
        assert molecule["values"].shape == (2,)  # one 0/1 label per pair
        assert molecule["probabilities"].shape == (2, 2)
