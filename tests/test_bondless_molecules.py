"""A molecule without bonds batches with bonded molecules on every featurization path.

A single atom (``O`` without explicit hydrogens) or a salt of free ions has an empty
``edge_index``. Collation concatenates the same attributes of every graph, so a bondless graph
carries an empty ``edge_attr`` of the bond-feature width (``[0, F]``, as PyG's ``from_smiles``:
``view(-1, F)``); ``edge_attr`` is ``None`` only when no bond feature is configured, for every
graph alike. Paths: structure inputs (``convert_to_pyg``: SMILES, InChI), dataset processing
and structure featurization (``add_structural_features``), and the server.
"""

from __future__ import annotations

import logging

import pytest
import torch
from rdkit import Chem
from torch_geometric.data import Batch, Data

from milia_pipeline.models.post_training import convert_to_pyg
from milia_pipeline.molecules.mol_structural_features import add_structural_features

ETHANOL = {"smiles": "CCO", "inchi": "InChI=1S/C2H6O/c1-2-3/h3H,2H2,1H3"}
BONDLESS = [("smiles", "O"), ("smiles", "[Na+].[Cl-]"), ("inchi", "InChI=1S/H2O/h1H2")]


@pytest.mark.parametrize(("fmt", "molecule"), BONDLESS)
def test_a_bondless_structure_input_has_an_empty_edge_attr_of_the_bond_width(fmt, molecule):
    bonded = convert_to_pyg(ETHANOL[fmt], format=fmt)  # a batch holds one input format
    bondless = convert_to_pyg(molecule, format=fmt)
    assert bondless.edge_index.shape == (2, 0)
    assert bondless.edge_attr.shape == (0, bonded.edge_attr.size(1))
    batch = Batch.from_data_list([bonded, bondless])
    assert batch.edge_attr.shape == bonded.edge_attr.shape
    assert batch.num_graphs == 2


def _featurized(smiles: str, bond_features: list[str]) -> Data:
    mol = Chem.MolFromSmiles(smiles)
    edges = []
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        edges.extend([[i, j], [j, i]])
    edge_index = (
        torch.tensor(edges, dtype=torch.long).t().contiguous()
        if edges
        else torch.zeros((2, 0), dtype=torch.long)
    )
    return add_structural_features(
        rdkit_mol=mol,
        pyg_data=Data(edge_index=edge_index, num_nodes=mol.GetNumAtoms()),
        feature_config={"atom": ["degree", "hybridization"], "bond": bond_features},
        logger=logging.getLogger("bondless"),
    )


def test_dataset_featurization_gives_a_bondless_molecule_the_bond_width():
    bonded = _featurized("CCO", ["bond_type"])
    bondless = _featurized("O", ["bond_type"])
    assert bondless.edge_attr.shape == (0, bonded.edge_attr.size(1))
    assert Batch.from_data_list([bonded, bondless]).edge_attr.shape == bonded.edge_attr.shape


def test_without_bond_features_no_graph_has_edge_attr():
    graphs = [_featurized("CCO", []), _featurized("O", [])]
    assert all(g.edge_attr is None for g in graphs)
    assert Batch.from_data_list(graphs).num_graphs == 2


def test_the_server_predicts_a_bondless_molecule_with_bonded_ones(tmp_path):
    from checkpoint_records import IDENTIFIER_DATA_INFO

    from milia_pipeline.models.deployment.package import package_checkpoint
    from milia_pipeline.models.deployment.serving import PackagedPredictor
    from milia_pipeline.models.factory.model_factory import ModelFactory
    from milia_pipeline.models.post_training.checkpoint.checkpoint_manager import (
        CheckpointManager,
    )

    torch.manual_seed(0)
    model, info = ModelFactory().create_model_with_info(
        name="GCN",
        hyperparameters={
            "in_channels": convert_to_pyg("CCO", format="smiles").x.shape[1],
            "hidden_channels": 8,
            "num_layers": 2,
            "out_channels": 1,  # no sample graph sizes the output: its width is given
        },
        task_type="graph_regression",
    )
    path = tmp_path / "checkpoints" / "best.pt"
    CheckpointManager(working_root_dir=tmp_path).save(
        path,
        model,
        data_info=IDENTIFIER_DATA_INFO,
        hyper_parameters={
            "model_name": "GCN",
            "task_type": "graph_regression",
            "hyperparameters": info["hyperparameters_values"],
            "model_info": info,
        },
    )
    checkpoint = torch.load(path, weights_only=False)
    checkpoint["run_info"] = {
        "input_example": ["CCO"],
        "targets": {"names": None, "count": 1},
        "dataset": {"type": "DFT"},
    }
    torch.save(checkpoint, path)
    served = PackagedPredictor.from_package(package_checkpoint(path, tmp_path / "package"))
    rows = served.predict_instances(["CCO", "O", "[Na+].[Cl-]"])
    assert len(rows) == 3 and all(len(row) == 1 for row in rows)
