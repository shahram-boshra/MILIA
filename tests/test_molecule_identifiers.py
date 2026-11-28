"""A molecule's identifier is stored under its type, and only a real identifier is used as one.

Every registered dataset (from the dataset registry) builds its molecules its own way
(``StructureBuilder`` with its ``molecule_creation_record``, the converter code processing runs):

- an InChI is stored in ``inchi``, a SMILES in ``smiles``; a molecule built without an identifier
  (every coordinate-based dataset) stores neither: its placeholder (``molecule_<i>``) is a label, not
  a SMILES, and it is identified by ``original_mol_idx``;
- both attributes are strings on every molecule (``""`` when absent), so molecules with and
  without an identifier collate into one dataset (PyG drops an attribute set to ``None``);
- the input examples a run records (``run_info``) are real SMILES and structures only, also from a
  dataset processed before (its ``smiles`` may hold the label), so packaging verifies;
- each registered dataset trains one epoch and packages (the package verifies its examples).
"""

from __future__ import annotations

import argparse
import copy
import logging

import numpy as np
import pytest
import torch
from test_contract_dataset_graph_properties import DATASETS, _handler, _molecule
from torch_geometric.data import Data, InMemoryDataset

import main
from milia_pipeline.config.config_loader import load_config
from milia_pipeline.datasets import registry
from milia_pipeline.models.training.run_info import example_smiles, example_structures
from milia_pipeline.molecules.featurization_record import molecule_creation_record
from milia_pipeline.molecules.structure_inputs import StructureBuilder, StructureInput

FEATURES = {"atom": ["degree", "hybridization", "is_aromatic"], "bond": ["bond_type"]}
WATER = ([8, 1, 1], [[0.0, 0.0, 0.1173], [0.0, 0.7572, -0.4692], [0.0, -0.7572, -0.4692]])
WATER_INCHI = "InChI=1S/H2O/h1H2"


def _coordinate_based(dataset: str) -> bool:
    return registry.get(dataset).get_molecule_creation_strategy() == "coordinate_based"


def _graphs(dataset: str, n: int = 12) -> list[Data]:
    creation = molecule_creation_record(dataset)
    creation["charges"] = [0]
    builder = StructureBuilder(creation, FEATURES)
    handler = _handler(dataset)
    rng = np.random.default_rng(1)
    graphs = []
    for i in range(n):
        coordinates = np.asarray(WATER[1]) + rng.normal(scale=0.01, size=(3, 3))
        structure = StructureInput.create(
            WATER[0], coordinates, charge=0, identifier=WATER_INCHI, identifier_type="inchi"
        )
        properties = _molecule(dataset)
        for key, value in properties.items():
            if isinstance(value, np.ndarray) and value.dtype.kind == "f" and key != "freqs":
                properties[key] = value + rng.normal(size=value.shape)
        graphs.append(handler.enrich_pyg_data(builder.build_one(structure), properties, i))
    return graphs


@pytest.mark.parametrize("dataset", DATASETS)
def test_the_identifier_is_stored_under_its_type(dataset):
    (graph,) = _graphs(dataset, 1)
    assert isinstance(graph.smiles, str) and isinstance(graph.inchi, str)
    if _coordinate_based(dataset):
        assert graph.smiles == "" and graph.inchi == ""  # no identifier: a label is not a SMILES
        assert graph.original_mol_idx is not None
    else:  # its identifier, in the dataset's kind, under that kind only
        assert bool(graph.smiles) != bool(graph.inchi)
        assert graph.inchi == WATER_INCHI or (graph.smiles and example_smiles([graph]))


def test_molecules_with_and_without_an_identifier_collate():
    named, unnamed = (Data(x=torch.ones(2, 1), smiles="", inchi=WATER_INCHI) for _ in range(2))
    unnamed.inchi = ""
    data, slices = InMemoryDataset.collate([unnamed, named])
    assert data.inchi == ["", WATER_INCHI]


@pytest.mark.parametrize("label", ["molecule_0", "", "N/A", None, "not a smiles"])
def test_a_label_is_not_an_example_smiles(label):
    graphs = [
        Data(smiles=label, inchi=""),
        Data(smiles="CCO", inchi=""),
        Data(smiles="", inchi=WATER_INCHI),
    ]
    assert example_smiles(graphs) == ["CCO", "O"]


@pytest.mark.parametrize("dataset", [d for d in DATASETS if not _coordinate_based(d)])
def test_a_structure_example_never_carries_a_label_as_its_identifier(dataset):
    (graph,) = _graphs(dataset, 1)
    graph.smiles, graph.inchi = "molecule_0", ""  # as a dataset processed before stores it
    assert example_structures([graph], dataset) == []


@pytest.mark.contract
@pytest.mark.parametrize("dataset", DATASETS)
def test_every_dataset_trains_and_packages(tmp_path, dataset):
    """One epoch of standard training on the dataset's molecules, then a package that verifies."""
    from milia_pipeline.models.deployment.package import package_checkpoint

    class Molecules(InMemoryDataset):
        def __init__(self, graphs):
            super().__init__(None)
            self.data, self.slices = self.collate(graphs)
            self.dataset_type = dataset
            self.structural_features_config = FEATURES
            self.data_config = config["data_config"]["property_selection"][dataset]

    config = copy.deepcopy(load_config("configs"))
    config["dataset_type"] = dataset
    config["global_paths"]["working_root_dir"] = str(tmp_path)
    models = config["models"]
    models["selection"].update(mode="single", model_name="GCN")
    models["training"]["batch_size"] = 4
    models["hyperparameters"]["epochs"] = 1
    models["deployment"]["enabled"] = False
    code = main._run_standard_training(
        argparse.Namespace(), logging.getLogger("identifiers"), Molecules(_graphs(dataset)), config
    )
    assert code == 0
    best = tmp_path / "checkpoints" / "best.pt"
    package_checkpoint(best, tmp_path / "package")  # raises if the package does not reproduce it
