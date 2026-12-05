"""A molecule built from an identifier and a QM record is the record's molecule.

``identifier_coordinate_based`` datasets (QM9, DFT, DMC, and any dataset declaring that strategy)
give each molecule an identifier (InChI or SMILES) and a record: atoms, in the record's order, at
their optimized coordinates, with per-atom values (charges, potentials) in the same order. The
molecule keeps the record's atoms, order and coordinates unchanged; its heavy-atom bonds are the
identifier's, each a bond of the geometry; its hydrogens are bonded as in the geometry (a standard
InChI cannot state a tautomer); bond orders are perceived for that connectivity, or, where none
fit, the identifier's own; its stereochemistry is the geometry's. A record whose geometry is not
the identifier's molecule is refused with the reason.
"""

from __future__ import annotations

import logging
import random

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem, rdDetermineBonds

from milia_pipeline.exceptions import RDKitConversionError
from milia_pipeline.molecules.mol_conversion_utils import (
    MOLECULE_ROUTE_PROP,
    REFUSED_HYDROGEN,
    REFUSED_SKELETON,
    ROUTE_IDENTIFIER,
    ROUTE_SKELETON,
    _create_molecule_identifier_coordinate_based,
)

LOGGER = logging.getLogger("test_record_order_molecules")
PANEL = ["CCO", "CC(=O)O", "c1ccncc1", "NCC(=O)O", "OC1CC1", "O=CNC", "CC(N)=O"]


def _record(smiles: str, seed: int = 1, shuffle: bool = True):
    """(InChI, atomic numbers, coordinates) of an optimized geometry, atoms in a file order."""
    molecule = Chem.AddHs(Chem.MolFromSmiles(smiles))
    AllChem.EmbedMolecule(molecule, randomSeed=seed)
    AllChem.MMFFOptimizeMolecule(molecule)
    order = list(range(molecule.GetNumAtoms()))
    if shuffle:
        random.Random(seed).shuffle(order)
    molecule = Chem.RenumberAtoms(molecule, order)
    numbers = np.array([a.GetAtomicNum() for a in molecule.GetAtoms()])
    return Chem.MolToInchi(molecule), numbers, molecule.GetConformer().GetPositions()


def _build(identifier, numbers, coordinates, id_type="inchi", charge=0):
    return _create_molecule_identifier_coordinate_based(
        identifier, id_type, coordinates, numbers, charge, None, "TEST", "test", LOGGER, 0
    )


def _no_stereo(inchi: str) -> str:
    head, *layers = inchi.split("/")
    return "/".join([head, *[layer for layer in layers if layer[:1] not in "btms"]])


def _bonded_in_geometry(molecule) -> bool:
    """Every bond joins atoms within 1.3x their covalent radii (RDKit's connect-the-dots)."""
    table = Chem.GetPeriodicTable()
    positions = molecule.GetConformer().GetPositions()
    for bond in molecule.GetBonds():
        a, b = bond.GetBeginAtom(), bond.GetEndAtom()
        limit = 1.3 * (table.GetRcovalent(a.GetAtomicNum()) + table.GetRcovalent(b.GetAtomicNum()))
        if np.linalg.norm(positions[a.GetIdx()] - positions[b.GetIdx()]) > limit:
            return False
    return True


@pytest.mark.parametrize("smiles", PANEL)
def test_every_atom_is_the_record_atom_at_its_unchanged_position(smiles):
    inchi, numbers, coordinates = _record(smiles)
    molecule = _build(inchi, numbers, coordinates)
    assert [a.GetAtomicNum() for a in molecule.GetAtoms()] == numbers.tolist()
    assert np.array_equal(molecule.GetConformer().GetPositions(), coordinates)
    assert _bonded_in_geometry(molecule)
    assert _no_stereo(Chem.MolToInchi(molecule)) == _no_stereo(inchi)
    assert molecule.GetProp(MOLECULE_ROUTE_PROP) == ROUTE_SKELETON


@pytest.mark.parametrize("smiles", ["CCO", "c1ccncc1", "CC(N)=O"])
def test_a_smiles_identifier_builds_the_same_molecule(smiles):
    inchi, numbers, coordinates = _record(smiles, seed=3)
    from_inchi = _build(inchi, numbers, coordinates)
    from_smiles = _build(smiles, numbers, coordinates, id_type="smiles")
    assert Chem.MolToSmiles(from_smiles) == Chem.MolToSmiles(from_inchi)
    assert np.array_equal(from_smiles.GetConformer().GetPositions(), coordinates)


@pytest.mark.parametrize(("smiles", "hydrogens_on_n"), [("O=CN", 2), ("CC(N)=O", 2), ("O=CNC", 1)])
def test_hydrogens_follow_the_geometry_not_the_inchi_tautomer(smiles, hydrogens_on_n):
    inchi, numbers, coordinates = _record(smiles)
    from_inchi = Chem.MolFromInchi(inchi)
    oxygen = next(a for a in from_inchi.GetAtoms() if a.GetSymbol() == "O")
    assert oxygen.GetTotalNumHs() == 1  # the standard InChI's one tautomer: an imidic acid
    molecule = _build(inchi, numbers, coordinates)
    nitrogen = next(a for a in molecule.GetAtoms() if a.GetSymbol() == "N")
    oxygen = next(a for a in molecule.GetAtoms() if a.GetSymbol() == "O")
    assert sum(n.GetAtomicNum() == 1 for n in nitrogen.GetNeighbors()) == hydrogens_on_n
    assert oxygen.GetDegree() == 1
    assert molecule.GetBondBetweenAtoms(
        oxygen.GetIdx(), oxygen.GetNeighbors()[0].GetIdx()
    ).GetBondType() == (Chem.BondType.DOUBLE)


def test_a_close_contact_of_the_geometry_is_not_a_bond():
    """Bicyclo[1.1.1]pentane: the bridgehead carbons are within covalent distance."""
    inchi, numbers, coordinates = _record("C1C2CC1C2", seed=3)
    contacts = Chem.MolFromXYZBlock(
        f"{len(numbers)}\n\n"
        + "".join(
            f"{Chem.GetPeriodicTable().GetElementSymbol(int(z))} {x} {y} {w}\n"
            for z, (x, y, w) in zip(numbers, coordinates, strict=True)
        )
    )
    rdDetermineBonds.DetermineConnectivity(contacts)
    molecule = _build(inchi, numbers, coordinates)
    assert contacts.GetNumBonds() == molecule.GetNumBonds() + 1  # the bridgehead contact
    assert _no_stereo(Chem.MolToInchi(molecule)) == _no_stereo(inchi)


@pytest.mark.parametrize(("smiles", "label"), [("C[C@H](O)CC", "S"), ("C[C@@H](O)CC", "R")])
def test_stereochemistry_follows_the_geometry(smiles, label):
    inchi, numbers, coordinates = _record(smiles)
    molecule = _build(_no_stereo(inchi), numbers, coordinates)  # the identifier states none
    centre = next(a for a in molecule.GetAtoms() if a.HasProp("_CIPCode"))
    assert centre.GetProp("_CIPCode") == label


def test_the_identifier_molecule_where_no_bond_orders_fit():
    """Cyclotrisilene as RDKit reads InChI=1S/H4Si3: no Lewis bond orders are perceived."""
    inchi = "InChI=1S/H4Si3/c1-2-3-1/h1-2H2"
    reference = Chem.AddHs(Chem.MolFromInchi(inchi, sanitize=False), addCoords=False)
    reference.UpdatePropertyCache(strict=False)
    parameters = AllChem.ETKDGv3()
    parameters.randomSeed = 7
    assert AllChem.EmbedMolecule(reference, parameters) == 0
    order = list(range(reference.GetNumAtoms()))
    random.Random(2).shuffle(order)
    reference = Chem.RenumberAtoms(reference, order)
    numbers = np.array([a.GetAtomicNum() for a in reference.GetAtoms()])
    coordinates = reference.GetConformer().GetPositions()
    molecule = _build(inchi, numbers, coordinates)
    assert molecule.GetProp(MOLECULE_ROUTE_PROP) == ROUTE_IDENTIFIER
    assert [a.GetAtomicNum() for a in molecule.GetAtoms()] == numbers.tolist()
    assert np.array_equal(molecule.GetConformer().GetPositions(), coordinates)
    assert _bonded_in_geometry(molecule)


def test_a_geometry_that_is_not_the_identifier_molecule_is_refused():
    inchi, numbers, coordinates = _record("CCO", shuffle=False)
    apart = coordinates.copy()
    oxygen = int(np.flatnonzero(numbers == 8)[0])
    apart[oxygen] += 10.0  # the C–O bond broken: a dissociated geometry
    with pytest.raises(RDKitConversionError) as refused:
        _build(inchi, numbers, apart)
    assert refused.value.reason == REFUSED_SKELETON


def test_a_hydrogen_that_touches_no_atom_is_refused():
    inchi, numbers, coordinates = _record("CCO", shuffle=False)
    apart = coordinates.copy()
    apart[int(np.flatnonzero(numbers == 1)[0])] += 5.0
    with pytest.raises(RDKitConversionError) as refused:
        _build(inchi, numbers, apart)
    assert refused.value.reason == REFUSED_HYDROGEN


def test_the_creation_record_states_the_record_atom_order():
    from milia_pipeline.molecules.featurization_record import (
        ATOM_ORDER_RECORD,
        molecule_construction_record,
        molecule_creation_record,
    )

    assert molecule_creation_record("DFT")["atom_order"] == ATOM_ORDER_RECORD
    assert molecule_construction_record("QM9") == {
        "format": 1,
        "strategy": "identifier_coordinate_based",
        "atom_order": ATOM_ORDER_RECORD,
    }


STRUCTURE_READY = {
    "explicit_hydrogens": True,
    "qm_input_features": [],
    "qm_input_sources": {},
    "input_transforms": None,
    "structural_features_config": None,
    "input_filters": {"max_atoms": None, "min_atoms": None, "heavy_atom_filter": None},
}


def _creation(strategy, **extra):
    return {"dataset_type": "X", "strategy": strategy, "charges": [0], "featurization": {}, **extra}


def test_a_model_trained_before_record_order_is_refused_structures():
    from milia_pipeline.models.input_contract import STRUCTURE, input_contract

    old = {**STRUCTURE_READY, "molecule_creation": _creation("identifier_coordinate_based")}
    reason = input_contract(old, requires_positions=False).refused[STRUCTURE]
    assert "built before MILIA kept each QM record's atom order" in reason
    assert reason.endswith("re-process the dataset and retrain")

    new = {
        **STRUCTURE_READY,
        "molecule_creation": _creation("identifier_coordinate_based", atom_order="record"),
    }
    assert input_contract(new, requires_positions=False).accepts(STRUCTURE)
    # coordinate_based molecules were always built in record order
    coordinates = {**STRUCTURE_READY, "molecule_creation": _creation("coordinate_based")}
    assert input_contract(coordinates, requires_positions=False).accepts(STRUCTURE)


def test_the_graph_keeps_the_record_order_for_nodes_positions_and_per_atom_values():
    """DFT entry, atoms in a file order: z, pos, a per-atom record value appended to x and the bond
    lengths of the record coordinates all belong to the same atoms."""
    import torch

    from milia_pipeline.config.config_containers import (
        DatasetConfig,
        FilterConfig,
        ProcessingConfig,
    )
    from milia_pipeline.datasets import registry
    from milia_pipeline.molecules.molecule_converter_core import MoleculeDataConverter

    inchi, numbers, coordinates = _record("CC(N)=O", seed=5)
    vesp = np.arange(len(numbers), dtype=np.float64) + 0.5  # record atom i carries i + 0.5
    entry = {
        "inchi": inchi,
        "atoms": numbers,
        "coordinates": coordinates,
        "Vesp": vesp,
        "Etot": -1.0,
    }
    configs = (
        DatasetConfig(dataset_type="DFT"),
        FilterConfig(),
        ProcessingConfig(scalar_graph_targets=[], node_features=["Vesp"]),
    )
    handler = registry.get("DFT").create_handler(*configs, LOGGER)
    converter = MoleculeDataConverter(
        dataset_handler=handler,
        dataset_config=configs[0],
        filter_config=configs[1],
        processing_config=configs[2],
        structural_features_config={"atom": ["degree"], "bond": ["bond_length"]},
    )
    mol_data = {
        "identifier": inchi,
        "id_type": "inchi",
        "coordinates": coordinates,
        "atomic_numbers": numbers,
    }
    graph = converter._create_base_pyg_data(0, mol_data, entry)
    graph = converter._add_structural_features_enhanced(graph, 0, inchi, entry)
    converter._add_node_properties(graph, entry, 0, inchi)

    assert graph.z.tolist() == numbers.tolist()
    assert torch.equal(graph.pos, torch.tensor(coordinates, dtype=torch.float))
    assert graph.x[:, -1].tolist() == vesp.tolist()
    source, target = graph.edge_index
    lengths = (graph.pos[source] - graph.pos[target]).norm(dim=1)
    assert torch.allclose(graph.edge_attr[:, -1], lengths, atol=1e-4)
    assert float(lengths.max()) < 1.6  # every bond joins bonded atoms of the geometry
    assert graph.molecule_route == ROUTE_SKELETON


def test_a_model_trained_before_record_order_is_refused_dataset_inputs():
    """The dataset is rebuilt in record order on load: unlike the old model's training graphs."""
    from milia_pipeline.models.input_contract import DATASET, input_contract

    old = {**STRUCTURE_READY, "molecule_creation": _creation("identifier_coordinate_based")}
    reason = input_contract(old, requires_positions=False).refused[DATASET]
    assert "built before MILIA kept each QM record's atom order" in reason
    assert reason.endswith("re-process the dataset and retrain")
    new = {
        **STRUCTURE_READY,
        "molecule_creation": _creation("identifier_coordinate_based", atom_order="record"),
    }
    assert input_contract(new, requires_positions=False).accepts(DATASET)
    coordinates = {**STRUCTURE_READY, "molecule_creation": _creation("coordinate_based")}
    assert input_contract(coordinates, requires_positions=False).accepts(DATASET)


def _predictor(data_info):
    import torch
    from torch import nn

    from milia_pipeline.models.post_training.inference.predictor import Predictor

    return Predictor(
        model=nn.Identity(),
        working_root_dir=".",
        device=torch.device("cpu"),
        model_info={"data_info": data_info},
    )


@pytest.mark.parametrize(
    ("dataset_type", "refused"),
    [("DFT", True), ("QM9", True), ("ANI1x", False), (None, False)],
)
def test_a_checkpoint_without_its_creation_record_is_judged_by_the_dataset(dataset_type, refused):
    """Written before MILIA recorded molecule_creation, so also before the record order."""
    from milia_pipeline.exceptions import ConfigurationError

    predictor = _predictor({**STRUCTURE_READY, "molecule_creation": None})
    if refused:
        with pytest.raises(ConfigurationError, match="does not accept dataset inputs: its mol"):
            predictor.require_dataset(dataset_type)
    else:
        predictor.require_dataset(dataset_type)


def test_a_processed_file_states_whether_its_molecules_are_built_in_record_order(tmp_path):
    import json

    from milia_pipeline.datasets.milia_dataset import miliaDataset
    from milia_pipeline.molecules.featurization_record import molecule_construction_record

    processed = tmp_path / "DFT_all.pt"
    assert "built before MILIA kept" in miliaDataset.stale_molecule_construction(processed, "DFT")
    assert miliaDataset.stale_molecule_construction(processed, "ANI1x") is None
    miliaDataset.molecule_construction_path(processed).write_text(
        json.dumps(molecule_construction_record("DFT"))
    )
    assert miliaDataset.stale_molecule_construction(processed, "DFT") is None


class _Predicted(Exception):
    """Raised by the patched predictor once every input check has passed."""


@pytest.mark.parametrize(
    ("record_file", "atom_order", "refusal"),
    [
        (False, "record", "Re-run processing to rebuild it"),
        (True, None, "does not accept dataset inputs"),
        (True, "record", None),
    ],
)
def test_predict_mode_checks_a_processed_file_and_the_model_construction(
    tmp_path, caplog, record_file, atom_order, refusal
):
    """milia --predict --test-path <processed .pt>: the file's molecules and the model's training
    molecules are both built in record order, or the prediction is refused before any is made."""
    import argparse
    import json
    from unittest.mock import patch

    import torch
    from torch_geometric.data import Data, InMemoryDataset

    import main
    from milia_pipeline.datasets.milia_dataset import miliaDataset
    from milia_pipeline.datasets.processed_io import save_processed
    from milia_pipeline.models.post_training.inference.predictor import Predictor
    from milia_pipeline.molecules.featurization_record import molecule_construction_record

    graphs = [
        Data(
            x=torch.ones(2, 3),
            z=torch.tensor([6, 8]),
            pos=torch.zeros(2, 3),
            edge_index=torch.empty(2, 0, dtype=torch.long),
            dataset_type="DFT",
        )
        for _ in range(2)
    ]
    processed = tmp_path / "DFT_all.pt"
    save_processed(*InMemoryDataset.collate(graphs), processed)
    if record_file:
        miliaDataset.molecule_construction_path(processed).write_text(
            json.dumps(molecule_construction_record("DFT"))
        )
    checkpoint = tmp_path / "model.pt"
    checkpoint.write_bytes(b"")
    creation = _creation("identifier_coordinate_based", dataset_type="DFT")
    if atom_order:
        creation["atom_order"] = atom_order
    predictor = _predictor({**STRUCTURE_READY, "molecule_creation": creation})

    def predicted(*_args, **_kwargs):
        raise _Predicted("every input check passed")

    args = argparse.Namespace(
        model_path=str(checkpoint), test_path=str(processed), preds_path=str(tmp_path / "p.csv")
    )
    config = {"global_paths": {"working_root_dir": str(tmp_path)}}
    with (
        patch("milia_pipeline.models.reference_outputs.check_reference_outputs"),
        patch.object(Predictor, "from_checkpoint", return_value=predictor),
        patch.object(Predictor, "predict_batch", predicted),
        caplog.at_level(logging.ERROR),
    ):
        assert main.handle_predict_mode(args, logging.getLogger("test"), config) == 1
    errors = " ".join(record.getMessage() for record in caplog.records)
    if refusal is None:
        assert "every input check passed" in errors
    else:
        assert refusal in errors
        assert "every input check passed" not in errors


def test_predict_mode_refuses_an_old_model_before_a_dataset_directory_is_loaded(tmp_path, caplog):
    """A stale processed file would be rebuilt on load: the model is refused first."""
    import argparse
    from types import SimpleNamespace
    from unittest.mock import patch

    import main
    from milia_pipeline.models.post_training.inference.predictor import Predictor

    directory = tmp_path / "DFT"
    directory.mkdir()
    checkpoint = tmp_path / "model.pt"
    checkpoint.write_bytes(b"")
    old = {**STRUCTURE_READY, "molecule_creation": _creation("identifier_coordinate_based")}
    args = argparse.Namespace(
        model_path=str(checkpoint), test_path=str(directory), preds_path=str(tmp_path / "p.csv")
    )
    config = {"global_paths": {"working_root_dir": str(tmp_path)}}
    with (
        patch("milia_pipeline.models.reference_outputs.check_reference_outputs"),
        patch.object(Predictor, "from_checkpoint", return_value=_predictor(old)),
        patch(
            "milia_pipeline.config.config_containers.create_dataset_config_from_global",
            return_value=SimpleNamespace(dataset_type="DFT"),
        ),
        patch("milia_pipeline.datasets.miliaDataset") as dataset,
        caplog.at_level(logging.ERROR),
    ):
        assert main.handle_predict_mode(args, logging.getLogger("test"), config) == 1
    assert "does not accept dataset inputs" in caplog.text
    dataset.assert_not_called()
