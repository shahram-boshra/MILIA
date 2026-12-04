"""An SDF/MOL file is the complete molecule: it is read only as a structure.

``milia --predict`` reads an SDF/MOL file through the structure path (every atom, hydrogens
included, with its coordinates, built as the training dataset built its molecules); a model that
does not accept structures refuses the file with what to do instead. ``SDFConverter`` and
``convert_sdf_to_pyg_list``, which read the file without its hydrogens and featurize the molecule
from its SMILES, are deprecated until 2.0.0; a graph rebuilt from an identifier keeps no positions
of its source record, which describe other atoms in another order (PyG ``Data.pos``: one row per
node).
"""

from __future__ import annotations

import argparse
import logging
from unittest.mock import Mock

import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

from milia_pipeline.models.factory.model_factory import ModelFactory
from milia_pipeline.models.post_training import convert_sdf_to_pyg_list, convert_to_pyg
from milia_pipeline.models.post_training.checkpoint.checkpoint_manager import CheckpointManager

CONFIG = {"atom": ["degree", "is_aromatic"], "bond": ["bond_type"]}
DEPRECATED = r"SDFConverter .* is deprecated and will be removed in MILIA 2\.0\.0.*read_sdf"


def _sdf(path, smiles="OCC"):
    """A 3D record with every hydrogen, atoms in the SMILES' order (O first)."""
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    AllChem.EmbedMolecule(mol, randomSeed=1)
    writer = Chem.SDWriter(str(path))
    writer.write(mol)
    writer.close()
    return path


@pytest.mark.parametrize("hydrogens", [False, True])
def test_a_graph_rebuilt_from_its_identifier_keeps_no_source_positions(tmp_path, hydrogens):
    sdf = _sdf(tmp_path / "ethanol.sdf")
    with pytest.warns(DeprecationWarning, match=DEPRECATED):
        (graph,) = convert_sdf_to_pyg_list(
            sdf, structural_features_config=CONFIG, add_hydrogens=hydrogens
        )
    # The nodes follow the SMILES (C, C, O, then hydrogens); the file lists O first
    assert graph.z.tolist()[:3] == [6, 6, 8]
    assert graph.x.size(0) == (9 if hydrogens else 3)
    assert graph.pos is None


def test_the_sdf_converter_warns_where_it_converts(tmp_path):
    sdf = _sdf(tmp_path / "ethanol.sdf")
    with pytest.warns(DeprecationWarning, match=DEPRECATED):
        graph = convert_to_pyg(str(sdf), format="sdf")
    assert graph.x.size(0) == 3  # its output is kept until removal: heavy atoms


def test_detecting_formats_does_not_warn(recwarn):
    convert_to_pyg("CCO")  # auto-detection instantiates every converter, SDFConverter included
    assert not [w for w in recwarn if "SDFConverter" in str(w.message)]


def _identifier_only_checkpoint(root):
    """A checkpoint that records identifier featurization but not how its molecules were built
    (written before MILIA recorded molecule_creation): it accepts SMILES, not structures."""
    in_channels = convert_to_pyg("CCO", format="smiles").x.shape[1]
    model, info = ModelFactory().create_model_with_info(
        name="GCN",
        hyperparameters={
            "in_channels": in_channels,
            "hidden_channels": 8,
            "out_channels": 1,
            "num_layers": 2,
        },
        task_type="graph_regression",
    )
    return CheckpointManager(working_root_dir=root).save(
        root / "checkpoints" / "best.pt",
        model,
        epoch=1,
        hyper_parameters={
            "model_name": "GCN",
            "task_type": "graph_regression",
            "hyperparameters": info["hyperparameters_values"],
            "model_info": info,
        },
        data_info={
            "input_transforms": None,
            "explicit_hydrogens": False,
            "qm_input_features": [],
            "input_filters": {"max_atoms": None, "min_atoms": None, "heavy_atom_filter": None},
        },
    )


def test_predict_refuses_an_sdf_for_a_model_without_structure_inputs(tmp_path):
    import main

    checkpoint = _identifier_only_checkpoint(tmp_path)
    sdf = _sdf(tmp_path / "ethanol.sdf")
    predictions = tmp_path / "predictions.csv"
    args = argparse.Namespace(
        model_path=str(checkpoint), test_path=str(sdf), preds_path=str(predictions)
    )
    logger = Mock(spec=logging.Logger)

    code = main.handle_predict_mode(
        args, logger, {"global_paths": {"working_root_dir": str(tmp_path)}}
    )

    assert code == 1
    errors = " ".join(str(call.args[0]) for call in logger.error.call_args_list)
    assert "an SDF/MOL file is read as structures (every atom and its coordinates)" in errors
    assert "give its molecules as SMILES in a CSV file" in errors
    assert not predictions.exists()
