"""Reference outputs: a model's recorded outputs on its own inputs, checked wherever it loads.

An untrained GCN's checkpoint is written by ``CheckpointManager.save`` with the records MILIA's
trainer writes (``run_info`` with its input example and library versions, ``data_info``,
``target_scaler``), so recording, packaging, serving and checking run on a real model.
"""

from __future__ import annotations

import json
import logging

import pytest
import torch

from milia_pipeline.exceptions import DeploymentError, ReferenceOutputsError
from milia_pipeline.models.checkpoint_io import load_checkpoint_file, record_in_checkpoint
from milia_pipeline.models.deployment.package import PACKAGE_MANIFEST, package_checkpoint
from milia_pipeline.models.deployment.serving import PackagedPredictor
from milia_pipeline.models.factory.model_factory import ModelFactory
from milia_pipeline.models.post_training import convert_to_pyg
from milia_pipeline.models.post_training.checkpoint.checkpoint_manager import CheckpointManager
from milia_pipeline.models.post_training.inference.predictor import Predictor
from milia_pipeline.models.reference_outputs import (
    REFERENCE_OUTPUTS_KEY,
    check_reference_outputs,
    describe_differences,
    record_reference_outputs,
    version_differences,
)
from milia_pipeline.models.training.run_info import library_versions

EXAMPLE = ["CCO", "c1ccccc1"]
# Large-magnitude targets: total energies of hundreds of hartree
SCALER = {"method": "standard", "n": 10, "mean": [-400.0, 0.3], "std": [10.0, 0.05]}
DATA_INFO = {
    "input_transforms": None,
    "explicit_hydrogens": False,
    "qm_input_features": [],
    "input_filters": {"max_atoms": None, "min_atoms": None, "heavy_atom_filter": None},
}


def _checkpoint(root, versions=None):
    torch.manual_seed(0)
    in_channels = convert_to_pyg("CCO", format="smiles").x.shape[1]
    model, info = ModelFactory().create_model_with_info(
        name="GCN",
        hyperparameters={
            "in_channels": in_channels,
            "hidden_channels": 8,
            "out_channels": 2,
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
        run_info={
            "run_info_version": 1,
            "targets": {"names": ["Etot", "gap"], "count": 2},
            "versions": library_versions() if versions is None else versions,
            "input_example": EXAMPLE,
        },
        data_info=DATA_INFO,
        target_scaler=SCALER,
    )


def _shift_references(path, delta):
    checkpoint = load_checkpoint_file(path, map_location="cpu")
    record = checkpoint[REFERENCE_OUTPUTS_KEY]
    record["identifier"]["outputs"] = [
        [value + delta for value in row] for row in record["identifier"]["outputs"]
    ]
    torch.save(checkpoint, path)


def _set_recorded_versions(path, **versions):
    checkpoint = load_checkpoint_file(path, map_location="cpu")
    checkpoint[REFERENCE_OUTPUTS_KEY]["versions"].update(versions)
    torch.save(checkpoint, path)


@pytest.fixture
def recorded(tmp_path):
    path = _checkpoint(tmp_path)
    assert record_reference_outputs(path, path.parent)
    return path


def test_version_differences_compare_only_the_recorded_libraries():
    running = {"python": "3.12.1", "rdkit": "2026.9.2", "torch": "2.12.1"}
    assert version_differences({"rdkit": "2025.3.6", "torch": "2.12.1"}, running) == {
        "rdkit": ("2025.3.6", "2026.9.2")
    }
    assert version_differences(None, running) == {}
    assert describe_differences({"rdkit": ("2025.3.6", "2026.9.2")}) == "rdkit 2025.3.6 → 2026.9.2"
    assert describe_differences({}) == "none"


def test_the_record_holds_the_model_outputs_before_unscaling(recorded):
    record = load_checkpoint_file(recorded, map_location="cpu")[REFERENCE_OUTPUTS_KEY]
    assert record["format"] == 1
    assert record["versions"] == library_versions()
    assert record["identifier"]["inputs"] == EXAMPLE
    assert "structure" not in record  # no structure example recorded

    predictor = Predictor.from_checkpoint(recorded, recorded.parent, device=torch.device("cpu"))
    graphs = predictor.prepare_inputs([convert_to_pyg(s, format="smiles") for s in EXAMPLE])
    outputs = torch.tensor(record["identifier"]["outputs"])
    torch.testing.assert_close(outputs, predictor.model_outputs(graphs))
    # what a request receives is unscaled: hundreds of hartree, not the stored values
    unscaled = torch.as_tensor(predictor.predict_batch(graphs, return_numpy=True))
    torch.testing.assert_close(
        unscaled, outputs * torch.tensor([10.0, 0.05]) + torch.tensor([-400.0, 0.3])
    )


def test_a_checkpoint_reproduces_its_references_in_its_own_environment(recorded, caplog):
    with caplog.at_level(logging.INFO, logger="milia_pipeline.models.reference_outputs"):
        check_reference_outputs(recorded, recorded.parent, label="Checkpoint best.pt")
    assert "Checkpoint best.pt reproduces its reference outputs" in caplog.text


def test_a_changed_output_is_refused_with_the_versions_and_remedies(recorded):
    _shift_references(recorded, 1e-3)  # 0.01 Ha after unscaling: within rtol 1e-4 of -400 Ha
    _set_recorded_versions(recorded, rdkit="2025.3.6-trained")
    with pytest.raises(ReferenceOutputsError) as raised:
        check_reference_outputs(recorded, recorded.parent, label="Checkpoint best.pt")
    message = str(raised.value)
    assert "does not reproduce the outputs its training run recorded" in message
    assert "identifier examples (2)" in message
    assert "rdkit 2025.3.6-trained → " in message
    assert "Use the training environment (MILIA" in message and "retrain" in message


def test_the_same_outputs_under_other_versions_warn_and_name_them(recorded, caplog):
    _set_recorded_versions(recorded, rdkit="2025.3.6-trained")
    with caplog.at_level(logging.WARNING, logger="milia_pipeline.models.reference_outputs"):
        check_reference_outputs(recorded, recorded.parent, label="Checkpoint best.pt")
    assert "reproduces its reference outputs under other library versions" in caplog.text
    assert "rdkit 2025.3.6-trained → " in caplog.text


def test_a_checkpoint_without_references_warns_only_when_versions_differ(tmp_path, caplog):
    same = _checkpoint(tmp_path / "same")
    other = _checkpoint(tmp_path / "other", versions={**library_versions(), "rdkit": "2024.9.6"})

    def warnings():
        return [
            r.getMessage()
            for r in caplog.records
            if r.name == "milia_pipeline.models.reference_outputs" and r.levelno >= logging.WARNING
        ]

    with caplog.at_level(logging.WARNING, logger="milia_pipeline.models.reference_outputs"):
        check_reference_outputs(same, same.parent, label="Checkpoint same")
        assert warnings() == []
        check_reference_outputs(other, other.parent, label="Checkpoint other")
    (warning,) = warnings()
    assert "Checkpoint other records no reference outputs" in warning
    assert "rdkit 2024.9.6 → " in warning


def test_packaging_copies_the_references_and_refuses_a_package_that_differs(recorded, tmp_path):
    package = package_checkpoint(recorded, tmp_path / "package")
    manifest = json.loads((package / PACKAGE_MANIFEST).read_text())
    stored = load_checkpoint_file(recorded, map_location="cpu")[REFERENCE_OUTPUTS_KEY]
    assert manifest["reference_outputs"] == stored
    assert (
        load_checkpoint_file(package / "model.pt", map_location="cpu")[REFERENCE_OUTPUTS_KEY]
        == stored
    )
    assert (
        "- Reference outputs: the training run's outputs on its examples (2 identifier)"
        in (package / "MODEL_CARD.md").read_text()
    )

    _shift_references(recorded, 1.0)
    with pytest.raises(DeploymentError, match="does not reproduce the outputs its training run"):
        package_checkpoint(recorded, tmp_path / "refused")
    assert not (tmp_path / "refused" / PACKAGE_MANIFEST).exists()


def test_serving_refuses_a_package_that_does_not_reproduce_its_references(recorded, tmp_path):
    package = package_checkpoint(recorded, tmp_path / "package")
    assert PackagedPredictor.from_package(package).predictor is not None

    _shift_references(package / "model.pt", 1.0)
    manifest = json.loads((package / PACKAGE_MANIFEST).read_text())
    from milia_pipeline.models.deployment.package import _sha256

    manifest["sha256"] = _sha256(package / "model.pt")
    (package / PACKAGE_MANIFEST).write_text(json.dumps(manifest))
    with pytest.raises(DeploymentError, match=r"Cannot serve .*does not reproduce the outputs"):
        PackagedPredictor.from_package(package)


def test_record_in_checkpoint_keeps_the_original_when_it_cannot_write(tmp_path):
    path = tmp_path / "best.pt"
    torch.save({"model_state_dict": {}}, path)
    before = path.read_bytes()
    assert record_in_checkpoint(path, "key", lambda: None) is False  # not serializable
    assert path.read_bytes() == before
    assert not (tmp_path / ".best.pt.tmp").exists()
    assert record_in_checkpoint(path, "key", {"a": 1}) is True
    assert load_checkpoint_file(path, map_location="cpu")["key"] == {"a": 1}
