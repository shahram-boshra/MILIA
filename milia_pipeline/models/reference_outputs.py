"""Reference outputs: what a trained model computes on its own recorded inputs, checked where it loads.

A model's inputs are computed by libraries (RDKit perceives rings, aromaticity and charges and
generates conformers; PyTorch and PyG compute the network). A later version can compute them
differently (RDKit 2025.3.6 → 2026.9.2 moved 63% of generated bond lengths), and a model trained
in one environment and loaded in another would then predict from inputs it was never validated on.
Version strings cannot say whether that happened, so the behaviour is checked:

* at the end of training, the best checkpoint predicts its recorded raw inputs (``run_info``'s
  ``input_example`` SMILES and ``structure_example`` structures, for the input kinds its contract
  accepts) through the inference path, on CPU, and the outputs are stored in the checkpoint under
  ``reference_outputs`` with the library versions (:func:`record_reference_outputs`);
* wherever the model is loaded to predict (packaging, serving, the MLflow model, ``--predict``),
  :func:`check_reference_outputs` predicts them again and compares: a mismatch raises
  :class:`~milia_pipeline.exceptions.ReferenceOutputsError`; a match under other library versions
  logs one warning naming them; a checkpoint written before references were recorded warns when
  its versions differ and is otherwise used as before.

Format 2 (F81c) adds, for a checkpoint with an applicability domain, each example molecule's domain score
(``domain_scores``, or ``domain_reason`` when its representation could not be taken), compared with the
same tolerances. p-values and flags are not compared: they are step functions of the score, so a score
within tolerance can cross a calibration score and flip a flag. A format-1 record on a checkpoint with a
domain is checked on its outputs, with a warning that its domain scores are not verified.

The comparison is on the model's own outputs (:meth:`Predictor.model_outputs`: before unscaling,
standardized under target scaling), on CPU, with the packaging tolerance: PyTorch results are not
bitwise identical "across PyTorch releases, individual commits, or different platforms" (PyTorch
reproducibility notes), and a relative tolerance in target units would admit large absolute
changes for large targets (total energies).

Practice followed: Google Cloud, "Unit-test the exported model-serving interfaces against raw inputs
and against expected outputs"; the ML Test Score ("Dependency changes result in notification",
"Training and serving features compute the same values", "Model quality is validated before
attempting to serve it"); TFX InfraValidator ("If InfraValidator fails, the model will not be
pushed"); scikit-learn and MLflow warn when only the versions differ.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch

from milia_pipeline.exceptions import ReferenceOutputsError
from milia_pipeline.models.checkpoint_io import load_checkpoint_file, record_in_checkpoint
from milia_pipeline.models.input_contract import IDENTIFIER, STRUCTURE
from milia_pipeline.models.training.run_info import library_versions

logger = logging.getLogger(__name__)

__all__ = [
    "REFERENCE_ATOL",
    "REFERENCE_OUTPUTS_FORMAT",
    "REFERENCE_OUTPUTS_KEY",
    "REFERENCE_RTOL",
    "check_reference_outputs",
    "compute_reference_outputs",
    "describe_differences",
    "record_reference_outputs",
    "version_differences",
]

REFERENCE_OUTPUTS_KEY = "reference_outputs"
REFERENCE_OUTPUTS_FORMAT = 2  # 2: domain_scores / domain_reason (applicability domain)
REFERENCE_RTOL = 1e-4  # the packaging tolerance (deployment/package.py, onnx_export.py)
REFERENCE_ATOL = 1e-5
_KINDS = (IDENTIFIER, STRUCTURE)


def version_differences(
    recorded: Mapping[str, Any] | None, running: Mapping[str, Any] | None = None
) -> dict[str, tuple[Any, Any]]:
    """``{library: (recorded, running)}`` for every library whose recorded version differs.

    Only libraries the record names are compared (an older record lists fewer); ``running``
    defaults to this environment's :func:`library_versions`.
    """
    if not recorded:
        return {}
    running = library_versions() if running is None else running
    return {
        name: (version, running.get(name))
        for name, version in sorted(recorded.items())
        if running.get(name) != version
    }


def describe_differences(differences: Mapping[str, tuple[Any, Any]]) -> str:
    """``"rdkit 2025.3.6 → 2026.9.2, torch 2.12.1 → 2.13.0"`` (``"none"`` when empty)."""
    return ", ".join(f"{name} {old} → {new}" for name, (old, new) in differences.items()) or "none"


def _graphs(predictor: Any, kind: str, inputs: Sequence[Any]) -> list[Any]:
    """The inputs built and checked as a request's would be (``prepare_inputs`` /
    ``prepare_structures``)."""
    if kind == IDENTIFIER:
        from milia_pipeline.models.post_training import convert_to_pyg

        config = predictor.structural_features_config
        return predictor.prepare_inputs(
            [
                convert_to_pyg(
                    smiles,
                    format="smiles",
                    structural_features_config=config,
                    **predictor.featurization_kwargs,
                )
                for smiles in inputs
            ]
        )
    from milia_pipeline.molecules.structure_inputs import StructureInput

    return predictor.prepare_structures([StructureInput.from_dict(s) for s in inputs])


def _cpu_predictor(checkpoint_path: Path, working_root_dir: Path) -> Any:
    from milia_pipeline.models.post_training.inference.predictor import Predictor

    return Predictor.from_checkpoint(
        checkpoint_path=checkpoint_path,
        working_root_dir=working_root_dir,
        device=torch.device("cpu"),
    )


def compute_reference_outputs(
    checkpoint_path: str | Path, working_root_dir: str | Path
) -> dict[str, Any] | None:
    """The checkpoint's outputs on its recorded examples, for each input kind it accepts.

    Returns:
        ``{"format", "versions", "identifier": {"inputs", "outputs"}, "structure": {...}}`` with
        the kinds that have examples (a kind whose examples cannot be built is left out with an
        error naming why), or ``None`` when no kind has any (a model taking its QM inputs from
        its dataset).
    """
    path = Path(checkpoint_path)
    run_info = load_checkpoint_file(path, map_location="cpu").get("run_info") or {}
    examples = {
        IDENTIFIER: list(run_info.get("input_example") or []),
        STRUCTURE: list(run_info.get("structure_example") or []),
    }
    predictor = _cpu_predictor(path, Path(working_root_dir))
    record: dict[str, Any] = {
        "format": REFERENCE_OUTPUTS_FORMAT,
        "versions": library_versions(),
    }
    for kind in _KINDS:
        if not examples[kind] or not predictor.input_contract.accepts(kind):
            continue
        try:
            outputs, domain = predictor.model_outputs(
                _graphs(predictor, kind, examples[kind]), domain=True
            )
        except Exception as exc:
            logger.error(f"No {kind} reference outputs for {path}: its examples fail: {exc}")
            continue
        record[kind] = {"inputs": examples[kind], "outputs": outputs.tolist()}
        if predictor.scores_domain:
            record[kind].update(_domain_reference(domain))
    return record if any(kind in record for kind in _KINDS) else None


def _domain_reference(domain: Any) -> dict[str, Any]:
    """``domain_scores`` when every example molecule was scored, else ``domain_reason``."""
    if domain.available and all(score is not None for score in domain.scores or []):
        return {"domain_scores": list(domain.scores)}
    reasons = [reason for reason in domain.reasons or [] if reason] or [domain.reason]
    return {"domain_reason": "; ".join(dict.fromkeys(str(r) for r in reasons))}


def _check_domain(reference: Mapping[str, Any], domain: Any) -> None:
    """Compare a kind's recorded domain scores with ``domain`` (same tolerances as the outputs).

    Raises:
        AssertionError: Scores differ, or a score could not be taken on either side.
    """
    if "domain_reason" in reference:
        raise AssertionError(
            f"the training run could not take the domain scores: {reference['domain_reason']}"
        )
    recorded = _domain_reference(domain)
    if "domain_reason" in recorded:
        raise AssertionError(f"domain scores cannot be taken: {recorded['domain_reason']}")
    torch.testing.assert_close(
        torch.tensor(recorded["domain_scores"], dtype=torch.float64),
        torch.tensor(reference["domain_scores"], dtype=torch.float64),
        rtol=REFERENCE_RTOL,
        atol=REFERENCE_ATOL,
    )


def record_reference_outputs(checkpoint_path: str | Path, working_root_dir: str | Path) -> bool:
    """Store :func:`compute_reference_outputs` in the checkpoint (atomic rewrite).

    Returns:
        ``True`` when references were stored; ``False`` when the model has no examples it accepts
        or they could not be computed (logged): the checkpoint is then loaded as before.
    """
    path = Path(checkpoint_path)
    try:
        record = compute_reference_outputs(path, working_root_dir)
    except Exception as exc:
        logger.error(f"Could not compute reference outputs for {path}: {exc}")
        return False
    if record is None:
        logger.info(f"No reference outputs for {path}: it accepts no recorded example")
        return False
    counts = ", ".join(f"{len(record[k]['inputs'])} {k}" for k in _KINDS if k in record)
    logger.info(f"Reference outputs of {path} on its examples ({counts}) recorded")
    return record_in_checkpoint(path, REFERENCE_OUTPUTS_KEY, record)


def check_reference_outputs(
    checkpoint_path: str | Path,
    working_root_dir: str | Path,
    *,
    label: str,
    recorded_versions: Mapping[str, Any] | None = None,
) -> None:
    """Predict the checkpoint's reference inputs again and compare with its reference outputs.

    Args:
        checkpoint_path: The checkpoint about to be used (a package's ``model.pt`` included).
        working_root_dir: Passed to ``Predictor.from_checkpoint``.
        label: How messages name the model (``"Checkpoint …"``, ``"The package in …"``).
        recorded_versions: The training run's versions when the checkpoint records no
            references (a package's ``lineage.versions``); default its ``run_info.versions``.

    Raises:
        ReferenceOutputsError: An output differs beyond ``REFERENCE_RTOL``/``REFERENCE_ATOL``,
            or a reference input no longer builds; the message names the library versions that
            differ and the remedies.
    """
    path = Path(checkpoint_path)
    checkpoint = load_checkpoint_file(path, map_location="cpu")
    record = checkpoint.get(REFERENCE_OUTPUTS_KEY)
    if not record:
        versions = recorded_versions or (checkpoint.get("run_info") or {}).get("versions")
        differences = version_differences(versions)
        if differences:
            logger.warning(
                f"{label} records no reference outputs (written before MILIA recorded them) and "
                f"was trained with other library versions ({describe_differences(differences)}): "
                "its predictions in this environment are not verified. Retrain it here, or use "
                "its training environment."
            )
        return
    predictor = _cpu_predictor(path, Path(working_root_dir))
    mismatches = []
    unverified: list[str] = []
    for kind in _KINDS:
        reference = record.get(kind)
        # A kind the contract no longer accepts is refused with its own reason wherever it is
        # requested (models/input_contract.py); the references cover the kinds that are served
        if not reference or not predictor.input_contract.accepts(kind):
            continue
        try:
            actual, domain = predictor.model_outputs(
                _graphs(predictor, kind, reference["inputs"]), domain=True
            )
            expected = torch.tensor(reference["outputs"], dtype=actual.dtype)
            torch.testing.assert_close(actual, expected, rtol=REFERENCE_RTOL, atol=REFERENCE_ATOL)
            if "domain_scores" in reference or "domain_reason" in reference:
                _check_domain(reference, domain)
            elif predictor.scores_domain:
                unverified.append(kind)
        except Exception as exc:
            first = str(exc).strip().splitlines()[0] if str(exc).strip() else type(exc).__name__
            mismatches.append(f"{kind} examples ({len(reference['inputs'])}): {first}")
    if unverified:
        logger.warning(
            f"{label} records reference outputs without domain scores (format "
            f"{record.get('format')}, written before MILIA recorded them) but has an "
            f"applicability domain: its {', '.join(unverified)} domain scores are not verified. "
            "Retrain it to record them."
        )
    differences = version_differences(record.get("versions"))
    recorded_milia = (record.get("versions") or {}).get("milia-py")
    if mismatches:
        raise ReferenceOutputsError(
            f"{label} does not reproduce the outputs its training run recorded on its own inputs "
            f"(rtol {REFERENCE_RTOL}, atol {REFERENCE_ATOL}): {'; '.join(mismatches)}. Library "
            f"versions that differ from training: {describe_differences(differences)}. Use the "
            f"training environment (MILIA {recorded_milia}) or retrain the model in this one."
        )
    if differences:
        logger.warning(
            f"{label} reproduces its reference outputs under other library versions than its "
            f"training run: {describe_differences(differences)}"
        )
    else:
        logger.info(f"{label} reproduces its reference outputs")
