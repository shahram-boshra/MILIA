"""Which inputs a trained model accepts, derived from what its checkpoint records.

A model is served only the inputs that reproduce its training graphs. Three kinds:

* ``identifier``: a molecule given by its molecular graph alone (SMILES, InChI, or a structure
  file whose coordinates the model does not use). MILIA featurizes it as training did
  (``structural_features_config``, hydrogens, pre-transforms).
* ``structure``: a molecule with given coordinates (an XYZ, SDF or MOL file), built the way the
  training dataset built its molecules (``data_info.molecule_creation``,
  ``molecules/structure_inputs.py``) and through the training pre-transforms.
* ``dataset``: graphs from a processed dataset of the same type, which carry every value the
  model was trained on. Accepted unless the dataset's molecules are now built otherwise than the
  model's training molecules (:func:`dataset_construction_refusal`).

``identifier`` is accepted only when the checkpoint records everything identifier featurization
must reproduce (``explicit_hydrogens``, ``qm_input_features``, ``input_transforms``), the model
takes no value from its dataset's QM data, and it does not read atomic positions. A checkpoint
written before a record existed accepts ``dataset`` only: its answer is unknown, and serving it
as if it were "no" would feed the model inputs unlike its training data (fail closed).

``dataset`` is refused when the model was trained on molecules built from an identifier and a QM
record before MILIA kept the record's atom order: such a dataset is now rebuilt in record order
(``miliaDataset``), so its graphs are unlike the training graphs. The training strategy is the
checkpoint's ``molecule_creation.strategy``; a checkpoint without that record (written before
MILIA recorded it, so also before the record order) is judged by the strategy of the dataset it
predicts.

``structure`` is accepted only when the checkpoint records how its molecules were built
(``molecule_creation`` with the charges seen, the converter switches and, for molecules built from
an identifier and a QM record, ``atom_order``: a model trained before MILIA kept the record's atom
order is refused, its training molecules unlike any it would now be given), its featurization and
pre-transforms (``structural_features_config``, ``input_transforms``) and where every QM input came
from (``qm_input_sources``), and no input came from a per-atom value only the dataset holds
(``dataset_property``: a structure carries coordinates and a charge, not the dataset's QM data).
A model reading atomic positions accepts structures: they carry the positions.

A model that takes values only its dataset holds (``dataset_property`` inputs) is refused both
request kinds with one reason (:func:`dataset_input_refusal`): what the values are, that no request
carries them and MILIA does not compute them for a new molecule, how to predict with the model
(from a processed dataset) and how to train a servable one (the configuration entries that add
those inputs). Serving trains on the inputs it can supply ("train like you serve").
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import torch

from milia_pipeline.exceptions import ConfigurationError

__all__ = [
    "IDENTIFIER",
    "STRUCTURE",
    "DATASET",
    "INPUT_KINDS",
    "IDENTIFIER_RECORDS",
    "STRUCTURE_RECORDS",
    "InputContract",
    "dataset_construction_refusal",
    "dataset_input_refusal",
    "input_contract",
    "unserved_reason",
    "model_requires_positions",
]

IDENTIFIER = "identifier"
STRUCTURE = "structure"
DATASET = "dataset"
INPUT_KINDS = (IDENTIFIER, STRUCTURE, DATASET)

# data_info entries identifier featurization reproduces; a checkpoint without one cannot say
IDENTIFIER_RECORDS = (
    "explicit_hydrogens",
    "qm_input_features",
    "input_transforms",
    "input_filters",
)
# data_info entries a structure input is built from; a checkpoint without one cannot say
STRUCTURE_RECORDS = (
    "structural_features_config",
    "input_transforms",
    "qm_input_sources",
    "molecule_creation",
    "input_filters",
)
# Records whose writer always gives a value: ``None`` means the run did not record it (a
# checkpoint writer stores ``None`` for a record its training path did not compute), never
# "nothing". ``input_transforms`` ``None`` is "no pre-transform", ``explicit_hydrogens`` ``None``
# "no atomic numbers", ``structural_features_config`` ``None`` "no features".
_NONE_IS_UNRECORDED = (
    "qm_input_features",
    "qm_input_sources",
    "molecule_creation",
    "input_filters",
)


def _unrecorded(data_info: Mapping[str, Any], names: tuple[str, ...]) -> list[str]:
    return [
        name
        for name in names
        if name not in data_info or (name in _NONE_IS_UNRECORDED and data_info[name] is None)
    ]


_DATASET_ADVICE = (
    "predict from a dataset of the same type (milia --predict --test-path <dataset directory>)"
)


@dataclass(frozen=True)
class InputContract:
    """The input kinds a model accepts; every other kind with the reason it is refused."""

    refused: Mapping[str, str] = field(default_factory=dict)

    @property
    def accepted(self) -> list[str]:
        return [kind for kind in INPUT_KINDS if kind not in self.refused]

    def accepts(self, kind: str) -> bool:
        return kind in INPUT_KINDS and kind not in self.refused

    def require(self, kind: str) -> None:
        """Refuse an input kind the model does not accept.

        Raises:
            ConfigurationError: The reason, and the kinds the model accepts.
        """
        if kind not in INPUT_KINDS:
            raise ConfigurationError(f"Unknown input kind {kind!r}; known: {list(INPUT_KINDS)}")
        if kind in self.refused:
            raise ConfigurationError(
                f"This model does not accept {kind} inputs: {self.refused[kind]}. "
                f"Accepted: {', '.join(self.accepted)}."
            )

    def to_dict(self) -> dict[str, Any]:
        """``{"accepted": [...], "refused": {kind: reason}}`` (JSON, for package signatures)."""
        return {"accepted": self.accepted, "refused": dict(self.refused)}


def model_requires_positions(model: torch.nn.Module) -> bool:
    """Whether any network inside ``model`` reads atomic positions (``z``, ``pos``).

    Read from each submodule's attached capabilities (set by the factory for the hyperparameters
    it was built with) or, for a module without them, from its class's forward signature; a
    composed model (ensemble, wrapper) requires positions when one of its networks does.
    """
    from milia_pipeline.models.capabilities import attached_capabilities, requires_positions

    for module in model.modules():
        capabilities = attached_capabilities(module)
        if capabilities is not None:
            if capabilities.requires_positions:
                return True
        elif requires_positions(type(module)):
            return True
    return False


def input_contract(
    data_info: Mapping[str, Any] | None, *, requires_positions: bool
) -> InputContract:
    """The contract of a model with this ``data_info`` (checkpoint) and positional need."""
    data_info = data_info or {}
    refused: dict[str, str] = {}

    missing = _unrecorded(data_info, IDENTIFIER_RECORDS)
    qm_features = list(data_info.get("qm_input_features") or [])
    if missing:
        refused[IDENTIFIER] = (
            f"the checkpoint does not record {', '.join(missing)} (written before MILIA recorded "
            "them), so identifier featurization cannot be shown to match training; retrain, or "
            f"{_DATASET_ADVICE}"
        )
    elif qm_features:
        sources = data_info.get("qm_input_sources") or {}
        geometric = [name for name in qm_features if sources.get(name) == "coordinates"]
        dataset_only = [name for name in qm_features if name not in geometric]
        if dataset_only:
            refused[IDENTIFIER] = dataset_input_refusal(data_info) or (
                f"the model takes {', '.join(dataset_only)} from its dataset's QM data, which a "
                f"SMILES or InChI does not carry; {_DATASET_ADVICE}"
            )
        else:
            refused[IDENTIFIER] = (
                f"the model takes {', '.join(geometric)} from the given coordinates, which a "
                "SMILES or InChI does not carry; give the molecule as a structure (XYZ, SDF, MOL "
                f"with its coordinates) when the model accepts structures, or {_DATASET_ADVICE}"
            )
    elif requires_positions:
        refused[IDENTIFIER] = (
            "the model reads atomic positions; an identifier has none, and MILIA does not "
            f"generate coordinates for a model trained on given ones; {_DATASET_ADVICE}"
        )

    reason = _structure_refusal(data_info)
    if reason is not None:
        refused[STRUCTURE] = reason
    reason = dataset_construction_refusal(data_info)
    if reason is not None:
        refused[DATASET] = reason
    return InputContract(refused)


def dataset_construction_refusal(
    data_info: Mapping[str, Any] | None, dataset_type: str | None = None
) -> str | None:
    """Why the model's training molecules are not built as this MILIA builds them, or ``None``.

    Read from the checkpoint's ``molecule_creation`` (``strategy``, ``atom_order``,
    ``featurization_record.molecule_construction_refusal``). A checkpoint without a recorded
    strategy is judged by the registered strategy of ``dataset_type`` (the dataset it predicts);
    without either, nothing is known and ``None`` is returned.
    """
    from milia_pipeline.molecules.featurization_record import (
        molecule_construction_record,
        molecule_construction_refusal,
    )

    creation = (data_info or {}).get("molecule_creation") or {}
    registered = molecule_construction_record(dataset_type) or {}
    strategy = creation.get("strategy") or registered.get("strategy")
    reason = molecule_construction_refusal(strategy, creation.get("atom_order"))
    if reason is None:
        return None
    # The molecules are now built in record order: unlike every molecule the model trained on
    return f"{reason}; re-process the dataset and retrain"


def _structure_refusal(data_info: Mapping[str, Any]) -> str | None:
    """Why the model cannot take structure inputs, or ``None`` when it can."""
    missing = _unrecorded(data_info, STRUCTURE_RECORDS)
    creation = data_info.get("molecule_creation") or {}
    if missing:
        names = ", ".join(missing)
        return (
            f"the checkpoint does not record {names} (written before MILIA recorded them), so a "
            f"structure cannot be built as its training molecules were; retrain, or {_DATASET_ADVICE}"
        )
    unrecorded = [name for name in ("charges", "featurization") if creation.get(name) is None]
    if unrecorded:
        return (
            f"the checkpoint does not record molecule_creation.{', '.join(unrecorded)} (its "
            "dataset was processed, or the model trained, before MILIA recorded them); re-process "
            f"the dataset and retrain, or {_DATASET_ADVICE}"
        )
    construction = dataset_construction_refusal(data_info)
    if construction is not None:
        return construction  # a structure is now built in record order, unlike training's
    return dataset_input_refusal(data_info)


def dataset_input_refusal(data_info: Mapping[str, Any]) -> str | None:
    """Why a model trained on values only its dataset holds serves no request, and what to do.

    The values are the ``dataset_property`` entries of ``qm_input_sources``: ``x.<property>`` (a
    per-atom property of the dataset appended to ``x``, ``node_features_to_add``) and a structural
    feature reading the dataset's atomic charges (``atomic_charges_property``). A SMILES, InChI or
    structure carries none of them, and MILIA does not compute them for a new molecule (they come
    from the dataset's quantum-chemistry calculations). The reason names each value, how to predict
    with the model (from a processed dataset of the same type) and the configuration entries to
    leave out to train a model that serves SMILES or structures.

    Returns:
        The reason, or ``None`` when the model takes no such value.
    """
    from milia_pipeline.molecules.featurization_record import SOURCE_DATASET_PROPERTY

    names = [
        name
        for name, source in (data_info.get("qm_input_sources") or {}).items()
        if source == SOURCE_DATASET_PROPERTY
    ]
    if not names:
        return None
    dataset = (data_info.get("molecule_creation") or {}).get("dataset_type") or "<dataset>"
    per_atom = [name.removeprefix("x.") for name in names if name.startswith("x.")]
    from_charges = [name for name in names if not name.startswith("x.")]
    values = [f"{name} (its atomic charges)" for name in from_charges]
    values += [f"x.{name} (its per-atom {name})" for name in per_atom]
    leave_out = [
        f"{name.split('.', 1)[1]} from structural_features.{name.split('.', 1)[0]}"
        for name in from_charges
    ]
    if per_atom:
        leave_out.append(
            f"{', '.join(per_atom)} from "
            f"data_config.property_selection.{dataset}.node_features_to_add"
        )
    return (
        f"the model takes {', '.join(values)} from the {dataset} dataset's QM data: values a "
        "SMILES, InChI or structure request does not carry and MILIA does not compute for a new "
        f"molecule. Predict with it from a processed {dataset} dataset (milia --predict "
        "--test-path <dataset directory>); to serve SMILES or structures, train a model without "
        f"these inputs (remove {'; remove '.join(leave_out)})"
    )


def unserved_reason(identifier: str, structure: str) -> str:
    """Why neither SMILES nor structures are served: one reason when both kinds are refused for
    the same one (a model on dataset values), else each kind's."""
    if identifier == structure:
        return f"neither SMILES nor structure instances: {identifier}"
    return (
        f"neither SMILES nor structure instances (identifier: {identifier}; structure: {structure})"
    )
