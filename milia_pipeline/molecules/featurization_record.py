"""What inference must reproduce of the training graphs' molecular representation.

Records in ``data_info``: ``explicit_hydrogens`` (below); ``qm_input_features``, the input columns
whose training values came from the dataset's QM data (its atomic charges, bond lengths of the
QM-optimized geometry, per-atom properties added to ``x``), and ``qm_input_sources``, where each of
those values came from (``dataset_property``: a per-atom value only the dataset holds;
``coordinates``: the given geometry); ``molecule_creation``, how the dataset built each molecule.
No identifier (SMILES, InChI) carries QM values, so inference refuses identifiers for such a model
(``models/input_contract.py``): it is predicted from a dataset of the same type
(``milia --predict --test-path <dataset directory>``), whose processing keeps the QM geometry and
charges as they are.

The training graphs of a dataset built from QM data (DFT, QM9, ...) carry explicit hydrogens: the
molecule keeps every atom of its QM record, in the record's order, at its optimized coordinates
(``identifier_coordinate_based``: heavy-atom bonds from the identifier). A molecule featurized at inference from SMILES or
InChI has implicit hydrogens unless they are added, so the model would see fewer atoms than it was
trained on. Training records whether its graphs hold hydrogens (``data_info.explicit_hydrogens``)
and inference featurizes with ``add_hydrogens`` accordingly (``Predictor.featurization_kwargs``).
"""

from __future__ import annotations

from collections.abc import Iterable
from itertools import islice
from typing import Any

__all__ = [
    "ATOM_ORDER_RECORD",
    "MOLECULE_CONSTRUCTION_FORMAT",
    "SAMPLE_GRAPHS",
    "SOURCE_COORDINATES",
    "SOURCE_DATASET_PROPERTY",
    "creation_switches",
    "graphs_have_explicit_hydrogens",
    "input_filters_record",
    "molecular_charges",
    "molecule_construction_record",
    "molecule_construction_refusal",
    "molecule_creation_record",
    "qm_input_features",
    "qm_input_sources",
]

SOURCE_DATASET_PROPERTY = "dataset_property"  # a per-atom value only the dataset holds
SOURCE_COORDINATES = "coordinates"  # computed from the dataset's given geometry

SAMPLE_GRAPHS = 1000  # graphs inspected; a dataset either keeps hydrogens or does not
# Every molecule built from a QM record keeps the record's atoms, order and coordinates
# (mol_conversion_utils._build_in_record_order); a record without it was built otherwise
ATOM_ORDER_RECORD = "record"
MOLECULE_CONSTRUCTION_FORMAT = 1


def qm_input_features(
    structural_features_config: dict[str, Any] | None,
    graphs: Iterable[Any] = (),
    node_features: Iterable[str] = (),
) -> list[str]:
    """The input columns a training run took from its dataset's QM data (``qm_input_sources``)."""
    return list(qm_input_sources(structural_features_config, graphs, node_features))


def qm_input_sources(
    structural_features_config: dict[str, Any] | None,
    graphs: Iterable[Any] = (),
    node_features: Iterable[str] = (),
) -> dict[str, str]:
    """The input columns a training run took from its dataset's QM data, and their source.

    Per-atom properties appended to ``x`` (``node_features``, the dataset's
    ``node_features_to_add``) are dataset values by definition and are recorded as
    ``x.<property>``.

    A feature's inputs come from the feature catalog (``StructuralFeature.reads`` in
    ``mol_structural_features``). Whether the dataset supplied them is decided as the molecule
    converter decides what it passes to the structural featurization: the dataset's atomic
    charges (``should_pass_atomic_charges_to_structural_features``: passing is on and the dataset
    configures an ``atomic_charges_property``) and its coordinates
    (``should_pass_coordinates_to_structural_features``), the latter only when the training
    graphs carry coordinates of their own (``pos``): a dataset without coordinates computed its
    geometric features from a generated conformer, as inference does.

    Returns:
        Catalog name (``atom.<feature>`` / ``bond.<feature>``; a deprecated configured name is
        recorded under its catalog name) → source, in configuration order, then
        ``x.<property>`` → ``dataset_property``. A feature reading the dataset's atomic charges
        has source ``dataset_property``; one reading only its coordinates, ``coordinates``. Empty
        when every input column can be computed from a molecule's identifier.
    """
    dataset_columns = {
        f"x.{name}": SOURCE_DATASET_PROPERTY for name in dict.fromkeys(node_features or ())
    }
    if not structural_features_config:
        return dataset_columns
    from milia_pipeline.config.config_accessors import (
        should_pass_atomic_charges_to_structural_features,
        should_pass_coordinates_to_structural_features,
    )
    from milia_pipeline.molecules.mol_structural_features import (
        DEPRECATED_FEATURE_NAMES,
        READS_ATOMIC_CHARGES,
        READS_COORDINATES,
        get_structural_feature,
    )

    supplied = set()
    if should_pass_atomic_charges_to_structural_features():
        supplied.add(READS_ATOMIC_CHARGES)
    if should_pass_coordinates_to_structural_features() and any(
        getattr(graph, "pos", None) is not None for graph in islice(graphs, SAMPLE_GRAPHS)
    ):
        supplied.add(READS_COORDINATES)
    if not supplied:
        return dataset_columns

    sources: dict[str, str] = {}
    for level in ("atom", "bond"):
        for configured in structural_features_config.get(level) or []:
            name = DEPRECATED_FEATURE_NAMES[level].get(configured, configured)
            feature = get_structural_feature(level, name)
            reads = feature.reads & supplied if feature is not None else set()
            if reads and f"{level}.{name}" not in sources:
                sources[f"{level}.{name}"] = (
                    SOURCE_DATASET_PROPERTY if READS_ATOMIC_CHARGES in reads else SOURCE_COORDINATES
                )
    return {**sources, **dataset_columns}


def molecular_charges(graphs: Any) -> list[int] | None:
    """The molecular charges the training molecules were built with (sorted, distinct).

    Read from each graph's ``molecular_charge`` (set when the converter builds the molecule); a
    dataset stored as one collated object (``InMemoryDataset``), or a ``Subset`` of one (the
    training split), is read in one pass.

    Returns:
        The charges, or ``None`` when a graph does not carry one (processed before MILIA recorded
        it: the charges are unknown, so structure inputs are refused until re-processing).
    """
    import torch

    base, indices = graphs, None
    if isinstance(graphs, torch.utils.data.Subset):
        base, indices = graphs.dataset, list(graphs.indices)
    stored = getattr(base, "_data", None)
    if getattr(base, "_indices", None) is not None:  # a view: map through its own indices
        view = list(base.indices())
        indices = view if indices is None else [view[i] for i in indices]
    if stored is not None and "molecular_charge" in stored:
        charges = stored.molecular_charge.reshape(-1)
        if charges.numel() == base.len():  # one entry per stored graph (InMemoryDataset.len)
            selected = charges if indices is None else charges[torch.as_tensor(indices)]
            return sorted({int(c) for c in selected.tolist()})
    seen: set[int] = set()
    for graph in graphs:
        charge = getattr(graph, "molecular_charge", None)
        if charge is None:
            return None
        seen.add(int(charge.reshape(-1)[0]))
    return sorted(seen)


def molecule_creation_record(dataset_type: str | None, graphs: Any = None) -> dict[str, Any] | None:
    """How the training dataset built each molecule, from its registered dataset class.

    ``strategy``: ``identifier_coordinate_based`` (the record's atoms, order and coordinates,
    heavy-atom bonds from the identifier: ``mol_conversion_utils._build_in_record_order``) or
    ``coordinate_based`` (bonds determined from
    the given coordinates); ``identifier_keys``: the ``(key, type)`` pairs it reads in priority
    order; ``coordinate_units``: the units of its coordinates; ``charges``: the molecular charges
    its molecules were built with (:func:`molecular_charges` of ``graphs``; ``None`` when
    unknown); ``featurization``: the converter switches the run read (:func:`creation_switches`);
    ``bohr_to_angstrom``: the conversion factor of a dataset in bohr (``None`` in angstrom), so
    a package serves without a configuration; ``atom_order``: ``"record"``, every molecule keeps
    its QM record's atoms, order and coordinates (absent: built before MILIA did, see
    :func:`molecule_construction_refusal`). A structure input must be built the same way, with a
    charge among these.

    Returns:
        The record, or ``None`` when no dataset class is registered under ``dataset_type``.
    """
    if not dataset_type:
        return None
    from milia_pipeline.datasets import registry
    from milia_pipeline.exceptions import DatasetNotFoundError

    try:
        dataset_class = registry.get(dataset_type)
    except DatasetNotFoundError:
        return None
    units = dataset_class.get_coordinate_units()
    if units == "bohr":
        from milia_pipeline.config.config_constants import get_bohr_to_angstrom

        bohr_to_angstrom = get_bohr_to_angstrom()
    else:
        bohr_to_angstrom = None
    return {
        "dataset_type": dataset_type,
        "strategy": dataset_class.get_molecule_creation_strategy(),
        "identifier_keys": [list(pair) for pair in dataset_class.get_identifier_keys()],
        "coordinate_units": units,
        "bohr_to_angstrom": bohr_to_angstrom,
        "charges": molecular_charges(graphs) if graphs is not None else None,
        "featurization": creation_switches(),
        "atom_order": ATOM_ORDER_RECORD,
    }


def molecule_construction_record(dataset_type: str | None) -> dict[str, Any] | None:
    """How this MILIA builds the molecules of ``dataset_type``, saved next to its processed file.

    ``None`` when no dataset class is registered under ``dataset_type``.
    """
    if not dataset_type:
        return None
    from milia_pipeline.datasets import registry
    from milia_pipeline.exceptions import DatasetNotFoundError

    try:
        strategy = registry.get(dataset_type).get_molecule_creation_strategy()
    except DatasetNotFoundError:
        return None
    return {
        "format": MOLECULE_CONSTRUCTION_FORMAT,
        "strategy": strategy,
        "atom_order": ATOM_ORDER_RECORD,
    }


def molecule_construction_refusal(strategy: str | None, atom_order: str | None) -> str | None:
    """Why molecules recorded with this strategy and atom order are not this MILIA's, or ``None``.

    Before ``atom_order`` was recorded, an ``identifier_coordinate_based`` molecule took its
    atoms in the identifier's order and each atom the coordinates of the first unused record atom
    of its element: positions on other atoms than the bonds join, and per-atom record values
    (charges, potentials) on other nodes. ``coordinate_based`` molecules were always built in
    record order.
    """
    if strategy == "identifier_coordinate_based" and atom_order != ATOM_ORDER_RECORD:
        return (
            "its molecules were built before MILIA kept each QM record's atom order: atoms in the "
            "identifier's order, each given the coordinates of the first unused record atom of its "
            "element, so positions and per-atom record values sat on other atoms than the bonds join"
        )
    return None


def input_filters_record(filter_config: Any = None) -> dict[str, Any]:
    """The structural filters the training molecules passed (``FilterConfig``; the global one when
    ``None``): ``max_atoms``, ``min_atoms`` (atoms of the built graph) and ``heavy_atom_filter``
    (``mode`` ``include``/``exclude`` and its ``atoms``), each ``None`` when not configured.

    Inference refuses an input outside them (OECD (Q)SAR principle 3: a defined domain of
    applicability) with the training filter code (``molecule_filters.input_filter_refusals``).
    Label filters (DMC uncertainty) are not structural and are not recorded. ``symbols_to_z``:
    the element table the heavy-atom filter's symbols were read with (configured
    ``heavy_atom_symbols_to_z``), so serving reads them without a configuration (``None``
    without a heavy-atom filter).
    """
    from milia_pipeline.config.config_constants import get_heavy_atom_symbols_to_z

    if filter_config is None:
        from milia_pipeline.config.config_containers import create_filter_config_from_global

        filter_config = create_filter_config_from_global()
    heavy = filter_config.heavy_atom_filter
    return {
        "max_atoms": filter_config.max_atoms,
        "min_atoms": filter_config.min_atoms,
        "heavy_atom_filter": (
            {"mode": heavy.get("mode"), "atoms": list(heavy.get("atoms") or [])} if heavy else None
        ),
        "symbols_to_z": dict(get_heavy_atom_symbols_to_z()) if heavy else None,
    }


def creation_switches() -> dict[str, bool]:
    """The configuration switches ``MoleculeDataConverter`` reads while it builds a molecule.

    ``structural_features``: structural features are computed (``x``, ``edge_attr``);
    ``pass_coordinates``: the given coordinates, not the molecule's conformer, are passed to them;
    ``stereochemistry`` / ``stereochemistry_cleanup``: ``Chem.AssignStereochemistry`` runs first,
    and with ``cleanIt``. The dataset's atomic charges are not a switch here: a feature reading them
    is a ``dataset_property`` input (``qm_input_sources``), which no structure input carries.
    """
    from milia_pipeline.config.config_accessors import (
        get_stereochemistry_config,
        is_structural_features_enabled,
        should_enable_stereochemistry_preprocessing,
        should_pass_coordinates_to_structural_features,
    )

    return {
        "structural_features": bool(is_structural_features_enabled()),
        "pass_coordinates": bool(should_pass_coordinates_to_structural_features()),
        "stereochemistry": bool(should_enable_stereochemistry_preprocessing()),
        "stereochemistry_cleanup": bool(
            get_stereochemistry_config().get("cleanup_stereochemistry", True)
        ),
    }


def graphs_have_explicit_hydrogens(graphs: Iterable[Any]) -> bool | None:
    """Whether the graphs carry hydrogen atoms as nodes.

    Reads the atomic numbers (``z``) of up to ``SAMPLE_GRAPHS`` graphs.

    Returns:
        ``True`` when any graph has a hydrogen node, ``False`` when graphs with atomic numbers
        have none, ``None`` when the graphs carry no atomic numbers (nothing to tell).
    """
    seen = False
    for graph in islice(graphs, SAMPLE_GRAPHS):
        z = getattr(graph, "z", None)
        if z is None:
            return None
        seen = True
        if bool((z == 1).any()):
            return True
    return False if seen else None
