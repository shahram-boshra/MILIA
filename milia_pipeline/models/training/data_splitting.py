"""
Data Splitting Module

Comprehensive data splitting strategies for graph datasets:
- Random split
- Stratified split (for classification)
- Temporal split (for time-series)
- Scaffold split (for molecular data)

Author: milia Team
Version: 1.1.0
"""

from __future__ import annotations

import logging
import random
from collections import defaultdict
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)
from torch.utils.data import Dataset, Subset

# Import exceptions
from milia_pipeline.datasets.base import SPLIT_METHODS
from milia_pipeline.exceptions import DataError

logger = logging.getLogger(__name__)

SCAFFOLD_ALLOCATIONS = ("largest_first", "balanced")
DEFAULT_SCAFFOLD_IDENTIFIERS = ("smiles", "inchi")
_IDENTIFIER_READERS = {"smiles": "MolFromSmiles", "inchi": "MolFromInchi"}
# Set on a molecule read with partial sanitization (_partially_sanitized)
_PARTIAL_SANITIZATION = "milia_partial_sanitization"


# =============================================================================
# DATA SPLITTER CLASS
# =============================================================================


class DataSplitter:
    """
    Comprehensive data splitting utilities for graph datasets.

    Provides multiple splitting strategies:
    - Random split: Simple random shuffling
    - Stratified split: Maintains class distribution
    - Temporal split: Chronological ordering
    - Scaffold split: Molecular scaffold-based

    All methods return (train_subset, val_subset, test_subset).

    Usage:
        >>> from milia_pipeline.models import DataSplitter
        >>> train, val, test = DataSplitter.random_split(dataset)
    """

    @staticmethod
    def random_split(
        dataset: Dataset,
        train_ratio: float = 0.8,
        val_ratio: float = 0.1,
        test_ratio: float = 0.1,
        random_seed: int = 42,
        shuffle: bool = True,
    ) -> tuple[Subset, Subset, Subset]:
        """
        Random split of dataset into train/val/test.

        Simple random splitting with optional shuffling. Best for general use
        when data has no specific ordering requirements.

        Args:
            dataset: PyTorch Dataset or PyG Dataset
            train_ratio: Proportion of data for training (default: 0.8)
            val_ratio: Proportion of data for validation (default: 0.1)
            test_ratio: Proportion of data for testing (default: 0.1)
            random_seed: Random seed for reproducibility (default: 42)
            shuffle: Whether to shuffle before splitting (default: True)

        Returns:
            Tuple of (train_subset, val_subset, test_subset)

        Raises:
            DataError: If ratios don't sum to 1.0 or dataset is empty

        Example:
            >>> dataset = MyGraphDataset(...)
            >>> train, val, test = DataSplitter.random_split(
            ...     dataset,
            ...     train_ratio=0.7,
            ...     val_ratio=0.15,
            ...     test_ratio=0.15,
            ...     random_seed=42
            ... )
            >>> print(f"Train: {len(train)}, Val: {len(val)}, Test: {len(test)}")
        """
        # Validation
        if abs(train_ratio + val_ratio + test_ratio - 1.0) > 1e-6:
            raise DataError(
                f"Ratios must sum to 1.0. Got: train={train_ratio}, "
                f"val={val_ratio}, test={test_ratio} (sum={train_ratio + val_ratio + test_ratio})"
            )

        n = len(dataset)
        if n == 0:
            raise DataError("Dataset is empty")

        # Create indices
        indices = list(range(n))

        # Shuffle if requested
        if shuffle:
            random.Random(random_seed).shuffle(indices)

        # Calculate split points
        train_end = int(n * train_ratio)
        val_end = train_end + int(n * val_ratio)

        # Split indices
        train_indices = indices[:train_end]
        val_indices = indices[train_end:val_end]
        test_indices = indices[val_end:]

        logger.info(
            f"Random split: Train={len(train_indices)}, "
            f"Val={len(val_indices)}, Test={len(test_indices)} "
            f"(seed={random_seed})"
        )

        return (
            Subset(dataset, train_indices),
            Subset(dataset, val_indices),
            Subset(dataset, test_indices),
        )

    @staticmethod
    def stratified_split(
        dataset: Dataset,
        train_ratio: float = 0.8,
        val_ratio: float = 0.1,
        test_ratio: float = 0.1,
        random_seed: int = 42,
        label_getter: callable | None = None,
    ) -> tuple[Subset, Subset, Subset]:
        """
        Stratified split maintaining class distribution across splits.

        Ensures each split has approximately the same proportion of samples
        from each class. Ideal for classification tasks with imbalanced classes.

        Requires: scikit-learn

        Args:
            dataset: PyTorch Dataset or PyG Dataset
            train_ratio: Proportion of data for training
            val_ratio: Proportion of data for validation
            test_ratio: Proportion of data for testing
            random_seed: Random seed for reproducibility
            label_getter: Optional function to extract label from data object
                         Default: lambda data: data.y.item()

        Returns:
            Tuple of (train_subset, val_subset, test_subset)

        Raises:
            DataError: If ratios don't sum to 1.0 or sklearn not available

        Example:
            >>> dataset = MyGraphDataset(...)
            >>> train, val, test = DataSplitter.stratified_split(
            ...     dataset,
            ...     train_ratio=0.7,
            ...     val_ratio=0.15,
            ...     test_ratio=0.15
            ... )
        """
        try:
            from sklearn.model_selection import train_test_split
        except ImportError:
            raise DataError(
                "stratified_split requires scikit-learn. Install with: pip install scikit-learn"
            ) from None

        # Validation
        if abs(train_ratio + val_ratio + test_ratio - 1.0) > 1e-6:
            raise DataError(
                f"Ratios must sum to 1.0. Got: train={train_ratio}, "
                f"val={val_ratio}, test={test_ratio}"
            )

        n = len(dataset)
        if n == 0:
            raise DataError("Dataset is empty")

        # Extract labels
        if label_getter is None:
            label_getter = _class_label

        try:
            labels = [label_getter(dataset[i]) for i in range(len(dataset))]
        except Exception as e:
            raise DataError(f"Failed to extract labels: {e}") from e

        indices = list(range(n))

        # First split: train vs (val + test)
        train_idx, temp_idx = train_test_split(
            indices, train_size=train_ratio, stratify=labels, random_state=random_seed
        )

        # Get labels for temp set
        temp_labels = [labels[i] for i in temp_idx]

        # Second split: val vs test
        val_ratio_adjusted = val_ratio / (val_ratio + test_ratio)
        val_idx, test_idx = train_test_split(
            temp_idx, train_size=val_ratio_adjusted, stratify=temp_labels, random_state=random_seed
        )

        logger.info(
            f"Stratified split: Train={len(train_idx)}, "
            f"Val={len(val_idx)}, Test={len(test_idx)} "
            f"(seed={random_seed})"
        )

        return (Subset(dataset, train_idx), Subset(dataset, val_idx), Subset(dataset, test_idx))

    @staticmethod
    def temporal_split(
        dataset: Dataset,
        train_ratio: float = 0.8,
        val_ratio: float = 0.1,
        test_ratio: float = 0.1,
        time_field: str = "time",
        time_getter: callable | None = None,
    ) -> tuple[Subset, Subset, Subset]:
        """
        Temporal split based on chronological ordering.

        Splits data chronologically without shuffling, preserving temporal
        order. Train set contains earliest samples, test set contains latest.

        Args:
            dataset: PyTorch Dataset or PyG Dataset
            train_ratio: Proportion of data for training
            val_ratio: Proportion of data for validation
            test_ratio: Proportion of data for testing
            time_field: Attribute name containing timestamp (default: "time")
            time_getter: Optional function to extract timestamp from data object
                        Default: lambda data: getattr(data, time_field)

        Returns:
            Tuple of (train_subset, val_subset, test_subset)

        Raises:
            DataError: If ratios don't sum to 1.0 or time field not found

        Example:
            >>> dataset = MyTemporalDataset(...)
            >>> train, val, test = DataSplitter.temporal_split(
            ...     dataset,
            ...     time_field="timestamp",
            ...     train_ratio=0.7
            ... )
        """
        # Validation
        if abs(train_ratio + val_ratio + test_ratio - 1.0) > 1e-6:
            raise DataError(
                f"Ratios must sum to 1.0. Got: train={train_ratio}, "
                f"val={val_ratio}, test={test_ratio}"
            )

        n = len(dataset)
        if n == 0:
            raise DataError("Dataset is empty")

        # Extract timestamps
        if time_getter is None:

            def time_getter(data):
                return getattr(data, time_field)

        try:
            times = [time_getter(dataset[i]) for i in range(n)]
        except AttributeError:
            raise DataError(
                f"Dataset samples missing '{time_field}' attribute. "
                f"Provide custom time_getter function."
            ) from None
        except Exception as e:
            raise DataError(f"Failed to extract timestamps: {e}") from e

        # Sort by time
        sorted_indices = sorted(range(n), key=lambda i: times[i])

        # Calculate split points
        train_end = int(n * train_ratio)
        val_end = train_end + int(n * val_ratio)

        # Split indices (chronologically)
        train_indices = sorted_indices[:train_end]
        val_indices = sorted_indices[train_end:val_end]
        test_indices = sorted_indices[val_end:]

        logger.info(
            f"Temporal split: Train={len(train_indices)}, "
            f"Val={len(val_indices)}, Test={len(test_indices)} "
            f"(chronological order preserved)"
        )

        return (
            Subset(dataset, train_indices),
            Subset(dataset, val_indices),
            Subset(dataset, test_indices),
        )

    @staticmethod
    def scaffold_split(
        dataset: Dataset,
        train_ratio: float = 0.8,
        val_ratio: float = 0.1,
        test_ratio: float = 0.1,
        random_seed: int = 42,
        mol_getter: callable | None = None,
        include_chirality: bool = False,
        identifiers: tuple[str, ...] = DEFAULT_SCAFFOLD_IDENTIFIERS,
        allocation: str = "largest_first",
    ) -> tuple[Subset, Subset, Subset]:
        """
        Scaffold split for molecular datasets.

        Groups molecules by their Bemis–Murcko scaffold (RDKit ``MurckoScaffoldSmiles``) and
        assigns entire scaffold groups to splits, so the test set holds scaffolds the training
        set does not (MoleculeNet; OGB's molecule datasets). Acyclic molecules have the empty
        scaffold and form one group, as in Chemprop and DeepChem.

        Allocation, as Chemprop's ``scaffold_split``: groups are taken in order and each goes to
        train if it fits, else to validation if it fits, else to test.

        - ``largest_first`` (default): groups by decreasing size (ties by first index), so the
          rarest scaffolds form the test set (deterministic; MoleculeNet, DeepChem, OGB).
        - ``balanced``: groups larger than half the validation or test size first, then the
          rest, each part shuffled with ``random_seed`` (Chemprop's ``balanced``).

        The achieved fractions can differ from the requested ones (whole groups move); they are
        logged.

        Requires: rdkit

        Args:
            dataset: PyTorch Dataset or PyG Dataset with molecular data
            train_ratio: Proportion of data for training
            val_ratio: Proportion of data for validation
            test_ratio: Proportion of data for testing
            random_seed: Seed of the ``balanced`` allocation
            mol_getter: Optional function returning an RDKit molecule for a data object. Default:
                the molecule of the first non-empty identifier of ``identifiers`` (``smiles``
                read with ``MolFromSmiles``, ``inchi`` with ``MolFromInchi``; an identifier
                failing only RDKit's valence check is read with partial sanitization, its
                scaffold taken with ``MurckoDecompose``, and counted in a warning)
            include_chirality: Whether to consider chirality in scaffolds
            identifiers: The identifier attributes read, in order (default ``smiles``, ``inchi``)
            allocation: ``largest_first`` or ``balanced``

        Returns:
            Tuple of (train_subset, val_subset, test_subset)

        Raises:
            DataError: Ratios that do not sum to 1.0, rdkit missing, an unknown allocation or
                identifier, or molecules without an identifier or whose identifier RDKit cannot
                read even with partial sanitization (counted, with the first indices): a
                molecule is never given a made-up scaffold.

        Example:
            >>> train, val, test = DataSplitter.scaffold_split(
            ...     dataset,
            ...     train_ratio=0.8,
            ...     include_chirality=False
            ... )
        """
        try:
            from rdkit.Chem.Scaffolds import MurckoScaffold
        except ImportError:
            raise DataError(
                "scaffold_split requires rdkit. Install with: pip install rdkit"
            ) from None

        # Validation
        if abs(train_ratio + val_ratio + test_ratio - 1.0) > 1e-6:
            raise DataError(
                f"Ratios must sum to 1.0. Got: train={train_ratio}, "
                f"val={val_ratio}, test={test_ratio}"
            )
        if allocation not in SCAFFOLD_ALLOCATIONS:
            raise DataError(f"allocation '{allocation}': one of {list(SCAFFOLD_ALLOCATIONS)}")

        n = len(dataset)
        if n == 0:
            raise DataError("Dataset is empty")

        scaffolds = _scaffold_groups(
            dataset, range(n), identifiers, include_chirality, mol_getter, MurckoScaffold
        )

        train_size = int(n * train_ratio)
        val_size = int(n * val_ratio)
        test_size = n - train_size - val_size
        groups = sorted(scaffolds.values(), key=lambda group: (-len(group), group[0]))
        if allocation == "balanced":
            big = [g for g in groups if len(g) > val_size / 2 or len(g) > test_size / 2]
            small = [g for g in groups if not (len(g) > val_size / 2 or len(g) > test_size / 2)]
            rng = random.Random(random_seed)
            rng.shuffle(big)
            rng.shuffle(small)
            groups = big + small

        train_idx, val_idx, test_idx = [], [], []
        for group in groups:
            if len(train_idx) + len(group) <= train_size:
                train_idx.extend(group)
            elif len(val_idx) + len(group) <= val_size:
                val_idx.extend(group)
            else:
                test_idx.extend(group)

        acyclic = len(scaffolds.get("", ()))
        logger.info(
            f"Scaffold split ({allocation}): {len(scaffolds)} scaffolds"
            + (f" (acyclic group: {acyclic} molecules)" if acyclic else "")
            + f"; Train={len(train_idx)} ({len(train_idx) / n:.3f}), "
            f"Val={len(val_idx)} ({len(val_idx) / n:.3f}), "
            f"Test={len(test_idx)} ({len(test_idx) / n:.3f}); "
            f"requested {train_ratio}/{val_ratio}/{test_ratio}"
        )
        scaffold, largest = max(scaffolds.items(), key=lambda item: len(item[1]))
        sizes = [len(group) for group in groups]
        detail = (
            f"whole scaffold groups cannot fill every part: the parts take {train_size}/"
            f"{val_size}/{test_size} molecules, the {len(groups)} scaffold groups "
            f"{min(sizes)} to {max(sizes)} (largest: "
            f"{'the acyclic group' if scaffold == '' else f'scaffold {scaffold}'}, "
            f"{len(largest)} of {n})"
        )
        _require_parts(
            {"train": train_idx, "val": val_idx, "test": test_idx},
            {"train": train_ratio, "val": val_ratio, "test": test_ratio},
            detail,
        )
        return (Subset(dataset, train_idx), Subset(dataset, val_idx), Subset(dataset, test_idx))

    @staticmethod
    def k_fold_split(
        dataset: Dataset, n_splits: int = 5, random_seed: int = 42, shuffle: bool = True
    ) -> list[tuple[Subset, Subset]]:
        """
        K-fold cross-validation split.

        Splits dataset into K folds for cross-validation. Returns list of
        (train, val) tuples, one for each fold.

        Args:
            dataset: PyTorch Dataset or PyG Dataset
            n_splits: Number of folds (default: 5)
            random_seed: Random seed for reproducibility
            shuffle: Whether to shuffle before splitting

        Returns:
            List of (train_subset, val_subset) tuples for each fold

        Raises:
            DataError: If n_splits < 2 or dataset too small

        Example:
            >>> dataset = MyGraphDataset(...)
            >>> folds = DataSplitter.k_fold_split(dataset, n_splits=5)
            >>> for fold_idx, (train, val) in enumerate(folds):
            ...     print(f"Fold {fold_idx}: Train={len(train)}, Val={len(val)}")
        """
        n = len(dataset)

        if n_splits < 2:
            raise DataError(f"n_splits must be >= 2, got {n_splits}")

        if n < n_splits:
            raise DataError(f"Dataset too small for {n_splits}-fold split. Dataset size: {n}")

        # Create indices
        indices = list(range(n))

        if shuffle:
            random.Random(random_seed).shuffle(indices)

        # Calculate fold size
        fold_size = n // n_splits

        folds = []
        for i in range(n_splits):
            # Validation fold
            val_start = i * fold_size
            val_end = (i + 1) * fold_size if i < n_splits - 1 else n
            val_indices = indices[val_start:val_end]

            # Training folds
            train_indices = indices[:val_start] + indices[val_end:]

            folds.append((Subset(dataset, train_indices), Subset(dataset, val_indices)))

        logger.info(
            f"K-fold split: {n_splits} folds, ~{fold_size} samples per fold (seed={random_seed})"
        )

        return folds


# =============================================================================
# THE CONFIGURED SPLIT (models.training.data_split)
# =============================================================================


class ScaffoldSettings(BaseModel):
    """``data_split.scaffold``."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    identifiers: tuple[str, ...] = DEFAULT_SCAFFOLD_IDENTIFIERS
    include_chirality: bool = False
    allocation: Literal["largest_first", "balanced"] = "largest_first"

    @field_validator("identifiers")
    @classmethod
    def _known_identifiers(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        unknown = [name for name in value if name not in _IDENTIFIER_READERS]
        if not value or unknown:
            raise ValueError(
                f"identifiers {list(value)}: a non-empty list of {list(_IDENTIFIER_READERS)}"
            )
        return value


class TemporalSettings(BaseModel):
    """``data_split.temporal``."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    time_field: str = "time"


class SplitSettings(BaseModel):
    """``models.training.data_split``. ``method: null`` is the dataset's recommended split
    (``DatasetSchema.recommended_split``)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    method: str | None = None
    # Training fits on the train part and selects on the validation part (checkpoint, early
    # stopping, calibration, the HPO objective): both are required; the test part may be 0
    train_ratio: float = Field(0.8, gt=0.0, le=1.0)
    val_ratio: float = Field(0.1, gt=0.0, le=1.0)
    test_ratio: float = Field(0.1, ge=0.0, le=1.0)
    random_seed: int = 42
    shuffle: bool = True
    scaffold: ScaffoldSettings = ScaffoldSettings()
    temporal: TemporalSettings = TemporalSettings()

    @field_validator("method")
    @classmethod
    def _known_method(cls, value: str | None) -> str | None:
        if value is not None and value not in SPLIT_METHODS:
            raise ValueError(f"'{value}': one of {list(SPLIT_METHODS)}, or null")
        return value

    @model_validator(mode="after")
    def _ratios_sum_to_one(self) -> SplitSettings:
        total = self.train_ratio + self.val_ratio + self.test_ratio
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"train_ratio + val_ratio + test_ratio must be 1.0, got {total}")
        return self


@dataclass(frozen=True)
class DatasetSplit:
    """A split of a dataset and the method that made it."""

    train: Subset
    val: Subset
    test: Subset
    method: str
    settings: SplitSettings

    def record(self) -> dict[str, Any]:
        """The split as configured with its resolved method (for the run information)."""
        return {**self.settings.model_dump(mode="json"), "method": self.method}


def _partially_sanitized(read: Callable[..., Any], text: str) -> Any:
    """``text`` read without RDKit's valence check, or None.

    RDKit's partial sanitization: the property cache computed leniently
    (``UpdatePropertyCache(strict=False)``), the explicit hydrogens made implicit (as the default
    read removes them; a stereocentre's hydrogen would otherwise drop its stereo from the
    scaffold) and every other sanitization step applied. None when the text does not parse or
    another step fails.
    """
    from rdkit import Chem

    mol = read(text, sanitize=False)
    if mol is None:
        return None
    mol.UpdatePropertyCache(strict=False)
    mol = Chem.RemoveHs(mol, sanitize=False)
    flags = Chem.SanitizeFlags
    failed = Chem.SanitizeMol(mol, flags.SANITIZE_ALL ^ flags.SANITIZE_PROPERTIES, catchErrors=True)
    if failed != flags.SANITIZE_NONE:
        return None
    mol.SetBoolProp(_PARTIAL_SANITIZATION, True)
    return mol


def _molecule_from_identifiers(identifiers: tuple[str, ...]) -> Callable[[Any], Any]:
    """A molecule getter reading the first non-empty identifier of ``identifiers``.

    The identifier is read with RDKit's full sanitization; one that fails only RDKit's valence
    check (an InChI holds no bond orders, and the orders RDKit rebuilds for an unusual species
    can exceed its valence table) is read with partial sanitization, as the dataset converter
    reads it (``molecules.mol_conversion_utils``), and marked so.
    """
    from rdkit import Chem

    readers = [(name, getattr(Chem, _IDENTIFIER_READERS[name])) for name in identifiers]

    def molecule(data: Any) -> Any:
        for name, read in readers:
            text = getattr(data, name, None)
            if isinstance(text, str) and text:
                mol = read(text)
                if mol is None:
                    mol = _partially_sanitized(read, text)
                if mol is None:
                    raise ValueError(f"RDKit could not read its {name} {text!r}")
                return mol
        raise ValueError(f"no {' or '.join(identifiers)}")

    return molecule


def _partially_read(mol: Any) -> bool:
    """Whether ``mol`` is an RDKit molecule read with partial sanitization."""
    from rdkit import Chem

    return isinstance(mol, Chem.Mol) and bool(mol.HasProp(_PARTIAL_SANITIZATION))


def _murcko_scaffold(mol: Any, include_chirality: bool, murcko: Any) -> str:
    """The Bemis–Murcko scaffold SMILES of ``mol``: RDKit's ``MurckoScaffoldSmiles``, or, for a
    partially sanitized molecule (whose valence ``MurckoScaffoldSmiles`` re-checks), RDKit's
    ``MurckoDecompose`` written the same way."""
    if _partially_read(mol):
        from rdkit import Chem

        return Chem.MolToSmiles(Chem.MurckoDecompose(mol), isomericSmiles=include_chirality)
    return murcko.MurckoScaffoldSmiles(mol=mol, includeChirality=include_chirality)


def _require_parts(parts: Mapping[str, Any], ratios: Mapping[str, float], detail: str = "") -> None:
    """Refuse a split in which a part requested with a ratio above 0 holds no graph.

    Training fits on the train part and selects (checkpoint, early stopping, calibration, the
    HPO objective) on the validation part, so an empty one has no result to give; scikit-learn's
    splitters likewise refuse an empty train set. A part off its ratio but not empty is not
    refused (whole groups, rounding): the achieved sizes are logged.

    Raises:
        DataError: The empty parts, every part's size and the requested ratios, and ``detail``.
    """
    empty = [name for name, part in parts.items() if ratios[name] > 0 and len(part) == 0]
    if empty:
        sizes = ", ".join(f"{name}={len(part)}" for name, part in parts.items())
        requested = "/".join(str(ratios[name]) for name in parts)
        raise DataError(
            f"the {' and '.join(empty)} part{'s are' if len(empty) > 1 else ' is'} empty "
            f"({sizes}; requested {requested})" + (f": {detail}" if detail else "")
        )


def _class_label(data: Any) -> int:
    """A graph's class: its label when ``y`` holds one value (a class index, PyG's ``[1]`` graph
    label included), else the position of the largest value (a one-hot or score vector)."""
    y = data.y
    return int(y.reshape(-1)[0].item()) if y.numel() == 1 else int(y.argmax().item())


def _scaffold_groups(
    dataset: Dataset,
    indices,
    identifiers: tuple[str, ...],
    include_chirality: bool,
    mol_getter: Callable[[Any], Any] | None = None,
    murcko: Any = None,
) -> dict[str, list[int]]:
    """The Bemis–Murcko scaffold groups of the molecules at ``indices``: scaffold → indices.

    Molecules read with partial sanitization (identifiers that fail only RDKit's valence check)
    are counted in a warning, with the first indices.

    Raises:
        DataError: Molecules without an identifier or whose identifier RDKit cannot read
            (counted, with the first indices).
    """
    if murcko is None:
        from rdkit.Chem.Scaffolds import MurckoScaffold as murcko
    if mol_getter is None:
        mol_getter = _molecule_from_identifiers(identifiers)
    scaffolds: dict[str, list[int]] = defaultdict(list)
    failed: list[tuple[int, str]] = []
    partial: list[int] = []
    indices = list(indices)
    for idx in indices:
        try:
            mol = mol_getter(dataset[idx])
            if mol is None:
                raise ValueError("RDKit could not read the molecule")
            scaffold = _murcko_scaffold(mol, include_chirality, murcko)
        except Exception as e:
            failed.append((idx, str(e)))
            continue
        if _partially_read(mol):
            partial.append(idx)
        scaffolds[scaffold].append(idx)
    if partial:
        logger.warning(
            f"Scaffold split: {len(partial)} of {len(indices)} molecules fail RDKit's valence "
            f"check; their scaffolds are taken with partial sanitization (indices: "
            f"{', '.join(map(str, partial[:10]))}{', ...' if len(partial) > 10 else ''})"
        )
    if failed:
        shown = "; ".join(f"{idx}: {reason}" for idx, reason in failed[:5])
        raise DataError(
            f"Scaffold split: {len(failed)} of {len(indices)} molecules have no scaffold ({shown}"
            f"{'; ...' if len(failed) > 5 else ''}). Fix their identifiers or choose another "
            "split method"
        )
    return scaffolds


def split_settings(data_split: Mapping[str, Any] | SplitSettings | None) -> SplitSettings:
    """``data_split`` validated.

    Raises:
        DataError: An unknown key, method, allocation or identifier, or ratios that do not sum
            to 1.0.
    """
    if isinstance(data_split, SplitSettings):
        return data_split
    try:
        return SplitSettings.model_validate(dict(data_split or {}))
    except ValidationError as error:
        problems = "; ".join(
            f"{'.'.join(map(str, e['loc'])) or 'data_split'}: {e['msg']}" for e in error.errors()
        )
        raise DataError(f"models.training.data_split: {problems}") from None


def recommended_split(dataset_type: str | None = None) -> str:
    """The split the dataset recommends (``DatasetSchema.recommended_split``): of
    ``dataset_type``, else of the configured dataset.

    Raises:
        DataError: The dataset is not registered.
    """
    from milia_pipeline.datasets.registry import get_default_registry

    if dataset_type is None:
        from milia_pipeline.config.config_accessors import get_dataset_type

        dataset_type = get_dataset_type()
    dataset_class = get_default_registry().get_or_none(dataset_type)
    if dataset_class is None:
        raise DataError(f"dataset '{dataset_type}' is not registered: no recommended split")
    return dataset_class.schema.recommended_split


def _graphs(dataset: Dataset):
    return (dataset[i] for i in range(len(dataset)))


def split_requirement(
    method: str, dataset: Dataset, settings: SplitSettings, task_type: str | None = None
) -> str | None:
    """Why ``dataset`` cannot be split by ``method``, or None: what the method needs from the
    data, checked on every graph before splitting."""
    if method == "random":
        return None
    if method == "stratified":
        if task_type is not None:
            from milia_pipeline.models.task_spec import task_spec

            if not task_spec(task_type).is_classification:
                return f"stratified needs a classification task, not '{task_type}'"
        floating = sum(
            1
            for data in _graphs(dataset)
            if getattr(data, "y", None) is None or data.y.is_floating_point()
        )
        if floating:
            return (
                f"stratified needs class labels in y at the split; {floating} of {len(dataset)} "
                "graphs have none or float targets (float targets become classes after the split)"
            )
        return None
    if method == "temporal":
        field = settings.temporal.time_field
        missing = sum(1 for data in _graphs(dataset) if getattr(data, field, None) is None)
        if missing:
            return f"temporal needs '{field}' on every graph; {missing} of {len(dataset)} lack it"
        return None
    if method == "scaffold":
        try:
            import rdkit  # noqa: F401
        except ImportError:
            return "scaffold needs rdkit (pip install rdkit)"
        names = settings.scaffold.identifiers
        missing = sum(
            1
            for data in _graphs(dataset)
            if not any(isinstance(getattr(data, n, None), str) and getattr(data, n) for n in names)
        )
        if missing:
            return (
                f"scaffold needs a {' or '.join(names)} on every graph; {missing} of "
                f"{len(dataset)} have none"
            )
        return None
    return f"unknown split method '{method}': one of {list(SPLIT_METHODS)}"


def split_dataset(
    dataset: Dataset,
    data_split: Mapping[str, Any] | SplitSettings | None = None,
    task_type: str | None = None,
    dataset_type: str | None = None,
) -> DatasetSplit:
    """Split ``dataset`` as ``models.training.data_split`` says: its method, or the dataset's
    recommended one when the method is null, checked against the data first.

    Args:
        dataset: The dataset.
        data_split: The ``data_split`` section (or validated settings).
        task_type: The run's task (stratified needs a classification task), if known.
        dataset_type: The dataset whose recommended split applies (default: the configured one).

    Every part requested with a ratio above 0 holds at least one graph (``_require_parts``).

    Raises:
        DataError: Invalid settings, a method the data cannot serve, an empty part, or a
            splitter's error (with the reason, and the dataset's recommended split when it is
            another method).
    """
    settings = split_settings(data_split)
    recommended = recommended_split(dataset_type)
    method = settings.method or recommended
    hint = f"; the dataset's recommended split is '{recommended}'" if method != recommended else ""
    reason = split_requirement(method, dataset, settings, task_type)
    if reason is not None:
        raise DataError(f"models.training.data_split.method '{method}': {reason}{hint}")
    try:
        train, val, test = _split_parts(dataset, method, settings)
        _require_parts(
            {"train": train, "val": val, "test": test},
            {
                "train": settings.train_ratio,
                "val": settings.val_ratio,
                "test": settings.test_ratio,
            },
        )
    except (DataError, ValueError) as error:  # scikit-learn's splitters raise ValueError
        raise DataError(f"models.training.data_split.method '{method}': {error}{hint}") from error
    return DatasetSplit(train, val, test, method, settings)


def _split_parts(dataset: Dataset, method: str, settings: SplitSettings) -> tuple:
    """The train, validation and test subsets of ``method`` with ``settings``."""
    ratios = (settings.train_ratio, settings.val_ratio, settings.test_ratio)
    if method == "random":
        train, val, test = DataSplitter.random_split(
            dataset, *ratios, random_seed=settings.random_seed, shuffle=settings.shuffle
        )
    elif method == "stratified":
        train, val, test = DataSplitter.stratified_split(
            dataset, *ratios, random_seed=settings.random_seed
        )
    elif method == "temporal":
        train, val, test = DataSplitter.temporal_split(
            dataset, *ratios, time_field=settings.temporal.time_field
        )
    else:
        train, val, test = DataSplitter.scaffold_split(
            dataset,
            *ratios,
            random_seed=settings.random_seed,
            include_chirality=settings.scaffold.include_chirality,
            identifiers=settings.scaffold.identifiers,
            allocation=settings.scaffold.allocation,
        )
    return train, val, test


def cross_validation_folds(
    dataset: Dataset,
    data_split: Mapping[str, Any] | SplitSettings | None,
    n_folds: int,
    task_type: str | None = None,
    dataset_type: str | None = None,
) -> list[tuple[Subset, Subset]]:
    """Cross-validation folds of the configured split's development part (train + validation),
    so the test part never informs a model choice and stays the final estimate (scikit-learn:
    cross-validation on the training data, a test set held out for final evaluation).

    The folds follow ``data_split.method`` (scikit-learn splitters):

    - ``random``: ``KFold`` (shuffled with ``data_split.random_seed`` when ``shuffle``);
    - ``scaffold``: ``GroupKFold`` over Bemis–Murcko scaffolds: a scaffold is never in a fold's
      training and validation parts at once;
    - ``stratified``: ``StratifiedKFold`` over the class labels in ``y``, seeded;
    - ``temporal``: ``TimeSeriesSplit`` over the development part ordered by the time field:
      each fold validates on later graphs than it trains on.

    Args:
        dataset: The dataset.
        data_split: The ``data_split`` section (or validated settings).
        n_folds: The number of folds (at least 2).
        task_type: The run's task, if known.
        dataset_type: The dataset whose recommended split applies (default: the configured one).

    Returns:
        ``(train_subset, validation_subset)`` per fold, as subsets of ``dataset``.

    Raises:
        DataError: Fewer than 2 folds, a method the data cannot serve, fewer scaffold groups or
            development graphs than folds, a splitter's error (scikit-learn), or a fold with an
            empty training or validation part.
    """
    if n_folds < 2:
        raise DataError(f"cross-validation needs at least 2 folds, got {n_folds}")
    split = split_dataset(dataset, data_split, task_type, dataset_type)
    settings = split.settings
    development = list(split.train.indices) + list(split.val.indices)
    if len(development) < n_folds:
        raise DataError(
            f"cross-validation: {len(development)} development graphs for {n_folds} folds"
        )
    from sklearn.model_selection import GroupKFold, KFold, StratifiedKFold, TimeSeriesSplit

    positions = list(range(len(development)))
    if split.method == "random":
        splitter = KFold(
            n_splits=n_folds,
            shuffle=settings.shuffle,
            random_state=settings.random_seed if settings.shuffle else None,
        )
        pairs = splitter.split(positions)
    elif split.method == "scaffold":
        scaffolds = _scaffold_groups(
            dataset,
            development,
            settings.scaffold.identifiers,
            settings.scaffold.include_chirality,
        )
        if len(scaffolds) < n_folds:
            raise DataError(
                f"cross-validation by scaffold: {len(scaffolds)} scaffolds for {n_folds} folds"
            )
        group_of = {idx: g for g, members in enumerate(scaffolds.values()) for idx in members}
        groups = [group_of[idx] for idx in development]
        pairs = GroupKFold(n_splits=n_folds).split(positions, groups=groups)
    elif split.method == "stratified":
        labels = [_class_label(dataset[idx]) for idx in development]
        pairs = StratifiedKFold(
            n_splits=n_folds, shuffle=True, random_state=settings.random_seed
        ).split(positions, labels)
    else:
        field = settings.temporal.time_field
        times = [float(getattr(dataset[idx], field)) for idx in development]
        order = sorted(positions, key=lambda position: times[position])
        development = [development[position] for position in order]
        pairs = TimeSeriesSplit(n_splits=n_folds).split(positions)
    try:  # scikit-learn's splitters raise ValueError lazily, when the folds are drawn
        pairs = list(pairs)
    except ValueError as error:
        raise DataError(f"cross-validation ({split.method}): {error}") from None
    folds = [
        (
            Subset(dataset, [development[p] for p in train_positions]),
            Subset(dataset, [development[p] for p in val_positions]),
        )
        for train_positions, val_positions in pairs
    ]
    for number, (train, val) in enumerate(folds, start=1):
        try:
            _require_parts({"train": train, "val": val}, {"train": 1.0, "val": 1.0})
        except DataError as error:
            raise DataError(f"cross-validation ({split.method}) fold {number}: {error}") from None
    logger.info(
        f"Cross-validation ({split.method}): {n_folds} folds of the {len(development)} "
        f"development graphs; the {len(split.test)} test graphs stay out"
    )
    return folds


# =============================================================================
# CONVENIENCE FUNCTIONS
# =============================================================================


def random_split(
    dataset: Dataset,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    random_seed: int = 42,
) -> tuple[Subset, Subset, Subset]:
    """
    Convenience function for random split.

    Example:
        >>> from milia_pipeline.models.training import random_split
        >>> train, val, test = random_split(dataset)
    """
    return DataSplitter.random_split(dataset, train_ratio, val_ratio, test_ratio, random_seed)


def stratified_split(
    dataset: Dataset,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    random_seed: int = 42,
) -> tuple[Subset, Subset, Subset]:
    """
    Convenience function for stratified split.

    Example:
        >>> from milia_pipeline.models.training import stratified_split
        >>> train, val, test = stratified_split(dataset)
    """
    return DataSplitter.stratified_split(dataset, train_ratio, val_ratio, test_ratio, random_seed)


def temporal_split(
    dataset: Dataset,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    time_field: str = "time",
    time_getter: callable | None = None,
) -> tuple[Subset, Subset, Subset]:
    """
    Convenience function for temporal split.

    Splits data chronologically without shuffling, preserving temporal order.
    Train set contains earliest samples, test set contains latest.

    Args:
        dataset: PyTorch Dataset or PyG Dataset with temporal data
        train_ratio: Proportion of data for training (default: 0.8)
        val_ratio: Proportion of data for validation (default: 0.1)
        test_ratio: Proportion of data for testing (default: 0.1)
        time_field: Attribute name containing timestamp (default: "time")
        time_getter: Optional function to extract timestamp from data object

    Returns:
        Tuple of (train_subset, val_subset, test_subset)

    Example:
        >>> from milia_pipeline.models.training import temporal_split
        >>> train, val, test = temporal_split(dataset, time_field="timestamp")
    """
    return DataSplitter.temporal_split(
        dataset, train_ratio, val_ratio, test_ratio, time_field, time_getter
    )


def scaffold_split(
    dataset: Dataset,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    random_seed: int = 42,
    mol_getter: callable | None = None,
    include_chirality: bool = False,
) -> tuple[Subset, Subset, Subset]:
    """
    Convenience function for scaffold split.

    Groups molecules by their Murcko scaffold and assigns entire scaffold
    groups to splits. Ensures test set contains structurally different
    molecules than training set.

    Requires: rdkit

    Args:
        dataset: PyTorch Dataset or PyG Dataset with molecular data
        train_ratio: Proportion of data for training (default: 0.8)
        val_ratio: Proportion of data for validation (default: 0.1)
        test_ratio: Proportion of data for testing (default: 0.1)
        random_seed: Random seed for reproducibility (default: 42)
        mol_getter: Optional function to extract RDKit mol from data object
        include_chirality: Whether to consider chirality in scaffolds (default: False)

    Returns:
        Tuple of (train_subset, val_subset, test_subset)

    Example:
        >>> from milia_pipeline.models.training import scaffold_split
        >>> train, val, test = scaffold_split(dataset, include_chirality=True)
    """
    return DataSplitter.scaffold_split(
        dataset, train_ratio, val_ratio, test_ratio, random_seed, mol_getter, include_chirality
    )


def k_fold_split(
    dataset: Dataset, n_splits: int = 5, random_seed: int = 42, shuffle: bool = True
) -> list[tuple[Subset, Subset]]:
    """
    Convenience function for K-fold cross-validation split.

    Splits dataset into K folds for cross-validation. Returns list of
    (train, val) tuples, one for each fold.

    Args:
        dataset: PyTorch Dataset or PyG Dataset
        n_splits: Number of folds (default: 5)
        random_seed: Random seed for reproducibility (default: 42)
        shuffle: Whether to shuffle before splitting (default: True)

    Returns:
        List of (train_subset, val_subset) tuples for each fold

    Example:
        >>> from milia_pipeline.models.training import k_fold_split
        >>> folds = k_fold_split(dataset, n_splits=5)
        >>> for fold_idx, (train, val) in enumerate(folds):
        ...     print(f"Fold {fold_idx}: Train={len(train)}, Val={len(val)}")
    """
    return DataSplitter.k_fold_split(dataset, n_splits, random_seed, shuffle)


# =============================================================================
# MODULE INITIALIZATION
# =============================================================================

logger.info("data_splitting module loaded")
