"""The names of a dataset's target columns, held by the dataset, not by its molecules.

Conversion names each target attribute's columns on the molecule it converts
(``<attr>_property_names``: ``y`` for graph targets, ``node_y`` for per-atom ones). A list stored
on a PyG ``Data`` object is data to PyG: one whose length equals the molecule's bond count is
taken for a per-bond attribute, one whose length equals its atom count for a per-atom attribute
(``torch_geometric.data.storage``, ``is_edge_attr`` / ``is_node_attr``), so transforms such as
``RandomLinkSplit`` split or permute it. The names are therefore taken off every molecule as soon
as it is converted and kept once for the dataset: in ``target_columns.json`` beside the processed
file, in ``miliaDataset.target_columns`` and, for training, in the target selection that data
preparation resolves. A processed file written before keeps its per-molecule lists; they are
taken off when it is loaded (no reprocessing). Every molecule of a dataset names its columns
alike; a molecule that names them differently is refused.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from torch.utils.data import Subset
from torch_geometric.data import InMemoryDataset
from torch_geometric.data.data import BaseData

from milia_pipeline.exceptions import DataCompatibilityError

__all__ = [
    "NAMES_SUFFIX",
    "SIDECAR_NAME",
    "GraphsWithTargetColumns",
    "absorb_target_names",
    "combine_target_columns",
    "detach_collated_target_names",
    "holding_target_columns",
    "merged_target_columns",
    "read_target_columns",
    "target_columns_of",
    "write_target_columns",
]

# ``<attr>_property_names``: the names of the columns of target attribute ``<attr>``
NAMES_SUFFIX = "_property_names"
# Written beside the processed file (``data.pt``)
SIDECAR_NAME = "target_columns.json"


def _merge(columns: dict[str, tuple[str, ...]], attr: str, names: Iterable[Any], where: str):
    names = tuple(str(name) for name in names)
    known = columns.setdefault(attr, names)
    if known != names:
        raise DataCompatibilityError(
            f"{where} names the columns of '{attr}' {list(names)}; the dataset's are {list(known)}"
        )


def absorb_target_names(graph: Any, columns: dict[str, tuple[str, ...]], where: str) -> None:
    """Move ``graph``'s ``<attr>_property_names`` lists into ``columns`` (both in place).

    Raises:
        DataCompatibilityError: ``graph`` names an attribute's columns unlike ``columns`` does.
    """
    if not isinstance(graph, BaseData):  # only PyG takes a list attribute for data
        return
    for key in [key for key in list(graph.keys()) if key.endswith(NAMES_SUFFIX)]:
        names = graph[key]
        del graph[key]
        if names:
            _merge(columns, key[: -len(NAMES_SUFFIX)], names, where)


def detach_collated_target_names(data: Any, slices: dict | None) -> dict[str, tuple[str, ...]]:
    """Take the per-molecule name lists off a collated store (a processed file written before).

    Collation keeps a list attribute as one list per molecule, with its own slices entry; both
    are removed, so no molecule taken from the store carries the names.
    """
    columns: dict[str, tuple[str, ...]] = {}
    for key in [key for key in list(data.keys()) if key.endswith(NAMES_SUFFIX)]:
        stored = data[key]
        del data[key]
        if slices is not None:
            slices.pop(key, None)
        per_molecule = stored if stored and isinstance(stored[0], list | tuple) else [stored]
        for index, names in enumerate(per_molecule):
            if names:
                _merge(columns, key[: -len(NAMES_SUFFIX)], names, f"molecule {index}")
    return columns


def target_columns_of(data: Any) -> dict[str, tuple[str, ...]]:
    """The target column names of a dataset, a split of one, a molecule or a list of molecules.

    A dataset that holds them (``target_columns``) gives them; a ``Subset`` gives its dataset's.
    Molecules that still carry ``<attr>_property_names`` lists (built in memory, outside a
    processed dataset) have them taken off, here, and checked to agree.
    """
    held = getattr(data, "target_columns", None)
    if isinstance(held, Mapping):
        return {attr: tuple(names) for attr, names in held.items()}
    if isinstance(data, Subset) and isinstance(
        getattr(data.dataset, "target_columns", None), Mapping
    ):
        return target_columns_of(data.dataset)
    columns: dict[str, tuple[str, ...]] = {}
    if isinstance(data, BaseData):  # one molecule
        absorb_target_names(data, columns, "the molecule")
        return columns
    if isinstance(data, Iterable):
        for index, graph in enumerate(data):
            if isinstance(graph, BaseData):
                absorb_target_names(graph, columns, f"molecule {index}")
    return columns


def combine_target_columns(
    *named: tuple[str, Mapping[str, Iterable[str]]],
) -> dict[str, tuple[str, ...]]:
    """Several ``(where, columns)`` mappings of one dataset combined, checked to agree."""
    columns: dict[str, tuple[str, ...]] = {}
    for where, mapping in named:
        for attr, names in mapping.items():
            _merge(columns, attr, names, where)
    return columns


def merged_target_columns(*sources: Any) -> dict[str, tuple[str, ...]]:
    """The target column names of several splits of one dataset, checked to agree."""
    return combine_target_columns(
        *(
            (f"split {index}", target_columns_of(source))
            for index, source in enumerate(sources)
            if source is not None
        )
    )


class GraphsWithTargetColumns(Sequence):
    """Molecules built in memory, with their target column names held once.

    What a processed ``miliaDataset`` is to its molecules: every split taken from it, at any
    time (HPO trials, folds, the final model), finds the names in ``target_columns``.
    """

    def __init__(self, graphs: Iterable[Any], columns: Mapping[str, Iterable[str]]):
        self._graphs = list(graphs)
        self.target_columns = {attr: tuple(names) for attr, names in columns.items()}

    def __len__(self) -> int:
        return len(self._graphs)

    def __getitem__(self, index):
        if isinstance(index, slice):
            return GraphsWithTargetColumns(self._graphs[index], self.target_columns)
        return self._graphs[index]


def holding_target_columns(dataset: Any) -> Any:
    """``dataset``, holding its target column names (``target_columns``), so that every split
    taken from it finds them.

    A dataset that holds them already is returned as it is. A PyG ``InMemoryDataset`` has the
    lists taken off its collated store, as ``miliaDataset`` does when it loads, and its cached
    molecules dropped. Any other dataset keeps its identity and every attribute it carries
    (``structural_features_config``, ``dataset_type``, ...) and is given the names its molecules
    carry; only one that cannot take an attribute (a built-in ``list`` or ``tuple``) is wrapped
    (``GraphsWithTargetColumns``). An object that is not a collection of molecules is returned
    as it is.
    """
    if isinstance(getattr(dataset, "target_columns", None), Mapping):
        return dataset
    if isinstance(dataset, Subset) and isinstance(
        getattr(dataset.dataset, "target_columns", None), Mapping
    ):
        return dataset
    if isinstance(dataset, InMemoryDataset) and getattr(dataset, "_data", None) is not None:
        columns = detach_collated_target_names(dataset._data, dataset.slices)
        dataset._data_list = None  # molecules separated before carry the lists
        dataset.target_columns = columns
        return dataset
    if not isinstance(dataset, Iterable):
        return dataset
    graphs = list(dataset)
    columns = target_columns_of(graphs)
    try:
        dataset.target_columns = columns
    except AttributeError:  # a built-in list or tuple
        return GraphsWithTargetColumns(graphs, columns)
    return dataset


def write_target_columns(directory: str | Path, columns: Mapping[str, Iterable[str]]) -> Path:
    """Write ``target_columns.json`` in ``directory`` (beside the processed file)."""
    path = Path(directory) / SIDECAR_NAME
    payload = {attr: list(names) for attr, names in sorted(columns.items())}
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


def read_target_columns(directory: str | Path) -> dict[str, tuple[str, ...]] | None:
    """The names in ``directory``'s ``target_columns.json``, or ``None`` when it has none."""
    path = Path(directory) / SIDECAR_NAME
    if not path.is_file():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or not all(
        isinstance(names, list) and all(isinstance(name, str) for name in names)
        for names in payload.values()
    ):
        raise DataCompatibilityError(f"{path} does not map target attributes to lists of names")
    return {str(attr): tuple(names) for attr, names in payload.items()}
