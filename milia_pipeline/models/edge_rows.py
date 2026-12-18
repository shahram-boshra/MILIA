"""One row per atom pair: how an edge-level model's scores become a molecule's rows.

An edge-level model (``edge_regression``, ``edge_classification``, ``link_prediction``) scores
directed atom pairs: the data's ``edge_label_index`` when it names them (candidate pairs, which
may or may not be bonds, as PyG's link prediction names them), else its ``edge_index`` (each bond
in both directions). A bond or pair property is one value per unordered pair (bond datasets give
one value per bond, and Chemprop predicts one per bond), so the two directions are combined:

- regression outputs are averaged (and so are their targets and ensemble spreads, so that a
  calibration and the intervals it gives are computed on the rows the files report);
- a classifier's class probabilities (softmax) are averaged and its class is their argmax;
- a binary output's probability (sigmoid, as PyG's link decoders return) is averaged and its
  label is 1 when the averaged probability is at least ``task_spec.BINARY_THRESHOLD``.

The task's specification (``models/task_spec.py``) decides which: its kind and its activation.

Each score is mapped to its molecule by its source atom (``batch[pairs[0]]``). The prediction
files (``Predictor.predict_edges``) and the conformal calibration (``Trainer.calibrate``) use the
same rows.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
from torch_geometric.data import Batch, Data

from milia_pipeline.models.task_spec import BINARY_THRESHOLD, task_spec

__all__ = [
    "molecule_pair_rows",
    "pair_outputs",
    "pair_scores",
    "scored_pairs",
]


def scored_pairs(data: Data) -> torch.Tensor:
    """The atom pairs an edge-level model scores in ``data`` (``[2, E]``): its
    ``edge_label_index`` when it carries one, else its ``edge_index``."""
    pairs = getattr(data, "edge_label_index", None)
    return pairs if pairs is not None else data.edge_index


def is_probability_task(task: str) -> bool:
    """A task whose outputs are averaged as probabilities (a label task: classification, binary)."""
    return task_spec(task).has_labels


def pair_scores(raw: torch.Tensor, task: str) -> torch.Tensor:
    """Per scored pair, the values its two directions are averaged in (``[E, k]``): regression
    outputs; class probabilities (softmax over the classes); a binary output's probability
    (sigmoid)."""
    width = math.prod(raw.shape[1:]) if raw.dim() > 1 else 1  # also with no pairs scored
    scores = raw.reshape(raw.size(0), width).float()
    activation = task_spec(task).activation
    if activation is None:
        return scores
    return scores.sigmoid() if activation == "sigmoid" else scores.softmax(dim=-1)


def pair_outputs(scores: torch.Tensor, task: str) -> torch.Tensor:
    """What a pair's row reports (``predict``'s convention): regression values, a classifier's
    class index (the argmax of its averaged probabilities), or a binary output's label (1 when
    its averaged probability is at least ``BINARY_THRESHOLD``)."""
    spec = task_spec(task)
    if spec.is_classification:
        return scores.argmax(dim=-1)
    if spec.is_binary:
        return (scores.reshape(-1) >= BINARY_THRESHOLD).long()
    return scores


def _unordered_means(
    pairs: torch.Tensor, columns: Sequence[torch.Tensor], num_atoms: int
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """Each unordered pair (``i < j``, in the order first scored) and the mean of each column
    over its scores."""
    if pairs.size(1) == 0:
        return pairs.new_zeros((0, 2)), [c.new_zeros((0, c.size(1))) for c in columns]
    low, high = pairs.min(dim=0).values, pairs.max(dim=0).values
    keys, inverse = torch.unique(low * num_atoms + high, return_inverse=True)
    order = torch.arange(inverse.numel(), device=inverse.device)
    first = torch.full_like(keys, inverse.numel()).scatter_reduce(0, inverse, order, reduce="amin")
    counts = torch.bincount(inverse, minlength=keys.numel()).unsqueeze(1)
    ranked = torch.argsort(first)
    unordered = torch.stack((keys // num_atoms, keys % num_atoms), dim=1)[ranked]
    means = [
        (c.new_zeros((keys.numel(), c.size(1))).index_add_(0, inverse, c) / counts)[ranked]
        for c in columns
    ]
    return unordered, means


def molecule_pair_rows(
    batch: Batch, pairs: torch.Tensor, columns: Sequence[torch.Tensor]
) -> list[tuple[torch.Tensor, list[torch.Tensor]]]:
    """Per molecule of ``batch``: its unordered atom pairs (local atom indices) and, for each
    column (``[E, k]``, one row per scored pair), the mean over each pair's scores.

    Raises:
        ValueError: A column without one row per scored pair.
    """
    for column in columns:
        if column.size(0) != pairs.size(1):
            raise ValueError(
                f"The model gives {column.size(0)} rows for the {pairs.size(1)} atom pairs it "
                "scores; an edge-level model gives one per scored pair"
            )
    graph = batch.batch[pairs[0]]
    rows = []
    for index in range(batch.num_graphs):
        start, end = int(batch.ptr[index]), int(batch.ptr[index + 1])
        mask = graph == index
        rows.append(
            _unordered_means(pairs[:, mask] - start, [c[mask] for c in columns], end - start)
        )
    return rows
