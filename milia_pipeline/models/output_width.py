"""The width of a network's primary output, known when the model is built.

A projection that adapts a network's output to the task's width (``GraphLevelModelWrapper``, a
``ParallelEnsemble`` aligning its members) must exist before the optimizer is built, or its
parameters are never trained (PyTorch builds the optimizer from the parameters that exist; lazy
parameters are materialised by a dry run first). So the width is resolved at construction, in
this order:

1. declared: ``OutputSpec.width`` of the primary output (SchNet 1, ViSNet 1, DimeNet
   ``out_channels``, forces 3);
2. the ``out_channels`` the network was built with (the hyperparameter, else the attribute PyG
   sets; the PyG convention, verified for every registry class by ``check_model_capabilities``);
3. measured once on a sample graph (``measure_output_width``, the one function the edge wrapper
   uses as well), for a network that declares neither, and only where a projection may need the
   width: the graph-level wrapper, a member of a composition (node, edge and embedding tasks never
   call the model to measure it);
4. otherwise unknown: the factory refuses a build that needs it, naming the declaration to add.

The resolved width is recorded on the built network (``record_output_width``) so the wrapper
and the ensembles read it without measuring again.

The width a *task* needs (``task_output_width``) is decided in one place, from the task's
specification (``task_spec.TaskSpec.width``) and the data: one logit for a binary task, the class
count data preparation made for a classification, and for a regression the selected target
columns, else the target columns the sample graph carries at the task's level. A configured
width is taken only where the data cannot tell, and refused when it differs from the data's.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import torch
from torch import nn

from milia_pipeline.exceptions import DataCompatibilityError, ModelValidationError
from milia_pipeline.models.task_spec import TaskSpec, task_spec

__all__ = [
    "built_out_channels",
    "task_output_width",
    "measure_output_width",
    "output_width",
    "record_output_width",
    "resolve_output_width",
]

_WIDTH_ATTRIBUTE = "_milia_output_width"


def measure_output_width(
    model: nn.Module, sample_data: Any, forward: Callable[[Any], torch.Tensor]
) -> int:
    """The last dimension of ``forward(sample)`` on ``sample_data`` collated as training collates it.

    One graph is collated with ``Batch.from_data_list``, so the model receives what the loader
    gives it (``batch``, ``ptr``, ``num_graphs``). No gradients; ``model``'s mode is restored.
    """
    from torch_geometric.data import Batch

    if not isinstance(sample_data, Batch):
        sample_data = Batch.from_data_list([sample_data])
    training = model.training
    model.eval()
    try:
        with torch.no_grad():
            output = forward(sample_data)
    finally:
        model.train(training)
    return int(output.size(-1)) if output.dim() > 1 else 1


def resolve_output_width(
    model: nn.Module,
    declared: int | None,
    hyperparameters: Mapping[str, Any],
    sample_data: Any,
    forward: Callable[[Any], torch.Tensor],
) -> int | None:
    """The width of ``model``'s primary output: declared, else built with, else measured.

    ``hyperparameters`` are the ones the network's output width follows (for a network with a
    prediction head, the task's ``out_channels``, not the hidden width it was built at).
    Returns ``None`` when none applies (no declaration, no ``out_channels``, no sample).
    """
    if declared is not None:
        return int(declared)
    built = built_out_channels(model, hyperparameters)
    if built is not None:
        return built
    if sample_data is None:
        return None
    return measure_output_width(model, sample_data, forward)


def built_out_channels(model: Any, hyperparameters: Mapping[str, Any]) -> int | None:
    """The ``out_channels`` ``model`` was built with: the hyperparameter, else its attribute.

    PyG sets the attribute when the hyperparameter is left ``None`` (``BasicGNN`` then outputs
    ``hidden_channels`` and records it as ``out_channels``). ``check_model_capabilities`` verifies
    the primary output has this width for every class that declares none.
    """
    for value in (hyperparameters.get("out_channels"), getattr(model, "out_channels", None)):
        if isinstance(value, int) and not isinstance(value, bool):
            return value
    return None


def record_output_width(model: nn.Module, width: int | None) -> None:
    """Record on a built network (or ensemble) the width of its primary output."""
    object.__setattr__(model, _WIDTH_ATTRIBUTE, width)


def output_width(model: Any) -> int | None:
    """The width recorded on ``model`` (``record_output_width``), else ``None``."""
    module = getattr(model, "_orig_mod", model)
    value = vars(module).get(_WIDTH_ATTRIBUTE) if hasattr(module, "__dict__") else None
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _target_columns(spec: TaskSpec, sample: Any) -> int | None:
    """The target columns ``sample`` carries at ``spec``'s level, or ``None`` when it carries none.

    The prepared targets (``spec.target``) are read first, then the dataset's (``spec.source``);
    a node or edge tensor counts only when it has one row per node or per edge, so a graph-level
    ``y`` of an unprepared molecule is not taken for node targets.
    """
    if sample is None:
        return None
    rows = {
        "node": getattr(sample, "num_nodes", None),
        "edge": sample.edge_index.size(1)
        if getattr(sample, "edge_index", None) is not None
        else None,
    }.get(spec.level)
    for attribute in dict.fromkeys(a for a in (spec.target, spec.source) if a):
        value = getattr(sample, attribute, None)
        if not isinstance(value, torch.Tensor) or value.numel() == 0:
            continue
        if spec.level == "graph":
            return int(value.size(-1)) if value.dim() > 1 else int(value.numel())
        if value.dim() >= 1 and rows is not None and value.size(0) == rows:
            return int(value.size(-1)) if value.dim() > 1 else 1
    return None


def task_output_width(
    task_type: str,
    sample: Any = None,
    *,
    classes: int | None = None,
    selected: int | None = None,
    configured: int | None = None,
) -> int:
    """The output width ``task_type`` needs: of the network, or of the pair decoder for an edge task.

    Args:
        sample: A sample graph as data preparation leaves it.
        classes: The class count data preparation made (classification).
        selected: The number of target columns a target selection chose (regression).
        configured: The width the configuration gives (``out_channels``; for an edge task the
            decoder's ``edge_out_channels`` or ``num_classes``).

    Raises:
        ModelValidationError: ``configured`` differs from the width the data gives.
        DataCompatibilityError: Neither the data nor the configuration gives the width.
    """
    spec = task_spec(task_type)
    if spec.width == "one":
        return 1
    if spec.width == "classes":
        width, source = classes, "the class count data preparation made"
    else:
        width = selected if selected is not None else _target_columns(spec, sample)
        source = "the selected target columns" if selected is not None else "the target columns"
    if width is None:
        if configured is None:
            raise DataCompatibilityError(
                f"{spec.name}: the output width is unknown: "
                + (
                    "no class count (data preparation provides it)"
                    if spec.width == "classes"
                    else f"the sample graph carries no '{spec.target}' targets at the "
                    f"{spec.level} level"
                ),
                task_type=spec.name,
            )
        return int(configured)
    if configured is not None and int(configured) != int(width):
        raise ModelValidationError(
            f"{spec.name}: the configured output width {configured} differs from {source}, "
            f"{width}; the output width follows the task and the data, so leave it unset"
        )
    return int(width)
