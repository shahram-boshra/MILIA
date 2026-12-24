"""``torch.export`` capture of MILIA models, shared by the ONNX and ``.pt2`` exporters.

A MILIA graph model takes a batch of molecular graphs, whose node and edge counts change from
batch to batch. It is captured from a PyG ``Data``/``Batch`` example with positional tensor
inputs, the ones its call plan names (``models/call_plan.py``: ``x`` or ``z`` and ``pos``,
``edge_index``, ``edge_attr`` for a model that takes edge features, ``batch``,
``edge_label_index`` for an edge decoder when the example has the pairs), with dynamic node, edge
and pair dimensions, so the exported program accepts any batch and is called as MILIA's
``Trainer`` and ``Predictor`` call the model.

Capture runs ``torch.export`` in strict mode (TorchDynamo) first: it keeps the graph count, which
depends on the values of ``batch``, symbolic. Non-strict tracing raises on it
(``GuardOnDataDependentSymNode`` in PyG's scatter), so it is only the fallback. A model neither
mode can capture raises ``ExportError`` naming each attempt's cause.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
import torch.nn as nn
from torch.export import Dim

from milia_pipeline.exceptions import ExportError, ExportRefusedError
from milia_pipeline.models._graph_trace import is_graph_model
from milia_pipeline.models.call_plan import CallPlan, call_plan


class GraphModelInputs(nn.Module):
    """A MILIA graph model with positional tensor inputs, which an exported program needs.

    Exported inputs are tensors: no PyG ``Data`` objects and no ``None``. The model is called
    through its call plan, by keyword, as MILIA's ``Trainer`` and ``Predictor`` call it.
    """

    def __init__(self, model: nn.Module, input_names: Sequence[str], plan: CallPlan):
        super().__init__()
        self.model = model
        self.input_names = tuple(input_names)
        self.plan = plan

    def forward(self, *tensors: torch.Tensor) -> torch.Tensor:
        named = dict(zip(self.input_names, tensors, strict=True))
        return self.plan.select(self.plan.method(self.model)(**named))


def graph_example_inputs(
    data: Any, plan: CallPlan
) -> tuple[tuple[str, ...], tuple[torch.Tensor, ...]]:
    """Input names and tensors of a PyG ``Data``/``Batch`` for a model called by ``plan``.

    The plan's inputs, in its order, except ``num_graphs`` (a Python int, not a tensor) and
    ``edge_label_index`` when the example has none (an edge decoder then scores the graph's own
    edges). A single ``Data`` gets an all-zero ``batch`` (one graph), so the exported model
    always takes a ``batch`` vector when its plan does.

    Raises:
        ExportError: The example lacks an input the plan names.
    """
    names: list[str] = []
    tensors: list[torch.Tensor] = []
    for name in plan.inputs:
        if name == "num_graphs":
            continue
        value = getattr(data, name, None)
        if name == "batch" and value is None:
            nodes = getattr(data, "x", None)
            nodes = nodes if nodes is not None else getattr(data, "z", None)
            if nodes is None:
                raise ExportError("Exporting a graph model needs an example with `x` or `z`")
            value = torch.zeros(nodes.size(0), dtype=torch.long)
        if value is None:
            if name == "edge_label_index":
                continue
            raise ExportError(
                f"Exporting {plan.network or 'the model'} needs an example with {name!r}: its "
                "call plan takes it"
            )
        names.append(name)
        tensors.append(value)
    return tuple(names), tuple(tensors)


_DYNAMIC_DIMS = {
    "x": (0, "num_nodes"),
    "z": (0, "num_nodes"),
    "pos": (0, "num_nodes"),
    "batch": (0, "num_nodes"),
    "edge_index": (1, "num_edges"),
    "edge_attr": (0, "num_edges"),
    "edge_label_index": (1, "num_pairs"),
}


def graph_dynamic_shapes(input_names: Sequence[str]) -> tuple[tuple[dict[int, Dim], ...]]:
    """``torch.export`` dynamic shapes for graph inputs: dynamic node, edge and pair counts."""
    dims = {label: Dim(label) for _, label in _DYNAMIC_DIMS.values()}
    return (
        tuple({_DYNAMIC_DIMS[name][0]: dims[_DYNAMIC_DIMS[name][1]]} for name in input_names),
    )  # one entry: the *tensors argument


def is_graph_data(example: Any) -> bool:
    """Whether ``example`` is a PyG ``Data``/``Batch``."""
    try:
        from torch_geometric.data.data import BaseData
    except ImportError:
        return False
    return isinstance(example, BaseData)


def prepare(
    model: nn.Module, example: Any, dynamic_shapes: Any = None
) -> tuple[nn.Module, tuple, tuple[str, ...] | None, Any]:
    """The module, positional arguments, input names and dynamic shapes to export.

    A graph model gets :class:`GraphModelInputs` around it and, unless ``dynamic_shapes`` is
    given, dynamic node and edge counts. Any other module is exported as it is, from a tensor or
    a tuple of tensors (input names ``None``).

    Raises:
        ExportError: A graph model with an example that is not a PyG ``Data``/``Batch``.
    """
    if is_graph_data(example):
        plan = call_plan(model)
        names, args = graph_example_inputs(example, plan)
        return (
            GraphModelInputs(model, names, plan).eval(),
            args,
            names,
            graph_dynamic_shapes(names) if dynamic_shapes is None else dynamic_shapes,
        )
    if is_graph_model(model):
        raise ExportError(
            "A graph model is exported from a PyG Data or Batch example (the inputs its call plan "
            "names become the exported inputs); a tensor example cannot describe a batch of "
            "graphs"
        )
    return model, example if isinstance(example, tuple) else (example,), None, dynamic_shapes


def refuse_if_declared(model: nn.Module, export_format: str, what: str) -> None:
    """Raise ``ExportRefusedError`` when ``model`` (or a network it holds) declares that it cannot
    be exported to ``export_format`` while an upstream limit holds (``capabilities.export_refusal``).
    """
    from milia_pipeline.models.capabilities import export_refusal

    reason = export_refusal(model, export_format)
    if reason is not None:
        raise ExportRefusedError(f"{what} refused: {reason}")


def capture(
    module: nn.Module, args: tuple, dynamic_shapes: Any, what: str
) -> torch.export.ExportedProgram:
    """``torch.export`` the module: strict (TorchDynamo) first, then non-strict.

    Each failed attempt is reported in the ``ExportError``, which names ``what`` failed.
    """
    failures = []
    for strict in (True, False):
        try:
            return torch.export.export(module, args, dynamic_shapes=dynamic_shapes, strict=strict)
        except Exception as exc:
            failures.append(f"strict={strict}: {first_line(exc)}")
    raise ExportError(
        f"{what} failed: torch.export could not capture the model ({'; '.join(failures)})"
    )


def first_line(exc: BaseException) -> str:
    """The cause line of an export error (``torch.export`` puts it after a header)."""
    lines = [line.strip() for line in str(exc).splitlines() if line.strip()]
    summary = next(
        (line for line in lines if line.startswith("<class ") or "Error" in line.split(":", 1)[0]),
        lines[0] if lines else type(exc).__name__,
    )
    location = next((line for line in lines if line.startswith("Caused by:")), None)
    return f"{summary} ({location})" if location else summary
