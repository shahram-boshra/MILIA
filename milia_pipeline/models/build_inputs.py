"""The build inputs of a network that a rebuild without data cannot derive again.

The factory derives some constructor inputs from the sample graph when it builds a network: the
input width (``in_channels``), the width of the edge features a network requires (``edge_dim``,
PyG ``AttentiveFP``), PyG ``PNA``'s degree histogram (``deg``), the width of an output the network
does not declare (measured), and, in a sequential or hierarchical ensemble, each member's widths
as chained from the member before. A checkpoint is rebuilt without a sample graph, so each input
is recorded on the network where it is derived (:func:`record_build_inputs`) and written to the
checkpoint's ``hyperparameters_values``; the rebuild takes the recorded value instead of deriving
or guessing it, and a strict ``load_state_dict`` then proves the rebuilt model is the one trained.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
from torch import nn

__all__ = [
    "MEMBERS_KEY",
    "OUTPUT_WIDTH_KEY",
    "RECIPE_KEYS",
    "record_build_inputs",
    "recorded_build_inputs",
]

OUTPUT_WIDTH_KEY = "output_width"
"""The width of a network's primary output, measured on the sample graph when the network neither
declares it (``OutputSpec.width``) nor takes ``out_channels``."""

MEMBERS_KEY = "member_build_inputs"
"""An ensemble's record: each member's build inputs, in build order."""

RECIPE_KEYS = ("in_channels", "hidden_channels", "out_channels", "num_layers", "edge_dim", "deg")
"""The constructor inputs recorded for every network the factory builds: its widths, and the inputs
derived from the data (``edge_dim``, ``deg``)."""

_ATTRIBUTE = "_milia_build_inputs"


def _recordable(value: Any) -> Any:
    """``value`` as a checkpoint records it: a tensor as a list (PyG ``PNA``'s ``deg``)."""
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, list | tuple):
        return [_recordable(item) for item in value]
    if isinstance(value, Mapping):
        return {key: _recordable(item) for key, item in value.items()}
    return value


def record_build_inputs(model: nn.Module, inputs: Mapping[str, Any]) -> None:
    """Add ``inputs`` to the build inputs recorded on ``model`` (a plain attribute: never in a
    ``state_dict``). Values are stored as a checkpoint records them (tensors as lists)."""
    recorded = dict(recorded_build_inputs(model))
    recorded.update({key: _recordable(value) for key, value in inputs.items()})
    object.__setattr__(model, _ATTRIBUTE, recorded)


def recorded_build_inputs(model: Any) -> dict[str, Any]:
    """The build inputs recorded on ``model`` itself, else ``{}`` (a ``torch.compile`` wrapper is
    looked through)."""
    module = getattr(model, "_orig_mod", model)
    value = vars(module).get(_ATTRIBUTE) if hasattr(module, "__dict__") else None
    return dict(value) if isinstance(value, dict) else {}
