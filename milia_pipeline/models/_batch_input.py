"""The ``batch`` vector belongs to the module that pools by graph, whatever the model it wraps accepts.

``GraphLevelModelWrapper`` turns node outputs into one row per graph with ``batch`` (PyG's
``global_*_pool(x, batch)``; without it PyG pools every row into one graph). The model it wraps
may not take ``batch`` at all (PyG ``PMLP.forward(x, edge_index=None)``), so callers must not
decide from the wrapped model's signature whether ``batch`` is passed.

The wrapper declares ``consumes_batch = True`` on its class (the same explicit opt-in as PA-1d's
``accepts_num_graphs``); the Trainer and the Predictor pass ``batch`` to a model whose class
declares it, and the wrapper forwards ``batch`` only to a model whose ``forward`` accepts it.

Atomic numbers ``z`` and positions ``pos`` follow one declared rule as well
(:func:`position_routing`, :func:`position_kwargs`): a model gets them when a network inside it
declares ``requires_positions``, whatever its class is called, in training and at serving.
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass
from typing import Any

from torch import nn

_KEYWORD_KINDS = (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)


def consumes_batch(module: Any) -> bool:
    """True when ``module``'s class declares that it consumes ``batch`` (``consumes_batch = True``).

    Read from the class (``is True``), so proxies whose every attribute is truthy (mocks) do not
    qualify. Pass the module without a ``torch.compile`` wrapper.
    """
    return getattr(type(module), "consumes_batch", False) is True


def forward_accepts(module: Any, name: str) -> bool:
    """True when ``module.forward`` accepts keyword ``name`` (a named parameter or ``**kwargs``).

    Resolved once by the caller (at construction), not per call: signature introspection is
    Python-level work that a traced forward (``torch.export``) should not repeat.
    """
    try:
        parameters = inspect.signature(module.forward).parameters.values()
    except (AttributeError, TypeError, ValueError):
        return False
    return any(
        p.kind is inspect.Parameter.VAR_KEYWORD or (p.name == name and p.kind in _KEYWORD_KINDS)
        for p in parameters
    )


@dataclass(frozen=True)
class PositionRouting:
    """Whether a model gets atomic numbers ``z`` and positions ``pos``, and how it is called.

    The one rule of the Trainer and the Predictor (training and serving route a molecule the same
    way): resolved once per model by :func:`position_routing`, applied per batch by
    :func:`position_kwargs`.

    Attributes:
        required: A network inside the model declares ``requires_positions`` (an ensemble or a
            composition requires positions when one of its members does).
        direct: The innermost network itself is the 3D model (``forward(z, pos, batch)``): it is
            called by keyword, with no node features or edge index.
        name: The model's class, for messages.
    """

    required: bool
    direct: bool
    name: str


NO_POSITIONS = PositionRouting(required=False, direct=False, name="")


def innermost_network(module: Any) -> Any:
    """The network inside MILIA's wrappers (``.model`` chain): the wrapped model, else ``module``."""
    while isinstance(getattr(module, "model", None), nn.Module) and module.model is not module:
        module = module.model
    return module


def position_routing(model: Any) -> PositionRouting:
    """Resolve, once per model, whether it gets ``z`` and ``pos`` (:class:`PositionRouting`).

    Read from the declarations (``input_contract.model_requires_positions``: each network's
    attached capabilities, else its class's forward signature), never from class names. A model
    that requires positions but whose called module accepts neither keyword is refused here.

    Raises:
        ValueError: The model requires positions and its ``forward`` accepts no ``z`` or ``pos``.
    """
    from milia_pipeline.models.capabilities import attached_capabilities, requires_positions
    from milia_pipeline.models.input_contract import model_requires_positions
    from milia_pipeline.models.training.module_utils import unwrap_compiled

    module = unwrap_compiled(model)
    # A real module (its own `_modules` dict, as `unwrap_compiled` checks): proxies route nothing
    if not isinstance(getattr(module, "_modules", None), dict) or not isinstance(module, nn.Module):
        return NO_POSITIONS
    if not model_requires_positions(module):
        return NO_POSITIONS
    name = type(module).__name__
    missing = [key for key in ("z", "pos") if not forward_accepts(module, key)]
    if missing:
        raise ValueError(
            f"{name} contains a network that requires atomic numbers and positions, but its "
            f"forward accepts no {', '.join(repr(key) for key in missing)}"
        )
    inner = innermost_network(module)
    capabilities = attached_capabilities(inner)
    direct = (
        capabilities.requires_positions
        if capabilities is not None
        else requires_positions(type(inner))
    )
    return PositionRouting(required=True, direct=bool(direct), name=name)


def position_kwargs(routing: PositionRouting, data: Any) -> dict[str, Any]:
    """``{"z": data.z, "pos": data.pos}`` for a model that requires positions, else ``{}``.

    ``pos`` travels only with ``z``: a model that does not require positions gets neither, in
    training and at serving alike.

    Raises:
        ValueError: The model requires positions and ``data`` has no ``z`` or no ``pos``, raised
            before the model is called (never skipped).
    """
    if not routing.required:
        return {}
    missing = [key for key in ("z", "pos") if getattr(data, key, None) is None]
    if missing:
        raise ValueError(
            f"{routing.name} requires atomic numbers 'z' and positions 'pos'; the data has no "
            f"{' and no '.join(repr(key) for key in missing)}"
        )
    return {"z": data.z, "pos": data.pos}
