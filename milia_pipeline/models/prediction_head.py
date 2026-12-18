"""The prediction head MILIA adds to a network whose own last layer cannot be trained on.

Some networks end in a layer that suits the task they were written for but bounds what MILIA
trains on (``capabilities.HEAD_REASONS``): PyG ``Polynormer`` and ``SGFormer`` return
log-probabilities (``log_softmax``), ``NeuralFingerprint`` a sum of softmax readouts (a molecular
fingerprint), and ``GIN`` and ``EdgeCNN`` without jumping knowledge pass their output through
``out_channels`` activations. A network declares it (``ModelCapabilities.head``, the reason); the
factory then builds it at its hidden width and adds a trainable
``Linear(hidden_channels, out_channels)`` on its primary output. The network becomes an encoder
and the head its predictor: Duvenaud et al. (NeurIPS 2015) feed neural fingerprints to a
fully-connected network, and Chemprop's MPNN is message passing, aggregation and a predictor,
trained end to end.

The head belongs to the network. ``attach_prediction_head`` gives the built network a subclass of
its own class whose ``forward`` applies ``prediction_head`` to the primary output, the way
``torch.nn.utils.parametrize`` injects a subclass into a parametrized module. The network keeps
its forward signature, capabilities and representation paths, so nothing that reads them changes,
and the head runs wherever the network is called: graph pooling and edge decoding read its
output, an ensemble member is a headed network, and an exported model contains it. As with a
parametrized module, the network is serialized through ``state_dict`` only.

The head's state is recorded with the hyperparameters (``HEAD_KEY``): the reason for a network
built with a head, ``None`` for one built without, a list in build order for an ensemble's
members. A rebuild builds as recorded. A record without it predates the head and is rebuilt
without one (``as_trained_head``).
"""

from __future__ import annotations

import inspect
from collections.abc import Iterator, Mapping
from dataclasses import replace
from typing import Any

from torch import nn

from milia_pipeline.models.capabilities import (
    ModelCapabilities,
    RepresentationSpec,
    attached_capabilities,
)

__all__ = [
    "HEAD_KEY",
    "HEAD_MODULE",
    "as_trained_head",
    "attach_prediction_head",
    "ensemble_record",
    "head_for",
    "headed_parameters",
    "is_declared",
    "member_head",
    "prediction_head_reason",
    "recorded_heads",
    "record_member_heads",
    "unheaded_networks",
    "with_head_representation",
]

HEAD_KEY = "head"
"""Hyperparameter that records the head a model was built with (absent: follow the declaration)."""

HEAD_MODULE = "prediction_head"
"""Name of the head submodule in a headed network (its ``state_dict`` keys start with it)."""

_REASON_ATTRIBUTE = "_milia_head_reason"
_MEMBER_HEADS_ATTRIBUTE = "_milia_member_heads"
_DECLARED = object()
_HEADED_CLASSES: dict[type, type] = {}


def _headed_class(cls: type) -> type:
    """The subclass of ``cls`` whose ``forward`` applies the prediction head (one per class)."""
    headed = _HEADED_CLASSES.get(cls)
    if headed is not None:
        return headed

    def forward(self: nn.Module, *args: Any, **kwargs: Any) -> Any:
        result = cls.forward(self, *args, **kwargs)
        head = getattr(self, HEAD_MODULE)
        if isinstance(result, tuple):
            return (head(result[0]), *result[1:])
        return head(result)

    # Callers bind inputs by the network's own parameter names
    forward.__signature__ = inspect.signature(cls.forward)  # type: ignore[attr-defined]
    namespace: dict[str, Any] = {
        "forward": forward,
        "__module__": __name__,
        "__qualname__": f"{cls.__qualname__}WithPredictionHead",
        "__doc__": cls.__doc__,
    }
    if callable(getattr(cls, "reset_parameters", None)):

        def reset_parameters(self: nn.Module) -> None:
            cls.reset_parameters(self)
            getattr(self, HEAD_MODULE).reset_parameters()

        namespace["reset_parameters"] = reset_parameters
    # The class name stays the network's: messages, logs and records name the network
    headed = type(cls.__name__, (cls,), namespace)
    _HEADED_CLASSES[cls] = headed
    return headed


def attach_prediction_head(
    model: nn.Module, reason: str, in_channels: int, out_channels: int
) -> None:
    """Add a trainable ``Linear(in_channels, out_channels)`` on ``model``'s primary output.

    ``model`` was built with ``out_channels=in_channels`` (``headed_parameters``). Its class
    becomes a subclass that applies ``prediction_head`` in ``forward``; ``out_channels`` then
    reports the width the network returns.
    """
    if prediction_head_reason(model) is not None:
        raise ValueError(f"{type(model).__name__} already has a prediction head")
    model.__class__ = _headed_class(type(model))
    model.add_module(HEAD_MODULE, nn.Linear(in_channels, out_channels))
    object.__setattr__(model, _REASON_ATTRIBUTE, reason)
    model.out_channels = out_channels


def prediction_head_reason(model: Any) -> str | None:
    """The reason ``model`` was built with a prediction head, or ``None`` when it was not."""
    module = getattr(model, "_orig_mod", model)
    value = vars(module).get(_REASON_ATTRIBUTE) if hasattr(module, "__dict__") else None
    return value if isinstance(value, str) else None


def headed_parameters(hyperparameters: Mapping[str, Any], model_name: str) -> dict[str, Any]:
    """The constructor parameters of a network built for a head: ``out_channels`` = hidden width.

    Raises:
        ValueError: ``hidden_channels`` or ``out_channels`` is not a positive integer.
    """
    widths = {key: hyperparameters.get(key) for key in ("hidden_channels", "out_channels")}
    for key, value in widths.items():
        if not isinstance(value, int) or isinstance(value, bool) or value < 1:
            raise ValueError(
                f"{model_name} is built with a prediction head, which needs {key} as a positive "
                f"integer; got {value!r}"
            )
    return {**hyperparameters, "out_channels": widths["hidden_channels"]}


def head_for(
    capabilities: ModelCapabilities, hyperparameters: Mapping[str, Any], model_name: str
) -> str | None:
    """The head to build: as recorded under ``HEAD_KEY``, else as the network declares.

    Raises:
        ValueError: The recorded value is neither ``None`` nor one of ``RECORDED_HEADS``.
    """
    from milia_pipeline.models.capabilities import RECORDED_HEADS

    recorded = hyperparameters.get(HEAD_KEY, _DECLARED)
    if recorded is _DECLARED:
        return capabilities.head
    if recorded is None or recorded in RECORDED_HEADS:
        return recorded
    raise ValueError(
        f"{model_name}: {HEAD_KEY}={recorded!r} is not a recorded prediction head (None or one "
        f"of {RECORDED_HEADS})"
    )


def with_head_representation(capabilities: ModelCapabilities) -> ModelCapabilities:
    """The capabilities of the headed network, with its representation in a fixed precedence.

    1. The site the network declares (``capabilities.representation``) is kept, so its records
       stay comparable with those of the network built without a head.
    2. Failing that, the head's input, at the level of the network's primary output: the last
       hidden layer the head reads, the latent space the representation is defined as (Janet et
       al., Chem. Sci. 2019). A node-level one is averaged per molecule like any other
       (``representation.molecule_blocks``). Today this is NeuralFingerprint (its fingerprint,
       graph level) and GIN or EdgeCNN with one layer (the convolution's output, node level).
    3. Otherwise none. This function is only called for a network built with a head; one built
       without keeps its declaration, so a one-layer GCN or GAT, whose only layer maps the input
       features to the output, still has none.

    The site is verified like any declared one (``check_model_capabilities``: runs once per
    forward, finite, 2-D, not the input features).
    """
    if capabilities.representation is not None:
        return capabilities
    level = capabilities.primary.level
    return replace(capabilities, representation=RepresentationSpec(HEAD_MODULE, "input", level))


def member_head(recorded: Any, index: int) -> Any:
    """The ``HEAD_KEY`` value for an ensemble's member ``index`` from the ensemble's record.

    Returns ``_DECLARED`` (nothing to pass) when the ensemble records nothing.

    Raises:
        ValueError: A recorded list has no entry for the member.
    """
    if recorded is _DECLARED:
        return _DECLARED
    if isinstance(recorded, list | tuple):
        if index >= len(recorded):
            raise ValueError(
                f"the ensemble records {len(recorded)} member prediction heads; member {index} "
                "has none"
            )
        return recorded[index]
    return recorded


def ensemble_record(hyperparameters: Mapping[str, Any]) -> Any:
    """The ensemble's ``HEAD_KEY`` value, ``_DECLARED`` when absent (for ``member_head``)."""
    return hyperparameters.get(HEAD_KEY, _DECLARED)


def is_declared(value: Any) -> bool:
    """True when ``value`` is ``member_head``'s "nothing recorded"."""
    return value is _DECLARED


def record_member_heads(ensemble: nn.Module, heads: list[str | None]) -> None:
    """Record on a built ensemble the heads of its members, in build order."""
    object.__setattr__(ensemble, _MEMBER_HEADS_ATTRIBUTE, list(heads))


def recorded_heads(model: nn.Module) -> str | None | list[str | None]:
    """The ``HEAD_KEY`` value a model's record holds: its members' heads for an ensemble, else
    its network's head (``None`` without one)."""
    for module in model.modules():
        heads = vars(module).get(_MEMBER_HEADS_ATTRIBUTE)
        if isinstance(heads, list):
            return list(heads)
    for module in model.modules():
        if attached_capabilities(module) is not None:
            return prediction_head_reason(module)
    return None


def as_trained_head(hyperparameters: Mapping[str, Any]) -> tuple[dict[str, Any], bool]:
    """The hyperparameters that rebuild a checkpoint's networks as they were trained.

    A record with ``HEAD_KEY`` rebuilds as recorded. One without it predates the prediction head:
    every network is rebuilt without one. Returns the hyperparameters and whether the record
    predates the head.
    """
    result = dict(hyperparameters)
    if HEAD_KEY in result:
        return result, False
    result[HEAD_KEY] = None
    return result, True


def unheaded_networks(model: nn.Module) -> Iterator[tuple[str, str]]:
    """``(network class name, reason)`` for each network that declares a head but has none."""
    for module in model.modules():
        capabilities = attached_capabilities(module)
        if (
            capabilities is not None
            and capabilities.head is not None
            and prediction_head_reason(module) is None
        ):
            yield type(module).__name__, capabilities.head
