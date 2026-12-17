"""One call plan per built model: which data inputs it takes, through which method, and which output.

Every caller of a model (the ``Trainer``, the ``Predictor``, the graph and edge wrappers, the
ensembles and stacks for each member, export) reads its :class:`CallPlan` and calls it by keyword.
The plan is resolved once, when the model is built, from declarations:

- a network built by the factory: its attached capabilities (``capabilities.attach_capabilities``,
  resolved for the hyperparameters it was built with: PyG ``GAT`` and ``PNA`` accept edge
  features only with ``edge_dim``); a network without them: its class's declared capabilities,
  else ``default_capabilities`` (an undeclared plugin);
- a network whose primary output comes from another method (PyG graph autoencoders: ``encode``):
  its registered :class:`EntryPoint`;
- a MILIA wrapper or composition: its class's ``milia_call_plan`` (the inputs of its members,
  plus what it consumes itself: ``batch`` and ``num_graphs`` to pool, ``edge_label_index`` to
  decode).

No caller reads a forward signature per call, tries calling conventions in turn, or matches
error messages. Data that lacks an input the plan names is refused before the call, naming it.

The plan is recorded in the checkpoint (``model_info["call_plan"]``, versioned) and compared with
the rebuilt model's at load; a checkpoint written before plans existed has its plan derived once
at load from its record (:func:`follow_edge_feature_record`).
"""

from __future__ import annotations

import inspect
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from torch import nn

from milia_pipeline.models.capabilities import ModelCapabilityError

__all__ = [
    "CALL_INPUTS",
    "CALL_PLAN_VERSION",
    "CallPlan",
    "EntryPoint",
    "attach_call_plan",
    "call_plan",
    "combined_inputs",
    "follow_edge_feature_record",
    "network_plan",
    "refresh_call_plans",
    "register_entry_point",
]

CALL_PLAN_VERSION = 1
"""Version of the recorded plan (``CallPlan.to_record``); a record of another version is refused."""

CALL_INPUTS = (
    "x",
    "z",
    "pos",
    "edge_index",
    "edge_attr",
    "batch",
    "num_graphs",
    "edge_label_index",
)
"""Every data input a plan can name, in the order plans list them."""

_OPTIONAL = frozenset({"batch", "num_graphs", "edge_label_index"})
"""Inputs passed only when the data has them: ``batch`` and ``num_graphs`` (a single graph has
neither), ``edge_label_index`` (without it an edge decoder scores the graph's own edges)."""

_ATTRIBUTE = "_milia_call_plan"


@dataclass(frozen=True)
class CallPlan:
    """How a built model is called.

    Attributes:
        inputs: The data inputs passed, by keyword, in :data:`CALL_INPUTS` order.
        entry: The method called: ``"forward"`` (the module is called), or another method of the
            network (``"encode"``).
        output: The tuple element that is the primary output (a forward returning several:
            PyG ViSNet's energy and forces), else ``None``: the output as returned.
        network: The model's class, for messages.
        version: :data:`CALL_PLAN_VERSION`.
    """

    inputs: tuple[str, ...]
    entry: str = "forward"
    output: int | None = None
    network: str = ""
    version: int = CALL_PLAN_VERSION

    def __post_init__(self) -> None:
        unknown = [name for name in self.inputs if name not in CALL_INPUTS]
        if unknown:
            raise ModelCapabilityError(
                f"CallPlan of {self.network or 'a model'} names unknown inputs {unknown}; known: "
                f"{', '.join(CALL_INPUTS)}"
            )
        ordered = tuple(name for name in CALL_INPUTS if name in self.inputs)
        if ordered != tuple(self.inputs):
            object.__setattr__(self, "inputs", ordered)

    def takes(self, name: str) -> bool:
        """Whether the plan passes input ``name``."""
        return name in self.inputs

    def without(self, *names: str) -> CallPlan:
        """This plan without ``names``."""
        return CallPlan(
            tuple(name for name in self.inputs if name not in names),
            self.entry,
            self.output,
            self.network,
        )

    def kwargs(self, source: Any) -> dict[str, Any]:
        """The keyword arguments for one call, read from ``source`` (a PyG batch, or a mapping).

        Raises:
            ValueError: ``source`` has no value for an input the model needs (``x``, ``z``,
                ``pos``, ``edge_index``, ``edge_attr``), raised before the call.
        """
        found: dict[str, Any] = {}
        missing = []
        for name in self.inputs:
            value = _value(source, name)
            if value is None:
                if name not in _OPTIONAL:
                    missing.append(name)
                continue
            found[name] = value
        if missing:
            raise ValueError(
                f"{self.network or 'The model'} takes {', '.join(repr(n) for n in missing)}; the "
                f"data has no {' and no '.join(repr(n) for n in missing)}"
            )
        return found

    def select(self, result: Any) -> Any:
        """The primary output from what the entry method returned.

        Raises:
            ModelCapabilityError: A tuple from a network whose plan names no output element (its
                capabilities declare one output): taking an element MILIA cannot identify would
                train on the wrong quantity.
        """
        if not isinstance(result, tuple):
            return result
        if self.output is None or not 0 <= self.output < len(result):
            raise ModelCapabilityError(
                f"{self.network or 'The model'} returned a tuple of {len(result)}, but its "
                "capabilities declare one output; declare its outputs with a milia_capabilities "
                "classmethod (milia_pipeline.models.capabilities)"
            )
        return result[self.output]

    def call(self, module: nn.Module, source: Any) -> Any:
        """Call ``module`` as planned on the inputs in ``source``; return the primary output."""
        return self.select(self.method(module)(**self.kwargs(source)))

    def method(self, module: nn.Module) -> Callable[..., Any]:
        """The callable of ``module`` the plan enters through (the module itself for forward)."""
        if self.entry == "forward":
            return module
        return getattr(_eager(module), self.entry)

    def to_record(self) -> dict[str, Any]:
        """The plan as checkpoints record it (JSON)."""
        return {
            "version": self.version,
            "inputs": list(self.inputs),
            "entry": self.entry,
            "output": self.output,
            "network": self.network,
        }

    @classmethod
    def from_record(cls, record: Mapping[str, Any]) -> CallPlan:
        """The plan a checkpoint recorded.

        Raises:
            ModelCapabilityError: The record is of another version or malformed.
        """
        if not isinstance(record, Mapping) or record.get("version") != CALL_PLAN_VERSION:
            raise ModelCapabilityError(
                f"Recorded call plan of version {getattr(record, 'get', lambda _: None)('version')!r}"
                f"; this MILIA reads version {CALL_PLAN_VERSION}"
            )
        inputs = record.get("inputs")
        output = record.get("output")
        if not isinstance(inputs, list | tuple) or not all(isinstance(n, str) for n in inputs):
            raise ModelCapabilityError(f"Recorded call plan has malformed inputs: {inputs!r}")
        if output is not None and (not isinstance(output, int) or isinstance(output, bool)):
            raise ModelCapabilityError(f"Recorded call plan has a malformed output: {output!r}")
        return cls(
            tuple(inputs),
            str(record.get("entry", "forward")),
            output,
            str(record.get("network", "")),
        )


def _value(source: Any, name: str) -> Any:
    value = source.get(name) if isinstance(source, Mapping) else getattr(source, name, None)
    if name == "num_graphs" and not (isinstance(value, int) and not isinstance(value, bool)):
        return None  # only a real count is trusted (a collated Batch's Python int)
    return value


def _eager(module: Any) -> Any:
    from milia_pipeline.models.training.module_utils import unwrap_compiled

    return unwrap_compiled(module)


def combined_inputs(*groups: Iterable[str]) -> tuple[str, ...]:
    """The union of input names, in :data:`CALL_INPUTS` order."""
    names = {name for group in groups for name in group}
    return tuple(name for name in CALL_INPUTS if name in names)


# --- entry points: networks whose primary output another method returns ---------------------------
@dataclass(frozen=True)
class EntryPoint:
    """The method a network's primary output comes from, and where its inputs are declared.

    Attributes:
        method: The method called (``"encode"``).
        inputs: The inputs it takes, when declared here; ``None``: those of ``inputs_from``.
        inputs_from: The submodule the method passes its inputs to (PyG ``GAE.encode(*args,
            **kwargs)`` calls ``self.encoder``), whose plan names them.
        output: The tuple element the method returns as the primary output, else ``None``.
    """

    method: str
    inputs: tuple[str, ...] | None = None
    inputs_from: str | None = None
    output: int | None = None

    def __post_init__(self) -> None:
        if (self.inputs is None) == (self.inputs_from is None):
            raise ModelCapabilityError(
                "EntryPoint declares its inputs either directly (inputs) or by the submodule it "
                "passes them to (inputs_from), not both or neither"
            )


_ENTRY_POINTS: dict[str, EntryPoint] = {}


def register_entry_point(target: str, entry: EntryPoint) -> None:
    """Declare the entry point of the class at dotted path ``target`` and its subclasses."""
    if not isinstance(entry, EntryPoint):
        raise ModelCapabilityError(f"register_entry_point needs an EntryPoint, got {entry!r}")
    _ENTRY_POINTS[target] = entry


def _entry_point(model_class: type) -> EntryPoint | None:
    for cls in model_class.__mro__:
        entry = _ENTRY_POINTS.get(f"{cls.__module__}.{cls.__qualname__}")
        if entry is not None:
            return entry
    return None


def _names_parameter(module: Any, name: str) -> bool:
    """Whether the forward names parameter ``name`` (``**kwargs`` does not count: a variadic
    forward may hand its keywords to a module that rejects them)."""
    try:
        parameter = inspect.signature(module.forward).parameters.get(name)
    except (AttributeError, TypeError, ValueError):
        return False
    return parameter is not None and parameter.kind in (
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
        inspect.Parameter.KEYWORD_ONLY,
    )


def _accepts_keyword(module: Any, name: str) -> bool:
    try:
        parameters = inspect.signature(module.forward).parameters.values()
    except (AttributeError, TypeError, ValueError):
        return False
    return any(
        p.kind is inspect.Parameter.VAR_KEYWORD
        or (
            p.name == name
            and p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
        )
        for p in parameters
    )


def network_plan(module: nn.Module) -> CallPlan:
    """The plan of a network (not a MILIA wrapper or composition), from its declarations.

    Inputs: ``z`` and ``pos`` for a network that requires positions, else ``x``, ``edge_index``
    when it reads the graph's edges, ``edge_attr`` when it accepts edge features as built; and
    ``batch`` and ``edge_label_index`` when its forward names them. Output: element 0 when its
    capabilities declare several outputs.

    Raises:
        ModelCapabilityError: The capabilities say the network takes edge features or positions
            but its forward accepts none.
    """
    from milia_pipeline.models.capabilities import attached_capabilities, get_model_capabilities

    module = _eager(module)
    name = type(module).__name__
    capabilities = attached_capabilities(module) or get_model_capabilities(type(module))
    output = 0 if len(capabilities.outputs) > 1 else None
    entry = _entry_point(type(module))
    if entry is not None:
        if entry.inputs is not None:
            inputs = entry.inputs
        else:
            inner = getattr(module, entry.inputs_from, None)
            if not isinstance(inner, nn.Module):
                raise ModelCapabilityError(
                    f"{name}.{entry.method} passes its inputs to {entry.inputs_from!r}, which it "
                    "does not have"
                )
            inputs = call_plan(inner).inputs
        return CallPlan(tuple(inputs), entry.method, entry.output, name)
    if capabilities.requires_positions:
        inputs = ["z", "pos"]
    else:
        inputs = ["x"]
        if capabilities.uses_graph_structure:
            inputs.append("edge_index")
        if capabilities.accepts_edge_attr:
            inputs.append("edge_attr")
        if _member_requires_positions(module):
            # An undeclared module holding a network that requires positions (a plugin's own
            # composition) passes them on: it takes them too
            inputs.extend(("z", "pos"))
    # Optional inputs a forward takes by name: the batch vector, and the pairs to score for a
    # network that decodes edges itself
    inputs.extend(name for name in ("batch", "edge_label_index") if _names_parameter(module, name))
    refused = [n for n in inputs if not _accepts_keyword(module, n)]
    if refused:
        raise ModelCapabilityError(
            f"{name}'s capabilities name {', '.join(repr(n) for n in refused)}, but its forward "
            "accepts no such keyword"
        )
    return CallPlan(tuple(inputs), "forward", output, name)


def _member_requires_positions(module: nn.Module) -> bool:
    """Whether a network inside ``module`` (not ``module`` itself) requires positions, read from
    each one's capabilities (``input_contract.model_requires_positions``)."""
    from milia_pipeline.models.input_contract import model_requires_positions

    if not isinstance(getattr(module, "_modules", None), dict):
        return False  # not a module holding others (a stand-in)
    return any(
        model_requires_positions(child)
        for child in module.children()
        if isinstance(getattr(child, "_modules", None), dict)
    )


def attach_call_plan(model: nn.Module, plan: CallPlan) -> None:
    """Record ``plan`` on ``model`` (a plain attribute: never in a ``state_dict``)."""
    if not isinstance(plan, CallPlan):
        raise ModelCapabilityError(f"attach_call_plan needs a CallPlan, got {type(plan).__name__}")
    object.__setattr__(_eager(model), _ATTRIBUTE, plan)


def call_plan(model: Any) -> CallPlan:
    """The plan of ``model``: attached to it, else its class's ``milia_call_plan`` (a MILIA wrapper
    or composition), else :func:`network_plan`. A ``torch.compile`` wrapper is looked through."""
    module = _eager(model)
    attached = vars(module).get(_ATTRIBUTE) if hasattr(module, "__dict__") else None
    if isinstance(attached, CallPlan):
        return attached
    declare = getattr(type(module), "milia_call_plan", None)
    if callable(declare):
        return declare(module)
    return network_plan(module)


def refresh_call_plans(model: nn.Module) -> CallPlan:
    """Resolve again the plans every MILIA wrapper and composition inside ``model`` holds for its
    members (innermost first), after their networks' capabilities changed; returns the model's.

    A wrapper or composition holds its members' plans from construction
    (``resolve_call_plans``); a plan attached to ``model`` itself is replaced.
    """
    module = _eager(model)
    for child in reversed(list(module.modules())):
        resolve = getattr(type(child), "resolve_call_plans", None)
        if callable(resolve):
            resolve(child)
    if hasattr(module, "__dict__"):
        vars(module).pop(_ATTRIBUTE, None)
    plan = call_plan(module)
    attach_call_plan(module, plan)
    return plan


def follow_edge_feature_record(model: nn.Module) -> tuple[str, ...]:
    """Run a model from a checkpoint without a call plan as it was trained, when its record says
    it used no edge features (``uses_edge_features: false``).

    Before call plans, training withheld edge features from such a model wherever its forward
    makes them optional (``edge_attr=None``: PyG ``GAT``, ``PNA``), and passed them where it
    requires them (PyG ``AttentiveFP``), the calling convention that fit. Each network that
    accepts them optionally gets capabilities without them; the plans are resolved again.
    Returns the classes changed.
    """
    from dataclasses import replace

    from milia_pipeline.models.capabilities import attach_capabilities, attached_capabilities

    changed = []
    for module in _eager(model).modules():
        capabilities = attached_capabilities(module)
        if capabilities is None or not capabilities.accepts_edge_attr:
            continue
        try:
            parameter = inspect.signature(module.forward).parameters.get("edge_attr")
        except (TypeError, ValueError):
            parameter = None
        if parameter is not None and parameter.default is inspect.Parameter.empty:
            continue  # required: training passed them
        attach_capabilities(module, replace(capabilities, accepts_edge_attr=False))
        changed.append(type(module).__name__)
    if changed:
        refresh_call_plans(model)
    return tuple(changed)
