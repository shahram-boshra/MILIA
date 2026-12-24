"""Model capability tags: what a model produces and needs, and the tasks that follow from it.

A model's capabilities are typed annotations that MILIA reads instead of guessing from names
(the pattern of scikit-learn's estimator tags: "annotations of estimators that allow programmatic
inspection of their capabilities", which "can depend on estimator parameters"). They are resolved
for a model class and its hyperparameters, before the model is built, in this order:

1. the class's own declaration: a ``milia_capabilities(hyperparameters)`` classmethod (plugin
   models and MILIA's own models declare themselves this way);
2. a provider registered for the class or one of its bases (``register_capabilities``) - how MILIA
   describes third-party classes such as PyG's, whose outputs it cannot infer from a signature;
3. a default derived from the ``forward`` signature: per-node features.

The tasks a model supports are computed from its capabilities (``supported_tasks``), and
``check_model_capabilities`` builds a model and verifies its capabilities against its actual
outputs (the role of scikit-learn's ``check_estimator``): a declaration is checked, not trusted.

A model may also declare where its learned representation is (``RepresentationSpec``: the module,
whether its input or its output, and the level), which the applicability domain measures distances
in (``models/representation.py``). It is resolved like the rest: the ``representation`` of the
class's own ``milia_capabilities``, else a ``milia_representation(hyperparameters)`` classmethod,
else a provider registered for the class or a base (``register_representation``), else none. A
model without one has no applicability domain, never a substitute one.

A model whose own last layer cannot be trained on as MILIA's output declares why (``head``, one of
``HEAD_REASONS``): its output is log-probabilities, a sum of softmax readouts, or passes through
``out_channels`` activations. The factory then builds it at its hidden width with a trainable
prediction head (``models/prediction_head.py``), and ``check_model_capabilities`` proves the
reason on the model built without the head.
"""

from __future__ import annotations

import copy
import inspect
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Any, Literal

import torch

from .output_width import built_out_channels
from .task_spec import TASK_SPECS, known_task, task_names, task_spec

__all__ = [
    "GRAPH_TASKS",
    "NODE_TASKS",
    "EDGE_TASKS",
    "HEAD_LOG_PROBABILITIES",
    "HEAD_NARROW_LAST_LAYER",
    "HEAD_REASONS",
    "HEAD_TASK_WIDTH",
    "RECORDED_HEADS",
    "HEAD_SOFTMAX_READOUT",
    "OutputSpec",
    "RepresentationSpec",
    "EXPORT_FORMATS",
    "ExportRefusal",
    "export_refusal",
    "ModelCapabilities",
    "ModelCapabilityError",
    "register_capabilities",
    "register_representation",
    "get_model_capabilities",
    "supported_tasks",
    "refusal_reason",
    "TASK_TYPES",
    "EVERY_TASK",
    "DIFFERENTIATES_INPUTS",
    "check_model_capabilities",
    "default_capabilities",
    "requires_positions",
    "select_primary_output",
    "attach_capabilities",
    "attached_capabilities",
    "declared_capabilities",
    "output_level",
]

OutputLevel = Literal["node", "graph"]
OutputKind = Literal["features", "property", "vector", "embedding"]
RepresentationTap = Literal["input", "output"]
CapabilityProvider = Callable[[Mapping[str, Any]], "ModelCapabilities"]
RepresentationProvider = Callable[[Mapping[str, Any]], "RepresentationSpec | None"]

# Task lists, derived from the task specifications (``models/task_spec.py``): the only place a
# task's level and kind are declared
NODE_TASKS = task_names(level="node")
GRAPH_TASKS = task_names(level="graph")
EDGE_TASKS = task_names(level="edge")
# Tasks whose loss compares outputs with targets element by element (one value per output)
REGRESSION_TASKS = task_names(kind="regression")
# Single-label classification: class scores per row against one class per row
CLASSIFICATION_TASKS = task_names(kind="classification")
# Binary classification: one logit per row against a 0/1 label (a node pair is an edge or not)
BINARY_TASKS = task_names(kind="binary")
# Tasks whose loss compares outputs with class labels (cross-entropy, binary cross-entropy), not
# values: what a loss, a metric or an averaged output is checked against
LABEL_TASKS = (*CLASSIFICATION_TASKS, *BINARY_TASKS)
# Every task type a capability declaration can name (``ModelCapabilities.refusals``)
TASK_TYPES = tuple(TASK_SPECS)
# A refusal under this key covers every task type
EVERY_TASK = "*"

# Why a model that differentiates its outputs with respect to its inputs inside forward is refused
# (``ModelCapabilities.differentiates_inputs``), unless its declaration gives a reason of its own
DIFFERENTIATES_INPUTS = (
    "it differentiates its outputs with respect to its inputs inside forward (forces as the "
    "negative gradient of the energy), outputs meaningful only when energy and forces are trained "
    "together, which MILIA does not do (it predicts molecular properties); it also needs "
    "gradients where MILIA evaluates and predicts without them (torch.no_grad)"
)

# (level, kind) of the primary output -> the tasks it can serve.
# - node features: a representation per node; MILIA heads turn it into node predictions, pool it
#   into graph predictions, or decode node pairs into edge predictions.
# - graph property: one prediction per graph (the model pools internally); graph tasks only.
# - node vector: a physical vector per node (e.g. atomic forces); regressed per node, never pooled.
# - node embedding: a transductive embedding model (graph autoencoders, random-walk embeddings),
#   whose embeddings a pair decoder scores for link prediction.
_TASKS: dict[tuple[str, str], tuple[str, ...]] = {
    ("node", "features"): NODE_TASKS + GRAPH_TASKS + EDGE_TASKS,
    ("graph", "property"): GRAPH_TASKS,
    ("node", "vector"): ("node_regression",),
    ("node", "embedding"): ("link_prediction",),
}


# Why a model's own last layer cannot be what MILIA trains on (``ModelCapabilities.head``). Each is
# proved by ``check_model_capabilities`` on the model built without the head.
HEAD_LOG_PROBABILITIES = "its output is log-probabilities (log_softmax over the output channels)"
HEAD_SOFTMAX_READOUT = "its output sums softmax readouts (row sums are set by the graph)"
HEAD_NARROW_LAST_LAYER = "its last layer passes the output through out_channels activations"
HEAD_REASONS = (HEAD_LOG_PROBABILITIES, HEAD_SOFTMAX_READOUT, HEAD_NARROW_LAST_LAYER)
# Not declared by a network but found at build: its output width is set by its construction (no
# out_channels; PyG RECT_L returns its input width) and differs from a node task's width. The
# factory records it with the head so a rebuild builds it the same way (``prediction_head``).
HEAD_TASK_WIDTH = "its output width is fixed by its construction and differs from the task's"
RECORDED_HEADS = (*HEAD_REASONS, HEAD_TASK_WIDTH)


class ModelCapabilityError(ValueError):
    """A capability declaration is invalid, or a model does not behave as declared."""


EXPORT_FORMATS = ("pt2", "onnx")


@dataclass(frozen=True)
class ExportRefusal:
    """A format a model cannot be exported to while an upstream limit holds (declared, with why).

    ``reason`` names the cause and where it is tracked upstream. ``applies`` decides, when an
    export is requested, whether the limit still holds in the installed libraries (``None``:
    always). Built from a probe that exports a small instance of the same class, it lifts the
    refusal by itself once a PyG, pyg-lib or PyTorch release removes the limit, and the export then
    runs as for any model.
    """

    reason: str
    applies: Callable[[], bool] | None = field(default=None, compare=False)

    def __post_init__(self) -> None:
        if not isinstance(self.reason, str) or not self.reason.strip():
            raise ModelCapabilityError("ExportRefusal.reason must be a non-empty string")
        if self.applies is not None and not callable(self.applies):
            raise ModelCapabilityError("ExportRefusal.applies must be callable or None")


@dataclass(frozen=True)
class OutputSpec:
    """One output of a model's forward, in the order the forward returns them.

    Args:
        name: What the output is (e.g. ``"features"``, ``"energy"``, ``"forces"``).
        level: ``"node"`` (one row per node) or ``"graph"`` (one row per graph).
        kind: ``"features"``, ``"property"``, ``"vector"`` or ``"embedding"``.
        width: Size of the last dimension when the model fixes it (forces: 3), else ``None``.
    """

    name: str
    level: OutputLevel
    kind: OutputKind
    width: int | None = None


@dataclass(frozen=True)
class RepresentationSpec:
    """Where a model's learned representation is: one tensor taken during its forward.

    The representation is the hidden layer the model's prediction head reads (Janet et al.,
    Chem. Sci. 2019: the latent space after the last hidden layer). It is taken with a forward
    pre-hook (``site="input"``: the head's positional argument ``index``) or a forward hook
    (``site="output"``: the module's output, element ``index`` of a tuple), so ``module`` must be
    called through ``Module.__call__`` exactly once per forward; ``check_model_capabilities``
    verifies it.

    Args:
        module: Dotted path of the submodule from the model's root (``"lin2"``,
            ``"convs.-1"``); an integer part indexes a ``ModuleList``/``Sequential`` (negative
            from the end).
        site: ``"input"`` or ``"output"`` of that module.
        level: ``"node"`` (one row per atom) or ``"graph"`` (one row per molecule).
        index: Positional argument (``"input"``) or tuple element (``"output"``), default 0.
    """

    module: str
    site: RepresentationTap
    level: OutputLevel
    index: int = 0

    def __post_init__(self) -> None:
        parts = self.module.split(".") if isinstance(self.module, str) else []
        if not parts or not all(parts):
            raise ModelCapabilityError(
                f"RepresentationSpec.module must be a dotted path, got {self.module!r}"
            )
        if self.site not in ("input", "output"):
            raise ModelCapabilityError(
                f"RepresentationSpec.site must be 'input' or 'output', got {self.site!r}"
            )
        if self.level not in ("node", "graph"):
            raise ModelCapabilityError(
                f"RepresentationSpec.level must be 'node' or 'graph', got {self.level!r}"
            )
        if not isinstance(self.index, int) or isinstance(self.index, bool) or self.index < 0:
            raise ModelCapabilityError(
                f"RepresentationSpec.index must be a non-negative integer, got {self.index!r}"
            )


@dataclass(frozen=True)
class ModelCapabilities:
    """Typed capability tags of a model class for given hyperparameters.

    Args:
        outputs: The forward's outputs in return order; the first is the one MILIA trains on. A
            forward that returns a tuple declares one entry per element.
        requires_positions: The forward takes atomic numbers ``z`` and positions ``pos``.
        uses_graph_structure: The forward reads ``edge_index``.
        accepts_edge_attr: The forward can use edge features.
        differentiates_inputs: The forward differentiates an output with respect to its inputs
            (forces = -dE/dpos). Such a model is refused for every task (``refusals``, with
            ``DIFFERENTIATES_INPUTS`` unless the declaration gives its own reason): its derivative
            outputs are meaningful only under energy + force training, which MILIA does not do,
            and it cannot run under the ``torch.no_grad`` of evaluation and prediction.
        representation: Where the learned representation is (``RepresentationSpec``), or
            ``None``: the model has no applicability domain.
        feature_entry: Dotted path of the submodule whose output is the model's per-atom embedding
            (one row per node, built from the atomic numbers), for a model that does not read
            node features ``x``; ``None`` when it declares none. Inside a sequential or
            hierarchical composition the previous stage's node output, projected to that width,
            is added there (``builders/composition_links.py``); without it, the previous output
            is fused with the model's output instead.
        head: Why the model's own last layer cannot be trained on as the task's output (one of
            ``HEAD_REASONS``), so the factory adds a prediction head; ``None`` when it can.
        refusals: The task types the model cannot serve, each with the reason (``EVERY_TASK``
            for all of them): a decoder, a layer, a transductive or temporal model, one that needs
            inputs molecular data does not carry. Refused tasks are removed from the tasks the
            primary output can serve (``supported_tasks``), and the factory names the reason.
            The representation of a model built with its head follows a fixed precedence
            (``prediction_head.with_head_representation``): the declared ``representation``;
            failing that, the head's input at the primary output's level; otherwise none.
        export_refusals: The export formats (``EXPORT_FORMATS``) the model cannot be exported to,
            each an ``ExportRefusal``: the exporters refuse them with the reason before capturing,
            for the model and for any composition or wrapper that contains it
            (``export_refusal``).
    """

    outputs: tuple[OutputSpec, ...]
    requires_positions: bool = False
    uses_graph_structure: bool = True
    accepts_edge_attr: bool = False
    differentiates_inputs: bool = False
    representation: RepresentationSpec | None = None
    feature_entry: str | None = None
    head: str | None = None
    refusals: Mapping[str, str] = field(default_factory=dict, hash=False)
    export_refusals: Mapping[str, ExportRefusal] = field(default_factory=dict, hash=False)
    _tasks: tuple[str, ...] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not self.outputs:
            raise ModelCapabilityError("ModelCapabilities needs at least one output")
        if self.head is not None and self.head not in HEAD_REASONS:
            raise ModelCapabilityError(
                f"ModelCapabilities.head must be None or one of {HEAD_REASONS}, got {self.head!r}"
            )
        if self.representation is not None and not isinstance(
            self.representation, RepresentationSpec
        ):
            raise ModelCapabilityError(
                "ModelCapabilities.representation must be a RepresentationSpec or None, got "
                f"{type(self.representation).__name__}"
            )
        if self.feature_entry is not None and (
            not isinstance(self.feature_entry, str) or not all(self.feature_entry.split("."))
        ):
            raise ModelCapabilityError(
                f"ModelCapabilities.feature_entry must be a dotted path, got {self.feature_entry!r}"
            )
        for export_format, refusal in self.export_refusals.items():
            if export_format not in EXPORT_FORMATS or not isinstance(refusal, ExportRefusal):
                raise ModelCapabilityError(
                    "ModelCapabilities.export_refusals maps a format of "
                    f"{EXPORT_FORMATS} to an ExportRefusal, got {export_format!r}: {refusal!r}"
                )
        primary = self.outputs[0]
        key = (primary.level, primary.kind)
        if key not in _TASKS:
            allowed = ", ".join(f"{level} {kind}" for level, kind in _TASKS)
            raise ModelCapabilityError(
                f"Primary output {primary.name!r} is a {primary.level} {primary.kind}; "
                f"supported primary outputs: {allowed}"
            )
        unknown = sorted(set(self.refusals) - {*TASK_TYPES, EVERY_TASK})
        if unknown:
            raise ModelCapabilityError(
                f"ModelCapabilities.refusals names unknown task types {unknown}; known: "
                f"{', '.join((*TASK_TYPES, EVERY_TASK))}"
            )
        if self.differentiates_inputs and EVERY_TASK not in self.refusals:
            object.__setattr__(
                self, "refusals", {**self.refusals, EVERY_TASK: DIFFERENTIATES_INPUTS}
            )
        empty = sorted(task for task, reason in self.refusals.items() if not str(reason).strip())
        if empty:
            raise ModelCapabilityError(f"ModelCapabilities.refusals needs a reason for {empty}")
        object.__setattr__(self, "refusals", MappingProxyType(dict(self.refusals)))
        object.__setattr__(self, "export_refusals", MappingProxyType(dict(self.export_refusals)))
        object.__setattr__(
            self,
            "_tasks",
            tuple(task for task in _TASKS[key] if refusal_reason(self, task) is None),
        )

    def __getstate__(self) -> dict[str, object]:
        """The state ``copy`` and ``pickle`` carry: ``refusals`` and ``export_refusals`` as plain
        dicts.

        ``refusals`` (like ``export_refusals``) is kept as a read-only ``MappingProxyType`` view, which cannot be copied or
        pickled. A model carrying these capabilities must stay deep-copyable (``AveragedModel`` for
        SWA and EMA, distillation's student), so its state travels as a dict and the read-only
        view is restored on arrival.
        """
        state = dict(self.__dict__)
        state["refusals"] = dict(self.refusals)
        state["export_refusals"] = dict(self.export_refusals)
        return state

    def __setstate__(self, state: dict[str, object]) -> None:
        state = dict(state)
        state["refusals"] = MappingProxyType(dict(state["refusals"]))
        # state written before export refusals were declared carries none
        state["export_refusals"] = MappingProxyType(dict(state.get("export_refusals", {})))
        # A frozen dataclass: the restored state is written past the frozen ``__setattr__``
        self.__dict__.update(state)

    @property
    def primary(self) -> OutputSpec:
        """The output MILIA trains on and predicts."""
        return self.outputs[0]


def output_level(task_type: str | None) -> Literal["graph", "node", "edge"] | None:
    """What one row of a task's outputs describes: ``"graph"`` (a molecule), ``"node"`` (an atom),
    ``"edge"`` (a bond or atom pair), or ``None`` for a task type no specification declares
    (``task_spec.TASK_SPECS``): a caller that needs the level refuses rather than guesses.
    """
    return task_spec(task_type).level if known_task(task_type) else None


def supported_tasks(capabilities: ModelCapabilities) -> tuple[str, ...]:
    """The MILIA task types a model with these capabilities can serve (refusals removed)."""
    return capabilities._tasks


def refusal_reason(capabilities: ModelCapabilities, task_type: str) -> str | None:
    """Why a model with these capabilities cannot serve ``task_type``, or ``None`` if not refused."""
    reason = capabilities.refusals.get(task_type)
    return reason if reason is not None else capabilities.refusals.get(EVERY_TASK)


_PROVIDERS: dict[str, CapabilityProvider] = {}


def _qualified_name(cls: type) -> str:
    return f"{cls.__module__}.{cls.__qualname__}"


def register_capabilities(
    *targets: type | str,
) -> Callable[[CapabilityProvider], CapabilityProvider]:
    """Register a provider of capabilities for classes MILIA does not own.

    A target is a class or its fully qualified name (``module.QualName``); a name avoids importing
    a module only to describe it. The provider receives the hyperparameters the model will be
    built with (empty when unknown) and returns ``ModelCapabilities``. It also applies to
    subclasses of a target that register nothing themselves.
    """

    def decorator(provider: CapabilityProvider) -> CapabilityProvider:
        for target in targets:
            key = target if isinstance(target, str) else _qualified_name(target)
            if key in _PROVIDERS and _PROVIDERS[key] is not provider:
                raise ModelCapabilityError(f"Capabilities already registered for {key}")
            _PROVIDERS[key] = provider
        return provider

    return decorator


_REPRESENTATION_PROVIDERS: dict[str, RepresentationProvider] = {}


def register_representation(
    *targets: type | str,
) -> Callable[[RepresentationProvider], RepresentationProvider]:
    """Register where the representation of classes MILIA does not own is.

    As ``register_capabilities``: a target is a class or its qualified name, and the provider
    applies to subclasses that register nothing themselves. The provider receives the
    hyperparameters the model will be built with and returns a ``RepresentationSpec``, or
    ``None`` when these hyperparameters leave no learned representation to take, or not enough
    of them are known to say where it is (fail closed).
    """

    def decorator(provider: RepresentationProvider) -> RepresentationProvider:
        for target in targets:
            key = target if isinstance(target, str) else _qualified_name(target)
            existing = _REPRESENTATION_PROVIDERS.get(key)
            if existing is not None and existing is not provider:
                raise ModelCapabilityError(f"Representation already registered for {key}")
            _REPRESENTATION_PROVIDERS[key] = provider
        return provider

    return decorator


def _resolve_representation(
    model_class: type, params: Mapping[str, Any]
) -> RepresentationSpec | None:
    """The class's ``milia_representation`` classmethod, else a provider for it or a base."""
    declare = getattr(model_class, "milia_representation", None)
    if callable(declare):
        spec = declare(params)
    else:
        spec = None
        for cls in model_class.__mro__:
            provider = _REPRESENTATION_PROVIDERS.get(_qualified_name(cls))
            if provider is not None:
                spec = provider(params)
                break
    if spec is not None and not isinstance(spec, RepresentationSpec):
        raise ModelCapabilityError(
            f"Representation of {model_class.__name__} must be a RepresentationSpec or None, "
            f"got {type(spec).__name__}"
        )
    return spec


def _forward_parameters(model_class: type) -> list[str]:
    try:
        parameters = inspect.signature(model_class.forward).parameters
    except (AttributeError, TypeError, ValueError):
        return []
    return [name for name in parameters if name != "self"]


def requires_positions(model_class: type) -> bool:
    """The forward takes ``z`` and ``pos`` among its first three parameters (3D molecular models)."""
    first = _forward_parameters(model_class)[:3]
    return "z" in first and "pos" in first


def _forward_takes_varargs(model_class: type) -> bool:
    try:
        parameters = inspect.signature(model_class.forward).parameters.values()
    except (AttributeError, TypeError, ValueError):
        return False
    variadic = (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
    return any(p.kind in variadic for p in parameters)


def default_capabilities(model_class: type) -> ModelCapabilities:
    """Capabilities read from the forward signature: one feature row per node.

    A forward that names no ``edge_index`` and takes no ``*args``/``**kwargs`` does not read the
    graph's edges (PyG ``MLP.forward(x, batch=None, ...)``); one that forwards variadic arguments
    (graph autoencoders, ``DeepGraphInfomax``) is assumed to.
    """
    params = _forward_parameters(model_class)
    return ModelCapabilities(
        outputs=(OutputSpec("features", "node", "features"),),
        requires_positions=requires_positions(model_class),
        uses_graph_structure="edge_index" in params or _forward_takes_varargs(model_class),
        accepts_edge_attr=getattr(model_class, "supports_edge_attr", "edge_attr" in params) is True,
    )


def get_model_capabilities(
    model_class: type, hyperparameters: Mapping[str, Any] | None = None
) -> ModelCapabilities:
    """Resolve the capabilities of ``model_class`` built with ``hyperparameters``.

    Order: the class's ``milia_capabilities`` classmethod, then a provider registered for the class
    or its nearest base, then ``default_capabilities``. A ``representation`` the result does not
    carry is then resolved on its own (``milia_representation``, then a registered
    representation provider), so declaring where the representation is does not require
    restating the outputs.
    """
    params: Mapping[str, Any] = dict(hyperparameters or {})
    capabilities = declared_capabilities(model_class, params) or default_capabilities(model_class)
    if capabilities.representation is None:
        spec = _resolve_representation(model_class, params)
        if spec is not None:
            capabilities = replace(capabilities, representation=spec)
    return capabilities


def declared_capabilities(
    model_class: type, hyperparameters: Mapping[str, Any] | None = None
) -> ModelCapabilities | None:
    """The capabilities ``model_class`` declares for ``hyperparameters``, else ``None``.

    The class's ``milia_capabilities`` classmethod, else a provider registered for the class or
    its nearest base; ``None`` when only ``default_capabilities`` (its forward signature) would
    apply. Its ``representation`` is not resolved here (``get_model_capabilities`` does).
    """
    params: Mapping[str, Any] = dict(hyperparameters or {})
    declare = getattr(model_class, "milia_capabilities", None)
    if callable(declare):
        return _validated(declare(params), model_class)
    for cls in model_class.__mro__:
        provider = _PROVIDERS.get(_qualified_name(cls))
        if provider is not None:
            return _validated(provider(params), model_class)
    return None


def _validated(value: Any, model_class: type) -> ModelCapabilities:
    if not isinstance(value, ModelCapabilities):
        raise ModelCapabilityError(
            f"Capabilities of {model_class.__name__} must be ModelCapabilities, "
            f"got {type(value).__name__}"
        )
    return value


_ATTRIBUTE = "_milia_capabilities"


def attach_capabilities(model: torch.nn.Module, capabilities: ModelCapabilities) -> None:
    """Record on a built model the capabilities resolved for the hyperparameters it was built with.

    The class alone cannot say what an instance does: PyG ``PNA`` and ``GAT`` accept edge features
    only when built with ``edge_dim`` (``PNAConv`` creates ``edge_encoder`` and ``GATConv``
    ``lin_edge`` only then). The factory attaches them; callers read them with
    ``attached_capabilities``. Stored as a plain attribute (not a parameter or buffer), so it
    never enters a ``state_dict``.
    """
    if not isinstance(capabilities, ModelCapabilities):
        raise ModelCapabilityError(
            f"attach_capabilities needs ModelCapabilities, got {type(capabilities).__name__}"
        )
    object.__setattr__(model, _ATTRIBUTE, capabilities)


def attached_capabilities(model: Any) -> ModelCapabilities | None:
    """The capabilities attached to ``model`` itself when it was built, else ``None``.

    Read from the instance only (a wrapper that delegates attribute access to the model it holds
    does not report that model's capabilities as its own); a ``torch.compile`` wrapper is looked
    through.
    """
    module = getattr(model, "_orig_mod", model)
    value = vars(module).get(_ATTRIBUTE) if hasattr(module, "__dict__") else None
    return value if isinstance(value, ModelCapabilities) else None


def export_refusal(model: torch.nn.Module, export_format: str) -> str | None:
    """Why ``model`` cannot be exported to ``export_format`` here, else ``None``.

    Every module of ``model`` is looked at (a composition, a wrapper or a prediction head holds
    the network that declares it): the first declared ``ExportRefusal`` for the format whose limit
    still holds (``applies``) refuses, named by its class.
    """
    if export_format not in EXPORT_FORMATS:
        raise ValueError(f"export_format must be one of {EXPORT_FORMATS}, got {export_format!r}")
    for module in model.modules():
        capabilities = attached_capabilities(module)
        refusal = capabilities.export_refusals.get(export_format) if capabilities else None
        if refusal is not None and (refusal.applies is None or refusal.applies()):
            return f"{type(getattr(module, '_orig_mod', module)).__name__}: {refusal.reason}"
    return None


def select_primary_output(model: torch.nn.Module, result: Any) -> Any:
    """The output MILIA trains on, from what ``model``'s forward returned.

    ``model`` is the module that produced ``result`` (a ``torch.compile`` wrapper is looked
    through to the compiled module's class). A tensor is returned as is. A tuple is accepted only when the class declares that many outputs
    (PyG ViSNet: ``(energy, forces or None)``); its first element, the primary output, is returned.
    Any other tuple raises ``ModelCapabilityError`` naming the class: taking an element MILIA cannot
    identify would silently train on the wrong quantity.
    """
    if not isinstance(result, tuple):
        return result
    model_class = type(getattr(model, "_orig_mod", model))
    declared = get_model_capabilities(model_class).outputs
    if len(result) != len(declared):
        raise ModelCapabilityError(
            f"{model_class.__name__}.forward returned a tuple of {len(result)}, but its capabilities "
            f"declare {len(declared)} output(s) ({', '.join(spec.name for spec in declared)}). "
            "Declare its outputs with a milia_capabilities classmethod "
            "(milia_pipeline.models.capabilities)."
        )
    return result[0]


# ---------------------------------------------------------------------------------------------
# Verification (scikit-learn ``check_estimator`` pattern)
# ---------------------------------------------------------------------------------------------
def _call_as_planned(model: torch.nn.Module, batch: Any) -> Any:
    """Call ``model`` through its call plan (``models/call_plan.py``) on ``batch``; return what
    its entry method returned (every output, unselected)."""
    from milia_pipeline.models.call_plan import call_plan

    plan = call_plan(model)
    return plan.method(model)(**plan.kwargs(batch))


def check_model_capabilities(
    model_class: type,
    hyperparameters: Mapping[str, Any],
    graphs: Sequence[Any],
) -> ModelCapabilities:
    """Build ``model_class`` and verify its resolved capabilities against its outputs.

    ``graphs`` are at least two PyG ``Data`` objects with different node counts (so one row per
    node can never be mistaken for one row per graph). The model runs once in eval mode. Raises ``ModelCapabilityError`` naming every mismatch; returns the capabilities.

    A declared ``representation`` is verified on two batches (all graphs, then all but the
    first): its site resolves and runs exactly once per forward, and gives a 2-D, finite,
    floating-point tensor with one row per node or per graph as declared, the same width on both
    batches, and not the input features themselves (a first layer's input is not learned).

    A declared ``feature_entry`` resolves to a submodule that runs exactly once per forward and
    outputs one floating-point row per node, of the width its attributes give (the width a
    composition projects the previous stage's output to).

    A declared ``head`` is proved on the model built without it (``_head_problems``), then the
    model is built the way the factory builds it (hidden width + prediction head) and checked: its
    output has ``out_channels`` columns and its representation (the network's own, else the
    head's input) passes the checks above.
    """
    from torch_geometric.data import Batch

    if len(graphs) < 2 or len({g.num_nodes for g in graphs}) < 2:
        raise ModelCapabilityError("check_model_capabilities needs graphs of different sizes")
    capabilities = get_model_capabilities(model_class, hyperparameters)
    batch = Batch.from_data_list(list(graphs))
    model = model_class(**hyperparameters).eval()
    # Called as MILIA calls it: through the plan of the capabilities resolved for these
    # hyperparameters (PyG GAT and PNA take edge features only with edge_dim)
    attach_capabilities(model, capabilities)
    # Gradients stay enabled: a model may differentiate its output (ViSNet forces = -dE/dpos).
    result = _call_as_planned(model, batch)
    results = result if isinstance(result, tuple) else (result,)

    problems = []
    if len(results) != len(capabilities.outputs):
        problems.append(
            f"declares {len(capabilities.outputs)} output(s), forward returned {len(results)}"
        )
    rows = {"node": batch.num_nodes, "graph": batch.num_graphs}
    for spec, value in zip(capabilities.outputs, results, strict=False):
        if value is None:
            continue  # an optional output the hyperparameters switch off (e.g. ViSNet forces)
        if not torch.is_tensor(value):
            problems.append(f"output {spec.name!r} is {type(value).__name__}, not a tensor")
            continue
        if value.size(0) != rows[spec.level]:
            problems.append(
                f"output {spec.name!r} declared {spec.level}-level ({rows[spec.level]} rows), "
                f"got {value.size(0)} rows"
            )
        if spec.width is not None and value.size(-1) != spec.width:
            problems.append(f"output {spec.name!r} width {value.size(-1)}, declared {spec.width}")
    # Undeclared, the primary output's width is the out_channels the network was built with:
    # the factory builds the wrapper's and the ensembles' projections from it before training
    primary = results[0] if results else None
    built = built_out_channels(model, hyperparameters)
    if (
        capabilities.primary.width is None
        and built is not None
        and torch.is_tensor(primary)
        and (primary.size(-1) if primary.dim() > 1 else 1) != built
    ):
        problems.append(
            f"output {capabilities.primary.name!r} width {primary.size(-1)} differs from the "
            f"out_channels it was built with ({built}); declare its width (OutputSpec.width)"
        )
    if capabilities.representation is not None:
        problems.extend(_representation_problems(model, capabilities.representation, graphs))
    if capabilities.feature_entry is not None:
        problems.extend(_feature_entry_problems(model, capabilities.feature_entry, batch))
    if capabilities.head is not None and results and torch.is_tensor(results[0]):
        problems.extend(
            _head_problems(model_class, hyperparameters, capabilities, model, batch, results[0])
        )
        if not problems:
            problems.extend(_headed_problems(model_class, hyperparameters, capabilities, graphs))
    if problems:
        raise ModelCapabilityError(f"{model_class.__name__}: " + "; ".join(problems))
    return capabilities


def _primary(model: torch.nn.Module, batch: Any) -> torch.Tensor:
    result = _call_as_planned(model, batch)
    return result[0] if isinstance(result, tuple) else result


def _head_problems(
    model_class: type,
    hyperparameters: Mapping[str, Any],
    capabilities: ModelCapabilities,
    model: torch.nn.Module,
    batch: Any,
    output: torch.Tensor,
) -> list[str]:
    """What contradicts the declared ``head`` reason on the model built without the head."""
    reason = capabilities.head
    declared = f"declares head {reason!r}"
    if reason == HEAD_LOG_PROBABILITIES:
        # log_softmax: every row's logsumexp is 0 (its exponentials sum to 1), whatever the weights
        totals = torch.logsumexp(output.detach().double(), dim=-1)
        if not torch.allclose(totals, torch.zeros_like(totals), atol=1e-4):
            return [f"{declared}, but its output rows are not log-probabilities"]
        return []
    if reason == HEAD_SOFTMAX_READOUT:
        # The row sums stay when every weight changes; the values do not
        perturbed = copy.deepcopy(model)
        generator = torch.Generator().manual_seed(0)
        with torch.no_grad():
            for parameter in perturbed.parameters():
                noise = torch.randn(parameter.shape, generator=generator, dtype=parameter.dtype)
                parameter.add_(noise.to(parameter.device))
        other = _primary(perturbed, batch).detach()
        sums, other_sums = output.detach().sum(-1), other.sum(-1)
        if not torch.allclose(sums, other_sums, rtol=1e-4, atol=1e-4) or torch.allclose(
            output.detach(), other
        ):
            return [f"{declared}, but its row sums depend on the weights"]
        return []
    # HEAD_NARROW_LAST_LAYER: with one output channel the output is one unit after an activation;
    # for some weights a row whose unit is inactive is a constant, its gradient with respect to
    # every input 0 (equal rows alone prove nothing: atoms with equal features give equal
    # outputs). Which rows are inactive depends on the weights, so the property is looked for on
    # the model's own weights, then on up to nine perturbations of every weight (a seeded
    # generator: the outcome is reproducible), each with the inputs and their negation. A last
    # layer without such a unit (linear, tanh) never gives an exactly zero gradient.
    narrow = model_class(**{**hyperparameters, "out_channels": 1}).eval()
    generator = torch.Generator().manual_seed(0)
    for attempt in range(10):
        candidate = narrow
        if attempt:
            candidate = copy.deepcopy(narrow)
            with torch.no_grad():
                for parameter in candidate.parameters():
                    noise = torch.randn(parameter.shape, generator=generator, dtype=parameter.dtype)
                    parameter.add_(noise.to(parameter.device))
        for sign in (1.0, -1.0):
            inputs = batch.clone()
            inputs.x = (inputs.x.detach().float() * sign).requires_grad_(True)
            values = _primary(candidate, inputs).reshape(-1)
            for row in range(values.numel()):
                (gradient,) = torch.autograd.grad(values[row], inputs.x, retain_graph=True)
                if not bool(gradient.any()):
                    return []
    return [f"{declared}, but with out_channels=1 no output row is cut off from its inputs"]


def _headed_problems(
    model_class: type,
    hyperparameters: Mapping[str, Any],
    capabilities: ModelCapabilities,
    graphs: Sequence[Any],
) -> list[str]:
    """What is wrong with ``model_class`` built the way the factory builds a declared head."""
    from torch_geometric.data import Batch

    from milia_pipeline.models.prediction_head import (
        attach_prediction_head,
        headed_parameters,
        with_head_representation,
    )

    width = hyperparameters.get("out_channels")
    try:
        params = headed_parameters(hyperparameters, model_class.__name__)
    except ValueError as error:
        return [str(error)]
    model = model_class(**params).eval()
    attach_prediction_head(model, capabilities.head, params["out_channels"], width)
    headed = with_head_representation(capabilities)
    attach_capabilities(model, headed)
    batch = Batch.from_data_list(list(graphs))
    output = _primary(model, batch)
    problems = []
    if output.size(-1) != width:
        problems.append(
            f"with its prediction head the output width is {output.size(-1)}, not {width}"
        )
    if headed.representation is not None:
        problems.extend(
            f"with its prediction head, {problem}"
            for problem in _representation_problems(model, headed.representation, graphs)
        )
    return problems


def _feature_entry_problems(model: torch.nn.Module, path: str, batch: Any) -> list[str]:
    """What is wrong with ``model``'s declared atom embedding on ``batch``."""
    from milia_pipeline.models.representation import (
        RepresentationUnavailableError,
        resolve_submodule,
    )

    try:
        module = resolve_submodule(model, path)
    except RepresentationUnavailableError as error:
        return [f"feature_entry: {error.reason}"]
    outputs: list[Any] = []
    handle = module.register_forward_hook(lambda _m, _a, out: outputs.append(out))
    try:
        _call_as_planned(model, batch)
    finally:
        handle.remove()
    if len(outputs) != 1:
        return [f"feature_entry {path!r} ran {len(outputs)} times in one forward, not once"]
    value = outputs[0]
    width = next(
        (
            getattr(module, name)
            for name in ("out_features", "embedding_dim", "out_channels", "hidden_channels")
            if isinstance(getattr(module, name, None), int)
        ),
        None,
    )
    problems = []
    if not torch.is_tensor(value) or value.dim() != 2 or not value.is_floating_point():
        problems.append(f"feature_entry {path!r} output is not a 2-D floating-point tensor")
    elif value.size(0) != batch.num_nodes:
        problems.append(
            f"feature_entry {path!r} gives {value.size(0)} rows, not one per node "
            f"({batch.num_nodes})"
        )
    elif width is None or value.size(-1) != width:
        problems.append(
            f"feature_entry {path!r} width {value.size(-1)}, its attributes give {width}"
        )
    return problems


def _representation_problems(
    model: torch.nn.Module, spec: RepresentationSpec, graphs: Sequence[Any]
) -> list[str]:
    """What is wrong with ``model``'s declared representation on two batches of ``graphs``."""
    from torch_geometric.data import Batch

    from milia_pipeline.models.representation import (
        RepresentationUnavailableError,
        recording_representation,
    )

    problems: list[str] = []
    widths = []
    for graph_list in (list(graphs), list(graphs)[1:]):
        batch = Batch.from_data_list(graph_list)
        try:
            with recording_representation(model) as recorder:
                _call_as_planned(recorder.model, batch)
                (block,) = recorder.take()
        except RepresentationUnavailableError as error:
            return [f"representation: {error.reason}"]
        value = block.values
        rows = batch.num_nodes if spec.level == "node" else batch.num_graphs
        if value.dim() != 2:
            problems.append(f"representation is {value.dim()}-D, not 2-D")
        if not value.is_floating_point():
            problems.append(f"representation dtype {value.dtype} is not floating point")
        elif not bool(torch.isfinite(value).all()):
            problems.append("representation has non-finite values")
        if value.size(0) != rows:
            problems.append(
                f"representation declared {spec.level}-level ({rows} rows), got {value.size(0)}"
            )
        x = getattr(batch, "x", None)
        if torch.is_tensor(x) and x.shape == value.shape and torch.equal(x.to(value.dtype), value):
            problems.append("representation equals the input features x (no learned layer)")
        widths.append(value.size(-1))
        if problems:
            return problems
    if len(set(widths)) != 1:
        problems.append(f"representation width differs between batches: {widths}")
    return problems


# Providers for third-party classes register on import of this module.
from milia_pipeline.models import _pyg_capabilities  # noqa: E402, F401
