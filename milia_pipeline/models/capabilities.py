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
"""

from __future__ import annotations

import inspect
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Literal

import torch

__all__ = [
    "GRAPH_TASKS",
    "NODE_TASKS",
    "EDGE_TASKS",
    "OutputSpec",
    "RepresentationSpec",
    "ModelCapabilities",
    "ModelCapabilityError",
    "register_capabilities",
    "register_representation",
    "get_model_capabilities",
    "supported_tasks",
    "check_model_capabilities",
    "default_capabilities",
    "requires_positions",
    "select_primary_output",
    "attach_capabilities",
    "attached_capabilities",
    "output_level",
]

OutputLevel = Literal["node", "graph"]
OutputKind = Literal["features", "property", "vector", "embedding"]
RepresentationTap = Literal["input", "output"]
CapabilityProvider = Callable[[Mapping[str, Any]], "ModelCapabilities"]
RepresentationProvider = Callable[[Mapping[str, Any]], "RepresentationSpec | None"]

NODE_TASKS = ("node_classification", "node_regression")
GRAPH_TASKS = ("graph_classification", "graph_regression")
EDGE_TASKS = ("link_prediction", "edge_regression", "edge_classification")
# Tasks whose loss compares outputs with targets element by element (one value per output)
REGRESSION_TASKS = ("node_regression", "graph_regression", "edge_regression")
# Single-label classification: class scores per row against one class index per row
CLASSIFICATION_TASKS = ("node_classification", "graph_classification", "edge_classification")

# (level, kind) of the primary output -> the tasks it can serve.
# - node features: a representation per node; MILIA heads turn it into node predictions, pool it
#   into graph predictions, or decode node pairs into edge predictions.
# - graph property: one prediction per graph (the model pools internally); graph tasks only.
# - node vector: a physical vector per node (e.g. atomic forces); regressed per node, never pooled.
# - node embedding: a transductive embedding model (graph autoencoders, random-walk embeddings).
_TASKS: dict[tuple[str, str], tuple[str, ...]] = {
    ("node", "features"): NODE_TASKS + GRAPH_TASKS + EDGE_TASKS,
    ("graph", "property"): GRAPH_TASKS,
    ("node", "vector"): ("node_regression",),
    ("node", "embedding"): ("link_prediction", "node_embedding"),
}


class ModelCapabilityError(ValueError):
    """A capability declaration is invalid, or a model does not behave as declared."""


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
            (forces = -dE/dpos), so it cannot run under ``torch.no_grad``.
        representation: Where the learned representation is (``RepresentationSpec``), or
            ``None``: the model has no applicability domain.
    """

    outputs: tuple[OutputSpec, ...]
    requires_positions: bool = False
    uses_graph_structure: bool = True
    accepts_edge_attr: bool = False
    differentiates_inputs: bool = False
    representation: RepresentationSpec | None = None
    _tasks: tuple[str, ...] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not self.outputs:
            raise ModelCapabilityError("ModelCapabilities needs at least one output")
        if self.representation is not None and not isinstance(
            self.representation, RepresentationSpec
        ):
            raise ModelCapabilityError(
                "ModelCapabilities.representation must be a RepresentationSpec or None, got "
                f"{type(self.representation).__name__}"
            )
        primary = self.outputs[0]
        key = (primary.level, primary.kind)
        if key not in _TASKS:
            allowed = ", ".join(f"{level} {kind}" for level, kind in _TASKS)
            raise ModelCapabilityError(
                f"Primary output {primary.name!r} is a {primary.level} {primary.kind}; "
                f"supported primary outputs: {allowed}"
            )
        object.__setattr__(self, "_tasks", _TASKS[key])

    @property
    def primary(self) -> OutputSpec:
        """The output MILIA trains on and predicts."""
        return self.outputs[0]


def output_level(task_type: str | None) -> Literal["graph", "node", "edge"] | None:
    """What one row of a task's outputs describes: ``"graph"`` (a molecule), ``"node"`` (an atom),
    ``"edge"`` (a bond or atom pair), or ``None`` for a task type without a known prefix.

    The prefix names the level, as in training (``TargetLevel``): ``graph_``, ``node_`` (including
    ``node_embedding``), ``edge_`` or ``link_``. Unlike training's inference, an unknown prefix is
    not read as graph-level: a caller that needs the level refuses rather than guesses.
    """
    task = (task_type or "").lower()
    for prefixes, level in (
        (("graph_",), "graph"),
        (("node_",), "node"),
        (("edge_", "link_"), "edge"),
    ):
        if task.startswith(prefixes):
            return level
    return None


def supported_tasks(capabilities: ModelCapabilities) -> tuple[str, ...]:
    """The MILIA task types a model with these capabilities can serve."""
    return capabilities._tasks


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
    declare = getattr(model_class, "milia_capabilities", None)
    if callable(declare):
        capabilities = _validated(declare(params), model_class)
    else:
        for cls in model_class.__mro__:
            provider = _PROVIDERS.get(_qualified_name(cls))
            if provider is not None:
                capabilities = _validated(provider(params), model_class)
                break
        else:
            capabilities = default_capabilities(model_class)
    if capabilities.representation is None:
        spec = _resolve_representation(model_class, params)
        if spec is not None:
            capabilities = replace(capabilities, representation=spec)
    return capabilities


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
_INPUT_NAMES = ("x", "z", "pos", "edge_index", "edge_attr", "batch")


def _call_by_name(model: torch.nn.Module, batch: Any) -> Any:
    """Call ``model`` with the batch attributes its forward names (bound by parameter name)."""
    params = inspect.signature(model.forward).parameters
    kwargs = {}
    for name in params:
        if name in _INPUT_NAMES and getattr(batch, name, None) is not None:
            kwargs[name] = getattr(batch, name)
    return model(**kwargs)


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
    """
    from torch_geometric.data import Batch

    if len(graphs) < 2 or len({g.num_nodes for g in graphs}) < 2:
        raise ModelCapabilityError("check_model_capabilities needs graphs of different sizes")
    capabilities = get_model_capabilities(model_class, hyperparameters)
    batch = Batch.from_data_list(list(graphs))
    model = model_class(**hyperparameters).eval()
    # Gradients stay enabled: a model may differentiate its output (ViSNet forces = -dE/dpos).
    result = _call_by_name(model, batch)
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
    if capabilities.representation is not None:
        attach_capabilities(model, capabilities)
        problems.extend(_representation_problems(model, capabilities.representation, graphs))
    if problems:
        raise ModelCapabilityError(f"{model_class.__name__}: " + "; ".join(problems))
    return capabilities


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
                _call_by_name(recorder.model, batch)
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
