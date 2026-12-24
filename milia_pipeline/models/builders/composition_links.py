"""How one member of a composition receives what the stage before it produced.

A sequential stack and the levels of a hierarchical composition feed the node output of one
stage (or level) into the next. Each link is resolved once, when the composition is built, from
what the two sides declare, and every module it needs is built then, before any optimizer exists
(PyTorch builds the optimizer from the parameters that exist; lazy parameters need a dry run):

Input side (the member after the link):

* reads node features ``x``, width as built: ``x`` is the previous output (``direct``);
* reads ``x`` at another width: a learned linear projection to the width it was built with, as
  the projection shortcut of residual networks (He et al. 2016) and Hugging Face's
  ``enc_to_dec_proj`` between an encoder and a decoder of different hidden sizes (``project``);
* does not read ``x`` and declares the module that embeds its atoms
  (``ModelCapabilities.feature_entry``): the previous output, projected to that width, is added
  to the atom embedding during its forward, so its message passing starts from it (early fusion:
  SchNetFeatures, Axelrod and Gomez-Bombarelli 2023; Transformer-M, Luo et al. 2023)
  (``inject``);
* does not read ``x`` and declares no such module: the previous output is carried past it and
  concatenated with its output, followed by a learned linear map back to its width (late fusion:
  Jumping Knowledge concatenation, Xu et al. 2018); pooled per graph first when the member's
  output has one row per graph (``fuse``).

Output side (a member whose output has one row per graph, at a position where the next stage
works per node): the output is copied to the nodes of each graph (``u[batch]``, the global
attribute of a graph network's node update, Battaglia et al. 2018; PyG ``MetaLayer``) and
concatenated with the member's declared per-atom representation
(``ModelCapabilities.representation`` at node level, as a 3D network passes its atom
representations to a 2D one), else with the node features that entered the member.

Every parameter of every member therefore takes part in the output. The links are derived from
the members as built (their capabilities, recorded build inputs and widths), so rebuilding a
composition from its record rebuilds the same links, with the same ``state_dict`` keys; a link
that needs no module adds none.
"""

from __future__ import annotations

import contextlib
import logging
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

from milia_pipeline.exceptions import ModelValidationError
from milia_pipeline.models._graph_output import produces_graph_output
from milia_pipeline.models.build_inputs import recorded_build_inputs
from milia_pipeline.models.call_plan import CallPlan
from milia_pipeline.models.capabilities import attached_capabilities
from milia_pipeline.models.output_width import built_out_channels, output_width

logger = logging.getLogger(__name__)

__all__ = [
    "MemberLink",
    "build_member_link",
    "built_in_channels",
    "member_name",
    "node_output_width",
]

_INPUT_WIDTH_ATTRIBUTES = ("in_features", "in_channels")
_OUTPUT_WIDTH_ATTRIBUTES = ("out_features", "embedding_dim", "out_channels", "hidden_channels")


def member_name(model: nn.Module) -> str:
    """The class name of a member (a ``torch.compile`` wrapper looked through)."""
    return type(getattr(model, "_orig_mod", model)).__name__


def built_in_channels(model: nn.Module) -> int | None:
    """The node feature width ``model`` was built to read: recorded, else its attribute."""
    for value in (
        recorded_build_inputs(model).get("in_channels"),
        getattr(model, "in_channels", None),
    ):
        if isinstance(value, int) and not isinstance(value, bool):
            return value
    return None


def _submodule(root: nn.Module, path: str) -> nn.Module:
    from milia_pipeline.models.representation import resolve_submodule

    return resolve_submodule(getattr(root, "_orig_mod", root), path)


def _width(module: nn.Module, attributes: tuple[str, ...]) -> int | None:
    for name in attributes:
        value = getattr(module, name, None)
        if isinstance(value, int) and not isinstance(value, bool) and value > 0:
            return value
    return None


def _member_width(model: nn.Module) -> int | None:
    return output_width(model) or built_out_channels(model, {})


@dataclass(frozen=True)
class _Site:
    """A per-atom tensor of a member, taken by a hook during its forward."""

    module: str
    side: str  # "input" or "output"
    index: int
    width: int


def _feature_entry(model: nn.Module) -> tuple[str, int] | None:
    """The declared module that embeds the member's atoms, with its output width."""
    capabilities = attached_capabilities(model)
    path = capabilities.feature_entry if capabilities is not None else None
    if path is None:
        return None
    width = _width(_submodule(model, path), _OUTPUT_WIDTH_ATTRIBUTES)
    if width is None:
        raise ModelValidationError(
            f"{member_name(model)} declares its atom embedding at {path!r}, whose output width "
            "is not known (no out_features, embedding_dim, out_channels or hidden_channels)",
            model_name=member_name(model),
        )
    return path, width


def _node_site(model: nn.Module) -> _Site | None:
    """The member's declared per-atom representation, with its width, else ``None``."""
    capabilities = attached_capabilities(model)
    spec = capabilities.representation if capabilities is not None else None
    if spec is None or spec.level != "node":
        return None
    module = _submodule(model, spec.module)
    width = _width(
        module, _INPUT_WIDTH_ATTRIBUTES if spec.site == "input" else _OUTPUT_WIDTH_ATTRIBUTES
    )
    return None if width is None else _Site(spec.module, spec.site, spec.index, width)


@contextlib.contextmanager
def _hooked(module: nn.Module, hook: Callable[..., Any], *, pre: bool) -> Iterator[None]:
    """``hook`` on ``module`` for one forward (registered and removed around the call, so the
    member carries no hook between calls and copies of it carry none)."""
    handle = module.register_forward_pre_hook(hook) if pre else module.register_forward_hook(hook)
    try:
        yield
    finally:
        handle.remove()


def _pool(
    tensor: torch.Tensor, batch: torch.Tensor | None, readout: str, size: int | None
) -> torch.Tensor:
    from milia_pipeline.models.builders.model_composer import _global_pool

    return _global_pool(tensor, batch, readout, size)


def _broadcast(graph_rows: torch.Tensor, batch: torch.Tensor | None, nodes: int) -> torch.Tensor:
    if batch is None:
        return graph_rows.expand(nodes, graph_rows.size(-1))
    return graph_rows[batch]


class MemberLink(nn.Module):
    """How one member is called inside a composition (module docstring).

    ``input_mode``: ``"first"`` (the composition's own inputs), ``"direct"``, ``"project"``,
    ``"inject"`` or ``"fuse"``. ``node_output``: whether a per-graph output is turned into one row
    per node for the next stage. The modules it builds are its only parameters.
    """

    def __init__(
        self,
        *,
        input_mode: str,
        incoming: int | None,
        node_output: bool,
        readout: str,
        member: nn.Module,
    ) -> None:
        super().__init__()
        self.input_mode = input_mode
        self.node_output = node_output
        self.readout = readout
        self.entry: str | None = None
        self.site: _Site | None = None
        self.graph_output = produces_graph_output(member)
        width = _member_width(member)
        if input_mode == "project":
            self.projection = nn.Linear(incoming, built_in_channels(member))
        elif input_mode == "inject":
            self.entry, entry_width = _feature_entry(member)
            self.projection = nn.Linear(incoming, entry_width)
        elif input_mode == "fuse":
            if width is None:
                raise ModelValidationError(
                    f"{member_name(member)} does not read node features and declares no atom "
                    "embedding, so the previous stage's output is fused with its output; its "
                    "output width is unknown (declare OutputSpec.width in its capabilities)",
                    model_name=member_name(member),
                )
            self.fusion = nn.Linear(width + incoming, width)
        self.site = _node_site(member) if node_output and self.graph_output else None
        self.output_width = self._output_width(width, incoming)
        # the composition's own node features are read: by a first member that takes them, or
        # joined with a first member's per-graph output when it declares no per-atom representation
        self.reads_input_x = input_mode == "first" and (
            plan_takes_x(member) or (node_output and self.graph_output and self.site is None)
        )

    def _output_width(self, width: int | None, incoming: int | None) -> int | None:
        if not (self.node_output and self.graph_output):
            return width
        if width is None:
            return None
        nodes = self.site.width if self.site is not None else incoming
        return None if nodes is None else nodes + width

    def forward(
        self,
        member: nn.Module,
        plan: CallPlan,
        inputs: Mapping[str, Any],
        previous: torch.Tensor | None,
        num_graphs: int | None,
    ) -> torch.Tensor:
        """Call ``member`` as planned on ``inputs`` with the previous stage's node output."""
        inputs = dict(inputs)
        batch = inputs.get("batch")
        entering = inputs.get("x") if previous is None else previous
        if self.input_mode in ("direct", "first"):
            inputs["x"] = entering
        elif self.input_mode == "project":
            inputs["x"] = self.projection(previous)
        captured: list[torch.Tensor] = []
        with contextlib.ExitStack() as stack:
            if self.input_mode == "inject":
                delta = self.projection(previous)

                def add(_module: nn.Module, _args: Any, output: torch.Tensor) -> torch.Tensor:
                    return output + delta

                stack.enter_context(_hooked(_submodule(member, self.entry), add, pre=False))
            if self.site is not None:
                site = self.site

                def take_input(_module: nn.Module, args: tuple) -> None:
                    captured.append(args[site.index])

                def take_output(_module: nn.Module, _args: Any, output: Any) -> None:
                    captured.append(output[site.index] if isinstance(output, tuple) else output)

                stack.enter_context(
                    _hooked(
                        _submodule(member, site.module),
                        take_input if site.side == "input" else take_output,
                        pre=site.side == "input",
                    )
                )
            output = plan.call(member, inputs)
        if self.input_mode == "fuse":
            carried = (
                _pool(previous, batch, self.readout, num_graphs) if self.graph_output else previous
            )
            output = self.fusion(torch.cat([output, carried], dim=-1))
        if self.node_output and self.graph_output:
            nodes = captured[-1] if captured else entering
            output = torch.cat([nodes, _broadcast(output, batch, nodes.size(0))], dim=-1)
        return output


def plan_takes_x(member: nn.Module) -> bool:
    """Whether ``member``'s call plan passes node features."""
    from milia_pipeline.models.call_plan import call_plan

    return call_plan(member).takes("x")


def build_member_link(
    member: nn.Module,
    plan: CallPlan,
    *,
    incoming: int | None,
    first: bool,
    node_output: bool,
    readout: str,
) -> MemberLink:
    """The link that feeds ``member`` the previous stage's output of width ``incoming``.

    A width that is not declared (a module built outside the factory) leaves the link as given,
    with a warning: what it cannot read is not checked.

    Raises:
        ModelValidationError: A per-graph output must be joined to the nodes and the width of
            what it is joined with cannot be resolved (named, with what to declare).
    """
    if first:
        mode = "first"
    elif plan.takes("x"):
        built = built_in_channels(member)
        if incoming is None or built is None:
            # A module built outside the factory that declares neither width: passed as given
            logger.warning(
                "Composition: %s reads the previous stage's output, but %s is not declared; "
                "the widths are not checked (build members through the factory, or declare "
                "OutputSpec.width and in_channels)",
                member_name(member),
                "its width" if incoming is None else "the width it reads",
            )
            mode = "direct"
        else:
            mode = "direct" if built == incoming else "project"
    elif incoming is None:
        logger.warning(
            "Composition: %s does not read node features and the previous stage's output width "
            "is not declared, so that output is not passed into it (declare OutputSpec.width)",
            member_name(member),
        )
        mode = "direct"
    else:
        mode = "inject" if _feature_entry(member) is not None else "fuse"
    link = MemberLink(
        input_mode=mode, incoming=incoming, node_output=node_output, readout=readout, member=member
    )
    if node_output and link.graph_output and link.output_width is None:
        raise ModelValidationError(
            f"{member_name(member)} outputs one row per graph where the next stage works per "
            "node; the width of the node features it is joined with is unknown (pass "
            "sample_data, or declare a node-level representation)",
            model_name=member_name(member),
        )
    return link


def node_output_width(member: nn.Module, incoming: int | None, *, node_output: bool) -> int | None:
    """The width a member passes to the next stage: its output, or for a per-graph output at a
    per-node position the joined width (its per-atom representation, else the node features that
    entered it, plus its output)."""
    width = _member_width(member)
    if not (node_output and produces_graph_output(member)) or width is None:
        return width
    site = _node_site(member)
    nodes = site.width if site is not None else incoming
    return None if nodes is None else nodes + width
