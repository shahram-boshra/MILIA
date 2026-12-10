"""The learned representation of a built model, taken during its forward pass.

The applicability domain measures how far a molecule is from the training molecules in the
model's own latent space (Janet et al., Chem. Sci. 2019, https://doi.org/10.1039/C9SC02298H).
Each network declares where that space is (``capabilities.RepresentationSpec``); this module finds
the declared sites in a built model, takes their tensors while the model predicts, and turns them
into one block per network and molecule.

Rules (owner decisions D-AD2, D-AD3, 2026-12-10):

* A network built by the factory carries its capabilities (``attached_capabilities``); its
  representation is the declared one, or none. A network without one makes the whole model
  "not available", with the network named: no other tensor (the output, the input features)
  stands in for it.
* A MILIA composition says which of its parts carry its representation
  (``representation_parts``): a task wrapper its model, a parallel ensemble every member (one
  block each), a sequential stack its last stage, a hierarchical composition its last level.
  Any other module is not available.
* A ``torch.compile`` wrapper is looked through, and the hooks sit on the eager modules: hooks
  added to a compiled module after compilation are not guarded by default
  (``torch._dynamo.config.skip_nnmodule_hook_guards``), so the forward that is recorded must be
  the eager one (``RepresentationRecorder.model``).
* Every declared site must run exactly once per forward. A site that did not run (a head chosen at
  run time, such as PyG Polynormer's ``_global`` switch) or ran more than once makes that forward's
  representation not available; it is never taken from another call.
* Node-level blocks become one row per molecule by the mean over its atoms (Hu et al. 2022,
  https://arxiv.org/abs/2208.08337); graph-level blocks are used as they are.
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

from milia_pipeline.models.capabilities import (
    ModelCapabilityError,
    RepresentationSpec,
    attached_capabilities,
)

__all__ = [
    "RepresentationBlock",
    "RepresentationRecorder",
    "RepresentationSite",
    "RepresentationUnavailableError",
    "molecule_blocks",
    "recording_representation",
    "representation_sites",
    "representation_unavailable_reason",
    "resolve_submodule",
]


class RepresentationUnavailableError(ModelCapabilityError):
    """The model has no representation to take, or a forward did not produce it; ``reason`` says
    why."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


@dataclass(frozen=True)
class RepresentationSite:
    """A declared site resolved in a built model.

    Args:
        network: The built network that declares the site (class name in messages).
        module: The submodule whose input or output is taken.
        spec: The declaration.
        label: Path of the network from the model's root (``"model"``, ``"models.1"``;
            ``"<root>"`` for the model itself), which names the block.
    """

    network: nn.Module
    module: nn.Module
    spec: RepresentationSpec
    label: str


@dataclass(frozen=True)
class RepresentationBlock:
    """One network's representation from one forward: ``values`` (2-D, detached) at ``level``."""

    label: str
    network: str
    level: str
    values: torch.Tensor


def _eager(module: Any) -> Any:
    from milia_pipeline.models.training.module_utils import unwrap_compiled

    return unwrap_compiled(module)


def resolve_submodule(root: nn.Module, path: str) -> nn.Module:
    """The submodule of ``root`` at dotted ``path``; an integer part indexes a sequence of modules.

    Raises:
        RepresentationUnavailableError: A part that names no submodule.
    """
    module: Any = root
    for part in path.split("."):
        children = getattr(module, "_modules", None)
        if not isinstance(children, dict):
            raise RepresentationUnavailableError(
                f"{type(root).__name__}: {path!r} does not name a submodule ({part!r} has none)"
            )
        if part.lstrip("-").isdigit() and isinstance(module, nn.ModuleList | nn.Sequential):
            position = int(part)
            if not -len(module) <= position < len(module):
                raise RepresentationUnavailableError(
                    f"{type(root).__name__}: {path!r} indexes {position} of {len(module)} modules"
                )
            module = module[position]
        elif isinstance(children.get(part), nn.Module):
            module = children[part]
        else:
            raise RepresentationUnavailableError(
                f"{type(root).__name__}: {path!r} does not name a submodule ({part!r} not found)"
            )
    return module


def _parts(module: nn.Module) -> tuple[nn.Module, ...] | None:
    """The parts a MILIA composition declares, read from its class (never delegated)."""
    declare = getattr(type(module), "representation_parts", None)
    return tuple(declare(module)) if callable(declare) else None


def representation_sites(model: nn.Module) -> tuple[RepresentationSite, ...]:
    """The declared representation sites of a built model, in block order.

    Raises:
        RepresentationUnavailableError: A network declares no representation, a declared path
            does not resolve, or a module is neither a built network nor a MILIA composition.
    """
    sites: list[RepresentationSite] = []

    def visit(module: nn.Module, label: str) -> None:
        module = _eager(module)
        capabilities = attached_capabilities(module)
        if capabilities is not None:
            spec = capabilities.representation
            if spec is None:
                raise RepresentationUnavailableError(
                    f"{type(module).__name__} (at {label or ROOT_LABEL}) declares no representation"
                )
            target = resolve_submodule(module, spec.module)
            sites.append(RepresentationSite(module, target, spec, label or ROOT_LABEL))
            return
        parts = _parts(module)
        if parts is None:
            raise RepresentationUnavailableError(
                f"{type(module).__name__} (at {label or ROOT_LABEL}) is neither a network built with its "
                "capabilities nor a composition that declares its representation parts"
            )
        if not parts:
            raise RepresentationUnavailableError(
                f"{type(module).__name__} (at {label or ROOT_LABEL}) declares no representation parts"
            )
        for part in parts:
            visit(part, _child_label(module, part, label))

    visit(model, "")
    return tuple(sites)


ROOT_LABEL = "<root>"


def _child_label(parent: nn.Module, child: nn.Module, label: str) -> str:
    """The path of ``child`` from the model's root (``"model"``, ``"models.1"``)."""
    for name, module in parent.named_modules():
        if module is child and name:
            return f"{label}.{name}" if label else name
    return label


def representation_unavailable_reason(model: nn.Module) -> str | None:
    """Why ``model`` has no representation to take, or ``None`` when every site resolves."""
    try:
        representation_sites(model)
    except RepresentationUnavailableError as error:
        return error.reason
    return None


def _first_tensor(value: Any, index: int, what: str) -> torch.Tensor:
    if isinstance(value, tuple | list):
        if index >= len(value):
            raise RepresentationUnavailableError(
                f"{what} has {len(value)} elements, not {index + 1}"
            )
        value = value[index]
    elif index != 0:
        raise RepresentationUnavailableError(
            f"{what} is not a tuple, so index {index} is undefined"
        )
    if not torch.is_tensor(value):
        raise RepresentationUnavailableError(f"{what} is {type(value).__name__}, not a tensor")
    return value


class RepresentationRecorder:
    """Hooks on every declared site of one model; :meth:`take` returns one forward's blocks.

    Call :attr:`model` (the eager module) for the forwards to record.
    """

    def __init__(self, model: nn.Module, sites: Sequence[RepresentationSite]):
        self.model = _eager(model)
        self.sites = tuple(sites)
        self._values: list[list[torch.Tensor]] = [[] for _ in self.sites]
        self._errors: list[str | None] = [None for _ in self.sites]
        self._handles: list[Any] = []

    def _hook(self, position: int, site: RepresentationSite):
        spec = site.spec
        what = f"{type(site.network).__name__}.{spec.module} {spec.site}" + (
            f" [{spec.index}]" if spec.index else ""
        )

        def store(value: Any) -> None:
            try:
                tensor = _first_tensor(value, spec.index, what)
            except RepresentationUnavailableError as error:
                self._errors[position] = error.reason
                return
            # A copy: a later in-place operation of the model must not change the recorded value
            self._values[position].append(tensor.detach().clone())

        if spec.site == "input":

            def pre_hook(_module: nn.Module, args: tuple[Any, ...]) -> None:
                store(args)

            return site.module.register_forward_pre_hook(pre_hook)

        def hook(_module: nn.Module, _args: tuple[Any, ...], output: Any) -> None:
            store(output)

        return site.module.register_forward_hook(hook)

    def attach(self) -> None:
        for position, site in enumerate(self.sites):
            self._handles.append(self._hook(position, site))

    def detach(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    def reset(self) -> None:
        self._values = [[] for _ in self.sites]
        self._errors = [None for _ in self.sites]

    def take(self) -> tuple[RepresentationBlock, ...]:
        """The blocks of the forward since the last ``take`` (or ``reset``), then reset.

        Raises:
            RepresentationUnavailableError: A site that did not run, or ran more than once, or
                gave no tensor.
        """
        try:
            blocks = []
            for site, values, error in zip(self.sites, self._values, self._errors, strict=True):
                name = f"{type(site.network).__name__}.{site.spec.module} ({site.label})"
                if error is not None:
                    raise RepresentationUnavailableError(f"{name}: {error}")
                if len(values) != 1:
                    raise RepresentationUnavailableError(
                        f"{name} ran {len(values)} times in one forward; its representation is "
                        "taken from exactly one call"
                    )
                value = values[0]
                if value.dim() == 1:
                    value = value.unsqueeze(-1)
                blocks.append(
                    RepresentationBlock(
                        site.label, type(site.network).__name__, site.spec.level, value
                    )
                )
            return tuple(blocks)
        finally:
            self.reset()


@contextlib.contextmanager
def recording_representation(model: nn.Module) -> Iterator[RepresentationRecorder]:
    """Record the representation of ``model`` during the block; hooks are removed on exit.

    Raises:
        RepresentationUnavailableError: ``model`` has no representation to take (before any hook
            is added).
    """
    recorder = RepresentationRecorder(model, representation_sites(model))
    recorder.attach()
    try:
        yield recorder
    finally:
        recorder.detach()


def molecule_blocks(
    blocks: Sequence[RepresentationBlock],
    batch: torch.Tensor | None,
    num_graphs: int,
) -> list[torch.Tensor]:
    """One ``[num_graphs, width]`` tensor per block: node-level rows averaged per molecule.

    Args:
        blocks: One forward's blocks (:meth:`RepresentationRecorder.take`).
        batch: The molecule of each atom (``None``: one molecule).
        num_graphs: The number of molecules in the forward.

    Raises:
        RepresentationUnavailableError: A block whose rows are neither one per atom (node level)
            nor one per molecule (graph level).
    """
    from milia_pipeline.models.readout import global_pool

    num_nodes = batch.numel() if batch is not None else None
    result = []
    for block in blocks:
        values = block.values.float()
        if block.level == "node":
            if num_nodes is not None and values.size(0) != num_nodes:
                raise RepresentationUnavailableError(
                    f"{block.network} ({block.label}): node-level representation has "
                    f"{values.size(0)} rows for {num_nodes} atoms"
                )
            values = global_pool(values, batch, "mean", size=num_graphs)
        elif values.size(0) != num_graphs:
            raise RepresentationUnavailableError(
                f"{block.network} ({block.label}): graph-level representation has "
                f"{values.size(0)} rows for {num_graphs} molecules"
            )
        result.append(values)
    return result
