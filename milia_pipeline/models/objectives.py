"""What a network is trained with beyond its task's loss: its own loss terms and training phases.

Some networks are defined with more than the loss of the task they serve:

- a loss term of the network itself: PyG ``VGAE`` maximises the evidence lower bound, whose second
  term is the KL divergence of the encoder's posterior from the prior (Kipf & Welling,
  *Variational Graph Auto-Encoders*, 2016); PyG computes it with ``kl_loss()`` from the last
  ``encode`` and its example adds it scaled by one over the graph's node count
  (``examples/autoencoder.py``). :class:`LossTerm` adds it so, per batch;
- training phases: PyG ``Polynormer`` trains its local attention alone for a warm-up, then its
  local and global attention (Deng et al., ICLR 2024, Appendix H.2; the authors' code names the
  warm-up ``--local_epochs``); PyG builds it in the local phase and switches with ``_global``.
  :class:`TrainingPhase` names the switch and the hyperparameter giving the epochs before it.

A class's declaration is registered once (:func:`register_objective`). The factory attaches it to
each network it builds (:func:`attach_objective`) with the values of the hyperparameters its
phases name, which it records with the network's build inputs, so a rebuild from a checkpoint gets
them back; a network whose phases name a hyperparameter the configuration does not give is
refused. The phase a network is in belongs to its state dict (``<prefix>_milia_phase``), so every
checkpoint records it and every load restores it, through any path that saves or loads a state
dict; a state dict without it (written before phases) loads in the first phase.

The Trainer reads the declarations of every network of the model (:class:`TrainingSchedule`): it
adds the loss terms to the training loss only (``val_loss`` stays the task's loss for every model,
the quantity early stopping, ``best.pt`` and model comparison read), and starts each phase at the
first epoch after those of the phases before it.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field, replace
from typing import Any

import torch
from torch import nn

from milia_pipeline.models.capabilities import (
    ModelCapabilityError,
    RepresentationSpec,
    attach_capabilities,
    attached_capabilities,
)

__all__ = [
    "PHASE_KEY",
    "LossTerm",
    "TrainingObjective",
    "TrainingPhase",
    "TrainingSchedule",
    "attach_objective",
    "attached_objective",
    "declared_objective",
    "phase_of",
    "register_objective",
    "set_phase",
]

PHASE_KEY = "_milia_phase"
"""The state-dict entry (after the network's prefix) holding the index of the phase it is in."""

_ATTRIBUTE = "_milia_objective"


@dataclass(frozen=True)
class LossTerm:
    """A loss term the network computes itself, added to the task's training loss.

    Attributes:
        method: The network's method returning the term as a scalar tensor, computed from its last
            forward (PyG ``VGAE.kl_loss``); it is divided by the batch's node count.
    """

    method: str


@dataclass(frozen=True)
class TrainingPhase:
    """A phase the network enters during training, after the epochs of the phases before it.

    Attributes:
        name: The phase, for messages (``"global"``).
        switch: The network's attribute set to ``True`` while the phase is entered (PyG
            ``Polynormer._global``).
        after: The hyperparameter giving the number of epochs before the phase starts, counted
            from the start of the phase before it (``"local_epochs"``).
        representation: Where the network's representation is in this phase, when it moves
            (PyG ``Polynormer``'s global phase reads ``pred_global`` instead of ``pred_local``).
    """

    name: str
    switch: str
    after: str
    representation: RepresentationSpec | None = None


@dataclass(frozen=True)
class TrainingObjective:
    """The loss terms and phases a network is trained with besides its task's loss.

    Attributes:
        terms: Loss terms of the network itself.
        phases: The phases after the one it is built in, in order.
        idle: Submodules the class builds but its forward calls in no phase (PyG 2.8.1
            ``Polynormer.lin_in``: built and reset, never called), so their parameters take no
            part in any loss; every other parameter must (``tests/test_contract_model_calls.py``).
    """

    terms: tuple[LossTerm, ...] = ()
    phases: tuple[TrainingPhase, ...] = ()
    idle: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not all(isinstance(term, LossTerm) for term in self.terms):
            raise ModelCapabilityError("TrainingObjective.terms must be LossTerm declarations")
        if not all(isinstance(phase, TrainingPhase) for phase in self.phases):
            raise ModelCapabilityError(
                "TrainingObjective.phases must be TrainingPhase declarations"
            )
        if len({phase.after for phase in self.phases}) != len(self.phases):
            raise ModelCapabilityError("Each TrainingPhase names its own 'after' hyperparameter")

    @property
    def hyperparameters(self) -> tuple[str, ...]:
        """The hyperparameters the phases name, which the factory reads and records."""
        return tuple(phase.after for phase in self.phases)


_OBJECTIVES: dict[str, TrainingObjective] = {}


def register_objective(target: str, objective: TrainingObjective) -> None:
    """Declare the objective of the class at dotted path ``target`` and its subclasses."""
    if not isinstance(objective, TrainingObjective):
        raise ModelCapabilityError(
            f"register_objective needs a TrainingObjective, got {objective!r}"
        )
    _OBJECTIVES[target] = objective


def declared_objective(model_class: type) -> TrainingObjective | None:
    """The objective declared for ``model_class`` or its nearest base, else ``None``."""
    for cls in model_class.__mro__:
        objective = _OBJECTIVES.get(f"{cls.__module__}.{cls.__qualname__}")
        if objective is not None:
            return objective
    return None


@dataclass
class _Attached:
    objective: TrainingObjective
    epochs: dict[str, int]
    base_representation: RepresentationSpec | None
    phase: int = 0
    starts: tuple[int, ...] = field(default=())


def _attached(module: Any) -> _Attached | None:
    # The module's own attribute only: a MILIA wrapper delegates unknown attributes to the network
    # it wraps (``__getattr__``), and must not pass for that network
    attached = getattr(module, "__dict__", {}).get(_ATTRIBUTE)
    return attached if isinstance(attached, _Attached) else None


def _epoch_count(network: nn.Module, key: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(
            f"{type(network).__name__}: {key} must be a whole number of epochs (>= 0), got "
            f"{value!r}"
        )
    return value


def attach_objective(
    network: nn.Module, objective: TrainingObjective, hyperparameters: Mapping[str, Any]
) -> dict[str, int]:
    """Attach ``objective`` to ``network``, in its first phase; return the phase hyperparameters.

    Raises:
        ValueError: A hyperparameter a phase names is not given, or is not a number of epochs.
    """
    missing = [key for key in objective.hyperparameters if hyperparameters.get(key) is None]
    if missing:
        phases = "; ".join(
            f"its {phase.name} phase starts after {phase.after} epochs"
            for phase in objective.phases
        )
        raise ValueError(
            f"{type(network).__name__} trains in phases ({phases}): set {', '.join(missing)} in "
            "models.hyperparameters"
        )
    epochs = {
        key: _epoch_count(network, key, hyperparameters[key]) for key in objective.hyperparameters
    }
    starts, start = [], 0
    for phase in objective.phases:
        start += epochs[phase.after]
        starts.append(start)
    capabilities = attached_capabilities(network)
    attached = _Attached(
        objective,
        epochs,
        capabilities.representation if capabilities is not None else None,
        starts=tuple(starts),
    )
    first_attach = _attached(network) is None
    object.__setattr__(network, _ATTRIBUTE, attached)
    if objective.phases and first_attach:
        network.register_state_dict_post_hook(_save_phase)
        network.register_load_state_dict_pre_hook(_load_phase)
    set_phase(network, 0)
    return dict(epochs)


def attached_objective(network: Any) -> TrainingObjective | None:
    """The objective attached to ``network`` by the factory, else ``None``."""
    attached = _attached(network)
    return attached.objective if attached is not None else None


def phase_of(network: Any) -> int:
    """The index of the phase ``network`` is in (0: the one it is built in)."""
    attached = _attached(network)
    return attached.phase if attached is not None else 0


def set_phase(network: nn.Module, index: int) -> None:
    """Put ``network`` in phase ``index``: the switches of the phases up to it on, the rest off.

    The network's representation follows the phase (the last entered phase's declaration, else
    the one it was built with).

    Raises:
        ValueError: ``index`` is not a phase of the network.
    """
    attached = _attached(network)
    if attached is None:
        raise ValueError(f"{type(network).__name__} has no training phases attached")
    phases = attached.objective.phases
    if not 0 <= index <= len(phases):
        raise ValueError(
            f"{type(network).__name__} has {len(phases)} phase(s) after its first; got phase {index}"
        )
    for position, phase in enumerate(phases):
        setattr(network, phase.switch, position < index)
    attached.phase = index
    representation = attached.base_representation
    for phase in phases[:index]:
        if phase.representation is not None:
            representation = phase.representation
    capabilities = attached_capabilities(network)
    if capabilities is not None and capabilities.representation != representation:
        attach_capabilities(network, replace(capabilities, representation=representation))


def _save_phase(module: nn.Module, state_dict: dict, prefix: str, local_metadata: dict) -> None:
    attached = _attached(module)
    if attached is not None:
        state_dict[prefix + PHASE_KEY] = torch.tensor(attached.phase, dtype=torch.long)


def _load_phase(
    module: nn.Module,
    state_dict: dict,
    prefix: str,
    local_metadata: dict,
    strict: bool,
    missing_keys: list,
    unexpected_keys: list,
    error_msgs: list,
) -> None:
    value = state_dict.pop(prefix + PHASE_KEY, None)
    index = 0 if value is None else int(value)
    try:
        set_phase(module, index)
    except ValueError as error:
        error_msgs.append(f"{prefix}{PHASE_KEY}: {error}")


class TrainingSchedule:
    """The declared loss terms and phases of every network of a model, as the Trainer runs them."""

    def __init__(self, model: Any) -> None:
        # A module (a stand-in without registered submodules, such as a test double, has none)
        real = isinstance(model, nn.Module) and isinstance(getattr(model, "_modules", None), dict)
        modules = model.named_modules() if real else ()
        found = [(path, module, _attached(module)) for path, module in modules if _attached(module)]
        self._paths = {id(module): path for path, module, _ in found}
        self._networks: list[tuple[str, nn.Module, _Attached]] = [
            (path or type(module).__name__, module, attached) for path, module, attached in found
        ]

    def idle_parameters(self) -> set[str]:
        """The model's parameter names (``named_parameters``) of the networks' idle submodules."""
        names = set()
        for _, network, attached in self._networks:
            path = self._paths[id(network)]
            for idle in attached.objective.idle:
                for name, _ in network.get_submodule(idle).named_parameters():
                    names.add(".".join(part for part in (path, idle, name) if part))
        return names

    def __bool__(self) -> bool:
        return bool(self._networks)

    def _phased(self) -> Iterator[tuple[str, nn.Module, _Attached]]:
        return ((n, m, a) for n, m, a in self._networks if a.objective.phases)

    @property
    def has_terms(self) -> bool:
        """Some network declares a loss term of its own."""
        return any(a.objective.terms for _, _, a in self._networks)

    def loss_terms(self, batch_nodes: int) -> torch.Tensor | None:
        """The networks' own loss terms after the last forward, each over ``batch_nodes``."""
        total = None
        for _, network, attached in self._networks:
            for term in attached.objective.terms:
                value = getattr(network, term.method)() / batch_nodes
                total = value if total is None else total + value
        return total

    def begin_epoch(self, epoch: int) -> list[tuple[str, nn.Module, TrainingPhase]]:
        """Put each network in the phase epoch ``epoch`` belongs to; return the phases entered."""
        entered = []
        for name, network, attached in self._phased():
            index = sum(1 for start in attached.starts if start <= epoch)
            if index == attached.phase:
                continue
            new = (
                attached.objective.phases[attached.phase : index] if index > attached.phase else ()
            )
            set_phase(network, index)
            entered.extend((name, network, phase) for phase in new)
        return entered

    @property
    def phase_count(self) -> int:
        """The most phases after its first any network has (0: none)."""
        return max((len(a.objective.phases) for _, _, a in self._phased()), default=0)

    def enter(self, index: int) -> None:
        """Put every network in phase ``index``, or its last phase if it has fewer."""
        for _, network, attached in self._phased():
            set_phase(network, min(index, len(attached.objective.phases)))

    def in_last_phase(self) -> bool:
        """Every network is in its last phase (true for a model without phases)."""
        return all(a.phase == len(a.objective.phases) for _, _, a in self._phased())

    def phase_plan(self, max_epochs: int) -> list[str]:
        """One line per phased network: the epoch each phase starts, and phases never reached."""
        lines = []
        for name, network, attached in self._phased():
            parts = [
                f"{phase.name} from epoch {start + 1}"
                if start < max_epochs
                else f"{phase.name} not reached ({phase.after}={attached.epochs[phase.after]} >= "
                f"{max_epochs} epochs)"
                for phase, start in zip(attached.objective.phases, attached.starts, strict=True)
            ]
            lines.append(f"{name} ({type(network).__name__}): {'; '.join(parts)}")
        return lines

    def reaches_last_phase(self, max_epochs: int) -> bool:
        """Every network's last phase starts within ``max_epochs`` epochs."""
        return all(a.starts[-1] < max_epochs for _, _, a in self._phased())
