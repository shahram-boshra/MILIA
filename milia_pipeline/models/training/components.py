"""The training components built from a ``models.training`` section: one construction for every job.

Standard training (``main.run_training``), every HPO trial and cross-validation fold
(``hpo_manager``) and the HPO final model (standard training, F130) build the loss, optimizer,
scheduler and target scaling here, from the same section. A trial's section is the run's section
with the trial's parameters applied by category (``hpo.best_params.apply_best_params``), so a trial
trains as the final model will: every tuner builds a trial from the user's full configuration with
only the searched values replaced (W&B Sweeps, KerasTuner, Ray Tune, Hydra's sweepers), and the best
trial is reproduced with the objective's own code (Optuna "Re-use the best trial"; Google Rules of
ML #32).

:func:`objective_definition` is what a study records of this construction (``milia.objective``):
values measured under another definition are on another footing and are not compared in one study.
"""

from __future__ import annotations

import json
from typing import Any

from torch import nn

DEFAULT_TARGET_SCALING = "standard"


def build_loss(training_config: dict[str, Any], task_type: str | None) -> nn.Module:
    """The configured loss (``loss.name``, ``loss.params``); no name: the task's default loss.

    Without a task type the configured loss is built as named (there is no task to check it
    against or take a default from); with neither, the call is refused.

    Raises:
        ValueError: No loss name and no task type.
    """
    from milia_pipeline.models.training.loss_functions import LossRegistry

    loss_config = (training_config or {}).get("loss") or {}
    name = loss_config.get("name") or None
    params = loss_config.get("params") or {}
    if task_type is None:
        if name is None:
            raise ValueError(
                "No loss configured (models.training.loss.name) and no task type to take the "
                "default loss from"
            )
        return LossRegistry.get_loss(name, params)
    return LossRegistry.get_loss_for_task(task_type=task_type, name=name, params=params)


def build_optimizer(model: nn.Module, training_config: dict[str, Any]) -> Any:
    """The configured optimizer (``optimizer.name``, default ``adam``; ``optimizer.params``)."""
    from milia_pipeline.models.training.optimizers import OptimizerRegistry

    optimizer_config = (training_config or {}).get("optimizer") or {}
    return OptimizerRegistry.get_optimizer(
        name=str(optimizer_config.get("name", "adam")).lower(),
        model_parameters=model.parameters(),
        params=optimizer_config.get("params") or {},
    )


def build_scheduler(optimizer: Any, training_config: dict[str, Any]) -> Any | None:
    """The configured scheduler, or ``None`` unless ``scheduler.enabled``."""
    scheduler_config = (training_config or {}).get("scheduler") or {}
    if not scheduler_config.get("enabled", False):
        return None
    from milia_pipeline.models.training.schedulers import SchedulerRegistry

    return SchedulerRegistry.get_scheduler(
        name=str(scheduler_config.get("name", "reduce_on_plateau")).lower(),
        optimizer=optimizer,
        params=scheduler_config.get("params") or {},
    )


def target_scaling(training_config: dict[str, Any]) -> str | None:
    """``target_scaling`` (``standard`` unless configured; ``null``: none)."""
    return (training_config or {}).get("target_scaling", DEFAULT_TARGET_SCALING)


def _fixed(section: dict[str, Any] | None, searched: set[str]) -> dict[str, Any]:
    return {
        k: v for k, v in sorted(((section or {}).get("params") or {}).items()) if k not in searched
    }


def objective_definition(
    models_config: dict[str, Any],
    search_space: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    What a study's values depend on besides the searched parameters (recorded as ``milia.objective``).

    The loss, optimizer and scheduler with their parameters that are not searched, target scaling,
    sample weighting and the target selection, from the run's ``models`` section. JSON-normalized,
    as an Optuna study stores its user attributes.
    """
    training = (models_config or {}).get("training") or {}
    searched = {category: set(params or {}) for category, params in (search_space or {}).items()}
    loss = training.get("loss") or {}
    optimizer = training.get("optimizer") or {}
    scheduler = training.get("scheduler") or {}
    weighting = loss.get("sample_weighting") or {}
    definition = {
        "loss": {
            "name": loss.get("name") or None,
            "params": _fixed(loss, searched.get("loss", set())),
        },
        "optimizer": {
            "name": str(optimizer.get("name", "adam")).lower(),
            "params": _fixed(optimizer, searched.get("optimizer", set())),
        },
        "scheduler": {
            "enabled": bool(scheduler.get("enabled", False)),
            "name": str(scheduler.get("name", "reduce_on_plateau")).lower(),
            "params": _fixed(scheduler, searched.get("scheduler", set())),
        },
        "target_scaling": target_scaling(training),
        "sample_weighting": (
            {
                "strategy": weighting.get("strategy", "inverse_variance"),
                "additional_variance": weighting.get("additional_variance", 0.0),
            }
            if weighting.get("enabled", False)
            else None
        ),
        "target_selection": ((models_config or {}).get("selection") or {}).get("target_selection")
        or None,
    }
    return json.loads(json.dumps(definition, sort_keys=True, default=str))
