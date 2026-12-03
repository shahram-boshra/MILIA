"""The configuration of an HPO study's final model: the run's models section with the best parameters.

The final model is trained by standard training (``main._run_standard_training``) from this
configuration, so its checkpoint records what any training records (run information, calibration,
target scaling, featurization). One training path for the trials' winner and for every other
model: Optuna's "Re-use the best trial" recipe reproduces the best model with code shared with the
objective; Google's Rules of ML #32 (re-use code between pipelines) and Sculley et al.'s "pipeline
jungles" warn against a second, drifting training path.

A best parameter is named ``<category>.<name>`` (``search_space_builder``: ``f"{category}.{name}"``)
and lands where standard training reads that category.
"""

from __future__ import annotations

import copy
from typing import Any

from milia_pipeline.exceptions import HPOConfigurationError

# category -> path in the models section where standard training reads it
BEST_PARAM_TARGETS: dict[str, tuple[str, ...]] = {
    "hyperparameters": ("hyperparameters",),
    "optimizer": ("training", "optimizer", "params"),
    "scheduler": ("training", "scheduler", "params"),
    "loss": ("training", "loss", "params"),
    "training": ("training",),
}


def _section(root: dict[str, Any], path: tuple[str, ...]) -> dict[str, Any]:
    node = root
    for key in path:
        child = node.get(key)
        if not isinstance(child, dict):
            child = {}
            node[key] = child
        node = child
    return node


def apply_best_params(
    models_config: dict[str, Any],
    best_params: dict[str, Any],
    *,
    final_epochs: int | None = None,
) -> dict[str, Any]:
    """
    A copy of ``models_config`` with the study's best parameters where standard training reads them.

    Args:
        models_config: The run's ``models`` section (not modified).
        best_params: The study's best parameters, ``{"<category>.<name>": value}``.
        final_epochs: ``models.training.final_training_epochs``: the final model's epochs
            (``None``: the configured ``models.training.epochs``).

    Returns:
        The final model's ``models`` section.

    Raises:
        HPOConfigurationError: A parameter whose category standard training does not read; the
            final model would otherwise silently ignore a tuned value.
    """
    final = copy.deepcopy(models_config)
    for key, value in best_params.items():
        category, _, name = key.partition(".")
        if not name or category not in BEST_PARAM_TARGETS:
            raise HPOConfigurationError(
                f"Best parameter '{key}' has no place in standard training; the search space "
                f"categories the final model applies are {', '.join(BEST_PARAM_TARGETS)}",
                config_key=f"models.hpo.search_space.{category}",
                actual_value=key,
                expected_value=f"<category>.<name> with category in {sorted(BEST_PARAM_TARGETS)}",
            )
        _section(final, BEST_PARAM_TARGETS[category])[name] = value
    if final_epochs is not None:
        _section(final, ("training",))["epochs"] = final_epochs
    return final
