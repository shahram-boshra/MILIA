"""Per-molecule loss weights from each label's uncertainty (``models.training.loss.sample_weighting``).

A dataset that declares ``uncertainty_handling`` stores each molecule's label uncertainty σ on its
graph (``uncertainty``; DMC: ``std``, the statistical error bar of ``Etot`` in Hartree, VQM24
Table III). With ``sample_weighting.enabled``, the training loss weighs molecule i by

    wᵢ = 1 / (σᵢ² + τ²)        (τ² = ``additional_variance``, in the label's units squared)

and each batch's loss is the weighted mean Σ wᵢ lᵢ / Σ wᵢ.

- Inverse-variance weights are the weighted-least-squares weights (Aitken; NIST/SEMATECH
  e-Handbook 4.1.4.3): optimal and the Gaussian maximum-likelihood solution for a linear model
  with known variances, and adapted to neural networks by Mai et al., "Batch Inverse-Variance
  Weighting: Deep Heteroscedastic Regression" (arXiv 2107.04497).
- τ² is the smooth lower bound on the variance that keeps molecules with very small σ from
  dominating (BIV's ε; Cochrane Handbook ch. 10: random-effects weights add the between-study
  variance Tau²). It is the user's setting; 0 gives pure inverse variance.
- The per-batch weighted mean (PyTorch's weighted ``mean``, BIV's batch normalization, Keras's
  ``mean_with_sample_weight``) does not depend on the weights' scale (σ in Hartree gives weights
  of about 10⁶).
- The weights apply to the training loss only: ``val_loss`` and every metric stay unweighted, the
  shared measure of model quality (Keras weighs validation only with ``val_sample_weights``;
  scikit-learn routes weights to fitting and to scoring by separate requests).

Scope: graph-level regression with one target column and a squared-error loss (``mse``; ``rmse``
as the square root of the weighted mean squared error). σ is the error bar of one molecule-level
value; 1/σ² is the squared-error (Gaussian) likelihood weight — absolute error's Laplace
likelihood weighs by 1/b ∝ 1/σ, and Huber has no single variance weight. Anything else with
weighting enabled is refused before training.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

from milia_pipeline.exceptions import ConfigurationError
from milia_pipeline.models.task_spec import known_task, task_spec

STRATEGIES = ("inverse_variance",)
UNCERTAINTY_ATTRIBUTE = "uncertainty"
_CONFIG_KEY = "models.training.loss.sample_weighting"


@dataclass(frozen=True)
class SampleWeighting:
    """The resolved weighting of one training run."""

    strategy: str
    additional_variance: float
    root: bool  # rmse: the square root of the weighted mean squared error

    def weights(self, batch: Any) -> torch.Tensor:
        """``[rows, 1]`` weights 1/(σ² + τ²) of a batch's molecules."""
        sigma = getattr(batch, UNCERTAINTY_ATTRIBUTE, None)
        if not isinstance(sigma, torch.Tensor):
            raise ConfigurationError(
                message="Sample weighting needs each molecule's uncertainty; this batch has none",
                config_key=_CONFIG_KEY,
                actual_value=None,
                expected_value=f"graphs with '{UNCERTAINTY_ATTRIBUTE}'",
            )
        variance = sigma.reshape(-1, 1).to(torch.float64) ** 2 + self.additional_variance
        if not bool(torch.all(torch.isfinite(variance) & (variance > 0))):
            raise ConfigurationError(
                message=(
                    "Sample weighting needs a positive, finite σ² + additional_variance for every "
                    "molecule"
                ),
                config_key=_CONFIG_KEY,
                actual_value=f"min σ² + τ² = {float(variance.min())}",
                expected_value="> 0",
            )
        return 1.0 / variance

    def loss(self, output: torch.Tensor, target: torch.Tensor, batch: Any) -> torch.Tensor:
        """The batch's weighted mean squared error (its square root for ``rmse``)."""
        weights = self.weights(batch).to(
            output.dtype if output.is_floating_point() else torch.float32
        )
        squared = (output - target) ** 2  # [rows, 1]
        mean = (weights * squared).sum() / weights.sum()
        return torch.sqrt(mean) if self.root else mean

    def record(self) -> dict[str, Any]:
        """What ``run_info`` records of the weighting."""
        return {
            "strategy": self.strategy,
            "additional_variance": self.additional_variance,
            "source": UNCERTAINTY_ATTRIBUTE,
            "reduction": "weighted_mean",
            "applies_to": "training loss",
        }


def _squared_error_kind(loss_fn: nn.Module) -> bool | None:
    """``False`` for MSE, ``True`` for RMSE, ``None`` for any other loss."""
    from milia_pipeline.models.training.loss_functions import RMSELoss, WeightedMSELoss

    if isinstance(loss_fn, RMSELoss):
        return True
    if isinstance(loss_fn, (nn.MSELoss, WeightedMSELoss)):
        return False
    return None


def resolve_sample_weighting(
    training_config: dict[str, Any],
    *,
    loss_fn: nn.Module,
    task_type: str | None,
    out_channels: int | None,
    dataset_type: str | None,
    sample_graph: Any,
) -> SampleWeighting | None:
    """
    The run's sample weighting, or ``None`` when ``sample_weighting.enabled`` is not set.

    Raises:
        ConfigurationError: An invalid setting, or weighting enabled outside its scope (the
            reason names the task, the target count, the loss or the dataset).
    """
    section = ((training_config or {}).get("loss") or {}).get("sample_weighting") or {}
    if not isinstance(section, dict):
        raise ConfigurationError(
            message="sample_weighting must be a mapping",
            config_key=_CONFIG_KEY,
            actual_value=section,
            expected_value="{enabled, strategy, additional_variance}",
        )
    if not section.get("enabled", False):
        return None

    strategy = section.get("strategy", "inverse_variance")
    if strategy not in STRATEGIES:
        raise ConfigurationError(
            message=f"Unknown sample weighting strategy '{strategy}'",
            config_key=f"{_CONFIG_KEY}.strategy",
            actual_value=strategy,
            expected_value=" | ".join(STRATEGIES),
        )
    tau2 = section.get("additional_variance", 0.0)
    if isinstance(tau2, bool) or not isinstance(tau2, (int, float)) or not tau2 >= 0:
        raise ConfigurationError(
            message="additional_variance must be a non-negative number (the label's units squared)",
            config_key=f"{_CONFIG_KEY}.additional_variance",
            actual_value=tau2,
            expected_value=">= 0",
        )

    def refuse(reason: str, actual: Any, expected: str) -> ConfigurationError:
        return ConfigurationError(
            message=f"Sample weighting is enabled but {reason}",
            config_key=f"{_CONFIG_KEY}.enabled",
            actual_value=actual,
            expected_value=expected,
        )

    spec = task_spec(task_type) if known_task(task_type) else None
    if spec is None or not (spec.level == "graph" and spec.is_regression):
        raise refuse(
            "the task is not graph-level regression: the uncertainty is the error bar of one "
            "molecule-level value",
            task_type,
            "graph_regression",
        )
    if out_channels != 1:
        raise refuse(
            "the model has more than one target column: the uncertainty describes one",
            out_channels,
            "1 target",
        )
    root = _squared_error_kind(loss_fn)
    if root is None:
        raise refuse(
            f"the loss is {type(loss_fn).__name__}: inverse-variance weights are the squared-error "
            "(Gaussian) likelihood weights",
            type(loss_fn).__name__,
            "mse | rmse",
        )
    from milia_pipeline.config.config_accessors import _dataset_supports_feature

    if not dataset_type or not _dataset_supports_feature(dataset_type, "uncertainty_handling"):
        raise refuse(
            f"the {dataset_type} dataset has no per-molecule uncertainty "
            "(feature uncertainty_handling)",
            dataset_type,
            "a dataset with uncertainty_handling (DMC)",
        )
    if not isinstance(getattr(sample_graph, UNCERTAINTY_ATTRIBUTE, None), torch.Tensor):
        raise refuse(
            f"the processed graphs carry no '{UNCERTAINTY_ATTRIBUTE}' (re-process the dataset with "
            "its uncertainty_handling section)",
            None,
            f"graphs with '{UNCERTAINTY_ATTRIBUTE}'",
        )
    return SampleWeighting(strategy=strategy, additional_variance=float(tau2), root=root)
