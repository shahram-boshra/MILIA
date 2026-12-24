"""
Model Composer

Compose multiple models into ensembles or stacked architectures.
Supports parallel ensembles, sequential stacking, and hierarchical composition.

Pydantic V2 Migration (Phase 34):
    - Migrated from @dataclass to Pydantic BaseModel (mutable)
    - Uses ConfigDict(arbitrary_types_allowed=True) for nn.Module field in ModelSpec
    - Uses Field(default_factory=list) for mutable defaults
    - Preserves custom to_dict() methods for nested serialization
    - NON-BREAKING: Same constructor API and attribute access preserved

Author: milia Team
Version: 1.1.0
"""

import logging
from copy import deepcopy
from typing import Any

import torch
import torch.nn as nn
from pydantic import BaseModel, ConfigDict, Field

# Import exceptions
from milia_pipeline.exceptions import ModelError
from milia_pipeline.models._graph_output import produces_graph_output
from milia_pipeline.models.builders.composition_links import MemberLink, build_member_link
from milia_pipeline.models.call_plan import CallPlan, call_plan, combined_inputs
from milia_pipeline.models.output_width import (
    output_width,
    record_output_width,
)
from milia_pipeline.models.readout import DEFAULT_READOUT, validate_readout
from milia_pipeline.models.task_spec import task_spec

logger = logging.getLogger(__name__)


# =============================================================================
# GRAPH POOLING WITHOUT HOST SYNCS (PA-1d / F19)
# =============================================================================
# PyG's scatter computes `int(index.max()) + 1` when no output size is given — a device→host
# sync on every pooled forward pass. The graph count is known for free: `Batch.num_graphs` is a
# Python int set at collation. These helpers thread that count through, so composed models pool
# with `size=` and decide "node-level vs graph-level" without reading tensor values.


def _global_pool(
    x: torch.Tensor,
    batch: torch.Tensor | None,
    pooling_method: str = "mean",
    size: int | None = None,
) -> torch.Tensor:
    """Pool node features to graph features with a readout (``models.readout``; another name is
    refused); ``size`` (graph count) avoids PyG's inferred size."""
    from milia_pipeline.models.readout import global_pool

    return global_pool(x, batch, pooling_method, size=size)


def _resolve_num_graphs(num_graphs: int | None, batch: torch.Tensor | None) -> int | None:
    """Graph count without a device sync: given count; 1 without a batch vector; else unknown.

    Only a real ``int`` is trusted as a given count (anything else — e.g. a mock attribute — is
    treated as unknown and decided from shapes).
    """
    if isinstance(num_graphs, int):
        return num_graphs
    if batch is None or batch.numel() == 0:
        return 1
    return None


def _needs_graph_pooling(
    rows: int,
    num_graphs: int | None,
    batch: torch.Tensor | None,
    module: nn.Module | None = None,
) -> bool:
    """True when an output with ``rows`` rows is node-level and must be pooled.

    A ``module`` that declares graph-level output (:func:`produces_graph_output`) is never
    pooled again. Otherwise: known count → the original rule (``rows > num_graphs``); unknown
    count → node-level iff one row per node (``rows == batch.numel()``), a shape comparison that
    reads no tensor values.
    """
    if module is not None and produces_graph_output(module):
        return False
    if num_graphs is not None:
        return rows > num_graphs
    return batch is not None and rows == batch.numel()


# =============================================================================
# PYDANTIC MODELS
# =============================================================================


class ModelSpec(BaseModel):
    """
    Specification for a model in ensemble.

    Pydantic V2 Migration (Phase 34):
        - Migrated from @dataclass to Pydantic BaseModel (mutable)
        - Uses ConfigDict(arbitrary_types_allowed=True) for nn.Module field
        - Preserves custom to_dict() for backward compatibility
        - NON-BREAKING: Same constructor API and attribute access

    Attributes:
        model: The actual model instance
        weight: Weight for weighted fusion
        name: Model name (optional)
        level: Hierarchical level (for hierarchical strategy)
    """

    # Allow arbitrary types for nn.Module field
    model_config = ConfigDict(arbitrary_types_allowed=True)

    model: nn.Module
    weight: float = 1.0
    name: str | None = None
    level: int = 0  # For hierarchical composition

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return {
            "name": self.name or self.model.__class__.__name__,
            "weight": self.weight,
            "model_class": self.model.__class__.__name__,
            "level": self.level,
        }


class EnsembleConfig(BaseModel):
    """
    Configuration for model ensemble.

    Pydantic V2 Migration (Phase 34):
        - Migrated from @dataclass to Pydantic BaseModel (mutable)
        - Uses Field(default_factory=list) for mutable defaults
        - Uses ConfigDict(arbitrary_types_allowed=True) for nested ModelSpec with nn.Module
        - Preserves custom to_dict() for nested serialization
        - NON-BREAKING: Same constructor API and attribute access

    Attributes:
        name: Ensemble name
        task_type: Task type
        models: List of model specifications
        strategy: Composition strategy (parallel, sequential, hierarchical)
        fusion: Fusion method (mean, weighted, attention, voting)
    """

    # Allow arbitrary types for ModelSpec containing nn.Module
    model_config = ConfigDict(arbitrary_types_allowed=True)

    name: str
    task_type: str
    models: list[ModelSpec] = Field(default_factory=list)
    strategy: str = "parallel"
    fusion: str = "mean"

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return {
            "name": self.name,
            "task_type": self.task_type,
            "num_models": len(self.models),
            "models": [m.to_dict() for m in self.models],
            "strategy": self.strategy,
            "fusion": self.fusion,
        }


# =============================================================================
# EXCEPTIONS
# =============================================================================


class CompositionError(ModelError):
    """Exception raised for model composition errors."""

    def __init__(
        self,
        message: str,
        strategy: str | None = None,
        num_models: int | None = None,
        details: str | None = None,
    ):
        self.strategy = strategy
        self.num_models = num_models
        super().__init__(message, details=details)

    def __str__(self) -> str:
        msg = self.message
        if self.strategy:
            msg += f" [Strategy: {self.strategy}]"
        if self.num_models is not None:
            msg += f" [Models: {self.num_models}]"
        if self.details:
            msg += f". {self.details}"
        return msg


# =============================================================================
# MODEL COMPOSER
# =============================================================================


class ModelComposer:
    """
    Compose multiple models into ensembles or stacked architectures.

    Strategies:
    - parallel: Multiple models run in parallel, predictions aggregated
    - sequential: Output of model N → input of model N+1
    - hierarchical: Different models at different processing levels

    Fusion Methods:
    - mean: Simple average of predictions
    - weighted: Weighted average using model weights
    - attention: Learned attention weights
    - voting: Majority voting (classification only)

    Usage:
        >>> composer = ModelComposer(task_type="graph_regression")
        >>> composer.add_model(model1, weight=0.6)
        >>> composer.add_model(model2, weight=0.4)
        >>> composer.set_strategy("parallel")
        >>> composer.set_fusion("weighted")
        >>> ensemble = composer.build()
    """

    def __init__(self, task_type: str, name: str = "Ensemble"):
        """
        Initialize model composer.

        Args:
            task_type: Task type (e.g., "graph_regression", "node_classification")
            name: Ensemble name
        """
        self.task_type = task_type
        self.name = name
        self.models: list[ModelSpec] = []
        self.strategy = "parallel"
        self.fusion = "mean"
        self.readout = DEFAULT_READOUT
        self.input_width: int | None = None

        logger.debug(f"Initialized ModelComposer: task={task_type}, name={name}")

    def set_readout(self, readout: str) -> "ModelComposer":
        """The graph-level readout of the composed model (``models.readout``; validated)."""
        self.readout = validate_readout(readout)
        return self

    def set_input_width(self, width: int | None) -> "ModelComposer":
        """The width of the composition's node features (``builders/composition_links.py``)."""
        self.input_width = width
        return self

    # =========================================================================
    # MODEL MANAGEMENT
    # =========================================================================

    def add_model(
        self, model: nn.Module, weight: float = 1.0, name: str | None = None, level: int = 0
    ) -> "ModelComposer":
        """
        Add a model to the ensemble.

        Args:
            model: Model instance
            weight: Weight for weighted fusion (must be positive)
            name: Optional model name for identification
            level: Hierarchical level (0=first, 1=second, etc.) for hierarchical strategy

        Returns:
            Self for method chaining

        Raises:
            TypeError: If model is not nn.Module
            ValueError: If weight is not positive

        Example:
            >>> composer.add_model(gcn_model, weight=0.6, name="GCN")
            >>> composer.add_model(gat_model, weight=0.4, name="GAT")
            >>> # For hierarchical
            >>> composer.add_model(encoder, level=0, name="Encoder")
            >>> composer.add_model(decoder, level=1, name="Decoder")
        """
        if not isinstance(model, nn.Module):
            raise TypeError(f"model must be nn.Module instance, got {type(model).__name__}")

        if weight <= 0:
            raise ValueError(f"weight must be positive, got {weight}")

        if level < 0:
            raise ValueError(f"level must be non-negative, got {level}")

        spec = ModelSpec(model=model, weight=weight, name=name, level=level)
        self.models.append(spec)

        model_name = name or model.__class__.__name__
        logger.debug(f"Added model '{model_name}' with weight={weight}, level={level}")
        return self

    def remove_model(self, index: int) -> "ModelComposer":
        """
        Remove a model from the ensemble.

        Args:
            index: Index of model to remove (0-based)

        Returns:
            Self for method chaining

        Raises:
            ValueError: If index is out of range

        Example:
            >>> composer.remove_model(0)  # Remove first model
        """
        if index < 0 or index >= len(self.models):
            raise ValueError(f"Invalid index: {index}. Valid range: 0-{len(self.models) - 1}")

        removed = self.models.pop(index)
        logger.debug(f"Removed model '{removed.name or 'unnamed'}' at index {index}")
        return self

    def clear_models(self) -> "ModelComposer":
        """
        Clear all models from the ensemble.

        Returns:
            Self for method chaining

        Example:
            >>> composer.clear_models()  # Start fresh
        """
        num_models = len(self.models)
        self.models.clear()
        logger.debug(f"Cleared all {num_models} models")
        return self

    # =========================================================================
    # CONFIGURATION
    # =========================================================================

    def set_strategy(self, strategy: str) -> "ModelComposer":
        """
        Set composition strategy.

        Args:
            strategy: One of "parallel", "sequential", or "hierarchical"
                - parallel: All models run on same input, outputs aggregated
                - sequential: Models chained, output of M[i] → input of M[i+1]
                - hierarchical: Models organized by level (0, 1, 2, ...)

        Returns:
            Self for method chaining

        Raises:
            ValueError: If strategy is not valid

        Example:
            >>> composer.set_strategy("parallel")
            >>> composer.set_strategy("hierarchical")
        """
        valid_strategies = ["parallel", "sequential", "hierarchical"]
        if strategy not in valid_strategies:
            raise ValueError(f"Invalid strategy: '{strategy}'. Must be one of {valid_strategies}")

        self.strategy = strategy
        logger.debug(f"Set strategy to '{strategy}'")
        return self

    def set_fusion(self, method: str) -> "ModelComposer":
        """
        Set fusion method for aggregating predictions.

        Args:
            method: One of "mean", "weighted", "attention", or "voting"
                - mean: Simple arithmetic mean
                - weighted: Weighted average using model weights
                - attention: Learned attention-based weighting
                - voting: Majority vote (classification tasks only)

        Returns:
            Self for method chaining

        Raises:
            ValueError: If method is not valid

        Example:
            >>> composer.set_fusion("weighted")
            >>> composer.set_fusion("attention")
        """
        valid_methods = ["mean", "weighted", "attention", "voting"]
        if method not in valid_methods:
            raise ValueError(f"Invalid fusion method: '{method}'. Must be one of {valid_methods}")

        self.fusion = method
        logger.debug(f"Set fusion method to '{method}'")
        return self

    # =========================================================================
    # VALIDATION
    # =========================================================================

    def validate_composition(self) -> dict[str, Any]:
        """
        Validate the composition configuration.

        Checks:
        - At least one model exists
        - Strategy-specific requirements met
        - Fusion method compatible with task type
        - Weight normalization for weighted fusion
        - Hierarchical level consistency

        Returns:
            Dictionary with validation results:
            {
                'valid': bool,
                'errors': List[str],
                'warnings': List[str],
                'suggestions': List[str]
            }

        Example:
            >>> result = composer.validate_composition()
            >>> if not result['valid']:
            ...     for error in result['errors']:
            ...         print(f"Error: {error}")
        """
        errors = []
        warnings = []
        suggestions = []

        # Check if models exist
        if not self.models:
            errors.append("No models added to ensemble")
            suggestions.append("Add at least one model using add_model()")
            return {
                "valid": False,
                "errors": errors,
                "warnings": warnings,
                "suggestions": suggestions,
            }

        # Check strategy-specific requirements
        if self.strategy == "sequential":
            if len(self.models) < 2:
                errors.append(
                    "Sequential strategy requires at least 2 models, "
                    f"but only {len(self.models)} provided"
                )
                suggestions.append("Add more models or change strategy to 'parallel'")

        elif self.strategy == "parallel":
            if len(self.models) < 2:
                warnings.append(
                    "Parallel ensemble with single model is redundant. "
                    "Consider using the model directly."
                )
                suggestions.append("Add more models to benefit from ensemble")

        elif self.strategy == "hierarchical":
            # Check hierarchical level consistency
            levels = [spec.level for spec in self.models]
            unique_levels = sorted(set(levels))

            if len(unique_levels) < 2:
                warnings.append(
                    "Hierarchical strategy with only one level is equivalent to parallel. "
                    f"Found levels: {unique_levels}"
                )
                suggestions.append("Assign different levels to models or use 'parallel' strategy")

            # Check for missing levels
            expected_levels = list(range(max(levels) + 1))
            missing_levels = set(expected_levels) - set(levels)
            if missing_levels:
                warnings.append(
                    f"Hierarchical levels have gaps: missing levels {sorted(missing_levels)}"
                )
                suggestions.append("Assign models to missing levels or adjust level numbers")

            # Check each level has at least one model
            for level in unique_levels:
                models_at_level = [s for s in self.models if s.level == level]
                if len(models_at_level) == 0:
                    errors.append(f"No models assigned to level {level}")

        # Check fusion method compatibility
        if self.fusion == "voting" and not task_spec(self.task_type).is_classification:
            warnings.append(
                f"Voting fusion is designed for classification tasks, "
                f"but task type is '{self.task_type}'"
            )
            suggestions.append("Use 'mean' or 'weighted' fusion for regression tasks")

        # Check weight normalization for weighted fusion
        if self.fusion == "weighted":
            total_weight = sum(spec.weight for spec in self.models)
            if abs(total_weight - 1.0) > 0.01:
                warnings.append(
                    f"Weights sum to {total_weight:.3f}, not 1.0. "
                    f"Weights will be normalized automatically."
                )
                suggestions.append("For manual control, ensure weights sum to 1.0")

        # Check attention fusion requirements
        if self.fusion == "attention" and self.strategy == "sequential":
            warnings.append(
                "Attention fusion with sequential strategy may not be meaningful. "
                "Consider using 'parallel' strategy instead."
            )

        return {
            "valid": len(errors) == 0,
            "errors": errors,
            "warnings": warnings,
            "suggestions": suggestions,
        }

    # =========================================================================
    # BUILDING
    # =========================================================================

    def build(self) -> nn.Module:
        """
        Build the composed model.

        Creates the appropriate ensemble architecture based on strategy:
        - parallel: ParallelEnsemble
        - sequential: SequentialStack
        - hierarchical: HierarchicalComposition

        Returns:
            Composed model as nn.Module

        Raises:
            CompositionError: If composition validation fails

        Example:
            >>> ensemble = composer.build()
            >>> output = ensemble(x, edge_index, batch=batch)
        """
        # Validate composition
        validation = self.validate_composition()
        if not validation["valid"]:
            error_msg = "Composition validation failed:\n"
            for error in validation["errors"]:
                error_msg += f"  - {error}\n"

            if validation["suggestions"]:
                error_msg += "\nSuggestions:\n"
                for suggestion in validation["suggestions"]:
                    error_msg += f"  - {suggestion}\n"

            raise CompositionError(
                message=error_msg, strategy=self.strategy, num_models=len(self.models)
            )

        # Log warnings
        for warning in validation["warnings"]:
            logger.warning(f"Composition warning: {warning}")

        # Normalize weights for weighted fusion
        if self.fusion == "weighted":
            total_weight = sum(spec.weight for spec in self.models)
            if abs(total_weight - 1.0) > 0.01:
                logger.info(f"Normalizing weights (sum={total_weight:.3f}) to sum to 1.0")
                for spec in self.models:
                    spec.weight /= total_weight

        # Build composed model based on strategy
        if self.strategy == "parallel":
            composed = ParallelEnsemble(
                models=[spec.model for spec in self.models],
                weights=[spec.weight for spec in self.models],
                fusion=self.fusion,
                task_type=self.task_type,
                name=self.name,
                pooling_method=self.readout,
            )

        elif self.strategy == "sequential":
            composed = SequentialStack(
                models=[spec.model for spec in self.models],
                task_type=self.task_type,
                name=self.name,
                pooling_method=self.readout,
                input_width=self.input_width,
            )

        elif self.strategy == "hierarchical":
            # Group models by level
            levels_dict = {}
            for spec in self.models:
                if spec.level not in levels_dict:
                    levels_dict[spec.level] = []
                levels_dict[spec.level].append(spec)

            composed = HierarchicalComposition(
                levels_dict=levels_dict,
                fusion=self.fusion,
                task_type=self.task_type,
                name=self.name,
                pooling_method=self.readout,
                input_width=self.input_width,
            )

        else:
            raise CompositionError(
                f"Unknown strategy: {self.strategy}",
                strategy=self.strategy,
                num_models=len(self.models),
            )

        logger.info(
            f"Built {self.strategy} ensemble '{self.name}' "
            f"with {len(self.models)} models using {self.fusion} fusion"
        )

        return composed

    # =========================================================================
    # CONFIG IMPORT/EXPORT
    # =========================================================================

    def to_config(self) -> EnsembleConfig:
        """
        Export ensemble configuration.

        Note: Model instances are not serializable, so the exported config
        contains model specifications but not the actual models.

        Returns:
            EnsembleConfig instance

        Example:
            >>> config = composer.to_config()
            >>> print(config.to_dict())
        """
        return EnsembleConfig(
            name=self.name,
            task_type=self.task_type,
            models=deepcopy(self.models),
            strategy=self.strategy,
            fusion=self.fusion,
        )

    @classmethod
    def from_config(cls, config: EnsembleConfig | dict[str, Any]) -> "ModelComposer":
        """
        Create composer from configuration.

        Note: Models themselves cannot be serialized, so this only
        recreates the composer structure. Models must be added separately
        using add_model().

        Args:
            config: EnsembleConfig instance or dictionary

        Returns:
            ModelComposer instance

        Example:
            >>> config = composer.to_config()
            >>> new_composer = ModelComposer.from_config(config)
            >>> # Add models manually
            >>> new_composer.add_model(model1, weight=0.5)
        """
        if isinstance(config, dict):
            name = config.get("name", "Ensemble")
            task_type = config.get("task_type", "graph_regression")
            strategy = config.get("strategy", "parallel")
            fusion = config.get("fusion", "mean")
        else:
            name = config.name
            task_type = config.task_type
            strategy = config.strategy
            fusion = config.fusion

        composer = cls(task_type=task_type, name=name)
        composer.set_strategy(strategy)
        composer.set_fusion(fusion)

        logger.debug(f"Created composer from config: {name}")
        return composer

    # =========================================================================
    # UTILITY
    # =========================================================================

    def __len__(self) -> int:
        """Return number of models in ensemble."""
        return len(self.models)

    def __repr__(self) -> str:
        """String representation."""
        return (
            f"ModelComposer(name='{self.name}', "
            f"task='{self.task_type}', "
            f"strategy='{self.strategy}', "
            f"fusion='{self.fusion}', "
            f"models={len(self.models)})"
        )

    def summary(self) -> str:
        """
        Get detailed summary of the composition.

        Returns:
            Formatted summary string

        Example:
            >>> print(composer.summary())
        """
        lines = [
            "ModelComposer Summary",
            "=" * 60,
            f"Name: {self.name}",
            f"Task Type: {self.task_type}",
            f"Strategy: {self.strategy}",
            f"Fusion: {self.fusion}",
            f"Number of Models: {len(self.models)}",
            "",
            "Models:",
        ]

        for i, spec in enumerate(self.models):
            model_name = spec.name or spec.model.__class__.__name__
            lines.append(f"  [{i}] {model_name}: weight={spec.weight:.3f}, level={spec.level}")

        lines.append("=" * 60)
        return "\n".join(lines)


# =============================================================================
# COMPOSED MODEL CLASSES
# =============================================================================


class ParallelEnsemble(nn.Module):
    """
    Parallel ensemble - multiple models run in parallel on same input.

    All models receive the same input and their predictions are aggregated
    according to the specified fusion method.

    Architecture:
        Input → [Model1, Model2, ..., ModelN] → Fusion → Output
    """

    def __init__(
        self,
        models: list[nn.Module],
        weights: list[float],
        fusion: str,
        task_type: str,
        name: str = "ParallelEnsemble",
        readout: bool = True,
        pooling_method: str = DEFAULT_READOUT,
        member_out_channels: list[int | None] | None = None,
        first: bool = True,
        incoming: int | None = None,
    ):
        """
        Initialize parallel ensemble.

        Args:
            models: List of model instances
            weights: List of model weights (should be normalized)
            fusion: Fusion method ('mean', 'weighted', 'attention', 'voting')
            task_type: Task type
            name: Ensemble name
            readout: Whether this ensemble produces the task output. For a graph-level
                task, ``True`` pools node outputs per graph; ``False`` keeps one row per
                node, for an ensemble whose output feeds further message passing (an
                intermediate level of a ``HierarchicalComposition``).
            pooling_method: The readout that pools node outputs per graph (``models.readout``).
            member_out_channels: The width of each member's output; when ``None``, the width
                the factory recorded on each member (``output_width.output_width``), else its
                ``out_channels`` attribute. Members narrower than the widest are projected up
                to it by layers built here, before any optimizer exists.
            first: Whether the members read the composition's own inputs. ``False`` for a later
                level of a ``HierarchicalComposition``: its ``x`` is the previous level's output,
                fed to each member by its link (``builders/composition_links.py``).
            incoming: The width of what the members receive as ``x``: the previous level's
                output, or for the first level the composition's node features (needed only to
                join a per-graph member's output with them).
        """
        super().__init__()
        self.name = name
        self.fusion = fusion
        self.task_type = task_type
        self.readout = readout
        self.pooling_method = validate_readout(pooling_method)

        # Store models as ModuleList for proper parameter registration
        self.models = nn.ModuleList(models)
        # How each member is called, resolved once from its declarations
        self.resolve_call_plans()
        # How each member receives the previous level's output; at an intermediate level a
        # per-graph member's output is joined to the nodes (composition_links)
        self.first = first
        self.links = nn.ModuleList(
            build_member_link(
                member,
                plan,
                incoming=incoming,
                first=first,
                node_output=not readout,
                readout=self.pooling_method,
            )
            for member, plan in zip(self.models, self.member_plans, strict=True)
        )

        # Store weights as buffer (not trainable by default)
        self.register_buffer("weights", torch.tensor(weights, dtype=torch.float32))

        # For attention fusion, create attention mechanism
        if fusion == "attention":
            self.attention = nn.Sequential(
                nn.Linear(len(models), len(models)),
                nn.Tanh(),
                nn.Linear(len(models), len(models)),
                nn.Softmax(dim=-1),
            )

        # Output alignment of a heterogeneous ensemble (SchNet outputs 1 value, GCN
        # hidden_channels): members narrower than the widest are projected up to it. Built now,
        # so the optimizer (built from the parameters that exist) trains them; the keys are the
        # ones checkpoints already carry (proj_{member}_{width}_to_{widest}).
        if member_out_channels is None:
            member_out_channels = [link.output_width for link in self.links]
        elif len(member_out_channels) != len(models):
            raise ValueError(
                f"member_out_channels has {len(member_out_channels)} widths for "
                f"{len(models)} models"
            )
        self._output_projections = nn.ModuleDict()
        widths_known = all(width is not None for width in member_out_channels)
        widest = max(member_out_channels) if widths_known and member_out_channels else None
        if widest is not None:
            for i, width in enumerate(member_out_channels):
                if width != widest:
                    self._output_projections[f"proj_{i}_{width}_to_{widest}"] = nn.Linear(
                        width, widest
                    )
                    logger.info(
                        f"[ParallelEnsemble] Output projection for model {i}: {width} -> {widest}"
                    )
        record_output_width(self, widest)

        logger.debug(f"Initialized ParallelEnsemble: {len(models)} models, fusion={fusion}")

        # Member outputs of the last forward pass, kept only while ``record_members`` is True
        # (uncertainty: the spread across members scales conformal intervals).
        self.record_members = False
        self.last_member_outputs: torch.Tensor | None = None

    @property
    def produces_graph_output(self) -> bool:
        """One row per graph: a graph-level task's ensemble that reads out (pools per graph)."""
        return self.readout and self._is_graph_level_task()

    def representation_parts(self) -> tuple[nn.Module, ...]:
        """Every member carries one block of the representation (``models/representation.py``)."""
        return tuple(self.models)

    def _is_graph_level_task(self) -> bool:
        """
        Determine if the current task requires graph-level predictions.

        Graph-level tasks need global pooling to aggregate node features
        into a single graph representation. This method dynamically checks
        the task_type to support current and future task types.

        Returns:
            True if task_type indicates graph-level prediction needed

        Supports:
            Every task type whose specification (``models/task_spec.py``) is graph-level.
        """
        if not hasattr(self, "task_type") or self.task_type is None:
            return False
        return task_spec(self.task_type).level == "graph"

    def _apply_global_pooling(
        self,
        x: torch.Tensor,
        batch: torch.Tensor | None,
        pooling_method: str = "mean",
        size: int | None = None,
    ) -> torch.Tensor:
        """
        Apply global pooling to convert node-level to graph-level predictions.

        Uses PyG's native pooling functions for reliability, performance,
        and CUDA compatibility.

        Args:
            x: Node-level features [num_nodes, out_channels]
            batch: Batch assignment tensor [num_nodes] mapping nodes to graphs.
                   If None, assumes single graph.
            pooling_method: Pooling method - 'mean', 'max', or 'add'
            size: Number of graphs (PA-1d). When given, PyG does not infer it from
                  ``batch`` (which costs a device→host sync).

        Returns:
            Graph-level features [num_graphs, out_channels]
        """
        return _global_pool(x, batch, pooling_method, size)

    def resolve_call_plans(self) -> None:
        """Resolve each member's call plan (at construction; again by
        ``call_plan.refresh_call_plans`` when a member's capabilities change)."""
        self.member_plans = tuple(call_plan(member) for member in self.models)

    def milia_call_plan(self) -> CallPlan:
        """Every member's inputs, plus ``batch`` and ``num_graphs``, which pool per graph; a later
        level, and a member that joins its output with the node features, takes ``x`` too."""
        reads_x = not self.first or any(link.reads_input_x for link in self.links)
        return CallPlan(
            combined_inputs(
                *(plan.inputs for plan in self.member_plans),
                ("x",) if reads_x else (),
                ("batch", "num_graphs"),
            ),
            network=type(self).__name__,
            members=tuple(self.member_plans),
        )

    def forward(
        self,
        x: torch.Tensor | None = None,
        edge_index: torch.Tensor | None = None,
        edge_attr: torch.Tensor | None = None,
        batch: torch.Tensor | None = None,
        *,
        z: torch.Tensor | None = None,
        pos: torch.Tensor | None = None,
        num_graphs: int | None = None,
        edge_label_index: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Forward pass through parallel ensemble.

        Supports three task categories:
        - Node-level tasks (node_classification, node_regression): Direct output
        - Graph-level tasks (graph_classification, graph_regression): Global pooling applied
        - Edge-level tasks (link_prediction, edge_regression): Edge decoder applied

        For graph-level tasks, automatically applies global pooling to convert
        node-level model outputs to graph-level predictions before fusion.

        For edge-level tasks, passes edge_label_index to wrapped models
        (EdgeLevelModelWrapper) which compute edge scores from node embeddings.

        Args:
            x: Node features [num_nodes, in_channels]
            edge_index: Edge indices [2, num_edges] (graph structure)
            edge_attr: Edge attributes [num_edges, edge_dim] (optional)
            batch: Batch assignment [num_nodes] (optional, required for
                   graph-level tasks with multiple graphs)
            edge_label_index: Edge pairs to predict [2, num_edge_pairs] (optional).
                             Required for link_prediction tasks. If None for
                             edge_regression, uses edge_index.
            z: Atomic numbers, for members that require positions
            pos: Atomic positions, for members that require positions
            num_graphs: Number of graphs in the batch (a collated batch's Python int)

        Returns:
            Aggregated predictions:
            - Node-level tasks: [num_nodes, out_channels]
            - Graph-level tasks: [num_graphs, out_channels]
            - Edge-level tasks: [num_edges] or [num_edge_pairs]
        """
        inputs = {
            "x": x,
            "z": z,
            "pos": pos,
            "edge_index": edge_index,
            "edge_attr": edge_attr,
            "batch": batch,
            "edge_label_index": edge_label_index,
        }
        # Determine if graph-level output is needed: pool per graph only when this
        # ensemble produces the task output (readout)
        is_graph_task = self.readout and self._is_graph_level_task()

        # Number of graphs for shape validation — without a device sync (PA-1d / F19)
        num_graphs = _resolve_num_graphs(num_graphs, batch)

        # Each member gets the inputs its call plan names, by keyword, through its link (a later
        # level's x is the previous level's output)
        previous = None if self.first else x
        predictions = []
        for model, plan, link in zip(self.models, self.member_plans, self.links, strict=True):
            pred = link(model, plan, inputs, previous, num_graphs)
            # For graph-level tasks: apply pooling if output is node-level
            if is_graph_task and _needs_graph_pooling(pred.size(0), num_graphs, batch, model):
                pred = self._apply_global_pooling(pred, batch, self.pooling_method, size=num_graphs)
            predictions.append(pred)

        # ================================================================
        # OUTPUT DIMENSION ALIGNMENT (Fix 26b)
        # ================================================================
        # In heterogeneous ensembles, different models may have different
        # native output dimensions:
        # - GCN/GAT: Output channels can be configured via hidden_channels
        # - SchNet/DimeNet: Often hardcoded to output 1 (single property prediction)
        #
        # We need to align output dimensions before stacking: the MAXIMUM output dimension is
        # the reference, smaller outputs are projected UP to it by the layers built in
        # __init__ from the members' widths. forward creates no module.
        # ================================================================
        if len(predictions) > 1:
            # Find the maximum output dimension (last dim)
            out_dims = [pred.size(-1) for pred in predictions]
            max_out_dim = max(out_dims)

            aligned_predictions = []
            for i, pred in enumerate(predictions):
                current_dim = pred.size(-1)
                if current_dim != max_out_dim:
                    proj_key = f"proj_{i}_{current_dim}_to_{max_out_dim}"
                    if proj_key not in self._output_projections:
                        raise ValueError(
                            f"[ParallelEnsemble] model {i} output width {current_dim} differs "
                            f"from the widest ({max_out_dim}) and no projection was built for "
                            "it; build members through the factory (which records their "
                            "widths) or pass member_out_channels"
                        )
                    pred = self._output_projections[proj_key](pred)
                    logger.debug(
                        f"[ParallelEnsemble] Projected model {i} output: "
                        f"{current_dim} -> {max_out_dim}"
                    )

                aligned_predictions.append(pred)

            predictions = aligned_predictions

        # Stack predictions (now all same dimension)
        predictions = torch.stack(predictions, dim=0)
        if self.record_members:
            self.last_member_outputs = predictions.detach()

        # Aggregate based on fusion method
        if self.fusion == "mean":
            output = predictions.mean(dim=0)

        elif self.fusion == "weighted":
            # Handle both 2D and 3D tensors
            if predictions.dim() == 3:
                weights = self.weights.view(-1, 1, 1)
            else:
                weights = self.weights.view(-1, 1)
            output = (predictions * weights).sum(dim=0)

        elif self.fusion == "attention":
            if predictions.dim() < 3:
                predictions = predictions.unsqueeze(-1)

            predictions.size(1)

            preds_reshaped = predictions.permute(1, 0, 2)
            preds_mean = preds_reshaped.mean(dim=2)
            attention_weights = self.attention(preds_mean)
            attention_weights = attention_weights.unsqueeze(2)
            output = (preds_reshaped * attention_weights).sum(dim=1)

        elif self.fusion == "voting":
            if predictions.dim() < 3:
                raise ValueError("Voting requires 3D predictions")

            # ================================================================
            # VOTING FUSION: Differentiable during training, hard during inference
            # ================================================================
            # Hard voting (argmax + mode) is NOT differentiable - it breaks
            # gradient flow because argmax returns indices without gradients.
            #
            # Solution:
            # - Training (self.training=True): Use SOFT voting (average logits/probs)
            #   This is differentiable and allows backpropagation through all models
            # - Inference (self.training=False): Use HARD voting (majority vote)
            #   This gives discrete class predictions typical of voting ensembles
            #
            # This approach follows scikit-learn's VotingClassifier pattern where
            # soft voting averages probabilities and hard voting uses majority rule.
            # ================================================================

            if self.training:
                # SOFT VOTING (training): Average predictions across models
                # predictions shape: [num_models, batch_size, num_classes]
                # Apply softmax to get proper probability distributions per model
                # Then average across models - fully differentiable
                probs = torch.softmax(predictions, dim=2)  # Normalize per model
                output = probs.mean(dim=0)  # Average across models [batch_size, num_classes]
            else:
                # HARD VOTING (inference): Majority vote from predicted classes
                # Each model votes for its predicted class (argmax)
                # Final prediction is the class with most votes (mode)
                votes = torch.argmax(predictions, dim=2)  # [num_models, batch_size]
                output, _ = torch.mode(votes, dim=0)  # [batch_size]
                num_classes = predictions.size(2)
                output = torch.nn.functional.one_hot(output, num_classes=num_classes).float()

        else:
            raise ValueError(f"Unknown fusion method: {self.fusion}")

        return output

    def __repr__(self) -> str:
        """String representation."""
        return f"{self.name}(models={len(self.models)}, fusion='{self.fusion}')"


class SequentialStack(nn.Module):
    """
    Sequential stack - models connected in series.

    Output of model N becomes input of model N+1, creating a pipeline.
    For graph-level tasks, automatically applies global pooling to the
    final model's output if it produces node-level predictions.

    Supports heterogeneous model ensembles containing both standard GNN
    models (GCN, GAT, GraphSAGE) and 3D equivariant models (SchNet, DimeNet).

    Architecture:
        Input → Model1 → Model2 → ... → ModelN → [GlobalPooling] → Output

    For heterogeneous ensembles (mixing 2D and 3D models):
        - 2D models (GCN, GAT): Use x, edge_index, batch - process embeddings sequentially
        - 3D models (SchNet, DimeNet): Use z, pos, batch - receive ORIGINAL atomic data

    This design allows 3D models to operate on the original molecular structure
    rather than transformed embeddings, which is semantically correct since 3D
    models require atomic numbers (z) and 3D coordinates (pos).
    """

    def __init__(
        self,
        models: list[nn.Module],
        task_type: str | None = None,
        name: str = "SequentialStack",
        pooling_method: str = DEFAULT_READOUT,
        input_width: int | None = None,
    ):
        """
        Initialize sequential stack.

        Args:
            models: List of model instances (in order)
            task_type: Task type (e.g., "graph_regression", "node_classification").
                       Used to determine if global pooling should be applied to
                       the final output for graph-level tasks.
            name: Stack name
            pooling_method: The readout that pools the final output per graph (``models.readout``).
            input_width: The width of the composition's node features (needed only to join a
                first stage's per-graph output with them).
        """
        super().__init__()
        self.name = name
        self.task_type = task_type
        self.pooling_method = validate_readout(pooling_method)
        self.models = nn.ModuleList(models)
        # How each stage is called, resolved once from its declarations
        self.resolve_call_plans()
        # How each stage receives the previous stage's output (composition_links): resolved and
        # built now, before any optimizer exists
        links: list[MemberLink] = []
        incoming = input_width
        last_index = len(models) - 1
        for i, (member, plan) in enumerate(zip(self.models, self.member_plans, strict=True)):
            link = build_member_link(
                member,
                plan,
                incoming=incoming,
                first=i == 0,
                node_output=i < last_index,
                readout=self.pooling_method,
            )
            links.append(link)
            incoming = link.output_width
        self.links = nn.ModuleList(links)
        # The stack outputs what its last stage outputs
        record_output_width(self, links[-1].output_width if links else None)

        logger.debug(f"Initialized SequentialStack: {len(models)} models, task_type={task_type}")

    @property
    def produces_graph_output(self) -> bool:
        """One row per graph for a graph-level task (the final output is pooled per graph)."""
        return self._is_graph_level_task()

    def representation_parts(self) -> tuple[nn.Module, ...]:
        """The last stage, which produces the output, carries the representation."""
        return tuple(self.models)[-1:]

    def _is_graph_level_task(self) -> bool:
        """
        Determine if the current task requires graph-level predictions.

        Graph-level tasks need global pooling to aggregate node features
        into a single graph representation.

        Returns:
            True if task_type indicates graph-level prediction needed
        """
        if not hasattr(self, "task_type") or self.task_type is None:
            return False
        return task_spec(self.task_type).level == "graph"

    def _apply_global_pooling(
        self,
        x: torch.Tensor,
        batch: torch.Tensor | None,
        pooling_method: str = "mean",
        size: int | None = None,
    ) -> torch.Tensor:
        """
        Apply global pooling to convert node-level to graph-level predictions.

        Uses PyG's native pooling functions for reliability and CUDA compatibility.

        Args:
            x: Node-level features [num_nodes, out_channels]
            batch: Batch assignment tensor [num_nodes] mapping nodes to graphs.
                   If None, assumes single graph.
            pooling_method: Pooling method - 'mean', 'max', or 'add'
            size: Number of graphs (PA-1d); avoids PyG inferring it with a device sync.

        Returns:
            Graph-level features [num_graphs, out_channels]
        """
        return _global_pool(x, batch, pooling_method, size)

    def resolve_call_plans(self) -> None:
        """Resolve each stage's call plan (at construction; again by
        ``call_plan.refresh_call_plans`` when a stage's capabilities change)."""
        self.member_plans = tuple(call_plan(member) for member in self.models)

    def milia_call_plan(self) -> CallPlan:
        """The first stage's inputs and the data inputs of the later stages (their ``x`` is the
        previous stage's output), plus ``batch`` and ``num_graphs``, which pool per graph; ``x``
        when the first stage joins its per-graph output with the node features."""
        later = (tuple(n for n in plan.inputs if n != "x") for plan in self.member_plans[1:])
        first = self.member_plans[0].inputs if self.member_plans else ()
        joins = ("x",) if self.links and self.links[0].reads_input_x else ()
        return CallPlan(
            combined_inputs(first, joins, *later, ("batch", "num_graphs")),
            network=type(self).__name__,
            members=tuple(self.member_plans),
        )

    def forward(
        self,
        x: torch.Tensor | None = None,
        edge_index: torch.Tensor | None = None,
        edge_attr: torch.Tensor | None = None,
        batch: torch.Tensor | None = None,
        *,
        z: torch.Tensor | None = None,
        pos: torch.Tensor | None = None,
        num_graphs: int | None = None,
        edge_label_index: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Forward pass through sequential stack with heterogeneous model support.

        Each model processes based on its signature type:
        - 2D GNN models (GCN, GAT, etc.): Receive current embeddings and graph structure
        - 3D models (SchNet, DimeNet): Receive ORIGINAL atomic numbers (z) and positions (pos)

        This design handles the semantic difference between 2D and 3D models:
        - 2D models transform node features while preserving graph structure
        - 3D models require original atomic data (cannot use transformed embeddings)

        For graph-level tasks, automatically applies global pooling to the final output.
        For edge-level tasks, passes edge_label_index to the final model.

        Args:
            x: Node features [num_nodes, in_channels]
            edge_index: Edge indices [2, num_edges]
            edge_attr: Edge attributes [num_edges, edge_dim] (optional)
            batch: Batch assignment [num_nodes] (optional, required for
                   graph-level tasks with multiple graphs)
            edge_label_index: Edge pairs to predict [2, num_edge_pairs] (optional).
                             For edge-level tasks, passed to the final model.
            z: Atomic numbers, for stages that require positions
            pos: Atomic positions, for stages that require positions
            num_graphs: Number of graphs in the batch (a collated batch's Python int)

        Returns:
            Final predictions:
            - Node-level tasks: [num_nodes, out_channels]
            - Graph-level tasks: [num_graphs, out_channels]
            - Edge-level tasks: [num_edges] or [num_edge_pairs]
        """
        # Number of graphs for shape validation — without a device sync (PA-1d / F19)
        num_graphs = _resolve_num_graphs(num_graphs, batch)

        # Each stage gets the inputs its call plan names, by keyword: node features are the
        # previous stage's output; atomic numbers and positions are always the molecule's own;
        # the pairs to decode reach the last stage only
        current: torch.Tensor | None = None
        last = len(self.models) - 1
        stages = zip(self.models, self.member_plans, self.links, strict=True)
        for i, (model, plan, link) in enumerate(stages):
            inputs = {
                "x": x,
                "z": z,
                "pos": pos,
                "edge_index": edge_index,
                "edge_attr": edge_attr,
                "batch": batch,
                "edge_label_index": edge_label_index if i == last else None,
            }
            current = link(model, plan, inputs, current, num_graphs)

        # For graph-level tasks: apply pooling if final output is node-level
        if self._is_graph_level_task() and _needs_graph_pooling(
            current.size(0), num_graphs, batch, self.models[-1] if len(self.models) else None
        ):
            current = self._apply_global_pooling(
                current, batch, self.pooling_method, size=num_graphs
            )

        return current
        # -------

    def __repr__(self) -> str:
        """String representation."""
        return f"{self.name}(models={len(self.models)})"


class HierarchicalComposition(nn.Module):
    """
    Hierarchical composition - models organized by processing level.

    Different models operate at different levels of the hierarchy.
    Each level can have multiple models in parallel, and levels are
    connected sequentially.

    Architecture:
        Input → Level0[Model1, Model2, ...] → Fusion →
                Level1[Model3, Model4, ...] → Fusion →
                ... → Output
    """

    def __init__(
        self,
        levels_dict: dict[int, list[ModelSpec]],
        fusion: str,
        task_type: str,
        name: str = "HierarchicalComposition",
        pooling_method: str = DEFAULT_READOUT,
        input_width: int | None = None,
    ):
        """
        Initialize hierarchical composition.

        Args:
            levels_dict: Dictionary mapping level → list of ModelSpecs
            fusion: Fusion method for combining models within each level
            task_type: Task type
            name: Composition name
            pooling_method: The readout of the last level (``models.readout``).
            input_width: The width of the composition's node features (needed only to join a
                first-level member's per-graph output with them).
        """
        super().__init__()
        self.name = name
        self.fusion = fusion
        self.task_type = task_type
        self.pooling_method = validate_readout(pooling_method)

        # Sort levels
        self.levels = sorted(levels_dict.keys())

        # Create parallel ensemble for each level. Only the last level reads out
        # (pools per graph for a graph-level task): every other level's output is
        # the node input of the next level's message passing.
        self.level_ensembles = nn.ModuleList()

        # Each level receives the previous level's fused output (its widest member's width)
        incoming = input_width
        for level in self.levels:
            specs = levels_dict[level]
            models = [spec.model for spec in specs]
            weights = [spec.weight for spec in specs]

            # Normalize weights for this level
            total_weight = sum(weights)
            weights = [w / total_weight for w in weights]

            # Create parallel ensemble for this level
            ensemble = ParallelEnsemble(
                models=models,
                weights=weights,
                fusion=fusion,
                task_type=task_type,
                name=f"{name}_Level{level}",
                readout=level == self.levels[-1],
                pooling_method=pooling_method,
                first=level == self.levels[0],
                incoming=incoming,
            )

            self.level_ensembles.append(ensemble)
            incoming = output_width(ensemble)

        # The composition outputs what its last level outputs
        record_output_width(
            self, output_width(self.level_ensembles[-1]) if len(self.level_ensembles) else None
        )

        logger.debug(
            f"Initialized HierarchicalComposition: {len(self.levels)} levels, fusion={fusion}"
        )

    def milia_call_plan(self) -> CallPlan:
        """The first level's inputs and the data inputs of the later levels (their ``x`` is the
        previous level's output), plus ``batch`` and ``num_graphs``."""
        plans = [ensemble.milia_call_plan() for ensemble in self.level_ensembles]
        later = (tuple(n for n in plan.inputs if n != "x") for plan in plans[1:])
        first = plans[0].inputs if plans else ()
        return CallPlan(
            combined_inputs(first, *later, ("batch", "num_graphs")),
            network=type(self).__name__,
            members=tuple(plans),
        )

    @property
    def produces_graph_output(self) -> bool:
        """As the last level, the only one that reads out."""
        return produces_graph_output(self.level_ensembles[-1])

    def representation_parts(self) -> tuple[nn.Module, ...]:
        """The last level's ensemble, which produces the output, carries the representation."""
        return tuple(self.level_ensembles)[-1:]

    def forward(
        self,
        x: torch.Tensor | None = None,
        edge_index: torch.Tensor | None = None,
        edge_attr: torch.Tensor | None = None,
        batch: torch.Tensor | None = None,
        *,
        z: torch.Tensor | None = None,
        pos: torch.Tensor | None = None,
        num_graphs: int | None = None,
        edge_label_index: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Forward pass through hierarchical composition.

        Processes input through each level sequentially, where each level
        may contain multiple models in parallel.

        For edge-level tasks, edge_label_index is passed only to the LAST level,
        as intermediate levels produce node embeddings.

        Args:
            x: Node features [num_nodes, in_channels]
            edge_index: Edge indices [2, num_edges]
            edge_attr: Edge attributes [num_edges, edge_dim] (optional)
            batch: Batch assignment [num_nodes] (optional)
            edge_label_index: Edge pairs to predict [2, num_edge_pairs] (optional).
                             For edge-level tasks, passed to the last level.
            z: Atomic numbers, for members that require positions
            pos: Atomic positions, for members that require positions
            num_graphs: Number of graphs in the batch, passed to every level

        Returns:
            Final predictions from last level:
            - Node-level tasks: [num_nodes, out_channels]
            - Graph-level tasks: [num_graphs, out_channels]
            - Edge-level tasks: [num_edges] or [num_edge_pairs]
        """
        # Each level gets the inputs its plan names; node features are the previous level's
        # output; the pairs to decode reach the last level only
        current = x
        last = len(self.level_ensembles) - 1
        for level_idx, ensemble in enumerate(self.level_ensembles):
            inputs = {
                "x": current,
                "z": z,
                "pos": pos,
                "edge_index": edge_index,
                "edge_attr": edge_attr,
                "batch": batch,
                "num_graphs": num_graphs,
                "edge_label_index": edge_label_index if level_idx == last else None,
            }
            current = ensemble.milia_call_plan().call(ensemble, inputs)

        return current

    def __repr__(self) -> str:
        """String representation."""
        return f"{self.name}(levels={len(self.levels)}, fusion='{self.fusion}')"


# =============================================================================
# MODULE INITIALIZATION
# =============================================================================

logger.info("model_composer module loaded")
