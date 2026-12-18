"""
Data Preparation Module

Task-specific data preparation for graph ML tasks:
- Graph classification/regression
- Node classification/regression
- Edge classification/regression
- Link prediction

DYNAMIC: Supports all task types via dispatcher pattern
PRODUCTION-READY: Comprehensive validation, clear error messages
FUTURE-PROOF: Extensible for new task types via registry pattern

Author: milia Team
Version: 1.1.0
"""

import copy
import logging
from collections.abc import Mapping
from typing import Any

import torch

# =============================================================================
# CONDITIONAL IMPORTS WITH FALLBACK
# =============================================================================
# Import DataCompatibilityError
from milia_pipeline.datasets.target_columns import absorb_target_names, merged_target_columns
from milia_pipeline.exceptions import DataCompatibilityError
from milia_pipeline.models.factory.target_selection_config import (
    SelectionMode,
    refuse_input_attribute_as_target,
)
from milia_pipeline.models.task_spec import TASK_SPECS, task_spec

# Import TargetSelectionConfig with fallback
try:
    from milia_pipeline.models.factory.target_selection_config import TargetSelectionConfig

    TARGET_SELECTION_AVAILABLE = True
except ImportError:
    TARGET_SELECTION_AVAILABLE = False
    TargetSelectionConfig = None


logger = logging.getLogger(__name__)


# =============================================================================
# DISCRETIZE TARGETS IMPORT HELPER
# =============================================================================


def _get_discretize_targets_class(task_type: str):
    """
    Lazy import of DiscretizeTargets with fallback.

    DYNAMIC: Tries multiple import paths
    PRODUCTION-READY: Clear error messages on failure
    FUTURE-PROOF: Supports custom_transforms and graph_transforms registry

    Args:
        task_type: Task type for error context

    Returns:
        DiscretizeTargets class

    Raises:
        DataCompatibilityError: If DiscretizeTargets is not available
    """
    # Primary import path: custom_transforms module
    try:
        from milia_pipeline.transformations.custom_transforms import DiscretizeTargets

        return DiscretizeTargets
    except ImportError:
        pass

    # Fallback: try to get from graph_transforms registry
    try:
        from milia_pipeline.transformations.graph_transforms import get_transform_class

        DiscretizeTargets = get_transform_class("DiscretizeTargets")
        return DiscretizeTargets
    except (ImportError, KeyError):
        pass

    # Neither path worked - raise error
    logger.error(
        f"{task_type}: DiscretizeTargets transform not available. "
        f"Cannot convert float targets to class indices. "
        f"Please ensure custom_transforms module is properly installed."
    )
    raise DataCompatibilityError(
        "DiscretizeTargets transform required but not available. "
        "Float targets cannot be converted to class indices for classification.",
        task_type=task_type,
    )


# How float targets become classes; the target itself is chosen by target_selection
DISCRETIZE_DEFAULTS: dict[str, Any] = {"n_bins": 10, "strategy": "quantile"}
# Where a models configuration may set them, read in this order (the first present applies)
DISCRETIZE_LOCATIONS = (
    ("training", "discretize"),
    ("transforms", "DiscretizeTargets"),
    ("preprocessing", "discretize"),
)


def validated_discretize_config(config: Mapping[str, Any] | None) -> dict[str, Any]:
    """The discretization settings (``n_bins``, ``strategy``) with defaults; another key refused.

    The target classified is chosen by ``models.selection.target_selection`` for every task, so
    a column or attribute here (``target_column``, ``attrs``) would be a second, conflicting
    choice: refused, naming the setting to use.

    Raises:
        DataCompatibilityError: An unknown key, or a key that chooses the target.
    """
    config = dict(config or {})
    chooses_target = sorted(set(config) & {"target_column", "attrs"})
    if chooses_target:
        raise DataCompatibilityError(
            f"Discretization settings {chooses_target} choose the target; the target classified "
            "is chosen by models.selection.target_selection (properties or indices)"
        )
    unknown = sorted(set(config) - set(DISCRETIZE_DEFAULTS))
    if unknown:
        raise DataCompatibilityError(
            f"Unknown discretization settings {unknown}; known: {sorted(DISCRETIZE_DEFAULTS)}"
        )
    return {**DISCRETIZE_DEFAULTS, **config}


def discretize_settings(models_config: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """The discretization configured in a models configuration (``DISCRETIZE_LOCATIONS``).

    One reader for standard training, every HPO trial and the HPO final model, so all of them
    turn float targets into the same classes. ``None``: not configured (the defaults apply).
    """
    for section, key in DISCRETIZE_LOCATIONS:
        value = ((models_config or {}).get(section) or {}).get(key)
        if value is not None:
            return dict(value)
    return None


# =============================================================================
# TASK DATA PREPARER CLASS
# =============================================================================


def _selected_name(target_selection_config: Any | None) -> str | None:
    """The one target name a resolved selection names (a node- or edge-level classification's
    target), else ``None``."""
    names = getattr(target_selection_config, "resolved_names", None)
    return names[0] if names and len(names) == 1 else None


def _as_integers(values: torch.Tensor) -> torch.Tensor:
    """Integer-valued targets as ``int64`` (a float target holding integral values rounded)."""
    return values.round().long() if values.is_floating_point() else values.long()


def class_record(
    level: str,
    attribute: str,
    column: int | None,
    name: str | None,
    count: int,
    *,
    strategy: str | None = None,
    edges: Any = None,
    values: list[int] | None = None,
) -> dict[str, Any]:
    """What a classification's classes are, as the checkpoint records them.

    ``target``: the classified target (``level``, ``attribute``, ``column`` of a graph target,
    ``name`` when known). Integer-valued targets give one class per value (``"kind":
    "integer"``): ``values``, the sorted values, class ``k`` being ``values[k]`` (a record
    without them, from an earlier version, had the classes ``0 … count − 1``). Float targets
    were discretized (``"kind": "discretized"``) with bins fitted on the training split: the
    ``strategy`` and its ``edges`` (``count + 1`` values), and per class its value range
    ``(lower, upper]`` in the target's units, as ``torch.bucketize(value, edges[1:-1])`` assigns
    it (``DiscretizeTargets``): the first class has no lower bound and the last none upper (a
    value outside the training range takes the nearest class), shown as ``None``.
    """
    record: dict[str, Any] = {
        "target": {"level": level, "attribute": attribute, "column": column, "name": name},
        "count": int(count),
        "kind": "integer" if edges is None else "discretized",
    }
    if edges is None:
        record["values"] = list(values) if values is not None else list(range(int(count)))
    if edges is not None:
        values = [float(v) for v in (edges.tolist() if hasattr(edges, "tolist") else edges)]
        record["strategy"] = strategy
        record["edges"] = values
        record["ranges"] = [
            {
                "class": k,
                "lower": values[k] if k > 0 else None,
                "upper": values[k + 1] if k < count - 1 else None,
            }
            for k in range(count)
        ]
    return record


class TaskDataPreparer:
    """
    Task-specific data preparation for graph ML tasks.

    Provides centralized, DYNAMIC data preparation with:
    - Task-aware target extraction (node, edge, graph level)
    - Automatic discretization for classification tasks
    - RandomLinkSplit for link prediction
    - Target source inference via TargetSelectionConfig

    DYNAMIC: Supports all task types via dispatcher pattern
    PRODUCTION-READY: Comprehensive validation, clear error messages
    FUTURE-PROOF: Extensible for new task types via registry pattern

    Supported task types:
    - graph_regression: No transform needed (float targets)
    - graph_classification: May apply DiscretizeTargets for float targets
    - node_regression: Extracts node-level targets from configured source
    - node_classification: Extracts + discretizes node-level targets
    - edge_regression: Extracts edge-level targets from configured source
    - edge_classification: Extracts + discretizes edge-level targets
    - link_prediction: Applies RandomLinkSplit for edge_label generation

    Usage:
        >>> from milia_pipeline.models.training import TaskDataPreparer
        >>> train, val, test, num_classes = TaskDataPreparer.prepare_for_task(
        ...     train_data, val_data, test_data,
        ...     task_type='graph_classification',
        ...     target_selection_config=config
        ... )
    """

    # Registry of supported task types and their handlers
    # FUTURE-PROOF: New task types can be added here without modifying dispatch logic
    # Each task's preparation, as its specification names it (models/task_spec.py)
    _task_handlers: dict[str, str] = {name: spec.preparer for name, spec in TASK_SPECS.items()}

    @classmethod
    def prepare_for_task(
        cls,
        train_data,
        val_data,
        test_data,
        task_type: str,
        logger: logging.Logger | None = None,
        target_selection_config: Any | None = None,
        discretize_config: Mapping[str, Any] | None = None,
        record: dict[str, Any] | None = None,
    ) -> tuple[Any, Any, Any, int | None]:
        """
        Prepare split data for specific task types by applying appropriate transforms.

        This method applies task-specific transformations AFTER dataset splitting
        and BEFORE DataLoader creation, following PyG conventions.

        DYNAMIC: Uses target_selection_config for automatic level/source inference
        PRODUCTION-READY: Handles all task types with clear error messages
        FUTURE-PROOF: Extensible for new task types and target sources

        Args:
            train_data: Training subset from DataSplitter
            val_data: Validation subset from DataSplitter
            test_data: Test subset from DataSplitter
            task_type: Task type string from config
            logger: Logger instance (uses module logger if None)
            target_selection_config: Optional TargetSelectionConfig for specifying
                target source (x, y, edge_attr) and indices. If None, defaults to y.
            record: When given, a classification sets ``record["classes"]`` to what its classes
                are (:meth:`_class_targets`: the classified target and, for float targets, the
                discretization and each class's value range), which the checkpoint records.

        Returns:
            Tuple of (train_data, val_data, test_data, num_classes) where:
            - train_data, val_data, test_data: potentially transformed data
            - num_classes: Number of classes for classification (from discretization n_bins),
                           or None for non-classification tasks

        Raises:
            DataCompatibilityError: If data is incompatible with task_type

        Example:
            >>> train, val, test, num_classes = TaskDataPreparer.prepare_for_task(
            ...     train_data, val_data, test_data,
            ...     task_type='graph_classification'
            ... )
            >>> print(f"Number of classes: {num_classes}")
        """
        # Use module logger if none provided
        log = logger or globals()["logger"]

        # The task's specification: an unknown task type is refused, naming the known ones
        spec = task_spec(task_type)

        # =========================================================================
        # Resolve target selection config if provided
        # =========================================================================
        # The dataset's target column names (``<attr>_property_names``) are held by the dataset,
        # never by its molecules, where PyG would take a list as an edge or node attribute: any
        # still carried is taken off here, before a transform sees it, and every split's names
        # are bound to the target selection that the handlers, the factory and the run
        # information read.
        columns = merged_target_columns(train_data, val_data, test_data)
        given_selection = target_selection_config is not None
        if target_selection_config is None and TARGET_SELECTION_AVAILABLE:
            # The default selection (all targets) the handlers would create: created here so the
            # names are bound to it; it is resolved where a handler needs it, as before
            target_selection_config = TargetSelectionConfig.from_config(None)
        if target_selection_config is not None:
            bound = getattr(target_selection_config, "column_names", None)
            target_selection_config.column_names = {
                **(bound if isinstance(bound, Mapping) else {}),
                **columns,
            }

        if given_selection and TARGET_SELECTION_AVAILABLE:
            # Get sample data for shape validation
            sample = (
                train_data[0]
                if hasattr(train_data, "__getitem__") and len(train_data) > 0
                else None
            )
            target_selection_config.resolve_for_task(task_type, sample)

        # =========================================================================
        # Dispatch to task-specific handler via registry
        # =========================================================================
        handler = getattr(cls, spec.preparer)
        if spec.is_classification:
            return handler(
                train_data,
                val_data,
                test_data,
                log,
                target_selection_config,
                discretize_config=discretize_config,
                record=record,
            )
        return handler(train_data, val_data, test_data, log, target_selection_config)

    @classmethod
    def list_supported_tasks(cls) -> list[str]:
        """
        List all supported task types.

        Returns:
            Sorted list of supported task type names

        Example:
            >>> TaskDataPreparer.list_supported_tasks()
            ['edge_classification', 'edge_regression', 'graph_classification', ...]
        """
        return sorted(cls._task_handlers.keys())

    # =========================================================================
    # TASK-SPECIFIC HANDLERS
    # =========================================================================

    @classmethod
    def _prepare_graph_regression(
        cls,
        train_data,
        val_data,
        test_data,
        logger: logging.Logger,
        target_selection_config: Any | None = None,
    ) -> tuple[Any, Any, Any, int | None]:
        """
        Prepare data for graph regression task.

        Graph regression uses float targets directly - no transform needed.

        Args:
            train_data: Training subset
            val_data: Validation subset
            test_data: Test subset
            logger: Logger instance
            target_selection_config: Optional target selection config (unused)

        Returns:
            Tuple of (train_data, val_data, test_data, None)
        """
        logger.debug("Task 'graph_regression' uses standard graph-level data (no transform needed)")
        return train_data, val_data, test_data, None

    @classmethod
    def _prepare_graph_classification(
        cls,
        train_data,
        val_data,
        test_data,
        logger: logging.Logger,
        target_selection_config: Any | None = None,
        discretize_config: Mapping[str, Any] | None = None,
        record: dict[str, Any] | None = None,
    ) -> tuple[Any, Any, Any, int | None]:
        """
        Prepare data for graph classification task.

        Graph classification requires integer class indices as targets. This method:
        1. Checks if targets are already integers (classification-ready)
        2. If float targets detected, dynamically applies DiscretizeTargets transform
        3. Fits discretization on train_data, applies consistently to all splits

        DYNAMIC: Auto-detects target dtype and applies transform only when needed
        PRODUCTION-READY: Validates data, provides clear error messages
        FUTURE-PROOF: Uses registry pattern for DiscretizeTargets import

        Args:
            train_data: Training subset from DataSplitter
            val_data: Validation subset from DataSplitter
            test_data: Test subset from DataSplitter
            logger: Logger instance
            target_selection_config: Optional target selection config (unused for graph-level)

        Returns:
            Tuple of (train_data, val_data, test_data, num_classes) where:
            - train_data, val_data, test_data: potentially transformed data
            - num_classes: Number of classes (from discretization n_bins or counted from int targets),
                           or None if data validation fails
        """
        return cls._class_targets(
            train_data,
            val_data,
            test_data,
            "y",
            "graph",
            "graph_classification",
            target_selection_config,
            logger,
            discretize_config,
            record,
        )

    @classmethod
    def _prepare_node_regression(
        cls,
        train_data,
        val_data,
        test_data,
        logger: logging.Logger,
        target_selection_config: Any | None = None,
    ) -> tuple[Any, Any, Any, int | None]:
        """
        Prepare data for node regression task.

        Node regression may need extraction from x based on target_selection.

        Args:
            train_data: Training subset
            val_data: Validation subset
            test_data: Test subset
            logger: Logger instance
            target_selection_config: Optional target selection config

        Returns:
            Tuple of (train_data, val_data, test_data, None)
        """
        train_data, val_data, test_data = cls._prepare_node_level_data(
            train_data, val_data, test_data, "node_regression", logger, target_selection_config
        )
        return train_data, val_data, test_data, None

    @classmethod
    def _prepare_node_classification(
        cls,
        train_data,
        val_data,
        test_data,
        logger: logging.Logger,
        target_selection_config: Any | None = None,
        discretize_config: Mapping[str, Any] | None = None,
        record: dict[str, Any] | None = None,
    ) -> tuple[Any, Any, Any, int | None]:
        """
        Prepare data for node classification task.

        Node classification requires integer class indices as targets. This method:
        1. First extracts node-level targets using _prepare_node_level_data logic
        2. Checks if targets are already integers (classification-ready)
        3. If float targets detected, dynamically applies DiscretizeTargets transform
        4. Fits discretization on train_data, applies consistently to all splits

        DYNAMIC: Uses target_selection_config for automatic source inference
        PRODUCTION-READY: Handles all target types with clear error messages
        FUTURE-PROOF: Extensible for new target sources and discretization strategies

        Args:
            train_data: Training subset from DataSplitter
            val_data: Validation subset from DataSplitter
            test_data: Test subset from DataSplitter
            logger: Logger instance
            target_selection_config: Optional TargetSelectionConfig for specifying
                target source (x, y, etc.) and indices

        Returns:
            Tuple of (train_data, val_data, test_data, num_classes)
        """
        # First, ensure node-level targets are properly extracted
        # This handles extraction from x or other sources if y is not node-level
        train_data, val_data, test_data = cls._prepare_node_level_data(
            train_data, val_data, test_data, "node_classification", logger, target_selection_config
        )

        return cls._class_targets(
            train_data,
            val_data,
            test_data,
            "y",
            "node",
            "node_classification",
            None,
            logger,
            discretize_config,
            record,
            _selected_name(target_selection_config),
        )

    @classmethod
    def _prepare_edge_regression(
        cls,
        train_data,
        val_data,
        test_data,
        logger: logging.Logger,
        target_selection_config: Any | None = None,
    ) -> tuple[Any, Any, Any, int | None]:
        """
        Prepare data for edge regression task.

        DYNAMIC: Auto-extracts targets from configured source attribute
        PRODUCTION-READY: Validates shapes, provides clear errors
        FUTURE-PROOF: Works with any source attribute (edge_attr, edge_y, custom)

        Logic:
        1. Check if edge_y or edge_value already exists -> use as-is
        2. If not, check configured source (edge_attr by default for edge tasks)
        3. Extract targets from source and assign to edge_y

        Args:
            train_data: Training data subset
            val_data: Validation data subset
            test_data: Test data subset
            logger: Logger instance
            target_selection_config: Optional TargetSelectionConfig for specifying
                target source (edge_attr, edge_y, etc.) and indices

        Returns:
            Tuple of (train_data, val_data, test_data, None)

        Raises:
            DataCompatibilityError: If no valid target source found
        """
        sample = (
            train_data[0] if hasattr(train_data, "__getitem__") and len(train_data) > 0 else None
        )

        if sample is None:
            raise DataCompatibilityError(
                "edge_regression: Cannot validate data - empty dataset",
                task_type="edge_regression",
            )

        # The source is the one the target selection resolved from what the data declares
        # (edge_y; y only when the data declares no graph targets), so the selection applies to
        # edge targets as it does to node targets. Without a configured selection, the default.
        target_selection_config = cls._resolved_selection(
            "edge_regression", sample, target_selection_config
        )
        source_attr = target_selection_config.resolved_source_attr or "edge_y"
        refuse_input_attribute_as_target(source_attr)

        # Check if source exists
        if not hasattr(sample, source_attr) or getattr(sample, source_attr) is None:
            raise DataCompatibilityError(
                f"edge_regression task requires edge-level targets. "
                f"Neither 'edge_y' nor 'edge_value' found, and source '{source_attr}' is not available. "
                f"Options:\n"
                f"  1. Add edge_value during data processing (e.g., bond lengths)\n"
                f"  2. Configure target_selection.target_source to specify which attribute contains targets\n"
                f"  3. Use a different task type (e.g., graph_regression)",
                task_type="edge_regression",
            )

        source_tensor = getattr(sample, source_attr)

        # Get number of edges for validation
        num_edges = (
            sample.edge_index.size(1)
            if hasattr(sample, "edge_index") and sample.edge_index is not None
            else None
        )

        if num_edges is not None and source_tensor.size(0) != num_edges:
            raise DataCompatibilityError(
                f"edge_regression: Source '{source_attr}' has shape {list(source_tensor.shape)}, "
                f"expected first dim = {num_edges} (number of edges)",
                task_type="edge_regression",
            )

        # =========================================================================
        # RESOLVE target selection indices against SOURCE tensor (not edge_y)
        # =========================================================================
        # CRITICAL: Must resolve indices before extraction so that:
        # 1. Invalid indices are caught early with clear error messages
        # 2. resolved_indices is populated for model_factory to skip re-resolution
        # The total_count should be the source tensor's column count, not edge_y's
        # =========================================================================
        indices = cls._selected_columns(target_selection_config, sample, source_attr)

        # =========================================================================
        # Extract targets from source and assign to edge_y
        # =========================================================================
        logger.info(
            f"edge_regression: Extracting edge-level targets from '{source_attr}' "
            f"(indices={indices})"
        )

        train_data = cls._extract_targets_from_source(
            train_data, source_attr, indices, "edge_y", logger, "train"
        )
        val_data = cls._extract_targets_from_source(
            val_data, source_attr, indices, "edge_y", logger, "val"
        )
        test_data = cls._extract_targets_from_source(
            test_data, source_attr, indices, "edge_y", logger, "test"
        )

        return train_data, val_data, test_data, None

    @classmethod
    def _prepare_edge_classification(
        cls,
        train_data,
        val_data,
        test_data,
        logger: logging.Logger,
        target_selection_config: Any | None = None,
        discretize_config: Mapping[str, Any] | None = None,
        record: dict[str, Any] | None = None,
    ) -> tuple[Any, Any, Any, int | None]:
        """
        Prepare data for edge classification task.

        Edge classification requires integer class indices as targets. This method:
        1. First extracts edge-level targets using similar logic to edge_regression
        2. Checks if targets are already integers (classification-ready)
        3. If float targets detected, dynamically applies DiscretizeTargets transform
        4. Fits discretization on train_data, applies consistently to all splits

        DYNAMIC: Uses target_selection_config for automatic source inference
        PRODUCTION-READY: Handles all target types with clear error messages
        FUTURE-PROOF: Extensible for new target sources and discretization strategies

        Args:
            train_data: Training subset from DataSplitter
            val_data: Validation subset from DataSplitter
            test_data: Test subset from DataSplitter
            logger: Logger instance
            target_selection_config: Optional TargetSelectionConfig for specifying
                target source (edge_attr, edge_y, etc.) and indices

        Returns:
            Tuple of (train_data, val_data, test_data, num_classes)
        """
        # First, ensure edge-level targets are properly extracted
        # Reuse edge_regression logic for extraction, then apply discretization
        train_data, val_data, test_data, _ = cls._prepare_edge_regression(
            train_data, val_data, test_data, logger, target_selection_config
        )

        return cls._class_targets(
            train_data,
            val_data,
            test_data,
            "edge_y",
            "edge",
            "edge_classification",
            None,
            logger,
            discretize_config,
            record,
            _selected_name(target_selection_config),
        )

    @classmethod
    def _prepare_link_prediction(
        cls,
        train_data,
        val_data,
        test_data,
        logger: logging.Logger,
        target_selection_config: Any | None = None,
    ) -> tuple[Any, Any, Any, int | None]:
        """
        Prepare data for link prediction task.

        Link prediction requires edge_label attribute. This method:
        1. Checks if edge_label already exists in data
        2. If not, applies RandomLinkSplit to each graph to generate edge_label

        Note: For molecular datasets (multiple small graphs), link prediction
        predicts edges within each molecule. RandomLinkSplit is applied per-graph.

        Args:
            train_data: Training subset
            val_data: Validation subset
            test_data: Test subset
            logger: Logger instance
            target_selection_config: Optional target selection config (unused)

        Returns:
            Tuple of (train_data, val_data, test_data, None)

        Raises:
            DataCompatibilityError: A target selection is configured: the target of link
                prediction is whether a bond exists (``edge_label``), not a property column.
        """
        from torch_geometric.transforms import RandomLinkSplit

        if (
            target_selection_config is not None
            and target_selection_config.mode != SelectionMode.ALL
        ):
            raise DataCompatibilityError(
                "link_prediction predicts whether a bond exists (edge_label); it takes no "
                "target_selection (properties, indices or range): remove it",
                task_type="link_prediction",
            )

        # Check if edge_label already exists in sample
        sample = (
            train_data[0] if hasattr(train_data, "__getitem__") and len(train_data) > 0 else None
        )

        if sample is not None and hasattr(sample, "edge_label") and sample.edge_label is not None:
            logger.info("link_prediction: edge_label already exists in data")
            return train_data, val_data, test_data, None

        # edge_label does not exist - need to apply RandomLinkSplit
        logger.info(
            "link_prediction: edge_label not found. Applying RandomLinkSplit transform. "
            "Note: For molecular datasets, this predicts bond existence within molecules."
        )

        # Create transform for link prediction
        # For molecular graphs, we split edges WITHIN each graph
        link_split_transform = RandomLinkSplit(
            num_val=0.0,  # We already have val split at graph level
            num_test=0.0,  # We already have test split at graph level
            is_undirected=True,  # Molecular bonds are typically undirected
            add_negative_train_samples=True,
            neg_sampling_ratio=1.0,
        )

        # Apply transform to each graph in each split
        train_data = cls._apply_transform_to_subset(
            train_data, link_split_transform, logger, "train"
        )
        val_data = cls._apply_transform_to_subset(val_data, link_split_transform, logger, "val")
        test_data = cls._apply_transform_to_subset(test_data, link_split_transform, logger, "test")

        return train_data, val_data, test_data, None

    # =========================================================================
    # HELPER METHODS
    # =========================================================================

    @classmethod
    def _prepare_node_level_data(
        cls,
        train_data,
        val_data,
        test_data,
        task_type: str,
        logger: logging.Logger,
        target_selection_config: Any | None = None,
    ) -> tuple[Any, Any, Any]:
        """
        Prepare data for node-level tasks (node_regression, node_classification).

        DYNAMIC: Auto-extracts targets from configured source attribute
        PRODUCTION-READY: Validates shapes, provides clear errors
        FUTURE-PROOF: Works with any source attribute (x, y, edge_attr, custom)

        Logic:
        1. Check if y already has correct shape (num_nodes) -> use as-is
        2. If not, check configured source (node_y by default for node tasks: the per-atom
           targets of property_selection.<dataset>.node_targets_to_include); a model input
           (x, edge_attr, pos, z) is refused, the targets would stay in the input
        3. Extract targets from source and assign to y

        Args:
            train_data: Training data subset
            val_data: Validation data subset
            test_data: Test data subset
            task_type: Task type string
            logger: Logger instance
            target_selection_config: Optional TargetSelectionConfig for specifying
                target source (x, y, edge_attr) and indices

        Returns:
            Tuple of (train_data, val_data, test_data) with y properly set

        Raises:
            DataCompatibilityError: If no valid target source found
        """
        sample = (
            train_data[0] if hasattr(train_data, "__getitem__") and len(train_data) > 0 else None
        )

        if sample is None:
            raise DataCompatibilityError(
                f"{task_type}: Cannot validate data - empty dataset",
                task_type=task_type,
            )

        num_nodes = sample.num_nodes if hasattr(sample, "num_nodes") else None
        if num_nodes is None and hasattr(sample, "x") and sample.x is not None:
            num_nodes = sample.x.size(0)

        if num_nodes is None:
            raise DataCompatibilityError(
                f"{task_type}: Cannot determine number of nodes. "
                f"Data must have 'num_nodes' attribute or 'x' with shape [num_nodes, ...]",
                task_type=task_type,
            )

        # =========================================================================
        # The source is the one the target selection resolved from what the data declares
        # (node_y; y only when the data declares no graph targets), never a shape that happens
        # to match: a molecule with as many atoms as graph targets would have its graph targets
        # read as per-atom targets. Without a configured selection, the default one.
        target_selection_config = cls._resolved_selection(
            task_type, sample, target_selection_config
        )
        source_attr = target_selection_config.resolved_source_attr or "node_y"
        refuse_input_attribute_as_target(source_attr)

        # Check if source exists
        if not hasattr(sample, source_attr) or getattr(sample, source_attr) is None:
            raise DataCompatibilityError(
                f"{task_type} task requires node-level targets. "
                f"y.shape={list(sample.y.shape) if hasattr(sample, 'y') and sample.y is not None else 'None'} "
                f"is not node-level (expected first dim = {num_nodes}). "
                f"Source '{source_attr}' also not available. "
                f"Declare per-atom targets in data_config.property_selection.<dataset>."
                f"node_targets_to_include (stored in node_y) and re-process the dataset.",
                task_type=task_type,
            )

        source_tensor = getattr(sample, source_attr)

        # Validate source has correct first dimension
        if source_tensor.size(0) != num_nodes:
            raise DataCompatibilityError(
                f"{task_type}: Source '{source_attr}' has shape {list(source_tensor.shape)}, "
                f"expected first dim = {num_nodes}",
                task_type=task_type,
            )

        # =========================================================================
        # RESOLVE target selection indices against SOURCE tensor (not y)
        # =========================================================================
        # CRITICAL: Must resolve indices before extraction so that:
        # 1. Invalid indices are caught early with clear error messages
        # 2. resolved_indices is populated for model_factory to skip re-resolution
        # The total_count should be the source tensor's column count, not y's
        # =========================================================================
        indices = cls._selected_columns(target_selection_config, sample, source_attr)

        # =========================================================================
        # Extract targets from source and assign to y
        # =========================================================================
        logger.info(
            f"{task_type}: Extracting node-level targets from '{source_attr}' (indices={indices})"
        )

        train_data = cls._extract_targets_from_source(
            train_data, source_attr, indices, "y", logger, "train"
        )
        val_data = cls._extract_targets_from_source(
            val_data, source_attr, indices, "y", logger, "val"
        )
        test_data = cls._extract_targets_from_source(
            test_data, source_attr, indices, "y", logger, "test"
        )

        return train_data, val_data, test_data

    @classmethod
    def _class_targets(
        cls,
        train_data,
        val_data,
        test_data,
        attr: str,
        level: str,
        task_type: str,
        target_selection_config: Any | None,
        logger: logging.Logger,
        discretize_config: Mapping[str, Any] | None = None,
        record: dict[str, Any] | None = None,
        target_name: str | None = None,
    ) -> tuple[list, list, list, int]:
        """Single-label classification targets of any level: one column, class indices [0, C).

        The column is the one the target selection names (graph targets: resolved here against
        the dataset's names for ``y``; node and edge targets: already extracted by their level's
        preparation); a selection of another width, or several columns and no selection, is
        refused, naming the columns. Integer-valued targets (any dtype) give one class per
        distinct value of the full dataset, indexed in sorted order; real-valued targets are discretized into bins (``discretize_settings``:
        10 quantile bins unless configured) fitted on the training split and applied to every split. A molecule that cannot be
        discretized is refused, never kept with its float values.

        ``record["classes"]`` (when ``record`` is given) says what the classes are
        (:func:`class_record`): the classified target (level, attribute, column, name; for a node
        or edge level the column extracted before, named ``target_name``) and, for float targets,
        the discretization (strategy, fitted edges) and each class's value range.

        Returns:
            The three splits (lists) and the number of classes, which the model's output width
            and the metrics both take.
        """
        splits = [
            list(subset) if subset is not None else []
            for subset in (train_data, val_data, test_data)
        ]
        if not splits[0]:
            raise DataCompatibilityError(
                f"{task_type}: the training split is empty", task_type=task_type
            )
        sample = splits[0][0]
        target = getattr(sample, attr, None)
        if target is None:
            raise DataCompatibilityError(
                f"{task_type}: the molecules have no '{attr}', the targets of this task",
                task_type=task_type,
            )

        if level == "graph":
            total = target.numel()
            selection = cls._resolved_selection(task_type, sample, target_selection_config)
            names = cls._column_names(selection, attr)
            if selection.mode != SelectionMode.ALL:
                selection.resolve(available_names=names, total_count=total)
                chosen = selection.resolved_indices
            else:
                chosen = list(range(total))
            if len(chosen) != 1:
                raise DataCompatibilityError(
                    f"{task_type} classifies one target; '{attr}' holds {total}"
                    + (f" ({', '.join(names)})" if names else "")
                    + f" and the selection names {len(chosen)}: select one with "
                    "models.selection.target_selection (properties or indices)",
                    task_type=task_type,
                )
            (column,) = chosen
            target_name = names[column] if names else None
            if total != 1:
                for subset in splits:
                    for i, data in enumerate(subset):
                        data = copy.copy(data)
                        setattr(data, attr, getattr(data, attr).reshape(-1)[column : column + 1])
                        subset[i] = data
            logger.info(
                f"{task_type}: classifying target column {column}"
                + (f" ({names[column]})" if names else "")
            )
        else:
            width = target.size(-1) if target.dim() > 1 else 1
            if width != 1:
                raise DataCompatibilityError(
                    f"{task_type} classifies one target per {level}; '{attr}' has {width} columns: "
                    "select one with models.selection.target_selection (properties or indices)",
                    task_type=task_type,
                )
            for subset in splits:
                for i, data in enumerate(subset):
                    value = getattr(data, attr)
                    if value.dim() > 1:
                        data = copy.copy(data)
                        setattr(data, attr, value.squeeze(-1))
                        subset[i] = data

        # Integer-valued targets (every value of the full dataset integral, of any dtype): one
        # class per distinct value, the vocabulary taken from every split so a value seen only in
        # validation or test has its class; the index is the value's position in the sorted
        # vocabulary, and the values are recorded so predictions return them
        labels = [getattr(data, attr) for subset in splits for data in subset]
        present = [label.reshape(-1) for label in labels if label.numel()]
        everything = torch.cat(present) if present else torch.empty(0)
        if not everything.is_floating_point() or bool(
            torch.isfinite(everything).all() and (everything == everything.round()).all()
        ):
            vocabulary = torch.unique(_as_integers(everything))
            for subset in splits:
                for i, data in enumerate(subset):
                    data = copy.copy(data)
                    value = _as_integers(getattr(data, attr))
                    setattr(data, attr, torch.searchsorted(vocabulary, value))
                    subset[i] = data
            values = [int(v) for v in vocabulary.tolist()]
            num_classes = len(values)
            logger.info(
                f"{task_type}: integer-valued targets, one class per value ({num_classes}: "
                f"{values[:10]}{' …' if num_classes > 10 else ''})"
            )
            if record is not None:
                record["classes"] = class_record(
                    level,
                    attr,
                    column if level == "graph" else None,
                    target_name,
                    num_classes,
                    values=values,
                )
            return splits[0], splits[1], splits[2], num_classes

        DiscretizeTargets = _get_discretize_targets_class(task_type)
        settings = validated_discretize_config(discretize_config)
        n_bins = settings["n_bins"]
        discretize = DiscretizeTargets(
            attrs=[attr], n_bins=n_bins, strategy=settings["strategy"], target_level=level
        )
        discretize.fit(splits[0])
        if not discretize.is_fitted():
            raise DataCompatibilityError(
                f"{task_type}: DiscretizeTargets could not be fitted on the training split",
                task_type=task_type,
            )
        splits = [
            cls._apply_discretize_to_subset(subset, discretize, logger, name)
            for subset, name in zip(splits, ("train", "val", "test"), strict=True)
        ]
        logger.info(
            f"{task_type}: '{attr}' discretized into {n_bins} classes fitted on the "
            f"training split ({settings['strategy']})"
        )
        if record is not None:
            record["classes"] = class_record(
                level,
                attr,
                column if level == "graph" else None,
                target_name,
                n_bins,
                strategy=settings["strategy"],
                edges=discretize.get_fitted_bin_edges(attr),
            )
        return splits[0], splits[1], splits[2], n_bins

    @classmethod
    def _selected_columns(
        cls, target_selection_config: Any, sample: Any, source_attr: str
    ) -> list[int] | None:
        """The source columns the target selection names (``None``: all of them).

        Resolved against the source's own columns and the dataset's names for them (bound to the
        selection at entry), by properties, indices or range alike; a 1-D source
        (one value per atom or bond) is one column.
        """
        if target_selection_config.mode == SelectionMode.ALL:
            return None
        if target_selection_config.resolved_indices is None:
            source = getattr(sample, source_attr)
            target_selection_config.resolve(
                available_names=cls._column_names(target_selection_config, source_attr),
                total_count=source.size(-1) if source.dim() > 1 else 1,
            )
        return target_selection_config.resolved_indices

    @staticmethod
    def _resolved_selection(
        task_type: str, sample: Any, target_selection_config: Any | None
    ) -> "TargetSelectionConfig":
        """The target selection resolved for ``task_type`` (the default one if none is given)."""
        if target_selection_config is None:
            target_selection_config = TargetSelectionConfig.from_config(None)
        target_selection_config.resolve_for_task(task_type, sample)  # resolves in place
        return target_selection_config

    @staticmethod
    def _column_names(target_selection_config: Any, source_attr: str) -> list[str] | None:
        """The dataset's column names for ``source_attr``, bound to the selection at entry."""
        names = (getattr(target_selection_config, "column_names", None) or {}).get(source_attr)
        return list(names) if names else None

    @classmethod
    def _extract_targets_from_source(
        cls,
        data_subset,
        source_attr: str,
        indices: list[int] | None,
        target_attr: str,
        logger: logging.Logger,
        split_name: str,
    ) -> list:
        """
        Extract targets from source attribute and assign to target attribute.

        DYNAMIC: Works with any source/target attribute combination
        PRODUCTION-READY: Handles all tensor shapes, logs clearly
        FUTURE-PROOF: Generic extraction pattern

        Args:
            data_subset: List of PyG Data objects (or Subset)
            source_attr: Source attribute name (e.g., 'x', 'edge_attr')
            indices: Column indices to extract (None = all)
            target_attr: Target attribute name (e.g., 'y', 'edge_y')
            logger: Logger instance
            split_name: Name of split for logging

        Returns:
            List of modified Data objects with target attribute set

        Raises:
            DataCompatibilityError: A molecule lacks the source, its source does not have one row
                per atom (node targets) or per bond (edge targets, ``target_attr`` ``edge_*``), or
                the selection names a column the source does not have. Each molecule is trained
                on its own targets or the run stops; none is passed through unchanged.
        """
        modified_data = []
        level = "edge" if target_attr.startswith("edge_") else "node"

        for i, data in enumerate(data_subset):
            # Create a shallow copy to avoid modifying original data
            data_copy = copy.copy(data)

            source_tensor = getattr(data_copy, source_attr, None)
            if source_tensor is None:
                raise DataCompatibilityError(
                    f"Molecule {i} of the {split_name} split has no '{source_attr}', the "
                    f"{level}-level targets of this run"
                )

            # One row per atom (node targets) or per bond (edge targets), in every molecule
            rows = data_copy.edge_index.size(1) if level == "edge" else data_copy.num_nodes
            if source_tensor.dim() == 0 or source_tensor.size(0) != rows:
                raise DataCompatibilityError(
                    f"Molecule {i} of the {split_name} split: '{source_attr}' has shape "
                    f"{list(source_tensor.shape)}, not one row per "
                    f"{'bond' if level == 'edge' else 'atom'} ({rows})"
                )

            # Extract targets from source: a 1-D source is one column
            columns = source_tensor.unsqueeze(-1) if source_tensor.dim() == 1 else source_tensor
            if indices is not None:
                if any(index >= columns.size(-1) for index in indices):
                    raise DataCompatibilityError(
                        f"Molecule {i} of the {split_name} split: the target selection {indices} "
                        f"names a column '{source_attr}' does not have ({columns.size(-1)})"
                    )
                target_tensor = columns[:, indices]
                if source_tensor.dim() == 1:
                    target_tensor = target_tensor.squeeze(-1)  # one column stays one column
            else:
                # Use all columns
                target_tensor = source_tensor

            # Set target attribute
            setattr(data_copy, target_attr, target_tensor)
            modified_data.append(data_copy)

        logger.debug(
            f"Extracted targets to '{target_attr}' for {len(modified_data)} graphs in {split_name} split"
        )
        return modified_data

    @classmethod
    def _apply_discretize_to_subset(
        cls,
        subset,
        discretize_transform,
        logger: logging.Logger,
        split_name: str,
    ) -> list:
        """
        Apply DiscretizeTargets transform to each Data object in a subset.

        Uses the pre-fitted discretizer to ensure consistent bin edges across all splits.

        Args:
            subset: Dataset subset (list-like of Data objects)
            discretize_transform: Fitted DiscretizeTargets transform
            logger: Logger instance
            split_name: Name of split for logging

        Returns:
            List of transformed Data objects with integer class targets
        """
        transformed = []

        for i, data in enumerate(subset):
            try:
                result = discretize_transform(data)
                transformed.append(result)
            except Exception as e:
                # A molecule kept with its float targets would mix values into class labels
                raise DataCompatibilityError(
                    f"DiscretizeTargets failed for molecule {i} of the {split_name} split: {e}"
                ) from e

        logger.debug(
            f"Applied DiscretizeTargets to {len(transformed)} graphs in {split_name} split"
        )
        return transformed

    @classmethod
    def _apply_transform_to_subset(
        cls,
        subset,
        transform,
        logger: logging.Logger,
        split_name: str,
    ) -> list:
        """
        Apply a transform to each Data object in a subset.

        For link prediction, RandomLinkSplit returns a tuple (train, val, test) for each graph.
        Since we've already split at graph level, we take only the train portion.

        Args:
            subset: Dataset subset (list-like of Data objects)
            transform: PyG transform to apply
            logger: Logger instance
            split_name: Name of split for logging

        Returns:
            List of transformed Data objects

        Raises:
            DataCompatibilityError: The transform failed for a molecule (never kept untransformed).
        """
        transformed = []
        names: dict[str, tuple[str, ...]] = {}

        for i, data in enumerate(subset):
            # No molecule reaches a PyG transform with its target names as a list, which PyG
            # takes for an edge or node attribute (they are the dataset's: target_columns)
            absorb_target_names(data, names, f"molecule {i} of the {split_name} split")
            try:
                # RandomLinkSplit returns (train, val, test) tuple
                # We take the first element since we already have graph-level splits
                result = transform(data)
                if isinstance(result, tuple):
                    transformed.append(result[0])  # Take train split
                else:
                    transformed.append(result)
            except Exception as e:
                # An untransformed molecule would reach training without what the task needs
                # (link prediction: its edge_label pairs), and fail there for another reason
                raise DataCompatibilityError(
                    f"{transform.__class__.__name__} failed for molecule {i} of the "
                    f"{split_name} split: {e}"
                ) from e

        logger.debug(f"Applied transform to {len(transformed)} graphs in {split_name} split")
        return transformed


# =============================================================================
# CONVENIENCE FUNCTIONS
# =============================================================================


def prepare_data_for_task(
    train_data,
    val_data,
    test_data,
    task_type: str,
    logger: logging.Logger | None = None,
    target_selection_config: Any | None = None,
) -> tuple[Any, Any, Any, int | None]:
    """
    Convenience function for task-specific data preparation.

    Delegates to TaskDataPreparer.prepare_for_task() for:
    - DYNAMIC: Supports 7 task types via registry pattern
    - PRODUCTION-READY: Automatic target extraction, discretization, validation
    - FUTURE-PROOF: New task types auto-available when registered

    Args:
        train_data: Training subset from DataSplitter
        val_data: Validation subset from DataSplitter
        test_data: Test subset from DataSplitter
        task_type: Task type string from config
        logger: Logger instance (uses module logger if None)
        target_selection_config: Optional TargetSelectionConfig for specifying
            target source (x, y, edge_attr) and indices

    Returns:
        Tuple of (train_data, val_data, test_data, num_classes) where:
        - train_data, val_data, test_data: potentially transformed data
        - num_classes: Number of classes for classification, or None

    Example:
        >>> from milia_pipeline.models.training import prepare_data_for_task
        >>> train, val, test, num_classes = prepare_data_for_task(
        ...     train_data, val_data, test_data,
        ...     task_type='graph_classification'
        ... )
    """
    return TaskDataPreparer.prepare_for_task(
        train_data, val_data, test_data, task_type, logger, target_selection_config
    )


def list_supported_tasks() -> list[str]:
    """
    List all supported task types.

    Returns:
        Sorted list of supported task type names

    Example:
        >>> from milia_pipeline.models.training import list_supported_tasks
        >>> tasks = list_supported_tasks()
        >>> print(tasks)
        ['edge_classification', 'edge_regression', 'graph_classification', ...]
    """
    return TaskDataPreparer.list_supported_tasks()


# =============================================================================
# MODULE INITIALIZATION
# =============================================================================

logger.info(
    f"data_preparation module loaded - {len(TaskDataPreparer._task_handlers)} task types supported"
)
