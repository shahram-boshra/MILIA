"""
HPO Manager

Main orchestrator for hyperparameter optimization in the MILIA Pipeline.

This module coordinates hyperparameter optimization by:
1. Setting up the HPO backend (Optuna/Ray Tune)
2. Creating search space from configuration
3. Managing trial execution via objective function
4. Integrating with Trainer for model training
5. Handling cross-validation if configured

Pattern: Follows ModelFactory (model_factory.py:315-953)

**Phase 5 Migration Verification (2025-12-08)**:
- This module does NOT import from model_categories.py directly
- Uses ModelRegistry.get_metadata() which now returns DynamicModelMetadata
- _filter_search_space_for_model() works unchanged with dynamic metadata
- metadata.hyperparameters dict structure is preserved by pyg_introspector
- NO CODE CHANGES REQUIRED - Phase 3 migration handles the data source

Pydantic V2 Migration (Phase 26):
    - Removed unused `from dataclasses import asdict` import
    - All HPO config classes (HPOConfig, PrunerConfig, SamplerConfig, StudyConfig,
      SearchSpaceParamConfig) already migrated to Pydantic BaseModel in Phase 6b
    - HPOManager class is a regular Python class (not a dataclass) - no migration needed
    - NON-BREAKING: No API changes; dead code removal only

Author: Milia Team
Version: 1.1.0
"""

from __future__ import annotations

import logging
import random
import time
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from pathlib import Path

    from optuna.storages import BaseStorage

# Import existing modules with graceful fallbacks
try:
    from milia_pipeline.models.training.trainer import Trainer
except ImportError:
    Trainer = None

try:
    from milia_pipeline.models.training.data_splitting import (
        DataSplitter,
        cross_validation_folds,
        split_dataset,
    )
except ImportError:
    DataSplitter = None
    cross_validation_folds = None
    split_dataset = None

try:
    from milia_pipeline.models.factory.model_factory import ModelFactory, get_factory
except ImportError:
    ModelFactory = None
    get_factory = None

from milia_pipeline.models.capabilities import output_level
from milia_pipeline.models.readout import configured_readout, with_readout
from milia_pipeline.models.task_spec import task_spec
from milia_pipeline.models.training.components import (
    build_loss,
    build_optimizer,
    build_scheduler,
    objective_definition,
)
from milia_pipeline.models.training.components import target_scaling as training_target_scaling
from milia_pipeline.models.training.data_preparation import TaskDataPreparer, discretize_settings
from milia_pipeline.models.training.sample_weighting import resolve_sample_weighting

# Import TargetSelectionConfig for node/edge level task support
try:
    from milia_pipeline.models.factory.target_selection_config import (
        TargetLevel,
        TargetSelectionConfig,
        TargetSource,
    )

    _TARGET_SELECTION_AVAILABLE = True
except ImportError:
    TargetSelectionConfig = None
    TargetLevel = None
    TargetSource = None
    _TARGET_SELECTION_AVAILABLE = False

try:
    from milia_pipeline.models.training.loss_functions import LossRegistry
except ImportError:
    LossRegistry = None

# Import DiscretizeTargets for classification with float targets
try:
    from milia_pipeline.transformations.custom_transforms import DiscretizeTargets

    _DISCRETIZE_AVAILABLE = True
except ImportError:
    DiscretizeTargets = None
    _DISCRETIZE_AVAILABLE = False

try:
    from milia_pipeline.models.training.optimizers import OptimizerRegistry
except ImportError:
    OptimizerRegistry = None

try:
    from milia_pipeline.models.training.schedulers import SchedulerRegistry
except ImportError:
    SchedulerRegistry = None

try:
    from milia_pipeline.models.acceleration.device_manager import DeviceManager
except ImportError:
    DeviceManager = None

# Import model registry for dynamic search space filtering
try:
    from milia_pipeline.models.registry.model_registry import ModelRegistry

    _REGISTRY_AVAILABLE = True
except ImportError:
    ModelRegistry = None
    _REGISTRY_AVAILABLE = False

# Import HPO-specific modules
import contextlib

from milia_pipeline.exceptions import (
    DataCompatibilityError,
    DataError,
    HPOConfigurationError,
    HPOError,
    StudyNotFoundError,
    TrialFailedError,
    redact_url,
)
from milia_pipeline.models.selection import (
    ensemble_parameters,
    resolve_model_selection,
    tuned_hyperparameters,
    tuned_parameter_conflicts,
)

from .backends import HPOBackendProtocol, build_storage, get_backend
from .best_params import BEST_PARAM_TARGETS, apply_best_params
from .callbacks import create_hpo_callback
from .hpo_config import (
    HPOConfig,
    SearchSpaceParamConfig,
)
from .seeding import derive_worker_seed, validate_worker_index
from .shared_study import validate_shared_study

logger = logging.getLogger(__name__)


def _category_values(params: dict[str, Any], category: str) -> dict[str, Any]:
    """The values of ``<category>.<name>`` parameters, by name."""
    prefix = f"{category}."
    return {key[len(prefix) :]: value for key, value in params.items() if key.startswith(prefix)}


def _check_search_space_categories(search_space: dict[str, Any]) -> None:
    """Refuse a search space category that standard training does not read, before any trial.

    A trial applies its parameters by category as the final model does (``best_params``); a
    parameter outside those categories would be tuned in no place standard training reads.
    """
    unknown = sorted(set(search_space or {}) - set(BEST_PARAM_TARGETS))
    if unknown:
        raise HPOConfigurationError(
            f"Search space categories {unknown} have no place in standard training; the "
            f"categories are {', '.join(BEST_PARAM_TARGETS)}",
            config_key="models.hpo.search_space",
            actual_value=unknown,
            expected_value=sorted(BEST_PARAM_TARGETS),
        )


def _composite_base(
    model_name: str, base_hyperparameters: dict[str, Any] | None, config_dict: dict[str, Any] | None
) -> dict[str, Any]:
    """The base hyperparameters a composite needs: the run's resolved ensemble or architecture
    (main passes the model selection's), else, for a library caller, the one configured
    ensemble or ``models.custom_architecture``, resolved as training resolves them."""
    base = dict(base_hyperparameters or {})
    name = str(model_name).lower()
    if name == "ensemble" and not isinstance(base.get("ensemble_config"), dict):
        selection = resolve_model_selection(
            None, {**(config_dict or {}), "selection": {"model_name": "ensemble"}}, lambda _: False
        )
        base["ensemble_config"] = selection.hyperparameters["ensemble_config"]
    elif name == "custom" and not isinstance(base.get("architecture_config"), dict):
        base["architecture_config"] = dict((config_dict or {}).get("custom_architecture") or {})
    return base


def _epochs_and_batch(training: dict[str, Any], trainer_kwargs: dict[str, Any]) -> tuple[int, int]:
    """A trial's or fold's epochs and batch size: its training section (the configuration with
    the trial's parameters), read as standard training reads it; ``trainer_kwargs`` is a library
    caller's explicit override."""
    epochs = trainer_kwargs.get("max_epochs", training.get("epochs", 100))
    batch_size = trainer_kwargs.get("batch_size", training.get("batch_size", 32))
    return epochs, batch_size


def _study_partition(
    dataset, data_split: dict[str, Any] | None, cv_folds: int, task_type: str
) -> tuple[Any, list | None]:
    """The study's data partition, computed once before the first trial: the cross-validation
    folds of ``data_split``'s development part (``cv_folds`` > 0), else its split. Every trial
    uses it, as scikit-learn's search evaluates every candidate on the same splits; both are
    deterministic (``data_split.random_seed``).

    Returns:
        ``(split, None)`` or ``(None, folds)``; ``(None, None)`` without the data_splitting
        module (the trial then reports it)

    Raises:
        HPOConfigurationError: ``data_split`` cannot partition the dataset (e.g. molecules
            without a scaffold): HPO stops before any trial, with the cause
    """
    if split_dataset is None or cross_validation_folds is None:
        return None, None
    try:
        if cv_folds > 0:
            return None, cross_validation_folds(dataset, data_split, cv_folds, task_type)
        return split_dataset(dataset, data_split, task_type), None
    except DataError as error:
        raise HPOConfigurationError(
            f"The study's data split, computed before the first trial: {error}",
            config_key="models.training.data_split",
        ) from error


def _configured_dataset_type() -> str | None:
    """The run's ``dataset_type`` (``None`` without a loaded configuration)."""
    try:
        from milia_pipeline.config.config_accessors import get_dataset_type

        return get_dataset_type()
    except Exception as e:  # a library call without configs/: no per-molecule uncertainty known
        logger.debug(f"No dataset_type from the configuration: {e}")
        return None


def _ensure_model_plugins_discovered() -> None:
    """Register the configured model plugins' models (once per process; never raises)."""
    from milia_pipeline.models.model_plugin_system import ensure_model_plugins_discovered

    ensure_model_plugins_discovered()


# =============================================================================
# TASK-SPECIFIC DATA PREPARATION (Mirrors main.py implementation)
# =============================================================================


def _prepare_data_for_task_hpo(
    train_data,
    val_data,
    task_type: str,
    discretize_config: dict[str, Any] | None = None,
    target_selection_config: TargetSelectionConfig | None = None,
) -> tuple[Any, Any, int | None]:
    """Prepare the training and validation splits of an HPO trial or fold for ``task_type``.

    Delegates to :meth:`TaskDataPreparer.prepare_for_task`, the data preparation of standard
    training: targets resolved by the task's level, the target selection applied, float targets
    of a classification discretized with bins fitted on ``train_data``.

    Args:
        train_data: Training subset (the discretization is fitted on it)
        val_data: Validation subset
        task_type: Task type string
        discretize_config: ``n_bins`` and ``strategy`` (``data_preparation.discretize_settings``)
        target_selection_config: The target selection (resolved here when not yet resolved)

    Returns:
        Tuple of (train_data, val_data, num_classes); ``num_classes`` is ``None`` for
        regression and link prediction.

    Raises:
        HPOError: If data is incompatible with task_type
    """
    # The one data preparation of every job (standard training, HPO trials, the HPO final
    # model): the same targets, selection, classes and refusals for every task type
    try:
        train_data, val_data, _, num_classes = TaskDataPreparer.prepare_for_task(
            train_data,
            val_data,
            [],
            task_type,
            logger,
            target_selection_config,
            discretize_config,
        )
    except DataCompatibilityError as exc:
        raise HPOError(f"Data incompatible with task '{task_type}': {exc}") from exc
    return train_data, val_data, num_classes


def infer_task_type(
    dataset,
    metric: str | None = None,
    sample_data: Any | None = None,
) -> str:
    """
    Infer task type from dataset characteristics and metric name.

    Inference priority:
    1. Dataset metadata (if has task_type attribute)
    2. Metric name heuristics (mae, mse, rmse -> regression; accuracy, f1 -> classification)
    3. Target tensor analysis (continuous vs discrete)
    4. Default to 'graph_regression'

    Args:
        dataset: PyG dataset or DataLoader
        metric: Metric name being optimized (optional)
        sample_data: Sample data point for analysis (optional)

    Returns:
        Inferred task type string

    Examples:
        >>> task_type = infer_task_type(dataset, metric='val_mae')
        'graph_regression'

        >>> task_type = infer_task_type(dataset, metric='accuracy')
        'graph_classification'
    """
    # 1. Check dataset metadata
    if hasattr(dataset, "task_type"):
        logger.debug(f"Task type from dataset metadata: {dataset.task_type}")
        return dataset.task_type

    # 2. Check metric name heuristics
    if metric:
        metric_lower = metric.lower()

        # Regression metrics
        regression_indicators = ["mae", "mse", "rmse", "r2", "mape", "loss"]
        if any(ind in metric_lower for ind in regression_indicators):
            logger.debug(f"Inferred 'graph_regression' from metric '{metric}'")
            return "graph_regression"

        # Classification metrics
        classification_indicators = ["accuracy", "acc", "f1", "precision", "recall", "auc", "roc"]
        if any(ind in metric_lower for ind in classification_indicators):
            logger.debug(f"Inferred 'graph_classification' from metric '{metric}'")
            return "graph_classification"

    # 3. Analyze target tensor
    if sample_data is None and hasattr(dataset, "__getitem__"):
        with contextlib.suppress(IndexError, TypeError):
            sample_data = dataset[0]

    if sample_data is not None and hasattr(sample_data, "y"):
        y = sample_data.y
        if y is not None:
            import torch

            # Check if continuous (float) or discrete (int/long)
            if y.dtype in [torch.float, torch.float32, torch.float64]:
                # Check if values are actually continuous
                if y.dim() == 0 or (y.dim() == 1 and y.numel() == 1):
                    # Single scalar target - likely regression
                    logger.debug("Inferred 'graph_regression' from scalar float target")
                    return "graph_regression"
                unique_ratio = len(torch.unique(y)) / max(y.numel(), 1)
                if unique_ratio > 0.5:
                    # Many unique values - likely regression
                    logger.debug("Inferred 'graph_regression' from continuous target distribution")
                    return "graph_regression"
                else:
                    # Few unique values - likely classification
                    logger.debug(
                        "Inferred 'graph_classification' from discrete target distribution"
                    )
                    return "graph_classification"

            elif y.dtype in [torch.int, torch.int32, torch.int64, torch.long]:
                logger.debug("Inferred 'graph_classification' from integer target")
                return "graph_classification"

    # 4. Default fallback
    logger.debug("Using default task type: 'graph_regression'")
    return "graph_regression"


# =============================================================================
# REGISTRY-BASED COMPONENT CREATION HELPERS
# =============================================================================


def _create_loss_from_registry(task_type: str, loss_params: dict[str, Any] | None = None):
    """
    Create loss function using LossRegistry with automatic task-based selection.

    Uses the refactored LossRegistry which filters invalid parameters automatically.

    Args:
        task_type: Task type to determine loss function
        loss_params: Optional parameters for loss function (invalid ones filtered)

    Returns:
        Instantiated loss function
    """
    if LossRegistry is None:
        raise ImportError("HPO needs the LossRegistry (milia_pipeline.models.training)")

    # The task's default loss (models/task_spec.py), as standard training selects it
    loss_name = task_spec(task_type).default_loss
    loss_fn = LossRegistry.get_loss(loss_name, loss_params)
    logger.debug(f"Created loss '{loss_name}' for task '{task_type}' via LossRegistry")
    return loss_fn


def _create_optimizer_from_registry(
    model_parameters, optimizer_params: dict[str, Any] | None = None, optimizer_name: str = "adam"
):
    """
    Create optimizer using OptimizerRegistry with automatic parameter filtering.

    Uses the refactored OptimizerRegistry which:
    - Merges registry defaults with provided params
    - Filters invalid parameters automatically

    Args:
        model_parameters: Model parameters (from model.parameters())
        optimizer_params: Optional parameters for optimizer (invalid ones filtered)
        optimizer_name: Optimizer name (default: 'adam')

    Returns:
        Instantiated optimizer
    """
    import torch.optim as optim

    if OptimizerRegistry is None:
        # Fallback if registry not available
        logger.warning("OptimizerRegistry not available, using inline fallback")
        params = optimizer_params or {}
        lr = params.get("lr", params.get("learning_rate", 0.001))
        weight_decay = params.get("weight_decay", 0.0001)
        return optim.Adam(model_parameters, lr=lr, weight_decay=weight_decay)

    optimizer = OptimizerRegistry.get_optimizer(optimizer_name, model_parameters, optimizer_params)
    logger.debug(f"Created optimizer '{optimizer_name}' via OptimizerRegistry")
    return optimizer


def _create_scheduler_from_registry(
    optimizer,
    scheduler_params: dict[str, Any] | None = None,
    scheduler_name: str = "reduce_on_plateau",
):
    """
    Create scheduler using SchedulerRegistry with automatic parameter filtering.

    Uses the refactored SchedulerRegistry which:
    - Merges registry defaults with provided params
    - Filters invalid parameters automatically

    Args:
        optimizer: PyTorch optimizer instance
        scheduler_params: Optional parameters for scheduler (invalid ones filtered)
        scheduler_name: Scheduler name (default: 'reduce_on_plateau')

    Returns:
        Instantiated scheduler or None if no params provided
    """
    if not scheduler_params:
        return None

    if SchedulerRegistry is None:
        # Fallback if registry not available
        logger.warning("SchedulerRegistry not available, using inline fallback")
        from torch.optim.lr_scheduler import ReduceLROnPlateau

        return ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=scheduler_params.get("factor", 0.5),
            patience=scheduler_params.get("patience", 10),
        )

    scheduler = SchedulerRegistry.get_scheduler(scheduler_name, optimizer, scheduler_params)
    logger.debug(f"Created scheduler '{scheduler_name}' via SchedulerRegistry")
    return scheduler


class HPOManager:
    """
    Main HPO orchestrator class.

    Coordinates hyperparameter optimization by:
    1. Setting up the HPO backend (Optuna/Ray Tune)
    2. Creating search space from configuration
    3. Managing trial execution via objective function
    4. Integrating with Trainer for model training
    5. Handling cross-validation if configured

    Pattern: Follows ModelFactory (model_factory.py:315-953)

    Attributes:
        config: HPOConfig instance
        backend: HPO backend instance
        study: Current study object (set after optimize())
        best_params: Best hyperparameters found (set after optimize())

    Usage:
        >>> # From configuration
        >>> manager = HPOManager.from_config(hpo_config)
        >>>
        >>> # Run optimization
        >>> best_params = manager.optimize(
        ...     model_name="GCN",
        ...     dataset=dataset,
        ...     base_hyperparameters={"num_layers": 3}
        ... )
        >>>
        >>> # Get results
        >>> print(f"Best params: {best_params}")
        >>> print(f"Best value: {manager.get_best_value()}")

    Examples:
        >>> # Simple optimization
        >>> from milia_pipeline.models.hpo import HPOManager, HPOConfig
        >>> config = HPOConfig(enabled=True, n_trials=50)
        >>> manager = HPOManager(config)
        >>> best_params = manager.optimize(model_name="GCN", dataset=dataset)

        >>> # With cross-validation
        >>> config = HPOConfig(enabled=True, n_trials=100, cv_folds=5)
        >>> manager = HPOManager(config)
        >>> best_params = manager.optimize(model_name="GAT", dataset=dataset)
    """

    def __init__(self, config: HPOConfig, *, worker_index: int | None = None):
        """
        Initialize HPOManager.

        Args:
            config: HPOConfig instance with all HPO settings
            worker_index: Index of this process among the workers of one shared study (P2-3b). With
                a configured sampler seed, each worker samples with its own seed derived from
                ``(worker_index, seed)``, so workers do not repeat each other's trials. ``None``
                (default) = single process: the configured seed is used unchanged. A worker's
                storage must suit a shared study (P2-3e, ``shared_study.validate_shared_study``).

        Raises:
            HPOConfigurationError: If configuration is invalid, or a worker's storage cannot be
                shared (in-memory, SQLite, RDB without heartbeat)
        """
        if not config.enabled:
            logger.warning(
                "HPO is disabled in config. Set hpo.enabled=True to enable optimization."
            )

        self.config = config
        self.worker_index = validate_worker_index(worker_index)
        # What the study's values depend on besides the searched parameters (set per run)
        self._objective_definition: dict[str, Any] | None = None
        if self.worker_index is not None:
            validate_shared_study(config)
        self.backend: HPOBackendProtocol | None = None
        self.study: Any | None = None
        self.best_params: dict[str, Any] | None = None
        self._model_factory: ModelFactory | None = None
        self._filtered_search_space: dict[str, dict[str, SearchSpaceParamConfig]] = {}

        # Initialize backend if enabled
        if config.enabled:
            self.backend = get_backend(config.backend)
            logger.info(
                f"HPOManager initialized with {config.backend} backend, n_trials={config.n_trials}"
            )

    @classmethod
    def from_config(cls, config: HPOConfig | dict[str, Any]) -> HPOManager:
        """
        Create HPOManager from configuration.

        Pattern: Follows ModelConfig.from_yaml() (config_bridge.py:967-993)

        Args:
            config: HPOConfig instance or dict

        Returns:
            HPOManager instance

        Examples:
            >>> # From HPOConfig instance
            >>> manager = HPOManager.from_config(hpo_config)

            >>> # From dictionary
            >>> manager = HPOManager.from_config({
            ...     'enabled': True,
            ...     'n_trials': 100,
            ...     'backend': 'optuna'
            ... })
        """
        if isinstance(config, dict):
            config = HPOConfig.from_dict(config)

        return cls(config)

    @classmethod
    def from_yaml(cls, config_path: str, section: str = "models.hpo") -> HPOManager:
        """
        Create HPOManager from YAML configuration file.

        Args:
            config_path: Path to config.yaml
            section: Config section path (default: "models.hpo")

        Returns:
            HPOManager instance

        Raises:
            FileNotFoundError: If config file not found
            HPOConfigurationError: If section not found or invalid

        Examples:
            >>> # Standard usage
            >>> manager = HPOManager.from_yaml('config.yaml')

            >>> # Custom section
            >>> manager = HPOManager.from_yaml('config.yaml', section='hpo')
        """
        from milia_pipeline._yaml_io import load_file

        full_config = load_file(config_path)

        # Navigate to section
        hpo_config = full_config
        for key in section.split("."):
            hpo_config = hpo_config.get(key, {})

        if not hpo_config:
            raise HPOConfigurationError(
                f"HPO configuration section '{section}' not found in {config_path}",
                config_key=section,
            )

        return cls.from_config(hpo_config)

    def optimize(
        self,
        model_name: str,
        dataset,
        base_hyperparameters: dict[str, Any] | None = None,
        trainer_kwargs: dict[str, Any] | None = None,
        callbacks: list | None = None,
        config_dict: dict[str, Any] | None = None,  # For target selection
    ) -> dict[str, Any]:
        """
        Run hyperparameter optimization.

        This is the main entry point for HPO. It creates a study, defines an
        objective function, and runs optimization to find the best hyperparameters.

        Args:
            model_name: Name of model to optimize (from ModelRegistry)
            dataset: PyG dataset or DataLoader for training
            base_hyperparameters: Fixed hyperparameters not being optimized
            trainer_kwargs: Additional kwargs for Trainer initialization
            callbacks: Additional callbacks (HPO callback added automatically)

        Returns:
            Dict of best hyperparameters found

        Raises:
            HPOError: If HPO is disabled or optimization fails
            HPOConfigurationError: If configuration is invalid
            TrialFailedError: If all trials fail

        Examples:
            >>> # Basic optimization
            >>> best_params = manager.optimize(
            ...     model_name="GCN",
            ...     dataset=dataset
            ... )

            >>> # With base hyperparameters and trainer config
            >>> best_params = manager.optimize(
            ...     model_name="GAT",
            ...     dataset=dataset,
            ...     base_hyperparameters={"num_layers": 3},
            ...     trainer_kwargs={"max_epochs": 100}
            ... )
        """
        if not self.config.enabled:
            raise HPOError(
                "HPO is disabled. Set hpo.enabled=True in config.",
                details="Cannot run optimization when disabled",
            )

        if self.backend is None:
            raise HPOError(
                "Backend not initialized", details="Call from_config() or ensure enabled=True"
            )

        return self._run_optimization(
            model_name=model_name,
            dataset=dataset,
            base_hyperparameters=base_hyperparameters,
            trainer_kwargs=trainer_kwargs,
            callbacks=callbacks,
            config_dict=config_dict,
            study_name=self.config.study.study_name,
            # P2-1/P2-2a: study.storage URL unchanged, or the storage built now from storage_options
            # (rdb URL read from url_env, never stored; journal file)
            storage=build_storage(self.config.study),
            load_if_exists=self.config.study.load_if_exists,
            n_trials=self.config.n_trials,
        )

    def _run_optimization(
        self,
        *,
        model_name: str,
        dataset,
        base_hyperparameters: dict[str, Any] | None,
        trainer_kwargs: dict[str, Any] | None,
        callbacks: list | None,
        config_dict: dict[str, Any] | None,
        study_name: str,
        storage: str | BaseStorage | None,
        load_if_exists: bool,
        n_trials: int,
        must_exist: bool = False,
    ) -> dict[str, Any]:
        """Create the sampler, pruner and study, then run ``n_trials`` trials (P1-2a).

        Shared by :meth:`optimize` (study identity and trial budget from ``self.config``) and
        :meth:`resume_study` (explicit study identity, ``load_if_exists=True``,
        ``n_trials=additional_trials``), so both paths build the objective, sampler and pruner
        identically. Callers perform the enabled/backend guards. ``must_exist=True`` (resume) loads the
        study and raises ``StudyNotFoundError`` if it is missing; the backend rejects a loaded study
        whose direction or recorded metric differs from ``self.config.study`` (P1-2b).
        """
        base_hyperparameters = _composite_base(model_name, base_hyperparameters, config_dict)
        trainer_kwargs = trainer_kwargs or {}
        callbacks = callbacks or []

        logger.info(f"Starting HPO for model '{model_name}' with {n_trials} trials")

        # Get model factory
        self._model_factory = get_factory() if get_factory else None

        # Determine task_type for loss filtering (M4 fix)
        # If config specifies task_type, use it; otherwise try to infer from dataset
        filter_task_type = self.config.task_type
        if filter_task_type is None:
            # Try to infer task type from dataset for loss param filtering
            try:
                sample_data = dataset[0] if hasattr(dataset, "__getitem__") else None
                filter_task_type = infer_task_type(
                    dataset=dataset,
                    metric=self.config.study.objective_metrics[0],
                    sample_data=sample_data,
                )
                logger.debug(f"Inferred task_type for search space filtering: {filter_task_type}")
            except Exception as e:
                logger.debug(f"Could not infer task_type for filtering: {e}")

        # Filter search space for the target model and loss function
        # This ensures only valid hyperparameters for the model and loss are suggested
        training_config = (config_dict or {}).get("training") or {}
        self._filtered_search_space = self._filter_search_space_for_model(
            model_name=model_name,
            search_space=self.config.search_space,
            task_type=filter_task_type,  # M4 fix: pass task_type for loss filtering
            loss_name=((training_config.get("loss") or {}).get("name") or None),
            base_hyperparameters=base_hyperparameters,
        )
        # A parameter an ensemble member sets itself and the search space tunes: refused before
        # any trial runs (the configuration would say two things; neither wins silently)
        if str(model_name).lower() == "ensemble":
            conflicts = tuned_parameter_conflicts(
                base_hyperparameters,
                set(self._filtered_search_space.get("hyperparameters") or {}),
            )
            if conflicts:
                raise HPOConfigurationError(
                    f"{', '.join(conflicts)}: set by the ensemble member and searched by "
                    "models.hpo.search_space.hyperparameters",
                    details="Remove each from the member's hyperparameters or from the search space",
                )
        # A trial's parameters are applied by category, as the final model's (best_params): a
        # category standard training does not read is refused before any trial runs
        _check_search_space_categories(self._filtered_search_space)
        # What the study's values depend on besides the searched parameters (milia.objective)
        self._objective_definition = objective_definition(
            config_dict or {}, self.config.search_space
        )

        # Create pruner
        pruner = self.backend.create_pruner(
            pruner_type=self.config.pruner.type.value,
            n_startup_trials=self.config.pruner.n_startup_trials,
            n_warmup_steps=self.config.pruner.n_warmup_steps,
            interval_steps=self.config.pruner.interval_steps,
            percentile=self.config.pruner.percentile,
            lower=self.config.pruner.lower,
            upper=self.config.pruner.upper,
            p_threshold=self.config.pruner.p_threshold,
            n_startup_steps=self.config.pruner.n_startup_steps,
        )

        # Create sampler (P2-3b: a worker of a shared study samples with its own derived seed)
        sampler_seed = derive_worker_seed(self.config.sampler.seed, self.worker_index)
        if sampler_seed != self.config.sampler.seed:
            logger.info(
                f"Worker {self.worker_index}: sampler seed {sampler_seed} derived from configured "
                f"seed {self.config.sampler.seed} (SeedSequence([worker_index, seed]))"
            )
        sampler = self.backend.create_sampler(
            sampler_type=self.config.sampler.type.value,
            seed=sampler_seed,
            n_startup_trials=self.config.sampler.n_startup_trials,
            multivariate=self.config.sampler.multivariate,
            constant_liar=self.config.sampler.constant_liar,
        )

        # Create study
        self.study = self.backend.create_study(
            study_name=study_name,
            storage=storage,
            load_if_exists=load_if_exists,
            sampler=sampler,
            pruner=pruner,
            must_exist=must_exist,
            **self._objective_study_kwargs(),
        )

        # Create objective function
        objective_fn = self._create_objective(
            model_name=model_name,
            dataset=dataset,
            base_hyperparameters=base_hyperparameters,
            trainer_kwargs=trainer_kwargs,
            additional_callbacks=callbacks,
            config_dict=config_dict,  # NEW: For target selection
        )

        # Run optimization
        start_time = time.time()

        self.backend.optimize(
            study=self.study,
            objective_fn=objective_fn,
            n_trials=n_trials,
            timeout=self.config.timeout,
            n_jobs=self.config.n_jobs,
            catch=(Exception,),
            n_trials_total=self.config.n_trials_total,  # P2-3a: study-wide budget (None = off)
            show_progress_bar=self._show_progress_bar(),  # P2-3d
            gc_after_trial=self.config.gc_after_trial,  # P2-6
        )

        elapsed = time.time() - start_time

        # Get results
        try:
            self.best_params = self.backend.get_best_params(self.study)
            # Several objectives: the selected Pareto trial's values (OptunaBackend.get_best_values)
            best_values = (
                self.backend.get_best_values(self.study)
                if self.config.study.is_multi_objective
                else [self.backend.get_best_value(self.study)]
            )
            best = ", ".join(
                f"{metric}={value:.6f}"
                for metric, value in zip(
                    self.config.study.objective_metrics, best_values, strict=True
                )
            )
            logger.info(f"HPO completed in {elapsed:.1f}s. Best {best}")
            logger.info(f"Best parameters: {self.best_params}")

            return self.best_params

        except HPOError as e:
            logger.error(f"HPO failed: {e}")
            raise

    def init_study(self) -> Any:
        """Create the shared study once, before its workers start (P2-3e, S3; CLI ``--hpo-init``).

        Creates ``config.study.study_name`` in the configured persistent storage and records its
        direction and metric, so every worker is checked against them when it joins; runs no trial.
        An existing compatible study is loaded (re-running the initializer is safe).

        Returns:
            The created or loaded study

        Raises:
            HPOError: Backend not initialized (``enabled=False``)
            HPOConfigurationError: Storage unsuitable for a shared study, or an existing study with a
                different direction or metric
        """
        if self.backend is None:
            raise HPOError(
                "Backend not initialized", details="Initialize HPOManager with enabled=True"
            )
        validate_shared_study(self.config)
        study_config = self.config.study
        self.study = self.backend.create_study(
            study_name=study_config.study_name,
            storage=build_storage(study_config),
            load_if_exists=study_config.load_if_exists,
            **self._objective_study_kwargs(),
        )
        return self.study

    def _objective_study_kwargs(self) -> dict[str, Any]:
        """``direction`` / ``directions`` / ``metric`` for ``backend.create_study``: one objective as
        before, or one direction and metric per objective of ``study.objectives`` (P3-1)."""
        study = self.config.study
        # The training objective's definition (milia.objective); None (init_study): not known yet,
        # the first worker's run records it
        objective = getattr(self, "_objective_definition", None)
        if study.is_multi_objective:
            return {
                "direction": study.objective_directions[0],
                "directions": study.objective_directions,
                "metric": study.objective_metrics,
                "objective": objective,
            }
        return {"direction": study.direction.value, "metric": study.metric, "objective": objective}

    def _show_progress_bar(self) -> bool:
        """Resolve ``config.show_progress_bar`` (P2-3d): an explicit True/False wins; None (default)
        shows the bar in a single process and hides it in a worker of a shared study, where one bar
        per process would interleave on the terminal."""
        configured = self.config.show_progress_bar
        if configured is not None:
            return configured
        return self.worker_index is None

    def _create_objective(
        self,
        model_name: str,
        dataset,
        base_hyperparameters: dict[str, Any],
        trainer_kwargs: dict[str, Any],
        additional_callbacks: list,
        config_dict: dict[str, Any] | None = None,  # For target selection
    ) -> Callable:
        """
        Create objective function for optimization.

        The objective function:
        1. Suggests hyperparameters from search space
        2. Merges with base hyperparameters
        3. Creates model with suggested params
        4. Trains model with pruning callback
        5. Returns metric value

        Args:
            model_name: Model name for factory
            dataset: Dataset for training
            base_hyperparameters: Fixed hyperparameters
            trainer_kwargs: Trainer configuration
            additional_callbacks: User-provided callbacks

        Returns:
            Objective function for the backend
        """
        config = self.config
        backend = self.backend
        factory = self._model_factory
        models_config = config_dict or {}  # Default to empty dict if None
        filtered_search_space = self._filtered_search_space  # Capture for closure

        # PA-1e (F42): validate models.acceleration once — an invalid section fails the run here,
        # not every trial (Optuna records objective exceptions as failed trials and continues).
        from milia_pipeline.models.acceleration.config_builder import (
            build_acceleration,
            load_acceleration_config,
        )

        load_acceleration_config(models_config)

        # PA-2: loader options are deterministic from the config — computed once per study.
        from milia_pipeline.models.training.loaders import loader_options_from_config, make_loader

        loader_options = loader_options_from_config(models_config)

        objective_metrics = config.study.objective_metrics
        multi_objective = config.study.is_multi_objective

        # The study's task: the configured one (checked against the data's), else the data's
        sample_data = dataset[0] if hasattr(dataset, "__getitem__") else None
        inferred_task_type = infer_task_type(
            dataset=dataset,
            metric=objective_metrics[0],
            sample_data=sample_data,
        )
        task_type = config.task_type if config.task_type is not None else inferred_task_type
        if task_type != inferred_task_type:
            logger.warning(
                f"Specified task_type '{task_type}' differs from data-inferred type "
                f"'{inferred_task_type}'. Ensure your data is compatible with '{task_type}'. "
                f"For classification tasks, targets should be integer class indices."
            )

        # The study's split or folds, once: a data_split that cannot partition the dataset stops
        # HPO here, with its cause, instead of failing every trial
        study_split, study_folds = _study_partition(
            dataset,
            (models_config.get("training") or {}).get("data_split"),
            config.cv_folds,
            task_type,
        )

        def objective(trial) -> float | tuple[float, ...]:
            """Objective function for a single trial: one value, or one per objective (P3-1)."""
            trial_number = trial.number
            logger.info(f"Starting trial {trial_number}")

            try:
                # 1. Suggest hyperparameters from filtered search space
                # Uses filtered_search_space captured in closure from optimize()
                suggested_params = backend.suggest_params(trial, filtered_search_space)

                logger.debug(f"Trial {trial_number} params: {suggested_params}")

                # 2-3. The trial's configuration: the run's models section with the trial's
                # parameters applied by category, the final model's rule (best_params); its
                # training section builds the loss, optimizer, scheduler and target scaling as
                # standard training does (training/components.py)
                trial_models_config = apply_best_params(models_config, suggested_params)
                trial_training = trial_models_config.get("training") or {}
                # The trial's model, as the final model applies the study's best parameters
                # (selection.tuned_hyperparameters): a single model's own hyperparameters, or
                # each ensemble member's accepted ones
                model_params = tuned_hyperparameters(
                    model_name,
                    base_hyperparameters,
                    _category_values(suggested_params, "hyperparameters"),
                )

                # 4. The task: the study's (task_type, above)

                # The graph-level readout, as in standard training (models.readout): the configured
                # models.selection.pooling_method, unless the trial or the ensemble sets one
                if output_level(task_type) == "graph" and str(model_name).lower() != "custom":
                    model_params = with_readout(
                        model_name, model_params, configured_readout(models_config)
                    )

                # 5. Create model with metadata for intelligent forward pass
                # ============================================================
                # TARGET SELECTION: Read from config and pass to factory
                # ============================================================
                # DYNAMIC: Same config path as main.py
                # PRODUCTION-READY: Handles missing config gracefully
                # FUTURE-PROOF: Consistent with main.py implementation
                # ============================================================
                target_selection_raw = models_config.get("selection", {}).get(
                    "target_selection", {}
                )
                if _TARGET_SELECTION_AVAILABLE and TargetSelectionConfig is not None:
                    target_selection_config = TargetSelectionConfig.from_config(
                        target_selection_raw
                    )
                else:
                    target_selection_config = None

                # How float targets become classes: one reader for standard training,
                # every trial and the final model (the same classes everywhere)
                discretize_config = discretize_settings(models_config)

                # ============================================================
                # CRITICAL: Prepare data BEFORE model creation to get num_classes
                # For classification with float targets, we need to:
                # 1. Split data
                # 2. Apply discretization (which determines num_classes)
                # 3. Create model with correct num_classes
                # ============================================================
                num_classes_override = None  # Will be set if discretization is applied
                train_data_prepared = None
                val_data_prepared = None

                # 5. Create HPO callback for pruning (one objective only: Optuna's Trial.report is not
                #    supported for multi-objective studies, P3-1)
                hpo_callback = (
                    None
                    if multi_objective
                    else create_hpo_callback(
                        trial=trial,
                        monitor=config.study.metric,
                        report_every=1,
                        backend=config.backend,
                    )
                )

                all_callbacks = ([hpo_callback] if hpo_callback is not None else []) + list(
                    additional_callbacks
                )

                # 6. Handle cross-validation if configured
                if config.cv_folds > 0:
                    # P1-7 (F20): pruning in CV is fold-level — each fold's score is reported at
                    # step=fold_idx inside _run_cross_validation. The epoch-level hpo_callback is NOT
                    # passed into the folds: one trial shared across folds would reuse epoch steps.
                    # WilcoxonPruner treats the folds as instances (P3-2b): its warm-up is
                    # n_startup_steps, checked against cv_folds by HPOConfig.
                    instance_pruning = config.pruner.type.value == "wilcoxon"
                    if (
                        config.pruner.type.value != "none"
                        and not instance_pruning
                        and config.pruner.n_warmup_steps >= config.cv_folds
                        and not hasattr(objective, "_cv_warmup_warned")
                    ):
                        logger.warning(
                            f"Pruning is inactive in CV mode: pruner n_warmup_steps="
                            f"{config.pruner.n_warmup_steps} >= cv_folds={config.cv_folds} "
                            f"(fold steps are 0..{config.cv_folds - 1})"
                        )
                        objective._cv_warmup_warned = True
                    objective_values = _run_cross_validation(
                        model_name=model_name,
                        dataset=dataset,
                        data_split=(models_config.get("training") or {}).get("data_split"),
                        folds=study_folds,
                        model_params=model_params,
                        training_config=trial_training,
                        trainer_kwargs=trainer_kwargs,
                        callbacks=additional_callbacks,
                        n_folds=config.cv_folds,
                        metric=objective_metrics[0],
                        aggregation=config.cv_metric_aggregation,
                        factory=factory,
                        task_type=task_type,
                        discretize_config=discretize_config,
                        target_selection_config=target_selection_config,  # Pass to CV
                        trial=None if multi_objective else trial,  # fold reporting: one objective
                        models_config=models_config,  # PA-1e: per-fold acceleration
                        metrics=objective_metrics,
                        instance_pruning=instance_pruning,
                    )
                # -------
                else:
                    # 7. Standard training (no cross-validation)
                    if Trainer is None:
                        raise HPOError(
                            "Trainer not available",
                            trial_number=trial_number,
                            details="Cannot train without Trainer class",
                        )

                    if DataSplitter is None:
                        raise HPOError(
                            "DataSplitter not available",
                            trial_number=trial_number,
                            details="Cannot split data without DataSplitter class",
                        )

                    # Epochs and batch size: the trial's training section (the configuration
                    # with the trial's parameters), as the final model's standard training reads
                    # them; trainer_kwargs is a library caller's explicit override
                    max_epochs, batch_size = _epochs_and_batch(trial_training, trainer_kwargs)

                    # The study's split (models.training.data_split, as the final model's
                    # training splits); its test part stays out of the search
                    train_data, val_data = study_split.train, study_split.val

                    # Apply task-specific data preparation (including discretization)
                    # This MUST happen BEFORE model creation for classification
                    train_data_prepared, val_data_prepared, num_classes_override = (
                        _prepare_data_for_task_hpo(
                            train_data,
                            val_data,
                            task_type,
                            discretize_config,
                            target_selection_config,
                        )
                    )

                    # ============================================================
                    # NOW create model with correct num_classes for classification
                    # ============================================================
                    model_info = None
                    if factory is not None:
                        model, model_info = factory.create_model_with_info(
                            name=model_name,
                            hyperparameters=model_params,
                            task_type=task_type,
                            sample_data=train_data_prepared[0]
                            if train_data_prepared
                            else dataset[0],
                            target_selection_config=target_selection_config,
                            num_classes_override=num_classes_override,  # CRITICAL: Pass num_classes
                        )

                    # Create DataLoaders with prepared data (PA-2: shared factory)
                    train_loader = make_loader(
                        train_data_prepared,
                        batch_size=batch_size,
                        shuffle=True,
                        options=loader_options,
                    )
                    val_loader = make_loader(
                        val_data_prepared,
                        batch_size=batch_size,
                        shuffle=False,
                        options=loader_options,
                    )

                    # PA-1e: a fresh manager per trial (None when disabled → unchanged)
                    acceleration = build_acceleration(models_config)
                    train_model = (
                        acceleration.optimize_model(model) if acceleration is not None else model
                    )

                    # The trial's training components, built as standard training builds them
                    optimizer = build_optimizer(model, trial_training)
                    scheduler = build_scheduler(optimizer, trial_training)
                    loss_fn = build_loss(trial_training, task_type)
                    sample_weighting = resolve_sample_weighting(
                        trial_training,
                        loss_fn=loss_fn,
                        task_type=task_type,
                        out_channels=(model_info or {}).get("out_channels"),
                        dataset_type=_configured_dataset_type(),
                        sample_graph=train_data_prepared[0] if train_data_prepared else None,
                    )
                    logger.info(
                        f"Trial {trial_number} trains with {type(optimizer).__name__}, "
                        f"{type(scheduler).__name__ if scheduler is not None else 'no scheduler'}, "
                        f"{type(loss_fn).__name__}, target scaling "
                        f"{training_target_scaling(trial_training)}"
                        + (", sample weighting" if sample_weighting is not None else "")
                    )

                    # Create trainer with all required components
                    trainer = Trainer(
                        model=train_model,
                        train_loader=train_loader,
                        val_loader=val_loader,
                        optimizer=optimizer,
                        scheduler=scheduler,
                        loss_fn=loss_fn,
                        max_epochs=max_epochs,
                        callbacks=all_callbacks,
                        hpo_callback=hpo_callback,
                        model_info=model_info,
                        acceleration=acceleration,
                        target_scaling=training_target_scaling(trial_training),
                        sample_weighting=sample_weighting,
                    )

                    # Train model
                    results = trainer.fit()

                    # Metrics at the epoch the trainer keeps (F53); raises if one is not produced
                    results["n_parameters"] = _count_parameters(model)
                    objective_values = tuple(
                        _run_metric_value(results, metric) for metric in objective_metrics
                    )
                    # -------

                summary = ", ".join(
                    f"{metric}={value:.6f}"
                    for metric, value in zip(objective_metrics, objective_values, strict=True)
                )
                logger.info(f"Trial {trial_number} completed: {summary}")

                return objective_values if multi_objective else objective_values[0]

            except Exception as e:
                # Check if it's a pruning exception (should be re-raised)
                try:
                    import optuna

                    if isinstance(e, optuna.TrialPruned):
                        logger.info(f"Trial {trial_number} pruned")
                        raise
                except ImportError:
                    pass

                logger.error(f"Trial {trial_number} failed: {e}")
                raise TrialFailedError(
                    f"Trial failed: {e}",
                    trial_number=trial_number,
                    original_error=str(e),
                ) from None

        return objective

    def _filter_search_space_for_model(
        self,
        model_name: str,
        search_space: dict[str, dict[str, SearchSpaceParamConfig]],
        task_type: str | None = None,
        loss_name: str | None = None,
        base_hyperparameters: dict[str, Any] | None = None,
    ) -> dict[str, dict[str, SearchSpaceParamConfig]]:
        """
        Filter search space to only include parameters valid for the specified model
        and loss function. An ensemble's (``base_hyperparameters["ensemble_config"]``) valid
        parameters are those any member accepts.

        This method ensures that only hyperparameters supported by the target model
        and loss function are included in the search space, preventing invalid
        parameters from being suggested during HPO trials.

        The filtering uses:
        - Model metadata from the registry for hyperparameters
        - LossRegistry introspection for loss parameters

        For models/losses not in the registry, returns the original search space
        with a warning.

        **Phase 5 Migration Note**:
        This method uses registry.get_metadata() which now returns DynamicModelMetadata
        from pyg_introspector (via Phase 3 migration). The metadata.hyperparameters dict
        structure is identical to the original ModelMetadata, so this code works unchanged.
        The data SOURCE is now dynamic introspection, but the data FORMAT is preserved.

        **M4 Fix (2025-12-10)**:
        Now also filters 'loss' category parameters using LossRegistry.get_valid_params()
        to prevent unused parameters (e.g., 'alpha' for MSELoss) from being optimized.

        Args:
            model_name: Name of the target model (e.g., "GCN", "GAT")
            search_space: Original search space from configuration
            task_type: Optional task type for loss function filtering

        Returns:
            Filtered search space containing only valid parameters for the model
            and loss function

        Design:
            - DYNAMIC: Uses registry metadata and introspection, not hardcoded names
            - PRODUCTION-READY: Handles missing models/losses gracefully
            - FUTURE-PROOF: Works with any model/loss registered in the system
        """
        from copy import deepcopy

        # If registry not available, return original with warning
        if not _REGISTRY_AVAILABLE or ModelRegistry is None:
            logger.warning(
                f"ModelRegistry not available. Cannot filter search space for '{model_name}'. "
                f"Using unfiltered search space."
            )
            return deepcopy(search_space)

        # Get registry instance, with the configured model plugins' models registered
        _ensure_model_plugins_discovered()
        registry = ModelRegistry.get_instance()

        # An ensemble tunes what any of its members accepts
        is_ensemble = str(model_name).lower() == "ensemble"
        # Check if model exists in registry
        if not is_ensemble and not registry.has_model(model_name):
            # A custom architecture (deprecated) is no registry entry: its search space is
            # used as configured
            if model_name.lower() == "custom":
                logger.info(
                    "Custom architecture (deprecated) is not a registry entry: using the "
                    "configured search space"
                )
            else:
                logger.warning(
                    f"Model '{model_name}' not found in registry. "
                    f"Cannot filter search space. Using unfiltered search space."
                )
            return deepcopy(search_space)

        if is_ensemble:
            valid_hyperparams = set(ensemble_parameters(base_hyperparameters or {}))
        else:
            metadata = registry.get_metadata(model_name)
            if metadata is None:
                logger.warning(
                    f"No metadata found for model '{model_name}'. Using unfiltered search space."
                )
                return deepcopy(search_space)
            valid_hyperparams = set(metadata.hyperparameters.keys())

        # Get valid loss parameters (M4 fix: filter loss params too)
        valid_loss_params = set()
        configured_loss = loss_name
        loss_name = None
        if (configured_loss or task_type is not None) and LossRegistry is not None:
            try:
                # The loss the trials train with: the configured models.training.loss.name, else the
                # task's default (training/components.build_loss)
                loss_name = configured_loss or task_spec(task_type).default_loss
                loss_params_dict = LossRegistry.get_valid_params(loss_name)
                valid_loss_params = set(loss_params_dict.keys())
                logger.debug(f"Loss '{loss_name}' accepts parameters: {sorted(valid_loss_params)}")
            except Exception as e:
                logger.debug(
                    f"Could not get valid params for loss (task_type={task_type}): {e}. "
                    f"Loss params will not be filtered."
                )

        # Create filtered search space
        filtered_space = {}
        removed_hyperparams = []
        removed_loss_params = []

        for category, params in search_space.items():
            filtered_space[category] = {}

            for param_name, param_config in params.items():
                # Filter 'hyperparameters' category based on model metadata
                if category == "hyperparameters":
                    if param_name in valid_hyperparams:
                        filtered_space[category][param_name] = deepcopy(param_config)
                    else:
                        removed_hyperparams.append(param_name)
                # Filter 'loss' category based on loss function introspection (M4 fix)
                elif category == "loss" and valid_loss_params:
                    if param_name in valid_loss_params:
                        filtered_space[category][param_name] = deepcopy(param_config)
                    else:
                        removed_loss_params.append(param_name)
                else:
                    # Other categories (optimizer, scheduler, training) pass through unchanged
                    filtered_space[category][param_name] = deepcopy(param_config)

        # Log filtering results for hyperparameters
        if removed_hyperparams:
            logger.info(
                f"Search space adapted for '{model_name}': "
                f"{len(removed_hyperparams)} config-suggested parameter(s) not applicable to this model architecture "
                f"(skipped: {removed_hyperparams})"
            )
            logger.debug(
                f"Removing config-suggested parameters {removed_hyperparams} that are not in "
                f"'{model_name}' model parameters: {sorted(valid_hyperparams)}"
            )

        # Log filtering results for loss parameters (M4 fix)
        if removed_loss_params:
            logger.info(
                f"Search space adapted for loss '{loss_name}': "
                f"{len(removed_loss_params)} config-suggested loss parameter(s) not applicable "
                f"(skipped: {removed_loss_params})"
            )
            logger.debug(
                f"Removing config-suggested loss parameters {removed_loss_params} that are not in "
                f"'{loss_name}' loss parameters: {sorted(valid_loss_params)}"
            )

        if not removed_hyperparams and not removed_loss_params:
            logger.debug(
                f"Search space for '{model_name}': "
                f"all config-suggested parameters are valid, no filtering needed"
            )

        return filtered_space

    def get_best_value(self) -> float:
        """
        Get best objective value from completed study.

        Returns:
            Best objective value (float)

        Raises:
            HPOError: If no study available
        """
        if self.study is None:
            raise HPOError("No study available. Run optimize() first.")
        return self.backend.get_best_value(self.study)

    def get_best_trial(self) -> dict[str, Any]:
        """
        Get information about the best trial.

        Returns:
            Dict containing trial information:
            - number: Trial number
            - params: Hyperparameters
            - value: Objective value
            - state: Trial state
            - duration: Duration in seconds

        Raises:
            HPOError: If no study available or best trial not found
        """
        if self.study is None:
            raise HPOError("No study available. Run optimize() first.")

        all_trials = self.backend.get_all_trials(self.study)
        if self.config.study.is_multi_objective:
            # P3-1: no single best value — the selected Pareto trial, by number (OptunaBackend)
            best_number = self.backend.get_best_trial_number(self.study)
            for trial in all_trials:
                if trial["number"] == best_number:
                    return trial
        else:
            best_value = self.get_best_value()
            for trial in all_trials:
                if trial["value"] == best_value:
                    return trial

        raise HPOError("Could not find best trial in study")

    def get_all_trials(self) -> list[dict[str, Any]]:
        """
        Get information about all trials.

        Returns:
            List of trial info dicts with keys:
            - number: Trial number
            - params: Hyperparameters
            - value: Objective value (None if not completed)
            - state: Trial state (COMPLETE, PRUNED, FAIL)
            - duration: Duration in seconds

        Raises:
            HPOError: If no study available
        """
        if self.study is None:
            raise HPOError("No study available. Run optimize() first.")
        return self.backend.get_all_trials(self.study)

    def get_study_statistics(self) -> dict[str, Any]:
        """
        Get study statistics summary.

        Returns comprehensive statistics about the optimization study
        including trial counts, success rates, and timing information.

        Returns:
            Dict with statistics:
            - n_trials: Total number of trials
            - n_completed: Successfully completed trials
            - n_pruned: Pruned trials
            - n_failed: Failed trials
            - best_value: Best objective value in the study's direction (the lowest when minimizing,
              the highest when maximizing); None for several objectives (no single order)
            - worst_value: Worst objective value in the study's direction (None for several)
            - mean_value: Mean objective value (None for several objectives)
            - objectives: Per objective ``metric``, ``direction``, ``best_value``, ``worst_value``,
              ``mean_value`` over completed trials (one entry for a single-objective study)
            - mean_duration: Mean trial duration (seconds)
            - total_duration: Total duration (seconds)
            - pruning_rate: Fraction of trials pruned
            - best_trial_number, pareto_front_size: several objectives only — the selected Pareto
              trial (best on the first objective) and the number of trials on the Pareto front

        Raises:
            HPOError: If no study available
        """
        if self.study is None:
            raise HPOError("No study available. Run optimize() first.")

        trials = self.get_all_trials()

        completed = [t for t in trials if t["state"] == "COMPLETE"]
        pruned = [t for t in trials if t["state"] == "PRUNED"]
        failed = [t for t in trials if t["state"] == "FAIL"]

        durations = [t["duration"] for t in completed if t["duration"] is not None]
        study_config = self.config.study

        # One summary per objective, best/worst in that objective's direction (F54: min() was
        # reported as best even when maximizing)
        objectives = []
        for index, (metric, direction) in enumerate(
            zip(study_config.objective_metrics, study_config.objective_directions, strict=True)
        ):
            values = [
                trial_values[index]
                for trial_values in (_trial_values(t) for t in completed)
                if trial_values is not None
            ]
            best, worst = (min, max) if direction == "minimize" else (max, min)
            objectives.append(
                {
                    "metric": metric,
                    "direction": direction,
                    "best_value": best(values) if values else None,
                    "worst_value": worst(values) if values else None,
                    "mean_value": sum(values) / len(values) if values else None,
                }
            )
        single = objectives[0] if len(objectives) == 1 else {}

        statistics = {
            "n_trials": len(trials),
            "n_completed": len(completed),
            "n_pruned": len(pruned),
            "n_failed": len(failed),
            "best_value": single.get("best_value"),
            "worst_value": single.get("worst_value"),
            "mean_value": single.get("mean_value"),
            "objectives": objectives,
            "mean_duration": sum(durations) / len(durations) if durations else None,
            "total_duration": sum(durations) if durations else None,
            "pruning_rate": len(pruned) / len(trials) if trials else 0.0,
        }
        if study_config.is_multi_objective and completed:
            statistics["best_trial_number"] = self.backend.get_best_trial_number(self.study)
            statistics["pareto_front_size"] = len(self.backend.get_pareto_front(self.study))
        return statistics

    def train_final_model(
        self,
        dataset,
        model_name: str,
        base_hyperparameters: dict[str, Any] | None = None,
        training_config: dict[str, Any] | None = None,
        callbacks: list | None = None,
        config_dict: dict[str, Any] | None = None,
        final_epochs: int | None = None,
    ) -> tuple[Any, Any, dict[str, Any]]:
        """
        Train final model with best hyperparameters found during HPO.

        .. deprecated::
            A second training path: its checkpoint records no run information, target scaling,
            input reference or featurization, so it cannot be served as trained. ``milia --train
            --hpo`` trains the final model through standard training
            (``milia_pipeline.models.hpo.best_params.apply_best_params``). Removed in 3.0.0.

        This method implements the Optuna best practice of retraining with
        best parameters after hyperparameter optimization completes.

        Reference: https://optuna.readthedocs.io/en/stable/tutorial/20_recipes/010_reuse_best_trial.html

        Args:
            dataset: PyG dataset for training
            model_name: Name of model (from ModelRegistry)
            base_hyperparameters: Fixed hyperparameters not optimized by HPO
            training_config: Training configuration dict with keys:
                - data_split: {train_ratio, val_ratio, test_ratio, random_seed}
                - batch_size: Batch size for DataLoaders
                - epochs: Default epochs if final_epochs not specified
                - final_training_epochs: Epochs for final training
                - optimizer: {name, params}
                - scheduler: {enabled, name, params}
                - loss: {name, params}
            callbacks: List of callbacks for training
            config_dict: Full models config dict (for target_selection)
            final_epochs: Override epochs for final training

        Returns:
            Tuple of (trained_model, trainer, results_dict)

        Raises:
            HPOError: If best_params not available (optimize() not called)
            HPOError: If required dependencies not available

        Examples:
            >>> # After running optimize()
            >>> best_params = manager.optimize(model_name="GCN", dataset=dataset)
            >>>
            >>> # Train final model with best params
            >>> model, trainer, results = manager.train_final_model(
            ...     dataset=dataset,
            ...     model_name="GCN",
            ...     training_config=training_config,
            ... )
            >>> print(f"Final val_loss: {results['val_loss']}")
        """
        from milia_pipeline.models._deprecations import (
            TRAIN_FINAL_MODEL_DEPRECATION,
            warn_deprecated,
        )

        warn_deprecated(TRAIN_FINAL_MODEL_DEPRECATION)

        # Validate state
        if self.best_params is None:
            raise HPOError(
                "No best parameters available. Call optimize() first.",
                details="train_final_model() requires best_params from a completed HPO study",
            )

        # Validate dependencies
        if Trainer is None:
            raise HPOError(
                "Trainer not available", details="Cannot train final model without Trainer class"
            )

        if DataSplitter is None:
            raise HPOError(
                "DataSplitter not available", details="Cannot split data without DataSplitter class"
            )

        if get_factory is None:
            raise HPOError(
                "ModelFactory not available", details="Cannot create model without ModelFactory"
            )

        # Initialize defaults
        base_hyperparameters = base_hyperparameters or {}
        training_config = training_config or {}
        callbacks = callbacks or []
        config_dict = config_dict or {}

        logger.info("=" * 60)
        logger.info("FINAL MODEL TRAINING WITH BEST HYPERPARAMETERS")
        logger.info("=" * 60)

        # =================================================================
        # 1. SPLIT DATA
        # =================================================================
        split = split_dataset(dataset, training_config.get("data_split"))
        train_data, val_data, test_data = split.train, split.val, split.test
        logger.info(
            f"Data split: train={len(train_data)}, val={len(val_data)}, test={len(test_data)}"
        )

        # =================================================================
        # 2. DETERMINE TASK TYPE
        # =================================================================
        sample_data = dataset[0] if hasattr(dataset, "__getitem__") else None

        if self.config.task_type is not None:
            task_type = self.config.task_type
        else:
            task_type = infer_task_type(
                dataset=dataset,
                metric=self.config.study.objective_metrics[0],
                sample_data=sample_data,
            )
        logger.info(f"Task type: {task_type}")

        # =================================================================
        # 3. APPLY TASK-SPECIFIC DATA PREPARATION
        # =================================================================
        # How float targets become classes (as in standard training and every trial)
        discretize_config = discretize_settings({**config_dict, "training": training_config})

        # Parse target selection config
        target_selection_raw = config_dict.get("selection", {}).get("target_selection", {})
        if _TARGET_SELECTION_AVAILABLE and TargetSelectionConfig is not None:
            target_selection_config = TargetSelectionConfig.from_config(target_selection_raw)
        else:
            target_selection_config = None

        # The three splits prepared together: a classification's bins are fitted on the
        # training split and applied to the validation and test splits alike
        try:
            train_data, val_data, test_data, num_classes_override = (
                TaskDataPreparer.prepare_for_task(
                    train_data,
                    val_data,
                    test_data,
                    task_type,
                    logger,
                    target_selection_config,
                    discretize_config,
                )
            )
        except DataCompatibilityError as exc:
            raise HPOError(f"Data incompatible with task '{task_type}': {exc}") from exc

        # =================================================================
        # 4. CREATE DATALOADERS
        # =================================================================
        batch_size = training_config.get("batch_size", 32)
        # PA-2: shared factory (current defaults unless acceleration configures the loaders)
        from milia_pipeline.models.training.loaders import loader_options_from_config, make_loader

        loader_options = loader_options_from_config(config_dict)
        train_loader = make_loader(
            train_data, batch_size=batch_size, shuffle=True, options=loader_options
        )
        val_loader = make_loader(
            val_data, batch_size=batch_size, shuffle=False, options=loader_options
        )
        test_loader = (
            make_loader(test_data, batch_size=batch_size, shuffle=False, options=loader_options)
            if len(test_data) > 0
            else None
        )

        # =================================================================
        # 5. MERGE BEST_PARAMS WITH BASE HYPERPARAMETERS
        # =================================================================
        final_hyperparameters = base_hyperparameters.copy()

        # Extract hyperparameters.* keys for model creation
        for key, value in self.best_params.items():
            if key.startswith("hyperparameters."):
                param_name = key.replace("hyperparameters.", "")
                final_hyperparameters[param_name] = value

        logger.debug(f"Final hyperparameters: {final_hyperparameters}")

        # =================================================================
        # 6. CREATE MODEL WITH BEST HYPERPARAMETERS
        # =================================================================
        factory = get_factory()

        # Use transformed data sample for correct feature dimensions after discretization
        prepared_sample = train_data[0] if train_data else sample_data

        model, model_info = factory.create_model_with_info(
            name=model_name,
            hyperparameters=final_hyperparameters,
            task_type=task_type,
            sample_data=prepared_sample,
            target_selection_config=target_selection_config,
            num_classes_override=num_classes_override,  # CRITICAL: Pass num_classes for classification
        )
        logger.info(f"Created final model: {model.__class__.__name__} with best hyperparameters")

        # =================================================================
        # 7. EXTRACT OPTIMIZER/SCHEDULER/LOSS PARAMS FROM BEST_PARAMS
        # =================================================================
        optimizer_params = {}
        scheduler_params = {}
        loss_params = {}

        for key, value in self.best_params.items():
            if key.startswith("optimizer."):
                param_name = key.replace("optimizer.", "")
                optimizer_params[param_name] = value
            elif key.startswith("scheduler."):
                param_name = key.replace("scheduler.", "")
                scheduler_params[param_name] = value
            elif key.startswith("loss."):
                param_name = key.replace("loss.", "")
                loss_params[param_name] = value

        # Merge with training_config params (best_params take precedence)
        opt_config = training_config.get("optimizer", {}).get("params", {})
        sched_config = training_config.get("scheduler", {}).get("params", {})
        loss_config = training_config.get("loss", {}).get("params", {})

        optimizer_params = {**opt_config, **optimizer_params}
        scheduler_params = {**sched_config, **scheduler_params}
        loss_params = {**loss_config, **loss_params}

        logger.info(
            f"Applied HPO-optimized params: lr={optimizer_params.get('lr')}, "
            f"weight_decay={optimizer_params.get('weight_decay')}"
        )

        # =================================================================
        # 8. CREATE LOSS, OPTIMIZER, SCHEDULER USING REGISTRIES
        # =================================================================
        # PA-1e: acceleration first — optimize_model moves the model to its device, which must
        # precede optimizer construction (torch.optim docs). None when disabled → unchanged.
        from milia_pipeline.models.acceleration.config_builder import build_acceleration

        acceleration = build_acceleration(config_dict)
        train_model = acceleration.optimize_model(model) if acceleration is not None else model

        # Uses the refactored registries with automatic parameter filtering
        loss_fn = _create_loss_from_registry(task_type, loss_params)

        optimizer = _create_optimizer_from_registry(
            model.parameters(),
            optimizer_params,
            optimizer_name=training_config.get("optimizer", {}).get("name", "adam"),
        )

        # Only create scheduler if enabled in config
        scheduler = None
        if training_config.get("scheduler", {}).get("enabled", True):
            scheduler = _create_scheduler_from_registry(
                optimizer,
                scheduler_params,
                scheduler_name=training_config.get("scheduler", {}).get(
                    "name", "reduce_on_plateau"
                ),
            )

        logger.info(f"Loss: {loss_fn.__class__.__name__}")
        logger.info(f"Optimizer: {optimizer.__class__.__name__}")
        logger.info(f"Scheduler: {scheduler.__class__.__name__ if scheduler else 'None'}")

        # =================================================================
        # 9. DETERMINE FINAL EPOCHS
        # =================================================================
        if final_epochs is None:
            final_epochs = training_config.get(
                "final_training_epochs", training_config.get("epochs", 100)
            )
        logger.info(f"Final training epochs: {final_epochs}")

        # =================================================================
        # 10. CREATE TRAINER AND TRAIN
        # =================================================================
        trainer = Trainer(
            model=train_model,
            train_loader=train_loader,
            val_loader=val_loader,
            test_loader=test_loader,
            loss_fn=loss_fn,
            optimizer=optimizer,
            scheduler=scheduler,
            max_epochs=final_epochs,
            callbacks=callbacks,
            model_info=model_info,
            acceleration=acceleration,
        )

        logger.info(f"Starting final model training for {final_epochs} epochs...")
        results = trainer.fit()

        # C1 fix: trainer.fit() returns 'best_val_loss', not 'val_loss'
        logger.info(f"Final model val_loss: {results.get('best_val_loss', 'N/A')}")
        logger.info("✅ Final model training completed!")

        return model, trainer, results

    def resume_study(
        self,
        study_name: str,
        storage: str | BaseStorage,
        additional_trials: int = 0,
        *,
        model_name: str | None = None,
        dataset=None,
        base_hyperparameters: dict[str, Any] | None = None,
        trainer_kwargs: dict[str, Any] | None = None,
        callbacks: list | None = None,
        config_dict: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """
        Resume an existing study from storage.

        Loads an existing study and optionally continues optimization
        with additional trials.

        Args:
            study_name: Name of existing study
            storage: Storage URL (e.g., "sqlite:///optuna.db") or an Optuna storage built by
                ``backends.build_storage`` (P2-2a)
            additional_trials: Number of additional trials to run (0 = just load)
            model_name: Model to optimize; required when ``additional_trials > 0``
            dataset: Dataset for the objective; required when ``additional_trials > 0``
            base_hyperparameters: Fixed hyperparameters (as for :meth:`optimize`)
            trainer_kwargs: Additional Trainer kwargs (as for :meth:`optimize`)
            callbacks: Additional callbacks (as for :meth:`optimize`)
            config_dict: Config for target selection (as for :meth:`optimize`)

        Returns:
            Best parameters from the study

        Raises:
            StudyNotFoundError: If study not found in storage
            HPOError: If loading or optimization fails, ``additional_trials`` is negative, or
                ``additional_trials > 0`` without ``model_name``/``dataset``
        """
        if self.backend is None:
            raise HPOError(
                "Backend not initialized", details="Initialize HPOManager with enabled=True"
            )

        if additional_trials < 0:
            raise HPOError(f"additional_trials must be >= 0, got {additional_trials}")

        if additional_trials > 0:
            # P1-2a: continuing a study needs the same objective inputs as optimize(); a silent
            # load-only no-op would drop the requested trials.
            missing = [
                name
                for name, value in (("model_name", model_name), ("dataset", dataset))
                if value is None
            ]
            if missing:
                raise HPOError(
                    f"resume_study(additional_trials={additional_trials}) requires "
                    f"{', '.join(missing)} to build the objective"
                )

        logger.info(f"Resuming study '{study_name}' from {redact_url(storage)}")

        if additional_trials > 0:
            return self._run_optimization(
                model_name=model_name,
                dataset=dataset,
                base_hyperparameters=base_hyperparameters,
                trainer_kwargs=trainer_kwargs,
                callbacks=callbacks,
                config_dict=config_dict,
                study_name=study_name,
                storage=storage,
                load_if_exists=True,
                n_trials=additional_trials,
                must_exist=True,
            )

        try:
            # Load existing study (must exist: never create one on resume — F29)
            self.study = self.backend.create_study(
                study_name=study_name,
                storage=storage,
                load_if_exists=True,
                must_exist=True,
                **self._objective_study_kwargs(),
            )

            existing_trials = len(self.backend.get_all_trials(self.study))
            logger.info(f"Loaded study with {existing_trials} existing trials")

            # Get current best
            self.best_params = self.backend.get_best_params(self.study)

            return self.best_params

        except (StudyNotFoundError, HPOConfigurationError):
            # Already precise (missing study / direction or metric mismatch): do not re-wrap.
            raise
        except Exception as e:
            raise StudyNotFoundError(
                f"Failed to resume study: {e}",
                study_name=study_name,
                storage_url=storage,
            ) from e

    # =========================================================================
    # RESULTS SAVING (Phase 5 Refactor)
    # =========================================================================

    def save_results(
        self,
        output_dir: str | Path,
        best_params_filename: str = "best_params.json",
        statistics_filename: str = "study_statistics.json",
        trials_filename: str = "all_trials.json",
        pareto_front_filename: str = "pareto_front.json",
    ) -> dict[str, Path]:
        """
        Save HPO results to output directory.

        DYNAMIC: Saves all available study information
        PRODUCTION-READY: Comprehensive error handling, JSON serialization
        FUTURE-PROOF: Extensible via filenames, returns saved paths

        Args:
            output_dir: Directory to save results (created if doesn't exist)
            best_params_filename: Filename for best parameters (default: 'best_params.json')
            statistics_filename: Filename for study statistics (default: 'study_statistics.json')
            trials_filename: Filename for all trials (default: 'all_trials.json')

        Returns:
            Dict with paths to saved files:
            - 'best_params_path': Path to best_params.json
            - 'statistics_path': Path to study_statistics.json
            - 'trials_path': Path to all_trials.json

        Raises:
            HPOError: If no study available or saving fails

        Example:
            >>> best_params = manager.optimize(model_name="GCN", dataset=dataset)
            >>> saved_paths = manager.save_results(output_dir='./hpo_output')
            >>> print(f"Best params saved to: {saved_paths['best_params_path']}")
        """
        import json
        from pathlib import Path

        if self.study is None:
            raise HPOError(
                "No study available to save. Run optimize() first.",
                details="save_results() requires a completed optimization study",
            )

        # Ensure output directory exists
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        saved_paths = {}

        # Save best parameters
        best_params_path = output_path / best_params_filename
        try:
            with open(best_params_path, "w") as f:
                json.dump(self.best_params or {}, f, indent=2)
            saved_paths["best_params_path"] = best_params_path
            logger.info(f"Best parameters saved: {best_params_path}")
        except Exception as e:
            raise HPOError(
                f"Failed to save best parameters: {e}", details=f"Target path: {best_params_path}"
            ) from e

        # Save study statistics
        statistics_path = output_path / statistics_filename
        try:
            stats = self.get_study_statistics()
            with open(statistics_path, "w") as f:
                json.dump(stats, f, indent=2)
            saved_paths["statistics_path"] = statistics_path
            logger.info(f"Study statistics saved: {statistics_path}")
        except Exception as e:
            raise HPOError(
                f"Failed to save study statistics: {e}", details=f"Target path: {statistics_path}"
            ) from e

        # Save all trials
        trials_path = output_path / trials_filename
        try:
            all_trials = self.get_all_trials()
            with open(trials_path, "w") as f:
                json.dump(all_trials, f, indent=2)
            saved_paths["trials_path"] = trials_path
            logger.info(f"All trials saved: {trials_path}")
        except Exception as e:
            raise HPOError(
                f"Failed to save trials: {e}", details=f"Target path: {trials_path}"
            ) from e

        # Several objectives: the Pareto front, and which of its trials best_params come from
        if self.config.study.is_multi_objective:
            pareto_path = output_path / pareto_front_filename
            try:
                metrics = self.config.study.objective_metrics
                front = {
                    "objectives": [
                        {"metric": m, "direction": d}
                        for m, d in zip(
                            metrics, self.config.study.objective_directions, strict=True
                        )
                    ],
                    "selected_trial": self.backend.get_best_trial_number(self.study),
                    "selection": "Pareto-front trial best on the first objective, then the next, "
                    "then the lowest trial number",
                    "trials": [
                        {
                            "number": trial["number"],
                            "values": dict(zip(metrics, trial["values"], strict=True)),
                            "params": trial["params"],
                        }
                        for trial in self.backend.get_pareto_front(self.study)
                    ],
                }
                with open(pareto_path, "w") as f:
                    json.dump(front, f, indent=2)
                saved_paths["pareto_front_path"] = pareto_path
                logger.info(f"Pareto front saved: {pareto_path} ({len(front['trials'])} trials)")
            except Exception as e:
                raise HPOError(
                    f"Failed to save Pareto front: {e}", details=f"Target path: {pareto_path}"
                ) from e

        return saved_paths


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

# Run-level scalars of ``Trainer.fit()`` that can be objectives (per-epoch metrics live in
# ``results["train_metrics"]``)
# (``n_parameters`` is added by the HPO objective: the model's parameter count, P3-1)
_RUN_SCALAR_METRICS: tuple[str, ...] = ("training_time", "n_parameters")


def _trial_values(trial: dict[str, Any]) -> list[float] | None:
    """Objective values of a trial-info dict: ``values`` (one per objective), else ``[value]``."""
    values = trial.get("values")
    if values is not None:
        return list(values)
    return None if trial.get("value") is None else [trial["value"]]


def _count_parameters(model) -> int:
    """Number of parameters of ``model`` (all of them, trainable or not): the model-size objective."""
    return sum(parameter.numel() for parameter in model.parameters())


def _run_metric_value(results: dict[str, Any], metric: str) -> float:
    """Return the value of ``metric`` for one training run (a ``Trainer.fit()`` result).

    A per-epoch metric (``val_loss``, ``val_mae``, … in ``results["train_metrics"]``) is taken at the
    epoch the trainer keeps, ``results["best_epoch"]`` — the epoch with the lowest validation loss.
    Early stopping returns the parameters with the lowest validation error, "rather than the latest
    parameters" (Goodfellow et al., *Deep Learning*, §7.8), so every metric describes that one model
    state; for ``val_loss`` the value equals ``best_val_loss``. ``training_time`` is the run's wall time;
    ``n_parameters`` the model's parameter count (set by the HPO objective).

    A metric the run did not produce raises: the previous fallback to ``best_val_loss`` optimized the
    validation loss whatever metric was configured.

    Raises:
        HPOError: The metric is not produced, or has no value at the kept epoch
    """
    history = results.get("train_metrics") or {}
    if metric in history:
        values = history[metric]
        best_epoch = results.get("best_epoch")
        if best_epoch is None or not 0 <= best_epoch < len(values):
            raise HPOError(
                f"Metric '{metric}' has no value at the kept epoch",
                details=f"best_epoch={best_epoch}, epochs recorded for '{metric}': {len(values)}",
            )
        return float(values[best_epoch])
    if metric in _RUN_SCALAR_METRICS and results.get(metric) is not None:
        return float(results[metric])
    available = sorted(history) + [m for m in _RUN_SCALAR_METRICS if results.get(m) is not None]
    raise HPOError(
        f"Metric '{metric}' is not produced by training",
        details=f"Available metrics: {', '.join(available) or 'none'}",
    )


def _flatten_params(params: dict[str, Any]) -> dict[str, Any]:
    """
    Flatten nested parameter dict.

    Converts category-prefixed parameters (e.g., "hyperparameters.hidden_channels")
    to flat keys (e.g., "hidden_channels").

    Args:
        params: Dict with potentially prefixed parameter names

    Returns:
        Flattened dict with simple parameter names

    Examples:
        >>> params = {"model.hidden_channels": 128, "optimizer.lr": 0.001}
        >>> _flatten_params(params)
        {'hidden_channels': 128, 'lr': 0.001}
    """
    flat = {}
    for key, value in params.items():
        # Remove category prefix if present
        flat_key = key.split(".")[-1] if "." in key else key
        flat[flat_key] = value
    return flat


def _extract_param_categories(
    params: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    """
    Separate parameters into categories for different components.

    Identifies parameters that belong to optimizer, scheduler, loss function,
    or training configuration based on known parameter names.

    Args:
        params: Flat dict of all hyperparameters

    Returns:
        Tuple of (model_params, optimizer_params, scheduler_params, loss_params, training_params)

    Examples:
        >>> params = {'hidden_channels': 128, 'lr': 0.001, 'factor': 0.5, 'batch_size': 32}
        >>> model, opt, sched, loss, train = _extract_param_categories(params)
        >>> model
        {'hidden_channels': 128}
        >>> opt
        {'lr': 0.001}
        >>> sched
        {'factor': 0.5}
        >>> train
        {'batch_size': 32}
    """
    # Known parameter names for each category
    optimizer_keys = {
        "lr",
        "learning_rate",
        "weight_decay",
        "momentum",
        "betas",
        "eps",
        "amsgrad",
        "nesterov",
    }
    scheduler_keys = {
        "factor",
        "patience",
        "step_size",
        "gamma",
        "T_max",
        "eta_min",
        "cooldown",
        "min_lr",
        "T_0",
        "T_mult",
    }
    loss_keys = {
        "alpha",
        "gamma",
        "reduction",
        "weight",
        "label_smoothing",
        "pos_weight",
        "ignore_index",
    }
    training_keys = {
        "batch_size",
        "epochs",
        "max_epochs",
        "num_epochs",
        "gradient_clip_val",
        "accumulate_grad_batches",
        "log_every_n_steps",
        "shuffle",
    }

    model_params = {}
    optimizer_params = {}
    scheduler_params = {}
    loss_params = {}
    training_params = {}

    for key, value in params.items():
        if key in optimizer_keys:
            optimizer_params[key] = value
        elif key in scheduler_keys:
            scheduler_params[key] = value
        elif key in loss_keys:
            loss_params[key] = value
        elif key in training_keys:
            training_params[key] = value
        else:
            model_params[key] = value

    return model_params, optimizer_params, scheduler_params, loss_params, training_params


def _run_cross_validation(
    model_name: str,
    dataset,
    model_params: dict[str, Any],
    training_config: dict[str, Any],
    trainer_kwargs: dict[str, Any],
    callbacks: list,
    n_folds: int,
    metric: str,
    aggregation: str,
    factory,
    task_type: str,
    discretize_config: dict[str, Any] | None = None,
    target_selection_config: TargetSelectionConfig | None = None,
    *,
    data_split: dict[str, Any] | None = None,
    folds: list | None = None,
    trial: Any | None = None,
    models_config: dict[str, Any] | None = None,
    metrics: Sequence[str] | None = None,
    instance_pruning: bool = False,
) -> float | tuple[float, ...]:
    """
    Run k-fold cross-validation for a trial.

    The folds are ``data_splitting.cross_validation_folds``: the configured split's
    development part (train + validation), folded as ``data_split.method`` says (random,
    scaffold groups, stratified, forward in time), so the test part never informs which trial
    wins. Each fold trains a fresh model.

    P1-7 (F20): with ``trial`` given, each fold's score is reported at ``step=fold_idx`` and a pruning
    decision is taken between folds (``optuna.TrialPruned`` stops the remaining folds). Folds are
    deterministic (``data_split.random_seed``), so step k compares fold k across trials. Callers must not pass an
    epoch-level pruning callback in ``callbacks``: every fold would reuse the same epoch steps.

    P3-2b: with ``instance_pruning`` (``WilcoxonPruner``) the folds are the pruner's instances, as its
    Optuna documentation prescribes: they are evaluated in an order shuffled per trial (seeded by the
    trial number; the step stays the fold index, so fold k is still paired with fold k of the best
    trial), and a prune decision ends the folds and returns the aggregate of the evaluated ones
    instead of raising ``optuna.TrialPruned``, so the sampler learns from the trial. The number of
    evaluated folds is stored as the trial's ``cv_folds_evaluated`` user attribute.

    Args:
        model_name: Model name for factory
        dataset: Dataset to split
        model_params: Model hyperparameters
        training_config: The trial's ``models.training`` section (the run's, with the trial's
            parameters applied by category): each fold builds its loss, optimizer, scheduler,
            target scaling and sample weighting from it as standard training does
        trainer_kwargs: Additional trainer configuration
        callbacks: Additional callbacks for every fold's Trainer (no epoch-level pruning callback)
        n_folds: Number of cross-validation folds
        metric: Metric name to aggregate
        aggregation: Aggregation method ("mean", "median", "min", "max")
        factory: ModelFactory instance
        task_type: Task type string
        discretize_config: Optional config for DiscretizeTargets transform
        target_selection_config: Optional target selection config for node/edge tasks
        folds: The study's folds, computed once before the first trial (``_study_partition``);
            None computes them from ``data_split``
        trial: HPO trial for fold-level reporting and pruning (None: plain CV, no reporting); it
            reports ``metric``
        metrics: Several metrics, each aggregated over the folds (P3-1); then a tuple is returned in
            this order. None = ``metric`` only
        instance_pruning: Folds are pruner instances (``WilcoxonPruner``, P3-2b; only with ``trial``)

    Returns:
        Aggregated metric value across all folds, or one per entry of ``metrics``

    Raises:
        HPOError: If no valid fold metrics obtained
        optuna.TrialPruned: If the pruner stops the trial after a fold (only with ``trial``, without
            ``instance_pruning``)
        ImportError: If DataSplitter or Trainer not available
    """
    if DataSplitter is None:
        raise HPOError(
            "DataSplitter not available for cross-validation",
            details="Cannot run CV without data_splitting module",
        )

    if Trainer is None:
        raise HPOError(
            "Trainer not available for cross-validation",
            details="Cannot run CV without Trainer class",
        )

    # The study's folds (_study_partition), else computed here (a library call)
    if folds is None:
        try:
            folds = cross_validation_folds(dataset, data_split, n_folds, task_type)
        except DataError as error:
            raise HPOError(f"Cross-validation folds: {error}") from error

    fold_metrics = []
    requested_metrics: tuple[str, ...] = tuple(metrics) if metrics is not None else ()
    fold_values: dict[str, list[float]] = {name: [] for name in requested_metrics}

    fold_order = list(enumerate(folds))
    if instance_pruning and trial is not None:
        random.Random(trial.number).shuffle(fold_order)

    for fold_idx, (train_subset, val_subset) in fold_order:
        logger.debug(f"  Cross-validation fold {fold_idx + 1}/{n_folds}")

        # Apply task-specific data preparation for this fold (including discretization)
        train_subset, val_subset, num_classes_override = _prepare_data_for_task_hpo(
            train_subset, val_subset, task_type, discretize_config, target_selection_config
        )

        # Create fresh model for each fold with metadata; the target selection is the model's, as
        # in standard training and the single-split trial (the trainer selects the targets from
        # model_info; graph-level data keeps every target column)
        model, model_info = factory.create_model_with_info(
            name=model_name,
            hyperparameters=model_params,
            task_type=task_type,
            sample_data=train_subset[0] if hasattr(train_subset, "__getitem__") else None,
            target_selection_config=target_selection_config,
            num_classes_override=num_classes_override,  # Pass num_classes for classification
        )

        # Get batch_size from trainer_kwargs or default
        max_epochs, batch_size = _epochs_and_batch(training_config, trainer_kwargs)

        # Create DataLoaders from fold subsets (PA-2: shared factory)
        from milia_pipeline.models.training.loaders import loader_options_from_config, make_loader

        loader_options = loader_options_from_config(models_config)
        train_loader = make_loader(
            train_subset, batch_size=batch_size, shuffle=True, options=loader_options
        )
        val_loader = make_loader(
            val_subset, batch_size=batch_size, shuffle=False, options=loader_options
        )
        # -------

        # PA-1e: a fresh manager per fold (each fold is its own training run; None = unchanged)
        from milia_pipeline.models.acceleration.config_builder import build_acceleration

        acceleration = build_acceleration(models_config)
        train_model = acceleration.optimize_model(model) if acceleration is not None else model

        # The fold's training components, built as standard training builds them
        optimizer = build_optimizer(model, training_config)
        scheduler = build_scheduler(optimizer, training_config)
        loss_fn = build_loss(training_config, task_type)
        sample_weighting = resolve_sample_weighting(
            training_config,
            loss_fn=loss_fn,
            task_type=task_type,
            out_channels=(model_info or {}).get("out_channels"),
            dataset_type=_configured_dataset_type(),
            sample_graph=train_subset[0] if len(train_subset) else None,
        )

        # Get max_epochs from trainer_kwargs

        # Create trainer with all required components
        trainer = Trainer(
            model=train_model,
            train_loader=train_loader,
            val_loader=val_loader,
            optimizer=optimizer,
            scheduler=scheduler,
            loss_fn=loss_fn,
            max_epochs=max_epochs,
            callbacks=callbacks.copy(),
            model_info=model_info,
            acceleration=acceleration,
            # Fit on this fold's training part when fit() starts (scikit-learn: transforms are
            # learnt from the training data only)
            target_scaling=training_target_scaling(training_config),
            sample_weighting=sample_weighting,
        )

        # Train model
        results = trainer.fit()
        # -------

        # Metrics at the epoch the trainer keeps (F53); a fold without one fails the trial
        results["n_parameters"] = _count_parameters(model)
        fold_value = _run_metric_value(results, metric)
        fold_metrics.append(fold_value)
        for name in requested_metrics:
            fold_values[name].append(_run_metric_value(results, name))
        logger.debug(f"    Fold {fold_idx + 1} {metric}: {fold_value:.6f}")

        # P1-7 (F20): fold-level reporting; prune between folds, never mid-fold
        if trial is not None:
            trial.report(fold_value, step=fold_idx)
            if trial.should_prune():
                if instance_pruning:
                    logger.info(
                        f"Trial {trial.number} stopped by the Wilcoxon pruner after "
                        f"{len(fold_metrics)}/{n_folds} CV folds; its value is the {aggregation} "
                        f"of these folds"
                    )
                    break
                import optuna

                raise optuna.TrialPruned(
                    f"Trial pruned after CV fold {fold_idx + 1}/{n_folds} with {metric}={fold_value}"
                )

    if instance_pruning and trial is not None:
        trial.set_user_attr("cv_folds_evaluated", len(fold_metrics))

    # Aggregate fold metrics
    if not fold_metrics:
        raise HPOError(
            f"No valid fold metrics obtained for '{metric}'",
            details=f"All {n_folds} folds failed to produce the metric",
        )

    if metrics is not None:
        return tuple(_aggregate(fold_values[name], aggregation) for name in metrics)
    result = _aggregate(fold_metrics, aggregation)
    logger.debug(f"  CV {aggregation} {metric}: {result:.6f}")
    return result


def _aggregate(values: list[float], aggregation: str) -> float:
    """Aggregate fold values: ``mean`` (also any unknown name, as before), ``median``, ``min``, ``max``."""
    from statistics import mean, median

    if aggregation == "median":
        return median(values)
    if aggregation == "min":
        return min(values)
    if aggregation == "max":
        return max(values)
    return mean(values)


# =============================================================================
# CONVENIENCE FUNCTIONS
# =============================================================================


def is_hpo_enabled(config: HPOConfig | None = None) -> bool:
    """
    Check if HPO is enabled in configuration.

    Utility function to quickly check HPO status without
    creating an HPOManager instance.

    Args:
        config: HPOConfig instance to check (None returns False)

    Returns:
        True if HPO is enabled, False otherwise

    Examples:
        >>> config = HPOConfig(enabled=True)
        >>> is_hpo_enabled(config)
        True

        >>> is_hpo_enabled(None)
        False
    """
    if config is None:
        return False
    return config.enabled


def get_best_params(manager: HPOManager) -> dict[str, Any]:
    """
    Get best parameters from completed HPO.

    Convenience function to extract best parameters from
    a completed HPOManager optimization.

    Args:
        manager: HPOManager instance after optimize()

    Returns:
        Dict of best hyperparameters

    Raises:
        HPOError: If no optimization completed yet

    Examples:
        >>> manager.optimize(model_name="GCN", dataset=dataset)
        >>> best = get_best_params(manager)
        >>> print(best)
        {'hidden_channels': 128, 'lr': 0.001}
    """
    if manager.best_params is None:
        raise HPOError(
            "No optimization completed yet", details="Run optimize() before getting best parameters"
        )
    return manager.best_params


def create_hpo_manager(
    enabled: bool = True, n_trials: int = 100, backend: str = "optuna", **kwargs
) -> HPOManager:
    """
    Convenience function to create HPOManager.

    Creates an HPOManager with common default settings,
    allowing quick setup for typical use cases.

    Args:
        enabled: Enable HPO (default: True)
        n_trials: Number of trials to run (default: 100)
        backend: HPO backend to use (default: "optuna")
        **kwargs: Additional HPOConfig parameters

    Returns:
        HPOManager instance ready for optimization

    Examples:
        >>> # Quick setup with defaults
        >>> manager = create_hpo_manager()

        >>> # Custom configuration
        >>> manager = create_hpo_manager(
        ...     n_trials=200,
        ...     timeout=3600,
        ...     cv_folds=5
        ... )
    """
    config = HPOConfig(enabled=enabled, n_trials=n_trials, backend=backend, **kwargs)
    return HPOManager(config)


# =============================================================================
# MODULE EXPORTS
# =============================================================================

__all__ = [
    # Main class
    "HPOManager",
    # Convenience functions
    "is_hpo_enabled",
    "get_best_params",
    "create_hpo_manager",
    "infer_task_type",
    # Helper functions (for advanced use)
    "_flatten_params",
    "_extract_param_categories",
    "_run_cross_validation",
]
