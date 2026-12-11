"""
Trainer Module

Main training engine with comprehensive features:
- Training/validation/test loops
- Callback system integration
- Metric tracking and logging
- Checkpoint management with v2.0 format (Phase 1 Enhancement)
- Early stopping support
- Learning rate scheduling
- HPO (Hyperparameter Optimization) callback integration

Phase 1 Enhancement (v1.2.0):
- Enhanced checkpoint format with hyper_parameters for model recreation
- Data compatibility info (data_info) for inference validation
- Version info for checkpoint format versioning
- Backward compatible with v1.0 checkpoints

Author: milia Team
Version: 1.1.0
"""

from __future__ import annotations

import contextlib
import copy
import inspect
import logging
import re
from collections import defaultdict
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torch_geometric.data import Batch, Data

from milia_pipeline.exceptions import CheckpointError, TrainingError
from milia_pipeline.models._batch_input import consumes_batch
from milia_pipeline.models.capabilities import (
    CLASSIFICATION_TASKS,
    REGRESSION_TASKS,
    output_level,
)
from milia_pipeline.models.checkpoint_io import load_checkpoint_file, record_in_checkpoint
from milia_pipeline.models.edge_rows import molecule_pair_rows, scored_pairs
from milia_pipeline.models.post_training.applicability_domain import (
    ApplicabilityDomainSettings,
    calibrate_domain,
    derive_sampling_seed,
    domain_summary,
    fit_domain,
    reference_indices,
    score_domain,
    unavailable_record,
)
from milia_pipeline.models.post_training.conformal import (
    DEFAULT_ALPHA,
    conformal_quantiles,
    member_spread,
    recording_members,
)
from milia_pipeline.models.representation import (
    RepresentationUnavailableError,
    molecule_blocks,
    recording_representation,
)
from milia_pipeline.models.training.sample_weighting import SampleWeighting
from milia_pipeline.models.training.target_scaling import (
    TARGET_SCALING_METHODS,
    fit_target_scaler,
    scale_targets,
    unscale_outputs,
    unscale_spread,
)

from .loaders import LoaderOptions, make_loader
from .module_utils import unwrap_compiled


def _target_errors(
    predicted: torch.Tensor, actual: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """MAE and RMSE of each target (the last dimension) over all rows, NaN targets skipped."""
    error = (predicted - actual).reshape(-1, predicted.size(-1))
    return error.abs().nanmean(dim=0), error.pow(2).nanmean(dim=0).sqrt()


class _DeviceLossSum:
    """Sum of per-batch losses kept on the device; one host read per epoch (PA-3).

    ``loss.item()`` per batch forces a device→host synchronization on every step. The running sum
    is instead accumulated on the loss's device and read once. It uses float64 — the precision of
    the Python floats it replaces, so epoch means are bit-identical — except on MPS, which has no
    float64 support (float32 is used there). Losses are detached so no graph is retained.
    """

    @staticmethod
    def accumulator_dtype(device: torch.device | str) -> torch.dtype:
        """float64 (the precision of Python floats) unless the device lacks it (MPS → float32)."""
        return torch.float32 if torch.device(device).type == "mps" else torch.float64

    def __init__(self, device: torch.device | str) -> None:
        self._sum = torch.zeros(
            (), dtype=self.accumulator_dtype(device), device=torch.device(device)
        )
        self.count = 0

    def add(self, loss: torch.Tensor, scale: int | float = 1) -> None:
        self._sum += loss.detach().to(self._sum.dtype) * scale
        self.count += 1

    def mean(self, empty: float) -> float:
        """Mean over added batches (one host sync), or ``empty`` when nothing was added."""
        return self._sum.item() / self.count if self.count else empty


if TYPE_CHECKING:
    # Type-only: a runtime import of models.acceleration here would be circular.
    # The Trainer only calls the passed object's methods.
    from milia_pipeline.models.acceleration import AccelerationManager

    from .callbacks import Callback


logger = logging.getLogger(__name__)


# =============================================================================
# HPO CONTROL-FLOW SIGNAL (P1-0 / F17)
# =============================================================================
# `optuna.TrialPruned` is a control-flow signal raised by the pruning callback, not
# a training failure. It must leave `Trainer.fit()` unwrapped so Optuna records the
# trial as PRUNED (TPE learns only from COMPLETE and PRUNED trials; MaxTrialsCallback
# counts only those states). Optuna is imported lazily: the Trainer must keep working
# where Optuna is not installed.
# =============================================================================


def _is_trial_pruned(exc: BaseException) -> bool:
    """Return True if ``exc`` is ``optuna.TrialPruned``; False if Optuna is unavailable."""
    try:
        import optuna
    except ImportError:
        return False
    return isinstance(exc, optuna.TrialPruned)


# =============================================================================
# TRAINER CLASS
# =============================================================================


class Trainer:
    """
    Main training engine for graph neural network models.

    Features:
    - Flexible training/validation/test loops
    - Callback system for extensibility
    - Comprehensive metric tracking
    - Automatic checkpoint saving
    - Progress logging
    - Early stopping support
    - Learning rate scheduling
    - Device management
    - HPO callback integration for hyperparameter optimization

    Usage:
        >>> trainer = Trainer(
        ...     model=model,
        ...     train_loader=train_loader,
        ...     val_loader=val_loader,
        ...     loss_fn=nn.MSELoss(),
        ...     optimizer=torch.optim.Adam(model.parameters(), lr=0.001),
        ...     device=torch.device("cuda"),
        ...     max_epochs=100
        ... )
        >>> results = trainer.fit()

    HPO Usage:
        >>> from milia_pipeline.models.hpo.callbacks import OptunaPruningCallback
        >>> hpo_callback = OptunaPruningCallback(trial=optuna_trial, monitor="val_loss")
        >>> trainer = Trainer(
        ...     model=model,
        ...     train_loader=train_loader,
        ...     val_loader=val_loader,
        ...     hpo_callback=hpo_callback,
        ...     ...
        ... )
    """

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader | None = None,
        test_loader: DataLoader | None = None,
        loss_fn: nn.Module | None = None,
        optimizer: torch.optim.Optimizer | None = None,
        scheduler: Any | None = None,
        device: torch.device | None = None,
        callbacks: list[Callback] | None = None,
        max_epochs: int = 100,
        log_every_n_steps: int = 50,
        checkpoint_dir: Path | None = None,
        gradient_clip_val: float | None = None,
        accumulate_grad_batches: int = 1,
        hpo_callback: Callback | None = None,
        model_info: dict[str, Any] | None = None,
        # NEW: Metrics for evaluation
        metrics: dict[str, nn.Module] | None = None,
        acceleration: AccelerationManager | None = None,
        run_info: dict[str, Any] | None = None,
        calibration_alpha: float | None = DEFAULT_ALPHA,
        target_scaling: str | None = None,
        record_input_reference: bool = False,
        sample_weighting: SampleWeighting | None = None,
        applicability_domain: ApplicabilityDomainSettings | None = None,
    ):
        """
        Initialize trainer.

        Args:
            model: PyTorch model to train
            train_loader: Training data loader
            val_loader: Validation data loader (optional)
            test_loader: Test data loader (optional)
            loss_fn: Loss function
            optimizer: Optimizer instance
            scheduler: Learning rate scheduler (optional)
            device: Device to train on (default: auto-detect)
            callbacks: List of callback objects (optional)
            max_epochs: Maximum number of training epochs
            log_every_n_steps: Log frequency
            checkpoint_dir: Directory for saving checkpoints (optional)
            gradient_clip_val: Gradient clipping value (optional)
            accumulate_grad_batches: Number of batches to accumulate gradients
            hpo_callback: HPO-specific callback for hyperparameter optimization (optional).
                         When provided by HPOManager, enables trial pruning and metric
                         reporting during optimization. This callback is automatically
                         appended to the callbacks list.
            model_info: Model metadata dictionary (optional). When provided, contains
                       model capability information used for intelligent forward pass:
                       - uses_edge_features: Whether model is configured to use edge features
                       - requires_edge_features: Whether model requires edge features
                       - detected_edge_params: Edge dimension parameters found in schema
                       If not provided, Trainer will try forward without edge_attr first.
            metrics: Dictionary mapping metric names to metric modules (optional).
                    When provided via MetricsRegistry.get_metrics_for_task(), enables
                    automatic computation of evaluation metrics (MSE, MAE, R2, etc.)
                    during validation and test. Metrics are moved to device automatically.
            acceleration: AccelerationManager (optional, PA-1b). When provided, each training
                    step runs forward + loss inside ``acceleration.autocast()`` and uses its
                    GradScaler when one exists (fp16 on CUDA; unscaled before clipping, stepped
                    once per accumulation boundary). Validation and test stay in fp32 so the
                    HPO objective and metrics are comparable across trials. If ``device`` is not
                    given, the manager's device is used; a different device type is an error.
                    ``None`` (default) leaves training exactly as before.
            calibration_alpha: Miscoverage level of the split conformal intervals fitted on the
                    validation set after training and stored in the best checkpoint as
                    ``calibration`` (regression only; ``None``: no calibration).
            target_scaling: ``"standard"``: regression targets are standardized with the mean and
                    std of the training split (``training/target_scaling.py``) for the loss and
                    ``val_loss``; the other validation metrics, test, calibration and prediction
                    are in the targets' units. The scaler is stored in every checkpoint as
                    ``target_scaler``. ``None``: none.
            record_input_reference: Record a reference of the training inputs (histograms of each
                    node-feature column and of atoms per molecule, ``deployment/drift.py``) when
                    ``fit()`` starts; stored in every checkpoint as ``input_reference`` and compared
                    with served requests.
            run_info: What the run records about itself (``collect_run_info`` in
                    ``training/run_info.py``); written to every checkpoint as ``run_info``.
            sample_weighting: Per-molecule weights 1/(σ² + τ²) of the training loss
                    (``training/sample_weighting.py``, resolved and scope-checked by
                    ``resolve_sample_weighting``); ``val_loss`` and the metrics stay unweighted.
                    ``None`` (default): unweighted.
            applicability_domain: The validated ``models.evaluation.applicability_domain``
                    section. When enabled, after the test step and conformal calibration the best
                    checkpoint's latent-space domain is fitted on a sample of the training split,
                    calibrated on the validation set, scored on the test set (metrics inside and
                    outside the domain) and stored in the best checkpoint as
                    ``applicability_domain`` (``post_training/applicability_domain.py``). ``None``
                    (default, and HPO trials): none.
        """
        self.model = model
        self.applicability_domain = applicability_domain
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        self.loss_fn = loss_fn or nn.MSELoss()
        self.optimizer = optimizer
        self.scheduler = scheduler
        # P1-0b: own a copy so registering the HPO callback never mutates the caller's list
        self.callbacks = list(callbacks) if callbacks else []
        self.max_epochs = max_epochs
        self.log_every_n_steps = log_every_n_steps
        self.checkpoint_dir = Path(checkpoint_dir) if checkpoint_dir else None
        self.gradient_clip_val = gradient_clip_val
        self.accumulate_grad_batches = accumulate_grad_batches

        # NEW: Store metrics for evaluation
        # DYNAMIC: Accepts any dict of metric modules
        # PRODUCTION-READY: Handles None gracefully
        # FUTURE-PROOF: Metrics moved to device with model
        self.metrics = metrics or {}

        # Store HPO callback reference (set by HPOManager)
        self.hpo_callback = hpo_callback

        # What the run records about itself in every checkpoint (training/run_info.py)
        self.run_info = run_info
        # Weights of the training loss (None: unweighted); never of val_loss or the metrics
        self.sample_weighting = sample_weighting
        # Miscoverage level of the conformal intervals fitted after training (None: no calibration)
        self.calibration_alpha = calibration_alpha
        if target_scaling is not None and target_scaling not in TARGET_SCALING_METHODS:
            raise ValueError(
                f"target_scaling must be one of {TARGET_SCALING_METHODS} or None, "
                f"got {target_scaling!r}"
            )
        self.target_scaling = target_scaling
        # Fit on the training split when fit() starts (regression); restored by load_checkpoint
        self.target_scaler: dict[str, Any] | None = None
        self.record_input_reference = record_input_reference
        self.input_reference: dict[str, Any] | None = None

        # Store model metadata for intelligent forward pass
        self.model_info = model_info or {}
        self._uses_edge_features = self.model_info.get("uses_edge_features", None)

        # Store task type for intelligent target handling (Phase 2: edge-level tasks)
        self._task_type = self.model_info.get("task_type", None)

        # Store classification flag for target reshape logic
        # Classification tasks don't need reshape - target is [batch] of class indices
        self._is_classification_task = self.model_info.get("is_classification", False)

        # Store out_channels for dynamic target reshaping (graph-level multi-target tasks)
        # When PyG batches graphs with multi-target y, it flattens [batch, targets] to [batch*targets]
        # This value is used in _get_target() to reshape back to [batch, targets]
        self._out_channels = self.model_info.get("out_channels", 1)

        # ====================================================================
        # TARGET SELECTION INITIALIZATION
        # ====================================================================
        # DYNAMIC: Works with any selection from model_info
        # PRODUCTION-READY: Handles None gracefully
        # FUTURE-PROOF: Selection info propagated via model_info
        # ====================================================================
        self._target_selection = self.model_info.get("target_selection", None)
        self._target_indices = None
        self._original_out_channels = self.model_info.get("original_out_channels", None)

        if self._target_selection is not None:
            self._target_indices = self._target_selection.get("resolved_indices", None)
            logger.info(
                f"Trainer initialized with target selection: "
                f"indices={self._target_indices}, "
                f"names={self._target_selection.get('resolved_names', 'N/A')}, "
                f"out_channels={self._out_channels}"
            )

        # If HPO callback provided, add to callbacks list exactly once (P1-0b: callers such as
        # HPOManager may also pass it inside `callbacks`; a double registration would run
        # on_epoch_end/should_prune twice per epoch). Identity, not equality, decides membership.
        if self.hpo_callback is not None:
            if not any(cb is self.hpo_callback for cb in self.callbacks):
                self.callbacks.append(self.hpo_callback)
            logger.debug(f"HPO callback registered: {self.hpo_callback.__class__.__name__}")

        # PA-1b: an AccelerationManager owns the device its autocast targets, so it decides the
        # device when none is given, and a conflicting explicit device fails fast (autocast keyed
        # on another device type would silently not apply).
        self.acceleration = acceleration
        self._grad_scaler = None
        if acceleration is not None:
            accel_device = acceleration.get_device()
            if device is None:
                device = accel_device
            elif torch.device(device).type != accel_device.type:
                raise TrainingError(
                    f"Trainer device '{device}' conflicts with the acceleration device "
                    f"'{accel_device}'; pass one device (or omit `device`)."
                )
            self._grad_scaler = acceleration.get_grad_scaler()

        # Auto-detect device
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = device

        # Move model to device
        self.model = self.model.to(self.device)
        logger.info(f"Model moved to device: {self.device}")

        # NEW: Move metrics to device
        for name, metric in self.metrics.items():
            if hasattr(metric, "to"):
                self.metrics[name] = metric.to(self.device)
        if self.metrics:
            logger.info(f"Metrics moved to device: {list(self.metrics.keys())}")

        # Training state
        self.current_epoch = 0
        self.global_step = 0
        self.best_val_loss = float("inf")
        self.metrics_history = defaultdict(list)
        self.training_time = 0.0

        # Validate configuration
        self._validate_configuration()

        # Initialize callbacks
        for callback in self.callbacks:
            callback.set_trainer(self)

        # Create checkpoint directory if specified
        if self.checkpoint_dir:
            self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
            logger.info(f"Checkpoint directory: {self.checkpoint_dir}")

        logger.info(
            f"Trainer initialized - "
            f"Epochs: {self.max_epochs}, Device: {self.device}, "
            f"Callbacks: {len(self.callbacks)}"
            f"{', HPO: enabled' if self.hpo_callback else ''}"
        )

    def _validate_configuration(self):
        """Validate trainer configuration."""
        if self.optimizer is None:
            raise TrainingError(
                "Optimizer is required for training. Please provide optimizer argument."
            )

        if self.train_loader is None:
            raise TrainingError("Training data loader is required.")

        if self.accumulate_grad_batches < 1:
            raise TrainingError(
                f"accumulate_grad_batches must be >= 1, got {self.accumulate_grad_batches}"
            )

    def fit(self, test: bool = True) -> dict[str, Any]:
        """
        Main training loop.

        Executes the complete training process:
        1. Calls on_train_begin callbacks
        2. Loops through epochs
        3. Trains for one epoch
        4. Validates (if validation loader provided)
        5. Updates learning rate scheduler
        6. Calls on_epoch_end callbacks
        7. Checks for early stopping
        8. Calls on_train_end callbacks
        9. Evaluates on test set (if ``test`` and a test loader is provided)

        The test set is scored with the best checkpoint's weights when a checkpoint callback saved
        one (:attr:`best_checkpoint_path`, as Lightning's ``trainer.test()`` does after ``fit``),
        otherwise with the final weights. The final weights are back in the model afterwards, and
        the test metrics are also stored in the best checkpoint as ``test_metrics``.

        Args:
            test: Evaluate on the test set after training.

        Returns:
            Dictionary containing:
                - 'train_metrics': Training metrics history
                - 'val_metrics': Validation metrics (if val_loader provided)
                - 'test_metrics': Test metrics (if tested)
                - 'tested_checkpoint': Path of the checkpoint whose weights were tested, or
                  ``None`` (final weights, or not tested)
                - 'training_time': Total training time in seconds
                - 'best_epoch': Epoch with best validation loss

        Raises:
            TrainingError: If training fails

        Example:
            >>> results = trainer.fit()
            >>> print(f"Best val loss: {min(results['train_metrics']['val_loss'])}")
        """
        logger.info("=" * 70)
        logger.info("Starting training")
        logger.info("=" * 70)

        start_time = datetime.now()

        try:
            if (
                self.target_scaling is not None
                and self.is_regression
                and self.target_scaler is None
            ):
                self.target_scaler = self._fit_target_scaler()
            if self.record_input_reference and self.input_reference is None:
                from milia_pipeline.models.deployment.drift import build_input_reference

                self.input_reference = build_input_reference(self.train_loader)

            self._on_train_begin()

            for epoch in range(self.max_epochs):
                self.current_epoch = epoch

                epoch_start = datetime.now()

                # Training epoch
                train_metrics = self._train_epoch()

                # Validation epoch
                val_metrics = {}
                if self.val_loader is not None:
                    val_metrics = self._validate_epoch()

                # Combine metrics
                epoch_metrics = {**train_metrics, **val_metrics}

                # Track best validation loss
                if "val_loss" in val_metrics:
                    if val_metrics["val_loss"] < self.best_val_loss:
                        self.best_val_loss = val_metrics["val_loss"]
                        epoch_metrics["is_best"] = True
                    else:
                        epoch_metrics["is_best"] = False

                # Update metrics history
                for key, value in epoch_metrics.items():
                    if key != "is_best":
                        self.metrics_history[key].append(value)

                # Update learning rate
                if self.scheduler is not None:
                    self._update_scheduler(val_metrics, train_metrics)

                # Epoch time
                epoch_time = (datetime.now() - epoch_start).total_seconds()
                epoch_metrics["epoch_time"] = epoch_time

                # Log epoch summary
                self._log_epoch_summary(epoch, epoch_metrics)

                # Callbacks
                self._on_epoch_end(epoch_metrics)

                # Check early stopping
                if self._should_stop():
                    logger.info(f"Early stopping triggered at epoch {epoch}")
                    break

            self._on_train_end()

            # Calculate total training time
            self.training_time = (datetime.now() - start_time).total_seconds()

            # Test evaluation: the best checkpoint's weights when one was saved
            test_metrics = {}
            tested_checkpoint = None
            if test and self.test_loader is not None:
                tested_checkpoint = self.best_checkpoint_path
                if tested_checkpoint is None:
                    logger.info(
                        "Evaluating on test set with the final weights (no best checkpoint)"
                    )
                else:
                    logger.info(
                        f"Evaluating on test set with the best checkpoint {tested_checkpoint}"
                    )
                test_metrics = self.test(ckpt_path=tested_checkpoint)
                if tested_checkpoint is not None:
                    self._record_test_metrics(tested_checkpoint, test_metrics)

            # Conformal calibration of the best checkpoint on the validation set (regression)
            calibration = None
            best = self.best_checkpoint_path
            if (
                self.calibration_alpha is not None
                and best is not None
                and self.val_loader is not None
                and self.is_regression
            ):
                calibration = self.calibrate(ckpt_path=best, alpha=self.calibration_alpha)
                self._record_in_checkpoint(best, "calibration", calibration)
                logger.info(
                    f"Conformal calibration ({calibration['method']}, alpha "
                    f"{calibration['alpha']}, n {calibration['n']}) stored in {best}"
                )

            # Applicability domain of the best checkpoint (latent k-NN, conformal p-values)
            applicability_domain = None
            if self.applicability_domain is not None and self.applicability_domain.enabled:
                if best is None:
                    logger.warning(
                        "Applicability domain not recorded: no best checkpoint was saved"
                    )
                else:
                    record = self._fit_applicability_domain(
                        best, tested=tested_checkpoint is not None
                    )
                    self._record_in_checkpoint(best, "applicability_domain", record)
                    applicability_domain = domain_summary(record)
                    logger.info(f"Applicability domain stored in {best}: {applicability_domain}")

            # Find best epoch
            best_epoch = None
            if "val_loss" in self.metrics_history:
                best_epoch = int(torch.argmin(torch.tensor(self.metrics_history["val_loss"])))

            logger.info("=" * 70)
            logger.info(f"Training completed in {self.training_time:.2f}s")
            if best_epoch is not None:
                logger.info(f"Best validation loss at epoch {best_epoch}: {self.best_val_loss:.6f}")
            logger.info("=" * 70)

            return {
                "train_metrics": dict(self.metrics_history),
                "test_metrics": test_metrics,
                "tested_checkpoint": str(tested_checkpoint) if tested_checkpoint else None,
                "calibration": calibration,
                "applicability_domain": applicability_domain,
                "training_time": self.training_time,
                "best_epoch": best_epoch,
                "best_val_loss": self.best_val_loss if best_epoch is not None else None,
            }

        except Exception as e:
            if _is_trial_pruned(e):
                logger.info(f"Training stopped by HPO pruning: {e}")
                self._on_train_end()
                raise
            logger.error(f"Training failed: {e}")
            self._on_train_end()
            raise TrainingError(f"Training failed: {e}") from e

    @property
    def unwrapped_model(self) -> nn.Module:
        """The module whose parameters are trained, without a ``torch.compile`` wrapper (PA-1e).

        ``torch.compile`` returns an ``OptimizedModule`` holding the original as child
        ``_orig_mod``; its ``state_dict()`` keys are therefore prefixed ``_orig_mod.``. Both share
        the same parameters, so checkpoints are saved from and loaded into this module, keeping
        them loadable by an uncompiled model.
        """
        return unwrap_compiled(self.model)

    def _train_autocast(self):
        """Autocast context for a training step: the AccelerationManager's, or a no-op (PA-1b)."""
        if self.acceleration is None:
            return contextlib.nullcontext()
        return self.acceleration.autocast()

    def _train_epoch(self) -> dict[str, float]:
        """
        Train for one epoch.

        Returns:
            Dictionary with training metrics (train_loss, etc.)
        """
        logger.debug("[DIAGNOSTIC] _train_epoch: Starting")
        logger.debug("[DIAGNOSTIC] _train_epoch: Calling model.train()")
        self.model.train()
        logger.debug("[DIAGNOSTIC] _train_epoch: model.train() completed")
        loss_sum = _DeviceLossSum(self.device)  # PA-3: no per-batch host sync

        # Zero gradients at start
        logger.debug("[DIAGNOSTIC] _train_epoch: Calling optimizer.zero_grad()")
        self.optimizer.zero_grad()
        logger.debug("[DIAGNOSTIC] _train_epoch: optimizer.zero_grad() completed")

        logger.debug("[DIAGNOSTIC] _train_epoch: Starting DataLoader iteration")
        try:
            for batch_idx, batch in enumerate(self.train_loader):
                logger.debug(f"[DIAGNOSTIC] _train_epoch: Processing batch {batch_idx}")
                try:
                    # Move batch to device
                    logger.debug("[DIAGNOSTIC] _train_epoch: Moving batch to device")
                    batch = batch.to(self.device)
                    logger.debug(
                        "[DIAGNOSTIC] _train_epoch: Batch moved to device, calling _forward_pass"
                    )

                    # Forward pass + loss (inside autocast when acceleration is enabled, PA-1b;
                    # a no-op context otherwise)
                    with self._train_autocast():
                        out = self._forward_pass(batch)
                        # Get appropriate target based on task type
                        target = self._target_like(out, self._get_target(batch))
                        # Standardized targets (training split statistics) when configured;
                        # per-molecule weights when sample weighting is on (training only)
                        loss = self._loss(
                            out,
                            scale_targets(target, self.target_scaler),
                            weighted_batch=batch if self.sample_weighting is not None else None,
                        )

                    # Scale loss for gradient accumulation
                    loss = loss / self.accumulate_grad_batches

                    # Backward pass (fp16 GradScaler scales the loss; PyTorch AMP protocol)
                    scaler = self._grad_scaler
                    if scaler is not None:
                        scaler.scale(loss).backward()
                    else:
                        loss.backward()

                    # Gradient accumulation
                    if (batch_idx + 1) % self.accumulate_grad_batches == 0:
                        # Gradient clipping — on unscaled gradients: unscale_ first, once per step
                        if self.gradient_clip_val is not None:
                            if scaler is not None:
                                scaler.unscale_(self.optimizer)
                            torch.nn.utils.clip_grad_norm_(
                                self.model.parameters(), self.gradient_clip_val
                            )

                        # Optimizer step (scaler.step skips it if gradients overflowed)
                        if scaler is not None:
                            scaler.step(self.optimizer)
                            scaler.update()
                        else:
                            self.optimizer.step()
                        self.optimizer.zero_grad()

                    # Track metrics (on device; unscaled by the accumulation factor)
                    loss_sum.add(loss, scale=self.accumulate_grad_batches)
                    self.global_step += 1

                    # Logging — the f-string reads the loss (a host sync), so it is built only when
                    # DEBUG is actually enabled (Python logging HOWTO: avoid expensive arguments)
                    if batch_idx % self.log_every_n_steps == 0 and logger.isEnabledFor(
                        logging.DEBUG
                    ):
                        logger.debug(
                            f"Epoch {self.current_epoch} | "
                            f"Batch {batch_idx}/{len(self.train_loader)} | "
                            f"Loss: {loss.item() * self.accumulate_grad_batches:.6f}"
                        )

                except Exception as e:
                    logger.error(f"Error in training batch {batch_idx}: {e}")
                    raise TrainingError(f"Training batch failed: {e}") from e
        except Exception as dataloader_error:
            # Catch errors that happen during DataLoader iteration (collation, etc.)
            import traceback

            logger.error(f"DataLoader iteration error: {dataloader_error}")
            logger.debug(f"[DIAGNOSTIC] Full traceback:\n{traceback.format_exc()}")
            raise

        avg_loss = loss_sum.mean(empty=0.0)
        return {"train_loss": avg_loss}

    @torch.no_grad()
    def _validate_epoch(self) -> dict[str, float]:
        """
        Validate for one epoch.

        UPDATED: Now computes configured metrics alongside loss.

        DYNAMIC: Accumulates predictions/targets for proper metric computation
        PRODUCTION-READY: Uses TorchMetrics accumulation for correct epoch-level metrics
        FUTURE-PROOF: Metrics computed via MetricsRegistry-provided modules

        Returns:
            Dictionary with validation metrics (val_loss, val_mse, val_mae, etc.)
        """
        self.model.eval()
        loss_sum = _DeviceLossSum(self.device)  # PA-3: no per-batch host sync

        # Collect all predictions and targets for metric computation
        all_preds = []
        all_targets = []

        # Reset metrics at start of epoch
        for metric in self.metrics.values():
            if hasattr(metric, "reset"):
                metric.reset()

        for batch in self.val_loader:
            try:
                batch = batch.to(self.device)
                raw = self._forward_pass(batch)
                # Get appropriate target based on task type
                target = self._target_like(raw, self._get_target(batch))
                # val_loss is the training objective: on standardized targets when target scaling
                # is on (every target weighs alike in early stopping, best.pt and the deploy
                # gate). The other metrics are in the targets' own units (target_scaling.py).
                loss = self._loss(raw, scale_targets(target, self.target_scaler))
                loss_sum.add(loss)
                out = unscale_outputs(raw, self.target_scaler)

                # Collect predictions and targets for metrics
                all_preds.append(out.detach())
                all_targets.append(target.detach())

                # Update metrics incrementally (TorchMetrics pattern)
                # Convert target to appropriate dtype for classification metrics
                metric_target = self._prepare_target_for_metrics(target)
                for metric in self.metrics.values():
                    if hasattr(metric, "update"):
                        metric.update(out, metric_target)

            except Exception as e:
                # PA-5 (F44): fail like the training loop. Skipping batches biases the epoch mean
                # and an all-failed epoch returned val_loss=inf — a fabricated COMPLETE value for
                # HPO instead of a FAIL (PEP 20: errors should never pass silently).
                logger.error(f"Error in validation batch: {e}")
                raise TrainingError(f"Validation batch failed: {e}") from e

        avg_loss = loss_sum.mean(empty=float("inf"))
        results = {"val_loss": avg_loss}

        # Compute final metric values
        for name, metric in self.metrics.items():
            try:
                if hasattr(metric, "compute"):
                    # TorchMetrics pattern
                    value = metric.compute()
                    if hasattr(value, "item"):
                        value = value.item()
                    results[f"val_{name}"] = value
                elif all_preds and all_targets:
                    # Fallback: compute on concatenated tensors
                    preds = torch.cat(all_preds, dim=0)
                    targets = torch.cat(all_targets, dim=0)
                    # Convert target dtype for classification metrics
                    targets = self._prepare_target_for_metrics(targets)
                    value = metric(preds, targets)
                    if hasattr(value, "item"):
                        value = value.item()
                    results[f"val_{name}"] = value
            except Exception as e:
                logger.warning(f"Error computing metric '{name}': {e}")
                continue

        results.update(self._per_target_metrics("val", all_preds, all_targets))
        return results

    @property
    def best_checkpoint_path(self) -> Path | None:
        """The best checkpoint a callback saved (``ModelCheckpoint.best_model_path``), if any."""
        for callback in self.callbacks:
            path = getattr(callback, "best_model_path", None)
            if isinstance(path, str | Path) and Path(path).is_file():
                return Path(path)
        return None

    def test(self, ckpt_path: str | Path | None = None) -> dict[str, float]:
        """Evaluate on the test set.

        Args:
            ckpt_path: ``None`` evaluates the model's current weights. ``"best"`` evaluates
                :attr:`best_checkpoint_path`; a path evaluates that checkpoint's
                ``model_state_dict``. The current weights are restored afterwards.

        Returns:
            Test metrics (``test_loss``, ``test_<metric>``).

        Raises:
            TrainingError: ``ckpt_path="best"`` and no checkpoint callback saved a best checkpoint.
            CheckpointError: The checkpoint cannot be read or does not fit the model.
        """
        if ckpt_path is None or self.test_loader is None:
            return self._evaluate_test()
        path = self.best_checkpoint_path if ckpt_path == "best" else Path(ckpt_path)
        if path is None:
            raise TrainingError(
                "test(ckpt_path='best') needs a checkpoint callback that saved a best checkpoint"
            )
        with self._checkpoint_weights(path, "test"):
            return self._evaluate_test()

    @contextlib.contextmanager
    def _checkpoint_weights(self, path: Path, purpose: str):
        """Run the block with ``path``'s ``model_state_dict`` loaded; restore the weights after."""
        model = self.unwrapped_model
        current = copy.deepcopy(model.state_dict())
        try:
            checkpoint = load_checkpoint_file(path, map_location=self.device)
            model.load_state_dict(checkpoint["model_state_dict"])
        except Exception as exc:
            model.load_state_dict(current)
            raise CheckpointError(f"Cannot {purpose} checkpoint {path}: {exc}") from exc
        try:
            yield
        finally:
            model.load_state_dict(current)

    @property
    def is_regression(self) -> bool:
        """Whether the task predicts continuous values (conformal calibration applies)."""
        task = (self._task_type or "").lower()
        return not self._is_classification_task and "regression" in task

    @torch.no_grad()
    def calibrate(
        self, ckpt_path: str | Path | None = None, alpha: float = DEFAULT_ALPHA
    ) -> dict[str, Any]:
        """Split conformal calibration on the validation set (``post_training/conformal.py``).

        Args:
            ckpt_path: The checkpoint to calibrate (``"best"``: :attr:`best_checkpoint_path`);
                ``None`` calibrates the current weights, which are restored afterwards either way.
            alpha: Miscoverage level of the intervals.

        A node- or edge-level model is calibrated per molecule
        (``conformal_quantiles(groups=...)``): the atoms, or bonds, of a molecule are not
        exchangeable calibration points; molecules are. An edge-level model is calibrated on the
        rows its prediction files report (:mod:`~milia_pipeline.models.edge_rows`: one per atom
        pair, its two directions averaged, the targets and ensemble spreads alike).

        Returns:
            ``{"method", "alpha", "n", "quantiles"}`` (one quantile per target), plus
            ``"scope": "molecule"`` for a node- or edge-level model.

        Raises:
            TrainingError: No validation loader, a task that is not regression, or
                ``ckpt_path="best"`` without a best checkpoint.
        """
        if self.val_loader is None:
            raise TrainingError("Conformal calibration needs a validation loader")
        if not self.is_regression:
            raise TrainingError(
                f"Conformal calibration applies to regression, not {self._task_type}"
            )
        level = output_level(self._task_type)
        path = self.best_checkpoint_path if ckpt_path == "best" else ckpt_path
        if ckpt_path == "best" and path is None:
            raise TrainingError("calibrate(ckpt_path='best') needs a saved best checkpoint")
        context = (
            self._checkpoint_weights(Path(path), "calibrate")
            if path is not None
            else contextlib.nullcontext()
        )
        targets, predictions, spreads, groups = [], [], [], []
        molecules = 0
        with context:
            self.model.eval()
            for batch in self.val_loader:
                batch = batch.to(self.device)
                with recording_members(self.model) as ensemble:
                    out = unscale_outputs(self._forward_pass(batch), self.target_scaler)
                    spread = unscale_spread(member_spread(ensemble), self.target_scaler)
                target = self._get_target(batch)
                rows = out.detach().float().reshape(out.size(0), -1)
                truth = target.detach().float().reshape(rows.shape)
                spread = spread.reshape(rows.shape).float() if spread is not None else None
                if level == "edge":  # one row per atom pair, as the prediction files report
                    try:
                        per_molecule = molecule_pair_rows(
                            batch,
                            scored_pairs(batch),
                            [rows, truth] + ([spread] if spread is not None else []),
                        )
                    except ValueError as error:
                        raise TrainingError(str(error)) from error
                    columns = [
                        torch.cat(c) for c in zip(*(m for _, m in per_molecule), strict=True)
                    ]
                    rows, truth = columns[0], columns[1]
                    spread = columns[2] if spread is not None else None
                    sizes = torch.tensor([len(pairs) for pairs, _ in per_molecule])
                    groups.append(
                        torch.repeat_interleave(torch.arange(batch.num_graphs), sizes) + molecules
                    )
                    molecules += batch.num_graphs
                predictions.append(rows.cpu())
                targets.append(truth.cpu())
                if spread is not None:
                    spreads.append(spread.cpu())
                if level == "node":
                    if out.size(0) != batch.num_nodes:
                        raise TrainingError(
                            f"A node-level model gave {out.size(0)} rows for {batch.num_nodes} atoms"
                        )
                    groups.append(batch.batch.cpu() + molecules)
                    molecules += batch.num_graphs
        spread_all = torch.cat(spreads) if spreads and len(spreads) == len(predictions) else None
        return conformal_quantiles(
            torch.cat(targets),
            torch.cat(predictions),
            alpha=alpha,
            spread=spread_all,
            groups=torch.cat(groups) if groups else None,
        )

    def _target_labels(self, count: int) -> list[str]:
        """Metric-name suffixes of the targets: their names (``run_info``), else ``t<i>``."""
        names = ((self.run_info or {}).get("targets") or {}).get("names")
        if isinstance(names, list | tuple) and len(names) == count:
            labels = [re.sub(r"[^A-Za-z0-9]+", "_", str(name)).strip("_") for name in names]
            if all(labels) and len(set(labels)) == count:
                return labels
        return [f"t{i}" for i in range(count)]

    def _per_target_metrics(
        self, prefix: str, preds: list[torch.Tensor], targets: list[torch.Tensor]
    ) -> dict[str, float]:
        """MAE and RMSE of each target, in its own units (regression with several targets)."""
        if not self.is_regression or not preds:
            return {}
        predicted = torch.cat(preds).detach().float()
        actual = torch.cat(targets).detach().float()
        if predicted.dim() < 2 or predicted.size(-1) < 2 or predicted.shape != actual.shape:
            return {}
        mae, rmse = _target_errors(predicted, actual)
        results = {}
        for label, a, r in zip(
            self._target_labels(predicted.size(-1)), mae.tolist(), rmse.tolist(), strict=True
        ):
            results[f"{prefix}_mae_{label}"] = a
            results[f"{prefix}_rmse_{label}"] = r
        return results

    @torch.no_grad()
    def _fit_target_scaler(self) -> dict[str, Any]:
        """The target scaler of the training split (``training/target_scaling.py``)."""
        targets = []
        for batch in self.train_loader:
            target = self._get_target(batch.to(self.device))
            targets.append(target.detach().float().reshape(target.size(0), -1).cpu())
        scaler = fit_target_scaler(torch.cat(targets), method=self.target_scaling)
        logger.info(
            f"Target scaling ({scaler['method']}) fit on {scaler['n']} training targets: "
            f"mean {[round(v, 6) for v in scaler['mean']]}, "
            f"std {[round(v, 6) for v in scaler['std']]}"
        )
        return scaler

    def _record_in_checkpoint(self, path: Path, key: str, value: Any) -> None:
        """Store ``value`` in the checkpoint at ``path`` under ``key`` (atomic rewrite)."""
        record_in_checkpoint(path, key, value)

    def _record_test_metrics(self, path: Path, metrics: dict[str, float]) -> None:
        """Store ``metrics`` in the checkpoint at ``path`` as ``test_metrics`` (atomic rewrite)."""
        self._record_in_checkpoint(path, "test_metrics", dict(metrics))

    def _fit_applicability_domain(self, path: Path, *, tested: bool) -> dict[str, Any]:
        """The applicability-domain record of the checkpoint at ``path``.

        The reference is a seeded sample of the training split (at most ``max_reference``
        molecules, drawn on a stream of its own derived from the training seed), passed through
        a non-shuffled loader; the validation split calibrates the scores; the test split, when
        the test pass evaluated this checkpoint (``tested``), is scored and its in-domain and
        out-of-domain molecules' errors are recorded.

        Returns:
            The record (:func:`fit_domain`), or an unavailable record with its reason: no
            validation split, an empty training split, or a model without a representation.

        Raises:
            CheckpointError: The checkpoint's weights cannot be loaded.
            TrainingError: A forward pass fails.
        """
        settings = self.applicability_domain
        if self.val_loader is None:
            reason = "no validation split to calibrate the applicability domain on"
            logger.warning(f"Applicability domain not available: {reason}")
            return unavailable_record(reason, settings)
        try:
            population = len(self.train_loader.dataset)
        except TypeError:
            population = 0
        if population < 1:
            reason = "the training split has no indexable molecules to draw the reference from"
            logger.warning(f"Applicability domain not available: {reason}")
            return unavailable_record(reason, settings)
        training_seed = (self.run_info or {}).get("training_seed")
        seed_source = "run_info" if training_seed is not None else "default"
        training_seed = int(training_seed) if training_seed is not None else 0
        sampling_seed = derive_sampling_seed(training_seed)
        indices = reference_indices(population, settings.max_reference, sampling_seed)
        reference_loader = make_loader(
            Subset(self.train_loader.dataset, indices.tolist()),
            batch_size=getattr(self.train_loader, "batch_size", None) or 1,
            shuffle=False,
            options=LoaderOptions(),
        )
        with self._checkpoint_weights(path, "fit the applicability domain of"):
            self.model.eval()
            try:
                with recording_representation(self.model) as recorder:
                    reference, info, _ = self._domain_pass(reference_loader, recorder, "reference")
                    record = fit_domain(
                        reference,
                        info,
                        settings,
                        training_seed=training_seed,
                        seed_source=seed_source,
                        sampling_seed=sampling_seed,
                        n_reference_population=population,
                    )
                    if not record["available"]:
                        logger.warning(f"Applicability domain not available: {record['reason']}")
                        return record
                    calibration, _, _ = self._domain_pass(self.val_loader, recorder, "validation")
                    calibrate_domain(record, calibration)
                    if not record["available"]:
                        logger.warning(f"Applicability domain not available: {record['reason']}")
                        return record
                    if tested:
                        self._domain_test(record, recorder)
                    else:
                        record["test_reason"] = (
                            "the test pass did not evaluate the best checkpoint (no test split, "
                            "or testing disabled)"
                        )
            except RepresentationUnavailableError as error:
                logger.warning(f"Applicability domain not available: {error.reason}")
                return unavailable_record(error.reason, settings)
        return record

    @torch.no_grad()
    def _domain_pass(
        self, loader: Any, recorder: Any, split: str, *, outputs: bool = False
    ) -> tuple[list[torch.Tensor], list[dict[str, str]], dict[str, torch.Tensor] | None]:
        """One forward over ``loader`` recording the representation, molecule by molecule.

        Returns:
            The blocks (one ``[molecules, width]`` CPU tensor each), their label / network /
            level, and with ``outputs`` the unscaled outputs, the targets (shaped as the test
            pass compares them) and the molecule of each output row.
        """
        columns: list[list[torch.Tensor]] | None = None
        info: list[dict[str, str]] = []
        rows: dict[str, list[torch.Tensor]] = {"output": [], "target": [], "molecule": []}
        molecules = 0
        for batch in loader:
            batch = batch.to(self.device)
            try:
                out = self._forward_pass(batch, model=recorder.model, before_call=recorder.reset)
            except TrainingError:
                raise
            except Exception as error:
                raise TrainingError(f"Applicability-domain forward failed: {error}") from error
            blocks = recorder.take()
            values = molecule_blocks(blocks, getattr(batch, "batch", None), batch.num_graphs)
            if columns is None:
                columns = [[] for _ in values]
                info = [{"label": b.label, "network": b.network, "level": b.level} for b in blocks]
            for column, value in zip(columns, values, strict=True):
                column.append(value.detach().cpu())
            if outputs:
                out = unscale_outputs(out, self.target_scaler)
                rows["output"].append(out.detach())
                rows["target"].append(self._target_like(out, self._get_target(batch)).detach())
                rows["molecule"].append(self._row_molecules(batch, out) + molecules)
            molecules += batch.num_graphs
        if columns is None:
            raise RepresentationUnavailableError(f"the {split} split has no molecules")
        blocks_out = [torch.cat(column) for column in columns]
        if not outputs:
            return blocks_out, info, None
        return blocks_out, info, {key: torch.cat(value) for key, value in rows.items()}

    def _row_molecules(self, batch: Any, out: torch.Tensor) -> torch.Tensor:
        """The molecule (within ``batch``) of each output row, as the test pass reports rows."""
        level = output_level(self._task_type)
        atoms = getattr(batch, "batch", None)
        if level == "graph":
            molecule = torch.arange(batch.num_graphs, device=out.device)
        elif level == "node":
            molecule = atoms
        elif level == "edge":
            molecule = atoms[scored_pairs(batch)[0]] if atoms is not None else None
        else:
            raise TrainingError(
                f"The applicability domain cannot map the output rows of task "
                f"{self._task_type!r} to molecules"
            )
        if molecule is None or molecule.numel() != out.size(0):
            raise TrainingError(
                f"{self._task_type}: {out.size(0)} output rows cannot be mapped to the "
                "batch's molecules"
            )
        return molecule.to(out.device)

    @torch.no_grad()
    def _domain_test(self, record: dict[str, Any], recorder: Any) -> None:
        """Score the test molecules and record the errors of the in- and out-of-domain rows."""
        blocks, _, rows = self._domain_pass(self.test_loader, recorder, "test", outputs=True)
        result = score_domain(record, blocks)
        inside, outside = result.in_domain, result.scored & ~result.in_domain
        device = rows["molecule"].device
        row_in = inside.to(device)[rows["molecule"]]
        row_out = outside.to(device)[rows["molecule"]]
        record["test_in_domain"] = self._domain_subset(rows, row_in, inside)
        record["test_out_of_domain"] = self._domain_subset(rows, row_out, outside)
        record["test_all"] = self._domain_subset(
            rows, torch.ones_like(row_in), torch.ones_like(inside)
        )
        # A molecule whose representation is not finite is neither in nor out of the domain
        record["test_not_scored"] = int((~result.scored).sum())
        record["test_reason"] = None

    def _domain_subset(
        self, rows: dict[str, torch.Tensor], row_mask: torch.Tensor, molecule_mask: torch.Tensor
    ) -> dict[str, Any]:
        """Counts, the loss over the subset's rows (one call on all of them) and, for
        regression, each target's MAE and RMSE."""
        n_rows = int(row_mask.sum())
        subset: dict[str, Any] = {
            "n_molecules": int(molecule_mask.sum()),
            "n_rows": n_rows,
            "loss": None,
        }
        if n_rows == 0:
            return subset
        output, target = rows["output"][row_mask], rows["target"][row_mask]
        subset["loss"] = float(self._loss(output, target))
        if self.is_regression:
            predicted = output.detach().float()
            actual = target.detach().float()
            width = predicted.size(-1) if predicted.dim() > 1 else 1
            mae, rmse = _target_errors(predicted.reshape(-1, width), actual.reshape(-1, width))
            labels = self._target_labels(width)
            subset["mae"] = dict(zip(labels, mae.tolist(), strict=True))
            subset["rmse"] = dict(zip(labels, rmse.tolist(), strict=True))
        return subset

    @torch.no_grad()
    def _evaluate_test(self) -> dict[str, float]:
        """
        Evaluate the model's current weights on the test set.

        UPDATED: Now computes configured metrics alongside loss.

        DYNAMIC: Works with any metrics from MetricsRegistry
        PRODUCTION-READY: Proper accumulation and logging
        FUTURE-PROOF: Metrics automatically included in results

        Returns:
            Dictionary with test metrics (test_loss, test_mse, test_mae, etc.)

        Example:
            >>> test_metrics = trainer.test()
            >>> print(f"Test loss: {test_metrics['test_loss']:.6f}")
            >>> print(f"Test MAE: {test_metrics['test_mae']:.6f}")
        """
        if self.test_loader is None:
            logger.warning("No test loader provided, skipping test evaluation")
            return {}

        self.model.eval()
        loss_sum = _DeviceLossSum(self.device)  # PA-3: no per-batch host sync

        # Collect all predictions and targets for metric computation
        all_preds = []
        all_targets = []

        # Reset metrics at start of test
        for metric in self.metrics.values():
            if hasattr(metric, "reset"):
                metric.reset()

        for batch in self.test_loader:
            try:
                batch = batch.to(self.device)
                # Evaluated in the targets' own units (outputs unscaled, target_scaling.py)
                out = unscale_outputs(self._forward_pass(batch), self.target_scaler)
                # Get appropriate target based on task type
                target = self._target_like(out, self._get_target(batch))
                loss = self._loss(out, target)
                loss_sum.add(loss)

                # Collect predictions and targets for metrics
                all_preds.append(out.detach())
                all_targets.append(target.detach())

                # Update metrics incrementally (TorchMetrics pattern)
                # Convert target to appropriate dtype for classification metrics
                metric_target = self._prepare_target_for_metrics(target)
                for metric in self.metrics.values():
                    if hasattr(metric, "update"):
                        metric.update(out, metric_target)

            except Exception as e:
                # PA-5 (F44): fail like the training loop (no biased / fabricated test metrics).
                logger.error(f"Error in test batch: {e}")
                raise TrainingError(f"Test batch failed: {e}") from e

        avg_loss = loss_sum.mean(empty=float("inf"))
        results = {"test_loss": avg_loss}

        # Compute final metric values
        for name, metric in self.metrics.items():
            try:
                if hasattr(metric, "compute"):
                    # TorchMetrics pattern
                    value = metric.compute()
                    if hasattr(value, "item"):
                        value = value.item()
                    results[f"test_{name}"] = value
                elif all_preds and all_targets:
                    # Fallback: compute on concatenated tensors
                    preds = torch.cat(all_preds, dim=0)
                    targets = torch.cat(all_targets, dim=0)
                    # Convert target dtype for classification metrics
                    targets = self._prepare_target_for_metrics(targets)
                    value = metric(preds, targets)
                    if hasattr(value, "item"):
                        value = value.item()
                    results[f"test_{name}"] = value
            except Exception as e:
                logger.warning(f"Error computing metric '{name}': {e}")
                continue

        results.update(self._per_target_metrics("test", all_preds, all_targets))

        # Log all results
        logger.info(f"Test results: {results}")

        return results

    # =========================================================================
    # DYNAMIC FORWARD SIGNATURE INTROSPECTION
    # =========================================================================
    # DYNAMIC: Introspects model.forward() at runtime to determine parameters
    # PRODUCTION-READY: Caches signature for performance, handles edge cases
    # FUTURE-PROOF: Works with ANY PyG model regardless of forward signature
    # =========================================================================

    def _get_forward_signature_params(self) -> list[str]:
        """
        Get the parameter names of the model's forward method.

        Uses Python's inspect.signature to dynamically introspect the forward
        method. This enables support for models with non-standard signatures
        like SchNet(z, pos, batch) or DimeNet(z, pos, batch).

        Results are cached in self._forward_params for performance.

        Returns:
            List of parameter names (excluding 'self')

        Example:
            >>> # For SchNet: forward(self, z, pos, batch=None)
            >>> params = trainer._get_forward_signature_params()
            >>> print(params)
            ['z', 'pos', 'batch']

            >>> # For GCN: forward(self, x, edge_index, edge_weight=None, batch=None)
            >>> params = trainer._get_forward_signature_params()
            >>> print(params)
            ['x', 'edge_index', 'edge_weight', 'batch']
        """
        # Return cached result if available
        if hasattr(self, "_forward_params") and self._forward_params is not None:
            return self._forward_params

        try:
            # Get the actual model (unwrap wrapper if needed)
            model = self.model

            # Handle wrapper models (GraphLevelModelWrapper, EdgeLevelModelWrapper)
            if hasattr(model, "model"):
                inner_model = model.model
                logger.debug(f"Unwrapped model: {type(inner_model).__name__}")
            else:
                inner_model = model
                logger.debug(f"Using model directly: {type(inner_model).__name__}")

            # Get forward method signature
            sig = inspect.signature(inner_model.forward)
            params = [name for name in sig.parameters if name != "self"]
            # The module called is the wrapper: its own named inputs are passed too (an
            # edge-level wrapper decodes edge_label_index, the pairs a link prediction is
            # scored on; without it, it would decode the message-passing edges)
            if inner_model is not model:
                for name, parameter in inspect.signature(model.forward).parameters.items():
                    if name not in params and parameter.kind not in (
                        inspect.Parameter.VAR_POSITIONAL,
                        inspect.Parameter.VAR_KEYWORD,
                    ):
                        params.append(name)

            # Cache the result
            self._forward_params = params

            # Log at INFO level for visibility during debugging
            if params:
                logger.info(
                    f"Introspected forward signature for {type(inner_model).__name__}: {params}"
                )
            else:
                logger.warning(
                    f"Empty forward signature introspected for {type(inner_model).__name__}"
                )

            return params

        except Exception as e:
            logger.warning(f"Could not introspect forward signature: {e}")
            self._forward_params = None
            return []

    def _model_accepts_3d_params(self) -> bool:
        """
        Check if the model can accept 3D molecular parameters (z, pos).

        Only certain models can handle z (atomic numbers) and pos (positions):
        - ParallelEnsemble: Has signature-aware forwarding to inner models
        - 3D models (SchNet, DimeNet): Have z and pos as explicit parameters

        Standard GNN models (GCN, GAT, GraphSAGE) wrapped in GraphLevelModelWrapper
        do NOT accept z/pos and will raise TypeError if passed.

        CRITICAL: GraphLevelModelWrapper has **kwargs but just passes them to
        the inner model. If the inner model doesn't accept z/pos, the call fails.

        DYNAMIC: Checks model signature and type at runtime
        PRODUCTION-READY: Caches result for performance
        FUTURE-PROOF: Works with any model that has z/pos in signature

        Returns:
            True if model can accept z and pos parameters
        """
        # Return cached result if available
        if hasattr(self, "_accepts_3d_params"):
            return self._accepts_3d_params

        try:
            forward_params = self._get_forward_signature_params()

            # Check if inner model explicitly has z and pos parameters
            # This is the ONLY reliable check - if the innermost model has z/pos,
            # then we can pass them. Otherwise, we cannot.
            has_explicit_3d = "z" in forward_params and "pos" in forward_params

            # Check if model is an ensemble (ParallelEnsemble, StackingEnsemble, etc.)
            # or composition (HierarchicalComposition, SequentialStack)
            # These have special handling in their forward() to dispatch z/pos
            # to inner models that need them via signature-aware calling
            is_ensemble_or_composition = False
            model = self.model
            model_class_name = type(model).__name__

            # Check for ensemble/composition patterns in class name
            # Covers: ParallelEnsemble, StackingEnsemble, HierarchicalComposition, SequentialStack
            ensemble_patterns = ("Ensemble", "Composition", "Stack")

            # Check outer model first
            if any(pattern in model_class_name for pattern in ensemble_patterns):
                is_ensemble_or_composition = True
            # Check inner model if wrapper
            elif hasattr(model, "model"):
                inner_model = model.model
                inner_class_name = type(inner_model).__name__
                if any(pattern in inner_class_name for pattern in ensemble_patterns):
                    is_ensemble_or_composition = True

            # Model accepts 3D params if:
            # 1. Inner model explicitly has z and pos in signature (SchNet, DimeNet), OR
            # 2. Model is an ensemble/composition (has signature-aware dispatching)
            self._accepts_3d_params = has_explicit_3d or is_ensemble_or_composition

            logger.debug(
                f"Model 3D param check: explicit_3d={has_explicit_3d}, "
                f"is_ensemble_or_composition={is_ensemble_or_composition}, result={self._accepts_3d_params}"
            )

            return self._accepts_3d_params

        except Exception as e:
            logger.debug(f"Could not check 3D param acceptance: {e}")
            # Default to False (safer - don't pass unknown params)
            self._accepts_3d_params = False
            return False

    def _num_graphs_kwargs(self, batch: Data | Batch) -> dict[str, int]:
        """``{"num_graphs": n}`` for MILIA models that declare ``accepts_num_graphs`` (PA-1d).

        ``Batch.num_graphs`` is a Python int set at collation, so passing it lets graph-level
        wrappers and ensembles pool with ``size=`` instead of PyG inferring it from the batch
        vector (a device→host sync). Plain PyG models never receive the keyword.
        """
        # Explicit opt-in: the CLASS must declare the marker (`is True`), so proxies whose every
        # attribute is truthy (e.g. mocks) never receive the keyword; the count must be an int.
        # The compiled wrapper (OptimizedModule) forwards calls to the original, so the marker is
        # read from the unwrapped module's class (PA-1e).
        if getattr(type(self.unwrapped_model), "accepts_num_graphs", False) is not True:
            return {}
        num_graphs = getattr(batch, "num_graphs", None)
        return {"num_graphs": num_graphs} if isinstance(num_graphs, int) else {}

    def _batch_kwargs(self, batch: Data | Batch) -> dict[str, torch.Tensor]:
        """``{"batch": batch.batch}`` for a model whose class declares ``consumes_batch`` (F73).

        The graph-level wrapper pools node outputs per graph with this vector; it forwards it to
        the model it wraps only if that model accepts it. Read from the unwrapped module's class,
        as for ``accepts_num_graphs`` (PA-1e).
        """
        if not consumes_batch(self.unwrapped_model):
            return {}
        vector = getattr(batch, "batch", None)
        return {"batch": vector} if isinstance(vector, torch.Tensor) else {}

    @staticmethod
    def _call_forward_strategies(
        strategies: list[tuple[str, Any]],
        context: str,
        before_call: Callable[[], None] | None = None,
    ) -> torch.Tensor:
        """Run forward calling conventions in order; fall back ONLY when a call does not fit (PA-5).

        ``before_call`` runs before each attempt (a representation recorder's ``reset``), so what
        a failed attempt recorded before its ``TypeError`` does not count for the one that runs.

        A ``TypeError`` is what Python raises when arguments do not match a callable's signature —
        the case these conventions exist for (variadic wrappers whose signature cannot be
        introspected). Any other exception was raised by a model that *accepted* the call (shape
        or compile errors, OOM, ...) and propagates immediately with its own traceback instead of
        being masked by later attempts. If every convention raises ``TypeError``, one
        ``TrainingError`` lists each attempt and chains the first (preferred) one (PEP 3134).
        """
        attempts: list[tuple[str, TypeError]] = []
        for name, call in strategies:
            if before_call is not None:
                before_call()
            try:
                return call()
            except TypeError as e:
                logger.debug(f"Forward convention '{name}' did not fit: {e}")
                attempts.append((name, e))
        tried = "; ".join(f"({i}) {name}: {err}" for i, (name, err) in enumerate(attempts, 1))
        raise TrainingError(
            f"Forward pass failed ({context}): no calling convention matched. Tried: {tried}"
        ) from attempts[0][1]

    def _forward_with_dynamic_signature(
        self,
        batch: Data | Batch,
        model: nn.Module | None = None,
        before_call: Callable[[], None] | None = None,
    ) -> torch.Tensor | None:
        """
        Execute forward pass using dynamically introspected signature.

        Maps batch attributes to forward parameters based on introspected
        signature. This enables support for models with non-standard signatures
        like SchNet(z, pos, batch) or DimeNet(z, pos, batch).

        DYNAMIC: Uses inspect.signature to determine required parameters
        PRODUCTION-READY: Gracefully returns None if dynamic call fails
        FUTURE-PROOF: Works with any model forward signature

        Args:
            batch: PyG Data or Batch object
            model: The module to call (``None``: ``self.model``).
            before_call: Run just before the call (see ``_call_forward_strategies``).

        Returns:
            Model output tensor, or None if dynamic forward fails

        Example:
            >>> # For SchNet with batch containing z, pos, batch attributes
            >>> out = trainer._forward_with_dynamic_signature(batch)
            >>> # Calls: model(z=batch.z, pos=batch.pos, batch=batch.batch)
        """
        model = self.model if model is None else model
        forward_params = self._get_forward_signature_params()

        if not forward_params:
            logger.debug(
                "Dynamic forward: No forward parameters introspected, skipping dynamic approach"
            )
            return None

        # Build kwargs by matching batch attributes to forward parameters
        kwargs = {}

        # Map common parameter name variations
        # Key: forward param name -> Value: list of batch attribute names to try
        param_mappings = {
            "z": ["z", "atomic_numbers"],
            "pos": ["pos", "positions", "coords"],
            "batch": ["batch"],
            "x": ["x", "node_features"],
            "edge_index": ["edge_index"],
            "edge_attr": ["edge_attr", "edge_features"],
            "edge_weight": ["edge_weight", "edge_attr"],
            "edge_label_index": ["edge_label_index"],
        }

        # Determine if edge_attr should be included based on model_info
        # If uses_edge_features is explicitly False, skip edge_attr even if
        # the model signature accepts it (avoids passing edge_attr to models
        # like ensembles whose inner models don't support it)
        skip_edge_attr = self._uses_edge_features is False

        for param in forward_params:
            # Skip edge_attr if model doesn't use edge features
            if skip_edge_attr and param in ("edge_attr", "edge_weight"):
                continue

            # Check if parameter has known mappings
            if param in param_mappings:
                for attr_name in param_mappings[param]:
                    if hasattr(batch, attr_name):
                        value = getattr(batch, attr_name)
                        if value is not None:
                            kwargs[param] = value
                            break
            else:
                # Direct attribute match
                if hasattr(batch, param):
                    value = getattr(batch, param)
                    if value is not None:
                        kwargs[param] = value

        # CRITICAL: Only pass z and pos if the model can actually accept them.
        # This enables heterogeneous ensembles where the outer model (ParallelEnsemble)
        # has signature (x, edge_index, ...) but inner models (SchNet) need (z, pos, batch).
        # Standard GNN models (GCN, GAT, GraphSAGE) do NOT accept z/pos and will error.
        #
        # FIX 20: Use _model_accepts_3d_params() to check before adding z/pos
        # BEFORE: Unconditionally added z/pos, causing errors for non-3D models
        # AFTER: Only add z/pos if model is ensemble OR has z/pos in signature
        if self._model_accepts_3d_params():
            if "z" not in kwargs and hasattr(batch, "z") and batch.z is not None:
                kwargs["z"] = batch.z
            if "pos" not in kwargs and hasattr(batch, "pos") and batch.pos is not None:
                kwargs["pos"] = batch.pos

        # Verify we have all required parameters
        try:
            sig = inspect.signature(
                model.forward if not hasattr(model, "model") else model.model.forward
            )
            for param_name, param in sig.parameters.items():
                if param_name == "self":
                    continue
                # Skip variadic parameters (*args, **kwargs) - they are not required
                if param.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
                    continue
                # Skip edge_attr check if we intentionally excluded it
                if skip_edge_attr and param_name in ("edge_attr", "edge_weight"):
                    continue
                # Check if required parameter is missing
                if param.default is inspect.Parameter.empty and param_name not in kwargs:
                    logger.debug(
                        f"Dynamic forward: Required parameter '{param_name}' not found in batch. "
                        f"kwargs has: {list(kwargs.keys())}"
                    )
                    return None
        except Exception as e:
            logger.warning(f"Dynamic forward: Signature validation failed: {e}")

        # PA-1d: graph count for MILIA wrappers/ensembles (consumed by the outer model)
        kwargs.update(self._num_graphs_kwargs(batch))
        # F73: the batch vector for a model that pools by graph, even if the model it wraps (whose
        # signature built `kwargs`) takes none
        kwargs.update(self._batch_kwargs(batch))

        # Try the dynamic forward call
        try:
            # Log kwargs being passed to model (DEBUG level for production)
            logger.debug(f"[DIAGNOSTIC] Dynamic forward kwargs: {list(kwargs.keys())}")
            if "edge_attr" in kwargs:
                ea = kwargs["edge_attr"]
                logger.debug(
                    f"[DIAGNOSTIC] edge_attr in kwargs: shape={list(ea.shape) if ea is not None else None}"
                )
            else:
                logger.debug("[DIAGNOSTIC] edge_attr NOT in kwargs (correct for ensembles)")

            if before_call is not None:
                before_call()
            return model(**kwargs)
        except TypeError as e:
            # PA-5: only a calling-convention mismatch hands over to the standard strategies;
            # errors raised inside a model that accepted the call propagate unmasked.
            # =====================================================================
            # FIX 28: Dynamic Forward Fallback Logging
            # =====================================================================
            # ISSUE: Dynamic forward failure was logged at ERROR level for EVERY
            # batch, creating hundreds of misleading error logs when training
            # actually works fine via the fallback path.
            #
            # ROOT CAUSE: Models with variadic signatures (*args, **kwargs) like
            # GAE, VGAE, and wrappers (EdgeLevelModelWrapper) cannot have their
            # parameters matched by the dynamic introspection approach. The
            # introspected signature shows ['args', 'kwargs'] which doesn't map
            # to concrete batch attributes. The fallback to standard forward
            # strategies (positional arguments) handles these cases correctly.
            #
            # FIX: Log at DEBUG level (not ERROR) since this is expected fallback
            # behavior for models with variadic signatures. Only log once per
            # training session to reduce noise.
            #
            # DYNAMIC: Uses instance flag to track if already logged
            # PRODUCTION-READY: Reduces log noise while preserving diagnostics
            # FUTURE-PROOF: Works with any model signature pattern
            # =====================================================================
            if not getattr(self, "_dynamic_forward_fallback_logged", False):
                logger.debug(
                    f"Dynamic forward not applicable for {type(model).__name__}, "
                    f"using standard forward strategies. Reason: {e}"
                )
                self._dynamic_forward_fallback_logged = True
            return None

    def _forward_pass(
        self,
        batch: Data | Batch,
        model: nn.Module | None = None,
        before_call: Callable[[], None] | None = None,
    ) -> torch.Tensor:
        """
        Execute forward pass through model.

        DYNAMIC: First tries introspected signature, then falls back to
        standard signatures. This enables support for ANY PyG model.

        Strategy order:
        1. Dynamic signature-based call (introspects model.forward())
        2. Standard GNN signature: model(x, edge_index, batch=batch)
        3. Edge feature models: model(x, edge_index, edge_attr, batch=batch)
        4. Batch object: model(batch)

        This approach handles:
        - Standard GNN models (GCN, GraphSAGE, GIN) - strategy 2
        - Edge feature models (NNConv, AttentiveFP) - strategy 3
        - 3D molecular models (SchNet, DimeNet) - strategy 1 (z, pos, batch)
        - Any model with non-standard signature - strategy 1
        - Link prediction tasks: passes edge_label_index when needed

        Args:
            batch: PyG Data or Batch object
            model: The module to call (``None``: ``self.model``). The applicability-domain passes
                give the eager module, where the representation hooks sit
                (``models/representation.py``).
            before_call: Run before each calling convention is tried (a representation
                recorder's ``reset``), so only the attempt that runs is recorded.

        Returns:
            Model output tensor

        Raises:
            TrainingError: If all forward signature attempts fail
        """
        model = self.model if model is None else model
        # =====================================================================
        # STRATEGY 0: DYNAMIC SIGNATURE-BASED FORWARD (PRIORITY)
        # =====================================================================
        # Try dynamic introspection first - handles SchNet, DimeNet, etc.
        # This is the most future-proof approach as it works with any signature
        # =====================================================================
        result = self._forward_with_dynamic_signature(batch, model, before_call)
        if result is not None:
            return result

        # =====================================================================
        # FALLBACK: STANDARD FORWARD STRATEGIES
        # =====================================================================
        # If dynamic signature fails, fall back to standard approaches
        # =====================================================================
        has_batch = hasattr(batch, "batch") and batch.batch is not None
        has_edge_attr = hasattr(batch, "edge_attr") and batch.edge_attr is not None
        has_edge_label_index = (
            hasattr(batch, "edge_label_index") and batch.edge_label_index is not None
        )

        # Determine whether to use edge features based on model configuration
        use_edge_features = self._should_use_edge_features(has_edge_attr)

        # Try the appropriate forward signature
        if use_edge_features and has_edge_attr:
            # Model is configured to use edge features
            return self._forward_with_edge_features(
                batch, has_batch, has_edge_label_index, model=model, before_call=before_call
            )
        else:
            # Model doesn't use edge features, or no edge_attr in data
            return self._forward_without_edge_features(
                batch,
                has_batch,
                has_edge_attr,
                has_edge_label_index,
                model=model,
                before_call=before_call,
            )

    def _should_use_edge_features(self, has_edge_attr: bool) -> bool:
        """
        Determine whether to pass edge_attr to the model.

        Decision logic:
        1. If model_info says uses_edge_features=True, use them (if available)
        2. If model_info says uses_edge_features=False, don't use them
        3. If unknown (None), default to False (safer for most models)

        Args:
            has_edge_attr: Whether batch has edge_attr attribute

        Returns:
            True if edge features should be passed to model
        """
        if not has_edge_attr:
            # No edge features in data, can't use them
            return False

        if self._uses_edge_features is True:
            # Model is configured to use edge features
            return True
        elif self._uses_edge_features is False:
            # Model explicitly does not use edge features
            return False
        else:
            # Unknown (None) - default to not using edge features
            # This is the safer default as most models (GCN, GraphSAGE)
            # don't support multi-dimensional edge_attr
            logger.debug("No model_info provided, defaulting to not using edge features")
            return False

    def _forward_with_edge_features(
        self,
        batch: Data | Batch,
        has_batch: bool,
        has_edge_label_index: bool = False,
        *,
        model: nn.Module | None = None,
        before_call: Callable[[], None] | None = None,
    ) -> torch.Tensor:
        """
        Execute forward pass WITH edge features.

        Tries multiple signatures for models that use edge features:
        1. Positional: model(x, edge_index, edge_attr, batch=batch)
        2. Keyword: model(x, edge_index, edge_attr=edge_attr, batch=batch)
        3. Fallback without edge_attr (in case of misconfiguration)
        4. Final fallback: model(batch)

        For link prediction tasks (when edge_label_index exists):
        - Passes edge_label_index to model for correct edge decoding
        - EdgeLevelModelWrapper uses this to decode only labeled edges

        For heterogeneous ensembles (containing 3D models like SchNet):
        - Passes z and pos in kwargs so ensemble can forward to 3D models

        Args:
            batch: PyG Data or Batch object
            has_batch: Whether batch object has batch assignment
            has_edge_label_index: Whether batch has edge_label_index (link prediction)

        Returns:
            Model output tensor
        """
        # Build kwargs for optional parameters (PA-1d: graph count for MILIA wrappers/ensembles)
        extra_kwargs = self._num_graphs_kwargs(batch)

        # Link prediction support
        if has_edge_label_index:
            extra_kwargs["edge_label_index"] = batch.edge_label_index

        # 3D model support for heterogeneous ensembles
        # Only pass z and pos to models that can accept them:
        # - ParallelEnsemble (has **kwargs in forward signature)
        # - 3D models like SchNet (have z and pos in forward signature)
        # Standard GNN models (GCN, GAT, etc.) do NOT accept z/pos and will error
        model_accepts_3d_params = self._model_accepts_3d_params()
        if model_accepts_3d_params:
            if hasattr(batch, "z") and batch.z is not None:
                extra_kwargs["z"] = batch.z
            if hasattr(batch, "pos") and batch.pos is not None:
                extra_kwargs["pos"] = batch.pos

        # Calling conventions in preference order; the runner falls back only on a signature
        # mismatch (TypeError) and surfaces any other error unmasked (PA-5 / F44).
        batch_kw = {"batch": batch.batch} if has_batch else {}
        model = self.model if model is None else model
        strategies: list[tuple[str, Any]] = [
            (
                "positional edge_attr",
                lambda: model(
                    batch.x, batch.edge_index, batch.edge_attr, **batch_kw, **extra_kwargs
                ),
            ),
            (
                "keyword edge_attr",
                lambda: model(
                    batch.x, batch.edge_index, edge_attr=batch.edge_attr, **batch_kw, **extra_kwargs
                ),
            ),
            (  # misconfiguration recovery
                "no edge_attr",
                lambda: model(batch.x, batch.edge_index, **batch_kw, **extra_kwargs),
            ),
            ("batch object", lambda: model(batch)),
        ]
        return self._call_forward_strategies(
            strategies, "model configured for edge features", before_call
        )

    def _forward_without_edge_features(
        self,
        batch: Data | Batch,
        has_batch: bool,
        has_edge_attr: bool,
        has_edge_label_index: bool = False,
        *,
        model: nn.Module | None = None,
        before_call: Callable[[], None] | None = None,
    ) -> torch.Tensor:
        """
        Execute forward pass WITHOUT edge features.

        Primary path for most GNN models (GCN, GraphSAGE, GIN, etc.)

        Tries:
        1. Basic: model(x, edge_index, batch=batch)
        2. With edge_attr as fallback (if model actually needs it)
        3. Final fallback: model(batch)

        For link prediction tasks (when edge_label_index exists):
        - Passes edge_label_index to model for correct edge decoding
        - EdgeLevelModelWrapper uses this to decode only labeled edges

        For heterogeneous ensembles (containing 3D models like SchNet):
        - Passes z and pos in kwargs so ensemble can forward to 3D models

        Args:
            batch: PyG Data or Batch object
            has_batch: Whether batch object has batch assignment
            has_edge_attr: Whether edge_attr exists in batch
            has_edge_label_index: Whether batch has edge_label_index (link prediction)

        Returns:
            Model output tensor
        """
        # Build kwargs for optional parameters (PA-1d: graph count for MILIA wrappers/ensembles)
        extra_kwargs = self._num_graphs_kwargs(batch)

        # Link prediction support
        if has_edge_label_index:
            extra_kwargs["edge_label_index"] = batch.edge_label_index

        # 3D model support for heterogeneous ensembles
        # Only pass z and pos to models that can accept them:
        # - ParallelEnsemble (has **kwargs in forward signature)
        # - 3D models like SchNet (have z and pos in forward signature)
        # Standard GNN models (GCN, GAT, etc.) do NOT accept z/pos and will error
        model_accepts_3d_params = self._model_accepts_3d_params()
        if model_accepts_3d_params:
            if hasattr(batch, "z") and batch.z is not None:
                extra_kwargs["z"] = batch.z
            if hasattr(batch, "pos") and batch.pos is not None:
                extra_kwargs["pos"] = batch.pos

        # Calling conventions in preference order; the runner falls back only on a signature
        # mismatch (TypeError) and surfaces any other error unmasked (PA-5 / F44).
        batch_kw = {"batch": batch.batch} if has_batch else {}
        model = self.model if model is None else model
        strategies: list[tuple[str, Any]] = [
            (
                "basic signature",
                lambda: model(batch.x, batch.edge_index, **batch_kw, **extra_kwargs),
            )
        ]
        if has_edge_attr:  # model might need edge_attr despite metadata
            strategies.append(
                (
                    "with edge_attr",
                    lambda: model(
                        batch.x, batch.edge_index, batch.edge_attr, **batch_kw, **extra_kwargs
                    ),
                )
            )
        strategies.append(("batch object", lambda: model(batch)))
        return self._call_forward_strategies(
            strategies, "model not using edge features", before_call
        )

    def _is_edge_level_task(self) -> bool:
        """
        Determine if current task is edge-level.

        Edge-level tasks predict properties of edges rather than nodes or graphs.
        These tasks require special target handling:
        - link_prediction: Uses batch.edge_label
        - edge_regression: Uses batch.edge_value or batch.edge_y

        Returns:
            True if task_type indicates an edge-level task

        Example:
            >>> trainer._task_type = 'link_prediction'
            >>> trainer._is_edge_level_task()
            True

            >>> trainer._task_type = 'graph_regression'
            >>> trainer._is_edge_level_task()
            False
        """
        if self._task_type is None:
            return False

        task_lower = self._task_type.lower()

        # Explicit edge-level task types
        edge_level_tasks = ["link_prediction", "edge_regression"]

        if task_lower in edge_level_tasks:
            return True

        # Future-proof: any task starting with 'link_' or 'edge_'
        return task_lower.startswith("link_") or task_lower.startswith("edge_")

    def _is_graph_level_task(self) -> bool:
        """
        Determine if current task is graph-level.

        Graph-level tasks predict properties of entire graphs rather than
        individual nodes or edges. These tasks may require special target
        handling when multi-target y is flattened by PyG batching.

        Returns:
            True if task_type indicates a graph-level task

        Example:
            >>> trainer._task_type = 'graph_regression'
            >>> trainer._is_graph_level_task()
            True

            >>> trainer._task_type = 'node_classification'
            >>> trainer._is_graph_level_task()
            False
        """
        if self._task_type is None:
            return False

        task_lower = self._task_type.lower()

        # Explicit graph-level task types
        graph_level_tasks = ["graph_regression", "graph_classification"]

        if task_lower in graph_level_tasks:
            return True

        # Future-proof: any task starting with 'graph_'
        return task_lower.startswith("graph_")

    @staticmethod
    def _target_like(output: Any, target: Any) -> Any:
        """``target`` with ``output``'s shape when it holds one value per output row.

        One value per row stored as ``[rows]`` against a ``[rows, 1]`` output (one target, any
        level, a task type recorded or not) becomes ``[rows, 1]``: the same values in the same
        order. Any other shape is left for ``_loss`` to check against the task's kind.
        """
        if (
            isinstance(output, torch.Tensor)
            and isinstance(target, torch.Tensor)
            and target.is_floating_point()
            and output.dim() == target.dim() + 1
            and output.size(-1) == 1
            and output.shape[:-1] == target.shape
        ):
            return target.unsqueeze(-1)
        return target

    def _loss(
        self, output: torch.Tensor, target: torch.Tensor, weighted_batch: Any = None
    ) -> torch.Tensor:
        """The loss of ``output`` against ``target``, whose shapes must fit the task's kind.

        With ``weighted_batch`` (training under ``sample_weighting``), the batch's per-molecule
        weighted mean squared error (``SampleWeighting.loss``) instead of ``loss_fn``.

        - regression (graph, node, edge) and link prediction: equal shapes. PyTorch's
          element-wise losses broadcast operands of different shapes (with a warning), which
          for ``[batch, 1]`` against ``[batch]`` compares every output with every target.
        - classification (graph, node, edge): ``[rows, classes]`` scores and ``[rows]`` integer
          class indices (``CrossEntropyLoss``), with as many classes as the data preparation
          made (``model_info["num_classes_override"]``).

        Anything else is refused, naming the task and both shapes, before the loss is computed.
        """
        task = (self._task_type or "").lower()
        if isinstance(output, torch.Tensor) and isinstance(target, torch.Tensor):
            problem = None
            if task in REGRESSION_TASKS or task == "link_prediction":
                if output.shape != target.shape:
                    problem = "they are compared element by element"
            elif not task:
                # No task type recorded (a Trainer built without model_info): the kind follows
                # from the target, float values compared element by element, integer class
                # indices against [rows, classes] scores
                if target.is_floating_point():
                    if output.shape != target.shape:
                        problem = "they are compared element by element"
                elif output.dim() != target.dim() + 1 or output.size(0) != target.size(0):
                    problem = "class indices take [rows, classes] scores"
            elif task in CLASSIFICATION_TASKS:
                classes = self.model_info.get("num_classes_override")
                if (
                    output.dim() != 2
                    or target.dim() != 1
                    or output.size(0) != target.size(0)
                    or target.is_floating_point()
                ):
                    problem = (
                        "a classification takes [rows, classes] scores and [rows] class indices"
                    )
                elif classes is not None and output.size(1) != classes:
                    problem = f"the data has {classes} classes"
            if problem is not None:
                raise TrainingError(
                    f"{self._task_type}: the model output has shape {list(output.shape)} and "
                    f"the target {list(target.shape)} ({target.dtype}); {problem}"
                )
        if weighted_batch is not None and self.sample_weighting is not None:
            return self.sample_weighting.loss(output, target, weighted_batch)
        return self.loss_fn(output, target)

    def _get_target(self, batch: Data | Batch) -> torch.Tensor:
        """
        Get appropriate target tensor based on task type.

        Intelligently selects the correct target attribute from the batch:
        - Node-level tasks: batch.y (node labels/values)
        - Graph-level tasks: batch.y (graph labels/values)
        - Link prediction: batch.edge_label (binary edge labels)
        - Edge regression: batch.edge_value or batch.edge_y (edge values)

        Args:
            batch: PyG Data or Batch object containing graph data

        Returns:
            Target tensor appropriate for the current task type

        Example:
            >>> # For link prediction
            >>> trainer._task_type = 'link_prediction'
            >>> target = trainer._get_target(batch)  # Returns batch.edge_label

            >>> # For graph regression
            >>> trainer._task_type = 'graph_regression'
            >>> target = trainer._get_target(batch)  # Returns batch.y
        """

        if not self._is_edge_level_task():
            # Node-level and graph-level tasks use batch.y
            target = batch.y

            # ================================================================
            # TARGET SELECTION: Apply selection BEFORE reshaping
            # ================================================================
            # DYNAMIC: Works with any selection indices
            # PRODUCTION-READY: Handles all tensor shapes
            # FUTURE-PROOF: Selection logic isolated in helper method
            # ================================================================
            if self._target_indices is not None and target is not None:
                target = self._apply_target_selection(target, batch)

            # Handle graph-level multi-target: reshape from [batch*targets] to [batch, targets]
            #
            # WHY THIS IS NEEDED (REGRESSION ONLY):
            # PyG concatenates graph-level y along dim 0 during batching, so for 32 graphs
            # with 8 targets each:
            #   - Each graph has y.shape = [8] (1D tensor with 8 values)
            #   - PyG batching concatenates: batch.y.shape = [32*8] = [256]
            #   - Model outputs: [32, 8]
            #   - Need to reshape target: [256] -> [32, 8] to match model output
            #
            # CLASSIFICATION BEHAVIOR:
            # For classification tasks with discretized targets:
            #   - Each graph has y = scalar (class index, 0-dim tensor)
            #   - PyG batching: scalars are unsqueezed then concatenated -> [batch_size]
            #   - Model outputs: [batch_size, num_classes] (logits)
            #   - CrossEntropyLoss expects: input [N, C], target [N]
            #   - NO RESHAPE NEEDED - target [batch_size] is already correct
            #
            # NOTE: After target selection, num_targets = len(selected_indices)
            #
            # One rule for every number of targets T >= 1, one target included: the model
            # outputs [batch, T], so the target is [batch, T]. A [batch] target against a
            # [batch, 1] output would broadcast in the loss to [batch, batch] (every prediction
            # compared with every target of its batch).
            #
            # CONDITIONS (ALL must be true to reshape):
            # 1. Task is graph-level (not node-level or edge-level)
            # 2. NOT a classification task (classification targets are already [batch])
            # 3. out_channels >= 1 is known
            # 4. target exists and is 1D (flattened by PyG batching)
            # 5. batch.num_graphs is available (batched data)
            # A size other than num_graphs * num_targets is refused (a data/config mismatch).
            if (
                self._is_graph_level_task()
                and not self._is_classification_task  # Don't reshape classification targets
                and self._out_channels is not None
                and self._out_channels >= 1
                and target is not None
                and target.dim() == 1
                and hasattr(batch, "num_graphs")
                and batch.num_graphs is not None
            ):
                num_graphs = batch.num_graphs
                num_targets = self._out_channels  # This is now the SELECTED count
                expected_size = num_graphs * num_targets

                if target.size(0) != expected_size:
                    raise TrainingError(
                        f"The batch holds {target.size(0)} graph-level target values for "
                        f"{num_graphs} graphs and {num_targets} target(s) per graph (expected "
                        f"{expected_size}): the data and the model's out_channels disagree"
                    )
                target = target.view(num_graphs, num_targets)
                logger.debug(
                    f"Reshaped graph-level targets: [{expected_size}] -> "
                    f"[{num_graphs}, {num_targets}]"
                )

            # For classification: target should already be [batch_size] with class indices
            # Log for debugging if classification task detected
            if (
                self._is_classification_task
                and self._is_graph_level_task()
                and target is not None
                and hasattr(batch, "num_graphs")
            ):
                logger.debug(
                    f"Classification task: target shape [{target.size(0)}] "
                    f"(class indices for {batch.num_graphs} graphs, no reshape needed)"
                )

            return target

        task_lower = self._task_type.lower()

        if task_lower == "link_prediction":
            # Link prediction uses edge_label (binary: 0 or 1)
            if hasattr(batch, "edge_label") and batch.edge_label is not None:
                return batch.edge_label.float()  # BCEWithLogitsLoss expects float
            else:
                logger.warning(
                    "link_prediction task but batch.edge_label not found. Falling back to batch.y"
                )
                return batch.y

        elif task_lower == "edge_regression":
            # Edge regression: edge_y, which data preparation writes from the selected columns
            # of the edge targets (an edge_value the data may also carry is not selected)
            if hasattr(batch, "edge_y") and batch.edge_y is not None:
                return batch.edge_y
            elif hasattr(batch, "edge_value") and batch.edge_value is not None:
                return batch.edge_value
            else:
                logger.warning(
                    "edge_regression task but batch.edge_value/edge_y not found. "
                    "Falling back to batch.y"
                )
                return batch.y

        elif task_lower == "edge_classification":
            # Edge classification uses edge_y (class indices from DiscretizeTargets)
            # or edge_label (if already integer labels)
            if hasattr(batch, "edge_y") and batch.edge_y is not None:
                target = batch.edge_y
                # Flatten if needed - edge_y should be [num_edges] for cross_entropy
                if target.dim() > 1:
                    target = target.squeeze(-1)

                # Validate edge_y size matches edge_index size
                # This is critical for edge-level predictions
                num_target_edges = target.size(0)
                num_batch_edges = batch.edge_index.size(1) if hasattr(batch, "edge_index") else None

                if num_batch_edges is not None and num_target_edges != num_batch_edges:
                    logger.warning(
                        f"edge_classification: edge_y has {num_target_edges} values but "
                        f"edge_index has {num_batch_edges} edges. This indicates a data "
                        f"inconsistency - edge_y and edge_index should have matching counts. "
                        f"The model will predict on edge_index edges, but targets come from edge_y. "
                        f"Ensure edge_y was extracted from the same edge set as edge_index."
                    )

                return target.long()  # CrossEntropyLoss expects LongTensor
            elif hasattr(batch, "edge_label") and batch.edge_label is not None:
                return batch.edge_label.long()
            else:
                logger.warning(
                    "edge_classification task but batch.edge_y/edge_label not found. "
                    "Falling back to batch.y"
                )
                return batch.y
                return batch.y

        # Fallback for any other edge-level task (future-proofing)
        if hasattr(batch, "edge_label") and batch.edge_label is not None:
            return batch.edge_label.float()
        elif hasattr(batch, "edge_value") and batch.edge_value is not None:
            return batch.edge_value
        else:
            return batch.y

    def _apply_target_selection(self, target: torch.Tensor, batch: Data | Batch) -> torch.Tensor:
        """
        Apply target selection to extract specified target columns.

        DYNAMIC: Handles both 1D (flattened) and 2D tensors
        PRODUCTION-READY: Comprehensive shape handling with logging
        FUTURE-PROOF: Isolated selection logic, easy to extend

        Args:
            target: Original target tensor (batch.y)
            batch: Batch object for metadata access

        Returns:
            Selected target tensor with only specified columns
        """
        indices = self._target_indices

        if target is None or indices is None:
            return target

        # ====================================================================
        # CLASSIFICATION BYPASS: Skip target selection for classification tasks
        # ====================================================================
        # For classification tasks (graph_classification, node_classification):
        # - Targets are class indices (scalars), NOT multi-target arrays
        # - Target selection was already done during discretization via target_column
        # - Shape is [batch_size] with class indices, not [batch_size * num_targets]
        # - No selection needed here - return target as-is
        # ====================================================================
        if self._is_classification_task:
            logger.debug(
                f"Target selection skipped for classification task: "
                f"target shape {list(target.shape)} (class indices, no selection needed)"
            )
            return target

        # ====================================================================
        # ALREADY-EXTRACTED CHECK: Skip if data preparation already extracted
        # ====================================================================
        # For node/edge level tasks, data preparation (_prepare_node_level_data,
        # _prepare_edge_regression_data) extracts targets from source tensor and
        # assigns to y. In this case, y already has the correct shape matching
        # out_channels, and re-applying selection would fail (indices refer to
        # original source tensor columns, not the extracted y).
        #
        # Detection: If target's last dimension equals out_channels (selected count),
        # selection was already applied during data preparation.
        # ====================================================================
        num_selected = len(indices)
        target_last_dim = target.size(-1) if target.dim() > 1 else target.size(0)

        # Check if target already has the selected dimensions
        if target_last_dim == num_selected:
            # Additional check: if original had more columns, selection was applied
            original_total = self._original_out_channels or self._target_selection.get(
                "total_available"
            )
            if original_total is not None and original_total > num_selected:
                logger.debug(
                    f"Target selection skipped (already extracted by data preparation): "
                    f"target shape {list(target.shape)} matches out_channels={num_selected}"
                )
                return target

        # Get total number of original targets from selection info
        total_targets = self._original_out_channels or self._target_selection.get(
            "total_available", len(indices)
        )

        # Case 1: 2D tensor [batch, num_targets] - simple column selection
        if target.dim() == 2:
            selected = target[:, indices]
            logger.debug(
                f"Target selection (2D): {list(target.shape)} -> {list(selected.shape)} "
                f"[indices: {indices}]"
            )
            return selected

        # Case 2: 1D tensor [batch * num_targets] - flattened graph-level targets
        # PyG concatenates graph-level y during batching
        if target.dim() == 1 and hasattr(batch, "num_graphs") and batch.num_graphs is not None:
            num_graphs = batch.num_graphs
            expected_flat_size = num_graphs * total_targets

            if target.size(0) == expected_flat_size:
                # Reshape to [num_graphs, total_targets], select columns, then flatten
                reshaped = target.view(num_graphs, total_targets)
                selected = reshaped[:, indices]
                # Return flattened to match expected input for reshape logic
                result = selected.contiguous().view(-1)
                logger.debug(
                    f"Target selection (1D flattened): [{target.size(0)}] -> "
                    f"reshape [{num_graphs}, {total_targets}] -> "
                    f"select {indices} -> flatten [{result.size(0)}]"
                )
                return result
            else:
                # Size doesn't match expected - log warning
                logger.warning(
                    f"Target selection: 1D target size {target.size(0)} != "
                    f"expected {expected_flat_size} (num_graphs={num_graphs}, "
                    f"total_targets={total_targets}). Returning original."
                )
                return target

        # Case 3: 1D tensor without num_graphs - likely single sample
        if target.dim() == 1 and target.size(0) == total_targets:
            selected = target[indices]
            logger.debug(
                f"Target selection (1D single): [{target.size(0)}] -> [{selected.size(0)}]"
            )
            return selected

        # Fallback: return original if structure not recognized
        logger.warning(
            f"Target selection: unrecognized tensor structure "
            f"(shape={list(target.shape)}, dim={target.dim()}). Returning original."
        )
        return target

    def _prepare_target_for_metrics(self, target: torch.Tensor) -> torch.Tensor:
        """
        Prepare target tensor for metric computation with appropriate dtype.

        DYNAMIC: Automatically detects classification tasks requiring integer targets
        PRODUCTION-READY: Handles BCEWithLogitsLoss float targets vs TorchMetrics int targets
        FUTURE-PROOF: Task-aware conversion based on self._task_type

        Background:
            For binary classification tasks like link_prediction:
            - BCEWithLogitsLoss requires float targets (0.0 or 1.0)
            - TorchMetrics classification metrics (AUROC, Accuracy, etc.) require
              integer targets (torch.long with values 0 or 1)

            This method bridges the gap by converting float targets to long for metrics
            while keeping the original float targets for loss computation.

        Args:
            target: Target tensor (may be float for classification tasks)

        Returns:
            Target tensor with appropriate dtype for metrics:
            - For classification tasks: converted to torch.long
            - For regression tasks: unchanged (float)

        Example:
            >>> # link_prediction with float target [0., 1., 1., 0.]
            >>> metric_target = self._prepare_target_for_metrics(target)
            >>> # Returns tensor([0, 1, 1, 0], dtype=torch.int64)
        """
        if target is None:
            return target

        # Determine if this is a classification task requiring integer targets
        # Classification tasks include: link_prediction, *_classification
        is_classification = False

        if self._task_type is not None:
            task_lower = self._task_type.lower()
            is_classification = task_lower == "link_prediction" or "classification" in task_lower

        # Also check the explicit classification flag from model_info
        if self._is_classification_task:
            is_classification = True

        if is_classification and target.dtype in (torch.float32, torch.float64, torch.float16):
            # Convert float targets to long for classification metrics
            # This handles edge_label from RandomLinkSplit which is float
            return target.long()

        return target

    def _update_scheduler(self, val_metrics: dict[str, float], train_metrics: dict[str, float]):
        """Update learning rate scheduler."""
        try:
            if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                # ReduceLROnPlateau needs a metric
                metric = val_metrics.get("val_loss", train_metrics.get("train_loss"))
                if metric is not None:
                    self.scheduler.step(metric)
            else:
                # Other schedulers
                self.scheduler.step()

        except Exception as e:
            logger.warning(f"Scheduler update failed: {e}")

    def _log_epoch_summary(self, epoch: int, metrics: dict[str, Any]):
        """Log epoch summary."""
        summary_parts = [f"Epoch {epoch:3d}/{self.max_epochs}"]

        if "train_loss" in metrics:
            summary_parts.append(f"train_loss: {metrics['train_loss']:.6f}")

        if "val_loss" in metrics:
            summary_parts.append(f"val_loss: {metrics['val_loss']:.6f}")
            if metrics.get("is_best", False):
                summary_parts.append("(BEST)")

        if "epoch_time" in metrics:
            summary_parts.append(f"time: {metrics['epoch_time']:.2f}s")

        # Get current learning rate
        if self.optimizer:
            lr = self.optimizer.param_groups[0]["lr"]
            summary_parts.append(f"lr: {lr:.2e}")

        logger.info(" | ".join(summary_parts))

    def save_checkpoint(
        self,
        filepath: Path,
        hyper_parameters: dict[str, Any] | None = None,
        data_info: dict[str, Any] | None = None,
        **extra_data,
    ):
        """
        Save training checkpoint with model recreation metadata.

        Phase 1 Enhancement: Adds hyper_parameters and data_info for model
        recreation during inference, following PyTorch Lightning/Chemprop patterns.

        DYNAMIC: Saves COMPLETE hyper_parameters dict as-is. No hard-coded
                 parameter lists - ANY model parameters work without code changes.

        PRODUCTION-READY: Saves COMPLETE model_info from create_model_with_info()
                         which contains ALL runtime-computed information.

        FUTURE-PROOF: Uses version_info for checkpoint format versioning.
                      Backward compatible with v1.0 checkpoints (no hyper_parameters).

        Args:
            filepath: Path to save checkpoint
            hyper_parameters: Model recreation parameters (optional). When provided,
                enables loading the model for inference without external config.
                Should contain:
                - model_name: Registry name (e.g., "GCN", "GAT", "SchNet")
                - task_type: Task type (e.g., "graph_regression")
                - hyperparameters: COMPLETE hyperparameters dict passed to create_model()
                - model_info: COMPLETE model_info dict from create_model_with_info()
                If not provided, falls back to self.model_info if available.
            data_info: Data compatibility information (optional). Contains:
                - num_node_features: Number of node features model was trained with
                - num_edge_features: Number of edge features (if applicable)
                - requires_edge_features: Whether model requires edge features
                - requires_pos: Whether model requires 3D positions (e.g., SchNet)
            **extra_data: Additional data to save

        Example:
            >>> # Basic save (backward compatible)
            >>> trainer.save_checkpoint(Path("checkpoint.pt"))
            >>>
            >>> # Save with full model recreation metadata (recommended)
            >>> trainer.save_checkpoint(
            ...     Path("checkpoint.pt"),
            ...     hyper_parameters={
            ...         'model_name': 'GCN',
            ...         'task_type': 'graph_regression',
            ...         'hyperparameters': {'hidden_channels': 64, 'num_layers': 3},
            ...         'model_info': model_info,  # From create_model_with_info()
            ...     },
            ...     data_info={
            ...         'num_node_features': 16,
            ...         'num_edge_features': 4,
            ...     }
            ... )
        """
        try:
            # =================================================================
            # TRAINING STATE (Existing fields - unchanged for backward compat)
            # =================================================================
            checkpoint = {
                "epoch": self.current_epoch,
                "global_step": self.global_step,
                # PA-1e: unwrapped → keys loadable by an uncompiled model
                "model_state_dict": self.unwrapped_model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "metrics_history": dict(self.metrics_history),
                "best_val_loss": self.best_val_loss,
            }

            if self.scheduler is not None:
                checkpoint["scheduler_state_dict"] = self.scheduler.state_dict()

            # =================================================================
            # MODEL RECREATION METADATA (Phase 1 Enhancement)
            # =================================================================
            # DYNAMIC: If hyper_parameters not explicitly provided, construct
            # from self.model_info (which contains complete model metadata)
            # This ensures checkpoints are self-contained for inference
            # =================================================================
            # CRITICAL FIX: Save hyperparameters at BOTH locations:
            # 1. 'hyperparameters' - Direct location (expected by model_loader)
            # 2. 'model_info.hyperparameters_values' - Existing location (backward compat)
            # =================================================================
            if hyper_parameters is not None:
                # Use explicitly provided hyper_parameters
                checkpoint["hyper_parameters"] = hyper_parameters
            elif self.model_info:
                # Construct from stored model_info (DYNAMIC - uses whatever is stored)
                # Extract actual hyperparameters values for model recreation
                hyperparams_values = self.model_info.get("hyperparameters_values", {})

                checkpoint["hyper_parameters"] = {
                    "model_name": self.model_info.get("name"),
                    "task_type": self.model_info.get("task_type"),
                    # CRITICAL: Save hyperparameters at expected location for model_loader
                    "hyperparameters": hyperparams_values,
                    # Store COMPLETE model_info for all runtime-computed values
                    "model_info": self.model_info,
                    # Store target_selection_config if applicable
                    "target_selection_config": self.model_info.get("target_selection"),
                }
            else:
                # No model_info available - v1.0 compatible checkpoint
                checkpoint["hyper_parameters"] = {}

            # =================================================================
            # DATA COMPATIBILITY INFO (Phase 1 Enhancement)
            # =================================================================
            # PRODUCTION-READY: Enables validation before loading for inference
            # =================================================================
            if data_info is not None:
                checkpoint["data_info"] = data_info
            else:
                # Construct minimal data_info from model_info if available
                checkpoint["data_info"] = {
                    "requires_edge_features": self.model_info.get("requires_edge_features", False)
                    if self.model_info
                    else False,
                    "uses_edge_features": self.model_info.get("uses_edge_features", False)
                    if self.model_info
                    else False,
                    # As ModelCheckpoint writes them: featurization and the pre-transforms
                    # inference applies to raw inputs (pre_transform_record.py)
                    "structural_features_config": self.model_info.get(
                        "structural_features_config", {}
                    )
                    if self.model_info
                    else {},
                    "input_transforms": self.model_info.get("input_transforms")
                    if self.model_info
                    else None,
                    "explicit_hydrogens": self.model_info.get("explicit_hydrogens")
                    if self.model_info
                    else None,
                    "qm_input_features": self.model_info.get("qm_input_features")
                    if self.model_info
                    else None,
                    "qm_input_sources": self.model_info.get("qm_input_sources")
                    if self.model_info
                    else None,
                    "molecule_creation": self.model_info.get("molecule_creation")
                    if self.model_info
                    else None,
                    "input_filters": self.model_info.get("input_filters")
                    if self.model_info
                    else None,
                }

            # =================================================================
            # VERSION INFO (Phase 1 Enhancement)
            # =================================================================
            # FUTURE-PROOF: Enables format versioning for backward compatibility
            # =================================================================
            try:
                import torch_geometric

                pyg_version = torch_geometric.__version__
            except (ImportError, AttributeError):
                pyg_version = "unknown"

            checkpoint["version_info"] = {
                "checkpoint_format_version": "2.0",
                "pytorch_version": torch.__version__,
                "pyg_version": pyg_version,
                "created_at": datetime.now().isoformat(),
            }
            if self.run_info is not None:
                checkpoint["run_info"] = self.run_info
            if self.target_scaler is not None:
                checkpoint["target_scaler"] = self.target_scaler
            if self.input_reference is not None:
                checkpoint["input_reference"] = self.input_reference

            # =================================================================
            # EXTRA DATA (Existing - unchanged)
            # =================================================================
            checkpoint.update(extra_data)

            # Save checkpoint
            torch.save(checkpoint, filepath)
            logger.info(f"Checkpoint saved: {filepath} (format v2.0)")

        except Exception as e:
            raise CheckpointError(f"Failed to save checkpoint: {e}") from e

    def load_checkpoint(self, filepath: Path, *, weights_only: bool = True) -> dict[str, Any]:
        """
        Load training checkpoint with v2.0 format support.

        Phase 1 Enhancement: Handles both v1.0 (legacy) and v2.0 (enhanced)
        checkpoint formats with full backward compatibility.

        DYNAMIC: Automatically detects checkpoint format version.
        PRODUCTION-READY: Logs format version and provides clear warnings for legacy checkpoints.
        FUTURE-PROOF: Version-aware loading enables smooth upgrades.

        Args:
            filepath: Path to checkpoint file
            weights_only: Restricted unpickling (default). Pass False only for a file you trust
                (see ``milia_pipeline.models.checkpoint_io``).

        Returns:
            Dictionary with extra data from checkpoint, including:
            - hyper_parameters: Model recreation parameters (v2.0 only)
            - data_info: Data compatibility information (v2.0 only)
            - version_info: Checkpoint format version info (v2.0 only)
            - Any other extra data saved with the checkpoint

        Example:
            >>> extra = trainer.load_checkpoint(Path("checkpoint.pt"))
            >>> if 'hyper_parameters' in extra:
            ...     print(f"Model: {extra['hyper_parameters'].get('model_name')}")
        """
        try:
            checkpoint = load_checkpoint_file(
                filepath, map_location=self.device, weights_only=weights_only
            )

            # =================================================================
            # DETECT CHECKPOINT FORMAT VERSION
            # =================================================================
            version_info = checkpoint.get("version_info", {})
            format_version = version_info.get("checkpoint_format_version", "1.0")

            if format_version == "1.0":
                logger.warning(
                    f"Loading v1.0 checkpoint from {filepath}. "
                    "This checkpoint does not contain model recreation metadata. "
                    "For inference without external config, re-save with v2.0 format."
                )
            else:
                logger.debug(f"Loading v{format_version} checkpoint from {filepath}")

            # =================================================================
            # LOAD TRAINING STATE (Unchanged - backward compatible)
            # =================================================================
            # PA-1e: into the unwrapped module (shares parameters with a compiled wrapper)
            self.unwrapped_model.load_state_dict(checkpoint["model_state_dict"])
            self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

            if "scheduler_state_dict" in checkpoint and self.scheduler is not None:
                self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

            self.current_epoch = checkpoint.get("epoch", 0)
            self.global_step = checkpoint.get("global_step", 0)
            self.best_val_loss = checkpoint.get("best_val_loss", float("inf"))
            # The training split's target scaler (resume keeps the statistics trained with)
            if checkpoint.get("target_scaler") is not None:
                self.target_scaler = checkpoint["target_scaler"]
            if checkpoint.get("input_reference") is not None:
                self.input_reference = checkpoint["input_reference"]
            self.metrics_history = defaultdict(list, checkpoint.get("metrics_history", {}))

            # =================================================================
            # RESTORE MODEL_INFO FROM CHECKPOINT (v2.0 Enhancement)
            # =================================================================
            # DYNAMIC: If checkpoint has hyper_parameters with model_info,
            # update self.model_info to maintain consistency
            # =================================================================
            hyper_params = checkpoint.get("hyper_parameters", {})
            if "model_info" in hyper_params and hyper_params["model_info"]:
                # Merge with existing model_info (checkpoint takes precedence)
                if self.model_info:
                    self.model_info.update(hyper_params["model_info"])
                else:
                    self.model_info = hyper_params["model_info"]
                logger.debug("Restored model_info from checkpoint")

            logger.info(f"Checkpoint loaded: {filepath} (format v{format_version})")

            # =================================================================
            # RETURN EXTRA DATA (Including new v2.0 fields)
            # =================================================================
            # For v2.0: includes hyper_parameters, data_info, version_info
            # For v1.0: only includes any custom extra_data that was saved
            # =================================================================
            core_keys = {
                "epoch",
                "global_step",
                "model_state_dict",
                "optimizer_state_dict",
                "scheduler_state_dict",
                "metrics_history",
                "best_val_loss",
            }
            extra_keys = set(checkpoint.keys()) - core_keys
            return {k: checkpoint[k] for k in extra_keys}

        except Exception as e:
            raise CheckpointError(f"Failed to load checkpoint: {e}") from e

    # =========================================================================
    # CHECKPOINT UTILITIES (Phase 1 Enhancement)
    # =========================================================================

    @staticmethod
    def get_checkpoint_info(filepath: Path, *, weights_only: bool = True) -> dict[str, Any]:
        """
        Get information about a checkpoint without loading the model.

        DYNAMIC: Returns whatever metadata is in the checkpoint.
        PRODUCTION-READY: Safe to call without model/optimizer instances.
        FUTURE-PROOF: Works with any checkpoint format version.

        Args:
            filepath: Path to checkpoint file
            weights_only: Restricted unpickling (default). Pass False only for a file you trust.

        Returns:
            Dictionary with checkpoint information:
            - format_version: Checkpoint format version ('1.0' or '2.0')
            - is_v2: Whether checkpoint has v2.0 metadata
            - epoch: Training epoch when checkpoint was saved
            - best_val_loss: Best validation loss at checkpoint time
            - model_name: Model name (v2.0 only)
            - task_type: Task type (v2.0 only)
            - hyper_parameters: Full hyper_parameters dict (v2.0 only)
            - data_info: Data compatibility info (v2.0 only)
            - version_info: Version information (v2.0 only)

        Example:
            >>> info = Trainer.get_checkpoint_info(Path("model.pt"))
            >>> print(f"Format: v{info['format_version']}")
            >>> if info['is_v2']:
            ...     print(f"Model: {info['model_name']}")
        """
        checkpoint = load_checkpoint_file(filepath, map_location="cpu", weights_only=weights_only)

        version_info = checkpoint.get("version_info", {})
        format_version = version_info.get("checkpoint_format_version", "1.0")
        hyper_params = checkpoint.get("hyper_parameters", {})

        return {
            "format_version": format_version,
            "is_v2": format_version >= "2.0",
            "epoch": checkpoint.get("epoch", 0),
            "best_val_loss": checkpoint.get("best_val_loss", None),
            "model_name": hyper_params.get("model_name")
            or hyper_params.get("model_info", {}).get("name"),
            "task_type": hyper_params.get("task_type")
            or hyper_params.get("model_info", {}).get("task_type"),
            "hyper_parameters": hyper_params,
            "data_info": checkpoint.get("data_info", {}),
            "version_info": version_info,
        }

    @staticmethod
    def is_v2_checkpoint(filepath: Path) -> bool:
        """
        Check if a checkpoint uses v2.0 format.

        Args:
            filepath: Path to checkpoint file

        Returns:
            True if checkpoint has v2.0 metadata, False otherwise

        Example:
            >>> if Trainer.is_v2_checkpoint(Path("model.pt")):
            ...     print("Checkpoint can be loaded for inference without config")
        """
        try:
            checkpoint = load_checkpoint_file(filepath, map_location="cpu")
            version_info = checkpoint.get("version_info", {})
            format_version = version_info.get("checkpoint_format_version", "1.0")
            return format_version >= "2.0"
        except Exception:
            return False

    # =========================================================================
    # RESULTS SAVING (Phase 5 Refactor)
    # =========================================================================

    def save_results(
        self,
        output_dir: str | Path,
        results: dict[str, Any],
        save_checkpoint: bool = True,
        checkpoint_filename: str = "final_model.pt",
        results_filename: str = "training_results.json",
    ) -> dict[str, Path]:
        """
        Save training results and optionally final checkpoint.

        DYNAMIC: Handles any results dictionary structure
        PRODUCTION-READY: Comprehensive error handling, JSON serialization
        FUTURE-PROOF: Extensible via additional kwargs, returns saved paths

        Args:
            output_dir: Directory to save results (created if doesn't exist)
            results: Training results dictionary from fit()
            save_checkpoint: Whether to save final model checkpoint (default: True)
            checkpoint_filename: Filename for checkpoint (default: 'final_model.pt')
            results_filename: Filename for results JSON (default: 'training_results.json')

        Returns:
            Dict with paths to saved files:
            - 'results_path': Path to training_results.json
            - 'checkpoint_path': Path to checkpoint (if save_checkpoint=True)

        Raises:
            CheckpointError: If checkpoint saving fails
            IOError: If results file cannot be written

        Example:
            >>> results = trainer.fit()
            >>> saved_paths = trainer.save_results(
            ...     output_dir='./training_output',
            ...     results=results
            ... )
            >>> print(f"Results saved to: {saved_paths['results_path']}")
        """
        import json

        # Ensure output directory exists
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        saved_paths = {}

        # Save checkpoint if requested
        if save_checkpoint:
            checkpoint_path = output_path / checkpoint_filename
            self.save_checkpoint(checkpoint_path)
            saved_paths["checkpoint_path"] = checkpoint_path
            logger.info(f"Final checkpoint saved: {checkpoint_path}")

        # Convert results to JSON-serializable format
        serializable_results = self._make_json_serializable(results)

        # Add metadata
        serializable_results["_metadata"] = {
            "saved_at": datetime.now().isoformat(),
            "epochs_completed": self.current_epoch,
            "best_val_loss": self.best_val_loss,
            "device": str(self.device),
        }

        # Save results JSON
        results_path = output_path / results_filename
        try:
            with open(results_path, "w") as f:
                json.dump(serializable_results, f, indent=2)
            saved_paths["results_path"] = results_path
            logger.info(f"Training results saved: {results_path}")
        except Exception as e:
            raise OSError(f"Failed to save training results: {e}") from e

        return saved_paths

    def _make_json_serializable(self, obj: Any) -> Any:
        """
        Recursively convert object to JSON-serializable format.

        DYNAMIC: Handles nested dicts, lists, and various types
        PRODUCTION-READY: Safe fallback to string for unknown types
        FUTURE-PROOF: Extensible type handling

        Args:
            obj: Object to convert

        Returns:
            JSON-serializable version of object
        """
        if obj is None:
            return None
        elif isinstance(obj, (bool, int, float, str)):
            return obj
        elif isinstance(obj, (list, tuple)):
            return [self._make_json_serializable(item) for item in obj]
        elif isinstance(obj, dict):
            return {str(k): self._make_json_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, Path):
            return str(obj)
        elif isinstance(obj, datetime):
            return obj.isoformat()
        elif hasattr(obj, "item"):
            # Handle numpy/torch scalars
            return obj.item()
        elif hasattr(obj, "tolist"):
            # Handle numpy/torch arrays
            return obj.tolist()
        else:
            # Fallback: convert to string
            return str(obj)

    # =========================================================================
    # CALLBACK HOOKS
    # =========================================================================

    def _on_train_begin(self):
        """Call on_train_begin for all callbacks."""
        for callback in self.callbacks:
            try:
                callback.on_train_begin(self)
            except Exception as e:
                logger.warning(f"Callback {callback.__class__.__name__}.on_train_begin failed: {e}")

    def _on_epoch_end(self, metrics: dict[str, float]):
        for callback in self.callbacks:
            try:
                callback.on_epoch_end(self, self.current_epoch, metrics)
            except Exception as e:
                # Don't catch optuna.TrialPruned - let it propagate!
                if _is_trial_pruned(e):
                    raise
                logger.warning(f"Callback {callback.__class__.__name__}.on_epoch_end failed: {e}")

    def _on_train_end(self):
        """Call on_train_end for all callbacks."""
        for callback in self.callbacks:
            try:
                callback.on_train_end(self)
            except Exception as e:
                logger.warning(f"Callback {callback.__class__.__name__}.on_train_end failed: {e}")

    def _should_stop(self) -> bool:
        """
        Check if training should stop (from callbacks).

        Handles both method-based should_stop (e.g., EarlyStopping)
        and property-based should_stop (for compatibility).
        """
        for callback in self.callbacks:
            try:
                if hasattr(callback, "should_stop"):
                    # Get the should_stop attribute
                    should_stop_attr = callback.should_stop

                    # Handle both methods and properties
                    if callable(should_stop_attr):
                        # It's a method - call it
                        if should_stop_attr():
                            return True
                    else:
                        # It's a property (already evaluated to bool) - use directly
                        if should_stop_attr:
                            return True
            except Exception as e:
                logger.warning(f"Callback {callback.__class__.__name__}.should_stop failed: {e}")
        return False


# =============================================================================
# MODULE INITIALIZATION
# =============================================================================

logger.info("trainer module loaded")
