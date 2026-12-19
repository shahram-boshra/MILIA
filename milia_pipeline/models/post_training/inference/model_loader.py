"""
Model Loader

Load trained models from checkpoints for inference.
DYNAMIC, PRODUCTION-READY, FUTURE-PROOF implementation.

Dependency Injection Pattern:
- All path resolution requires explicit `working_root_dir: Path` parameter
- No hidden config loading (Service Locator anti-pattern removed)
- Follows CallbackFactory pattern from models/training/callbacks.py

Author: MILIA Team
Version: 1.1.0
"""

import logging
from dataclasses import replace
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from milia_pipeline.exceptions import CheckpointError
from milia_pipeline.models.task_spec import task_names

from ...call_plan import CallPlan, call_plan, follow_edge_feature_record
from ...factory.model_factory import get_factory
from ...prediction_head import as_trained_head, unheaded_networks
from ..checkpoint.checkpoint_manager import CheckpointManager

logger = logging.getLogger(__name__)


def _as_trained_readout(
    hyperparameters: dict[str, Any], model_info: dict[str, Any], model_name: str
) -> dict[str, Any]:
    """The hyperparameters that rebuild a checkpoint's readout as it was trained.

    A checkpoint that records ``model_info["readout"]`` (from ``models.readout``) rebuilds with
    its hyperparameters as they are. One without it was trained before the configured readout
    reached the model: its single model or ensemble pooled with the mean even when
    ``pooling_method`` was recorded (a single model's was filtered out, an ensemble's was not
    read), so that record is dropped, with a warning naming it.
    """
    from milia_pipeline.models.readout import READOUT_KEY

    if "readout" in model_info:
        return hyperparameters
    result = dict(hyperparameters)
    recorded = result.pop(READOUT_KEY, None)
    ensemble = result.get("ensemble_config")
    if isinstance(ensemble, dict) and READOUT_KEY in ensemble:
        ensemble = dict(ensemble)
        recorded = recorded or ensemble.pop(READOUT_KEY)
        result["ensemble_config"] = ensemble
    if recorded not in (None, "mean"):
        logger.warning(
            f"{model_name}: this checkpoint records pooling_method={recorded!r} but predates "
            "models.readout, so it was trained with mean pooling; it is rebuilt with mean"
        )
    return result


# Tasks whose loss needs outputs of either sign and any size: regression, and binary tasks (link
# prediction's dot-product decoder scores every pair of log-probability embeddings at P >= 0.5)
_UNBOUNDED_OUTPUT_TASKS = (*task_names(kind="regression"), *task_names(kind="binary"))


def _warn_bounded_output(model: nn.Module, model_name: str, task_type: str) -> None:
    """Warn for each network of a checkpoint from before prediction heads that declares one.

    Such a network was trained on its own bounded last layer for a task that needs any value;
    it is rebuilt and loaded as it was trained, and the warning says to retrain it.
    """
    if task_type not in _UNBOUNDED_OUTPUT_TASKS:
        return
    for network, reason in unheaded_networks(model):
        logger.warning(
            f"{model_name}: this checkpoint predates prediction heads, so its {network} was "
            f"trained on a bounded output for {task_type} ({reason}); it is loaded as trained. "
            "Retrain it: MILIA now builds this network with a prediction head."
        )


def _as_trained_call_plan(
    model: nn.Module, saved_model_info: dict[str, Any], model_name: str
) -> CallPlan:
    """The call plan the rebuilt ``model`` runs with: the one it was trained with.

    A checkpoint records its plan (``model_info["call_plan"]``): the rebuilt model's must be the
    same, or the load is refused (its weights were trained on other inputs). A checkpoint from
    before call plans is run as its record says it was trained: one recording
    ``uses_edge_features: false`` runs without the edge features its networks take optionally
    (``call_plan.follow_edge_feature_record``), with a warning to retrain; without the key, the
    rebuilt model's plan applies.

    Raises:
        CheckpointError: The recorded plan differs from the rebuilt model's, or is unreadable.
    """
    built = call_plan(model)
    recorded = saved_model_info.get("call_plan")
    if recorded is not None:
        try:
            plan = CallPlan.from_record(recorded)
        except ValueError as error:
            raise CheckpointError(f"{model_name}: {error}") from error
        if "members" not in recorded and built.members:
            # Written before plans recorded their members: their calls cannot be compared. Only a
            # member that combines parts or decodes pairs itself (PyG ARLinkPredictor) may have
            # been trained otherwise (its attract embedding alone, scored by an inner product)
            if built.declares_decoding():
                raise CheckpointError(
                    f"{model_name}: the checkpoint does not record how its networks were called, "
                    "and the rebuilt model scores pairs with a network's own decoder; retrain it"
                )
            plan = replace(plan, members=built.members)
        if not plan.calls_like(built):
            raise CheckpointError(
                f"{model_name}: the checkpoint was trained with the call plan {plan.to_record()}, "
                f"but the rebuilt model's is {built.to_record()}; rebuild it with the "
                "hyperparameters it was trained with, or retrain it"
            )
        return built
    if saved_model_info.get("uses_edge_features") is False and built.takes("edge_attr"):
        changed = follow_edge_feature_record(model)
        if changed:
            logger.warning(
                f"{model_name}: this checkpoint records that it was trained without edge "
                f"features, so {', '.join(changed)} runs without them, as trained. Retrain it to "
                "use the edge features its networks take."
            )
        return call_plan(model)
    return built


class ModelLoader:
    """
    Load models from checkpoints for inference.

    DYNAMIC: Uses COMPLETE hyperparameters dict from checkpoint.
             NO hard-coded parameter handling - ANY model works.

    PRODUCTION-READY: Recreates model with ALL original settings
                      including wrappers (GraphLevelModelWrapper, etc.)

    FUTURE-PROOF: Works with ANY model in registry without code changes.
                  New models automatically supported via registry lookup.

    Dependency Injection Pattern:
    - Requires explicit working_root_dir: Path parameter
    - No hidden config loading
    - Follows CallbackFactory pattern from models/training/callbacks.py

    Usage:
        # Caller computes working_root_dir and passes it explicitly
        working_root_dir = Path(config['global_paths']['working_root_dir']).expanduser()

        # v2.0 checkpoint with relative path
        model, model_info = ModelLoader.load_from_checkpoint(
            "checkpoints/model.pt",
            working_root_dir=working_root_dir
        )
        model.eval()
        predictions = call_plan(model).call(model, data)  # the inputs it was trained on

        # v1.0 checkpoint (requires manual config)
        model, model_info = ModelLoader.load_from_checkpoint(
            "legacy_model.pt",
            working_root_dir=working_root_dir,
            model_name="GCN",
            hyperparameters={"hidden_channels": 64, ...},
            task_type="graph_regression"
        )
    """

    def __init__(self, working_root_dir: Path):
        """
        Initialize ModelLoader.

        Args:
            working_root_dir: Base directory for resolving relative paths.
                              Must be provided explicitly (Dependency Injection).
        """
        self._working_root_dir = Path(working_root_dir).expanduser().resolve()
        self.checkpoint_manager = CheckpointManager(working_root_dir=self._working_root_dir)
        self.model_factory = get_factory()

    @classmethod
    def load_from_checkpoint(
        cls,
        checkpoint_path: str | Path,
        working_root_dir: Path,
        device: torch.device | None = None,
        # Override parameters (for v1.0 checkpoints or customization)
        model_name: str | None = None,
        hyperparameters: dict[str, Any] | None = None,
        task_type: str | None = None,
        strict: bool = True,
    ) -> tuple[nn.Module, dict[str, Any]]:
        """
        Load model from checkpoint for inference.

        DYNAMIC: For v2.0 checkpoints, automatically recreates model using
                 COMPLETE hyperparameters dict - NO parameter assumptions.

        Dependency Injection: Requires explicit working_root_dir parameter.

        Path resolution search order:
        1. Absolute path (if exists)
        2. Relative path from cwd (if exists)
        3. Default checkpoint directory
        4. Relative to working_root_dir

        For v1.0 checkpoints: Requires model_name, hyperparameters, task_type.

        Args:
            checkpoint_path: Path to checkpoint file.
                             - Relative paths resolved against working_root_dir
                             - Searches default checkpoint directory
            working_root_dir: Base directory for resolving relative paths.
                              Must be provided explicitly (Dependency Injection).
            device: Target device (default: auto-detect)
            model_name: Override model name (required for v1.0 checkpoints)
            hyperparameters: Override hyperparameters (COMPLETE dict)
            task_type: Override task type (required for v1.0 checkpoints)
            strict: Whether to strictly enforce state_dict keys match

        Returns:
            Tuple of (model, model_info):
            - model: Model in eval mode, ready for inference
            - model_info: Complete model_info dict for intelligent usage

        Raises:
            ValueError: If v1.0 checkpoint and missing required parameters
            FileNotFoundError: If checkpoint not found after path resolution

        Example:
            >>> # Caller computes working_root_dir from config
            >>> working_root_dir = Path(config['global_paths']['working_root_dir']).expanduser()
            >>>
            >>> # Load with explicit working_root_dir
            >>> model, info = ModelLoader.load_from_checkpoint(
            ...     "checkpoints/final_model.pt",
            ...     working_root_dir=working_root_dir
            ... )
            >>>
            >>> model.eval()
            >>> with torch.no_grad():
            ...     predictions = call_plan(model).call(model, batch)
            >>> print(f"Uses edge features: {info['uses_edge_features']}")
        """
        loader = cls(working_root_dir=working_root_dir)
        return loader._load(
            checkpoint_path=checkpoint_path,
            device=device,
            model_name=model_name,
            hyperparameters=hyperparameters,
            task_type=task_type,
            strict=strict,
        )

    def _load(
        self,
        checkpoint_path: str | Path,
        device: torch.device | None = None,
        model_name: str | None = None,
        hyperparameters: dict[str, Any] | None = None,
        task_type: str | None = None,
        strict: bool = True,
    ) -> tuple[nn.Module, dict[str, Any]]:
        """Internal load implementation - DYNAMIC, PRODUCTION-READY, FUTURE-PROOF."""
        # Resolve checkpoint path via CheckpointManager
        resolved_checkpoint_path = self.checkpoint_manager._resolve_checkpoint_path(checkpoint_path)

        # Verify file exists
        if not resolved_checkpoint_path.exists():
            raise FileNotFoundError(
                f"Checkpoint not found: {checkpoint_path}\n"
                f"Searched locations:\n"
                f"  - {resolved_checkpoint_path}\n"
                f"  - Default checkpoint dir: {self.checkpoint_manager.get_checkpoint_dir()}\n"
                f"  - Working root: {self._working_root_dir}"
            )

        # Determine device
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Load checkpoint
        checkpoint = self.checkpoint_manager.load(resolved_checkpoint_path, map_location=device)

        # ═══════════════════════════════════════════════════════════════
        # DYNAMIC: Extract COMPLETE configs from checkpoint
        # NO hard-coded parameter handling - use whatever is saved
        # ═══════════════════════════════════════════════════════════════
        hyper_params = checkpoint.get("hyper_parameters", {})

        # Get model identification (with override support)
        resolved_model_name = model_name or hyper_params.get("model_name")
        resolved_task_type = task_type or hyper_params.get("task_type")

        # ═══════════════════════════════════════════════════════════════
        # CRITICAL: Get COMPLETE hyperparameters dict (not individual fields)
        # ═══════════════════════════════════════════════════════════════
        # DYNAMIC: Check multiple locations for backward compatibility:
        # 1. Override parameter (highest priority)
        # 2. Direct 'hyperparameters' key (expected pattern - new checkpoints)
        # 3. Inside model_info.hyperparameters_values (trainer.py pattern)
        # ═══════════════════════════════════════════════════════════════
        if hyperparameters is not None:
            # Explicit override takes highest priority
            resolved_hyperparams = hyperparameters
            logger.info("Using hyperparameters from explicit override")
        elif hyper_params.get("hyperparameters"):
            # Direct 'hyperparameters' key (expected pattern)
            resolved_hyperparams = hyper_params.get("hyperparameters")
            logger.info(
                "Using hyperparameters from checkpoint['hyper_parameters']['hyperparameters']"
            )
        else:
            # Fallback: Inside model_info.hyperparameters_values (trainer.py pattern)
            saved_model_info = hyper_params.get("model_info", {})
            resolved_hyperparams = saved_model_info.get("hyperparameters_values", {})
            if resolved_hyperparams:
                logger.info(
                    "Using hyperparameters from checkpoint['hyper_parameters']['model_info']['hyperparameters_values']"
                )
            else:
                logger.warning(
                    "No hyperparameters found in checkpoint - model may not recreate correctly. "
                    "This checkpoint may have been created with an older version. "
                    "Consider re-training to create a checkpoint with full hyperparameters."
                )
                resolved_hyperparams = {}

        # ═══════════════════════════════════════════════════════════════
        # LOG CRITICAL HYPERPARAMETERS FOR DEBUGGING
        # ═══════════════════════════════════════════════════════════════
        key_params = ["in_channels", "hidden_channels", "out_channels", "num_layers"]
        found_params = {
            k: resolved_hyperparams.get(k) for k in key_params if k in resolved_hyperparams
        }
        missing_params = [k for k in key_params if k not in resolved_hyperparams]

        if found_params:
            param_str = ", ".join(f"{k}={v}" for k, v in found_params.items())
            logger.info(f"Checkpoint hyperparameters: {param_str}")

        if "in_channels" in missing_params:
            logger.warning(
                "CRITICAL: 'in_channels' not found in checkpoint hyperparameters. "
                "Model will be created with default in_channels which may cause "
                "dimension mismatch errors during inference. "
                "Checkpoint was likely created with an older version that didn't save in_channels."
            )

        # Get model_info for returning (PRODUCTION-READY)
        saved_model_info = hyper_params.get("model_info", {})

        # Get wrapper info (FUTURE-PROOF wrapper support)
        hyper_params.get("wrapper_info", {})

        # Get target selection config if applicable
        target_selection_config = hyper_params.get("target_selection_config")

        # ═══════════════════════════════════════════════════════════════
        # VALIDATE REQUIRED PARAMETERS
        # ═══════════════════════════════════════════════════════════════
        if not resolved_model_name:
            raise ValueError(
                "model_name is required but not found in checkpoint. "
                "This may be a v1.0 checkpoint. Please provide model_name parameter."
            )

        if not resolved_task_type:
            raise ValueError(
                "task_type is required but not found in checkpoint. "
                "This may be a v1.0 checkpoint. Please provide task_type parameter."
            )

        # A checkpoint from before models.readout (no model_info.readout) pooled with the mean
        # whatever its hyperparameters say: rebuild it as it was trained
        resolved_hyperparams = _as_trained_readout(
            resolved_hyperparams, hyper_params.get("model_info") or {}, resolved_model_name
        )
        # A record without the prediction head key predates it: rebuilt without heads
        resolved_hyperparams, predates_head = as_trained_head(resolved_hyperparams)

        # ═══════════════════════════════════════════════════════════════
        # DYNAMIC MODEL RECREATION
        # Uses ModelFactory.create_model_with_info() with COMPLETE config
        # This ensures ALL runtime behaviors are recreated exactly
        # ═══════════════════════════════════════════════════════════════
        logger.info(
            f"Recreating {resolved_model_name} model for {resolved_task_type} "
            f"(DYNAMIC: using complete hyperparameters dict)"
        )

        # Use create_model_with_info for full model recreation
        model, model_info = self.model_factory.create_model_with_info(
            name=resolved_model_name,
            hyperparameters=resolved_hyperparams,  # COMPLETE dict
            task_type=resolved_task_type,
            sample_data=None,  # Not needed - we have complete config
            device=device,
            target_selection_config=target_selection_config,
        )
        if predates_head:
            _warn_bounded_output(model, resolved_model_name, resolved_task_type)

        # ═══════════════════════════════════════════════════════════════
        # LOAD STATE DICT
        # Handle both wrapped and unwrapped models with key prefix alignment
        # ═══════════════════════════════════════════════════════════════
        # DYNAMIC: Automatically detects and aligns key prefixes between
        #          saved state_dict and current model
        # PRODUCTION-READY: Handles all wrapper scenarios without code changes
        # FUTURE-PROOF: Works with ANY wrapper that uses 'model.' prefix pattern
        # ═══════════════════════════════════════════════════════════════
        saved_state_dict = checkpoint["model_state_dict"]

        # Detect if saved state_dict has 'model.' prefix (from wrapped model)
        saved_has_prefix = any(k.startswith("model.") for k in saved_state_dict)

        # Detect if current model expects 'model.' prefix (is wrapped)
        model_state_dict = model.state_dict()
        model_expects_prefix = any(k.startswith("model.") for k in model_state_dict)

        logger.debug(
            f"State dict alignment: saved_has_prefix={saved_has_prefix}, "
            f"model_expects_prefix={model_expects_prefix}"
        )

        # Align keys if there's a mismatch
        aligned_state_dict = saved_state_dict

        if saved_has_prefix and not model_expects_prefix:
            # Saved was wrapped, loading into unwrapped → strip 'model.' prefix
            logger.debug("Stripping 'model.' prefix from saved state_dict keys")
            aligned_state_dict = {
                k[6:] if k.startswith("model.") else k: v for k, v in saved_state_dict.items()
            }
        elif not saved_has_prefix and model_expects_prefix:
            # Saved was unwrapped, loading into wrapped → add 'model.' prefix
            logger.debug("Adding 'model.' prefix to saved state_dict keys")
            aligned_state_dict = {
                f"model.{k}" if not k.startswith("model.") else k: v
                for k, v in saved_state_dict.items()
            }

        # The rebuilt model already has every projection its checkpoint was trained with (the
        # wrapper and ensembles build them at construction, from the networks' output widths),
        # so a strict load proves every key, the projections' included.

        # Load the aligned state dict
        try:
            model.load_state_dict(aligned_state_dict, strict=strict)
        except RuntimeError:
            # If still fails, try loading into inner model as fallback
            if hasattr(model, "model") and saved_has_prefix:
                logger.debug("Fallback: loading state_dict into inner model")
                # Strip prefix and load into inner model
                inner_state_dict = {
                    k[6:] if k.startswith("model.") else k: v for k, v in saved_state_dict.items()
                }
                model.model.load_state_dict(inner_state_dict, strict=strict)
            else:
                raise

        # Set to eval mode for inference
        model.eval()

        # ═══════════════════════════════════════════════════════════════
        # MERGE model_info: Prefer saved values, fill with recreated
        # This ensures we have COMPLETE info for downstream usage
        # ═══════════════════════════════════════════════════════════════
        final_model_info = {**model_info}  # Start with recreated
        final_model_info.update(saved_model_info)  # Override with saved
        # The inputs the model runs with: the plan it was trained with
        plan = _as_trained_call_plan(model, saved_model_info, resolved_model_name)
        final_model_info["call_plan"] = plan.to_record()
        final_model_info["uses_edge_features"] = plan.takes("edge_attr")

        # ═══════════════════════════════════════════════════════════════
        # FIX 18: INCLUDE data_info FOR FEATURIZATION CONFIG ACCESS
        # ═══════════════════════════════════════════════════════════════
        # DYNAMIC: Includes whatever is in checkpoint['data_info']
        # PRODUCTION-READY: Makes structural_features_config accessible
        # FUTURE-PROOF: Works with any data_info structure
        # ═══════════════════════════════════════════════════════════════
        data_info = checkpoint.get("data_info", {})
        if data_info:
            final_model_info["data_info"] = data_info
            if data_info.get("structural_features_config"):
                logger.info(
                    f"Featurization config loaded from checkpoint: "
                    f"atom={list(data_info['structural_features_config'].get('atom', []))}"
                )

        logger.info(f"Model loaded successfully from {resolved_checkpoint_path}")
        logger.debug(f"Model info: uses_edge_features={final_model_info.get('uses_edge_features')}")

        return model, final_model_info

    @classmethod
    def get_checkpoint_info(
        cls, checkpoint_path: str | Path, working_root_dir: Path
    ) -> dict[str, Any]:
        """
        Get information about a checkpoint without loading the model.

        DYNAMIC: Returns whatever metadata is in the checkpoint.

        Args:
            checkpoint_path: Path to checkpoint.
            working_root_dir: Base directory for resolving relative paths.

        Returns:
            Dictionary with checkpoint information
        """
        loader = cls(working_root_dir=working_root_dir)

        # Resolve path
        resolved_path = loader.checkpoint_manager._resolve_checkpoint_path(checkpoint_path)

        checkpoint = loader.checkpoint_manager.load(resolved_path)

        hyper_params = checkpoint.get("hyper_parameters", {})
        version_info = checkpoint.get("version_info", {})
        data_info = checkpoint.get("data_info", {})

        return {
            "format_version": version_info.get("checkpoint_format_version", "1.0"),
            "is_v2": loader.checkpoint_manager.is_v2_checkpoint(checkpoint),
            "model_name": hyper_params.get("model_name", "UNKNOWN"),
            "task_type": hyper_params.get("task_type", "UNKNOWN"),
            "epoch": checkpoint.get("epoch", 0),
            "best_val_loss": checkpoint.get("best_val_loss", None),
            "hyper_parameters": hyper_params,
            "data_info": data_info,
            "version_info": version_info,
            "checkpoint_path": str(resolved_path),  # Include resolved path
            # DYNAMIC: Include whatever else is in checkpoint
            "has_wrapper_info": "wrapper_info" in hyper_params,
            "has_target_selection": hyper_params.get("target_selection_config") is not None,
        }


# ═══════════════════════════════════════════════════════════════════════════
# CONVENIENCE FUNCTIONS (Following Chemprop pattern)
# ═══════════════════════════════════════════════════════════════════════════


def load_model(
    checkpoint_path: str | Path,
    working_root_dir: Path,
    device: torch.device | None = None,
    **kwargs,
) -> tuple[nn.Module, dict[str, Any]]:
    """
    Load model from checkpoint.

    DYNAMIC: Returns (model, model_info) tuple for full flexibility.

    Args:
        checkpoint_path: Path to checkpoint.
                         - Relative paths resolved against working_root_dir
                         - Searches default checkpoint directory
        working_root_dir: Base directory for resolving relative paths.
                          Must be provided explicitly (Dependency Injection).
        device: Target device
        **kwargs: Additional arguments passed to ModelLoader

    Returns:
        Tuple of (model, model_info)

    Example:
        >>> from milia_pipeline.models.post_training import load_model
        >>>
        >>> # Caller computes working_root_dir from config
        >>> working_root_dir = Path(config['global_paths']['working_root_dir']).expanduser()
        >>>
        >>> # Load with explicit working_root_dir
        >>> model, info = load_model(
        ...     "checkpoints/final_model.pt",
        ...     working_root_dir=working_root_dir
        ... )
        >>>
        >>> print(f"Task type: {info['task_type']}")
    """
    return ModelLoader.load_from_checkpoint(
        checkpoint_path=checkpoint_path, working_root_dir=working_root_dir, device=device, **kwargs
    )


def load_model_only(
    checkpoint_path: str | Path,
    working_root_dir: Path,
    device: torch.device | None = None,
    **kwargs,
) -> nn.Module:
    """
    Load model from checkpoint (model only, discard info).

    For simple use cases where model_info is not needed.

    Args:
        checkpoint_path: Path to checkpoint
        working_root_dir: Base directory for resolving relative paths.
                          Must be provided explicitly (Dependency Injection).
        device: Target device
        **kwargs: Additional arguments

    Returns:
        Model in eval mode

    Example:
        >>> working_root_dir = Path(config['global_paths']['working_root_dir']).expanduser()
        >>> model = load_model_only("final_model.pt", working_root_dir=working_root_dir)
        >>> predictions = call_plan(model).call(model, data)
    """
    model, _ = load_model(
        checkpoint_path, working_root_dir=working_root_dir, device=device, **kwargs
    )
    return model
