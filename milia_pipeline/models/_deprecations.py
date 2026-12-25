"""Deprecated model-selection features and their migration messages.

A run selects its model by one name (``models.selection.model_name``, ``--model-name``): a
registered model or an ensemble defined under ``models.ensembles``. ``mode`` (``--mode``) and
the single ``models.ensemble`` section are deprecated. Layer-built custom architectures
(``model_name: custom``, ``models.custom_architecture``, ``--custom-architecture``,
``--architecture-config``) still work and are removed in MILIA 3.0.0: a new architecture is
written as a model plugin and selected by name, alone or as an ensemble member.

The warnings are ``FutureWarning``: they are meant for the people who run MILIA with a
configuration, not only for developers calling its API (PEP 565), so they are shown by
default. Each is also logged.

TorchScript in the Python API (``ComputationOptimizer(jit_compile=True)`` and its JIT, graph-pass
and fusion methods, ``ModelOptimizer.optimize_for_mobile``) is also removed in 3.0.0. No
configuration or CLI option reaches it, so its warning is a ``DeprecationWarning`` (PEP 565).
"""

from __future__ import annotations

import logging
import warnings

from milia_pipeline._deprecation_policy import REMOVAL_VERSION

logger = logging.getLogger(__name__)


CUSTOM_ARCHITECTURE_DEPRECATION = (
    "Custom architectures (model_name 'custom', mode 'custom', models.custom_architecture, "
    "--custom-architecture, --architecture-config) are deprecated and will be removed in "
    f"MILIA {REMOVAL_VERSION}: write the architecture as a model plugin (start from "
    "milia_pipeline/plugins/models/user_template) and select it by name, alone or as an "
    "ensemble member with PyG and other plugin models."
)

SELECTION_MODE_DEPRECATION = (
    "models.selection.mode and --mode are deprecated and will be removed in MILIA "
    f"{REMOVAL_VERSION}: models.selection.model_name (--model-name) names a registered model or "
    "an ensemble defined under models.ensembles, so the name says what is selected. Remove mode; "
    "a mode that contradicts the name is refused."
)

ENSEMBLE_SECTION_DEPRECATION = (
    "models.ensemble (one ensemble) is deprecated and will be removed in MILIA "
    f"{REMOVAL_VERSION}: define ensembles by name under models.ensembles "
    "(models.ensembles.<name>: {strategy, fusion, models}) and select one with "
    "models.selection.model_name. models.ensemble is read as the ensemble named by its 'name'."
)

BUILDER_TYPE_DEPRECATION = (
    "builder_type (models.custom_architecture.builder_type, --builder-type) has no effect and "
    f"will be removed in MILIA {REMOVAL_VERSION}. Combine models with an ensemble's strategy "
    "('sequential', 'parallel' or 'hierarchical') instead."
)


# Command-line flags that were accepted but never read: each keeps being accepted until 3.0.0
# and warns when used (SemVer: a removal waits for the next major release; Kubernetes deprecation
# policy rule #6: a deprecated CLI element warns when used). The text says what to do instead.
NO_EFFECT_FLAGS: dict[str, tuple[str, str]] = {
    "handler_strict_validation": (
        "--handler-strict-validation",
        "Use --validate-handlers to validate the handler configuration before processing.",
    ),
    "handler_compatibility_check": (
        "--handler-compatibility-check",
        "Use --validate-handlers to validate the handler configuration before processing.",
    ),
    "debug_handlers": ("--debug-handlers", "Use --log-level DEBUG for detailed output."),
    "debug_transforms": ("--debug-transforms", "Use --log-level DEBUG for detailed output."),
    "descriptor_mode": (
        "--descriptor-mode",
        "Select descriptors with --descriptor-categories or molecular_descriptors.categories "
        "in configs/descriptors.yaml.",
    ),
    "descriptor_stats": (
        "--descriptor-stats",
        "Use --list-descriptors or --validate-descriptors to inspect the descriptor setup.",
    ),
}


def no_effect_flag_deprecation(dest: str) -> str:
    """The deprecation message of a flag in :data:`NO_EFFECT_FLAGS`."""
    flag, instead = NO_EFFECT_FLAGS[dest]
    return f"{flag} has no effect and will be removed in MILIA {REMOVAL_VERSION}. {instead}"


# Training settings written under models.hyperparameters, which no training path reads: training
# reads models.training (the model's hyperparameters and the trainer's settings are separate
# sections). Such a configuration still loads until 3.0.0 and warns.
TRAINING_KEYS_IN_HYPERPARAMETERS: dict[str, str] = {
    "epochs": "models.training.epochs",
    "batch_size": "models.training.batch_size",
    "learning_rate": "models.training.optimizer.params.lr",
    "weight_decay": "models.training.optimizer.params.weight_decay",
}


def training_key_deprecation(key: str) -> str:
    """The deprecation message of a training key found under ``models.hyperparameters``."""
    return (
        f"models.hyperparameters.{key} has no effect: training reads "
        f"{TRAINING_KEYS_IN_HYPERPARAMETERS[key]}. Move it there; from MILIA {REMOVAL_VERSION} "
        "this configuration is refused."
    )


MAX_UNCERTAINTY_THRESHOLD_DEPRECATION = (
    "uncertainty_handling.max_uncertainty_threshold (the dataset configuration) is deprecated and "
    f"will be removed in MILIA {REMOVAL_VERSION}. It now applies through the filter stage as "
    "filter_config.dmc_uncertainty_filter.max_uncertainty (same units as the uncertainty, Hartree "
    "for DMC; --max-uncertainty on the command line): set it there and remove "
    "max_uncertainty_threshold."
)


# Loss-weighting keys of a dataset's uncertainty_handling section, which no training path ever read.
# The decision to weight is a training setting (models.training.loss.sample_weighting); they are
# never mapped onto it, so a copied `use_for_loss_weighting: true` cannot switch weighting on.
DATASET_LOSS_WEIGHTING_KEYS = ("use_for_loss_weighting", "uncertainty_weighting")


def dataset_loss_weighting_deprecation(key: str) -> str:
    """The deprecation message of a loss-weighting key found in a dataset's uncertainty section."""
    return (
        f"uncertainty_handling.{key} (the dataset configuration) has no effect and will be removed "
        f"in MILIA {REMOVAL_VERSION}: training never read it. Per-molecule loss weights from the "
        "uncertainty are set with models.training.loss.sample_weighting "
        "(enabled, strategy, additional_variance); remove this key."
    )


# Uncertainty leftovers superseded by the filter stage (F131) and sample weighting (F134)
FILTER_BY_DMC_UNCERTAINTY_DEPRECATION = (
    "FilterByDMCUncertainty is deprecated and will be removed in MILIA "
    f"{REMOVAL_VERSION}: it reads 'dmc_uncertainty', which no dataset sets, so it never "
    "acted, and a transform cannot drop a molecule. Exclude molecules by their uncertainty "
    "with filter_config.dmc_uncertainty_filter.max_uncertainty (--max-uncertainty)."
)

DETECT_DMC_STATISTICAL_OUTLIERS_DEPRECATION = (
    "detect_dmc_statistical_outliers() is deprecated and will be removed in MILIA "
    f"{REMOVAL_VERSION}: its relative-uncertainty flag compares the error bar with the total "
    "energy, not a measure of the label's precision. Exclude molecules by their uncertainty "
    "with filter_config.dmc_uncertainty_filter.max_uncertainty."
)

CALCULATE_DMC_UNCERTAINTY_WEIGHTS_DEPRECATION = (
    "calculate_dmc_uncertainty_weights() is deprecated and will be removed in MILIA "
    f"{REMOVAL_VERSION}: training never used its weights. Per-molecule loss weights from the "
    "uncertainty are set with models.training.loss.sample_weighting."
)


TRAIN_FINAL_MODEL_DEPRECATION = (
    "HPOManager.train_final_model() is deprecated and will be removed in MILIA "
    f"{REMOVAL_VERSION}: its checkpoint records no run information, target scaling, input "
    "reference or featurization, so it cannot be served as trained. Train the final model through standard "
    "training: `milia --train --hpo`, or apply the study's best parameters to the configuration "
    "(milia_pipeline.models.hpo.best_params.apply_best_params) and run `milia --train`."
)


TORCHSCRIPT_DEPRECATION = (
    "{api} uses TorchScript, which is deprecated in MILIA and will be removed in "
    f"MILIA {REMOVAL_VERSION}. PyTorch has deprecated TorchScript (torch.jit) in favour of "
    "torch.compile and torch.export. MILIA's graph models cannot be scripted, and a traced graph "
    "model keeps the example batch's sizes. Use torch.compile (compile_model=True) for speed, "
    "export_pt2 (milia_pipeline.models.deployment.pt2_export, torch.export) for a model file "
    "that runs without MILIA's model code, and a deployment package "
    "(milia_pipeline.models.deployment) to serve a model."
)


ONNX_DYNAMIC_AXES_DEPRECATION = (
    "ModelOptimizer.export_to_onnx(dynamic_axes=...) is deprecated and will be removed in "
    f"MILIA {REMOVAL_VERSION}: dynamic_axes belongs to PyTorch's legacy TorchScript-based ONNX "
    "exporter. Pass dynamic_shapes (torch.export form); graph models get dynamic node and edge "
    "counts automatically."
)


PER_MOLECULE_TARGET_SCALING_DEPRECATION = (
    "The {name} transform is deprecated and will be removed in MILIA "
    f"{REMOVAL_VERSION}: as a dataset transform it scales each molecule's targets with that "
    "molecule's own statistics, which no prediction can undo. Scale targets with "
    "models.training.target_scaling: standard (statistics of the training split, undone at "
    "prediction) and re-process the dataset without {name}."
)


SDF_CONVERTER_DEPRECATION = (
    "SDFConverter (convert_to_pyg on an SDF/MOL file, convert_sdf_to_pyg_list) is deprecated and "
    f"will be removed in MILIA {REMOVAL_VERSION}: it reads the file without its hydrogens and "
    "their coordinates (RDKit's default removeHs=True) and featurizes the molecule from its "
    "SMILES, so the graph is not the molecule the file records. Read the file with every atom and "
    "its coordinates with milia_pipeline.molecules.structure_inputs.read_sdf and predict through "
    "the model's structure path (Predictor.prepare_structures; milia --predict with the file)."
)


INFER_OUT_CHANNELS_DEPRECATION = (
    "milia_pipeline.models.utils.infer_out_channels is deprecated and will be removed in MILIA "
    f"{REMOVAL_VERSION}: MILIA builds every model with the output width of "
    "milia_pipeline.models.output_width.task_output_width (one logit for link prediction, the "
    "class count data preparation made, the selected target columns), which it does not follow. "
    "Use task_output_width."
)


def warn_deprecated(message: str, stacklevel: int = 2) -> None:
    """Emit ``message`` as a ``FutureWarning`` and log it.

    Args:
        message: One of this module's messages.
        stacklevel: As for ``warnings.warn``, counted from the caller of this function.
    """
    warnings.warn(message, FutureWarning, stacklevel=stacklevel + 1)
    logger.warning(message)


_WARNED: set[str] = set()


def warn_deprecated_once(message: str, stacklevel: int = 2) -> None:
    """:func:`warn_deprecated` once per process, for a setting read each time a configuration is built.

    Args:
        message: One of this module's messages.
        stacklevel: As for ``warnings.warn``, counted from the caller of this function.
    """
    if message in _WARNED:
        return
    _WARNED.add(message)
    warn_deprecated(message, stacklevel=stacklevel + 1)


def warn_api_deprecated(message: str, stacklevel: int = 2) -> None:
    """Emit ``message`` as a ``DeprecationWarning`` and log it.

    For a Python API that no configuration or CLI option reaches: ``DeprecationWarning`` is
    meant for the developers who call the API (PEP 565).

    Args:
        message: One of this module's messages.
        stacklevel: As for ``warnings.warn``, counted from the caller of this function.
    """
    warnings.warn(message, DeprecationWarning, stacklevel=stacklevel + 1)
    logger.warning(message)
