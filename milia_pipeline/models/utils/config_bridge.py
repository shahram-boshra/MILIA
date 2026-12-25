"""
Configuration Bridge for Models Module

Provides configuration loading and access for the models module,
integrating with the milia pipeline configuration system.

This module follows the established pattern from config_accessors.py
and provides structured access to model configuration from config.yaml.

Features:
- Load and parse models configuration section
- Structured configuration containers
- Validation of required fields
- Safe defaults for optional settings
- Integration with Phase 1-3 components
- HPO (Hyperparameter Optimization) configuration bridge (Phase 8)

Author: Milia Team
Version: 1.1.0
"""

import importlib.util
import logging
import re
import warnings
from enum import Enum
from pathlib import Path
from typing import Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationInfo,
    field_validator,
    model_validator,
)

# Import config loader
try:
    from milia_pipeline.config.config_loader import load_config

    CONFIG_LOADER_AVAILABLE = True
except ImportError:
    CONFIG_LOADER_AVAILABLE = False
    warnings.warn(
        "config_loader not available - using fallback YAML loading", UserWarning, stacklevel=2
    )
    from milia_pipeline._yaml_io import load_file

    def load_config(config_path: Path | None = None) -> dict[str, Any]:
        """Fallback config loader."""
        if config_path is None:
            config_path = Path("config.yaml")
        return load_file(config_path)


# Import exceptions
from milia_pipeline.datasets.base import SPLIT_METHODS
from milia_pipeline.exceptions import (
    ConfigurationError,
)
from milia_pipeline.exceptions import (
    ModelError as ModelError,
)
from milia_pipeline.exceptions import (
    ValidationError as ValidationError,
)
from milia_pipeline.models.task_spec import TASK_SPECS

logger = logging.getLogger(__name__)


# =============================================================================
# CONFIGURATION ENUMS
# =============================================================================


# Supported task types: the specified ones (models/task_spec.py), a member per task type
TaskType = Enum("TaskType", {name.upper(): name for name in TASK_SPECS}, module=__name__)
TaskType.__doc__ = "Supported task types."


# Data splitting methods: the one list declared with the datasets (DatasetSchema.recommended_split)
DataSplitMethod = Enum("DataSplitMethod", {method.upper(): method for method in SPLIT_METHODS})


class LossFunction(Enum):
    """Supported loss functions."""

    # Regression
    MSE = "mse"
    MAE = "mae"
    HUBER = "huber"
    SMOOTH_L1 = "smooth_l1"
    RMSE = "rmse"
    # Classification
    CROSS_ENTROPY = "cross_entropy"
    BCE = "bce"
    FOCAL = "focal"
    BCE_WITH_LOGITS = "bce_with_logits"


class OptimizerType(Enum):
    """Supported optimizers."""

    ADAM = "adam"
    ADAMW = "adamw"
    SGD = "sgd"
    RMSPROP = "rmsprop"
    ADAGRAD = "adagrad"
    ADADELTA = "adadelta"


class SchedulerType(Enum):
    """Supported learning rate schedulers."""

    REDUCE_ON_PLATEAU = "reduce_on_plateau"
    COSINE_ANNEALING = "cosine_annealing"
    STEP_LR = "step_lr"
    EXPONENTIAL_LR = "exponential_lr"
    CYCLIC_LR = "cyclic_lr"
    ONE_CYCLE_LR = "one_cycle_lr"


class DeviceType(Enum):
    """Supported device types."""

    AUTO = "auto"
    CPU = "cpu"
    CUDA = "cuda"
    MPS = "mps"
    TPU = "tpu"


class DistributedStrategy(Enum):
    """Distributed training strategies."""

    DDP = "ddp"
    DP = "dp"  # DataParallel — implemented by acceleration.distributed_strategies (PA-1a parity)
    FSDP = "fsdp"
    DEEPSPEED = "deepspeed"
    HOROVOD = "horovod"
    NONE = "none"


class MixedPrecision(Enum):
    """Mixed precision modes."""

    NO = "no"
    FP16 = "fp16"
    BF16 = "bf16"
    FP8 = "fp8"


class DeploymentStrategy(Enum):
    """Deployment strategies."""

    LOCAL = "local"
    CLOUD = "cloud"
    EDGE = "edge"
    FEDERATED = "federated"
    SERVERLESS = "serverless"


# =============================================================================
# HPO CONFIGURATION ENUMS (Phase 8)
# =============================================================================


class HPOParamType(Enum):
    """HPO parameter types for config bridge.

    Values mirror ``milia_pipeline.models.hpo.search_spaces.param_types.ParamType`` (P1-4 / F15; pinned
    by ``test_bridge_enum_values_match_authoritative``). Kept as a separate enum so this lightweight
    module never imports the HPO package.
    """

    INT = "int"
    FLOAT = "float"
    CATEGORICAL = "categorical"
    LOGUNIFORM = "loguniform"
    UNIFORM = "uniform"
    INT_UNIFORM = "int_uniform"
    DISCRETE_UNIFORM = "discrete_uniform"


class HPOPrunerType(Enum):
    """HPO pruner types for config bridge (values mirror ``hpo_config.PrunerType``, P1-4)."""

    MEDIAN = "median"
    HYPERBAND = "hyperband"
    PERCENTILE = "percentile"
    NONE = "none"
    SUCCESSIVE_HALVING = "successive_halving"
    THRESHOLD = "threshold"
    PATIENT = "patient"
    WILCOXON = "wilcoxon"


class HPOSamplerType(Enum):
    """HPO sampler types for config bridge (values mirror ``hpo_config.SamplerType``, P1-4)."""

    TPE = "tpe"
    RANDOM = "random"
    CMAES = "cmaes"
    GRID = "grid"
    NSGAII = "nsgaii"
    MOTPE = "motpe"
    QMCSAMPLER = "qmc"
    GP = "gp"


class HPODirection(Enum):
    """HPO optimization direction (values mirror ``hpo_config.OptimizationDirection``)."""

    MINIMIZE = "minimize"
    MAXIMIZE = "maximize"


def _parse_hpo_enum(enum_cls: type[Enum], value: Any, key: str, excluded: Any = ()) -> Enum:
    """Convert a YAML value to ``enum_cls`` or fail fast naming the key and valid values (P1-4 / F15).

    Replaces silent fallbacks to defaults, matching ``HPOConfig.from_dict`` (which raises ``ValueError``)
    and the module's error convention. ``excluded`` members are never offered (P1-6b).
    """
    try:
        return enum_cls(value)
    except ValueError:
        valid = [member.value for member in enum_cls if member not in excluded]
        raise ValueError(f"Invalid models.hpo.{key} '{value}'. Must be one of: {valid}") from None


# Choices the execution gate (``hpo_config.HPOConfig``) rejects (P1-6), mirrored here so both config views
# accept exactly the same values (P1-6b / F31). Kept local so this module never imports the HPO package;
# ``test_{sampler,backend}_acceptance_matches_hpo_config`` pin behavioural parity.
_UNSUPPORTED_HPO_SAMPLERS: frozenset[HPOSamplerType] = frozenset({HPOSamplerType.MOTPE})
_SUPPORTED_HPO_BACKENDS: tuple[str, ...] = ("optuna",)
# Portable environment-variable name (POSIX.1-2024 §8.1), same rule as ``hpo_config.StorageConfig``
# (P2-1); ``test_storage_options_acceptance_matches_hpo_config`` pins behavioural parity.
_HPO_ENV_VAR_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
# Storage kind → (required fields, additionally accepted fields), same rule as hpo_config (P2-2a).
_HPO_STORAGE_KIND_FIELDS: dict[str, tuple[frozenset[str], frozenset[str]]] = {
    "rdb": (
        frozenset(),
        frozenset(
            {
                "url_env",
                "url_file",
                "engine_kwargs",
                "heartbeat_interval",
                "grace_period",
                "max_retry",
            }
        ),  # P2-2b heartbeat, P2-4a url_file
    ),
    "journal_file": (frozenset({"journal_path"}), frozenset({"journal_lock"})),  # P2-7 lock
}
# Storage kind → fields of which exactly one must be set (P2-4a), same rule as hpo_config.
_HPO_STORAGE_KIND_ONE_OF: dict[str, tuple[str, ...]] = {
    "rdb": ("url_env", "url_file"),
    "journal_file": (),
}
_HPO_STORAGE_FIELDS: frozenset[str] = frozenset(
    {
        "url_env",
        "url_file",
        "journal_path",
        "journal_lock",
        "engine_kwargs",
        "heartbeat_interval",
        "grace_period",
        "max_retry",
    }
)


# =============================================================================
# CONFIGURATION CONTAINERS
# =============================================================================


class ModelSelectionConfig(BaseModel):
    """Model selection configuration."""

    task_type: str
    model_name: str
    baseline_model: str | None = None

    @field_validator("task_type")
    @classmethod
    def validate_task_type(cls, v: str) -> str:
        """Validate task_type is a valid TaskType enum value."""
        if not v:
            raise ValueError("task_type is required")
        try:
            TaskType(v)
        except ValueError:
            valid_tasks = [t.value for t in TaskType]
            raise ValueError(f"Invalid task_type '{v}'. Must be one of: {valid_tasks}") from None
        return v

    @field_validator("model_name")
    @classmethod
    def validate_model_name(cls, v: str) -> str:
        """Validate model_name is provided."""
        if not v:
            raise ValueError("model_name is required")
        return v

    def validate(self):
        """Backward compatible validate method (validation happens on construction)."""
        pass


class DataSplitConfig(BaseModel):
    """Data splitting configuration (``models.training.data_split``; ``method`` None: the
    dataset's recommended split)."""

    method: str | None = None
    train_ratio: float = 0.8
    val_ratio: float = 0.1
    test_ratio: float = 0.1
    random_seed: int | None = 42
    shuffle: bool = True
    stratify_by: str | None = None

    @field_validator("method")
    @classmethod
    def validate_method(cls, v: str | None) -> str | None:
        """Validate method is a valid DataSplitMethod enum value (or None)."""
        if v is None:
            return v
        try:
            DataSplitMethod(v)
        except ValueError:
            valid_methods = [m.value for m in DataSplitMethod]
            raise ValueError(
                f"Invalid split method '{v}'. Must be one of: {valid_methods}"
            ) from None
        return v

    @model_validator(mode="after")
    def validate_ratios(self) -> "DataSplitConfig":
        """Validate that split ratios sum to 1.0 and are in valid range."""
        total_ratio = self.train_ratio + self.val_ratio + self.test_ratio
        if not (0.99 <= total_ratio <= 1.01):  # Allow for floating point errors
            raise ValueError(f"Split ratios must sum to 1.0, got {total_ratio}")

        if not all(0 <= r <= 1 for r in [self.train_ratio, self.val_ratio, self.test_ratio]):
            raise ValueError("All split ratios must be between 0 and 1")
        # Training fits on the train part and selects on the validation part
        # (data_splitting.SplitSettings): both are required; the test part may be 0
        if self.train_ratio <= 0 or self.val_ratio <= 0:
            raise ValueError(
                "train_ratio and val_ratio must be greater than 0 (training fits on the train "
                "part and selects on the validation part); test_ratio may be 0"
            )
        return self

    def validate(self):
        """Backward compatible validate method (validation happens on construction)."""
        pass


class LossConfig(BaseModel):
    """Loss function configuration (``name`` None: the task's default loss)."""

    name: str | None = None
    params: dict[str, Any] = Field(default_factory=dict)

    @field_validator("name")
    @classmethod
    def validate_name(cls, v: str | None) -> str | None:
        """Validate name is a valid LossFunction enum value (or None)."""
        if v is None:
            return v
        try:
            LossFunction(v)
        except ValueError:
            valid_losses = [loss.value for loss in LossFunction]
            raise ValueError(
                f"Invalid loss function '{v}'. Must be one of: {valid_losses}"
            ) from None
        return v

    def validate(self):
        """Backward compatible validate method (validation happens on construction)."""
        pass


class OptimizerConfig(BaseModel):
    """Optimizer configuration."""

    name: str = "adam"
    params: dict[str, Any] = Field(default_factory=lambda: {"lr": 0.001, "weight_decay": 0.0001})

    @field_validator("name")
    @classmethod
    def validate_name(cls, v: str) -> str:
        """Validate name is a valid OptimizerType enum value."""
        try:
            OptimizerType(v)
        except ValueError:
            valid_optimizers = [o.value for o in OptimizerType]
            raise ValueError(
                f"Invalid optimizer '{v}'. Must be one of: {valid_optimizers}"
            ) from None
        return v

    @model_validator(mode="after")
    def check_learning_rate(self) -> "OptimizerConfig":
        """Check if learning rate is specified."""
        if "lr" not in self.params and "learning_rate" not in self.params:
            logger.warning("No learning rate specified in optimizer params, using default")
        return self

    def validate(self):
        """Backward compatible validate method (validation happens on construction)."""
        pass


class SchedulerConfig(BaseModel):
    """Learning rate scheduler configuration."""

    enabled: bool = True
    name: str = "reduce_on_plateau"
    params: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_scheduler_name(self) -> "SchedulerConfig":
        """Validate scheduler name if enabled."""
        if self.enabled:
            try:
                SchedulerType(self.name)
            except ValueError:
                valid_schedulers = [s.value for s in SchedulerType]
                raise ValueError(
                    f"Invalid scheduler '{self.name}'. Must be one of: {valid_schedulers}"
                ) from None
        return self

    def validate(self):
        """Backward compatible validate method (validation happens on construction)."""
        pass


class CallbackConfig(BaseModel):
    """Individual callback configuration."""

    enabled: bool = True
    params: dict[str, Any] = Field(default_factory=dict)


class CallbacksConfig(BaseModel):
    """Callbacks configuration."""

    early_stopping: CallbackConfig = Field(
        default_factory=lambda: CallbackConfig(
            enabled=True,
            params={"monitor": "val_loss", "patience": 20, "mode": "min", "min_delta": 0.0001},
        )
    )
    model_checkpoint: CallbackConfig = Field(
        default_factory=lambda: CallbackConfig(
            enabled=True,
            params={"monitor": "val_loss", "save_top_k": 3, "mode": "min", "save_last": True},
        )
    )
    tensorboard: CallbackConfig = Field(
        default_factory=lambda: CallbackConfig(enabled=True, params={"log_dir": None})
    )
    lr_monitor: CallbackConfig = Field(
        default_factory=lambda: CallbackConfig(enabled=True, params={"logging_interval": "epoch"})
    )
    progress_bar: CallbackConfig = Field(
        default_factory=lambda: CallbackConfig(enabled=True, params={"refresh_rate": 1})
    )


class ValidationConfig(BaseModel):
    """Validation configuration."""

    check_val_every_n_epoch: int = 1
    val_check_interval: int | None = None


class LoggingConfig(BaseModel):
    """Training logging configuration."""

    log_every_n_steps: int = 50
    log_metrics: bool = True
    log_gradients: bool = False
    log_weights: bool = False


class TrainingConfig(BaseModel):
    """Training configuration."""

    data_split: DataSplitConfig = Field(default_factory=DataSplitConfig)
    loss: LossConfig = Field(default_factory=LossConfig)
    optimizer: OptimizerConfig = Field(default_factory=OptimizerConfig)
    scheduler: SchedulerConfig = Field(default_factory=SchedulerConfig)
    callbacks: CallbacksConfig = Field(default_factory=CallbacksConfig)
    validation: ValidationConfig = Field(default_factory=ValidationConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)

    def validate(self):
        """Backward compatible validate method (validation happens on construction)."""
        # Nested models are validated automatically by Pydantic
        pass


class EvaluationConfig(BaseModel):
    """Evaluation configuration (``metrics`` None: the task's default metrics)."""

    metrics: list[str] | None = None
    test_after_training: bool = True
    save_predictions: bool = True
    predictions_dir: str | None = None


class DeviceConfig(BaseModel):
    """Device configuration."""

    type: str = "auto"
    gpu_ids: list[int] = Field(default_factory=lambda: [0])
    allow_fallback: bool = True

    @field_validator("type")
    @classmethod
    def validate_type(cls, v: str) -> str:
        """Validate type is a valid DeviceType enum value."""
        try:
            DeviceType(v)
        except ValueError:
            valid_devices = [d.value for d in DeviceType]
            raise ValueError(
                f"Invalid device type '{v}'. Must be one of: {valid_devices}"
            ) from None
        return v

    def validate(self):
        """Backward compatible validate method (validation happens on construction)."""
        pass


class DDPConfig(BaseModel):
    """DistributedDataParallel configuration."""

    find_unused_parameters: bool = False
    gradient_as_bucket_view: bool = True


class FSDPConfig(BaseModel):
    """Fully Sharded Data Parallel configuration."""

    sharding_strategy: str = "full_shard"
    cpu_offload: bool = False
    backward_prefetch: bool = True


class DeepSpeedConfig(BaseModel):
    """DeepSpeed configuration."""

    enabled: bool = False
    config_path: str | None = None
    zero_stage: int = 2
    offload_optimizer: bool = False
    offload_param: bool = False


class DistributedConfig(BaseModel):
    """Distributed training configuration."""

    enabled: bool = False
    strategy: str = "ddp"
    ddp: DDPConfig = Field(default_factory=DDPConfig)
    fsdp: FSDPConfig = Field(default_factory=FSDPConfig)
    deepspeed: DeepSpeedConfig = Field(default_factory=DeepSpeedConfig)
    num_nodes: int = 1
    world_size: int = 1
    node_rank: int = 0
    master_addr: str = "localhost"
    master_port: int = 12355

    @model_validator(mode="after")
    def validate_strategy(self) -> "DistributedConfig":
        """Validate strategy if distributed is enabled."""
        if self.enabled:
            try:
                DistributedStrategy(self.strategy)
            except ValueError:
                valid_strategies = [s.value for s in DistributedStrategy]
                raise ValueError(
                    f"Invalid distributed strategy '{self.strategy}'. "
                    f"Must be one of: {valid_strategies}"
                ) from None
        return self

    def validate(self):
        """Backward compatible validate method (validation happens on construction)."""
        pass


class MemoryConfig(BaseModel):
    """Memory optimization configuration."""

    mixed_precision: str = "no"
    gradient_checkpointing: bool = False
    gradient_accumulation_steps: int = 1
    max_memory_per_gpu: float | None = None
    empty_cache_interval: int = 0

    @field_validator("mixed_precision")
    @classmethod
    def validate_mixed_precision(cls, v: str) -> str:
        """Validate mixed_precision is a valid MixedPrecision enum value."""
        try:
            MixedPrecision(v)
        except ValueError:
            valid_precision = [m.value for m in MixedPrecision]
            raise ValueError(
                f"Invalid mixed precision '{v}'. Must be one of: {valid_precision}"
            ) from None
        return v

    def validate(self):
        """Backward compatible validate method (validation happens on construction)."""
        pass


class DataLoaderConfig(BaseModel):
    """DataLoader optimization configuration."""

    num_workers: int = 4
    pin_memory: bool = True
    prefetch_factor: int = 2
    persistent_workers: bool = False


# torch.compile modes accepted by torch 2.4 (`_TorchCompileInductorWrapper.apply_mode`). The
# "reduce-overhead" and "max-autotune" modes use CUDA graphs, which suit fixed-size inputs;
# "max-autotune-no-cudagraphs" autotunes without them.
_TORCH_COMPILE_MODES = ("default", "reduce-overhead", "max-autotune", "max-autotune-no-cudagraphs")


class ComputationConfig(BaseModel):
    """Computation optimization configuration."""

    compile_model: bool = False
    compile_mode: str = "default"
    # PA-1c: torch.compile `dynamic`. True (default) builds shape-generic kernels up front — PyG's
    # guidance for mini-batches whose graph sizes vary; False always specializes (recompiles per
    # new shape, then eager after torch's recompile limit); None lets torch auto-detect.
    compile_dynamic: bool | None = True
    use_cudnn_benchmark: bool = True
    enable_tf32: bool = True
    dataloader: DataLoaderConfig = Field(default_factory=DataLoaderConfig)

    @field_validator("compile_mode")
    @classmethod
    def validate_compile_mode(cls, v: str) -> str:
        """Reject modes torch.compile does not recognize (it would raise only at model build)."""
        if v not in _TORCH_COMPILE_MODES:
            raise ValueError(
                f"Invalid compile_mode '{v}'. Must be one of: {list(_TORCH_COMPILE_MODES)}"
            )
        return v


# PA-1a (F18): what MILIA's acceleration runtime (models/acceleration) can actually execute. Values the
# schema accepts but the runtime cannot honour are rejected when acceleration is enabled, so a
# misconfiguration fails at config load instead of mid-run (or silently, as fp8 → fp32 did).
_UNSUPPORTED_PRECISIONS: dict[str, str] = {
    "fp8": "the acceleration runtime has no fp8 autocast path (it would silently run in fp32); "
    "use 'bf16' or 'fp16'",
}
_UNIMPLEMENTED_STRATEGIES: dict[str, str] = {
    "deepspeed": "DeepSpeed is not implemented by MILIA's distributed runtime (wrap_model raises "
    "DistributedError); use 'ddp' or 'fsdp'",
}
# Strategies that need a package MILIA does not depend on: strategy → importable module name.
_OPTIONAL_STRATEGY_PACKAGES: dict[str, str] = {"horovod": "horovod"}


def _module_available(name: str) -> bool:
    """True when ``name`` is importable, without importing it (same probe as the runtime)."""
    try:
        return importlib.util.find_spec(name) is not None
    except ValueError:
        # Already in sys.modules with __spec__ unset (documented CPython behaviour) → present.
        return True


def _distributed_problems(dist: DistributedConfig) -> list[str]:
    """Runtime-support and topology problems of an ENABLED distributed configuration."""
    problems: list[str] = []
    strategy = dist.strategy
    if strategy == DistributedStrategy.NONE.value:
        problems.append(
            "distributed.strategy is 'none' while distributed.enabled is true — "
            "set distributed.enabled: false for single-device training"
        )
    elif strategy in _UNIMPLEMENTED_STRATEGIES:
        problems.append(f"distributed.strategy '{strategy}': {_UNIMPLEMENTED_STRATEGIES[strategy]}")
    elif strategy in _OPTIONAL_STRATEGY_PACKAGES and not _module_available(
        _OPTIONAL_STRATEGY_PACKAGES[strategy]
    ):
        package = _OPTIONAL_STRATEGY_PACKAGES[strategy]
        problems.append(
            f"distributed.strategy '{strategy}' requires the '{package}' package, which is not "
            f"installed (not a MILIA dependency)"
        )
    if dist.num_nodes < 1:
        problems.append(f"distributed.num_nodes must be >= 1 (got {dist.num_nodes})")
    elif dist.world_size < dist.num_nodes:
        problems.append(
            f"distributed.world_size ({dist.world_size}) must be >= num_nodes ({dist.num_nodes}): "
            f"each node runs at least one process"
        )
    if dist.num_nodes >= 1 and not 0 <= dist.node_rank < dist.num_nodes:
        problems.append(
            f"distributed.node_rank must be in [0, num_nodes) = [0, {dist.num_nodes}) "
            f"(got {dist.node_rank})"
        )
    if not 1 <= dist.master_port <= 65535:
        problems.append(f"distributed.master_port must be in [1, 65535] (got {dist.master_port})")
    return problems


class AccelerationConfig(BaseModel):
    """Hardware acceleration configuration."""

    enabled: bool = False
    device: DeviceConfig = Field(default_factory=DeviceConfig)
    distributed: DistributedConfig = Field(default_factory=DistributedConfig)
    memory: MemoryConfig = Field(default_factory=MemoryConfig)
    computation: ComputationConfig = Field(default_factory=ComputationConfig)

    @model_validator(mode="after")
    def validate_runtime_support(self) -> "AccelerationConfig":
        """When enabled, reject settings the acceleration runtime cannot execute (PA-1a).

        Inactive when ``enabled`` is false, so a disabled section keeps loading exactly as before.
        All problems are reported together.
        """
        if not self.enabled:
            return self
        problems: list[str] = []
        precision = self.memory.mixed_precision
        if precision in _UNSUPPORTED_PRECISIONS:
            problems.append(
                f"memory.mixed_precision '{precision}': {_UNSUPPORTED_PRECISIONS[precision]}"
            )
        # PA-2: torch DataLoader contract (torch/utils/data/dataloader.py). prefetch_factor with
        # num_workers == 0 is not an error here: the shipped default is 2 and the loader factory
        # passes it only when workers are used.
        loader = self.computation.dataloader
        if loader.num_workers < 0:
            problems.append(
                f"computation.dataloader.num_workers must be >= 0 (got {loader.num_workers})"
            )
        elif loader.persistent_workers and loader.num_workers == 0:
            problems.append(
                "computation.dataloader.persistent_workers needs num_workers > 0 "
                "(torch DataLoader raises otherwise)"
            )
        if loader.prefetch_factor < 0:
            problems.append(
                f"computation.dataloader.prefetch_factor must be >= 0 (got {loader.prefetch_factor})"
            )
        if self.distributed.enabled:
            problems.extend(_distributed_problems(self.distributed))
        if problems:
            raise ValueError(
                "Invalid acceleration configuration (acceleration.enabled: true):\n  - "
                + "\n  - ".join(problems)
            )
        return self

    def validate(self):
        """Backward compatible validate method (validation happens on construction)."""
        # Nested models are validated automatically by Pydantic
        pass


class QuantizationConfig(BaseModel):
    """Quantization configuration."""

    enabled: bool = False
    method: str = "dynamic"
    backend: str = "fbgemm"
    dtype: str = "qint8"


class PruningConfig(BaseModel):
    """Pruning configuration."""

    enabled: bool = False
    method: str = "magnitude"
    amount: float = 0.3
    iterative: bool = False
    iterations: int = 5


class DistillationConfig(BaseModel):
    """Knowledge distillation configuration."""

    enabled: bool = False
    teacher_checkpoint: str | None = None
    temperature: float = 3.0
    alpha: float = 0.5


class OptimizationConfig(BaseModel):
    """Model optimization configuration."""

    quantization: QuantizationConfig = Field(default_factory=QuantizationConfig)
    pruning: PruningConfig = Field(default_factory=PruningConfig)
    distillation: DistillationConfig = Field(default_factory=DistillationConfig)


class EdgeDeploymentConfig(BaseModel):
    """Edge deployment configuration."""

    target_device: str = "jetson_nano"
    optimization_level: str = "balanced"


class CloudDeploymentConfig(BaseModel):
    """Cloud deployment configuration."""

    provider: str | None = None
    instance_type: str | None = None
    accelerator: str = "gpu"
    auto_scaling: bool = False
    min_instances: int = 1
    max_instances: int = 10


class FederatedConfig(BaseModel):
    """Federated learning configuration."""

    num_clients: int = 10
    rounds: int = 50
    aggregation: str = "fedavg"
    client_selection: str = "random"


class DriftDetectionConfig(BaseModel):
    """Drift detection configuration."""

    enabled: bool = True
    method: str = "statistical"
    threshold: float = 0.1


class RetrainingConfig(BaseModel):
    """Retraining configuration."""

    enabled: bool = False
    trigger: str = "manual"
    schedule: str | None = None
    performance_threshold: float = 0.05


class MonitoringConfig(BaseModel):
    """Monitoring configuration."""

    enabled: bool = True
    metrics: list[str] = Field(
        default_factory=lambda: [
            "inference_latency",
            "throughput",
            "memory_usage",
            "prediction_accuracy",
        ]
    )
    drift_detection: DriftDetectionConfig = Field(default_factory=DriftDetectionConfig)
    retraining: RetrainingConfig = Field(default_factory=RetrainingConfig)


_DEPLOYMENT_CONFIG_DEPRECATION = (
    "ModelConfig.deployment and get_deployment_config() are deprecated and will be removed in "
    "MILIA 3.0.0: no code acts on this schema. Read the models.deployment section with "
    "milia_pipeline.models.deployment.settings.load_deployment_settings."
)


class DeploymentConfig(BaseModel):
    """Earlier deployment configuration; deprecated with ``ModelConfig.deployment`` (3.0.0)."""

    enabled: bool = False
    optimization: OptimizationConfig = Field(default_factory=OptimizationConfig)
    strategy: str = "cloud"
    edge: EdgeDeploymentConfig = Field(default_factory=EdgeDeploymentConfig)
    cloud: CloudDeploymentConfig = Field(default_factory=CloudDeploymentConfig)
    federated: FederatedConfig = Field(default_factory=FederatedConfig)
    monitoring: MonitoringConfig = Field(default_factory=MonitoringConfig)

    @model_validator(mode="after")
    def validate_strategy(self) -> "DeploymentConfig":
        """Validate strategy if deployment is enabled."""
        if self.enabled:
            try:
                DeploymentStrategy(self.strategy)
            except ValueError:
                valid_strategies = [s.value for s in DeploymentStrategy]
                raise ValueError(
                    f"Invalid deployment strategy '{self.strategy}'. "
                    f"Must be one of: {valid_strategies}"
                ) from None
        return self

    def validate(self):
        """Backward compatible validate method (validation happens on construction)."""
        pass


class PluginsConfig(BaseModel):
    """
    Model plugins configuration.

    Attributes:
        plugin_paths: User plugin directories: absolute, ``~/...``, or relative to the
            configuration root (see ``milia_pipeline.models._model_plugin_paths``).
        include_builtin: Also scan the built-in container ``milia_pipeline/plugins/models``.
        discover_entry_points: Also discover plugins from installed distributions.
    """

    enabled: bool = True
    plugin_paths: list[str] = Field(default_factory=list)
    include_builtin: bool = True
    discover_entry_points: bool = True
    auto_discover: bool = True
    auto_validate: bool = True
    validation_level: str = "standard"


# =============================================================================
# HPO CONFIGURATION CLASSES (Phase 8)
# =============================================================================
# Note: Full implementation in milia_pipeline/models/hpo/hpo_config.py
# These are bridge classes for integration with config system


class HPOSearchSpaceParamBridge(BaseModel):
    """
    Bridge class for HPO search space parameter.

    Defines a single hyperparameter's search space configuration.

    Attributes:
        type: Parameter type (int, float, categorical, loguniform)
        low: Lower bound for numeric types
        high: Upper bound for numeric types
        step: Step size for int types (optional)
        choices: List of choices for categorical type
        log: Whether to use log scale (for float type)
    """

    type: HPOParamType
    low: float | None = None
    high: float | None = None
    step: int | None = None
    choices: list[Any] | None = None
    log: bool = False


class HPOPrunerConfigBridge(BaseModel):
    """
    Bridge class for HPO pruner configuration.

    Configures early trial termination strategy.

    Attributes:
        type: Pruner type (median, hyperband, percentile, none)
        n_startup_trials: Trials before pruning begins
        n_warmup_steps: Epochs before pruning within a trial
        interval_steps: Check pruning every N steps
        percentile: For percentile pruner (default: 25.0)
        lower: For Threshold pruner, finite (prune below it)
        upper: For Threshold pruner, finite (prune above it); Threshold needs lower, upper or both,
            with lower <= upper (same rule as ``hpo_config.PrunerConfig``)
        p_threshold: For Wilcoxon pruner, in (0, 1] (default: 0.1)
        n_startup_steps: For Wilcoxon pruner, folds before the first test (default: 2)
    """

    type: HPOPrunerType = HPOPrunerType.MEDIAN
    n_startup_trials: int = 5
    n_warmup_steps: int = 10
    interval_steps: int = 1
    percentile: float = 25.0
    lower: float | None = Field(default=None, allow_inf_nan=False)
    upper: float | None = Field(default=None, allow_inf_nan=False)
    p_threshold: float = Field(default=0.1, gt=0.0, le=1.0)
    n_startup_steps: int = Field(default=2, ge=0)

    @model_validator(mode="after")
    def validate_threshold_bounds(self) -> "HPOPrunerConfigBridge":
        """Same rule as ``hpo_config.PrunerConfig``: the Threshold pruner needs a bound, lower <= upper."""
        if self.type is HPOPrunerType.THRESHOLD:
            if self.lower is None and self.upper is None:
                raise ValueError(
                    "Pruner 'threshold' needs 'lower', 'upper' or both (prune when an intermediate "
                    "value falls below lower or rises above upper)"
                )
            if self.lower is not None and self.upper is not None and self.lower > self.upper:
                raise ValueError(
                    f"Pruner 'threshold' needs lower <= upper (got lower={self.lower}, "
                    f"upper={self.upper})"
                )
        return self


class HPOSamplerConfigBridge(BaseModel):
    """
    Bridge class for HPO sampler configuration.

    Configures hyperparameter suggestion strategy.

    Attributes:
        type: Sampler type (tpe, random, cmaes, grid)
        n_startup_trials: Random trials before Bayesian optimization
        seed: Random seed for reproducibility
        multivariate: Whether to use multivariate TPE
        constant_liar: Penalize trials running in other workers (default True, same as
            ``hpo_config.SamplerConfig``, P2-3c)
    """

    type: HPOSamplerType = HPOSamplerType.TPE
    n_startup_trials: int = 10
    seed: int | None = None
    multivariate: bool = True
    constant_liar: bool = True


class HPOStorageConfigBridge(BaseModel):
    """
    Bridge class for HPO study storage selection (P2-1).

    Mirrors ``hpo_config.StorageConfig`` acceptance (kept local: this module never imports the HPO
    package). The URL itself is resolved only by the execution path (``StudyConfig.resolve_storage_url``).

    Attributes:
        kind: Storage backend kind ("rdb", "journal_file")
        url_env: Name of the environment variable holding the storage URL (rdb)
        url_file: Path of a file holding the storage URL (rdb, exclusive with url_env, P2-4a)
        journal_path: Journal log file path (journal_file, P2-2a)
        journal_lock: Journal lock "symlink" or "open" (journal_file, P2-7; None = Optuna's default)
        engine_kwargs: Keyword arguments for ``sqlalchemy.create_engine`` (rdb, P2-2a)
        heartbeat_interval: Seconds between trial heartbeats (rdb, P2-2b)
        grace_period: Seconds without heartbeat before a running trial is failed (rdb, P2-2b)
        max_retry: Maximum re-runs of a heartbeat-stale trial (rdb, P2-2b)
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["rdb", "journal_file"]
    url_env: str | None = None
    url_file: str | None = None
    journal_path: str | None = None
    journal_lock: Literal["symlink", "open"] | None = None
    engine_kwargs: dict[str, Any] | None = None
    heartbeat_interval: int | None = Field(default=None, strict=True, ge=1)
    grace_period: int | None = Field(default=None, strict=True, ge=1)
    max_retry: int | None = Field(default=None, strict=True, ge=1)

    @field_validator("url_env")
    @classmethod
    def validate_url_env(cls, v: str | None) -> str | None:
        """Validate ``url_env`` is a portable environment-variable name."""
        if v is not None and not _HPO_ENV_VAR_NAME.fullmatch(v):
            raise ValueError(
                f"url_env must be an environment variable name (letters, digits, '_', not starting "
                f"with a digit), got '{v}'"
            )
        return v

    @field_validator("journal_path", "url_file")
    @classmethod
    def validate_path(cls, v: str | None, info: ValidationInfo) -> str | None:
        """Validate ``journal_path`` / ``url_file`` is a non-blank path."""
        if v is not None and not v.strip():
            raise ValueError(f"{info.field_name} cannot be empty")
        return v

    @model_validator(mode="after")
    def validate_fields_for_kind(self) -> "HPOStorageConfigBridge":
        """Same per-kind field rule as ``StorageConfig`` (required / one-of / accepted fields)."""
        required, optional = _HPO_STORAGE_KIND_FIELDS[self.kind]
        missing = [name for name in sorted(required) if getattr(self, name) is None]
        if missing:
            raise ValueError(f"storage_options kind '{self.kind}' requires: {', '.join(missing)}")
        one_of = _HPO_STORAGE_KIND_ONE_OF[self.kind]
        if one_of and sum(getattr(self, name) is not None for name in one_of) != 1:
            raise ValueError(
                f"storage_options kind '{self.kind}' requires exactly one of: {', '.join(one_of)}"
            )
        foreign = [
            name
            for name in sorted(_HPO_STORAGE_FIELDS - required - optional)
            if getattr(self, name) is not None
        ]
        if foreign:
            raise ValueError(
                f"storage_options kind '{self.kind}' does not accept: {', '.join(foreign)}"
            )
        return self

    @model_validator(mode="after")
    def validate_heartbeat(self) -> "HPOStorageConfigBridge":
        """Same heartbeat coherence rule as ``StorageConfig`` (P2-2b)."""
        if self.heartbeat_interval is None:
            orphans = [n for n in ("grace_period", "max_retry") if getattr(self, n) is not None]
            if orphans:
                raise ValueError(f"{', '.join(orphans)} require(s) heartbeat_interval")
        elif self.grace_period is not None and self.grace_period <= self.heartbeat_interval:
            raise ValueError(
                f"grace_period ({self.grace_period}) must be greater than heartbeat_interval "
                f"({self.heartbeat_interval}); omit it for Optuna's default of 2 * heartbeat_interval"
            )
        return self


class HPOObjectiveConfigBridge(BaseModel):
    """One objective of a multi-objective study (mirrors ``hpo_config.ObjectiveConfig``)."""

    model_config = ConfigDict(extra="forbid")

    metric: str
    direction: HPODirection = HPODirection.MINIMIZE

    @field_validator("metric")
    @classmethod
    def validate_metric(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("objective metric cannot be empty")
        return v


class HPOStudyConfigBridge(BaseModel):
    """
    Bridge class for HPO study configuration.

    Configures the optimization study settings.

    Attributes:
        direction: Optimization direction (minimize/maximize)
        metric: Metric name to optimize (must match Trainer output)
        study_name: Name for the study (for persistence)
        storage: Storage URL (None for in-memory, "sqlite:///file.db" for persistence)
        storage_options: Storage URL from an environment variable or a file; exclusive with
            ``storage`` (P2-1, P2-4a)
        load_if_exists: Whether to resume existing study
        objectives: Two or more objectives (metric + direction) instead of ``metric`` / ``direction``
    """

    direction: HPODirection = HPODirection.MINIMIZE
    metric: str = "val_loss"
    study_name: str = "milia_hpo"
    storage: str | None = None
    storage_options: HPOStorageConfigBridge | None = None
    load_if_exists: bool = True
    objectives: tuple[HPOObjectiveConfigBridge, ...] | None = Field(default=None, min_length=2)

    @model_validator(mode="after")
    def validate_objectives(self) -> "HPOStudyConfigBridge":
        """Same rule as ``StudyConfig``: ``objectives`` replaces ``metric`` / ``direction``, each metric once."""
        if self.objectives is None:
            return self
        both = sorted({"metric", "direction"} & self.model_fields_set)
        if both:
            raise ValueError(
                f"Set either study.objectives or study.{' / study.'.join(both)}, not both"
            )
        metrics = [objective.metric for objective in self.objectives]
        repeated = sorted({m for m in metrics if metrics.count(m) > 1})
        if repeated:
            raise ValueError(f"study.objectives repeats metric(s): {', '.join(repeated)}")
        return self

    @model_validator(mode="after")
    def validate_single_storage_source(self) -> "HPOStudyConfigBridge":
        """Reject ``storage`` and ``storage_options`` together (same rule as ``StudyConfig``)."""
        if self.storage is not None and self.storage_options is not None:
            raise ValueError(
                "Set either study.storage (URL) or study.storage_options (URL from an environment "
                "variable), not both"
            )
        return self


class HPOConfigBridge(BaseModel):
    """
    Bridge class for HPO configuration.

    Integrates HPO settings with the config bridge system.
    Full implementation in milia_pipeline/models/hpo/hpo_config.py

    This is the MASTER SWITCH configuration that enables/disables HPO
    and configures all aspects of hyperparameter optimization.

    Attributes:
        enabled: MASTER SWITCH - enables HPO when True
        backend: HPO backend ("optuna"; "ray_tune" is reserved and rejected)
        n_trials: Number of trials to run (per process)
        n_trials_total: Study-wide budget of finished trials across workers (P2-3a; None = off)
        show_progress_bar: Optuna progress bar (P2-3d; None = automatic: off in workers)
        gc_after_trial: Garbage collection after every trial (P2-6; default False)
        timeout: Maximum time in seconds (None for no limit)
        n_jobs: Number of parallel jobs (1 for sequential)
        search_space: Hyperparameter search space configuration
        pruner: Pruner configuration
        sampler: Sampler configuration
        study: Study configuration
        cv_folds: Number of cross-validation folds (0 for no CV)
        cv_metric_aggregation: How to aggregate CV metrics ("mean", "median", "min", "max")
    """

    enabled: bool = False
    backend: str = "optuna"
    n_trials: int = 100
    n_trials_total: int | None = Field(default=None, strict=True, ge=1)
    show_progress_bar: bool | None = Field(default=None, strict=True)
    gc_after_trial: bool = Field(default=False, strict=True)
    timeout: int | None = None
    n_jobs: int = 1
    search_space: dict[str, dict[str, HPOSearchSpaceParamBridge]] = Field(default_factory=dict)
    pruner: HPOPrunerConfigBridge = Field(default_factory=HPOPrunerConfigBridge)
    sampler: HPOSamplerConfigBridge = Field(default_factory=HPOSamplerConfigBridge)
    study: HPOStudyConfigBridge = Field(default_factory=HPOStudyConfigBridge)
    cv_folds: int = 0
    cv_metric_aggregation: str = "mean"

    @field_validator("backend")
    @classmethod
    def validate_backend(cls, v: str) -> str:
        """Validate backend is an implemented HPO backend (same rule as ``HPOConfig``, P1-6b)."""
        if v == "ray_tune":
            raise ValueError("HPO backend 'ray_tune' is not implemented yet; use 'optuna'")
        if v not in _SUPPORTED_HPO_BACKENDS:
            raise ValueError(
                f"Unknown HPO backend: '{v}'. Must be one of: {list(_SUPPORTED_HPO_BACKENDS)}"
            )
        return v

    @field_validator("n_trials")
    @classmethod
    def validate_n_trials(cls, v: int) -> int:
        """Validate n_trials is at least 1."""
        if v < 1:
            raise ValueError(f"n_trials must be at least 1, got {v}")
        return v

    @field_validator("timeout")
    @classmethod
    def validate_timeout(cls, v: int | None) -> int | None:
        """Validate timeout is positive or None."""
        if v is not None and v < 1:
            raise ValueError(f"timeout must be positive or None, got {v}")
        return v

    @field_validator("n_jobs")
    @classmethod
    def validate_n_jobs(cls, v: int) -> int:
        """Validate n_jobs is at least 1."""
        if v < 1:
            raise ValueError(f"n_jobs must be at least 1, got {v}")
        return v

    @field_validator("cv_folds")
    @classmethod
    def validate_cv_folds(cls, v: int) -> int:
        """Validate cv_folds is non-negative."""
        if v < 0:
            raise ValueError(f"cv_folds must be non-negative, got {v}")
        return v

    @field_validator("cv_metric_aggregation")
    @classmethod
    def validate_cv_metric_aggregation(cls, v: str) -> str:
        """Validate cv_metric_aggregation is a valid value."""
        valid_values = ("mean", "median", "min", "max")
        if v not in valid_values:
            raise ValueError(
                f"Invalid cv_metric_aggregation: '{v}'. Must be one of: {valid_values}"
            )
        return v

    @model_validator(mode="after")
    def validate_multi_objective(self) -> "HPOConfigBridge":
        """Same rule as ``HPOConfig``: no pruning and no CMA-ES with several objectives."""
        if self.study.objectives is None:
            return self
        if self.pruner.type is not HPOPrunerType.NONE:
            raise ValueError(
                f"Multi-objective studies cannot prune (Optuna does not support Trial.report for "
                f"several objectives); set pruner.type to 'none' (got '{self.pruner.type.value}')"
            )
        if self.sampler.type is HPOSamplerType.CMAES:
            raise ValueError(
                "Sampler 'cmaes' supports one objective only; use 'tpe', 'gp', 'nsgaii', 'random', "
                "'qmc' or 'grid' with study.objectives"
            )
        return self

    @model_validator(mode="after")
    def validate_wilcoxon_pruner(self) -> "HPOConfigBridge":
        """Same rule as ``HPOConfig``: the Wilcoxon pruner needs cross-validation with the fold mean
        and enough folds for a test to stop a trial before its last fold."""
        if self.pruner.type is not HPOPrunerType.WILCOXON:
            return self
        if self.cv_folds < 2:
            raise ValueError(
                f"Pruner 'wilcoxon' compares per-fold scores and needs cross-validation; set "
                f"cv_folds >= 2 (got {self.cv_folds})"
            )
        if self.cv_metric_aggregation != "mean":
            raise ValueError(
                f"Pruner 'wilcoxon' needs cv_metric_aggregation 'mean' (got "
                f"'{self.cv_metric_aggregation}')"
            )
        # Exact one-sided signed-rank test: n folds give p >= 0.5**n
        earliest = max(2, self.pruner.n_startup_steps)
        while 0.5**earliest >= self.pruner.p_threshold:
            earliest += 1
        if earliest >= self.cv_folds:
            raise ValueError(
                f"Pruner 'wilcoxon' with p_threshold={self.pruner.p_threshold} and n_startup_steps="
                f"{self.pruner.n_startup_steps} can stop a trial only after {earliest} folds; set "
                f"cv_folds > {earliest} (got {self.cv_folds})"
            )
        return self

    def validate(self):
        """Backward compatible validate method (validation happens on construction)."""
        pass


# =============================================================================
# MAIN MODEL CONFIGURATION
# =============================================================================


class ModelConfig(BaseModel):
    """
    Complete models module configuration.

    This is the main configuration container that holds all model-related
    settings across all phases (Core, Acceleration, Deployment, Plugins, HPO).

    Attributes:
        enabled: Whether models module is enabled
        selection: Model selection configuration
        hyperparameters: Model hyperparameters
        training: Training configuration
        evaluation: Evaluation configuration
        acceleration: Hardware acceleration configuration (Phase 2)
        deployment: Deprecated (removal in 3.0.0): the earlier deployment schema, which no code
            acts on; reading it emits ``DeprecationWarning``. The ``models.deployment`` section
            is read by ``milia_pipeline.models.deployment.settings.load_deployment_settings``.
        plugins: Plugin system configuration
        hpo: HPO configuration (Phase 8)
        raw: Raw configuration dictionary
    """

    enabled: bool = False
    selection: ModelSelectionConfig = Field(
        default_factory=lambda: ModelSelectionConfig(task_type="graph_regression", model_name="GCN")
    )
    hyperparameters: dict[str, Any] = Field(default_factory=dict)
    training: TrainingConfig = Field(default_factory=TrainingConfig)
    evaluation: EvaluationConfig = Field(default_factory=EvaluationConfig)
    acceleration: AccelerationConfig = Field(default_factory=AccelerationConfig)
    deployment: DeploymentConfig = Field(
        default_factory=DeploymentConfig, deprecated=_DEPLOYMENT_CONFIG_DEPRECATION
    )
    plugins: PluginsConfig = Field(default_factory=PluginsConfig)
    hpo: HPOConfigBridge = Field(default_factory=HPOConfigBridge)
    raw: dict[str, Any] = Field(default_factory=dict)

    def validate(self):
        """
        Backward compatible validate method (validation happens on construction).

        Note: Pydantic validates all nested models automatically on construction.
        This method is kept for backward compatibility with existing code that
        calls config.validate() explicitly.
        """
        # All validation happens automatically on construction
        pass

    def is_phase_enabled(self, phase: str) -> bool:
        """
        Check if a specific phase is enabled.

        Args:
            phase: Phase name ('core', 'acceleration', 'deployment', 'plugins', 'hpo')

        Returns:
            True if phase is enabled
        """
        phase_map = {
            "core": self.enabled,
            "acceleration": self.enabled and self.acceleration.enabled,
            # The field itself, without the deprecated attribute access.
            "deployment": self.enabled and self.__dict__["deployment"].enabled,
            "plugins": self.enabled and self.plugins.enabled,
            "hpo": self.enabled and self.hpo.enabled,
        }
        return phase_map.get(phase.lower(), False)

    @classmethod
    def from_dict(cls, config_dict: dict[str, Any]) -> "ModelConfig":
        """
        Create ModelConfig from dictionary.

        Args:
            config_dict: Configuration dictionary from YAML

        Returns:
            ModelConfig instance
        """

        # Helper function to safely get nested config
        def get_config(key: str, default_factory):
            return config_dict.get(
                key, default_factory() if callable(default_factory) else default_factory
            )

        # Parse selection
        selection_dict = get_config("selection", {})
        selection = ModelSelectionConfig(
            task_type=selection_dict.get("task_type", "graph_regression"),
            model_name=selection_dict.get("model_name", "GCN"),
            baseline_model=selection_dict.get("baseline_model"),
        )

        # Parse hyperparameters
        hyperparameters = get_config("hyperparameters", {})

        # Parse training config
        training_dict = get_config("training", {})

        # Data split
        split_dict = training_dict.get("data_split", {})
        data_split = DataSplitConfig(
            method=split_dict.get("method"),
            train_ratio=split_dict.get("train_ratio", 0.8),
            val_ratio=split_dict.get("val_ratio", 0.1),
            test_ratio=split_dict.get("test_ratio", 0.1),
            random_seed=split_dict.get("random_seed", 42),
            shuffle=split_dict.get("shuffle", True),
            stratify_by=split_dict.get("stratify_by"),
        )

        # Loss config
        loss_dict = training_dict.get("loss", {})
        loss = LossConfig(name=loss_dict.get("name"), params=loss_dict.get("params", {}))

        # Optimizer config
        opt_dict = training_dict.get("optimizer", {})
        optimizer = OptimizerConfig(
            name=opt_dict.get("name", "adam"),
            params=opt_dict.get("params", {"lr": 0.001, "weight_decay": 0.0001}),
        )

        # Scheduler config
        sched_dict = training_dict.get("scheduler", {})
        scheduler = SchedulerConfig(
            enabled=sched_dict.get("enabled", True),
            name=sched_dict.get("name", "reduce_on_plateau"),
            params=sched_dict.get("params", {}),
        )

        # Callbacks config
        callbacks_dict = training_dict.get("callbacks", {})
        callbacks = CallbacksConfig(
            early_stopping=CallbackConfig(**callbacks_dict.get("early_stopping", {}))
            if "early_stopping" in callbacks_dict
            else CallbackConfig(),
            model_checkpoint=CallbackConfig(**callbacks_dict.get("model_checkpoint", {}))
            if "model_checkpoint" in callbacks_dict
            else CallbackConfig(),
            tensorboard=CallbackConfig(**callbacks_dict.get("tensorboard", {}))
            if "tensorboard" in callbacks_dict
            else CallbackConfig(),
            lr_monitor=CallbackConfig(**callbacks_dict.get("lr_monitor", {}))
            if "lr_monitor" in callbacks_dict
            else CallbackConfig(),
            progress_bar=CallbackConfig(**callbacks_dict.get("progress_bar", {}))
            if "progress_bar" in callbacks_dict
            else CallbackConfig(),
        )

        # Validation config
        val_dict = training_dict.get("validation", {})
        validation = ValidationConfig(
            check_val_every_n_epoch=val_dict.get("check_val_every_n_epoch", 1),
            val_check_interval=val_dict.get("val_check_interval"),
        )

        # Logging config
        log_dict = training_dict.get("logging", {})
        logging_config = LoggingConfig(
            log_every_n_steps=log_dict.get("log_every_n_steps", 50),
            log_metrics=log_dict.get("log_metrics", True),
            log_gradients=log_dict.get("log_gradients", False),
            log_weights=log_dict.get("log_weights", False),
        )

        training = TrainingConfig(
            data_split=data_split,
            loss=loss,
            optimizer=optimizer,
            scheduler=scheduler,
            callbacks=callbacks,
            validation=validation,
            logging=logging_config,
        )

        # Parse evaluation config
        eval_dict = get_config("evaluation", {})
        evaluation = EvaluationConfig(
            metrics=eval_dict.get("metrics"),
            test_after_training=eval_dict.get("test_after_training", True),
            save_predictions=eval_dict.get("save_predictions", True),
            predictions_dir=eval_dict.get("predictions_dir"),
        )

        # Parse acceleration config (Phase 2)
        accel_dict = get_config("acceleration", {})
        acceleration = cls._parse_acceleration_config(accel_dict)

        # Parse deployment config (Phase 3)
        deploy_dict = get_config("deployment", {})
        deployment = cls._parse_deployment_config(deploy_dict)

        # Parse plugins config
        plugins_dict = get_config("plugins", {})
        plugins = PluginsConfig(
            enabled=plugins_dict.get("enabled", True),
            plugin_paths=plugins_dict.get("plugin_paths", []),
            include_builtin=plugins_dict.get("include_builtin", True),
            discover_entry_points=plugins_dict.get("discover_entry_points", True),
            auto_discover=plugins_dict.get("auto_discover", True),
            auto_validate=plugins_dict.get("auto_validate", True),
            validation_level=plugins_dict.get("validation_level", "standard"),
        )

        # Parse HPO config (Phase 8)
        hpo_dict = get_config("hpo", {})
        hpo = cls._parse_hpo_config(hpo_dict)

        return cls(
            enabled=config_dict.get("enabled", False),
            selection=selection,
            hyperparameters=hyperparameters,
            training=training,
            evaluation=evaluation,
            acceleration=acceleration,
            deployment=deployment,
            plugins=plugins,
            hpo=hpo,
            raw=config_dict,
        )

    @staticmethod
    def _parse_acceleration_config(accel_dict: dict[str, Any]) -> AccelerationConfig:
        """Parse acceleration configuration."""
        # Device config
        device_dict = accel_dict.get("device", {})
        device = DeviceConfig(
            type=device_dict.get("type", "auto"),
            gpu_ids=device_dict.get("gpu_ids", [0]),
            allow_fallback=device_dict.get("allow_fallback", True),
        )

        # Distributed config
        dist_dict = accel_dict.get("distributed", {})
        distributed = DistributedConfig(
            enabled=dist_dict.get("enabled", False),
            strategy=dist_dict.get("strategy", "ddp"),
            ddp=DDPConfig(**dist_dict.get("ddp", {})),
            fsdp=FSDPConfig(**dist_dict.get("fsdp", {})),
            deepspeed=DeepSpeedConfig(**dist_dict.get("deepspeed", {})),
            num_nodes=dist_dict.get("num_nodes", 1),
            world_size=dist_dict.get("world_size", 1),
            node_rank=dist_dict.get("node_rank", 0),
            master_addr=dist_dict.get("master_addr", "localhost"),
            master_port=dist_dict.get("master_port", 12355),
        )

        # Memory config
        mem_dict = accel_dict.get("memory", {})
        memory = MemoryConfig(
            mixed_precision=mem_dict.get("mixed_precision", "no"),
            gradient_checkpointing=mem_dict.get("gradient_checkpointing", False),
            gradient_accumulation_steps=mem_dict.get("gradient_accumulation_steps", 1),
            max_memory_per_gpu=mem_dict.get("max_memory_per_gpu"),
            empty_cache_interval=mem_dict.get("empty_cache_interval", 0),
        )

        # Computation config
        comp_dict = accel_dict.get("computation", {})
        dataloader_dict = comp_dict.get("dataloader", {})
        computation = ComputationConfig(
            compile_model=comp_dict.get("compile_model", False),
            compile_mode=comp_dict.get("compile_mode", "default"),
            compile_dynamic=comp_dict.get("compile_dynamic", True),
            use_cudnn_benchmark=comp_dict.get("use_cudnn_benchmark", True),
            enable_tf32=comp_dict.get("enable_tf32", True),
            dataloader=DataLoaderConfig(**dataloader_dict),
        )

        return AccelerationConfig(
            enabled=accel_dict.get("enabled", False),
            device=device,
            distributed=distributed,
            memory=memory,
            computation=computation,
        )

    @staticmethod
    def _parse_deployment_config(deploy_dict: dict[str, Any]) -> DeploymentConfig:
        """Parse deployment configuration."""
        # Optimization config
        opt_dict = deploy_dict.get("optimization", {})
        optimization = OptimizationConfig(
            quantization=QuantizationConfig(**opt_dict.get("quantization", {})),
            pruning=PruningConfig(**opt_dict.get("pruning", {})),
            distillation=DistillationConfig(**opt_dict.get("distillation", {})),
        )

        # Edge config
        edge_dict = deploy_dict.get("edge", {})
        edge = EdgeDeploymentConfig(
            target_device=edge_dict.get("target_device", "jetson_nano"),
            optimization_level=edge_dict.get("optimization_level", "balanced"),
        )

        # Cloud config
        cloud_dict = deploy_dict.get("cloud", {})
        cloud = CloudDeploymentConfig(
            provider=cloud_dict.get("provider"),
            instance_type=cloud_dict.get("instance_type"),
            accelerator=cloud_dict.get("accelerator", "gpu"),
            auto_scaling=cloud_dict.get("auto_scaling", False),
            min_instances=cloud_dict.get("min_instances", 1),
            max_instances=cloud_dict.get("max_instances", 10),
        )

        # Federated config
        fed_dict = deploy_dict.get("federated", {})
        federated = FederatedConfig(
            num_clients=fed_dict.get("num_clients", 10),
            rounds=fed_dict.get("rounds", 50),
            aggregation=fed_dict.get("aggregation", "fedavg"),
            client_selection=fed_dict.get("client_selection", "random"),
        )

        # Monitoring config
        mon_dict = deploy_dict.get("monitoring", {})
        drift_dict = mon_dict.get("drift_detection", {})
        retrain_dict = mon_dict.get("retraining", {})
        monitoring = MonitoringConfig(
            enabled=mon_dict.get("enabled", True),
            metrics=mon_dict.get(
                "metrics",
                ["inference_latency", "throughput", "memory_usage", "prediction_accuracy"],
            ),
            drift_detection=DriftDetectionConfig(**drift_dict),
            retraining=RetrainingConfig(**retrain_dict),
        )

        return DeploymentConfig(
            enabled=deploy_dict.get("enabled", False),
            optimization=optimization,
            strategy=deploy_dict.get("strategy", "cloud"),
            edge=edge,
            cloud=cloud,
            federated=federated,
            monitoring=monitoring,
        )

    @staticmethod
    def _parse_hpo_config(hpo_dict: dict[str, Any]) -> HPOConfigBridge:
        """
        Parse HPO configuration.

        Args:
            hpo_dict: HPO configuration dictionary from YAML

        Returns:
            HPOConfigBridge instance
        """
        if not hpo_dict:
            return HPOConfigBridge()

        # Parse pruner config
        pruner_dict = hpo_dict.get("pruner", {})
        pruner_type_str = pruner_dict.get("type", "median")
        pruner_type = _parse_hpo_enum(HPOPrunerType, pruner_type_str, "pruner.type")

        pruner = HPOPrunerConfigBridge(
            type=pruner_type,
            n_startup_trials=pruner_dict.get("n_startup_trials", 5),
            n_warmup_steps=pruner_dict.get("n_warmup_steps", 10),
            interval_steps=pruner_dict.get("interval_steps", 1),
            percentile=pruner_dict.get("percentile", 25.0),
            lower=pruner_dict.get("lower"),
            upper=pruner_dict.get("upper"),
            p_threshold=pruner_dict.get("p_threshold", 0.1),
            n_startup_steps=pruner_dict.get("n_startup_steps", 2),
        )

        # Parse sampler config
        sampler_dict = hpo_dict.get("sampler", {})
        sampler_type_str = sampler_dict.get("type", "tpe")
        sampler_type = _parse_hpo_enum(
            HPOSamplerType, sampler_type_str, "sampler.type", _UNSUPPORTED_HPO_SAMPLERS
        )
        if sampler_type in _UNSUPPORTED_HPO_SAMPLERS:
            raise ValueError(
                f"Sampler '{sampler_type.value}' is not available on the pinned Optuna; use 'tpe' "
                "(TPESampler supports multi-objective optimization)"
            )

        sampler = HPOSamplerConfigBridge(
            type=sampler_type,
            n_startup_trials=sampler_dict.get("n_startup_trials", 10),
            seed=sampler_dict.get("seed"),
            multivariate=sampler_dict.get("multivariate", True),
            constant_liar=sampler_dict.get("constant_liar", True),
        )

        # Parse study config
        study_dict = hpo_dict.get("study", {})
        # metric / direction only when given, so a study with `objectives` can tell them apart from
        # their defaults (same as StudyConfig(**study_dict) on the execution path)
        single_objective: dict[str, Any] = {}
        if "direction" in study_dict:
            single_objective["direction"] = _parse_hpo_enum(
                HPODirection, study_dict["direction"], "study.direction"
            )
        if "metric" in study_dict:
            single_objective["metric"] = study_dict["metric"]
        objectives = study_dict.get("objectives")
        if isinstance(objectives, list):
            objectives = tuple(
                {
                    **objective,
                    "direction": _parse_hpo_enum(
                        HPODirection, objective["direction"], f"study.objectives[{index}].direction"
                    ),
                }
                if isinstance(objective, dict) and "direction" in objective
                else objective
                for index, objective in enumerate(objectives)
            )

        study = HPOStudyConfigBridge(
            **single_objective,
            study_name=study_dict.get("study_name", "milia_hpo"),
            storage=study_dict.get("storage"),
            storage_options=study_dict.get("storage_options"),
            load_if_exists=study_dict.get("load_if_exists", True),
            objectives=objectives,
        )

        # Parse search space
        search_space: dict[str, dict[str, HPOSearchSpaceParamBridge]] = {}
        raw_search_space = hpo_dict.get("search_space", {})

        for category, params in raw_search_space.items():
            search_space[category] = {}
            for param_name, param_config in params.items():
                param_type_str = param_config.get("type", "float")
                param_type = _parse_hpo_enum(
                    HPOParamType,
                    param_type_str,
                    f"search_space.{category}.{param_name}.type",
                )

                search_space[category][param_name] = HPOSearchSpaceParamBridge(
                    type=param_type,
                    low=param_config.get("low"),
                    high=param_config.get("high"),
                    step=param_config.get("step"),
                    choices=param_config.get("choices"),
                    log=param_config.get("log", False),
                )

        return HPOConfigBridge(
            enabled=hpo_dict.get("enabled", False),
            backend=hpo_dict.get("backend", "optuna"),
            n_trials=hpo_dict.get("n_trials", 100),
            n_trials_total=hpo_dict.get("n_trials_total"),
            show_progress_bar=hpo_dict.get("show_progress_bar"),
            gc_after_trial=hpo_dict.get("gc_after_trial", False),
            timeout=hpo_dict.get("timeout"),
            n_jobs=hpo_dict.get("n_jobs", 1),
            search_space=search_space,
            pruner=pruner,
            sampler=sampler,
            study=study,
            cv_folds=hpo_dict.get("cv_folds", 0),
            cv_metric_aggregation=hpo_dict.get("cv_metric_aggregation", "mean"),
        )

    @classmethod
    def from_yaml(cls, config_path: Path | None = None) -> "ModelConfig":
        """
        Load configuration from YAML file.

        Args:
            config_path: Path to config.yaml (default: uses config loader)

        Returns:
            ModelConfig instance

        Example:
            >>> config = ModelConfig.from_yaml()
            >>> print(config.selection.model_name)
            'GCN'
        """
        try:
            full_config = load_config(config_path)
        except Exception as e:
            raise ConfigurationError(f"Failed to load config: {e}") from e

        models_config = full_config.get("models", {})

        if not models_config:
            logger.warning("No 'models' section found in config.yaml - using defaults")
            models_config = {}

        return cls.from_dict(models_config)


# =============================================================================
# CONFIGURATION ACCESSOR FUNCTIONS
# =============================================================================


def get_models_config(config_path: Path | None = None) -> ModelConfig:
    """
    Get models module configuration.

    Args:
        config_path: Optional path to config.yaml

    Returns:
        ModelConfig instance

    Example:
        >>> config = get_models_config()
        >>> print(f"Model: {config.selection.model_name}")
        >>> print(f"Task: {config.selection.task_type}")
    """
    return ModelConfig.from_yaml(config_path)


def is_models_enabled(config_path: Path | None = None) -> bool:
    """
    Check if models module is enabled.

    Args:
        config_path: Optional path to config.yaml

    Returns:
        True if models module is enabled
    """
    config = get_models_config(config_path)
    return config.enabled


def get_model_selection(config_path: Path | None = None) -> ModelSelectionConfig:
    """
    Get model selection configuration.

    Args:
        config_path: Optional path to config.yaml

    Returns:
        ModelSelectionConfig instance
    """
    config = get_models_config(config_path)
    return config.selection


def get_training_config(config_path: Path | None = None) -> TrainingConfig:
    """
    Get training configuration.

    Args:
        config_path: Optional path to config.yaml

    Returns:
        TrainingConfig instance
    """
    config = get_models_config(config_path)
    return config.training


def get_acceleration_config(config_path: Path | None = None) -> AccelerationConfig:
    """
    Get acceleration configuration.

    Args:
        config_path: Optional path to config.yaml

    Returns:
        AccelerationConfig instance
    """
    config = get_models_config(config_path)
    return config.acceleration


def get_deployment_config(config_path: Path | None = None) -> DeploymentConfig:
    """
    Get the earlier deployment configuration (deprecated, removal in 3.0.0).

    Emits ``DeprecationWarning``: no code acts on this schema. Read the ``models.deployment``
    section with ``milia_pipeline.models.deployment.settings.load_deployment_settings``.

    Args:
        config_path: Optional path to config.yaml

    Returns:
        DeploymentConfig instance
    """
    warnings.warn(_DEPLOYMENT_CONFIG_DEPRECATION, DeprecationWarning, stacklevel=2)
    config = get_models_config(config_path)
    return config.__dict__["deployment"]


def get_plugins_config(config_path: Path | None = None) -> PluginsConfig:
    """
    Get plugins configuration.

    Args:
        config_path: Optional path to config.yaml

    Returns:
        PluginsConfig instance
    """
    config = get_models_config(config_path)
    return config.plugins


def get_hpo_config(config_path: Path | None = None) -> HPOConfigBridge:
    """
    Get HPO configuration.

    Args:
        config_path: Optional path to config.yaml

    Returns:
        HPOConfigBridge instance

    Example:
        >>> hpo_config = get_hpo_config()
        >>> if hpo_config.enabled:
        ...     print(f"HPO backend: {hpo_config.backend}")
        ...     print(f"N trials: {hpo_config.n_trials}")
    """
    config = get_models_config(config_path)
    return config.hpo


def is_hpo_enabled(config_path: Path | None = None) -> bool:
    """
    Check if HPO is enabled.

    Args:
        config_path: Optional path to config.yaml

    Returns:
        True if HPO is enabled

    Example:
        >>> if is_hpo_enabled():
        ...     print("HPO is enabled - will run hyperparameter optimization")
    """
    config = get_models_config(config_path)
    return config.hpo.enabled


def validate_models_config(config_path: Path | None = None) -> bool:
    """
    Validate models configuration.

    Args:
        config_path: Optional path to config.yaml

    Returns:
        True if valid

    Raises:
        ConfigurationError: If validation fails
    """
    config = get_models_config(config_path)
    config.validate()
    return True


# =============================================================================
# MODULE METADATA
# =============================================================================

__all__ = [
    # Main config class
    "ModelConfig",
    # Config containers
    "ModelSelectionConfig",
    "DataSplitConfig",
    "LossConfig",
    "OptimizerConfig",
    "SchedulerConfig",
    "CallbacksConfig",
    "TrainingConfig",
    "EvaluationConfig",
    "AccelerationConfig",
    "DeploymentConfig",
    "PluginsConfig",
    # HPO config classes (Phase 8)
    "HPOConfigBridge",
    "HPOSearchSpaceParamBridge",
    "HPOPrunerConfigBridge",
    "HPOSamplerConfigBridge",
    "HPOStorageConfigBridge",
    "HPOStudyConfigBridge",
    # Accessor functions
    "get_models_config",
    "is_models_enabled",
    "get_model_selection",
    "get_training_config",
    "get_acceleration_config",
    "get_deployment_config",
    "get_plugins_config",
    "get_hpo_config",
    "is_hpo_enabled",
    "validate_models_config",
    # Enums
    "TaskType",
    "DataSplitMethod",
    "LossFunction",
    "OptimizerType",
    "SchedulerType",
    "DeviceType",
    "DistributedStrategy",
    "MixedPrecision",
    "DeploymentStrategy",
    # HPO Enums (Phase 8)
    "HPOParamType",
    "HPOPrunerType",
    "HPOSamplerType",
    "HPODirection",
]
