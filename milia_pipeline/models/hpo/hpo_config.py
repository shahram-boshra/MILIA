"""
HPO Configuration Module

Provides configuration classes for the Hyperparameter Optimization (HPO) system.

This module defines frozen BaseModel classes for configuring all aspects of HPO including:
- Search space parameter definitions
- Pruner configurations for early trial termination
- Sampler configurations for hyperparameter suggestion
- Study configurations for single and multi-objective optimization
- Master HPO configuration with the MASTER SWITCH

Pydantic V2 Migration (Phase 6b):
    - Migrated from @dataclass(frozen=True) to BaseModel with frozen=True
    - Uses @field_validator for individual field validation
    - Uses @model_validator(mode='before') for cross-field validation on frozen models
    - NON-BREAKING: Same constructor API and attribute access
    - Follows established pattern from config_containers.py

Author: Milia Team
Version: 1.1.0
"""

import math
import os
import re
import warnings
from collections.abc import Mapping
from enum import Enum
from typing import Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationInfo,
    field_validator,
    model_validator,
)

from milia_pipeline.exceptions import HPOConfigurationError

# =============================================================================
# PARAMETER TYPE IMPORTS (Single Source of Truth)
# =============================================================================
# Import ParamType from canonical location to ensure consistency across HPO module
from .search_spaces.param_types import ParamType, SearchSpaceParamConfig

# =============================================================================
# PRUNER CONFIGURATION
# =============================================================================


class PrunerType(Enum):
    """
    Supported pruner types for early trial termination.

    Pruners allow early stopping of unpromising trials to save computational
    resources. Different pruners use different strategies.

    Attributes:
        MEDIAN: Prune if intermediate value is worse than median of previous trials
        PERCENTILE: Prune if intermediate value is in bottom percentile
        HYPERBAND: Successive halving with multiple brackets
        SUCCESSIVE_HALVING: Aggressively prune poor performers
        THRESHOLD: Prune if value exceeds a fixed threshold
        PATIENT: Prune only after several consecutive poor reports
        WILCOXON: Paired Wilcoxon signed-rank test of the trial's per-fold scores against the
            best trial's (cross-validation only)
        NONE: No pruning (run all trials to completion)
    """

    MEDIAN = "median"
    PERCENTILE = "percentile"
    HYPERBAND = "hyperband"
    SUCCESSIVE_HALVING = "successive_halving"
    THRESHOLD = "threshold"
    PATIENT = "patient"
    WILCOXON = "wilcoxon"
    NONE = "none"


def wilcoxon_earliest_prune_fold(p_threshold: float, n_startup_steps: int) -> int:
    """Number of folds after which ``WilcoxonPruner`` can first stop a trial.

    The pruner needs ``max(2, n_startup_steps)`` paired folds, and the exact one-sided signed-rank
    test on n folds cannot give a p-value below ``0.5**n`` (all n differences on one side), so it
    also needs ``0.5**n < p_threshold``.
    """
    if not (0.0 < p_threshold <= 1.0):
        raise ValueError(f"p_threshold must be in (0, 1], got {p_threshold}")
    n_folds = max(2, n_startup_steps)
    while 0.5**n_folds >= p_threshold:
        n_folds += 1
    return n_folds


class PrunerConfig(BaseModel, frozen=True):
    """
    Pruner configuration for early trial termination.

    Pattern: Follows frozen BaseModel pattern from config_containers.py (Pydantic V2)

    Pruners monitor intermediate training values and terminate trials
    that are unlikely to produce good results, saving computational time.

    Attributes:
        type: Pruner type (median, hyperband, percentile, etc.)
        n_startup_trials: Trials before pruning begins (warm-up period)
        n_warmup_steps: Epochs before pruning within a trial
        interval_steps: Check pruning every N steps
        percentile: For percentile pruner - bottom percentile to prune (default: 25.0)
        n_brackets: Deprecated, no effect: Optuna's HyperbandPruner derives the number of brackets
            from min_resource, max_resource and reduction_factor (setting it warns)
        lower: For Threshold pruner - prune when an intermediate value is below this
        upper: For Threshold pruner - prune when an intermediate value is above this (the
            Threshold pruner needs lower, upper or both, with lower <= upper)
        p_threshold: For Wilcoxon pruner - prune when the one-sided p-value that the trial is
            worse than the best trial is below this (default: 0.1, Optuna's default)
        n_startup_steps: For Wilcoxon pruner - folds before the first test (default: 2)

    Examples:
        >>> # Median pruner with defaults
        >>> PrunerConfig(type=PrunerType.MEDIAN)

        >>> # Hyperband pruner
        >>> PrunerConfig(type=PrunerType.HYPERBAND)

        >>> # Threshold pruner: stop trials whose validation loss exceeds 10
        >>> PrunerConfig(type=PrunerType.THRESHOLD, upper=10.0)

        >>> # No pruning
        >>> PrunerConfig(type=PrunerType.NONE)
    """

    type: PrunerType = PrunerType.MEDIAN
    n_startup_trials: int = 5
    n_warmup_steps: int = 10
    interval_steps: int = 1
    percentile: float = 25.0
    n_brackets: int = 4
    lower: float | None = None
    upper: float | None = None
    p_threshold: float = 0.1
    n_startup_steps: int = 2

    @field_validator("lower", "upper")
    @classmethod
    def validate_threshold_bound(cls, v: float | None, info: ValidationInfo) -> float | None:
        """Validate a Threshold bound is finite."""
        if v is not None and not math.isfinite(v):
            raise ValueError(f"{info.field_name} must be a finite number, got {v}")
        return v

    @field_validator("p_threshold")
    @classmethod
    def validate_p_threshold(cls, v: float) -> float:
        """Validate p_threshold is in (0, 1] (0 would never prune)."""
        if not (0.0 < v <= 1.0):
            raise ValueError(f"p_threshold must be in (0, 1], got {v}")
        return v

    @field_validator("n_startup_steps")
    @classmethod
    def validate_n_startup_steps(cls, v: int) -> int:
        """Validate n_startup_steps is non-negative."""
        if v < 0:
            raise ValueError(f"n_startup_steps must be non-negative, got {v}")
        return v

    @field_validator("n_startup_trials")
    @classmethod
    def validate_n_startup_trials(cls, v: int) -> int:
        """Validate n_startup_trials is non-negative."""
        if v < 0:
            raise ValueError(f"n_startup_trials must be non-negative, got {v}")
        return v

    @field_validator("n_warmup_steps")
    @classmethod
    def validate_n_warmup_steps(cls, v: int) -> int:
        """Validate n_warmup_steps is non-negative."""
        if v < 0:
            raise ValueError(f"n_warmup_steps must be non-negative, got {v}")
        return v

    @field_validator("interval_steps")
    @classmethod
    def validate_interval_steps(cls, v: int) -> int:
        """Validate interval_steps is at least 1."""
        if v < 1:
            raise ValueError(f"interval_steps must be at least 1, got {v}")
        return v

    @model_validator(mode="before")
    @classmethod
    def validate_type_specific_fields(cls, data: Any) -> Any:
        """Validate fields based on pruner type."""
        if isinstance(data, dict):
            pruner_type = data.get("type", PrunerType.MEDIAN)

            # Convert string to enum if needed
            if isinstance(pruner_type, str):
                try:
                    pruner_type = PrunerType(pruner_type)
                except ValueError:
                    return data  # Let Pydantic handle the error

            # Percentile pruner validation
            if pruner_type == PrunerType.PERCENTILE:
                percentile = data.get("percentile", 25.0)
                if not (0 < percentile < 100):
                    raise ValueError(
                        f"percentile must be between 0 and 100 (exclusive), got {percentile}"
                    )

            # Hyperband pruner validation
            if pruner_type == PrunerType.HYPERBAND:
                n_brackets = data.get("n_brackets", 4)
                if n_brackets < 1:
                    raise ValueError(
                        f"n_brackets must be at least 1 for Hyperband pruner, got {n_brackets}"
                    )

        return data

    @model_validator(mode="after")
    def validate_threshold_and_deprecations(self) -> "PrunerConfig":
        """The Threshold pruner needs a bound (Optuna's ``ThresholdPruner`` raises without one) with
        ``lower <= upper``; ``n_brackets`` is accepted for old configurations but has no effect."""
        if self.type is PrunerType.THRESHOLD:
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
        if "n_brackets" in self.model_fields_set:
            warnings.warn(
                "pruner.n_brackets has no effect and is deprecated: Optuna's HyperbandPruner derives "
                "the number of brackets from min_resource, max_resource and reduction_factor; remove "
                "it from the configuration",
                FutureWarning,
                stacklevel=2,
            )
        return self

    def to_dict(self) -> dict[str, Any]:
        """Backward compatible dict conversion."""
        return self.model_dump()


# =============================================================================
# SAMPLER CONFIGURATION
# =============================================================================


class SamplerType(Enum):
    """
    Supported sampler types for hyperparameter suggestion.

    Samplers determine how hyperparameters are suggested during optimization.
    Different samplers use different strategies from random to Bayesian.

    Attributes:
        TPE: Tree-structured Parzen Estimator (Bayesian optimization)
        RANDOM: Random sampling
        CMAES: Covariance Matrix Adaptation Evolution Strategy
        GRID: Grid search over discrete space
        NSGAII: Non-dominated Sorting Genetic Algorithm II (multi-objective)
        MOTPE: Multi-objective TPE
        QMCSAMPLER: Quasi-Monte Carlo sampling
        GP: Gaussian-process Bayesian optimization (``GPSampler``; Optuna recommends it for budgets
            up to about 500 trials; one or several objectives; considers running trials whose
            parameters are chosen)
    """

    TPE = "tpe"
    RANDOM = "random"
    CMAES = "cmaes"
    GRID = "grid"
    NSGAII = "nsgaii"
    MOTPE = "motpe"
    QMCSAMPLER = "qmc"
    GP = "gp"


# Sampler types kept in SamplerType for backward compatibility but not executable on the pinned stack
# (pyproject.toml: optuna==4.9.0). Value → reason shown to the user (P1-6 / F13).
UNSUPPORTED_SAMPLERS: dict[SamplerType, str] = {
    SamplerType.MOTPE: (
        "optuna 4.9.0 (pinned) has no MOTPESampler; use 'tpe' — TPESampler supports multi-objective "
        "optimization"
    ),
}


def _parse_hpo_enum(enum_cls: type[Enum], value: Any, key: str, excluded: Any = ()) -> Enum:
    """Convert a config value to ``enum_cls``; on failure name the key and list the valid values.

    P1-3b: CLI ``choices`` were removed (they had drifted), so ``HPOConfig.from_dict`` is the single
    validator of HPO enum values. ``excluded`` members (e.g. ``UNSUPPORTED_SAMPLERS``) are never offered.
    Same message format as ``config_bridge._parse_hpo_enum`` (P1-4).
    """
    try:
        return enum_cls(value)
    except ValueError:
        valid = [member.value for member in enum_cls if member not in excluded]
        raise ValueError(f"Invalid models.hpo.{key} '{value}'. Must be one of: {valid}") from None


class SamplerConfig(BaseModel, frozen=True):
    """
    Sampler configuration for hyperparameter suggestion.

    Pattern: Follows frozen BaseModel pattern from config_containers.py (Pydantic V2)

    Controls how hyperparameters are sampled during optimization.
    TPE (Tree-structured Parzen Estimator) is the recommended default
    for most use cases.

    Attributes:
        type: Sampler type (tpe, random, cmaes, grid)
        n_startup_trials: Random trials before Bayesian optimization begins
        seed: Random seed for reproducibility
        multivariate: Whether to use multivariate TPE (considers parameter correlations)
        constant_liar: TPE treats trials still running in other workers as observed (with a
            penalized value) so parallel workers avoid sampling near each other. Default ``True``
            (P2-3c, F7): Optuna recommends it for distributed optimization and made it its own
            default in 5.0. A single process has no other running trials, so its results are
            unchanged (R7, R64); the cost is a storage read per sample (~7 ms/trial on SQLite, R64).
            A ``RUNNING`` trial left by a killed worker is also avoided — enable the RDB heartbeat
            (``storage_options.heartbeat_interval``) to turn such trials into ``FAIL``.

    Examples:
        >>> # TPE with defaults (constant liar on)
        >>> SamplerConfig(type=SamplerType.TPE)

        >>> # Random sampling with seed
        >>> SamplerConfig(type=SamplerType.RANDOM, seed=42)

        >>> # TPE without constant liar
        >>> SamplerConfig(type=SamplerType.TPE, constant_liar=False)
    """

    type: SamplerType = SamplerType.TPE
    n_startup_trials: int = 10
    seed: int | None = None
    multivariate: bool = True
    constant_liar: bool = True

    @field_validator("type")
    @classmethod
    def validate_type_supported(cls, v: SamplerType) -> SamplerType:
        """Reject sampler types the pinned Optuna cannot build (P1-6 / F13).

        The enum member is kept for backward compatibility (removing it is a MAJOR change); selecting it
        fails here, at config validation, instead of at ``create_sampler`` mid-run.
        """
        if v in UNSUPPORTED_SAMPLERS:
            raise ValueError(f"Sampler '{v.value}' is not available: {UNSUPPORTED_SAMPLERS[v]}")
        return v

    @field_validator("n_startup_trials")
    @classmethod
    def validate_n_startup_trials(cls, v: int) -> int:
        """Validate n_startup_trials is non-negative."""
        if v < 0:
            raise ValueError(f"n_startup_trials must be non-negative, got {v}")
        return v

    @field_validator("seed")
    @classmethod
    def validate_seed(cls, v: int | None) -> int | None:
        """Validate seed is non-negative if provided."""
        if v is not None and v < 0:
            raise ValueError(f"seed must be non-negative, got {v}")
        return v

    def to_dict(self) -> dict[str, Any]:
        """Backward compatible dict conversion."""
        return self.model_dump()


# =============================================================================
# STUDY CONFIGURATION
# =============================================================================


class OptimizationDirection(Enum):
    """
    Optimization direction for single-objective optimization.

    Attributes:
        MINIMIZE: Minimize the objective value (e.g., loss)
        MAXIMIZE: Maximize the objective value (e.g., accuracy)
    """

    MINIMIZE = "minimize"
    MAXIMIZE = "maximize"


# Portable environment-variable name (POSIX.1-2024 Base Definitions §8.1): letters, digits and
# underscore, not beginning with a digit. Shared with config_bridge by value (parity-tested, P2-1).
_ENV_VAR_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")

# Fields each storage kind requires / additionally accepts (P2-2a). Every other optional field must be
# unset for that kind. Mirrored by value in config_bridge (behavioural parity test).
_STORAGE_KIND_FIELDS: dict[str, frozenset[str]] = {
    "rdb": frozenset(),
    "journal_file": frozenset({"journal_path"}),
}
# Exactly one field of each group must be set (P2-4a): the rdb URL comes from an environment variable
# or from a file (e.g. a Docker / Kubernetes secret), never both.
_STORAGE_KIND_ONE_OF: dict[str, tuple[str, ...]] = {
    "rdb": ("url_env", "url_file"),
    "journal_file": (),
}
_STORAGE_KIND_OPTIONAL_FIELDS: dict[str, frozenset[str]] = {
    # Heartbeat (P2-2b): optuna 4.9.0 implements it in RDBStorage only (JournalStorage is not a
    # BaseHeartbeat), so the fields belong to "rdb".
    "rdb": frozenset(
        {"url_env", "url_file", "engine_kwargs", "heartbeat_interval", "grace_period", "max_retry"}
    ),
    # Lock object of the journal file (P2-7); None = Optuna's default lock
    "journal_file": frozenset({"journal_lock"}),
}
_STORAGE_KIND_ALL_FIELDS: frozenset[str] = frozenset(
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


class StorageConfig(BaseModel):
    """
    Typed study-storage selection (P2-1, S1; additive to ``StudyConfig.storage``).

    The storage URL is read when the study is created — from the environment variable named by
    ``url_env`` (Twelve-Factor §III) or from the file named by ``url_file`` (a secret mounted as a file,
    e.g. Docker ``/run/secrets/<name>``; P2-4a): credentials never appear in YAML, and the resolved URL is
    never stored on the model, so ``model_dump()`` / ``to_dict()`` carry only the variable name or path.

    ``kind`` selects the storage backend; each kind accepts only its own fields (anything else is
    rejected, never silently ignored — F46). Further kinds and fields are added together with the code
    that consumes them.

    - ``"rdb"`` — ``optuna.storages.RDBStorage`` (any SQLAlchemy URL): requires exactly one of
      ``url_env`` / ``url_file`` (the file's content, surrounding whitespace removed, is the URL); optional
      ``engine_kwargs`` forwarded to ``sqlalchemy.create_engine`` (P2-2a); optional heartbeat (P2-2b):
      ``heartbeat_interval`` seconds between heartbeats of a running trial; a trial without a heartbeat
      for ``grace_period`` seconds (default ``2 * heartbeat_interval``; must exceed the interval, or
      healthy trials are failed between two heartbeats) is marked ``FAIL`` by the next worker that asks
      for a trial; ``max_retry`` re-queues such a trial at most that many times (absent = no retry).
      A live worker whose heartbeat stalls longer than ``grace_period`` (suspended process, container
      or VM; slow or unreachable database) also loses its trial, so ``grace_period`` should be
      ``heartbeat_interval`` plus the longest such stall (Optuna's example: 60 and 120 seconds).
      Heartbeat applies to ``Study.optimize`` (MILIA's path) and is experimental in Optuna 4.9.0.
    - ``"journal_file"`` — ``optuna.storages.JournalStorage(JournalFileBackend(journal_path))``: safe
      for several processes on **one host** (file locks); for several hosts Optuna recommends ``"rdb"``
      (P2-2a). Relative paths resolve against the working directory. ``journal_lock`` (P2-7) selects
      the lock file Optuna creates next to the journal: absent = Optuna's default, the ``symlink``
      lock (``JournalFileSymlinkLock``, atomic ``symlink(2)``, NFSv2+, the faster one); ``"open"`` =
      ``JournalFileOpenLock`` (``open(2)`` with ``O_CREAT | O_EXCL``, NFSv3+ on kernel 2.6+), for file
      systems that do not allow symbolic links.

    Attributes:
        kind: Storage backend kind
        url_env: Name of the environment variable holding the storage URL (``rdb``)
        url_file: Path of a file holding the storage URL (``rdb``; exclusive with ``url_env``)
        journal_path: Journal log file path (``journal_file``)
        journal_lock: Journal lock, ``"symlink"`` or ``"open"`` (``journal_file``; None = Optuna's
            default, symlink)
        engine_kwargs: Keyword arguments for ``sqlalchemy.create_engine`` (``rdb``)
        heartbeat_interval: Seconds between trial heartbeats (``rdb``)
        grace_period: Seconds without heartbeat before a running trial is failed (``rdb``)
        max_retry: Maximum re-runs of a heartbeat-stale trial (``rdb``)

    Examples:
        >>> StorageConfig(kind="rdb", url_env="MILIA_HPO_STORAGE_URL")
        >>> StorageConfig(kind="rdb", url_file="/run/secrets/hpo_storage_url", heartbeat_interval=60)
        >>> StorageConfig(kind="rdb", url_env="MILIA_HPO_STORAGE_URL", heartbeat_interval=60, max_retry=2)
        >>> StorageConfig(kind="journal_file", journal_path="hpo_journal.log")
        >>> StorageConfig(kind="journal_file", journal_path="/nfs/hpo.log", journal_lock="open")
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["rdb", "journal_file"]
    url_env: str | None = None
    url_file: str | None = None
    journal_path: str | None = None
    journal_lock: Literal["symlink", "open"] | None = None
    engine_kwargs: dict[str, Any] | None = None
    # strict: YAML `true` / "60" must not silently become 1 / 60 seconds
    heartbeat_interval: int | None = Field(default=None, strict=True, ge=1)
    grace_period: int | None = Field(default=None, strict=True, ge=1)
    max_retry: int | None = Field(default=None, strict=True, ge=1)

    @field_validator("url_env")
    @classmethod
    def validate_url_env(cls, v: str | None) -> str | None:
        """Validate ``url_env`` is a portable environment-variable name."""
        if v is not None and not _ENV_VAR_NAME.fullmatch(v):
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
    def validate_fields_for_kind(self) -> "StorageConfig":
        """Require each kind's fields and reject fields of other kinds (no silently ignored settings)."""
        required = _STORAGE_KIND_FIELDS[self.kind]
        missing = [name for name in sorted(required) if getattr(self, name) is None]
        if missing:
            raise ValueError(f"storage_options kind '{self.kind}' requires: {', '.join(missing)}")
        one_of = _STORAGE_KIND_ONE_OF[self.kind]
        if one_of and sum(getattr(self, name) is not None for name in one_of) != 1:
            raise ValueError(
                f"storage_options kind '{self.kind}' requires exactly one of: {', '.join(one_of)}"
            )
        allowed = required | _STORAGE_KIND_OPTIONAL_FIELDS[self.kind]
        foreign = [
            name
            for name in sorted(_STORAGE_KIND_ALL_FIELDS - allowed)
            if getattr(self, name) is not None
        ]
        if foreign:
            raise ValueError(
                f"storage_options kind '{self.kind}' does not accept: {', '.join(foreign)}"
            )
        return self

    @model_validator(mode="after")
    def validate_heartbeat(self) -> "StorageConfig":
        """Heartbeat settings are coherent (P2-2b): ``grace_period`` / ``max_retry`` need a heartbeat,
        and the grace period must exceed the interval (verified R56: grace <= interval fails healthy
        running trials of other workers)."""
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

    def resolve_url(self, environ: Mapping[str, str] | None = None) -> str:
        """Return the storage URL at call time (``rdb`` only): the content of ``url_file`` (surrounding
        whitespace removed, so a trailing newline is harmless) or the value of ``url_env``.

        Args:
            environ: Environment mapping (defaults to ``os.environ``)

        Raises:
            HPOConfigurationError: The kind has no URL; the variable is unset or empty; the file is
                missing, unreadable, not UTF-8 or empty (messages name the variable or path, never a
                value)
        """
        if self.url_file is not None:
            return self._read_url_file()
        if self.url_env is None:
            raise HPOConfigurationError(
                f"storage_options kind '{self.kind}' has no storage URL",
                config_key="models.hpo.study.storage_options.kind",
            )
        env = os.environ if environ is None else environ
        url = env.get(self.url_env)
        if not url:
            raise HPOConfigurationError(
                f"Storage URL environment variable '{self.url_env}' is not set or empty",
                config_key="models.hpo.study.storage_options.url_env",
                details=f"Export {self.url_env} with the storage URL before starting HPO",
            )
        return url

    def _read_url_file(self) -> str:
        """Read the URL from ``url_file``; errors never include file content (it holds a password)."""
        config_key = "models.hpo.study.storage_options.url_file"
        details = (
            "Provide the file (e.g. a Docker secret at /run/secrets/<name>) before starting HPO"
        )
        try:
            with open(self.url_file, encoding="utf-8") as handle:
                url = handle.read().strip()
        except OSError as e:
            raise HPOConfigurationError(
                f"Storage URL file '{self.url_file}' cannot be read ({e.strerror})",
                config_key=config_key,
                details=details,
            ) from None
        except UnicodeDecodeError:
            raise HPOConfigurationError(
                f"Storage URL file '{self.url_file}' is not UTF-8 text",
                config_key=config_key,
                details=details,
            ) from None
        if not url:
            raise HPOConfigurationError(
                f"Storage URL file '{self.url_file}' is empty",
                config_key=config_key,
                details=details,
            )
        return url

    def to_dict(self) -> dict[str, Any]:
        """Backward compatible dict conversion."""
        return self.model_dump()


class ObjectiveConfig(BaseModel, frozen=True):
    """One objective of a multi-objective study: a metric and its direction.

    Attributes:
        metric: Metric name, read like ``StudyConfig.metric`` (a per-epoch Trainer metric at the epoch
            with the lowest validation loss, ``training_time``, or ``n_parameters`` — the model's
            parameter count)
        direction: Optimization direction of this metric
    """

    model_config = ConfigDict(extra="forbid")

    metric: str
    direction: OptimizationDirection = OptimizationDirection.MINIMIZE

    @field_validator("metric")
    @classmethod
    def validate_metric(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("objective metric cannot be empty")
        return v


class StudyConfig(BaseModel, frozen=True):
    """
    Optuna study configuration: one objective (``metric`` / ``direction``) or several (``objectives``).

    Pattern: Follows frozen BaseModel pattern from config_containers.py (Pydantic V2)

    Defines the study settings including optimization direction,
    metric to optimize, persistence settings, and study naming.

    Attributes:
        direction: Optimization direction (minimize/maximize)
        metric: Metric name to optimize: a per-epoch metric of the Trainer (``val_loss``, ``val_mae``,
            …), taken at the epoch with the lowest validation loss (the epoch early stopping keeps), or
            ``training_time``; a metric the run does not produce fails the trial
        study_name: Name for the study (used for persistence and identification)
        storage: Storage URL (None for in-memory, "sqlite:///file.db" for persistence)
        storage_options: Typed storage selection (URL from an environment variable); mutually
            exclusive with ``storage`` (P2-1)
        load_if_exists: Whether to resume existing study with same name
        objectives: Two or more objectives for multi-objective (Pareto) optimization, instead of
            ``metric`` / ``direction`` (never both). Optuna creates the study with one direction per
            objective; a trial returns one value per objective. Pruning is not available (Optuna's
            ``Trial.report`` / ``should_prune`` raise for multi-objective studies), so the pruner must be
            ``none``; ``cmaes`` is rejected (``CmaEsSampler`` is single-objective).

    Examples:
        >>> # Minimize validation MAE and model size
        >>> StudyConfig(objectives=(
        ...     ObjectiveConfig(metric="val_mae", direction=OptimizationDirection.MINIMIZE),
        ...     ObjectiveConfig(metric="n_parameters", direction=OptimizationDirection.MINIMIZE),
        ... ))

        >>> # Minimize validation loss (default)
        >>> StudyConfig(direction=OptimizationDirection.MINIMIZE, metric="val_loss")

        >>> # Maximize accuracy with persistence
        >>> StudyConfig(
        ...     direction=OptimizationDirection.MAXIMIZE,
        ...     metric="val_accuracy",
        ...     storage="sqlite:///hpo_study.db"
        ... )
    """

    direction: OptimizationDirection = OptimizationDirection.MINIMIZE
    metric: str = "val_loss"
    study_name: str = "milia_hpo"
    storage: str | None = None
    storage_options: StorageConfig | None = None
    load_if_exists: bool = True
    objectives: tuple[ObjectiveConfig, ...] | None = Field(default=None, min_length=2)

    @field_validator("metric")
    @classmethod
    def validate_metric(cls, v: str) -> str:
        """Validate metric is not empty."""
        if not v:
            raise ValueError("metric cannot be empty")
        return v

    @model_validator(mode="after")
    def validate_single_storage_source(self) -> "StudyConfig":
        """Reject ``storage`` and ``storage_options`` together: one source for the storage URL."""
        if self.storage is not None and self.storage_options is not None:
            raise ValueError(
                "Set either study.storage (URL) or study.storage_options (URL from an environment "
                "variable), not both"
            )
        return self

    @model_validator(mode="after")
    def validate_objectives(self) -> "StudyConfig":
        """``objectives`` replaces ``metric`` / ``direction``: setting both is ambiguous, and each metric
        may appear once."""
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

    @property
    def objective_metrics(self) -> tuple[str, ...]:
        """Metric of every objective, in order (one entry for a single-objective study)."""
        if self.objectives is None:
            return (self.metric,)
        return tuple(objective.metric for objective in self.objectives)

    @property
    def objective_directions(self) -> tuple[str, ...]:
        """Direction (``"minimize"`` / ``"maximize"``) of every objective, in order."""
        if self.objectives is None:
            return (self.direction.value,)
        return tuple(objective.direction.value for objective in self.objectives)

    @property
    def objectives_label(self) -> str:
        """Human-readable objectives, e.g. ``"val_mae (minimize), n_parameters (minimize)"``."""
        return ", ".join(
            f"{m} ({d})"
            for m, d in zip(self.objective_metrics, self.objective_directions, strict=True)
        )

    @property
    def has_persistent_storage(self) -> bool:
        """Whether a persistent storage is configured (``storage`` or ``storage_options``)."""
        return self.storage is not None or self.storage_options is not None

    def resolve_storage_url(self, environ: Mapping[str, str] | None = None) -> str | None:
        """Return the storage URL for this run, if the storage is URL-based: ``storage``, or the URL
        resolved from ``storage_options.url_env`` / ``url_file`` at call time. ``None`` for in-memory
        storage and for storages without a URL (``journal_file``); use ``has_persistent_storage`` to test
        persistence and ``backends.storage_factory.build_storage`` to obtain the storage itself.

        Raises:
            HPOConfigurationError: ``storage_options`` names an unset or empty variable, or a missing,
                unreadable or empty URL file
        """
        if self.storage_options is not None:
            if self.storage_options.kind != "rdb":
                return None
            return self.storage_options.resolve_url(environ)
        return self.storage

    @field_validator("study_name")
    @classmethod
    def validate_study_name(cls, v: str) -> str:
        """Validate study_name is not empty."""
        if not v:
            raise ValueError("study_name cannot be empty")
        return v

    @field_validator("storage")
    @classmethod
    def validate_storage(cls, v: str | None) -> str | None:
        """Validate storage is a string or None."""
        if v is not None and not isinstance(v, str):
            raise ValueError(f"storage must be a string URL or None, got {type(v).__name__}")
        return v

    @property
    def is_multi_objective(self) -> bool:
        """Whether the study has several objectives (``objectives`` set)."""
        return self.objectives is not None

    def to_dict(self) -> dict[str, Any]:
        """Backward compatible dict conversion."""
        return self.model_dump()


# =============================================================================
# MULTI-OBJECTIVE STUDY CONFIGURATION
# =============================================================================


class MultiObjectiveStudyConfig(BaseModel, frozen=True):
    """
    Configuration for multi-objective optimization.

    Not used by HPOManager: multi-objective studies are configured with ``StudyConfig.objectives``
    (P3-1), which keeps storage options, heartbeat and the shared-study lifecycle. This class remains
    exported for compatibility.

    Pattern: Follows frozen BaseModel pattern from config_containers.py (Pydantic V2)

    Supports Pareto optimization for competing objectives
    (e.g., accuracy vs speed, MAE vs model size). Multi-objective
    optimization finds a set of Pareto-optimal solutions.

    Attributes:
        directions: Optimization direction per objective (tuple of "minimize"/"maximize")
        metrics: Metric names to optimize (must match Trainer output keys)
        study_name: Name for the study
        storage: Storage URL (None for in-memory)
        load_if_exists: Whether to resume existing study
        reference_point: Reference point for hypervolume calculation (optional)

    Examples:
        >>> # Minimize loss and training time
        >>> MultiObjectiveStudyConfig(
        ...     directions=("minimize", "minimize"),
        ...     metrics=("val_loss", "training_time")
        ... )

        >>> # Maximize accuracy, minimize model size
        >>> MultiObjectiveStudyConfig(
        ...     directions=("maximize", "minimize"),
        ...     metrics=("val_accuracy", "n_parameters"),
        ...     reference_point=(0.0, 1e8)
        ... )
    """

    directions: tuple[str, ...] = ("minimize",)
    metrics: tuple[str, ...] = ("val_loss",)
    study_name: str = "milia_hpo_multi"
    storage: str | None = None
    load_if_exists: bool = True
    reference_point: tuple[float, ...] | None = None

    @model_validator(mode="before")
    @classmethod
    def validate_multi_objective_config(cls, data: Any) -> Any:
        """Validate multi-objective configuration consistency."""
        if isinstance(data, dict):
            directions = data.get("directions", ("minimize",))
            metrics = data.get("metrics", ("val_loss",))
            reference_point = data.get("reference_point")

            # Check directions and metrics have same length
            if len(directions) != len(metrics):
                raise ValueError(
                    f"directions and metrics must have same length. "
                    f"Got directions length {len(directions)}, metrics length {len(metrics)}"
                )

            # Validate each direction
            valid_directions = ("minimize", "maximize")
            for d in directions:
                if d not in valid_directions:
                    raise ValueError(f"Invalid direction: {d}. Must be 'minimize' or 'maximize'")

            # Multi-objective requires at least 2 metrics
            if len(metrics) < 2:
                raise ValueError(f"Multi-objective requires at least 2 metrics, got {len(metrics)}")

            # Validate metrics are non-empty
            for metric in metrics:
                if not metric:
                    raise ValueError("metrics cannot contain empty strings")

            # Validate reference_point length matches metrics
            if reference_point is not None and len(reference_point) != len(metrics):
                raise ValueError(
                    f"reference_point must match number of metrics. "
                    f"Got reference_point length {len(reference_point)}, metrics length {len(metrics)}"
                )

            # Validate study_name
            study_name = data.get("study_name", "milia_hpo_multi")
            if not study_name:
                raise ValueError("study_name cannot be empty")

        return data

    @property
    def is_multi_objective(self) -> bool:
        """Check if this is multi-objective optimization."""
        return True

    def to_dict(self) -> dict[str, Any]:
        """Backward compatible dict conversion."""
        return self.model_dump()


# =============================================================================
# MASTER HPO CONFIGURATION
# =============================================================================


class HPOConfig(BaseModel, frozen=True):
    """
    Master HPO configuration.

    Pattern: Follows frozen BaseModel pattern from config_containers.py (Pydantic V2)

    This is the MASTER SWITCH configuration that enables/disables HPO
    and configures all aspects of hyperparameter optimization including
    backend selection, trial settings, search space, pruning, and sampling.

    Attributes:
        enabled: MASTER SWITCH - enables HPO when True
        backend: HPO backend ("optuna" or "ray_tune")
        n_trials: Number of trials to run (per process: each worker runs up to this many)
        n_trials_total: Study-wide budget of finished (COMPLETE + PRUNED) trials across all workers
            and runs (P2-3a); None = no global budget. A process stops after its trial that reaches
            the budget; trials already running in other processes/threads still finish, so the
            final count is between n_trials_total and n_trials_total + (concurrent trials - 1) (R60)
        show_progress_bar: Optuna's tqdm progress bar (P2-3d). None (default) = automatic: shown in a
            single process, hidden in a worker of a shared study (``HPOManager(worker_index=...)``),
            where N bars would interleave on one terminal; True / False force it on / off
        gc_after_trial: Run Python's garbage collector after every trial (P2-6; Optuna's
            ``Study.optimize`` argument, default False): "If you see an increase in memory
            consumption over several trials, try setting this flag to True"
        timeout: Maximum time in seconds (None for no limit)
        n_jobs: Number of parallel jobs (1 for sequential)
        search_space: Hyperparameter search space configuration
        pruner: Pruner configuration for early trial termination
        sampler: Sampler configuration for hyperparameter suggestion
        study: Study configuration (single-objective)
        cv_folds: Number of cross-validation folds (0 for no CV)
        cv_metric_aggregation: How to aggregate CV metrics ("mean", "median", "min", "max")

    Examples:
        >>> # Disabled HPO (default)
        >>> config = HPOConfig(enabled=False)

        >>> # Basic HPO with 50 trials
        >>> config = HPOConfig(enabled=True, n_trials=50)

        >>> # HPO with cross-validation
        >>> config = HPOConfig(enabled=True, n_trials=100, cv_folds=5)

        >>> # Load from dictionary
        >>> config = HPOConfig.from_dict({'enabled': True, 'n_trials': 100})
    """

    enabled: bool = False
    backend: str = "optuna"
    n_trials: int = 100
    n_trials_total: int | None = Field(default=None, strict=True, ge=1)
    show_progress_bar: bool | None = Field(default=None, strict=True)
    gc_after_trial: bool = Field(default=False, strict=True)
    timeout: int | None = None
    n_jobs: int = 1
    search_space: dict[str, dict[str, SearchSpaceParamConfig]] = Field(default_factory=dict)
    pruner: PrunerConfig = Field(default_factory=PrunerConfig)
    sampler: SamplerConfig = Field(default_factory=SamplerConfig)
    study: StudyConfig = Field(default_factory=StudyConfig)
    cv_folds: int = 0
    cv_metric_aggregation: str = "mean"
    task_type: str | None = None

    @field_validator("backend")
    @classmethod
    def validate_backend(cls, v: str) -> str:
        """Validate backend is an implemented HPO backend (P1-6 / F13).

        ``backends.get_backend`` registers only ``optuna``; ``ray_tune`` is reserved (no backend, no
        callback) and is rejected here rather than failing when the run starts.
        """
        if v == "ray_tune":
            raise ValueError("HPO backend 'ray_tune' is not implemented yet; use 'optuna'")
        if v != "optuna":
            raise ValueError(f"Unknown HPO backend: '{v}'. Must be 'optuna'")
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
        valid_aggregations = ("mean", "median", "min", "max")
        if v not in valid_aggregations:
            raise ValueError(
                f"Invalid cv_metric_aggregation: '{v}'. Must be 'mean', 'median', 'min', or 'max'"
            )
        return v

    @model_validator(mode="after")
    def validate_multi_objective(self) -> "HPOConfig":
        """A multi-objective study cannot prune, and CMA-ES is single-objective (both raise in Optuna
        4.9.0 when the study runs: ``Trial.report``/``should_prune`` and ``CmaEsSampler``)."""
        if not self.study.is_multi_objective:
            return self
        if self.pruner.type is not PrunerType.NONE:
            raise ValueError(
                f"Multi-objective studies cannot prune (Optuna does not support Trial.report for "
                f"several objectives); set pruner.type to 'none' (got '{self.pruner.type.value}')"
            )
        if self.sampler.type is SamplerType.CMAES:
            raise ValueError(
                "Sampler 'cmaes' supports one objective only; use 'tpe', 'gp', 'nsgaii', 'random', "
                "'qmc' or 'grid' with study.objectives"
            )
        return self

    @model_validator(mode="after")
    def validate_wilcoxon_pruner(self) -> "HPOConfig":
        """``WilcoxonPruner`` tests per-fold scores: cross-validation with the fold mean as the
        objective (the pruner compares means, and a stopped trial returns its folds' mean), and
        enough folds for a test to stop a trial before its last fold."""
        if self.pruner.type is not PrunerType.WILCOXON:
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
        earliest = wilcoxon_earliest_prune_fold(
            self.pruner.p_threshold, self.pruner.n_startup_steps
        )
        if earliest >= self.cv_folds:
            raise ValueError(
                f"Pruner 'wilcoxon' with p_threshold={self.pruner.p_threshold} and n_startup_steps="
                f"{self.pruner.n_startup_steps} can stop a trial only after {earliest} folds; set "
                f"cv_folds > {earliest} (got {self.cv_folds})"
            )
        return self

    def to_dict(self) -> dict[str, Any]:
        """Backward compatible dict conversion."""
        return self.model_dump()

    @classmethod
    def from_dict(cls, config_dict: dict[str, Any]) -> "HPOConfig":
        """
        Create HPOConfig from dictionary.

        Pattern: Follows ModelConfig.from_yaml() (config_bridge.py:967-993)

        This method parses a configuration dictionary (typically from YAML)
        and creates a fully validated HPOConfig instance with all nested
        configurations properly instantiated.

        Args:
            config_dict: Dictionary containing HPO configuration

        Returns:
            HPOConfig: Validated configuration instance

        Raises:
            ValueError: If configuration is invalid

        Examples:
            >>> config_dict = {
            ...     'enabled': True,
            ...     'n_trials': 100,
            ...     'pruner': {'type': 'median', 'n_startup_trials': 10},
            ...     'sampler': {'type': 'tpe'},
            ...     'search_space': {
            ...         'hyperparameters': {
            ...             'hidden_channels': {'type': 'int', 'low': 32, 'high': 256}
            ...         }
            ...     }
            ... }
            >>> config = HPOConfig.from_dict(config_dict)
        """
        pruner_dict = config_dict.get("pruner", {})
        sampler_dict = config_dict.get("sampler", {})
        study_dict = config_dict.get("study", {})

        if "type" in pruner_dict:
            pruner_dict = pruner_dict.copy()
            pruner_dict["type"] = _parse_hpo_enum(PrunerType, pruner_dict["type"], "pruner.type")
        if "type" in sampler_dict:
            sampler_dict = sampler_dict.copy()
            sampler_dict["type"] = _parse_hpo_enum(
                SamplerType, sampler_dict["type"], "sampler.type", UNSUPPORTED_SAMPLERS
            )
        if "direction" in study_dict:
            study_dict = study_dict.copy()
            study_dict["direction"] = _parse_hpo_enum(
                OptimizationDirection, study_dict["direction"], "study.direction"
            )
        if isinstance(study_dict.get("objectives"), list):
            study_dict = study_dict.copy()
            study_dict["objectives"] = tuple(
                {
                    **objective,
                    "direction": _parse_hpo_enum(
                        OptimizationDirection,
                        objective["direction"],
                        f"study.objectives[{index}].direction",
                    ),
                }
                if isinstance(objective, dict) and "direction" in objective
                else objective
                for index, objective in enumerate(study_dict["objectives"])
            )

        search_space: dict[str, dict[str, SearchSpaceParamConfig]] = {}
        raw_search_space = config_dict.get("search_space", {})
        for category, params in raw_search_space.items():
            search_space[category] = {}
            for param_name, param_config in params.items():
                param_config_copy = param_config.copy()
                param_config_copy["type"] = _parse_hpo_enum(
                    ParamType,
                    param_config_copy["type"],
                    f"search_space.{category}.{param_name}.type",
                )
                search_space[category][param_name] = SearchSpaceParamConfig(**param_config_copy)

        return cls(
            enabled=config_dict.get("enabled", False),
            backend=config_dict.get("backend", "optuna"),
            n_trials=config_dict.get("n_trials", 100),
            n_trials_total=config_dict.get("n_trials_total"),
            show_progress_bar=config_dict.get("show_progress_bar"),
            gc_after_trial=config_dict.get("gc_after_trial", False),
            timeout=config_dict.get("timeout"),
            n_jobs=config_dict.get("n_jobs", 1),
            search_space=search_space,
            pruner=PrunerConfig(**pruner_dict) if pruner_dict else PrunerConfig(),
            sampler=SamplerConfig(**sampler_dict) if sampler_dict else SamplerConfig(),
            study=StudyConfig(**study_dict) if study_dict else StudyConfig(),
            cv_folds=config_dict.get("cv_folds", 0),
            cv_metric_aggregation=config_dict.get("cv_metric_aggregation", "mean"),
            task_type=config_dict.get("task_type"),
        )


# =============================================================================
# MODULE EXPORTS
# =============================================================================

__all__ = [
    "ParamType",
    "SearchSpaceParamConfig",
    "PrunerType",
    "PrunerConfig",
    "SamplerType",
    "SamplerConfig",
    "OptimizationDirection",
    "StorageConfig",
    "StudyConfig",
    "ObjectiveConfig",
    "MultiObjectiveStudyConfig",
    "HPOConfig",
]
