# Location: milia_pipeline/models/hpo/backends/optuna_backend.py

"""
Optuna Backend Implementation

Primary HPO backend using Optuna's Tree-Parzen Estimators (TPE).
"""

import logging
import warnings
from collections.abc import Callable, Sequence
from typing import Any

try:
    import optuna
    from optuna.exceptions import ExperimentalWarning
    from optuna.trial import TrialState

    # Optuna version detection for forward-compatible feature gating.
    # `restart_strategy` was deprecated in Optuna v4.4.0 (FutureWarning) with
    # removal scheduled for v6.0.0. From v4.4.0 onward, passing it falls back
    # silently to None (i.e. it has no runtime effect). We use this constant
    # below to skip the deprecated kwarg on newer Optuna releases, eliminating
    # the FutureWarning at the call site rather than via warning suppression.
    # See: https://github.com/optuna/optuna/releases/tag/v4.4.0
    # The `packaging` library is a hard transitive dependency of optuna itself
    # (declared in optuna's setup.py), so this adds no new install requirement.
    from packaging import version as _pkg_version

    _OPTUNA_VERSION = _pkg_version.parse(optuna.__version__)
    _OPTUNA_RESTART_STRATEGY_DEPRECATED_IN = _pkg_version.parse("4.4.0")

    OPTUNA_AVAILABLE = True
except ImportError:
    OPTUNA_AVAILABLE = False
    optuna = None
    TrialState = None
    ExperimentalWarning = None
    _OPTUNA_VERSION = None
    _OPTUNA_RESTART_STRATEGY_DEPRECATED_IN = None

from milia_pipeline.exceptions import (
    BackendError,
    HPOConfigurationError,
    HPOError,
    StudyNotFoundError,
)

logger = logging.getLogger(__name__)

# Study user attribute recording the objective metric a study optimizes (P1-2b). Uses the stable
# ``Study.set_user_attr`` API rather than the experimental ``Study.set_metric_names``.
_METRIC_USER_ATTR = "milia.metric"

# Study user attribute recording the training objective's definition (F132): the loss, optimizer,
# scheduler with their non-searched parameters, target scaling, sample weighting and target
# selection (training/components.objective_definition). A study's values are compared with each
# other; values measured under another definition are on another footing (Ray Tune's restore
# likewise requires the same trainable and search space).
_OBJECTIVE_USER_ATTR = "milia.objective"

# Trial states counted against the global budget (P2-3a): every finished, useful trial. PRUNED counts
# (P1-0 records prunes as PRUNED, not FAIL), otherwise heavy pruning would never exhaust the budget;
# FAIL does not (a failed or heartbeat-stale trial is re-run or replaced).
_BUDGET_STATES = (TrialState.COMPLETE, TrialState.PRUNED) if OPTUNA_AVAILABLE else ()


class OptunaBackend:
    """
    Optuna HPO backend implementation.

    Implements HPOBackendProtocol using Optuna library.

    Features:
        - TPE, CMA-ES, Random samplers
        - Median, Hyperband, Successive Halving pruners
        - SQLite/PostgreSQL storage for persistence
        - Parallel optimization support
        - Multi-objective optimization

    Usage:
        >>> backend = OptunaBackend()
        >>> study = backend.create_study("my_study", "minimize")
        >>> backend.optimize(study, objective_fn, n_trials=100)
        >>> best_params = backend.get_best_params(study)
    """

    def __init__(self):
        """Initialize Optuna backend."""
        if not OPTUNA_AVAILABLE:
            raise BackendError(
                "Optuna is not installed",
                backend_name="optuna",
                details="Install with: pip install optuna",
            )

        logger.info("OptunaBackend initialized")

    def create_study(
        self,
        study_name: str,
        direction: str,
        storage: "str | optuna.storages.BaseStorage | None" = None,
        load_if_exists: bool = True,
        sampler: Any | None = None,
        pruner: Any | None = None,
        *,
        metric: str | Sequence[str] | None = None,
        must_exist: bool = False,
        directions: Sequence[str] | None = None,
        objective: dict[str, Any] | None = None,
    ) -> "optuna.Study":
        """
        Create or load an Optuna study.

        Args:
            study_name: Name for the study
            direction: "minimize" or "maximize" (single-objective study)
            directions: One direction per objective (multi-objective study, P3-1); replaces
                ``direction``. ``metric`` is then the list of objective metrics, in the same order
            storage: Storage URL (e.g., "sqlite:///optuna.db"), an ``optuna.storages.BaseStorage``
                built by ``storage_factory.build_storage`` (P2-2a), or None for in-memory
            load_if_exists: Whether to resume existing study
            sampler: Optuna sampler instance
            pruner: Optuna pruner instance
            metric: Objective metric name; recorded on new studies and checked against the metric
                recorded on loaded studies (P1-2b)
            must_exist: Resume semantics — load the study and raise ``StudyNotFoundError`` if it does
                not exist, instead of creating it (F29)
            objective: The training objective's definition (F132); recorded on a study without
                finished trials, checked against the one recorded on a loaded study

        Returns:
            Optuna Study object

        Raises:
            StudyNotFoundError: ``must_exist=True`` and the study is not in ``storage``
            HPOConfigurationError: A loaded study's direction or recorded metric differs from the request
            BackendError: Any other storage/Optuna failure
        """
        if must_exist:
            study = self._load_existing_study(study_name, storage, sampler, pruner)
        else:
            try:
                study = optuna.create_study(
                    study_name=study_name,
                    direction=None if directions else direction,
                    directions=list(directions) if directions else None,
                    storage=storage,
                    load_if_exists=load_if_exists,
                    sampler=sampler,
                    pruner=pruner,
                )
            except optuna.exceptions.DuplicatedStudyError:
                # load_if_exists=False on an existing study: it is loaded, so it is checked below too
                logger.warning(f"Study '{study_name}' exists, loading...")
                study = optuna.load_study(
                    study_name=study_name,
                    storage=storage,
                    sampler=sampler,
                    pruner=pruner,
                )
            except Exception as e:
                raise BackendError(
                    f"Failed to create study: {e}",
                    backend_name="optuna",
                    operation="create_study",
                    details=str(e),
                ) from e

        # Outside the try: a compatibility error must not be re-wrapped as a creation failure.
        self._check_study_compatibility(
            study, study_name, list(directions) if directions else [direction], metric
        )
        self._check_study_objective(study, study_name, objective)

        n_existing = len(study.trials)
        if n_existing > 0:
            logger.info(f"Resumed study '{study_name}' with {n_existing} existing trials")
        else:
            logger.info(f"Created new study '{study_name}'")

        return study

    @staticmethod
    def _load_existing_study(
        study_name: str,
        storage: "str | optuna.storages.BaseStorage | None",
        sampler: Any | None,
        pruner: Any | None,
    ) -> "optuna.Study":
        """Load a study that must already exist (P1-2b / F29); never creates one."""
        if storage is None:
            raise StudyNotFoundError(
                f"Study '{study_name}' cannot be resumed from in-memory storage",
                study_name=study_name,
            )
        try:
            return optuna.load_study(
                study_name=study_name, storage=storage, sampler=sampler, pruner=pruner
            )
        except KeyError:
            # optuna.load_study raises KeyError for an unknown study name (verified, R26)
            try:
                available = optuna.study.get_all_study_names(storage=storage)
            except Exception:
                available = []
            raise StudyNotFoundError(
                f"Study '{study_name}' not found",
                study_name=study_name,
                storage_url=storage,
                available_studies=available,
            ) from None
        except Exception as e:
            raise BackendError(
                f"Failed to load study: {e}",
                backend_name="optuna",
                operation="create_study",
                details=str(e),
            ) from e

    @staticmethod
    def _check_study_compatibility(
        study: "optuna.Study",
        study_name: str,
        directions: list[str],
        metric: str | Sequence[str] | None,
    ) -> None:
        """Reject a loaded study whose direction or recorded metric differs; record the metric (P1-2b).

        A newly created study matches by construction. A loaded study keeps its stored direction in
        Optuna (a different requested direction is silently ignored, R20), so it is compared here.
        """
        stored_directions = [d.name.lower() for d in study.directions]
        if stored_directions != directions:
            requested = directions[0] if len(directions) == 1 else directions
            raise HPOConfigurationError(
                f"Study '{study_name}' was created with direction {stored_directions}, but "
                f"direction {requested!r} was requested",
                config_key="study.direction" if len(directions) == 1 else "study.objectives",
                actual_value=stored_directions,
                expected_value=requested,
            )
        if metric is None:
            return
        # One metric is stored as a string (as before P3-1); several as a list, in objective order
        metric = metric if isinstance(metric, str) else list(metric)
        stored_metric = study.user_attrs.get(_METRIC_USER_ATTR)
        if stored_metric is None:
            # New study, or one created before P1-2b: record the metric it is optimized for.
            study.set_user_attr(_METRIC_USER_ATTR, metric)
        elif stored_metric != metric:
            raise HPOConfigurationError(
                f"Study '{study_name}' optimizes metric '{stored_metric}', but metric "
                f"'{metric}' was requested",
                config_key="study.metric" if isinstance(metric, str) else "study.objectives",
                actual_value=stored_metric,
                expected_value=metric,
            )

    @staticmethod
    def _check_study_objective(
        study: "optuna.Study", study_name: str, objective: dict[str, Any] | None
    ) -> None:
        """Record the training objective's definition, or refuse a study measured under another one.

        A study without finished trials records it. A study whose recorded definition differs, or
        that has finished trials but none recorded (created before F132: its trials trained with
        built-in defaults, not the configured objective), is refused: its values are not comparable.
        """
        if objective is None:
            return
        stored = study.user_attrs.get(_OBJECTIVE_USER_ATTR)
        if stored is None:
            finished = [t for t in study.trials if t.state in _BUDGET_STATES]
            if finished:
                raise HPOConfigurationError(
                    f"Study '{study_name}' has {len(finished)} finished trials but records no "
                    f"training objective: its trials were measured before MILIA built trials as "
                    f"standard training (configured loss, optimizer, scheduler, target scaling), "
                    f"so their values are not comparable with new ones. Start a new study "
                    f"(study_name).",
                    config_key="study.study_name",
                    actual_value=study_name,
                    expected_value="a new study name",
                )
            study.set_user_attr(_OBJECTIVE_USER_ATTR, objective)
        elif stored != objective:
            changed = sorted(
                key for key in set(stored) | set(objective) if stored.get(key) != objective.get(key)
            )
            raise HPOConfigurationError(
                f"Study '{study_name}' was measured with another training objective (differs in "
                f"{', '.join(changed)}); its values are not comparable with this configuration's. "
                f"Restore those settings or start a new study (study_name).",
                config_key="models.training",
                actual_value={key: objective.get(key) for key in changed},
                expected_value={key: stored.get(key) for key in changed},
            )

    def optimize(
        self,
        study: "optuna.Study",
        objective_fn: Callable[["optuna.Trial"], float],
        n_trials: int,
        timeout: int | None = None,
        n_jobs: int = 1,
        catch: tuple = (Exception,),
        callbacks: list[Callable] | None = None,
        *,
        n_trials_total: int | None = None,
        show_progress_bar: bool = True,
        gc_after_trial: bool = False,
    ) -> None:
        """
        Run optimization on the study.

        Args:
            study: Optuna Study object
            objective_fn: Objective function taking trial, returning metric
            n_trials: Number of trials to run (this process)
            timeout: Maximum time in seconds
            n_jobs: Number of parallel jobs
            catch: Exceptions to catch and mark as failed
            callbacks: Optuna callbacks
            n_trials_total: Study-wide budget of finished (COMPLETE + PRUNED) trials across all
                workers and runs (P2-3a): ``optuna.study.MaxTrialsCallback`` stops this process after
                the trial that reaches it; if the study already holds that many, no trial is started.
                Trials running concurrently elsewhere still finish (overshoot <= concurrency - 1, R60).
            show_progress_bar: Optuna's tqdm bar (P2-3d). Default True = the previously hard-coded
                behaviour for direct callers; ``HPOManager`` passes the resolved config value. While a
                bar is shown Optuna routes its log records through tqdm.
            gc_after_trial: Optuna's ``gc.collect()`` after every trial (P2-6). Default False =
                Optuna's default and the previous behaviour.
        """
        callbacks = list(callbacks or [])
        if n_trials_total is not None:
            finished = len(study.get_trials(deepcopy=False, states=_BUDGET_STATES))
            if finished >= n_trials_total:
                logger.info(
                    f"Global trial budget reached before start: {finished} finished trials >= "
                    f"n_trials_total={n_trials_total}; no new trial started"
                )
                return
            callbacks.append(optuna.study.MaxTrialsCallback(n_trials_total, states=_BUDGET_STATES))
            logger.info(
                f"Global trial budget: n_trials_total={n_trials_total} (finished so far: {finished})"
            )

        logger.info(f"Starting optimization: {n_trials} trials, {n_jobs} jobs, timeout={timeout}s")

        try:
            study.optimize(
                objective_fn,
                n_trials=n_trials,
                timeout=timeout,
                n_jobs=n_jobs,
                catch=catch,
                callbacks=callbacks,
                show_progress_bar=show_progress_bar,
                gc_after_trial=gc_after_trial,
            )

            # Log summary
            completed = len([t for t in study.trials if t.state == TrialState.COMPLETE])
            pruned = len([t for t in study.trials if t.state == TrialState.PRUNED])
            failed = len([t for t in study.trials if t.state == TrialState.FAIL])

            logger.info(
                f"Optimization complete: {completed} completed, {pruned} pruned, {failed} failed"
            )

        except KeyboardInterrupt:
            logger.warning("Optimization interrupted by user")
            raise
        except Exception as e:
            raise BackendError(
                f"Optimization failed: {e}",
                backend_name="optuna",
                operation="optimize",
                details=str(e),
            ) from e

    @staticmethod
    def _best_trial(study: "optuna.Study") -> "optuna.trial.FrozenTrial":
        """The best trial: ``study.best_trial`` for one objective. With several objectives, the trial
        on the Pareto front (``study.best_trials``, the non-dominated trials) that is best on the first
        objective, then the second, …, then the lowest trial number (P3-1) — a Pareto-optimal trial,
        chosen the way Optuna's multi-objective tutorial picks one, by a single objective."""
        try:
            if len(study.directions) == 1:
                return study.best_trial
            front = study.best_trials
        except ValueError as e:  # no completed trial (single objective)
            raise HPOError(
                "No completed trials in study", study_name=study.study_name, details=str(e)
            ) from e
        if not front:
            raise HPOError("No completed trials in study", study_name=study.study_name)
        signs = [
            1.0 if d == optuna.study.StudyDirection.MINIMIZE else -1.0 for d in study.directions
        ]
        return min(
            front,
            key=lambda t: (*(s * v for s, v in zip(signs, t.values, strict=True)), t.number),
        )

    def get_best_params(self, study: "optuna.Study") -> dict[str, Any]:
        """Hyperparameters of the best trial (see ``_best_trial``)."""
        return self._best_trial(study).params

    def get_best_value(self, study: "optuna.Study") -> float:
        """Objective value of the best trial; with several objectives, its first objective's value."""
        return self._best_trial(study).values[0]

    def get_best_values(self, study: "optuna.Study") -> list[float]:
        """Objective values of the best trial, one per objective (P3-1; an OptunaBackend extension of
        ``HPOBackendProtocol``, used by ``HPOManager`` for multi-objective studies only)."""
        return list(self._best_trial(study).values)

    def get_pareto_front(self, study: "optuna.Study") -> list[dict[str, Any]]:
        """Trials on the Pareto front (``study.best_trials``), by trial number: ``number``, ``values``,
        ``params`` (P3-1; same fields as ``StudyAnalyzer.get_pareto_front``)."""
        return [
            {"number": t.number, "values": list(t.values), "params": t.params}
            for t in sorted(study.best_trials, key=lambda t: t.number)
        ]

    def get_best_trial_number(self, study: "optuna.Study") -> int:
        """Number of the best trial (P3-1)."""
        return self._best_trial(study).number

    def get_all_trials(self, study: "optuna.Study") -> list[dict[str, Any]]:
        """Get information about all trials."""
        trials_info = []

        for trial in study.trials:
            trial_info = {
                "number": trial.number,
                "params": trial.params,
                # FrozenTrial.value raises for several objectives; values holds one per objective
                "value": trial.value if len(study.directions) == 1 else None,
                "values": trial.values,
                "state": trial.state.name,
                "duration": (
                    (trial.datetime_complete - trial.datetime_start).total_seconds()
                    if trial.datetime_complete and trial.datetime_start
                    else None
                ),
                "user_attrs": trial.user_attrs,
                "intermediate_values": trial.intermediate_values,
            }
            trials_info.append(trial_info)

        return trials_info

    def create_pruner(
        self, pruner_type: str, n_startup_trials: int = 5, n_warmup_steps: int = 10, **kwargs
    ) -> "optuna.pruners.BasePruner":
        """
        Create an Optuna pruner instance.

        Args:
            pruner_type: Type of pruner
            n_startup_trials: Trials before pruning begins
            n_warmup_steps: Steps before pruning within trial
            **kwargs: Type-specific options (e.g. ``percentile``; ``p_threshold`` and
                ``n_startup_steps`` for ``wilcoxon``)

        Returns:
            Optuna pruner instance
        """
        pruner_map = {
            "median": optuna.pruners.MedianPruner,
            "percentile": optuna.pruners.PercentilePruner,
            "hyperband": optuna.pruners.HyperbandPruner,
            "successive_halving": optuna.pruners.SuccessiveHalvingPruner,
            "threshold": optuna.pruners.ThresholdPruner,
            "patient": optuna.pruners.PatientPruner,
            "wilcoxon": optuna.pruners.WilcoxonPruner,
            "none": optuna.pruners.NopPruner,
        }

        if pruner_type not in pruner_map:
            available = ", ".join(pruner_map.keys())
            raise BackendError(
                f"Unknown pruner type: '{pruner_type}'",
                backend_name="optuna",
                operation="create_pruner",
                details=f"Available pruners: {available}",
            )

        pruner_cls = pruner_map[pruner_type]

        # Build pruner kwargs based on type
        pruner_kwargs = {}

        if pruner_type in ("median", "percentile"):
            pruner_kwargs = {
                "n_startup_trials": n_startup_trials,
                "n_warmup_steps": n_warmup_steps,
                "interval_steps": kwargs.get("interval_steps", 1),
            }
            if pruner_type == "percentile":
                pruner_kwargs["percentile"] = kwargs.get("percentile", 25.0)

        elif pruner_type == "hyperband":
            pruner_kwargs = {
                "min_resource": kwargs.get("min_resource", 1),
                "max_resource": kwargs.get("max_resource", n_warmup_steps + 100),
                "reduction_factor": kwargs.get("reduction_factor", 3),
            }

        elif pruner_type == "successive_halving":
            pruner_kwargs = {
                "min_resource": kwargs.get("min_resource", 1),
                "reduction_factor": kwargs.get("reduction_factor", 4),
                "min_early_stopping_rate": kwargs.get("min_early_stopping_rate", 0),
            }

        elif pruner_type == "threshold":
            pruner_kwargs = {
                "lower": kwargs.get("lower"),
                "upper": kwargs.get("upper"),
                "n_warmup_steps": n_warmup_steps,
                "interval_steps": kwargs.get("interval_steps", 1),
            }

        elif pruner_type == "patient":
            # PatientPruner wraps another pruner
            wrapped_pruner = self.create_pruner(
                kwargs.get("wrapped_pruner_type", "median"),
                n_startup_trials=n_startup_trials,
                n_warmup_steps=n_warmup_steps,
            )
            pruner_kwargs = {
                "wrapped_pruner": wrapped_pruner,
                "patience": kwargs.get("patience", 5),
            }

        elif pruner_type == "wilcoxon":
            # Steps are instance ids (CV fold indices), not epochs: n_warmup_steps does not apply
            pruner_kwargs = {
                "p_threshold": kwargs.get("p_threshold", 0.1),
                "n_startup_steps": kwargs.get("n_startup_steps", 2),
            }

        logger.debug(f"Creating {pruner_type} pruner with kwargs: {pruner_kwargs}")

        # Some Optuna pruners (notably PatientPruner, decorated with
        # @experimental_class("2.8.0")) emit ExperimentalWarning unconditionally
        # on every instantiation, even though they have been stable in practice
        # for years and have no non-experimental replacement. MILIA exposes
        # PatientPruner as a deliberate architectural choice (see the
        # `pruner_map` registry above and the dedicated test class
        # TestCreatePrunerPatient). We therefore scope-suppress only
        # ExperimentalWarning at the instantiation point, mirroring the same
        # pattern applied to sampler instantiation in `create_sampler` below.
        # See Optuna issue #3815 for the maintainers' endorsement of this
        # approach for legitimate opt-in usage of experimental APIs.
        with warnings.catch_warnings():
            if ExperimentalWarning is not None:
                warnings.filterwarnings(
                    "ignore",
                    category=ExperimentalWarning,
                )
            return pruner_cls(**pruner_kwargs)

    def _build_sampler_registry(self) -> dict[str, type]:
        """Build sampler registry dynamically based on Optuna version."""
        if hasattr(self, "_sampler_registry_cache"):
            return self._sampler_registry_cache

        potential_samplers = {
            "tpe": "TPESampler",
            "random": "RandomSampler",
            "cmaes": "CmaEsSampler",
            "grid": "GridSampler",
            "nsgaii": "NSGAIISampler",
            "motpe": "MOTPESampler",
            "qmc": "QMCSampler",
            "gp": "GPSampler",
        }

        self._sampler_registry_cache = {
            key: getattr(optuna.samplers, cls_name)
            for key, cls_name in potential_samplers.items()
            if hasattr(optuna.samplers, cls_name)
        }

        return self._sampler_registry_cache

    def create_sampler(
        self, sampler_type: str, seed: int | None = None, n_startup_trials: int = 10, **kwargs
    ) -> "optuna.samplers.BaseSampler":
        """
        Create an Optuna sampler instance.

        Args:
            sampler_type: Type of sampler
            seed: Random seed
            n_startup_trials: Random trials before Bayesian optimization

        Returns:
            Optuna sampler instance
        """
        sampler_map = self._build_sampler_registry()

        if sampler_type not in sampler_map:
            available = ", ".join(sampler_map.keys())
            raise BackendError(
                f"Unknown sampler type: '{sampler_type}'",
                backend_name="optuna",
                operation="create_sampler",
                details=f"Available samplers: {available}",
            )

        sampler_cls = sampler_map[sampler_type]

        # Build sampler kwargs based on type
        sampler_kwargs = {"seed": seed}

        if sampler_type == "tpe":
            sampler_kwargs.update(
                {
                    "n_startup_trials": n_startup_trials,
                    "multivariate": kwargs.get("multivariate", True),
                    "constant_liar": kwargs.get("constant_liar", False),
                }
            )

        elif sampler_type == "cmaes":
            sampler_kwargs["n_startup_trials"] = n_startup_trials
            # `restart_strategy` was deprecated in Optuna v4.4.0 with removal
            # scheduled for v6.0.0. From v4.4.0 onward Optuna silently falls
            # back to None (i.e. the argument has no runtime effect) and emits
            # a FutureWarning. We honor the deprecation contract by passing
            # the kwarg only on versions where it still functions, and by
            # informing the user (once, via INFO log) when their explicit
            # request can no longer be served by core Optuna. The official
            # replacement on v4.4.0+ is the OptunaHub `restart_cmaes` sampler:
            # https://hub.optuna.org/samplers/restart_cmaes/
            requested_restart = kwargs.get("restart_strategy", "ipop")
            if _OPTUNA_VERSION < _OPTUNA_RESTART_STRATEGY_DEPRECATED_IN:
                sampler_kwargs["restart_strategy"] = requested_restart
            elif requested_restart is not None and "restart_strategy" in kwargs:
                logger.info(
                    "CmaEsSampler.restart_strategy=%r was requested but is no "
                    "longer supported by core Optuna (deprecated in v4.4.0, "
                    "removal scheduled for v6.0.0). The argument is being "
                    "omitted; CMA-ES will run without restart. For IPOP/BIPOP "
                    "restart support, use the OptunaHub sampler "
                    "`samplers/restart_cmaes`.",
                    requested_restart,
                )

        elif sampler_type == "gp":
            # GPSampler: random sampling for the first n_startup_trials, then the GP. Optuna 4.9.0
            # conditions on RUNNING trials whose parameters are already chosen ("constant liar"),
            # which makes repeats between parallel workers less likely; two workers sampling at the
            # same moment from the same history can still choose the same point.
            sampler_kwargs["n_startup_trials"] = n_startup_trials

        elif sampler_type == "grid":
            # Grid sampler requires search_space
            if "search_space" not in kwargs:
                raise BackendError(
                    "GridSampler requires 'search_space' kwarg",
                    backend_name="optuna",
                    operation="create_sampler",
                )
            sampler_kwargs = {"search_space": kwargs["search_space"]}

        logger.debug(f"Creating {sampler_type} sampler with seed={seed}")

        # Optuna's TPESampler.__init__ unconditionally emits ExperimentalWarning
        # via warn_experimental_argument() when experimental features like
        # multivariate=True or constant_liar=True are passed. Since MILIA
        # deliberately opts into these features as architectural choices,
        # we suppress only ExperimentalWarning during sampler instantiation.
        with warnings.catch_warnings():
            if ExperimentalWarning is not None:
                warnings.filterwarnings(
                    "ignore",
                    category=ExperimentalWarning,
                )
            return sampler_cls(**sampler_kwargs)

    def suggest_params(
        self, trial: "optuna.Trial", search_space: dict[str, dict[str, Any]]
    ) -> dict[str, Any]:
        """
        Suggest hyperparameters from search space.

        Utility method that maps search space config to Optuna suggest calls.

        Args:
            trial: Optuna Trial object
            search_space: Search space configuration

        Returns:
            Dict of suggested parameter values
        """
        params = {}

        def _get_config_value(config, key, default=None):
            """Extract value from config (dict or object), returning default if None."""
            if hasattr(config, key):
                value = getattr(config, key)
            elif isinstance(config, dict):
                value = config.get(key)
            else:
                value = None
            return value if value is not None else default

        def _get_required_value(config, key, full_name):
            """Extract required value, raising BackendError if missing."""
            value = _get_config_value(config, key)
            if value is None:
                raise BackendError(
                    f"Missing required parameter '{key}' for '{full_name}'",
                    backend_name="optuna",
                    operation="suggest_params",
                    details=f"Parameter '{full_name}' requires '{key}' to be specified",
                )
            return value

        for category, category_params in search_space.items():
            for param_name, config in category_params.items():
                full_name = f"{category}.{param_name}"

                param_type = _get_config_value(config, "type")
                if param_type is None:
                    raise BackendError(
                        f"Missing 'type' for parameter '{full_name}'",
                        backend_name="optuna",
                        operation="suggest_params",
                        details=f"Parameter '{full_name}' must specify a type",
                    )

                if isinstance(param_type, str):
                    param_type_str = param_type
                else:
                    param_type_str = (
                        param_type.value if hasattr(param_type, "value") else str(param_type)
                    )

                if param_type_str == "int":
                    low = _get_required_value(config, "low", full_name)
                    high = _get_required_value(config, "high", full_name)
                    step = _get_config_value(config, "step", default=1)
                    params[full_name] = trial.suggest_int(full_name, int(low), int(high), step=step)

                elif param_type_str == "float":
                    low = _get_required_value(config, "low", full_name)
                    high = _get_required_value(config, "high", full_name)
                    log = _get_config_value(config, "log", default=False)
                    params[full_name] = trial.suggest_float(full_name, low, high, log=log)

                elif param_type_str == "loguniform":
                    low = _get_required_value(config, "low", full_name)
                    high = _get_required_value(config, "high", full_name)
                    params[full_name] = trial.suggest_float(full_name, low, high, log=True)

                elif param_type_str == "categorical":
                    choices = _get_required_value(config, "choices", full_name)
                    params[full_name] = trial.suggest_categorical(full_name, choices)

                elif param_type_str == "uniform":
                    low = _get_required_value(config, "low", full_name)
                    high = _get_required_value(config, "high", full_name)
                    params[full_name] = trial.suggest_float(full_name, low, high)

                else:
                    raise BackendError(
                        f"Unknown parameter type: '{param_type_str}'",
                        backend_name="optuna",
                        operation="suggest_params",
                        details=f"Parameter: {full_name}",
                    )

        return params
