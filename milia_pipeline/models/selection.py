"""Model selection: one name selects a registered model or a named ensemble.

``models.selection.model_name`` (CLI ``--model-name``, which precedes it) names what a run
trains: a registered model (PyG, plugin, ``register_model``), an ensemble defined under
``models.ensembles`` (or given by ``--ensemble-config``), or ``custom`` (deprecated). An ensemble
is a model built from models (the composite pattern, as scikit-learn's voting and stacking
estimators are estimators), so training, HPO and the task check resolve the selection once,
here, and the factory receives the composite's registry name (``ensemble``) with its
configuration.

``models.selection.mode`` and ``--mode`` are deprecated (removed in MILIA 3.0.0): the name
already says what is selected. While they remain, a mode that contradicts the name is refused,
never ignored.
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Mapping
from types import SimpleNamespace
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

from milia_pipeline.exceptions import ModelSelectionError
from milia_pipeline.models._deprecations import (
    ENSEMBLE_SECTION_DEPRECATION,
    SELECTION_MODE_DEPRECATION,
    warn_deprecated_once,
)

ENSEMBLE = "ensemble"  # the factory's registry name of the composite
CUSTOM = "custom"
DEFAULT_MODEL_NAME = "GCN"
MODES = ("single", ENSEMBLE, CUSTOM)


class _Selection(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    selected: str = Field(description="The name the run selected")
    hyperparameters: dict[str, Any] = Field(default_factory=dict)

    @property
    def factory_name(self) -> str:
        """The name the factory builds: the model's, or the composite's registry name."""
        return self.selected


class SingleModel(_Selection):
    kind: Literal["model"] = "model"


class EnsembleModel(_Selection):
    kind: Literal["ensemble"] = "ensemble"

    @property
    def factory_name(self) -> str:
        return ENSEMBLE


class CustomModel(_Selection):
    kind: Literal["custom"] = "custom"


ModelSelection = Annotated[SingleModel | EnsembleModel | CustomModel, Field(discriminator="kind")]
_SELECTION = TypeAdapter(ModelSelection)


def _configured_ensembles(
    args: Any, models_config: Mapping[str, Any]
) -> tuple[dict[str, dict], str | None]:
    """Every ensemble this run can select, by name (``models.ensembles``, the deprecated single
    ``models.ensemble`` under its ``name``, ``--ensemble-config``'s file under its ``name``), and
    the name of ``--ensemble-config``'s ensemble when the flag is given."""
    sources: list[tuple[str, str, Any]] = []
    ensembles = models_config.get("ensembles") or {}
    if not isinstance(ensembles, Mapping):
        raise ModelSelectionError(
            "models.ensembles must map each ensemble's name to its configuration"
        )
    sources.extend((f"models.ensembles.{name}", name, config) for name, config in ensembles.items())
    legacy = models_config.get(ENSEMBLE)
    if legacy:
        warn_deprecated_once(ENSEMBLE_SECTION_DEPRECATION)
        if not isinstance(legacy, Mapping):
            raise ModelSelectionError("models.ensemble must be a mapping")
        sources.append(("models.ensemble", legacy.get("name") or ENSEMBLE, legacy))
    path = getattr(args, "ensemble_config", None)
    cli_name = None
    if path:
        from milia_pipeline._yaml_io import load_file

        loaded = load_file(path) or {}
        if not isinstance(loaded, Mapping):
            raise ModelSelectionError(f"--ensemble-config {path}: must hold one mapping")
        cli_name = loaded.get("name") or ENSEMBLE
        sources.append((f"--ensemble-config {path}", cli_name, loaded))

    result: dict[str, dict] = {}
    origin: dict[str, str] = {}
    for where, name, config in sources:
        if not isinstance(name, str) or not name:
            raise ModelSelectionError(f"{where}: an ensemble's name must be a non-empty string")
        if not isinstance(config, Mapping):
            raise ModelSelectionError(f"{where}: an ensemble's configuration must be a mapping")
        if name in result:
            raise ModelSelectionError(
                f"ensemble '{name}' is defined twice ({origin[name]} and {where}); "
                "give each ensemble its own name"
            )
        if name == CUSTOM:
            raise ModelSelectionError(f"{where}: '{CUSTOM}' is reserved; rename the ensemble")
        result[name] = {**copy.deepcopy(dict(config)), "name": name}
        origin[name] = where
    return result, cli_name


def _with_cli_overrides(config: dict, args: Any) -> dict:
    """--ensemble-strategy and --fusion-method (a command-line flag precedes the configuration)."""
    strategy = getattr(args, "ensemble_strategy", None)
    if strategy is not None:
        config["strategy"] = strategy
    fusion = getattr(args, "fusion_method", None)
    if fusion is not None:
        if not isinstance(config.get("fusion"), dict):
            config["fusion"] = {}
        config["fusion"]["method"] = fusion
    return config


def _architecture_config(args: Any, models_config: Mapping[str, Any]) -> dict:
    path = getattr(args, "architecture_config", None)
    if path:
        from milia_pipeline._yaml_io import load_file

        return load_file(path) or {}
    return copy.deepcopy(models_config.get("custom_architecture") or {})


def resolve_model_selection(
    args: Any,
    models_config: Mapping[str, Any],
    is_registered: Callable[[str], bool],
) -> SingleModel | EnsembleModel | CustomModel:
    """The model this run trains.

    Args:
        args: The parsed command line (``model_name``, ``mode``, ``ensemble_config``,
            ``ensemble_strategy``, ``fusion_method``, ``architecture_config``), or None.
        models_config: The ``models`` section.
        is_registered: Whether a name is a registered model (the model registry's ``has_model``).

    Returns:
        A ``SingleModel`` (hyperparameters: ``models.hyperparameters``), an ``EnsembleModel``
        (``{"ensemble_config": ...}``) or a ``CustomModel`` (``{"architecture_config": ...}``).

    Raises:
        ModelSelectionError: an unknown or ambiguous name, a name both a model and an ensemble,
            a deprecated mode that contradicts the name, or ensemble flags for a non-ensemble.
    """
    args = args if args is not None else SimpleNamespace()
    selection = models_config.get("selection") or {}
    mode = getattr(args, "mode", None) or selection.get("mode")
    if mode is not None:
        warn_deprecated_once(SELECTION_MODE_DEPRECATION)
        if mode not in MODES:
            raise ModelSelectionError(f"mode '{mode}': one of {list(MODES)} (deprecated)")
    ensembles, cli_ensemble = _configured_ensembles(args, models_config)
    # A command-line flag precedes the configuration: --ensemble-config without --model-name
    # selects the file's ensemble
    name = getattr(args, "model_name", None) or cli_ensemble or selection.get("model_name")

    if mode == CUSTOM or name == CUSTOM:
        if mode not in (None, CUSTOM) or name not in (None, CUSTOM):
            raise ModelSelectionError(
                f"model_name '{name}' contradicts mode '{mode}' (deprecated): select one model "
                "by model_name and remove mode"
            )
        selected: dict[str, Any] = {
            "kind": "custom",
            "selected": CUSTOM,
            "hyperparameters": {"architecture_config": _architecture_config(args, models_config)},
        }
    else:
        if name == ENSEMBLE or (name is None and mode == ENSEMBLE):
            # The composite's registry name, as configurations before named ensembles wrote it:
            # the one configured ensemble
            if len(ensembles) != 1:
                raise ModelSelectionError(
                    f"model_name '{ENSEMBLE}' selects the one configured ensemble, but "
                    f"{len(ensembles)} are configured ({sorted(ensembles)}): select one by name"
                )
            name = next(iter(ensembles))
        name = name or DEFAULT_MODEL_NAME
        if name in ensembles and is_registered(name):
            raise ModelSelectionError(
                f"'{name}' is both a registered model and a configured ensemble: rename the "
                "ensemble"
            )
        if name in ensembles:
            if mode == "single":
                raise ModelSelectionError(
                    f"model_name '{name}' is an ensemble but mode is 'single' (deprecated): "
                    "remove mode"
                )
            config = _with_cli_overrides(ensembles[name], args)
            selected = {
                "kind": "ensemble",
                "selected": name,
                "hyperparameters": {"ensemble_config": config},
            }
        else:
            if mode == ENSEMBLE:
                raise ModelSelectionError(
                    f"model_name '{name}' is not a configured ensemble but mode is 'ensemble' "
                    f"(deprecated; configured ensembles: {sorted(ensembles)}): select the model "
                    "or the ensemble by model_name and remove mode"
                )
            if not is_registered(name):
                choices = f"; configured ensembles: {sorted(ensembles)}" if ensembles else ""
                raise ModelSelectionError(
                    f"model_name '{name}' is neither a registered model nor a configured "
                    f"ensemble{choices}"
                )
            flags = [
                flag
                for flag, attribute in (
                    ("--ensemble-strategy", "ensemble_strategy"),
                    ("--fusion-method", "fusion_method"),
                    ("--ensemble-config", "ensemble_config"),
                )
                if getattr(args, attribute, None) is not None
            ]
            if flags:
                raise ModelSelectionError(
                    f"{', '.join(flags)} configure an ensemble, but model_name '{name}' is a "
                    "single model"
                )
            selected = {
                "kind": "model",
                "selected": name,
                "hyperparameters": copy.deepcopy(models_config.get("hyperparameters") or {}),
            }
    return _SELECTION.validate_python(selected)


# =============================================================================
# TUNED PARAMETERS: one rule for HPO trials and the final model
# =============================================================================


def accepted_parameters(model_name: str) -> frozenset[str]:
    """The hyperparameters a registered model accepts (its registry metadata).

    Raises:
        ModelSelectionError: The model is not registered.
    """
    from milia_pipeline.models.registry.model_registry import ModelRegistry

    registry = ModelRegistry.get_instance()
    if not registry.has_model(model_name):
        raise ModelSelectionError(f"ensemble member '{model_name}' is not a registered model")
    metadata = registry.get_metadata(model_name)
    return frozenset((getattr(metadata, "hyperparameters", None) or {}).keys())


def _members(hyperparameters: Mapping[str, Any]) -> list[dict]:
    members = (hyperparameters.get("ensemble_config") or {}).get("models") or []
    return [member for member in members if isinstance(member, Mapping)]


def ensemble_parameters(
    hyperparameters: Mapping[str, Any],
    accepted: Callable[[str], frozenset[str]] = accepted_parameters,
) -> frozenset[str]:
    """The parameters any member of the ensemble (``{"ensemble_config": ...}``) accepts: what an
    ensemble's search space can tune."""
    return frozenset().union(*(accepted(member["name"]) for member in _members(hyperparameters)))


def tuned_parameter_conflicts(
    hyperparameters: Mapping[str, Any],
    tuned: set[str] | frozenset[str],
    accepted: Callable[[str], frozenset[str]] = accepted_parameters,
) -> list[str]:
    """``member.parameter`` for each tuned parameter an ensemble member accepts and sets itself:
    the configuration fixes and searches it at once."""
    conflicts = []
    for member in _members(hyperparameters):
        own = member.get("hyperparameters") or {}
        conflicts += [
            f"{member['name']}.{name}"
            for name in sorted(tuned & accepted(member["name"]))
            if name in own
        ]
    return conflicts


def tuned_hyperparameters(
    factory_name: str,
    hyperparameters: Mapping[str, Any],
    tuned: Mapping[str, Any],
    accepted: Callable[[str], frozenset[str]] = accepted_parameters,
) -> dict[str, Any]:
    """The selection's hyperparameters (``ModelSelection.hyperparameters``) with tuned model
    parameters applied: an HPO trial's suggestions or the study's best, so the final model is the
    best trial's (Optuna, "Re-use the best trial").

    A single model (or a custom architecture, deprecated) takes them as its own hyperparameters;
    an ensemble gives each member the ones it accepts.

    Raises:
        ModelSelectionError: An ensemble member sets a tuned parameter itself, or is unknown.
    """
    if factory_name != ENSEMBLE:
        return {**copy.deepcopy(dict(hyperparameters)), **tuned}
    conflicts = tuned_parameter_conflicts(hyperparameters, set(tuned), accepted)
    if conflicts:
        raise ModelSelectionError(
            f"{', '.join(conflicts)}: set by the ensemble member and tuned; remove it from the "
            "member's hyperparameters or from the search space"
        )
    result = copy.deepcopy(dict(hyperparameters))
    for member in _members(result):
        values = {name: value for name, value in tuned.items() if name in accepted(member["name"])}
        if values:
            member["hyperparameters"] = {**(member.get("hyperparameters") or {}), **values}
    return result
