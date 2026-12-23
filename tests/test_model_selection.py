"""Model selection: one name selects a registered model or a named ensemble."""

from __future__ import annotations

import warnings
from types import SimpleNamespace

import pytest

from milia_pipeline.exceptions import ModelSelectionError
from milia_pipeline.models import _deprecations
from milia_pipeline.models.selection import resolve_model_selection

REGISTERED = {"GCN", "GAT", "SchNet"}
PAIR = {"strategy": "parallel", "models": [{"name": "GCN"}, {"name": "GAT"}]}


@pytest.fixture(autouse=True)
def _fresh_deprecations(monkeypatch):
    monkeypatch.setattr(_deprecations, "_WARNED", set())


def _resolve(models_config, **cli):
    args = SimpleNamespace(**cli) if cli else None
    return resolve_model_selection(args, models_config, REGISTERED.__contains__)


def test_a_registered_model_takes_the_models_hyperparameters():
    config = {"selection": {"model_name": "SchNet"}, "hyperparameters": {"cutoff": 4.0}}
    selection = _resolve(config)
    assert (selection.kind, selection.selected, selection.factory_name) == (
        "model",
        "SchNet",
        "SchNet",
    )
    assert selection.hyperparameters == {"cutoff": 4.0}


def test_a_named_ensemble_is_built_as_the_composite():
    config = {"selection": {"model_name": "Pair"}, "ensembles": {"Pair": PAIR}}
    selection = _resolve(config)
    assert (selection.kind, selection.selected, selection.factory_name) == (
        "ensemble",
        "Pair",
        "ensemble",
    )
    assert selection.hyperparameters == {"ensemble_config": {**PAIR, "name": "Pair"}}


def test_the_command_line_name_precedes_the_configuration():
    config = {"selection": {"model_name": "Pair"}, "ensembles": {"Pair": PAIR}}
    assert _resolve(config, model_name="GCN").selected == "GCN"


def test_no_name_selects_the_default_model():
    assert _resolve({}).selected == "GCN"


def test_an_unknown_name_is_refused_with_the_choices():
    config = {"selection": {"model_name": "Nope"}, "ensembles": {"Pair": PAIR}}
    with pytest.raises(ModelSelectionError, match=r"'Nope' is neither .* \['Pair'\]"):
        _resolve(config)


def test_a_name_both_registered_and_an_ensemble_is_refused():
    config = {"selection": {"model_name": "GAT"}, "ensembles": {"GAT": PAIR}}
    with pytest.raises(ModelSelectionError, match="both a registered model and a configured"):
        _resolve(config)


def test_an_ensemble_defined_twice_is_refused(tmp_path):
    path = tmp_path / "pair.yaml"
    path.write_text("name: Pair\nmodels: [{name: GCN}]\n")
    config = {"ensembles": {"Pair": PAIR}}
    with pytest.raises(ModelSelectionError, match="defined twice"):
        _resolve(config, ensemble_config=str(path))


def test_ensemble_flags_for_a_single_model_are_refused():
    with pytest.raises(ModelSelectionError, match="--fusion-method configure an ensemble"):
        _resolve({"selection": {"model_name": "GCN"}}, fusion_method="mean")


def test_the_ensemble_config_file_is_selected_without_a_name(tmp_path):
    path = tmp_path / "file.yaml"
    path.write_text("name: FromFile\nmodels: [{name: GCN}]\n")
    config = {"selection": {"model_name": "GCN"}}
    assert _resolve(config, ensemble_config=str(path)).selected == "FromFile"
    with pytest.raises(ModelSelectionError, match="configure an ensemble"):
        _resolve(config, ensemble_config=str(path), model_name="GAT")


def test_the_legacy_ensemble_section_is_read_under_its_name_with_a_warning():
    config = {"selection": {"model_name": "Old"}, "ensemble": {**PAIR, "name": "Old"}}
    with pytest.warns(FutureWarning, match="models.ensemble \\(one ensemble\\) is deprecated"):
        selection = _resolve(config)
    assert (selection.kind, selection.selected) == ("ensemble", "Old")


@pytest.mark.parametrize(
    "selection",
    [{"mode": "ensemble", "model_name": "ensemble"}, {"model_name": "ensemble"}],
)
def test_the_composite_name_selects_the_one_configured_ensemble(selection):
    config = {"selection": selection, "ensemble": {**PAIR, "name": "MyEnsemble"}}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        assert _resolve(config).selected == "MyEnsemble"


def test_the_composite_name_with_several_ensembles_is_refused():
    config = {"selection": {"model_name": "ensemble"}, "ensembles": {"A": PAIR, "B": PAIR}}
    with pytest.raises(ModelSelectionError, match=r"2 are configured \(\['A', 'B'\]\)"):
        _resolve(config)


def test_a_mode_warns_and_a_contradicting_one_is_refused():
    """The shipped ensemble mode with --model-name GCN used to train the ensemble silently."""
    config = {"selection": {"mode": "ensemble"}, "ensembles": {"Pair": PAIR}}
    with (
        pytest.warns(FutureWarning, match="models.selection.mode and --mode are deprecated"),
        pytest.raises(ModelSelectionError, match="'GCN' is not a configured ensemble"),
    ):
        _resolve(config, model_name="GCN")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        with pytest.raises(ModelSelectionError, match="is an ensemble but mode is 'single'"):
            _resolve({"ensembles": {"Pair": PAIR}}, mode="single", model_name="Pair")
        assert _resolve(config, model_name="Pair").selected == "Pair"


def test_custom_is_selected_by_name_or_mode():
    config = {"custom_architecture": {"layers": []}}
    for cli in ({"model_name": "custom"}, {"mode": "custom"}):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            selection = _resolve(config, **cli)
        assert selection.kind == "custom" and selection.factory_name == "custom"
        assert selection.hyperparameters == {"architecture_config": {"layers": []}}


def test_custom_cannot_name_an_ensemble():
    config = {"ensembles": {"custom": PAIR}, "selection": {"model_name": "GCN"}}
    with pytest.raises(ModelSelectionError, match="'custom' is reserved"):
        _resolve(config)


def test_the_shipped_configuration_selects_its_ensemble():
    from milia_pipeline.config.config_loader import load_config

    models = load_config("configs")["models"]
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)  # nothing deprecated is shipped
        selection = resolve_model_selection(None, models, REGISTERED.__contains__)
    assert selection.kind == "ensemble"
    assert selection.selected == models["selection"]["model_name"]


ACCEPTS = {
    "GCN": frozenset({"hidden_channels", "dropout"}),
    "GAT": frozenset({"hidden_channels", "heads"}),
}


def _accepts(name):
    return ACCEPTS[name]


def test_tuned_parameters_are_a_single_models_own():
    from milia_pipeline.models.selection import tuned_hyperparameters

    tuned = tuned_hyperparameters("GCN", {"dropout": 0.1}, {"hidden_channels": 32}, _accepts)
    assert tuned == {"dropout": 0.1, "hidden_channels": 32}


def test_each_ensemble_member_takes_the_tuned_parameters_it_accepts():
    from milia_pipeline.models.selection import tuned_hyperparameters

    base = {"ensemble_config": {"models": [{"name": "GCN"}, {"name": "GAT"}]}}
    tuned = tuned_hyperparameters("ensemble", base, {"hidden_channels": 32, "heads": 4}, _accepts)
    gcn, gat = tuned["ensemble_config"]["models"]
    assert gcn["hyperparameters"] == {"hidden_channels": 32}
    assert gat["hyperparameters"] == {"hidden_channels": 32, "heads": 4}
    assert "hyperparameters" not in base["ensemble_config"]["models"][0]  # not modified


def test_a_parameter_a_member_sets_and_the_search_tunes_is_refused():
    from milia_pipeline.models.selection import tuned_hyperparameters, tuned_parameter_conflicts

    base = {"ensemble_config": {"models": [{"name": "GAT", "hyperparameters": {"heads": 2}}]}}
    assert tuned_parameter_conflicts(base, {"heads", "dropout"}, _accepts) == ["GAT.heads"]
    with pytest.raises(ModelSelectionError, match="GAT.heads: set by the ensemble member"):
        tuned_hyperparameters("ensemble", base, {"heads": 4}, _accepts)


def test_an_ensembles_tunable_parameters_are_its_members_union():
    from milia_pipeline.models.selection import ensemble_parameters

    base = {"ensemble_config": {"models": [{"name": "GCN"}, {"name": "GAT"}]}}
    assert ensemble_parameters(base, _accepts) == {"hidden_channels", "dropout", "heads"}


def test_accepted_parameters_come_from_the_registry():
    from milia_pipeline.models.selection import accepted_parameters

    assert {"hidden_channels", "dropout"} <= accepted_parameters("GCN")
    with pytest.raises(ModelSelectionError, match="'Nope' is not a registered model"):
        accepted_parameters("Nope")
