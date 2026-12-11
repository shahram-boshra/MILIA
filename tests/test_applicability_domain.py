"""Applicability domain: latent k-NN scores, conformal p-values, and the record training stores
(milia_pipeline.models.post_training.applicability_domain, Trainer.fit)."""

from __future__ import annotations

import logging
import math
from unittest.mock import patch

import numpy as np
import pytest
import torch
from torch import nn
from torch_geometric.data import Batch, Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import global_mean_pool

from milia_pipeline.exceptions import ConfigurationError
from milia_pipeline.models.capabilities import (
    ModelCapabilities,
    OutputSpec,
    RepresentationSpec,
    attach_capabilities,
)
from milia_pipeline.models.checkpoint_io import load_checkpoint_file, record_in_checkpoint
from milia_pipeline.models.factory.model_factory import ModelFactory
from milia_pipeline.models.post_training import applicability_domain as ad
from milia_pipeline.models.post_training.applicability_domain import (
    AD_STREAM,
    ApplicabilityDomainSettings,
    calibrate_domain,
    constant_dimensions,
    derive_sampling_seed,
    domain_summary,
    fit_domain,
    knn_scores,
    load_applicability_domain_settings,
    p_values,
    reference_indices,
    score_domain,
    unavailable_record,
)
from milia_pipeline.models.representation import (
    RepresentationUnavailableError,
    recording_representation,
)
from milia_pipeline.models.training.callbacks import ModelCheckpoint
from milia_pipeline.models.training.trainer import Trainer

SETTINGS = ApplicabilityDomainSettings(k=3, alpha=0.2, max_reference=30)
INFO = [{"label": "model", "network": "Net", "level": "node"}]


# --- settings ------------------------------------------------------------------------------------
def test_an_absent_section_gives_the_defaults():
    settings = load_applicability_domain_settings({"evaluation": {"calibration_alpha": 0.1}})
    assert settings == ApplicabilityDomainSettings()
    assert (settings.enabled, settings.k, settings.alpha, settings.max_reference) == (
        True,
        10,
        0.05,
        20_000,
    )
    assert load_applicability_domain_settings(None) == ApplicabilityDomainSettings()


@pytest.mark.parametrize(
    "section, message",
    [
        ({"bogus": 1}, r"applicability_domain\.bogus: Extra inputs are not permitted"),
        ({"k": 0}, r"applicability_domain\.k: Input should be greater than or equal to 1"),
        ({"alpha": 0.0}, r"applicability_domain\.alpha: Input should be greater than 0"),
        ({"alpha": 1.0}, r"applicability_domain\.alpha: Input should be less than 1"),
        ({"k": 10, "max_reference": 5}, r"max_reference \(5\) must be at least k \(10\)"),
        ([1, 2], "must be a mapping, got list"),
    ],
)
def test_an_invalid_section_is_refused_naming_the_key(section, message):
    with pytest.raises(ConfigurationError, match=message):
        load_applicability_domain_settings({"evaluation": {"applicability_domain": section}})


# --- seeds and the reference sample --------------------------------------------------------------
def test_the_sampling_seed_is_a_spawned_child_of_the_training_seed():
    expected = np.random.SeedSequence(entropy=42, spawn_key=(AD_STREAM,)).generate_state(
        1, dtype=np.uint64
    )[0]
    assert derive_sampling_seed(42) == int(expected) == derive_sampling_seed(42)
    assert derive_sampling_seed(42) != derive_sampling_seed(43)
    assert derive_sampling_seed(42) != 42


def test_the_reference_sample_does_not_follow_the_shuffle_stream():
    """The training loader shuffles with ``Generator().manual_seed(training_seed)``; the reference
    is drawn on the derived seed, so its keys are not the shuffle's first draw."""
    shuffle_keys = torch.rand(1000, generator=torch.Generator().manual_seed(7))
    shuffle_pick = torch.sort(torch.topk(shuffle_keys, 100, largest=False).indices).values
    pick = reference_indices(1000, 100, derive_sampling_seed(7))
    assert not torch.equal(pick, shuffle_pick)
    assert torch.equal(pick, reference_indices(1000, 100, derive_sampling_seed(7)))


def test_reference_indices_are_a_sorted_sample_without_repeats():
    pick = reference_indices(500, 50, 3)
    assert pick.numel() == 50 and pick.unique().numel() == 50
    assert torch.equal(pick, torch.sort(pick).values) and int(pick.max()) < 500
    assert torch.equal(reference_indices(20, 50, 3), torch.arange(20))


# --- statistics, distances, p-values -------------------------------------------------------------
def test_constant_dimensions_follow_the_two_pass_bound():
    values = torch.stack(
        [
            torch.full((64,), 0.1, dtype=torch.float64),  # constant, not exactly representable
            torch.linspace(0, 1e-9, 64, dtype=torch.float64),  # tiny but varying
            torch.zeros(64, dtype=torch.float64),
        ],
        dim=1,
    )
    assert constant_dimensions(values).tolist() == [True, False, True]


def test_knn_scores_are_the_mean_distance_to_the_k_nearest():
    generator = torch.Generator().manual_seed(0)
    reference = torch.randn(40, 5, generator=generator, dtype=torch.float64)
    queries = torch.randn(9, 5, generator=generator, dtype=torch.float64)
    brute = torch.stack(
        [torch.sort((reference - q).norm(dim=1)).values[:4].mean() for q in queries]
    )
    assert torch.allclose(knn_scores(reference, queries, 4), brute)
    # k above the reference size takes every reference molecule
    assert torch.allclose(
        knn_scores(reference[:3], queries, 10), torch.cdist(queries, reference[:3]).mean(dim=1)
    )


def test_knn_scores_do_not_depend_on_the_chunk_size(monkeypatch):
    generator = torch.Generator().manual_seed(1)
    reference = torch.randn(30, 4, generator=generator)
    queries = torch.randn(25, 4, generator=generator)
    whole = knn_scores(reference, queries, 3)
    monkeypatch.setattr(ad, "DISTANCE_BLOCK_BYTES", 8 * 30 * 2)  # two query rows per chunk
    # the same formula; the matrix product's blocking may differ in the last bit (float64)
    assert torch.allclose(knn_scores(reference, queries, 3), whole, rtol=0, atol=1e-12)


def test_p_values_count_the_calibration_scores_at_least_as_large():
    calibration = torch.sort(torch.tensor([0.5, 1.0, 1.0, 2.0, 3.0])).values
    scores = torch.tensor([0.1, 1.0, 2.5, 4.0])
    brute = torch.tensor(
        [(1 + int((calibration >= s).sum())) / (calibration.numel() + 1) for s in scores],
        dtype=torch.float64,
    )
    assert torch.equal(p_values(calibration, scores), brute)
    assert p_values(calibration, scores).tolist() == [1.0, 5 / 6, 2 / 6, 1 / 6]  # ties count


@pytest.mark.parametrize("n, flaggable", [(18, False), (19, True)])
def test_a_molecule_can_be_flagged_from_one_over_alpha_minus_one_calibration_molecules(
    n, flaggable
):
    settings = ApplicabilityDomainSettings(k=1, alpha=0.05, max_reference=10)
    reference = [torch.arange(20, dtype=torch.float32).reshape(10, 2)]
    record = fit_domain(
        reference,
        INFO,
        settings,
        training_seed=0,
        seed_source="default",
        sampling_seed=derive_sampling_seed(0),
        n_reference_population=10,
    )
    calibrate_domain(record, [torch.zeros(n, 2)])
    assert record["n_calibration"] == n and record["flaggable"] is flaggable
    _, p, in_domain, _ = score_domain(record, [torch.full((1, 2), 1e6)])
    assert math.isclose(float(p), 1 / (n + 1))
    assert bool(in_domain) is (not flaggable)


# --- fitting ----------------------------------------------------------------------------------------
def _fit(blocks, info, settings=SETTINGS):
    return fit_domain(
        blocks,
        info,
        settings,
        training_seed=5,
        seed_source="run_info",
        sampling_seed=derive_sampling_seed(5),
        n_reference_population=blocks[0].size(0),
    )


def test_constant_dimensions_are_dropped_and_each_block_weighs_the_same():
    generator = torch.Generator().manual_seed(2)
    wide = torch.randn(50, 64, generator=generator) * 10 + 3
    narrow = torch.randn(50, 2, generator=generator)
    narrow[:, 1] = 4.0  # constant over the reference
    info = [
        {"label": "models.0", "network": "A", "level": "node"},
        {"label": "models.1", "network": "B", "level": "graph"},
    ]
    record = _fit([wide, narrow], info)
    assert [b["kept"] for b in record["blocks"]] == [64, 1]
    assert record["blocks"][1]["mask"].tolist() == [False, True]
    reference = record["reference"].double()
    assert reference.shape == (50, 65) and reference.dtype == torch.float64
    # each block's standardized rows have mean squared norm 1: both networks weigh the same
    for columns in (slice(0, 64), slice(64, 65)):
        assert math.isclose(
            float(reference[:, columns].pow(2).sum(dim=1).mean()), 1.0, rel_tol=1e-5
        )
    assert record["k_eff"] == 3 and record["n_reference"] == 50


def test_a_block_without_a_varying_dimension_is_not_available():
    record = _fit([torch.ones(20, 4)], INFO)
    assert record["available"] is False and "has no varying dimension" in record["reason"]


def test_the_record_scores_against_its_stored_float32_reference():
    generator = torch.Generator().manual_seed(3)
    record = _fit([torch.randn(30, 6, generator=generator)], INFO)
    calibrate_domain(record, [torch.randn(19, 6, generator=generator)])
    queries = [torch.randn(5, 6, generator=generator)]
    scores = score_domain(record, queries).scores
    standardized = ad._standardize(queries, record["blocks"])
    expected = knn_scores(record["reference"].to(torch.float64), standardized, 3)
    assert torch.equal(scores, expected)


def test_scoring_needs_an_available_calibrated_record():
    with pytest.raises(ValueError, match="not available"):
        score_domain(unavailable_record("no site", SETTINGS), [torch.zeros(1, 2)])
    record = _fit([torch.randn(10, 2)], INFO)
    with pytest.raises(ValueError, match="not calibrated"):
        score_domain(record, [torch.zeros(1, 2)])
    calibrate_domain(record, [torch.randn(4, 2)])
    with pytest.raises(ValueError, match="does not match the recorded 2"):
        score_domain(record, [torch.zeros(1, 3)])


def test_the_record_round_trips_through_a_weights_only_checkpoint(tmp_path):
    generator = torch.Generator().manual_seed(4)
    record = _fit([torch.randn(30, 6, generator=generator)], INFO)
    calibrate_domain(record, [torch.randn(19, 6, generator=generator)])
    path = tmp_path / "best.pt"
    torch.save({"model_state_dict": {}}, path)
    record_in_checkpoint(path, "applicability_domain", record)
    loaded = load_checkpoint_file(path, map_location="cpu")["applicability_domain"]
    queries = [torch.randn(4, 6, generator=generator)]
    for a, b in zip(score_domain(record, queries), score_domain(loaded, queries), strict=True):
        assert torch.equal(a, b)
    assert loaded["spawn_key"] == [AD_STREAM] and loaded["seed_source"] == "run_info"


def test_the_summary_leaves_out_the_tensors():
    record = _fit([torch.randn(10, 3)], INFO)
    summary = domain_summary(record)
    assert not any(isinstance(v, torch.Tensor) for v in summary.values())
    assert "reference" not in summary and "calibration_scores" not in summary
    assert summary["blocks"] == [
        {"label": "model", "network": "Net", "level": "node", "width": 3, "kept": 3}
    ]


# --- training records the domain -------------------------------------------------------------------
def _chain(k: int) -> torch.Tensor:
    ei = torch.stack([torch.arange(k - 1), torch.arange(1, k)])
    return torch.cat([ei, ei.flip(0)], dim=1)


def _graphs(n: int, seed: int, task: str = "graph_regression") -> list[Data]:
    generator = torch.Generator().manual_seed(seed)
    out = []
    for _ in range(n):
        k = int(torch.randint(3, 7, (1,), generator=generator))
        x = torch.randn(k, 9, generator=generator)
        graph = Data(x=x, edge_index=_chain(k))
        if task == "graph_regression":
            graph.y = x.sum(0, keepdim=True)[:, :2]
        elif task == "node_regression":
            graph.y = x[:, :2] * 2
        elif task == "edge_regression":
            graph.edge_y = torch.randn(graph.edge_index.size(1), 1, generator=generator)
        elif task == "graph_classification":
            graph.y = (x.sum() > 0).long()  # one class index per molecule
        out.append(graph)
    return out


def _model(task: str = "graph_regression", name: str = "GCN", **hyperparameters):
    torch.manual_seed(0)
    out = 2 if task != "edge_regression" else 1
    params = {"hidden_channels": 16, "num_layers": 2, "out_channels": out, **hyperparameters}
    return ModelFactory().create_model(name, params, task, sample_data=_graphs(1, 0, task)[0])


def _trainer(
    tmp_path,
    model,
    task="graph_regression",
    *,
    settings=SETTINGS,
    val=True,
    checkpoint=True,
    run_info=None,
    shuffle_seed=11,
):
    info = {"targets": {"names": ["a", "b"]}, "training_seed": 7} if run_info is None else run_info
    loss = nn.CrossEntropyLoss() if "classification" in task else nn.MSELoss()
    return Trainer(
        model=model,
        train_loader=DataLoader(
            _graphs(40, 1, task),
            batch_size=8,
            shuffle=True,
            generator=torch.Generator().manual_seed(shuffle_seed),
        ),
        val_loader=DataLoader(_graphs(30, 2, task), batch_size=8) if val else None,
        test_loader=DataLoader(_graphs(25, 3, task), batch_size=8),
        loss_fn=loss,
        optimizer=torch.optim.SGD(model.parameters(), lr=1e-3),
        device=torch.device("cpu"),
        callbacks=[ModelCheckpoint(dirpath=tmp_path / "c", verbose=False)] if checkpoint else [],
        model_info=(
            {"task_type": task, "is_classification": True, "num_classes_override": 2}
            if "classification" in task
            else {"task_type": task}
        ),
        max_epochs=2,
        run_info=info,
        calibration_alpha=None,
        applicability_domain=settings,
    )


def _stored(tmp_path):
    return load_checkpoint_file(tmp_path / "c" / "best.pt", map_location="cpu")


@pytest.mark.parametrize("task", ["graph_regression", "node_regression"])
def test_fit_records_the_domain_and_its_test_errors_add_up_to_the_test_pass(tmp_path, task):
    trainer = _trainer(tmp_path, _model(task), task)
    results = trainer.fit()
    record = _stored(tmp_path)["applicability_domain"]
    assert results["applicability_domain"] == domain_summary(record)
    assert record["available"] and record["test_reason"] is None
    assert record["n_reference"] == 30 and record["n_reference_population"] == 40
    assert record["n_calibration"] == 30 and record["flaggable"]
    assert record["training_seed"] == 7 and record["seed_source"] == "run_info"
    assert record["sampling_seed"] == derive_sampling_seed(7)
    inside, outside, every = (
        record["test_in_domain"],
        record["test_out_of_domain"],
        record["test_all"],
    )
    assert inside["n_molecules"] + outside["n_molecules"] == every["n_molecules"] == 25
    assert inside["n_rows"] + outside["n_rows"] == every["n_rows"]
    test = results["test_metrics"]
    for label in ("a", "b"):  # in ∪ out is the test pass, row for row
        assert every["mae"][label] == pytest.approx(test[f"test_mae_{label}"], rel=1e-6)
        assert every["rmse"][label] == pytest.approx(test[f"test_rmse_{label}"], rel=1e-6)
    if inside["n_rows"] and outside["n_rows"]:
        weighted = (
            inside["loss"] * inside["n_rows"] + outside["loss"] * outside["n_rows"]
        ) / every["n_rows"]
        assert weighted == pytest.approx(every["loss"], rel=1e-5)  # MSE is a row mean


@pytest.mark.parametrize("task", ["edge_regression", "graph_classification"])
def test_other_levels_and_kinds_record_their_test_rows(tmp_path, task):
    results = _trainer(tmp_path, _model(task), task).fit()
    record = _stored(tmp_path)["applicability_domain"]
    assert record["available"] and results["applicability_domain"]["test_all"]["n_molecules"] == 25
    every = record["test_all"]
    assert every["loss"] is not None
    assert ("mae" in every) is (task == "edge_regression")
    if task == "edge_regression":
        edges = sum(g.edge_index.size(1) for g in _graphs(25, 3, task))
        assert every["n_rows"] == edges


@pytest.mark.parametrize(
    "strategy, networks",
    [
        ("parallel", ["GCN", "GraphSAGE"]),
        ("sequential", ["GraphSAGE"]),
        ("hierarchical", ["GraphSAGE"]),
    ],
)
def test_an_ensemble_records_one_block_per_network_it_reads(tmp_path, strategy, networks):
    members = [
        {"name": "GCN", "level": 0, "hyperparameters": {"hidden_channels": 16, "num_layers": 2}},
        {
            "name": "GraphSAGE",
            "level": 1,
            "hyperparameters": {"hidden_channels": 8, "num_layers": 2},
        },
    ]
    config = {
        "name": f"E_{strategy}",
        "strategy": strategy,
        "fusion": {"method": "mean"},
        "models": members,
    }
    model = _model(name="ensemble", ensemble_config=config)
    _trainer(tmp_path, model).fit()
    record = _stored(tmp_path)["applicability_domain"]
    assert [b["network"] for b in record["blocks"]] == networks


class _Pooled(nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(9, 2)

    def forward(self, x, edge_index, batch=None):
        return self.lin(global_mean_pool(x, batch))


def test_a_model_without_a_representation_records_why(tmp_path, caplog):
    with caplog.at_level(logging.WARNING):
        results = _trainer(tmp_path, _Pooled()).fit()
    record = _stored(tmp_path)["applicability_domain"]
    assert record["available"] is False and "is neither a network" in record["reason"]
    assert results["applicability_domain"]["reason"] == record["reason"]
    assert "Applicability domain not available" in caplog.text


def test_a_one_layer_network_records_why(tmp_path):
    _trainer(tmp_path, _model(num_layers=1)).fit()
    record = _stored(tmp_path)["applicability_domain"]
    assert record["available"] is False and "declares no representation" in record["reason"]


def test_a_compiled_model_records_through_its_eager_module(tmp_path):
    compiled = torch.compile(_model(), backend="eager")
    _trainer(tmp_path, compiled).fit()
    record = _stored(tmp_path)["applicability_domain"]
    assert record["available"] and record["blocks"][0]["network"] == "GCN"


def test_without_a_validation_split_the_domain_is_not_available(tmp_path):
    trainer = _trainer(tmp_path, _model(), val=False)
    record = trainer._fit_applicability_domain(_saved(tmp_path, trainer), tested=False)
    assert record["available"] is False and "no validation split" in record["reason"]


def _saved(tmp_path, trainer):
    path = tmp_path / "manual.pt"
    torch.save({"model_state_dict": trainer.unwrapped_model.state_dict()}, path)
    return path


def test_without_a_best_checkpoint_nothing_is_recorded(tmp_path, caplog):
    with caplog.at_level(logging.WARNING):
        results = _trainer(tmp_path, _model(), checkpoint=False).fit()
    assert results["applicability_domain"] is None
    assert "Applicability domain not recorded: no best checkpoint" in caplog.text


def test_a_disabled_section_records_nothing(tmp_path):
    settings = ApplicabilityDomainSettings(enabled=False)
    results = _trainer(tmp_path, _model(), settings=settings).fit()
    assert results["applicability_domain"] is None
    assert "applicability_domain" not in _stored(tmp_path)


def test_hpo_trials_and_other_callers_without_settings_record_nothing(tmp_path):
    results = _trainer(tmp_path, _model(), settings=None).fit()
    assert results["applicability_domain"] is None
    assert "applicability_domain" not in _stored(tmp_path)


def test_without_a_tested_checkpoint_the_test_errors_are_null_with_a_reason(tmp_path):
    trainer = _trainer(tmp_path, _model())
    results = trainer.fit(test=False)
    record = _stored(tmp_path)["applicability_domain"]
    assert record["available"] and record["test_all"] is None
    assert "did not evaluate the best checkpoint" in record["test_reason"]
    assert results["test_metrics"] == {}


def test_the_reference_does_not_depend_on_the_training_shuffle(tmp_path):
    trainer = _trainer(tmp_path, _model(), shuffle_seed=11)
    path = _saved(tmp_path, trainer)
    first = trainer._fit_applicability_domain(path, tested=False)
    trainer.train_loader = DataLoader(
        trainer.train_loader.dataset,
        batch_size=5,
        shuffle=True,
        generator=torch.Generator().manual_seed(99),
    )
    second = trainer._fit_applicability_domain(path, tested=False)
    assert torch.equal(first["reference"], second["reference"])
    assert torch.equal(first["calibration_scores"], second["calibration_scores"])


def test_without_a_run_record_the_seed_is_the_default(tmp_path):
    trainer = _trainer(tmp_path, _model(), run_info={})
    record = trainer._fit_applicability_domain(_saved(tmp_path, trainer), tested=False)
    assert record["training_seed"] == 0 and record["seed_source"] == "default"
    assert record["sampling_seed"] == derive_sampling_seed(0)


# --- forward conventions -----------------------------------------------------------------------------
class _Variadic(nn.Module):
    """A wrapper whose signature cannot be introspected: the positional convention runs the
    representation site and then raises ``TypeError``; the batch-object one fits."""

    def __init__(self):
        super().__init__()
        self.inner = nn.Linear(9, 4)
        self.head = nn.Linear(4, 2)

    def forward(self, *args, **kwargs):
        if not args:
            raise TypeError("missing the input")
        data = args[0]
        x = data.x if isinstance(data, Batch | Data) else data
        hidden = self.inner(x)
        if not isinstance(data, Batch | Data):
            raise TypeError("takes the batch object")
        return self.head(global_mean_pool(hidden, data.batch))


def _variadic():
    model = _Variadic()
    attach_capabilities(
        model,
        ModelCapabilities(
            outputs=(OutputSpec("prediction", "graph", "property"),),
            representation=RepresentationSpec("inner", "output", "node"),
        ),
    )
    return model.eval()


def test_a_convention_that_fails_after_the_site_ran_does_not_count(tmp_path):
    model = _variadic()
    trainer = _trainer(tmp_path, model)
    batch = next(iter(DataLoader(_graphs(4, 5), batch_size=4)))
    with recording_representation(model) as recorder, torch.no_grad():
        trainer._forward_pass(batch, model=recorder.model, before_call=recorder.reset)
        (block,) = recorder.take()
        assert block.values.shape == (batch.num_nodes, 4)
        trainer._forward_pass(batch, model=recorder.model)  # without the reset
        with pytest.raises(RepresentationUnavailableError, match="ran 2 times"):
            recorder.take()


def test_a_failing_forward_in_the_domain_pass_is_a_training_error(tmp_path):
    from milia_pipeline.exceptions import TrainingError

    trainer = _trainer(tmp_path, _model())
    path = _saved(tmp_path, trainer)
    with (
        patch.object(trainer, "_forward_pass", side_effect=RuntimeError("boom")),
        pytest.raises(TrainingError, match="Applicability-domain forward failed: boom"),
    ):
        trainer._fit_applicability_domain(path, tested=False)


# --- the command line refuses an invalid section before any dataset is processed ---------------
def test_main_refuses_an_invalid_section_with_exit_1(caplog):
    import main

    config = {"models": {"evaluation": {"applicability_domain": {"k": 0}}}}
    with caplog.at_level(logging.ERROR), pytest.raises(SystemExit) as stopped:
        main._validated_applicability_domain(config, logging.getLogger("test"))
    assert stopped.value.code == 1
    assert "applicability_domain.k" in caplog.text
    assert main._validated_applicability_domain({}, logging.getLogger("test")).k == 10


def test_validate_config_checks_the_section():
    import main

    class _Manager:
        def load_and_merge_config(self, args):
            return {"models": {"evaluation": {"applicability_domain": {"bogus": True}}}}

        def validate_configuration(self, args):
            return True

    with pytest.raises(SystemExit) as stopped:
        main.handle_config_validation(logging.getLogger("test"), None, _Manager())
    assert stopped.value.code == 1


def test_training_mode_refuses_an_invalid_section():
    import main

    config = {"models": {"evaluation": {"applicability_domain": {"alpha": 2}}}}
    with patch.object(main, "_run_standard_training") as run:
        code = main.handle_training_mode(None, logging.getLogger("test"), None, config)
    assert code == 1 and not run.called


def test_training_mode_passes_the_validated_section_on():
    import main

    settings = ApplicabilityDomainSettings(k=4)
    with patch.object(main, "_run_standard_training", return_value=0) as run:
        code = main.handle_training_mode(
            None, logging.getLogger("test"), None, {"models": {}}, applicability_domain=settings
        )
    assert code == 0 and run.call_args.kwargs["applicability_domain"] is settings
