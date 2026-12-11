"""The applicability domain in every output: Predictor, --predict files, package, reference outputs,
serving and the MLflow model (milia_pipeline.models.post_training.inference.predictor,
deployment/package.py, reference_outputs.py, deployment/serving.py, deployment/mlflow_pyfunc.py)."""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
import torch
from checkpoint_records import IDENTIFIER_DATA_INFO
from pydantic import ValidationError
from torch import nn
from torch_geometric.data import Batch, Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import global_mean_pool

from milia_pipeline.exceptions import DeploymentError
from milia_pipeline.models.capabilities import (
    ModelCapabilities,
    OutputSpec,
    RepresentationSpec,
    attach_capabilities,
)
from milia_pipeline.models.checkpoint_io import load_checkpoint_file, record_in_checkpoint
from milia_pipeline.models.deployment.package import (
    PACKAGE_CHECKPOINT,
    PACKAGE_FORMAT,
    PACKAGE_MANIFEST,
    model_card,
    package_checkpoint,
)
from milia_pipeline.models.deployment.serving import PackagedPredictor
from milia_pipeline.models.factory.model_factory import ModelFactory
from milia_pipeline.models.post_training import convert_to_pyg
from milia_pipeline.models.post_training.applicability_domain import (
    NOT_FINITE,
    NOT_RECORDED,
    OUTSIDE_DOMAIN_NOTE,
    ApplicabilityDomainSettings,
    DomainResult,
    assess_domain,
    calibrate_domain,
    derive_sampling_seed,
    fit_domain,
    score_domain,
    unavailable_record,
)
from milia_pipeline.models.post_training.checkpoint.checkpoint_manager import CheckpointManager
from milia_pipeline.models.post_training.inference.predictor import (
    DOMAIN_COLUMNS,
    Predictor,
    write_domain_sidecar,
)
from milia_pipeline.models.reference_outputs import (
    REFERENCE_OUTPUTS_KEY,
    check_reference_outputs,
    record_reference_outputs,
)
from milia_pipeline.models.representation import recording_representation, representation_sites
from milia_pipeline.models.training.callbacks import ModelCheckpoint
from milia_pipeline.models.training.run_info import library_versions
from milia_pipeline.models.training.trainer import Trainer

SETTINGS = ApplicabilityDomainSettings(k=3, alpha=0.2, max_reference=30)
SMILES = [
    "C", "CC", "CCC", "CCO", "CCN", "CO", "CN", "C=O", "CC=O", "CCCC", "CCCO", "CC(C)C",
    "C1CC1", "C1CCC1", "c1ccccc1", "CCOC", "OCCO", "NCCN", "CC#N", "C#C", "CCCCC", "CCCN",
    "COC", "CC(=O)O", "CC(N)C", "c1ccncc1", "OC=O", "CCS", "CSC", "C1CCCC1",
]  # fmt: skip
EXAMPLE = ["CCO", "c1ccccc1"]


# --- synthetic graphs, trained by the Trainer ----------------------------------------------------
def _graphs(n: int, seed: int, task: str = "graph_regression") -> list[Data]:
    generator = torch.Generator().manual_seed(seed)
    out = []
    for _ in range(n):
        k = int(torch.randint(3, 7, (1,), generator=generator))
        x = torch.randn(k, 9, generator=generator)
        chain = torch.stack([torch.arange(k - 1), torch.arange(1, k)])
        graph = Data(x=x, edge_index=torch.cat([chain, chain.flip(0)], dim=1))
        if task == "graph_regression":
            graph.y = x.sum(0, keepdim=True)[:, :2]
        elif task == "node_regression":
            graph.y = x[:, :2] * 2
        else:  # edge_regression
            graph.edge_y = torch.randn(graph.edge_index.size(1), 1, generator=generator)
        out.append(graph)
    return out


def _model(task: str, name: str = "GCN", **extra):
    torch.manual_seed(0)
    out = 1 if task == "edge_regression" else 2
    params = {"hidden_channels": 16, "num_layers": 2, "out_channels": out, **extra}
    return ModelFactory().create_model(name, params, task, sample_data=_graphs(1, 0, task)[0])


def _ensemble(task: str = "graph_regression", strategy: str = "parallel"):
    members = [
        {"name": "GCN", "level": 0, "hyperparameters": {"hidden_channels": 16, "num_layers": 2}},
        {
            "name": "GraphSAGE",
            "level": 0 if strategy == "parallel" else 1,
            "hyperparameters": {"hidden_channels": 8, "num_layers": 2},
        },
    ]
    config = {"name": "E", "strategy": strategy, "fusion": {"method": "mean"}, "models": members}
    return _model(task, name="ensemble", ensemble_config=config)


def _trained(tmp_path, model, task="graph_regression"):
    """Train two epochs with the domain recorded; the model holds the best checkpoint's weights."""
    trainer = Trainer(
        model=model,
        train_loader=DataLoader(_graphs(40, 1, task), batch_size=8, shuffle=True),
        val_loader=DataLoader(_graphs(30, 2, task), batch_size=8),
        test_loader=DataLoader(_graphs(25, 3, task), batch_size=8),
        loss_fn=nn.MSELoss(),
        optimizer=torch.optim.SGD(model.parameters(), lr=1e-3),
        device=torch.device("cpu"),
        callbacks=[ModelCheckpoint(dirpath=tmp_path / "c", verbose=False)],
        model_info={"task_type": task},
        max_epochs=2,
        run_info={
            "training_seed": 7,
            "targets": {"names": ["a", "b"][: 1 if "edge" in task else 2]},
        },
        calibration_alpha=None,
        applicability_domain=SETTINGS,
    )
    trainer.fit()
    state = load_checkpoint_file(tmp_path / "c" / "best.pt", map_location="cpu")
    trainer.unwrapped_model.load_state_dict(state["model_state_dict"])
    trainer.model.eval()
    return trainer, state["applicability_domain"]


def _predictor(tmp_path, model, task, record, **kwargs):
    return Predictor(
        model=model,
        working_root_dir=tmp_path,
        device=torch.device("cpu"),
        task_type=task,
        applicability_domain=record,
        **kwargs,
    )


@pytest.mark.parametrize(
    "task, kind",
    [
        ("graph_regression", "single"),
        ("node_regression", "single"),
        ("edge_regression", "single"),
        ("graph_regression", "parallel"),
        ("node_regression", "parallel"),
        ("graph_regression", "sequential"),
        ("graph_regression", "hierarchical"),
    ],
)
def test_the_predictor_scores_as_the_training_run_did(tmp_path, task, kind):
    model = _model(task) if kind == "single" else _ensemble(task, kind)
    trainer, record = _trained(tmp_path, model, task)
    assert record["available"]
    test = _graphs(25, 3, task)
    with recording_representation(trainer.model) as recorder:
        blocks, _, _ = trainer._domain_pass(DataLoader(test, batch_size=8), recorder, "test")
    expected = score_domain(record, blocks)
    predictor = _predictor(tmp_path, trainer.model, task, record)
    if task == "edge_regression":
        _, domain = predictor.predict_edges(test, batch_size=8, domain=True)
    else:
        _, domain = predictor.predict_batch(test, batch_size=8, domain=True)
    assert domain.available and len(domain.scores) == 25
    torch.testing.assert_close(
        torch.tensor(domain.scores, dtype=torch.float64), expected.scores, rtol=1e-4, atol=1e-5
    )
    assert domain.in_domain == expected.in_domain.tolist()
    assert domain.k == record["k_eff"] and domain.n_calibration == record["n_calibration"]


def test_every_prediction_method_reports_the_same_domain(tmp_path):
    trainer, record = _trained(tmp_path, _model("graph_regression"), "graph_regression")
    calibration = {
        "method": "split_conformal_absolute",
        "alpha": 0.1,
        "n": 30,
        "quantiles": [1.0, 2.0],
    }
    predictor = _predictor(
        tmp_path, trainer.model, "graph_regression", record, calibration=calibration
    )
    test = _graphs(10, 4)
    _, batch = predictor.predict_batch(test, batch_size=3, domain=True)
    intervals = predictor.predict_with_intervals(test, batch_size=4, domain=True)
    _, outputs = predictor.model_outputs(test, batch_size=5, domain=True)
    assert batch.scores == pytest.approx(intervals["domain"].scores, rel=1e-6)
    assert batch.scores == pytest.approx(outputs.scores, rel=1e-6)
    # without domain=True the methods return what they always did
    assert predictor.predict_batch(test).shape == (10, 2)
    assert "domain" not in predictor.predict_with_intervals(test)


def test_a_compiled_model_is_scored_through_its_eager_module(tmp_path):
    trainer, record = _trained(tmp_path, _model("graph_regression"), "graph_regression")
    test = _graphs(10, 4)
    eager = _predictor(tmp_path, trainer.model, "graph_regression", record)
    compiled = _predictor(
        tmp_path, torch.compile(trainer.model, backend="eager"), "graph_regression", record
    )
    _, a = eager.predict_batch(test, domain=True)
    _, b = compiled.predict_batch(test, domain=True)
    assert b.available and a.scores == pytest.approx(b.scores, rel=1e-6)


# --- unavailable cases ---------------------------------------------------------------------------
def test_not_recorded_and_not_available_carry_their_reasons(tmp_path):
    model = _model("graph_regression")
    test = _graphs(5, 4)
    _, none = _predictor(tmp_path, model, "graph_regression", None).predict_batch(test, domain=True)
    assert not none.available and none.reason == NOT_RECORDED and none.scores is None
    record = unavailable_record("block X has no varying dimension", SETTINGS)
    _, off = _predictor(tmp_path, model, "graph_regression", record).predict_batch(
        test, domain=True
    )
    assert not off.available
    assert off.reason == "not available: block X has no varying dimension"


def test_a_record_that_cannot_flag_says_so(tmp_path):
    trainer, record = _trained(tmp_path, _model("graph_regression"), "graph_regression")
    record = copy.deepcopy(record)
    record["calibration_scores"] = record["calibration_scores"][:3]
    record["n_calibration"], record["flaggable"] = 3, False
    _, domain = _predictor(tmp_path, trainer.model, "graph_regression", record).predict_batch(
        _graphs(5, 4), domain=True
    )
    assert domain.available and domain.flaggable is False
    assert domain.reason == "cannot flag at alpha = 0.2 with 3 calibration molecules"
    assert all(domain.in_domain)


def test_a_model_whose_site_is_missing_still_predicts(tmp_path):
    trainer, record = _trained(tmp_path, _model("graph_regression"), "graph_regression")
    other = _model("graph_regression", num_layers=1)  # declares no representation
    predictions, domain = _predictor(tmp_path, other, "graph_regression", record).predict_batch(
        _graphs(5, 4), domain=True
    )
    assert predictions.shape == (5, 2)
    assert not domain.available and domain.reason.startswith("not available: ")


def test_a_non_finite_molecule_is_not_scored_and_the_others_are(tmp_path):
    trainer, record = _trained(tmp_path, _model("graph_regression"), "graph_regression")
    test = _graphs(6, 4)
    test[2].x[0, 0] = float("nan")
    predictions, domain = _predictor(
        tmp_path, trainer.model, "graph_regression", record
    ).predict_batch(test, batch_size=3, domain=True)
    assert predictions.shape == (6, 2)
    assert domain.available
    assert domain.scores[2] is None and domain.p_values[2] is None and domain.in_domain[2] is None
    assert domain.reasons[2] == NOT_FINITE
    assert all(domain.scores[i] is not None for i in (0, 1, 3, 4, 5))
    assert domain.reasons.count(None) == 5


def test_non_finite_reference_or_calibration_makes_the_domain_unavailable():
    info = [{"label": "model", "network": "Net", "level": "node"}]
    reference = torch.randn(20, 3)
    reference[4, 1] = float("inf")
    record = fit_domain(
        [reference],
        info,
        SETTINGS,
        training_seed=0,
        seed_source="default",
        sampling_seed=derive_sampling_seed(0),
        n_reference_population=20,
    )
    assert not record["available"] and "non-finite" in record["reason"]
    record = fit_domain(
        [torch.randn(20, 3)],
        info,
        SETTINGS,
        training_seed=0,
        seed_source="default",
        sampling_seed=derive_sampling_seed(0),
        n_reference_population=20,
    )
    calibration = torch.randn(10, 3)
    calibration[0, 0] = float("nan")
    calibrate_domain(record, [calibration])
    assert not record["available"] and "1 of 10 validation molecules" in record["reason"]
    assert record["reference"] is None and not assess_domain(record).available


def test_the_result_rejects_an_unknown_field():
    with pytest.raises(ValidationError):
        DomainResult(available=False, reason="x", extra_field=1)


# --- the calling convention that fails after the site ran ---------------------------------------
class _Picky(nn.Module):
    """Runs its representation site, then refuses the keyword convention with ``TypeError``; the
    fallback convention (without ``batch_size``) fits."""

    def __init__(self):
        super().__init__()
        self.inner = nn.Linear(9, 4)
        self.head = nn.Linear(4, 2)

    def forward(self, x, edge_index, batch=None, **kwargs):
        hidden = self.inner(x)
        if "batch_size" in kwargs:
            raise TypeError("unexpected batch_size")
        return self.head(global_mean_pool(hidden, batch))


def test_a_convention_that_fails_after_the_site_ran_leaves_nothing_behind(tmp_path):
    model = _Picky().eval()
    attach_capabilities(
        model,
        ModelCapabilities(
            outputs=(OutputSpec("prediction", "graph", "property"),),
            representation=RepresentationSpec("inner", "output", "node"),
        ),
    )
    batch = Batch.from_data_list(_graphs(4, 5))
    predictor = _predictor(tmp_path, model, "graph_regression", None)
    run = predictor._run(batch, representation=True)
    assert run.unavailable is None and run.output.shape == (4, 2)
    assert len(run.blocks) == 1 and run.blocks[0].shape == (4, 4)


# --- concurrency ---------------------------------------------------------------------------------
def test_concurrent_calls_each_get_their_own_domain(tmp_path):
    trainer, record = _trained(tmp_path, _model("graph_regression"), "graph_regression")
    predictor = _predictor(tmp_path, trainer.model, "graph_regression", record)
    sets = [_graphs(5, seed) for seed in range(10, 18)]
    alone = [predictor.predict_batch(graphs, domain=True)[1].scores for graphs in sets]
    with ThreadPoolExecutor(max_workers=8) as pool:
        together = list(pool.map(lambda g: predictor.predict_batch(g, domain=True)[1].scores, sets))
    for a, b in zip(alone, together, strict=True):
        assert a == pytest.approx(b, rel=1e-6)


def _readout_ensemble():
    """A ParallelEnsemble that fuses its members' per-molecule outputs (member spread recorded)."""
    from milia_pipeline.models.builders.model_composer import ParallelEnsemble

    class _Member(nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = nn.Linear(9, 2)

        def forward(self, x, edge_index=None, batch=None, **kwargs):
            return self.lin(x)

    torch.manual_seed(0)
    return ParallelEnsemble(
        models=[_Member(), _Member(), _Member()],
        weights=[1 / 3] * 3,
        fusion="mean",
        task_type="graph_regression",
    ).eval()


def test_concurrent_intervals_each_get_their_own_member_spread(tmp_path):
    calibration = {
        "method": "split_conformal_absolute",
        "alpha": 0.1,
        "n": 30,
        "quantiles": [1.0, 2.0],
    }
    predictor = _predictor(
        tmp_path, _readout_ensemble(), "graph_regression", None, calibration=calibration
    )
    sets = [_graphs(4, seed) for seed in range(20, 28)]
    alone = [predictor.predict_with_intervals(graphs)["std"] for graphs in sets]
    barrier = threading.Barrier(8)

    def run(graphs):
        barrier.wait()
        return predictor.predict_with_intervals(graphs)["std"]

    with ThreadPoolExecutor(max_workers=8) as pool:
        together = list(pool.map(run, sets))
    for a, b in zip(alone, together, strict=True):
        np.testing.assert_allclose(a, b, rtol=1e-6)


# --- prediction files ----------------------------------------------------------------------------
def _domain(n: int, flagged: int | None = None) -> DomainResult:
    scores = [0.1 * (i + 1) for i in range(n)]
    in_domain = [i != flagged for i in range(n)]
    return DomainResult(
        available=True,
        method="latent_knn",
        k=3,
        alpha=0.2,
        flaggable=True,
        n_calibration=20,
        scores=scores,
        p_values=[0.5] * n,
        in_domain=in_domain,
        reasons=[None] * n,
    )


def test_csv_rows_repeat_their_molecules_domain(tmp_path):
    predictor = _predictor(tmp_path, _model("node_regression"), "node_regression", None)
    atoms = [[6, 8], [6, 6, 7]]
    path = predictor.save_predictions(
        np.zeros((5, 2)),
        tmp_path / "p.csv",
        format="csv",
        molecule_atoms=atoms,
        domain=_domain(2, flagged=1),
    )
    import pandas as pd

    frame = pd.read_csv(path)
    assert list(frame.columns[-3:]) == list(DOMAIN_COLUMNS)
    assert frame["ad_score"].tolist() == [0.1, 0.1, 0.2, 0.2, 0.2]
    assert frame["in_domain"].tolist() == [True, True, False, False, False]
    unscored = _domain(2)
    unscored.scores[0], unscored.p_values[0], unscored.in_domain[0] = None, None, None
    unscored.reasons[0] = NOT_FINITE
    predictor.save_predictions(
        np.zeros((5, 2)), tmp_path / "q.csv", format="csv", molecule_atoms=atoms, domain=unscored
    )
    assert pd.read_csv(tmp_path / "q.csv")["ad_score"].isna().tolist()[:2] == [True, True]


def test_json_has_the_domain_and_names_the_intervals_outside_it(tmp_path):
    predictor = _predictor(tmp_path, _model("graph_regression"), "graph_regression", None)
    intervals = {
        "mean": np.zeros((3, 2)),
        "lower": np.zeros((3, 2)),
        "upper": np.ones((3, 2)),
        "alpha": 0.1,
        "method": "split_conformal_absolute",
    }
    path = predictor.save_predictions(
        np.zeros((3, 2)),
        tmp_path / "p.json",
        format="json",
        intervals=intervals,
        domain=_domain(3, flagged=2),
    )
    data = json.loads(path.read_text())
    assert data["domain"]["in_domain"] == [True, True, False]
    assert data["intervals"]["outside_domain"] == [2]
    assert data["intervals"]["outside_domain_note"] == OUTSIDE_DOMAIN_NOTE


@pytest.mark.parametrize("fmt", ["npy", "pt"])
def test_npy_and_pt_get_a_sidecar_bound_to_their_bytes(tmp_path, fmt):
    predictor = _predictor(tmp_path, _model("graph_regression"), "graph_regression", None)
    path = predictor.save_predictions(
        np.zeros((3, 2)), tmp_path / f"p.{fmt}", format=fmt, domain=_domain(3)
    )
    sidecar = json.loads((tmp_path / f"p.{fmt}.domain.json").read_text())
    assert sidecar["output_file"] == f"p.{fmt}"
    assert sidecar["output_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert DomainResult(**sidecar["domain"]) == _domain(3)
    # not recorded is still written, with its reason
    write_domain_sidecar(path, assess_domain(None))
    assert json.loads((tmp_path / f"p.{fmt}.domain.json").read_text())["domain"]["reason"] == (
        NOT_RECORDED
    )


def test_a_domain_column_name_is_reserved():
    assert set(DOMAIN_COLUMNS) <= set(Predictor.RESERVED_COLUMNS)


# --- package, reference outputs, serving, MLflow (identifier model) ------------------------------
def _identifier_checkpoint(root):
    torch.manual_seed(0)
    in_channels = convert_to_pyg("CCO", format="smiles").x.shape[1]
    model, info = ModelFactory().create_model_with_info(
        name="GCN",
        hyperparameters={
            "in_channels": in_channels,
            "hidden_channels": 8,
            "out_channels": 2,
            "num_layers": 2,
        },
        task_type="graph_regression",
    )
    return CheckpointManager(working_root_dir=root).save(
        root / "checkpoints" / "best.pt",
        model,
        epoch=1,
        hyper_parameters={
            "model_name": "GCN",
            "task_type": "graph_regression",
            "hyperparameters": info["hyperparameters_values"],
            "model_info": info,
        },
        run_info={
            "run_info_version": 1,
            "targets": {"names": ["Etot", "gap"], "count": 2},
            "versions": library_versions(),
            "input_example": EXAMPLE,
        },
        data_info=IDENTIFIER_DATA_INFO,
    )


def _fit_record(path, settings=SETTINGS):
    """A domain record of the checkpoint's model, fitted on SMILES molecules through Predictor."""
    predictor = Predictor.from_checkpoint(
        path, working_root_dir=path.parent, device=torch.device("cpu")
    )
    graphs = predictor.prepare_inputs(
        [
            convert_to_pyg(
                s, format="smiles", structural_features_config=predictor.structural_features_config
            )
            for s in SMILES
        ]
    )

    def blocks(part):
        columns = None
        for batch in DataLoader(part, batch_size=8):
            run = predictor._run(batch, representation=True)
            columns = columns or [[] for _ in run.blocks]
            for column, values in zip(columns, run.blocks, strict=True):
                column.append(values)
        return [torch.cat(column) for column in columns]

    info = [
        {"label": site.label, "network": type(site.network).__name__, "level": site.spec.level}
        for site in representation_sites(predictor.model)
    ]
    record = fit_domain(
        blocks(graphs[:20]),
        info,
        settings,
        training_seed=1,
        seed_source="run_info",
        sampling_seed=derive_sampling_seed(1),
        n_reference_population=20,
    )
    calibrate_domain(record, blocks(graphs[20:]))
    return record


@pytest.fixture
def domain_checkpoint(tmp_path):
    path = _identifier_checkpoint(tmp_path)
    record_in_checkpoint(path, "applicability_domain", _fit_record(path))
    assert record_reference_outputs(path, path.parent)
    return path


def test_reference_outputs_record_and_check_the_domain_scores(domain_checkpoint):
    record = load_checkpoint_file(domain_checkpoint, map_location="cpu")[REFERENCE_OUTPUTS_KEY]
    assert record["format"] == 2
    assert len(record["identifier"]["domain_scores"]) == len(EXAMPLE)
    check_reference_outputs(domain_checkpoint, domain_checkpoint.parent, label="Checkpoint")


def test_a_changed_domain_score_fails_the_check(domain_checkpoint):
    from milia_pipeline.exceptions import ReferenceOutputsError

    state = load_checkpoint_file(domain_checkpoint, map_location="cpu")
    state[REFERENCE_OUTPUTS_KEY]["identifier"]["domain_scores"][0] += 1.0
    torch.save(state, domain_checkpoint)
    with pytest.raises(ReferenceOutputsError, match="identifier examples"):
        check_reference_outputs(domain_checkpoint, domain_checkpoint.parent, label="Checkpoint")


def test_a_format_1_record_with_a_domain_warns_that_its_scores_are_unverified(
    domain_checkpoint, caplog
):
    state = load_checkpoint_file(domain_checkpoint, map_location="cpu")
    reference = state[REFERENCE_OUTPUTS_KEY]
    reference["format"] = 1
    del reference["identifier"]["domain_scores"]
    torch.save(state, domain_checkpoint)
    with caplog.at_level(logging.WARNING):
        check_reference_outputs(domain_checkpoint, domain_checkpoint.parent, label="Checkpoint")
    assert "domain scores are not verified" in caplog.text


def test_the_package_carries_the_record_and_the_card_describes_it(domain_checkpoint, tmp_path):
    package = package_checkpoint(domain_checkpoint, tmp_path / "package")
    manifest = json.loads((package / PACKAGE_MANIFEST).read_text())
    assert manifest["format"] == PACKAGE_FORMAT == "milia-deployment/5"
    summary = manifest["applicability_domain"]
    assert summary["available"] and "reference" not in summary
    inside = load_checkpoint_file(package / PACKAGE_CHECKPOINT, map_location="cpu")
    assert inside["applicability_domain"]["reference"].shape[0] == 20
    card = (package / "MODEL_CARD.md").read_text()
    assert "## Applicability domain" in card and "20 of 20 training molecules" in card
    assert "does not assess" not in card
    from milia_pipeline.models.deployment.deploy import manifest_summary

    assert manifest_summary(manifest)[3] == (
        "Applicability domain: latent_knn, k 3, alpha 0.2, 20 reference and 10 calibration "
        "molecules"
    )


def test_a_checkpoint_without_a_domain_packages_as_not_recorded(tmp_path):
    path = _identifier_checkpoint(tmp_path)
    package = package_checkpoint(path, tmp_path / "package")
    manifest = json.loads((package / PACKAGE_MANIFEST).read_text())
    assert manifest["applicability_domain"] is None
    assert "Not recorded (trained before MILIA" in model_card(manifest)
    served = PackagedPredictor.from_package(package).predict_served(["CCO"])
    assert served.domain == assess_domain(None)


def test_serving_reports_the_domain_beside_the_predictions(domain_checkpoint, tmp_path):
    package = package_checkpoint(domain_checkpoint, tmp_path / "package")
    served = PackagedPredictor.from_package(package).predict_served(["CCO", "CCCCCCCCCC"])
    assert served.domain.available and len(served.domain.scores) == 2
    assert served.rows == PackagedPredictor.from_package(package).predict_instances(
        ["CCO", "CCCCCCCCCC"]
    )


def test_concurrent_requests_get_their_own_domain(domain_checkpoint, tmp_path):
    uvicorn = pytest.importorskip("uvicorn", reason="the `serve` extra is not installed")
    import time

    import requests

    from milia_pipeline.models.deployment.serving import create_app

    package = package_checkpoint(domain_checkpoint, tmp_path / "package")
    server = uvicorn.Server(
        uvicorn.Config(create_app(package), host="127.0.0.1", port=0, log_level="warning")
    )
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 60
    while not server.started:
        assert thread.is_alive() and time.monotonic() < deadline, "server did not start"
        time.sleep(0.05)
    url = f"http://127.0.0.1:{server.servers[0].sockets[0].getsockname()[1]}/predict"

    def post(instances):
        response = requests.post(url, json={"instances": instances}, timeout=60)
        response.raise_for_status()
        return response.json()

    try:
        bodies = [[s] for s in SMILES[:8]]
        alone = [post(body) for body in bodies]
        with ThreadPoolExecutor(max_workers=8) as pool:
            together = list(pool.map(post, bodies))
    finally:
        server.should_exit = True
        thread.join(timeout=10)
    for a, b in zip(alone, together, strict=True):
        assert a["domain"]["available"] and a["domain"] == b["domain"]
    assert set(alone[0]["domain"]) == set(DomainResult.model_fields)


def test_the_mlflow_model_adds_optional_domain_columns(domain_checkpoint, tmp_path):
    pytest.importorskip("mlflow")
    from mlflow.types import DataType

    from milia_pipeline.models.deployment.mlflow_pyfunc import (
        output_columns,
        predictions_frame,
        pyfunc_signature,
    )

    package = package_checkpoint(domain_checkpoint, tmp_path / "package")
    packaged = PackagedPredictor.from_package(package)
    outputs = {spec.name: spec for spec in pyfunc_signature(packaged.manifest).outputs.inputs}
    assert outputs["ad_score"].type == DataType.double and not outputs["ad_score"].required
    assert outputs["in_domain"].type == DataType.boolean and not outputs["in_domain"].required
    served = packaged.predict_served(["CCO", "CC"])
    frame = predictions_frame(
        packaged.manifest, served.rows, served.intervals, served.atomic_numbers, None, served.domain
    )
    assert frame["ad_score"].tolist() == served.domain.scores
    unavailable = predictions_frame(
        packaged.manifest, served.rows, None, None, None, assess_domain(None)
    )
    assert unavailable["in_domain"].tolist() == [None, None]
    manifest = dict(packaged.manifest, applicability_domain=None)
    assert "ad_score" not in {s.name for s in pyfunc_signature(manifest).outputs.inputs}
    names = dict(manifest["signature"]["outputs"], names=["ad_score", "gap"])
    assert output_columns(dict(manifest, signature=dict(manifest["signature"], outputs=names))) == [
        "output_0",
        "output_1",
    ]


def test_an_older_package_format_reads_as_not_recorded(domain_checkpoint, tmp_path):
    path = _identifier_checkpoint(tmp_path / "old")
    package = package_checkpoint(path, tmp_path / "package")
    manifest_path = package / PACKAGE_MANIFEST
    manifest = json.loads(manifest_path.read_text())
    manifest["format"] = "milia-deployment/4"
    del manifest["applicability_domain"]
    manifest_path.write_text(json.dumps(manifest))
    served = PackagedPredictor.from_package(package).predict_served(["CCO"])
    assert served.domain.reason == NOT_RECORDED
    manifest["format"] = "milia-deployment/9"
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(DeploymentError, match="milia-deployment/9"):
        PackagedPredictor.from_package(package)
