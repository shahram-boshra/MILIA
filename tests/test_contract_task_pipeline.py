"""Every task type through every job that trains, end to end through MILIA's own code.

The task types come from ``TaskDataPreparer.list_supported_tasks()``. Each runs on about 160
molecules with targets a working pipeline can learn (graph: atom count and mean degree; atom:
degree; bond: the degree sum of its atoms), with a copy of the shipped configuration that differs
only in the working root, the seed, the epochs and the job's own settings. Jobs:

- ``standard``: ``main._run_standard_training``; checks: exit 0, training and serving agree on the
  test split (the best checkpoint in the run's own Trainer against ``Predictor.from_checkpoint``),
  every test graph predicted, and the model beats a trivial predictor on the test split
  (regression MAE <= 0.8 x the training-mean MAE; classification accuracy >= majority + 0.10; link
  prediction AUC >= 0.60);
- ``hpo``: ``main._run_hpo_training`` with 2 trials, 2 folds and the final model; same checks
  except learning (a few epochs);
- ``transfer``: ``FineTuner`` on the standard run's best checkpoint, one epoch with the encoder
  frozen; frozen parameters unchanged, the others trained, the fine-tuned checkpoint reloads to
  the same outputs.

Thresholds carry margin and seeds are fixed: PyTorch does not promise identical results across
releases or platforms. Known failures are strict ``xfail`` entries of ``contract_known_failures.json``.
"""

from __future__ import annotations

import argparse
import copy
import functools
import itertools
import logging
import shutil
from pathlib import Path

import contract_baseline as baseline
import pytest
import torch
from torch_geometric.data import Batch, Data

import main
from milia_pipeline.config.config_loader import load_config
from milia_pipeline.models.checkpoint_io import load_checkpoint_file
from milia_pipeline.models.post_training import convert_to_pyg
from milia_pipeline.models.post_training.inference.predictor import Predictor
from milia_pipeline.models.post_training.transfer_learning.fine_tuner import (
    FineTuner,
    FreezeStrategy,
)
from milia_pipeline.models.training.callbacks import ModelCheckpoint
from milia_pipeline.models.training.data_preparation import TaskDataPreparer
from milia_pipeline.models.training.trainer import Trainer

pytestmark = pytest.mark.contract

TASKS = TaskDataPreparer.list_supported_tasks()
JOBS = ("standard", "hpo", "transfer")
STANDARD_EPOCHS, HPO_EPOCHS = 30, 3
_ROOT = Path(__file__).resolve().parents[1]
_SHIPPED_ROOT_LINE = "  working_root_dir: ~/Chem_Data/Milia_PyG_Dataset\n"
_ATOL, _RTOL = 1e-5, 1e-4
_FRAGMENTS = ("C", "CC", "CCC", "C(C)C", "O", "N", "C=O", "c1ccccc1", "C1CC1", "C1CCCC1", "Cl")
_KNOWN = baseline.load()["known_failures"]


def _degrees(graph: Data) -> torch.Tensor:
    return torch.bincount(graph.edge_index[0], minlength=graph.num_nodes).float()


def _truth(task: str, graph: Data) -> torch.Tensor:
    degree = _degrees(graph)
    if task.startswith("graph"):
        return torch.tensor([[float(graph.num_nodes), float(degree.mean())]])
    if task.startswith("node"):
        return degree.unsqueeze(1)
    return (degree[graph.edge_index[0]] + degree[graph.edge_index[1]]).unsqueeze(1)


def _molecules(count: int = 160) -> list[Data]:
    smiles = []
    for a, b, c in itertools.product(_FRAGMENTS, _FRAGMENTS, ("", "O", "N", "C")):
        text = f"{a}C{c}{b}" if a.startswith("c1") else f"{a}{c}{b}"
        if text not in smiles:
            smiles.append(text)
    generator = torch.Generator().manual_seed(0)
    graphs = []
    for text in smiles:
        graph = convert_to_pyg(text, format="smiles")
        if graph is None or graph.edge_index.size(1) == 0:
            continue
        noise = 0.01 * torch.randn(1, 2, generator=generator)
        graph.y = _truth("graph_regression", graph) + noise
        graph.y_property_names = ["n_atoms", "mean_degree"]
        graph.node_y = _truth("node_regression", graph)
        graph.node_y_property_names = ["degree"]
        graph.edge_y = _truth("edge_regression", graph)
        graph.edge_y_property_names = ["degree_sum"]
        graph.z = torch.randint(1, 9, (graph.num_nodes,), generator=generator)
        graph.pos = torch.randn(graph.num_nodes, 3, generator=generator)
        graph.smiles = text
        graphs.append(graph)
        if len(graphs) == count:
            break
    return graphs


def _configuration(run: Path, task: str, epochs: int, hpo: bool) -> dict:
    """The shipped configuration, changed only in the working root, the seed, epochs and HPO, and
    for graph classification the one target it classifies (it refuses two, by design)."""
    shutil.copytree(_ROOT / "configs", run / "configs")
    main_file = run / "configs" / "main.yaml"
    text = main_file.read_text(encoding="utf-8")
    assert text.count(_SHIPPED_ROOT_LINE) == 1
    main_file.write_text(
        text.replace(_SHIPPED_ROOT_LINE, f"  working_root_dir: {run / 'root'}\n"), encoding="utf-8"
    )
    config = load_config(config_path=str(run / "configs"))
    models = config["models"]
    models["training"]["epochs"] = epochs
    models["training"]["seed"] = 0
    if hpo:
        models["hpo"].update({"enabled": True, "n_trials": 2, "cv_folds": 2})
    if task == "graph_classification":
        models["selection"]["target_selection"]["indices"] = [0]
    return config


def _arguments(task: str, epochs: int) -> argparse.Namespace:
    return argparse.Namespace(
        mode=None,
        model_name=None,
        task_type=task,
        epochs=epochs,
        batch_size=None,
        learning_rate=None,
        device="cpu",
    )


class _Errors(logging.Handler):
    """The error records MILIA logs during a job (an exit code alone hides the cause)."""

    def __init__(self):
        super().__init__(level=logging.ERROR)
        self.messages: list[str] = []

    def emit(self, record):
        self.messages.append(record.getMessage().splitlines()[0][:200])


@pytest.fixture
def errors():
    handler = _Errors()
    root = logging.getLogger()
    root.addHandler(handler)
    yield handler
    root.removeHandler(handler)


def _exited(job: str, code: int, errors: _Errors) -> str:
    cause = errors.messages[0] if errors.messages else "no error logged"
    return f"{job} exited {code}: {cause}"


def _same(a, b, what: str) -> None:
    a = a[0] if isinstance(a, tuple) else a
    b = b[0] if isinstance(b, tuple) else b
    if a.shape != b.shape or not torch.allclose(a.float(), b.float(), atol=_ATOL, rtol=_RTOL):
        raise AssertionError(f"{what}: outputs differ ({tuple(a.shape)} vs {tuple(b.shape)})")


class _Captured:
    def __init__(self):
        self.trainers: list[Trainer] = []


@pytest.fixture
def captured(monkeypatch):
    """Every Trainer the job fits, in order (the last is the model the run keeps)."""
    seen = _Captured()
    original = Trainer.fit

    def fit(self, *args, **kwargs):
        seen.trainers.append(self)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Trainer, "fit", fit)
    return seen


def _serve_check(trainer: Trainer, run: Path) -> Predictor:
    """The best checkpoint in the run's own Trainer equals ``Predictor``'s on the test split."""
    best = Path(trainer.best_checkpoint_path)
    predictor = Predictor.from_checkpoint(best, working_root_dir=run, device=torch.device("cpu"))
    checkpoint = load_checkpoint_file(best)
    model = trainer.model
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    batch = Batch.from_data_list(list(trainer.test_loader.dataset))
    with torch.no_grad():
        _same(trainer._forward_pass(batch), predictor._forward(batch), "Trainer and Predictor")
    return predictor


def _learning(task: str, trainer: Trainer, predictor: Predictor) -> None:
    test = list(trainer.test_loader.dataset)
    train = list(trainer.train_loader.dataset)
    if task.endswith("regression"):
        truth = torch.cat([_truth(task, g) for g in test])
        predicted = torch.cat(
            [torch.as_tensor(predictor.predict(g)).reshape(_truth(task, g).shape) for g in test]
        ).float()
        mean = torch.cat([_truth(task, g) for g in train]).mean(0)
        error = (predicted - truth).abs().mean(0)
        trivial = (mean - truth).abs().mean(0)
        assert bool((error <= 0.8 * trivial).all()), f"MAE {error.tolist()} vs {trivial.tolist()}"
    elif task.endswith("classification"):
        # predict returns a class: the target's value for integer-valued targets (one class per
        # value, recorded in classes.values), the class index for discretized ones
        classes = predictor.classes or {}
        values = torch.tensor(classes["values"]) if classes.get("kind") == "integer" else None

        def labels(g):
            index = (g.edge_y if task.startswith("edge") else g.y).reshape(-1).long()
            return values[index] if values is not None else index

        predicted = torch.cat([torch.as_tensor(predictor.predict(g)).reshape(-1) for g in test])
        truth = torch.cat([labels(g) for g in test])
        assert predicted.numel() == truth.numel(), "one prediction per labelled row"
        majority = torch.cat([labels(g) for g in train]).mode().values
        accuracy = float((predicted.long() == truth).float().mean())
        floor = float((truth == majority).float().mean()) + 0.10
        assert accuracy >= floor, f"accuracy {accuracy:.3f} < majority + 0.10 = {floor:.3f}"
    else:
        from sklearn.metrics import roc_auc_score

        labels, scores = [], []
        for g in test:
            # Ranked by the probability of a bond (predict_proba; predict gives the 0/1 label)
            predicted = torch.as_tensor(predictor.predict_proba(g))[:, 1].reshape(-1)
            assert predicted.numel() == g.edge_label.numel(), "one score per candidate link"
            labels += g.edge_label.reshape(-1).tolist()
            scores += predicted.tolist()
        auc = roc_auc_score(labels, scores)
        assert auc >= 0.60, f"AUC {auc:.3f} < 0.60"


@functools.cache
def _molecule_set() -> tuple[Data, ...]:
    return tuple(_molecules())


def _data() -> list[Data]:
    return [copy.copy(g) for g in _molecule_set()]


def _standard(task: str, run: Path, captured: _Captured, errors: _Errors) -> tuple[Trainer, Path]:
    config = _configuration(run, task, STANDARD_EPOCHS, hpo=False)
    code = main._run_standard_training(
        _arguments(task, STANDARD_EPOCHS), logging.getLogger("contract"), _data(), config
    )
    assert code == 0, _exited("standard training", code, errors)
    return captured.trainers[-1], run


def _run_job(task: str, job: str, run: Path, captured: _Captured, errors: _Errors) -> None:
    if job == "standard":
        trainer, _ = _standard(task, run, captured, errors)
        predictor = _serve_check(trainer, run)
        _learning(task, trainer, predictor)
        return
    if job == "hpo":
        config = _configuration(run, task, HPO_EPOCHS, hpo=True)
        code = main._run_hpo_training(
            _arguments(task, HPO_EPOCHS), logging.getLogger("contract"), _data(), config
        )
        assert code == 0, _exited("HPO", code, errors)
        assert len(captured.trainers) >= 2, "trials and the final model each train"
        _serve_check(captured.trainers[-1], run)
        return
    trainer, _ = _standard(task, run, captured, errors)  # MILIA reads ./configs (the run dir)
    tuner = FineTuner.from_checkpoint(
        trainer.best_checkpoint_path, working_root_dir=run, device=torch.device("cpu")
    )
    model = tuner.prepare_for_finetuning(freeze_strategy=FreezeStrategy.ENCODER)
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    frozen = {n for n, p in model.named_parameters() if not p.requires_grad}
    trainable = [p for p in model.parameters() if p.requires_grad]
    assert frozen and trainable, "the encoder is frozen and the rest trains"
    tuned = Trainer(
        model=model,
        train_loader=trainer.train_loader,
        val_loader=trainer.val_loader,
        loss_fn=trainer.loss_fn,
        optimizer=torch.optim.Adam(trainable, lr=0.01),
        device=torch.device("cpu"),
        max_epochs=1,
        checkpoint_dir=run / "tuned",
        model_info=dict(trainer.model_info),
    )
    tuned.fit()
    after = dict(model.named_parameters())
    assert all(torch.equal(before[n], after[n].detach()) for n in frozen), "frozen changed"
    assert any(not torch.equal(before[n], p.detach()) for n, p in after.items() if n not in frozen)
    path = run / "tuned" / "best.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    ModelCheckpoint(dirpath=path.parent, verbose=False)._save_checkpoint(
        tuned, path, 0, None, is_best=True
    )
    reloaded = Predictor.from_checkpoint(path, working_root_dir=run, device=torch.device("cpu"))
    batch = Batch.from_data_list(list(trainer.test_loader.dataset))
    model.eval()
    with torch.no_grad():
        _same(tuned._forward_pass(batch), reloaded._forward(batch), "fine-tuned and reloaded")


@pytest.mark.parametrize(
    ("task", "job"),
    [
        pytest.param(
            task,
            job,
            id=f"task/{task}/{job}",
            marks=baseline.marks(f"task/{task}/{job}", _KNOWN),
        )
        for task in TASKS
        for job in JOBS
    ],
)
def test_task_pipeline(tmp_path, monkeypatch, captured, errors, task, job):
    monkeypatch.chdir(tmp_path)
    case_id = f"task/{task}/{job}"
    try:
        _run_job(task, job, tmp_path, captured, errors)
    except ImportError as error:  # an optional extra this environment lacks
        baseline.record(case_id, None, skipped=str(error))
        pytest.skip(f"needs an optional dependency absent here: {error}")
    except Exception as error:
        baseline.record(case_id, error)
        raise
    baseline.record(case_id, None)


def test_every_known_task_failure_names_a_run_and_the_change_that_removes_it():
    ids = {f"task/{task}/{job}" for task in TASKS for job in JOBS}
    entries = {k: v for k, v in _KNOWN.items() if k.startswith("task/")}
    assert not sorted(set(entries) - ids), "entries for runs that no longer exist"
    assert all(v["owner"] in baseline.OWNERS for v in entries.values())
