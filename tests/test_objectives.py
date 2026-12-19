"""Training objectives beyond the task's loss (milia_pipeline.models.objectives).

VGAE adds its KL term (Kipf & Welling 2016; PyG examples/autoencoder.py: one over the node count),
Polynormer trains its local attention for ``local_epochs`` before its global phase (Deng et al.,
ICLR 2024, Appendix H.2), ARLinkPredictor scores a pair with its attract minus repel inner product
(Peysakhovich et al., arXiv:2106.09671), and ARGA and ARGVA are refused (Pan et al., IJCAI 2018,
Algorithm 1: two optimizers in alternate steps). Each is run through MILIA's factory, Trainer,
checkpoint and loader.
"""

import copy

import pytest
import torch
from torch_geometric.data import Batch, Data
from torch_geometric.nn import models as pyg_models

from milia_pipeline.exceptions import CheckpointError, ModelInstantiationError
from milia_pipeline.models.call_plan import CallPlan, EntryPoint, call_plan
from milia_pipeline.models.capabilities import ModelCapabilityError
from milia_pipeline.models.factory.model_factory import ModelFactory, ModelValidationError
from milia_pipeline.models.objectives import (
    PHASE_KEY,
    LossTerm,
    TrainingObjective,
    TrainingPhase,
    TrainingSchedule,
    attached_objective,
    declared_objective,
    phase_of,
    set_phase,
)
from milia_pipeline.models.representation import recording_representation, representation_sites
from milia_pipeline.models.training.callbacks import EarlyStopping, ModelCheckpoint
from milia_pipeline.models.training.trainer import Trainer

IN_CHANNELS = 5
H = {"hidden_channels": 16, "out_channels": 8, "in_channels": IN_CHANNELS}
POLYNORMER = {**H, "local_layers": 2, "global_layers": 1, "out_channels": 1}


def _graphs(n: int = 3) -> list[Data]:
    generator = torch.Generator().manual_seed(0)
    graphs = []
    for nodes in range(4, 4 + n):
        ring = torch.arange(nodes)
        edge_index = torch.cat(
            [torch.stack([ring, (ring + 1) % nodes]), torch.stack([(ring + 1) % nodes, ring])], 1
        )
        graphs.append(
            Data(
                x=torch.randn(nodes, IN_CHANNELS, generator=generator),
                edge_index=edge_index,
                y=torch.randn(1, 1, generator=generator),
                edge_label_index=edge_index,
                edge_label=torch.ones(edge_index.size(1)),
            )
        )
    return graphs


@pytest.fixture
def batch() -> Batch:
    return Batch.from_data_list(_graphs())


def _build(name, hyperparameters, task="graph_regression", sample=None):
    torch.manual_seed(0)
    return ModelFactory().create_model_with_info(
        name, dict(hyperparameters), task, sample_data=sample or _graphs(1)[0]
    )


def _polynormer(sample=None, **extra):
    return _build("Polynormer", {**POLYNORMER, "local_epochs": 1, **extra}, sample=sample)


def _network(model, cls):
    return next(m for m in model.modules() if isinstance(m, cls))


# --- declarations ----------------------------------------------------------------------------------
def test_declarations():
    assert declared_objective(pyg_models.VGAE).terms == (LossTerm("kl_loss"),)
    (phase,) = declared_objective(pyg_models.Polynormer).phases
    assert (phase.name, phase.switch, phase.after) == ("global", "_global", "local_epochs")
    assert declared_objective(pyg_models.Polynormer).idle == ("lin_in",)
    assert declared_objective(pyg_models.GAE) is None
    assert declared_objective(pyg_models.SGFormer) is None


@pytest.mark.parametrize(
    "kwargs",
    [
        {"terms": ("kl_loss",)},
        {"phases": ("global",)},
        {"phases": (TrainingPhase("a", "_a", "n"), TrainingPhase("b", "_b", "n"))},
    ],
)
def test_malformed_objectives_are_refused(kwargs):
    with pytest.raises(ModelCapabilityError):
        TrainingObjective(**kwargs)


# --- ARGA and ARGVA ----------------------------------------------------------------------------------
@pytest.mark.parametrize("name", ["ARGA", "ARGVA"])
def test_adversarial_autoencoders_are_refused_with_the_reason(name):
    from milia_pipeline.models.registry import get_model_info

    assert tuple(get_model_info(name)["supported_tasks"]) == ()
    with pytest.raises(ModelValidationError, match="two optimizers"):
        _build(name, H, "link_prediction")


# --- VGAE -------------------------------------------------------------------------------------------
def test_vgae_trains_with_its_kl_term(batch):
    model, info = _build("VGAE", H, "link_prediction")
    vgae = _network(model, pyg_models.VGAE)
    assert attached_objective(vgae).terms == (LossTerm("kl_loss"),)
    trainer = Trainer(
        model=model,
        train_loader=[batch],
        optimizer=torch.optim.SGD(model.parameters(), lr=0.0),
        device=torch.device("cpu"),
        max_epochs=1,
        model_info=dict(info),
    )
    torch.manual_seed(3)
    train_loss = trainer._train_epoch()["train_loss"]
    torch.manual_seed(3)
    model.train()
    out = trainer._forward_pass(batch)
    task = trainer._loss(out, trainer._target_like(out, trainer._get_target(batch)))
    expected = task + vgae.kl_loss() / batch.num_nodes
    assert train_loss == pytest.approx(float(expected), rel=1e-5)
    assert float(vgae.kl_loss()) != 0.0


def test_vgae_embeds_with_the_mean_in_evaluation(batch):
    """F159: the embedding at inference is the posterior mean mu, not a sample."""
    model, _ = _build("VGAE", H, "link_prediction")
    vgae = _network(model, pyg_models.VGAE)
    plan = call_plan(model)
    model.eval()
    with torch.no_grad():
        first, second = (
            model.encode(batch.x, batch.edge_index),
            model.encode(batch.x, batch.edge_index),
        )
        mu, _ = vgae.encoder(batch.x, batch.edge_index)
    assert torch.equal(first, second) and torch.allclose(first, mu)
    model.train()
    with torch.no_grad():
        sampled = model.encode(batch.x, batch.edge_index)
    assert not torch.allclose(sampled, mu)
    assert plan.entry == "forward"


# --- ARLinkPredictor -----------------------------------------------------------------------------------
def test_ar_link_prediction_scores_attract_minus_repel(batch):
    model, info = _build("ARLinkPredictor", H, "link_prediction")
    network = _network(model, pyg_models.ARLinkPredictor)
    model.eval()
    with torch.no_grad():
        scores = model(batch.x, batch.edge_index, edge_label_index=batch.edge_label_index)
        attract, repel = network.encode(batch.x)
        expected = network.decode(attract, repel, batch.edge_label_index)
        embedding = model.encode(batch.x, batch.edge_index)
    assert torch.allclose(scores, expected)
    assert torch.allclose(torch.sigmoid(scores), network(batch.x, batch.edge_label_index))
    assert torch.allclose(embedding, torch.cat([attract, repel], dim=-1))
    (member,) = info["call_plan"]["members"]
    assert member["combine"] == "concat" and member["decoder"] == "decode"


@pytest.mark.parametrize("task", ["edge_regression", "edge_classification"])
def test_ar_edge_tasks_read_attract_and_repel(task, batch):
    graphs = _graphs()
    for graph in graphs:
        edges = graph.edge_index.size(1)
        graph.edge_y = (
            torch.randn(edges, 1) if task == "edge_regression" else torch.arange(edges) % 3
        )
    sample = graphs[0]
    extra = {"num_classes": 3} if task == "edge_classification" else {}
    model, _ = _build("ARLinkPredictor", {**H, **extra}, task, sample)
    network = _network(model, pyg_models.ARLinkPredictor)
    assert model.embedding_channels == network.attract_dim + network.repel_dim
    batch = Batch.from_data_list(graphs)
    model.train()
    model(batch.x, batch.edge_index).float().pow(2).mean().backward()
    assert network.lin_attract.weight.grad is not None and network.lin_repel.weight.grad is not None


def test_a_checkpoint_scored_with_attract_only_is_refused():
    from milia_pipeline.models.post_training.inference.model_loader import _as_trained_call_plan

    model, info = _build("ARLinkPredictor", H, "link_prediction")
    recorded = copy.deepcopy(info["call_plan"])
    assert _as_trained_call_plan(model, {"call_plan": recorded}, "AR") == call_plan(model)
    (member,) = recorded["members"]
    assert member["decoder"] == "decode"
    # Trained with the attract embedding alone (element 0), scored by an inner product
    attract_only = {
        k: v for k, v in member.items() if k not in ("combine", "decoder", "part_widths")
    }
    with pytest.raises(CheckpointError, match="trained with the call plan"):
        _as_trained_call_plan(
            model, {"call_plan": {**recorded, "members": [{**attract_only, "output": 0}]}}, "AR"
        )
    # Written before plans recorded their members: how it was scored is unknown
    unrecorded = {k: v for k, v in recorded.items() if k != "members"}
    with pytest.raises(CheckpointError, match="retrain it"):
        _as_trained_call_plan(model, {"call_plan": unrecorded}, "AR")


def test_a_checkpoint_without_member_plans_still_loads():
    from milia_pipeline.models.post_training.inference.model_loader import _as_trained_call_plan

    model, info = _build("GCN", {**H, "num_layers": 2, "out_channels": 1})
    unrecorded = {k: v for k, v in info["call_plan"].items() if k != "members"}
    assert _as_trained_call_plan(model, {"call_plan": unrecorded}, "GCN") == call_plan(model)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"combine": "sum"},
        {"combine": "concat", "output": 0},
        {"decoder": "decode"},
        {"combine": "concat", "decoder": "decode"},
    ],
)
def test_malformed_decoding_is_refused(kwargs):
    with pytest.raises(ModelCapabilityError):
        EntryPoint("encode", inputs=("x",), **kwargs)
    with pytest.raises(ModelCapabilityError):
        CallPlan(("x",), "encode", **kwargs)


def test_other_plans_record_no_decoding():
    model, info = _build("GCN", {**H, "num_layers": 2, "out_channels": 1})
    record = info["call_plan"]
    (member,) = record["members"]
    assert {"combine", "decoder", "part_widths"}.isdisjoint({*record, *member})
    assert CallPlan.from_record(record) == call_plan(model)
    assert not call_plan(model).declares_decoding()


# --- Polynormer --------------------------------------------------------------------------------------
def test_polynormer_without_its_warm_up_is_refused():
    with pytest.raises(ModelInstantiationError, match="set local_epochs"):
        _build("Polynormer", POLYNORMER)


@pytest.mark.parametrize("value", [-1, 1.5, True, "2"])
def test_polynormer_warm_up_must_be_a_number_of_epochs(value):
    with pytest.raises(ModelInstantiationError, match="whole number of epochs"):
        _build("Polynormer", {**POLYNORMER, "local_epochs": value})


def test_polynormer_is_built_local_and_records_its_warm_up():
    model, info = _polynormer(local_epochs=4)
    network = _network(model, pyg_models.Polynormer)
    assert network._global is False and phase_of(network) == 0
    assert info["hyperparameters_values"]["local_epochs"] == 4
    rebuilt, _ = ModelFactory().create_model_with_info(
        "Polynormer", dict(info["hyperparameters_values"]), "graph_regression"
    )
    assert phase_of(_network(rebuilt, pyg_models.Polynormer)) == 0
    rebuilt.load_state_dict(model.state_dict(), strict=True)


def test_the_phase_is_part_of_the_state_dict():
    model, info = _polynormer()
    network = _network(model, pyg_models.Polynormer)
    set_phase(network, 1)
    state = model.state_dict()
    (key,) = [k for k in state if k.endswith(PHASE_KEY)]
    assert int(state[key]) == 1
    rebuilt, _ = ModelFactory().create_model_with_info(
        "Polynormer", dict(info["hyperparameters_values"]), "graph_regression"
    )
    target = _network(rebuilt, pyg_models.Polynormer)
    rebuilt.load_state_dict(state, strict=True)
    assert target._global is True and phase_of(target) == 1
    before_phases = {k: v for k, v in state.items() if k != key}
    rebuilt.load_state_dict(before_phases, strict=True)
    assert target._global is False
    duplicate = copy.deepcopy(model)
    set_phase(_network(duplicate, pyg_models.Polynormer), 0)
    assert network._global is True


def test_the_representation_follows_the_phase(batch):
    model, _ = _polynormer()
    network = _network(model, pyg_models.Polynormer)
    model.eval()
    for phase, site in ((0, "pred_local"), (1, "pred_global")):
        set_phase(network, phase)
        (found,) = representation_sites(model)
        assert found.spec.module == site
        with recording_representation(model) as recorder, torch.no_grad():
            recorder.model(batch.x, batch.edge_index, batch=batch.batch)
            assert len(recorder.take()) == 1


def test_polynormer_idle_module_takes_part_in_no_phase(batch):
    """The declared idle `lin_in` gets no gradient in either phase; every other parameter does in
    some phase (the declaration is checked against PyG's forward)."""
    model, _ = _polynormer()
    schedule = TrainingSchedule(model)
    used = set()
    for phase in range(schedule.phase_count + 1):
        schedule.enter(phase)
        model.train()
        model.zero_grad(set_to_none=True)
        model(batch.x, batch.edge_index, batch=batch.batch).pow(2).mean().backward()
        used |= {n for n, p in model.named_parameters() if p.grad is not None}
    idle = schedule.idle_parameters()
    assert idle and all("lin_in" in name for name in idle)
    assert used.isdisjoint(idle)
    assert used | idle == {n for n, _ in model.named_parameters()}


def _trainer(model, info, batch, tmp_path, epochs, patience=0):
    stopper = EarlyStopping(patience=patience, min_delta=1e9, verbose=False)
    return Trainer(
        model=model,
        train_loader=[batch],
        val_loader=[batch],
        optimizer=torch.optim.Adam(model.parameters(), lr=1e-3),
        device=torch.device("cpu"),
        max_epochs=epochs,
        callbacks=[stopper, ModelCheckpoint(dirpath=tmp_path, verbose=False)],
        checkpoint_dir=tmp_path,
        model_info=dict(info),
    ), stopper


def test_the_trainer_starts_the_global_phase_after_the_warm_up(batch, tmp_path, caplog):
    model, info = _polynormer(local_epochs=2)
    network = _network(model, pyg_models.Polynormer)
    trainer, stopper = _trainer(model, info, batch, tmp_path, epochs=4)
    seen = []
    original = trainer._train_epoch

    def recording_epoch():
        seen.append(network._global)
        return original()

    trainer._train_epoch = recording_epoch
    with caplog.at_level("INFO"):
        trainer.fit(test=False)
    # min_delta keeps every epoch "no improvement": warm-up epochs are not stopped, and patience 0
    # stops at the first global epoch after its baseline
    assert seen == [False, False, True, True][: len(seen)] and len(seen) >= 3
    assert stopper.should_stop()
    assert "enters its global phase at epoch 3" in caplog.text
    saved = torch.load(tmp_path / "best.pt", weights_only=False)["model_state_dict"]
    assert any(key.endswith(PHASE_KEY) for key in saved)


def test_a_run_shorter_than_the_warm_up_stays_local(batch, tmp_path, caplog):
    model, info = _polynormer(local_epochs=5)
    trainer, _ = _trainer(model, info, batch, tmp_path, epochs=2, patience=10)
    with caplog.at_level("INFO"):
        trainer.fit(test=False)
    assert _network(model, pyg_models.Polynormer)._global is False
    assert "global not reached (local_epochs=5 >= 2 epochs)" in caplog.text
    assert "does not start within the 2 epochs" in caplog.text


def test_early_stopping_restarts_at_a_phase():
    stopper = EarlyStopping(patience=1, verbose=False)
    stopper.best_score, stopper.counter, stopper._stop = 0.1, 1, True
    stopper.on_phase_start(None, "global")
    assert (stopper.best_score, stopper.counter, stopper.should_stop()) == (None, 0, False)
