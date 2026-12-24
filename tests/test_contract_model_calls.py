"""The call contract of every built model, enumerated at run time.

Cases: every registry model (PyG discovery, plugins, ``register_model``) with every task the
registry offers it and each build variant (``edge_dim`` absent or present when the model takes
it); ensembles of each strategy the CLI offers with the shipped members, with a member that
requires edge features, and with a position model after and before a message-passing member
(the composition links: a stage that does not read node features, a per-graph output feeding a
per-node stage); the custom architecture with every task. Each case is checked property by
property, each its own test:

- ``build``: the factory builds it with a sample graph;
- ``predict``: ``Predictor`` returns one row per atom, molecule, bond or link pair (and one column
  per class for classification);
- ``serve_equal``: the Trainer's evaluation output equals ``Predictor``'s (no training–serving skew);
- ``train_step``: one backward pass through the Trainer's call path, against a fixed target, gives
  a finite loss and a gradient tensor to every parameter: a parameter whose ``.grad`` stays
  ``None`` took no part in computing the loss, so training never updates it. A zero gradient is
  not checked: it can be exact by the model's mathematics (a bias before batch normalization, an attention term the softmax cancels,
  an output layer initialized to zero as PyG DimeNet's default ``output_initializer='zeros'``);
- ``reload``: the checkpoint the Trainer's ``ModelCheckpoint`` writes reloads through
  ``Predictor.from_checkpoint`` to the same outputs;
- ``deepcopy``: a deep copy gives the same outputs (``AveragedModel`` and distillation copy models);
- ``export_pt2`` / ``export_onnx``: the reloaded model exports, verified by the exporters; a
  model that declares the format refused while an upstream limit holds
  (``ModelCapabilities.export_refusals``) is skipped with the declared reason, and is exported
  and verified as any other once the limit lifts.

A failing case listed in ``contract_known_failures.json`` is a strict ``xfail`` of its exception
type (see ``contract_baseline``). A case needing a kernel or extra this environment lacks is
skipped with its name.
"""

from __future__ import annotations

import contextlib
import copy
import functools
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import contract_baseline as baseline
import pytest
import torch
import torch_geometric.typing as pyg_typing
import yaml
from torch_geometric.data import Batch, Data

from milia_pipeline.cli_manager import CLIManager
from milia_pipeline.exceptions import ExportError, ExportRefusedError
from milia_pipeline.models import model_plugin_system as mps
from milia_pipeline.models.capabilities import TASK_TYPES, get_model_capabilities, output_level
from milia_pipeline.models.factory.model_factory import ModelFactory
from milia_pipeline.models.post_training import convert_to_pyg
from milia_pipeline.models.post_training.inference.predictor import Predictor
from milia_pipeline.models.registry import model_registry
from milia_pipeline.models.registry.pyg_introspector import conv_kwargs
from milia_pipeline.models.task_spec import task_spec
from milia_pipeline.models.training.callbacks import ModelCheckpoint
from milia_pipeline.models.training.data_preparation import TaskDataPreparer
from milia_pipeline.models.training.trainer import Trainer

pytestmark = pytest.mark.contract

PROPERTIES = (
    "build",
    "predict",
    "serve_equal",
    "train_step",
    "reload",
    "deepcopy",
    "export_pt2",
    "export_onnx",
)
# Each property runs only when the property it needs passed
_NEEDS = {
    "predict": "build",
    "serve_equal": "predict",
    "train_step": "build",
    "reload": "predict",
    "deepcopy": "predict",
    "export_pt2": "reload",
    "export_onnx": "reload",
}
NUM_CLASSES = 3
# The scalar settings a configuration gives models whose constructor requires them
_CONFIGURATION = {
    "hidden_channels": 16,
    "out_channels": 2,
    "num_layers": 2,
    "num_timesteps": 2,
    "depth": 2,
    "local_epochs": 1,
    "mode": "cat",
    "alpha": 0.9,
}
_TASK_SETTINGS = {
    "graph_classification": {"out_channels": NUM_CLASSES, "num_classes": NUM_CLASSES},
    "node_classification": {"out_channels": NUM_CLASSES, "num_classes": NUM_CLASSES},
    "edge_classification": {"num_classes": NUM_CLASSES},
}
_ATOL, _RTOL = 1e-5, 1e-4
_SHIPPED_MODELS = Path(__file__).resolve().parents[1] / "configs" / "models.yaml"


@contextlib.contextmanager
def _plugins_discovered():
    """The shipped plugins discovered fresh; the registry and plugin modules restored afterwards."""
    saved = (mps.ModelPluginLoader._instance, mps._plugin_loader)
    mps.ModelPluginLoader._instance = mps._plugin_loader = None
    mps._reset_model_plugin_discovery()
    registry = model_registry.registry
    before = set(registry.list_available_models())
    namespace = f"{mps.PLUGIN_MODULE_NAMESPACE}."
    saved_modules = {n: m for n, m in sys.modules.items() if n.startswith(namespace)}
    mps.ensure_model_plugins_discovered()
    try:
        # Plugin models by the namespace their modules load under (some may be registered already)
        yield {
            name
            for name in registry.list_available_models()
            if registry.get_model(name).__module__.startswith(namespace)
        }
    finally:
        for name in set(registry.list_available_models()) - before:
            registry.unregister_model(name)
        for name in [n for n in sys.modules if n.startswith(namespace)]:
            del sys.modules[name]
        sys.modules.update(saved_modules)
        mps._reset_model_plugin_discovery()
        mps.ModelPluginLoader._instance, mps._plugin_loader = saved


@dataclass(frozen=True)
class Case:
    kind: str  # "model", "ensemble/<strategy>/<members>", "custom"
    model: str
    task: str
    variant: str  # "plain" or "edge_dim"
    members: tuple[str, ...] = field(default=())

    @property
    def id(self) -> str:
        return f"{self.kind}/{self.model}/{self.task}/{self.variant}"


def _molecules(task: str) -> list[Data]:
    """Molecules shaped as data preparation leaves them for ``task`` (candidate links only for
    link prediction)."""
    graphs = [convert_to_pyg(s, format="smiles") for s in ("CCO", "c1ccccc1O", "CC(=O)O")]
    generator = torch.Generator().manual_seed(0)
    for graph in graphs:
        graph.z = torch.randint(1, 9, (graph.num_nodes,), generator=generator)
        graph.pos = torch.randn(graph.num_nodes, 3, generator=generator) * 1.5
        graph.edge_y = torch.randn(graph.edge_index.size(1), 1, generator=generator)
        if task == "link_prediction":
            graph.edge_label_index = torch.randint(0, graph.num_nodes, (2, 4), generator=generator)
            graph.edge_label = torch.randint(0, 2, (4,), generator=generator).float()
    return graphs


def _rows(task: str, batch: Batch) -> int:
    level = output_level(task) or "node"
    if level == "edge":  # the pairs an edge-level model scores, as Predictor counts them
        return Predictor.edge_pairs(batch).size(1)
    return {"graph": batch.num_graphs, "node": batch.num_nodes}[level]


def _strategies() -> list[str]:
    parser = CLIManager()._create_parser()
    action = next(a for a in parser._actions if a.dest == "ensemble_strategy")
    return list(action.choices)


def _member_sets(registry) -> dict[str, tuple[str, ...]]:
    models = yaml.safe_load(_SHIPPED_MODELS.read_text(encoding="utf-8"))["models"]
    shipped = models["ensembles"][models["selection"]["model_name"]]
    members = tuple(m["name"] for m in shipped["models"])
    edge_required = sorted(
        name
        for name in registry.list_available_models()
        if registry.get_metadata(name).hyperparameters.get("edge_dim", {}).get("required")
    )
    sets = {"shipped": members}
    if edge_required:
        sets["edge"] = (members[0], edge_required[0])
    # A position model (reads z and pos, not x; one row per graph) after and before the first
    # shipped member: the links of builders/composition_links.py
    positional = sorted(
        name
        for name in registry.list_available_models()
        if name.startswith("SchNet") and registry.get_metadata(name).supported_tasks
    )
    if positional:
        sets["position_after"] = (members[0], positional[0])
        sets["position_first"] = (positional[0], members[0])
    return sets


def _variants(registry, name: str) -> list[str]:
    settings = registry.get_metadata(name).hyperparameters
    if settings.get("edge_dim", {}).get("required"):
        return ["edge_dim"]
    if "edge_dim" in settings or "edge_dim" in conv_kwargs(registry.get_model(name)):
        return ["plain", "edge_dim"]
    return ["plain"]


def _cases() -> tuple[list[Case], set[str]]:
    tasks = TaskDataPreparer.list_supported_tasks()
    cases = []
    with _plugins_discovered() as plugin_models:
        registry = model_registry.registry
        for name in sorted(registry.list_available_models()):
            for task in registry.get_metadata(name).supported_tasks:
                for variant in _variants(registry, name):
                    cases.append(Case("model", name, task, variant))
        member_sets = _member_sets(registry)
        offered = {
            label: set.intersection(*(set(registry.get_metadata(m).supported_tasks) for m in ms))
            for label, ms in member_sets.items()
        }
    for strategy in _strategies():
        for label, members in member_sets.items():
            for task in tasks:
                if task in offered[label]:
                    cases.append(
                        Case(f"ensemble/{strategy}", label, task, "plain", members=members)
                    )
    for task in tasks:
        cases.append(Case("custom", "layers", task, "plain"))
    return cases, plugin_models


CASES, PLUGIN_MODELS = _cases()
_BASELINE = baseline.load()
KNOWN = _BASELINE["known_failures"]


@pytest.fixture(scope="module")
def plugins():
    with _plugins_discovered():
        yield


class _Skip:
    def __init__(self, reason: str):
        self.reason = reason


def _settings(case: Case, edge_width: int, in_width: int) -> dict:
    settings = {**_CONFIGURATION, "in_channels": in_width, **_TASK_SETTINGS.get(case.task, {})}
    if case.variant == "edge_dim":
        settings["edge_dim"] = edge_width
    return settings


def _build(factory: ModelFactory, case: Case, sample: Data):
    classes = _TASK_SETTINGS.get(case.task, {})
    if case.kind == "model":
        settings = _settings(case, sample.edge_attr.size(1), sample.x.size(1))
        return factory.create_model_with_info(case.model, settings, case.task, sample)
    if case.kind == "custom":
        layers = [
            {"type": "GCNConv", "params": {"out_channels": 16}},
            {"type": "ReLU", "params": {}},
            {"type": "GCNConv", "params": {"out_channels": 16}},
        ]
        if output_level(case.task) == "graph":  # a valid graph-level architecture pools
            layers.append({"type": "global_mean_pool", "params": {}})
        settings = {"architecture_config": {"name": "ContractCustom", "layers": layers}}
        # The synthetic molecules carry no targets to size a regression's output: its width is
        # configured, as for a registry model (_CONFIGURATION)
        if task_spec(case.task).is_regression and not task_spec(case.task).decodes_pairs:
            settings["out_channels"] = _CONFIGURATION["out_channels"]
        settings.update(classes)
        return factory.create_model_with_info("custom", settings, case.task, sample)
    strategy = case.kind.split("/")[1]
    ensemble = {
        "name": "ContractEnsemble",
        "strategy": strategy,
        "fusion": {"method": "mean"},
        "models": [
            {
                "name": name,
                "level": level if strategy == "hierarchical" else 0,
                "hyperparameters": {k: v for k, v in _CONFIGURATION.items() if k != "out_channels"},
            }
            for level, name in enumerate(case.members)
        ],
    }
    for member in ensemble["models"]:
        if (
            factory.registry.get_metadata(member["name"])
            .hyperparameters.get("edge_dim", {})
            .get("required")
        ):
            member["hyperparameters"]["edge_dim"] = sample.edge_attr.size(1)
    settings = {"ensemble_config": ensemble, "out_channels": 2, **classes}
    return factory.create_model_with_info("ensemble", settings, case.task, sample)


def _primary(output):
    return output[0] if isinstance(output, tuple) else output


def _same(a, b, what: str) -> None:
    a, b = _primary(a), _primary(b)
    if not (torch.is_tensor(a) and torch.is_tensor(b)):
        raise AssertionError(f"{what}: outputs are {type(a).__name__} and {type(b).__name__}")
    if a.shape != b.shape:
        raise AssertionError(f"{what}: shapes {tuple(a.shape)} and {tuple(b.shape)}")
    if not torch.allclose(a.float(), b.float(), atol=_ATOL, rtol=_RTOL):
        difference = (a.float() - b.float()).abs().max().item()
        raise AssertionError(f"{what}: outputs differ (largest difference {difference:.3g})")


def _missing_dependency(error: BaseException) -> str | None:
    """The ``ImportError`` behind ``error`` (an optional kernel or extra this environment lacks)."""
    seen = set()
    while error is not None and id(error) not in seen:
        if isinstance(error, ImportError):
            return str(error).splitlines()[0] if str(error) else type(error).__name__
        seen.add(id(error))
        error = error.__cause__ or error.__context__
    return None


@functools.cache
def _evaluate(case: Case) -> dict:
    """Every property of ``case``: ``None`` (passed), the exception, or a ``_Skip``."""
    graphs = _molecules(case.task)
    batch = Batch.from_data_list(graphs)
    factory = ModelFactory()
    work = Path(tempfile.mkdtemp(prefix="contract_"))
    state: dict = {}
    results: dict = {}

    networks = (case.model,) if case.kind == "model" else case.members
    if not pyg_typing.WITH_RADIUS and any(
        get_model_capabilities(factory.registry.get_model(name), {}).requires_positions
        for name in networks
    ):
        skip = _Skip("needs pyg-lib's radius operation, absent here")
        return dict.fromkeys(PROPERTIES, skip)

    def build():
        torch.manual_seed(0)
        state["model"], state["info"] = _build(factory, case, graphs[0])
        state["model"].eval()

    def predict():
        state["predictor"] = Predictor(
            model=state["model"], working_root_dir=work, device=torch.device("cpu")
        )
        with torch.no_grad():
            out = state["predictor"]._forward(batch)
        if not torch.is_tensor(out):
            raise AssertionError(f"Predictor output is {type(out).__name__}, not a tensor")
        rows = _rows(case.task, batch)
        if out.dim() < 1 or out.size(0) != rows:
            raise AssertionError(f"output {tuple(out.shape)}, expected {rows} rows")
        if case.task.endswith("classification") and (out.dim() < 2 or out.size(-1) != NUM_CLASSES):
            raise AssertionError(f"output {tuple(out.shape)}, expected {NUM_CLASSES} columns")
        state["served"] = out

    def trainer():
        if "trainer" not in state:
            state["trainer"] = Trainer(
                model=state["model"],
                train_loader=[batch],
                optimizer=torch.optim.SGD(state["model"].parameters(), lr=0.01),
                device=torch.device("cpu"),
                checkpoint_dir=work / "checkpoints",
                model_info=dict(state["info"]),
            )
        return state["trainer"]

    def _current():
        state["model"].eval()
        with torch.no_grad():
            return state["predictor"]._forward(batch)

    def serve_equal():
        state["model"].eval()
        with torch.no_grad():
            trained = trainer()._forward_pass(batch)
        _same(trained, state["served"], "Trainer and Predictor")

    def train_step():
        # One step per training phase (objectives.py), with the networks' own loss terms, as the
        # Trainer trains: every parameter takes part in the loss of some phase
        model = state["model"]
        schedule = trainer().objectives
        used: set[str] = set()
        try:
            for phase in range(schedule.phase_count + 1):
                schedule.enter(phase)
                model.train()
                model.zero_grad(set_to_none=True)
                out = _primary(trainer()._forward_pass(batch)).float()
                target = torch.randn(out.shape, generator=torch.Generator().manual_seed(1))
                loss = (out - target).pow(2).mean()
                terms = schedule.loss_terms(batch.num_nodes)
                if terms is not None:
                    loss = loss + terms
                if not torch.isfinite(loss):
                    raise AssertionError(f"loss {loss.item()} (phase {phase})")
                loss.backward()
                used.update(n for n, p in model.named_parameters() if p.grad is not None)
        finally:
            schedule.enter(0)
            model.zero_grad(set_to_none=True)
            model.eval()
        idle = schedule.idle_parameters()
        unused = [
            name
            for name, parameter in model.named_parameters()
            if parameter.requires_grad and name not in used and name not in idle
        ]
        if unused:
            raise AssertionError(
                f"{len(unused)} parameters take no part in the loss, e.g. {', '.join(unused[:3])}"
            )

    def reload():
        path = work / "checkpoints" / "best.pt"
        path.parent.mkdir(parents=True, exist_ok=True)
        ModelCheckpoint(dirpath=path.parent, verbose=False)._save_checkpoint(
            trainer(), path, 0, None, is_best=True
        )
        state["reloaded"] = Predictor.from_checkpoint(
            path, working_root_dir=work, device=torch.device("cpu")
        )
        with (
            torch.no_grad()
        ):  # the model as saved (a training pass updates normalization statistics)
            _same(state["reloaded"]._forward(batch), _current(), "reloaded and original")

    def deepcopy():
        twin = Predictor(
            model=copy.deepcopy(state["model"]), working_root_dir=work, device=torch.device("cpu")
        )
        with torch.no_grad():
            _same(twin._forward(batch), _current(), "copy and original")

    def export_pt2():
        from milia_pipeline.models.deployment.pt2_export import export_pt2 as export

        export(state["reloaded"].model.eval(), work / "model.pt2", batch)

    def export_onnx():
        from milia_pipeline.models.deployment import onnx_export

        try:
            onnx_export.export_onnx(state["reloaded"].model.eval(), work / "model.onnx", batch)
        except ExportError as error:  # MILIA's own refusal when the onnx extra is absent
            if str(error).startswith(onnx_export.ONNX_EXTRA_HINT):
                raise ImportError(str(error)) from error
            raise

    steps = {
        "build": build,
        "predict": predict,
        "serve_equal": serve_equal,
        "train_step": train_step,
        "reload": reload,
        "deepcopy": deepcopy,
        "export_pt2": export_pt2,
        "export_onnx": export_onnx,
    }
    for name in PROPERTIES:
        needed = _NEEDS.get(name)
        if needed is not None and results.get(needed) is not None:
            earlier = results[needed]
            results[name] = (
                earlier if isinstance(earlier, _Skip) else baseline.AfterFailure(f"after {needed}")
            )
            continue
        try:
            steps[name]()
            results[name] = None
        except ExportRefusedError as refused:  # declared, with the upstream cause (D7)
            results[name] = _Skip(f"declared export refusal: {refused}")
        except Exception as error:  # every failure is the property's outcome
            missing = _missing_dependency(error)
            results[name] = (
                _Skip(f"needs an optional dependency absent here: {missing}") if missing else error
            )
    return results


@pytest.mark.filterwarnings("ignore:Custom architectures:FutureWarning")
@pytest.mark.parametrize(
    ("case", "prop"),
    [
        pytest.param(
            case,
            prop,
            id=f"{case.id}::{prop}",
            marks=baseline.marks(f"{case.id}::{prop}", KNOWN),
        )
        for case in CASES
        for prop in PROPERTIES
    ],
)
def test_contract(plugins, case, prop):
    outcome = _evaluate(case)[prop]
    case_id = f"{case.id}::{prop}"
    if isinstance(outcome, _Skip):
        baseline.record(case_id, None, skipped=outcome.reason)
        pytest.skip(outcome.reason)
    baseline.record(case_id, outcome)
    if outcome is not None:
        raise outcome


def test_every_known_failure_names_a_case_its_exception_and_the_change_that_removes_it():
    ids = {f"{case.id}::{prop}" for case in CASES for prop in PROPERTIES}
    assert list(KNOWN) == sorted(KNOWN), "keep contract_known_failures.json sorted"
    stale = sorted(k for k in set(KNOWN) - ids if not k.startswith("task/"))
    assert not stale, f"entries for cases that no longer exist: {stale[:5]}"
    for case_id, entry in KNOWN.items():
        assert set(entry) == {"raises", "reason", "owner"}, case_id
        assert entry["owner"] in baseline.OWNERS, f"{case_id}: owner {entry['owner']!r}"
        assert entry["reason"], case_id
        baseline.exception_type(entry["raises"])


def test_the_matrix_covers_every_kind_task_and_strategy():
    tasks = set(TaskDataPreparer.list_supported_tasks())
    assert {c.task for c in CASES} >= tasks
    assert {c.task for c in CASES if c.kind == "model"} <= set(TASK_TYPES)
    assert {c.task for c in CASES if c.kind == "custom"} == tasks
    assert {c.kind for c in CASES if c.kind.startswith("ensemble/")} == {
        f"ensemble/{s}" for s in _strategies()
    }
    model_pairs = {(c.model, c.task) for c in CASES if c.kind == "model"}
    assert {("GCN", "graph_regression"), ("GAE", "link_prediction")} <= model_pairs
    assert PLUGIN_MODELS and {c.model for c in CASES} >= PLUGIN_MODELS
    assert any(c.variant == "edge_dim" for c in CASES)
