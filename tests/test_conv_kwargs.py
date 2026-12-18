"""A model's forwarded conv parameters are read from the conv it builds, for every registered model.

PyG's BasicGNN models (GCN, GAT, GraphSAGE, GIN, EdgeCNN, PNA) and models such as
NeuralFingerprint pass their ``**kwargs`` to the message-passing layer they build ("Additional
arguments of GCNConv"). ``pyg_introspector.conv_kwargs`` reads the keys that layer accepts from
the constructor that builds it; the factory forwards those keys and the signature check accepts
them, so ``configs/models.yaml``'s shared ``add_self_loops``/``normalize`` reach GCNConv, take
effect there, and never reach EdgeConv or MFConv, which reject them. A rebuilt model warns
only about a key no part of it takes. Every argument a registered model requires without a
default is given by the shipped shared hyperparameters or derived from the data, so each model
builds from ``configs/models.yaml`` for every task it serves.

The handler no longer warns about missing scalar targets: a structure featurized for
prediction has none by design; the dataset build warns instead.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pytest
import torch
import torch_geometric.nn.models as pyg_models
import torch_geometric.typing as pyg_typing
import yaml
from torch_geometric.data import Data

from milia_pipeline.datasets import registry as dataset_registry
from milia_pipeline.exceptions import (
    DataCompatibilityError,
    HyperparameterError,
    ModelValidationError,
)
from milia_pipeline.models.capabilities import get_model_capabilities
from milia_pipeline.models.factory.model_factory import ModelFactory
from milia_pipeline.models.registry.pyg_introspector import (
    conv_kwargs,
    conv_layer_classes,
    validate_params_against_signature,
)
from milia_pipeline.models.task_spec import task_spec

ROOT = Path(__file__).resolve().parents[1]
SHIPPED = yaml.safe_load((ROOT / "configs" / "models.yaml").read_text())["models"][
    "hyperparameters"
]
FACTORY = ModelFactory()
# Models refused for every task (ModelCapabilities.refusals) are never built
SERVED = [
    name
    for name in sorted(FACTORY.registry.list_available_models())
    if FACTORY.registry.get_metadata(name).supported_tasks
]


def _sample() -> Data:
    # A sample graph with edge features: a network that requires edge_dim (AttentiveFP) takes
    # its width from the data
    # (and atomic numbers and positions, which a 3D network checks the sample graph for), and a
    # target at every level, which sizes a regression's output (output_width.task_output_width)
    return Data(
        x=torch.zeros(3, 8),
        edge_index=torch.tensor([[0, 1], [1, 2]]),
        edge_attr=torch.zeros(2, 3),
        z=torch.tensor([6, 6, 8]),
        pos=torch.zeros(3, 3),
        y=torch.zeros(1, 1),
        node_y=torch.zeros(3, 1),
        edge_y=torch.zeros(2, 1),
    )


def _task(metadata) -> str:
    tasks = list(metadata.supported_tasks)
    return "graph_regression" if "graph_regression" in tasks else tasks[0]


@pytest.mark.parametrize("name", SERVED)
def test_no_registered_model_reports_a_key_it_forwards(name):
    metadata = FACTORY.registry.get_metadata(name)
    params = FACTORY._process_hyperparameters(
        dict(SHIPPED, in_channels=8, out_channels=1), metadata, _sample(), _task(metadata)
    )
    _, errors = validate_params_against_signature(FACTORY.registry.get_model(name), params)
    assert not [e for e in errors if e.startswith("Unknown parameter")]


@pytest.mark.parametrize("name", SERVED)
def test_the_shipped_hyperparameters_build_every_served_model(name):
    # A required argument without a default (AttentiveFP num_timesteps, GraphUNet depth) the
    # shipped configuration lacks stops every run of the model at its build
    model_class = FACTORY.registry.get_model(name)
    if get_model_capabilities(model_class, {}).requires_positions and not pyg_typing.WITH_RADIUS:
        pytest.skip("needs pyg-lib's radius operation, absent here")
    for task in sorted(FACTORY.registry.get_metadata(name).supported_tasks):
        try:
            FACTORY.create_model_with_info(
                name=name,
                hyperparameters=dict(SHIPPED),
                task_type=task,
                sample_data=_sample(),
                # the class count data preparation makes for a classification
                num_classes_override=2 if task_spec(task).is_classification else None,
            )
        except HyperparameterError as error:
            pytest.fail(f"{name} for {task}: {error}")
        except (ModelValidationError, DataCompatibilityError):
            # Refused for this task or this sample graph: refusals have their own tests
            continue


def test_conv_classes_are_read_from_the_constructor():
    assert conv_layer_classes(pyg_models.GCN)[0].__name__ == "GCNConv"
    assert {c.__name__ for c in conv_layer_classes(pyg_models.GAT)} == {"GATConv", "GATv2Conv"}
    assert conv_layer_classes(pyg_models.EdgeCNN)[0].__name__ == "EdgeConv"
    assert conv_layer_classes(pyg_models.NeuralFingerprint)[0].__name__ == "MFConv"
    assert conv_layer_classes(pyg_models.MLP) == ()


def test_each_model_accepts_its_own_conv_keys_only():
    assert {"add_self_loops", "normalize"} <= conv_kwargs(pyg_models.GCN)
    assert "normalize" not in conv_kwargs(pyg_models.GAT) and "heads" in conv_kwargs(pyg_models.GAT)
    assert "add_self_loops" not in conv_kwargs(pyg_models.GraphSAGE)
    assert {"aggregators", "scalers", "deg"} <= conv_kwargs(pyg_models.PNA)
    assert not {"add_self_loops", "normalize"} & conv_kwargs(pyg_models.EdgeCNN)
    assert not {"add_self_loops", "normalize"} & conv_kwargs(pyg_models.NeuralFingerprint)
    assert conv_kwargs(pyg_models.MLP) == frozenset()


def _build(name: str, **overrides):
    hyperparameters = {
        key: SHIPPED[key] for key in ("hidden_channels", "num_layers", "dropout") if key in SHIPPED
    }
    # No sample graph sizes the output: its width is given
    hyperparameters.update(
        in_channels=8,
        out_channels=1,
        add_self_loops=SHIPPED["add_self_loops"],
        normalize=SHIPPED["normalize"],
    )
    hyperparameters.update(overrides)
    return FACTORY.create_model_with_info(
        name=name, hyperparameters=hyperparameters, task_type="graph_regression"
    )


@pytest.mark.parametrize("name", ["EdgeCNN", "NeuralFingerprint"])
def test_models_whose_conv_rejects_gcn_keys_build_with_the_shipped_configuration(name, caplog):
    with caplog.at_level(logging.WARNING):
        _build(name)
    assert "Signature validation warnings" not in caplog.text


def test_gcn_receives_its_conv_keys_without_a_warning(caplog):
    with caplog.at_level(logging.WARNING):
        model, _ = _build("GCN", add_self_loops=False, normalize=False)
    assert "Signature validation warnings" not in caplog.text
    convs = [m for m in model.modules() if type(m).__name__ == "GCNConv"]
    assert convs and all(not c.add_self_loops and not c.normalize for c in convs)


def test_a_key_no_part_of_the_model_takes_is_still_reported():
    _, errors = validate_params_against_signature(pyg_models.GCN, {"in_channels": 8, "nonsense": 1})
    assert "Unknown parameter: 'nonsense'" in errors


@pytest.mark.parametrize("dataset_type", dataset_registry.list_all())
def test_a_handler_for_prediction_does_not_warn_about_targets(dataset_type, caplog):
    from milia_pipeline.config.config_containers import (
        DatasetConfig,
        FilterConfig,
        ProcessingConfig,
    )

    logger = logging.getLogger("targets")
    handler = dataset_registry.get(dataset_type).create_handler(
        DatasetConfig(dataset_type=dataset_type),
        FilterConfig(),
        ProcessingConfig(scalar_graph_targets=[]),
        logger,
    )
    with caplog.at_level(logging.WARNING, logger="targets"):
        handler.validate_configuration()
    assert "No scalar graph targets" not in caplog.text


def test_the_dataset_build_warns_without_targets(caplog):
    from types import SimpleNamespace

    from milia_pipeline.config.config_containers import ProcessingConfig
    from milia_pipeline.datasets.milia_dataset import miliaDataset

    class Stop(BaseException):  # passes the build's `except Exception` handlers unchanged
        pass

    def _stop(*args, **kwargs):
        raise Stop

    dataset = SimpleNamespace(
        logger=logging.getLogger("build"),
        raw_paths=["unused.npz"],
        _processing_config=ProcessingConfig(scalar_graph_targets=[]),
        _dataset_config=SimpleNamespace(dataset_type="DFT"),
        _load_and_prepare_data=_stop,
    )
    with caplog.at_level(logging.WARNING, logger="build"), pytest.raises(Stop):
        miliaDataset.process(dataset)
    assert "No scalar graph targets configured for DFT dataset" in caplog.text
