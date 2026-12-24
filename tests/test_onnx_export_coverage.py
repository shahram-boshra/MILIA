"""ONNX export coverage of MILIA's molecular architectures for graph-level tasks.

Each architecture is built by ``ModelFactory`` for ``graph_regression`` and exported with
``export_onnx`` on a batch of two molecules; ``export_onnx`` runs the file with ONNX Runtime on the
example and compares it with PyTorch before keeping it. Architectures whose export is blocked by an
upstream data-dependent operation declare an ONNX export refusal (``ModelCapabilities
.export_refusals``): while the limit holds, ``export_onnx`` raises ``ExportRefusedError`` with the
declared cause before any capture; when a PyG, pyg-lib or PyTorch release lifts it, the refusal
lifts by itself and the same case must export and verify like any other.
"""

from __future__ import annotations

import importlib.util

import pytest
import torch
import torch_geometric.typing as pyg_typing
from torch_geometric.data import Batch

from milia_pipeline.exceptions import ExportRefusedError
from milia_pipeline.models._graph_output import produces_graph_output
from milia_pipeline.models.capabilities import export_refusal
from milia_pipeline.models.factory.model_factory import ModelFactory
from milia_pipeline.models.post_training import convert_to_pyg

pytestmark = pytest.mark.skipif(
    not all(importlib.util.find_spec(name) for name in ("onnx", "onnxscript", "onnxruntime")),
    reason="the `onnx` extra is not installed",
)

H = {"hidden_channels": 16, "num_layers": 2, "out_channels": 2}
# radius_graph inside the model: exporting (once the refusal lifts) needs pyg-lib's radius op
NEEDS_RADIUS = frozenset({"SchNet", "DimeNet", "DimeNetPlusPlus", "ViSNet"})
# Architectures declaring an ONNX refusal while their upstream limit holds (_pyg_capabilities.py)
DECLARES_ONNX_REFUSAL = NEEDS_RADIUS | {"GraphUNet", "SGFormer"}
H3D = {"hidden_channels": 16}
CASES = [
    ("GCN", H, ()),
    ("GAT", H, ()),
    ("GIN", H, ()),
    ("GraphSAGE", H, ()),
    ("EdgeCNN", H, ()),
    ("PNA", H, ()),
    ("MLP", H, ()),
    ("PMLP", {**H, "norm": False}, ()),
    ("Polynormer", {"hidden_channels": 16, "out_channels": 2, "local_epochs": 1}, ()),
    ("AttentiveFP", {**H, "num_timesteps": 2, "edge_dim": "from_data"}, ()),
    ("NeuralFingerprint", H, ()),
    (
        "GraphUNet",
        {"hidden_channels": 16, "out_channels": 2, "depth": 2},
        (),
    ),
    ("SGFormer", {"hidden_channels": 16, "out_channels": 2}, ()),
    ("SchNet", {**H3D, "num_filters": 16, "num_interactions": 2}, ()),
    (
        "DimeNet",
        {
            **H3D,
            "out_channels": 2,
            "num_blocks": 2,
            "num_bilinear": 4,
            "num_spherical": 4,
            "num_radial": 4,
        },
        (),
    ),
    ("ViSNet", {**H3D, "num_layers": 2}, ()),
    (
        "DimeNetPlusPlus",
        {
            **H3D,
            "out_channels": 2,
            "num_blocks": 2,
            "int_emb_size": 8,
            "basis_emb_size": 4,
            "out_emb_channels": 16,
            "num_spherical": 4,
            "num_radial": 4,
        },
        (),
    ),
]


@pytest.fixture(scope="module")
def molecules():
    gen = torch.Generator().manual_seed(0)
    graphs = [convert_to_pyg(s, format="smiles") for s in ("CCO", "c1ccccc1O", "CC(=O)O")]
    for g in graphs:
        g.z = torch.randint(1, 10, (g.num_nodes,), generator=gen)
        g.pos = torch.randn(g.num_nodes, 3, generator=gen) * 1.5
    return graphs


@pytest.mark.parametrize(
    ("name", "hyperparameters"),
    [pytest.param(name, hp, marks=marks, id=name) for name, hp, marks in CASES],
)
def test_graph_regression_model_exports(name, hyperparameters, molecules, tmp_path):
    from milia_pipeline.models.deployment.onnx_export import export_onnx

    hp = dict(hyperparameters)
    if hp.get("edge_dim") == "from_data":
        hp["edge_dim"] = molecules[0].edge_attr.size(1)
    torch.manual_seed(0)
    model = (
        ModelFactory()
        .create_model(
            name=name, hyperparameters=hp, task_type="graph_regression", sample_data=molecules[0]
        )
        .eval()
    )
    target, example = tmp_path / f"{name}.onnx", Batch.from_data_list(molecules[:2])
    declared = export_refusal(model, "onnx")
    if declared is not None:
        assert name in DECLARES_ONNX_REFUSAL, f"unexpected ONNX refusal: {declared}"
        with pytest.raises(ExportRefusedError, match=f"ONNX export refused: {name}: "):
            export_onnx(model, target, example)
        assert not target.exists()
        return
    if name in NEEDS_RADIUS and not pyg_typing.WITH_RADIUS:
        pytest.skip("the refusal lifted; radius_graph needs pyg-lib with the radius op")
    path = export_onnx(model, target, example)
    assert path.exists()


@pytest.mark.parametrize("name", ["AttentiveFP", "NeuralFingerprint"])
def test_built_in_readout_models_declare_graph_output(name, molecules):
    hp = (
        dict(H, num_timesteps=2, edge_dim=molecules[0].edge_attr.size(1))
        if name == "AttentiveFP"
        else H
    )
    wrapper = ModelFactory().create_model(
        name=name, hyperparameters=hp, task_type="graph_regression", sample_data=molecules[0]
    )
    # declared by the capabilities the factory attached, not inferred from the output's rows
    assert produces_graph_output(wrapper.model)
    assert not produces_graph_output(
        ModelFactory()
        .create_model(
            name="GCN", hyperparameters=H, task_type="graph_regression", sample_data=molecules[0]
        )
        .model
    )
