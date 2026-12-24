"""Whether an upstream export limit still holds in the installed libraries.

A model whose export is blocked by PyG, pyg-lib or PyTorch declares an ``ExportRefusal``
(``ModelCapabilities.export_refusals``) with the cause and where it is tracked upstream. Its
``applies`` is :func:`limit_holds` for that class: a small instance of the same PyG class is built
here and exported the way MILIA exports (``models/deployment/_graph_capture.py``: ``torch.export``
strict, then non-strict, with dynamic node and edge counts; for ONNX, the translation of the
captured program as well). While that fails, the limit holds and the exporters refuse with the
declared reason; once a release removes the limit, the probe exports, the refusal lifts by itself
and the model is exported and verified as any other.

Each probe runs once per process and format (cached) and only when an export of such a model is
requested.
"""

from __future__ import annotations

import contextlib
import functools
import io
import logging
from collections.abc import Callable

import torch

from milia_pipeline.models.capabilities import EXPORT_FORMATS

logger = logging.getLogger(__name__)

__all__ = ["PROBED_CLASSES", "limit_holds"]


def _molecules(features: int):
    """Two small molecules as a PyG batch: node features, ring edges, atomic numbers, positions."""
    from torch_geometric.data import Batch, Data

    generator = torch.Generator().manual_seed(0)
    graphs = []
    for atoms in (5, 7):
        ring = torch.arange(atoms)
        edges = torch.stack([ring, (ring + 1) % atoms])
        graphs.append(
            Data(
                x=torch.randn(atoms, features, generator=generator),
                edge_index=torch.cat([edges, edges.flip(0)], dim=1),
                z=torch.randint(1, 9, (atoms,), generator=generator),
                pos=torch.randn(atoms, 3, generator=generator) * 1.5,
            )
        )
    return Batch.from_data_list(graphs)


def _schnet():
    from torch_geometric.nn.models import SchNet

    return SchNet(hidden_channels=8, num_filters=8, num_interactions=1, num_gaussians=8)


def _dimenet():
    from torch_geometric.nn.models import DimeNet

    return DimeNet(
        hidden_channels=8,
        out_channels=1,
        num_blocks=1,
        num_bilinear=2,
        num_spherical=2,
        num_radial=2,
    )


def _dimenet_plus_plus():
    from torch_geometric.nn.models import DimeNetPlusPlus

    return DimeNetPlusPlus(
        hidden_channels=8,
        out_channels=1,
        num_blocks=1,
        int_emb_size=4,
        basis_emb_size=2,
        out_emb_channels=8,
        num_spherical=2,
        num_radial=2,
    )


def _visnet():
    from torch_geometric.nn.models import ViSNet

    return ViSNet(hidden_channels=8, num_heads=2, num_layers=1, num_rbf=8)


def _graph_unet():
    from torch_geometric.nn.models import GraphUNet

    return GraphUNet(4, 8, 1, depth=1)


def _sgformer():
    from torch_geometric.nn.models import SGFormer

    return SGFormer(4, 8, 1, trans_num_layers=1, gnn_num_layers=1)


# PyG class name -> a small instance of it (with ``_molecules(4)`` as its example)
PROBED_CLASSES: dict[str, Callable[[], torch.nn.Module]] = {
    "SchNet": _schnet,
    "DimeNet": _dimenet,
    "DimeNetPlusPlus": _dimenet_plus_plus,
    "ViSNet": _visnet,
    "GraphUNet": _graph_unet,
    "SGFormer": _sgformer,
}


@functools.cache
def limit_holds(class_name: str, export_format: str) -> bool:
    """Whether a small instance of PyG ``class_name`` still cannot be exported to ``export_format``.

    A failure to build the instance (a missing optional backend, such as pyg-lib's radius for
    the 3D models) also means the limit holds. The cause is logged at debug level.
    """
    if export_format not in EXPORT_FORMATS:
        raise ValueError(f"export_format must be one of {EXPORT_FORMATS}, got {export_format!r}")
    from milia_pipeline.models.deployment._graph_capture import capture, prepare

    try:
        torch.manual_seed(0)
        model = PROBED_CLASSES[class_name]().eval()
        module, args, names, dynamic = prepare(model, _molecules(4))
        # TorchDynamo and the ONNX exporter print progress and partial graphs: not the caller's
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            program = capture(module, args, dynamic, f"{class_name} export probe")
            if export_format == "onnx":
                torch.onnx.export(
                    program, args, None, dynamo=True, input_names=list(names), verbose=False
                )
    except Exception as error:  # noqa: BLE001 - any failure is the answer: the limit holds
        logger.debug(f"{class_name} {export_format} export probe: {type(error).__name__}: {error}")
        return True
    logger.info(f"{class_name} now exports to {export_format}: its declared export refusal lifts")
    return False
