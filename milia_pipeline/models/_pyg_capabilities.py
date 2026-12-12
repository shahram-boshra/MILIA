"""Capabilities of PyG models whose outputs MILIA cannot read from a signature.

Each entry follows the class's own documentation and source (PyG 2.8.1); ``check_model_capabilities``
verifies them against the real outputs in ``tests/test_model_capabilities.py``. Classes not listed
here get ``default_capabilities`` (one feature row per node), which is correct for PyG's node-level
GNNs (``BasicGNN`` and its subclasses, ``PMLP``, ...).

Representations (``register_representation``, end of module) name the input of each model's
prediction head, or of its last layer, as the PyG 2.8.1 source calls it. Classes without one have
no applicability domain: DimeNet and DimeNetPlusPlus and NeuralFingerprint sum one output per
block or layer (no single site; NeuralFingerprint built with its prediction head has one, the
head's input); PMLP applies its weights by matrix product (``x @ W.t()``, no
module call) and calls one convolution per layer; GNNFF's head reads edge embeddings; LINKX is
transductive (its edge layer has one row per node of the graph it was built for, ``num_nodes``,
whatever graph it is given); the rest are layers, decoders or transductive and embedding models,
not property predictors.

Heads (``ModelCapabilities.head``): Polynormer and SGFormer end with ``log_softmax``
(polynormer.py:206, sgformer.py:219), NeuralFingerprint returns the sum over layers of
``global_add_pool(lin(x).softmax(dim=-1))`` (neural_fingerprint.py:64-68), and GIN and EdgeCNN
without ``jk`` build their last convolution's MLP as ``[in, out_channels, out_channels]`` with the
activation between (basic_gnn.py:518-519, 682-683). The factory builds them with a prediction head.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from milia_pipeline.models.capabilities import (
    HEAD_LOG_PROBABILITIES,
    HEAD_NARROW_LAST_LAYER,
    HEAD_SOFTMAX_READOUT,
    ModelCapabilities,
    OutputSpec,
    RepresentationSpec,
    register_capabilities,
    register_representation,
)

_PYG = "torch_geometric.nn.models"
_GRAPH_PROPERTY = OutputSpec("property", "graph", "property")
_FORCES = OutputSpec("forces", "node", "vector", width=3)
_NODE_EMBEDDING = OutputSpec("embedding", "node", "embedding")
_NODE_FEATURES = OutputSpec("features", "node", "features")


@register_capabilities(f"{_PYG}.polynormer.Polynormer", f"{_PYG}.sgformer.SGFormer")
def _log_softmax_gnn(hyperparameters: Mapping[str, Any]) -> ModelCapabilities:
    # forward(x, edge_index, batch) -> F.log_softmax(x, dim=-1): one log-probability row per node
    return ModelCapabilities(outputs=(_NODE_FEATURES,), head=HEAD_LOG_PROBABILITIES)


@register_capabilities(f"{_PYG}.basic_gnn.GIN", f"{_PYG}.basic_gnn.EdgeCNN")
def _mlp_conv_gnn(hyperparameters: Mapping[str, Any]) -> ModelCapabilities:
    # Without jk the last conv's MLP is [in, out_channels, out_channels] with the activation and
    # norm between; with jk every conv emits hidden_channels and `lin` maps to out_channels.
    narrow = hyperparameters.get("jk") is None and hyperparameters.get("out_channels") is not None
    return ModelCapabilities(
        outputs=(_NODE_FEATURES,), head=HEAD_NARROW_LAST_LAYER if narrow else None
    )


@register_capabilities(f"{_PYG}.basic_gnn.GAT", f"{_PYG}.basic_gnn.PNA")
def _edge_dim_gnn(hyperparameters: Mapping[str, Any]) -> ModelCapabilities:
    # BasicGNN passes edge_attr to every conv when the class sets supports_edge_attr (GAT, PNA).
    # The convs use it only when built with edge_dim: GATConv creates lin_edge and PNAConv
    # edge_encoder only then; without it GATConv ignores edge_attr and PNAConv fails on it.
    return ModelCapabilities(
        outputs=(OutputSpec("features", "node", "features"),),
        accepts_edge_attr=hyperparameters.get("edge_dim") is not None,
    )


@register_capabilities(f"{_PYG}.attentive_fp.AttentiveFP")
def _attentive_fp(hyperparameters: Mapping[str, Any]) -> ModelCapabilities:
    # forward(x, edge_index, edge_attr, batch): GRU readout over the molecule -> [num_graphs, out]
    return ModelCapabilities(outputs=(_GRAPH_PROPERTY,), accepts_edge_attr=True)


@register_capabilities(f"{_PYG}.neural_fingerprint.NeuralFingerprint")
def _neural_fingerprint(hyperparameters: Mapping[str, Any]) -> ModelCapabilities:
    # forward(x, edge_index, batch, batch_size): sum of per-layer softmax readouts -> [num_graphs, out]
    return ModelCapabilities(outputs=(_GRAPH_PROPERTY,), head=HEAD_SOFTMAX_READOUT)


@register_capabilities(f"{_PYG}.schnet.SchNet")
def _schnet(hyperparameters: Mapping[str, Any]) -> ModelCapabilities:
    # forward(z, pos, batch): interaction graph built internally (radius graph); `lin2` maps each
    # atom to one value (schnet.py:148) and the readout sums them -> [num_graphs, 1]
    return ModelCapabilities(
        outputs=(OutputSpec("property", "graph", "property", width=1),),
        requires_positions=True,
        uses_graph_structure=False,
    )


@register_capabilities(f"{_PYG}.dimenet.DimeNet")
def _dimenet(hyperparameters: Mapping[str, Any]) -> ModelCapabilities:
    # forward(z, pos, batch): each output block's `lin` maps to out_channels (dimenet.py:358, 406)
    # and the blocks are summed per molecule -> [num_graphs, out_channels]; DimeNetPlusPlus
    # subclasses DimeNet.
    width = hyperparameters.get("out_channels")
    return ModelCapabilities(
        outputs=(
            OutputSpec(
                "property", "graph", "property", width=width if isinstance(width, int) else None
            ),
        ),
        requires_positions=True,
        uses_graph_structure=False,
    )


@register_capabilities(f"{_PYG}.visnet.ViSNet")
def _visnet(hyperparameters: Mapping[str, Any]) -> ModelCapabilities:
    # forward(z, pos, batch) -> (y, -dy) with derivative=True, else (y, None): "y: The energies or
    # properties for each molecule", "dy: The negative derivative of energies" (per atom, 3D).
    # derivative=True: forces = -dE/dpos via torch.autograd.grad inside forward. The last
    # equivariant block emits one scalar per atom (visnet.py:964-968), summed per molecule.
    return ModelCapabilities(
        outputs=(OutputSpec("energy", "graph", "property", width=1), _FORCES),
        requires_positions=True,
        uses_graph_structure=False,
        differentiates_inputs=bool(hyperparameters.get("derivative", False)),
    )


@register_capabilities(f"{_PYG}.gnnff.GNNFF")
def _gnnff(hyperparameters: Mapping[str, Any]) -> ModelCapabilities:
    # "directly predicts atomic forces"; forward returns scatter(force, i, dim=0) -> [num_atoms, 3]
    return ModelCapabilities(
        outputs=(_FORCES,), requires_positions=True, uses_graph_structure=False
    )


@register_capabilities(
    f"{_PYG}.autoencoder.GAE", f"{_PYG}.node2vec.Node2Vec", f"{_PYG}.metapath2vec.MetaPath2Vec"
)
def _embedding_model(hyperparameters: Mapping[str, Any]) -> ModelCapabilities:
    # Graph autoencoders (GAE, VGAE, ARGA, ARGVA subclass GAE) and random-walk embeddings learn one
    # embedding per node for link prediction; they are not property predictors.
    return ModelCapabilities(outputs=(_NODE_EMBEDDING,))


# --- representations (input of the prediction head; PyG 2.8.1 source) ---------------------------
def _int(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


@register_representation(f"{_PYG}.basic_gnn.BasicGNN")
def _basic_gnn_representation(hyperparameters: Mapping[str, Any]) -> RepresentationSpec | None:
    # GCN, GraphSAGE, GIN, GAT, PNA, EdgeCNN. With `jk` set every layer is followed by its norm and
    # activation and `lin` maps the jumping-knowledge output to `out_channels` (basic_gnn.py:148-156,
    # 258, 272). Without it the last conv emits `out_channels` itself (basic_gnn.py:118), so its
    # input is the last hidden layer; with one layer that input is the raw features: none.
    if hyperparameters.get("jk") is not None:
        return RepresentationSpec("lin", "input", "node")
    layers = _int(hyperparameters.get("num_layers"))
    if layers is None or layers < 2:
        return None
    return RepresentationSpec("convs.-1", "input", "node")


@register_representation(f"{_PYG}.mlp.MLP")
def _mlp_representation(hyperparameters: Mapping[str, Any]) -> RepresentationSpec | None:
    # `lins` holds one Linear per layer: len(channel_list) - 1, or `num_layers` (mlp.py:111-123,
    # 151-154); the last one's input is the last hidden layer, the raw features with one layer.
    channels = hyperparameters.get("channel_list")
    if isinstance(channels, list | tuple):
        layers = len(channels) - 1
    else:
        layers = _int(hyperparameters.get("num_layers"))
    if layers is None or layers < 2:
        return None
    return RepresentationSpec("lins.-1", "input", "node")


@register_representation(f"{_PYG}.attentive_fp.AttentiveFP")
def _attentive_fp_representation(hyperparameters: Mapping[str, Any]) -> RepresentationSpec:
    # The molecule embedding after the GRU readout, before `lin2` (attentive_fp.py:162-170).
    return RepresentationSpec("lin2", "input", "graph")


@register_representation(f"{_PYG}.schnet.SchNet")
def _schnet_representation(hyperparameters: Mapping[str, Any]) -> RepresentationSpec:
    # Atom features after the interactions and `lin1`, before `lin2` and the readout (schnet.py:292-309).
    return RepresentationSpec("lin2", "input", "node")


@register_representation(f"{_PYG}.visnet.ViSNet")
def _visnet_representation(hyperparameters: Mapping[str, Any]) -> RepresentationSpec:
    # The head runs as a method call (`output_model.pre_reduce(x, v)`, visnet.py:1156), which no
    # hook sees; the scalar atom features are element 0 of `representation_model`'s output (:1155).
    return RepresentationSpec("representation_model", "output", "node", index=0)


@register_representation(f"{_PYG}.graph_unet.GraphUNet")
def _graph_unet_representation(hyperparameters: Mapping[str, Any]) -> RepresentationSpec:
    # The last up-convolution maps the full-resolution features to `out_channels` (depth >= 1).
    return RepresentationSpec("up_convs.-1", "input", "node")


@register_representation(f"{_PYG}.sgformer.SGFormer")
def _sgformer_representation(hyperparameters: Mapping[str, Any]) -> RepresentationSpec:
    # The combined attention and graph features before `fc` (sgformer.py forward).
    return RepresentationSpec("fc", "input", "node")


@register_representation(f"{_PYG}.polynormer.Polynormer")
def _polynormer_representation(hyperparameters: Mapping[str, Any]) -> RepresentationSpec:
    # The local head; `_global` is a run-time switch (False when built, polynormer.py:63) that
    # calls `pred_global` instead: the recorder then finds `pred_local` not run and refuses.
    return RepresentationSpec("pred_local", "input", "node")


@register_representation(f"{_PYG}.rect.RECT_L")
def _rect_representation(hyperparameters: Mapping[str, Any]) -> RepresentationSpec:
    # The convolution's output before `lin` (rect.py forward).
    return RepresentationSpec("lin", "input", "node")
