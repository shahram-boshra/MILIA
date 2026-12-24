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

Training objectives (``objectives.register_objective``): VGAE adds its ``kl_loss`` to the training
loss, Polynormer trains its local attention for ``local_epochs`` epochs before its global phase;
ARGA and ARGVA are refused (their adversarial training alternates two optimizers).

Export refusals (``ModelCapabilities.export_refusals``, F174): models whose ``torch.export``
capture or ONNX translation is blocked inside PyG or pyg-lib declare the format with the traced
cause and its upstream issue. Each refusal holds only while a small instance of the class still
fails to export (``_export_probes.limit_holds``), so it lifts by itself with the release that
removes the limit.

Energy + force models (out of scope, Blueprint §12): ViSNet built with ``derivative=True`` and GNNFF,
a direct force field, are refused for every task with the reason; ViSNet with ``derivative=False``
(the default), SchNet, DimeNet and DimeNetPlusPlus stay as 3D property models.
"""

from __future__ import annotations

from collections.abc import Mapping
from functools import partial
from typing import Any

from milia_pipeline.models._export_probes import limit_holds
from milia_pipeline.models.call_plan import EntryPoint, register_entry_point
from milia_pipeline.models.capabilities import (
    EVERY_TASK,
    GRAPH_TASKS,
    HEAD_LOG_PROBABILITIES,
    HEAD_NARROW_LAST_LAYER,
    HEAD_SOFTMAX_READOUT,
    NODE_TASKS,
    ExportRefusal,
    ModelCapabilities,
    OutputSpec,
    RepresentationSpec,
    register_capabilities,
    register_representation,
)
from milia_pipeline.models.objectives import (
    LossTerm,
    TrainingObjective,
    TrainingPhase,
    register_objective,
)

_PYG = "torch_geometric.nn.models"
_GRAPH_PROPERTY = OutputSpec("property", "graph", "property")
_FORCES = OutputSpec("forces", "node", "vector", width=3)
_NODE_EMBEDDING = OutputSpec("embedding", "node", "embedding")
_NODE_FEATURES = OutputSpec("features", "node", "features")


# Upstream export limits, traced with torch 2.12.1, PyG 2.8.1, pyg-lib 0.9.0 (Blueprint F174)
_RADIUS_EXPORT = (
    "torch.export cannot capture PyG's radius_graph: it reads the number of graphs from the batch "
    "vector's values (int(batch.max()) + 1, torch_geometric/nn/pool/__init__.py:37; "
    "pyg-team/pytorch_geometric#10915) and pyg-lib's radius operator has no fake kernel "
    "(pyg-team/pyg-lib#740)"
)
_GRAPH_UNET_EXPORT = (
    "torch.export cannot capture GraphUNet.augment_adj: coalesce() branches on tensor values "
    "(`if mask.all():`, torch_geometric/utils/_coalesce.py:166) and the adjacency is squared as "
    "sparse CSR tensors (pyg-team/pytorch_geometric#10914)"
)
_SGFORMER_ONNX = (
    "the ONNX translation of its captured program fails at to_dense_batch "
    "(`out[:batch_size * max_num_nodes]`, torch_geometric/utils/_to_dense_batch.py:129: a slice "
    "whose end is a data-dependent size); its .pt2 export is not affected"
)


def _export_refusals(class_name: str, reason: str, *formats: str) -> dict[str, ExportRefusal]:
    return {f: ExportRefusal(reason, applies=partial(limit_holds, class_name, f)) for f in formats}


@register_capabilities(f"{_PYG}.polynormer.Polynormer")
def _log_softmax_gnn(hyperparameters: Mapping[str, Any]) -> ModelCapabilities:
    # forward(x, edge_index, batch) -> F.log_softmax(x, dim=-1): one log-probability row per node
    return ModelCapabilities(outputs=(_NODE_FEATURES,), head=HEAD_LOG_PROBABILITIES)


@register_capabilities(f"{_PYG}.sgformer.SGFormer")
def _sgformer(hyperparameters: Mapping[str, Any]) -> ModelCapabilities:
    # As Polynormer: log-probabilities per node (sgformer.py:219)
    return ModelCapabilities(
        outputs=(_NODE_FEATURES,),
        head=HEAD_LOG_PROBABILITIES,
        export_refusals=_export_refusals("SGFormer", _SGFORMER_ONNX, "onnx"),
    )


@register_capabilities(f"{_PYG}.graph_unet.GraphUNet")
def _graph_unet(hyperparameters: Mapping[str, Any]) -> ModelCapabilities:
    # forward(x, edge_index, batch) -> one feature row per node (as its forward signature gives)
    return ModelCapabilities(
        outputs=(_NODE_FEATURES,),
        export_refusals=_export_refusals("GraphUNet", _GRAPH_UNET_EXPORT, "pt2", "onnx"),
    )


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


# Convolution layers that read edge features (custom architectures, models/builders): whether an
# instance uses ``edge_attr`` follows from how it was built (PyG 2.8.1 source). GATConv,
# GATv2Conv and TransformerConv build ``lin_edge`` only with ``edge_dim`` (gat_conv.py:175-180,
# gatv2_conv.py:182-186, transformer_conv.py:134-137); GENConv adds ``edge_attr`` to messages, as
# built with ``edge_dim`` (gen_conv.py:165-166, 231-238); GeneralConv builds ``lin_edge`` only
# with ``in_edge_channels`` (general_conv.py:115-116); CGConv's gate reads ``2 * channels + dim``
# inputs (cg_conv.py:65-66, 93-97), with edge features only when ``dim`` > 0. NNConv maps
# ``edge_attr`` to its weights (nn_conv.py:119-120); GMMConv and SplineConv read it as pseudo
# coordinates (gmm_conv.py:154, spline_conv.py:150); HEATConv requires ``edge_dim``
# (heat_conv.py:63, 83).
_CONV = "torch_geometric.nn.conv"


def _conv(accepts_edge_attr: bool) -> ModelCapabilities:
    return ModelCapabilities(outputs=(_NODE_FEATURES,), accepts_edge_attr=accepts_edge_attr)


@register_capabilities(
    f"{_CONV}.gat_conv.GATConv",
    f"{_CONV}.gatv2_conv.GATv2Conv",
    f"{_CONV}.transformer_conv.TransformerConv",
    f"{_CONV}.gen_conv.GENConv",
)
def _edge_dim_conv(hyperparameters: Mapping[str, Any]) -> ModelCapabilities:
    return _conv(hyperparameters.get("edge_dim") is not None)


@register_capabilities(f"{_CONV}.general_conv.GeneralConv")
def _general_conv(hyperparameters: Mapping[str, Any]) -> ModelCapabilities:
    return _conv(hyperparameters.get("in_edge_channels") is not None)


@register_capabilities(f"{_CONV}.cg_conv.CGConv")
def _cg_conv(hyperparameters: Mapping[str, Any]) -> ModelCapabilities:
    dim = hyperparameters.get("dim", 0)
    return _conv(isinstance(dim, int) and not isinstance(dim, bool) and dim > 0)


@register_capabilities(
    f"{_CONV}.nn_conv.NNConv",
    f"{_CONV}.gmm_conv.GMMConv",
    f"{_CONV}.spline_conv.SplineConv",
    f"{_CONV}.heat_conv.HEATConv",
)
def _edge_feature_conv(hyperparameters: Mapping[str, Any]) -> ModelCapabilities:
    return _conv(True)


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
        # the atom embedding `h = self.embedding(z)` (schnet.py:285)
        feature_entry="embedding",
        export_refusals=_export_refusals("SchNet", _RADIUS_EXPORT, "pt2", "onnx"),
    )


def _dimenet_capabilities(hyperparameters: Mapping[str, Any], class_name: str) -> ModelCapabilities:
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
        # the atom embedding of the embedding block, `x = self.emb(x)` on z (dimenet.py:146)
        feature_entry="emb.emb",
        export_refusals=_export_refusals(class_name, _RADIUS_EXPORT, "pt2", "onnx"),
    )


@register_capabilities(f"{_PYG}.dimenet.DimeNet")
def _dimenet(hyperparameters: Mapping[str, Any]) -> ModelCapabilities:
    return _dimenet_capabilities(hyperparameters, "DimeNet")


@register_capabilities(f"{_PYG}.dimenet.DimeNetPlusPlus")
def _dimenet_plus_plus(hyperparameters: Mapping[str, Any]) -> ModelCapabilities:
    return _dimenet_capabilities(hyperparameters, "DimeNetPlusPlus")


# Energy + force training (machine-learned interatomic potentials) is out of MILIA's scope
# (Blueprint §12, F78): MILIA predicts molecular properties. MLIP tools fit forces as the negative
# gradient of the energy under a combined energy/force loss (Schütt et al., SchNet,
# arXiv:1706.08566 / 1712.06113; SchNetPack `Forces`) and validate them in molecular dynamics;
# property predictors such as Chemprop have no force training.
_VISNET_DERIVATIVE = (
    "derivative=True makes ViSNet also return forces, the negative gradient of its energy with "
    "respect to the positions (torch.autograd.grad inside forward); such forces are meaningful "
    "only when energy and forces are trained together (an energy + force loss, as machine-learned "
    "interatomic potentials are fitted), which MILIA does not do: it trains and predicts one "
    "molecular property, without gradients in evaluation and prediction. Build ViSNet with "
    "derivative=False (the default) to predict the energy or another molecular property"
)
_DIRECT_FORCE_FIELD = (
    "a direct force field: its only output is per-atom forces predicted from edge embeddings, "
    "not as the gradient of an energy (Park et al., npj Comput. Mater. 7, 73 (2021)), so they are "
    "not energy-conserving (Bigi, Langer and Ceriotti, arXiv:2412.11569) and force fields are "
    "fitted and validated against energies and forces in molecular dynamics, which MILIA does not "
    "do: it predicts molecular properties"
)


@register_capabilities(f"{_PYG}.visnet.ViSNet")
def _visnet(hyperparameters: Mapping[str, Any]) -> ModelCapabilities:
    # forward(z, pos, batch) -> (y, -dy) with derivative=True, else (y, None): "y: The energies or
    # properties for each molecule", "dy: The negative derivative of energies" (per atom, 3D).
    # derivative=True: forces = -dE/dpos via torch.autograd.grad inside forward, refused. The last
    # equivariant block emits one scalar per atom (visnet.py:964-968), summed per molecule.
    derivative = bool(hyperparameters.get("derivative", False))
    return ModelCapabilities(
        outputs=(OutputSpec("energy", "graph", "property", width=1), _FORCES),
        requires_positions=True,
        uses_graph_structure=False,
        differentiates_inputs=derivative,
        refusals={EVERY_TASK: _VISNET_DERIVATIVE} if derivative else {},
        # the atom embedding of its block, `x = self.embedding(z)` (visnet.py:844)
        feature_entry="representation_model.embedding",
        export_refusals=_export_refusals("ViSNet", _RADIUS_EXPORT, "pt2", "onnx"),
    )


@register_capabilities(f"{_PYG}.gnnff.GNNFF")
def _gnnff(hyperparameters: Mapping[str, Any]) -> ModelCapabilities:
    # "directly predicts atomic forces"; forward returns scatter(force, i, dim=0) -> [num_atoms, 3]
    return ModelCapabilities(
        outputs=(_FORCES,),
        requires_positions=True,
        uses_graph_structure=False,
        refusals={EVERY_TASK: _DIRECT_FORCE_FIELD},
    )


@register_capabilities(f"{_PYG}.autoencoder.GAE")
def _embedding_model(hyperparameters: Mapping[str, Any]) -> ModelCapabilities:
    # Graph autoencoders (GAE, VGAE, ARGA, ARGVA subclass GAE) learn one embedding per node for
    # link prediction; they are not property predictors.
    return ModelCapabilities(outputs=(_NODE_EMBEDDING,))


# The embeddings come from `encode(*args, **kwargs)`, which passes its inputs to `self.encoder`
# (autoencoder.py); VGAE's samples them (reparametrization) in training and returns the mean `mu`
# in evaluation (`reparametrize`), where its forward returns the encoder's (mu, logstd).
register_entry_point(f"{_PYG}.autoencoder.GAE", EntryPoint("encode", inputs_from="encoder"))

# VGAE maximises the evidence lower bound: reconstruction plus the KL divergence of the encoder's
# posterior from the prior (Kipf & Welling 2016). `kl_loss()` reads the last `encode`'s mu and
# logstd; PyG's example adds it scaled by one over the node count (examples/autoencoder.py).
register_objective(f"{_PYG}.autoencoder.VGAE", TrainingObjective(terms=(LossTerm("kl_loss"),)))

# ARGA and ARGVA (ARGVA subclasses ARGA) regularise the encoder adversarially: a discriminator
# (`discriminator_loss`) and the encoder (`reg_loss`) have opposing losses, updated in alternate
# steps with their own optimizers (Pan et al., IJCAI 2018, Algorithm 1; PyG's
# examples/argva_node_clustering.py), which MILIA's one-optimizer Trainer does not do.
_ADVERSARIAL = (
    "an adversarially regularized autoencoder: its discriminator and encoder losses oppose each "
    "other and are minimised in alternate steps with two optimizers (Pan et al., IJCAI 2018, "
    "Algorithm 1), which MILIA's one-optimizer Trainer does not do"
)


@register_capabilities(f"{_PYG}.autoencoder.ARGA")
def _adversarial_autoencoder(hyperparameters: Mapping[str, Any]) -> ModelCapabilities:
    return ModelCapabilities(outputs=(_NODE_EMBEDDING,), refusals={EVERY_TASK: _ADVERSARIAL})


# --- refusals: classes that cannot serve a task MILIA offers (PyG 2.8.1 docs and source) ---------
# Each reason is the class's own documented role; the registry no longer offers the refused tasks
# and the factory names the reason (ModelCapabilities.refusals).
def _refused(reason: str, outputs: tuple[OutputSpec, ...] = (_NODE_FEATURES,)) -> ModelCapabilities:
    return ModelCapabilities(outputs=outputs, refusals={EVERY_TASK: reason})


_REFUSALS: dict[str, str] = {
    # forward(z, edge_index, sigmoid=True): "decodes the latent variables z into edge
    # probabilities for the given node-pairs edge_index"; no learnable parameters
    f"{_PYG}.autoencoder.InnerProductDecoder": (
        "a decoder of an encoder's latent space into edge probabilities (forward(z, "
        "edge_index)), not a model of node features; it has no learnable parameters"
    ),
    # forward(y, edge_index, mask) / forward(y_soft, y_true, mask, edge_index): post-processing
    f"{_PYG}.label_prop.LabelPropagation": (
        "label propagation: it spreads the training labels (y, mask) over one graph and has no "
        "learnable parameters"
    ),
    f"{_PYG}.correct_and_smooth.CorrectAndSmooth": (
        "a post-processing of a base predictor's soft predictions (y_soft) with the training "
        "labels and mask (y_true, mask); it has no learnable parameters"
    ),
    # forward(x, y, mask)
    f"{_PYG}.mask_label.MaskLabel": (
        "a label-embedding layer of a transductive model: its forward needs the labels and a "
        "mask (forward(x, y, mask))"
    ),
    # forward(x, pos_edge_index, neg_edge_index)
    f"{_PYG}.signed_gcn.SignedGCN": (
        "a model of signed graphs: its forward needs positive and negative edges "
        "(pos_edge_index, neg_edge_index), which molecular data does not carry"
    ),
    # forward(batch, x, edge_index, ppr_matrix)
    f"{_PYG}.lpformer.LPFormer": (
        "its forward needs a personalised PageRank matrix (ppr_matrix), which the data does not "
        "carry"
    ),
    # GPSE.from_pretrained(...); encodings precomputed (precompute_GPSE) or added by AddGPSE
    f"{_PYG}.gpse.GPSE": (
        "a pretrained positional and structural encoder (GPSE.from_pretrained), applied to a "
        "dataset as a transform (AddGPSE), not trained as a predictor"
    ),
    f"{_PYG}.gpse.GPSENodeEncoder": (
        "an encoder of GPSE encodings precomputed on the data (pestat_GPSE), a component of a "
        "model, not a predictor"
    ),
    # Layers and blocks that compose a model
    f"{_PYG}.deepgcn.DeepGCNLayer": (
        "a layer (skip connections around a given conv) that composes a model, not a model"
    ),
    f"{_PYG}.jumping_knowledge.JumpingKnowledge": (
        "a layer aggregation module: its forward takes the list of layer-wise representations "
        "(xs) of another model"
    ),
    f"{_PYG}.jumping_knowledge.HeteroJumpingKnowledge": (
        "a layer aggregation module of heterogeneous models: its forward takes the per-type "
        "layer-wise representations of another model"
    ),
    f"{_PYG}.rev_gnn.GroupAddRev": (
        "a reversible block around a given conv module that composes a model, not a model"
    ),
    f"{_PYG}.meta.MetaLayer": (
        "a meta layer that composes a graph network from user edge, node and global models and "
        "returns the updated graph (x, edge_attr, u), not a prediction"
    ),
    # Transductive: built for the nodes of one graph
    f"{_PYG}.linkx.LINKX": (
        "transductive: built for the nodes of one graph (num_nodes), not for many molecules"
    ),
    f"{_PYG}.lightgcn.LightGCN": (
        "transductive: one embedding per node of one graph (num_nodes), not for many molecules"
    ),
    f"{_PYG}.node2vec.Node2Vec": (
        "transductive: random-walk embeddings of the nodes of the one graph it is built with "
        "(edge_index)"
    ),
    f"{_PYG}.metapath2vec.MetaPath2Vec": (
        "transductive: metapath embeddings of the nodes of the one heterogeneous graph it is "
        "built with (edge_index_dict)"
    ),
    # Temporal
    f"{_PYG}.re_net.RENet": (
        "a temporal knowledge-graph model (num_nodes, num_rels, seq_len) that returns "
        "log-probabilities of entities, not molecular predictions"
    ),
    f"{_PYG}.tgn.TGNMemory": (
        "the memory module of a temporal graph network (num_nodes, message and aggregator "
        "modules), not a predictor"
    ),
    # Self-supervised wrapper
    f"{_PYG}.deep_graph_infomax.DeepGraphInfomax": (
        "a self-supervised training wrapper around a given encoder (encoder, summary and "
        "corruption modules), not a predictor"
    ),
}


def _refusal_provider(reason: str):
    def provider(hyperparameters: Mapping[str, Any]) -> ModelCapabilities:
        return _refused(reason)

    return provider


for _target, _reason in _REFUSALS.items():
    register_capabilities(_target)(_refusal_provider(_reason))


@register_capabilities(f"{_PYG}.attract_repel.ARLinkPredictor")
def _attract_repel(hyperparameters: Mapping[str, Any]) -> ModelCapabilities:
    # forward(x, edge_index) returns one sigmoid score per edge; `encode` gives the node
    # embeddings the edge wrapper decodes, so link and edge tasks are served
    reason = (
        "a link scorer: its forward returns one score per edge, not one row per atom or "
        "molecule; it serves link and edge tasks through its encode"
    )
    return ModelCapabilities(
        outputs=(_NODE_FEATURES,),
        refusals={task: reason for task in (*NODE_TASKS, *GRAPH_TASKS)},
    )


# `encode(x, *args, **kwargs)` reads the node features only and returns the attract and repel
# embeddings (attract_repel.py). A node's embedding is both, concatenated; a pair is scored by
# `decode(attract_z, repel_z, edge_index)`: the attract inner product minus the repel one
# (Peysakhovich et al., arXiv:2106.09671), split back by `attract_dim` and `repel_dim`.
register_entry_point(
    f"{_PYG}.attract_repel.ARLinkPredictor",
    EntryPoint(
        "encode",
        inputs=("x",),
        combine="concat",
        decoder="decode",
        part_widths=("attract_dim", "repel_dim"),
    ),
)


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
    # The local head's input, in the local phase it is built in (`_global` False,
    # polynormer.py:63); its global phase moves it (below).
    return RepresentationSpec("pred_local", "input", "node")


# Polynormer trains its local attention alone for a warm-up, then local and global attention
# (Deng et al., ICLR 2024, Appendix H.2: "a warm-up stage dedicated to training the local module";
# the authors' code: --local_epochs). PyG switches with `_global`; the global phase reads
# `pred_global`, whose input is the representation then. `lin_in` is built and reset but its
# forward calls it in neither phase (polynormer.py, PyG 2.8.1).
register_objective(
    f"{_PYG}.polynormer.Polynormer",
    TrainingObjective(
        idle=("lin_in",),
        phases=(
            TrainingPhase(
                "global",
                "_global",
                "local_epochs",
                RepresentationSpec("pred_global", "input", "node"),
            ),
        ),
    ),
)


@register_representation(f"{_PYG}.rect.RECT_L")
def _rect_representation(hyperparameters: Mapping[str, Any]) -> RepresentationSpec:
    # The convolution's output before `lin` (rect.py forward).
    return RepresentationSpec("lin", "input", "node")
