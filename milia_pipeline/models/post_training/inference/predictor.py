"""
Predictor

PyG-compatible inference for molecular graphs.
Handles batching, device management, and output formatting.

Dependency Injection Pattern:
- All path resolution requires explicit `working_root_dir: Path` parameter
- No hidden config loading (Service Locator anti-pattern removed)
- Follows CallbackFactory pattern from models/training/callbacks.py

Author: MILIA Team
Version: 1.1.0
"""

from __future__ import annotations

import contextlib
import logging
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
import torch.nn as nn
from torch_geometric.data import Batch, Data
from torch_geometric.loader import DataLoader

from milia_pipeline.models._batch_input import consumes_batch
from milia_pipeline.models.capabilities import attached_capabilities, output_level
from milia_pipeline.models.edge_rows import (
    molecule_pair_rows,
    pair_outputs,
    pair_scores,
    scored_pairs,
)
from milia_pipeline.models.input_contract import (
    DATASET,
    IDENTIFIER,
    STRUCTURE,
    InputContract,
    dataset_construction_refusal,
    input_contract,
    model_requires_positions,
)
from milia_pipeline.models.post_training.applicability_domain import (
    OUTSIDE_DOMAIN_NOTE,
    DomainResult,
    assess_domain,
)
from milia_pipeline.models.representation import (
    RepresentationUnavailableError,
    molecule_blocks,
    recording_representation,
)
from milia_pipeline.models.training.module_utils import unwrap_compiled
from milia_pipeline.models.training.target_scaling import unscale_outputs, unscale_spread

if TYPE_CHECKING:
    import numpy
    from torch_geometric.data import Dataset

logger = logging.getLogger(__name__)


#: Columns of a prediction file that report the applicability domain (``save_predictions``)
DOMAIN_COLUMNS = ("ad_score", "ad_p_value", "in_domain")
#: Suffix of the domain sidecar of an npy/pt prediction file (owner decision C4)
DOMAIN_SIDECAR_SUFFIX = ".domain.json"


def _domain_values(domain: DomainResult) -> tuple[Any, Any, Any]:
    """The per-molecule lists behind :data:`DOMAIN_COLUMNS` (``None`` when not available)."""
    return domain.scores, domain.p_values, domain.in_domain


def write_domain_sidecar(output_path: str | Path, domain: DomainResult) -> Path:
    """Write ``<output>.domain.json`` beside a prediction file whose format holds no columns.

    The sidecar holds the :class:`DomainResult` (molecules in the prediction array's order), the
    prediction file's name and its SHA-256, so the pair cannot be mismatched (strict JSON, RFC 8259).
    """
    import hashlib
    import json

    output = Path(output_path)
    digest = hashlib.sha256()
    with output.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    sidecar = output.with_name(output.name + DOMAIN_SIDECAR_SUFFIX)
    payload = {
        "output_file": output.name,
        "output_sha256": digest.hexdigest(),
        "domain": domain.model_dump(),
    }
    sidecar.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    return sidecar


@dataclass
class _Pass:
    """One forward pass (:meth:`Predictor._run`): the model's output, the ensemble's member spread,
    and the representation per molecule or why it could not be taken."""

    output: torch.Tensor
    spread: torch.Tensor | None = None
    blocks: list[torch.Tensor] | None = None
    unavailable: str | None = None


def _num_graphs(data: Data | Batch) -> int:
    return int(getattr(data, "num_graphs", 1) or 1)


class _DomainCollector:
    """The representation of a prediction call's molecules, gathered pass by pass, then scored
    against the checkpoint's record (:func:`assess_domain`)."""

    def __init__(self, record: dict[str, Any] | None, active: bool):
        self.record = record
        self.active = active
        self.columns: list[list[torch.Tensor]] | None = None
        self.unavailable: str | None = None

    def add(self, run: _Pass) -> None:
        if not self.active or self.unavailable is not None:
            return
        if run.unavailable is not None or run.blocks is None:
            self.unavailable = run.unavailable or "no representation taken"
            return
        if self.columns is None:
            self.columns = [[] for _ in run.blocks]
        for column, values in zip(self.columns, run.blocks, strict=True):
            column.append(values)

    def result(self) -> DomainResult:
        if not self.active:
            return assess_domain(self.record)
        if self.unavailable is not None:
            return assess_domain(self.record, unavailable=self.unavailable)
        blocks = [torch.cat(column) for column in self.columns] if self.columns else None
        if blocks is None:
            return assess_domain(self.record, unavailable="no molecules")
        return assess_domain(self.record, blocks)


class Predictor:
    """
    PyG-compatible predictor for molecular graphs.

    Unlike deployment_strategies.py predict() which expects torch.Tensor,
    this handles PyG Data objects correctly.

    Dependency Injection Pattern:
    - Requires explicit working_root_dir: Path parameter
    - No hidden config loading
    - Follows CallbackFactory pattern from models/training/callbacks.py

    Usage:
        # Caller computes working_root_dir from config
        working_root_dir = Path(config['global_paths']['working_root_dir']).expanduser()

        # From checkpoint with explicit working_root_dir
        predictor = Predictor.from_checkpoint(
            "checkpoints/model.pt",
            working_root_dir=working_root_dir
        )

        # Single prediction
        prediction = predictor.predict(data)

        # Batch prediction
        predictions = predictor.predict_batch(dataset)

        # Save predictions
        predictor.save_predictions(predictions, "results.pt")
    """

    def __init__(
        self,
        model: nn.Module,
        working_root_dir: Path,
        device: torch.device | None = None,
        task_type: str | None = None,
        model_info: dict[str, Any] | None = None,  # FIX 19: NEW PARAMETER
        calibration: dict[str, Any] | None = None,
        target_scaler: dict[str, Any] | None = None,
        output_names: list[str] | None = None,
        applicability_domain: dict[str, Any] | None = None,
    ):
        """
        Initialize predictor.

        Args:
            model: PyTorch model (should be in eval mode)
            working_root_dir: Base directory for resolving relative paths.
                              Must be provided explicitly (Dependency Injection).
            device: Target device
            task_type: Task type for output formatting
            model_info: Model metadata including featurization config from checkpoint
            calibration: The checkpoint's conformal calibration (``post_training/conformal.py``),
                which :meth:`predict_with_intervals` needs
            target_scaler: The checkpoint's training-split target scaler
                (``training/target_scaling.py``); predictions are unscaled with it, so they are
                in the targets' own units
            output_names: Names of the model's outputs in order (the checkpoint's
                ``run_info.targets.names``); :meth:`save_predictions` names its columns with them
            applicability_domain: The checkpoint's applicability-domain record
                (``post_training/applicability_domain.py``; ``None``: not recorded), which the
                prediction methods' ``domain=True`` scores molecules against

        Every forward pass of this predictor runs under one lock (:meth:`_run`): attaching the
        recording hooks, the forward and reading what they recorded are one step, so requests
        served from threads (``serving.py``) never see each other's hooks or member outputs.
        """
        self.model = model
        self.applicability_domain = applicability_domain
        self._capture_lock = threading.Lock()
        self.output_names = list(output_names) if output_names else None
        self.calibration = calibration
        self.target_scaler = target_scaler
        self._working_root_dir = Path(working_root_dir).expanduser().resolve()
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.task_type = task_type

        # ====================================================================
        # FIX 19: STORE model_info FOR FEATURIZATION CONFIG ACCESS
        # ====================================================================
        # DYNAMIC: Stores whatever model_info is passed from checkpoint
        # PRODUCTION-READY: Enables access to structural_features_config
        # FUTURE-PROOF: Works with any model_info structure
        # ====================================================================
        self.model_info = model_info or {}
        # The rebuilt training pre-transform (prepare_inputs), built on first use
        self._input_transform: Any = None
        self._input_transform_loaded = False
        self._input_contract: InputContract | None = None
        self._structure_builder: Any = None  # built on first use (prepare_structures)

        # Ensure model is on correct device and in eval mode
        self.model.to(self.device)
        self.model.eval()

    # ========================================================================
    # FIX 19: PROPERTY FOR FEATURIZATION CONFIG ACCESS
    # ========================================================================
    # DYNAMIC: Returns whatever structural_features_config is in model_info
    # PRODUCTION-READY: Provides clean API for accessing featurization config
    # FUTURE-PROOF: Works with any model_info/data_info structure
    # ========================================================================
    @property
    def structural_features_config(self) -> dict[str, Any] | None:
        """
        Get structural features config from checkpoint for featurization.

        Returns:
            Dict with 'atom' and 'bond' feature lists, or None if not available.

        Example:
            >>> predictor = Predictor.from_checkpoint("model.pt", working_root_dir=Path("."))
            >>> config = predictor.structural_features_config
            >>> if config:
            ...     print(f"Atom features: {config.get('atom', [])}")
        """
        if self.model_info:
            data_info = self.model_info.get("data_info", {})
            return data_info.get("structural_features_config")
        return None

    @property
    def input_transforms(self) -> dict[str, Any] | None:
        """The checkpoint's record of the training pre-transforms (``pre_transform_record.py``).

        ``None``: the dataset had none, or the checkpoint predates the record
        (:attr:`records_input_transforms` tells the two apart).
        """
        return (self.model_info.get("data_info") or {}).get("input_transforms")

    @property
    def featurization_kwargs(self) -> dict[str, Any]:
        """Converter options that reproduce the training graphs' representation.

        ``{"add_hydrogens": True}`` when the training graphs held hydrogens
        (``data_info.explicit_hydrogens``, ``molecules/featurization_record.py``); pass them to
        ``convert_to_pyg`` / ``convert_sdf_to_pyg_list`` with the structural features config.
        """
        if (self.model_info.get("data_info") or {}).get("explicit_hydrogens"):
            return {"add_hydrogens": True}
        return {}

    @property
    def qm_input_features(self) -> list[str]:
        """Structural features the model took from its dataset's QM data (none: ``[]``)."""
        return list((self.model_info.get("data_info") or {}).get("qm_input_features") or [])

    @property
    def input_contract(self) -> InputContract:
        """The input kinds the model accepts (``models/input_contract.py``), from its checkpoint."""
        if self._input_contract is None:
            self._input_contract = input_contract(
                self.model_info.get("data_info"),
                requires_positions=model_requires_positions(self.model),
            )
        return self._input_contract

    @property
    def records_input_transforms(self) -> bool:
        """Whether the checkpoint says which pre-transforms its training graphs went through."""
        return "input_transforms" in (self.model_info.get("data_info") or {})

    def require_dataset(self, dataset_type: str | None) -> None:
        """Refuse predicting from a processed dataset of ``dataset_type`` the model cannot read.

        Its graphs are built as this MILIA builds them; a model whose training molecules were
        built otherwise is refused (``input_contract.dataset_construction_refusal``; a checkpoint
        without ``molecule_creation`` is judged by ``dataset_type``'s registered strategy).

        Raises:
            ConfigurationError: The reason, and the kinds the model accepts.
        """
        contract = self.input_contract
        reason = contract.refused.get(DATASET) or dataset_construction_refusal(
            self.model_info.get("data_info"), dataset_type
        )
        if reason is not None:
            InputContract({**contract.refused, DATASET: reason}).require(DATASET)

    def prepare_inputs(self, graphs: list[Data], indices: list[int] | None = None) -> list[Data]:
        """Check graphs featurized from raw inputs against the training filters, then transform them.

        Training molecules passed the dataset's structural filters (``data_info.input_filters``)
        and then its ``pre_transform`` when the dataset was processed; a graph built at inference
        (``convert_to_pyg``) has done neither. Call this on every such graph before predicting,
        and never on graphs taken from a processed dataset (they already passed both).

        Args:
            indices: The graphs' positions in their request, for refusals (default ``0, 1, ...``).

        Raises:
            ConfigurationError: The model does not accept identifier inputs
                (:attr:`input_contract`: QM inputs from its dataset, atomic positions, or a
                checkpoint without the records featurization must reproduce); or the recorded
                pipeline cannot be rebuilt (``load_input_transform``).
            InputRefusedError: Inputs outside the training filters, each with its reason; none is
                returned then.
        """
        self.input_contract.require(IDENTIFIER)
        refusals = self._filter_refusals(graphs, indices)
        if refusals:
            from milia_pipeline.exceptions import InputRefusedError

            raise InputRefusedError(refusals)
        return self._apply_input_transform(graphs)

    def _filter_refusals(self, graphs: list[Data], indices: list[int] | None) -> list[Any]:
        """``(index, reason)`` of graphs outside ``data_info.input_filters`` (OECD principle 3)."""
        from milia_pipeline.molecules.molecule_filters import input_filter_refusals

        record = (self.model_info.get("data_info") or {})["input_filters"]
        return input_filter_refusals(graphs, record, indices)

    def prepare_structures(
        self, structures: list[Any], indices: list[int] | None = None
    ) -> list[Data]:
        """Build structure inputs as the training dataset built its molecules, then transform them.

        Each structure (``molecules.structure_inputs.StructureInput``: atomic numbers, coordinates
        in ångström, charge, identifier) is built with the checkpoint's ``molecule_creation`` and
        featurization records, checked against the training filters, and goes through the training
        pre-transforms, so a structure taken from the training data gives its training graph.

        Args:
            indices: The structures' positions in their request, for refusals (default
                ``0, 1, ...``).

        Raises:
            ConfigurationError: The model does not accept structure inputs (:attr:`input_contract`).
            StructureInputError: Structures refused (each with its reason: no charge for
                coordinate-based creation, a charge the model was not trained on, no identifier for
                identifier-based creation, a molecule that cannot be built, outside the training
                filters); none is returned then.
        """
        from milia_pipeline.exceptions import StructureInputError

        self.input_contract.require(STRUCTURE)
        if self._structure_builder is None:
            from milia_pipeline.molecules.structure_inputs import StructureBuilder

            data_info = self.model_info.get("data_info") or {}
            self._structure_builder = StructureBuilder(
                data_info["molecule_creation"], data_info.get("structural_features_config")
            )
        indices = list(range(len(structures))) if indices is None else list(indices)
        graphs, built, refusals = [], [], []
        for index, structure in zip(indices, structures, strict=True):
            try:
                graphs.append(self._structure_builder.build_one(structure, index))
                built.append(index)
            except StructureInputError as error:
                refusals.extend(error.refusals)
        refusals.extend(self._filter_refusals(graphs, built))
        if refusals:
            raise StructureInputError(sorted(refusals))
        return self._apply_input_transform(graphs)

    def _apply_input_transform(self, graphs: list[Data]) -> list[Data]:
        """The training pre-transforms (``data_info.input_transforms``) applied to ``graphs``."""
        if not self._input_transform_loaded:
            from milia_pipeline.transformations.pre_transform_record import load_input_transform

            self._input_transform = load_input_transform(self.input_transforms)
            self._input_transform_loaded = True
        if self._input_transform is None:
            return list(graphs)
        return [self._input_transform(graph) for graph in graphs]

    def _resolve_path(self, path: str | Path, create_parents: bool = False) -> Path:
        """
        Resolve path against working_root_dir.

        Args:
            path: Path to resolve (absolute paths returned as-is)
            create_parents: If True, create parent directories

        Returns:
            Resolved absolute path
        """
        path = Path(path).expanduser()
        result = path.resolve() if path.is_absolute() else (self._working_root_dir / path).resolve()

        if create_parents:
            result.parent.mkdir(parents=True, exist_ok=True)

        return result

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str | Path,
        working_root_dir: Path,
        device: torch.device | None = None,
        **loader_kwargs,
    ) -> Predictor:
        """
        Create predictor from checkpoint.

        Dependency Injection: Requires explicit working_root_dir parameter.

        Args:
            checkpoint_path: Path to model checkpoint.
                             - Relative paths resolved against working_root_dir
                             - Searches default checkpoint directory
            working_root_dir: Base directory for resolving relative paths.
                              Must be provided explicitly (Dependency Injection).
            device: Target device
            **loader_kwargs: Additional args for ModelLoader

        Returns:
            Predictor instance

        Example:
            >>> # Caller computes working_root_dir from config
            >>> working_root_dir = Path(config['global_paths']['working_root_dir']).expanduser()
            >>>
            >>> # Using relative path
            >>> predictor = Predictor.from_checkpoint(
            ...     "checkpoints/best_model.pt",
            ...     working_root_dir=working_root_dir
            ... )
        """
        from ..checkpoint.checkpoint_manager import CheckpointManager
        from .model_loader import ModelLoader

        # Create CheckpointManager for path resolution
        cm = CheckpointManager(working_root_dir=working_root_dir)
        resolved_path = cm._resolve_checkpoint_path(checkpoint_path)

        # Load model
        model, model_info = ModelLoader.load_from_checkpoint(
            checkpoint_path=resolved_path,
            working_root_dir=working_root_dir,
            device=device,
            **loader_kwargs,
        )

        # Get task_type from checkpoint
        checkpoint = cm.load(resolved_path)
        hyper_params = checkpoint.get("hyper_parameters", {})
        task_type = hyper_params.get("task_type")

        # FIX 19: Pass model_info to __init__ (contains data_info with structural_features_config)
        return cls(
            model=model,
            working_root_dir=working_root_dir,
            device=device,
            task_type=task_type,
            model_info=model_info,  # FIX 19: Pass model_info for featurization config access
            calibration=checkpoint.get("calibration"),
            target_scaler=checkpoint.get("target_scaler"),
            output_names=((checkpoint.get("run_info") or {}).get("targets") or {}).get("names"),
            applicability_domain=checkpoint.get("applicability_domain"),
        )

    def predict(
        self, data: Data | Batch, return_numpy: bool = False
    ) -> torch.Tensor | numpy.ndarray:
        """
        Make prediction on PyG Data or Batch.

        Args:
            data: PyG Data object or Batch
            return_numpy: If True, return numpy array

        Returns:
            Predictions tensor or numpy array

        Example:
            >>> data = Data(x=node_features, edge_index=edge_index)
            >>> prediction = predictor.predict(data)
        """
        # Move data to device
        data = data.to(self.device)

        # Run inference; in the targets' own units when the model was trained on standardized
        # targets
        output = unscale_outputs(self._run(data).output, self.target_scaler)

        # Post-process based on task type
        output = self._postprocess(output, data)

        if return_numpy:
            return output.cpu().numpy()
        return output

    @property
    def scores_domain(self) -> bool:
        """The checkpoint records an available, calibrated applicability domain, so ``domain=True``
        takes the representation in the prediction's own forward pass."""
        record = self.applicability_domain
        return bool(
            record and record.get("available") and record.get("calibration_scores") is not None
        )

    @torch.no_grad()
    def _run(
        self, data: Data | Batch, *, members: bool = False, representation: bool = False
    ) -> _Pass:
        """One forward pass under the predictor's lock (see :meth:`__init__`).

        Args:
            members: Record the output ensemble's member outputs (``conformal.recording_members``)
                and return their spread (in the model's own units).
            representation: Take the representation (``models/representation.py``) and return
                it per molecule (CPU), or why it could not be taken.
        """
        from ..conformal import member_spread, recording_members

        with self._capture_lock, contextlib.ExitStack() as stack:
            ensemble = stack.enter_context(recording_members(self.model)) if members else None
            recorder, reason = None, None
            if representation:
                try:
                    recorder = stack.enter_context(recording_representation(self.model))
                except RepresentationUnavailableError as error:
                    reason = error.reason
            output = self._forward(
                data,
                model=recorder.model if recorder is not None else None,
                before_call=recorder.reset if recorder is not None else None,
            )
            spread = member_spread(ensemble) if members else None
            blocks = None
            if recorder is not None:
                try:
                    blocks = [
                        values.detach().cpu()
                        for values in molecule_blocks(
                            recorder.take(), getattr(data, "batch", None), _num_graphs(data)
                        )
                    ]
                except RepresentationUnavailableError as error:
                    reason = error.reason
        return _Pass(output, spread, blocks, reason)

    def _forward(
        self,
        data: Data | Batch,
        model: nn.Module | None = None,
        before_call: Callable[[], None] | None = None,
    ) -> torch.Tensor:
        """
        Forward pass handling PyG-specific attributes.

        ``model`` (default :attr:`model`) is the module called and introspected: the
        representation recorder's eager module when the representation is taken. ``before_call``
        runs before each call of the model, the fallback convention's included, so a convention
        that fails with ``TypeError`` after a hooked site ran leaves nothing recorded (the
        recorder's ``reset``; as ``Trainer._forward_pass``).

        =======================================================================
        FIX 23: DYNAMIC FORWARD SIGNATURE INTROSPECTION
        FIX 25: 3D MOLECULAR MODEL SUPPORT (SchNet, DimeNet, PaiNN, etc.)
        =======================================================================
        DYNAMIC: Uses Python's inspect module to introspect the model's forward
                 signature at runtime, detecting whether the model is a standard
                 GNN (x, edge_index, ...) or a 3D molecular model (z, pos, batch).
        PRODUCTION-READY: Handles all PyG model types including:
                          - Standard GNNs: GCN, GAT, GraphSAGE, GIN, etc.
                          - 3D Molecular Models: SchNet, DimeNet, PaiNN, EGNN, etc.
                          - Custom models and wrappers
        FUTURE-PROOF: Works with any model by introspecting its actual forward
                      signature, including future PyG models with new parameters.
        =======================================================================

        3D Molecular Models Detection:
        - These models use forward(z, pos, batch) instead of forward(x, edge_index, ...)
        - z: Atomic numbers tensor [num_atoms]
        - pos: 3D atomic positions tensor [num_atoms, 3]
        - batch: Batch assignment tensor [num_atoms]
        - Examples: SchNet, DimeNet, DimeNetPlusPlus, PaiNN, EGNN, ViSNet, etc.

        Evidence from PyG documentation:
        https://pytorch-geometric.readthedocs.io/en/latest/generated/torch_geometric.nn.models.SchNet.html
        - forward(z: Tensor, pos: Tensor, batch: Optional[Tensor] = None) → Tensor
        =======================================================================
        """
        import inspect

        # =================================================================
        # Get the actual model (unwrap if wrapped by GraphLevelModelWrapper)
        # =================================================================
        target = self.model if model is None else model

        def call(*args: Any, **kwargs: Any) -> torch.Tensor:
            if before_call is not None:
                before_call()
            return target(*args, **kwargs)

        actual_model = target
        while hasattr(actual_model, "model") and actual_model.model is not actual_model:
            actual_model = actual_model.model

        # =================================================================
        # Introspect model's forward signature to detect model type
        # =================================================================
        try:
            sig = inspect.signature(actual_model.forward)
            params = list(sig.parameters.keys())
            valid_params = set(params)

            # =============================================================
            # FIX 25: DETECT 3D MOLECULAR MODELS
            # =============================================================
            # 3D molecular models have 'z' and 'pos' as their first parameters
            # instead of 'x' and 'edge_index'. We detect this by checking if:
            # 1. 'z' is in the first 2 parameters (atomic numbers)
            # 2. 'pos' is in the first 3 parameters (3D positions)
            # This is more robust than name-based detection (SchNet, DimeNet, etc.)
            # =============================================================
            # F73: the called model pools by graph (declares `consumes_batch`), so it gets `batch`
            # even when the model it wraps (whose signature is read here) takes none.
            batch_consumed = consumes_batch(unwrap_compiled(target))

            first_params = params[:3] if len(params) >= 3 else params
            is_3d_molecular_model = "z" in first_params and "pos" in first_params

            if is_3d_molecular_model:
                # ---------------------------------------------------------
                # 3D MOLECULAR MODEL FORWARD PATH
                # ---------------------------------------------------------
                # These models expect: forward(z, pos, batch=batch)
                # - z: Atomic numbers from data.z
                # - pos: 3D coordinates from data.pos
                # - batch: Batch assignment from data.batch
                # ---------------------------------------------------------

                # Validate required data attributes
                if not hasattr(data, "z") or data.z is None:
                    raise ValueError(
                        "3D molecular model requires 'z' (atomic numbers) in data. "
                        "Ensure your input format provides atomic numbers (e.g., XYZ file)."
                    )
                if not hasattr(data, "pos") or data.pos is None:
                    raise ValueError(
                        "3D molecular model requires 'pos' (3D coordinates) in data. "
                        "Ensure your input format provides 3D positions (e.g., XYZ file)."
                    )

                z = data.z
                pos = data.pos
                batch = getattr(data, "batch", None)

                # Build kwargs for any additional parameters the model accepts
                kwargs_3d = {}
                if batch is not None and ("batch" in valid_params or batch_consumed):
                    kwargs_3d["batch"] = batch

                # Some 3D models may accept additional parameters
                if (
                    "edge_index" in valid_params
                    and hasattr(data, "edge_index")
                    and data.edge_index is not None
                ):
                    kwargs_3d["edge_index"] = data.edge_index

                logger.debug(
                    f"3D molecular model detected. Calling forward(z, pos, ...) "
                    f"with z.shape={list(z.shape)}, pos.shape={list(pos.shape)}"
                )

                return call(z, pos, **kwargs_3d)

            # =============================================================
            # STANDARD GNN FORWARD PATH
            # =============================================================
            # These models expect: forward(x, edge_index, ...)
            # =============================================================

            # Required arguments for standard GNNs
            x = data.x
            edge_index = data.edge_index

            # Build candidate kwargs from data attributes
            candidate_kwargs = {}

            if hasattr(data, "edge_attr") and data.edge_attr is not None:
                candidate_kwargs["edge_attr"] = data.edge_attr

            if hasattr(data, "edge_weight") and data.edge_weight is not None:
                candidate_kwargs["edge_weight"] = data.edge_weight

            if hasattr(data, "batch") and data.batch is not None:
                candidate_kwargs["batch"] = data.batch

            if hasattr(data, "pos") and data.pos is not None:
                candidate_kwargs["pos"] = data.pos

            if hasattr(data, "batch_size") and data.batch_size is not None:
                candidate_kwargs["batch_size"] = data.batch_size

            # The atom pairs an edge-level model scores, when the data names them (as training
            # passes them); without them it scores the graph's edges
            if getattr(data, "edge_label_index", None) is not None:
                candidate_kwargs["edge_label_index"] = data.edge_label_index

            # Check if forward accepts **kwargs (VAR_KEYWORD)
            accepts_var_keyword = any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            )

            # Filter candidate kwargs to only those accepted by the model
            if accepts_var_keyword:
                # Model accepts **kwargs, pass all candidates
                kwargs = candidate_kwargs
            else:
                # Model has fixed signature, filter to valid params only
                kwargs = {k: v for k, v in candidate_kwargs.items() if k in valid_params}
                if batch_consumed and "batch" in candidate_kwargs:
                    kwargs["batch"] = candidate_kwargs["batch"]

            # The pairs to score are the edge decoder's argument (EdgeLevelModelWrapper), which
            # wraps the model whose signature is read above
            if "edge_label_index" in candidate_kwargs and "edge_label_index" in (
                inspect.signature(target.forward).parameters
            ):
                kwargs["edge_label_index"] = candidate_kwargs["edge_label_index"]

            # A model built without edge features (PNA/GAT without edge_dim) must not get them,
            # whatever its forward signature accepts.
            built = attached_capabilities(actual_model)
            if built is not None and not built.accepts_edge_attr:
                kwargs.pop("edge_attr", None)

            # Called directly, a model that does not read the edges (PyG MLP) gets x only;
            # through the graph-level wrapper, the wrapper drops edge_index itself.
            if (
                actual_model is target
                and built is not None
                and not built.uses_graph_structure
                and not built.requires_positions
            ):
                return call(x, **kwargs)

            # Call model with filtered kwargs
            return call(x, edge_index, **kwargs)

        except (ValueError, TypeError) as e:
            # Fallback: If signature introspection fails, try both approaches
            logger.warning(f"Signature introspection failed: {e}. Using fallback logic.")

            # Try 3D model approach first if data has z and pos but no x
            if (
                hasattr(data, "z")
                and data.z is not None
                and hasattr(data, "pos")
                and data.pos is not None
            ) and (not hasattr(data, "x") or data.x is None):
                z = data.z
                pos = data.pos
                batch = getattr(data, "batch", None)
                kwargs_3d = {"batch": batch} if batch is not None else {}
                return call(z, pos, **kwargs_3d)

            # Fallback to standard GNN approach
            x = data.x
            edge_index = data.edge_index
            kwargs = {}
            if hasattr(data, "edge_attr") and data.edge_attr is not None:
                kwargs["edge_attr"] = data.edge_attr
            if hasattr(data, "batch") and data.batch is not None:
                kwargs["batch"] = data.batch
            return call(x, edge_index, **kwargs)

    def _postprocess(self, output: torch.Tensor, data: Data | Batch) -> torch.Tensor:
        """Post-process output based on task type."""
        if (
            self.task_type
            and "classification" in self.task_type.lower()
            # For classification, return class predictions
            and output.dim() > 1
            and output.size(-1) > 1
        ):
            return output.argmax(dim=-1)
        return output

    #: Columns ``save_predictions`` writes besides the outputs (an output name may not take one).
    RESERVED_COLUMNS = (
        "input",
        "molecule",
        "atom",
        "atomic_number",
        "atom_i",
        "atom_j",
        "atomic_number_i",
        "atomic_number_j",
        *DOMAIN_COLUMNS,
    )

    @property
    def output_level(self) -> str | None:
        """What one row of the model's outputs describes (``"graph"``, ``"node"``, ``"edge"``),
        from its task type (:func:`~milia_pipeline.models.capabilities.output_level`)."""
        return output_level(self.task_type)

    @staticmethod
    def edge_pairs(data: Data) -> torch.Tensor:
        """The atom pairs an edge-level model scores in ``data`` (``[2, E]``): its
        ``edge_label_index`` when it carries one (candidate pairs, which may or may not be bonds,
        as PyG's link prediction names them), else its ``edge_index`` (each bond in both
        directions); :func:`~milia_pipeline.models.edge_rows.scored_pairs`."""
        return scored_pairs(data)

    def predict_edges(
        self,
        dataset: list[Data] | Dataset,
        batch_size: int = 32,
        intervals: bool = False,
        domain: bool = False,
    ) -> list[dict[str, Any]] | tuple[list[dict[str, Any]], DomainResult]:
        """An edge-level model's predictions: per molecule, one row per atom pair.

        The model scores directed pairs (a bond is stored in both directions); a bond or pair
        property is one value per unordered pair, so the two directions are combined
        (:mod:`~milia_pipeline.models.edge_rows`): regression values are averaged; a
        classifier's class probabilities (softmax) are averaged and the class is their argmax; a
        binary output (link prediction, a single-logit classifier) is the averaged probability
        (sigmoid). Each score is mapped to its molecule by its source atom (``batch[pairs[0]]``).

        Args:
            intervals: Add each row's split conformal interval (``"lower"``, ``"upper"``, and
                ``"std"``, the member spread, for an ensemble), from the checkpoint's
                calibration of the same rows, per molecule (``"scope": "molecule"``);
                ``edge_regression`` only.
            domain: Also return the molecules' applicability domain (:class:`DomainResult`),
                taken in the same forward passes.

        Returns:
            Per molecule, in dataset order: ``{"pairs": int array [n, 2]`` (atom indices ``i < j``,
            in the order first scored), ``"values"``: ``[n, k]`` regression outputs, ``[n]``
            class indices or ``[n, 1]`` probabilities ``}``, plus the interval arrays; with
            ``domain``, ``(molecules, domain)``.

        Raises:
            ValueError: The model is not edge-level, gives a number of rows other than the pairs
                it scores, or ``intervals`` without a per-molecule calibration.
        """
        import numpy as np

        from ..conformal import intervals as conformal_intervals

        if self.output_level != "edge":
            raise ValueError(f"predict_edges needs an edge-level model, not {self.task_type}")
        if intervals and (self.calibration or {}).get("scope") != "molecule":
            raise ValueError(
                "Intervals for an edge-level model need its calibration per molecule "
                "(edge_regression trained with a MILIA version that calibrates its rows per "
                "molecule); this checkpoint has none"
            )
        task = (self.task_type or "").lower()
        molecules: list[dict[str, Any]] = []
        collector = _DomainCollector(self.applicability_domain, domain and self.scores_domain)
        for batch in DataLoader(dataset, batch_size=batch_size, shuffle=False):
            batch = batch.to(self.device)
            run = self._run(batch, members=intervals, representation=collector.active)
            collector.add(run)
            raw = unscale_outputs(run.output, self.target_scaler)
            spread = unscale_spread(run.spread, self.target_scaler)
            columns = [pair_scores(raw, task)]
            if intervals and spread is not None:
                columns.append(spread.reshape(columns[0].shape).float())
            for pairs, means in molecule_pair_rows(batch, scored_pairs(batch), columns):
                row = {
                    "pairs": pairs.cpu().numpy().astype(np.int64),
                    "values": pair_outputs(means[0], task).cpu().numpy(),
                }
                if intervals:
                    std = means[1].cpu() if len(means) > 1 else None
                    lower, upper = conformal_intervals(means[0].cpu(), self.calibration, std)
                    row["lower"], row["upper"] = lower.numpy(), upper.numpy()
                    if std is not None:
                        row["std"] = std.numpy()
                molecules.append(row)
        return (molecules, collector.result()) if domain else molecules

    def output_labels(self, count: int) -> list[str] | None:
        """The output names for ``count`` prediction columns, or ``None`` when they cannot name them.

        The names name the columns only when there is one per column and they are unique and
        distinct from the columns written besides them (:attr:`RESERVED_COLUMNS`; a classifier's
        class index is one column for several outputs, so it stays unnamed).
        """
        names = [str(name) for name in self.output_names or []]
        if (
            len(names) != count
            or len(set(names)) != count
            or set(names) & set(self.RESERVED_COLUMNS)
        ):
            if names:
                logger.warning(
                    f"{len(names)} output names for {count} prediction columns; columns unnamed"
                )
            return None
        return names

    def predict_batch(
        self,
        dataset: list[Data] | Dataset,
        batch_size: int = 32,
        num_workers: int = 0,
        return_numpy: bool = False,
        domain: bool = False,
    ) -> torch.Tensor | numpy.ndarray | tuple[Any, DomainResult]:
        """
        Make predictions on entire dataset.

        Args:
            dataset: List of Data objects or PyG Dataset
            batch_size: Batch size for DataLoader
            num_workers: Number of worker processes
            return_numpy: If True, return numpy array
            domain: Also return the molecules' applicability domain (:class:`DomainResult`),
                taken in the same forward passes

        Returns:
            Concatenated predictions; with ``domain``, ``(predictions, domain)``

        Example:
            >>> predictions = predictor.predict_batch(test_dataset)
        """
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)

        all_predictions = []
        collector = _DomainCollector(self.applicability_domain, domain and self.scores_domain)

        for batch in loader:
            batch = batch.to(self.device)
            run = self._run(batch, representation=collector.active)
            collector.add(run)
            output = unscale_outputs(run.output, self.target_scaler)
            all_predictions.append(self._postprocess(output, batch))

        # Concatenate all predictions
        output = torch.cat(all_predictions, dim=0)

        if return_numpy:
            output = output.cpu().numpy()
        return (output, collector.result()) if domain else output

    @torch.no_grad()
    def model_outputs(
        self, dataset: list[Data] | Dataset, batch_size: int = 32, domain: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, DomainResult]:
        """The model's own outputs on ``dataset``, before unscaling and post-processing (on CPU).

        What the network computes from its inputs: standardized under target scaling, logits for a
        classifier. Reference outputs (``models/reference_outputs.py``) are compared here, so a
        tolerance means the same for every target whatever its units. With ``domain``,
        ``(outputs, domain)`` (:class:`DomainResult`, from the same forward passes).
        """
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
        collector = _DomainCollector(self.applicability_domain, domain and self.scores_domain)
        outputs = []
        for batch in loader:
            run = self._run(batch.to(self.device), representation=collector.active)
            collector.add(run)
            outputs.append(run.output.cpu())
        output = torch.cat(outputs, dim=0)
        return (output, collector.result()) if domain else output

    def predict_with_intervals(
        self, dataset: list[Data] | Dataset, batch_size: int = 32, domain: bool = False
    ) -> dict[str, Any]:
        """Predictions with split conformal intervals (``post_training/conformal.py``).

        Returns:
            ``{"mean", "lower", "upper", "alpha", "method"}`` (``[n, k]`` numpy arrays), plus
            ``"std"``, the member spread, for an ensemble; with ``domain``, ``"domain"``
            (:class:`DomainResult`, from the same forward passes).

        Raises:
            ValueError: The checkpoint has no calibration (trained before it was recorded, or
                not a regression task), or a node-level model's calibration pooled its atoms
                (recorded before it was calibrated per molecule, ``"scope": "molecule"``).
        """
        from ..conformal import intervals

        if not self.calibration:
            raise ValueError(
                "This checkpoint has no conformal calibration: retrain it with a MILIA version "
                "that records one (regression tasks with a validation set)"
            )
        if self.output_level == "node" and self.calibration.get("scope") != "molecule":
            raise ValueError(
                "This node-level checkpoint's calibration pooled the atoms of its molecules as "
                "independent calibration points, which the conformal guarantee does not cover: "
                "retrain it with a MILIA version that calibrates per molecule"
            )
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
        means, lowers, uppers, spreads = [], [], [], []
        collector = _DomainCollector(self.applicability_domain, domain and self.scores_domain)
        for batch in loader:
            batch = batch.to(self.device)
            run = self._run(batch, members=True, representation=collector.active)
            collector.add(run)
            out = self._postprocess(unscale_outputs(run.output, self.target_scaler), batch)
            spread = unscale_spread(run.spread, self.target_scaler)
            rows = out.detach().float().reshape(out.size(0), -1).cpu()
            spread = spread.reshape(rows.shape).cpu() if spread is not None else None
            lower, upper = intervals(rows, self.calibration, spread)
            means.append(rows)
            lowers.append(lower)
            uppers.append(upper)
            if spread is not None:
                spreads.append(spread)
        result = {
            "mean": torch.cat(means).numpy(),
            "lower": torch.cat(lowers).numpy(),
            "upper": torch.cat(uppers).numpy(),
            "alpha": self.calibration["alpha"],
            "method": self.calibration["method"],
        }
        if spreads:
            result["std"] = torch.cat(spreads).numpy()
        if domain:
            result["domain"] = collector.result()
        return result

    def save_predictions(
        self,
        predictions: torch.Tensor | numpy.ndarray,
        output_path: str | Path,
        format: str = "csv",
        include_inputs: bool = False,
        input_identifiers: list[str] | None = None,
        intervals: dict[str, Any] | None = None,
        molecule_atoms: list[Any] | None = None,
        edge_pairs: list[Any] | None = None,
        domain: DomainResult | None = None,
    ) -> Path:
        """
        Save predictions to file.

        PHASE 6: Output path resolved via global_paths.working_root_dir.

        DYNAMIC: Supports multiple output formats (csv, json, npy, pt)
        PRODUCTION-READY: Auto-creates parent directories, handles all data types
        FUTURE-PROOF: New formats can be added without modifying other code

        Args:
            predictions: Predictions array/tensor
            output_path: Output file path (resolved via config)
            format: Output format ('csv', 'json', 'npy', 'pt')
            include_inputs: Include input identifiers in output
            input_identifiers: List of input identifiers (e.g., SMILES)
            intervals: :meth:`predict_with_intervals` output; ``csv`` adds ``lower_<name>`` and
                ``upper_<name>`` (and ``std_<name>``) columns, ``json`` an ``intervals`` object
            molecule_atoms: Each molecule's atomic numbers, in node order; needed for the
                ``csv`` and ``json`` files of a node- or edge-level model
            edge_pairs: Each molecule's atom pairs (``[n, 2]``, :meth:`predict_edges`), one per
                prediction row; needed for the ``csv`` and ``json`` files of an edge-level model
            domain: The molecules' applicability domain (the prediction methods' ``domain=True``).
                ``csv``: ``ad_score``, ``ad_p_value`` and ``in_domain`` columns (an atom's or
                pair's row repeats its molecule's values; empty when not scored); ``json``: a
                ``domain`` object, and with intervals ``intervals.outside_domain`` (the flagged
                molecules, whose intervals carry no coverage guarantee); ``npy``/``pt``: a JSON
                sidecar ``<output>.domain.json`` with the same object, the prediction file's name
                and SHA-256 (:func:`write_domain_sidecar`)

        A node-level model's ``csv`` has one row per atom (``molecule``, ``atom``,
        ``atomic_number``, then the outputs; ``input`` repeats the molecule's identifier), and its
        ``json`` one entry per molecule of its atoms' rows (``predictions``, each interval),
        with ``output_level`` and ``atomic_numbers``. An edge-level model's ``csv`` has one row
        per atom pair (``molecule``, ``atom_i``, ``atom_j``, ``atomic_number_i``,
        ``atomic_number_j``, then the outputs), and its ``json`` one entry per molecule of its
        pairs' rows, with ``output_level``, ``atom_pairs`` and ``atomic_numbers``.

        Columns are named by the model's outputs (:meth:`output_labels`); without names,
        ``prediction_<i>`` (``prediction`` for one column) and ``lower_<i>``. ``json`` records
        ``output_names`` when they are known.

        Returns:
            Resolved output path

        Example:
            >>> predictor.save_predictions(preds, "results.csv", format='csv')
            >>> predictor.save_predictions(preds, "results.json", format='json',
            ...                            include_inputs=True, input_identifiers=smiles_list)
        """
        import numpy as np

        # Resolve output path against working_root_dir
        resolved_path = self._resolve_path(output_path, create_parents=True)

        # Convert to numpy if needed
        if isinstance(predictions, torch.Tensor):
            predictions = predictions.cpu().numpy()

        width = 1 if predictions.ndim == 1 else predictions.shape[1]
        names = self.output_labels(width) if format in ("csv", "json") else None
        per_atom = self.output_level == "node" and format in ("csv", "json")
        if per_atom:
            if molecule_atoms is None:
                raise ValueError(
                    "A node-level model's predictions are written one row per atom: pass "
                    "molecule_atoms (each molecule's atomic numbers, in node order)"
                )
            counts = [len(atoms) for atoms in molecule_atoms]
            if sum(counts) != len(predictions):
                raise ValueError(
                    f"{len(predictions)} prediction rows for {sum(counts)} atoms in "
                    f"{len(counts)} molecules"
                )
            bounds = np.cumsum(counts)[:-1]
        per_edge = self.output_level == "edge" and format in ("csv", "json")
        if per_edge:
            if edge_pairs is None or molecule_atoms is None:
                raise ValueError(
                    "An edge-level model's predictions are written one row per atom pair: pass "
                    "edge_pairs (each molecule's pairs, from predict_edges) and molecule_atoms"
                )
            pair_arrays = [np.asarray(p, dtype=np.int64).reshape(-1, 2) for p in edge_pairs]
            counts = [len(p) for p in pair_arrays]
            if sum(counts) != len(predictions) or len(pair_arrays) != len(molecule_atoms):
                raise ValueError(
                    f"{len(predictions)} prediction rows for {sum(counts)} atom pairs in "
                    f"{len(counts)} molecules ({len(molecule_atoms)} with atomic numbers)"
                )
            bounds = np.cumsum(counts)[:-1]
        grouped = per_atom or per_edge

        # Save based on format
        if format == "csv":
            import pandas as pd

            if predictions.ndim == 1:
                df = pd.DataFrame({names[0] if names else "prediction": predictions})
            else:
                df = pd.DataFrame(
                    predictions, columns=names or [f"prediction_{i}" for i in range(width)]
                )

            if intervals is not None:
                for key in ("lower", "upper", "std"):
                    if key in intervals:
                        values = np.asarray(intervals[key]).reshape(len(df), -1)
                        labels = names if names and values.shape[1] == width else None
                        for i in range(values.shape[1]):
                            df[f"{key}_{labels[i] if labels else i}"] = values[:, i]
            if domain is not None:
                repeats = counts if grouped else [1] * len(df)
                for column, values in zip(DOMAIN_COLUMNS, _domain_values(domain), strict=True):
                    if values is None:
                        values = [None] * len(repeats)
                    if len(values) != len(repeats):
                        raise ValueError(
                            f"the domain has {len(values)} molecules; the predictions "
                            f"{len(repeats)}"
                        )
                    df[column] = pd.Series(
                        np.repeat(np.asarray(values, dtype=object), repeats), dtype=object
                    )
            if per_atom:
                df.insert(0, "molecule", np.repeat(np.arange(len(counts)), counts))
                df.insert(1, "atom", np.concatenate([np.arange(c) for c in counts] or [[]]))
                df.insert(
                    2,
                    "atomic_number",
                    np.concatenate([np.asarray(a) for a in molecule_atoms] or [[]]).astype(int),
                )
            elif per_edge:
                pairs = np.concatenate(pair_arrays) if pair_arrays else np.zeros((0, 2), int)
                atoms = [np.asarray(a).astype(int) for a in molecule_atoms]
                df.insert(0, "molecule", np.repeat(np.arange(len(counts)), counts))
                for column, side in enumerate(("i", "j")):
                    df.insert(1 + column, f"atom_{side}", pairs[:, column])
                for column, side in enumerate(("i", "j")):
                    numbers = [a[p[:, column]] for a, p in zip(atoms, pair_arrays, strict=True)]
                    df.insert(
                        3 + column,
                        f"atomic_number_{side}",
                        np.concatenate(numbers).astype(int) if numbers else np.zeros(0, int),
                    )
            if grouped and include_inputs and input_identifiers:
                df.insert(
                    0, "input", np.repeat(np.asarray(input_identifiers, dtype=object), counts)
                )
            elif include_inputs and input_identifiers:
                df.insert(0, "input", input_identifiers)
            df.to_csv(resolved_path, index=False)

        elif format == "json":
            import json

            from ..conformal import json_bounds, unbounded_outputs

            def nested(values: Any, bound: bool = False) -> Any:
                if not hasattr(values, "tolist"):
                    return values
                values = np.asarray(values)
                as_list = json_bounds if bound else (lambda part: part.tolist())
                if not grouped:
                    return as_list(values)
                return [as_list(part) for part in np.split(values, bounds)]

            output_data = {"predictions": nested(predictions)}
            if names:
                output_data["output_names"] = names
            if per_atom:
                output_data["output_level"] = "node"
                output_data["atomic_numbers"] = [
                    np.asarray(a).astype(int).tolist() for a in molecule_atoms
                ]
            if per_edge:
                output_data["output_level"] = "edge"
                output_data["atom_pairs"] = [p.tolist() for p in pair_arrays]
                output_data["atomic_numbers"] = [
                    np.asarray(a).astype(int).tolist() for a in molecule_atoms
                ]
            if domain is not None:
                output_data["domain"] = domain.model_dump()
            if intervals is not None:
                output_data["intervals"] = {
                    key: nested(value, bound=key in ("lower", "upper", "std"))
                    for key, value in intervals.items()
                    if key not in ("mean", "domain")
                }
                if domain is not None and domain.available:
                    output_data["intervals"]["outside_domain"] = domain.outside()
                    output_data["intervals"]["outside_domain_note"] = OUTSIDE_DOMAIN_NOTE
                unbounded = unbounded_outputs(
                    *(intervals[key] for key in ("lower", "upper") if key in intervals)
                )
                if unbounded:
                    output_data["intervals"]["unbounded"] = [
                        names[i] if names else i for i in unbounded
                    ]
            if include_inputs and input_identifiers:
                output_data["inputs"] = input_identifiers
            with open(resolved_path, "w") as f:
                # strict JSON (RFC 8259): a non-finite prediction raises instead of writing NaN
                json.dump(output_data, f, indent=2, allow_nan=False)

        elif intervals is not None:
            raise ValueError(f"Prediction intervals are written as csv or json, not {format}")

        elif format == "npy":
            np.save(resolved_path, predictions)

        elif format == "pt":
            torch.save(torch.from_numpy(predictions), resolved_path)

        else:
            raise ValueError(f"Unsupported format: {format}. Use 'csv', 'json', 'npy', or 'pt'.")

        if domain is not None and format in ("npy", "pt"):
            sidecar = write_domain_sidecar(resolved_path, domain)
            logger.info(f"Applicability domain of these predictions written to: {sidecar}")

        logger.info(f"Predictions saved to: {resolved_path}")
        return resolved_path


# Convenience function
def predict(
    checkpoint_path: str | Path,
    data: Data | Batch,
    working_root_dir: Path,
    device: torch.device | None = None,
    return_numpy: bool = False,
) -> torch.Tensor | numpy.ndarray:
    """
    Quick prediction from checkpoint.

    Dependency Injection: Requires explicit working_root_dir parameter.

    Args:
        checkpoint_path: Path to model checkpoint.
                         - Relative paths resolved against working_root_dir
                         - Searches default checkpoint directory
        data: PyG Data object
        working_root_dir: Base directory for resolving relative paths.
                          Must be provided explicitly (Dependency Injection).
        device: Target device
        return_numpy: If True, return numpy array

    Returns:
        Predictions

    Example:
        >>> from milia_pipeline.models.post_training import predict
        >>>
        >>> # Caller computes working_root_dir from config
        >>> working_root_dir = Path(config['global_paths']['working_root_dir']).expanduser()
        >>>
        >>> # Predict with explicit working_root_dir
        >>> result = predict(
        ...     "checkpoints/model.pt",
        ...     my_data,
        ...     working_root_dir=working_root_dir
        ... )
    """
    predictor = Predictor.from_checkpoint(
        checkpoint_path, working_root_dir=working_root_dir, device=device
    )
    return predictor.predict(data, return_numpy=return_numpy)
