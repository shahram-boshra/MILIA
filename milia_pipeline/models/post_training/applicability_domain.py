"""Applicability domain: how far a molecule is from the training molecules in the model's latent space.

The score is the mean Euclidean distance from a molecule's representation (``models/representation.py``)
to its k nearest training molecules (Janet et al., Chem. Sci. 2019, https://doi.org/10.1039/C9SC02298H;
Hu et al. 2022, https://arxiv.org/abs/2208.08337, k = 10). A conformal p-value against the scores of the
validation molecules says whether it is out of the domain (Bates et al., Ann. Statist. 2023,
https://doi.org/10.1214/22-AOS2244): p = (1 + #{s_i >= s}) / (n + 1), out of the domain when p <= alpha,
so about alpha of the molecules exchangeable with the validation set are flagged.

Decisions (owner, 2026-12-10, D-AD1-D-AD8, B1-B11):

* Reference: up to ``max_reference`` training molecules, drawn uniformly over the training-split indices
  before any forward pass (bottom-k), with a seed derived from the run's training seed through
  ``numpy.random.SeedSequence`` (``spawn_key=(AD_STREAM,)``), so the stream differs from the one that
  shuffles the training loader.
* Each block (one per network) is standardized with the reference's population mean and standard
  deviation (float64); dimensions indistinguishable from constant are dropped, with scikit-learn's
  bound for the two-pass variance (var <= n eps var + (n mean eps)^2; Chan, Golub and LeVeque); the block
  is then scaled by 1/sqrt(d) so every network weighs the same, and the blocks are concatenated.
* Distances: float64 on the CPU, ``torch.cdist(compute_mode="use_mm_for_euclid_dist")`` always, in
  query chunks whose distance block stays within 64 MiB. The reference is stored as float32 and every
  score (calibration, test, serving) is computed against the stored values.
* A molecule is only flagged, never refused. ``flaggable`` is false when no p-value can reach alpha
  (1 / (n + 1) > alpha).
* A molecule whose representation is not finite is not scored (no score, p-value or flag, with a reason);
  a reference or calibration molecule that is not finite makes the domain not available (F81c G3).

Outputs (F81c, owner decisions C1-C10): :class:`DomainResult` is the one shape every output reports
(``--predict``, the package's server, the MLflow model): per molecule, its score, p-value, flag and the
reason it was not scored; for the request, whether the domain is available and why not.

Everything this module stores is tensors, numbers, strings, booleans, ``None``, lists and dicts, so a
checkpoint holding it loads with ``torch.load(weights_only=True)``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any, NamedTuple

import numpy as np
import torch
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from milia_pipeline.exceptions import ConfigurationError

__all__ = [
    "AD_STREAM",
    "DISTANCE_BLOCK_BYTES",
    "METHOD",
    "RECORD_VERSION",
    "NOT_RECORDED",
    "OUTSIDE_DOMAIN_NOTE",
    "ApplicabilityDomainSettings",
    "DomainResult",
    "DomainScores",
    "assess_domain",
    "calibrate_domain",
    "constant_dimensions",
    "derive_sampling_seed",
    "domain_summary",
    "fit_domain",
    "knn_scores",
    "load_applicability_domain_settings",
    "p_values",
    "reference_indices",
    "score_domain",
    "unavailable_record",
]

METHOD = "latent_knn"
RECORD_VERSION = 1
# Spawn key of the reference-sampling stream (SeedSequence child of the training seed): the bytes "AD".
AD_STREAM = 0x4144
DISTANCE_BLOCK_BYTES = 64 * 2**20  # largest float64 distance block computed at once
NOT_RECORDED = "not recorded: trained before MILIA recorded an applicability domain"
NOT_FINITE = "not available: non-finite representation"
#: Why a flagged molecule's prediction interval has no coverage guarantee (owner decision D-AD6)
OUTSIDE_DOMAIN_NOTE = "outside the domain: interval coverage not supported"


class ApplicabilityDomainSettings(BaseModel):
    """``models.evaluation.applicability_domain``."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    k: int = Field(10, ge=1)
    alpha: float = Field(0.05, gt=0.0, lt=1.0)
    max_reference: int = Field(20_000, ge=1)

    @model_validator(mode="after")
    def _reference_holds_k(self) -> ApplicabilityDomainSettings:
        if self.max_reference < self.k:
            raise ValueError(f"max_reference ({self.max_reference}) must be at least k ({self.k})")
        return self


def load_applicability_domain_settings(
    models_config: Mapping[str, Any] | None,
) -> ApplicabilityDomainSettings:
    """The validated ``models.evaluation.applicability_domain`` section (defaults when absent).

    Raises:
        ConfigurationError: The section is not a mapping, has an unknown key, or a value out of range.
    """
    evaluation = (models_config or {}).get("evaluation") or {}
    if not isinstance(evaluation, Mapping):
        raise ConfigurationError("models.evaluation must be a mapping")
    section = evaluation.get("applicability_domain")
    if section is None:
        return ApplicabilityDomainSettings()
    if not isinstance(section, Mapping):
        raise ConfigurationError(
            "models.evaluation.applicability_domain must be a mapping, got "
            f"{type(section).__name__}"
        )
    try:
        return ApplicabilityDomainSettings(**dict(section))
    except ValidationError as exc:
        problems = "; ".join(
            "models.evaluation.applicability_domain"
            + "".join(f".{part}" for part in error["loc"])
            + f": {error['msg']}"
            for error in exc.errors()
        )
        raise ConfigurationError(
            f"Invalid models.evaluation.applicability_domain section: {problems}"
        ) from exc


def derive_sampling_seed(training_seed: int) -> int:
    """The reference-sampling seed: a ``SeedSequence`` child of ``training_seed`` (stream ``AD_STREAM``).

    NumPy's ``SeedSequence`` mixes the spawn key with the seed, giving a stream independent (with very
    high probability) of the one ``training_seed`` seeds directly; adding an offset to the seed would not.
    """
    sequence = np.random.SeedSequence(entropy=int(training_seed), spawn_key=(AD_STREAM,))
    return int(sequence.generate_state(1, dtype=np.uint64)[0])


def reference_indices(population: int, max_reference: int, seed: int) -> torch.Tensor:
    """Sorted indices of a uniform sample of ``min(population, max_reference)`` of ``population``.

    Bottom-k: the indices with the smallest keys of one draw from a generator seeded with ``seed``.
    """
    if population <= max_reference:
        return torch.arange(population)
    generator = torch.Generator().manual_seed(seed)
    keys = torch.rand(population, generator=generator)
    return torch.sort(torch.topk(keys, max_reference, largest=False).indices).values


def constant_dimensions(values: torch.Tensor) -> torch.Tensor:
    """Columns of ``values`` indistinguishable from a constant (scikit-learn's two-pass bound).

    A column is constant when var <= n eps var + (n mean eps)^2, with the population variance in float64
    and eps the float64 machine epsilon (scikit-learn ``_is_constant_feature``; Chan, Golub and LeVeque,
    "Algorithms for computing the sample variance").
    """
    data = values.to(torch.float64)
    n = data.size(0)
    mean = data.mean(dim=0)
    var = data.var(dim=0, correction=0)
    eps = torch.finfo(torch.float64).eps
    bound = n * eps * var + (n * mean * eps) ** 2
    return var <= bound


def _standardize(
    blocks: Sequence[torch.Tensor], statistics: Sequence[Mapping[str, Any]]
) -> torch.Tensor:
    """Blocks standardized, masked and scaled by 1/sqrt(d) as ``statistics`` say, concatenated (float64)."""
    if len(blocks) != len(statistics):
        raise ValueError(
            f"{len(blocks)} representation blocks for {len(statistics)} recorded blocks"
        )
    parts = []
    for values, block in zip(blocks, statistics, strict=True):
        data = values.to(torch.float64)
        if data.dim() != 2 or data.size(1) != int(block["width"]):
            raise ValueError(
                f"block {block['label']}: width {tuple(data.shape)} does not match the recorded "
                f"{block['width']}"
            )
        keep = ~block["mask"]
        scaled = (data[:, keep] - block["mean"]) / block["std"]
        parts.append(scaled / math.sqrt(int(block["kept"])))
    return torch.cat(parts, dim=1)


def knn_scores(reference: torch.Tensor, queries: torch.Tensor, k: int) -> torch.Tensor:
    """Mean Euclidean distance of each query to its ``k`` nearest reference rows (float64, CPU).

    ``compute_mode`` is fixed so a small batch and a large one use the same formula; the query chunk is
    sized so the distance block stays within ``DISTANCE_BLOCK_BYTES``.
    """
    reference = reference.to("cpu", torch.float64)
    queries = queries.to("cpu", torch.float64)
    k = min(k, reference.size(0))
    rows = max(1, DISTANCE_BLOCK_BYTES // (8 * max(1, reference.size(0))))
    scores = []
    for start in range(0, queries.size(0), rows):
        distances = torch.cdist(
            queries[start : start + rows], reference, compute_mode="use_mm_for_euclid_dist"
        )
        nearest = torch.topk(distances, k, dim=1, largest=False).values
        scores.append(nearest.mean(dim=1))
    return torch.cat(scores) if scores else torch.empty(0, dtype=torch.float64)


def p_values(calibration_scores: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
    """Conformal p-values (1 + #{calibration >= score}) / (n + 1); ``calibration_scores`` sorted."""
    calibration = calibration_scores.to(torch.float64)
    n = calibration.numel()
    below = torch.searchsorted(calibration, scores.to(torch.float64), right=False)
    return (1.0 + (n - below).to(torch.float64)) / (n + 1.0)


def _flaggable(n_calibration: int, alpha: float) -> bool:
    """Whether the smallest possible p-value reaches ``alpha`` (the flag's own comparison)."""
    return 1.0 / (n_calibration + 1.0) <= alpha


def unavailable_record(reason: str, settings: ApplicabilityDomainSettings) -> dict[str, Any]:
    """The record of a model whose domain could not be fitted, with the reason."""
    return {
        "version": RECORD_VERSION,
        "available": False,
        "reason": reason,
        "method": METHOD,
        "k": settings.k,
        "alpha": settings.alpha,
        "test_in_domain": None,
        "test_out_of_domain": None,
        "test_all": None,
        "test_not_scored": None,
        "test_reason": "the applicability domain is not available",
    }


_SUMMARY_OMITS = frozenset({"blocks", "reference", "calibration_scores"})


def domain_summary(record: Mapping[str, Any]) -> dict[str, Any]:
    """The record without its tensors (reference, calibration scores, block statistics)."""
    summary = {key: value for key, value in record.items() if key not in _SUMMARY_OMITS}
    if record.get("blocks") is not None:
        summary["blocks"] = [
            {key: block[key] for key in ("label", "network", "level", "width", "kept")}
            for block in record["blocks"]
        ]
    return summary


def fit_domain(
    reference_blocks: Sequence[torch.Tensor],
    block_info: Sequence[Mapping[str, Any]],
    settings: ApplicabilityDomainSettings,
    *,
    training_seed: int,
    seed_source: str,
    sampling_seed: int,
    n_reference_population: int,
) -> dict[str, Any]:
    """The domain record from the reference molecules' blocks (``[molecules, width]`` each).

    Calibration is added by :func:`calibrate_domain`; until then it scores no molecule.

    Args:
        reference_blocks: One tensor per block, one row per reference molecule.
        block_info: Per block: ``label``, ``network``, ``level``.
        settings: The validated section.
        training_seed: The run's training seed the sampling seed derives from.
        seed_source: ``"run_info"`` or ``"default"`` (no run record: seed 0).
        sampling_seed: :func:`derive_sampling_seed` of ``training_seed``.
        n_reference_population: Size of the training split the reference was drawn from.

    Returns:
        The record, or :func:`unavailable_record` when a block has no varying dimension.
    """
    unscored = sum(
        int((~torch.isfinite(values.to(torch.float64)).all(dim=1)).sum())
        for values in reference_blocks
    )
    if unscored:
        n = int(reference_blocks[0].size(0)) if reference_blocks else 0
        return unavailable_record(
            f"non-finite representation of {unscored} block rows of the {n} reference molecules",
            settings,
        )
    statistics = []
    for values, info in zip(reference_blocks, block_info, strict=True):
        data = values.to(torch.float64)
        mask = constant_dimensions(data)
        kept = int((~mask).sum())
        if kept == 0:
            return unavailable_record(
                f"block {info['label']} ({info['network']}) has no varying dimension over the "
                f"{data.size(0)} reference molecules",
                settings,
            )
        varying = data[:, ~mask]
        statistics.append(
            {
                "label": str(info["label"]),
                "network": str(info["network"]),
                "level": str(info["level"]),
                "width": int(data.size(1)),
                "kept": kept,
                "mask": mask,
                "mean": varying.mean(dim=0),
                "std": varying.std(dim=0, correction=0),
            }
        )
    reference = _standardize(reference_blocks, statistics).to(torch.float32)
    return {
        "version": RECORD_VERSION,
        "available": True,
        "reason": None,
        "method": METHOD,
        "metric": "euclidean",
        "k": settings.k,
        "k_eff": min(settings.k, int(reference.size(0))),
        "alpha": settings.alpha,
        "training_seed": int(training_seed),
        "seed_source": seed_source,
        "spawn_key": [AD_STREAM],
        "sampling_seed": int(sampling_seed),
        "blocks": statistics,
        "reference": reference,
        "n_reference": int(reference.size(0)),
        "n_reference_population": int(n_reference_population),
        "calibration_scores": None,
        "n_calibration": 0,
        "flaggable": False,
        "test_in_domain": None,
        "test_out_of_domain": None,
        "test_all": None,
        "test_not_scored": None,
        "test_reason": None,
    }


def _raw_scores(record: Mapping[str, Any], blocks: Sequence[torch.Tensor]) -> torch.Tensor:
    """Scores against the stored reference; ``NaN`` for a molecule whose representation is not
    finite (it is not scored)."""
    queries = _standardize(blocks, record["blocks"])
    finite = torch.isfinite(queries).all(dim=1)
    reference = record["reference"].to(torch.float64)  # the stored float32 values
    scores = torch.full((queries.size(0),), math.nan, dtype=torch.float64)
    if bool(finite.any()):
        scores[finite] = knn_scores(reference, queries[finite], int(record["k_eff"]))
    return scores


def calibrate_domain(
    record: dict[str, Any], calibration_blocks: Sequence[torch.Tensor]
) -> dict[str, Any]:
    """Add the validation molecules' scores (sorted) and whether a molecule can be flagged."""
    scores = _raw_scores(record, calibration_blocks)
    n = int(scores.numel())
    unscored = int((~torch.isfinite(scores)).sum())
    if unscored:
        reason = (
            f"non-finite representation of {unscored} of {n} validation molecules: no calibration"
        )
        record.update(
            available=False,
            reason=reason,
            reference=None,
            blocks=None,
            calibration_scores=None,
            n_calibration=0,
            flaggable=False,
            test_reason="the applicability domain is not available",
        )
        return record
    record["calibration_scores"] = torch.sort(scores).values
    record["n_calibration"] = n
    record["flaggable"] = _flaggable(n, float(record["alpha"]))
    return record


class DomainScores(NamedTuple):
    """Per molecule: ``scores`` and ``p_values`` (float64, ``NaN`` when not scored), ``in_domain``
    (``False`` when not scored) and ``scored`` (its representation was finite)."""

    scores: torch.Tensor
    p_values: torch.Tensor
    in_domain: torch.Tensor
    scored: torch.Tensor


def score_domain(record: Mapping[str, Any], blocks: Sequence[torch.Tensor]) -> DomainScores:
    """Scores, conformal p-values and in-domain flags of molecules (one row per molecule per block).

    A record that is not ``flaggable`` gives every scored molecule ``in_domain`` true: no p-value it
    can produce reaches alpha. A molecule whose representation is not finite is not scored: its
    score and p-value are ``NaN`` and ``scored`` is false (never a p-value from a ``NaN``).

    Raises:
        ValueError: The record is not available or not calibrated, or the blocks do not match it.
    """
    if not record.get("available"):
        raise ValueError(f"applicability domain not available: {record.get('reason')}")
    if record.get("calibration_scores") is None:
        raise ValueError("applicability domain not calibrated")
    scores = _raw_scores(record, blocks)
    scored = torch.isfinite(scores)
    p = torch.full_like(scores, math.nan)
    if bool(scored.any()):
        p[scored] = p_values(record["calibration_scores"], scores[scored])
    in_domain = scored & (p > float(record["alpha"]))
    return DomainScores(scores, p, in_domain, scored)


class DomainResult(BaseModel):
    """The applicability domain of the molecules of one prediction call, as every output reports it.

    ``available``: whether the molecules were scored; when false, ``reason`` says why (not
    recorded, not available as recorded, or a representation that could not be taken) and the
    lists are ``None``. When true: ``method``, ``k`` (the neighbours each score averages),
    ``alpha``, ``flaggable`` and ``n_calibration`` describe the recorded domain (``reason`` notes
    when no molecule can be flagged), and per molecule, in input order: ``scores``, ``p_values``,
    ``in_domain`` (``False``: outside the domain, flagged; the prediction is still made) and
    ``reasons`` (``None`` for a scored molecule; a molecule not scored has ``None`` values).
    """

    model_config = ConfigDict(extra="forbid")

    available: bool
    reason: str | None = None
    method: str | None = None
    k: int | None = None
    alpha: float | None = None
    flaggable: bool | None = None
    n_calibration: int | None = None
    scores: list[float | None] | None = None
    p_values: list[float | None] | None = None
    in_domain: list[bool | None] | None = None
    reasons: list[str | None] | None = None

    def outside(self) -> list[int]:
        """The molecules flagged as outside the domain (scored, ``in_domain`` false)."""
        return [i for i, flag in enumerate(self.in_domain or []) if flag is False]


def assess_domain(
    record: Mapping[str, Any] | None,
    blocks: Sequence[torch.Tensor] | None = None,
    unavailable: str | None = None,
) -> DomainResult:
    """The :class:`DomainResult` of molecules given their representation ``blocks``.

    Args:
        record: The checkpoint's ``applicability_domain`` record (``None``: not recorded).
        blocks: One ``[molecules, width]`` tensor per block, molecules in input order.
        unavailable: Why the representation of these molecules could not be taken (the reason of
            :class:`~milia_pipeline.models.representation.RepresentationUnavailableError`).
    """
    if record is None:
        return DomainResult(available=False, reason=NOT_RECORDED)
    if not record.get("available"):
        return DomainResult(available=False, reason=f"not available: {record.get('reason')}")
    if record.get("calibration_scores") is None:
        return DomainResult(available=False, reason="not available: not calibrated")
    if unavailable is not None or blocks is None:
        return DomainResult(
            available=False, reason=f"not available: {unavailable or 'no representation taken'}"
        )
    result = score_domain(record, blocks)
    n, alpha = int(record["n_calibration"]), float(record["alpha"])
    flaggable = bool(record["flaggable"])
    scored = result.scored.tolist()
    return DomainResult(
        available=True,
        reason=(
            None
            if flaggable
            else f"cannot flag at alpha = {alpha:g} with {n} calibration molecules"
        ),
        method=str(record["method"]),
        k=int(record["k_eff"]),
        alpha=alpha,
        flaggable=flaggable,
        n_calibration=n,
        scores=[
            float(v) if ok else None for v, ok in zip(result.scores.tolist(), scored, strict=True)
        ],
        p_values=[
            float(v) if ok else None for v, ok in zip(result.p_values.tolist(), scored, strict=True)
        ],
        in_domain=[
            bool(v) if ok else None for v, ok in zip(result.in_domain.tolist(), scored, strict=True)
        ],
        reasons=[None if ok else NOT_FINITE for ok in scored],
    )
