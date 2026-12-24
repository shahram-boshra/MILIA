"""Declared export refusals: ``ModelCapabilities.export_refusals`` and the exporters' early refusal.

A model whose ``torch.export`` or ONNX translation is blocked upstream declares the format with
the cause; the exporters raise ``ExportRefusedError`` before any capture while the limit holds,
compositions inherit a member's refusal, and the refusal lifts by itself when ``applies`` reports
the limit gone.
"""

from __future__ import annotations

import copy
import pickle
from functools import partial

import pytest
import torch
import torch.nn as nn
from torch_geometric.data import Batch

from milia_pipeline.exceptions import ExportError, ExportRefusedError
from milia_pipeline.models import _export_probes
from milia_pipeline.models.capabilities import (
    EXPORT_FORMATS,
    ExportRefusal,
    ModelCapabilities,
    ModelCapabilityError,
    OutputSpec,
    attach_capabilities,
    export_refusal,
    get_model_capabilities,
)


def _capabilities(**export_refusals: ExportRefusal) -> ModelCapabilities:
    return ModelCapabilities(
        outputs=(OutputSpec("features", "node", "features"),), export_refusals=export_refusals
    )


class _Linear(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.lin = nn.Linear(3, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.lin(x)


class _Holder(nn.Module):
    """A composition stand-in: the declaring network is a submodule."""

    def __init__(self, member: nn.Module) -> None:
        super().__init__()
        self.member = member

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.member(x)


def _declaring(applies=None, *formats: str) -> nn.Module:
    model = _Linear()
    refusal = ExportRefusal("blocked upstream (tracker#1)", applies)
    attach_capabilities(model, _capabilities(**dict.fromkeys(formats or EXPORT_FORMATS, refusal)))
    return model


class TestDeclaration:
    def test_reason_must_be_text(self):
        with pytest.raises(ModelCapabilityError, match="reason"):
            ExportRefusal("  ")

    def test_applies_must_be_callable(self):
        with pytest.raises(ModelCapabilityError, match="applies"):
            ExportRefusal("why", applies=True)  # type: ignore[arg-type]

    def test_unknown_format_is_refused(self):
        with pytest.raises(ModelCapabilityError):
            _capabilities(torchscript=ExportRefusal("why"))

    def test_value_must_be_an_export_refusal(self):
        with pytest.raises(ModelCapabilityError):
            ModelCapabilities(
                outputs=(OutputSpec("features", "node", "features"),),
                export_refusals={"pt2": "why"},  # type: ignore[dict-item]
            )

    def test_mapping_is_read_only(self):
        capabilities = _capabilities(pt2=ExportRefusal("why"))
        with pytest.raises(TypeError):
            capabilities.export_refusals["onnx"] = ExportRefusal("why")  # type: ignore[index]

    @pytest.mark.parametrize("clone", [copy.deepcopy, lambda c: pickle.loads(pickle.dumps(c))])
    def test_copy_and_pickle_keep_the_refusals(self, clone):
        capabilities = _capabilities(
            pt2=ExportRefusal("why", partial(_export_probes.limit_holds, "SchNet", "pt2"))
        )
        restored = clone(capabilities)
        assert restored == capabilities
        assert restored.export_refusals["pt2"].reason == "why"
        with pytest.raises(TypeError):
            restored.export_refusals["onnx"] = ExportRefusal("why")  # type: ignore[index]

    def test_state_without_export_refusals_restores_none(self):
        capabilities = _capabilities(pt2=ExportRefusal("why"))
        state = capabilities.__getstate__()
        del state["export_refusals"]
        restored = ModelCapabilities.__new__(ModelCapabilities)
        restored.__setstate__(state)
        assert dict(restored.export_refusals) == {}


class TestExportRefusal:
    def test_undeclared_model_is_not_refused(self):
        assert export_refusal(_Linear(), "pt2") is None

    def test_reason_names_the_declaring_class(self):
        assert export_refusal(_declaring(), "onnx") == "_Linear: blocked upstream (tracker#1)"

    def test_only_the_declared_format(self):
        model = _declaring(None, "onnx")
        assert export_refusal(model, "pt2") is None
        assert export_refusal(model, "onnx") is not None

    def test_composition_inherits_a_member_refusal(self):
        assert export_refusal(_Holder(_declaring()), "pt2") == (
            "_Linear: blocked upstream (tracker#1)"
        )

    def test_refusal_lifts_when_the_limit_no_longer_holds(self):
        assert export_refusal(_declaring(lambda: False), "pt2") is None
        assert export_refusal(_declaring(lambda: True), "pt2") is not None

    def test_unknown_format(self):
        with pytest.raises(ValueError, match="export_format"):
            export_refusal(_Linear(), "torchscript")


class TestExporters:
    def test_pt2_refuses_before_capture(self, tmp_path, monkeypatch):
        from milia_pipeline.models.deployment import pt2_export

        def _no_capture(*args, **kwargs):
            raise AssertionError("captured despite a declared refusal")

        monkeypatch.setattr(pt2_export, "prepare", _no_capture)
        target = tmp_path / "m.pt2"
        with pytest.raises(ExportRefusedError, match=r"\.pt2 export refused: _Linear: blocked"):
            pt2_export.export_pt2(_Holder(_declaring()), target, torch.randn(4, 3))
        assert not target.exists()

    def test_refusal_is_an_export_error(self):
        assert issubclass(ExportRefusedError, ExportError)

    def test_pt2_exports_once_lifted(self, tmp_path):
        from milia_pipeline.models.deployment.pt2_export import export_pt2

        path = export_pt2(_declaring(lambda: False), tmp_path / "m.pt2", torch.randn(4, 3))
        assert path.exists()

    def test_onnx_refuses_before_capture(self, tmp_path, monkeypatch):
        pytest.importorskip("onnxscript")
        pytest.importorskip("onnxruntime")
        from milia_pipeline.models.deployment import onnx_export

        def _no_capture(*args, **kwargs):
            raise AssertionError("captured despite a declared refusal")

        monkeypatch.setattr(onnx_export, "prepare", _no_capture)
        target = tmp_path / "m.onnx"
        with pytest.raises(ExportRefusedError, match="ONNX export refused: _Linear: blocked"):
            onnx_export.export_onnx(_declaring(), target, torch.randn(4, 3))
        assert not target.exists()


class TestDeclaredPyGModels:
    """The PyG classes MILIA declares, each probed with its own class."""

    EXPECTED = {
        "SchNet": {"pt2", "onnx"},
        "DimeNet": {"pt2", "onnx"},
        "DimeNetPlusPlus": {"pt2", "onnx"},
        "ViSNet": {"pt2", "onnx"},
        "GraphUNet": {"pt2", "onnx"},
        "SGFormer": {"onnx"},
    }

    @pytest.mark.parametrize("name", sorted(EXPECTED))
    def test_declared_formats_and_probe(self, name):
        import torch_geometric.nn.models as pyg_models

        capabilities = get_model_capabilities(getattr(pyg_models, name), {})
        assert set(capabilities.export_refusals) == self.EXPECTED[name]
        for export_format, refusal in capabilities.export_refusals.items():
            assert isinstance(refusal.applies, partial)
            assert refusal.applies.func is _export_probes.limit_holds
            assert refusal.applies.args == (name, export_format)

    def test_every_probed_class_is_declared(self):
        assert set(_export_probes.PROBED_CLASSES) == set(self.EXPECTED)

    def test_polynormer_is_not_refused(self):
        import torch_geometric.nn.models as pyg_models

        assert dict(get_model_capabilities(pyg_models.Polynormer, {}).export_refusals) == {}


class TestProbe:
    def test_unknown_format(self):
        with pytest.raises(ValueError, match="export_format"):
            _export_probes.limit_holds("SchNet", "torchscript")

    def test_failure_to_build_means_the_limit_holds(self, monkeypatch):
        def _broken():
            raise ImportError("backend missing")

        monkeypatch.setitem(_export_probes.PROBED_CLASSES, "_Broken", _broken)
        assert _export_probes.limit_holds("_Broken", "pt2") is True
        _export_probes.limit_holds.cache_clear()

    def test_exporting_instance_means_the_limit_is_gone(self, monkeypatch):
        monkeypatch.setitem(_export_probes.PROBED_CLASSES, "_Exportable", _GraphLinear)
        assert _export_probes.limit_holds("_Exportable", "pt2") is False
        _export_probes.limit_holds.cache_clear()

    def test_probe_example_is_a_two_molecule_batch(self):
        example = _export_probes._molecules(4)
        assert isinstance(example, Batch)
        assert example.num_graphs == 2
        assert example.x.size(1) == 4


class _GraphLinear(nn.Module):
    """A graph model ``torch.export`` captures: forward(x) on node features."""

    def __init__(self) -> None:
        super().__init__()
        self.lin = nn.Linear(4, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.lin(x)
