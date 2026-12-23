"""The shared hyperparameter type vocabulary (``milia_pipeline.models._param_types``)."""

from __future__ import annotations

import typing

import pytest
import torch

from milia_pipeline.models import _param_types as param_types


class Opaque:
    pass


@pytest.mark.parametrize(
    ("annotation", "expected"),
    [
        (int, "integer"),
        (bool, "boolean"),
        (float, "float"),
        (str, "string"),
        (list[int], "array"),
        (tuple[int, int], "array"),
        (dict[str, typing.Any], "object"),
        (torch.nn.ModuleList, "module"),
        (torch.Tensor, "tensor"),
        (typing.Callable, "callable"),
        (typing.Callable[[int], int], "callable"),
        (int | None, ["integer", "null"]),
        (typing.Literal["mean", "max"], "string"),
        (typing.Optional[int | list[int]], ["integer", "array", "null"]),  # noqa: UP045
    ],
)
def test_from_annotation(annotation, expected):
    assert param_types.from_annotation(annotation) == expected


def test_any_annotation_has_no_type():
    assert param_types.from_annotation(typing.Any) is None
    assert param_types.from_annotation(int | typing.Any) is None


def test_unsupported_annotation_is_named():
    with pytest.raises(param_types.UnsupportedParameterType, match="Opaque"):
        param_types.from_annotation(Opaque | None)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("int", "integer"),
        ("int, optional", "integer"),
        ("float or [float]", "float"),
        ("str or callable, optional", ["string", "callable"]),
        ("torch.nn.Module or torch.nn.ModuleList]", "module"),
        ("torch.Tensor, optional", "tensor"),
        ("Dict[str, Any], optional", "object"),
        ("list", "array"),
    ],
)
def test_from_docstring_type(text, expected):
    assert param_types.from_docstring_type(text) == expected


def test_unknown_docstring_word_is_named():
    with pytest.raises(param_types.UnsupportedParameterType, match="'Aggregation'"):
        param_types.from_docstring_type("str or Aggregation")


@pytest.mark.parametrize(
    ("value", "schema_type", "accepted"),
    [
        (3, "integer", True),
        (True, "integer", False),
        (3, "float", True),
        (False, "float", False),
        ({"a": 1}, "object", True),
        ([1], "object", False),
        (None, ["integer", "null"], True),
        (None, "integer", False),
        (torch.nn.Linear(1, 1), "module", True),
        ("GCNConv", "module", False),
        (torch.relu, "callable", True),
        (torch.ones(1), "tensor", True),
    ],
)
def test_accepts(value, schema_type, accepted):
    assert param_types.accepts(value, schema_type) is accepted


@pytest.mark.parametrize("schema_type", ["int", ["integer", "integer"], [], ["any"]])
def test_check_schema_type_names_the_problem(schema_type):
    assert param_types.check_schema_type(schema_type) is not None


def test_configurable_scalar():
    assert param_types.configurable(["integer", "null"]) == "integer"
    assert param_types.configurable(["float", "array"]) is None
    assert param_types.configurable("module") is None


def test_every_discovered_pyg_parameter_has_a_vocabulary_type():
    """Every hyperparameter of every discovered PyG model is typed from the vocabulary: a new
    annotation or documented type outside it fails here, not as a runtime warning."""
    from milia_pipeline.models.registry.pyg_introspector import (
        discover_pyg_models,
        generate_model_metadata,
    )

    untyped, invalid = [], []
    for name, import_path in sorted(discover_pyg_models().items()):
        metadata = generate_model_metadata(name, import_path)
        assert metadata is not None, name
        for parameter, schema in metadata.hyperparameters.items():
            if "type" not in schema:
                untyped.append(f"{name}.{parameter}")
            elif param_types.check_schema_type(schema["type"]) is not None:
                invalid.append(f"{name}.{parameter}: {schema['type']!r}")
    assert not untyped and not invalid, (untyped, invalid)
