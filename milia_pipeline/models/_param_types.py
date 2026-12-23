"""The one type vocabulary of model hyperparameter schemas.

A hyperparameter schema's ``type`` is a vocabulary name or a list of them, as in JSON Schema's
``type`` keyword: a nullable integer is ``["integer", "null"]``. The configurable names are JSON
Schema's (``float`` is JSON Schema's ``number``, the name MILIA's schemas have always used); the
built ones (``module``, ``callable``, ``tensor``) are values MILIA constructs, which a
configuration file cannot hold. A schema without ``type`` accepts any value: only an explicit
``typing.Any`` produces one.

The PyG introspector writes these types (``schema_type``), the factory checks values against them
(``accepts``) and the plugin manifest validates declared ones (``check_schema_type``). Nothing
else defines a type name.
"""

from __future__ import annotations

import collections.abc
import re
import types
import typing
from typing import Any

import torch
from torch import nn

NULL = "null"
CONFIGURABLE_TYPES = ("integer", "float", "string", "boolean", "array", "object")
BUILT_TYPES = ("module", "callable", "tensor")
TYPES = frozenset((*CONFIGURABLE_TYPES, *BUILT_TYPES, NULL))

SchemaType = str | list[str]


class UnsupportedParameterType(TypeError):
    """A parameter's annotation or documented type has no name in the vocabulary."""


def _is_bool(value: Any) -> bool:
    return isinstance(value, bool)


_CHECKS: dict[str, collections.abc.Callable[[Any], bool]] = {
    "integer": lambda value: isinstance(value, int) and not _is_bool(value),
    "float": lambda value: isinstance(value, (int, float)) and not _is_bool(value),
    "string": lambda value: isinstance(value, str),
    "boolean": _is_bool,
    "array": lambda value: isinstance(value, (list, tuple)),
    "object": lambda value: isinstance(value, collections.abc.Mapping),
    "module": lambda value: isinstance(value, nn.Module),
    "callable": callable,
    "tensor": torch.is_tensor,
    NULL: lambda value: value is None,
}


def type_names(schema_type: SchemaType) -> tuple[str, ...]:
    """The names of a schema ``type`` value, checked against the vocabulary."""
    names = (schema_type,) if isinstance(schema_type, str) else tuple(schema_type)
    if not names or len(set(names)) != len(names):
        raise UnsupportedParameterType(
            f"type {schema_type!r}: one name or a list of distinct names"
        )
    unknown = [name for name in names if name not in TYPES]
    if unknown:
        raise UnsupportedParameterType(
            f"unknown type {', '.join(map(repr, unknown))}; allowed: {sorted(TYPES)}"
        )
    return names


def check_schema_type(schema_type: Any) -> str | None:
    """The problem with a declared schema ``type``, or None when it is valid."""
    if not isinstance(schema_type, (str, list)):
        return f"type {schema_type!r}: a name or a list of names from {sorted(TYPES)}"
    try:
        type_names(schema_type)
    except UnsupportedParameterType as error:
        return str(error)
    return None


def accepts(value: Any, schema_type: SchemaType) -> bool:
    """Whether ``value`` is of one of the schema type's names."""
    return any(_CHECKS[name](value) for name in type_names(schema_type))


def configurable(schema_type: SchemaType) -> str | None:
    """The single configurable non-null name of a schema type, else None."""
    names = [name for name in type_names(schema_type) if name != NULL]
    return names[0] if len(names) == 1 and names[0] in CONFIGURABLE_TYPES else None


def _join(names: list[str]) -> SchemaType:
    unique = list(dict.fromkeys(names))
    return unique[0] if len(unique) == 1 else unique


def _annotation_names(hint: Any) -> list[str] | None:
    """Vocabulary names of an annotation; None for ``typing.Any``."""
    if hint is Any:
        return None
    if hint is None or hint is type(None):
        return [NULL]
    origin = typing.get_origin(hint)
    if origin is typing.Union or isinstance(hint, types.UnionType):
        names: list[str] = []
        for member in typing.get_args(hint):
            member_names = _annotation_names(member)
            if member_names is None:
                return None
            names.extend(member_names)
        return names
    if origin is typing.Literal:
        return [
            name
            for literal in typing.get_args(hint)
            for name in _annotation_names(type(literal)) or ()
        ]
    if origin in (collections.abc.Callable, typing.Callable) or hint in (
        typing.Callable,
        collections.abc.Callable,
    ):
        return ["callable"]
    target = origin if origin is not None else hint
    if isinstance(target, type):
        if issubclass(target, bool):
            return ["boolean"]
        if issubclass(target, int):
            return ["integer"]
        if issubclass(target, float):
            return ["float"]
        if issubclass(target, str):
            return ["string"]
        if issubclass(target, nn.Module):
            return ["module"]
        if issubclass(target, torch.Tensor):
            return ["tensor"]
        if issubclass(target, collections.abc.Mapping):
            return ["object"]
        if issubclass(target, (list, tuple, collections.abc.Sequence)):
            return ["array"]
    raise UnsupportedParameterType(f"annotation {hint!r} has no type in {sorted(TYPES)}")


def from_annotation(hint: Any) -> SchemaType | None:
    """The schema type of an annotation, structurally; None for ``typing.Any``.

    Raises:
        UnsupportedParameterType: a member of the annotation has no name in the vocabulary.
    """
    names = _annotation_names(hint)
    return None if names is None else _join(names)


# A docstring type word, as PyG's Google-style ``name (type, optional): ...`` entries write them.
_DOC_WORDS = {
    "int": "integer",
    "integer": "integer",
    "float": "float",
    "bool": "boolean",
    "boolean": "boolean",
    "str": "string",
    "string": "string",
    "list": "array",
    "tuple": "array",
    "dict": "object",
    "callable": "callable",
    "module": "module",
    "modulelist": "module",
    "tensor": "tensor",
    "none": NULL,
}
_DOC_SEPARATORS = re.compile(r",|\bor\b|\|")


def _top_level_parts(text: str) -> list[str]:
    """``text`` split at separators outside brackets (``Dict[str, Any], optional``: two parts)."""
    parts, depth, start = [], 0, 0
    for index, char in enumerate(text):
        if char == "[":
            depth += 1
        elif char == "]":
            depth = max(depth - 1, 0)
        elif depth == 0 and (match := _DOC_SEPARATORS.match(text, index)):
            parts.append(text[start:index])
            start = match.end()
    parts.append(text[start:])
    return parts


def from_docstring_type(text: str) -> SchemaType:
    """The schema type of a docstring type such as ``int, optional`` or ``torch.nn.Module``.

    ``optional`` means the parameter has a default (Google style), not that it accepts None.

    Raises:
        UnsupportedParameterType: a word of the type has no name in the vocabulary.
    """
    names: list[str] = []
    for part in _top_level_parts(text):
        word = part.strip().strip("[]").strip()
        if not word or word.lower() == "optional":
            continue
        base = word.split("[", 1)[0].rsplit(".", 1)[-1].lower()
        if base not in _DOC_WORDS:
            raise UnsupportedParameterType(
                f"docstring type {text!r}: {word!r} has no type in {sorted(TYPES)}"
            )
        names.append(_DOC_WORDS[base])
    if not names:
        raise UnsupportedParameterType(f"docstring type {text!r} names no type")
    return _join(names)


def from_value(value: Any) -> SchemaType:
    """The schema type of a default value (not None).

    Raises:
        UnsupportedParameterType: the value's type has no name in the vocabulary.
    """
    return from_annotation(type(value))


def with_null(schema_type: SchemaType) -> SchemaType:
    """``schema_type`` accepting None as well."""
    names = list(type_names(schema_type))
    return schema_type if NULL in names else [*names, NULL]
