"""The one place MILIA parses YAML documents, and JSON documents (a subset of YAML 1.2).

A YAML mapping is "an unordered set of key/value node pairs, with the restriction that each of
the keys is unique" (YAML 1.2.2, section 3.2.1.1). PyYAML's ``safe_load`` keeps the last value of
a repeated key without a word (yaml/pyyaml#41, #165), so a key repeated in a configuration file
silently drops the first value. Every YAML read in MILIA goes through :func:`load` or
:func:`load_file`, whose loader refuses a repeated key with the line and column of both keys;
user-written JSON goes through :func:`load_json`, which refuses a repeated name the same way.
Ruff's ``TID251`` (``[tool.ruff.lint.flake8-tidy-imports.banned-api]`` in ``pyproject.toml``)
bans PyYAML's loaders everywhere else.

Keys are compared as the values they construct, so ``1`` and ``0x1`` are the same key, as the
specification requires. Merge keys (``<<``) are not keys of the mapping: they insert another
mapping's pairs, which the mapping's own keys override (the merge key type,
yaml.org/type/merge.html), so they are left out of the check.

:class:`DuplicateKeyError` is a ``yaml.YAMLError``, so every existing ``except yaml.YAMLError``
reports it as it reports any other invalid YAML.
"""

from __future__ import annotations

import json
import os
from typing import IO, Any

import yaml
from yaml.constructor import ConstructorError
from yaml.nodes import MappingNode

__all__ = ["DuplicateKeyError", "UniqueKeySafeLoader", "load", "load_file", "load_json"]

_MERGE_TAG = "tag:yaml.org,2002:merge"


class DuplicateKeyError(ConstructorError):
    """A mapping repeats a key (YAML 1.2.2 section 3.2.1.1), or a JSON object a name."""


class UniqueKeySafeLoader(yaml.SafeLoader):
    """PyYAML's safe loader, refusing a key repeated in one mapping."""

    def __init__(self, stream: str | bytes | IO[str] | IO[bytes]) -> None:
        super().__init__(stream)
        self._checked_mappings: set[int] = set()

    def flatten_mapping(self, node: MappingNode) -> None:
        """Check the mapping's own keys, then expand its merge keys.

        ``SafeConstructor`` flattens every mapping before constructing it, and flattens a merged
        mapping before inserting its pairs, so each mapping is checked before any merged pair
        joins it. A mapping merged more than once is flattened again; it is checked only once.
        """
        if id(node) not in self._checked_mappings:
            self._checked_mappings.add(id(node))
            self._refuse_repeated_keys(node)
        super().flatten_mapping(node)

    def _refuse_repeated_keys(self, node: MappingNode) -> None:
        first_marks: dict[Any, Any] = {}
        for key_node, _value_node in node.value:
            if key_node.tag == _MERGE_TAG:
                continue
            key = self.construct_object(key_node, deep=True)
            try:
                first = first_marks.setdefault(key, key_node.start_mark)
            except TypeError:
                # An unhashable key: SafeConstructor refuses it when it builds the mapping
                continue
            if first is not key_node.start_mark:
                raise DuplicateKeyError(
                    "while constructing a mapping",
                    node.start_mark,
                    f"found duplicate key {key!r} "
                    f"(first defined at line {first.line + 1}, column {first.column + 1})",
                    key_node.start_mark,
                )


def load(stream: str | bytes | IO[str] | IO[bytes]) -> Any:
    """Parse one YAML document from text, bytes or a stream; a repeated key is refused."""
    return yaml.load(stream, Loader=UniqueKeySafeLoader)


def load_file(path: str | os.PathLike[str]) -> Any:
    """Parse the YAML file at ``path``; a repeated key is refused.

    The file is read as bytes, so PyYAML takes the encoding from the file (UTF-16 by its byte
    order mark, otherwise UTF-8; YAML 1.2.2 section 5.2), not from the platform's locale.
    """
    with open(path, "rb") as stream:
        return load(stream)


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for name, value in pairs:
        if name in obj:
            raise DuplicateKeyError(None, None, f"found duplicate key {name!r} in a JSON object")
        obj[name] = value
    return obj


def load_json(text: str | bytes) -> Any:
    """Parse a JSON document; a name repeated in one object is refused.

    RFC 8259 section 4 says names "SHOULD be unique" and leaves the result of a repeated one to
    the parser; Python's ``json`` keeps the last. MILIA treats a repeated name as YAML treats a
    repeated key.
    """
    return json.loads(text, object_pairs_hook=_unique_object)
