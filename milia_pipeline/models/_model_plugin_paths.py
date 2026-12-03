"""Model plugin directories: the built-in container plus the configured user paths.

``plugin_paths`` in the ``models.plugins`` configuration lists **user** paths. Each
is resolved as follows:

1. ``~`` is expanded.
2. An absolute path is used as given.
3. A relative path resolves against the configuration root (the ``configs/``
   directory, or the directory of a single configuration file), not the current
   working directory.
4. If that directory does not exist but the path exists relative to the current
   working directory, the old resolution is used with a ``DeprecationWarning``
   attributed to the configuration root (removal in MILIA 2.0.0).
5. A path that is not an existing directory is logged and skipped.

The built-in container (``milia_pipeline/plugins/models``) is added first when
``include_builtin`` is set. Every path is ``resolve()``d and each directory is
returned once, in order. The rule is shared with the transform and descriptor plugin
systems (``milia_pipeline.plugins._plugin_paths``).
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

from milia_pipeline.plugins._plugin_paths import (
    LEGACY_RESOLUTION_REMOVAL_VERSION,
    resolve_plugin_paths,
    working_directory_base,
)

CWD_FALLBACK_REMOVAL_VERSION = LEGACY_RESOLUTION_REMOVAL_VERSION


def builtin_model_plugins_directory() -> Path:
    """The built-in model plugin container, resolved (independent of the working directory)."""
    from milia_pipeline.plugins import get_model_plugins_directory

    return get_model_plugins_directory().resolve()


def resolve_model_plugin_paths(
    plugin_paths: Iterable[str], config_root: Path, include_builtin: bool = True
) -> list[Path]:
    """
    The directories to scan for model plugins (the rule of ``milia_pipeline.plugins._plugin_paths``).

    Args:
        plugin_paths: The configured user paths.
        config_root: The configuration root that relative paths resolve against
            (see ``milia_pipeline.config.get_config_root``).
        include_builtin: Whether to add the built-in container first.

    Returns:
        Existing, resolved directories without duplicates, in order.
    """
    return resolve_plugin_paths(
        plugin_paths,
        config_root,
        builtin=builtin_model_plugins_directory(),
        include_builtin=include_builtin,
        legacy_bases=(working_directory_base(),),
        kind="model",
    )
