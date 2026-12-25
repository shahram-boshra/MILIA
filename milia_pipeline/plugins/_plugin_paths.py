"""Plugin directories: one rule for transform, descriptor and model plugins.

Each plugin system scans its built-in container plus the ``plugin_paths`` its configuration
lists. The rule (as for Cargo, Docker Compose and ESLint: a path in a configuration file is
relative to that file's location; a program's own files are found through its package):

1. The built-in container is package-relative (independent of the working directory) and is
   added first when ``include_builtin`` is set.
2. A configured path has ``~`` expanded; an absolute path is used as given; a relative path
   resolves against the configuration root (the ``configs/`` directory, or the directory of a
   single configuration file).
3. When that directory does not exist but the path exists under the system's former base (the
   working directory for transform and model plugins, the directory holding the package for
   descriptor plugins), it is used with a ``DeprecationWarning`` attributed to the
   configuration root (removal in MILIA 3.0.0).
4. An entry that names the built-in container while ``include_builtin`` is set is dropped with
   a message: the container is already added.
5. A path that is not an existing directory is logged and skipped.

Every path is ``resolve()``d and each directory is returned once, in order. A path given on the
command line (``--plugin-path``) is not configuration: it is relative to the working directory.
"""

from __future__ import annotations

import logging
import warnings
from collections.abc import Iterable, Sequence
from pathlib import Path

from milia_pipeline._deprecation_policy import REMOVAL_VERSION

logger = logging.getLogger(__name__)

LEGACY_RESOLUTION_REMOVAL_VERSION = REMOVAL_VERSION


def package_parent_directory() -> Path:
    """The directory holding the ``milia_pipeline`` package (descriptor plugins' former base)."""
    import milia_pipeline

    return Path(milia_pipeline.__file__).resolve().parent.parent


def working_directory_base() -> tuple[Path, str]:
    """The working directory as a former base (transform and model plugins)."""
    return Path.cwd(), "the working directory"


def package_parent_base() -> tuple[Path, str]:
    """The directory holding the package as a former base (descriptor plugins)."""
    return package_parent_directory(), "the directory holding the milia_pipeline package"


def _resolve_entry(
    raw: str, config_root: Path, legacy_bases: Sequence[tuple[Path, str]], kind: str
) -> Path | None:
    """Resolve one ``plugin_paths`` entry; ``None`` if it is not an existing directory."""
    path = Path(raw).expanduser()
    if path.is_absolute():
        candidate = path
    else:
        candidate = config_root / path
        if not candidate.exists():
            for base, label in legacy_bases:
                legacy = base / path
                if legacy.is_dir():
                    message = (
                        f"{kind.capitalize()} plugin path {raw!r} was found relative to "
                        f"{label} ({legacy.resolve()}), not to the configuration root "
                        f"({config_root}). Relative plugin_paths resolve against the "
                        f"configuration root; the former resolution will be removed in MILIA "
                        f"{LEGACY_RESOLUTION_REMOVAL_VERSION}. Use a path relative to "
                        f"{config_root} or an absolute path."
                    )
                    warnings.warn_explicit(
                        message, DeprecationWarning, filename=str(config_root), lineno=0
                    )
                    logger.warning(message)
                    candidate = legacy
                    break

    if not candidate.is_dir():
        reason = "is not a directory" if candidate.exists() else "does not exist"
        logger.warning(f"{kind.capitalize()} plugin path {raw!r} skipped: {candidate} {reason}")
        return None
    return candidate.resolve()


def configuration_root() -> Path | None:
    """The configuration root of this process, or ``None`` when there is no configuration.

    Paths given outside a configuration file (a library call without ``configs/``) are
    relative to the working directory, as for Cargo's command-line and environment values.
    """
    from milia_pipeline.config.config_loader import get_config_root

    try:
        return get_config_root()
    except Exception as e:  # no ./configs and no --config: no configuration root
        logger.debug(
            f"No configuration root ({e}); relative plugin paths use the working directory"
        )
        return None


def resolve_plugin_paths(
    plugin_paths: Iterable[str],
    config_root: Path | None,
    *,
    builtin: Path,
    include_builtin: bool = True,
    legacy_bases: Sequence[tuple[Path, str]] = (),
    kind: str = "plugin",
) -> list[Path]:
    """
    The directories to scan for one plugin system.

    Args:
        plugin_paths: The configured user paths.
        config_root: The configuration root that relative paths resolve against
            (see :func:`configuration_root`); ``None``: the working directory, without the
            former bases.
        builtin: The system's package-relative built-in container.
        include_builtin: Whether to add the built-in container first.
        legacy_bases: Former bases of relative paths as ``(directory, description)``, still
            honoured with a deprecation.
        kind: The plugin system's name in messages (``transform``, ``descriptor``, ``model``).

    Returns:
        Existing, resolved directories without duplicates, in order.
    """
    if config_root is None:
        root, legacy_bases = Path.cwd().resolve(), ()
    else:
        root = Path(config_root).expanduser().resolve()
    container = Path(builtin).resolve()
    candidates: list[Path] = [container] if include_builtin else []
    for raw in plugin_paths:
        resolved = _resolve_entry(str(raw), root, legacy_bases, kind)
        if resolved is None:
            continue
        if include_builtin and resolved == container:
            logger.info(
                f"{kind.capitalize()} plugin path {raw!r} names the built-in container, which "
                f"include_builtin already adds; remove it from plugin_paths."
            )
            continue
        candidates.append(resolved)

    return list(dict.fromkeys(candidates))
