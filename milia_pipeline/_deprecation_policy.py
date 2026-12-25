"""The release that removes MILIA's deprecated functionality: one value for every deprecation.

A deprecation names the first major release after at least one minor release that carries it
(Semantic Versioning 2.0.0, FAQ "How should I handle deprecating functionality?"). Deprecations first
shipped in 2.0.0 cannot be removed before 3.0.0, and those of earlier releases were postponed to the
same release, so every deprecation warning, help text and document names this value. Postponing it
again changes this value, every text that spells it out and the changelog in the release that
postpones it; ``tests/test_deprecation_policy.py`` checks that no warning names a release that is
not after the running version. This module imports nothing, so any MILIA module can read it.
"""

from __future__ import annotations

__all__ = ["REMOVAL_VERSION"]

REMOVAL_VERSION = "3.0.0"
