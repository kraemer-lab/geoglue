"""Compatibility shim for the ``cdo`` Python bindings.

``cdo.cdo.getCdoVersion`` returns the raw version string reported by
``cdo -V``, which for some distributions (e.g. Homebrew, ``2.6.6_1``)
contains suffixes that are not valid PEP 440 versions. The bindings then
call :func:`packaging.version.parse` on it, raising ``InvalidVersion``.
This patches ``getCdoVersion`` to return only the leading numeric version.
"""

import re

import cdo.cdo  # pyright: ignore[reportMissingTypeStubs]

_original_getCdoVersion = cdo.cdo.getCdoVersion


def _getCdoVersion(path2cdo, verbose=False):
    version = _original_getCdoVersion(path2cdo, verbose)
    if verbose:
        return version
    match = re.match(r"\d+(\.\d+)*", version.strip())
    return match.group(0) if match else version


if not getattr(cdo.cdo.getCdoVersion, "_geoglue_patched", False):
    _getCdoVersion._geoglue_patched = True  # type: ignore[attr-defined]
    cdo.cdo.getCdoVersion = _getCdoVersion
