"""Input hardening for values that cross a trust boundary.

Two kinds of untrusted input reach this server:

* Tool arguments chosen by the model. Text the model reads (an AAS
  description, a document, a web page) can steer them, so an ``endpoint``
  argument must not be able to point the server at an arbitrary host.
* Data returned by the AAS server: ``idShort`` values, ``Content-Disposition``
  file names, element lists. A hostile or compromised server controls all of it.

Any such value that becomes part of a local file path goes through
:func:`safe_filename` and/or :func:`safe_join`. Any ``endpoint`` argument goes
through :func:`resolve_endpoint`.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Iterable, Optional, Union
from urllib.parse import urlsplit

from mcp_aas import settings


class UnsafePathError(ValueError):
    """A file name or path would escape its intended directory."""


class EndpointNotAllowedError(ValueError):
    """An endpoint argument is not on the configured allowlist."""


# ---------------------------------------------------------------------------
# File names and paths
# ---------------------------------------------------------------------------

# Device names that Windows resolves regardless of directory or extension.
_WINDOWS_RESERVED = frozenset(
    {"CON", "PRN", "AUX", "NUL"}
    | {f"COM{i}" for i in range(1, 10)}
    | {f"LPT{i}" for i in range(1, 10)}
)
_MAX_NAME_LEN = 255


def safe_filename(name: object) -> str:
    """Reduce ``name`` to a single, harmless path component.

    Directory parts are dropped (``/`` and ``\\`` are both treated as
    separators, whatever the host OS). Raises :class:`UnsafePathError` if
    nothing usable remains or the name is still dangerous on Windows
    (drive / alternate-data-stream colon, reserved device names).
    """
    if not isinstance(name, str):
        raise UnsafePathError(f"File name must be a string, got {type(name).__name__}")
    base = name.replace("\\", "/").rsplit("/", 1)[-1]
    # Windows silently strips trailing dots and spaces, so "..." or ".. " would
    # otherwise collapse to something we did not check.
    base = base.strip().rstrip(". ")
    if not base or base in (".", ".."):
        raise UnsafePathError(f"Unusable file name: {name!r}")
    if any(ord(c) < 0x20 or c == "\x7f" for c in base):
        raise UnsafePathError(f"File name contains control characters: {name!r}")
    if ":" in base:
        raise UnsafePathError(f"File name contains ':': {name!r}")
    if base.split(".", 1)[0].upper() in _WINDOWS_RESERVED:
        raise UnsafePathError(f"File name is a reserved device name: {name!r}")
    if len(base) > _MAX_NAME_LEN:
        raise UnsafePathError(f"File name longer than {_MAX_NAME_LEN} characters")
    return base


def safe_join(base_dir: Union[str, os.PathLike], *parts: Union[str, os.PathLike]) -> Path:
    """Join ``parts`` onto ``base_dir`` and refuse any result outside it.

    Both sides are resolved first, so ``..``, absolute parts, drive-relative
    parts and symlinks inside ``base_dir`` that point elsewhere are all caught.
    """
    base = Path(base_dir).resolve()
    candidate = base.joinpath(*parts).resolve()
    if candidate != base and base not in candidate.parents:
        raise UnsafePathError(f"Path escapes {base}: {candidate}")
    return candidate


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

_TRAILING_COLLECTION = re.compile(r"/(?:shells|submodels)/?$")


def canonical_endpoint(endpoint: str) -> str:
    """Normalize an AAS server base URL for use and comparison.

    Strips whitespace, a trailing ``/shells`` or ``/submodels`` and trailing
    slashes; lower-cases scheme and host. Only http(s) URLs are accepted.
    """
    raw = _TRAILING_COLLECTION.sub("", (endpoint or "").strip()).rstrip("/")
    parts = urlsplit(raw)
    if parts.scheme.lower() not in ("http", "https") or not parts.netloc:
        raise EndpointNotAllowedError(f"Not an http(s) URL: {endpoint!r}")
    if parts.query or parts.fragment:
        raise EndpointNotAllowedError(f"Endpoint must not carry a query or fragment: {endpoint!r}")
    return f"{parts.scheme.lower()}://{parts.netloc.lower()}{parts.path.rstrip('/')}"


def _allowed(default: str, extra: Iterable[str]) -> tuple[bool, set[str]]:
    allow_any = False
    allowed = {canonical_endpoint(default)}
    for entry in extra:
        if entry == "*":
            allow_any = True
        else:
            allowed.add(canonical_endpoint(entry))
    return allow_any, allowed


def resolve_endpoint(endpoint: Optional[str]) -> str:
    """Return the endpoint a tool should use, or raise if it is not allowed.

    ``None``/empty falls back to ``AAS_SERVER_ENDPOINT``. Anything else must
    match ``AAS_SERVER_ENDPOINT`` or an entry of ``AAS_ALLOWED_ENDPOINTS``
    after normalization. ``AAS_ALLOWED_ENDPOINTS=*`` disables the check.
    """
    allow_any, allowed = _allowed(settings.DEFAULT_AAS_ENDPOINT, settings.ALLOWED_AAS_ENDPOINTS)
    if not endpoint or not str(endpoint).strip():
        return canonical_endpoint(settings.DEFAULT_AAS_ENDPOINT)
    candidate = canonical_endpoint(endpoint)
    if allow_any or candidate in allowed:
        return candidate
    raise EndpointNotAllowedError(
        f"Endpoint {candidate!r} is not allowed. Omit 'endpoint' to use the configured "
        f"AAS server, or add it to AAS_ALLOWED_ENDPOINTS on the MCP server."
    )
