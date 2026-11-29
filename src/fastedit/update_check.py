"""Release check against the fork's GitHub repo — surfaces new releases to callers.

This fork is not published on PyPI: the ``fastedits`` name on PyPI belongs
to upstream, so a PyPI lookup would report upstream's releases, not this
fork's. The latest release is the ``version`` field of ``pyproject.toml`` on
the fork's ``main`` branch, the branch the installer tracks, and an update
is a re-run of the installer one-liner (:data:`INSTALL_COMMAND`).

Primary consumers:

* MCP server: checks on startup (async), attaches a one-line banner to the
  first successful ``fast_edit`` / ``fast_batch_edit`` response so the host
  LLM can relay the notice to the human operator. The model cannot run the
  installer, so the notice is aimed at the user through the model.
* CLI: prints a stderr notice before exit when invoked by a human.
* ``fastedit doctor``: reports the installed and latest versions.

Behavior:

* Caches the result in ``~/.cache/fastedit/update-check.json`` for 24 hours
  so we don't hit GitHub on every call. The cache records the URL it was
  read from, and an entry from any other source is ignored: releases before
  0.6.0 cached upstream's PyPI version in the same file, and trusting that
  entry would announce an upstream release as an update of this fork.
* Silent on any failure — network, parse error, missing cache dir. Never
  raises: the check is advisory and must never break the command it rides on.
* Disabled when ``FASTEDIT_NO_UPDATE_CHECK=1`` is set.

Uses stdlib ``urllib`` and ``tomllib`` — no new dependency.
"""
from __future__ import annotations

import json
import os
import time
import tomllib
from importlib import metadata
from pathlib import Path

RELEASE_URL = "https://raw.githubusercontent.com/Emasoft/fastedit/main/pyproject.toml"
INSTALL_COMMAND = (
    "curl -fsSL https://raw.githubusercontent.com/Emasoft/fastedit/main/scripts/install-dev.sh | bash"
)
CACHE_TTL_S = 24 * 60 * 60  # 24 h
CACHE_PATH = Path.home() / ".cache" / "fastedit" / "update-check.json"
FETCH_TIMEOUT_S = 2.5


def _installed_version() -> str | None:
    try:
        return metadata.version("fastedits")
    except metadata.PackageNotFoundError:
        return None


def _parse_version(v: str) -> tuple[int, ...]:
    """PEP-440-ish tuple parse — enough to compare dotted release numbers.
    Anything non-numeric (e.g. ``0.2.6rc1``) collapses to the numeric prefix
    so ``0.2.6rc1`` < ``0.2.6``, which is the conservative direction."""
    parts: list[int] = []
    for chunk in v.split("."):
        num = ""
        for ch in chunk:
            if ch.isdigit():
                num += ch
            else:
                break
        if not num:
            break
        parts.append(int(num))
    return tuple(parts)


def _read_cache() -> dict | None:
    """The cached entry, or None when it is missing, unreadable, or was read
    from a source other than :data:`RELEASE_URL` (see the module docstring)."""
    try:
        with CACHE_PATH.open("r", encoding="utf-8") as f:
            cached = json.load(f)
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(cached, dict) or cached.get("source") != RELEASE_URL:
        return None
    return cached


def _write_cache(payload: dict) -> None:
    try:
        CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        with CACHE_PATH.open("w", encoding="utf-8") as f:
            json.dump(payload, f)
    except OSError:
        pass


def _fetch_latest_release() -> str | None:
    try:
        from urllib.request import Request, urlopen

        req = Request(RELEASE_URL, headers={"User-Agent": "fastedit-update-check"})
        with urlopen(req, timeout=FETCH_TIMEOUT_S) as resp:
            data = tomllib.loads(resp.read().decode("utf-8"))
        version = data.get("project", {}).get("version")
        return version if isinstance(version, str) else None
    except Exception:  # noqa: BLE001 -- deliberate: any network/TOML/shape hiccup must yield None (no update notice), never propagate into the CLI
        return None


def get_version_info() -> tuple[str | None, str | None]:
    """Return ``(current, latest)`` version pair.

    Current is ``None`` when fastedits isn't importable (e.g. running from a
    source checkout without install). Latest is ``None`` when GitHub can't be
    reached, the network check is disabled via ``FASTEDIT_NO_UPDATE_CHECK=1``,
    or the cache is empty and the fetch fails. Uses the same 24-hour cache
    as :func:`get_update_notice`.
    """
    current = _installed_version()
    if os.environ.get("FASTEDIT_NO_UPDATE_CHECK") == "1":
        return current, None

    cached = _read_cache()
    now = int(time.time())
    latest: str | None = None

    if cached and now - cached.get("checked_at", 0) < CACHE_TTL_S:
        latest = cached.get("latest")
    else:
        latest = _fetch_latest_release()
        if latest:
            _write_cache({"source": RELEASE_URL, "latest": latest, "checked_at": now})
        elif cached:
            latest = cached.get("latest")

    return current, latest


def get_update_notice() -> str | None:
    """Return a one-line notice string if a newer release exists, else None.

    Hits the cache first; only contacts GitHub when the cache is missing,
    older than ``CACHE_TTL_S``, or from another source. Safe to call from
    sync code paths.
    """
    current, latest = get_version_info()
    if not current or not latest:
        return None

    try:
        if _parse_version(latest) <= _parse_version(current):
            return None
    except Exception:  # noqa: BLE001 -- deliberate: malformed remote version strings must suppress the notice, never crash the CLI
        return None

    return (
        f"[fastedit {latest} available — you're on {current}. "
        f"Update: {INSTALL_COMMAND}"
        f"  (restart the MCP server after)]"
    )


async def get_update_notice_async() -> str | None:
    """Async-safe wrapper for :func:`get_update_notice`.

    Runs the (potentially blocking) GitHub fetch in a worker thread so the
    MCP server's event loop stays responsive during startup.
    """
    import asyncio

    return await asyncio.to_thread(get_update_notice)
