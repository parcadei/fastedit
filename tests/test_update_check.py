"""The release check reads the fork's GitHub pyproject, never PyPI.

Each test points the module at a real HTTP server on 127.0.0.1 and at a
cache file in its own tmp_path, so no test touches the network or the
user's cache.
"""
from __future__ import annotations

import json
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from fastedit import update_check


def _serve(body: bytes):
    """Start a local server that answers every GET with ``body``."""

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Type", "text/plain")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


@pytest.fixture
def isolated(tmp_path, monkeypatch):
    """Cache in tmp_path, update check enabled, a release served locally."""
    monkeypatch.delenv("FASTEDIT_NO_UPDATE_CHECK", raising=False)
    monkeypatch.setattr(update_check, "CACHE_PATH", tmp_path / "update-check.json")
    server = _serve(b"[project]\nname = \"fastedits\"\nversion = \"9.9.9\"\n")
    url = f"http://127.0.0.1:{server.server_address[1]}/pyproject.toml"
    monkeypatch.setattr(update_check, "RELEASE_URL", url)
    try:
        yield tmp_path / "update-check.json", url
    finally:
        server.shutdown()
        server.server_close()


def test_release_url_is_the_fork_main_pyproject():
    """The default source is the fork's main-branch pyproject.toml, not PyPI."""
    assert update_check.RELEASE_URL == (
        "https://raw.githubusercontent.com/Emasoft/fastedit/main/pyproject.toml"
    )
    assert "pypi" not in update_check.RELEASE_URL


def test_latest_is_the_version_in_the_served_pyproject(isolated):
    """The latest version is read from [project].version and cached with its source."""
    cache, url = isolated
    _current, latest = update_check.get_version_info()
    assert latest == "9.9.9"
    entry = json.loads(cache.read_text(encoding="utf-8"))  # ubs:ignore -- a malformed cache must fail this test loudly
    assert entry["source"] == url
    assert entry["latest"] == "9.9.9"


def test_a_cache_entry_from_another_source_is_ignored(isolated):
    """An entry written by a PyPI-reading release (no source key) is not trusted."""
    cache, _url = isolated
    cache.write_text(json.dumps({"latest": "99.0.0", "checked_at": int(time.time())}), encoding="utf-8")
    _current, latest = update_check.get_version_info()
    assert latest == "9.9.9"


def test_the_notice_names_the_installer_not_pypi(isolated):
    """A newer release is announced with the installer one-liner, never a PyPI command."""
    cache, url = isolated
    cache.write_text(
        json.dumps({"source": url, "latest": "99.0.0", "checked_at": int(time.time())}),
        encoding="utf-8",
    )
    notice = update_check.get_update_notice()
    assert notice is not None
    assert update_check.INSTALL_COMMAND in notice
    assert "pip install" not in notice
    assert "uv tool upgrade" not in notice


def test_an_unreachable_release_url_gives_no_latest(tmp_path, monkeypatch):
    """With nothing listening and no cache, the check yields no version and no notice."""
    monkeypatch.delenv("FASTEDIT_NO_UPDATE_CHECK", raising=False)
    monkeypatch.setattr(update_check, "CACHE_PATH", tmp_path / "update-check.json")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    monkeypatch.setattr(update_check, "RELEASE_URL", f"http://127.0.0.1:{port}/pyproject.toml")
    assert update_check.get_version_info()[1] is None
    assert update_check.get_update_notice() is None


def test_doctor_names_the_installer_when_a_release_is_newer(isolated, capsys):
    """fastedit doctor reports a newer release with the installer one-liner, never a PyPI command."""
    from fastedit import doctor

    cache, url = isolated
    cache.write_text(
        json.dumps({"source": url, "latest": "99.0.0", "checked_at": int(time.time())}),
        encoding="utf-8",
    )
    doctor._check_package_version(doctor.Report())
    out = capsys.readouterr().out
    assert "99.0.0 available" in out
    assert update_check.INSTALL_COMMAND in out
    assert "uv tool upgrade" not in out
