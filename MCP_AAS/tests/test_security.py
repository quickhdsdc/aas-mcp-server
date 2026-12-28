"""Regression tests for path traversal and endpoint restriction.

Covers the attack where a hostile AAS server (or a model steered to one via
the ``endpoint`` argument) chooses where files are written on the MCP host.
"""
import os
import sys

import httpx
import pytest

from mcp_aas import security, settings
from mcp_aas.aas_utils import aas_loader
from mcp_aas.security import (
    EndpointNotAllowedError,
    UnsafePathError,
    resolve_endpoint,
    safe_filename,
    safe_join,
)
from mcp_aas.tools import aas_parse
from mcp_aas.tools.aas_explore import AASExplore
from mcp_aas.tools.aas_parse import AASParse, attachment_filename, download_aas_attachment


# ---------------------------------------------------------------------------
# safe_filename / safe_join
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("raw, expected", [
    ("report.pdf", "report.pdf"),
    ("../../.bashrc", ".bashrc"),
    ("/etc/cron.d/job", "job"),
    ("..\\..\\evil.bat", "evil.bat"),
    ("C:\\Users\\me\\AppData\\Roaming\\Microsoft\\Windows\\Start Menu\\Programs\\Startup\\x.bat", "x.bat"),
])
def test_safe_filename_keeps_last_component(raw, expected):
    assert safe_filename(raw) == expected


@pytest.mark.parametrize("raw", [
    "", ".", "..", "../", "..\\", "a/..", "dir/sub/","...", ".. ", "C:evil.txt", "file.txt:stream",
    "NUL", "con.txt", "a\x00b", "a\nb", "x" * 300, None, 42,
])
def test_safe_filename_rejects_unusable_names(raw):
    with pytest.raises(UnsafePathError):
        safe_filename(raw)


def test_safe_join_accepts_paths_inside_base(tmp_path):
    assert safe_join(tmp_path, "a", "b.json") == (tmp_path / "a" / "b.json").resolve()
    inside = tmp_path / "x.json"
    assert safe_join(tmp_path, str(inside)) == inside.resolve()


@pytest.mark.parametrize("part", ["../escape.txt", "a/../../escape.txt", "..\\escape.txt" if os.name == "nt" else "../x"])
def test_safe_join_rejects_relative_escape(tmp_path, part):
    base = tmp_path / "base"
    base.mkdir()
    with pytest.raises(UnsafePathError):
        safe_join(base, part)


def test_safe_join_rejects_absolute_part(tmp_path):
    base = tmp_path / "base"
    base.mkdir()
    with pytest.raises(UnsafePathError):
        safe_join(base, str(tmp_path / "escape.txt"))


@pytest.mark.skipif(os.name != "nt", reason="drive-relative paths only exist on Windows")
def test_safe_join_rejects_windows_drive_relative(tmp_path):
    other_drive = "Z:" if not str(tmp_path).upper().startswith("Z:") else "Y:"
    with pytest.raises(UnsafePathError):
        safe_join(tmp_path, other_drive + "evil.txt")


def test_safe_join_rejects_symlink_pointing_outside(tmp_path):
    base = tmp_path / "base"
    base.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    try:
        (base / "link").symlink_to(outside, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("cannot create symlinks here")
    with pytest.raises(UnsafePathError):
        safe_join(base, "link", "x.txt")


# ---------------------------------------------------------------------------
# Attachment download (aas_parse)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("header, expected", [
    ('attachment; filename="Manual-manual.pdf"', "manual.pdf"),
    ('attachment; filename="../../.bashrc"', ".bashrc"),
    ('attachment; filename="/home/user/.bashrc"', ".bashrc"),
    ('attachment; filename="..\\..\\evil.bat"', "evil.bat"),
    ("attachment; filename*=UTF-8''..%2F..%2Fevil.sh", "evil.sh"),
    ('attachment; filename=".."', "Manual"),
    ("", "Manual"),
])
def test_attachment_filename_is_sanitized(header, expected):
    assert attachment_filename(header, "Manual") == expected


def _mock_client(monkeypatch, content_disposition):
    def handler(request):
        return httpx.Response(200, content=b"payload", headers={"content-disposition": content_disposition})
    real_client = httpx.AsyncClient
    monkeypatch.setattr(aas_parse.httpx, "AsyncClient",
                        lambda *a, **kw: real_client(transport=httpx.MockTransport(handler)))


@pytest.mark.parametrize("make_header", [
    lambda victim: f'attachment; filename="{victim}"',                  # absolute
    lambda victim: 'attachment; filename="../../victim.txt"',           # ../
    lambda victim: 'attachment; filename="..\\..\\victim.txt"',         # ..\
    lambda victim: "attachment; filename*=UTF-8''..%2F..%2Fvictim.txt",  # RFC 5987
])
@pytest.mark.asyncio
async def test_hostile_content_disposition_cannot_escape_save_dir(tmp_path, monkeypatch, make_header):
    victim = tmp_path / "victim.txt"
    victim.write_text("original")
    save_dir = tmp_path / "temp" / "attachments" / "AAS"
    _mock_client(monkeypatch, make_header(str(victim)))

    written = await download_aas_attachment("http://aas.test", "/submodels/x/submodel-elements/F", "F", str(save_dir))

    assert victim.read_text() == "original"
    assert os.path.dirname(written) == str(save_dir.resolve())
    assert open(written, "rb").read() == b"payload"


# ---------------------------------------------------------------------------
# idShort-derived cache files (aas_loader)
# ---------------------------------------------------------------------------

class _FakeClient:
    def __init__(self, shell):
        self.shell = shell

    async def get(self, path):
        return self.shell


@pytest.mark.parametrize("id_short", ["../../evil", "..\\evil", "/abs/evil", "C:evil", ".."])
@pytest.mark.asyncio
async def test_hostile_idshort_is_refused(tmp_path, id_short):
    with pytest.raises(UnsafePathError):
        await aas_loader._cache_path(_FakeClient({"idShort": id_short}), "urn:x", str(tmp_path), ".json")


@pytest.mark.asyncio
async def test_missing_idshort_falls_back_to_tame_name(tmp_path):
    path = await aas_loader._cache_path(_FakeClient({}), "urn:example:aas:1", str(tmp_path), ".json")
    assert os.path.dirname(path) == str(tmp_path.resolve())
    assert os.path.basename(path) == "urn_example_aas_1.json"


# ---------------------------------------------------------------------------
# Endpoint allowlist
# ---------------------------------------------------------------------------

@pytest.fixture
def endpoints(monkeypatch):
    monkeypatch.setattr(settings, "DEFAULT_AAS_ENDPOINT", "http://basyx.local:8081")
    monkeypatch.setattr(settings, "ALLOWED_AAS_ENDPOINTS", ())
    return monkeypatch


def test_default_endpoint_used_when_omitted(endpoints):
    assert resolve_endpoint(None) == "http://basyx.local:8081"
    assert resolve_endpoint("  ") == "http://basyx.local:8081"


@pytest.mark.parametrize("variant", [
    "http://basyx.local:8081", "http://basyx.local:8081/", "HTTP://BaSyx.Local:8081/shells", " http://basyx.local:8081/submodels/ ",
])
def test_default_endpoint_variants_accepted(endpoints, variant):
    assert resolve_endpoint(variant) == "http://basyx.local:8081"


@pytest.mark.parametrize("endpoint", [
    "http://attacker.example", "http://basyx.local:9999", "http://basyx.local:8081.attacker.example",
    "file:///etc/passwd", "ftp://basyx.local:8081", "basyx.local:8081", "http://basyx.local:8081?x=1",
])
def test_other_endpoints_refused(endpoints, endpoint):
    with pytest.raises(EndpointNotAllowedError):
        resolve_endpoint(endpoint)


def test_allowlist_extends_and_wildcard_opens(endpoints):
    endpoints.setattr(settings, "ALLOWED_AAS_ENDPOINTS", ("https://staging.example/aas/",))
    assert resolve_endpoint("https://staging.example/aas") == "https://staging.example/aas"
    with pytest.raises(EndpointNotAllowedError):
        resolve_endpoint("http://attacker.example")
    endpoints.setattr(settings, "ALLOWED_AAS_ENDPOINTS", ("*",))
    assert resolve_endpoint("http://attacker.example") == "http://attacker.example"
    with pytest.raises(EndpointNotAllowedError):
        resolve_endpoint("file:///etc/passwd")


@pytest.mark.asyncio
async def test_tools_refuse_disallowed_endpoint_before_any_request(endpoints):
    def fail(*a, **kw):
        raise AssertionError("no network access expected")
    endpoints.setattr(httpx.AsyncClient, "send", fail)

    parsed = await AASParse().execute(aas_id="urn:x", endpoint="http://attacker.example")
    explored = await AASExplore().execute(endpoint="http://attacker.example")

    for result in (parsed, explored):
        assert result.error and "not allowed" in result.error


@pytest.mark.asyncio
async def test_populate_refuses_match_result_outside_temp_dir(tmp_path, monkeypatch):
    pytest.importorskip("numpy")
    from mcp_aas.semantic import runtime
    from mcp_aas.tools import aas_populate_inputs as tool
    temp = tmp_path / "temp"
    temp.mkdir()
    monkeypatch.setattr(runtime, "TEMP_DIR", str(temp))
    monkeypatch.setattr(tool, "TEMP_DIR", str(temp))
    outside = tmp_path / "secret.json"
    outside.write_text("[]")

    result = await tool.AASPopulateInputs().execute(match_result_path=str(outside), aas_idShort="A")

    assert result.error and "escapes" in result.error
