from __future__ import annotations

import io
import json

import pytest

from sddb import _cache


class _Resp(io.BytesIO):
    headers: dict[str, str] = {}

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def test_legacy_sidecar_and_user_agent(tmp_path, monkeypatch):
    dest = tmp_path / "c.parquet"
    dest.write_bytes(b"old")
    etag = tmp_path / "c.parquet.etag"
    etag.write_text(json.dumps(["legacy", "list"]))
    seen = {}

    def fake_urlopen(req, timeout):
        seen.update(req.headers)
        return _Resp(b"PAR1 new PAR1")

    monkeypatch.setattr(_cache.urllib.request, "urlopen", fake_urlopen)
    _cache._http_fetch("https://x/c.parquet", dest, etag, refresh=False)
    assert dest.read_bytes() == b"PAR1 new PAR1"
    assert "If-none-match" not in seen
    assert seen["User-agent"].startswith("spatialdata-db-client/")


@pytest.mark.parametrize("url", ["s3://b/c.parquet", "ftp://h/c.parquet"])
def test_unsupported_scheme(url, tmp_path):
    with pytest.raises(ValueError, match=url.split(":")[0]):
        _cache.fetch_catalog(url, cache_dir=tmp_path)


class _HResp(_Resp):
    def __init__(self, body, headers):
        super().__init__(body)
        self.headers = headers


def test_truncated_download_is_not_installed_or_pinned(tmp_path, monkeypatch):
    dest = tmp_path / "c.parquet"
    etag = tmp_path / "c.parquet.etag"
    calls = []

    def fake_urlopen(req, timeout):
        calls.append(1)
        return _HResp(b"x" * 10, {"Content-Length": "100", "ETag": '"v1"'})

    monkeypatch.setattr(_cache.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(_cache.time, "sleep", lambda s: None)
    with pytest.raises(_cache.TruncatedDownloadError, match="10 of 100"):
        _cache._http_fetch("https://x/c.parquet", dest, etag, refresh=False)
    assert len(calls) == _cache._RETRIES + 1
    assert not dest.exists()
    assert not etag.exists()
    assert not list(tmp_path.glob("*.part"))


def test_parquet_without_footer_rejected_and_good_retry_installed(tmp_path, monkeypatch):
    dest = tmp_path / "c.parquet"
    etag = tmp_path / "c.parquet.etag"
    bodies = [b"PAR1 cut", b"PAR1 body PAR1"]

    def fake_urlopen(req, timeout):
        return _HResp(bodies.pop(0), {"ETag": '"v2"'})

    monkeypatch.setattr(_cache.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(_cache.time, "sleep", lambda s: None)
    _cache._http_fetch("https://x/c.parquet", dest, etag, refresh=False)
    assert dest.read_bytes() == b"PAR1 body PAR1"
    assert json.loads(etag.read_text()) == {"etag": '"v2"'}


def test_429_honours_retry_after(tmp_path, monkeypatch):
    import email.message
    import urllib.error

    dest = tmp_path / "c.json"
    hdrs = email.message.Message()
    hdrs["Retry-After"] = "7"
    seq = [urllib.error.HTTPError("https://x/c.json", 429, "slow down", hdrs, None)]
    slept = []

    def fake_urlopen(req, timeout):
        if seq:
            raise seq.pop()
        return _HResp(b"{}", {})

    monkeypatch.setattr(_cache.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(_cache.time, "sleep", slept.append)
    _cache._http_fetch("https://x/c.json", dest, tmp_path / "e", refresh=False)
    assert slept == [7.0]
    assert dest.read_bytes() == b"{}"


def test_404_is_not_retried(tmp_path, monkeypatch):
    import urllib.error

    calls = []

    def fake_urlopen(req, timeout):
        calls.append(1)
        raise urllib.error.HTTPError("https://x/c.json", 404, "nope", None, None)

    monkeypatch.setattr(_cache.urllib.request, "urlopen", fake_urlopen)
    with pytest.raises(urllib.error.HTTPError):
        _cache._http_fetch("https://x/c.json", tmp_path / "c.json", tmp_path / "e", refresh=False)
    assert calls == [1]
