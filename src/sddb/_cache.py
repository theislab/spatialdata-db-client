"""Cache directory resolution."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import warnings
from pathlib import Path

import platformdirs


def cache_dir(explicit: str | Path | None = None) -> Path:
    """Resolve and create the sddb cache directory.

    Precedence: ``explicit`` > ``SDDB_CACHE_DIR`` env var > ``platformdirs.user_cache_dir("sddb")``.

    Parameters
    ----------
    explicit
        Directory to use, overriding the environment and the default.

    Returns
    -------
    The (created) cache directory.
    """
    path = Path(explicit or os.environ.get("SDDB_CACHE_DIR") or platformdirs.user_cache_dir("sddb"))
    path = path.expanduser()
    path.mkdir(parents=True, exist_ok=True)
    return path


_resolve_cache = cache_dir


def _local_path(url: str) -> Path | None:
    """Return the local filesystem path for a ``file://`` URL or plain path, else None."""
    if url.startswith("file://"):
        return Path(urllib.parse.unquote(urllib.parse.urlparse(url).path))
    if "://" not in url:
        return Path(url).expanduser()
    return None


def catalog_cache_path(url: str, *, cache_dir: str | Path | None = None) -> Path:
    """Return the cache file path a catalog ``url`` is stored at (without fetching)."""
    digest = hashlib.sha256(url.encode()).hexdigest()[:12]
    name = Path(urllib.parse.urlparse(url).path).name or "catalog.parquet"
    folder = _resolve_cache(cache_dir) / "catalog"
    folder.mkdir(parents=True, exist_ok=True)
    return folder / f"{digest}-{name}"


def _file_sha256(path: str | Path) -> str:
    """``"sha256:<hex>"`` of a file's bytes, read in 1 MB chunks."""
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return "sha256:" + h.hexdigest()


def _age(path: Path) -> str:
    seconds = max(0.0, time.time() - path.stat().st_mtime)
    return f"{seconds / 3600:.1f} h" if seconds >= 3600 else f"{seconds / 60:.1f} min"


def _http_fetch(url: str, dest: Path, etag_file: Path, *, refresh: bool) -> None:
    """Conditional GET ``url`` into ``dest``; a 304 leaves the cached file untouched.

    The sidecar records which validator was stored (``etag`` or ``last_modified``) so the matching
    conditional header (``If-None-Match`` / ``If-Modified-Since``) is sent next time.
    """
    from sddb import __version__

    headers = {"User-Agent": f"spatialdata-db-client/{__version__}"}
    if not refresh and dest.exists() and etag_file.exists():
        try:
            stored = json.loads(etag_file.read_text())
        except ValueError:
            stored = {}
        if not isinstance(stored, dict):
            stored = {}
        if stored.get("etag"):
            headers["If-None-Match"] = stored["etag"]
        elif stored.get("last_modified"):
            headers["If-Modified-Since"] = stored["last_modified"]
    for attempt in range(_RETRIES + 1):
        req = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                _write_checked(resp, url, dest, etag_file)
            return
        except urllib.error.HTTPError as err:
            if err.code == 304:
                return
            if err.code not in _RETRY_CODES or attempt == _RETRIES:
                raise
            delay = _retry_after(err.headers.get("Retry-After") if err.headers else None, attempt)
        except (TimeoutError, ConnectionError, TruncatedDownloadError, urllib.error.URLError) as err:
            if isinstance(err, urllib.error.URLError) and not isinstance(err.reason, (TimeoutError, ConnectionError)):
                raise
            if attempt == _RETRIES:
                raise
            delay = _retry_after(None, attempt)
        time.sleep(delay)


_RETRIES = 3
_RETRY_CODES = {429, 500, 502, 503, 504}


class TruncatedDownloadError(OSError):
    """A download ended before all announced bytes arrived, or its parquet footer is missing."""


def _retry_after(value: str | None, attempt: int) -> float:
    """Seconds to wait: the server's ``Retry-After`` (seconds) if given, else 2, 4, 8 s backoff; capped at 60 s."""
    try:
        return min(60.0, max(0.0, float(value))) if value else float(2 ** (attempt + 1))
    except ValueError:
        return float(2 ** (attempt + 1))


def _write_checked(resp, url: str, dest: Path, etag_file: Path) -> None:
    """Stream ``resp`` to a unique temp file next to ``dest``, check it, then install it and its validator.

    The temp name is unique per call, so parallel processes never write the same file. The validator sidecar is
    written only after the size (and, for parquet, the ``PAR1`` footer) check passed, so a short file is never pinned.
    """
    fd, tmp_name = tempfile.mkstemp(dir=dest.parent, prefix=dest.name + ".", suffix=".part")
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            shutil.copyfileobj(resp, fh)
        size = tmp.stat().st_size
        expected = resp.headers.get("Content-Length")
        if expected is not None and expected.isdigit() and int(expected) != size:
            raise TruncatedDownloadError(f"download of {url} stopped at {size} of {expected} bytes")
        if dest.suffix == ".parquet":
            with tmp.open("rb") as fh:
                fh.seek(max(0, size - 4))
                if fh.read(4) != b"PAR1":
                    raise TruncatedDownloadError(f"download of {url} is not a complete parquet file (no PAR1 footer)")
        validator = {}
        if resp.headers.get("ETag"):
            validator["etag"] = resp.headers["ETag"]
        elif resp.headers.get("Last-Modified"):
            validator["last_modified"] = resp.headers["Last-Modified"]
        etag_file.unlink(missing_ok=True)  # never leave an old validator next to a new file
        os.replace(tmp, dest)
        if validator:
            _write_atomic(etag_file, json.dumps(validator))
    finally:
        tmp.unlink(missing_ok=True)


def _write_atomic(path: Path, text: str) -> None:
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".part")
    with os.fdopen(fd, "w") as fh:
        fh.write(text)
    os.replace(name, path)


def fetch_catalog(
    url: str, *, cache_dir: str | Path | None = None, refresh: bool = False, fallback: bool = True
) -> Path:
    """Fetch a catalog parquet from ``url`` into the cache and return the local path.

    HTTP(S): conditional GET using a stored ETag/Last-Modified; if the remote is unreachable and a
    cached copy exists, return the cache with a ``warnings.warn`` naming its age; if unreachable and no
    cache exists, raise. A ``file://`` or local path is used directly (copied into cache). ``refresh=True``
    bypasses the conditional check and re-downloads.

    Parameters
    ----------
    url
        ``http(s)://``, ``file://`` URL or local path of the catalog parquet.
    cache_dir
        Cache directory override.
    refresh
        Re-download regardless of the cached copy.
    fallback
        If False, a fetch error is raised as it is instead of returning the cached copy.

    Returns
    -------
    Path of the cached parquet.
    """
    scheme = urllib.parse.urlparse(url).scheme
    if "://" in url and scheme not in {"http", "https", "file"}:
        raise ValueError(
            f"unsupported catalog URL scheme {scheme!r} in {url!r}; use http(s)://, file:// or a local path"
        )
    dest = catalog_cache_path(url, cache_dir=cache_dir)
    etag_file = dest.with_suffix(dest.suffix + ".etag")
    try:
        local = _local_path(url)
        if local is not None:
            if not local.is_file():
                raise FileNotFoundError(f"catalog not found: {url}")
            if refresh or not dest.exists() or dest.stat().st_mtime_ns != local.stat().st_mtime_ns:
                shutil.copy2(local, dest)
        else:
            _http_fetch(url, dest, etag_file, refresh=refresh)
    except (OSError, urllib.error.URLError) as err:
        if not fallback:
            raise
        if dest.exists():
            warnings.warn(
                f"could not reach {url} ({err}); using cached catalog that is {_age(dest)} old",
                stacklevel=2,
            )
            return dest
        raise FileNotFoundError(f"could not fetch catalog from {url} and no cached copy exists: {err}") from err
    return dest
