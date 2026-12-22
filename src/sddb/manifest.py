"""Cohort identity record (CohortManifest, cohort_hash, CohortDriftError, CatalogChangedError, CatalogUnavailableError) and resumable cohort download with a JSON manifest."""

from __future__ import annotations

import hashlib
import json
import math
import shutil
import threading
import time
import warnings
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import fsspec
import pandas as pd

from sddb import _fetch
from sddb._cache import _local_path
from sddb._fetch import write_atomic
from sddb._progress import _progress, _sizes
from sddb.dataset import Source
from sddb.remote import storage_options

if TYPE_CHECKING:
    from sddb.cohort import SpatialDataCohort


SCHEMA_VERSION = "2"
_SIDECAR_THRESHOLD = 200  # members beyond this go to a parquet sidecar


def cohort_hash(filter: dict[str, Any], uids: Iterable[Any]) -> str:
    """sha256 over the canonical filter and the sorted full lamin uids (version is baked into the uid)."""
    payload = json.dumps(
        {"filter": filter, "uids": sorted(str(u) for u in uids)},
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )
    return "sha256:" + hashlib.sha256(payload.encode()).hexdigest()


class CohortDriftError(RuntimeError):
    """A pinned cohort member no longer resolves; `drifted` maps uid -> reason."""

    def __init__(self, drifted: dict[str, str]) -> None:
        self.drifted = drifted
        super().__init__(f"{len(drifted)} member(s) no longer resolve: {sorted(drifted)}")


class CatalogChangedError(RuntimeError):
    """The pinned catalog's bytes differ from the sha256 recorded when the cohort was frozen."""

    def __init__(self, url: str, expected: str, actual: str) -> None:
        self.url = url
        self.expected = expected
        self.actual = actual
        super().__init__(
            f"catalog at {url} was modified after the cohort was frozen: expected {expected}, got {actual}"
        )


class CatalogUnavailableError(RuntimeError):
    """The catalog a cohort was frozen from could not be fetched, so its recorded sha256 could not be verified."""

    def __init__(self, url: str, reason: str) -> None:
        self.url = url
        self.reason = reason
        super().__init__(f"catalog at {url} could not be fetched, so it could not be verified: {reason}")


def _check_catalog_sha(url: str, expected: str, actual: str) -> None:
    """Compare a cohort's recorded catalog hash with the current one.

    A mismatch raises :class:`CatalogChangedError` for a pinned catalog (any url but the rolling
    ``catalog-latest`` one) and only warns for ``catalog-latest``, which is expected to move.
    """
    from sddb.catalog import _ROLLING_SUFFIX

    if expected == actual:
        return
    if not url.endswith(_ROLLING_SUFFIX):
        raise CatalogChangedError(url, expected, actual)
    warnings.warn(
        f"catalog-latest changed since the cohort was frozen ({expected} -> {actual}); "
        "pin version= for a reproducible cohort",
        UserWarning,
        stacklevel=3,  # user -> verify/from_manifest -> here
    )


@dataclass(frozen=True, eq=False)
class CohortManifest:
    """Serializable cohort identity: filter, member snapshot (pinned full uids) and a deterministic hash."""

    schema_version: str
    created_at: str
    source: Source
    filter: dict[str, Any]
    hash: str
    members: pd.DataFrame  # read-only by contract

    def write(self, path: str | Path) -> Path:
        """Write JSON to ``path``; members spill to a parquet sidecar when large. Returns the path."""
        p = Path(path)
        head: dict[str, Any] = {
            "schema_version": self.schema_version,
            "created_at": self.created_at,
            "source": {
                "url": self.source.url,
                "version": self.source.version,
                "sha256": self.source.sha256,
                "release": self.source.release,
            },
            "filter": self.filter,
            "hash": self.hash,
            "n_members": len(self.members),
        }
        if len(self.members) > _SIDECAR_THRESHOLD:
            side = p.with_suffix(".members.parquet")
            self.members.to_parquet(side)
            head["members_ref"] = side.name
        else:
            head["members_columns"] = list(self.members.columns)
            head["members"] = json.loads(self.members.to_json(orient="records"))
        write_atomic(p, json.dumps(head, indent=2))
        return p

    @classmethod
    def load(cls, path: str | Path) -> CohortManifest:
        """Read a manifest written by :meth:`write`."""
        p = Path(path)
        head = json.loads(p.read_text())
        if "members_ref" in head:
            members = pd.read_parquet(p.parent / head["members_ref"])
        else:
            members = pd.DataFrame(head["members"], columns=head.get("members_columns"))
        from sddb.remote import current_url

        if "zarr_url" in members.columns:  # manifests written before the bucket move
            members["zarr_url"] = members["zarr_url"].map(current_url)
        raw = head["source"]
        # sha256 and release are absent in old manifests
        src = Source(url=raw["url"], version=raw["version"], sha256=raw.get("sha256"), release=raw.get("release"))
        return cls(head["schema_version"], head["created_at"], src, head["filter"], head["hash"], members)


@dataclass
class ManifestEntry:
    """One downloaded store."""

    uid: str
    zarr_url: str
    dest: str
    size_bytes: int | None
    status: str  # "complete" | "failed" | "partial" (only ``elements`` were copied)
    sha256: str | None
    error: str | None = None  # why a failed download failed ("<ExceptionType>: <message>")
    elements: list[str] | None = None  # the requested element paths of a partial copy


@dataclass
class Manifest:
    """What was downloaded, where, and from which catalog.

    ``catalog_version`` is the pin that later downloads into the same folder check, and is None when not
    pinned. ``catalog_release`` records the dated release the catalog resolved to, pinned or not.
    """

    generated_at: str
    catalog_version: str | None
    entries: list[ManifestEntry]
    catalog_release: str | None = None

    @classmethod
    def read(cls, path: str | Path) -> Manifest:
        """Read a manifest written by :meth:`write`."""
        raw = json.loads(Path(path).read_text())
        entries = [ManifestEntry(**e) for e in raw["entries"]]
        return cls(raw["generated_at"], raw.get("catalog_version"), entries, raw.get("catalog_release"))

    def refetch(self, dest: str | Path, *, workers: int = 4, max_fetch_gb: float | None = None) -> Manifest:
        """Re-download exactly the stores recorded in this manifest to ``dest`` (reproducible re-fetch).

        Uses the recorded ``zarr_url`` of each entry, not the current catalog, and keeps the recorded
        ``catalog_version``. Completed stores already in ``dest`` are skipped. A partial entry copies its
        recorded ``elements`` again, not the whole store. Only URLs are replayed: a store republished at
        the same URL is not detected.
        """
        root = Path(dest)
        have = reusable(root)
        _fetch.check_size(
            (
                (e.uid, e.size_bytes, None)
                for e in self.entries
                if _local_path(e.zarr_url) is None and have.get(e.uid) != e.zarr_url
            ),
            max_fetch_gb,
        )
        pairs = [(e.uid, e.zarr_url) for e in self.entries if e.status != "partial"]
        _fetch_all(pairs, root, self.catalog_version, workers, catalog_release=self.catalog_release)
        for e in self.entries:
            if e.status == "partial":
                _localize_all(
                    [(e.uid, e.zarr_url)],
                    e.elements or [],
                    root,
                    workers,
                    release=self.catalog_release,
                    max_fetch_gb=math.inf,  # counted above
                )
        return Manifest.read(root / "manifest.json")

    def write(self, path: str | Path) -> Path:
        """Write the manifest as JSON and return the path."""
        p = Path(path)
        doc = asdict(self)
        for e in doc["entries"]:
            if e["elements"] is None:
                del e["elements"]  # so clients without the field still read manifests of complete stores
        write_atomic(p, json.dumps(doc, indent=2))
        return p


def _copy_store(zarr_url: str, dest: Path) -> None:
    """Copy a (remote or local) store to ``dest``, going on with what an interrupted copy left there."""
    _fetch.copy_store(zarr_url, dest, storage_options(zarr_url))


def _digest(store: Path) -> tuple[int, str]:
    """Return (total bytes, sha256 over sorted relative paths + sizes) of a local store."""
    return _fetch.digest(_fetch.on_disk(store))


class ManifestVersionMismatch(ValueError):
    """The catalog version differs from the one recorded in an existing manifest."""


def _fetch_all(
    pairs: list[tuple[str, str]],
    root: Path,
    catalog_version: str | None,
    workers: int,
    sizes: dict[str, int] | None = None,
    catalog_release: str | None = None,
) -> Manifest:
    """Copy each ``(uid, zarr_url)`` to ``root/<uid>.zarr`` (skipping complete ones) and write the manifest.

    The manifest on disk keeps the entries of other cohorts; the returned one lists ``pairs`` only.
    """
    root.mkdir(parents=True, exist_ok=True)
    mpath = root / "manifest.json"
    prev = {e.uid: e for e in Manifest.read(mpath).entries} if mpath.exists() else {}
    manifest = Manifest(datetime.now(UTC).isoformat(), catalog_version, [], catalog_release)
    lock = threading.Lock()
    by_uid: dict[str, ManifestEntry] = {}

    last = [0.0, 0.0]  # when the manifest was written, and how long that took

    def save(now: bool = True) -> None:
        start = time.monotonic()
        if not now and start - last[0] < 20 * last[1]:  # a large manifest is not rewritten for every store
            return
        with _fetch.lock(mpath, "writing the manifest", wait=0.05, tell=False):
            ours = {u for u, _ in pairs}
            others = [e for e in (Manifest.read(mpath).entries if mpath.exists() else []) if e.uid not in ours]
            pending = [by_uid.get(u) or prev.get(u) for u, _ in pairs]  # not reached yet: what the last run recorded
            manifest.entries = [*others, *(e for e in pending if e is not None)]
            manifest.write(mpath)
        last[:] = [time.monotonic(), time.monotonic() - start]

    def sha_of(uid: str) -> str | None:
        e = prev.get(uid)
        return e.sha256 if e is not None and e.status == "complete" else None

    def other_url(uid: str, url: str) -> bool:
        e = prev.get(uid)
        return e is not None and e.zarr_url != url and _fetch.record(root / f"{uid}.zarr") is None

    partial = {u for u, e in prev.items() if e.status == "partial"}
    todo = {u for u, _ in pairs if u in partial or not (root / f"{u}.zarr").is_dir()}
    sizes = sizes or {}

    def copied(uid: str, url: str) -> dict[str, int]:
        final = root / f"{uid}.zarr"
        with _fetch.lock(final, f"fetching {final.name}", done=lambda: _fetch.complete(final, url)):
            return checked_or_copied(uid, url, final)

    def checked_or_copied(uid: str, url: str, final: Path) -> dict[str, int]:
        if final.is_dir() and uid not in partial and not other_url(uid, url):
            if (files := _fetch.repair(url, final, sha_of(uid), storage_options)) is not None:
                return files
        with _fetch.part_folder(final) as part:
            _copy_store(url, part)
            return _fetch.install(part, final, url)

    def fetch(uid: str, url: str) -> None:
        final = root / f"{uid}.zarr"
        try:
            size, sha = _fetch.digest(copied(uid, url))
            entry = ManifestEntry(uid, url, str(final), size, "complete", sha)
        except Exception as err:
            entry = ManifestEntry(uid, url, str(final), None, "failed", None, f"{type(err).__name__}: {err}")
        with lock:
            by_uid[uid] = entry
            save(now=False)
            if uid in todo and entry.status == "complete":
                bar.update(sizes.get(uid, 0))

    try:
        with _progress(len(todo), sum(sizes.get(u, 0) for u in todo)) as bar:
            with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
                list(pool.map(lambda p: fetch(*p), pairs))
    finally:
        save()
    manifest.entries = [by_uid[u] for u, _ in pairs]
    return manifest


def _localize_all(
    pairs: list[tuple[str, str]],
    elements: list[str],
    root: Path,
    workers: int,
    *,
    release: str | None = None,
    sizes: dict[str, int] | None = None,
    max_fetch_gb: float | None = None,
) -> list[Path]:
    """Copy only ``elements`` of each ``(uid, zarr_url)`` to ``root/<uid>.zarr``, recorded as ``"partial"`` in the manifest.

    A complete store already in ``root`` is opened as it is. A partial copy is reused when it holds the requested
    elements; otherwise its recorded elements plus the requested ones are copied again.
    """
    from sddb.remote import _localize_to_cache, _missing

    if not elements:
        raise ValueError("pass element paths in `elements`, or None for the whole store")
    if bad := [p for p in elements if not p.partition("/")[2]]:
        raise ValueError(f"element path must be 'kind/name', got {bad[0]!r}")
    root.mkdir(parents=True, exist_ok=True)
    mpath = root / "manifest.json"
    prev = {e.uid: e for e in Manifest.read(mpath).entries} if mpath.exists() else {}
    full = reusable(root)

    def old(uid: str, url: str) -> list[str] | None:
        """The recorded elements of a partial copy of ``url`` in ``root``, else None."""
        e = prev.get(uid)
        if e is None or e.status != "partial" or e.zarr_url != url:
            return None
        return e.elements or []

    def want(uid: str, url: str) -> list[str]:
        return sorted({*elements, *(old(uid, url) or [])})

    todo = {
        u
        for u, url in pairs
        if full.get(u) != url and (old(u, url) is None or _missing(root / f"{u}.zarr", want(u, url)))
    }
    _fetch.check_size(
        (
            (u, (sizes or {}).get(u), _lister(url, want(u, url)))
            for u, url in pairs
            if u in todo and _local_path(url) is None
        ),
        max_fetch_gb,
    )
    order = {u: i for i, (u, _) in enumerate(pairs)}  # entries in member order, as download() writes them
    lock = threading.Lock()

    def record(uid: str, entry: ManifestEntry | None) -> None:
        """Replace (or with ``None`` drop) the manifest entry for ``uid``."""
        with lock, _fetch.lock(mpath, "writing the manifest", wait=0.05, tell=False):
            m = Manifest.read(mpath) if mpath.exists() else Manifest("", None, [])
            m.generated_at = datetime.now(UTC).isoformat()
            m.catalog_release = release or m.catalog_release
            kept = [e for e in m.entries if e.uid != uid] + ([entry] if entry else [])
            m.entries = sorted(kept, key=lambda e: order.get(e.uid, -1))
            m.write(mpath)

    def local(uid: str, url: str) -> Path:
        final = root / f"{uid}.zarr"
        if uid not in todo:
            return final
        if old(uid, url) is None:  # not a copy this manifest vouches for: unlist it before removing it
            if uid in prev:
                record(uid, None)
            shutil.rmtree(final, ignore_errors=True)
        paths = want(uid, url)
        _fetch.forget(final)
        _localize_to_cache(url, paths, root, final)
        size, sha = _digest(final)
        record(uid, ManifestEntry(uid, url, str(final), size, "partial", sha, elements=paths))
        bar.update(size)
        return final

    with _progress(len(todo), 0) as bar:
        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            return list(pool.map(lambda p: local(*p), pairs))


def plan_sizes(results: SpatialDataCohort) -> list[tuple[str, int]]:
    """Per-store ``(uid, total bytes)`` from a LIST/``du`` on each store — no data is copied."""
    out: list[tuple[str, int]] = []
    for ds in results:
        fs, root = fsspec.core.url_to_fs(ds.zarr_url, **storage_options(ds.zarr_url))
        out.append((ds.uid, int(fs.du(root))))
    return out


def _store_exists(zarr_url: str) -> bool:
    """Whether a store resolves on its filesystem (anon S3 or local).

    Only a confirmed non-existence returns False; transient/auth/network errors propagate.
    """
    from sddb.remote import _open_fs

    try:
        fs, root = _open_fs(zarr_url)
        return bool(fs.exists(root))
    except FileNotFoundError:
        return False


def _latest_for_stem(source: Source, stem: str) -> tuple[str, str] | None:
    """Resolve the current ``(uid, zarr_url)`` for a uid stem from the cohort's source catalog.

    Returns None if the catalog is unreachable or the stem is absent.
    """
    from sddb.catalog import Catalog

    if not source.url:
        return None
    try:
        df = Catalog(source.url).to_df()
    except Exception:
        return None
    hit = df[df["uid"].astype("string").str[:16] == stem]
    if hit.empty:
        return None
    row = hit.iloc[0]
    return str(row["uid"]), str(row["zarr_url"])


def _known_sizes(df: pd.DataFrame) -> dict[str, int]:
    """``{uid: bytes}`` of the rows whose catalog size is known."""
    return {u: n for u, n in zip(df["uid"].astype(str), _sizes(df), strict=True) if n > 0}


def _lister(url: str, paths: list[str] | None = None) -> Callable[[], int]:
    return lambda: _fetch.store_bytes(url, storage_options(url), paths)


def reusable(root: str | Path) -> dict[str, str]:
    """``{uid: zarr_url}`` of the stores that ``download`` will not fetch again into ``root``.

    These are the entries the manifest in ``root`` lists as complete whose ``<uid>.zarr`` is still there. A store
    is reused only while its catalog ``zarr_url`` stays the same.
    """
    root = Path(root)
    mpath = root / "manifest.json"
    if not mpath.exists():
        return {}
    entries = Manifest.read(mpath).entries
    return {e.uid: e.zarr_url for e in entries if e.status == "complete" and (root / f"{e.uid}.zarr").is_dir()}


def _check_pin(
    mpath: Path,
    current: str | None,
    allow_version_change: bool,
    *,
    hint: str = "pass allow_version_change=True to overwrite",
) -> bool:
    """Whether the manifest at ``mpath`` is pinned to ``current``; raise if it is pinned to another version.

    A mismatch raises :class:`ManifestVersionMismatch` unless ``allow_version_change`` (then False: not pinned).
    """
    recorded = Manifest.read(mpath).catalog_version if mpath.exists() else None
    if recorded is None or recorded == current:
        return recorded is not None
    if not allow_version_change:
        raise ManifestVersionMismatch(
            f"manifest at {mpath} is pinned to catalog version {recorded!r}, "
            f"but the current catalog version is {current!r}; {hint}"
        )
    return False


def download(
    results: SpatialDataCohort,
    dest: str | Path,
    *,
    workers: int = 4,
    pin_versions: bool = False,
    allow_version_change: bool = False,
    strict: bool = False,
    max_fetch_gb: float | None = None,
) -> Manifest:
    """Download every dataset's store to ``dest/<uid>.zarr`` and write ``dest/manifest.json``.

    Resumable: entries already ``complete`` in an existing manifest (with the store present) are
    skipped, also when they are only on disk and not in the manifest; failed/partial ones are fetched, going on
    with the files an interrupted copy left. Entries of other cohorts in ``dest`` are kept. Stores are copied to
    ``<uid>.zarr.part`` and renamed on success. A store whose files were changed on disk is reported as failed and
    not touched. ``pin_versions`` records the catalog version in the manifest; an existing
    manifest pinned to a different catalog version raises :class:`ManifestVersionMismatch` unless
    ``allow_version_change`` is True (then it is overwritten). Only the catalog version is pinned:
    per-dataset byte-level pinning across republishes is not implemented. The sha256 covers store
    file paths and sizes, not contents.

    Each store's liveness is checked first: a missing pinned store raises :class:`CohortDriftError`
    when ``strict``, else falls back to the latest version (via the source catalog) with a warning.
    """
    root = Path(dest)
    current = results._source.version
    mpath = root / "manifest.json"
    pinned = _check_pin(mpath, current, allow_version_change) or pin_versions
    pairs: list[tuple[str, str]] = []
    missing: dict[str, str] = {}
    present = reusable(root)
    for d in results:
        uid, url = str(d.uid), str(d.zarr_url)
        if present.get(uid) == url:
            pairs.append((uid, url))  # already complete locally: no liveness check, no fetch
            continue
        try:
            alive = _store_exists(url)
        except Exception as err:
            raise RuntimeError(f"could not determine liveness of {uid} store at {url}: {err}") from err
        if alive:
            pairs.append((uid, url))
            continue
        if strict:
            missing[uid] = f"pinned store missing: {url}"
            continue
        latest = _latest_for_stem(results._source, uid[:16])
        if latest is None:
            missing[uid] = f"pinned store missing and no fallback resolvable: {url}"
            continue
        warnings.warn(
            f"member {uid}: pinned store missing; FALLING BACK to latest {latest[0]} "
            f"({latest[1]}) - bytes DIFFER from the pinned version",
            stacklevel=3,  # user -> SpatialDataCohort.download -> here
        )
        pairs.append((uid, latest[1]))
    if missing:
        raise CohortDriftError(missing)
    known = _known_sizes(results._df)
    _fetch.check_size(
        (
            (uid, known.get(uid), _lister(url) if known.get(uid) is None else None)
            for uid, url in pairs
            if present.get(uid) != url and _local_path(url) is None and _fetch.record(root / f"{uid}.zarr") is None
        ),
        max_fetch_gb,
    )
    sizes = dict(zip(results._df["uid"].astype(str), _sizes(results._df), strict=True))
    return _fetch_all(pairs, root, current if pinned else None, workers, sizes, results._source.release)
