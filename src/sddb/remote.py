"""Anonymous remote read primitives for SpatialData zarr stores."""

from __future__ import annotations

import hashlib
import json
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import fsspec
import zarr

from sddb import _access, _fetch
from sddb._cache import _local_path
from sddb._cache import cache_dir as _cache_dir

if TYPE_CHECKING:
    from spatialdata import SpatialData

_ELEMENT_KINDS = ("images", "labels", "points", "shapes", "tables")


def storage_options(url: str) -> dict[str, Any]:
    """Return fsspec storage options: anonymous, or the caller's Lamin login if the bucket refuses that.

    Parameters
    ----------
    url
        ``s3://`` (anonymous), ``http(s)://`` or a local path.

    Returns
    -------
    ``{"anon": True}`` for S3 (with ``{"session": ...}`` for a bucket that refuses anonymous reads, see
    :mod:`sddb._access`), otherwise ``{}``.

    Raises
    ------
    BucketAccessError
        If the bucket refuses anonymous reads and there is no login that may read it.
    """
    return _access.options(url) if url.startswith("s3://") else {}


_PROXY = "https://aws.eu-central-1.lamin.ai/storage/s3/"
# Buckets read straight over https, without the proxy: the AWS Open Data bucket.
_DIRECT = {"spatialdata-db-eu-central-1": "https://spatialdata-db-eu-central-1.s3.eu-central-1.amazonaws.com"}


# Stores moved from Lamin's bucket to the AWS Open Data bucket under the same keys. Catalogs and manifests made
# before the move (catalog-2026-12-10 and earlier) still name the old bucket; they are read from the new one.
_MOVED = {"s3://scverse-spatial-eu-central-1/": "s3://spatialdata-db-eu-central-1/"}


def current_url(url: Any) -> Any:
    """``url`` with a moved bucket replaced by its new home; other values (incl. non-strings) pass through."""
    if isinstance(url, str):
        for old, new in _MOVED.items():
            if url.startswith(old):
                return new + url[len(old) :]
    return url


def proxy_url(url: str) -> str:
    """Rewrite ``s3://bucket/key`` to the LaminHub CORS proxy URL (the AWS Open Data bucket: its own https origin); other URLs pass through.

    The proxy wants the bucket followed by an encoded slash (``bucket%2F/key``); a plain ``bucket/key`` gets
    400 "No path provided".
    """
    if not url.startswith("s3://"):
        return url
    bucket, _, key = url[len("s3://") :].partition("/")
    if bucket in _DIRECT:  # CORS set on the bucket itself (range reads verified), no proxy needed
        return f"{_DIRECT[bucket]}/{key}"
    return f"{_PROXY}{bucket}%2F/{key}"


def _is_remote(url: str) -> bool:
    return url.startswith(("s3://", "http://", "https://"))


def open_sdata(
    zarr_url: str,
    *,
    lazy: bool = True,
    elements: list[str] | None = None,
    cache_dir: str | Path | None = None,
    uid: str | None = None,
    max_fetch_gb: float | None = None,
) -> SpatialData:
    """Open a SpatialData zarr from a URL or local path, anonymously.

    Parameters
    ----------
    zarr_url
        Store URL or local path.
    lazy
        If True, open a *local* store in place (dask-backed). Not supported for remote URLs
        (``s3://``, ``http(s)://``): spatialdata's remote ``read_zarr`` is broken upstream. If False,
        copy the store (remote or local) into the cache directory and open the local copy.
    elements
        Element paths (``"<kind>/<name>"``) to localize; only these are copied and opened (cached by URL,
        which carries no version: prefer ``Dataset.to_sdata(elements=...)``, cached per uid). ``None``
        opens the whole store. Requires ``lazy=False``.
    cache_dir
        Cache directory override (only used when ``lazy=False``).
    uid
        The dataset's full uid. The store is then cached under it, as :meth:`Dataset.to_sdata` does, and opened
        from there without any request. Without it, the copy belongs to ``zarr_url``, and each open lists the store
        and copies it again only if a file's size or etag changed.
    max_fetch_gb
        Largest download allowed (default: ``SDDB_MAX_FETCH_GB``, or 50 GB); more raises :class:`sddb.LargeFetchError`.

    Returns
    -------
    The opened SpatialData object.

    Raises
    ------
    NotImplementedError
        If ``zarr_url`` is remote and ``lazy=True``.
    FileNotFoundError
        If the store cannot be opened; the message names ``zarr_url``.
    """
    from spatialdata import read_zarr

    zarr_url = current_url(zarr_url)
    if elements is not None:
        if lazy:
            raise NotImplementedError("elements= requires lazy=False (a partial store is always copied)")
        paths, root = list(elements), _cache_dir(cache_dir)
        if _local_path(zarr_url) is None and paths and not _cached_elements(zarr_url, paths, root):
            exact = partial(_fetch.store_bytes, zarr_url, storage_options(zarr_url), paths)
            _fetch.check_size([(zarr_url, None, exact)], max_fetch_gb)
        try:
            return read_zarr(_localize_to_cache(zarr_url, list(elements), _cache_dir(cache_dir)))
        except (FileNotFoundError, ValueError, NotImplementedError, _fetch.LargeFetchError, _access.BucketAccessError):
            raise
        except Exception as e:
            raise FileNotFoundError(f"Cannot open SpatialData zarr at {zarr_url!r}: {e}") from e
    if lazy and _is_remote(zarr_url):
        raise NotImplementedError(
            f"Remote lazy/partial open is not supported ({zarr_url!r}): blocked by a spatialdata upstream "
            "limitation in remote read_zarr. Use lazy=False to download the store to the cache and open it, "
            "or elements() to inspect it without downloading."
        )
    try:
        if not lazy:
            if uid is not None:
                stored = _cache_dir(cache_dir) / "stores" / f"{uid}.zarr"
                if _local_path(zarr_url) is None and not stored.is_dir():
                    exact = partial(_fetch.store_bytes, zarr_url, storage_options(zarr_url))
                    _fetch.check_size([(uid, None, exact)], max_fetch_gb)
                local = _cached_by_uid(uid, zarr_url, _cache_dir(cache_dir) / "stores")
            else:
                local = _copy_to_cache(zarr_url, _cache_dir(cache_dir), max_fetch_gb)
            return read_zarr(local)
        return read_zarr(Path(zarr_url))
    except (FileNotFoundError, _fetch.LargeFetchError, _access.BucketAccessError):
        raise
    except Exception as e:
        raise FileNotFoundError(f"Cannot open SpatialData zarr at {zarr_url!r}: {e}") from e


def _open_group(zarr_url: str) -> zarr.Group:
    """Open a store read-only as a ``zarr.Group`` (anonymous for S3)."""
    return zarr.open_group(zarr_url, mode="r", storage_options=storage_options(zarr_url) or None)


def _open_fs(zarr_url: str) -> tuple[Any, str]:
    fs, root = fsspec.core.url_to_fs(zarr_url, **storage_options(zarr_url))
    if not fs.exists(root):
        raise _fetch.StoreGoneError(zarr_url)
    return fs, root.rstrip("/")


def _store_stem(zarr_url: str) -> str:
    stem = zarr_url.rstrip("/").rsplit("/", 1)[-1]
    return stem[:-5] if stem.endswith(".zarr") else stem


def _copy_meta(fs: Any, src_dir: str, dest_dir: Path, names: tuple[str, ...]) -> None:
    for name in names:
        if fs.exists(f"{src_dir}/{name}"):
            fs.get(f"{src_dir}/{name}", str(dest_dir / name))


def _cached_by_uid(uid: str, zarr_url: str, root: Path) -> Path:
    from sddb.cohort import _cached_store

    return _cached_store(uid, zarr_url, root)


def _copy_to_cache(zarr_url: str, dest_root: Path, max_fetch_gb: float | None = None) -> Path:
    """The copy of a (remote or local) store in ``dest_root``, made again only if the store's listing changed."""
    from sddb.manifest import _copy_store

    fs, root = _open_fs(zarr_url)
    files = _fetch.listing(fs, root)
    stem = _store_stem(zarr_url)
    final = dest_root / f"{stem}.zarr"
    known = _fetch.record(final)
    if final.exists() and (known or {}).get("url") != zarr_url:  # another store with this name, or an older client's
        if known is None and not _fetch._lacking(files, have := _fetch.on_disk(final)) and have.keys() == files.keys():
            return final
        final = (
            dest_root / f"{stem}__{hashlib.sha1(zarr_url.encode()).hexdigest()[:12]}.zarr"
        )  # cache key, not security
        known = _fetch.record(final)
    if known is not None and known["files"] == files:
        return final
    if _local_path(zarr_url) is None:
        _fetch.check_size([(stem, sum(size or 0 for size, _ in files.values()), None)], max_fetch_gb)
    with _fetch.lock(final, f"fetching {final.name}", done=lambda: (_fetch.record(final) or {}).get("files") == files):
        known = _fetch.record(final)  # another process may have finished it meanwhile
        if known is None or known["files"] != files:
            with _fetch.part_folder(final) as part:
                _copy_store(zarr_url, part)
                _fetch.install(part, final, zarr_url)
    return final


def _prune_consolidated(dest: Path, kept: set[str]) -> None:
    """Prune the store's consolidated metadata so dropped elements are not referenced.

    ``kept`` contains kept kind nodes (``"images"``) and kept element nodes (``"images/<name>"``).
    Handles the zarr-v3 root ``zarr.json`` form and the zarr-v2 root ``.zmetadata`` form.
    """
    zj = dest / "zarr.json"
    if zj.exists():
        doc = json.loads(zj.read_text())
        cm = doc.get("consolidated_metadata")
        if isinstance(cm, dict) and isinstance(cm.get("metadata"), dict):
            prefixes = tuple(e + "/" for e in kept if "/" in e)  # element nodes only; kind nodes would keep everything
            cm["metadata"] = {k: v for k, v in cm["metadata"].items() if k in kept or k.startswith(prefixes)}
            zj.write_text(json.dumps(doc, indent=2))

    zm = dest / ".zmetadata"
    if zm.exists():
        zdoc = json.loads(zm.read_text())
        md = zdoc.get("metadata")
        if not isinstance(md, dict):
            raise NotImplementedError(f"unrecognized consolidated form in {zm}")
        zdoc["metadata"] = {k: v for k, v in md.items() if _zm_key_kept(k, kept)}
        zm.write_text(json.dumps(zdoc))


def _zm_key_kept(key: str, kept: set[str]) -> bool:
    """Keep a ``.zmetadata`` entry iff its node is a kept kind group or under a kept element."""
    head, _, leaf = key.rpartition("/")
    node = head if leaf.startswith(".z") else key
    if not node:  # root ".zgroup"/".zattrs"
        return True
    parts = node.split("/")
    kinds = {k for k in kept if "/" not in k}
    if parts[0] not in kinds:
        return parts[0] in kept
    return len(parts) == 1 or f"{parts[0]}/{parts[1]}" in kept


def _elements_path(zarr_url: str, paths: list[str], dest_root: Path) -> Path:
    """The cache folder of ``paths`` of ``zarr_url``, keyed on the store's current url.

    A copy made before a bucket move, keyed on the old url, is used when it is there.
    """

    def keyed(url: str) -> Path:
        key = url.rstrip("/") + "\n" + "\n".join(paths)
        return dest_root / f"{_store_stem(url)}__{hashlib.sha1(key.encode()).hexdigest()[:12]}.zarr"  # cache key

    url = current_url(zarr_url)
    for old, new in _MOVED.items():
        if url.startswith(new) and (before := keyed(old + url[len(new) :])).exists():
            return before
    return keyed(url)


def _cached_elements(zarr_url: str, elements: list[str], dest_root: Path) -> bool:
    """Whether the copy of ``elements`` in ``dest_root`` is there."""
    paths = sorted(set(elements))
    dest = _elements_path(zarr_url, paths, dest_root)
    return dest.exists() and not _missing(dest, paths)


def _localize_to_cache(zarr_url: str, elements: list[str], dest_root: Path, dest: Path | None = None) -> Path:
    """Copy only ``elements`` (``"kind/name"``) + store metadata into a subset-keyed cache dir, pruned.

    ``dest`` (inside ``dest_root``) replaces the subset-keyed name, e.g. ``dest_root/<uid>.zarr`` for a download folder.
    """
    paths = sorted(set(elements))
    if not paths:
        raise ValueError("pass element paths in `elements`, or None for the whole store")
    dest = dest or _elements_path(zarr_url, paths, dest_root)

    fs, root = _open_fs(zarr_url)
    if dest.exists() and not _missing(dest, paths):  # keyed on the request, before region closure
        return dest
    paths = sorted(set(_close_region(fs, root, paths)))
    kinds: dict[str, list[tuple[str, str]]] = {}
    for rel in paths:
        kind, _, name = rel.partition("/")
        if not name:
            raise ValueError(f"element path must be 'kind/name', got {rel!r}")
        kinds.setdefault(kind, []).append((name, rel))

    files: dict[str, list[Any]] = {}
    for kind, members in kinds.items():
        for name, rel in members:
            srcdir = f"{root}/{kind}/{name}"
            if not fs.exists(srcdir):
                listed = (str(p).rstrip("/").rsplit("/", 1)[-1] for p in fs.ls(f"{root}/{kind}", detail=False))
                present = sorted(
                    n for n in listed if not n.startswith(".") and not n.endswith((".json", ".zattrs", ".zgroup"))
                )
                raise FileNotFoundError(f"element {rel!r} not in store {zarr_url!r}; {kind} present: {present}")
            files |= {f"{rel}/{f}": info for f, info in _fetch.listing(fs, srcdir).items()}
    with _fetch.lock(dest, f"fetching {dest.name}", done=lambda: dest.exists() and not _missing(dest, paths)):
        if not (dest.exists() and not _missing(dest, paths)):  # another process may have finished it meanwhile
            _build_elements(fs, root, dest, zarr_url, files, kinds, paths)
    return dest


def _build_elements(
    fs: Any,
    root: str,
    dest: Path,
    zarr_url: str,
    files: _fetch.Listing,
    kinds: dict[str, list[tuple[str, str]]],
    paths: list[str],
) -> None:
    with _fetch.part_folder(dest) as tmp:
        _fetch.begin(tmp, zarr_url, files)
        _copy_meta(fs, root, tmp, ("zarr.json", ".zattrs", ".zgroup", ".zmetadata", "zmetadata"))
        for kind in kinds:
            (tmp / kind).mkdir(exist_ok=True)
            _copy_meta(fs, f"{root}/{kind}", tmp / kind, ("zarr.json", ".zattrs", ".zgroup"))
        _fetch.get_files(fs, root, files, tmp)
        _prune_consolidated(tmp, set(paths) | set(kinds))
        _assert_localized_complete(tmp, paths)
        _fetch.install_unrecorded(tmp, dest)


def _close_region(fs: Any, root: str, paths: list[str]) -> list[str]:
    """Auto-include the shapes/labels element a kept table annotates (best-effort, metadata-only).

    If a table's region cannot be read from its metadata, ``paths`` is left unchanged for it and the
    caller must request the region element explicitly.
    """
    out = list(paths)
    present = set(paths)
    for rel in paths:
        kind, _, name = rel.partition("/")
        if kind != "tables":
            continue
        for meta in (f"{root}/tables/{name}/zarr.json", f"{root}/tables/{name}/.zattrs"):
            if not fs.exists(meta):
                continue
            try:
                with fs.open(meta) as fh:
                    doc = json.load(fh)
                attrs = doc.get("attributes", doc)  # v3 nests under "attributes"
                # spatialdata 0.8 stores `region` directly in the table attrs; older stores nest it
                region = attrs.get("region") or (attrs.get("spatialdata_attrs") or {}).get("region")
            except (OSError, json.JSONDecodeError):
                continue  # unreadable metadata: leave this table's region unclosed (documented fallback)
            regions = region if isinstance(region, list) else ([region] if region else [])
            for rname in regions:
                for rkind in ("shapes", "labels"):
                    cand = f"{rkind}/{rname}"
                    if fs.exists(f"{root}/{rkind}/{rname}") and cand not in present:
                        out.append(cand)
                        present.add(cand)
            break
    return out


def _missing(dest: Path, paths: list[str]) -> list[str]:
    return [p for p in paths if not ((dest / p).is_dir() and any((dest / p).iterdir()))]


def _assert_localized_complete(dest: Path, paths: list[str]) -> None:
    if missing := _missing(dest, paths):
        raise OSError(f"incomplete localized store at {dest}: missing {missing}")


def _describe(node: zarr.Array[Any] | zarr.Group, kind: str) -> dict[str, Any]:
    """Describe one zarr node from metadata only (no chunk reads); ``type`` is the element kind."""
    if isinstance(node, zarr.Array):
        return {"type": kind, "shape": tuple(node.shape), "dtype": str(node.dtype)}
    # multiscale image/label: full-resolution array is scale "s0" (zarr v3 format) or "0" (older)
    for key in ("s0", "0", "X"):
        if key in node:
            child = node[key]
            if isinstance(child, zarr.Array):
                return {"type": kind, "shape": tuple(child.shape), "dtype": str(child.dtype)}
            shape = child.attrs.get("shape")
            if shape is not None:  # sparse anndata X: dtype from the cheap X/data array metadata
                data = child["data"] if "data" in child else None
                dtype = str(data.dtype) if isinstance(data, zarr.Array) else None
                return {"type": kind, "shape": tuple(cast("list[int]", shape)), "dtype": dtype}
    # multiscale with non-standard scale keys: first array child (sorted)
    for _, child in sorted(node.members(), key=lambda kv: kv[0]):
        if isinstance(child, zarr.Array):
            return {"type": kind, "shape": tuple(child.shape), "dtype": str(child.dtype)}
    return {"type": kind, "shape": None, "dtype": None}


def elements(zarr_url: str) -> dict[str, dict[str, Any]]:
    """Introspect a SpatialData zarr without downloading array chunks.

    Parameters
    ----------
    zarr_url
        Store URL or local path.

    Returns
    -------
    Mapping ``"<kind>/<name>"`` to ``{"type", "shape", "dtype"}`` where ``type`` is the element kind (``images``/``labels``/``points``/``shapes``/``tables``); shape/dtype are read from zarr
    metadata only and may be ``None`` when not cheaply available.

    Raises
    ------
    FileNotFoundError
        If the store cannot be opened; the message names ``zarr_url``.
    """
    zarr_url = current_url(zarr_url)
    try:
        root = _open_group(zarr_url)
    except _access.BucketAccessError:
        raise
    except Exception as e:
        raise FileNotFoundError(f"Cannot open SpatialData zarr at {zarr_url!r}: {e}") from e
    out: dict[str, dict[str, Any]] = {}
    for kind in _ELEMENT_KINDS:
        if kind not in root:
            continue
        group = root[kind]
        if not isinstance(group, zarr.Group):
            continue
        for name, node in group.members():
            out[f"{kind}/{name}"] = _describe(node, kind)
    return out
