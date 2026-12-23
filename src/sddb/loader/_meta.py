"""What :func:`~sddb.loader._defaults.resolve_mpp` needs of a remote store, without copying any image, X or label."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from sddb import _fetch
from sddb._cache import cache_dir
from sddb.remote import _open_fs, _store_stem


class _Nodes:
    """The attributes of the store's groups: from the root's consolidated metadata, else one small file per group."""

    def __init__(self, fs: Any, root: str, dest: Path) -> None:
        self.fs, self.root, self.dest = fs, root, dest
        self.v3 = fs.exists(f"{root}/zarr.json")
        doc = self._json("zarr.json" if self.v3 else ".zmetadata") or {}
        block = (doc.get("consolidated_metadata") or {}).get("metadata") if self.v3 else doc.get("metadata")
        self.known: dict[str, Any] | None = block or None
        self.attrs = doc.get("attributes", {}) if self.v3 else self.get("")

    def _json(self, rel: str) -> Any:
        path = self.dest / f"{rel.replace('/', '__')}.json"
        if (doc := _fetch.read_json(path)) is None:
            if not self.fs.exists(f"{self.root}/{rel}"):
                return None
            text = self.fs.cat_file(f"{self.root}/{rel}").decode()
            doc = json.loads(text)
            path.parent.mkdir(parents=True, exist_ok=True)
            _fetch.write_atomic(path, text)
        return doc

    def get(self, path: str) -> dict[str, Any]:
        if self.v3:
            node = (self.known or {}).get(path) if self.known else self._json(f"{path}/zarr.json")
            return (node or {}).get("attributes", {})
        name = f"{path}/.zattrs".lstrip("/")
        return (self.known.get(name) if self.known else self._json(name)) or {}

    def children(self, kind: str) -> list[str]:
        if self.known:
            return sorted(
                {k.split("/")[1] for k in self.known if k.startswith(f"{kind}/") and k.split("/")[1][:2] != ".z"}
            )
        if not self.fs.exists(f"{self.root}/{kind}"):
            return []
        names = (str(p).rstrip("/").rsplit("/", 1)[-1] for p in self.fs.ls(f"{self.root}/{kind}", detail=False))
        return sorted(n for n in names if not n.startswith(".") and n != "zarr.json")

    def folder(self, rel: str) -> Path:
        """A small folder of the store, copied once."""
        final = self.dest / rel
        if not final.is_dir():
            with _fetch.lock(final, f"fetching {rel}", done=final.is_dir):
                if not final.is_dir():
                    files = _fetch.listing(self.fs, f"{self.root}/{rel}")
                    with _fetch.part_folder(final) as part:
                        _fetch.begin(part, f"{self.root}/{rel}", files)
                        _fetch.get_files(self.fs, f"{self.root}/{rel}", files, part)
                        _fetch.install_unrecorded(part, final)
        return final


def read_for_mpp(url: str, uid: str, *, spots: bool, cache_root: Path | None = None) -> Any:
    """``attrs``, ``images`` (transformations only) and, with ``spots``, ``tables`` (four obs columns) and ``shapes``.

    The names are those of a SpatialData, so that :func:`resolve_mpp` gives the same value, source or error. The files
    are cached per uid and never looked at again: a uid names one version of a store, which doesn't change.
    """
    fs, root = _open_fs(url)
    nodes = _Nodes(fs, root, (cache_root or cache_dir()) / "elements" / uid / f"{_store_stem(url)}.meta")
    images = {name: _image(nodes.get(f"images/{name}")) for name in nodes.children("images")}
    out = SimpleNamespace(attrs=nodes.attrs, images=images, tables={}, shapes={})
    for name in nodes.children("tables") if spots else []:
        columns = set(nodes.get(f"tables/{name}/obs").get("column-order", ()))
        if {"array_col", "array_row"} <= columns:
            out.tables[name] = _table(nodes, name, columns)
            region = (out.tables[name].uns.get("spatialdata_attrs") or {}).get("region")
            for r in [region] if isinstance(region, str) else region or []:
                if r in nodes.children("shapes"):
                    out.shapes[r] = _shapes(nodes, r)
    return out


def _image(attrs: dict[str, Any]) -> Any:
    """A one-pixel image with the transformations of ``attrs``."""
    import numpy as np
    from spatialdata._io._utils import _get_transformations_from_ngff_dict
    from spatialdata.models import Image2DModel
    from spatialdata.transformations import set_transformation

    (scales,) = attrs.get("ome", attrs)["multiscales"]
    image = Image2DModel.parse(np.zeros((1, 1, 1), np.uint8), dims=("c", "y", "x"))
    transforms = _get_transformations_from_ngff_dict(scales["coordinateTransformations"])
    set_transformation(image, transforms, set_all=True)
    return image


def _table(nodes: _Nodes, name: str, columns: set[str]) -> Any:
    import anndata as ad
    import pandas as pd
    import zarr
    from anndata.io import read_elem

    base = f"tables/{name}"
    uns: dict[str, Any] = {}
    if nodes.fs.exists(f"{nodes.root}/{base}/uns/spatialdata_attrs"):
        uns["spatialdata_attrs"] = read_elem(zarr.open(nodes.folder(f"{base}/uns/spatialdata_attrs"), mode="r"))
        region = uns["spatialdata_attrs"].get("region")
        uns["spatialdata_attrs"]["region"] = region if isinstance(region, str) else list(region or [])
    keys = uns.get("spatialdata_attrs") or {}
    wanted = {"array_col", "array_row", keys.get("region_key"), keys.get("instance_key")} & columns
    obs = {c: read_elem(zarr.open(nodes.folder(f"{base}/obs/{c}"), mode="r")) for c in sorted(wanted)}
    return ad.AnnData(obs=pd.DataFrame(obs).rename(index=str), uns=uns)


def _shapes(nodes: _Nodes, name: str) -> Any:
    from spatialdata._io.io_shapes import _read_shapes

    return _read_shapes(nodes.folder(f"shapes/{name}"))
