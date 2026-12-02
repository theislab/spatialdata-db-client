"""The mpp is resolved on metadata: the same value, source or error as on the copied elements, and no image is read."""

from __future__ import annotations

import json
import math
from types import SimpleNamespace

import anndata as ad
import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely import Point
from spatialdata import SpatialData, read_zarr
from spatialdata.models import Image2DModel, ShapesModel, TableModel
from spatialdata.transformations import Affine, Identity, Scale, Sequence, set_transformation
from tests.test_download_resume import CountingFS, bucket  # noqa: F401  (fixture)

from sddb.loader import _defaults

AXES = {"input_axes": ("x", "y"), "output_axes": ("x", "y")}
ROT = Affine([[0.6, -0.8, 3], [0.8, 0.6, 1], [0, 0, 1]], **AXES)
FLIP = Affine([[-1, 0, 50], [0, 1, 0], [0, 0, 1]], **AXES)


def _grid(n=8):
    rc = np.array([(r, c) for r in range(n) for c in range(2 * n) if (r + c) % 2 == 0])
    return rc[:, 0], rc[:, 1], np.column_stack([rc[:, 1] * 10.0 + 5, rc[:, 0] * 17.3 + 5])


def _visium(*, image_tf=None, spots_tf=None, parity=0, noise=0.0, columns=True, tables=1, scales=None, attrs=None):
    row, col, xy = _grid()
    xy = xy + np.random.default_rng(0).normal(0, noise, xy.shape)
    tf = lambda t: {"global": t or Identity()}
    el = {
        "img": Image2DModel.parse(np.zeros((3, 64, 64), np.uint8), transformations=tf(image_tf), scale_factors=scales)
    }
    out = SpatialData(images=el, attrs=attrs or {})
    for i in range(tables):
        name = f"spots{i}"
        index = [f"s{k}" for k in range(len(xy))]
        shapes = gpd.GeoDataFrame({"geometry": [Point(*p) for p in xy], "radius": 4.0}, index=index)
        out.shapes[name] = ShapesModel.parse(shapes, transformations=tf(spots_tf))
        order = np.random.default_rng(1).permutation(len(xy))
        obs = pd.DataFrame({"region": pd.Categorical([name] * len(xy)), "spot": np.array(index)[order]})
        if columns and i == tables - 1:
            obs["array_row"], obs["array_col"] = row[order], col[order] + parity
        obs.index = obs.index.astype(str)
        table = ad.AnnData(np.ones((len(xy), 50)), obs=obs)
        out.tables[f"t{i}"] = TableModel.parse(table, region=name, region_key="region", instance_key="spot")
    return out


V, X = "10x_visium", "10x_xenium"
CASES = {
    "square": (V, _visium, {}, None),
    "rotated": (V, _visium, {"image_tf": ROT, "spots_tf": Sequence([ROT, Scale([2, 2], ("x", "y"))])}, None),
    "flipped": (V, _visium, {"image_tf": Sequence([Scale([0.5, 0.5], ("x", "y")), FLIP])}, None),
    "multiscale": (V, _visium, {"scales": [2, 2], "image_tf": Scale([3, 3], ("x", "y"))}, None),
    "catalog agrees": (V, _visium, {}, 5.0),
    "catalog differs": (V, _visium, {}, 9.9),
    "two tables": (V, _visium, {"tables": 2}, None),
    "not a visium grid": (V, _visium, {"parity": 1}, None),
    "noisy": (V, _visium, {"noise": 40.0}, None),
    "no array columns": (V, _visium, {"columns": False}, 0.5),
    "no array columns, no catalog": (V, _visium, {"columns": False}, None),
    "other, no catalog": (X, _visium, {}, None),
    "other, unchecked": (X, _visium, {}, 0.2125),
    "other, pixel size agrees": (X, _visium, {"attrs": {"pixel_size": 0.2}, "image_tf": ROT}, 0.2),
    "other, pixel size differs": (X, _visium, {"attrs": {"pixel_size": 0.4}}, 0.2),
}


def _upload(bucket, sdata, tmp_path, *, consolidated=True):  # noqa: F811
    sdata.write(tmp_path / "s.zarr")
    for p in (tmp_path / "s.zarr").rglob("*"):
        if p.is_file():
            data = p.read_bytes()
            if p.name == "zarr.json" and not consolidated:
                doc = json.loads(data)
                doc.pop("consolidated_metadata", None)
                data = json.dumps(doc).encode()
            bucket.fs.pipe(f"/b/m.zarr/{p.relative_to(tmp_path / 's.zarr').as_posix()}", data)
    return "cnt://b/m.zarr"


def _result(member, sdata, release, given=None):
    try:
        mpp, source = _defaults.resolve_mpp(member, sdata, "img", given=given or {}, release=release)
        return (None if mpp is None else round(mpp, 12), source)
    except Exception as err:
        return type(err).__name__, str(err)


@pytest.mark.parametrize("consolidated", [True, False])
@pytest.mark.parametrize("release", ["2026-11-01", "2099-01-01", None])
@pytest.mark.parametrize("case", CASES)
def test_the_mpp_is_the_same_without_the_elements(bucket, tmp_path, case, release, consolidated):  # noqa: F811
    from sddb.loader._meta import read_for_mpp

    technology, make, kwargs, catalog = CASES[case]
    url = _upload(bucket, make(**kwargs), tmp_path, consolidated=consolidated)
    member = SimpleNamespace(uid="m0000", technology=technology, mpp=catalog, zarr_url=url)
    want = _result(member, read_zarr(tmp_path / "s.zarr"), release)
    CountingFS.fetched.clear()
    got = _result(member, read_for_mpp(url, "m0000", spots=technology == V), release)
    assert got == want
    big = [
        f for f in CountingFS.fetched if "/X" in f or "/c/" in f and "/images/" in f or "/layers/" in f or "/var/" in f
    ]
    assert big == []
    if technology != V:
        assert CountingFS.fetched == []


def test_the_cases_are_not_all_the_same(tmp_path):
    seen = set()
    for i, (technology, make, kwargs, catalog) in enumerate(CASES.values()):
        make(**kwargs).write(tmp_path / f"{i}.zarr")
        member = SimpleNamespace(uid="m0000", technology=technology, mpp=catalog)
        seen.add(_result(member, read_zarr(tmp_path / f"{i}.zarr"), "2099-01-01")[:2])
    assert len(seen) >= 8, seen
    assert any(isinstance(v, float) and not math.isclose(v, 5.0) for v, _ in seen)


def test_it_is_read_once_per_uid(bucket, tmp_path):  # noqa: F811
    from sddb.loader._meta import read_for_mpp

    url = _upload(bucket, _visium(), tmp_path)
    read_for_mpp(url, "m0000", spots=True)
    CountingFS.fetched.clear()
    read_for_mpp(url, "m0000", spots=True)
    assert CountingFS.fetched == []


def test_transformations_come_from_every_coordinate_system(bucket, tmp_path):  # noqa: F811
    from spatialdata.transformations import get_transformation

    from sddb.loader._meta import read_for_mpp

    sdata = _visium()
    set_transformation(sdata.images["img"], {"global": Scale([2, 3], ("x", "y")), "other": ROT}, set_all=True)
    meta = read_for_mpp(_upload(bucket, sdata, tmp_path), "m0000", spots=False)
    for cs, t in get_transformation(read_zarr(tmp_path / "s.zarr").images["img"], get_all=True).items():
        got = get_transformation(meta.images["img"], get_all=True)[cs]
        assert np.array_equal(got.to_affine_matrix(("x", "y"), ("x", "y")), t.to_affine_matrix(("x", "y"), ("x", "y")))


# materialize resolves every mpp before it fetches anything


@pytest.fixture
def plan(bucket, tmp_path, monkeypatch):  # noqa: F811
    from sddb.loader import _materialize

    monkeypatch.setattr(_materialize, "_REMOTE", ("cnt://",))
    monkeypatch.setattr("sddb.cohort._is_remote", lambda url: True)

    def make(*cases, sizes=10):
        members = []
        for i, case in enumerate(cases):
            technology, build, kwargs, catalog = CASES[case]
            folder = tmp_path / f"m{i}"
            folder.mkdir()
            build(**kwargs).write(folder / "s.zarr")
            for p in (folder / "s.zarr").rglob("*"):
                if p.is_file():
                    bucket.fs.pipe(f"/b/m{i}.zarr/{p.relative_to(folder / 's.zarr').as_posix()}", p.read_bytes())
            m = SimpleNamespace(uid=f"m{i}", technology=technology, mpp=catalog, zarr_url=f"cnt://b/m{i}.zarr")
            m.size_bytes = sizes
            m.resolve = lambda roles: {"image": "images/img", "table": "tables/t0"}
            m._local_store = lambda *a: pytest.fail("an element was fetched")
            members.append(m)
        CountingFS.fetched.clear()
        return members

    def run(members, given=None):
        roles = {"image": "^images/img$", "table": "^tables/t"}
        return _materialize._mpps_before_fetch(members, roles, given=given or {}, release="2099-01-01")

    return SimpleNamespace(make=make, run=run)


def test_a_bad_mpp_of_the_last_member_costs_no_element(plan):
    with pytest.raises(ValueError, match="m2.*pass mpp_native"):
        plan.run(plan.make("square", "rotated", "catalog differs"))
    assert not [f for f in CountingFS.fetched if "/images/" in f or "/X/" in f]


def test_every_member_is_resolved_before_fetching(plan):
    got = plan.run(plan.make("square", "other, unchecked", "other, no catalog"))
    assert got["m0"][1] == "store_pitch_fit"
    assert got["m1"] == (0.2125, "catalog_unchecked")
    assert got["m2"] == (None, None)


def test_given_and_unknown_need_no_request(plan, monkeypatch):
    members = plan.make("square", "other, no catalog")
    monkeypatch.setattr("sddb.loader._meta.read_for_mpp", lambda *a, **k: pytest.fail("no store read is needed"))
    assert plan.run(members, {"m0": 0.5}) == {"m0": (0.5, "given"), "m1": (None, None)}


def test_a_local_member_is_left_to_its_store(plan):
    members = plan.make("square")
    members[0].zarr_url = "/data/x.zarr"
    assert plan.run(members) == {}


def test_the_whole_cohort_counts_against_the_limit(plan, monkeypatch):
    from sddb import LargeFetchError

    members = plan.make("square", "rotated", sizes=30 * 10**9)  # each alone is below 50 GB
    monkeypatch.setattr("sddb._fetch.store_bytes", lambda *a: 30 * 10**9)
    with pytest.raises(LargeFetchError, match="2 stores"):
        plan.run(members)


def test_cached_elements_do_not_count(plan, monkeypatch):
    members = plan.make("square", "rotated", sizes=30 * 10**9)
    monkeypatch.setattr("sddb._fetch.store_bytes", lambda *a: 30 * 10**9)
    monkeypatch.setattr("sddb.remote._cached_elements", lambda *a: True)
    assert set(plan.run(members)) == {"m0", "m1"}


@pytest.mark.parametrize("broken", ["two multiscales", "no multiscales", "unreadable"])
def test_a_form_it_does_not_know_goes_the_old_way(plan, bucket, caplog, broken):  # noqa: F811
    members = plan.make("square", "rotated")
    doc = json.loads(bucket.fs.cat("/b/m0.zarr/zarr.json"))
    ome = doc["consolidated_metadata"]["metadata"]["images/img"]["attributes"]["ome"]
    ome["multiscales"] = ome["multiscales"] * 2 if broken == "two multiscales" else []
    bucket.fs.pipe("/b/m0.zarr/zarr.json", b"{" if broken == "unreadable" else json.dumps(doc).encode())
    got = plan.run(members)
    assert set(got) == {"m1"}  # m0 is resolved on its elements, as before
    assert "m0" in caplog.text


def test_an_allowed_large_member_is_not_stopped_when_it_is_opened(bucket, tmp_path, monkeypatch):  # noqa: F811
    from sddb import LargeFetchError
    from sddb.dataset import Dataset
    from sddb.loader import _materialize

    monkeypatch.setattr(_materialize, "_REMOTE", ("cnt://",))
    monkeypatch.setattr("sddb.cohort._is_remote", lambda url: True)
    monkeypatch.setattr("sddb._fetch.store_bytes", lambda *a: 60 * 10**9)
    url = _upload(bucket, _visium(), tmp_path)
    row = {"uid": "m0000", "zarr_url": url, "technology": V, "size_bytes": 60 * 10**9, "mpp": None}
    member, roles = Dataset(pd.Series(row)), {"image": "^images/img$", "table": "^tables/t"}
    with pytest.raises(LargeFetchError):
        _materialize._local_store(member, roles)
    with pytest.raises(LargeFetchError):
        _materialize._mpps_before_fetch([member], roles, given={}, release=None)
    _materialize._mpps_before_fetch([member], roles, given={}, release=None, max_fetch_gb=60)
    assert (_materialize._local_store(member, roles, 60) / "images" / "img").is_dir()


def test_materialize_takes_the_limit_and_the_mcp_tool_does_not():
    import inspect

    from sddb.loader import materialize
    from sddb.mcp import tools

    assert "max_fetch_gb" in inspect.signature(materialize).parameters
    assert "max_fetch_gb" not in inspect.signature(tools.download_tool).parameters  # a model must not raise it


def test_a_table_without_array_columns_is_not_fetched(bucket, tmp_path):  # noqa: F811
    from sddb.loader._meta import read_for_mpp

    url = _upload(bucket, _visium(tables=2), tmp_path)  # only the last table has them
    CountingFS.fetched.clear()
    read_for_mpp(url, "m0000", spots=True)
    assert [f for f in CountingFS.fetched if "/tables/t1/" in f]
    assert not [f for f in CountingFS.fetched if "/tables/t0/" in f or "/spots0/" in f]


def test_the_metadata_is_requested_once_per_uid(bucket, tmp_path, monkeypatch):  # noqa: F811
    from sddb.loader._meta import read_for_mpp

    url, read = _upload(bucket, _visium(), tmp_path), []
    real = CountingFS.cat_file
    monkeypatch.setattr(CountingFS, "cat_file", lambda self, p, *a, **k: read.append(p) or real(self, p, *a, **k))
    read_for_mpp(url, "m0000", spots=False)
    first = [p for p in read if p.endswith("m.zarr/zarr.json")]
    assert len(first) == 1
    read_for_mpp(url, "m0000", spots=False)
    assert [p for p in read if p.endswith("m.zarr/zarr.json")] == first


def test_a_member_that_fetches_its_own_way_is_not_listed(plan, monkeypatch):
    members = plan.make("square", sizes=None)  # not a Dataset and no size: how it fetches isn't known
    monkeypatch.setattr("sddb._fetch.store_bytes", lambda *a: pytest.fail("a listing of a store it may not read"))
    assert plan.run(members, {"m0": 0.5}) == {"m0": (0.5, "given")}
