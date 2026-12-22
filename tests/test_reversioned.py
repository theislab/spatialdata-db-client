"""A pinned older catalog whose store is gone: re-versioned records load their current version, retired ones raise."""

from __future__ import annotations

import hashlib
import json

import pandas as pd
import pytest

from sddb import dataset as dmod
from sddb._fetch import StoreGoneError
from sddb.cohort import SpatialDataCohort
from sddb.dataset import Dataset, current_record

LATEST = pd.DataFrame(
    [
        {"uid": "8cigH20SMcJMx5k00001", "sddb_id": "sddb_a", "zarr_url": "s3://b/8cigH20SMcJMx5k0.zarr.v1"},
        {"uid": "NEWSTEMxxxxxxxxx0000", "sddb_id": "sddb_b", "zarr_url": "s3://b/NEWSTEMxxxxxxxxx.zarr"},
        {"uid": "DUP1xxxxxxxxxxxx0000", "sddb_id": "sddb_dup", "zarr_url": "s3://b/DUP1.zarr"},
        {"uid": "DUP2xxxxxxxxxxxx0000", "sddb_id": "sddb_dup", "zarr_url": "s3://b/DUP2.zarr"},
        {"uid": "STILLxxxxxxxxxxx0000", "sddb_id": "sddb_s", "zarr_url": "s3://b/STILL.zarr"},
    ]
)


@pytest.fixture
def fake(monkeypatch):
    monkeypatch.setattr(dmod, "_latest", lambda cache_dir: (LATEST, "2026-12-22"))

    def local_stores(self, elements, dest, workers, max_fetch_gb=None):
        for url in self._df["zarr_url"]:
            if url.endswith(".old"):
                raise StoreGoneError(url)
        return [f"path:{u}" for u in self._df["uid"]]

    monkeypatch.setattr(SpatialDataCohort, "_local_stores", local_stores)
    monkeypatch.setattr("spatialdata.read_zarr", lambda p: f"sdata:{p.removeprefix('path:')}")


def _row(uid, sddb_id=None):
    row = {"uid": uid, "zarr_url": f"s3://b/{uid[:16]}.zarr.old"}
    if sddb_id is not None:
        row["sddb_id"] = sddb_id
    return pd.Series(row)


def _two():
    return pd.DataFrame(
        [dict(_row("8cigH20SMcJMx5k00000", "sddb_a")), {"uid": "okokokokokokokok0000", "zarr_url": "s3://b/ok"}]
    )


def test_reversioned_record_loads_its_current_version_with_a_warning(fake):
    match = "8cigH20SMcJMx5k00000 from catalog .* is no longer current; loading 8cigH20SMcJMx5k00001"
    with pytest.warns(UserWarning, match=match):
        assert Dataset(_row("8cigH20SMcJMx5k00000", "sddb_a")).to_sdata() == "sdata:8cigH20SMcJMx5k00001"


def test_cohort_replaces_only_the_gone_member(fake):
    with pytest.warns(UserWarning, match="no longer current"):
        assert SpatialDataCohort(_two()).to_list() == ["sdata:8cigH20SMcJMx5k00001", "sdata:okokokokokokokok0000"]


def test_stem_first_then_unique_sddb_id(fake):
    with pytest.warns(UserWarning, match="no longer current"):
        assert current_record(_row("OLDSTEMxxxxxxxxx0000", "sddb_b"))["uid"] == "NEWSTEMxxxxxxxxx0000"


def test_ambiguous_sddb_id_is_not_guessed(fake):
    with pytest.raises(FileNotFoundError, match="was retired"):
        current_record(_row("OTHERxxxxxxxxxxx0000", "sddb_dup"))


def test_no_sddb_id_still_matches_by_stem(fake):
    with pytest.warns(UserWarning, match="no longer current"):
        assert current_record(_row("8cigH20SMcJMx5k00000"))["uid"] == "8cigH20SMcJMx5k00001"


def test_still_listed_is_not_called_retired(fake):
    with pytest.raises(FileNotFoundError, match="still lists it"):
        current_record(_row("STILLxxxxxxxxxxx0000", "sddb_s"))


def test_retired_record_raises(fake):
    with pytest.raises(FileNotFoundError, match="3FByhV2HQjNeXWNT0000 was retired"):
        Dataset(_row("3FByhV2HQjNeXWNT0000", "sddb_gone")).to_sdata()


def test_other_errors_pass_through(monkeypatch):
    def boom(self, *a, **k):
        raise FileNotFoundError("disk")

    monkeypatch.setattr(SpatialDataCohort, "_local_stores", boom)
    with pytest.raises(FileNotFoundError, match="^disk$"):
        Dataset(_row("u0000000000000000000", "s")).to_sdata()


def test_current_checks_every_remote_member(fake, monkeypatch):
    from sddb import manifest

    monkeypatch.setattr(manifest, "_store_exists", lambda url: not url.endswith(".old"))
    with pytest.warns(UserWarning, match="no longer current"):
        assert list(SpatialDataCohort(_two())._current()._df["uid"]) == ["8cigH20SMcJMx5k00001", "okokokokokokokok0000"]


def test_manifest_read_maps_old_bucket_and_drops_unknown_fields(tmp_path):
    from sddb.manifest import Manifest

    entry = {"uid": "u", "zarr_url": "s3://scverse-spatial-eu-central-1/x.zarr", "dest": "d", "size_bytes": 1}
    entry |= {"status": "complete", "sha256": None, "field_of_a_newer_client": 1}
    (tmp_path / "manifest.json").write_text(
        json.dumps({"generated_at": "t", "catalog_version": None, "entries": [entry]})
    )
    assert Manifest.read(tmp_path / "manifest.json").entries[0].zarr_url == "s3://spatialdata-db-eu-central-1/x.zarr"


def test_elements_cache_reuses_a_copy_keyed_on_the_old_bucket(tmp_path):
    from sddb.remote import _elements_path

    key = "s3://scverse-spatial-eu-central-1/x.zarr\ntables/t"  # as a client before the move keyed it
    before = tmp_path / f"x__{hashlib.sha1(key.encode()).hexdigest()[:12]}.zarr"
    new = "s3://spatialdata-db-eu-central-1/x.zarr"
    assert _elements_path(new, ["tables/t"], tmp_path) != before
    before.mkdir()
    assert _elements_path(new, ["tables/t"], tmp_path) == before
    assert _elements_path("s3://scverse-spatial-eu-central-1/x.zarr", ["tables/t"], tmp_path) == before
