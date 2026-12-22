"""A pinned older catalog whose store is gone: re-versioned records load their current version, retired ones raise."""

from __future__ import annotations

import pandas as pd
import pytest

import sddb.catalog
from sddb.cohort import SpatialDataCohort
from sddb.dataset import Dataset

GONE = "no store at s3://spatialdata-db-eu-central-1/.lamindb/x.zarr: the record was re-versioned or retired after this catalog release."


class _Latest:
    release = "2026-12-21"

    def __init__(self, rows):
        self._df = pd.DataFrame(rows)

    def to_df(self):
        return self._df

    def _source(self):
        return None


@pytest.fixture
def fake(monkeypatch):
    def to_list(self, **kw):
        uid = self._df["uid"].iloc[0]
        if uid.endswith("0000"):
            raise FileNotFoundError(GONE)
        return [f"sdata:{uid}"]

    monkeypatch.setattr(SpatialDataCohort, "to_list", to_list)
    latest = [{"uid": "8cigH20SMcJMx5k00001", "sddb_id": "sddb_a", "zarr_url": "s3://b/8cigH20SMcJMx5k00001.zarr"}]
    monkeypatch.setattr(sddb.catalog, "Catalog", lambda *a, **k: _Latest(latest))


def _old(uid, sddb_id):
    return Dataset(pd.Series({"uid": uid, "sddb_id": sddb_id, "zarr_url": f"s3://b/{uid[:16]}.zarr"}))


def test_reversioned_record_loads_its_current_version_with_a_warning(fake):
    with pytest.warns(UserWarning, match="8cigH20SMcJMx5k00000 from catalog .* is no longer current; loading 8cigH20SMcJMx5k00001, the current version of sddb_a"):
        assert _old("8cigH20SMcJMx5k00000", "sddb_a").to_sdata() == "sdata:8cigH20SMcJMx5k00001"


def test_retired_record_raises(fake):
    with pytest.raises(FileNotFoundError, match="3FByhV2HQjNeXWNT0000 was retired"):
        _old("3FByhV2HQjNeXWNT0000", "sddb_gone").to_sdata()


def test_other_errors_pass_through(monkeypatch):
    monkeypatch.setattr(
        SpatialDataCohort, "to_list", lambda self, **kw: (_ for _ in ()).throw(FileNotFoundError("disk"))
    )
    with pytest.raises(FileNotFoundError, match="^disk$"):
        _old("u0000000000000000000", "s").to_sdata()
