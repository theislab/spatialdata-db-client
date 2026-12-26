from __future__ import annotations

import pytest
from tests._fixtures import make_fixture_catalog

from sddb.cohort import SpatialDataCohort
from sddb.dataset import Dataset
from sddb.remote import proxy_url

_MFE = "https://www.merfisheyes.com/spatialdata-viewer/from-s3?url="


def _row(zarr_url):
    df = make_fixture_catalog().iloc[:1].copy()
    df["zarr_url"] = zarr_url
    return SpatialDataCohort(df)[0]


def test_old_bucket_zarr_url_resolves_to_the_new_bucket():
    # a row from a pinned pre-move catalog: no code path may read the old bucket
    d = _row("s3://scverse-spatial-eu-central-1/.lamindb/HgHSRxH91i5EbUZO.zarr")
    assert d.zarr_url == "s3://spatialdata-db-eu-central-1/.lamindb/HgHSRxH91i5EbUZO.zarr"
    assert d.viewer_url() == (
        _MFE
        + "https%3A%2F%2Fspatialdata-db-eu-central-1.s3.eu-central-1.amazonaws.com%2F.lamindb%2FHgHSRxH91i5EbUZO.zarr"
    )
    raw = make_fixture_catalog().iloc[0].copy()  # a Dataset made straight from a raw row, bypassing the cohort
    raw["zarr_url"] = "s3://scverse-spatial-eu-central-1/.lamindb/HgHSRxH91i5EbUZO.zarr"
    assert Dataset(raw).zarr_url == d.zarr_url
    assert proxy_url(raw["zarr_url"]) == (
        "https://spatialdata-db-eu-central-1.s3.eu-central-1.amazonaws.com/.lamindb/HgHSRxH91i5EbUZO.zarr"
    )


def test_viewer_url_for_the_aws_open_data_bucket():
    d = _row("s3://spatialdata-db-eu-central-1/.lamindb/HgHSRxH91i5EbUZO.zarr")
    assert d.viewer_url() == (
        _MFE
        + "https%3A%2F%2Fspatialdata-db-eu-central-1.s3.eu-central-1.amazonaws.com%2F.lamindb%2FHgHSRxH91i5EbUZO.zarr"
    )


def test_no_viewer_outside_a_public_bucket(monkeypatch):
    seen = []
    monkeypatch.setattr("webbrowser.open", seen.append)
    for url in ("s3://other-bucket/a.zarr", "/local/a.zarr"):
        assert _row(url).viewer_url() is None
        with pytest.raises(ValueError, match="no viewer link"):
            _row(url).view()
    assert seen == []


def test_view_opens(monkeypatch):
    seen = []
    monkeypatch.setattr("webbrowser.open", seen.append)
    _row("s3://spatialdata-db-eu-central-1/.lamindb/a.zarr").view()
    assert len(seen) == 1
    assert seen[0].startswith(_MFE)
