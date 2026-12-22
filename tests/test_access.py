"""Buckets are read anonymously; one that refuses is reported as a server-side problem, never as a login to do."""

from __future__ import annotations

import types

import pytest

from sddb import BucketAccessError, _access, remote

URL = "s3://closed-bucket/.lamindb/abc.zarr"


@pytest.fixture
def world(monkeypatch):
    """A bucket that answers an anonymous HEAD as told."""
    w = types.SimpleNamespace(answer=PermissionError("403"), heads=[])
    monkeypatch.setattr(_access, "_STATE", {})

    def head(url):
        w.heads.append(url)
        if w.answer is not None:
            raise w.answer

    monkeypatch.setattr(_access, "_anonymous_head", head)
    return w


@pytest.mark.parametrize("answer", [None, FileNotFoundError("404"), OSError("503"), TimeoutError()])
def test_a_public_bucket_is_read_anonymously(world, answer):
    world.answer = answer
    assert [remote.storage_options(URL) for _ in range(5)] == [{"anon": True}] * 5


def test_one_check_per_bucket_and_process(world):
    world.answer = None
    for i in range(50):
        remote.storage_options(f"s3://closed-bucket/.lamindb/{i}.zarr")
    assert len(world.heads) == 1
    remote.storage_options("s3://other/x.zarr")
    assert len(world.heads) == 2


def test_an_answer_that_passes_is_not_remembered(world):
    world.answer = TimeoutError()
    remote.storage_options(URL)
    world.answer = PermissionError("403")
    with pytest.raises(BucketAccessError):
        remote.storage_options(URL)


@pytest.mark.parametrize("url", ["/data/x.zarr", "file:///data/x.zarr", "https://host/x.zarr"])
def test_other_urls_have_no_options_and_no_check(world, url):
    assert remote.storage_options(url) == {}
    assert world.heads == []


def test_a_refusal_names_the_bucket_and_where_to_report_and_no_login(world):
    with pytest.raises(BucketAccessError, match="closed-bucket.*server-side.*spatialdata-db-feedback") as err:
        remote.storage_options(URL)
    assert "login" not in str(err.value).lower()
    assert err.value.__suppress_context__


@pytest.mark.parametrize("call", ["open", "open uid", "open elements", "elements", "download", "to_list"])
def test_every_way_in_says_what_is_wrong(world, tmp_path, call):
    import pandas as pd

    from sddb.cohort import SpatialDataCohort

    cohort = SpatialDataCohort(pd.DataFrame({"uid": ["u0"], "zarr_url": [URL], "size_bytes": [5]}))
    do = {
        "open": lambda: remote.open_sdata(URL, lazy=False, cache_dir=tmp_path),
        "open uid": lambda: remote.open_sdata(URL, lazy=False, uid="u0", cache_dir=tmp_path),
        "open elements": lambda: remote.open_sdata(URL, lazy=False, elements=["tables/t"], cache_dir=tmp_path),
        "elements": lambda: remote.elements(URL),
        "download": lambda: cohort.download(tmp_path / "d"),
        "to_list": lambda: cohort.to_list(),
    }[call]
    with pytest.raises((BucketAccessError, RuntimeError), match="closed-bucket.*refused an anonymous read"):
        do()
