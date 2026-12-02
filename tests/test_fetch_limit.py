"""A fetch above the limit stops before the first byte, with an error that says how to allow it; never a prompt."""

from __future__ import annotations

import pandas as pd
import pytest
from tests.test_download_resume import CountingFS, bucket  # noqa: F401  (fixture)
from typer.testing import CliRunner

from sddb import LargeFetchError, _fetch, cli, remote
from sddb.cohort import SpatialDataCohort

GB = 10**9


@pytest.fixture
def cohort(bucket, monkeypatch):  # noqa: F811
    monkeypatch.setattr("builtins.input", lambda *a: pytest.fail("no prompt in a job"))
    monkeypatch.setattr("spatialdata.read_zarr", lambda p: p)

    def make(sizes):
        df = pd.DataFrame(
            {"uid": list(sizes), "zarr_url": [bucket.urls[u] for u in sizes], "size_bytes": sizes.values()}
        )
        return SpatialDataCohort(df)

    bucket.cls.fetched.clear()
    return make


def nothing_fetched():
    return CountingFS.fetched == []


def test_fifty_gb_pass_and_more_stops(cohort, tmp_path):
    with pytest.raises(LargeFetchError) as err:
        cohort({"u0": 30 * GB, "u1": 20 * GB + 1}).download(tmp_path / "a")
    assert nothing_fetched()
    assert not (tmp_path / "a" / "manifest.json").exists()
    for text in ("50", "2 stores", "max_fetch_gb", "SDDB_MAX_FETCH_GB"):
        assert text in str(err.value)
    assert "$" not in str(err.value)
    assert (err.value.gb, err.value.stores) == (pytest.approx(50.0), 2)
    cohort({"u0": 30 * GB, "u1": 20 * GB}).download(tmp_path / "b")
    assert not nothing_fetched()


CALLS = {
    "download": lambda c, d, **k: c.download(d, **k),
    "to_list": lambda c, d, **k: c.to_list(**k),
    "to_list dest": lambda c, d, **k: c.to_list(dest=d, **k),
    "to_dict": lambda c, d, **k: c.to_dict(**k),
    "to_sdata": lambda c, d, **k: c[0].to_sdata(**k),
    "to_sdata dest": lambda c, d, **k: c[0].to_sdata(dest=d, **k),
}


@pytest.mark.parametrize("call", CALLS)
def test_every_way_to_fetch_is_limited_and_can_be_allowed(cohort, tmp_path, monkeypatch, call):
    monkeypatch.setattr("sddb.cohort._is_remote", lambda url: True)
    c = cohort({"u0": 60 * GB})
    with pytest.raises(LargeFetchError):
        CALLS[call](c, tmp_path)
    assert nothing_fetched()
    CALLS[call](c, tmp_path, max_fetch_gb=60)
    assert not nothing_fetched()


def test_the_environment_sets_the_limit_and_the_argument_wins(cohort, tmp_path, monkeypatch):
    c = cohort({"u0": 60 * GB})
    monkeypatch.setenv("SDDB_MAX_FETCH_GB", "1")
    with pytest.raises(LargeFetchError, match="1 GB"):
        c.download(tmp_path, max_fetch_gb=None)
    monkeypatch.setenv("SDDB_MAX_FETCH_GB", "100")
    with pytest.raises(LargeFetchError):
        c.download(tmp_path, max_fetch_gb=59)
    c.download(tmp_path)


@pytest.mark.parametrize("name", ["SDDB_MAX_FETCH_GB", "SDDB_LOCK_TIMEOUT"])
@pytest.mark.parametrize("value", ["lots", "nan", "-1"])
def test_a_bad_number_names_the_variable_before_anything_is_fetched(cohort, tmp_path, monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    with pytest.raises(ValueError, match=f"{name}.*{value}"):
        cohort({"u0": 5}).download(tmp_path)
    assert nothing_fetched()


def test_what_is_on_disk_does_not_count(cohort, tmp_path):
    c = cohort({"u0": 60 * GB, "u1": 1})
    c[:1].download(tmp_path, max_fetch_gb=100)
    c.download(tmp_path)  # only u1 is fetched
    c.to_list(dest=tmp_path)


def test_an_unknown_size_is_listed_not_taken_as_zero(cohort, tmp_path, monkeypatch):
    c = cohort({"u0": None})
    with pytest.raises(LargeFetchError):
        c.download(tmp_path, max_fetch_gb=1e-9)
    assert nothing_fetched()
    c.download(tmp_path)


def test_elements_count_their_own_bytes(cohort, tmp_path, monkeypatch):
    monkeypatch.setattr("sddb.cohort._is_remote", lambda url: True)
    c = cohort({"u0": 60 * GB})  # the store is large, the table is small
    CountingFS.listed.clear()
    c.to_list(elements=["tables/t"])
    assert CountingFS.listed
    with pytest.raises(LargeFetchError):
        cohort({"u1": 60 * GB}).to_list(elements=["tables/t"], max_fetch_gb=1e-9)
    CountingFS.listed.clear()
    _fetch.check_size([("u2", 5, lambda: pytest.fail("a small store needs no listing"))], None)


def test_open_by_url_is_limited(cohort, bucket, tmp_path):  # noqa: F811
    for uid in (None, "u0"):
        with pytest.raises(LargeFetchError):
            remote.open_sdata(bucket.urls["u0"], lazy=False, uid=uid, cache_dir=tmp_path, max_fetch_gb=1e-9)
    assert nothing_fetched()
    with pytest.raises(LargeFetchError):
        remote.open_sdata(bucket.urls["u0"], lazy=False, elements=["tables/t"], cache_dir=tmp_path, max_fetch_gb=1e-9)


def test_a_local_store_is_not_a_download(cohort, tmp_path):
    (tmp_path / "src.zarr").mkdir()
    (tmp_path / "src.zarr" / "a").write_text("x")
    df = pd.DataFrame({"uid": ["u0"], "zarr_url": [str(tmp_path / "src.zarr")], "size_bytes": [60 * GB]})
    SpatialDataCohort(df).download(tmp_path / "out")


def test_refetch_is_limited(cohort, tmp_path):
    man = cohort({"u0": 5, "u1": 5}).download(tmp_path / "a")
    for e in man.entries:
        e.size_bytes = 30 * GB
    with pytest.raises(LargeFetchError):
        man.refetch(tmp_path / "b")
    man.refetch(tmp_path / "b", max_fetch_gb=60)


def test_the_command_line_has_the_option(cohort, tmp_path, monkeypatch):
    c = cohort({"u0": 60 * GB})
    monkeypatch.setattr(cli, "Catalog", lambda *_: None)
    monkeypatch.setattr(cli, "_resolve", lambda *_: c)
    out = CliRunner().invoke(cli.app, ["download", "u0", "--dest", str(tmp_path)])
    assert out.exit_code == 1
    assert "--max-fetch-gb" in out.output
    assert (
        CliRunner().invoke(cli.app, ["download", "u0", "--dest", str(tmp_path), "--max-fetch-gb", "60"]).exit_code == 0
    )


def test_a_waiter_says_so_once_and_then_every_five_minutes(monkeypatch, caplog):
    clock = [0.0]
    monkeypatch.setattr("time.monotonic", lambda: clock[0])
    monkeypatch.setattr("time.sleep", lambda s: clock.__setitem__(0, clock[0] + s))
    wait, owner = _fetch._Wait(), {"pid": 4711, "host": "h1"}
    while clock[0] < 290:
        wait("x.lock", owner, "fetching x")
    said = [r for r in caplog.records if r.levelname == "WARNING"]
    assert len(said) == 1
    assert "4711" in said[0].getMessage()
    assert "h1" in said[0].getMessage()
    while clock[0] < 640:
        wait("x.lock", owner, "fetching x")
    assert len([r for r in caplog.records if r.levelname == "WARNING"]) == 3
    quiet = _fetch._Wait(tell=False)
    quiet("manifest", owner, "writing")
    assert len([r for r in caplog.records if r.levelname == "WARNING"]) == 3


def test_the_size_check_also_checks_the_lock_variable(monkeypatch):
    monkeypatch.setenv("SDDB_LOCK_TIMEOUT", "soon")
    with pytest.raises(ValueError, match="SDDB_LOCK_TIMEOUT.*soon"):
        _fetch.check_size([], None)


def test_a_store_of_an_older_client_does_not_count(cohort, tmp_path):
    c = cohort({"u0": 60 * GB})
    c.download(tmp_path, max_fetch_gb=100)
    _fetch.forget(tmp_path / "u0.zarr")  # 0.2.0 wrote a manifest and no record
    c.download(tmp_path)


def test_the_mcp_error_names_only_what_the_server_can_do(cohort, monkeypatch, tmp_path):
    from sddb.mcp import tools

    monkeypatch.setattr(tools, "_query", lambda *a, **k: cohort({"u0": 60 * GB}))
    monkeypatch.setattr(tools, "_download_dir", lambda: tmp_path)
    with pytest.raises(RuntimeError, match="60.0 GB.*SDDB_MAX_FETCH_GB") as err:
        tools.download_tool(download=True)
    assert "max_fetch_gb" not in str(err.value)
    assert nothing_fetched()
