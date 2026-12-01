"""What is complete on disk is never fetched again or deleted, and an interrupted fetch goes on where it stopped."""

from __future__ import annotations

import errno
import hashlib
import json
import multiprocessing as mp
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import fsspec
import pytest
from fsspec.implementations.memory import MemoryFileSystem

from sddb import _fetch, cohort, remote
from sddb import manifest as m


class CountingFS(MemoryFileSystem):
    """A bucket in memory that records every file fetched and raises what a test queues for a file."""

    protocol = "cnt"
    store: dict = {}
    pseudo_dirs = [""]
    fetched: list[str] = []
    listed: list[str] = []
    errors: dict[str, list[BaseException]] = {}

    @classmethod
    def _strip_protocol(cls, path):
        return super()._strip_protocol(path.removeprefix("cnt://")) if isinstance(path, str) else path

    def find(self, path, *a, **k):
        self.listed.append(path)
        out = super().find(path, *a, **k)
        if k.get("detail"):  # as S3 lists them
            out = {p: {**i, "ETag": hashlib.md5(self.cat_file(p)).hexdigest()} for p, i in out.items()}
        return out

    def get_file(self, rpath, lpath, **k):
        if not self.isdir(rpath):
            name = rpath.strip("/")
            self.fetched.append(name)
            if queue := self.errors.get(name):
                err = queue.pop(0)
                Path(lpath).parent.mkdir(parents=True, exist_ok=True)
                Path(lpath).write_bytes(b"half")  # what an aborted transfer leaves
                raise err
        return super().get_file(rpath, lpath, **k)


@pytest.fixture
def bucket(monkeypatch):
    fsspec.register_implementation("cnt", CountingFS, clobber=True)
    for name, value in (("store", {}), ("pseudo_dirs", [""]), ("fetched", []), ("listed", []), ("errors", {})):
        monkeypatch.setattr(CountingFS, name, value)
    monkeypatch.setattr("time.sleep", lambda s: None)
    fs = fsspec.filesystem("cnt", skip_instance_cache=True)

    def put(uid, n=4):
        fs.pipe(f"/b/{uid}.zarr/zarr.json", b'{"zarr_format": 3, "node_type": "group", "attributes": {}}')
        for i in range(n):
            fs.pipe(f"/b/{uid}.zarr/tables/t/{i}", f"{uid}-{i}".encode() * 10)
        return f"cnt://b/{uid}.zarr"

    return SimpleNamespace(fs=fs, put=put, urls={u: put(u) for u in ("u0", "u1", "u2", "u3")}, cls=CountingFS)


def fetch(bucket, uids, root, **k):
    bucket.cls.fetched.clear()
    out = m._fetch_all([(u, bucket.urls[u]) for u in uids], root, None, 1, **k)
    return out, list(bucket.cls.fetched)


def listed(root):
    return {e.uid: e.status for e in m.Manifest.read(root / "manifest.json").entries}


def same(bucket, uid, root):
    want = {k.removeprefix(f"/b/{uid}.zarr/"): bucket.fs.cat(k) for k in bucket.fs.find(f"/b/{uid}.zarr")}
    d = root / f"{uid}.zarr"
    return {p.relative_to(d).as_posix(): p.read_bytes() for p in d.rglob("*") if p.is_file()} == want


# A: another cohort, or a lost manifest, never costs a store


def test_a_second_cohort_keeps_the_entries_of_the_first(bucket, tmp_path):
    fetch(bucket, ["u0", "u1"], tmp_path)
    out, _ = fetch(bucket, ["u2"], tmp_path)
    assert [e.uid for e in out.entries] == ["u2"]  # the result is about this cohort
    assert listed(tmp_path) == {"u0": "complete", "u1": "complete", "u2": "complete"}
    assert fetch(bucket, ["u0", "u1"], tmp_path)[1] == []


def test_another_cohorts_failed_entry_is_kept_and_not_returned(bucket, tmp_path):
    bucket.cls.errors["b/u0.zarr/tables/t/1"] = [PermissionError("no")]
    fetch(bucket, ["u0"], tmp_path)
    out, _ = fetch(bucket, ["u1"], tmp_path)
    assert {e.uid: e.status for e in out.entries} == {"u1": "complete"}
    assert listed(tmp_path) == {"u0": "failed", "u1": "complete"}


def test_a_complete_store_survives_a_lost_manifest(bucket, tmp_path):
    fetch(bucket, ["u0", "u1"], tmp_path)
    (tmp_path / "manifest.json").unlink()
    inode = (tmp_path / "u0.zarr" / "zarr.json").stat().st_ino
    _, got = fetch(bucket, ["u0", "u1"], tmp_path)
    assert got == []
    assert listed(tmp_path) == {"u0": "complete", "u1": "complete"}
    assert (tmp_path / "u0.zarr" / "zarr.json").stat().st_ino == inode


def test_a_store_of_an_older_client_without_manifest_is_checked_not_deleted(bucket, tmp_path):
    fetch(bucket, ["u0"], tmp_path)
    for p in tmp_path.iterdir():  # only the store itself is left, as after a killed 0.2.0 run
        if p.name != "u0.zarr" and p.is_file():
            p.unlink()
    for p in (tmp_path / ".sddb").glob("*") if (tmp_path / ".sddb").exists() else []:
        p.unlink()
    assert fetch(bucket, ["u0"], tmp_path)[1] == []


def test_an_older_clients_manifest_is_enough_without_listing(bucket, tmp_path):
    fetch(bucket, ["u0"], tmp_path)
    for p in (tmp_path / ".sddb").glob("*") if (tmp_path / ".sddb").exists() else []:
        p.unlink()
    bucket.cls.listed.clear()
    assert fetch(bucket, ["u0"], tmp_path)[1] == []
    assert bucket.cls.listed == []


def test_a_missing_file_is_fetched_alone(bucket, tmp_path):
    fetch(bucket, ["u0"], tmp_path)
    (tmp_path / "u0.zarr/tables/t/2").unlink()
    _, got = fetch(bucket, ["u0"], tmp_path)
    assert got == ["b/u0.zarr/tables/t/2"]
    assert same(bucket, "u0", tmp_path)


def test_a_file_the_user_changed_is_neither_overwritten_nor_deleted(bucket, tmp_path):
    fetch(bucket, ["u0"], tmp_path)
    (tmp_path / "u0.zarr/tables/t/2").write_bytes(b"edited by the user")
    out, got = fetch(bucket, ["u0"], tmp_path)
    assert got == []
    assert out.entries[0].status == "failed"
    assert "changed" in out.entries[0].error
    assert (tmp_path / "u0.zarr/tables/t/2").read_bytes() == b"edited by the user"


def test_a_file_the_user_added_does_not_matter(bucket, tmp_path):
    fetch(bucket, ["u0"], tmp_path)
    (tmp_path / "u0.zarr/mine").write_text("x")
    out, got = fetch(bucket, ["u0"], tmp_path)
    assert got == []
    assert out.entries[0].status == "complete"
    assert (tmp_path / "u0.zarr/mine").exists()


# B: resume per file, retry with a cap


class Kill(BaseException):
    pass


def test_a_killed_run_keeps_finished_stores(bucket, tmp_path):
    fetch(bucket, ["u1", "u2"], tmp_path)
    bucket.cls.errors["b/u0.zarr/zarr.json"] = [Kill()]
    with pytest.raises(Kill):
        fetch(bucket, ["u0", "u1", "u2"], tmp_path)
    assert listed(tmp_path) == {"u1": "complete", "u2": "complete"}
    _, got = fetch(bucket, ["u0", "u1", "u2"], tmp_path)
    assert {n.split("/")[1] for n in got} == {"u0.zarr"}


def test_a_killed_store_goes_on_per_file(bucket, tmp_path):
    bucket.cls.errors["b/u0.zarr/tables/t/2"] = [Kill()]
    with pytest.raises(Kill):
        fetch(bucket, ["u0"], tmp_path)
    first = [n for n in bucket.cls.fetched if not n.endswith("/t/2")]
    assert first
    assert not (tmp_path / "u0.zarr").exists()
    _, got = fetch(bucket, ["u0"], tmp_path)
    assert not set(got) & set(first)
    assert "b/u0.zarr/tables/t/2" in got
    assert same(bucket, "u0", tmp_path)


@pytest.mark.parametrize("err", [OSError("503 Slow Down"), TimeoutError("read timed out"), ConnectionResetError()])
def test_a_passing_error_is_retried_for_that_file_only(bucket, tmp_path, err):
    bucket.cls.errors["b/u0.zarr/tables/t/1"] = [err, err]
    out, got = fetch(bucket, ["u0"], tmp_path)
    assert out.entries[0].status == "complete"
    assert same(bucket, "u0", tmp_path)
    assert got.count("b/u0.zarr/tables/t/1") == 3
    assert got.count("b/u0.zarr/tables/t/0") == 1


def test_retries_are_capped_and_the_partial_copy_is_kept(bucket, tmp_path):
    bucket.cls.errors["b/u0.zarr/tables/t/1"] = [OSError("503 Slow Down") for _ in range(100)]
    out, got = fetch(bucket, ["u0", "u1"], tmp_path)
    assert [e.status for e in out.entries] == ["failed", "complete"]
    assert "503" in out.entries[0].error
    assert got.count("b/u0.zarr/tables/t/1") == _fetch._TRIES
    bucket.cls.errors.clear()
    _, got = fetch(bucket, ["u0"], tmp_path)
    assert "b/u0.zarr/tables/t/1" in got
    assert "b/u0.zarr/tables/t/0" not in got
    assert same(bucket, "u0", tmp_path)


def test_the_waits_grow(bucket, tmp_path, monkeypatch):
    waits = []
    monkeypatch.setattr("time.sleep", waits.append)
    bucket.cls.errors["b/u0.zarr/tables/t/1"] = [OSError("503 Slow Down") for _ in range(100)]
    fetch(bucket, ["u0"], tmp_path)
    assert len(waits) == _fetch._TRIES - 1
    assert waits == sorted(waits)
    assert waits[0] < waits[-1] <= 60


@pytest.mark.parametrize("err", [PermissionError("Access Denied"), OSError(errno.ENOSPC, "No space left on device")])
def test_an_error_that_will_not_pass_is_not_retried(bucket, tmp_path, err):
    bucket.cls.errors["b/u0.zarr/tables/t/1"] = [err]
    out, got = fetch(bucket, ["u0"], tmp_path)
    assert out.entries[0].status == "failed"
    assert got.count("b/u0.zarr/tables/t/1") == 1


def test_a_half_copy_of_a_store_that_changed_is_not_mixed(bucket, tmp_path):
    bucket.cls.errors["b/u0.zarr/tables/t/2"] = [Kill()]
    with pytest.raises(Kill):
        fetch(bucket, ["u0"], tmp_path)
    for i in range(4):
        bucket.fs.pipe(f"/b/u0.zarr/tables/t/{i}", f"uX-{i}".encode() * 10)  # the same size
    fetch(bucket, ["u0"], tmp_path)
    assert same(bucket, "u0", tmp_path)


def test_an_element_copy_goes_on_per_file(bucket, tmp_path):
    bucket.cls.errors["b/u0.zarr/tables/t/2"] = [Kill()]
    with pytest.raises(Kill):
        remote._localize_to_cache(bucket.urls["u0"], ["tables/t"], tmp_path)
    first = [n for n in bucket.cls.fetched if "/t/" in n and not n.endswith("/t/2")]
    bucket.cls.fetched.clear()
    out = remote._localize_to_cache(bucket.urls["u0"], ["tables/t"], tmp_path)
    assert first
    assert not set(first) & set(bucket.cls.fetched)
    assert len(list((out / "tables/t").iterdir())) == 4


# C: open_sdata(lazy=False) reads the cache


def test_opening_a_store_again_copies_nothing(bucket, tmp_path):
    one = remote._copy_to_cache(bucket.urls["u0"], tmp_path)
    bucket.cls.fetched.clear()
    assert remote._copy_to_cache(bucket.urls["u0"], tmp_path) == one
    assert bucket.cls.fetched == []


def test_a_store_that_changed_at_its_url_is_copied_again_and_not_mixed(bucket, tmp_path):
    one = remote._copy_to_cache(bucket.urls["u0"], tmp_path)
    bucket.fs.pipe("/b/u0.zarr/tables/t/1", b"republished")
    bucket.fs.rm("/b/u0.zarr/tables/t/3")
    assert remote._copy_to_cache(bucket.urls["u0"], tmp_path) == one
    assert (one / "tables/t/1").read_bytes() == b"republished"
    assert not (one / "tables/t/3").exists()


def test_two_urls_with_one_stem_do_not_share_a_copy(bucket, tmp_path):
    bucket.fs.pipe("/other/u0.zarr/zarr.json", b"{}")
    one, two = (remote._copy_to_cache(u, tmp_path) for u in (bucket.urls["u0"], "cnt://other/u0.zarr"))
    assert one != two
    assert (one / "tables/t/0").exists()
    assert not (two / "tables").exists()


def test_open_with_a_uid_uses_the_uid_cache_without_listing(bucket, tmp_path, monkeypatch):
    monkeypatch.setattr("spatialdata.read_zarr", lambda p: p)
    have = cohort._cached_store("u0", bucket.urls["u0"], tmp_path / "stores")
    bucket.cls.fetched.clear(), bucket.cls.listed.clear()
    assert remote.open_sdata(bucket.urls["u0"], lazy=False, uid="u0", cache_dir=tmp_path) == have
    assert bucket.cls.fetched == []
    assert bucket.cls.listed == []


def test_a_killed_cache_copy_goes_on_per_file(bucket, tmp_path):
    bucket.cls.errors["b/u0.zarr/tables/t/2"] = [Kill()]
    with pytest.raises(Kill):
        cohort._cached_store("u0", bucket.urls["u0"], tmp_path)
    first = [n for n in bucket.cls.fetched if not n.endswith("/t/2")]
    bucket.cls.fetched.clear()
    cohort._cached_store("u0", bucket.urls["u0"], tmp_path)
    assert first
    assert not set(first) & set(bucket.cls.fetched)
    assert same(bucket, "u0", tmp_path)


# G: a reader never sees half a manifest


def test_the_manifest_is_replaced_at_once(bucket, tmp_path, monkeypatch):
    fetch(bucket, ["u0"], tmp_path)
    path, replaced, real = tmp_path / "manifest.json", [], os.replace
    old = path.read_text()

    def spy(src, dst):
        assert path.read_text() == old  # the new text is complete beside it, the old file is still whole
        json.loads(Path(src).read_text())
        replaced.append(Path(dst).name)
        real(src, dst)

    monkeypatch.setattr(os, "replace", spy)
    m.Manifest("later", None, []).write(path)
    assert replaced == ["manifest.json"]
    assert m.Manifest.read(path).generated_at == "later"


def test_a_failed_manifest_write_keeps_the_old_one(bucket, tmp_path, monkeypatch):
    fetch(bucket, ["u0"], tmp_path)
    old = (tmp_path / "manifest.json").read_text()

    def full(src, dst):
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(os, "replace", full)
    with pytest.raises(OSError, match="No space"):
        m.Manifest.read(tmp_path / "manifest.json").write(tmp_path / "manifest.json")
    assert (tmp_path / "manifest.json").read_text() == old
    assert [p.name for p in tmp_path.iterdir() if "manifest" in p.name] == ["manifest.json"]


# parallel processes


def test_a_copy_another_process_is_building_is_not_touched(bucket, tmp_path):
    busy = (
        tmp_path
        / f"u0.zarr.part-{_fetch._owned(tmp_path / 'u0.zarr').name.split('.part-')[1].split('-')[0]}-{os.getppid()}-1"
    )
    (busy / "tables").mkdir(parents=True)
    (busy / "tables" / "x").write_text("theirs")
    fetch(bucket, ["u0"], tmp_path)
    assert (busy / "tables" / "x").read_text() == "theirs"
    assert same(bucket, "u0", tmp_path)


def test_a_dead_process_copy_is_taken_over(bucket, tmp_path):
    bucket.cls.errors["b/u0.zarr/tables/t/2"] = [Kill()]
    with pytest.raises(Kill):
        fetch(bucket, ["u0"], tmp_path)
    first = [n for n in bucket.cls.fetched if not n.endswith("/t/2")]
    dead = subprocess.Popen([sys.executable, "-c", ""])
    dead.wait()
    host = _fetch._owned(tmp_path / "u0.zarr").name.split(".part-")[1].split("-")[0]
    left = (tmp_path / "u0.zarr.part").rename(tmp_path / f"u0.zarr.part-{host}-{dead.pid}-1")
    (left / _fetch._MARK).touch()
    os.utime(left / _fetch._MARK, (time.time() - 10_000,) * 2)
    _, got = fetch(bucket, ["u0"], tmp_path)
    assert first
    assert not set(got) & set(first)
    assert same(bucket, "u0", tmp_path)


@pytest.mark.parametrize(("age", "taken"), [(10, False), (10_000, True)])
def test_a_copy_of_another_host_is_taken_over_only_when_it_stopped(bucket, tmp_path, age, taken):
    other = tmp_path / "u0.zarr.part-elsewhere-1-1"
    other.mkdir()
    (other / _fetch._MARK).touch()
    os.utime(other / _fetch._MARK, (time.time() - age,) * 2)
    fetch(bucket, ["u0"], tmp_path)
    assert other.exists() is not taken
    assert same(bucket, "u0", tmp_path)


def _in_process(root, go):
    """Runs in another process: fetch one local store into ``root``."""
    go.wait()
    cohort._cached_store("u0", str(root / "src" / "u0.zarr"), root / "stores")


def test_parallel_processes_end_with_one_whole_store(tmp_path):
    for i in range(50):
        f = tmp_path / "src" / "u0.zarr" / "tables" / str(i)
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(b"x" * (i + 1))
    ctx = mp.get_context("spawn")
    go = ctx.Event()
    jobs = [ctx.Process(target=_in_process, args=(tmp_path, go)) for _ in range(6)]
    [j.start() for j in jobs]
    go.set()
    [j.join(60) for j in jobs]
    assert [j.exitcode for j in jobs] == [0] * 6
    assert _fetch.on_disk(tmp_path / "stores" / "u0.zarr") == _fetch.on_disk(tmp_path / "src" / "u0.zarr")
    assert not [p for p in (tmp_path / "stores").iterdir() if ".part" in p.name]


def test_parallel_threads_share_a_cohort(bucket, tmp_path):
    out = m._fetch_all([(u, bucket.urls[u]) for u in bucket.urls], tmp_path, None, 4)
    assert {e.status for e in out.entries} == {"complete"}
    assert all(same(bucket, u, tmp_path) for u in bucket.urls)


# a repair of a finished store


def test_a_killed_repair_leaves_no_half_file_and_heals(bucket, tmp_path):
    fetch(bucket, ["u0"], tmp_path)
    (tmp_path / "u0.zarr/tables/t/2").unlink()
    bucket.cls.errors["b/u0.zarr/tables/t/2"] = [Kill()]
    with pytest.raises(Kill):
        fetch(bucket, ["u0"], tmp_path)
    assert not (tmp_path / "u0.zarr/tables/t/2").exists()  # a reader never sees "half"
    out, _ = fetch(bucket, ["u0"], tmp_path)
    assert out.entries[0].status == "complete", out.entries[0].error
    assert same(bucket, "u0", tmp_path)
    assert sorted(p.name for p in tmp_path.iterdir()) == [".sddb", "manifest.json", "u0.zarr"]


_REPAIR = """
import os, signal, sys
from pathlib import Path
import fsspec
from fsspec.implementations.local import LocalFileSystem
from sddb import manifest as m
def get_file(self, rpath, lpath, **k):
    Path(lpath).write_bytes(b"half")
    os.kill(os.getpid(), signal.SIGKILL)
LocalFileSystem.get_file = get_file
m._fetch_all([("u0", sys.argv[1])], Path(sys.argv[2]), None, 1)
"""


def test_sigkill_in_the_middle_of_a_repair_heals(tmp_path):
    src, dst = tmp_path / "src.zarr", tmp_path / "out"
    for i in range(4):
        (src / "t").mkdir(parents=True, exist_ok=True)
        (src / "t" / str(i)).write_bytes(b"abc" * (i + 9))
    m._fetch_all([("u0", str(src))], dst, None, 1)
    (dst / "u0.zarr/t/2").unlink()
    run = subprocess.run([sys.executable, "-c", _REPAIR, str(src), str(dst)], check=False)
    assert run.returncode == -signal.SIGKILL
    assert not (dst / "u0.zarr/t/2").exists()
    out = m._fetch_all([("u0", str(src))], dst, None, 1)
    assert out.entries[0].status == "complete", out.entries[0].error
    assert _fetch.on_disk(dst / "u0.zarr") == _fetch.on_disk(src)


# who owns a .part


def _busy(tmp_path, pid, age, host=None):
    host = host or _fetch._owned(tmp_path / "u0.zarr").name.split(".part-")[1].split("-")[0]
    busy = tmp_path / f"u0.zarr.part-{host}-{pid}-1"
    (busy / "tables").mkdir(parents=True)
    (busy / "tables" / "x").write_text("theirs")
    (busy / _fetch._MARK).touch()
    os.utime(busy / _fetch._MARK, (time.time() - age,) * 2)
    return busy


def test_a_live_owner_in_another_pid_namespace_is_left_alone(bucket, tmp_path):
    dead = subprocess.Popen([sys.executable, "-c", ""])
    dead.wait()  # same host, a pid nobody here can see: gone, or in another namespace; its heartbeat is fresh
    busy = _busy(tmp_path, dead.pid, age=5)
    fetch(bucket, ["u0"], tmp_path)
    assert (busy / "tables" / "x").read_text() == "theirs"
    assert same(bucket, "u0", tmp_path)


def test_a_live_owner_that_is_visible_is_left_alone_even_without_heartbeat(bucket, tmp_path):
    busy = _busy(tmp_path, os.getppid(), age=10_000)
    fetch(bucket, ["u0"], tmp_path)
    assert (busy / "tables" / "x").read_text() == "theirs"


@pytest.mark.parametrize("skew", [-5000, 5000])
@pytest.mark.parametrize(("age", "taken"), [(10, False), (10_000, True)])
def test_staleness_uses_the_file_servers_clock(bucket, tmp_path, monkeypatch, skew, age, taken):
    other = _busy(tmp_path, 1, age, host="elsewhere")
    real = time.time
    monkeypatch.setattr("time.time", lambda: real() + skew)  # this host's clock is wrong, the server's is not
    fetch(bucket, ["u0"], tmp_path)
    assert other.exists() is not taken


def test_the_longer_of_two_partial_copies_is_kept(bucket, tmp_path, monkeypatch):
    part = tmp_path / "u0.zarr.part"

    def copy(url, dest):
        _fetch.begin(dest, url, {})
        (dest / "x").write_bytes(b"1" * size)
        if size == 10:  # meanwhile another process left a longer one
            part.mkdir()
            (part / "x").write_bytes(b"1" * 100)
        raise OSError("503")

    monkeypatch.setattr(m, "_copy_store", copy)
    size = 10
    fetch(bucket, ["u0"], tmp_path)
    assert (part / "x").stat().st_size == 100
    shutil.rmtree(part)
    size = 200

    def longer(url, dest):
        _fetch.begin(dest, url, {})
        (dest / "x").write_bytes(b"1" * 200)
        part.mkdir()
        (part / "x").write_bytes(b"1" * 100)
        raise OSError("503")

    monkeypatch.setattr(m, "_copy_store", longer)
    fetch(bucket, ["u0"], tmp_path)
    assert (part / "x").stat().st_size == 200
    assert not list(tmp_path.glob("*.part-*"))
