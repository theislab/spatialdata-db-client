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
    if not Path("/proc/self/ns/pid").exists():  # nothing proves the death here: as if five minutes had passed
        for mark in (_fetch._lock_path(dst / "u0.zarr") / "owner", *dst.glob("u0.zarr.part-*/" + _fetch._MARK)):
            os.utime(mark, (time.time() - 10_000,) * 2)
    out = m._fetch_all([("u0", str(src))], dst, None, 1)
    assert out.entries[0].status == "complete", out.entries[0].error
    assert _fetch.on_disk(dst / "u0.zarr") == _fetch.on_disk(src)


# who owns a .part


def _busy(tmp_path, owner, age):
    busy = tmp_path / f"u0.zarr.part-{owner.get('host')}-{owner.get('pid')}-1"
    (busy / "tables").mkdir(parents=True)
    (busy / "tables" / "x").write_text("theirs")
    (busy / _fetch._MARK).write_text(json.dumps(owner))
    os.utime(busy / _fetch._MARK, (time.time() - age,) * 2)
    return busy


@pytest.fixture
def proc(tmp_path_factory, monkeypatch):
    """A /proc where boot id, pid namespace and the processes are what the test says."""
    root = tmp_path_factory.mktemp("proc")
    (root / "sys/kernel/random").mkdir(parents=True)
    (root / "sys/kernel/random/boot_id").write_text("boot-1\n")
    (root / "self/ns").mkdir(parents=True)
    (root / "self/ns/pid").symlink_to("pid:[1]")

    def start(pid, when):
        (root / str(pid)).mkdir(exist_ok=True)
        (root / str(pid) / "stat").write_text(f"{pid} (a) b) S " + " ".join(["0"] * 18) + f" {when} 0 0\n")

    start(os.getpid(), 100)
    monkeypatch.setattr(_fetch, "_PROC", root)
    return SimpleNamespace(start=start, me=lambda **k: {**_fetch._identity(4711), "start": "50", **k})


CASES = {  # owner's differences, processes of this host {pid: start}, heartbeat age, taken over?
    "gone": ({}, {}, 5, True),
    "pid reused": ({}, {4711: 99}, 5, True),
    "alive": ({}, {4711: 50}, 5, False),
    "alive but suspended": ({}, {4711: 50}, 10_000, False),
    "another namespace, fresh": ({"ns": "pid:[2]"}, {}, 5, False),
    "another namespace, stale": ({"ns": "pid:[2]"}, {}, 301, True),
    "rebooted, fresh": ({"boot": "boot-0"}, {4711: 50}, 5, False),
    "rebooted, stale": ({"boot": "boot-0"}, {4711: 50}, 301, True),
    "another host, fresh": ({"host": "elsewhere"}, {4711: 50}, 299, False),
    "another host, stale": ({"host": "elsewhere"}, {4711: 50}, 301, True),
}


@pytest.mark.parametrize("skew", [0, -5000, 5000])
@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("what", ["part", "lock"])
def test_only_an_owner_that_is_gone_is_taken_over(bucket, tmp_path, monkeypatch, proc, what, case, skew):
    diff, running, age, taken = CASES[case]
    for pid, when in running.items():
        proc.start(pid, when)
    clock, real = [0.0], time.time
    monkeypatch.setattr("time.monotonic", lambda: clock[0])
    monkeypatch.setattr("time.sleep", lambda s: clock.__setitem__(0, clock[0] + s))
    monkeypatch.setenv("SDDB_LOCK_TIMEOUT", "60")
    final, owner = tmp_path / "u0.zarr", proc.me(**diff)
    theirs = _busy(tmp_path, owner, age) if what == "part" else _foreign_lock(final, age, owner)
    monkeypatch.setattr("time.time", lambda: real() + skew)  # this host's clock is wrong, the file server's is not
    out, got = fetch(bucket, ["u0"], tmp_path)
    if taken:
        assert same(bucket, "u0", tmp_path)
        assert not theirs.exists()
    else:  # no second copy, theirs is untouched, and the message names the holder
        assert got == []
        assert theirs.exists()
        assert out.entries[0].status == "failed"
        assert f"process 4711 on {owner['host']}" in out.entries[0].error


def test_a_copy_whose_owner_stops_is_resumed_not_restarted(bucket, tmp_path, monkeypatch, proc):
    bucket.cls.errors["b/u0.zarr/tables/t/2"] = [Kill()]
    with pytest.raises(Kill):
        fetch(bucket, ["u0"], tmp_path)
    first = [n for n in bucket.cls.fetched if not n.endswith("/t/2")]
    left = (tmp_path / "u0.zarr.part").rename(tmp_path / "u0.zarr.part-elsewhere-1-1")
    (left / _fetch._MARK).write_text(json.dumps(proc.me(host="elsewhere")))
    waits = []

    def sleep(s):
        waits.append(s)
        if len(waits) == 4:  # its heartbeat has become old
            os.utime(left / _fetch._MARK, (time.time() - 301,) * 2)

    monkeypatch.setattr("time.sleep", sleep)
    _, got = fetch(bucket, ["u0"], tmp_path)
    assert len(waits) == 4
    assert not set(got) & set(first)
    assert same(bucket, "u0", tmp_path)


_REQUEUE = """
import os, signal, sys
from pathlib import Path
from fsspec.implementations.local import LocalFileSystem
from sddb import cohort, manifest as m
log, kill, real = Path(sys.argv[3]), int(sys.argv[4]), LocalFileSystem.get_file
def get_file(self, rpath, lpath, **k):
    n = len(log.read_text().split()) if log.exists() else 0
    if n == kill:
        Path(lpath).write_bytes(b"h")
        os.kill(os.getpid(), signal.SIGKILL)
    with open(log, "a") as f:
        f.write(Path(rpath).name + "\\n")
    return real(self, rpath, lpath, **k)
LocalFileSystem.get_file = get_file
if sys.argv[5] == "cache":
    cohort._cached_store("u0", sys.argv[1], Path(sys.argv[2]))
else:
    assert m._fetch_all([("u0", sys.argv[1])], Path(sys.argv[2]), None, 1).entries[0].status == "complete"
"""


@pytest.mark.skipif(not Path("/proc/self/ns/pid").exists(), reason="the proof that a process is gone needs /proc")
@pytest.mark.parametrize("what", ["cache", "download"])
def test_a_requeued_job_goes_on_at_once_and_fetches_every_file_once(tmp_path, what):
    src, dst, log = tmp_path / "src.zarr", tmp_path / "out", tmp_path / "log"
    for i in range(20):
        (src / "t").mkdir(parents=True, exist_ok=True)
        (src / "t" / str(i)).write_bytes(b"abc" * (i + 9))
    args = [sys.executable, "-c", _REQUEUE, str(src), str(dst), str(log)]
    for kill in (5, 12):  # killed twice, each time started again at once
        assert subprocess.run([*args, str(kill), what], check=False).returncode == -signal.SIGKILL
    begin = time.monotonic()
    subprocess.run([*args, "-1", what], check=True, timeout=60)
    assert time.monotonic() - begin < 30
    assert sorted(log.read_text().split()) == sorted(str(i) for i in range(20))
    assert _fetch.on_disk(dst / "u0.zarr") == _fetch.on_disk(src)
    assert not [p.name for p in dst.iterdir() if ".part" in p.name or ".lock" in p.name]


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


# D: N processes fetch a store once

_WORKER = """
import sys, time
from pathlib import Path
from sddb import cohort, manifest as m, remote
root, what = Path(sys.argv[1]), sys.argv[2]
real = m._copy_store
def slow(url, dest):
    with open(root / "log", "a") as f:
        f.write("1")
    time.sleep(1.0)
    real(url, dest)
m._copy_store = slow
src = str(root / "src" / "u0.zarr")
if what == "cache":
    cohort._cached_store("u0", src, root / "out")
elif what == "url":
    remote._copy_to_cache(src, root / "out")
elif what == "download":
    assert m._fetch_all([("u0", src)], root / "out", None, 1).entries[0].status == "complete"
else:  # one store per process, one manifest
    assert m._fetch_all([(what, src)], root / "out", None, 1).entries[0].status == "complete"
"""


def _source(tmp_path):
    for i in range(5):
        f = tmp_path / "src" / "u0.zarr" / "tables" / str(i)
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(b"x" * (i + 1))


def _run(tmp_path, args):
    jobs = [subprocess.Popen([sys.executable, "-c", _WORKER, str(tmp_path), a], stderr=subprocess.PIPE) for a in args]
    for j in jobs:
        _, err = j.communicate(timeout=120)
        assert j.returncode == 0, err.decode()
    return (tmp_path / "log").read_text()


@pytest.mark.parametrize("what", ["cache", "url", "download"])
def test_eight_processes_fetch_a_store_once(tmp_path, what):
    _source(tmp_path)
    assert _run(tmp_path, [what] * 8) == "1"
    assert _fetch.on_disk(tmp_path / "out" / "u0.zarr") == _fetch.on_disk(tmp_path / "src" / "u0.zarr")
    assert not [p.name for p in (tmp_path / "out").iterdir() if ".lock" in p.name or ".part" in p.name]


def test_eight_processes_lose_no_manifest_entry(tmp_path):
    _source(tmp_path)
    _run(tmp_path, [f"s{i}" for i in range(8)])
    assert listed(tmp_path / "out") == {f"s{i}": "complete" for i in range(8)}


def _foreign_lock(final, age, owner=None):
    path = _fetch._lock_path(final)
    path.mkdir(parents=True)
    (path / "owner").write_text(json.dumps(owner or {"host": "elsewhere", "pid": 4711}))
    os.utime(path / "owner", (time.time() - age,) * 2)
    return path


def test_a_stale_lock_is_taken_over(bucket, tmp_path):
    path = _foreign_lock(tmp_path / "u0.zarr", age=10_000)
    fetch(bucket, ["u0"], tmp_path)
    assert same(bucket, "u0", tmp_path)
    assert not path.exists()


def test_a_waiter_goes_on_when_the_holder_is_done(bucket, tmp_path, monkeypatch):
    path, waits = _foreign_lock(tmp_path / "u0.zarr", age=5), []

    def sleep(s):
        waits.append(s)
        if len(waits) == 3:
            shutil.rmtree(path)

    monkeypatch.setattr("time.sleep", sleep)
    fetch(bucket, ["u0"], tmp_path)
    assert waits == [2.0, 3.0, 4.5]
    assert same(bucket, "u0", tmp_path)


def test_an_error_releases_the_lock(bucket, tmp_path):
    bucket.cls.errors["b/u0.zarr/zarr.json"] = [Kill()]
    with pytest.raises(Kill):
        fetch(bucket, ["u0"], tmp_path)
    assert not _fetch._lock_path(tmp_path / "u0.zarr").exists()


def test_an_orphaned_takeover_does_not_block(bucket, tmp_path):
    path = _foreign_lock(tmp_path / "u0.zarr", age=10_000)
    guard = path.with_name(path.name + ".takeover")
    guard.mkdir()
    os.utime(guard, (time.time() - 10_000,) * 2)
    fetch(bucket, ["u0"], tmp_path)
    assert same(bucket, "u0", tmp_path)


def test_a_complete_store_takes_no_lock(bucket, tmp_path, monkeypatch):
    cohort._cached_store("u0", bucket.urls["u0"], tmp_path)
    monkeypatch.setattr(_fetch, "lock", lambda *a, **k: pytest.fail("a present store needs no lock"))
    cohort._cached_store("u0", bucket.urls["u0"], tmp_path)


def test_an_unchanged_store_by_url_takes_no_lock(bucket, tmp_path, monkeypatch):
    remote._copy_to_cache(bucket.urls["u0"], tmp_path)
    monkeypatch.setattr(_fetch, "lock", lambda *a, **k: pytest.fail("nothing is fetched, so no lock is needed"))
    remote._copy_to_cache(bucket.urls["u0"], tmp_path)


def test_complete_means_every_file_with_its_size(bucket, tmp_path):
    fetch(bucket, ["u0"], tmp_path)
    final = tmp_path / "u0.zarr"
    assert _fetch.complete(final, bucket.urls["u0"])
    assert not _fetch.complete(final, bucket.urls["u1"])
    (final / "tables/t/2").write_bytes(b"x")
    assert not _fetch.complete(final, bucket.urls["u0"])
