"""Copy a store file by file, so that an interrupted copy goes on where it stopped.

A copy is built in ``<name>.part`` beside its destination and renamed when every listed file is there with its size.
While it runs, the folder is called ``<name>.part-<host>-<pid>-<thread>``, so two processes never write into one.
``.sddb/<name>.json`` beside the store records the url, the files and their sizes of a finished copy.
"""

from __future__ import annotations

import errno
import glob
import hashlib
import json
import logging
import math
import os
import re
import shutil
import socket
import tempfile
import threading
import time
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import fsspec

Listing = dict[str, list[Any]]  # relative path -> [size, etag]; either is None when the filesystem does not say

_TRIES = 6  # per round of missing files; a round that fetches something starts the count again
_BATCH = 1000  # files per fsspec call: what a kill loses at most is the files in flight
_HEARTBEAT = 30.0  # seconds between two marks of a running copy
_STALE = 300.0  # an owner that can't be proved dead counts as gone after this long without a mark
_PROC = Path("/proc")
_SOURCE = ".sddb-part.json"
_MARK = ".sddb-alive"


logger = logging.getLogger(__name__)


class LockTimeout(TimeoutError):
    """Another process held a store longer than ``SDDB_LOCK_TIMEOUT``."""


class LargeFetchError(RuntimeError):
    """A fetch above the limit (50 GB unless set) that nobody allowed. ``gb`` and ``stores`` say how large it is."""

    def __init__(self, size: int, stores: int, limit: float) -> None:
        self.gb, self.stores = size / 1e9, stores
        super().__init__(
            f"this would download {self.gb:,.1f} GB ({stores} store{'' if stores == 1 else 's'}), more than the limit of "
            f"{limit:g} GB. The host pays for every download. Fetch only the elements you need (elements=...), or allow "
            f"it with max_fetch_gb={math.ceil(self.gb)} (--max-fetch-gb), or SDDB_MAX_FETCH_GB={math.ceil(self.gb)}"
        )


def _env_number(name: str, default: float) -> float:
    text = os.environ.get(name)
    if not text:
        return default
    try:
        value = float(text)
    except ValueError:
        value = math.nan
    if not value >= 0:
        raise ValueError(f"{name} must be a number of 0 or more, not {text!r}")
    return value


class StoreGoneError(FileNotFoundError):
    """No store at a catalog's ``zarr_url``: the record was re-versioned or retired after that catalog release."""

    def __init__(self, url: str) -> None:
        super().__init__(
            f"no store at {url}: the record was re-versioned or retired after this catalog release. "
            "Load the current catalog with Catalog() and look the record up by its sddb_id."
        )
        self.url = url


def check_size(todo: Iterable[tuple[str, int | None, Callable[[], int] | None]], max_fetch_gb: float | None) -> None:
    """Raise :class:`LargeFetchError` if ``todo`` is larger than ``max_fetch_gb`` (None: the environment's, or 50 GB).

    ``todo`` has, per store, its name, the catalog's size and a function that lists the exact size, or None. It is
    called where the size is unknown, and for all stores when the catalog's sizes exceed the limit (elements).
    """
    limit = _env_number("SDDB_MAX_FETCH_GB", 50.0) if max_fetch_gb is None else float(max_fetch_gb)
    _env_number("SDDB_LOCK_TIMEOUT", math.inf)  # a typo there must not surface in the middle of a fetch
    items = list(todo)
    sizes = [exact() if size is None and exact else size or 0 for _, size, exact in items]
    if sum(sizes) > limit * 1e9:
        sizes = [
            exact() if size is not None and exact else known
            for (_, size, exact), known in zip(items, sizes, strict=True)
        ]
    if sum(sizes) > limit * 1e9:
        raise LargeFetchError(sum(sizes), len(items), limit)


def store_bytes(url: str, options: dict[str, Any], paths: list[str] | None = None) -> int:
    """Bytes of the store at ``url``, or of its elements ``paths``, from listings."""
    from sddb.remote import current_url

    fs, root = fsspec.core.url_to_fs(current_url(url), **options)
    roots = [root] if paths is None else [f"{root.rstrip('/')}/{p}" for p in paths]
    return sum(size or 0 for r in roots for size, _ in listing(fs, r).values())


class StoreChanged(OSError):
    """Files of a finished copy were changed on disk: they are neither overwritten nor deleted."""


def write_atomic(path: Path, text: str) -> None:
    """Write ``text`` beside ``path`` and move it into place, so that a reader sees the old file or the new one."""
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as fh:
            fh.write(text)
        os.chmod(tmp, (path.stat().st_mode & 0o777) if path.exists() else 0o666 & ~_umask())
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


_UMASK = os.umask(0)
os.umask(_UMASK)


def _umask() -> int:
    return _UMASK


def listing(fs: Any, root: str) -> Listing:
    """Every file below ``root`` with its size and etag (one LIST per 1,000 files, nothing is read)."""
    root = root.rstrip("/")
    prefix = fs._strip_protocol(root).rstrip("/") + "/"
    out: Listing = {}
    for path, info in fs.find(root, detail=True).items():
        rel = str(path).removeprefix(prefix)
        if info.get("type") != "directory" and rel and not rel.endswith("/"):
            out[rel] = [info.get("size"), info.get("ETag")]
    return out


def on_disk(store: Path) -> dict[str, int]:
    """Relative path and size of every file in a local store."""
    return {p.relative_to(store).as_posix(): p.stat().st_size for p in store.rglob("*") if p.is_file()}


def _lacking(files: Listing, have: dict[str, int]) -> list[str]:
    return [r for r, (size, _) in files.items() if r not in have or (size is not None and have[r] != size)]


def _passes(err: BaseException) -> bool:
    """Whether trying again can help: a 5xx, a timeout or a lost connection, not a missing file or a full disk."""
    if isinstance(err, (FileNotFoundError, PermissionError, IsADirectoryError, NotADirectoryError)):
        return False
    if isinstance(err, OSError):
        return err.errno not in (errno.ENOSPC, errno.EDQUOT, errno.EROFS, errno.ENAMETOOLONG)
    return type(err).__module__.partition(".")[0] in {"aiohttp", "aiobotocore", "botocore", "asyncio"}


def get_files(fs: Any, root: str, files: Listing, dest: Path) -> None:
    """Fetch the files of ``files`` that ``dest`` lacks, trying passing errors again with growing waits."""
    tries, left = 0, _lacking(files, on_disk(dest))
    while left:
        error: Exception | None = None
        for i in range(0, len(left), _BATCH):
            batch = left[i : i + _BATCH]
            for parent in {(dest / r).parent for r in batch}:
                parent.mkdir(parents=True, exist_ok=True)
            try:
                fs.get([f"{root}/{r}" for r in batch], [str(dest / r) for r in batch])
            except Exception as err:
                if not _passes(err):
                    raise
                error = err
                break
        before, left = len(left), _lacking(files, on_disk(dest))
        if not left:
            return
        tries = tries + 1 if len(left) == before else 1
        if tries >= _TRIES:
            raise OSError(
                f"{len(left)} of {len(files)} files of {root} could not be fetched in {_TRIES} tries ({error or left[0]}); "
                "the files fetched so far are kept"
            ) from error
        time.sleep(min(2.0 ** (tries - 1), 60.0))


def copy_store(zarr_url: str, dest: Path, options: dict[str, Any]) -> None:
    """Fill ``dest`` with the store at ``zarr_url``; files already there from the same listing are kept."""
    from sddb.remote import current_url

    fs, root = fsspec.core.url_to_fs(current_url(zarr_url), **options)
    if not fs.exists(root):
        raise StoreGoneError(zarr_url)
    files = listing(fs, root)
    begin(dest, zarr_url, files)
    get_files(fs, root.rstrip("/"), files, dest)


def begin(dest: Path, url: str, files: Listing) -> None:
    """Keep what ``dest`` holds only if it was copied from the same ``url`` and the same ``files``."""
    source = {"url": url, "files": files}
    if read_json(dest / _SOURCE) != source:
        for p in dest.iterdir() if dest.exists() else []:
            if p.name != _MARK:
                shutil.rmtree(p) if p.is_dir() else p.unlink()
        dest.mkdir(parents=True, exist_ok=True)
        write_atomic(dest / _SOURCE, json.dumps(source))


def read_json(path: Path) -> Any:
    """The parsed file, or None if it is missing or not JSON."""
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


# ---- the .part folder and who owns it


def _host() -> str:
    return re.sub(r"[^A-Za-z0-9.]", "_", socket.gethostname())


def _owned(final: Path) -> Path:
    return final.with_name(f"{final.name}.part-{_host()}-{os.getpid()}-{threading.get_ident()}")


def server_time(folder: Path) -> float:
    """Now, by the clock that stamps the files in ``folder``: this host's clock may be off."""
    fd, probe = tempfile.mkstemp(prefix=".sddb-clock.", dir=folder)
    try:
        return os.fstat(fd).st_mtime
    finally:
        os.close(fd)
        Path(probe).unlink(missing_ok=True)


def _identity(pid: int) -> dict[str, Any]:
    """Who process ``pid`` of this host is: pid alone can be reused, and means nothing in another pid namespace."""
    try:
        boot = (_PROC / "sys/kernel/random/boot_id").read_text().strip()
        namespace = os.readlink(_PROC / "self/ns/pid")
    except OSError:  # no /proc, e.g. macOS
        boot = namespace = None
    return {"host": _host(), "pid": pid, "boot": boot, "ns": namespace, "start": _start_time(pid)}


def _start_time(pid: int) -> str | None:
    """When ``pid`` started, in clock ticks after boot; None if there is no such process or no /proc."""
    try:
        return (_PROC / str(pid) / "stat").read_text().rpartition(")")[2].split()[19]
    except (OSError, IndexError):
        return None


def _alive(owner: Any) -> bool | None:
    """Whether the process that wrote ``owner`` still runs: True or False if that can be proved here, else None."""
    if not isinstance(owner, dict) or not isinstance(owner.get("pid"), int):
        return None
    here = _identity(owner["pid"])
    if owner.get("host") != here["host"] or owner.get("boot") != here["boot"] or owner.get("ns") != here["ns"]:
        return None
    if here["boot"] is not None:
        return here["start"] is not None and here["start"] == owner.get("start")
    try:
        os.kill(owner["pid"], 0)
    except ProcessLookupError:
        return None  # no /proc to tell whether this is the owner's namespace
    except PermissionError:
        pass
    return True


def _abandoned(mark: Path) -> bool:
    """Whether the owner that writes ``mark`` is gone: proved, or (if it can't be) no heartbeat for five minutes."""
    folder = mark.parent
    try:
        alive = _alive(read_json(mark))
        if alive is not None:
            return not alive
        return server_time(folder.parent) - (mark if mark.exists() else folder).stat().st_mtime > _STALE
    except OSError:
        return False  # it went away meanwhile


@contextmanager
def part_folder(final: Path) -> Iterator[Path]:
    """A folder to build ``final`` in, holding what an earlier, interrupted copy left.

    On an error the folder goes back to ``<name>.part`` for the next attempt. On success the caller has moved it.
    """
    final.parent.mkdir(parents=True, exist_ok=True)
    mine, free = _owned(final), final.with_name(f"{final.name}.part")
    pattern = f"{glob.escape(final.name)}.part-*"
    others = [p for p in sorted(final.parent.glob(pattern)) if p != mine and not p.name.endswith(".old")]
    wait = _Wait()
    while not free.exists() and (busy := [p for p in others if p.exists() and not _abandoned(p / _MARK)]):
        wait(f"the copy {busy[0].name}", read_json(busy[0] / _MARK), "building it")  # resume it, never start a second
    old = [p for p in others if _abandoned(p / _MARK)]
    for candidate in (free, *old):
        try:
            os.rename(candidate, mine)  # atomic: only one process gets it
            break
        except OSError:
            continue
    mine.mkdir(exist_ok=True)
    stop = threading.Event()
    beat = threading.Thread(target=_beat, args=(mine / _MARK, stop), daemon=True)
    (mine / _MARK).write_text(json.dumps(_identity(os.getpid())))
    beat.start()
    try:
        yield mine
    except BaseException:
        stop.set()
        beat.join()
        _give_back(mine, free)
        raise
    finally:
        stop.set()
        beat.join()


def _fetched(part: Path) -> int | None:
    """Bytes of the store's files in ``part``; None if there is no file yet."""
    files = {r: n for r, n in on_disk(part).items() if r not in (_MARK, _SOURCE)}
    return sum(files.values()) if files else None


def _give_back(mine: Path, free: Path) -> None:
    """Leave the interrupted copy ``mine`` as ``free``; if another process left one meanwhile, keep the larger."""
    try:
        size = _fetched(mine)
        if size is None:
            shutil.rmtree(mine)  # nothing was fetched: nothing to go on with
        elif not free.exists():
            os.rename(mine, free)
        elif size > (_fetched(free) or 0):
            aside = free.with_name(f"{mine.name}.old")
            os.rename(free, aside)
            os.rename(mine, free)
            shutil.rmtree(aside, ignore_errors=True)
        else:
            shutil.rmtree(mine, ignore_errors=True)
    except OSError:
        shutil.rmtree(mine, ignore_errors=True)  # lost the race for ``free``


def _beat(mark: Path, stop: threading.Event) -> None:
    while not stop.wait(_HEARTBEAT):
        try:
            os.utime(mark)
        except OSError:
            return


# ---- one fetch for several processes


def _lock_path(final: Path) -> Path:
    return final.with_name(f"{final.name}.lock")


class _Wait:
    """Sleeps between looks at someone else's work, longer each time, and gives up after ``SDDB_LOCK_TIMEOUT``."""

    def __init__(self, first: float = 2.0, *, tell: bool = True) -> None:
        self.next, self.start = first, time.monotonic()
        self.tell_at = self.start if tell else math.inf
        self.limit = _env_number("SDDB_LOCK_TIMEOUT", math.inf)

    def __call__(self, thing: str, owner: Any, what: str) -> None:
        owner = owner if isinstance(owner, dict) else {}
        holder, now = f"process {owner.get('pid', '?')} on {owner.get('host', '?')}", time.monotonic()
        if now - self.start > self.limit:
            raise LockTimeout(
                f"{thing} is held by {holder}, which is {what}; waited {self.limit:g} s (SDDB_LOCK_TIMEOUT)"
            )
        if now >= self.tell_at:  # a silent wait looks like a hanging program
            logger.warning(f"waiting for {holder}, which is {what} ({thing})")
            self.tell_at = now + _STALE
        time.sleep(self.next)
        self.next = min(self.next * 1.5, 30.0)


def _take_over(path: Path) -> None:
    """Remove the stale lock ``path``; of several waiters that see it, one does."""
    guard = path.with_name(path.name + ".takeover")
    try:
        os.mkdir(guard)
    except FileExistsError:
        try:
            if server_time(path.parent) - guard.stat().st_mtime > _STALE:
                os.rmdir(guard)  # its maker was killed between the two lines below
        except OSError:
            pass
        return
    try:
        if _abandoned(path / "owner"):  # still: a faster one may have removed it and a new holder made its own
            shutil.rmtree(path, ignore_errors=True)
    finally:
        os.rmdir(guard)


@contextmanager
def lock(
    final: Path, what: str, *, done: Callable[[], bool] = lambda: False, wait: float = 2.0, tell: bool = True
) -> Iterator[None]:
    """Hold ``<name>.lock``, waiting for another holder. A folder, because mkdir is atomic where flock may not work.

    Waits without limit unless ``SDDB_LOCK_TIMEOUT`` (seconds) is set; then raises TimeoutError naming the holder.
    """
    path = _lock_path(final)
    path.parent.mkdir(parents=True, exist_ok=True)
    waiting = _Wait(wait, tell=tell)
    while True:
        try:
            os.mkdir(path)
            break
        except FileExistsError:
            pass
        if _abandoned(path / "owner"):
            _take_over(path)
            if not path.exists():
                continue
        waiting(str(path), read_json(path / "owner"), what)
        if done():  # the holder finished it: N waiters need not queue for a lock to find that out
            yield
            return
    mark, stop = path / "owner", threading.Event()
    beat = threading.Thread(target=_beat, args=(mark, stop), daemon=True)
    try:
        mark.write_text(json.dumps(_identity(os.getpid())))
        beat.start()
        yield
    finally:
        stop.set()
        if beat.ident is not None:
            beat.join()
        shutil.rmtree(path, ignore_errors=True)


def install(part: Path, final: Path, url: str, *, replace: bool = True) -> dict[str, int]:
    """Record the finished copy ``part`` and move it to ``final``; what is there is replaced or, if not ``replace``, kept."""
    source = read_json(part / _SOURCE) or {}
    for name in (_SOURCE, _MARK):
        (part / name).unlink(missing_ok=True)
    have = on_disk(part)
    etags = source.get("files", {})
    if replace and final.exists():
        aside = final.with_name(f"{part.name}.old")
        os.rename(final, aside)
        os.rename(part, final)
        _record(final, url, have, etags)
        shutil.rmtree(aside, ignore_errors=True)
    else:
        try:
            os.rename(part, final)
        except OSError:
            if not final.is_dir():
                raise
            shutil.rmtree(part, ignore_errors=True)  # another process was faster with the same store
        else:
            _record(final, url, have, etags)
    return have


def install_unrecorded(part: Path, final: Path) -> None:
    """Move the finished copy ``part`` to ``final``, replacing what is there, without recording it as complete."""
    for name in (_SOURCE, _MARK):
        (part / name).unlink(missing_ok=True)
    aside = final.with_name(f"{part.name}.old")
    if final.exists():
        os.rename(final, aside)
    os.rename(part, final)
    shutil.rmtree(aside, ignore_errors=True)


# ---- the record of a finished copy


def _record_path(final: Path) -> Path:
    return final.parent / ".sddb" / f"{final.name}.json"


def record(final: Path) -> dict[str, Any] | None:
    """``{"url", "files"}`` of the finished copy at ``final``, or None if nothing is recorded or the store is gone."""
    from sddb.remote import current_url

    doc = read_json(_record_path(final))
    if not (isinstance(doc, dict) and isinstance(doc.get("files"), dict) and final.is_dir()):
        return None
    doc["url"] = current_url(doc.get("url"))  # a copy made before a bucket move is the same store
    return doc


def _record(final: Path, url: str, have: dict[str, int], etags: Listing) -> None:
    path = _record_path(final)
    path.parent.mkdir(exist_ok=True)
    files = {r: [size, (etags.get(r) or [None, None])[1]] for r, size in have.items()}
    write_atomic(path, json.dumps({"url": url, "files": files}))


def complete(final: Path, url: str) -> bool:
    """Whether the record of ``final`` is of ``url`` and every file it lists is on disk with its size."""
    known = record(final)
    return known is not None and known["url"] == url and not _lacking(known["files"], on_disk(final))


def forget(final: Path) -> None:
    """Drop the record of ``final``."""
    _record_path(final).unlink(missing_ok=True)


def digest(files: dict[str, int]) -> tuple[int, str]:
    """(total bytes, sha256 over sorted relative paths + sizes)."""
    h = hashlib.sha256()
    for rel in sorted(files, key=lambda r: r.split("/")):
        h.update(f"{rel}:{files[rel]}\n".encode())
    return sum(files.values()), h.hexdigest()


def repair(
    url: str, final: Path, expected: str | None, options: Callable[[str], dict[str, Any]]
) -> dict[str, int] | None:
    """The files of the copy of ``url`` at ``final``, after fetching the ones it lacks. Never overwrites or deletes.

    Complete is what the record lists; without a record, what has the digest ``expected`` (the manifest of an older
    client); without either, what the store's own listing says. None if ``final`` is a copy of another url.

    Raises
    ------
    StoreChanged
        If a file has another size than the one that was fetched.
    """
    known = record(final)
    have = on_disk(final)
    if known is None and expected is not None and digest(have)[1] == expected:
        _record(final, url, have, {})
        return have
    if known is not None and known["url"] != url:
        return None
    fs = root = None
    if known is None:
        fs, root = fsspec.core.url_to_fs(url, **options(url))
        known = {"url": url, "files": listing(fs, root)}
        if not known["files"]:
            raise FileNotFoundError(url)
    files: Listing = known["files"]
    changed = [r for r, (size, _) in files.items() if r in have and size is not None and have[r] != size]
    if changed:
        raise StoreChanged(
            f"{len(changed)} files in {final} changed since they were fetched (e.g. {changed[0]}); nothing was touched. "
            "Move the store away or use another folder to fetch it again"
        )
    lacking = [r for r in files if r not in have]
    if lacking:
        if fs is None:
            fs, root = fsspec.core.url_to_fs(url, **options(url))
        missing: Listing = {r: files[r] for r in lacking}
        with part_folder(final) as part:  # never into the store itself: a kill would leave half a file there
            begin(part, url, missing)
            get_files(fs, str(root).rstrip("/"), missing, part)
            for r in lacking:
                (final / r).parent.mkdir(parents=True, exist_ok=True)
                os.replace(part / r, final / r)
            shutil.rmtree(part, ignore_errors=True)
    mine = {r: (final / r).stat().st_size for r in files}
    if lacking or record(final) is None:
        _record(final, url, mine, files)
    return mine
