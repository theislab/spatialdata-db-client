"""Anonymous first. Only if the bucket refuses that, and a Lamin login file exists, the caller's login is used."""

from __future__ import annotations

import importlib.util
import json
import logging
import subprocess
import sys
import types
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from sddb import BucketAccessError, _access, remote

URL = "s3://closed-bucket/.lamindb/abc.zarr"
SECRET = "SECRET-KEY-MATERIAL"


@pytest.fixture
def world(monkeypatch, tmp_path):
    """A bucket that answers an anonymous HEAD as told, and a fake lamindb_setup that counts its uses."""
    w = types.SimpleNamespace(answer=PermissionError("403"), heads=[], calls=[], handle="someone", creds=True)
    w.home = tmp_path / "home"
    w.home.mkdir()
    monkeypatch.setattr(Path, "home", lambda: w.home)
    for name in ("LAMIN_SETTINGS_DIR", "LAMIN_ENV", "LAMIN_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(_access, "_STATE", {})

    def head(url):
        w.heads.append(url)
        if w.answer is not None:
            raise w.answer

    monkeypatch.setattr(_access, "_anonymous_head", head)

    def access_aws(path, access_token=None):
        w.calls.append(path)
        when = datetime.now(UTC) + timedelta(hours=1)
        creds = {"key": "AK", "secret": SECRET, "token": SECRET, "expiry_time": when.isoformat()}
        return {"credentials": creds if w.creds else {}, "accessibility": {"storage_root": "s3://closed-bucket/"}}

    def fake():
        w.imported = True
        pkg, core, hub = (types.ModuleType(f"lamindb_setup{n}") for n in ("", ".core", ".core._hub_core"))
        pkg.settings = types.SimpleNamespace(user=types.SimpleNamespace(handle=w.handle))
        hub.access_aws = access_aws
        pkg.core, core._hub_core = core, hub
        return {"lamindb_setup": pkg, "lamindb_setup.core": core, "lamindb_setup.core._hub_core": hub}

    class Finder:
        @staticmethod
        def find_spec(name, path=None, target=None):
            if name.partition(".")[0] in ("lamindb", "lamindb_setup", "bionty"):
                w.tried.append(name)
                if not w.installed or name.partition(".")[0] != "lamindb_setup":
                    raise ModuleNotFoundError(name)
                for k, v in fake().items():
                    sys.modules[k] = v
                return importlib.util.spec_from_loader(name, Loader())
            return None

    class Loader:
        def create_module(self, spec):
            return sys.modules[spec.name]

        def exec_module(self, module):
            pass

    w.tried, w.installed, w.imported = [], True, False
    for name in [n for n in sys.modules if n.partition(".")[0] in ("lamindb", "lamindb_setup", "bionty")]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.setattr(sys, "meta_path", [Finder, *sys.meta_path])
    yield w
    for name in [n for n in sys.modules if n.partition(".")[0] == "lamindb_setup"]:
        del sys.modules[name]


def login(w):
    (w.home / ".lamin").mkdir(exist_ok=True)
    (w.home / ".lamin" / "current_user.env").write_text("lamin_user_handle=someone\n")


@pytest.mark.parametrize("answer", [None, FileNotFoundError("404"), OSError("503"), TimeoutError()])
def test_a_public_bucket_never_touches_lamin(world, answer, caplog):
    login(world)
    world.answer = answer
    with caplog.at_level(logging.DEBUG):
        assert [remote.storage_options(URL) for _ in range(5)] == [{"anon": True}] * 5
    assert world.tried == []
    assert "lamin" not in caplog.text.lower()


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
    login(world)
    assert "session" in remote.storage_options(URL)


@pytest.mark.parametrize("url", ["/data/x.zarr", "file:///data/x.zarr", "https://host/x.zarr"])
def test_other_urls_have_no_options_and_no_check(world, url):
    assert remote.storage_options(url) == {}
    assert world.heads == []


@pytest.mark.parametrize("key", [None, "an-api-key"])
def test_without_a_login_file_nothing_is_imported_or_written(world, monkeypatch, key):
    if key:
        monkeypatch.setenv("LAMIN_API_KEY", key)
    with pytest.raises(BucketAccessError, match="closed-bucket.*lamin login"):
        remote.storage_options(URL)
    assert world.tried == []
    assert list(world.home.iterdir()) == []


def test_without_lamindb_the_message_says_what_to_install(world):
    login(world)
    world.installed = False
    with pytest.raises(BucketAccessError, match="pip install lamindb"):
        remote.storage_options(URL)


@pytest.mark.parametrize(("handle", "creds"), [("anonymous", True), ("someone", False)])
def test_a_login_without_access_gets_a_message(world, handle, creds):
    login(world)
    world.handle, world.creds = handle, creds
    with pytest.raises(BucketAccessError, match="closed-bucket"):
        remote.storage_options(URL)


def test_the_login_is_used_once_per_bucket(world):
    login(world)
    options = [remote.storage_options(f"s3://closed-bucket/.lamindb/{i}.zarr") for i in range(20)]
    assert len(world.calls) == 1
    assert {id(o["session"]) for o in options} == {id(options[0]["session"])}
    assert set(options[0]) == {"session"}
    assert world.tried
    assert not [n for n in world.tried if n.partition(".")[0] != "lamindb_setup"]


def test_the_credentials_renew_themselves(world):
    import asyncio

    login(world)
    credentials = remote.storage_options(URL)["session"]._credentials
    credentials._expiry_time = datetime.now(UTC) - timedelta(minutes=1)
    frozen = asyncio.run(credentials.get_frozen_credentials())
    assert frozen.secret_key == SECRET
    assert len(world.calls) == 2


def test_the_callers_aws_configuration_is_not_used(world, monkeypatch):
    monkeypatch.setenv("AWS_PROFILE", "someone-elses")
    login(world)
    session = remote.storage_options(URL)["session"]
    assert session.get_config_variable("profile") != "someone-elses"


def test_credentials_are_nowhere_to_be_read(world, tmp_path, caplog):
    login(world)
    with caplog.at_level(logging.DEBUG):
        options = remote.storage_options(URL)
    seen = [repr(options), str(options), caplog.text, repr(_access._STATE)]
    seen += [p.read_text() for p in world.home.rglob("*") if p.is_file()]
    assert not [s for s in seen if SECRET in s or "AK'" in s]


def test_an_error_of_lamin_does_not_carry_credentials(world, monkeypatch):
    login(world)

    def boom(*a, **k):
        raise RuntimeError(f"failed with {SECRET}")

    remote.storage_options(URL)
    monkeypatch.setattr(sys.modules["lamindb_setup.core._hub_core"], "access_aws", boom)
    monkeypatch.setattr(_access, "_STATE", {})
    with pytest.raises(BucketAccessError) as err:
        _access.login_options(URL, "closed-bucket")
    assert SECRET not in str(err.value)
    assert err.value.__cause__ is None
    assert err.value.__suppress_context__


@pytest.mark.parametrize("call", ["open", "open uid", "open elements", "elements", "download", "to_list"])
def test_every_way_in_says_what_is_wrong(world, tmp_path, monkeypatch, call):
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
    with pytest.raises((BucketAccessError, RuntimeError), match="closed-bucket.*lamin login"):
        do()


def test_a_login_changes_nothing_but_the_options(world):
    login(world)
    before = {p: p.read_text() for p in world.home.rglob("*") if p.is_file()}
    remote.storage_options(URL)
    assert {p: p.read_text() for p in world.home.rglob("*") if p.is_file()} == before


_REAL = """
import importlib.util, json, sys
spec = importlib.util.spec_from_file_location("store", sys.argv[1])
store = importlib.util.module_from_spec(spec); sys.modules["store"] = store; spec.loader.exec_module(store)
print(json.dumps(str(store.current_user_settings_file())))
"""
ENVS = [{}, {"LAMIN_ENV": "prod"}, {"LAMIN_ENV": "staging"}, {"LAMIN_ENV": ""}, {"LAMIN_SETTINGS_DIR": "D"}]
ENVS += [{"LAMIN_SETTINGS_DIR": "D", "LAMIN_ENV": "local"}, {"LAMIN_SETTINGS_DIR": ""}]


@pytest.mark.skipif(importlib.util.find_spec("lamindb_setup") is None, reason="compares with lamindb_setup's own rule")
@pytest.mark.parametrize("env", ENVS, ids=str)
def test_the_path_is_the_one_lamindb_setup_uses(tmp_path, monkeypatch, env):
    """Its file is run alone: neither the package nor its import hooks, with a throw-away home folder."""
    spec = importlib.util.find_spec("lamindb_setup")
    code = Path(spec.origin).parent / "core" / "_settings_store.py"
    env = {k: v.replace("D", str(tmp_path / "d")) if k == "LAMIN_SETTINGS_DIR" else v for k, v in env.items()}
    full = {"HOME": str(tmp_path), "PATH": "", **env}
    run = subprocess.run(
        [sys.executable, "-c", _REAL, str(code)], env=full, capture_output=True, text=True, check=True, cwd=tmp_path
    )
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    for name in ("LAMIN_SETTINGS_DIR", "LAMIN_ENV"):
        monkeypatch.delenv(name, raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    assert str(_access.login_file()) == json.loads(
        run.stdout.splitlines()[-1]
    )  # a warning about the folder may precede it


def test_the_path_by_hand(world, monkeypatch, tmp_path):
    """Without lamindb_setup the comparison above is skipped, so the rule is also written down here."""
    assert _access.login_file() == world.home / ".lamin" / "current_user.env"
    monkeypatch.setenv("LAMIN_ENV", "staging")
    assert _access.login_file() == world.home / ".lamin" / "staging--current_user.env"
    monkeypatch.setenv("LAMIN_SETTINGS_DIR", str(tmp_path / "d"))
    assert _access.login_file() == tmp_path / "d" / ".lamin" / "staging--current_user.env"
