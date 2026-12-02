"""How a bucket is read: anonymously if it allows that, else with the Lamin login the caller already has.

Nothing here logs in, stores or prints a credential. lamindb_setup is imported only after the bucket refused an anonymous
request and only if its login file exists; importing it runs the entry points that installed packages register under
``lamindb_setup.on_import``, and it may rewrite its own files in ``~/.lamin`` when it renews an expired token.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

_STATE: dict[str, dict[str, Any]] = {}  # bucket -> its storage options, for this process


class BucketAccessError(PermissionError):
    """The bucket refuses anonymous reads and there is no login that may read it."""

    def __init__(self, bucket: str, why: str) -> None:
        super().__init__(
            f"the bucket {bucket!r} does not allow anonymous downloads, and {why}. To use your own LaminHub account: "
            "pip install lamindb, then run `lamin login`"
        )


def login_file() -> Path:
    """Where lamindb_setup keeps the current login: the rule of its ``core/_settings_store.py``, without importing it."""
    base = os.environ.get("LAMIN_SETTINGS_DIR")
    folder = Path.home() / ".lamin" if base is None else Path(f"{base}/.lamin")
    env = os.environ.get("LAMIN_ENV", "prod")
    return folder / f"{'' if env == 'prod' else f'{env}--'}current_user.env"


def _anonymous_head(url: str) -> None:
    """Ask for one small object of the store without credentials; PermissionError if the bucket refuses."""
    import s3fs

    path = url.rstrip("/")
    s3fs.S3FileSystem(anon=True).info(path if path.endswith(".json") else f"{path}/zarr.json")


def options(url: str) -> dict[str, Any]:
    """Fsspec options for ``s3://`` url ``url``; one request per bucket and process decides them."""
    bucket = url.removeprefix("s3://").partition("/")[0]
    if bucket not in _STATE:
        try:
            _anonymous_head(url)
        except PermissionError:
            _STATE[bucket] = login_options(url, bucket)
        except FileNotFoundError:
            _STATE[bucket] = {"anon": True}  # it answered: anonymous requests are allowed
        except Exception:
            return {"anon": True}
        else:
            _STATE[bucket] = {"anon": True}
    return dict(_STATE[bucket])


def login_options(url: str, bucket: str) -> dict[str, Any]:
    """Options with a session of the caller's Lamin login, which renews its credentials by itself."""
    if not login_file().is_file():  # a LAMIN_API_KEY alone is not used: lamindb_setup would log in and store it
        raise BucketAccessError(bucket, "you are not logged in to LaminHub on this machine")
    try:
        from lamindb_setup import settings
        from lamindb_setup.core._hub_core import access_aws
    except ImportError:
        raise BucketAccessError(bucket, "lamindb is not installed") from None
    root = url.rstrip("/") + "/"

    def fetch() -> dict[str, Any] | None:
        try:
            found = access_aws(root)["credentials"]
            return {
                "access_key": found["key"],
                "secret_key": found["secret"],
                "token": found["token"],
                "expiry_time": found["expiry_time"],
            }
        except Exception as err:
            raise BucketAccessError(bucket, f"LaminHub gave no access to it ({type(err).__name__})") from None

    if settings.user.handle == "anonymous":
        raise BucketAccessError(bucket, "you are not logged in to LaminHub on this machine")
    return {"session": _session(fetch)}


def _session(fetch: Any) -> Any:
    """An AWS session with ``fetch``'s credentials only: no profile, file or environment variable of the caller."""
    from aiobotocore.credentials import AioRefreshableCredentials
    from aiobotocore.session import AioSession

    async def refresh() -> dict[str, Any]:
        import asyncio

        return await asyncio.to_thread(fetch)

    session = AioSession(profile="sddb_empty_profile")
    session.full_config["profiles"]["sddb_empty_profile"] = {}
    session._credentials = AioRefreshableCredentials.create_from_metadata(
        fetch(), refresh_using=refresh, method="lamin-hub"
    )
    return session
