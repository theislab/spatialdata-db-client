"""How a bucket is read: anonymously. Users never need a login; a bucket that refuses anonymous reads is a fault."""

from __future__ import annotations

from typing import Any

_STATE: dict[str, dict[str, Any]] = {}  # bucket -> its storage options, for this process


class BucketAccessError(PermissionError):
    """The bucket refused an anonymous read."""

    def __init__(self, bucket: str) -> None:
        super().__init__(
            f"the bucket {bucket!r} refused an anonymous read. This is a server-side problem; please report it at "
            "https://github.com/theislab/spatialdata-db-feedback"
        )


def _anonymous_head(url: str) -> None:
    """Ask for one small object of the store without credentials; PermissionError if the bucket refuses."""
    import s3fs

    path = url.rstrip("/")
    s3fs.S3FileSystem(anon=True).info(path if path.endswith(".json") else f"{path}/zarr.json")


def options(url: str) -> dict[str, Any]:
    """Fsspec options for ``s3://`` url ``url``; one request per bucket and process checks that anonymous reads work.

    Raises
    ------
    BucketAccessError
        If the bucket refuses an anonymous read.
    """
    bucket = url.removeprefix("s3://").partition("/")[0]
    if bucket not in _STATE:
        try:
            _anonymous_head(url)
        except PermissionError:
            raise BucketAccessError(bucket) from None
        except FileNotFoundError:
            pass  # it answered: anonymous requests are allowed
        except Exception:
            return {"anon": True}  # not decided (network): ask again next time
        _STATE[bucket] = {"anon": True}
    return dict(_STATE[bucket])
