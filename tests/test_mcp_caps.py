import pandas as pd

from sddb import manifest
from sddb.cohort import SpatialDataCohort
from sddb.mcp import tools


def test_capped_marks_truncation():
    rows = [{"uid": str(i)} for i in range(tools.MAX_ROWS + 5)]
    out = tools._capped(rows)
    assert len(out) == tools.MAX_ROWS + 1
    assert "truncated" in out[-1]["note"]
    assert tools._capped(rows[:3]) == rows[:3]


def test_plan_sizes_lists_only_unknown_sizes(monkeypatch):
    listed = []

    class _FS:
        def du(self, root):
            listed.append(root)
            return 7

    monkeypatch.setattr(manifest.fsspec.core, "url_to_fs", lambda url, **k: (_FS(), url))
    coh = SpatialDataCohort(
        pd.DataFrame({"uid": ["a", "b"], "zarr_url": ["s3://x/a", "s3://x/b"], "size_bytes": [100, None]})
    )
    assert manifest.plan_sizes(coh) == [("a", 100), ("b", 7)]
    assert listed == ["s3://x/b"]
