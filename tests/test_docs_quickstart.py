import inspect
import re
from pathlib import Path

import pytest

from sddb import Catalog

_ROOT = Path(__file__).parent.parent
# The release the install instructions pin. To bump: replace the old tag in README.md and docs/*.md, then change this line.
ALPHA_TAG = "v0.3.2"
# The tutorial notebooks keep the release they were run with (docs/tutorials/index.md says which).
TUTORIAL_TAG = "v0.1.5"
# The primer environments keep the release their lockfile (primers/uv.lock) and tests were made with (.github/RELEASING.md).
PRIMER_TAG = "v0.1.5"
_PRIMER_ENVS = ("primers/pyproject.toml", "primers/env/pixi.toml", "docs/primers/atera/pixi.toml")


def test_quickstart_api_exists():
    cat = Catalog.from_file(_ROOT / "docs" / "_data" / "catalog_sample.parquet")
    hits = cat.query(technology="Visium")
    assert len(hits) >= 1
    assert hasattr(hits, "summary")
    assert min(hits, key=lambda ds: ds.size_bytes) is not None
    assert "dest" in inspect.signature(type(hits[0]).to_sdata).parameters
    index = (_ROOT / "docs" / "index.md").read_text()
    assert ".to_sdata()" in index
    assert "min(hits, key=lambda ds: ds.size_bytes)" in index
    assert f'pip install "spatialdata-db @ git+https://github.com/theislab/spatialdata-db-client@{ALPHA_TAG}"' in index


def test_install_pins_use_one_tag():
    files = [_ROOT / "README.md", *(_ROOT / "docs").rglob("*.md")]
    files = [f for f in files if "_build" not in f.parts and "superpowers" not in f.parts]
    tags = {
        (f.relative_to(_ROOT).as_posix(), tag)
        for f in files
        for tag in re.findall(r"spatialdata-db-client@(v[\d.]+\d)|alpha release, (v[\d.]+\d)", f.read_text())
    }
    found = {(path, a or b) for path, (a, b) in tags}
    assert found, "no pinned install line found"
    assert {t for _, t in found} == {ALPHA_TAG}, sorted(p for p in found if p[1] != ALPHA_TAG)


def test_tutorials_name_the_release_they_ran_with():
    notebooks = sorted((_ROOT / "docs" / "tutorials").glob("*.ipynb"))
    tags = {t for nb in notebooks for t in re.findall(r"spatialdata-db-client@(v[\d.]+\d)", nb.read_text())}
    assert tags <= {TUTORIAL_TAG}, tags
    assert f"client {TUTORIAL_TAG}" in (_ROOT / "docs" / "tutorials" / "index.md").read_text()


def test_citation_cff_is_valid():
    yaml = pytest.importorskip("yaml")
    cff = yaml.safe_load((_ROOT / "CITATION.cff").read_text())
    assert cff["cff-version"] == "1.2.0"
    assert cff["type"] == "software"
    assert cff["title"] == "spatialdata-db"
    assert cff["authors"][0]["name"] == "Theis Lab"
    assert cff["license"] == "BSD-3-Clause"


def test_primer_envs_pin_one_tag():
    tags = {
        (path, tag)
        for path in _PRIMER_ENVS
        for tag in re.findall(r'spatialdata-db-client(?:\.git)?(?:@|", tag = ")(v[\d.]+\d)', (_ROOT / path).read_text())
    }
    assert {p for p, _ in tags} == set(_PRIMER_ENVS), tags
    assert {t for _, t in tags} == {PRIMER_TAG}, tags
