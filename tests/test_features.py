from __future__ import annotations

import json

import pandas as pd
import pytest
from tests._fixtures import (
    write_fixture_catalog,
    write_fixture_feature_index,
    write_fixture_feature_index_v4,
    write_fixture_gene_index,
)

from sddb import Catalog, features
from sddb.mcp import tools


LAYOUT = "v3"
_REAL_SPLIT_LAYOUT = features._split_layout  # before the layout fixture patches it


@pytest.fixture(params=["v3", "v4"], autouse=True)
def layout(request, monkeypatch):
    """Every test runs on the schema-3 single file and on the schema-4 dict + shards (same rows).

    The fixture catalog is legacy (it lacks schema-3 columns), so v4 is selected by patching the layout check.
    """
    global LAYOUT
    LAYOUT = request.param
    if LAYOUT == "v4":
        monkeypatch.setattr(features, "_split_layout", lambda cat: True)
    return request.param


def _cat(tmp_path):
    cat_p = write_fixture_catalog(tmp_path / "catalog.parquet")
    write_fixture_gene_index(tmp_path / "gene_index.parquet")
    if LAYOUT == "v3":
        write_fixture_feature_index(tmp_path / "feature_index.parquet")
    else:
        write_fixture_feature_index_v4(tmp_path)
    return Catalog(cat_p.as_uri(), cache_dir=tmp_path / "cache")


def test_resolve_protein_target(tmp_path):
    hits = _cat(tmp_path).features.resolve("anti-epcam")
    assert list(hits["feature_type"]) == ["protein"]
    assert hits.iloc[0]["uids"] == ["uid0003"]
    by_ref = _cat(tmp_path).features.resolve("P16422", feature_type="protein")
    assert list(by_ref["raw_label"]) == ["anti-EpCAM"]


def test_resolve_metabolite_by_hmdb_and_name(tmp_path):
    f = _cat(tmp_path).features
    assert list(f.resolve("HMDB0000122")["raw_label"]) == ["Glucose"]
    assert list(f.resolve("glucose", feature_type="metabolite")["modality"]) == ["msi"]
    assert f.resolve("glucose", feature_type="gene").empty


def test_by_gene_cross_modal(tmp_path):
    cat = _cat(tmp_path)
    assert sorted(d.uid for d in cat.features.by_gene("EPCAM")) == ["uid0001", "uid0002", "uid0003", "uid0005"]
    assert sorted(d.uid for d in cat.features.by_gene("ENSG00000119888")) == [
        "uid0001",
        "uid0002",
        "uid0003",
        "uid0005",
    ]
    assert len(cat.features.by_gene("NOPE")) == 0
    assert [d.uid for d in cat.features.by_gene("KRT8")] == ["uid0001"]


def test_where_measured_and_ranked(tmp_path):
    f = _cat(tmp_path).features
    assert sorted(d.uid for d in f.where_measured("EPCAM", feature_type="gene")) == ["uid0001", "uid0002"]
    assert [d.uid for d in f.where_measured(["EPCAM", "KRT8"], mode="all")] == ["uid0001"]
    assert sorted(d.uid for d in f.where_measured(["Glucose", "KRT8"], mode="any")) == ["uid0001", "uid0004"]
    assert [d.uid for d in f.where_measured("EPCAM", modality="atac")] == ["uid0005"]
    assert list(f.ranked("EPCAM", feature_type="gene")["uid"]) == ["uid0001", "uid0002"]
    with pytest.raises(ValueError, match="mode"):
        f.where_measured("EPCAM", mode="xor")


def test_gene_index_backcompat_view(tmp_path):
    cat = _cat(tmp_path)
    assert sorted(d.uid for d in cat.genes.datasets_with("epcam")) == ["uid0001", "uid0002", "uid0005"]
    assert cat.genes.resolve("KRT8") == {"KRT8": {"uid0001"}}


def test_features_tool_typed_hits(tmp_path):
    _cat(tmp_path)
    url = (tmp_path / "catalog.parquet").as_uri()
    rows = tools.features_tool(["Glucose"], modality="msi", catalog_url=url)
    assert [r["uid"] for r in rows] == ["uid0004"]
    assert rows[0]["features"] == [{"raw_label": "Glucose", "feature_type": "metabolite", "modality": "msi"}]
    prot = tools.features_tool("anti-EpCAM", feature_type="protein", catalog_url=url)
    assert prot[0]["features"][0]["feature_type"] == "protein"


def test_resolve_facet_tolerates_list_valued_facet(tmp_path):
    cat = _cat(tmp_path)
    df = cat.to_df()
    df["modalities"] = [["rna", "protein"], ["rna"], None, ["msi"], ["rna"]]
    cat._df = df
    assert {d.uid for d in cat.query(modalities="Protein")} == {"uid0001"}  # alias over list cells
    with pytest.raises(ValueError, match="did you mean 'rna'"):
        cat.query(modalities="rnaa")


def test_group_counts_explodes_list_column():
    from sddb.cohort import group_counts

    df = pd.DataFrame({"modalities": [["rna", "protein"], ["rna"], None, []]})
    out = dict(zip(group_counts(df, "modalities")["modalities"], group_counts(df, "modalities")["n"], strict=True))
    assert out == {"rna": 2, "protein": 1, "unknown": 2}


def test_resolve_tolerates_null_list_cells(tmp_path):
    from tests._fixtures import make_fixture_feature_index

    cat_p = write_fixture_catalog(tmp_path / "catalog.parquet")
    df = make_fixture_feature_index()
    df["gene_xref"] = df["gene_xref"].astype(object)
    df.at[5, "gene_xref"] = None
    df.at[5, "ref_ids"] = None
    df.at[5, "ref_id_types"] = None
    if LAYOUT == "v3":
        df.to_parquet(tmp_path / "feature_index.parquet")
    else:
        write_fixture_feature_index_v4(tmp_path, df)
    cat = Catalog(cat_p.as_uri(), cache_dir=tmp_path / "cache")
    hit = cat.features.resolve("glucose")
    assert hit.iloc[0]["gene_xref"] == []
    assert hit.iloc[0]["ref_ids"] == []
    assert hit.iloc[0]["uids"] == ["uid0004"]


def test_v4_reads_only_overlapping_shards(tmp_path):
    if LAYOUT == "v3":
        pytest.skip("schema-4 layout only")
    cat = _cat(tmp_path)
    man = json.loads((tmp_path / "feature_index_v4_manifest.json").read_text())
    dict_df = pd.read_parquet(tmp_path / "feature_dict.parquet")
    fid = int(dict_df.loc[dict_df["raw_label"] == "Glucose", "feature_id"].iloc[0])
    other = [s["file"] for s in man["shards"] if not s["feature_id_min"] <= fid <= s["feature_id_max"]]
    assert other, "the fixture must spread features over more than one shard"
    for name in other:
        (tmp_path / name).unlink()  # a read of any of these would fail
    assert cat.features.resolve("glucose").iloc[0]["uids"] == ["uid0004"]


def test_v4_shard_with_wrong_sha256_is_refused(tmp_path):
    if LAYOUT == "v3":
        pytest.skip("schema-4 layout only")
    cat = _cat(tmp_path)
    man = json.loads((tmp_path / "feature_index_v4_manifest.json").read_text())
    for s in man["shards"]:
        s["sha256"] = "0" * 64
    (tmp_path / "feature_index_v4_manifest.json").write_text(json.dumps(man))
    with pytest.raises(ValueError, match="does not match the sha256"):
        cat.features.resolve("EPCAM")


def test_split_layout_follows_catalog_schema_version():
    class Cat:
        _schema_version: int | None = None

    c = Cat()
    for ver, want in ((None, False), (3, False), (4, True), (5, True)):
        c._schema_version = ver
        assert _REAL_SPLIT_LAYOUT(c) is want


def test_v4_dict_with_wrong_sha256_and_corrupt_manifest_are_refused(tmp_path):
    if LAYOUT == "v3":
        pytest.skip("schema-4 layout only")
    cat = _cat(tmp_path)
    p = tmp_path / "feature_index_v4_manifest.json"
    man = json.loads(p.read_text())
    p.write_text(json.dumps(man | {"dict": man["dict"] | {"sha256": "0" * 64}}))
    with pytest.raises(ValueError, match="feature dict .* does not match the sha256"):
        cat.features  # noqa: B018
    p.write_text("{not json")
    cat._features = None
    with pytest.raises(ValueError, match="manifest .* is missing or corrupt"):
        cat.features  # noqa: B018


def test_v4_skips_shards_by_id_gap_and_feature_type(tmp_path):
    if LAYOUT == "v3":
        pytest.skip("schema-4 layout only")
    f = _cat(tmp_path).features
    d = pd.read_parquet(tmp_path / "feature_dict.parquet").set_index("raw_label")["feature_id"]
    a, b = sorted((int(d["KRT8"]), int(d["Glucose"])))
    assert b - a >= 2, "the fixture needs a gap between the two features' ids"
    # a shard inside the queried [min, max] that holds neither id is skipped, so its missing file is never read
    gap = {"file": "missing.parquet", "feature_id_min": a + 1, "feature_id_max": b - 1, "sha256": "", "feature_types": {}}
    f._shards = [*f._shards, gap]
    hit = f._hits({"krt8", "glucose"}, columns=["uid"], unique=True)
    assert set(hit["_key"]) == {"krt8", "glucose"}
    # a shard that declares none of the queried feature_type is skipped
    f._shards = [s | {"file": "missing.parquet", "feature_types": {"gene": 1}} for s in f._shards[:-1]]
    assert f.resolve("glucose", feature_type="metabolite").empty
