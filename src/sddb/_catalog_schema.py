"""Catalog schema contract shared by the client and the engine's producer."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from pandas.api import types as pdt

CATALOG_COLUMNS: dict[str, str] = {
    # identity
    "uid": "string",
    "canonical_key": "string",
    "study_id": "string",
    "collection_name": "string",
    # biology
    "organism": "string",
    "organism_id": "string",
    "tissue": "string",
    "tissue_id": "string",
    "disease": "string",
    "disease_id": "string",
    "development_stage": "string",
    # Facet hierarchy, computed at the cut from the pinned UBERON/MONDO node graphs + the hub's ordered
    # anchor tables (first anchor by id over the term + its ancestors wins; self-anchor is its own organ).
    # Unmapped tissue -> system "other tissues"; unmapped disease -> "other conditions"; unknown stays null.
    "tissue_system": "string",
    "tissue_system_id": "string",
    "tissue_organ": "string",
    "tissue_organ_id": "string",
    "disease_class": "string",
    "disease_class_id": "string",
    "disease_group": "string",
    "disease_group_id": "string",
    # technology
    # From schema 3: ``technology`` is the vocabulary id (e.g. "10x_visium"), ``vendor`` its vendor id (required in a
    # schema-3 catalog) and ``variant`` one of the technology's variant ids or null; labels are in technology.json.
    # ``assay`` stays as the legacy label.
    "technology": "string",
    "vendor": "string",
    "variant": "string",
    "assay": "string",
    "panel_size": "Int64",
    # validation
    "validation_status": "string",
    "tier": "string",
    # license (vocab id + properties derived by the producer from the License ULabel)
    "license": "string",
    "license_url": "string",
    "license_noncommercial": "boolean",
    "license_redistributable": "boolean",
    "license_unknown": "boolean",
    "non_integer_counts": "boolean",
    # headline stats
    "n_obs": "Int64",
    # rows of the primary table with obs["in_tissue"] True or 1, the rows that to_anndata and materialize keep by
    # default; null when the table has no in_tissue column or the release predates the column
    "n_obs_in_tissue": "Int64",
    "n_features": "Int64",
    "total_counts": "Float64",
    # access
    "zarr_url": "string",
    "card_url": "string",
    "size_bytes": "Int64",
    # provenance
    "published_at": "string",
    # presentation / curation superset — consumed by the website build; the pip
    # client carries them through to_df() but does not require them. chemistry_version
    # below is the reagent-kit version (a distinct attribute).
    "slug": "string",
    "title": "string",
    "pathological": "boolean",
    # True when the primary table has < 100 observations (spots/cells/bins) — a low-N review flag
    # (null when n_obs is unknown). Computed by the cut from n_obs, not a per-dataset stored field.
    "low_obs": "boolean",
    # "under_review" when the dataset is live but flagged for a substantive metadata-correctness
    # question (disease/tissue/organism/panel/TMA/relabel/…); null otherwise. Derived by the cut from
    # the candidate's current review reasons (a frozen rule), so clearing the reason drops the marker at
    # the next cut. review_reason carries the human-readable reason text. Bare needs_review flags and
    # provenance-only notes get no marker.
    "review_status": "string",
    "review_reason": "string",
    # the same reasons as a list (empty when none): one reason can itself contain "; " (hub #535)
    "review_reasons": "list[string]",
    # each reason's user-facing class description (curation tools/review_reason_classes.tsv), same order; optional
    "review_classes": "list[string]",
    # 10x run metrics from the deposit's summary (Atera / Xenium; hub publish/atera_metadata.py
    # EXTRA_CATALOG_COLUMNS, in releases since catalog-2026-11-12); null for other technologies
    "n_cells": "Int64",
    "median_transcripts_per_cell": "Float64",
    "median_genes_per_cell": "Float64",
    "decoded_transcripts": "Int64",
    "imaged_area": "Float64",  # imaged region area in µm²
    "onboard_version": "string",
    "panel": "string",
    "product": "string",
    "modality": "string",
    # All modalities present in the dataset (multimodal); scalar `modality` kept for back-compat.
    "modalities": "list[string]",
    "biomaterial_type": "string",
    "chemistry_version": "string",
    "staining_method": "list[string]",
    "preservation_method": "string",
    "hne_image": "boolean",
    "if_image": "boolean",
    "ftu_annotation": "boolean",
    "mpp": "Float64",
    "image_width": "Int64",
    "image_height": "Int64",
    "magnification": "string",
    # Plain-text `print(sdata)` of the converted SpatialData object (store path stripped).
    "sdata_repr": "string",
    # Raw row count of the transcripts points element (imaging techs; null without points).
    "n_transcripts": "Int64",
    # Visium HD capture-area size ("6.5 mm" / "11 mm"); fixes the bin grid (838² vs 1381² at 8 µm).
    "capture_area": "string",
    # where capture_area came from: "stated" (the vendor's text) or "inferred" (from the array extent)
    "capture_area_source": "string",
    # channel names across the dataset's images: one "RGB" for an H&E or brightfield image, marker names for IF
    # and multiplexed images (the hub's catalog_image_channels)
    "image_channels": "list[string]",
    # the source release date (when the repository made the data public), NOT the paper's date: cite with
    # publication_year (docs/reference/catalog-columns.md "Dates"); the name stays until a schema bump
    "publication_date": "string",
    # Publication verification (set by the engine's publication-verification gate): the resolved
    # paper identifiers + the verify status (verified / provisional / no_associated_publication).
    "doi": "string",
    "pmid": "string",
    "publication_year": "string",
    "publication_verify_status": "string",
    "sample_id": "string",
    "donor_id": "string",
    "database_version": "string",
    "sddb_id": "string",
    "disease_details": "string",
    "default_table": "string",
    "dataset_url": "string",
    "collections": "list[string]",
    # Per-sample study / condition metadata (optional; null when the source has none).
    "sample_title": "string",
    "timepoint": "string",
    "timepoint_kind": "string",
    "timepoint_days": "Float64",
    "treatment": "string",
    "genotype": "string",
    "condition": "string",
    # What one table row is (cells / spots / bins / pixels; null when unknown) and, for cells, who
    # segmented them: depositor / vendor / spatialdata-db (null without cells). segmentation_method is set
    # only for spatialdata-db segmentation, e.g. "Cellpose-SAM (cellpose 4.2.1, cpsam)".
    "obs_unit": "string",
    # The same in spatialdata-io's vocabulary (spot_or_bin / cell / subcellular_bin / region), the spot diameter or
    # bin side in µm (null for cells and when unknown), and where they came from: "table" (the reader's
    # uns["spatialdata_io"]) or "technology_map" (zarrs written before the reader recorded them).
    "observation_unit": "string",
    "unit_size_um": "Float64",
    "observation_unit_source": "string",
    "segmentation_source": "string",
    "segmentation_method": "string",
    # Re-releases of one 10x library (curation's source_metadata.same_section): group id (newest member),
    # relation (rerelease / relisted_page / none), Space Ranger release, and the other libraries' groups on the
    # same tissue section. Null / empty when the dataset is in no group.
    "same_section_group": "string",
    "same_section_relation": "string",
    "same_section_release": "string",
    "same_section_panel_of": "list[string]",
}

REQUIRED_COLUMNS: tuple[str, ...] = ("uid", "technology", "assay", "organism", "validation_status", "zarr_url")

# Collection-level table (one row per ln.Collection), published as collections.parquet
# beside catalog.parquet. The website renders its collection pages from this.
COLLECTION_COLUMNS: dict[str, str] = {
    "slug": "string",
    "key": "string",
    "name": "string",
    "kind": "string",
    "description": "string",
    "reference": "string",
    "reference_type": "string",
    "assay": "string",
    "organism": "string",
    "tissue": "string",
    "n_datasets": "Int64",
    "n_members_total": "Int64",
    "size_bytes": "Int64",
    "members": "list[string]",
    "abstract": "string",
    "abstract_license": "string",
    "abstract_source": "string",
    "study_title": "string",
    "study_authors": "string",
    "study_year": "string",
    "study_journal": "string",
    # Study-level collection metadata + facet roll-ups over members (all optional).
    "overall_design": "string",
    "pubmed_id": "string",
    "source_url": "string",
    "parent": "string",
    "source": "string",
    "year": "Int64",
    "contrast_axes": "string",  # JSON object {axis: {value: count}}
    "assays": "list[string]",
    "modalities": "list[string]",
    "organisms": "list[string]",
    "tissues": "list[string]",
    "diseases": "list[string]",
    "timepoint_kinds": "list[string]",
    "condition_values": "list[string]",
}
COLLECTION_REQUIRED: tuple[str, ...] = ("slug", "name", "members")

FACETS: tuple[str, ...] = (
    "study_id",
    "doi",
    "organism",
    "tissue",
    # Ontology roll-ups the hub cut writes: each row has its anchor, so equality includes everything under it.
    "tissue_system",
    "tissue_organ",
    "disease",
    "disease_class",
    "disease_group",
    "development_stage",
    "technology",
    "vendor",
    "variant",
    "assay",
    "modalities",
    "tier",
    "validation_status",
    "license",
    "license_noncommercial",
    "hne_image",
    "if_image",
    "source",
    # Filters the website shows on its datasets page.
    "preservation_method",
    "magnification",
    "collections",
)

# The newest catalog schema version this client understands. A catalog that declares a higher
# ``catalog_schema_version`` (in release_info.json / the parquet metadata) is refused on load; a
# catalog that declares none is a legacy (<= 2) catalog and loads. Bump when the client learns a
# new schema's columns. Version 4 splits feature_index.parquet into feature_dict.parquet plus feature_id-range
# shards listed in feature_index_v4_manifest.json (see sddb.features).
SUPPORTED_CATALOG_SCHEMA = 4

# Columns the client derives on load (not in the published parquet): ``source`` is the lowercased
# ``study_id`` prefix before ":" (geo, hest, 10x, ...), null for rows without a study_id.
DERIVED_COLUMNS: dict[str, str] = {"source": "string"}

# numeric columns that accept range operators (col__gte / __gt / __lte / __lt) in Catalog.query:
# exactly the CATALOG_COLUMNS entries whose dtype is Int64/Float64 (derived, so the two stay in sync).
RANGE_COLUMNS: tuple[str, ...] = tuple(c for c, t in CATALOG_COLUMNS.items() if t in ("Int64", "Float64"))

GENE_INDEX_COLUMNS: dict[str, str] = {
    "symbol": "string",
    "feature_id": "string",
    "uid": "string",
    "total_counts": "Float64",
    "fraction_obs_detected": "Float64",
}

# Typed feature index (one row per dataset x feature). Parallel ref_* arrays (not nested structs)
# keep it parquet/client-friendly; gene_xref carries the gene ids a non-gene feature maps to.
FEATURE_INDEX_COLUMNS: dict[str, str] = {
    "raw_label": "string",
    "feature_type": "string",
    "modality": "string",
    "uid": "string",
    "total_counts": "Float64",
    "fraction_obs_detected": "Float64",
    "ref_ids": "list[string]",
    "ref_id_types": "list[string]",
    "ref_relations": "list[string]",
    "ref_confidences": "list[double]",
    "gene_xref": "list[string]",
}

# Schema 4 splits the feature index: one dict row per distinct feature (feature_id is stable within a release
# only) and index shards of (uid, feature_id) rows sorted by (feature_id, uid).
FEATURE_DICT_COLUMNS: dict[str, str] = {"feature_id": "int32"} | {
    c: t for c, t in FEATURE_INDEX_COLUMNS.items() if c not in ("uid", "total_counts", "fraction_obs_detected")
}
FEATURE_INDEX_V4_COLUMNS: dict[str, str] = {
    "uid": "string",
    "feature_id": "int32",
    "total_counts": "Float64",
    "fraction_obs_detected": "Float64",
}

# Typed-search table (one row per searchable entity); bitset is a packed dataset-membership bitmap.
FEATURE_SEARCH_COLUMNS: dict[str, str] = {
    "entity_id": "string",
    "entity_type": "string",
    "id_type": "string",
    "display": "string",
    "feature_types": "list[string]",
    "n_datasets": "int32",
    "bitset": "binary",
}


class SchemaError(ValueError):
    """Raised when a catalog/gene-index DataFrame violates the schema contract."""


def _is_null(v: Any) -> bool:
    """A single cell is null — scalar NaN/NA/None. A list/array cell is never null."""
    return v is None or (not hasattr(v, "__iter__") and pd.isna(v))


def _all_null(series: pd.Series) -> bool:
    """True if every cell is null — list/array-safe (avoids Series.isna() ambiguity on list cells)."""
    return all(_is_null(v) for v in series)


def cast_scalars(df: pd.DataFrame, columns: dict[str, str]) -> pd.DataFrame:
    """Cast ``df``'s scalar columns to their declared dtypes, leaving list<string> columns as object."""
    scalar = {c: t for c, t in columns.items() if c in df.columns and not t.startswith("list") and t != "binary"}
    return df.astype(scalar)


def _compatible(series: pd.Series, dtype: str) -> bool:
    """Return whether ``series`` can be read as the declared pandas dtype."""
    if dtype.startswith("list["):
        # parquet list<T> -> object column whose cells are None or a list/array of T (string or double).
        elem = str if dtype == "list[string]" else (int, float, np.integer, np.floating)
        if dtype not in ("list[string]", "list[double]"):
            return False
        return pdt.is_object_dtype(series.dtype) and all(
            _is_null(v)
            or (
                not isinstance(v, str)
                and hasattr(v, "__iter__")
                and all(isinstance(e, elem) and not isinstance(e, bool) for e in v)
            )
            for v in series
        )
    if dtype == "binary":
        return pdt.is_object_dtype(series.dtype) and all(isinstance(v, (bytes, bytearray)) for v in series.dropna())
    if dtype == "int32":
        return pdt.is_integer_dtype(series.dtype)
    if pdt.is_bool_dtype(series.dtype) and not pdt.is_object_dtype(series.dtype):
        return dtype == "boolean"
    if dtype == "string":
        if pdt.is_string_dtype(series.dtype) and not pdt.is_object_dtype(series.dtype):
            return True  # pandas StringDtype or a pyarrow-backed string ArrowDtype
        return pdt.is_object_dtype(series.dtype) and all(isinstance(v, str) for v in series.dropna())
    if dtype == "Int64":
        return pdt.is_integer_dtype(series.dtype)
    if dtype == "Float64":
        return pdt.is_float_dtype(series.dtype) or pdt.is_integer_dtype(series.dtype)
    if dtype == "boolean":
        return pdt.is_object_dtype(series.dtype) and all(isinstance(v, bool) for v in series.dropna())
    return False


def validate(df: pd.DataFrame, *, kind: str = "catalog") -> None:
    """Validate a catalog or gene-index DataFrame against the contract.

    Unknown extra columns are allowed.

    Parameters
    ----------
    df
        Frame to validate.
    kind
        ``"catalog"`` checks ``CATALOG_COLUMNS``/``REQUIRED_COLUMNS``; ``"gene_index"``
        checks ``GENE_INDEX_COLUMNS`` (all required); ``"collections"`` checks
        ``COLLECTION_COLUMNS``/``COLLECTION_REQUIRED``.

    Raises
    ------
    SchemaError
        On a missing required column, a known column with an incompatible dtype,
        or an all-null required column.
    """
    if kind == "catalog":
        columns, required = CATALOG_COLUMNS, REQUIRED_COLUMNS
    elif kind == "gene_index":
        columns, required = GENE_INDEX_COLUMNS, tuple(GENE_INDEX_COLUMNS)
    elif kind == "collections":
        columns, required = COLLECTION_COLUMNS, COLLECTION_REQUIRED
    elif kind == "feature_index":
        columns, required = FEATURE_INDEX_COLUMNS, tuple(FEATURE_INDEX_COLUMNS)
    elif kind == "feature_search":
        columns, required = FEATURE_SEARCH_COLUMNS, tuple(FEATURE_SEARCH_COLUMNS)
    elif kind == "feature_dict":
        columns, required = FEATURE_DICT_COLUMNS, tuple(FEATURE_DICT_COLUMNS)
    elif kind == "feature_index_v4":
        columns, required = FEATURE_INDEX_V4_COLUMNS, tuple(FEATURE_INDEX_V4_COLUMNS)
    else:
        raise ValueError(
            f"unknown kind {kind!r}; expected 'catalog', 'gene_index', 'collections', 'feature_index', "
            "'feature_search', 'feature_dict' or 'feature_index_v4'"
        )

    missing = [c for c in required if c not in df.columns]
    if missing:
        raise SchemaError(f"missing required column(s): {', '.join(missing)}")
    for col, dtype in columns.items():
        if col in df.columns and not _compatible(df[col], dtype):
            raise SchemaError(f"column {col!r} has dtype {df[col].dtype}, incompatible with {dtype}")
    for col in required:
        if len(df) and _all_null(df[col]):
            raise SchemaError(f"required column {col!r} is all-null")
