"""Writes docs/reference/_catalog_dictionary.md from one pinned catalog release. Run: python docs/scripts/catalog_dictionary.py"""

from pathlib import Path

import pandas as pd

from sddb import Catalog
from sddb._catalog_schema import CATALOG_COLUMNS, DERIVED_COLUMNS, FACETS, RANGE_COLUMNS

RELEASE = "2026-11-26"
EXAMPLE = "7q6h5acppM7SuuOq0000"  # a Xenium dataset; columns it leaves empty take the first non-empty value
OUT = Path(__file__).parents[1] / "reference" / "_catalog_dictionary.md"

MEANING = {
    "uid": "Id of this version of the dataset. The first 16 characters stay the same across versions.",
    "canonical_key": "Id of the sample in its source, with the source as prefix.",
    "study_id": "Id of the study in its source, with the source as prefix.",
    "collection_name": "Name of the collection the dataset belongs to.",
    "organism": "Species.",
    "organism_id": "NCBI Taxonomy id of the species.",
    "tissue": "Tissue, as an UBERON term.",
    "tissue_id": "UBERON id of the tissue.",
    "disease": "Disease, as a MONDO term, or `normal`.",
    "disease_id": "MONDO or PATO id of the disease.",
    "development_stage": "Developmental stage of the donor.",
    "tissue_system": "Organ system the tissue belongs to.",
    "tissue_system_id": "UBERON id of the organ system.",
    "tissue_organ": "Organ the tissue belongs to.",
    "tissue_organ_id": "UBERON id of the organ.",
    "disease_class": "Broad class of the disease.",
    "disease_class_id": "MONDO id of the disease class.",
    "disease_group": "Group of the disease, between class and disease.",
    "disease_group_id": "MONDO id of the disease group.",
    "technology": "Technology id. `Catalog().technologies()` gives the labels.",
    "vendor": "Vendor id of the technology.",
    "variant": "Variant of the technology.",
    "assay": "Label of the technology, kept from older catalogs.",
    "panel_size": "Number of genes or proteins in a targeted panel.",
    "validation_status": "Result of the schema validation, `pass` or `fail`.",
    "tier": "Curation tier, `gold`, `silver` or `bronze` from most to least curated.",
    "license": "License or terms of the source.",
    "license_url": "Address of the license text.",
    "license_noncommercial": "True when the license allows non-commercial use only, or when it's unknown.",
    "license_redistributable": "True when the license allows redistribution.",
    "license_unknown": "True when the license isn't known.",
    "non_integer_counts": "True when the deposited counts have fractions, which are kept as deposited.",
    "n_obs": "Rows of the main table: cells, spots, bins or pixels.",
    "n_obs_in_tissue": "Rows of the main table that lie in the tissue.",
    "n_features": "Columns of the main table: genes, proteins or other features.",
    "total_counts": "Sum of the main table.",
    "zarr_url": "Address of the dataset.",
    "card_url": "Page of the dataset in the Lamin instance.",
    "size_bytes": "Size of the dataset in bytes.",
    "published_at": "Time at which this version was published.",
    "slug": "Name of the dataset's page on the website.",
    "title": "Title of the sample or study in its source.",
    "pathological": "True when the sample comes from diseased tissue.",
    "low_obs": "True when the main table has fewer than 100 rows.",
    "review_status": "`under_review` when a question about the metadata is open.",
    "review_reason": "The open questions, as text.",
    "review_reasons": "The open questions, as a list.",
    "review_classes": "Class of each open question.",
    "n_cells": "Number of cells reported by the instrument (Atera).",
    "median_transcripts_per_cell": "Median number of transcripts per cell.",
    "median_genes_per_cell": "Median number of genes per cell.",
    "decoded_transcripts": "Number of decoded transcripts reported by the instrument.",
    "imaged_area": "Imaged area in µm².",
    "onboard_version": "Version of the instrument software.",
    "panel": "Name of the gene panel.",
    "product": "Product name of the technology.",
    "modality": "Main measured molecule type.",
    "modalities": "All measured molecule types.",
    "biomaterial_type": "Kind of material, for example a specimen from an organism or a cell line.",
    "chemistry_version": "Version of the reagent kit.",
    "staining_method": "Stains of the images.",
    "preservation_method": "How the tissue was preserved, for example fresh frozen or FFPE.",
    "hne_image": "True when the dataset has an H&E image.",
    "if_image": "True when the dataset has an immunofluorescence image.",
    "ftu_annotation": "True when the deposit annotates functional tissue units.",
    "mpp": "Image resolution in µm per pixel.",
    "image_width": "Width of the largest image in pixels.",
    "image_height": "Height of the largest image in pixels.",
    "magnification": "Objective magnification of the image.",
    "sdata_repr": "Text summary of the dataset's elements.",
    "n_transcripts": "Number of transcripts (rows of the points element).",
    "capture_area": "Capture area size of Visium HD, which sets the bin grid.",
    "capture_area_source": "Where `capture_area` comes from: `stated` or `inferred`.",
    "image_channels": "Channel names of the images; `RGB` for H&E or brightfield.",
    "publication_date": "Date on which the source made the data public. Cite with `publication_year`.",
    "doi": "DOI of the paper or deposit.",
    "pmid": "PubMed id of the paper.",
    "publication_year": "Year of the paper that describes the dataset.",
    "publication_verify_status": "Whether the paper was checked: `verified`, `provisional` or `no_associated_publication`.",
    "sample_id": "Sample id in the source.",
    "donor_id": "Donor id in the source.",
    "database_version": "Version of the spatialdata-db schemas that the dataset was registered with.",
    "sddb_id": "Id of the source record. It's not the registry id of the dataset.",
    "disease_details": "Details on the disease, as text.",
    "default_table": "Name of the main table.",
    "dataset_url": "Address of the source page.",
    "collections": "Collections the dataset belongs to.",
    "sample_title": "Title of the sample in its source.",
    "timepoint": "Time point as written in the source.",
    "timepoint_kind": "Kind of time point, for example days after injury or age.",
    "timepoint_days": "Time point in days.",
    "treatment": "Treatment of the sample.",
    "genotype": "Genotype of the sample.",
    "condition": "Condition of the sample, for example control or disease.",
    "obs_unit": "What a row of the main table is: `cells`, `spots`, `bins` or `pixels`.",
    "observation_unit": "The same in the vocabulary of spatialdata-io.",
    "unit_size_um": "Spot diameter or bin side in µm.",
    "observation_unit_source": "Where `observation_unit` comes from.",
    "segmentation_source": "Who segmented the cells: `depositor`, `vendor` or `spatialdata-db`.",
    "segmentation_method": "Method, when spatialdata-db segmented the cells.",
    "same_section_group": "Group of datasets from the same tissue section.",
    "same_section_relation": "How the dataset relates to its group, for example a re-release.",
    "same_section_release": "Space Ranger release of the library.",
    "same_section_panel_of": "Groups of other libraries on the same section.",
    "source": "Source of the dataset (prefix of `study_id`). The client adds it on load.",
}


def filled(s: pd.Series) -> int:
    def ok(v) -> bool:
        if v is None or (isinstance(v, float) and pd.isna(v)) or v is pd.NA:
            return False
        return not (hasattr(v, "__len__") and not isinstance(v, str) and len(v) == 0)

    return int(s.map(ok).sum())


def example(df: pd.DataFrame, row: pd.Series, col: str) -> str:
    if col == "sdata_repr":
        return "see the data overview"
    values = [row[col], *df[col].dropna().head(200)]
    for v in values:
        if v is not None and v is not pd.NA and not (isinstance(v, float) and pd.isna(v)):
            if hasattr(v, "__len__") and not isinstance(v, str):
                if len(v) == 0:
                    continue
                v = list(v)[:3]
            text = str(v).replace("|", "/").replace("\n", " ")
            return f"`{text[:60]}{'...' if len(text) > 60 else ''}`"
    return ""


def main() -> None:
    df = Catalog(version=RELEASE).query(validation=None).members
    row = df[df["uid"] == EXAMPLE].iloc[0]
    columns = {**CATALOG_COLUMNS, **DERIVED_COLUMNS}
    assert set(MEANING) == set(columns), sorted(set(MEANING) ^ set(columns))
    lines = ["| Column | Meaning | Type | Filled in | Example | Filter |", "|---|---|---|---:|---|---|"]
    for col, dtype in columns.items():
        n = filled(df[col]) if col in df else 0
        how = "facet" if col in FACETS else "range" if col in RANGE_COLUMNS else ""
        lines.append(f"| `{col}` | {MEANING[col]} | `{dtype}` | {n:,} | {example(df, row, col) if col in df else ''} | {how} |")
    OUT.write_text("\n".join(lines) + "\n")
    print(len(df), len(columns))


if __name__ == "__main__":
    main()
