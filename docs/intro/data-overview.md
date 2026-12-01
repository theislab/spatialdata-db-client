# Data overview

spatialdata-db is a public collection of spatial omics datasets in one format. Spatial omics methods measure genes, proteins or metabolites together with their position in a tissue. We collect published datasets from public repositories, convert each one to [SpatialData](https://spatialdata.scverse.org), and describe it with one row in a catalog.

The numbers on this page are from the catalog release of 2026-11-26, which has 16,564 datasets from 1,754 studies and 10.9 TB in total. Public downloads are paused for maintenance at the moment. The catalog and the [website]({{ site_url }}) still work.

## What's in the database

A dataset is one measured sample, for example a tissue section or a region of a section. The datasets hold 690 million observations in total, and an observation is a cell, a spot, a bin or a pixel, depending on the technology.

| Technology | Datasets | Size (TB) |
|---|---:|---:|
| Visium | 5,051 | 1.37 |
| MIBIscope (MIBI) | 3,624 | 1.47 |
| Xenium | 2,084 | 5.50 |
| Hyperion (imaging mass cytometry) | 1,407 | 0.11 |
| MALDI mass spectrometry imaging | 864 | 0.25 |
| MERSCOPE | 786 | 0.23 |
| Spatial Transcriptomics | 576 | 0.09 |
| MERFISH | 464 | 0.06 |
| DESI mass spectrometry imaging | 433 | 0.03 |
| CosMx | 352 | 0.15 |
| PhenoCycler | 313 | 0.66 |
| Visium HD | 234 | 0.60 |
| Stereo-seq | 119 | 0.02 |
| 10 further technologies | 257 | 0.36 |

The measured molecules are RNA (9,843 datasets), proteins (5,426), metabolites (1,297) and epigenomic marks (119). A dataset that measures two kinds is counted in both.

Most datasets are from human (12,378) or mouse (3,743) tissue, and 30 further organisms have 443 datasets together. The most common organs are brain (4,425), breast (2,453), lung (910), kidney (853) and skin (800). 1,311 datasets have no organ in the catalog. The [statistics page](https://www.spatialdata-db.com/stats/) shows the same counts as charts.

The datasets come from GEO (6,237), the BioImage Archive (4,341), Zenodo (1,236), and other repositories and publications. By the date on which the source made its data public, the collection grew by 1.85 TB in 2024, 2.32 TB in 2025, and 5.09 TB in 2026 so far.

## What a dataset looks like

Each dataset is one `.zarr` folder in the SpatialData format, and the parts of a dataset are called elements. The folder can contain five kinds of elements.

| Element | Content | Format | Datasets |
|---|---|---|---:|
| Images | Microscopy, such as H&E, DAPI or protein channels | OME-Zarr, usually with several resolution levels | 13,420 |
| Labels | Segmentation masks of cells or nuclei | OME-Zarr | 6,869 |
| Points | Single transcripts with coordinates | Parquet | 2,758 |
| Shapes | Spots, bins or cell outlines | GeoParquet | 15,810 |
| Tables | Counts or intensities per observation, with annotations | AnnData in Zarr | 15,810 |

The last column counts the 15,810 datasets that have a stored summary of their elements. The other 754 have none in this release.

A Xenium dataset ([GSM9079614](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM9079614)) has this structure:

```text
SpatialData object
├── Images
│     └── 'morphology_mip': DataTree[cyx] (1, 13927, 17114), (1, 6963, 8557), ...
├── Labels
│     ├── 'cell_labels': DataTree[yx] (13621, 15853), (6810, 7926), ...
│     └── 'nucleus_labels': DataTree[yx] (13595, 14446), (6797, 7223), ...
├── Points
│     └── 'transcripts': DataFrame with shape: (1814861, 11) (3D points)
├── Shapes
│     ├── 'cell_boundaries': GeoDataFrame shape: (10662, 1) (2D shapes)
│     ├── 'cell_circles': GeoDataFrame shape: (10662, 2) (2D shapes)
│     └── 'nucleus_boundaries': GeoDataFrame shape: (10657, 2) (2D shapes)
└── Tables
      └── 'table': AnnData (10662, 100)
```

The elements depend on the technology and on what the authors deposited. For example, Visium datasets have spots as shapes and no points, and 344 of the 2,084 Xenium datasets have no image. {doc}`assays` describes the technologies.

The stores are in the S3 bucket `scverse-spatial-eu-central-1` under `.lamindb/`, and a store is named after the first 16 characters of its dataset id, for example `.lamindb/VkGigAlvHGdpmGVG.zarr`. The names carry no meaning beyond the id, so use the catalog to find a store.

## The catalog

The catalog is one Parquet file with one row per dataset. Some of its columns are:

| Column | Meaning | Type | Example |
|---|---|---|---|
| `uid` | Id of this version of the dataset | text | `VkGigAlvHGdpmGVG0000` |
| `study_id` | Study the dataset belongs to | text | `geo:GSE333974` |
| `technology` | Technology id | text | `10x_visium` |
| `organism`, `tissue`, `disease` | Sample description, with ontology ids in `organism_id`, `tissue_id` and `disease_id` | text | `human` |
| `n_obs`, `n_features` | Number of observations and of measured features | integer | `4992`, `36601` |
| `license` | License or terms of the source | text | `ncbi-geo-policy` |
| `size_bytes` | Size of the store | integer | `33054210` |
| `zarr_url` | Address of the store | text | `s3://scverse-spatial-eu-central-1/.lamindb/VkGigAlvHGdpmGVG.zarr` |

{doc}`../reference/catalog-columns` lists every column.

## Finding and loading data

You can search the collection in four ways.

- The [website]({{ site_url }}) has a page for every dataset, with filters and statistics.
- The Python client filters the catalog and loads datasets, see {doc}`../start`.
- The command line and the MCP server for AI agents offer the same searches, see {doc}`../guides/cli-and-agents`.
- Any tool that reads Parquet can read the catalog file from the [GitHub releases](https://github.com/theislab/spatialdata-db-client/releases), and the `zarr_url` column gives the address of each store.

```python
from sddb import Catalog

hits = Catalog().query(technology="10x_visium", tissue="lung")
sdata = hits[0].to_sdata()                          # the whole dataset
table = hits[0].to_sdata(elements=["tables/table"])  # only the table and what it needs
```

The client copies a dataset, or the elements you name, to a local folder and opens the copy. It doesn't read images or tables lazily from S3.

## Licenses

Every dataset keeps the license or terms of its source, and the collection has no license of its own.

| License or terms | Datasets | Marked non-commercial |
|---|---:|---|
| [NCBI GEO policy](https://www.ncbi.nlm.nih.gov/geo/info/disclaimer.html) | 6,148 | no |
| CC BY 4.0 | 4,874 | no |
| CC0 1.0 | 3,537 | no |
| CC BY-NC-SA 4.0 | 1,072 | yes |
| [EMBL-EBI terms of use](https://www.ebi.ac.uk/about/terms-of-use/) | 621 | no |
| CC BY-NC 4.0 | 240 | yes |
| Allen Institute terms of use | 64 | yes |
| Bruker, terms pending | 3 | yes |
| Unknown | 5 | yes, as a precaution |

1,384 datasets (8.4%) are marked as non-commercial. The GEO policy is the repository's terms and not a license chosen by the authors. {doc}`../tutorials/04_citations_and_licences` shows how to filter by license and how to cite the studies.

## Versions and contact

The catalog is released under a date, for example `catalog-2026-11-26`, and you can load an older release by its date. When a dataset is converted again, it gets a new version id. {doc}`db-stack` explains what stays stable. Please report problems and questions as [GitHub issues](https://github.com/theislab/spatialdata-db-client/issues).
