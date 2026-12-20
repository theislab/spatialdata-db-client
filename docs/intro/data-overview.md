# Data overview

SpatialData-DB is a public collection of spatial omics datasets in one format. Spatial omics methods measure genes, proteins or metabolites together with their position in a tissue. We collect published datasets from public repositories, convert each one to [SpatialData](https://spatialdata.scverse.org), and describe it with one row in a catalog.

The collection is made for people who develop methods, train models or compare studies. In the original repositories, each study has its own file formats and names. Here you can filter all studies with the same terms and load them with the same code.

The numbers on this page are from the catalog release of 2026-12-10, which has 20,971 datasets from 2,061 studies and 23 technologies. The datasets have 12.40 TB in total (1 TB is 10^12 bytes).

:::{note}
Public downloads are paused for maintenance. The catalog and the [website]({{ site_url }}) still work, and the loading examples on this page will work again when downloads resume.
:::

## What's in the database

A dataset is one measured sample, for example a tissue section or a small region of a section. The median dataset has 64 MB and the largest has 95.5 GB. Xenium datasets are 11% of the collection by number, and they make up 53% of its size.

```{image} ../_static/data-overview/technologies-light.svg
:class: only-light
:alt: Number of datasets and size in terabytes for 13 technologies and 10 others. Visium has the most datasets (6,541), and Xenium the largest size (6.59 TB).
```

```{image} ../_static/data-overview/technologies-dark.svg
:class: only-dark
:alt: Number of datasets and size in terabytes for 13 technologies and 10 others. Visium has the most datasets (6,541), and Xenium the largest size (6.59 TB).
```

The technologies differ in what they measure and in what one measurement covers. {doc}`assays` describes some of them, and these are the main groups:

- Sequencing on a grid: Visium, Visium HD, Spatial Transcriptomics and Stereo-seq read RNA at spots or small squares (bins) on a surface under the tissue.
- Imaging of RNA: Xenium, MERSCOPE, MERFISH and CosMx locate single RNA molecules, mostly for a chosen set of genes.
- Imaging of proteins: MIBI-TOF, imaging mass cytometry and PhenoCycler measure a set of proteins with labelled antibodies.
- Mass spectrometry imaging: MALDI and DESI measure molecules such as metabolites in each pixel.

By measured molecule, 12,696 datasets have RNA, 6,912 have proteins, 1,377 have metabolites and 119 have epigenomic marks, which are chemical changes on DNA or its packaging. A total of 133 datasets have two of them and are counted twice.

The datasets contain 509 million cells, 86 million pixels, 83 million bins and 29 million spots. Another 4 million observations, in 567 datasets, have no unit in the catalog.

Most datasets are from human (15,099) or mouse (5,275) tissue, and 44 further organisms have 597 datasets together. The left plot shows the organs. The right plot groups the size of the datasets by the year in which the source made them public, so it isn't the growth of this collection itself.

```{image} ../_static/data-overview/organs-growth-light.svg
:class: only-light
:alt: Left, number of datasets per organ, with brain (5,276) and breast (3,249) first. Right, size by the year in which the source made the data public, from 0.43 TB in 2022 to 5.71 TB in 2026 until December.
```

```{image} ../_static/data-overview/organs-growth-dark.svg
:class: only-dark
:alt: Left, number of datasets per organ, with brain (5,276) and breast (3,249) first. Right, size by the year in which the source made the data public, from 0.43 TB in 2022 to 5.71 TB in 2026 until December.
```

The sources are GEO (8,407), the BioImage Archive (4,347), Zenodo (3,072), data that we identify by the DOI of a publication or deposit (1,052), and 15 other sources with 4,088 datasets together. Five datasets have no source in the catalog. The same tissue section can occur in more than one dataset, for example when it was measured twice or deposited again. The catalog marks the cases we know in `same_section_group`, and that list isn't complete. The [statistics page]({{ site_url }}/stats/) has more charts.

## What a dataset looks like

Each dataset is one `.zarr` folder in the SpatialData format. The folder holds up to five kinds of elements.

| Element | Content | Format |
|---|---|---|
| Images | Microscopy images, for example of stained tissue, cell nuclei or single proteins | OME-Zarr, usually with several resolution levels |
| Labels | Masks that assign each image pixel to a cell or nucleus | OME-Zarr |
| Points | Positions of single RNA molecules | Parquet |
| Shapes | Positions of spots and bins, or outlines of cells | GeoParquet |
| Tables | Counts or intensities per cell, spot, bin or pixel, with annotations | Zarr, in the layout of [AnnData](https://anndata.readthedocs.io) |

Which elements a dataset has depends on the technology and on what the authors deposited. The plot covers the 20,966 datasets that list their elements in the catalog. The list is missing for 5 Visium HD datasets.

```{image} ../_static/data-overview/elements-light.svg
:class: only-light
:alt: Share of datasets with images, labels, points, shapes and tables per technology. Every dataset has shapes and tables.
```

```{image} ../_static/data-overview/elements-dark.svg
:class: only-dark
:alt: Share of datasets with images, labels, points, shapes and tables per technology. Every dataset has shapes and tables.
```

As an example, the Xenium dataset `7q6h5acppM7SuuOq0000` (from [GSM9079614](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM9079614)) has 10,662 cells and 100 genes. The numbers in parentheses are array sizes, and several sizes mean several resolution levels.

```text
SpatialData object
├── Images
│     └── 'morphology_mip': (1, 13927, 17114), (1, 6963, 8557), ...
├── Labels
│     ├── 'cell_labels': (13621, 15853), (6810, 7926), ...
│     └── 'nucleus_labels': (13595, 14446), (6797, 7223), ...
├── Points
│     └── 'transcripts': 1,814,861 rows, 11 columns
├── Shapes
│     ├── 'cell_boundaries': 10,662 outlines
│     ├── 'cell_circles': 10,662 circles
│     └── 'nucleus_boundaries': 10,657 outlines
└── Tables
      └── 'table': 10,662 cells x 100 genes
```

Every element is stored with its position in one or more coordinate systems, so elements of different size can still be aligned.

The arrays are compressed and split into chunks, so a program can read a part of an image or table without reading the rest. For example, a Xenium dataset that we inspected uses Zarr version 3 with zstd compression. Its largest image level has chunks of 1,024 x 1,024 pixels, and the structure of the whole dataset is in one `zarr.json` file. Chunk sizes differ between datasets.

## The catalog

The catalog is one Parquet file with one row per dataset. These are some of its columns, with the values of one Visium dataset as examples:

| Column | Meaning | Type | Example |
|---|---|---|---|
| `uid` | Id of this version of the dataset | text | `VkGigAlvHGdpmGVG0000` |
| `study_id` | Study the dataset belongs to | text | `geo:GSE333974` |
| `technology` | Technology id | text | `10x_visium` |
| `organism` | Species, with its ontology id in `organism_id` | text | `human` |
| `n_obs` | Number of cells, spots, bins or pixels | integer | `4992` |
| `n_features` | Number of measured genes, proteins or other features | integer | `36601` |
| `license` | License or terms of the source | text | `ncbi-geo-policy` |
| `size_bytes` | Size of the dataset | integer | `33054210` |
| `zarr_url` | Address of the dataset | text | `s3://scverse-spatial-eu-central-1/.lamindb/VkGigAlvHGdpmGVG.zarr` |

{doc}`../reference/catalog-columns` lists every column. The datasets are in the S3 bucket `scverse-spatial-eu-central-1`, and each one is named after the first 16 characters of its `uid`. The names have no other meaning, so use the catalog to find a dataset. Downloads from the bucket are logged; see the [privacy notice](https://www.spatialdata-db.com/privacy/).

## Finding and loading data

- The [website]({{ site_url }}) has a page for every dataset, with filters and statistics.
- The Python client filters the catalog and loads datasets, see {doc}`../start`.
- The command line and a server for AI agents offer the same searches, see {doc}`../guides/cli-and-agents`.
- Any tool that reads Parquet can read the catalog from the [GitHub releases](https://github.com/theislab/spatialdata-db-client/releases).

```python
from sddb import Catalog

hits = Catalog().query(technology="10x_visium", tissue="lung")
sdata = hits[0].to_sdata()  # the whole dataset
part = hits[0].to_sdata(elements=["tables/table"])  # the table and the shapes it describes
```

The client copies a dataset, or the elements you name, to a local folder and opens the copy. It can't read single chunks from S3 yet, although the format allows it.

## Licenses

Every dataset keeps the license or terms of its source, and the collection has no license of its own.

| License or terms | Datasets | Marked non-commercial |
|---|---:|---|
| [NCBI GEO policy](https://www.ncbi.nlm.nih.gov/geo/info/disclaimer.html) | 8,318 | no |
| CC BY 4.0 | 6,866 | no |
| CC0 1.0 | 3,767 | no |
| CC BY-NC-SA 4.0 | 1,072 | yes |
| [EMBL-EBI terms of use](https://www.ebi.ac.uk/about/terms-of-use/) | 635 | no |
| CC BY-NC 4.0 | 240 | yes |
| CC BY-NC 3.0 | 1 | yes |
| [Allen Institute terms of use](https://alleninstitute.org/terms-of-use/) | 64 | yes |
| Unknown | 5 | yes, as a precaution |
| Bruker, terms pending | 3 | yes, as a precaution |

A total of 1,385 datasets (6.6%) are marked non-commercial. Of these, 1,313 (6.3% of all datasets) have a Creative Commons non-commercial license (CC BY-NC or CC BY-NC-SA), and the other 72 have the Allen Institute terms, unknown terms or pending terms, which we treat as non-commercial. For GEO and EMBL-EBI (8,953 datasets), the table names the terms of the repository, and the authors may not have chosen a license. A "no" in the last column means that we know of no non-commercial restriction, and it doesn't replace reading the terms. {doc}`../tutorials/04_citations_and_licences` shows how to filter by license and how to cite the studies.

## Versions and contact

The catalog is released under a date, for example `catalog-2026-12-10`, and you can load the rows of an older release by its date. When we convert a dataset again, the new files replace the old ones, so keep your own copy of the data if you need to reproduce a result. {doc}`db-stack` describes how to detect such changes.

Please report problems, questions and concerns about rights as [GitHub issues](https://github.com/theislab/spatialdata-db-client/issues).
