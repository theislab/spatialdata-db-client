| Column | Meaning | Type | Filled in | Example | Filter |
|---|---|---|---:|---|---|
| `uid` | Id of this version of the dataset. The first 16 characters stay the same across versions. | `string` | 16,564 | `7q6h5acppM7SuuOq0000` |  |
| `canonical_key` | Id of the sample in its source, with the source as prefix. | `string` | 16,553 | `geo:GSM9079614` |  |
| `study_id` | Id of the study in its source, with the source as prefix. | `string` | 16,559 | `geo:GSE301280` | facet |
| `collection_name` | Name of the collection the dataset belongs to. | `string` | 13,189 | `geo-gse333974` |  |
| `organism` | Species. | `string` | 16,564 | `human` | facet |
| `organism_id` | NCBI Taxonomy id of the species. | `string` | 16,503 | `NCBITaxon:9606` |  |
| `tissue` | Tissue, as an UBERON term. | `string` | 16,564 | `skin of body` | facet |
| `tissue_id` | UBERON id of the tissue. | `string` | 15,562 | `UBERON:0002097` |  |
| `disease` | Disease, as a MONDO term, or `normal`. | `string` | 16,564 | `normal` | facet |
| `disease_id` | MONDO or PATO id of the disease. | `string` | 13,334 | `PATO:0000461` |  |
| `development_stage` | Developmental stage of the donor. | `string` | 439 | `2-year-old stage` | facet |
| `tissue_system` | Organ system the tissue belongs to. | `string` | 16,564 | `integumental system` | facet |
| `tissue_system_id` | UBERON id of the organ system. | `string` | 15,253 | `UBERON:0002416` |  |
| `tissue_organ` | Organ the tissue belongs to. | `string` | 15,253 | `skin of body` | facet |
| `tissue_organ_id` | UBERON id of the organ. | `string` | 15,253 | `UBERON:0002097` |  |
| `disease_class` | Broad class of the disease. | `string` | 10,366 | `psychiatric` | facet |
| `disease_class_id` | MONDO id of the disease class. | `string` | 10,034 | `MONDO:0002025` |  |
| `disease_group` | Group of the disease, between class and disease. | `string` | 10,292 | `psychiatric disorder` | facet |
| `disease_group_id` | MONDO id of the disease group. | `string` | 10,292 | `MONDO:0002025` |  |
| `technology` | Technology id. `Catalog().technologies()` gives the labels. | `string` | 16,564 | `10x_xenium` | facet |
| `vendor` | Vendor id of the technology. | `string` | 16,564 | `10x_genomics` | facet |
| `variant` | Variant of the technology. | `string` | 0 |  | facet |
| `assay` | Label of the technology, kept from older catalogs. | `string` | 16,564 | `10x Xenium` | facet |
| `panel_size` | Number of genes or proteins in a targeted panel. | `Int64` | 3,682 | `100` | range |
| `validation_status` | Result of the schema validation, `pass` or `fail`. | `string` | 16,564 | `pass` | facet |
| `tier` | Curation tier, `gold`, `silver` or `bronze` from most to least curated. | `string` | 16,557 | `silver` | facet |
| `license` | License or terms of the source. | `string` | 16,564 | `ncbi-geo-policy` | facet |
| `license_url` | Address of the license text. | `string` | 16,559 | `https://www.ncbi.nlm.nih.gov/geo/info/disclaimer.html` |  |
| `license_noncommercial` | True when the license allows non-commercial use only, or when it's unknown. | `boolean` | 16,564 | `False` | facet |
| `license_redistributable` | True when the license allows redistribution. | `boolean` | 16,564 | `True` |  |
| `license_unknown` | True when the license isn't known. | `boolean` | 16,564 | `False` |  |
| `non_integer_counts` | True when the deposited counts have fractions, which are kept as deposited. | `boolean` | 15,994 | `False` |  |
| `n_obs` | Rows of the main table: cells, spots, bins or pixels. | `Int64` | 16,558 | `10662` | range |
| `n_obs_in_tissue` | Rows of the main table that lie in the tissue. | `Int64` | 5,105 | `4896` | range |
| `n_features` | Columns of the main table: genes, proteins or other features. | `Int64` | 16,553 | `100` | range |
| `total_counts` | Sum of the main table. | `Float64` | 16,553 | `1108239.0` | range |
| `zarr_url` | Address of the dataset. | `string` | 16,564 | `s3://scverse-spatial-eu-central-1/.lamindb/7q6h5acppM7SuuOq....` |  |
| `card_url` | Page of the dataset in the Lamin instance. | `string` | 16,564 | `https://lamin.ai/scverse/spatialdata-db/artifact/7q6h5acppM7...` |  |
| `size_bytes` | Size of the dataset in bytes. | `Int64` | 16,564 | `300386023` | range |
| `published_at` | Time at which this version was published. | `string` | 16,564 | `2026-10-23T02:02:55.123554+00:00` |  |
| `slug` | Name of the dataset's page on the website. | `string` | 16,564 | `10x-xenium-skin-of-body-7q6h5acppm7suuoq0000` |  |
| `title` | Title of the sample or study in its source. | `string` | 16,564 | `Spatial transcriptomics reveals dysfunctional lipid metaboli...` |  |
| `pathological` | True when the sample comes from diseased tissue. | `boolean` | 13,307 | `False` |  |
| `low_obs` | True when the main table has fewer than 100 rows. | `boolean` | 16,558 | `False` |  |
| `review_status` | `under_review` when a question about the metadata is open. | `string` | 930 | `under_review` |  |
| `review_reason` | The open questions, as text. | `string` | 930 | `disease not stated in the GEO sample characteristics (scaffo...` |  |
| `review_reasons` | The open questions, as a list. | `list[string]` | 930 | `['disease not stated in the GEO sample characteristics (scaf...` |  |
| `review_classes` | Class of each open question. | `list[string]` | 0 |  |  |
| `n_cells` | Number of cells reported by the instrument (Atera). | `Int64` | 4 | `485985` | range |
| `median_transcripts_per_cell` | Median number of transcripts per cell. | `Float64` | 10,681 | `75.0` | range |
| `median_genes_per_cell` | Median number of genes per cell. | `Float64` | 10,681 | `23.0` | range |
| `decoded_transcripts` | Number of decoded transcripts reported by the instrument. | `Int64` | 4 | `3755934427` | range |
| `imaged_area` | Imaged area in µm². | `Float64` | 4 | `88637558.05605203` | range |
| `onboard_version` | Version of the instrument software. | `string` | 4 | `1.1.1` |  |
| `panel` | Name of the gene panel. | `string` | 78 | `Xenium Human Multi-Tissue and Cancer Panel` |  |
| `product` | Product name of the technology. | `string` | 16,564 | `In Situ Gene Expression` |  |
| `modality` | Main measured molecule type. | `string` | 16,564 | `RNA` |  |
| `modalities` | All measured molecule types. | `list[string]` | 16,564 | `['RNA']` | facet |
| `biomaterial_type` | Kind of material, for example a specimen from an organism or a cell line. | `string` | 16,564 | `Specimen from Organism` |  |
| `chemistry_version` | Version of the reagent kit. | `string` | 11,160 | `Visium v1` |  |
| `staining_method` | Stains of the images. | `list[string]` | 5,351 | `['Antibodies']` |  |
| `preservation_method` | How the tissue was preserved, for example fresh frozen or FFPE. | `string` | 1,618 | `Fresh Frozen` | facet |
| `hne_image` | True when the dataset has an H&E image. | `boolean` | 12,664 | `False` | facet |
| `if_image` | True when the dataset has an immunofluorescence image. | `boolean` | 6,749 | `False` | facet |
| `ftu_annotation` | True when the deposit annotates functional tissue units. | `boolean` | 1,136 | `False` |  |
| `mpp` | Image resolution in µm per pixel. | `Float64` | 6,436 | `4.378339395715237` | range |
| `image_width` | Width of the largest image in pixels. | `Int64` | 5,599 | `2000` | range |
| `image_height` | Height of the largest image in pixels. | `Int64` | 5,599 | `1919` | range |
| `magnification` | Objective magnification of the image. | `string` | 1,950 | `other` | facet |
| `sdata_repr` | Text summary of the dataset's elements. | `string` | 15,810 | see the data overview |  |
| `n_transcripts` | Number of transcripts (rows of the points element). | `Int64` | 2,758 | `1814861` | range |
| `capture_area` | Capture area size of Visium HD, which sets the bin grid. | `string` | 210 | `6.5 mm` |  |
| `capture_area_source` | Where `capture_area` comes from: `stated` or `inferred`. | `string` | 0 |  |  |
| `image_channels` | Channel names of the images; `RGB` for H&E or brightfield. | `list[string]` | 13,577 | `['DAPI']` |  |
| `publication_date` | Date on which the source made the data public. Cite with `publication_year`. | `string` | 15,656 | `2025-12-03` |  |
| `doi` | DOI of the paper or deposit. | `string` | 12,673 | `10.1172/jci.insight.198021` | facet |
| `pmid` | PubMed id of the paper. | `string` | 4,830 | `41533516` |  |
| `publication_year` | Year of the paper that describes the dataset. | `string` | 8,422 | `2026` |  |
| `publication_verify_status` | Whether the paper was checked: `verified`, `provisional` or `no_associated_publication`. | `string` | 16,564 | `no_associated_publication` |  |
| `sample_id` | Sample id in the source. | `string` | 15,815 | `GSM9079614` |  |
| `donor_id` | Donor id in the source. | `string` | 1,468 | `Br5228` |  |
| `database_version` | Version of the spatialdata-db schemas that the dataset was registered with. | `string` | 15,887 | `0.0.22` |  |
| `sddb_id` | Id of the source record. It's not the registry id of the dataset. | `string` | 16,564 | `GSM9079614` |  |
| `disease_details` | Details on the disease, as text. | `string` | 0 |  |  |
| `default_table` | Name of the main table. | `string` | 15,887 | `table` |  |
| `dataset_url` | Address of the source page. | `string` | 15,815 | `https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE301280` |  |
| `collections` | Collections the dataset belongs to. | `list[string]` | 13,189 | `['geo-gse333974']` | facet |
| `sample_title` | Title of the sample in its source. | `string` | 3,903 | `MBv_083_BD_F` |  |
| `timepoint` | Time point as written in the source. | `string` | 1,000 | `5 years` |  |
| `timepoint_kind` | Kind of time point, for example days after injury or age. | `string` | 1,000 | `age` |  |
| `timepoint_days` | Time point in days. | `Float64` | 591 | `1826.25` | range |
| `treatment` | Treatment of the sample. | `string` | 1,403 | `BD` |  |
| `genotype` | Genotype of the sample. | `string` | 1,231 | `PDAC` |  |
| `condition` | Condition of the sample, for example control or disease. | `string` | 1,532 | `non-affected` |  |
| `obs_unit` | What a row of the main table is: `cells`, `spots`, `bins` or `pixels`. | `string` | 15,997 | `cells` |  |
| `observation_unit` | The same in the vocabulary of spatialdata-io. | `string` | 16,002 | `cell` |  |
| `unit_size_um` | Spot diameter or bin side in µm. | `Float64` | 6,399 | `55.0` | range |
| `observation_unit_source` | Where `observation_unit` comes from. | `string` | 16,002 | `technology_map` |  |
| `segmentation_source` | Who segmented the cells: `depositor`, `vendor` or `spatialdata-db`. | `string` | 9,089 | `vendor` |  |
| `segmentation_method` | Method, when spatialdata-db segmented the cells. | `string` | 398 | `Cellpose-SAM (cellpose 4.2.1.1, cpsam)` |  |
| `same_section_group` | Group of datasets from the same tissue section. | `string` | 189 | `Db9fRR4t3hAbI8010000` |  |
| `same_section_relation` | How the dataset relates to its group, for example a re-release. | `string` | 189 | `relisted_source` |  |
| `same_section_release` | Space Ranger release of the library. | `string` | 61 | `Space Ranger 4.0.1` |  |
| `same_section_panel_of` | Groups of other libraries on the same section. | `list[string]` | 13 | `['9uSLkVWyGveIrar10000']` |  |
| `source` | Source of the dataset (prefix of `study_id`). The client adds it on load. | `string` | 16,559 | `geo` | facet |
