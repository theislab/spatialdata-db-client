# The DB stack

The client reads a published **catalog** (one row per dataset) and then copies the
SpatialData stores it points to, or only some of their elements, to a local cache. It doesn't read them
lazily from S3. This page explains what you can rely on.

:::{note}
Public downloads are paused for maintenance. The catalog and the [website]({{ site_url }}) still work.
:::

## Release catalogs

Catalogs are published as dated releases named `catalog-YYYY-MM-DD`.
`sddb.Catalog()` reads the latest; pin an older one with the `version=` argument:

```python
import sddb

cat = sddb.Catalog()                      # latest release
cat = sddb.Catalog(version="2026-11-26")  # catalog-2026-11-26
```

## Validation status and tiers

Every row has a `validation_status`; queries keep only `"pass"` rows by default
(`validation=None` disables the filter). Rows also carry a `tier`: `gold`, `silver` or `bronze`,
from most to least curated. Some rows have no tier assigned yet. Not every tier is populated in every release. In the release of 2026-11-26 only silver and bronze exist, with 4,649 silver and 11,908 bronze datasets, and 7 datasets have no tier. `query(tier="gold")` raises a `ValueError` on that release.

In the current catalog every dataset passes validation, so the `validation` filter changes nothing yet. Filter on `tier` (`silver`, `bronze`) for quality.

```python
silver = cat.query(tier="silver")
```

## Licenses

Datasets keep their original license, in the `license` column. Two boolean columns make
filtering easy: `license_noncommercial` (use is restricted to non-commercial work) and
`license_redistributable` (the license allows redistribution; false when the license is unknown). Check them before reusing data
in a product or republishing it. `query(noncommercial=False)` keeps only datasets with a known
license that allows commercial use; see {doc}`../tutorials/04_citations_and_licences`.

## Where the bytes live

Each row's `zarr_url` points to a SpatialData Zarr store on S3. The stores are public, but downloads are paused
at the moment. Stores are registered in the Lamin instance
[scverse/spatialdata-db](https://lamin.ai/scverse/spatialdata-db). Remote stores are copied to the local cache once, then reused:

```python
hits = cat.query(technology="Visium", tissue="lung")
smallest = min(hits, key=lambda ds: ds.size_bytes)
sdata = smallest.to_sdata()  # about 7 MB
```

## Versioning and drift

A dataset uid pins a specific version, but the DB does not yet keep old store bytes. When a dataset
is republished, its store is replaced. `freeze()` records exactly which versions you used and the sha256 of the
catalog file. `check_updates()` lists members a newer version supersedes, and `download(..., pin_versions=True)`
keeps your own copy.

`verify()` does two checks. First, it fetches the catalog file again and raises `CatalogChangedError` when a dated
release was modified after the freeze, or `CatalogUnavailableError` when the file can't be fetched. A cohort
from `catalog-latest` is checked against the dated release it resolved to, and only warns when it has no
release recorded. Second, `verify()` raises `CohortDriftError` for every member whose `zarr_url` no longer exists. The
`zarr_url` names the 16-character stem of the uid and carries no version, so a republished store still resolves
and `verify()` doesn't notice that its bytes changed. Use `check_updates()` for that.

```python
cohort = cat.query(technology="Visium")
manifest = cohort.freeze()      # exact members + deterministic hash
cohort.verify()                 # raises CohortDriftError if a member's store no longer exists
cohort.check_updates(cat)       # {pinned_uid: current_uid} for members a newer version supersedes
```
