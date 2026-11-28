---
name: wcofs-fetcher
description: Inventory, estimate, download, resume and validate historical NOAA WCOFS native ROMS nowcast temperature, salinity and sea level. Preserve three-dimensional coordinates, wet masks and provenance for regional-ocean initialization and T/S boundary preparation.
---

# WCOFS Fetcher

Use `scripts/wcofs_fetcher.py` for model-neutral historical WCOFS T/S and sea level. This first version supports native three-hourly nowcast `fields` from NOAA's historical AWS archive; it does not substitute forecast files or other models for missing records.

1. Write a `wcofs_request_v1` with UTC `start` inclusive, `end` exclusive, `bbox` [west,south,east,north], and `variables` selected from `temp`, `salt`, `zeta`. Endpoints must lie on the three-hour UTC grid. Add bracketing endpoints explicitly when preparing a downstream boundary.
2. Run `inventory --request request.json --run-dir RUN`, then `plan --run-dir RUN`. Inventory includes directory metadata; filename valid times remain provisional until decoded from the downloaded `ocean_time`.
3. Inspect the complete coverage and exact full-object byte estimate. `fetch --run-dir RUN` requires at least twice the uncommitted object bytes in free space. `--max-files 1` makes a bounded live smoke test; repeat to resume. Existing committed files are hash-checked. Different/corrupt committed data fail visibly. An interrupted partial file is checked against source metadata and resumed with HTTP Range, then validated before publication.
4. Run `inspect --file PATH`, `extract --run-dir RUN`, and `health --run-dir RUN`. Only complete native records and a verified extraction pass health. Extraction preserves the rectangular native curvilinear grid, original scalar values and masks, source vertical coordinates, metadata and time units. It adds physical `z_rho`/`z_w` coordinates; no ADCIRC interpolation or source-temperature conversion occurs here.

Install `references/requirements.txt` into an isolated Python 3.11+ environment. Run `scripts/selftest_wcofs.py` and the standard skill validator before publishing changes. Keep all requests, downloaded files, plots and logs outside the skill.

Read [source interpretation](references/source_interpretation.md) before using the data. WCOFS assimilates HF-radar currents, so comparisons with radar using WCOFS-derived inputs are not fully independent. Preserve that qualification. A completed WCOFS data acquisition does not validate any downstream model initialization or boundary forcing.

```text
python scripts/wcofs_fetcher.py inventory --request request.json --run-dir RUN
python scripts/wcofs_fetcher.py plan --run-dir RUN
python scripts/wcofs_fetcher.py fetch --run-dir RUN --max-files 1
python scripts/wcofs_fetcher.py fetch --run-dir RUN
python scripts/wcofs_fetcher.py extract --run-dir RUN
python scripts/wcofs_fetcher.py health --run-dir RUN
```
