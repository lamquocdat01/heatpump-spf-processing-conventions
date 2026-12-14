# Processing conventions and field heat pump SPF

Code, derived tables and analysis plans for the manuscript *Same meters, different numbers: how processing conventions shift field-measured heat pump performance factors and programme comparisons*.

## Data
Raw monitoring data are **not** included. They are public on HeatpumpMonitor.org under CC BY 4.0 and can be downloaded again with `code/b2_fetch.py`, `code/p2_fetch.py` and `code/p1_fetch10s.py` (at least 1.2 s between requests, honest user agent). The contributors of HeatpumpMonitor.org and the OpenEnergyMonitor community are gratefully acknowledged.
Hourly outdoor temperatures for the idle-state signature come from the Open-Meteo Historical Weather API (CC BY 4.0), requested with locations rounded to 0.1 degree (`code/p7b_weather.py`).
The platform's processing was read from the open source of the emoncms app module, commit `6a192324b89af64aa2f65e3c4499bf07fe97a54f` (`apps/OpenEnergyMonitor/myheatpump/myheatpump_process.php`), and of heatpumpmonitor.org.
Scripts that download or read the cached series take the cache folder from the environment variable `HPM_DATA` (default `hpm_cache`).

## Layout
- `code/` — analysis scripts.
  - Download and aggregation: `hpm_common.py`, `b2_fetch.py`, `p2_fetch.py`, `p1_fetch10s.py`, `p1_sample.py`, `p2_ids.py`, `b3_compute.py`, `p1_agg.py`, `p2_agg.py`.
  - Operating conditions and metering error (Online Resource 1): `p2_e1.py`, `p1_layerB_fit.py`, `p1_mc.py`, `p2_mc.py`, `p3_metering_checks.py`.
  - Idle-state signature (Online Resource 1): `p7_zero_check.py`, `p7b_weather.py`, `p7b_gate.py`, `p7b_summary.py`.
  - Processing conventions: `p10_gate.py` (13 specifications on both periods, 10-second comparison, channel checks; first analysis plan), `p10_posthoc.py`, `p10_r0.py` (systems with cooling periods, signed-integration reference, metering results on that reference; second plan).
  - Exploratory analyses of the third plan: `p11_plan10.py` (heating SPF of systems with cooling periods, threshold sensitivity, split of the register contrast into heat and electricity, same-window comparison, second-period split, operating-condition map on heating-only systems).
  - `p11_v11_numbers.py` builds every number of the manuscript and Online Resource 1 (`paper/numbers.tex`), the macro-only tables and the figures from the derived tables in `data/`. Scripts that only checked or assembled the submission package are not included.
- `data/P10/` — derived tables of the convention study: specification curve per system, groups and published-versus-recomputed SPF, results on heating-only systems, metering results with the signed reference, 10-second comparison, channel checks, variance decomposition and rank shifts; `carried_values_v10.json` holds values carried from the operating-condition, bench-model and idle-signature stages.
- `data/P11/` — derived tables of the exploratory analyses; `numbers_v11.json` holds every number of the manuscript with its source file, key and label (convention study, exploratory, literature value or constant).
- `data/inputs/` — per-system tables and summaries from the operating-condition, bench-model and idle-signature stages.
- `prespecification/` — English translations of the three analysis plans, with the SHA-256 hash of each original (Vietnamese) file. The hashes were recorded locally on data that had already been downloaded; they are not a preregistration. The originals are available from the author on request.
- `bench/` — digitised bench data with sources.
- `paper/` — LaTeX source of the anonymised manuscript (`main.tex`) and of Online Resource 1 (`esm.tex`).

## Reproduce
Python 3.11 with numpy, pandas, scipy, statsmodels and matplotlib.
From the derived tables only: `python code/p11_v11_numbers.py` rebuilds `paper/numbers.tex`, the tables and the figures (it writes `data/P11/numbers_v11.json` and `data/P11/NUMBER_TRACE_v11.md`). Then, in `paper/`: `pdflatex main && bibtex main && pdflatex main && pdflatex main`, and the same for `esm`. The bibliography uses the `apacite` package (`natbibapa`).
The other scripts read the cached series under `HPM_DATA` and write to stage folders (`P1/`, `P2/`, `P3/`, `P10/`, `P11/`) next to `code/`.

## Licence
Code: MIT (see `LICENSE`). Derived tables: CC BY 4.0, as the source data.
