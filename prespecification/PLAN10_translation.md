# PLAN10 — additional exploratory analyses (written 14-12-2026) — English translation
Original language: Vietnamese. The original file (not included; available from the author on request) has SHA-256 189dad608ae3ede81fa3f5047447b93a8e81cfd6da6bfa58be29063146b06d7a, recorded before `code/p11_plan10.py` was run. This translation is not the hashed file. Internal stage labels of the original are replaced by descriptive names.

The SHA-256 hash of the original was recorded before running `code/p11_plan10.py`; the script checks the hash and stops if the file was changed.
All results below are **exploratory**: the plan was written after the results of the convention study had been seen, on data that had already been downloaded. There are no decision thresholds, and the main results of the convention study are not changed. Only the local data cache and the result files of the convention study are read; no network requests.

## Inputs
- `P10/p10_spec_curve.csv`, `P10/p10_platform_vs_recomputed.csv`, `P10/p10_groups.csv`, `P10/p10_resolution_10s.csv`, `P10/p10_channel_audit.csv`, `P10/p10_r0_summary.json`, `P10/p10_gate_summary.json`.
- Platform statistics table (cache): fields `combined_heat_kwh`, `combined_elec_kwh`, `cooling_heat_kwh`, `cooling_elec_kwh`, `combined_cop`, `from_energy_feeds_heat_kwh`, `from_energy_feeds_elec_kwh`.
- 5-minute series (npz) for A2 and G; `systems.json` for the heat meter brand.

## A. Systems with cooling periods (group C)
A1. A valid heating SPF that does not subtract cooling output from heating output:
- from the platform table: SPF_heat = (combined_heat − cooling_heat) / (combined_elec − cooling_elec);
- cross-check from the series: SPF_heat_series = (H_R0 + cooling_heat) / (E_R0 − cooling_elec).
Report for group C (analysis year, second period): median and quartiles of published SPF − SPF_heat; median |SPF_heat_series − SPF_heat|; system 163; number of systems with SPF_heat < 1.5. Compare with the difference published SPF − R0. The value 0.60 is kept only if it remains correct under this definition.
A2. Seasonal check: share of negative heat (5-minute series, analysis window) falling in May–September; median in group C against air-source systems outside group C.
A3. Sensitivity to the group C threshold: 0.5 %, 1 %, 2 %, 5 % cooling-mode heat share. For each threshold: number of group C systems; on the remaining systems: median register shift, median clipping shift, median range without the standby choice, share reproduced within 0.001 and share differing by more than 0.10.

## B. Register contrast
On systems outside group C, for each period:
B1. Split ln(SPF_reg/SPF_R0) = ln(H_reg/H_R0) − ln(E_reg/E_R0); report median and P25–P75 of the heat part and the electricity part, and their contribution to the median.
B2. Heat part against clipped heat (5 minutes, whole year, same window): ln(H_reg/H_clip). Electricity part against electricity scaled by coverage: ln(E_reg/E_scale).
B3. Spearman correlation and R² (OLS) between the heat part ln(H_reg/H_R0) and the annual share of negative heat at 5 minutes, (H_clip − H_R0)/H_R0.
B4. Stratification by heat meter brand (first word of the heat_meter field), brands with ≥ 10 systems: median register contrast and heat part.
B5. Number of systems whose register value was set aside (factor > 1.5) and with no register value.

## C. Same time window
On systems with 10-second data, outside group C: (i) annual register contrast and annual 5-minute clipping effect (same annual window); (ii) 4-week clipping effect at 5 minutes and at 10 seconds (same 4 weeks). Median ratio 10 seconds / 5 minutes over the 4 weeks. Estimate under an assumption: annual clipping effect at 10 seconds = annual effect at 5 minutes × the system's ratio; compare with the register contrast (median residual, Spearman). State the assumption; if the residual is not zero, write "not explained".
Record the months of the 4 weeks and the rule used to select the 30 systems (from `code/p1_sample.py`).

## D. Rank intervals
Compute u by the linear formula u = r·s/c for r = 10 % and 5 %, next to u interpolated from the simulation curve (value in use).

## E. Second period
Second period, outside group C: split systems shared with the analysis year and new systems. For each set: n, median register shift, clipping shift, standby exclusion shift, range without the standby choice.

## F. Systems differing by more than 0.10 outside group C
List per period: id, published SPF − R0, sign, cooling heat share, share of missing data.

## G. Operating-condition map on the reported sample
Recompute from the 5-minute series, running steps (valid temperatures and heat, heat > 0, electricity > 0), the distribution of heat by ΔT (0.5 K bins) for systems outside group C and for all 203 systems; check that the share below 3 K matches the values of the convention study (35.3 % and 35.7 %). Redraw the figure on systems outside group C.

## H. Conversion
Relative effect (% of the median R0 SPF) for registers, clipping and standby exclusion. Change in annual electricity for a system with the median annual heat: ΔE = H/SPF − H/(SPF + Δ). Share of the register contrast in the gap 3.86 − 2.81 reported in the literature (literature values, not measurements of this study).

## Outputs
`P11/p11_plan10.json`, `P11/p11_coolgroup.csv`, `P11/p11_register_decomp.csv`, `P11/p11_dT_bins_body.csv`. Every number used in the manuscript passes through `numbers_v11.json`, labelled "exploratory (PLAN10)".
