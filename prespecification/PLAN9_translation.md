# PLAN9 — N08 P10 step 2 · Recomputation of the platform-SPF-based numbers on the R0 baseline and separation of the cooling group · written before computation (12-12-2026) — English translation
Original language: Vietnamese. The original file (not included; available from the author on request) has SHA-256 1a2e00f0511e269492a34779be9e937b520c083b28175365c3ca74f4267ad3f1, recorded at 2026-12-12T15:44:19+07:00. This translation is not the hashed file.

Cache only. Python virtual environment. Code `code/p10_r0.py` (written after hashing). Seeds: reuse the seed of the original code for each quantity (P2: 20261130 + offset; E1: 20261201+101; E12/E13: 20261201…), system bootstrap with 2000 resamples.

## 0. Known before hashing (code read; no new numbers computed)
- Public code of the emoncms app `myheatpump` (github.com/emoncms/app, commit `6a192324b89af64aa2f65e3c4499bf07fe97a54f`, 2026-12-04, file `apps/OpenEnergyMonitor/myheatpump/myheatpump_process.php`): (i) `calculate_window_cops`: integrates signed heat, elec/heat pairs non-null and elec ≥ 0, at 10 s steps for a one-day window; (ii) samples with a cooling flag (feed `heatpump_cooling`, or `auto_detect_cooling` when enabled in the configuration: within the day negative heat × 4 ≥ positive heat, negative-heat run > 300 s) are **sign-inverted** and added to `heat_kwh` of `combined`; (iii) `remove_null_values` fills gaps < 900 s with the preceding value; (iv) `process_defrosts` → `combined_cooling_kwh` = total negative heat in the day (no distinction between defrost and cooling); (v) `from_energy_feeds` = difference of the cumulative register between start and end of day. The code version in use when the platform computed the cached tables (2025–2026) may differ from this commit: stated explicitly in the paper.
- Gate (PLAN8): the tail |SPF_platform − SPF_R0| > 0.10 comprises 14 V1 systems / 38 S0 systems, with a high negative-heat share (5–80 %).

## 1. System groups
- **Group C (cooling according to the platform):** `cooling_heat_kwh` / `combined_heat_kwh` > 1 % in the statistics table of the same window (V1: table 2024-12→2025-11; S0: last365). In this group the platform SPF includes sign-inverted cooling heat, and SPF R0 (heating only, signed) may be unphysical.
- **Unphysical flag:** SPF_R0 < 1.5 or > 8 (each system listed).
- **Body:** systems not in C. All body distribution statistics of v10 are computed on the body. Group C is reported separately (number of systems, platform SPF, SPF R0, register, negative-heat share). Report the overlap between C and the tail > 0.10.
- Mechanism check: on the body, SD and robust SD of SPF_platform − SPF_R0; on C, compare `combined_heat_kwh` with R0 heat + 2·`cooling_heat_kwh` (descriptive, no threshold).

## 2. Quantities to recompute (V1, body, SPF = SPF_R0)
a. **Operating-condition map** (independent of the SPF level; weight = positive heat of running steps, as in the platform-SPF-based analysis): median ΔT_w (`dTwMed`), heat share < 3 K (`HtwoEst`), < 2 K (`binLtTwo`), negative heat / positive heat (`regDefrost`), coverage by source (`eTwoUnion`), heat share < 3 K within the OEM box (`eTwoLtThreeOem`), pre-specified coverage (`covPre`). Computed on all 203 systems and on the body. R0 variant: denominator = net (signed) heat for `HtwoEst`.
b. **Error budget** (median of the per-system 95 % half-width): `hwAmid`, `hwAone`, `hwBbre`, `hwBoem`, `hwBpool`, `hwBpoolOne`, `eOneHwFull`, `inServHw`.
c. **Rank intervals and pairs**: `HthreeA`, `HthreeBbre`, `HthreePool`, `HthreeOem`, `eOneFracFull`, `HfourBbre`, `HfourA`, `eOneUnresFull`, `inServRank`, `inServUnres`; `spfMed`, `spfQone`, `spfQthree`; `sTwo` (1/KDE at the median), `cTwo` (fit through the origin on the E12 'normal' curve, u = 0.02…0.40), `uTen`, `uFive` (E12 interpolation).
d. **Idle ΔT signature**: the inputs (flowT, returnT, flowrate, elec, outdoor temperature) do not involve the sign of heat → checked by reading the code of `p7b_gate.py`; report the platform_basis numbers again on the full estimable set and on its intersection with the body (median δ, half-vs-half, |δ·W|).
e. **Convention study on the body** (V1, S0): median range and share ≥ 0.10 (13 specifications; without d; integration only without d), the Δs (median, CI), SD and robust SD of platform − R0, main rank shift.

## 3. Comparison table
`P10/p10_r0_vs_platform_basis.csv`: macro, platform_basis value, R0-body value, relative difference, flag |difference| > 5 %. Any number > 5 % is stated in the report. The v10 manuscript uses only R0-body numbers (or the full set when the quantity is independent of SPF and PLAN9 says so); no mixing.

## 4. Outputs
`p10_r0_summary.json`, `p10_r0_vs_platform_basis.csv`, `p10_groups.csv` (group C, unphysical flag, tail), `p10_body_conventions.json`.
