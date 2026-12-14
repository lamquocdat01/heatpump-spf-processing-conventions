# PLAN8 — N08 P10 · Gate for idea B (processing conventions) · written before computation (12-12-2026) — English translation
Original language: Vietnamese. The original file (not included; available from the author on request) has SHA-256 b1622cb5db667e9a5e3efdae361fd8196cf7296ae49cfaad274389036f1f5c33, recorded at 2026-12-12T14:48:41+07:00. This translation is not the hashed file.

Uses only the cache `$HPM_DATA\` (0 requests to HeatpumpMonitor). Python virtual environment. Bootstrap seed 20261212, 2000 resamples, resampling by system. All P10 numbers carry the label *convention study (PLAN8)*. This file is hashed with SHA-256 before running `code/p10_gate.py` (the code is written after hashing; every deviation from PLAN8 is recorded in the "Deviations from plan" section of the report).

## 0. Information known before hashing (code/metadata read only; no SPF computed yet)
- Platform SPF V1 = `combined_cop` of `/system/stats?start=2024-12-01&end=2025-11-01` (cached). According to the cached HeatpumpMonitor source code (`system_stats_model.php::get`), the window is `timestamp >= 2024-12-01 00:00 Europe/London` and `< 2025-11-01 + 1 month` = 2025-12-01 00:00 London, i.e. it coincides exactly with the V1 grid (2024-12-01 → 2025-12-01 UTC; in winter GMT = UTC). The platform total is the sum of daily rows; the daily rows are computed by the emoncms app `processdaily` from the source data (the code of this app is **not** in the cache: how the platform handles negative heat, missing steps and resolution is UNVERIFIED).
- Platform SPF S0 = `combined_cop` of `/system/stats/last365`, downloaded 2026-11-30 16:48 ICT. According to `load_and_process_cli.php::process_rolling_stats`: end = London midnight of the processing day + 1 day, start = end − 365 days. If processed on 30-11-2026 (London time), the window = 2025-12-01 → 2026-12-01 London. The S0 cache grid = 2025-11-30 00:00 → 2026-11-30 00:00 UTC. Common window = 2025-12-01 → 2026-11-30 (364 days); the platform additionally includes the day 30-11-2026, which the cache does not have (residual, cannot be removed).
- E9 (P3c, `P3/checks_E9.json`): SD 0.163 of (platform SPF − `spf_series`) on V1; `spf_series` = Σ max(heat,0) / Σ max(elec,0) over all finite steps of each channel, V1 5-minute grid.
- `from_energy_feeds_heat_kwh` / `_elec_kwh` are present in both statistics tables (annual totals over the same platform window). There is no register series.

## 1. System sets
- **V1** (main): 203 systems with `status == OK` in `P2/e1_v1_by_system.csv`; series `ts_v1_npz`. Window 2024-12-01 → 2025-12-01 UTC.
- **S0** (replication): 355 systems with `status == OK` in `s0/dt_energy_weighted_by_system.csv`; series `ts_npz`. Computation window = common window 2025-12-01 → 2026-11-30 UTC (window matched for every specification; the full-window version is also reported for section 5).
- **10 s**: V1 30 systems × 4 weeks (`ts_v1_10s`, weeks starting 2025-01-13, 04-14, 07-14, 10-13); S0 30 systems × 4 weeks (`ts_p1_10s`, 2026-01-12, 04-13, 07-13, 10-12). Reported separately.
- A system is excluded from a specification when the denominator ≤ 0 or the numerator ≤ 0; the number of excluded systems is recorded.

## 2. Processing choices (on the 5-minute grid; heat, elec are step-mean power, W)
Order of application: a → c → d. Energy = Σ P·300 s / 3.6e6.
- **a. Negative heat**: `signed` (keep the sign) · `clip` (max(heat,0) per step; emulates a heat-only register).
- **c. Missing steps**: `drop` (keep only steps where both heat and elec are finite, shared by numerator and denominator) · `interp` (linear interpolation in time per channel, interior gaps only (`limit_area='inside'`); the remaining missing parts at both ends are handled as in `drop`) · `scale` (each channel is summed over its own finite steps, then multiplied by N_steps / N_finite of that channel).
- **d. Standby electricity**: `incl` (count all electricity) · `excl` (electricity = 0 on steps where the compressor is off, off defined as elec ≤ 100 W; heat unchanged). Thresholds 50 / 200 W reported as sensitivity only.
- **b. Energy source**: `integ` (integration of 5-minute power, 12 combinations a×c×d) · `register` (SPF = `from_energy_feeds_heat_kwh / from_energy_feeds_elec_kwh` from the platform statistics table for the same window). The register does not take choices a, c, d → 13th specification, one value per system. The `register` specification is accepted only when both kWh > 0 and |ln(SPF_register / SPF_R0)| ≤ ln 1.5 (outside that range it is a raw channel error, moved to section D and counted separately).
- **Reference specification R0** = (integ, signed, drop, incl).
- **e. Resolution** (10 s set): compute the 12 combinations a×c×d for each week at 10 s and at 5 minutes (5 minutes taken from the npz of the same system, same 7 days); system SPF = pooled over the 4 weeks. Output: SPF(10 s) − SPF(5 min) by specification. Not included in the main variance decomposition.

## 3. Quantities
1. **Within-system range** r_i = max − min SPF over the specifications available for system i (13 if a valid register exists, otherwise 12). Also report r_i over the 12 integ specifications only.
2. **Systematic shift of each choice** (other choices held at R0): Δa = clip − signed; Δb = register − R0; Δc1 = interp − drop; Δc2 = scale − drop; Δd = excl − incl. Fleet median + 95 % CI by system bootstrap.
3. **Within-system variance decomposition** (per system): total SS over the 13 (or 12) specifications = SS_b (between the register group and the group of 12 integ) + within the group of 12: SS_a, SS_c, SS_d (main effects, balanced 2×3×2 factorial design) + SS_interaction. Fleet share = Σ_i SS_factor / Σ_i SS_total; plus the median per-system share. No threshold subtracted.
4. **Rank shift**: rank (SPF descending) under each specification vs R0: Spearman, median |Δrank|, p90, share of systems shifting ≥ 10 ranks, number of systems changing top quartile.
5. **Platform vs recomputed** (V1 main; S0 replication). D = SPF_platform − SPF_recomputed. Sequential chain, each step changes one thing:
   - S_E9: E9 definition (clip, each channel over its own finite steps, no scaling), full cache window → SD_0 (V1 must reproduce 0.163 ± 0.002).
   - S_W: as S_E9 but with the window matched to the platform (V1: identical, so S_W = S_E9; S0: common window) → **SD_W (criterion 3)**.
   - S_a: change clip → signed. S_c: change to `drop`. S_d: keep `incl` (already incl; no change) → step d is only recorded.
   - S_best: for each system, the integ specification closest to the platform SPF (oracle, optimistic) → SD_best.
   - S_reg: register.
   Report the share of SD² explained at each step = (SD²_before − SD²_after)/SD_0², residual = SD²_final/SD_0². Decompose ln D into a heat part and an electricity part: ln(H_p/H_s) − ln(E_p/E_s), with H_p, E_p = `combined_heat_kwh`, `combined_elec_kwh`.
6. **CI**: system bootstrap for the median r_i, the share r_i ≥ 0.10, the Δs, SD_W.

## 4. Thresholds (fixed in advance; interpretation stated explicitly)
- **PASS** if all three hold on V1:
  (1) median r_i ≥ 0.05 **and** ≥ 25 % of systems have r_i ≥ 0.10;
  (2) at least one of Δa, Δb, Δc1, Δc2, Δd has |median| ≥ 0.05 **and** a 95 % CI not containing 0, **and** on S0 the same choice has a median of the same sign with a 95 % CI not containing 0;
  (3) SD_W ≥ 0.08.
  Additionally: if (1) or (3) passes on V1 but fails on S0 → downgrade to **GREY**.
- **FAIL** if on V1: r_i < 0.03 in ≥ 90 % of systems, **or** SD_W < 0.04.
- Otherwise: **GREY**.
- FAIL or GREY → stop; step 2 is not carried out.
- The five comparisons in (2) are not corrected for multiple comparisons; this is stated explicitly in the report.

## 5. Support for idea D (descriptive, no thresholds; V1 and S0)
- **D1 channel balance factor** k = heat / (q·ρc_p·ΔT) (ρc_p = 4186 kJ/(m³·K), water approximation; unit of q per `p1_agg.flow_unit`), median over steps with heat > 500 W, ΔT > 2 K, q > 0. Flag: unit not identified, or k outside [0.85; 1.10]. SPF shift = SPF computed with heat q·ρc_p·ΔT − SPF_R0 (only systems with q).
- **D2 positive heat while the compressor is off**: share of annual positive heat on steps with elec ≤ 100 W, excluding the 3 steps (15 minutes) immediately after a running step. Flag: > 2 % of annual heat. SPF shift = remove that heat.
- **D3 defrost without negative heat**: systems whose `hp_type` contains "Air", with running steps in months 12–2, and Σ|negative heat| / Σ positive heat < 0.1 %. Estimated SPF shift = −SPF_R0 × (median negative-heat ratio of unflagged Air systems).
- **D4 channel-balance step change**: monthly k (months with ≥ 200 valid steps); flag if there exists a cut point where the median k of the 2 following months deviates by > 10 % from the 2 preceding months. SPF shift = SPF if k of the later segment is normalised to the earlier segment − SPF_R0. There is no meter-replacement history, so this is a "candidate configuration/meter change".
- Report: share of systems flagged for each type, systems with ≥ 1 flag, median and p90 of |SPF shift| among flagged systems. Registers excluded for deviation > ln 1.5 are reported alongside.

## 6. Outputs (in `P10\`)
`p10_spec_curve.csv` (cohort × id × spec), `p10_variance_decomp.csv`, `p10_rank_shift.csv`, `p10_platform_vs_recomputed.csv` (+ `_summary`), `p10_resolution_10s.csv`, `p10_channel_audit.csv`, `p10_gate_summary.json` (all criterion numbers + CI), `figs/` (specification curve, range, decomposition), `P10_GATE_B_REPORT_N08.md`. Code: `code/p10_gate.py` (existing code not modified; import only).

## 7. Cap
3 machine-hours. If the cap is exceeded, stop with what has been computed and report GREY for the part not computed.
