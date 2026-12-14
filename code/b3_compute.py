"""B3: compute energy-weighted ΔT, heat distribution by ΔT, MPE per EN 1434/OIML R 75-1 class 2, bootstrap.
Reads the raw cache $HPM_DATA/ts_raw (no network calls). Writes results to s0/.
MPE formula: OIML R 75-1:2002 §9.2.2 (p. 12) + §9.3.1 (arithmetic sum):
  Ec = 0.5 + dTmin/dT ; Et = 0.5 + 3 dTmin/dT ; Ef(class 2) = min(2 + 0.02 qp/q, 5)   [%]
"""
import json, gzip, sys
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from b2_fetch import cohort, START, END, RAW, DATA

OUT = Path(__file__).resolve().parent.parent / "s0"; OUT.mkdir(exist_ok=True)
STEP = 300; NSTEP = (END - START) // STEP
SEED = 20261130; NBOOT = 2000
DT_FLOOR = 0.5            # ΔT floor when computing MPE (deviation from pre-specification, see report); sensitivity 0.1 / 1.0
BINS = np.arange(-2.0, 20.01, 0.5)
# ΔΘmin per manufacturer: VERIFIED (datasheet) or None (UNVERIFIED -> scenarios 1/2/3 K)
DTMIN_VERIFIED = {"Sontex heat meter (class 2)": 3.0, "Kamstrup heat meter (class 2)": 3.0}
DTMIN_SCEN = [1.0, 2.0, 3.0]
QP_SCEN = [1.5, 2.5]
FEEDS = ["heatpump_flowT", "heatpump_returnT", "heatpump_heat", "heatpump_elec", "heatpump_flowrate", "heatpump_dhw"]


NPZ = DATA / "ts_npz"; NPZ.mkdir(exist_ok=True)


def load(sid):
    """Read the raw cache; save a grid-aligned npz (pure derivative, reproducible from ts_raw)."""
    fz = NPZ / f"{sid}.npz"
    if fz.exists():
        z = np.load(fz)
        return pd.DataFrame({k: z[k] for k in FEEDS}, index=pd.Index(z["t"]))
    df = _load_raw(sid)
    if df is not None:
        np.savez_compressed(fz, t=df.index.to_numpy(), **{k: df[k].to_numpy(dtype=float) for k in FEEDS})
    return df


def _load_raw(sid):
    parts = []
    for h in ("a", "b"):
        f = RAW / f"{sid}_{h}.json.gz"
        if not f.exists():
            return None
        try:
            d = json.load(gzip.open(f, "rt", encoding="utf-8"))
        except (EOFError, OSError, json.JSONDecodeError):
            return None
        if "success" in d:          # server-side error (e.g. 'invalid apikey') -> no data
            return None
        cols = {}
        for k in FEEDS:
            v = d.get(k)
            if isinstance(v, list) and v:
                a = np.array(v, dtype=float)
                cols[k] = pd.Series(a[:, 1], index=a[:, 0].astype(np.int64))
        parts.append(pd.DataFrame(cols))
    df = pd.concat(parts)
    df = df[~df.index.duplicated(keep="first")]
    df = df[(df.index >= START) & (df.index < END)]
    full = pd.Index(np.arange(START, END, STEP, dtype=np.int64))
    df = df.reindex(full)
    for k in FEEDS:
        if k not in df:
            df[k] = np.nan
    return df


def wquant(x, w, qs):
    o = np.argsort(x); x = x[o]; w = w[o]; c = np.cumsum(w) / w.sum()
    return [float(np.interp(q, c, x)) for q in qs]


def mpe_steps(dT, q, dtmin, qp):
    dTf = np.maximum(dT, DT_FLOOR)
    ec = 0.5 + dtmin / dTf; et = 0.5 + 3 * dtmin / dTf
    ef = np.where(np.isfinite(q) & (q > 0), np.minimum(2 + 0.02 * qp / np.where(q > 0, q, 1), 5.0), 2.0)
    return ec + et + ef


def main():
    D, counts, ids = cohort()
    S = pd.DataFrame(json.load(open(DATA / "stats_last365.json", encoding="utf-8"))).T
    S.index = S.index.astype(int)
    rows, hist_rows, mpe_rows, step_store = [], [], [], {}
    for sid in ids:
        df = load(sid)
        if df is None:
            rows.append({"id": sid, "status": "API_ERROR" if (RAW / f"{sid}_a.json.gz").exists() else "NO_DATA",
                         "heat_meter": D.loc[sid].heat_meter}); continue
        valid = df[["heatpump_flowT", "heatpump_returnT", "heatpump_heat"]].notna().all(axis=1)
        miss = 1 - valid.mean()
        run = valid & (df.heatpump_heat > 0) & (df.heatpump_elec > 0)
        r = df[run]
        dT = (r.heatpump_flowT - r.heatpump_returnT).to_numpy()
        E = (r.heatpump_heat.to_numpy() * STEP / 3.6e6)            # kWh
        q = r.heatpump_flowrate.to_numpy()                          # m3/h
        dhw = (r.heatpump_dhw.fillna(0).to_numpy() >= 0.5) if df.heatpump_dhw.notna().any() else None
        meta = D.loc[sid]; st = S.loc[sid] if sid in S.index else None
        row = {"id": sid, "status": "OK" if miss <= 0.10 else "MISSING_GT10",
               "missing_frac": round(miss, 4), "n_run_steps": int(run.sum()),
               "heat_meter": meta.heat_meter, "electric_meter": meta.electric_meter,
               "hp_type": meta.hp_type, "data_flag": int(meta.data_flag),
               "heat_kwh_run": E.sum(), "heat_kwh_all": float(np.nansum(np.clip(df.heatpump_heat, 0, None)) * STEP / 3.6e6),
               "elec_kwh_all": float(np.nansum(np.clip(df.heatpump_elec, 0, None)) * STEP / 3.6e6),
               "spf_site_H4": float(st.combined_cop) if st is not None else np.nan,
               "dT_timemean_site_28_11": float(st.combined_flowT_mean) - float(st.combined_returnT_mean) if st is not None else np.nan,
               "dT_heatweighted_site_10s": float(st.weighted_flowT_minus_returnT) if st is not None and st.weighted_flowT_minus_returnT is not None else np.nan}
        if E.sum() > 0:
            row["dT_timemean_run_300s"] = float(np.mean(dT))
            row["dT_w_mean"] = float(np.sum(E * dT) / E.sum())
            p10, p50, p90 = wquant(dT, E, [0.1, 0.5, 0.9])
            row.update(dT_w_p10=p10, dT_w_median=p50, dT_w_p90=p90)
            for lab, lo, hi in [("lt2", -np.inf, 2), ("2to3", 2, 3), ("3to4", 3, 4), ("ge4", 4, np.inf)]:
                row[f"heat_frac_{lab}"] = float(E[(dT >= lo) & (dT < hi)].sum() / E.sum())
            row["heat_frac_dT_le_0"] = float(E[dT <= 0].sum() / E.sum())
            row["has_flowrate"] = bool(np.isfinite(q).any())
            qm = q[np.isfinite(q) & (q > 0)]; Em = E[np.isfinite(q) & (q > 0)]
            row["flow_w_median_m3h"] = wquant(qm, Em, [0.5])[0] if len(qm) else np.nan
            if dhw is not None:
                for lab, m in [("dhw", dhw), ("space", ~dhw)]:
                    row[f"heat_frac_{lab}"] = float(E[m].sum() / E.sum())
                    row[f"dT_w_mean_{lab}"] = float(np.sum(E[m] * dT[m]) / E[m].sum()) if E[m].sum() > 0 else np.nan
                    row[f"heat_frac_ge4_{lab}"] = float(E[m & (dT >= 4)].sum() / E[m].sum()) if E[m].sum() > 0 else np.nan
            h, _ = np.histogram(np.clip(dT, BINS[0], BINS[-1] - 1e-9), bins=BINS, weights=E)
            hist_rows.append(pd.Series(h, name=sid))
            # MPE: all scenarios; verified manufacturers use the verified value as 'primary'
            ver = DTMIN_VERIFIED.get(meta.heat_meter)
            for dtmin in DTMIN_SCEN:
                for qp in QP_SCEN:
                    m = mpe_steps(dT, q, dtmin, qp)
                    mw = float(np.sum(E * m) / E.sum())
                    mpe_rows.append({"id": sid, "heat_meter": meta.heat_meter, "dTmin_K": dtmin, "qp_m3h": qp,
                                     "dTmin_status": "VERIFIED" if ver == dtmin else ("UNVERIFIED" if ver is None else "VERIFIED_OTHER"),
                                     "mpe_w_pct": mw,
                                     "mpe_at_wmean_dT_pct": float(mpe_steps(np.array([row["dT_w_mean"]]), np.array([row["flow_w_median_m3h"]]), dtmin, qp)[0]),
                                     "heat_frac_below_dTmin": float(E[dT < dtmin].sum() / E.sum()),
                                     "spf": row["spf_site_H4"], "spf_band_pm": row["spf_site_H4"] * mw / 100})
            # ΔT floor sensitivity (ΔΘmin=3, qp=1.5)
            global DT_FLOOR
            for fl in (0.1, 1.0):
                old = DT_FLOOR; DT_FLOOR = fl
                row[f"mpe_w_dTmin3_qp1.5_floor{fl}"] = float(np.sum(E * mpe_steps(dT, q, 3.0, 1.5)) / E.sum())
                DT_FLOOR = old
        rows.append(row)
    R = pd.DataFrame(rows); R.to_csv(OUT / "dt_energy_weighted_by_system.csv", index=False, encoding="utf-8-sig")
    H = pd.DataFrame(hist_rows); H.columns = [f"{a:.1f}_{a+0.5:.1f}" for a in BINS[:-1]]
    H.to_csv(OUT / "_hist_by_system.csv", encoding="utf-8-sig")
    M = pd.DataFrame(mpe_rows); M.to_csv(OUT / "mpe_by_system.csv", index=False, encoding="utf-8-sig")
    main_ids = R.loc[R.status == "OK", "id"].tolist()
    Hm = H.loc[H.index.isin(main_ids)]
    fleet = pd.DataFrame({"bin_lo": BINS[:-1], "bin_hi": BINS[1:], "heat_kwh": Hm.sum().values})
    fleet["heat_frac"] = fleet.heat_kwh / fleet.heat_kwh.sum(); fleet["cum_frac"] = fleet.heat_frac.cumsum()
    fleet.loc[0, "note"] = "first bin pools ΔT < -1.5; last bin pools ΔT >= 19.5"
    fleet.to_csv(OUT / "fleet_heat_by_dt.csv", index=False, encoding="utf-8-sig")
    # ---- K1, K2, bootstrap
    rng = np.random.default_rng(SEED)
    ge4 = Hm.loc[:, [c for c in Hm.columns if float(c.split("_")[0]) >= 4.0]].sum(axis=1).to_numpy()
    tot = Hm.sum(axis=1).to_numpy()
    k1 = ge4.sum() / tot.sum()
    n = len(tot); idx = rng.integers(0, n, size=(NBOOT, n))
    k1b = ge4[idx].sum(1) / tot[idx].sum(1)
    out = {"counts_filter": counts, "n_cohort": len(ids), "n_main": n,
           "n_missing_gt10": int((R.status == "MISSING_GT10").sum()), "n_no_data": int((R.status == "NO_DATA").sum()), "n_api_error": int((R.status == "API_ERROR").sum()),
           "K1_fleet_heat_frac_ge4": k1, "K1_ci95": [float(np.percentile(k1b, 2.5)), float(np.percentile(k1b, 97.5))]}
    Mm = M[M.id.isin(main_ids)]
    k2 = {}
    for (dtmin, qp), g in Mm.groupby(["dTmin_K", "qp_m3h"]):
        x = (g.set_index("id").loc[main_ids, "mpe_w_pct"].to_numpy() < 3.0).astype(float)
        b = x[idx].mean(1)
        band = g.set_index("id").loc[main_ids, "spf_band_pm"].to_numpy()
        k2[f"dTmin{dtmin}_qp{qp}"] = {"frac_sys_mpe_lt3": float(x.mean()), "ci95": [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))],
                                      "median_mpe_w_pct": float(g.mpe_w_pct.median()), "p10_mpe": float(g.mpe_w_pct.quantile(.1)), "p90_mpe": float(g.mpe_w_pct.quantile(.9)),
                                      "frac_sys_spf_band_ge_0.25": float(np.nanmean(band >= 0.25)),
                                      "median_spf_band": float(np.nanmedian(band)),
                                      "min_mpe_w_pct": float(g.mpe_w_pct.min())}
    # "primary" scenario: verified manufacturers use 3 K, unverified manufacturers use each value
    prim = {}
    for dtmin_u in DTMIN_SCEN:
        for qp in QP_SCEN:
            sel = Mm[(Mm.qp_m3h == qp) & (((Mm.dTmin_status != "UNVERIFIED") & (Mm.dTmin_status == "VERIFIED")) | ((Mm.dTmin_status == "UNVERIFIED") & (Mm.dTmin_K == dtmin_u)))]
            sel = sel.drop_duplicates("id")
            prim[f"verified3K_unverified{dtmin_u}_qp{qp}"] = {"n": len(sel), "frac_sys_mpe_lt3": float((sel.mpe_w_pct < 3).mean()),
                                                               "median_mpe_w_pct": float(sel.mpe_w_pct.median()),
                                                               "frac_sys_spf_band_ge_0.25": float((sel.spf_band_pm >= 0.25).mean()),
                                                               "median_spf_band": float(sel.spf_band_pm.median())}
    out["K2_by_scenario"] = k2; out["K2_primary_mix"] = prim
    Rm = R[R.status == "OK"]
    out["dT_compare_median"] = {"timemean_site_28_11": float(Rm.dT_timemean_site_28_11.median()),
                                "timemean_running_300s": float(Rm.dT_timemean_run_300s.median()),
                                "heatweighted_300s": float(Rm.dT_w_mean.median()),
                                "heatweighted_site_10s": float(Rm.dT_heatweighted_site_10s.median()),
                                "frac_sys_timemean_le3": float((Rm.dT_timemean_site_28_11 <= 3).mean()),
                                "frac_sys_heatweighted_le3": float((Rm.dT_w_mean <= 3).mean()),
                                "corr_300s_vs_site10s": float(Rm[["dT_w_mean", "dT_heatweighted_site_10s"]].corr().iloc[0, 1]),
                                "median_diff_300s_minus_site10s": float((Rm.dT_w_mean - Rm.dT_heatweighted_site_10s).median())}
    out["heat_frac_bins_fleet"] = {lab: float(v) for lab, v in zip(["lt2", "2to3", "3to4", "ge4"], [
        Hm.loc[:, [c for c in Hm.columns if float(c.split('_')[0]) < 2]].sum().sum() / tot.sum(),
        Hm.loc[:, [c for c in Hm.columns if 2 <= float(c.split('_')[0]) < 3]].sum().sum() / tot.sum(),
        Hm.loc[:, [c for c in Hm.columns if 3 <= float(c.split('_')[0]) < 4]].sum().sum() / tot.sum(), k1])}
    out["heat_frac_below_3K_fleet"] = float(Hm.loc[:, [c for c in Hm.columns if float(c.split('_')[0]) < 3]].sum().sum() / tot.sum())
    json.dump(out, open(OUT / "s0_summary.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(json.dumps(out, indent=1, ensure_ascii=False)[:4000])


if __name__ == "__main__":
    main()
