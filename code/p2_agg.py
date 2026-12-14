"""P2 step 3 (per-system aggregation): reads the V1 raw cache ($HPM_DATA/ts_v1), no network calls. PLAN §1–§5.
Writes $HPM_DATA/p2_agg.pkl (derived), P2/e1_v1_by_system.csv, P2/e2_v1_elec_bands.csv."""
import os
import gzip, json, pickle, sys, calendar
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from p1_agg import flow_unit, dtmin_of, regimes, QP, V, IMIN, ITR      # P1 functions, reused unchanged
ROOT = Path(__file__).resolve().parent.parent; P2 = ROOT / "P2"; DATA = Path(os.environ.get("HPM_DATA", "hpm_cache"))
RAW = DATA / "ts_v1"; NPZ = DATA / "ts_v1_npz"; NPZ.mkdir(exist_ok=True)
START = calendar.timegm((2024, 12, 1, 0, 0, 0)); END = calendar.timegm((2025, 12, 1, 0, 0, 0)); STEP = 300
FEEDS = ["heatpump_flowT", "heatpump_returnT", "heatpump_heat", "heatpump_elec", "heatpump_flowrate", "heatpump_dhw"]
HDR = "# PLANNED P2 — V1 set (12/2024–11/2025), PLAN_P2_N08.md; layer A is the MPE envelope, not U95\n"
IDS = pd.read_csv(P2 / "v1_ids.csv").set_index("id")
meta = pd.DataFrame(json.load(open(DATA / "systems.json", encoding="utf-8"))).set_index("id")


def load_v1(sid):
    """(df or None, status). Full 300 s grid; same grid alignment as b3_compute._load_raw."""
    fz = NPZ / f"{sid}.npz"
    if fz.exists():
        z = np.load(fz); return pd.DataFrame({k: z[k] for k in FEEDS}, index=pd.Index(z["t"])), "OK"
    parts = []
    for h in ("a", "b"):
        f = RAW / f"{sid}_{h}.json.gz"
        if not f.exists(): return None, "NO_DATA"
        try: d = json.load(gzip.open(f, "rt", encoding="utf-8"))
        except (EOFError, OSError, json.JSONDecodeError): return None, "API_ERROR"
        if "success" in d: return None, "API_ERROR"
        cols = {}
        for k in FEEDS:
            v = d.get(k)
            if isinstance(v, list) and v:
                a = np.array(v, dtype=float)
                cols[k] = pd.Series(a[:, 1], index=a[:, 0].astype(np.int64))
        parts.append(pd.DataFrame(cols))
    df = pd.concat(parts); df = df[~df.index.duplicated(keep="first")]
    df = df[(df.index >= START) & (df.index < END)].reindex(pd.Index(np.arange(START, END, STEP, dtype=np.int64)))
    for k in FEEDS:
        if k not in df: df[k] = np.nan
    np.savez_compressed(fz, t=df.index.to_numpy(), **{k: df[k].to_numpy(dtype=float) for k in FEEDS})
    return df, "OK"


def comps_f(dT, q, dtmin, floor):
    """= p1_agg.comps with the ΔT floor as a parameter (OIML R 75-1 formula unchanged)."""
    d = np.maximum(dT, floor); ac = 0.5 + dtmin / d; at = 0.5 + 3 * dtmin / d
    af = np.where(np.isfinite(q) & (q > 0), np.minimum(2 + 0.02 * QP / np.where(q > 0, q, 1), 5.0), 2.0)
    return np.vstack([ac, at, af])


def main():
    agg, rows, el_rows = {}, [], []
    for n, sid in enumerate(IDS.index):
        df, st = load_v1(int(sid)); hm = meta.loc[sid].heat_meter; em = meta.loc[sid].electric_meter
        row = {"id": sid, "brand": IDS.loc[sid, "brand"], "heat_meter": hm, "in_S0_main355": bool(IDS.loc[sid, "in_S0_main355"]),
               "spf_rep_v1": IDS.loc[sid, "spf_rep_v1"], "dT_tm_platform": IDS.loc[sid, "dT_timemean_platform_v1"]}
        if df is None:
            row["status"] = st; rows.append(row); continue
        heat, elec = df.heatpump_heat.to_numpy(), df.heatpump_elec.to_numpy()
        dT = (df.heatpump_flowT - df.heatpump_returnT).to_numpy(); q0 = df.heatpump_flowrate.to_numpy()
        valid = np.isfinite(df[["heatpump_flowT", "heatpump_returnT", "heatpump_heat"]].to_numpy()).all(1)
        miss = 1 - valid.mean(); row["missing_frac"] = miss; row["status"] = "OK" if miss <= 0.10 else "MISSING_GT10"
        fu, fu_lab = flow_unit(heat, dT, q0); q = q0 * fu; row["flow_unit"] = fu_lab
        run = valid & (heat > 0) & np.isfinite(elec) & (elec > 0)
        E = np.where(run, heat, 0.0) * STEP / 3.6e6; Es = E.sum()
        if Es <= 0:
            row["status"] = "NO_HEAT"; rows.append(row); continue
        dTr, Er, qr = dT[run], E[run], q[run]
        dhw = df.heatpump_dhw.to_numpy(); has_dhw = np.isfinite(dhw).any(); dh = (np.nan_to_num(dhw[run]) >= 0.5)
        row.update({"n_run_steps": int(run.sum()), "heat_kwh_run": Es,
                    "spf_series": float(np.nansum(np.clip(heat, 0, None)) / np.nansum(np.clip(elec, 0, None))),
                    "dT_w": float(np.sum(Er * dTr) / Es), "dT_timemean_run": float(np.mean(dTr)),
                    "frac_lt3K": float(Er[dTr < 3].sum() / Es)})
        for lab, lo, hi in [("lt2", -np.inf, 2), ("2to3", 2, 3), ("3to4", 3, 4), ("ge4", 4, np.inf)]:
            row[f"heat_frac_{lab}"] = float(Er[(dTr >= lo) & (dTr < hi)].sum() / Es)
        row["heat_kwh_lt3K"] = float(Er[dTr < 3].sum())
        if has_dhw:
            for lab, m in (("dhw", dh), ("space", ~dh)):
                row[f"heat_frac_{lab}"] = float(Er[m].sum() / Es)
                row[f"dT_w_{lab}"] = float(np.sum(Er[m] * dTr[m]) / Er[m].sum()) if Er[m].sum() > 0 else np.nan
        dtmin = dtmin_of(hm); day = ((df.index.to_numpy() - START) // 86400).astype(int)
        A = {}
        for lab, dtm, fl in (("std", dtmin, 0.5), ("ax2", dtmin_of(hm, True), 0.5), ("fl0.1", dtmin, 0.1), ("fl1.0", dtmin, 1.0)):
            C = comps_f(dTr, qr, dtm, fl) * (Er / Es)
            dsum = np.zeros((3, 366))
            for k in range(3): dsum[k] = np.bincount(day[run], weights=C[k], minlength=366)[:366]
            A[lab] = {"Abar": C.sum(1), "w_day": dsum}
        row["mpe_w_pct"] = float(A["std"]["Abar"].sum()); row["envelope_arith"] = row["spf_rep_v1"] * row["mpe_w_pct"] / 100
        rg, Wc = {}, {}
        for thr in (50, 200, 100):
            r_, cov = regimes(heat, elec, dT, q, STEP, thr); rg[thr] = r_
            m = cov & run
            Wc[thr] = float(np.sum(E[m] / dT[m]) / E[m].sum()) if E[m].sum() > 0 else np.nan
        W_all = float(np.sum(Er / np.maximum(dTr, 0.5)) / Es)
        for thr in (50, 100, 200):
            for k, v in rg[thr].items(): row[f"{k}_on{thr}"] = v
        row["W_cov_on100"] = Wc[100]; row["W_all"] = W_all
        # Domoney: operating point
        sh = ~dh if has_dhw else np.ones(len(dTr), bool)
        row["dT_op_SH_timemean"] = float(np.mean(dTr[sh])) if sh.any() else np.nan
        row["q_op_m3h"] = float(np.nanmedian(qr)) if np.isfinite(qr).any() else np.nan
        # electricity by current band (as in p1_agg)
        ev = np.isfinite(elec) & (elec > 0); P = elec[ev]; Eel = P * STEP / 3.6e6
        offst = ev & ~((heat > 0) & np.isfinite(heat)); stby = float(np.median(elec[offst])) if offst.any() else np.nan
        er = {"id": sid, "electric_meter": em, "meter_not_SDM120": "SDM120" not in str(em), "elec_kwh": Eel.sum(), "standby_median_W": stby}
        for pf in (0.5, 0.8, 1.0):
            I = P / (V * pf)
            for lab, msk in (("ltImin", I < IMIN), ("Imin_Itr", (I >= IMIN) & (I < ITR)), ("geItr", I >= ITR)):
                er[f"pf{pf}_energy_{lab}"] = float(Eel[msk].sum() / Eel.sum()); er[f"pf{pf}_time_{lab}"] = float(msk.mean())
            er[f"pf{pf}_energy_ltItr"] = er[f"pf{pf}_energy_ltImin"] + er[f"pf{pf}_energy_Imin_Itr"]
        el_rows.append(er); rows.append(row)
        agg[int(sid)] = {"hm": hm, "em": em, "spf": float(row["spf_rep_v1"]), "A": A, "W_cov": Wc[100], "W_cov50": Wc[50], "W_cov200": Wc[200],
                         "W_all": W_all, "frac_cov": rg[100]["frac_covered"], "el": er, "status": row["status"]}
        if n % 25 == 0: print(n, sid, flush=True)
    pickle.dump(agg, open(DATA / "p2_agg.pkl", "wb"))
    with open(P2 / "e1_v1_by_system.csv", "w", encoding="utf-8", newline="") as f: f.write(HDR); pd.DataFrame(rows).to_csv(f, index=False)
    with open(P2 / "e2_v1_elec_bands.csv", "w", encoding="utf-8", newline="") as f: f.write(HDR); pd.DataFrame(el_rows).to_csv(f, index=False)
    R = pd.DataFrame(rows); print(R.status.value_counts().to_dict())


if __name__ == "__main__":
    main()
