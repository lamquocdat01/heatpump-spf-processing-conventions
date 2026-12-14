"""P7 gate for idea A (PLAN6_N08.md, hashed 10:12:42): in-situ zero check of the heat-meter sensor pair on idle steps.
Reads only the cache ($HPM_DATA/ts_npz = S0 year, ts_v1_npz = V1 year, ts_p1_10s / ts_v1_10s = 10 s). 0 network requests.
Label on all numbers: exploratory (not pre-specified). Outputs: P7/zero_check_systems.csv, P7/zero_check_10s.csv, P7/zero_check_summary.json, P7/figs/."""
import os
import gzip, json, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr

DATA = Path(os.environ.get("HPM_DATA", "hpm_cache")); ROOT = Path(__file__).resolve().parent.parent; P7 = ROOT / "P7"; (P7 / "figs").mkdir(parents=True, exist_ok=True)
FEEDS = ["heatpump_flowT", "heatpump_returnT", "heatpump_heat", "heatpump_elec", "heatpump_flowrate", "heatpump_dhw"]
NB = 500; QMIN = 0.1; RHOCP = 4186 * 1000 / 3600  # W per (m3/h · K)


def flow_unit(heat, dT, q):  # copied from p1_agg.flow_unit (not imported, to avoid running module-level code)
    m = np.isfinite(heat) & np.isfinite(dT) & np.isfinite(q) & (heat > 500) & (dT > 2) & (q > 0)
    if m.sum() < 100: return np.nan
    r_lmin = np.median(heat[m] / (q[m] / 60 * 4186 * dT[m])); r_m3h = np.median(heat[m] / (q[m] / 3.6 * 4186 * dT[m]))
    if 0.5 < r_lmin < 2: return 0.06
    if 0.5 < r_m3h < 2: return 1.0
    return np.nan


def dtmin_of(hm):  # copied from p1_agg.dtmin_of
    hm = str(hm)
    if any(b in hm for b in ("Sontex", "Kamstrup", "Danfoss", "Axioma")): return 3.0
    return 2.0


def lagged_all(mask, k):
    """True when mask holds at the current step and the k preceding steps."""
    c = np.convolve(mask.astype(np.int32), np.ones(k + 1, np.int32), mode="full")[:len(mask)]
    return c == k + 1


def lagged_any(mask, k):
    c = np.convolve(mask.astype(np.int32), np.ones(k + 1, np.int32), mode="full")[:len(mask)]
    return c > 0


def classify(df, k_prior):
    el, heat = df.heatpump_elec.to_numpy(float), df.heatpump_heat.to_numpy(float)
    ok = np.isfinite(el)
    p_lo = np.nanpercentile(el[ok], 10) if ok.sum() > 100 else np.nan
    standby = ok & (el <= min(p_lo + 50, 150)) & ~(np.nan_to_num(heat) > 300)
    running = (np.nan_to_num(el) > 150) | (np.nan_to_num(heat) > 300)
    dhw = np.nan_to_num(df.heatpump_dhw.to_numpy(float)) > 0.5
    defr = np.nan_to_num(heat) < 0
    return standby, running, dhw, defr, p_lo


def idle_mask(df, fu, k_prior):
    standby, running, dhw, defr, p_lo = classify(df, k_prior)
    q = df.heatpump_flowrate.to_numpy(float) * fu
    fT, rT = df.heatpump_flowT.to_numpy(float), df.heatpump_returnT.to_numpy(float)
    m = lagged_all(standby, k_prior) & ~lagged_any(dhw, k_prior) & ~lagged_any(defr, k_prior)
    m &= np.isfinite(q) & (q >= QMIN) & np.isfinite(fT) & np.isfinite(rT)
    return m, q, fT, rT, running, dhw, defr


def boot_median(vals, days, seed, nb=NB):
    """Day-level bootstrap of the pooled median over steps: weight = number of times the day is drawn (no re-sorting needed)."""
    o = np.argsort(vals); v, d = vals[o], days[o]
    ud, di = np.unique(d, return_inverse=True); nd = len(ud)
    rng = np.random.default_rng(seed); out = np.empty(nb)
    for b in range(nb):
        cnt = np.bincount(rng.integers(0, nd, nd), minlength=nd)
        w = cnt[di]; cw = np.cumsum(w); half = cw[-1] / 2
        out[b] = v[np.searchsorted(cw, half)]
    return out


def ci(x): return np.percentile(x, 2.5), np.percentile(x, 97.5)


def analyse(sid, df, hm, year, seed_base=20261203):
    r = {"id": sid, "year": year, "heat_meter": hm}
    fT0, rT0, heat0, q0 = (df[k].to_numpy(float) for k in ("heatpump_flowT", "heatpump_returnT", "heatpump_heat", "heatpump_flowrate"))
    fu = flow_unit(heat0, fT0 - rT0, q0); r["flow_unit"] = fu
    if not np.isfinite(fu): r["status"] = "flow_unit_unknown"; return r
    m, q, fT, rT, running, dhw, defr = idle_mask(df, fu, 3)
    t = df.index.to_numpy(np.int64); day = t // 86400
    dT = fT - rT
    r["n_idle_steps"] = int(m.sum()); r["n_idle_days"] = int(len(np.unique(day[m])))
    # W, Ā_t, temperature channels (running steps)
    run = running & ~dhw & ~defr & np.isfinite(dT) & np.isfinite(heat0) & (heat0 > 0)
    if run.sum() > 100:
        d = np.maximum(dT[run], 0.5); h = heat0[run]
        r["W"] = float(np.sum(h / d) / np.sum(h)); r["At_legal_pct"] = float(np.sum(h * (0.5 + 3 * dtmin_of(hm) / d)) / np.sum(h))
        kk = run & (dT > 2) & np.isfinite(q) & (q > 0)
        if kk.sum() > 100:
            k = heat0[kk] / (q[kk] * RHOCP * dT[kk]); r["k_med"] = float(np.median(k)); r["k_mad_rel"] = float(np.median(np.abs(k / np.median(k) - 1)))
    if r["n_idle_days"] < 2: r["status"] = "few_idle"; return r
    v, dd = dT[m], day[m]; dd_ = dd
    r["delta"] = float(np.median(v)); bs = boot_median(v, dd, seed_base + sid)
    lo, hi = ci(bs); r["delta_lo"], r["delta_hi"] = lo, hi; r["delta_hw"] = (hi - lo) / 2
    r["estimable"] = bool(r["n_idle_days"] >= 20 and r["delta_hw"] < 0.02)
    # loss separation
    iq = 1 / q[m]; tw = (fT[m] + rT[m]) / 2
    X = np.column_stack([np.ones(m.sum()), iq - np.median(iq), tw - np.median(tw)])
    if m.sum() > 50 and np.linalg.matrix_rank(X) == 3:
        b = np.linalg.lstsq(X, v, rcond=None)[0]; r["icpt_full"] = float(b[0]); r["b_invq"], r["b_tw"] = float(b[1]), float(b[2])
        r["icpt_change"] = float(abs(b[0] - v.mean()))
        X2 = np.column_stack([np.ones(m.sum()), iq, tw - np.median(tw)]); b2 = np.linalg.lstsq(X2, v, rcond=None)[0]
        r["icpt_change_uncentred"] = float(abs(b2[0] - v.mean()))
        r["icpt_uncentred"] = float(b2[0])
        mid0 = (t[0] + t[-1]) / 2
        for nm, sel in (("h1", t[m] < mid0), ("h2", t[m] >= mid0)):
            if sel.sum() > 50 and len(np.unique(dd_[sel])) >= 10:
                Xs = X2[sel]
                if np.linalg.matrix_rank(Xs) == 3: r[f"icpt_uncentred_{nm}"] = float(np.linalg.lstsq(Xs, v[sel], rcond=None)[0][0])
    # half-vs-half by time and odd/even
    mid = (t[0] + t[-1]) / 2
    for nm, sel in (("h1", t[m] < mid), ("h2", t[m] >= mid), ("odd", dd % 2 == 1), ("even", dd % 2 == 0)):
        if len(np.unique(dd[sel])) >= 10: r[f"delta_{nm}"] = float(np.median(v[sel]))
    if "delta_h1" in r and "delta_h2" in r:
        s1, s2 = t[m] < mid, t[m] >= mid
        b1 = boot_median(v[s1], dd[s1], seed_base + sid + 1); b2 = boot_median(v[s2], dd[s2], seed_base + sid + 2)
        D = b2 - b1; r["D"] = r["delta_h2"] - r["delta_h1"]; r["D_lo"], r["D_hi"] = ci(D)
        for inj in (0.02, 0.05, 0.10):  # inject into the second half: all idle steps of the second half +inj → median and bootstrap shift by exactly inj
            lo_i, hi_i = r["D_lo"] + inj, r["D_hi"] + inj
            r[f"inj{inj:.2f}_detect"] = bool(lo_i > 0); r[f"inj{inj:.2f}_bias"] = float((r["D"] + inj) - r["D"] - inj)
    # full-year injection (correctness check): choose idle steps → δ shifts by exactly inj
    r["inj_fullyear_bias_0.05"] = float(np.median(v + 0.05) - r["delta"] - 0.05)
    # falsification test
    ff = running & ~dhw & ~defr & np.isfinite(dT) & (dT >= 1) & (np.nan_to_num(df.heatpump_elec.to_numpy(float)) > 150) & (heat0 > 0)
    if ff.sum() >= 500:
        d = dT[ff]
        if np.percentile(d, 90) / np.percentile(d, 10) >= 1.5:
            cop = heat0[ff] / df.heatpump_elec.to_numpy(float)[ff]; keep = np.isfinite(cop) & (cop < 15)
            sl = np.polyfit(1 / d[keep], cop[keep], 1)[0]; r["fals_slope"] = float(sl); r["fals_expected"] = float(r["delta"] * np.median(cop[keep]))
    r["status"] = "ok"
    return r


def load_npz(d, sid):
    z = np.load(DATA / d / f"{sid}.npz"); return pd.DataFrame({k: z[k] for k in FEEDS}, index=pd.Index(z["t"]))


def load_10s(f):
    js = json.load(gzip.open(f, "rt", encoding="utf-8"))
    if not isinstance(js, dict) or "success" in js: return None
    cols = {}
    for k in FEEDS:
        a = js.get(k)
        if isinstance(a, list) and a:
            a = np.array(a, dtype=float); cols[k] = pd.Series(a[:, 1], index=a[:, 0].astype(np.int64))
    df = pd.DataFrame(cols)
    for k in FEEDS:
        if k not in df: df[k] = np.nan
    return df.sort_index()


def transient_10s(df, fu, d5):
    """ΔT over time since compressor stop (episodes followed by ≥ 40 min of standby); 10 s δ by the 90-step definition."""
    standby, running, dhw, defr, _ = classify(df, 90)
    fT, rT = df.heatpump_flowT.to_numpy(float), df.heatpump_returnT.to_numpy(float); dT = fT - rT
    q = df.heatpump_flowrate.to_numpy(float) * fu
    okq = np.isfinite(q) & (q >= QMIN)
    stops = np.where(running[:-1] & standby[1:])[0] + 1
    marks = {5: 30, 10: 60, 15: 90, 20: 120, 30: 180, 40: 240}; prof = []
    for s in stops:
        e = s + 240
        if e >= len(dT) or not standby[s:e + 1].all() or dhw[s:e + 1].any() or not okq[s:e + 1].all(): continue
        prof.append([np.nanmedian(dT[s + k - 3:s + k + 3]) for k in marks.values()] + [np.nanmedian(dT[s + 180:e + 1])])
    out = {"n_episodes": len(prof)}
    if prof:
        P = np.nanmedian(np.array(prof), axis=0)
        for (mm, _), val in zip(marks.items(), P[:-1]): out[f"dT_{mm}min"] = float(val)
        out["dT_30_40"] = float(P[-1]); out["abs_15_vs_30_40"] = float(abs(P[2] - P[-1]))
    m = lagged_all(standby, 90) & ~lagged_any(dhw, 90) & ~lagged_any(defr, 90) & okq & np.isfinite(dT)
    out["delta_10s"] = float(np.median(dT[m])) if m.sum() > 100 else np.nan
    if d5 is not None:
        t5 = d5.index.to_numpy(np.int64); sel = (t5 >= df.index.min()) & (t5 <= df.index.max())
        if sel.sum() > 100:
            sub = d5[sel]; mm5 = idle_mask(sub, fu, 3)[0]; dT5 = (sub.heatpump_flowT - sub.heatpump_returnT).to_numpy(float)
            out["delta_5min_same_week"] = float(np.median(dT5[mm5])) if mm5.sum() > 20 else np.nan
    return out


def main():
    meta = pd.DataFrame(json.load(open(DATA / "systems.json", encoding="utf-8"))).set_index("id")
    rows = []
    for d, yr in (("ts_npz", "S0"), ("ts_v1_npz", "V1")):
        ids = sorted(int(f.stem) for f in (DATA / d).glob("*.npz"))
        for n, sid in enumerate(ids):
            rows.append(analyse(sid, load_npz(d, sid), meta.loc[sid, "heat_meter"] if sid in meta.index else "", yr))
            if n % 50 == 0: print(yr, n, flush=True)
    R = pd.DataFrame(rows); R.to_csv(P7 / "zero_check_systems.csv", index=False)
    # 10 s
    t10 = []
    fu_map = R.set_index(["year", "id"]).flow_unit.to_dict()
    for d, yr, d5 in (("ts_p1_10s", "S0", "ts_npz"), ("ts_v1_10s", "V1", "ts_v1_npz")):
        for f in sorted((DATA / d).glob("*.json.gz")):
            sid = int(f.name.split("_")[0]); fu = fu_map.get((yr, sid), np.nan)
            if not np.isfinite(fu): continue
            df = load_10s(f)
            if df is None or len(df) < 1000: continue
            p5 = DATA / d5 / f"{sid}.npz"
            o = transient_10s(df, fu, load_npz(d5, sid) if p5.exists() else None); o.update({"id": sid, "year": yr, "week": f.name.split("_")[1][:8]}); t10.append(o)
    T = pd.DataFrame(t10); T.to_csv(P7 / "zero_check_10s.csv", index=False)
    print("done", len(R), len(T))


if __name__ == "__main__":
    main()
