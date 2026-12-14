"""P7b gate for idea A, round two (PLAN7_N08.md, hashed 10:58:24): ΔT_idle = δ + a·(T_w − T_out)/q, idle steps settled ≥ 40 min.
Reads only the N08 cache + P7b/weather. 0 network requests. Label: exploratory (not pre-specified). Output: P7b/gate_systems.csv."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from p7_zero_check import flow_unit, dtmin_of, classify, lagged_all, lagged_any, load_npz, FEEDS, QMIN, DATA, RHOCP

ROOT = Path(__file__).resolve().parent.parent; OUT = ROOT / "P7b"; WX = OUT / "weather"
NB = 500; K = 8
MONO = ("Arotherm+", "Arotherm+ V2", "Vitocal 150A", "Vitocal 151A", "Aerona HP290", "Aerona3", "Cosy", "Logic Air")


def group(row):
    if row.hp_type != "Air Source": return "ground/water"
    m = str(row.hp_model)
    if m in MONO: return "monobloc"
    if "split" in m.lower(): return "split"
    return "unknown"


def tout_for(t, lat, lon):
    f = WX / f"{lat:.1f}_{lon:.1f}.npz"
    if not f.exists(): return None
    z = np.load(f); T = z["T"]
    assert len(T) == 17544  # continuous hours 2024-11-30T00:00 .. 2026-11-30T23:00 GMT (timezone=GMT)
    k = (t - 1732924800) // 3600
    ok = (k >= 0) & (k < len(T))
    return np.where(ok, T[np.clip(k, 0, len(T) - 1)], np.nan)


def suff(x, y, day):
    ud, di = np.unique(day, return_inverse=True)
    st = np.column_stack([np.bincount(di, minlength=len(ud)).astype(float)] + [np.bincount(di, w, minlength=len(ud)) for w in (x, y, x * x, x * y)])
    return st


def solve(st):
    n, sx, sy, sxx, sxy = st
    den = n * sxx - sx * sx
    if n < 3 or den <= 0: return np.nan, np.nan
    a = (n * sxy - sx * sy) / den; return (sy - a * sx) / n, a


def boot(st, seed):
    rng = np.random.default_rng(seed); nd = len(st); out = np.empty(NB)
    for b in range(NB):
        c = np.bincount(rng.integers(0, nd, nd), minlength=nd); out[b] = solve(c @ st)[0]
    return out


def ci(x): return np.nanpercentile(x, 2.5), np.nanpercentile(x, 97.5)


def prep(df, fu, tout):
    standby, running, dhw, defr, _ = classify(df, K)
    q = df.heatpump_flowrate.to_numpy(float) * fu
    fT, rT = df.heatpump_flowT.to_numpy(float), df.heatpump_returnT.to_numpy(float)
    m = lagged_all(standby, K) & ~lagged_any(dhw, K) & ~lagged_any(defr, K)
    m &= np.isfinite(q) & (q >= QMIN) & np.isfinite(fT) & np.isfinite(rT) & np.isfinite(tout)
    dT = fT - rT
    med = np.nanmedian(dT[m]) if m.any() else np.nan
    m &= np.abs(dT - med) <= 1.0
    return m, q, fT, rT, running, dhw, defr


def fit_block(dT, x, day, sel, seed):
    if sel.sum() < 50: return None
    xs = x[sel]
    if np.std(xs) / max(abs(np.mean(xs)), 1e-12) <= 0.05: return None
    st = suff(xs, dT[sel], day[sel]); d, a = solve(st.sum(0))
    return d, a, st, len(st)


def analyse(sid, df, meta, yr):
    r = {"id": sid, "year": yr, "group": group(meta), "heat_meter": meta.heat_meter}
    fT0, rT0, heat0, q0 = (df[k].to_numpy(float) for k in ("heatpump_flowT", "heatpump_returnT", "heatpump_heat", "heatpump_flowrate"))
    fu = flow_unit(heat0, fT0 - rT0, q0)
    if not np.isfinite(fu): r["status"] = "flow_unit_unknown"; return r
    t = df.index.to_numpy(np.int64); day = t // 86400
    tout = tout_for(t, round(float(meta.latitude), 1), round(float(meta.longitude), 1))
    if tout is None: r["status"] = "weather_UNVERIFIED"; return r
    m, q, fT, rT, running, dhw, defr = prep(df, fu, tout)
    dT = fT - rT; tw = (fT + rT) / 2; x = (tw - tout) / np.where(q > 0, q, np.nan); xb = tw - tout
    r["n_idle_steps"] = int(m.sum()); r["n_idle_days"] = int(len(np.unique(day[m])))
    run = running & ~dhw & ~defr & np.isfinite(dT) & np.isfinite(heat0) & (heat0 > 0)
    if run.sum() > 100:
        d = np.maximum(dT[run], 0.5); h = heat0[run]
        r["W"] = float(np.sum(h / d) / np.sum(h)); r["At_legal_pct"] = float(np.sum(h * (0.5 + 3 * dtmin_of(meta.heat_meter) / d)) / np.sum(h))
    f = fit_block(dT, x, day, m, 0)
    if f is None or r["n_idle_days"] < 2: r["status"] = "few_idle"; return r
    r["delta"], r["a"], st, nd = f[0], f[1], f[2], f[3]
    r["x_med"] = float(np.median(x[m])); r["dT_idle_med"] = float(np.median(dT[m]))
    lo, hi = ci(boot(st, 20261203 + sid)); r["delta_lo"], r["delta_hi"] = lo, hi; r["delta_hw"] = (hi - lo) / 2
    r["estimable"] = bool(r["n_idle_days"] >= 20 and r["delta_hw"] < 0.02)
    fb = fit_block(dT, xb, day, m, 0)
    if fb: r["delta_B"], r["b_B"] = fb[0], fb[1]
    mid = (t[0] + t[-1]) / 2; h1, h2 = m & (t < mid), m & (t >= mid)
    for nm, sel in (("h1", h1), ("h2", h2), ("odd", m & (day % 2 == 1)), ("even", m & (day % 2 == 0))):
        g = fit_block(dT, x, day, sel, 0)
        if g and g[3] >= 10: r[f"delta_{nm}"] = g[0]
        if nm in ("h1", "h2"):
            gb = fit_block(dT, xb, day, sel, 0)
            if gb and gb[3] >= 10: r[f"delta_B_{nm}"] = gb[0]
    # synthetic injection into flowT, second half
    g1, g2 = fit_block(dT, x, day, h1, 0), fit_block(dT, x, day, h2, 0)
    if g1 and g2 and g1[3] >= 10 and g2[3] >= 10:
        b1, b2 = boot(g1[2], 20261203 + sid + 1), boot(g2[2], 20261203 + sid + 2)
        D0 = g2[0] - g1[0]; r["D"] = D0; r["D_lo"], r["D_hi"] = ci(b2 - b1)
        for inj in (0.02, 0.05, 0.10):
            fTi = fT + np.where(t >= mid, inj, 0.0); dTi = fTi - rT; xi = ((fTi + rT) / 2 - tout) / np.where(q > 0, q, np.nan)
            gi = fit_block(dTi, xi, day, h2, 0); bi = boot(gi[2], 20261203 + sid + 2)
            lo_i, hi_i = ci(bi - b1); r[f"inj{inj:.2f}_detect"] = bool(lo_i > 0); r[f"inj{inj:.2f}_bias"] = float((gi[0] - g1[0]) - D0 - inj)
    fTi = fT + 0.05; xi = ((fTi + rT) / 2 - tout) / np.where(q > 0, q, np.nan); gi = fit_block(fTi - rT, xi, day, m, 0)
    r["inj_fullyear_bias_0.05"] = float(gi[0] - r["delta"] - 0.05)
    # natural experiment
    idx = np.where(m)[0]; pairs = []
    if len(idx) > 1:
        xm = np.median(x[m]); seg = np.cumsum(np.r_[1, np.diff(idx) != 1])
        for k, i in enumerate(idx):
            for j in idx[k + 1:k + 13]:
                if seg[np.searchsorted(idx, j)] != seg[k] or t[j] - t[i] > 3600: break
                if abs(q[j] / q[i] - 1) >= 0.30:
                    if abs(x[j] - x[i]) >= 0.1 * abs(xm): pairs.append((dT[i] * x[j] - dT[j] * x[i]) / (x[j] - x[i]))
                    break
    r["ne_pairs"] = len(pairs)
    if len(pairs) >= 20: r["delta_NE"] = float(np.median(pairs))
    # falsification test
    el = df.heatpump_elec.to_numpy(float)
    ff = running & ~dhw & ~defr & np.isfinite(dT) & (dT >= 1) & (np.nan_to_num(el) > 150) & (heat0 > 0)
    if ff.sum() >= 500:
        d = dT[ff]
        if np.percentile(d, 90) / np.percentile(d, 10) >= 1.5:
            cop = heat0[ff] / el[ff]; keep = np.isfinite(cop) & (cop < 15)
            r["fals_slope"] = float(np.polyfit(1 / d[keep], cop[keep], 1)[0]); r["fals_expected"] = float(r["delta"] * np.median(cop[keep]))
    r["status"] = "ok"; return r


def main():
    meta = pd.DataFrame(json.load(open(DATA / "systems.json", encoding="utf-8"))).set_index("id")
    rows = []
    for d, yr in (("ts_npz", "S0"), ("ts_v1_npz", "V1")):
        ids = sorted(int(f.stem) for f in (DATA / d).glob("*.npz"))
        for n, sid in enumerate(ids):
            rows.append(analyse(sid, load_npz(d, sid), meta.loc[sid], yr))
            if n % 50 == 0: print(yr, n, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "gate_systems.csv", index=False); print("done", len(rows))


if __name__ == "__main__":
    main()
