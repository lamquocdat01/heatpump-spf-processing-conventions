"""P10 step 1 — gate for idea B (processing conventions) per P10/PLAN8_N08.md (hashed 2026-12-12T14:48:41+0700).
Reads only the $HPM_DATA cache (npz, downloaded json.gz). Does not import the module with HTTP (hpm_common); flow_unit copies the p1_agg logic verbatim.
Outputs in P10/."""
import os
import gzip, json, hashlib, calendar, time, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent; P10 = ROOT / "P10"; DATA = Path(os.environ.get("HPM_DATA", "hpm_cache"))
(P10 / "figs").mkdir(exist_ok=True)
FEEDS = ["heatpump_flowT", "heatpump_returnT", "heatpump_heat", "heatpump_elec", "heatpump_flowrate", "heatpump_dhw"]
STEP = 300; RHOCP = 4186.0; OFF_W = 100.0; SEED = 20261212; NB = 2000
LAB = "convention study (PLAN8)"
T0 = time.time()

# ---- check PLAN8 hash ----
h = hashlib.sha256((P10 / "PLAN8_N08.md").read_bytes()).hexdigest()
assert h == (P10 / "PLAN8_N08.sha256").read_text().split()[0], "PLAN8 was modified after hashing"

meta = pd.DataFrame(json.load(open(DATA / "systems.json", encoding="utf-8"))).set_index("id")


def flow_unit(heat, dT, q):
    """Verbatim copy of p1_agg.flow_unit."""
    m = np.isfinite(heat) & np.isfinite(dT) & np.isfinite(q) & (heat > 500) & (dT > 2) & (q > 0)
    if m.sum() < 100: return np.nan, "unknown"
    r_lmin = np.median(heat[m] / (q[m] / 60 * 4186 * dT[m])); r_m3h = np.median(heat[m] / (q[m] / 3.6 * 4186 * dT[m]))
    if 0.5 < r_lmin < 2: return 0.06, f"L/min (ratio {r_lmin:.2f})"
    if 0.5 < r_m3h < 2: return 1.0, f"m3/h (ratio {r_m3h:.2f})"
    return np.nan, f"unknown (r_lmin {r_lmin:.2f}, r_m3h {r_m3h:.2f})"


def platform_table(kind):
    if kind == "V1":
        key = "/system/stats?" + "&".join(f"{k}={v}" for k, v in sorted({"start": "2024-12-01", "end": "2025-11-01"}.items()))
        f = DATA / "cache" / (hashlib.sha1(key.encode()).hexdigest() + ".json.gz")
        js = json.load(gzip.open(f, "rt", encoding="utf-8")); rows = js if isinstance(js, list) else list(js.values())
    else:
        rows = list(json.load(open(DATA / "stats_last365.json", encoding="utf-8")).values())
    T = pd.DataFrame(rows); T["id"] = T.id.astype(int); return T.set_index("id")


COH = {
    "V1": dict(ids=pd.read_csv(ROOT / "P2" / "e1_v1_by_system.csv", comment="#").query("status == 'OK'").id.astype(int).tolist(),
               npz=DATA / "ts_v1_npz", full=(calendar.timegm((2024, 12, 1, 0, 0, 0)), calendar.timegm((2025, 12, 1, 0, 0, 0))),
               match=(calendar.timegm((2024, 12, 1, 0, 0, 0)), calendar.timegm((2025, 12, 1, 0, 0, 0))),
               d10=DATA / "ts_v1_10s", weeks=[(2025, 1, 13), (2025, 4, 14), (2025, 7, 14), (2025, 10, 13)]),
    "S0": dict(ids=pd.read_csv(ROOT / "s0" / "dt_energy_weighted_by_system.csv").query("status == 'OK'").id.astype(int).tolist(),
               npz=DATA / "ts_npz", full=(calendar.timegm((2025, 11, 30, 0, 0, 0)), calendar.timegm((2026, 11, 30, 0, 0, 0))),
               match=(calendar.timegm((2025, 12, 1, 0, 0, 0)), calendar.timegm((2026, 11, 30, 0, 0, 0))),
               d10=DATA / "ts_p1_10s", weeks=[(2026, 1, 12), (2026, 4, 13), (2026, 7, 13), (2026, 10, 12)]),
}
A_ = ["signed", "clip"]; C_ = ["drop", "interp", "scale"]; D_ = ["incl", "excl"]
SPECS = [(a, c, d) for a in A_ for c in C_ for d in D_]
sid_of = lambda a, c, d: f"integ|{a}|{c}|{d}"
R0 = sid_of("signed", "drop", "incl")


def load_npz(path, sid):
    z = np.load(path / f"{sid}.npz"); return pd.DataFrame({k: z[k] for k in FEEDS}, index=pd.Index(z["t"]))


def interp_inside(x):
    return pd.Series(x).interpolate(method="linear", limit_area="inside").to_numpy()


def energies(heat, elec, a, c, d, step=STEP):
    """(H kWh, E kWh) per specification; heat, elec power in W on a uniform grid."""
    h = heat.astype(float).copy(); e = elec.astype(float).copy()
    if a == "clip": h = np.where(np.isfinite(h), np.maximum(h, 0), np.nan)
    if c == "interp": h = interp_inside(h); e = interp_inside(e)
    if d == "excl": e = np.where(np.isfinite(e) & (e <= OFF_W), 0.0, e)
    k = step / 3.6e6
    if c in ("drop", "interp"):
        m = np.isfinite(h) & np.isfinite(e); return h[m].sum() * k, e[m].sum() * k
    N = len(h); fh, fe = np.isfinite(h).sum(), np.isfinite(e).sum()
    if fh == 0 or fe == 0: return np.nan, np.nan
    return np.nansum(h) * k * N / fh, np.nansum(e) * k * N / fe


def spf(H, E): return H / E if (np.isfinite(H) and np.isfinite(E) and H > 0 and E > 0) else np.nan


def boot(x, fn, rng_seed=SEED):
    x = np.asarray(x); x = x[np.isfinite(x)] if x.dtype.kind == "f" else x
    rng = np.random.default_rng(rng_seed); idx = rng.integers(0, len(x), size=(NB, len(x)))
    bs = np.array([fn(x[i]) for i in idx]); return [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def audit(df, t, sid, spf_r0, H_r0):
    """PLAN8 section 5 (idea D). Returns a dict."""
    heat, elec = df.heatpump_heat.to_numpy(), df.heatpump_elec.to_numpy()
    dT = (df.heatpump_flowT - df.heatpump_returnT).to_numpy(); q0 = df.heatpump_flowrate.to_numpy()
    fu, lab = flow_unit(heat, dT, q0); q = q0 * fu
    out = {"flow_unit": lab}
    # D1
    m = np.isfinite(heat) & np.isfinite(dT) & np.isfinite(q) & (heat > 500) & (dT > 2) & (q > 0)
    k_step = np.where(m, heat / (q / 3.6 * RHOCP * np.where(dT != 0, dT, np.nan)), np.nan)
    kmed = float(np.nanmedian(k_step)) if m.sum() >= 100 else np.nan
    out["k_median"] = kmed
    out["D1_flag"] = bool((not np.isfinite(fu)) or (not np.isfinite(kmed)) or kmed < 0.85 or kmed > 1.10)
    if np.isfinite(fu):
        hq = q / 3.6 * RHOCP * dT; mm = np.isfinite(hq) & np.isfinite(elec) & np.isfinite(heat)
        out["D1_dspf"] = spf(hq[mm].sum() * STEP / 3.6e6, elec[mm].sum() * STEP / 3.6e6) - spf_r0
    else:
        out["D1_dspf"] = np.nan
    # D2
    run = np.isfinite(elec) & (elec > OFF_W)
    after = np.zeros(len(run), bool)
    ri = np.where(run)[0]
    for s in (1, 2, 3):
        j = ri + s; j = j[j < len(run)]; after[j] = True
    off = np.isfinite(elec) & (elec <= OFF_W) & ~after
    hp = np.where(np.isfinite(heat) & (heat > 0), heat, 0.0)
    frac = hp[off].sum() / hp.sum() if hp.sum() > 0 else np.nan
    out["D2_frac_heat_off"] = float(frac); out["D2_flag"] = bool(frac > 0.02)
    out["D2_dspf"] = -spf_r0 * (hp[off & np.isfinite(elec)].sum() * STEP / 3.6e6) / H_r0 if H_r0 > 0 else np.nan
    # D3
    hn = np.where(np.isfinite(heat) & (heat < 0), -heat, 0.0)
    neg_ratio = hn.sum() / hp.sum() if hp.sum() > 0 else np.nan
    mon = pd.to_datetime(t, unit="s").month
    winter_run = bool((run & np.isin(mon, [12, 1, 2])).any())
    air = "Air" in str(meta.loc[int(sid), "hp_type"])
    out["neg_heat_ratio"] = float(neg_ratio); out["is_air"] = air
    out["D3_flag"] = bool(air and winter_run and neg_ratio < 0.001)
    # D4
    ym = pd.to_datetime(t, unit="s").to_period("M")
    ks = pd.Series(k_step, index=ym); cnt = ks.groupby(level=0).count(); med = ks.groupby(level=0).median()[cnt >= 200]
    best, cut = 0.0, None
    v = med.to_numpy()
    for i in range(2, len(v) - 1):
        if i + 2 > len(v): break
        b, a_ = np.median(v[max(0, i - 2):i]), np.median(v[i:i + 2])
        r = a_ / b - 1 if b > 0 else np.nan
        if np.isfinite(r) and abs(r) > abs(best): best, cut = r, med.index[i]
    out["D4_max_change"] = float(best); out["D4_flag"] = bool(abs(best) > 0.10)
    if out["D4_flag"]:
        post = (ym >= cut); fac = 1 / (1 + best)
        h2 = np.where(post, heat * fac, heat); mm = np.isfinite(h2) & np.isfinite(elec)
        out["D4_dspf"] = spf(h2[mm].sum(), elec[mm].sum()) - spf_r0
    else:
        out["D4_dspf"] = np.nan
    return out


def run_cohort(name):
    C = COH[name]; PT = platform_table(name)
    rows, plat, aud = [], [], []
    for n, sid in enumerate(C["ids"]):
        df = load_npz(C["npz"], sid); df.attrs["sid"] = sid
        t = df.index.to_numpy()
        w = (t >= C["match"][0]) & (t < C["match"][1])
        heat, elec = df.heatpump_heat.to_numpy()[w], df.heatpump_elec.to_numpy()[w]
        res = {}
        for a, c, d in SPECS:
            H, E = energies(heat, elec, a, c, d); res[sid_of(a, c, d)] = (H, E, spf(H, E))
        # register
        p = PT.loc[sid] if sid in PT.index else None
        Hr = float(p.from_energy_feeds_heat_kwh) if p is not None and p.from_energy_feeds_heat_kwh is not None else np.nan
        Er = float(p.from_energy_feeds_elec_kwh) if p is not None and p.from_energy_feeds_elec_kwh is not None else np.nan
        sr = spf(Hr, Er); s0 = res[R0][2]
        reg_ok = bool(np.isfinite(sr) and np.isfinite(s0) and abs(np.log(sr / s0)) <= np.log(1.5))
        res["register"] = (Hr, Er, sr if reg_ok else np.nan)
        for k, (H, E, s) in res.items():
            parts = k.split("|")
            rows.append({"cohort": name, "id": sid, "spec": k, "b": "integ" if parts[0] == "integ" else "register",
                         "a": parts[1] if len(parts) > 1 else "", "c": parts[2] if len(parts) > 2 else "", "d": parts[3] if len(parts) > 3 else "",
                         "heat_kwh": H, "elec_kwh": E, "spf": s})
        # platform vs recomputed (section 3.5)
        Hf, Ef = df.heatpump_heat.to_numpy(), df.heatpump_elec.to_numpy()
        e9 = lambda hh, ee: (np.nansum(np.clip(hh, 0, None)) * STEP / 3.6e6, np.nansum(np.clip(ee, 0, None)) * STEP / 3.6e6)
        He9, Ee9 = e9(Hf, Ef); HW, EW = e9(heat, elec)
        Ha = np.nansum(heat) * STEP / 3.6e6; Ea = np.nansum(np.clip(elec, 0, None)) * STEP / 3.6e6
        integ = {k: v[2] for k, v in res.items() if k.startswith("integ")}
        sp = float(p.combined_cop) if p is not None and p.combined_cop not in (None, 0) else np.nan
        best = min(integ.values(), key=lambda x: abs(x - sp) if np.isfinite(x) else 9e9) if np.isfinite(sp) else np.nan
        plat.append({"cohort": name, "id": sid, "spf_platform": sp,
                     "heat_kwh_platform": float(p.combined_heat_kwh) if p is not None else np.nan,
                     "elec_kwh_platform": float(p.combined_elec_kwh) if p is not None else np.nan,
                     "spf_E9_fullwindow": spf(He9, Ee9), "spf_W_matched": spf(HW, EW), "heat_kwh_W": HW, "elec_kwh_W": EW,
                     "spf_a_signed": spf(Ha, Ea), "spf_R0": s0, "heat_kwh_R0": res[R0][0], "elec_kwh_R0": res[R0][1],
                     "spf_best_oracle": best, "spf_register": sr, "register_ok": reg_ok,
                     "missing_frac_heat": float(1 - np.isfinite(heat).mean()), "missing_frac_elec": float(1 - np.isfinite(elec).mean())})
        aud.append({"cohort": name, "id": sid, "spf_R0": s0, **audit(df[w], t[w], sid, s0, res[R0][0])})
        if n % 50 == 0: print(name, n, sid, f"{time.time() - T0:.0f}s", flush=True)
    return pd.DataFrame(rows), pd.DataFrame(plat), pd.DataFrame(aud)


def load10(d10, sid, wk):
    f = d10 / f"{sid}_{wk[0]}{wk[1]:02d}{wk[2]:02d}.json.gz"
    if not f.exists(): return None
    d = json.load(gzip.open(f, "rt", encoding="utf-8"))
    if "success" in d: return None
    s = calendar.timegm(wk + (0, 0, 0)); idx = np.arange(s, s + 7 * 86400, 10); cols = {}
    for k in ("heatpump_heat", "heatpump_elec"):
        v = d.get(k)
        if isinstance(v, list) and v:
            a = np.array([(tt, np.nan if x is None else x) for tt, x in v], dtype=float)
            cols[k] = pd.Series(a[:, 1], index=a[:, 0].astype(np.int64)).groupby(level=0).first().reindex(idx).to_numpy()
        else: cols[k] = np.full(len(idx), np.nan)
    return cols, s


def run_10s(name):
    C = COH[name]; ids = sorted({int(p.name.split("_")[0]) for p in C["d10"].glob("*.json.gz")})
    rows = []
    for sid in ids:
        acc = {k: {"10s": [0.0, 0.0], "5min": [0.0, 0.0]} for k in map(lambda s: sid_of(*s), SPECS)}; nwk = 0
        try: df5 = load_npz(C["npz"], sid)
        except FileNotFoundError: df5 = None
        for wk in C["weeks"]:
            r = load10(C["d10"], sid, wk)
            if r is None or df5 is None: continue
            cols, s = r; t5 = df5.index.to_numpy(); m5 = (t5 >= s) & (t5 < s + 7 * 86400)
            if m5.sum() == 0: continue
            nwk += 1
            for a, c, d in SPECS:
                k = sid_of(a, c, d)
                H, E = energies(cols["heatpump_heat"], cols["heatpump_elec"], a, c, d, step=10)
                H5, E5 = energies(df5.heatpump_heat.to_numpy()[m5], df5.heatpump_elec.to_numpy()[m5], a, c, d)
                for lab, (hh, ee) in (("10s", (H, E)), ("5min", (H5, E5))):
                    if np.isfinite(hh) and np.isfinite(ee): acc[k][lab][0] += hh; acc[k][lab][1] += ee
        for k, v in acc.items():
            s10, s5 = spf(*v["10s"]), spf(*v["5min"])
            rows.append({"cohort": name, "id": sid, "spec": k, "n_weeks": nwk, "spf_10s": s10, "spf_5min": s5, "diff_10s_minus_5min": s10 - s5})
    return pd.DataFrame(rows)


def var_decomp(SC):
    out = []
    for (coh, sid), g in SC.groupby(["cohort", "id"]):
        gi = g[g.b == "integ"].dropna(subset=["spf"])
        if len(gi) < 12: continue
        x = gi.spf.to_numpy(); gm = x.mean(); tot12 = ((x - gm) ** 2).sum()
        ss = {f: sum(len(s) * (s.spf.mean() - gm) ** 2 for _, s in gi.groupby(f)) for f in ("a", "c", "d")}
        reg = g[g.b == "register"].spf.iloc[0]
        if np.isfinite(reg):
            g13 = (x.sum() + reg) / 13; ssb = 12 * (gm - g13) ** 2 + (reg - g13) ** 2
        else: ssb = 0.0
        tot = tot12 + ssb
        out.append({"cohort": coh, "id": sid, "ss_total": tot, "ss_b_register": ssb, "ss_a_negheat": ss["a"], "ss_c_missing": ss["c"],
                    "ss_d_standby": ss["d"], "ss_interactions": tot12 - ss["a"] - ss["c"] - ss["d"], "has_register": bool(np.isfinite(reg))})
    return pd.DataFrame(out)


def rank_shift(SC):
    out = []
    for coh, g in SC.groupby("cohort"):
        W = g.pivot(index="id", columns="spec", values="spf")
        for k in W.columns:
            if k == R0: continue
            m = W[[R0, k]].dropna()
            r0 = m[R0].rank(ascending=False); rk = m[k].rank(ascending=False); dd = (rk - r0).abs()
            q0 = r0 <= len(m) / 4; qk = rk <= len(m) / 4
            out.append({"cohort": coh, "spec": k, "n": len(m), "spearman": float(spearmanr(m[R0], m[k]).statistic),
                        "median_abs_rank_shift": float(dd.median()), "p90_abs_rank_shift": float(dd.quantile(0.9)),
                        "max_abs_rank_shift": float(dd.max()), "frac_shift_ge10": float((dd >= 10).mean()),
                        "n_top_quartile_changed": int((q0 != qk).sum() // 1)})
    return pd.DataFrame(out)


def contrasts(SC):
    W = {coh: g.pivot(index="id", columns="spec", values="spf") for coh, g in SC.groupby("cohort")}
    defs = {"a_clip_minus_signed": (sid_of("clip", "drop", "incl"), R0), "b_register_minus_R0": ("register", R0),
            "c1_interp_minus_drop": (sid_of("signed", "interp", "incl"), R0), "c2_scale_minus_drop": (sid_of("signed", "scale", "incl"), R0),
            "d_excl_minus_incl": (sid_of("signed", "drop", "excl"), R0)}
    out = {}
    for coh, Wc in W.items():
        out[coh] = {}
        for lab, (x, y) in defs.items():
            dv = (Wc[x] - Wc[y]).dropna().to_numpy()
            out[coh][lab] = {"n": int(len(dv)), "median": float(np.median(dv)), "ci95": boot(dv, np.median),
                             "p10_p90": np.percentile(dv, [10, 90]).tolist(), "frac_abs_ge_0.05": float((np.abs(dv) >= 0.05).mean())}
    return out


def ranges(SC):
    out = []
    for (coh, sid), g in SC.groupby(["cohort", "id"]):
        x = g.spf.dropna(); xi = g[g.b == "integ"].spf.dropna()
        out.append({"cohort": coh, "id": sid, "n_specs": len(x), "range_all": float(x.max() - x.min()) if len(x) else np.nan,
                    "range_integ12": float(xi.max() - xi.min()) if len(xi) else np.nan, "spf_R0": float(g[g.spec == R0].spf.iloc[0])})
    return pd.DataFrame(out)


def pvr_summary(PL):
    out = {}
    for coh, g in PL.groupby("cohort"):
        g = g[np.isfinite(g.spf_platform)]
        chain = [("S_E9_full", "spf_E9_fullwindow"), ("S_W_matched", "spf_W_matched"), ("S_a_signed", "spf_a_signed"), ("S_c_drop_R0", "spf_R0"),
                 ("S_best_oracle", "spf_best_oracle")]
        res = {"n": int(len(g))}; sd0 = None; prev = None
        for lab, col in chain:
            dv = (g.spf_platform - g[col]).dropna().to_numpy(); sd = float(np.std(dv, ddof=1))
            if sd0 is None: sd0 = sd
            res[lab] = {"n": int(len(dv)), "median_diff": float(np.median(dv)), "sd": sd, "sd_ci95": boot(dv, lambda z: np.std(z, ddof=1)),
                        "frac_abs_gt_0.10": float((np.abs(dv) > 0.10).mean()),
                        "share_of_sd0sq_explained_by_step": None if prev is None else float((prev ** 2 - sd ** 2) / sd0 ** 2),
                        "residual_share_sd0sq": float(sd ** 2 / sd0 ** 2)}
            prev = sd
        gr = g[g.register_ok]; dv = (gr.spf_platform - gr.spf_register).to_numpy()
        res["S_register"] = {"n": int(len(dv)), "median_diff": float(np.median(dv)), "sd": float(np.std(dv, ddof=1))}
        for lab, Hc, Ec in (("W_matched", "heat_kwh_W", "elec_kwh_W"), ("R0", "heat_kwh_R0", "elec_kwh_R0")):
            lh = np.log(g.heat_kwh_platform / g[Hc]); le = np.log(g.elec_kwh_platform / g[Ec]); ok = np.isfinite(lh) & np.isfinite(le)
            res[f"log_decomp_{lab}"] = {"sd_ln_heat_ratio": float(np.std(lh[ok], ddof=1)), "sd_ln_elec_ratio": float(np.std(le[ok], ddof=1)),
                                        "median_ln_heat_ratio": float(np.median(lh[ok])), "median_ln_elec_ratio": float(np.median(le[ok])),
                                        "cov_term": float(-2 * np.cov(lh[ok], le[ok])[0, 1]), "sd_ln_spf_ratio": float(np.std((lh - le)[ok], ddof=1))}
        out[coh] = res
    return out


def main():
    SC, PL, AU = [], [], []
    for coh in ("V1", "S0"):
        s, p, a = run_cohort(coh); SC.append(s); PL.append(p); AU.append(a)
    SC, PL, AU = pd.concat(SC), pd.concat(PL), pd.concat(AU)
    SC.to_csv(P10 / "p10_spec_curve.csv", index=False); PL.to_csv(P10 / "p10_platform_vs_recomputed.csv", index=False)
    AU.to_csv(P10 / "p10_channel_audit.csv", index=False)
    VD = var_decomp(SC); VD.to_csv(P10 / "p10_variance_decomp_by_system.csv", index=False)
    vsum = []
    for coh, g in VD.groupby("cohort"):
        T = g.ss_total.sum()
        for f in ("ss_b_register", "ss_a_negheat", "ss_c_missing", "ss_d_standby", "ss_interactions"):
            sh = (g[f] / g.ss_total).replace([np.inf, -np.inf], np.nan)
            vsum.append({"cohort": coh, "component": f, "fleet_share": float(g[f].sum() / T), "median_system_share": float(sh.median()),
                         "fleet_share_ci95": boot(np.arange(len(g)), lambda i: g[f].to_numpy()[i].sum() / g.ss_total.to_numpy()[i].sum()),
                         "n_systems": len(g)})
    pd.DataFrame(vsum).to_csv(P10 / "p10_variance_decomp.csv", index=False)
    RS = rank_shift(SC); RS.to_csv(P10 / "p10_rank_shift.csv", index=False)
    RG = ranges(SC); RG.to_csv(P10 / "p10_ranges_by_system.csv", index=False)
    CT = contrasts(SC); PV = pvr_summary(PL)
    json.dump(PV, open(P10 / "p10_platform_vs_recomputed_summary.json", "w"), indent=1)
    print("main done", f"{time.time() - T0:.0f}s", flush=True)
    R10 = pd.concat([run_10s("V1"), run_10s("S0")]); R10.to_csv(P10 / "p10_resolution_10s.csv", index=False)
    print("10s done", f"{time.time() - T0:.0f}s", flush=True)
    # ---- criteria ----
    crit = {}
    for coh in ("V1", "S0"):
        r = RG[RG.cohort == coh].range_all.dropna().to_numpy(); r12 = RG[RG.cohort == coh].range_integ12.dropna().to_numpy()
        crit[coh] = {"n": int(len(r)), "range_median": float(np.median(r)), "range_median_ci95": boot(r, np.median),
                     "frac_range_ge_0.10": float((r >= 0.10).mean()), "frac_range_ge_0.10_ci95": boot(r, lambda z: (z >= 0.10).mean()),
                     "frac_range_lt_0.03": float((r < 0.03).mean()),
                     "range12_median": float(np.median(r12)), "frac_range12_ge_0.10": float((r12 >= 0.10).mean()),
                     "c1_pass": bool(np.median(r) >= 0.05 and (r >= 0.10).mean() >= 0.25),
                     "SD_W": PV[coh]["S_W_matched"]["sd"], "SD_W_ci95": PV[coh]["S_W_matched"]["sd_ci95"],
                     "c3_pass": bool(PV[coh]["S_W_matched"]["sd"] >= 0.08)}
    c2 = []
    for lab, v in CT["V1"].items():
        s = CT["S0"][lab]; ok1 = abs(v["median"]) >= 0.05 and (v["ci95"][0] > 0 or v["ci95"][1] < 0)
        ok2 = np.sign(s["median"]) == np.sign(v["median"]) and (s["ci95"][0] > 0 or s["ci95"][1] < 0)
        c2.append({"contrast": lab, "V1_pass": bool(ok1), "S0_replicates": bool(ok2)})
    c2_pass = any(x["V1_pass"] and x["S0_replicates"] for x in c2)
    V = crit["V1"]; S = crit["S0"]
    fail = (V["frac_range_lt_0.03"] >= 0.90) or (V["SD_W"] < 0.04)
    if fail: verdict = "TRUOT"
    elif V["c1_pass"] and c2_pass and V["c3_pass"]:
        verdict = "DAT" if (S["c1_pass"] and S["c3_pass"]) else "XAM (V1 dat, S0 khong lap lai (1)/(3))"
    else: verdict = "XAM"
    summ = {"label": LAB, "plan8_sha256": h, "criteria": crit, "contrasts": CT, "c2": c2, "c2_pass": bool(c2_pass), "verdict": verdict,
            "platform_vs_recomputed": PV, "runtime_s": time.time() - T0}
    # idea D
    dsum = {}
    for coh, g in AU.groupby("cohort"):
        anyf = g[["D1_flag", "D2_flag", "D3_flag", "D4_flag"]].any(axis=1)
        dsum[coh] = {"n": int(len(g)), "frac_any_flag": float(anyf.mean())}
        for k in ("D1", "D2", "D3", "D4"):
            f = g[f"{k}_flag"]
            dsp = g.loc[f, f"{k}_dspf"].abs().dropna() if f"{k}_dspf" in g else pd.Series(dtype=float)
            dsum[coh][k] = {"frac_flag": float(f.mean()), "n_flag": int(f.sum()), "median_abs_dspf_flagged": float(dsp.median()) if len(dsp) else None,
                            "p90_abs_dspf_flagged": float(dsp.quantile(0.9)) if len(dsp) else None, "n_dspf": int(len(dsp))}
        air = g[g.is_air & ~g.D3_flag]; dsum[coh]["neg_heat_ratio_median_air_unflagged"] = float(air.neg_heat_ratio.median())
        dsum[coh]["register_excluded_gt_ln1.5"] = int((~PL[PL.cohort == coh].register_ok & np.isfinite(PL[PL.cohort == coh].spf_register)).sum())
        dsum[coh]["register_missing"] = int((~np.isfinite(PL[PL.cohort == coh].spf_register)).sum())
    summ["channel_audit"] = dsum
    # 10 s
    rsum = {}
    for coh, g in R10.groupby("cohort"):
        rsum[coh] = {"n_systems": int(g.id.nunique())}
        for k in (R0, sid_of("clip", "drop", "incl")):
            dv = g[g.spec == k].diff_10s_minus_5min.dropna().to_numpy()
            rsum[coh][k] = {"n": int(len(dv)), "median": float(np.median(dv)), "ci95": boot(dv, np.median), "p10_p90": np.percentile(dv, [10, 90]).tolist()}
        rr = g.groupby("id").apply(lambda z: pd.concat([z.spf_10s, z.spf_5min]).max() - pd.concat([z.spf_10s, z.spf_5min]).min())
        rsum[coh]["range_24specs_median"] = float(rr.median())
    summ["resolution_10s"] = rsum
    json.dump(summ, open(P10 / "p10_gate_summary.json", "w", encoding="utf-8"), indent=1, default=float)
    print(json.dumps({"verdict": verdict, "crit": crit, "c2": c2}, indent=1, default=float))


if __name__ == "__main__":
    main()
