"""P11: exploratory analyses as fixed in P11/PLAN10_N08.md (hashed before this run).
Reads only the local cache and P10 result files. No network access."""
import os
import json, hashlib, sys, time
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent; P10 = ROOT / "P10"; P11 = ROOT / "P11"
h = hashlib.sha256((P11 / "PLAN10_N08.md").read_bytes()).hexdigest()
assert h == (P11 / "PLAN10_N08.sha256").read_text().split()[0], "PLAN10 changed after hashing"
sys.path.insert(0, str(Path(__file__).resolve().parent))
from p10_gate import platform_table, COH, load_npz, meta  # read-only helpers
T0 = time.time(); R0K = "integ|signed|drop|incl"; CLIP = "integ|clip|drop|incl"; SCALE = "integ|signed|scale|incl"
SC = pd.read_csv(P10 / "p10_spec_curve.csv"); PL = pd.read_csv(P10 / "p10_platform_vs_recomputed.csv"); GR = pd.read_csv(P10 / "p10_groups.csv")
R10 = pd.read_csv(P10 / "p10_resolution_10s.csv"); RS = json.load(open(P10 / "p10_r0_summary.json")); GS = json.load(open(P10 / "p10_gate_summary.json", encoding="utf-8"))
OUT = {"plan10_sha256": h}
num = lambda s: pd.to_numeric(s, errors="coerce")
W = {c: SC[SC.cohort == c].pivot(index="id", columns="spec", values="spf") for c in ("V1", "S0")}
HK = {c: SC[SC.cohort == c].pivot(index="id", columns="spec", values="heat_kwh") for c in ("V1", "S0")}
EK = {c: SC[SC.cohort == c].pivot(index="id", columns="spec", values="elec_kwh") for c in ("V1", "S0")}
q = lambda x: [float(v) for v in np.nanpercentile(x, [25, 50, 75])]

# ---------- A1 cooling group: valid heating SPF ----------
rows = []; A = {}
for coh in ("V1", "S0"):
    T = platform_table(coh); g = GR[GR.cohort == coh].set_index("id"); t = T.reindex(g.index)
    Hc, Ec = num(t.combined_heat_kwh), num(t.combined_elec_kwh); hc, ec = num(t.cooling_heat_kwh).fillna(0), num(t.cooling_elec_kwh).fillna(0)
    pl = PL[PL.cohort == coh].set_index("id").reindex(g.index)
    spf_heat = (Hc - hc) / (Ec - ec); spf_heat_s = (pl.heat_kwh_R0 + hc) / (pl.elec_kwh_R0 - ec)
    d = pd.DataFrame({"cohort": coh, "id": g.index, "group_C": g.group_C.values, "cooling_frac": g.cooling_frac.values, "spf_platform": g.spf_platform.values,
                      "spf_R0": g.spf_R0.values, "spf_heat_platform": spf_heat.values, "spf_heat_series": spf_heat_s.values,
                      "cooling_heat_kwh": hc.values, "cooling_elec_kwh": ec.values, "cooling_cop": (hc / ec).replace([np.inf], np.nan).values})
    rows.append(d); c = d[d.group_C]
    gap_new = c.spf_platform - c.spf_heat_platform; gap_old = c.spf_platform - c.spf_R0
    A[coh] = {"n_C": int(len(c)), "gap_new_q": q(gap_new), "gap_old_q": q(gap_old), "gap_new_mean": float(gap_new.mean()),
              "series_vs_platform_heatspf_absdiff_median": float((c.spf_heat_series - c.spf_heat_platform).abs().median()),
              "n_spf_heat_lt_1p5": int((c.spf_heat_platform < 1.5).sum()), "n_cooling_elec_zero": int((c.cooling_elec_kwh <= 0).sum()),
              "spf_heat_median": float(c.spf_heat_platform.median()), "spf_platform_median": float(c.spf_platform.median()),
              "cooling_cop_median": float(c.cooling_cop.median())}
    if coh == "V1":
        e = d.set_index("id").loc[163]; A[coh]["ex163"] = {k: float(e[k]) for k in ("spf_platform", "spf_R0", "spf_heat_platform", "spf_heat_series", "cooling_frac")}
CG = pd.concat(rows); CG.to_csv(P11 / "p11_coolgroup.csv", index=False); OUT["A1"] = A
print(json.dumps(A, indent=1), flush=True)

# ---------- A2 seasonality of negative heat, and G operating map ----------
BINS = np.arange(-2, 20.5, 0.5); A2 = {}; G = {}
for coh in ("V1", "S0"):
    C = COH[coh]; g = GR[GR.cohort == coh].set_index("id"); air = {i for i in g.index if "Air" in str(meta.loc[int(i), "hp_type"])}
    share = {}; binsum = {"all": np.zeros(len(BINS) - 1), "body": np.zeros(len(BINS) - 1)}; lt3 = {"all": [0.0, 0.0], "body": [0.0, 0.0]}
    for sid in g.index:
        df = load_npz(C["npz"], int(sid)); t = df.index.to_numpy(); w = (t >= C["match"][0]) & (t < C["match"][1])
        heat = df.heatpump_heat.to_numpy(); mon = pd.to_datetime(t, unit="s").month
        neg = np.where(w & np.isfinite(heat) & (heat < 0), -heat, 0.0)
        share[sid] = float(neg[np.isin(mon, [5, 6, 7, 8, 9])].sum() / neg.sum()) if neg.sum() > 0 else np.nan
        if coh == "V1":   # operating map as in P2 (whole V1 series, running steps)
            elec = df.heatpump_elec.to_numpy(); dT = (df.heatpump_flowT - df.heatpump_returnT).to_numpy()
            valid = np.isfinite(df[["heatpump_flowT", "heatpump_returnT", "heatpump_heat"]].to_numpy()).all(1)
            run = valid & (heat > 0) & np.isfinite(elec) & (elec > 0); E = heat[run] * 300 / 3.6e6; d = dT[run]
            hb = np.histogram(np.clip(d, BINS[0], BINS[-1] - 1e-9), bins=BINS, weights=E)[0]
            for lab in (("all", "body") if not g.loc[sid].group_C else ("all",)):
                binsum[lab] += hb; lt3[lab][0] += E[d < 3].sum(); lt3[lab][1] += E.sum()
    s = pd.Series(share); cid = set(g[g.group_C].index); bair = [i for i in g.index if i in air and i not in cid]
    A2[coh] = {"C_median_share_may_sep": float(s.loc[list(cid)].median()), "C_q": q(s.loc[list(cid)]),
               "body_air_median_share_may_sep": float(s.loc[bair].median()), "body_air_q": q(s.loc[bair]), "n_body_air": len(bair)}
    if coh == "V1":
        G = {lab: {"share_lt3K_pct": 100 * lt3[lab][0] / lt3[lab][1], "share_lt2K_pct": 100 * binsum[lab][BINS[:-1] < 2].sum() / binsum[lab].sum()} for lab in lt3}
        pd.DataFrame({"bin_lo": BINS[:-1], "bin_hi": BINS[1:], "heat_kwh_body": binsum["body"], "heat_frac_body": binsum["body"] / binsum["body"].sum(),
                      "heat_kwh_all": binsum["all"], "heat_frac_all": binsum["all"] / binsum["all"].sum()}).to_csv(P11 / "p11_dT_bins_body.csv", index=False)
    print(coh, "A2/G done", f"{time.time() - T0:.0f}s", flush=True)
OUT["A2"] = A2; OUT["G"] = G; print(json.dumps({"A2": A2, "G": G}, indent=1), flush=True)

# ---------- A3 threshold sensitivity ----------
A3 = {}
for coh in ("V1", "S0"):
    g = GR[GR.cohort == coh].set_index("id"); Wc = W[coh]; A3[coh] = {}
    for thr in (0.005, 0.01, 0.02, 0.05):
        b = g[~(g.cooling_frac > thr)].index; w = Wc.loc[Wc.index.intersection(b)]
        nod = [k for k in w.columns if not k.endswith("|excl")]; r = (w[nod].max(1) - w[nod].min(1)).dropna()
        dpl = (g.loc[b].spf_platform - g.loc[b].spf_R0).dropna()
        A3[coh][str(thr)] = {"n_C": int((g.cooling_frac > thr).sum()), "n_rest": int(len(b)), "reg_median": float((w["register"] - w[R0K]).dropna().median()),
                             "clip_median": float((w[CLIP] - w[R0K]).dropna().median()), "range_noD_median": float(r.median()),
                             "frac_le_0.001": float((dpl.abs() <= 0.001).mean()), "frac_gt_0.10": float((dpl.abs() > 0.10).mean())}
OUT["A3"] = A3; print(json.dumps(A3, indent=1), flush=True)

# ---------- B register decomposition ----------
B = {}; rows = []
brand = {int(r["id"]): str(r.get("heat_meter") or "").split(" ")[0] for r in json.load(open(Path(os.path.join(os.environ.get("HPM_DATA", "hpm_cache"), "systems.json")), encoding="utf-8"))}
for coh in ("V1", "S0"):
    g = GR[GR.cohort == coh].set_index("id"); body = g[~g.group_C].index; pl = PL[PL.cohort == coh].set_index("id").loc[body]
    ok = pl.register_ok.astype(bool); ids = pl[ok].index
    Hr, Er = HK[coh].loc[ids, "register"], EK[coh].loc[ids, "register"]; H0, E0 = HK[coh].loc[ids, R0K], EK[coh].loc[ids, R0K]
    Hcl, Esc = HK[coh].loc[ids, CLIP], EK[coh].loc[ids, SCALE]
    lh, le = np.log(Hr / H0), np.log(Er / E0); ls = lh - le; negr = (Hcl - H0) / H0
    d = pd.DataFrame({"cohort": coh, "id": ids, "ln_spf_ratio": ls.values, "ln_heat_ratio": lh.values, "ln_elec_ratio": le.values,
                      "ln_heat_reg_vs_clip": np.log(Hr / Hcl).values, "ln_elec_reg_vs_scale": np.log(Er / Esc).values, "neg_heat_ratio_5min": negr.values,
                      "spf_gap": (W[coh].loc[ids, "register"] - W[coh].loc[ids, R0K]).values, "brand": [brand.get(int(i), "") for i in ids]})
    rows.append(d)
    X = np.c_[np.ones(len(d)), d.neg_heat_ratio_5min]; beta, *_ = np.linalg.lstsq(X, d.ln_heat_ratio, rcond=None)
    res = d.ln_heat_ratio - X @ beta; r2 = 1 - res.var() / d.ln_heat_ratio.var()
    br = d.groupby("brand").agg(n=("id", "size"), gap=("spf_gap", "median"), heat=("ln_heat_ratio", "median"), elec=("ln_elec_ratio", "median"))
    B[coh] = {"n": int(len(d)), "ln_spf_q": q(d.ln_spf_ratio), "ln_heat_q": q(d.ln_heat_ratio), "ln_elec_q": q(d.ln_elec_ratio),
              "ln_heat_reg_vs_clip_q": q(d.ln_heat_reg_vs_clip), "ln_elec_reg_vs_scale_q": q(d.ln_elec_reg_vs_scale), "neg_heat_ratio_q": q(d.neg_heat_ratio_5min),
              "spearman_heatpart_vs_negratio": float(spearmanr(d.ln_heat_ratio, d.neg_heat_ratio_5min).statistic), "ols_r2_heatpart_vs_negratio": float(r2),
              "ols_beta": [float(x) for x in beta], "spearman_spfgap_vs_heatpart": float(spearmanr(d.spf_gap, d.ln_heat_ratio).statistic),
              "brands": {k: {kk: (int(v) if kk == "n" else float(v)) for kk, v in r.items()} for k, r in br[br.n >= 10].iterrows()},
              "n_register_excluded": int((~pl.register_ok.astype(bool) & np.isfinite(pl.spf_register)).sum()) if "spf_register" in pl else None,
              "n_register_missing": int((~np.isfinite(pl.spf_register)).sum()),
              "n_body": int(len(body))}
    # excluded register: register_ok False but register energies present
    Hr_all = HK[coh].loc[body, "register"]; Er_all = EK[coh].loc[body, "register"]
    present = np.isfinite(Hr_all) & np.isfinite(Er_all) & (Hr_all > 0) & (Er_all > 0)
    B[coh]["n_register_present"] = int(present.sum()); B[coh]["n_register_excluded_ratio"] = int((present & ~pl.register_ok.astype(bool)).sum())
RB = pd.concat(rows); RB.to_csv(P11 / "p11_register_decomp.csv", index=False); OUT["B"] = B
print(json.dumps(B, indent=1), flush=True)

# ---------- C same window ----------
Cc = {}
for coh in ("V1", "S0"):
    g = GR[GR.cohort == coh].set_index("id"); body = set(g[~g.group_C].index)
    r = R10[(R10.cohort == coh) & R10.id.isin(body)]; a = r.pivot(index="id", columns="spec", values="spf_10s"); b = r.pivot(index="id", columns="spec", values="spf_5min")
    c10 = (a[CLIP] - a[R0K]).dropna(); c5w = (b[CLIP] - b[R0K]).reindex(c10.index); ids = c10.index
    reg = (W[coh]["register"] - W[coh][R0K]).reindex(ids); c5y = (W[coh][CLIP] - W[coh][R0K]).reindex(ids)
    ratio = (c10 / c5w).replace([np.inf, -np.inf], np.nan); c10y = c5y * ratio; m = reg.notna() & c10y.notna()
    Cc[coh] = {"n": int(len(ids)), "n_with_register": int(m.sum()), "reg_gap_year_median": float(reg[m].median()), "clip5_year_median": float(c5y[m].median()),
               "clip5_4w_median": float(c5w[m].median()), "clip10_4w_median": float(c10[m].median()), "ratio_10s_5min_median": float(ratio[m].median()),
               "clip10_year_est_median": float(c10y[m].median()), "residual_reg_minus_clip10y_median": float((reg - c10y)[m].median()),
               "residual_q": q((reg - c10y)[m]), "spearman_reg_vs_clip10y": float(spearmanr(reg[m], c10y[m]).statistic),
               "residual_reg_minus_clip5y_median": float((reg - c5y)[m].median())}
OUT["C"] = Cc; OUT["C_weeks"] = {"V1": ["2025-01-13", "2025-04-14", "2025-07-14", "2025-10-13"], "S0": ["2026-01-12", "2026-04-13", "2026-07-13", "2026-10-12"],
                                 "sample_rule": "30 systems stratified by heat-meter brand (Axioma, Sontex, Kamstrup) x tertile of heat-weighted dT, 3 per cell + 1 extra Axioma per tertile, seed 20261130 (code/p1_sample.py)"}
print(json.dumps(Cc, indent=1), flush=True)

# ---------- D rank formula ----------
br = RS["budget_ranks"]["R0body"]; OUT["D"] = {"sTwo": br["sTwo"], "cTwo": br["cTwo"], "uTen_interp": br["uTen"], "uFive_interp": br["uFive"],
                                              "uTen_linear": 0.10 * br["sTwo"] / br["cTwo"], "uFive_linear": 0.05 * br["sTwo"] / br["cTwo"]}
print(OUT["D"], flush=True)

# ---------- E second period split ----------
v1ids = set(GR[GR.cohort == "V1"].id); g = GR[GR.cohort == "S0"].set_index("id"); body = g[~g.group_C].index; E_ = {}
for lab, ids in (("overlap", [i for i in body if i in v1ids]), ("new", [i for i in body if i not in v1ids])):
    w = W["S0"].loc[ids]; nod = [k for k in w.columns if not k.endswith("|excl")]
    E_[lab] = {"n": len(ids), "reg": float((w["register"] - w[R0K]).dropna().median()), "clip": float((w[CLIP] - w[R0K]).dropna().median()),
               "stby": float((w["integ|signed|drop|excl"] - w[R0K]).dropna().median()), "range_noD": float((w[nod].max(1) - w[nod].min(1)).dropna().median())}
OUT["E"] = E_; print(E_, flush=True)

# ---------- F tail outside group C ----------
F = {}
for coh in ("V1", "S0"):
    g = GR[(GR.cohort == coh) & ~GR.group_C].copy(); g["d"] = g.spf_platform - g.spf_R0; t = g[g.d.abs() > 0.10]
    pl = PL[PL.cohort == coh].set_index("id")
    F[coh] = [{"id": int(r.id), "diff": float(r.d), "cooling_frac": float(r.cooling_frac), "missing_heat": float(pl.loc[r.id].missing_frac_heat)} for r in t.itertuples()]
OUT["F"] = F; print(F, flush=True)

# ---------- H relative and energy ----------
g = GR[(GR.cohort == "V1") & ~GR.group_C].set_index("id"); w = W["V1"].loc[g.index]; spf0 = float(w[R0K].median()); Hmed = float(HK["V1"].loc[g.index, R0K].median())
Hh = {"spf_R0_median": spf0, "heat_kwh_median": Hmed}
for lab, k in (("reg", "register"), ("clip", CLIP), ("stby", "integ|signed|drop|excl")):
    dlt = float((w[k] - w[R0K]).dropna().median()); Hh[lab] = {"shift": dlt, "pct_of_median_spf": 100 * dlt / spf0, "delta_elec_kwh": Hmed / spf0 - Hmed / (spf0 + dlt)}
Hh["share_of_lit_gap_reg"] = Hh["reg"]["shift"] / (3.86 - 2.81); Hh["share_of_lit_gap_clip"] = Hh["clip"]["shift"] / (3.86 - 2.81)
OUT["H"] = Hh; print(Hh, flush=True)
OUT["runtime_s"] = time.time() - T0
json.dump(OUT, open(P11 / "p11_plan10.json", "w", encoding="utf-8"), indent=1, default=float)
print("done", f"{time.time() - T0:.0f}s")
