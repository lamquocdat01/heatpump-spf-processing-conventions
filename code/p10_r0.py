"""P10 step 2 — recompute the platform-SPF-based numbers on R0 and separate the cooling group, per P10/PLAN9_N08.md (hashed 2026-12-12T15:44:19+0700).
Cache only. Reuses pure functions of p2_mc / p1_mc by reassigning module globals (as in p3_metering_checks). layerB_se is a verbatim copy from p3_metering_checks.
Runs two fleets: 'repro' (203 systems, platform SPF — reproducibility check of the platform-SPF-based numbers) and 'R0body' (body, R0 SPF)."""
import json, sys, hashlib, time
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import gaussian_kde, spearmanr
sys.path.insert(0, str(Path(__file__).resolve().parent))
ROOT = Path(__file__).resolve().parent.parent; P10 = ROOT / "P10"; P2 = ROOT / "P2"; P3 = ROOT / "P3"
h = hashlib.sha256((P10 / "PLAN9_N08.md").read_bytes()).hexdigest()
assert h == (P10 / "PLAN9_N08.sha256").read_text().split()[0], "PLAN9 modified after hashing"
import p2_mc as M
from p10_gate import platform_table
P = M.P; T0 = time.time()
SC = pd.read_csv(P10 / "p10_spec_curve.csv"); PL = pd.read_csv(P10 / "p10_platform_vs_recomputed.csv")
R0K = "integ|signed|drop|incl"

# ---------------- 1. groups ----------------
groups = []
for coh in ("V1", "S0"):
    T = platform_table(coh); g = PL[PL.cohort == coh].set_index("id")
    ch = T.reindex(g.index).cooling_heat_kwh.astype(float).fillna(0); hh = T.reindex(g.index).combined_heat_kwh.astype(float)
    cf = (ch / hh).fillna(0)
    d = g.spf_platform - g.spf_R0
    gg = pd.DataFrame({"cohort": coh, "id": g.index, "cooling_frac": cf.values, "group_C": (cf > 0.01).values,
                       "unphysical_R0": ((g.spf_R0 < 1.5) | (g.spf_R0 > 8)).values, "tail_gt_0.10": (d.abs() > 0.10).values,
                       "spf_platform": g.spf_platform.values, "spf_R0": g.spf_R0.values, "spf_register": g.spf_register.values,
                       "combined_heat_kwh": hh.values, "cooling_heat_kwh": ch.values, "heat_kwh_R0": g.heat_kwh_R0.values})
    groups.append(gg)
G = pd.concat(groups); G.to_csv(P10 / "p10_groups.csv", index=False)
grp = {}
for coh, g in G.groupby("cohort"):
    b = g[~g.group_C]; c = g[g.group_C]; db = (b.spf_platform - b.spf_R0).dropna(); dc = (c.spf_platform - c.spf_R0).dropna()
    rsd = lambda x: float(1.4826 * np.median(np.abs(x - np.median(x)))) if len(x) else None
    pred = c.heat_kwh_R0 + 2 * c.cooling_heat_kwh
    grp[coh] = {"n": int(len(g)), "n_C": int(len(c)), "n_body": int(len(b)), "n_unphysical": int(g.unphysical_R0.sum()),
                "unphysical_ids": g[g.unphysical_R0].id.tolist(), "unphysical_in_C": int((g.unphysical_R0 & g.group_C).sum()),
                "n_tail": int(g["tail_gt_0.10"].sum()),
                "tail_in_C": int((g["tail_gt_0.10"] & g.group_C).sum()),
                "body_sd": float(db.std()), "body_robust_sd": rsd(db.to_numpy()), "body_frac_abs_le_0.001": float((db.abs() <= 0.001).mean()),
                "body_frac_abs_le_0.01": float((db.abs() <= 0.01).mean()), "body_frac_abs_gt_0.10": float((db.abs() > 0.10).mean()),
                "body_median_diff": float(db.median()), "C_median_diff": float(dc.median()) if len(dc) else None,
                "C_sd": float(dc.std()) if len(dc) > 1 else None,
                "C_pred_heat_rel_err_median_abs": float((c.combined_heat_kwh / pred - 1).abs().median()) if len(c) else None,
                "C_spf_platform_median": float(c.spf_platform.median()) if len(c) else None, "C_spf_R0_median": float(c.spf_R0.median()) if len(c) else None,
                "C_cooling_frac_median": float(c.cooling_frac.median()) if len(c) else None}
print(json.dumps(grp, indent=1), flush=True)
BODY = {coh: sorted(G[(G.cohort == coh) & ~G.group_C].id.astype(int)) for coh in ("V1", "S0")}
R0SPF = SC[SC.spec == R0K].set_index(["cohort", "id"]).spf

# ---------------- 2a. operating map (per-system P2/P3 tables, independent of SPF) ----------------
E1 = pd.read_csv(P2 / "e1_v1_by_system.csv", comment="#"); E1 = E1[E1.status == "OK"].set_index("id")
CV = pd.read_csv(P3 / "checks_E2_by_system.csv").set_index("id")
NET = SC[(SC.cohort == "V1") & (SC.spec == R0K)].set_index("id").heat_kwh


def opmap(ids):
    m = E1.loc[ids]; H = m.heat_kwh_run.to_numpy(); c = CV.loc[ids]
    return {"n": len(ids), "dTwMed": float(m.dT_w.median()), "HtwoEst": float(m.heat_kwh_lt3K.sum() / H.sum()) * 100,
            "binLtTwo": float(np.sum(m.heat_frac_lt2 * H) / H.sum()) * 100,
            "regDefrost": float(np.nansum(m.neg_heat_ratio_on100 * H) / np.nansum(H)) * 100,
            "covPre": float(np.nansum(m.frac_covered_on100 * H) / np.nansum(H)) * 100,
            "eTwoUnion": float(c.in_union.sum() / c.heat.sum()) * 100, "eTwoLtThreeOem": float(c.lt3_in_OEM.sum() / c.heat_lt3.sum()) * 100,
            "HtwoEst_netheat_denominator": float(m.heat_kwh_lt3K.sum() / NET.loc[ids].sum()) * 100}


OP = {"all203": opmap(list(E1.index)), "R0body": opmap(BODY["V1"])}
print(json.dumps(OP, indent=1), flush=True)


# ---------------- 2b–c. budget and rank intervals ----------------
def set_fleet(ids, spf):
    ids = list(ids)
    M.IDS2 = ids; M.N = len(ids); M.SPF = np.asarray(spf, float); M.BRAND = np.array([M.brand_of(M.AGG2[i]["hm"]) for i in ids]); M.NTOP = int(round(0.1 * len(ids)))
    M.EL2 = pd.read_csv(P2 / "e2_v1_elec_bands.csv", comment="#").set_index("id").loc[ids]
    P.AGG = M.AGG2; P.IDS = ids; P.N = len(ids); P.SPF = M.SPF; P.BRAND = M.BRAND
    P.W = np.array([M.AGG2[i]["W_cov"] if np.isfinite(M.AGG2[i]["W_cov"]) else M.AGG2[i]["W_all"] for i in ids])
    P.SH = {b: M.EL2[f"pf0.8_energy_{b}"].to_numpy() for b in ("ltImin", "Imin_Itr", "geItr")}


def theta_draws_se(rng, variant, n):   # = p3_metering_checks.theta_draws_se
    groups = P.MOD["variants"][variant]["groups"]; B = P.BOOT[variant]; k = rng.integers(0, len(B), n)
    mu = {g: B[k, j].copy() for j, g in enumerate(groups)}; beta = B[k, len(groups)]; sm = B[k, len(groups) + 1]; se = B[k, len(groups) + 2]
    dO = rng.uniform(-1, 1, n) + rng.normal(0, .3, n)
    for g in ("Axioma", "Sontex"):
        if g in mu: mu[g] += dO
    if "BRE" in mu: mu["BRE"] += rng.uniform(-.2, .2, n)
    Mm = np.vstack(list(mu.values())); pm, ps = Mm.mean(0), (Mm.std(0, ddof=1) if len(Mm) > 1 else np.zeros(n))
    return mu, beta, sm, pm, ps, se


def layerB_se(rng, variant, n, f, rz, elec="MID2_lt5"):   # = p3_metering_checks.layerB_se
    N, BRAND, SPF = M.N, M.BRAND, M.SPF
    mu, beta, sm, pm, ps, se = theta_draws_se(rng, variant, n); MU = np.empty((n, N))
    pooled = {b: pm + ps * rng.standard_normal(n) for b in ("Kamstrup", "Danfoss", "Sharky", "Other")}
    for j, b in enumerate(BRAND):
        if variant == "bre": MU[:, j] = mu["BRE"]
        elif b in mu: MU[:, j] = mu[b]
        else: MU[:, j] = pooled[b]
    eq = (MU + beta[:, None] * (P.W[None, :] - .25) + sm[:, None] * rng.standard_normal((n, N))) / 100
    ee = P.elec_err(rng, elec, "rect", n)
    eq = eq + np.sqrt(f) * se[:, None] * rz / 100
    return SPF[None, :] * (1 + ee) / (1 + eq)


def s2(x): return 1 / float(gaussian_kde(x)(np.median(x))[0])


def budget_ranks(label):
    N = M.N; SEED = M.SEED; out = {"N": N}
    rng = np.random.default_rng(SEED + 100)
    for elec, key in (("MID2_lt5", "hwAmid"), ("E1_1pct", "hwAone")):
        X = M.XA(rng, 20000, elec=elec); out[key] = float(np.median(M.hw_cols(X)))
    for variant, elec, key in (("pooled", "MID2_lt5", "hwBpool"), ("pooled", "E1_1pct", "hwBpoolOne"), ("oem", "MID2_lt5", "hwBoem"), ("bre", "MID2_lt5", "hwBbre")):
        X, eq = P.layerB_joint(rng, variant, 4000, elec=elec); _, hw, _ = P.summarize_B(X, eq); out[key] = float(np.median(hw))
    rng = np.random.default_rng(SEED + 200)
    for lab, fx in (("A", lambda: M.XA(rng, 4000)), ("Pool", lambda: P.layerB_joint(rng, "pooled", 4000, elec="MID2_lt5")[0]),
                    ("Oem", lambda: P.layerB_joint(rng, "oem", 4000, elec="MID2_lt5")[0]), ("Bbre", lambda: P.layerB_joint(rng, "bre", 4000, elec="MID2_lt5")[0])):
        X = fx().astype(np.float64); s, _, U, _ = M.m1(X, lab)
        out[f"Hthree{lab}"] = s["rank_width95_median_frac_N"] * 100; out[f"Hfour{lab}"] = s["frac_pairs_unresolvable"] * 100
        print(label, lab, round(out[f"Hthree{lab}"], 2), round(out[f"Hfour{lab}"], 2), f"{time.time() - T0:.0f}s", flush=True)
    rz = np.random.default_rng(20261201 + 101).standard_normal((4000, N))
    X = layerB_se(np.random.default_rng(SEED + 200), "pooled", 4000, 1.0, rz); s, _, _, _ = M.m1(X, "f1")
    out["eOneHwFull"] = float(np.median(M.hw_cols(X))); out["eOneFracFull"] = s["rank_width95_median_frac_N"] * 100; out["eOneUnresFull"] = s["frac_pairs_unresolvable"] * 100
    X = M.XA(np.random.default_rng(SEED + 400), 4000, mult=2); s, _, _, _ = M.m1(X, "inserv")
    out["inServHw"] = float(np.median(M.hw_cols(X))); out["inServRank"] = s["rank_width95_median_frac_N"] * 100; out["inServUnres"] = s["frac_pairs_unresolvable"] * 100
    SPF = M.SPF; out["spfMed"] = float(np.median(SPF)); out["spfQone"], out["spfQthree"] = [float(v) for v in np.percentile(SPF, [25, 75])]
    # E12 'normal' and E13 c
    MED = np.median(SPF); Z = np.random.default_rng(20261201).standard_normal((4000, N)); US = [0.02, 0.05, 0.075, 0.10, 0.125, 0.15, 0.20, 0.25, 0.30, 0.40]; rf = []
    for u in US:
        Xn = SPF * (1 + u / (1.96 * MED) * Z); r = (-Xn).argsort(1).argsort(1) + 1; lo, hi = np.percentile(r, [2.5, 97.5], axis=0); rf.append(float(np.median(hi - lo)) / N)
    rf = np.array(rf); us = np.array(US); sv = s2(SPF); x = us / sv; c = float((x * rf).sum() / (x * x).sum())
    out.update({"sTwo": sv, "cTwo": c, "uTen": float(np.interp(0.10, rf, us)), "uFive": float(np.interp(0.05, rf, us)), "e12_curve": dict(zip(map(str, US), rf.tolist()))})
    return out


set_fleet(sorted(E1.index), E1.loc[sorted(E1.index)].spf_rep_v1.to_numpy())
BR = {"repro": budget_ranks("repro")}
set_fleet(BODY["V1"], R0SPF.loc["V1"].loc[BODY["V1"]].to_numpy())
BR["R0body"] = budget_ranks("R0body")
print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "e12_curve"} for k, v in BR.items()}, indent=1), flush=True)

# ---------------- 2d. idle signature ----------------
GS = pd.read_csv(ROOT / "P7b" / "gate_systems.csv"); idle = {}
for lab, ids in (("all", None), ("body", set(BODY["V1"]))):
    g = GS[(GS.year == "V1") & (GS.estimable == True)]
    if ids is not None: g = g[g.id.isin(ids)]
    hh = g.dropna(subset=["delta_h1", "delta_h2"])
    idle[lab] = {"n_estimable": int(len(g)), "delta_median": float(g.delta.median()), "half_n": int(len(hh)),
                 "half_spearman": float(spearmanr(hh.delta_h1, hh.delta_h2).statistic),
                 "heat_err_abs_pct_median": float((g.delta * g.W).abs().median() * 100)}
print(json.dumps(idle, indent=1), flush=True)

# ---------------- 2e. conventions on body ----------------
conv = {}
for coh in ("V1", "S0"):
    S = SC[(SC.cohort == coh) & SC.id.isin(BODY[coh])]; W = S.pivot(index="id", columns="spec", values="spf"); o = {"n": int(W.shape[0])}
    for lab, cols in (("all13", list(W.columns)), ("no_d", [c for c in W.columns if not c.endswith("|excl")]),
                      ("integ_no_d", [c for c in W.columns if c.startswith("integ") and not c.endswith("|excl")])):
        r = (W[cols].max(1) - W[cols].min(1)).dropna().to_numpy()
        o[f"range_{lab}"] = {"median": float(np.median(r)), "frac_ge_0.10": float((r >= .10).mean()), "frac_lt_0.03": float((r < .03).mean()),
                             "median_ci95": np.percentile([np.median(r[i]) for i in np.random.default_rng(20261212).integers(0, len(r), (2000, len(r)))], [2.5, 97.5]).tolist()}
    for lab, k in (("a_clip", "integ|clip|drop|incl"), ("b_register", "register"), ("c1_interp", "integ|signed|interp|incl"),
                   ("c2_scale", "integ|signed|scale|incl"), ("d_excl", "integ|signed|drop|excl"), ("a_clip_d_excl", "integ|clip|drop|excl")):
        dv = (W[k] - W[R0K]).dropna().to_numpy(); idx = np.random.default_rng(20261212).integers(0, len(dv), (2000, len(dv)))
        r0 = W[R0K].rank(ascending=False); rk = W[k].rank(ascending=False); dd = (rk - r0).abs().dropna()
        o[lab] = {"n": int(len(dv)), "median": float(np.median(dv)), "ci95": np.percentile(np.median(dv[idx], 1), [2.5, 97.5]).tolist(),
                  "p10_p90": np.percentile(dv, [10, 90]).tolist(), "frac_abs_ge_0.05": float((np.abs(dv) >= .05).mean()),
                  "spearman_vs_R0": float(spearmanr(W[[k, R0K]].dropna()[k], W[[k, R0K]].dropna()[R0K]).statistic),
                  "rank_shift_median": float(dd.median()), "rank_shift_frac_ge10": float((dd >= 10).mean())}
    pl = PL[(PL.cohort == coh) & PL.id.isin(BODY[coh])]
    for lab, col in (("E9", "spf_E9_fullwindow"), ("R0", "spf_R0"), ("register", "spf_register")):
        dv = (pl.spf_platform - pl[col]).dropna().to_numpy()
        o[f"platform_minus_{lab}"] = {"n": int(len(dv)), "median": float(np.median(dv)), "sd": float(np.std(dv, ddof=1)),
                                      "robust_sd": float(1.4826 * np.median(np.abs(dv - np.median(dv)))), "frac_abs_gt_0.10": float((np.abs(dv) > .1).mean()),
                                      "frac_abs_le_0.001": float((np.abs(dv) <= .001).mean())}
    conv[coh] = o
# 10 s on body
R10 = pd.read_csv(P10 / "p10_resolution_10s.csv")
for coh in ("V1", "S0"):
    g = R10[(R10.cohort == coh) & R10.id.isin(BODY[coh])]; a = g.pivot(index="id", columns="spec", values="spf_10s"); b = g.pivot(index="id", columns="spec", values="spf_5min")
    c10 = (a["integ|clip|drop|incl"] - a[R0K]).dropna(); c5 = (b["integ|clip|drop|incl"] - b[R0K]).dropna(); rdiff = (a[R0K] - b[R0K]).dropna()
    conv[coh]["res10s"] = {"n": int(len(c10)), "clip_shift_10s_median": float(c10.median()), "clip_shift_5min_median": float(c5.median()),
                           "signed_10s_minus_5min_median": float(rdiff.median()), "signed_10s_minus_5min_maxabs": float(rdiff.abs().max()),
                           "clip_10s_minus_5min_median": float((c10 - c5).dropna().median())}
    reg = (SC[(SC.cohort == coh) & (SC.spec == "register")].set_index("id").spf - SC[(SC.cohort == coh) & (SC.spec == R0K)].set_index("id").spf).reindex(c10.index)
    m = reg.notna(); conv[coh]["res10s"].update({"reg_gap_median_same_systems": float(reg[m].median()), "spearman_reg_gap_vs_clip10s": float(spearmanr(reg[m], c10[m]).statistic)})
json.dump(conv, open(P10 / "p10_body_conventions.json", "w"), indent=1)
print(json.dumps(conv, indent=1)[:3000], flush=True)

# ---------------- 3. comparison table ----------------
v8 = json.load(open(ROOT / "P8" / "numbers_platform_basis.json", encoding="utf-8")); rows = []
cmp_keys = {"dTwMed": OP, "HtwoEst": OP, "binLtTwo": OP, "regDefrost": OP, "covPre": OP, "eTwoUnion": OP, "eTwoLtThreeOem": OP}
for k in cmp_keys:
    rows.append({"macro": k, "platform_basis": v8[k]["value"], "repro_or_all": OP["all203"][k], "R0body": OP["R0body"][k]})
mp = {"HthreeA": "HthreeA", "HthreeBbre": "HthreeBbre", "HfourBbre": "HfourBbre", "HthreePool": None}
for k in ("hwAmid", "hwAone", "hwBpool", "hwBpoolOne", "hwBoem", "hwBbre", "eOneHwFull", "inServHw", "HthreeA", "HthreeBbre", "HfourBbre",
          "eOneFracFull", "eOneUnresFull", "inServRank", "inServUnres", "spfMed", "spfQone", "spfQthree", "sTwo", "cTwo", "uTen", "uFive"):
    rows.append({"macro": k, "platform_basis": v8[k]["value"] if k in v8 else np.nan, "repro_or_all": BR["repro"][k], "R0body": BR["R0body"][k]})
for k, kk in (("idleNest", "n_estimable"), ("idleHalf", "half_spearman"), ("idleHeatAbs", "heat_err_abs_pct_median")):
    rows.append({"macro": k, "platform_basis": v8[k]["value"], "repro_or_all": idle["all"][kk], "R0body": idle["body"][kk]})
rows.append({"macro": "eNineSd (platform-recomputed SD)", "platform_basis": v8["eNineSd"]["value"], "repro_or_all": conv["V1"]["platform_minus_E9"]["sd"], "R0body": conv["V1"]["platform_minus_R0"]["sd"]})
CMP = pd.DataFrame(rows); CMP["rel_change_R0_vs_platform_basis_pct"] = 100 * (CMP.R0body / CMP.platform_basis - 1); CMP["flag_gt5pct"] = CMP.rel_change_R0_vs_platform_basis_pct.abs() > 5
CMP["repro_rel_pct"] = 100 * (CMP.repro_or_all / CMP.platform_basis - 1)
CMP.to_csv(P10 / "p10_r0_vs_platform_basis.csv", index=False)
json.dump({"plan9_sha256": h, "groups": grp, "opmap": OP, "budget_ranks": BR, "idle": idle, "runtime_s": time.time() - T0},
          open(P10 / "p10_r0_summary.json", "w"), indent=1, default=float)
print(CMP.round(4).to_string(), flush=True)
