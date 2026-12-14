"""P3c step 1: ten additional checks per P3/CHECKS_PLAN_N08.md (hashed 10:57:08). Label on all numbers: exploratory.
No network calls; uses only the cache and functions of p1_mc / p2_mc. Outputs P3/checks_E*.json, P3/checks_summary.json."""
import json, sys, re, warnings
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr
sys.path.insert(0, str(Path(__file__).resolve().parent))
import p2_mc as M
from p2_agg import load_v1
warnings.filterwarnings("ignore")
P = M.P; ROOT = Path(__file__).resolve().parent.parent; P0, P1, P2, P3 = ROOT / "P0", ROOT / "P1", ROOT / "P2", ROOT / "P3"
N, SPF, BRAND, IDS2 = M.N, M.SPF.copy(), M.BRAND.copy(), list(M.IDS2); SEED = 20261130; LAB = "exploratory, exploratory"
TESTED = np.isin(BRAND, ["Axioma", "Sontex"])
OUT = {}


def save(name, obj):
    obj = {"label": LAB, **obj}; OUT[name] = obj
    json.dump(obj, open(P3 / f"checks_{name}.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=float)
    print(name, json.dumps(obj, default=float, ensure_ascii=False)[:900], flush=True)


def ranks(X): return (-X).argsort(1).argsort(1) + 1


def rank_width_med(X):
    lo, hi = np.percentile(ranks(X), [2.5, 97.5], axis=0); return float(np.median(hi - lo)), hi - lo


def pairstats(X):
    n = X.shape[1]; LO = np.full((n, n), np.nan); ME = LO.copy(); HI = LO.copy()
    for i in range(n - 1):
        D = X[:, i:i + 1] - X[:, i + 1:]; lo, me, hi = np.percentile(D, [2.5, 50, 97.5], axis=0)
        LO[i, i + 1:], ME[i, i + 1:], HI[i, i + 1:] = lo, me, hi
    return LO, ME, HI


def unres_frac(LO, HI, mask=None):
    U = ~((LO > 0) | (HI < 0)); iu = np.triu_indices(LO.shape[0], 1); m = np.ones(len(iu[0]), bool) if mask is None else mask[iu]
    return float(U[iu][m].mean())


# ---------- reproduce the P2 draw matrix (run_M1) ----------
rng = np.random.default_rng(SEED + 200)
XA = M.XA(rng, 4000).astype(float)
XB = P.layerB_joint(rng, "pooled", 4000, elec="MID2_lt5")[0].astype(float)
XO = P.layerB_joint(rng, "oem", 4000, elec="MID2_lt5")[0].astype(float)
XR = P.layerB_joint(rng, "bre", 4000, elec="MID2_lt5")[0].astype(float)
ref = json.load(open(P2 / "m1_v1_resolvability.json", encoding="utf-8")); refL = {s["layer"]: s for s in ref["layers"]}
repro = {lab: (rank_width_med(X)[0], refL[lab]["rank_width95_median"]) for lab, X in (("A", XA), ("B_pooled", XB), ("B_oem", XO), ("B_bre", XR))}
print("reproduce P2 rank widths", repro, flush=True)
assert all(abs(a - b) < 1e-9 for a, b in repro.values()), "could not reproduce the P2 matrix"
PS = {lab: pairstats(X) for lab, X in (("A", XA), ("B_pooled", XB), ("B_oem", XO), ("B_bre", XR))}
XS = {"A": XA, "B_pooled": XB, "B_oem": XO, "B_bre": XR}
SAME = BRAND[:, None] == BRAND[None, :]


# ---------- E1: σ_ε not cancelled ----------
def theta_draws_se(rng, variant, n):
    """= p1_mc.theta_draws (same rng call order) + also returns sigma_e of the bootstrap set."""
    groups = P.MOD["variants"][variant]["groups"]; B = P.BOOT[variant]; k = rng.integers(0, len(B), n)
    mu = {g: B[k, j].copy() for j, g in enumerate(groups)}; beta = B[k, len(groups)]; sm = B[k, len(groups) + 1]; se = B[k, len(groups) + 2]
    dO = rng.uniform(-1, 1, n) + rng.normal(0, .3, n)
    for g in ("Axioma", "Sontex"):
        if g in mu: mu[g] += dO
    if "BRE" in mu: mu["BRE"] += rng.uniform(-.2, .2, n)
    Mm = np.vstack(list(mu.values())); pm, ps = Mm.mean(0), (Mm.std(0, ddof=1) if len(Mm) > 1 else np.zeros(n))
    return mu, beta, sm, pm, ps, se


def layerB_se(rng, variant, n, f, rz, elec="MID2_lt5"):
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


rz = np.random.default_rng(20261201 + 101).standard_normal((4000, N)); e1 = {}
for f in (0.0, 0.5, 1.0):
    X = layerB_se(np.random.default_rng(SEED + 200), "pooled", 4000, f, rz)
    q = np.percentile(X, [2.5, 97.5], axis=0); w, _ = rank_width_med(X); LO, _, HI = pairstats(X)
    e1[f"f{f}"] = {"median_halfwidth": float(np.median((q[1] - q[0]) / 2)), "rank_width_median": w, "rank_width_frac": w / N, "unresolvable": unres_frac(LO, HI)}
e1["halfwidth_change_f1_vs_f0_pct"] = 100 * (e1["f1.0"]["median_halfwidth"] / e1["f0.0"]["median_halfwidth"] - 1)
e1["sigma_e_pooled_point"] = P.MOD["variants"]["pooled"]["estimate"]["sigma_e"]
save("E1", e1)

# ---------- E2: two-dimensional coverage ----------
E1d = pd.read_csv(P2 / "e1_v1_by_system.csv", comment="#").set_index("id")
BOX = {"OEM": (1.43, 5.84, 0.09 * 3.6, 0.16 * 3.6), "BRE": (3.0, 10.0, 0.05 * 3.6, 2.0 * 3.6)}
rows = []
for sid in IDS2:
    df, _ = load_v1(int(sid)); lab = str(E1d.loc[sid, "flow_unit"]); fu = 0.06 if lab.startswith("L/min") else (1.0 if lab.startswith("m3/h") else np.nan)
    heat, elec = df.heatpump_heat.to_numpy(), df.heatpump_elec.to_numpy(); dT = (df.heatpump_flowT - df.heatpump_returnT).to_numpy()
    valid = np.isfinite(df[["heatpump_flowT", "heatpump_returnT", "heatpump_heat"]].to_numpy()).all(1)
    run = valid & (heat > 0) & np.isfinite(elec) & (elec > 0); E = heat[run]; d = dT[run]; q = df.heatpump_flowrate.to_numpy()[run] * fu
    qok = np.isfinite(q) & (q > 0)
    inb = {k: qok & (d >= b[0]) & (d <= b[1]) & (q >= b[2]) & (q <= b[3]) for k, b in BOX.items()}
    lt3 = d < 3
    rows.append({"id": sid, "heat": E.sum(), "heat_q_unknown": E[~qok].sum(), "in_OEM": E[inb["OEM"]].sum(), "in_BRE": E[inb["BRE"]].sum(),
                 "in_union": E[inb["OEM"] | inb["BRE"]].sum(), "heat_lt3": E[lt3].sum(), "lt3_in_OEM": E[lt3 & inb["OEM"]].sum()})
CV = pd.DataFrame(rows); CV.to_csv(P3 / "checks_E2_by_system.csv", index=False)
tot = CV.heat.sum()
save("E2", {"boxes_m3h": BOX, "frac_heat_in_OEM_box": CV.in_OEM.sum() / tot, "frac_heat_in_BRE_box": CV.in_BRE.sum() / tot,
            "frac_heat_in_union": CV.in_union.sum() / tot, "frac_heat_flow_unknown": CV.heat_q_unknown.sum() / tot,
            "frac_lt3K_heat_in_OEM_box": CV.lt3_in_OEM.sum() / CV.heat_lt3.sum(), "frac_heat_lt3K": CV.heat_lt3.sum() / tot,
            "old_definition_covered_fleet": 1 - json.load(open(P2 / "e1_v1_summary.json", encoding="utf-8"))["regimes"]["not_covered_fleet_on100"]})

# ---------- E3: 31 new systems ----------
new = np.array([not bool(E1d.loc[s, "in_S0_main355"]) for s in IDS2]); e3 = {"n_new": int(new.sum())}
for lab in ("A", "B_pooled"):
    X = XS[lab]; _, wid = rank_width_med(X); LO, _, HI = PS[lab]
    anynew = new[:, None] | new[None, :]
    Xn = X[:, new]; wn, _ = rank_width_med(Xn); LOn, _, HIn = pairstats(Xn)
    e3[lab] = {"in_fleet_rank_width_median_new": float(np.median(wid[new])), "in_fleet_rank_width_median_new_frac": float(np.median(wid[new]) / N),
               "in_fleet_unresolvable_pairs_with_new": unres_frac(LO, HI, anynew),
               "within31_rank_width_median": wn, "within31_rank_width_frac": wn / new.sum(), "within31_unresolvable": unres_frac(LOn, HIn)}
save("E3", e3)

# ---------- E4: group comparison ----------
rg = np.random.default_rng(20261201 + 104); idx = {b: np.where(BRAND == b)[0] for b in ("Axioma", "Sontex")}; e4 = {}
for lab in ("B_pooled", "A"):
    X = XS[lab]; e4[lab] = {}
    for n in (5, 20, 40, 50):
        for kind in ("same", "diff"):
            if kind == "same" and n > 40: e4[lab][f"n{n}_{kind}"] = "infeasible (82 Axioma, 81 Sontex)"; continue
            ds = []
            for _ in range(500):
                if kind == "same":
                    b = ("Axioma", "Sontex")[rg.integers(2)]; s = rg.choice(idx[b], 2 * n, replace=False); g1, g2 = s[:n], s[n:]
                else:
                    g1 = rg.choice(idx["Axioma"], n, replace=False); g2 = rg.choice(idx["Sontex"], n, replace=False)
                D = X[:, g1].mean(1) - X[:, g2].mean(1); lo, me, hi = np.percentile(D, [2.5, 50, 97.5])
                ds.append((hi - lo) / 2 + abs(me - (SPF[g1].mean() - SPF[g2].mean())))
            e4[lab][f"n{n}_{kind}"] = float(np.median(ds))
save("E4", e4)

# ---------- E5: no added bias term ----------
iu = np.triu_indices(N, 1); e5 = {}
bi, bj = BRAND[iu[0]], BRAND[iu[1]]
masks = {"same_brand": bi == bj, "diff_brand": bi != bj,
         "Axioma_Sontex_pair": ((bi == "Axioma") & (bj == "Sontex")) | ((bi == "Sontex") & (bj == "Axioma")),
         "pair_with_untested": ~(np.isin(bi, ["Axioma", "Sontex"]) & np.isin(bj, ["Axioma", "Sontex"])),
         "same_brand_tested": (bi == bj) & np.isin(bi, ["Axioma", "Sontex"])}
for lab in XS:
    LO, ME, HI = PS[lab]; h = ((HI - LO) / 2)[iu]; d95 = h + np.abs(ME[iu] - (SPF[iu[0]] - SPF[iu[1]]))
    e5[lab] = {k: {"h95_no_bias_median": float(np.median(h[m])), "d95_with_bias_median": float(np.median(d95[m]))} for k, m in masks.items()}
save("E5", e5)

# ---------- E6: 10 nearest neighbours ----------
nn = np.argsort(np.abs(SPF[:, None] - SPF[None, :]), axis=1)[:, 1:11]; e6 = {}
for lab in XS:
    LO, _, HI = PS[lab]; U = ~((LO > 0) | (HI < 0)); U = np.where(np.isnan(LO), U.T, U)
    e6[lab] = float(np.mean([U[i, j] if i < j else U[j, i] for i in range(N) for j in nn[i]]))
e6["all_pairs_for_reference"] = {lab: unres_frac(PS[lab][0], PS[lab][2]) for lab in XS}
save("E6", e6)

# ---------- E7: convergence ----------
X8 = P.layerB_joint(np.random.default_rng(SEED + 200), "pooled", 8000, elec="MID2_lt5")[0]
save("E7", {"B_pooled_direct": {str(k): rank_width_med(X8[:k])[0] for k in (1000, 2000, 4000, 8000)}, "P2_matrix_4000": rank_width_med(XB)[0]})

# ---------- E8: common error ----------
r8 = np.random.default_rng(20261201 + 108); e8 = {}
_, eqB = P.layerB_joint(np.random.default_rng(SEED + 200), "pooled", 4000, elec="MID2_lt5")
a1, a2, a3, _m = P.ESCEN["MID2_lt5"]; s1, s2, s3 = P.SH["ltImin"], P.SH["Imin_Itr"], P.SH["geItr"]
ucom = r8.uniform(-1, 1, (4000, 1, 3)); uind = r8.uniform(-1, 1, (4000, N, 3)); uu = np.sqrt(.5) * ucom + np.sqrt(.5) * uind
ee = (s1[None] * a1 * uu[:, :, 0] + s2[None] * a2 * uu[:, :, 1] + s3[None] * a3 * uu[:, :, 2]) / 100
X = SPF[None] * (1 + ee) / (1 + eqB); w, _ = rank_width_med(X); LO, _, HI = pairstats(X)
e8["B_pooled_elec_50pct_common"] = {"rank_width_median": w, "rank_width_frac": w / N, "unresolvable": unres_frac(LO, HI)}
ub = {b: r8.uniform(-1, 1, (4000, 3)) for b in np.unique(BRAND)}; cols = []
for i in range(N):
    a = P.AGG[IDS2[i]]["A"]["std"]["Abar"]; u = np.sqrt(.5) * ub[BRAND[i]] + np.sqrt(.5) * r8.uniform(-1, 1, (4000, 3))
    eq = u @ a / 100; ee = P.elec_err(r8, "MID2_lt5", "rect", 4000, idx=[i])[:, 0]; cols.append(SPF[i] * (1 + ee) / (1 + eq))
X = np.column_stack(cols); w, _ = rank_width_med(X); LO, _, HI = pairstats(X)
e8["A_50pct_common_within_brand"] = {"rank_width_median": w, "rank_width_frac": w / N, "unresolvable": unres_frac(LO, HI)}
e8["reference_P2"] = {"B_pooled": refL["B_pooled"]["rank_width95_median"], "A": refL["A"]["rank_width95_median"]}
save("E8", e8)

# ---------- E9: platform SPF vs recomputed ----------
O = E1d.loc[IDS2]; dif = (O.spf_rep_v1 - O.spf_series).to_numpy()
cause = {c: float(spearmanr(dif, O[c], nan_policy="omit").statistic) for c in ("neg_heat_ratio_on100", "missing_frac", "heat_frac_dhw", "frac_b_dTle0_on100")}
spf_old = P.SPF.copy(); P.SPF = O.spf_series.to_numpy()
Xs = P.layerB_joint(np.random.default_rng(SEED + 200), "pooled", 4000, elec="MID2_lt5")[0]; P.SPF = spf_old
ws, _ = rank_width_med(Xs)
save("E9", {"median": float(np.median(dif)), "q25_q75": np.percentile(dif, [25, 75]).tolist(), "p5_p95": np.percentile(dif, [5, 95]).tolist(),
            "frac_abs_gt_0.10": float(np.mean(np.abs(dif) > .10)), "sd": float(np.std(dif, ddof=1)), "spearman_with": cause,
            "spearman_rank_platform_vs_series": float(spearmanr(O.spf_rep_v1, O.spf_series).statistic),
            "rank_width_median_series": ws, "rank_width_frac_series": ws / N,
            "note": "the 5-min series clips negative heat (clip ≥ 0) when computing spf_series; platform: handling of negative heat unknown"})

# ---------- E10: leave-one-meter-out ----------
import statsmodels.formula.api as smf
L = pd.read_csv(P0 / "lab_errors_by_dt.csv"); L = L[L.quantity == "energy_error_pct"].copy()


def oem_meter(r):   # = p1_layerB_fit.oem_meter
    row = int(re.search(r"ods row (\d+)", r.table_fig).group(1))
    if "Kamstrup" in r.meter: return "OEM_Kamstrup"
    if "Axioma" in r.meter: return "OEM_Axioma_1" if row <= 16 else ("OEM_Axioma_new" if row == 17 else "OEM_Axioma_3rd")
    return "OEM_Sontex_1" if (row <= 11 or row in (15, 16)) else "OEM_Sontex_2"


L["meter_id"] = [oem_meter(r) if r.source.startswith("Open") else "BRE_" + r.meter.split()[-1] for r in L.itertuples()]
L["g"] = np.where(L.meter_id.str.startswith("BRE"), "BRE", np.where(L.meter_id.str.contains("Axioma"), "Axioma", np.where(L.meter_id.str.contains("Sontex"), "Sontex", "Kamstrup")))
L["x"] = 1 / L.dT_ref_K - 0.25; L["e"] = L.error_reported; L["mid"] = L.meter_id
G = ["Axioma", "Sontex", "BRE"]; D0 = L[L.g.isin(G)]


def fit(D, groups):  # = p1_layerB_fit.fit
    D = D[D.g.isin(groups)]; form = "e ~ 0 + C(g) + x"
    try:
        m = smf.mixedlm(form, D, groups=D["mid"]).fit(reml=True, method=["lbfgs", "powell"])
        fe = m.fe_params; s_m = float(np.sqrt(max(m.cov_re.iloc[0, 0], 0))); s_e = float(np.sqrt(m.scale)); ok = True
    except Exception:
        m = smf.ols(form, D).fit(); fe = m.params; ok = False
        mm = (D.assign(r=m.resid).groupby("mid").r.mean()); s_m = float(mm.std(ddof=1)) if len(mm) > 1 else 0.0; s_e = float(np.sqrt(m.scale))
    return {"mu": {g: float(fe[f"C(g)[{g}]"]) for g in groups}, "beta": float(fe["x"]), "sigma_m": s_m, "sigma_e": s_e, "mixedlm_ok": ok}


def prop_point(th, seed):
    r = np.random.default_rng(seed); n = 2000; mu = th["mu"]
    dO = r.uniform(-1, 1, n) + r.normal(0, .3, n); dB = r.uniform(-.2, .2, n)
    vals = np.array(list(mu.values())); pm, ps = vals.mean(), vals.std(ddof=1)
    MU = np.empty((n, N))
    for j, b in enumerate(BRAND):
        MU[:, j] = mu[b] + dO if b in ("Axioma", "Sontex") else pm + ps * r.standard_normal(n)
    eq = (MU + th["beta"] * (P.W[None] - .25) + th["sigma_m"] * r.standard_normal((n, N))) / 100
    ee = P.elec_err(r, "MID2_lt5", "rect", n); X = SPF[None] * (1 + ee) / (1 + eq); q = np.percentile(X, [2.5, 97.5], axis=0)
    return float(np.median((q[1] - q[0]) / 2))


full = fit(D0, G); rows = [{"left_out": "none", **{f"mu_{k}": v for k, v in full["mu"].items()}, "beta": full["beta"], "sigma_m": full["sigma_m"],
                            "mixedlm_ok": full["mixedlm_ok"], "median_halfwidth_point": prop_point(full, 20261201 + 110)}]
for mid in sorted(D0.meter_id.unique()):
    th = fit(D0[D0.meter_id != mid], G)
    rows.append({"left_out": mid, **{f"mu_{k}": v for k, v in th["mu"].items()}, "beta": th["beta"], "sigma_m": th["sigma_m"], "mixedlm_ok": th["mixedlm_ok"],
                 "median_halfwidth_point": prop_point(th, 20261201 + 110)})
T = pd.DataFrame(rows); T.to_csv(P3 / "checks_E10_lomo.csv", index=False); Lo = T[T.left_out != "none"]
save("E10", {"n_meters": int(D0.meter_id.nunique()), "full_point": rows[0],
             "range": {c: [float(Lo[c].min()), float(Lo[c].max())] for c in ("mu_Axioma", "mu_Sontex", "mu_BRE", "beta", "sigma_m", "median_halfwidth_point")},
             "frozen_model_unchanged": True})

# ---------- Table A.10: two identical rows ----------
S = pd.read_csv(P2 / "_sens_h3h4.csv", comment="#")
two = S[((S.variant == "elec_IEC1_lt5") & (S.layer == "A")) | (S.variant == "Axioma2K_ref_only")]
save("TableA10_check", {"rows_full_precision": two.to_dict("records"),
                        "explanation": "H3 is the median rank-interval width (integer ranks) / N, so it only takes values k/203; both variants give 50 ranks. "
                                       "H3 lower bound, H4 and H4 lower bound differ in the 4th digit (0.22167 / 0.22180; 0.31786 / 0.31776; 0.28453 / 0.28507), "
                                       "identical when rounded to 1 decimal place. The Axioma 2 K variant runs with main electricity MID2_lt5 (default XA). Not an error."})
json.dump(OUT, open(P3 / "checks_summary.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=float)
print("done", flush=True)
