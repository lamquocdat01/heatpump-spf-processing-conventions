"""P1 step 3 (layer A), step 4 (layer B propagation), step 5 (electricity coupling), step 6 (M1). DESIGN §3–6. Seed 20261130.
Reads $HPM_DATA/p1_agg.pkl, $HPM_DATA/p1_layerB_boot.npz, P1/e2_layerB_model.json, P1/e2_elec_lowload_bands.csv. No network calls.
Design deviation (documented in the report): added electricity scenario EM = MID class B ±2 % (Annex V Table 2, per the EUR-Lex text)."""
import os
import json, pickle, sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parent.parent; P1 = ROOT / "P1"; P0 = ROOT / "P0"
HDR = "# EXPLORATORY — exploration set of 355 S0 systems, not a result of the paper; MPE is an envelope, not U95\n"
AGG = pickle.load(open(os.path.join(os.environ.get("HPM_DATA", "hpm_cache"), "p1_agg.pkl"), "rb")); IDS = sorted(AGG)
SPF = np.array([AGG[i]["spf"] for i in IDS]); N = len(IDS)
BRAND = np.array([next((b for b in ("Axioma", "Sontex", "Kamstrup", "Danfoss", "Sharky") if b in AGG[i]["hm"]), "Other") for i in IDS])
SEED = 20261130


def wcsv(df, name):
    with open(P1 / name, "w", encoding="utf-8", newline="") as f: f.write(HDR); df.to_csv(f, index=False)


def u(rng, dist, size):
    return rng.uniform(-1, 1, size) if dist == "rect" else rng.triangular(-1, 0, 1, size)


def var_u(dist): return 1 / 3 if dist == "rect" else 1 / 6


# ---------- electricity: scenarios by current band (PF 0.8) ----------
EL = pd.read_csv(P1 / "e2_elec_lowload_bands.csv", comment="#").set_index("id").loc[IDS]
SH = {b: EL[f"pf0.8_energy_{b}"].to_numpy() for b in ("ltImin", "Imin_Itr", "geItr")}
ESCEN = {  # (a_ltImin, a_Imin_Itr, a_geItr) [%], miss_ltImin
    "E1_1pct": (1, 1, 1, False), "E2": (1.5, 1.5, 1, False), "E3": (5, 5, 1, False), "E4_miss": (1.5, 1.5, 1, True),
    "EM_MIDB_2pct": (2, 2, 2, False), "EM_miss": (2, 2, 2, True),
    # ADDENDUM 1 §B: main MID2_lt5; sensitivity
    "MID2_lt5": (5, 2, 2, False), "MID2_lt10": (10, 2, 2, False), "MID2_miss": (2, 2, 2, True),
    "MID25_lt5": (5, 2.5, 2.5, False), "IEC1_lt5": (5, 1, 1, False)}


def elec_err(rng, scen, dist, n_draw, idx=None):
    """relative electricity error (fraction), systematic by band; returns n_draw × n_sys."""
    a1, a2, a3, miss = ESCEN[scen]; ii = slice(None) if idx is None else idx
    s1, s2, s3 = SH["ltImin"][ii], SH["Imin_Itr"][ii], SH["geItr"][ii]; n = len(s1)
    e = (s2 * a2 * u(rng, dist, (n_draw, n)) + s3 * a3 * u(rng, dist, (n_draw, n))) / 100
    e = e + (-s1 * rng.uniform(0, 1, (n_draw, n)) if miss else s1 * a1 * u(rng, dist, (n_draw, n)) / 100)
    return e


# ---------- layer A ----------
def layerA_draws(rng, i, dist, T, mult, dt, n_draw):
    a = AGG[IDS[i]]["A"][dt]; Ab = a["Abar"] * mult                     # 3 components, %
    us = u(rng, dist, (n_draw, 3))
    if T == "T1":
        eq = us @ Ab
    else:
        sd = np.sqrt(0.25 * (a["w_day"] * mult) ** 2 @ np.ones(366) * var_u(dist))   # 3
        eq = 0.5 * us @ Ab + rng.standard_normal((n_draw, 3)) @ sd
    return eq / 100


def run_A():
    rng = np.random.default_rng(SEED); rows = []; conv = []
    for dist in ("rect", "tri"):
        for T in ("T1", "T2"):
            for mult in (1, 2):
                for dt in ("std", "ax2"):
                    for i in range(N):
                        eq = layerA_draws(rng, i, dist, T, mult, dt, 20000)
                        ee = elec_err(rng, "E1_1pct", dist, 20000, idx=[i])[:, 0] * mult
                        x = SPF[i] * (1 + ee) / (1 + eq)
                        q = np.percentile(x, [2.5, 50, 97.5]); hw = (q[2] - q[0]) / 2
                        if dist == "rect" and T == "T1" and mult == 1 and dt == "std":
                            q1 = np.percentile(x[:10000], [2.5, 97.5]); conv.append(abs((q1[1] - q1[0]) / 2 - hw))
                        rows.append({"id": IDS[i], "brand": BRAND[i], "dist": dist, "time_corr": T, "mpe_mult": mult, "dTmin": dt,
                                     "spf_rep": SPF[i], "q025": q[0], "q50": q[1], "q975": q[2], "halfwidth95": hw})
    A = pd.DataFrame(rows); wcsv(A, "e2_layerA.csv")
    # check the T2 normal approximation by full draws on 5 systems
    chk = []
    for i in rng.choice(N, 5, replace=False):
        a = AGG[IDS[i]]["A"]["std"]; nd = 4000
        full = 0.5 * u(rng, "rect", (nd, 3)) @ a["Abar"] + np.einsum("kd,nkd->n", a["w_day"] * 0.5, u(rng, "rect", (nd, 3, 366)))
        appr = layerA_draws(rng, i, "rect", "T2", 1, "std", nd) * 100
        chk.append({"id": IDS[i], "sd_full": float(full.std()), "sd_normal_approx": float(appr.std())})
    rs = np.random.default_rng(SEED + 1); bidx = rs.integers(0, N, (2000, N))
    summ = []
    for key, g in A.groupby(["dist", "time_corr", "mpe_mult", "dTmin"]):
        hw = g.sort_values("id").halfwidth95.to_numpy()
        summ.append({"dist": key[0], "time_corr": key[1], "mpe_mult": key[2], "dTmin": key[3],
                     "median_hw": float(np.median(hw)), "median_hw_ci": np.percentile(np.median(hw[bidx], 1), [2.5, 97.5]).round(4).tolist(),
                     "frac_ge025": float(np.mean(hw >= .25)), "frac_ge025_ci": np.percentile(np.mean(hw[bidx] >= .25, 1), [2.5, 97.5]).round(4).tolist(),
                     "frac_ge010": float(np.mean(hw >= .10)), "frac_ge010_ci": np.percentile(np.mean(hw[bidx] >= .10, 1), [2.5, 97.5]).round(4).tolist()})
    P0s = pd.read_csv(P0 / "pilot_budget_summary.csv")
    p0 = {f"{r.dist}|x{r.mpe_mult}": r.U95_spf_median for r in P0s[P0s.heat_scenario == "mpe_brand"].itertuples()}
    out = {"summary": summ, "P0_k2_brand": p0, "convergence_max_abs_diff_10k_vs_20k": float(max(conv)), "T2_normal_check": chk}
    json.dump(out, open(P1 / "e2_layerA_summary.json", "w", encoding="utf-8"), indent=1)
    return out


# ---------- layer B ----------
MOD = json.load(open(P1 / "e2_layerB_model.json", encoding="utf-8")); BOOT = np.load(os.path.join(os.environ.get("HPM_DATA", "hpm_cache"), "p1_layerB_boot.npz"))
W = np.array([AGG[i]["W_cov"] if np.isfinite(AGG[i]["W_cov"]) else AGG[i]["W_all"] for i in IDS])


def theta_draws(rng, variant, n):
    """returns dict of arrays of length n: mu for each manufacturer in the fleet (Axioma, Sontex, pooled), beta, sigma_m."""
    groups = MOD["variants"][variant]["groups"]; B = BOOT[variant]; k = rng.integers(0, len(B), n)
    mu = {g: B[k, j].copy() for j, g in enumerate(groups)}; beta = B[k, len(groups)]; sm = B[k, len(groups) + 1]
    dO = rng.uniform(-1, 1, n) + rng.normal(0, .3, n)
    for g in ("Axioma", "Sontex"):
        if g in mu: mu[g] += dO
    if "BRE" in mu: mu["BRE"] += rng.uniform(-.2, .2, n)
    M = np.vstack(list(mu.values())); pm, ps = M.mean(0), (M.std(0, ddof=1) if len(M) > 1 else np.zeros(n))
    return mu, beta, sm, pm, ps


def layerB_joint(rng, variant, n, elec="E1_1pct", dist="rect"):
    """joint draws n × N: SPF_true; θ shared within each draw; m_s specific to each system."""
    mu, beta, sm, pm, ps = theta_draws(rng, variant, n)
    MU = np.empty((n, N))
    pooled = {b: pm + ps * rng.standard_normal(n) for b in ("Kamstrup", "Danfoss", "Sharky", "Other")}
    for j, b in enumerate(BRAND):
        if variant == "bre": MU[:, j] = mu["BRE"]
        elif b in mu: MU[:, j] = mu[b]
        else: MU[:, j] = pooled[b]
    eq = (MU + beta[:, None] * (W[None, :] - .25) + sm[:, None] * rng.standard_normal((n, N))) / 100
    ee = elec_err(rng, elec, dist, n)
    return SPF[None, :] * (1 + ee) / (1 + eq), eq


def summarize_B(X, eq):
    q = np.percentile(X, [2.5, 50, 97.5], axis=0); hw = (q[2] - q[0]) / 2
    return q, hw, np.median(SPF[None, :] / (1 + eq) - SPF[None, :], axis=0)


def run_B():
    rng = np.random.default_rng(SEED + 10); rows = []; G = {}
    for variant in ("pooled", "oem", "bre"):
        X, eq = layerB_joint(rng, variant, 4000)
        q, hw, bias = summarize_B(X, eq)
        maxdev = np.maximum(np.abs(q[0] - SPF), np.abs(q[2] - SPF))
        for j in range(N):
            rows.append({"id": IDS[j], "brand": BRAND[j], "variant": variant, "spf_rep": SPF[j], "W_cov": W[j], "frac_cov": AGG[IDS[j]]["frac_cov"],
                         "pooled_brand": BRAND[j] not in ("Axioma", "Sontex") and variant != "bre",
                         "bias_expected": bias[j], "q025": q[0][j], "q50": q[1][j], "q975": q[2][j], "U95_B_halfwidth": hw[j], "maxdev_from_rep": maxdev[j]})
        # G1: conditional share given θ (200 θ × 400 draws of m, δ, electricity), combined with bootstrap by system
        fr25, fr10 = [], []
        rs = np.random.default_rng(SEED + 20)
        groups = MOD["variants"][variant]["groups"]; Bv = BOOT[variant]
        for t in rs.integers(0, len(Bv), 200):
            sub = np.random.default_rng(int(t) + 7)
            mu = {g: Bv[t, k] for k, g in enumerate(groups)}; beta = Bv[t, len(groups)]; sm = Bv[t, len(groups) + 1]
            n = 400; dO = sub.uniform(-1, 1, n) + sub.normal(0, .3, n)
            vals = np.array(list(mu.values())); pm, ps = vals.mean(), (vals.std(ddof=1) if len(vals) > 1 else 0.0)
            MU = np.empty((n, N))
            for j, b in enumerate(BRAND):
                if variant == "bre": MU[:, j] = mu["BRE"] + sub.uniform(-.2, .2, n)
                elif b in ("Axioma", "Sontex") and b in mu: MU[:, j] = mu[b] + dO
                else: MU[:, j] = pm + ps * sub.standard_normal(n)
            eqc = (MU + beta * (W[None, :] - .25) + sm * sub.standard_normal((n, N))) / 100
            Xc = SPF[None, :] * (1 + elec_err(sub, "E1_1pct", "rect", n)) / (1 + eqc)
            qq = np.percentile(Xc, [2.5, 97.5], axis=0); h = (qq[1] - qq[0]) / 2
            bi = rs.integers(0, N, N); fr25.append(np.mean(h[bi] >= .25)); fr10.append(np.mean(h[bi] < .10))
        G[variant] = {"frac_ge025_marginal": float(np.mean(hw >= .25)), "frac_lt010_marginal": float(np.mean(hw < .10)),
                      "frac_ge025_cond_median": float(np.median(fr25)), "frac_ge025_ci95": np.percentile(fr25, [2.5, 97.5]).round(4).tolist(),
                      "frac_lt010_cond_median": float(np.median(fr10)), "frac_lt010_ci95": np.percentile(fr10, [2.5, 97.5]).round(4).tolist(),
                      "median_U95_B": float(np.median(hw)), "median_bias_by_brand": pd.Series(bias).groupby(BRAND).median().round(4).to_dict(),
                      "median_U95_by_brand": pd.Series(hw).groupby(BRAND).median().round(4).to_dict()}
        lo, hi = G[variant]["frac_ge025_ci95"]; lo10, hi10 = G[variant]["frac_lt010_ci95"]
        G[variant]["G1_branch"] = ("inconclusive" if (lo < .20 <= hi) and (lo10 < .80 <= hi10) else
                                   ">=20% of systems >= ±0.25" if lo >= .20 else (">=80% of systems < ±0.10 (negative)" if lo10 >= .80 else "intermediate"))
    wcsv(pd.DataFrame(rows), "e2_layerB.csv")
    json.dump(G, open(P1 / "e2_layerB_G1.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    return G


# ---------- step 5: electricity share ----------
def run_E():
    rng = np.random.default_rng(SEED + 30); rows = []
    for scen in ESCEN:
        eeA = elec_err(rng, scen, "rect", 20000)
        for lay in ("A", "B"):
            if lay == "A":
                eq = np.column_stack([layerA_draws(rng, i, "rect", "T1", 1, "std", 20000) for i in range(N)])
            else:
                _, eq = layerB_joint(rng, "pooled", 20000, elec=scen)
            vq = np.var(np.log1p(eq), 0); ve = np.var(np.log1p(eeA), 0); X = SPF[None, :] * (1 + eeA) / (1 + eq)
            qq = np.percentile(X, [2.5, 97.5], axis=0)
            for j in range(N):
                rows.append({"id": IDS[j], "scenario": scen, "layer": lay, "elec_var_share": ve[j] / (ve[j] + vq[j]),
                             "elec_bias_median": float(np.median(eeA[:, j])), "halfwidth95": (qq[1][j] - qq[0][j]) / 2})
    E = pd.DataFrame(rows)
    EB = EL.reset_index().rename(columns={"index": "id"})
    out = E.merge(EB, on="id", how="left"); wcsv(out, "e2_elec_lowload.csv")
    bidx = np.random.default_rng(SEED + 31).integers(0, N, (2000, N))
    g3 = {}
    for pf in (0.5, 0.8, 1.0):
        for lab in ("ltItr", "ltImin"):
            v = EL[f"pf{pf}_energy_{lab}"].to_numpy() if lab == "ltItr" else EL[f"pf{pf}_energy_ltImin"].to_numpy()
            g3[f"pf{pf}_{lab}"] = {"frac_sys_ge5pct": float(np.mean(v >= .05)), "ci95": np.percentile(np.mean(v[bidx] >= .05, 1), [2.5, 97.5]).round(4).tolist(),
                                   "median_share": float(np.median(v)), "p90_share": float(np.percentile(v, 90))}
    shares = E.groupby(["scenario", "layer"]).agg(elec_var_share_median=("elec_var_share", "median"), hw_median=("halfwidth95", "median"),
                                                  elec_bias_median=("elec_bias_median", "median")).reset_index()
    summ = {"G3": g3, "G3_rule": "pf0.8_ltItr frac_sys_ge5pct >= 0.20 (Itr = 0.5 A UNVERIFIED); ADDENDUM 1 §C: also report ltImin (main)",
            "G3_pass": g3["pf0.8_ltItr"]["frac_sys_ge5pct"] >= .2, "G3_ltImin_pf0.8": g3["pf0.8_ltImin"],
            "standby_W_median": float(EL.standby_median_W.median()), "n_not_SDM120": int(EL.meter_not_SDM120.sum()), "shares": shares.to_dict("records")}
    json.dump(summ, open(P1 / "e2_elec_summary.json", "w", encoding="utf-8"), indent=1, default=float)
    return summ


# ---------- step 6: M1 ----------
def m1_from(X, lab):
    n = X.shape[0]; res = []
    same = BRAND[:, None] == BRAND[None, :]
    terc = pd.qcut(SPF, 3, labels=False)
    for i in range(N - 1):
        D = X[:, i:i + 1] - X[:, i + 1:]
        lo, med, hi = np.percentile(D, [2.5, 50, 97.5], axis=0)
        resol = (lo > 0) | (hi < 0)
        d95 = (hi - lo) / 2 + np.abs(med - (SPF[i] - SPF[i + 1:]))
        for k, j in enumerate(range(i + 1, N)):
            res.append((i, j, resol[k], d95[k], same[i, j], int(round((terc[i] + terc[j]) / 2))))
    P = pd.DataFrame(res, columns=["i", "j", "resolvable", "d95", "same_brand", "spf_tercile"])
    ranks = (-X).argsort(1).argsort(1) + 1
    rlo, rhi = np.percentile(ranks, [2.5, 97.5], axis=0); width = rhi - rlo
    top = np.argsort(-SPF)[:36]
    stay = np.mean(ranks[:, top] <= 36, axis=0)
    rank_rows = pd.DataFrame({"id": IDS, "brand": BRAND, "spf_rep": SPF, "rank_nominal": (-SPF).argsort().argsort() + 1,
                              "rank_lo95": rlo, "rank_hi95": rhi, "rank_width95": width, "layer": lab})
    summ = {"layer": lab, "frac_pairs_resolvable": float(P.resolvable.mean()), "frac_pairs_unresolvable": float(1 - P.resolvable.mean()),
            "frac_resolvable_same_brand": float(P[P.same_brand].resolvable.mean()), "frac_resolvable_diff_brand": float(P[~P.same_brand].resolvable.mean()),
            "rank_width95_median": float(np.median(width)), "rank_width95_IQR": np.percentile(width, [25, 75]).tolist(),
            "top10pct_stay_prob_mean": float(stay.mean()),
            "min_resolvable_dSPF_median_by": P.groupby(["same_brand", "spf_tercile"]).d95.median().round(3).reset_index().to_dict("records"),
            "min_resolvable_dSPF_median": float(P.d95.median())}
    return summ, rank_rows


def run_M():
    rng = np.random.default_rng(SEED + 40); S, RR = [], []
    XA = np.column_stack([SPF[i] * (1 + elec_err(rng, "E1_1pct", "rect", 4000, idx=[i])[:, 0]) / (1 + layerA_draws(rng, i, "rect", "T1", 1, "std", 4000)) for i in range(N)])
    XB, _ = layerB_joint(rng, "pooled", 4000, elec="E1_1pct")
    XBE, _ = layerB_joint(rng, "pooled", 4000, elec="E2")
    XBM, _ = layerB_joint(rng, "pooled", 4000, elec="EM_MIDB_2pct")
    XBMAIN, _ = layerB_joint(rng, "pooled", 4000, elec="MID2_lt5")      # ADDENDUM 1 §B (main)
    for X, lab in ((XA, "A_rect_T1_x1"), (XB, "B_pooled"), (XBE, "B_pooled+elecE2"), (XBM, "B_pooled+elecEM_MIDB"), (XBMAIN, "B_pooled+elecMID2_lt5")):
        s, r = m1_from(X.astype(np.float64), lab); S.append(s); RR.append(r)
    sB = S[1]; S.append({"G2_rule": ">=20% of pairs not resolvable (layer B) or median 95% rank-interval width >= 30",
                         "G2_pass": bool(sB["frac_pairs_unresolvable"] >= .2 or sB["rank_width95_median"] >= 30)})
    with open(P1 / "m1_resolvability.json", "w", encoding="utf-8") as f: json.dump(S, f, indent=1, default=float, ensure_ascii=False)
    flat = pd.DataFrame([{k: v for k, v in s.items() if not isinstance(v, (list, dict))} for s in S[:-1]]); wcsv(flat, "m1_resolvability.csv")
    R = pd.concat(RR); wcsv(R, "m1_rank_intervals.csv")
    fig, axs = plt.subplots(1, 2, figsize=(9, 4), sharey=True)
    for ax, lab in zip(axs, ("A_rect_T1_x1", "B_pooled")):
        r = R[R.layer == lab].sort_values("rank_nominal")
        ax.vlines(r.rank_nominal, r.rank_lo95, r.rank_hi95, lw=.6, color="#1f5fa8"); ax.plot([0, N], [0, N], "k-", lw=.5)
        ax.set_title(f"EXPLORATORY — 95% rank interval, layer {lab.split('_')[0]}", fontsize=8.5, loc="left"); ax.set_xlabel("Nominal rank by reported SPF")
    axs[0].set_ylabel("Rank (95% interval)"); fig.tight_layout(); fig.savefig(P1 / "figs" / "m1_rank_intervals.png", dpi=200); plt.close(fig)
    return S


if __name__ == "__main__":
    what = sys.argv[1:] or ["A", "B", "E", "M"]
    for w in what:
        r = {"A": run_A, "B": run_B, "E": run_E, "M": run_M}[w]()
        print(w, json.dumps(r, default=float, ensure_ascii=False)[:3000], flush=True)
