"""P2 steps 4–6: E2 (layer A, layer B, electricity, Domoney table), M1 (H3, H4), M2 (year pairs), H3/H4 sensitivity. PLAN §3–§7. Seed 20261130.
Reuses pure functions of code/p1_mc.py (layerA_draws, elec_err, theta_draws, layerB_joint, summarize_B, u, var_u) by reassigning
module globals for the V1 fleet (does not call P1 run_*, writes nothing to P1). Layer B parameters frozen (P1).
Reads $HPM_DATA/p2_agg.pkl, P2/e1_v1_by_system.csv, P2/e2_v1_elec_bands.csv; S0 side for M2: $HPM_DATA/p1_agg.pkl, P1/e2_elec_lowload_bands.csv."""
import os
import json, pickle, sys, time
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parent))
import p1_mc as P
ROOT = Path(__file__).resolve().parent.parent; P2 = ROOT / "P2"; FIG = P2 / "figs"; FIG.mkdir(exist_ok=True)
HDR = "# PLANNED P2 — V1 set (12/2024–11/2025), PLAN_P2_N08.md; layer A is the MPE envelope (Monte Carlo), not U95\n"
SEED = 20261130; NB = 2000
AGG_S0, EL_S0 = P.AGG, P.EL.copy()                       # S0 side (P1) for M2, kept before reassignment
AGG2 = pickle.load(open(os.path.join(os.environ.get("HPM_DATA", "hpm_cache"), "p2_agg.pkl"), "rb"))
E1 = pd.read_csv(P2 / "e1_v1_by_system.csv", comment="#").set_index("id")
IDS2 = sorted(i for i in AGG2 if AGG2[i]["status"] == "OK")
EL2 = pd.read_csv(P2 / "e2_v1_elec_bands.csv", comment="#").set_index("id").loc[IDS2]
BRANDS = ("Axioma", "Sontex", "Kamstrup", "Danfoss", "Sharky")


def brand_of(hm): return next((b for b in BRANDS if b in hm), "Other")


def set_fleet(wkey="W_cov"):
    P.AGG = AGG2; P.IDS = IDS2; P.N = len(IDS2)
    P.SPF = np.array([AGG2[i]["spf"] for i in IDS2]); P.BRAND = np.array([brand_of(AGG2[i]["hm"]) for i in IDS2])
    P.W = np.array([AGG2[i][wkey] if np.isfinite(AGG2[i][wkey]) else AGG2[i]["W_all"] for i in IDS2])
    P.SH = {b: EL2[f"pf0.8_energy_{b}"].to_numpy() for b in ("ltImin", "Imin_Itr", "geItr")}


set_fleet(); N = P.N; SPF = P.SPF; BRAND = P.BRAND; NTOP = int(round(0.1 * N))


def wcsv(df, name):
    with open(P2 / name, "w", encoding="utf-8", newline="") as f: f.write(HDR); df.to_csv(f, index=False)


def XA(rng, n, elec="MID2_lt5", dist="rect", T="T1", mult=1, dt="std"):
    """layer A + electricity: n × N (ε specific to each system), as in P1 run_M."""
    cols = []
    for i in range(N):
        ee = P.elec_err(rng, elec, dist, n, idx=[i])[:, 0] * mult
        cols.append(SPF[i] * (1 + ee) / (1 + P.layerA_draws(rng, i, dist, T, mult, dt, n)))
    return np.column_stack(cols)


def m1(X, lab):
    """= p1_mc.m1_from, top 10 % = round(0.1·N) (PLAN §3); also returns the non-resolution matrix U."""
    same = BRAND[:, None] == BRAND[None, :]; terc = pd.qcut(SPF, 3, labels=False)
    U = np.zeros((N, N)); res = []
    for i in range(N - 1):
        D = X[:, i:i + 1] - X[:, i + 1:]
        lo, med, hi = np.percentile(D, [2.5, 50, 97.5], axis=0)
        resol = (lo > 0) | (hi < 0); d95 = (hi - lo) / 2 + np.abs(med - (SPF[i] - SPF[i + 1:]))
        U[i, i + 1:] = ~resol; U[i + 1:, i] = ~resol
        for k, j in enumerate(range(i + 1, N)):
            res.append((i, j, resol[k], d95[k], same[i, j], int(round((terc[i] + terc[j]) / 2))))
    Pp = pd.DataFrame(res, columns=["i", "j", "resolvable", "d95", "same_brand", "spf_tercile"])
    ranks = (-X).argsort(1).argsort(1) + 1
    rlo, rhi = np.percentile(ranks, [2.5, 97.5], axis=0); width = rhi - rlo
    top = np.argsort(-SPF)[:NTOP]; stay = np.mean(ranks[:, top] <= NTOP, axis=0)
    rr = pd.DataFrame({"id": IDS2, "brand": BRAND, "spf_rep": SPF, "rank_nominal": (-SPF).argsort().argsort() + 1,
                       "rank_lo95": rlo, "rank_hi95": rhi, "rank_width95": width, "layer": lab})
    s = {"layer": lab, "N": N, "frac_pairs_resolvable": float(Pp.resolvable.mean()), "frac_pairs_unresolvable": float(1 - Pp.resolvable.mean()),
         "frac_resolvable_same_brand": float(Pp[Pp.same_brand].resolvable.mean()), "frac_resolvable_diff_brand": float(Pp[~Pp.same_brand].resolvable.mean()),
         "rank_width95_median": float(np.median(width)), "rank_width95_median_frac_N": float(np.median(width) / N),
         "rank_width95_IQR": np.percentile(width, [25, 75]).tolist(), "top10pct_n": NTOP, "top10pct_stay_prob_mean": float(stay.mean()),
         "min_resolvable_dSPF_median_by": Pp.groupby(["same_brand", "spf_tercile"]).d95.median().round(3).reset_index().to_dict("records"),
         "min_resolvable_dSPF_median": float(Pp.d95.median()),
         "min_resolvable_dSPF_median_same_brand": float(Pp[Pp.same_brand].d95.median()), "min_resolvable_dSPF_median_diff_brand": float(Pp[~Pp.same_brand].d95.median())}
    return s, rr, U, Pp


def h3h4(X, U, seed):
    """H3: median rank-interval width / N, system bootstrap (re-ranking within the sample, first 1 000 draws). H4: share of unresolved pairs, count-weight bootstrap."""
    rng = np.random.default_rng(seed); Xs = X[:1000]; b3, b4 = [], []
    for _ in range(NB):
        idx = rng.integers(0, N, N)
        rk = (-Xs[:, idx]).argsort(1).argsort(1) + 1
        lo, hi = np.percentile(rk, [2.5, 97.5], axis=0); b3.append(np.median(hi - lo) / N)
        c = np.bincount(idx, minlength=N).astype(float)
        b4.append((c @ U @ c) / (c.sum() ** 2 - (c ** 2).sum()))
    ranks = (-X).argsort(1).argsort(1) + 1; lo, hi = np.percentile(ranks, [2.5, 97.5], axis=0)
    e3 = float(np.median(hi - lo) / N); e4 = float(U[np.triu_indices(N, 1)].mean())
    c3 = np.percentile(b3, [2.5, 97.5]).tolist(); c4 = np.percentile(b4, [2.5, 97.5]).tolist()
    return {"H3_est": e3, "H3_est_ranks": e3 * N, "H3_ci95": c3, "H3_pass": c3[0] >= 0.085,
            "H4_est": e4, "H4_ci95": c4, "H4_pass": c4[0] >= 0.20}


def hw_cols(X):
    q = np.percentile(X, [2.5, 97.5], axis=0); return (q[1] - q[0]) / 2


def med_ci(v, seed):
    idx = np.random.default_rng(seed).integers(0, len(v), (NB, len(v)))
    return float(np.median(v)), np.percentile(np.median(v[idx], 1), [2.5, 97.5]).round(4).tolist()


# ---------------- E2 ----------------
def run_E2():
    rng = np.random.default_rng(SEED + 100); out = {}
    # layer A (20 000 draws / system), rectangular T1 ×1, standard ΔΘmin; main electricity and ±1 %
    rowsA = []
    for elec in ("MID2_lt5", "E1_1pct"):
        X = XA(rng, 20000, elec=elec); q = np.percentile(X, [2.5, 50, 97.5], axis=0)
        for j in range(N):
            rowsA.append({"id": IDS2[j], "brand": BRAND[j], "elec": elec, "spf_rep": SPF[j], "q025": q[0][j], "q50": q[1][j], "q975": q[2][j],
                          "halfwidth95_layerA": (q[2][j] - q[0][j]) / 2})
    A = pd.DataFrame(rowsA); wcsv(A, "e2_v1_layerA.csv")
    for elec, g in A.groupby("elec"):
        hw = g.halfwidth95_layerA.to_numpy(); m, ci = med_ci(hw, SEED + 101)
        out[f"layerA_{elec}"] = {"median_hw": m, "median_hw_ci95": ci, "frac_ge025": float(np.mean(hw >= .25)), "frac_ge010": float(np.mean(hw >= .10)),
                                 "median_hw_by_brand": g.groupby("brand").halfwidth95_layerA.median().round(4).to_dict()}
    # layer B (4 000 joint draws): pooled, OEM, BRE × main electricity, ±1 %
    rowsB = []
    for variant in ("pooled", "oem", "bre"):
        for elec in ("MID2_lt5", "E1_1pct"):
            X, eq = P.layerB_joint(rng, variant, 4000, elec=elec); q, hw, bias = P.summarize_B(X, eq)
            for j in range(N):
                rowsB.append({"id": IDS2[j], "brand": BRAND[j], "variant": variant, "elec": elec, "spf_rep": SPF[j], "W": P.W[j],
                              "frac_cov": AGG2[IDS2[j]]["frac_cov"], "pooled_brand": BRAND[j] not in ("Axioma", "Sontex") and variant != "bre",
                              "bias_expected": bias[j], "q025": q[0][j], "q50": q[1][j], "q975": q[2][j], "U95_B_halfwidth": hw[j]})
            m, ci = med_ci(hw, SEED + 102)
            out[f"layerB_{variant}_{elec}"] = {"median_U95_B": m, "median_U95_B_ci95": ci, "frac_ge025": float(np.mean(hw >= .25)), "frac_lt010": float(np.mean(hw < .10)),
                                               "median_U95_by_brand": pd.Series(hw).groupby(BRAND).median().round(4).to_dict(),
                                               "median_bias_by_brand": pd.Series(bias).groupby(BRAND).median().round(4).to_dict()}
    B = pd.DataFrame(rowsB); wcsv(B, "e2_v1_layerB.csv")
    # electricity: share in the variance of log SPF (as in P1 run_E), all scenarios
    rowsE = []
    for scen in P.ESCEN:
        eeA = P.elec_err(rng, scen, "rect", 20000)
        for lay in ("A", "B"):
            eq = (np.column_stack([P.layerA_draws(rng, i, "rect", "T1", 1, "std", 20000) for i in range(N)]) if lay == "A"
                  else P.layerB_joint(rng, "pooled", 20000, elec=scen)[1])
            vq = np.var(np.log1p(eq), 0); ve = np.var(np.log1p(eeA), 0); X = SPF[None, :] * (1 + eeA) / (1 + eq)
            hw = hw_cols(X)
            for j in range(N):
                rowsE.append({"id": IDS2[j], "scenario": scen, "layer": lay, "elec_var_share": ve[j] / (ve[j] + vq[j]),
                              "elec_bias_median": float(np.median(eeA[:, j])), "halfwidth95": hw[j]})
    Ed = pd.DataFrame(rowsE).merge(EL2.reset_index(), on="id", how="left"); wcsv(Ed, "e2_v1_elec.csv")
    out["elec_shares"] = Ed.groupby(["scenario", "layer"]).agg(elec_var_share_median=("elec_var_share", "median"), hw_median=("halfwidth95", "median"),
                                                               elec_bias_median=("elec_bias_median", "median")).reset_index().to_dict("records")
    bidx = np.random.default_rng(SEED + 103).integers(0, N, (NB, N)); g3 = {}
    for pf in (0.5, 0.8, 1.0):
        for lab in ("ltItr", "ltImin"):
            v = EL2[f"pf{pf}_energy_{lab}"].to_numpy()
            g3[f"pf{pf}_{lab}"] = {"frac_sys_ge5pct": float(np.mean(v >= .05)), "ci95": np.percentile(np.mean(v[bidx] >= .05, 1), [2.5, 97.5]).round(4).tolist(),
                                   "median_share": float(np.median(v)), "p90_share": float(np.percentile(v, 90))}
    out["elec_lowload"] = g3; out["standby_W_median"] = float(EL2.standby_median_W.median()); out["n_not_SDM120"] = int(EL2.meter_not_SDM120.sum())
    # Domoney table (U_dom copied verbatim from code/p1_domoney.py; not imported because that module writes P1 files on import)
    QP = 1.5

    def U_dom(spf, dT, q, dtmin):
        d = max(dT, 0.5); ac = 0.5 + dtmin / d; at = 0.5 + 3 * dtmin / d
        af = min(2 + 0.02 * QP / q, 5) if np.isfinite(q) and q > 0 else 2.0
        uq = np.sqrt(ac ** 2 + at ** 2 + af ** 2) / np.sqrt(3) / 100; ue = 1 / np.sqrt(3) / 100
        return 2 * spf * np.sqrt(uq ** 2 + ue ** 2)
    from p1_agg import dtmin_of
    Ah = A[A.elec == "E1_1pct"].set_index("id").halfwidth95_layerA; Bh = B[(B.variant == "pooled") & (B.elec == "E1_1pct")].set_index("id").U95_B_halfwidth
    rowsD = []
    for sid in IDS2:
        r = E1.loc[sid]; dtm = dtmin_of(AGG2[sid]["hm"]); s = AGG2[sid]["spf"]
        rowsD.append({"id": sid, "spf_rep": s, "dT_op_timemean_run": r.dT_timemean_run, "dT_op_energyw": r.dT_w, "dT_op_SH_timemean": r.dT_op_SH_timemean,
                      "q_op_m3h": r.q_op_m3h, "U_dom_timemean": U_dom(s, r.dT_timemean_run, r.q_op_m3h, dtm), "U_dom_energyw": U_dom(s, r.dT_w, r.q_op_m3h, dtm),
                      "U_dom_SH": U_dom(s, r.dT_op_SH_timemean, r.q_op_m3h, dtm) if np.isfinite(r.dT_op_SH_timemean) else np.nan,
                      "hw_layerA_MC_elec1pct": Ah.loc[sid], "U95_layerB_pooled_elec1pct": Bh.loc[sid], "envelope_arith": r.envelope_arith})
    Dd = pd.DataFrame(rowsD); wcsv(Dd, "e2_v1_domoney_point_vs_distribution.csv"); dom = {}
    for c in ["U_dom_timemean", "U_dom_energyw", "U_dom_SH", "hw_layerA_MC_elec1pct", "U95_layerB_pooled_elec1pct", "envelope_arith"]:
        v = Dd[c].to_numpy(dtype=float); v = v[np.isfinite(v)]; m, ci = med_ci(v, SEED + 104)
        dom[c] = {"median": m, "ci95": ci, "frac_ge010": float(np.mean(v >= .10)), "frac_ge025": float(np.mean(v >= .25)),
                  "frac_within_0.10_0.15": float(np.mean((v >= .10) & (v <= .15)))}
    dom["ratio_layerA_over_Udom_timemean_median"] = float(np.nanmedian(Dd.hw_layerA_MC_elec1pct / Dd.U_dom_timemean))
    dom["ratio_layerB_over_Udom_timemean_median"] = float(np.nanmedian(Dd.U95_layerB_pooled_elec1pct / Dd.U_dom_timemean))
    dom["median_dT_op_timemean_run"] = float(Dd.dT_op_timemean_run.median())
    out["domoney"] = dom; out["N"] = N; out["header"] = HDR.strip("# \n")
    json.dump(out, open(P2 / "e2_v1_summary.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=float)
    return out


# ---------------- M1 + H3/H4 ----------------
def run_M1():
    rng = np.random.default_rng(SEED + 200); S, RR, H, store = [], [], {}, {}
    layers = [("A", lambda: XA(rng, 4000)),
              ("B_pooled", lambda: P.layerB_joint(rng, "pooled", 4000, elec="MID2_lt5")[0]),
              ("B_oem", lambda: P.layerB_joint(rng, "oem", 4000, elec="MID2_lt5")[0]),
              ("B_bre", lambda: P.layerB_joint(rng, "bre", 4000, elec="MID2_lt5")[0]),
              ("A_elec1pct_P1cmp", lambda: XA(rng, 4000, elec="E1_1pct")),
              ("B_pooled_elec1pct_P1cmp", lambda: P.layerB_joint(rng, "pooled", 4000, elec="E1_1pct")[0])]
    for k, (lab, fx) in enumerate(layers):
        X = fx().astype(np.float64); s, rr, U, Pp = m1(X, lab); S.append(s); RR.append(rr)
        h = h3h4(X, U, SEED + 210 + k); H[lab] = h; s.update(h); store[lab] = (X, Pp)
        print(lab, json.dumps({kk: s[kk] for kk in ("rank_width95_median", "frac_pairs_unresolvable", "H3_ci95", "H4_ci95")}, default=float), flush=True)
    H["H3_robust_A_and_B_pooled"] = bool(H["A"]["H3_pass"] and H["B_pooled"]["H3_pass"])
    with open(P2 / "m1_v1_resolvability.json", "w", encoding="utf-8") as f:
        json.dump({"layers": S, "hypotheses": H, "rule": "PASS if the lower bound of the 95 % system-bootstrap CI >= threshold; H3 0.085·N, H4 0.20", "header": HDR.strip("# \n")},
                  f, indent=1, default=float, ensure_ascii=False)
    R = pd.concat(RR); wcsv(R, "m1_v1_rank_intervals.csv")
    fig, axs = plt.subplots(1, 2, figsize=(9, 4), sharey=True)
    for ax, lab in zip(axs, ("A", "B_pooled")):
        r = R[R.layer == lab].sort_values("rank_nominal")
        ax.vlines(r.rank_nominal, r.rank_lo95, r.rank_hi95, lw=.7, color="#1f5fa8"); ax.plot([0, N], [0, N], "k-", lw=.5)
        ax.set_title(f"V1 (n={N}) — 95% rank interval, layer {lab}", fontsize=8.5, loc="left"); ax.set_xlabel("Nominal rank by reported SPF")
    axs[0].set_ylabel("Rank (95% interval)"); fig.tight_layout(); fig.savefig(FIG / "m1_v1_rank_intervals.png", dpi=200); plt.close(fig)
    Pp = store["B_pooled"][1]; g = Pp.groupby(["spf_tercile", "same_brand"]).d95.median().unstack()
    fig, ax = plt.subplots(figsize=(5.2, 3.4)); xs = np.arange(len(g))
    ax.bar(xs - .18, g[True], .36, label="same meter brand", color="#2e8b57"); ax.bar(xs + .18, g[False], .36, label="different meter brand", color="#c0504d")
    ax.set_xticks(xs); ax.set_xticklabels(["low", "mid", "high"]); ax.set_xlabel("SPF tercile of the pair"); ax.set_ylabel("Smallest resolvable ΔSPF (median d95)")
    ax.set_title(f"V1 — layer B pooled + MID class B electricity", fontsize=8.5, loc="left"); ax.legend(fontsize=7.5); fig.tight_layout()
    fig.savefig(FIG / "m1_v1_min_resolvable_dSPF.png", dpi=200); plt.close(fig)
    return S, H, store


# ---------------- M2 ----------------
def run_M2(store):
    rng = np.random.default_rng(SEED + 300)
    pairs = [s for s in IDS2 if s in AGG_S0]; jj = np.array([IDS2.index(s) for s in pairs]); n_p = len(pairs); nd = 4000
    S0spf = np.array([AGG_S0[s]["spf"] for s in pairs]); V1spf = SPF[jj]
    Ab = {y: np.array([(AGG_S0 if y == "S0" else AGG2)[s]["A"]["std"]["Abar"] for s in pairs]) for y in ("S0", "V1")}         # n_p × 3
    sdd = {y: np.sqrt((0.25 * ((np.array([(AGG_S0 if y == "S0" else AGG2)[s]["A"]["std"]["w_day"] for s in pairs]) ** 2).sum(2)) * P.var_u("rect")).sum(1))
           for y in ("S0", "V1")}
    Wy = {"S0": np.array([AGG_S0[s]["W_cov"] if np.isfinite(AGG_S0[s]["W_cov"]) else AGG_S0[s]["W_all"] for s in pairs]), "V1": P.W[jj]}
    sh = {"S0": EL_S0.loc[pairs, [f"pf0.8_energy_{b}" for b in ("ltImin", "Imin_Itr", "geItr")]].to_numpy(),
          "V1": EL2.loc[pairs, [f"pf0.8_energy_{b}" for b in ("ltImin", "Imin_Itr", "geItr")]].to_numpy()}
    aE = np.array(P.ESCEN["MID2_lt5"][:3], dtype=float)
    br = BRAND[jj]

    def draws(variant, n):
        eps = P.u(rng, "rect", (n, n_p, 3))                                      # electricity by band, shared across both years
        eE = {y: (eps * (sh[y] * aE)[None]).sum(2) / 100 for y in ("S0", "V1")}
        if variant in ("A_T1", "A_T2"):
            uk = P.u(rng, "rect", (n, n_p, 3)); f = 1.0 if variant == "A_T1" else 0.5
            eQ = {y: f * (uk * Ab[y][None]).sum(2) / 100 for y in ("S0", "V1")}
            if variant == "A_T2":
                for y in ("S0", "V1"): eQ[y] = eQ[y] + rng.standard_normal((n, n_p)) * sdd[y][None] / 100
        else:
            mu, beta, sm, pm, ps = P.theta_draws(rng, "pooled", n); MU = np.empty((n, n_p))
            pooled = {b: pm + ps * rng.standard_normal(n) for b in ("Kamstrup", "Danfoss", "Sharky", "Other")}
            for k, b in enumerate(br): MU[:, k] = mu[b] if b in mu else pooled[b]
            m = sm[:, None] * rng.standard_normal((n, n_p))
            eQ = {y: (MU + beta[:, None] * (Wy[y][None] - .25) + m) / 100 for y in ("S0", "V1")}
        return eQ, eE

    out, rows = {"n_pairs": n_p, "note": "the S0 window is data already seen (P1)"}, []
    dSPF = S0spf - V1spf; t = (S0spf + V1spf) / 2
    rho_obs = float(spearmanr(S0spf, V1spf).statistic)
    # between-system: d95 of M1 with the same layer; (b) needs M1 with layer A T2
    XT2 = XA(np.random.default_rng(SEED + 310), 4000, T="T2"); _, _, _, PpT2 = m1(XT2.astype(np.float64), "A_T2")
    between = {"A_T1": store["A"][1].d95.median(), "A_T2": PpT2.d95.median(), "B_pooled": store["B_pooled"][1].d95.median()}
    for variant in ("A_T1", "A_T2", "B_pooled"):
        eQ, eE = draws(variant, nd)
        err = (S0spf * (1 + eE["S0"]) / (1 + eQ["S0"]) - S0spf) - (V1spf * (1 + eE["V1"]) / (1 + eQ["V1"]) - V1spf)
        lo, med, hi = np.percentile(err, [2.5, 50, 97.5], axis=0); d95w = (hi - lo) / 2 + np.abs(med)
        resolv = ((dSPF + lo) > 0) | ((dSPF + hi) < 0)
        eQ2, eE2 = draws(variant, 1000)
        rho_exp = np.array([spearmanr(t * (1 + eQ2["S0"][k]) / (1 + eE2["S0"][k]), t * (1 + eQ2["V1"][k]) / (1 + eE2["V1"][k])).statistic for k in range(1000)])
        out[variant] = {"median_d95_within": float(np.median(d95w)), "median_d95_between": float(between[variant]),
                        "ratio_within_over_between": float(np.median(d95w) / between[variant]),
                        "frac_sys_change_resolvable": float(resolv.mean()), "spearman_observed": rho_obs,
                        "spearman_expected_measurement_only_median": float(np.median(rho_exp)), "spearman_expected_ci95": np.percentile(rho_exp, [2.5, 97.5]).tolist()}
        for k, s in enumerate(pairs):
            rows.append({"id": s, "variant": variant, "brand": br[k], "spf_S0": S0spf[k], "spf_V1": V1spf[k], "dSPF_rep": dSPF[k],
                         "err_q025": lo[k], "err_q50": med[k], "err_q975": hi[k], "d95_within": d95w[k], "change_resolvable": bool(resolv[k])})
    out["median_abs_dSPF_observed"] = float(np.median(np.abs(dSPF)))
    M2 = pd.DataFrame(rows); wcsv(M2, "m2_paired_years.csv")
    json.dump(out, open(P2 / "m2_summary.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=float)
    g = M2[M2.variant == "B_pooled"]
    fig, ax = plt.subplots(figsize=(5.4, 3.6))
    ax.hist(g.d95_within, bins=30, color="#2e8b57", alpha=.8, label="within system, two years (d95)")
    ax.axvline(between["B_pooled"], color="#c0504d", lw=1.5, label=f"between systems, same year (median d95 = {between['B_pooled']:.2f})")
    ax.hist(np.abs(g.dSPF_rep), bins=30, histtype="step", color="k", lw=.8, label="|observed ΔSPF| between years")
    ax.set_xlabel("SPF"); ax.set_ylabel("Systems"); ax.set_title(f"V1 × S0 (n={n_p}) — layer B pooled + MID class B electricity", fontsize=8.5, loc="left")
    ax.legend(fontsize=7); fig.tight_layout(); fig.savefig(FIG / "m2_within_vs_between.png", dpi=200); plt.close(fig)
    return out


# ---------------- H3/H4 sensitivity ----------------
def run_sens(store):
    rows = []

    def add(var, lay, X, seed):
        s, _, U, Pp = m1(X.astype(np.float64), f"{var}|{lay}"); h = h3h4(X, U, seed)
        rows.append({"variant": var, "layer": lay, **{k: h[k] for k in ("H3_est", "H3_est_ranks", "H4_est", "H3_pass", "H4_pass")},
                     "H3_ci_lo": h["H3_ci95"][0], "H3_ci_hi": h["H3_ci95"][1], "H4_ci_lo": h["H4_ci95"][0], "H4_ci_hi": h["H4_ci95"][1],
                     "median_hw95": float(np.median(hw_cols(X))), "min_resolvable_dSPF_median": s["min_resolvable_dSPF_median"]})
        print(var, lay, rows[-1]["H3_est"], rows[-1]["H3_ci_lo"], rows[-1]["H4_est"], rows[-1]["H4_ci_lo"], flush=True)

    rng = np.random.default_rng(SEED + 400); k = 0
    for lab in ("A", "B_pooled"):
        X = store[lab][0]; add("main", lab, X, SEED + 210 + k); k += 1          # same seed as run_M1 -> same CI
    add("tri", "A", XA(rng, 4000, dist="tri"), SEED + 420)
    add("tri", "B_pooled", P.layerB_joint(rng, "pooled", 4000, elec="MID2_lt5", dist="tri")[0], SEED + 421)
    add("T2", "A", XA(rng, 4000, T="T2"), SEED + 422)
    add("inservice_x2", "A", XA(rng, 4000, mult=2), SEED + 423)
    for j, sc in enumerate(("IEC1_lt5", "MID25_lt5", "MID2_lt10", "MID2_miss")):
        add(f"elec_{sc}", "A", XA(rng, 4000, elec=sc), SEED + 430 + 2 * j)
        add(f"elec_{sc}", "B_pooled", P.layerB_joint(rng, "pooled", 4000, elec=sc)[0], SEED + 431 + 2 * j)
    for j, (thr, key) in enumerate(((50, "W_cov50"), (200, "W_cov200"))):
        set_fleet(key); add(f"on{thr}W", "B_pooled", P.layerB_joint(rng, "pooled", 4000, elec="MID2_lt5")[0], SEED + 440 + j)
    set_fleet()
    for j, dt in enumerate(("fl0.1", "fl1.0", "ax2")):
        add({"fl0.1": "floor0.1K", "fl1.0": "floor1.0K", "ax2": "Axioma2K_ref_only"}[dt], "A", XA(rng, 4000, dt=dt), SEED + 450 + j)
    S = pd.DataFrame(rows); wcsv(S, "_sens_h3h4.csv")
    return S


if __name__ == "__main__":
    t0 = time.time(); what = sys.argv[1:] or ["E2", "M"]
    if "E2" in what: print(json.dumps(run_E2(), default=float, ensure_ascii=False)[:2500], flush=True); print("E2 s", time.time() - t0, flush=True)
    if "M" in what:
        S, H, store = run_M1(); print("M1 s", time.time() - t0, flush=True)
        print(json.dumps(run_M2(store), default=float, ensure_ascii=False), flush=True); print("M2 s", time.time() - t0, flush=True)
        run_sens(store); print("sens s", time.time() - t0, flush=True)
