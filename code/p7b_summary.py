"""P7b: gate summary per PLAN7 from P7b/gate_systems.csv; figures of δ after separation and half-vs-half. Label: exploratory (not pre-specified)."""
import json
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parent.parent; OUT = ROOT / "P7b"; (OUT / "figs").mkdir(exist_ok=True)
R = pd.read_csv(OUT / "gate_systems.csv")
sp = lambda a, b: float(spearmanr(a, b)[0]) if len(a) > 2 else float("nan")
S = {}
for yr in ("S0", "V1"):
    A = R[R.year == yr]; E = A[A.estimable == True]; s = {"n_systems": len(A), "status": A.status.value_counts().to_dict(),
         "n_ge20_idle_days": int((A.n_idle_days >= 20).sum()), "n_estimable": len(E), "idle_steps_median": float(A.n_idle_steps.median()),
         "idle_days_median": float(A.n_idle_days.median()), "delta_hw_median_all_ok": float(A.delta_hw.median())}
    h = E.dropna(subset=["delta_h1", "delta_h2"]); s["half_n"] = len(h); s["half_spearman"] = sp(h.delta_h1, h.delta_h2)
    oe = E.dropna(subset=["delta_odd", "delta_even"]); s["oddeven_spearman"] = sp(oe.delta_odd, oe.delta_even)
    hb = E.dropna(subset=["delta_B_h1", "delta_B_h2"]); s["variantB_half_spearman"] = sp(hb.delta_B_h1, hb.delta_B_h2); s["variantB_vs_delta_spearman"] = sp(E.delta, E.delta_B)
    s["delta_q"] = {q: float(E.delta.quantile(q)) for q in (0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95)}
    s["delta_frac_abs_gt"] = {x: float((E.delta.abs() > x).mean()) for x in (0.02, 0.05, 0.1)}
    s["delta_sig_pos"] = float((E.delta_lo > 0).mean()); s["delta_sig_neg"] = float((E.delta_hi < 0).mean())
    s["a_q"] = {q: float(E.a.quantile(q)) for q in (0.1, 0.5, 0.9)}; s["a_pos_frac"] = float((E.a > 0).mean())
    s["loss_term_at_xmed_median_K"] = float((E.a * E.x_med).median())
    e = E.delta * E.W * 100; s["heat_err_pct_q"] = {q: float(e.quantile(q)) for q in (0.05, 0.25, 0.5, 0.75, 0.95)}
    s["heat_err_abs_pct_median"] = float(e.abs().median()); s["At_legal_pct_median"] = float(E.At_legal_pct.median())
    s["BRE_pct_median"] = [float((0.01 * E.W * 100).median()), float((0.12 * E.W * 100).median())]
    s["frac_abs_err_gt_half_At"] = float((e.abs() > 0.5 * E.At_legal_pct).mean())
    ib = E.dropna(subset=["D_lo"]); ib = ib[(ib.D_lo <= 0) & (ib.D_hi >= 0)]; s["inj_base_n"] = len(ib)
    for k in ("0.02", "0.05", "0.10"):
        s[f"inj{k}_detect"] = float(ib[f"inj{k}_detect"].astype(bool).mean()) if len(ib) else float("nan"); s[f"inj{k}_bias_median"] = float(ib[f"inj{k}_bias"].median())
    s["inj_fullyear_bias_abs_max"] = float(E["inj_fullyear_bias_0.05"].abs().max())
    ne = A.dropna(subset=["delta_NE", "delta"]); ne = ne[ne.status == "ok"]; s["NE_n"] = len(ne); s["NE_spearman"] = sp(ne.delta_NE, ne.delta)
    s["NE_absdiff_median"] = float((ne.delta_NE - ne.delta).abs().median()); s["NE_frac_absdiff_lt_0.02"] = float(((ne.delta_NE - ne.delta).abs() < 0.02).mean())
    neE = ne[ne.estimable == True]; s["NE_estimable_n"] = len(neE); s["NE_estimable_spearman"] = sp(neE.delta_NE, neE.delta)
    F = A[A.status == "ok"].dropna(subset=["fals_slope"]); sig = F[(F.delta_lo > 0) | (F.delta_hi < 0)]
    s["fals_n_enough_range"] = len(F); s["fals_sig_n"] = len(sig)
    s["fals_same_sign"] = float((np.sign(sig.fals_slope) == np.sign(sig.delta)).mean()) if len(sig) else float("nan")
    s["fals_spearman"] = sp(F.fals_slope, F.fals_expected)
    s["by_group"] = {g: {"n_est": int(len(x)), "delta_median": float(x.delta.median()), "a_median": float(x.a.median()), "frac_sig_neg": float((x.delta_hi < 0).mean())}
                     for g, x in E.groupby("group")}
    S[yr] = s
a = R[(R.year == "S0") & (R.estimable == True)].set_index("id").delta; b = R[(R.year == "V1") & (R.estimable == True)].set_index("id").delta
j = pd.concat([a, b], axis=1, keys=["S0", "V1"]).dropna()
S["between_years"] = {"n": len(j), "spearman": sp(j.S0, j.V1), "drift_median": float((j.S0 - j.V1).median()), "drift_abs_median": float((j.S0 - j.V1).abs().median())}
s0, v1 = S["S0"], S["V1"]
c1 = s0["n_estimable"] >= 150; c2 = s0["half_spearman"] >= 0.7 and v1["half_spearman"] >= 0.6; c3 = s0["fals_same_sign"] >= 0.7 and s0["fals_spearman"] >= 0.3
if s0["half_spearman"] < 0.5 or s0["fals_same_sign"] < 0.6: gate = "FAIL"
elif c1 and c2 and c3: gate = "PASS"
else: gate = "GREY"
S["gate"] = {"verdict_plan7": gate, "c1": bool(c1), "c2": bool(c2), "c3": bool(c3), "label": "exploratory (not pre-specified)"}
S["weather"] = json.load(open(OUT / "weather" / "fetch_log.json"))
json.dump(S, open(OUT / "gate_summary.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=str)
E0 = R[(R.year == "S0") & (R.estimable == True)]
fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
ax[0].hist(E0.delta.clip(-0.3, 0.3), bins=60, color="#4C72B0"); ax[0].axvline(0, color="k", lw=0.8)
ax[0].set_xlabel("δ after loss separation (K), clipped ±0.3"); ax[0].set_ylabel("systems"); ax[0].set_title(f"S0, estimable (n={len(E0)}); exploratory", fontsize=9)
ax[1].hist((E0.delta * E0.W * 100).clip(-10, 10), bins=60, color="#DD8452"); ax[1].axvline(0, color="k", lw=0.8); ax[1].set_xlabel("δ·W: implied annual heat error (%)")
fig.tight_layout(); fig.savefig(OUT / "figs" / "fig_delta_separated.pdf"); fig.savefig(OUT / "figs" / "fig_delta_separated.png", dpi=110)
fig, ax = plt.subplots(1, 2, figsize=(9, 3.8)); lim = [-0.3, 0.3]
for k, yr in enumerate(("S0", "V1")):
    h = R[(R.year == yr) & (R.estimable == True)].dropna(subset=["delta_h1", "delta_h2"])
    ax[k].scatter(h.delta_h1, h.delta_h2, s=8); ax[k].plot(lim, lim, "k--", lw=0.7); ax[k].set_xlim(lim); ax[k].set_ylim(lim)
    ax[k].set_xlabel("δ first half-year (K)"); ax[k].set_ylabel("δ second half-year (K)"); ax[k].set_title(f"{yr}: Spearman {S[yr]['half_spearman']:.2f} (n={len(h)})", fontsize=9)
fig.tight_layout(); fig.savefig(OUT / "figs" / "fig_half_half_separated.pdf"); fig.savefig(OUT / "figs" / "fig_half_half_separated.png", dpi=110)
print(json.dumps(S, indent=1, ensure_ascii=False, default=str))
