"""P10 post-hoc checks (outside PLAN8, labelled post-hoc): robustness of the platform-minus-recomputed series; D3 SPF shift by the PLAN8 §5 formula (not assigned in the main script)."""
import json, numpy as np, pandas as pd
from pathlib import Path
P10 = Path(__file__).resolve().parent.parent / "P10"
PL = pd.read_csv(P10 / "p10_platform_vs_recomputed.csv"); AU = pd.read_csv(P10 / "p10_channel_audit.csv")
rsd = lambda x: 1.4826 * np.median(np.abs(x - np.median(x)))
out = {"label": "post-hoc (not in PLAN8)"}
for coh, g in PL.groupby("cohort"):
    g = g[np.isfinite(g.spf_platform)].copy(); o = {}
    for col in ("spf_E9_fullwindow", "spf_W_matched", "spf_a_signed", "spf_R0", "spf_best_oracle", "spf_register"):
        d = (g.spf_platform - g[col]).dropna().to_numpy()
        o[col] = {"robust_sd_MAD": float(rsd(d)), "iqr": float(np.subtract(*np.percentile(d, [75, 25]))),
                  "frac_abs_gt_0.05": float((np.abs(d) > .05).mean()), "frac_abs_gt_0.10": float((np.abs(d) > .1).mean()),
                  "sd_trim_2.5pct_each": float(np.std(np.sort(d)[int(.025*len(d)):len(d)-int(.025*len(d))], ddof=1))}
    g["d_R0"] = g.spf_platform - g.spf_R0; g["d_E9"] = g.spf_platform - g.spf_E9_fullwindow
    top = g.reindex(g.d_R0.abs().sort_values(ascending=False).index).head(8)
    o["top8_abs_diff_R0"] = top[["id", "spf_platform", "spf_R0", "spf_E9_fullwindow", "spf_register", "missing_frac_heat", "missing_frac_elec"]].round(3).to_dict("records")
    n = len(g); k = max(1, int(.025 * n))
    o["sd_R0_without_top_k"] = {"k": k, "sd": float(g.d_R0.loc[g.d_R0.abs().sort_values().index[:-k]].std())}
    o["sd_E9_without_top_k"] = float(g.d_E9.loc[g.d_E9.abs().sort_values().index[:-k]].std())
    # direct relation, platform table only: combined_cop vs from_energy_feeds_cop
    d = (g.spf_platform - g.spf_register).dropna()
    o["platform_combined_minus_register_raw"] = {"n": int(len(d)), "median": float(d.median()), "robust_sd": float(rsd(d.to_numpy()))}
    out[coh] = o
for coh, g in AU.groupby("cohort"):
    medr = g[g.is_air & ~g.D3_flag].neg_heat_ratio.median()
    dd = -g.loc[g.D3_flag, "spf_R0"] * medr
    out[coh]["D3_dspf_flagged"] = {"n": int(len(dd)), "median_abs": float(dd.abs().median()) if len(dd) else None}
    out[coh]["D1_flag_reasons"] = {"unit_unknown": int((g.D1_flag & g.flow_unit.str.startswith("unknown")).sum()),
                                   "k_out_of_band": int((g.D1_flag & ~g.flow_unit.str.startswith("unknown")).sum())}
    out[coh]["D4_flagged"] = g.loc[g.D4_flag, ["id", "D4_max_change", "D4_dspf", "k_median"]].round(3).to_dict("records")
json.dump(out, open(P10 / "p10_posthoc.json", "w"), indent=1, default=float)
print(json.dumps(out, indent=1, default=float))

# --- sensitivity: drop choice d (keep incl only) ---
SC = pd.read_csv(P10 / "p10_spec_curve.csv"); S = SC[(SC.d != "excl")]
sens = {}
for coh, g in S.groupby("cohort"):
    r = g.groupby("id").spf.agg(lambda x: x.max() - x.min()).to_numpy(); r = r[np.isfinite(r)]
    ri = g[g.b == "integ"].groupby("id").spf.agg(lambda x: x.max() - x.min()).to_numpy()
    sens[coh] = {"n": int(len(r)), "range_median_no_d": float(np.median(r)), "frac_ge_0.10_no_d": float((r >= .1).mean()),
                 "frac_lt_0.03_no_d": float((r < .03).mean()), "range_median_integ_only_no_d": float(np.median(ri)),
                 "frac_ge_0.10_integ_only_no_d": float((ri >= .1).mean())}
# 10 s: register − R0 vs (clip − signed) at 10 s, on the 10 s set (descriptive only; different windows: year vs 4 weeks)
R10 = pd.read_csv(P10 / "p10_resolution_10s.csv"); W = SC.pivot_table(index=["cohort", "id"], columns="spec", values="spf")
from scipy.stats import spearmanr
for coh in ("V1", "S0"):
    a = R10[(R10.cohort == coh)].pivot(index="id", columns="spec", values="spf_10s")
    clip10 = (a["integ|clip|drop|incl"] - a["integ|signed|drop|incl"])
    reg = (W.loc[coh]["register"] - W.loc[coh]["integ|signed|drop|incl"]).reindex(clip10.index)
    m = clip10.notna() & reg.notna()
    sens[coh]["reg_gap_vs_clip10s"] = {"n": int(m.sum()), "spearman": float(spearmanr(clip10[m], reg[m]).statistic),
                                       "median_clip10s": float(clip10[m].median()), "median_reg_gap": float(reg[m].median())}
out["sensitivity_without_d"] = sens
json.dump(out, open(P10 / "p10_posthoc.json", "w"), indent=1, default=float)
print(json.dumps(sens, indent=1))
