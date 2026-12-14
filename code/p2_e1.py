"""P2 step 3: E1 on V1 — H1, H2 (PLAN §4) + description §5 + E1 sensitivity (§7: 10 s correction, only systems outside S0). No network calls.
Reads P2/e1_v1_by_system.csv, P2/e1_v1_resolution_summary.json. Writes P2/e1_v1_summary.json."""
import json
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parent.parent; P2 = ROOT / "P2"; SEED = 20261130; NB = 2000
R = pd.read_csv(P2 / "e1_v1_by_system.csv", comment="#"); M = R[R.status == "OK"].reset_index(drop=True)
RS = json.load(open(P2 / "e1_v1_resolution_summary.json", encoding="utf-8"))


def boot(stat, n, seed=SEED):
    idx = np.random.default_rng(seed).integers(0, n, (NB, n))
    b = np.array([stat(i) for i in idx]); return np.percentile(b, [2.5, 97.5]).tolist()


def H1(D, shift=0.0):
    d = (D.dT_w + shift - D.dT_tm_platform).to_numpy(); d = d[np.isfinite(d)]
    est = float(np.median(d)); ci = boot(lambda i: np.median(d[i]), len(d))
    return {"est": est, "ci95": ci, "n": len(d), "threshold": 1.0, "pass": ci[0] >= 1.0}


def H2(D, shift=0.0):
    a, t = D.heat_kwh_lt3K.to_numpy(), D.heat_kwh_run.to_numpy()
    est = float(a.sum() / t.sum()) + shift; ci = (np.array(boot(lambda i: a[i].sum() / t[i].sum(), len(a))) + shift).tolist()
    return {"est": est, "ci95": ci, "n": len(a), "threshold": 0.30, "pass": ci[0] >= 0.30}


out = {"counts": {"n_v1_ids": len(R), **R.status.value_counts().to_dict(), "n_main": len(M),
                  "n_main_in_S0_355": int(M.in_S0_main355.sum()), "n_main_not_in_S0_355": int((~M.in_S0_main355).sum())}}
out["H1"] = H1(M); out["H2"] = H2(M)
out["H1_descriptive"] = {"median_dT_w": float(M.dT_w.median()), "median_dT_tm_platform": float(M.dT_tm_platform.median()),
                         "median_dT_timemean_run_300s": float(M.dT_timemean_run.median()),
                         "median_diff_dT_w_minus_timemean_run": float((M.dT_w - M.dT_timemean_run).median()),
                         "median_diff_ci95_running": boot(lambda i: np.median((M.dT_w - M.dT_timemean_run).to_numpy()[i]), len(M)),
                         "frac_sys_dT_tm_platform_le3": float((M.dT_tm_platform <= 3).mean()), "frac_sys_dT_w_le3": float((M.dT_w <= 3).mean())}
# 10 s correction
sh1 = -RS["dT_w"]["median_diff_5m_minus_10s"]; sh2 = -RS["frac_lt3K"]["median_diff_5m_minus_10s"]
out["sens_10s_correction"] = {"shift_dT_w_K": sh1, "shift_frac_lt3K": sh2, "H1": H1(M, sh1), "H2": H2(M, sh2)}
N0 = M[~M.in_S0_main355]
out["sens_not_in_S0"] = {"H1": H1(N0), "H2": H2(N0)}
# description: bins, space heating/DHW, modes, platform SPF vs series
H = M.heat_kwh_run.to_numpy()
out["heat_frac_bins_fleet"] = {b: float(np.sum(M[f"heat_frac_{b}"] * H) / H.sum()) for b in ("lt2", "2to3", "3to4", "ge4")}
dd = M.dropna(subset=["heat_frac_dhw"])
out["dhw_space"] = {"n": len(dd), "fleet_heat_frac_dhw": float(np.sum(dd.heat_frac_dhw * dd.heat_kwh_run) / dd.heat_kwh_run.sum()),
                    "median_dT_w_space": float(dd.dT_w_space.median()), "median_dT_w_dhw": float(dd.dT_w_dhw.median())}
reg = {}
idx = np.random.default_rng(SEED).integers(0, len(M), (NB, len(M)))
for col in ["frac_a_first5min", "frac_b_dTle0", "neg_heat_ratio", "frac_c_dTlt1p4", "frac_dTgt10", "frac_d_flow_out", "frac_covered"]:
    for t in (50, 100, 200):
        if t != 100 and col not in ("frac_a_first5min", "frac_covered"): continue
        v = M[f"{col}_on{t}"].to_numpy(); fl = lambda ii: float(np.nansum(v[ii] * H[ii]) / np.nansum(H[ii]))
        reg[f"{col}_on{t}"] = {"fleet": fl(np.arange(len(v))), "ci95": np.percentile([fl(i) for i in idx], [2.5, 97.5]).tolist(), "median_sys": float(np.nanmedian(v))}
reg["not_covered_fleet_on100"] = 1 - reg["frac_covered_on100"]["fleet"]
reg["starts_per_runday_median_sys"] = float(M.starts_per_runday_median_on100.median())
out["regimes"] = reg
out["resolution_10s_vs_5m"] = {k: RS[k] for k in ("n_system_weeks", "n_systems", "dT_w", "frac_lt3K", "mpe_w", "reg_frac_covered")}
sp = M[["spf_rep_v1", "spf_series"]].dropna()
out["data_check_spf_platform_vs_series"] = {"pearson": float(sp.corr().iloc[0, 1]), "median_diff_platform_minus_series": float((sp.spf_rep_v1 - sp.spf_series).median()),
                                            "p5_p95_diff": np.percentile(sp.spf_rep_v1 - sp.spf_series, [5, 95]).tolist()}
out["flow_unit_counts"] = M.flow_unit.str.split(" ").str[0].value_counts().to_dict()
out["header"] = "PLANNED P2 — V1 set, PLAN_P2_N08.md"
json.dump(out, open(P2 / "e1_v1_summary.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=float)
print(json.dumps(out, indent=1, ensure_ascii=False, default=float))
