"""P1 step 4 (fit): true-error model e_ij = μ_g + β(1/ΔT − 1/4) + m_j + ε_ij (DESIGN §4), REML MixedLM,
bootstrap by meter 1 000 times (seed 20261130). Three variants: oem, bre, pooled. Writes P1/e2_layerB_model.json + $HPM_DATA/p1_layerB_boot.npz
and the figure P1/figs/layerB_fit.png."""
import os
import json, re, warnings
from pathlib import Path
import numpy as np, pandas as pd
import statsmodels.formula.api as smf
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent; P0 = ROOT / "P0"; P1 = ROOT / "P1"
L = pd.read_csv(P0 / "lab_errors_by_dt.csv"); L = L[L.quantity == "energy_error_pct"].copy()


def oem_meter(r):
    row = int(re.search(r"ods row (\d+)", r.table_fig).group(1))
    if "Kamstrup" in r.meter: return "OEM_Kamstrup"
    if "Axioma" in r.meter: return "OEM_Axioma_1" if row <= 16 else ("OEM_Axioma_new" if row == 17 else "OEM_Axioma_3rd")
    return "OEM_Sontex_1" if (row <= 11 or row in (15, 16)) else "OEM_Sontex_2"   # DESIGN §4 (UNVERIFIED)


L["meter_id"] = [oem_meter(r) if r.source.startswith("Open") else "BRE_" + r.meter.split()[-1] for r in L.itertuples()]
L["g"] = np.where(L.meter_id.str.startswith("BRE"), "BRE", np.where(L.meter_id.str.contains("Axioma"), "Axioma",
                  np.where(L.meter_id.str.contains("Sontex"), "Sontex", "Kamstrup")))
L["x"] = 1 / L.dT_ref_K - 0.25; L["e"] = L.error_reported
counts = L.groupby(["source", "g"]).agg(n_points=("e", "size"), n_meters=("meter_id", "nunique")).reset_index()
VAR = {"oem": ["Axioma", "Sontex"], "bre": ["BRE"], "pooled": ["Axioma", "Sontex", "BRE"]}


def fit(D, groups):
    D = D[D.g.isin(groups)]
    form = "e ~ 0 + C(g) + x" if len(groups) > 1 else "e ~ 1 + x"
    try:
        m = smf.mixedlm(form, D, groups=D["mid"]).fit(reml=True, method=["lbfgs", "powell"])
        fe = m.fe_params; s_m = float(np.sqrt(max(m.cov_re.iloc[0, 0], 0))); s_e = float(np.sqrt(m.scale)); ok = True
    except Exception:
        m = smf.ols(form, D).fit(); fe = m.params; ok = False
        mm = (D.assign(r=m.resid).groupby("mid").r.mean()); s_m = float(mm.std(ddof=1)) if len(mm) > 1 else 0.0; s_e = float(np.sqrt(m.scale))
    mu = {g: float(fe[f"C(g)[{g}]"]) for g in groups} if len(groups) > 1 else {groups[0]: float(fe["Intercept"])}
    return {"mu": mu, "beta": float(fe["x"]), "sigma_m": s_m, "sigma_e": s_e, "mixedlm_ok": ok}


rng = np.random.default_rng(20261130); out = {"counts": counts.to_dict("records"), "variants": {}}
boot_store = {}
for v, groups in VAR.items():
    D = L[L.g.isin(groups)].assign(mid=lambda d: d.meter_id)
    est = fit(D, groups)
    meters = {s: D[D.source == s].meter_id.unique() for s in D.source.unique()}
    B = []
    for b in range(1000):
        parts = []
        for s, ms in meters.items():
            pick = rng.choice(ms, size=len(ms), replace=True)
            for k, mid in enumerate(pick):
                parts.append(D[D.meter_id == mid].assign(mid=f"{mid}#{k}"))
        Db = pd.concat(parts)
        if Db.g.nunique() < len(groups): continue
        f = fit(Db, groups); B.append([f["mu"][g] for g in groups] + [f["beta"], f["sigma_m"], f["sigma_e"]])
    B = np.array(B); boot_store[v] = B
    cols = [f"mu_{g}" for g in groups] + ["beta", "sigma_m", "sigma_e"]
    ci = {c: np.percentile(B[:, i], [2.5, 97.5]).round(3).tolist() for i, c in enumerate(cols)}
    out["variants"][v] = {"groups": groups, "estimate": est, "boot_n": len(B), "boot_ci95": ci,
                          "n_points": int(len(D)), "n_meters": int(D.meter_id.nunique())}
    if "Axioma" in groups and "Sontex" in groups:
        d = B[:, groups.index("Axioma")] - B[:, groups.index("Sontex")]
        out["variants"][v]["mu_Axioma_minus_Sontex"] = {"est": est["mu"]["Axioma"] - est["mu"]["Sontex"], "ci95": np.percentile(d, [2.5, 97.5]).round(3).tolist()}
out["reference_uncertainty"] = {"OEM_common_shift": "U(-1,1)% (SDM630 class 1, UNVERIFIED) + N(0,0.3)% heat-loss; added to mu_Axioma and mu_Sontex jointly",
                                "BRE_visual": "U(-0.2,0.2)% added to mu_BRE"}
out["header"] = "EXPLORATORY — exploration set; layer B from secondary bench-test data"
json.dump(out, open(P1 / "e2_layerB_model.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
np.savez(os.path.join(os.environ.get("HPM_DATA", "hpm_cache"), "p1_layerB_boot.npz"), **boot_store)

# figure: bench-test points, pooled model line, MPE envelope
e = out["variants"]["pooled"]["estimate"]; x = np.linspace(1.2, 11, 200)
fig, ax = plt.subplots(figsize=(6.4, 3.8))
for g, c, mk in (("Axioma", "#c0504d", "s"), ("Sontex", "#2e8b57", "^"), ("BRE", "#1f5fa8", "o"), ("Kamstrup", "#7f7f7f", "D")):
    s = L[L.g == g]; ax.scatter(s.dT_ref_K, s.e, s=16, c=c, marker=mk, alpha=.75, label=f"{g} (n={len(s)})")
    if g in e["mu"]: ax.plot(x, e["mu"][g] + e["beta"] * (1 / x - .25), c=c, lw=1.2)
mpe = 0.5 + 3 / x + 0.5 + 9 / x + 2.03
ax.plot(x, mpe, "k--", lw=.8, label="Class 2 MPE envelope (ΔΘmin 3 K)"); ax.plot(x, -mpe, "k--", lw=.8)
ax.axvspan(1.2, 3, color="#eeeeee", zorder=0); ax.set_ylim(-12, 12); ax.set_xlim(1.2, 11); ax.axhline(0, c="grey", lw=.5)
ax.set_xlabel("ΔT (K)"); ax.set_ylabel("Energy error (%)"); ax.legend(frameon=False, fontsize=7, ncol=2)
ax.set_title("EXPLORATORY — layer-B model (pooled) vs bench data and MPE envelope", fontsize=8.5, loc="left")
fig.tight_layout(); fig.savefig(P1 / "figs" / "layerB_fit.png", dpi=200); plt.close(fig)
print(counts.to_string()); print(json.dumps(out["variants"], indent=1))
