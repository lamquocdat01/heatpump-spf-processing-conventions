"""Build numbers_v11.json, paper/numbers.tex, NUMBER_TRACE_v11.md, figures and macro-only tables for the v11 manuscript.
Reads result files of the convention study (P10: PLAN8/PLAN9 runs), the exploratory analyses of PLAN10 (P11/p11_plan10.json),
values carried unchanged from earlier result files that do not depend on the heat-sign convention, and literature constants."""
import json, re, sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parent.parent; P10 = ROOT / "data" / "P10"; P11 = ROOT / "data" / "P11"; PAP = ROOT / "paper"; FIG = PAP / "figs"
PAP.mkdir(exist_ok=True); FIG.mkdir(exist_ok=True)
NUM, TRACE = {}, []
R0K = "integ|signed|drop|incl"


def put(name, val, nd, key, src, label="convention study"):
    assert re.fullmatch(r"[A-Za-z]+", name), name
    assert name not in NUM, f"duplicate {name}"
    if isinstance(val, str):
        s = val; v = None
    else:
        v = float(val); s = f"{abs(v):,.{nd}f}"; s = ("$-$" + s) if v < 0 and float(s.replace(",", "")) != 0 else s
    NUM[name] = {"value": v, "text": s, "src": src, "key": key, "label": label}; TRACE.append((name, s, key, src, label))


J = lambda p: json.load(open(p, encoding="utf-8"))
G = J(P10 / "p10_gate_summary.json"); RS = J(P10 / "p10_r0_summary.json"); BC = J(P10 / "p10_body_conventions.json"); PH = J(P10 / "p10_posthoc.json")
# Values carried unchanged from result files that do not depend on the heat-sign convention (bench model, idle signature, metadata, literature); "src" names the result file.
V8 = J(P10 / "carried_values_v10.json")
SG, SR, SB, SP = "P10/p10_gate_summary.json", "P10/p10_r0_summary.json", "P10/p10_body_conventions.json", "P10/p10_posthoc.json"

# ---- constants and definitions (not results) ----
CONST = [("cThreeK", "3", "assumed rated minimum temperature difference (K)"), ("cTwoK", "2", "bin edge (K)"), ("cFiveMin", "5", "series resolution (min)"),
         ("cTenSec", "10", "logger resolution (s)"), ("cOffW", "100", "compressor-off threshold (W)"), ("cGapMin", "15", "platform gap fill limit (min)"),
         ("cCoolPct", "1", "group C threshold, cooling heat share (%)"), ("cTailSpf", "0.10", "tail threshold (SPF)"), ("cBigSpf", "0.05", "shift threshold (SPF)"),
         ("cRangeTen", "0.10", "range threshold (SPF)"), ("cMinDays", "330", "eligibility (days)"), ("cMissPct", "10", "missing steps limit (%)"),
         ("cNspec", "13", "number of specifications"), ("cNinteg", "12", "integration specifications"), ("cWeeks", "4", "weeks of 10 s data per system"),
         ("cTenSys", "30", "systems with 10 s data per year"), ("cBoot", "2,000", "bootstrap resamples"), ("cRegLn", "1.5", "register plausibility factor"),
         ("cUnphysLo", "1.5", "unphysical SPF lower bound"), ("cUnphysHi", "8", "unphysical SPF upper bound"), ("cKlo", "0.85", "k band low"), ("cKhi", "1.10", "k band high"),
         ("cDtwoPct", "2", "D2 threshold (%)"), ("cDthreePct", "0.1", "D3 threshold (%)"), ("cRankTen", "10", "rank shift threshold"),
         ("cTenPctFleet", "10", "rank interval target (% of fleet)"), ("cFivePctFleet", "5", "rank interval target (% of fleet)"), ("cSettle", "40", "idle settling (min)"),
         ("cInjFive", "0.05", "synthetic offset (K)"), ("cElecMid", "2", "MID class B electricity bound (%)"), ("cElecIec", "1", "class 1 electricity bound (%)"),
         ("cFactorTwo", "2", "in-service multiplier"), ("cAutoCool", "4", "platform auto-detect ratio"), ("cAutoSec", "300", "platform minimum cooling run (s)"),
         ("dVoneStart", "1 December 2024", "V1 window start"), ("dVoneEnd", "1 December 2025", "V1 window end (exclusive)"),
         ("dSzeroStart", "1 December 2025", "S0 common window start"), ("dSzeroEnd", "30 November 2026", "S0 common window end (exclusive)"),
         ("dCommit", "6a19232", "emoncms app commit (short)"), ("dCommitDate", "4 December 2026", "emoncms app commit date"),
         ("dYearOne", "2024/25", "analysis year label"), ("cTolSpf", "0.001", "reproduction tolerance (SPF)"), ("cTolOne", "0.01", "reproduction tolerance (SPF)"), ("cDays", "365", "rolling window (days)"), ("cWhisk", "1.5", "boxplot whisker factor"), ("cMad", "1.48", "MAD to SD factor"), ("cDfourPct", "10", "D4 step threshold (%)"), ("dYearTwo", "2025/26", "replication year label")]
for k, v, d in CONST: put(k, v, 0, d, "PLAN8/PLAN9 definition or constant", "constant/definition")

# ---- data ----
put("nIds", V8["nIds"]["value"], 0, "rows", "P2/v1_ids.csv"); put("nApiErr", V8["nApiErr"]["value"], 0, "counts.API_ERROR", "P2/e1_v1_summary.json")
g1, g0 = RS["groups"]["V1"], RS["groups"]["S0"]
put("nMain", g1["n"], 0, "groups.V1.n", SR); put("nSzero", g0["n"], 0, "groups.S0.n", SR)
put("nC", g1["n_C"], 0, "groups.V1.n_C", SR); put("nCzero", g0["n_C"], 0, "groups.S0.n_C", SR)
put("nBody", g1["n_body"], 0, "groups.V1.n_body", SR); put("nBodyZero", g0["n_body"], 0, "groups.S0.n_body", SR)
put("pctC", 100 * g1["n_C"] / g1["n"], 1, "n_C/n x100 (V1)", SR); put("pctCzero", 100 * g0["n_C"] / g0["n"], 1, "n_C/n x100 (S0)", SR)
put("nUnphys", g1["n_unphysical"], 0, "groups.V1.n_unphysical", SR); put("nUnphysZero", g0["n_unphysical"], 0, "groups.S0.n_unphysical", SR)
put("nTail", g1["n_tail"], 0, "groups.V1.n_tail", SR); put("nTailZero", g0["n_tail"], 0, "groups.S0.n_tail", SR)
put("nTailC", g1["tail_in_C"], 0, "groups.V1.tail_in_C", SR); put("nTailCzero", g0["tail_in_C"], 0, "groups.S0.tail_in_C", SR)
put("nOverlap", V8["nOverlap"]["value"], 0, "counts.n_main_in_S0_355", "P2/e1_v1_summary.json")
put("nPlatformSys", V8["nPlatformSys"]["value"], 0, V8["nPlatformSys"]["key"], V8["nPlatformSys"]["src"])
put("nHpInteg", V8["nHpInteg"]["value"], 0, V8["nHpInteg"]["key"], V8["nHpInteg"]["src"])
put("nTenV", BC["V1"]["res10s"]["n"], 0, "V1.res10s.n (body)", SB); put("nTenS", BC["S0"]["res10s"]["n"], 0, "S0.res10s.n (body)", SB)

# ---- RQ1 conventions (body) ----
for coh, sfx in (("V1", ""), ("S0", "Z")):
    o = BC[coh]
    for lab, nm in (("a_clip", "Clip"), ("b_register", "Reg"), ("c1_interp", "Interp"), ("c2_scale", "Scale"), ("d_excl", "Stby"), ("a_clip_d_excl", "ClipStby")):
        r = o[lab]; nd = 3
        put(f"sh{nm}{sfx}", r["median"], nd, f"{coh}.{lab}.median", SB)
        put(f"sh{nm}Lo{sfx}", r["ci95"][0], nd, f"{coh}.{lab}.ci95[0]", SB); put(f"sh{nm}Hi{sfx}", r["ci95"][1], nd, f"{coh}.{lab}.ci95[1]", SB)
        put(f"sh{nm}Pten{sfx}", r["p10_p90"][0], 2, f"{coh}.{lab}.p10", SB); put(f"sh{nm}Pninety{sfx}", r["p10_p90"][1], 2, f"{coh}.{lab}.p90", SB)
        put(f"sh{nm}Big{sfx}", 100 * r["frac_abs_ge_0.05"], 0, f"{coh}.{lab}.frac_abs_ge_0.05 x100", SB)
        put(f"rk{nm}Rho{sfx}", r["spearman_vs_R0"], 3, f"{coh}.{lab}.spearman_vs_R0", SB)
        put(f"rk{nm}Med{sfx}", r["rank_shift_median"], 0 if float(r["rank_shift_median"]).is_integer() else 1, f"{coh}.{lab}.rank_shift_median", SB)
        put(f"rk{nm}Ten{sfx}", 100 * r["rank_shift_frac_ge10"], 0, f"{coh}.{lab}.rank_shift_frac_ge10 x100", SB)
    for lab, nm in (("range_all13", "All"), ("range_no_d", "NoD"), ("range_integ_no_d", "Integ")):
        r = o[lab]
        put(f"rg{nm}{sfx}", r["median"], 3, f"{coh}.{lab}.median", SB)
        put(f"rg{nm}Lo{sfx}", r["median_ci95"][0], 3, f"{coh}.{lab}.median_ci95[0]", SB); put(f"rg{nm}Hi{sfx}", r["median_ci95"][1], 3, f"{coh}.{lab}.median_ci95[1]", SB)
        put(f"rg{nm}Ten{sfx}", 100 * r["frac_ge_0.10"], 0, f"{coh}.{lab}.frac_ge_0.10 x100", SB)
    t = o["res10s"]
    put(f"resClipTen{sfx}", t["clip_shift_10s_median"], 3, f"{coh}.res10s.clip_shift_10s_median", SB)
    put(f"resClipFive{sfx}", t["clip_shift_5min_median"], 3, f"{coh}.res10s.clip_shift_5min_median", SB)
    put(f"resClipDiff{sfx}", t["clip_10s_minus_5min_median"], 3, f"{coh}.res10s.clip_10s_minus_5min_median", SB)
    put(f"resSignedMax{sfx}", t["signed_10s_minus_5min_maxabs"], 3, f"{coh}.res10s.signed_10s_minus_5min_maxabs", SB)
    put(f"resRegGap{sfx}", t["reg_gap_median_same_systems"], 3, f"{coh}.res10s.reg_gap_median_same_systems", SB)
    put(f"resRegRho{sfx}", t["spearman_reg_gap_vs_clip10s"], 2, f"{coh}.res10s.spearman_reg_gap_vs_clip10s", SB)
    for lab, nm in (("platform_minus_E9", "Old"), ("platform_minus_R0", "Rzero"), ("platform_minus_register", "PReg")):
        r = o[lab]
        put(f"pv{nm}Med{sfx}", r["median"], 3, f"{coh}.{lab}.median", SB)
        put(f"pv{nm}Sd{sfx}", r["sd"], 3, f"{coh}.{lab}.sd", SB)
        put(f"pv{nm}Rsd{sfx}", r["robust_sd"], 4 if r["robust_sd"] < 0.01 else 3, f"{coh}.{lab}.robust_sd", SB)
        put(f"pv{nm}Gt{sfx}", 100 * r["frac_abs_gt_0.10"], 1, f"{coh}.{lab}.frac_abs_gt_0.10 x100", SB)
        put(f"pv{nm}Le{sfx}", 100 * r["frac_abs_le_0.001"], 0, f"{coh}.{lab}.frac_abs_le_0.001 x100", SB)
put("bodyLeOnePct", 100 * g1["body_frac_abs_le_0.01"], 0, "groups.V1.body_frac_abs_le_0.01 x100", SR)
put("bodyLeOnePctZ", 100 * g0["body_frac_abs_le_0.01"], 0, "groups.S0.body_frac_abs_le_0.01 x100", SR)
put("nBodyGtZ", round(g0["body_frac_abs_gt_0.10"] * g0["n_body"]), 0, "groups.S0.body_frac_abs_gt_0.10 x n_body", SR)

# variance decomposition on body (PLAN9 2e: summary of existing per-system table)
VD = pd.read_csv(P10 / "p10_variance_decomp_by_system.csv"); GR = pd.read_csv(P10 / "p10_groups.csv")
body_ids = {c: set(GR[(GR.cohort == c) & ~GR.group_C].id) for c in ("V1", "S0")}
for coh, sfx in (("V1", ""), ("S0", "Z")):
    g = VD[(VD.cohort == coh) & VD.id.isin(body_ids[coh])]; T = g.ss_total.sum()
    for f, nm in (("ss_a_negheat", "A"), ("ss_b_register", "B"), ("ss_c_missing", "Cm"), ("ss_d_standby", "D"), ("ss_interactions", "I")):
        put(f"vd{nm}{sfx}", 100 * g[f].sum() / T, 0 if 100 * g[f].sum() / T >= 1 else 1, f"body {coh}: sum({f})/sum(ss_total) x100", "P10/p10_variance_decomp_by_system.csv")
        put(f"vdMed{nm}{sfx}", 100 * (g[f] / g.ss_total).median(), 0 if 100 * (g[f] / g.ss_total).median() >= 1 else 1, f"body {coh}: median({f}/ss_total) x100", "P10/p10_variance_decomp_by_system.csv")

# ---- RQ2 platform vs recomputed ----
pvr = G["platform_vs_recomputed"]
put("sdAllVone", pvr["V1"]["S_E9_full"]["sd"], 2, "platform_vs_recomputed.V1.S_E9_full.sd (all systems)", SG)
put("sdAllWZ", pvr["S0"]["S_E9_full"]["sd"], 3, "S0.S_E9_full.sd", SG); put("sdAllWmZ", pvr["S0"]["S_W_matched"]["sd"], 3, "S0.S_W_matched.sd", SG)
put("cMedV", g1["C_median_diff"], 2, "groups.V1.C_median_diff", SR); put("cMedZ", g0["C_median_diff"], 2, "groups.S0.C_median_diff", SR)
put("cIdV", 100 * g1["C_pred_heat_rel_err_median_abs"], 2, "groups.V1.C_pred_heat_rel_err_median_abs x100", SR)
put("cIdZ", 100 * g0["C_pred_heat_rel_err_median_abs"], 2, "groups.S0.C_pred_heat_rel_err_median_abs x100", SR)
put("cCoolV", 100 * g1["C_cooling_frac_median"], 0, "groups.V1.C_cooling_frac_median x100", SR); put("cCoolZ", 100 * g0["C_cooling_frac_median"], 0, "groups.S0.C_cooling_frac_median x100", SR)
put("cSpfPV", g1["C_spf_platform_median"], 2, "groups.V1.C_spf_platform_median", SR); put("cSpfRV", g1["C_spf_R0_median"], 2, "groups.V1.C_spf_R0_median", SR)
gc = GR[(GR.cohort == "V1") & (GR.id == 163)].iloc[0]
put("exId", 163, 0, "example system id", "P10/p10_groups.csv"); put("exP", gc.spf_platform, 2, "id 163 spf_platform", "P10/p10_groups.csv")
put("exR", gc.spf_R0, 2, "id 163 spf_R0", "P10/p10_groups.csv"); put("exCool", 100 * gc.cooling_frac, 0, "id 163 cooling_frac x100", "P10/p10_groups.csv")

# ---- RQ3 operating map (all 203: independent of SPF, PLAN9 2a) and budget (R0 body) ----
OPa, OPb = RS["opmap"]["all203"], RS["opmap"]["R0body"]
put("dTwMed", OPa["dTwMed"], 2, "opmap.all203.dTwMed", SR); put("HtwoEst", OPa["HtwoEst"], 1, "opmap.all203.HtwoEst", SR)
put("HtwoBody", OPb["HtwoEst"], 1, "opmap.R0body.HtwoEst", SR); put("HtwoNet", OPa["HtwoEst_netheat_denominator"], 1, "opmap.all203.HtwoEst_netheat_denominator", SR)
put("binLtTwo", OPa["binLtTwo"], 1, "opmap.all203.binLtTwo", SR); put("covPre", OPa["covPre"], 1, "opmap.all203.covPre", SR)
put("eTwoUnion", OPa["eTwoUnion"], 1, "opmap.all203.eTwoUnion", SR); put("eTwoLtThreeOem", OPa["eTwoLtThreeOem"], 1, "opmap.all203.eTwoLtThreeOem", SR)
put("regDefrost", OPb["regDefrost"], 1, "opmap.R0body.regDefrost", SR); put("regDefrostAll", OPa["regDefrost"], 1, "opmap.all203.regDefrost", SR)
put("HtwoCorr", V8["HtwoCorr"]["value"] * 100, 1, V8["HtwoCorr"]["key"], V8["HtwoCorr"]["src"], "unchanged: independent of heat-sign convention")
BRb = RS["budget_ranks"]["R0body"]
for k in ("hwAmid", "hwAone", "hwBpool", "hwBpoolOne", "hwBoem", "hwBbre", "eOneHwFull", "inServHw"):
    put(k, BRb[k], 2, f"budget_ranks.R0body.{k}", SR)
for k in ("HthreeA", "HthreeBbre", "HthreePool", "HthreeOem", "HfourA", "HfourBbre", "HfourPool", "HfourOem", "eOneFracFull", "eOneUnresFull", "inServRank", "inServUnres"):
    put(k, BRb[k], 1, f"budget_ranks.R0body.{k}", SR)
put("spfMed", BRb["spfMed"], 2, "budget_ranks.R0body.spfMed", SR); put("spfQone", BRb["spfQone"], 2, "R0body.spfQone", SR); put("spfQthree", BRb["spfQthree"], 2, "R0body.spfQthree", SR)
put("sTwo", BRb["sTwo"], 2, "R0body.sTwo", SR); put("cTwo", BRb["cTwo"], 2, "R0body.cTwo", SR); put("uTen", BRb["uTen"], 3, "R0body.uTen", SR); put("uFive", BRb["uFive"], 3, "R0body.uFive", SR)
for k in ("benchPoints", "benchMeters", "benchOemM", "litDomHomes", "litDomLo", "litDomHi", "nBrandAxioma", "nBrandSontex", "nBrandKamstrup"):
    put(k, V8[k]["value"], 0 if V8[k]["value"] >= 1 else 2, V8[k]["key"], V8[k]["src"], "unchanged: bench/literature/metadata count")

# ---- RQ4 idle signature (independent of heat-sign convention; values from P7/P7b result files) ----
for k in ("idleNest", "idleHalf", "idleHalfN", "idleHalfOther", "idleNestOther", "idleOddEven", "idleYears", "idleYearsN", "idleDriftAbs", "idleInjFive", "idleInjN",
          "idleDeltaMed", "idleDeltaPfive", "idleDeltaPnf", "idleHeatAbs", "idleHeatPnf", "idleAtLegal", "idleTransForty", "idleTransFifteen", "idleUncHalf",
          "idleNErho", "idleNEn", "idleFalsSame", "idleFalsRho", "idleApos", "idleKcons"):
    v = V8[k]; assert k not in NUM
    NUM[k] = {"value": v["value"], "text": v["text"], "src": v["src"], "key": v["key"], "label": "unchanged: independent of heat-sign convention"}
    TRACE.append((k, v["text"], NUM[k]["key"], v["src"], NUM[k]["label"]))
ib = RS["idle"]["body"]
put("idleNestBody", ib["n_estimable"], 0, "idle.body.n_estimable", SR); put("idleHalfBody", ib["half_spearman"], 2, "idle.body.half_spearman", SR)

# channel audit on body
AU = pd.read_csv(P10 / "p10_channel_audit.csv")
for coh, sfx in (("V1", ""), ("S0", "Z")):
    a = AU[(AU.cohort == coh) & AU.id.isin(body_ids[coh])]; n = len(a)
    put(f"auN{sfx}", n, 0, f"body {coh} n", "P10/p10_channel_audit.csv")
    put(f"auAny{sfx}", 100 * a[["D1_flag", "D2_flag", "D3_flag", "D4_flag"]].any(axis=1).mean(), 1, f"body {coh} any flag x100", "P10/p10_channel_audit.csv")
    for d in ("D1", "D2", "D3", "D4"): put(f"au{d.replace('1','One').replace('2','Two').replace('3','Three').replace('4','Four')}{sfx}", int(a[f"{d}_flag"].sum()), 0, f"body {coh} {d}_flag count", "P10/p10_channel_audit.csv")
    put(f"auUnit{sfx}", int((a.D1_flag & a.flow_unit.str.startswith("unknown")).sum()), 0, f"body {coh} D1 due to unknown flow unit", "P10/p10_channel_audit.csv")

# ---- gate (PLAN8, all systems) ----
cr = G["criteria"]
put("gRangeV", cr["V1"]["range_median"], 3, "criteria.V1.range_median", SG); put("gRangeZ", cr["S0"]["range_median"], 3, "criteria.S0.range_median", SG)
put("gTenV", 100 * cr["V1"]["frac_range_ge_0.10"], 0, "criteria.V1.frac_range_ge_0.10 x100", SG); put("gTenZ", 100 * cr["S0"]["frac_range_ge_0.10"], 0, "criteria.S0.frac_range_ge_0.10 x100", SG)
put("gSdV", cr["V1"]["SD_W"], 3, "criteria.V1.SD_W", SG); put("gSdZ", cr["S0"]["SD_W"], 3, "criteria.S0.SD_W", SG)

# ---- supplementary: copied values independent of the heat-sign convention ----
for k in ("idleOk", "exN", "idleBhalf", "idleNEallRho", "idleNEall", "idleInjFiveOther", "idleAposOther", "idleFalsN", "idleFalsSameOther", "idleFalsRange",
          "idleTransN", "idleTransFiles", "idleWeatherCells", "betaPool", "betaPoolLo", "betaPoolHi", "betaBre", "betaBreLo", "betaBreHi", "litImin", "litItr",
          "nDraws", "benchPointsAll", "benchMetersAll", "notCov"):
    v = V8[k]; assert k not in NUM
    NUM[k] = {"value": v["value"], "text": v["text"], "src": v["src"], "key": v["key"], "label": "unchanged: independent of heat-sign convention"}
    TRACE.append((k, v["text"], NUM[k]["key"], v["src"], NUM[k]["label"]))
for k, v, d in (("cQp", "1.5", "permanent flow (m3/h)"), ("cDtFloor", "0.5", "Delta T floor (K)"), ("cVolt", "230", "voltage (V)"), ("cPf", "0.8", "power factor"),
                ("cWref", "1/4", "reference inverse Delta T (1/K)"), ("cElecLow", "5", "electricity bound below Imin (%)"), ("cHalf", "0.5", "half-width share"),
                ("cUlo", "0.02", "u grid low"), ("cUhi", "0.40", "u grid high"),
                ("cBootSeed", "20261212", "bootstrap seed"), ("cFlowAuto", "0.18", "bench flow low"), ("cIdleMin", "15", "first idle window (min)"),
                ("cCoolPctHalf", "0.5", "group C threshold, sensitivity low (%)"), ("cCoolPctFive", "5", "group C threshold, sensitivity high (%)"), ("cCoolPctTwo", "2", "group C threshold, sensitivity (%)"), ("cSymlog", "0.1", "symlog linear threshold (%)")):
    put(k, v, 0, d, "PLAN8/PLAN9 definition or constant", "constant/definition")
# all-systems gate results
for coh, sfx in (("V1", "V"), ("S0", "Z")):
    c = cr[coh]
    put(f"gRangeLo{sfx}", c["range_median_ci95"][0], 3, f"criteria.{coh}.range_median_ci95[0]", SG); put(f"gRangeHi{sfx}", c["range_median_ci95"][1], 3, f"criteria.{coh}.range_median_ci95[1]", SG)
    put(f"gSdLo{sfx}", c["SD_W_ci95"][0], 3, f"criteria.{coh}.SD_W_ci95[0]", SG); put(f"gSdHi{sfx}", c["SD_W_ci95"][1], 3, f"criteria.{coh}.SD_W_ci95[1]", SG)
    put(f"gNoD{sfx}", PH["sensitivity_without_d"][coh]["range_median_no_d"], 3, f"sensitivity_without_d.{coh}.range_median_no_d", SP)
    put(f"gRsd{sfx}", PH[coh]["spf_E9_fullwindow"]["robust_sd_MAD"], 3, f"{coh}.spf_E9_fullwindow.robust_sd_MAD", SP)
    for lab, nm in (("b_register_minus_R0", "Reg"), ("d_excl_minus_incl", "Stby"), ("a_clip_minus_signed", "Clip")):
        cc = G["contrasts"][coh][lab]
        put(f"g{nm}{sfx}", cc["median"], 3, f"contrasts.{coh}.{lab}.median", SG)
ROWS_S = [("Negative heat clipped to zero", "Clip"), ("Registers instead of integrated power", "Reg"), ("Gaps interpolated", "Interp"), ("Gaps scaled by coverage", "Scale"), ("Standby excluded (boundary)", "Stby"), ("Clipped and standby excluded", "ClipStby")]
# per-check channel audit table, rank table, variance table, budget table (supplementary)
with open(PAP / "tab_s_vd.tex", "w", encoding="utf-8") as fh:
    fh.write("\\begin{tabular}{lllll}\n\\toprule\n & \\multicolumn{2}{l}{Analysis year} & \\multicolumn{2}{l}{Second period} \\\\\nComponent & Fleet (\\%) & Median system (\\%) & Fleet (\\%) & Median system (\\%) \\\\\n\\midrule\n")
    for lab, nm in (("Standby boundary (d)", "D"), ("Sign of negative heat (a)", "A"), ("Gap handling (c)", "Cm"), ("Registers vs integration (b)", "B"), ("Interactions", "I")):
        fh.write(f"{lab} & \\vd{nm}{{}} & \\vdMed{nm}{{}} & \\vd{nm}Z{{}} & \\vdMed{nm}Z{{}} \\\\\n")
    fh.write("\\bottomrule\n\\end{tabular}\n")
with open(PAP / "tab_s_rank.tex", "w", encoding="utf-8") as fh:
    fh.write("\\begin{tabular}{lllllll}\n\\toprule\n & \\multicolumn{3}{l}{Analysis year} & \\multicolumn{3}{l}{Second period} \\\\\nChoice & $\\rho$ & Median shift & $\\geq$\\,\\cRankTen{} (\\%) & $\\rho$ & Median shift & $\\geq$\\,\\cRankTen{} (\\%) \\\\\n\\midrule\n")
    for lab, nm in ROWS_S:
        fh.write(f"{lab} & \\rk{nm}Rho{{}} & \\rk{nm}Med{{}} & \\rk{nm}Ten{{}} & \\rk{nm}RhoZ{{}} & \\rk{nm}MedZ{{}} & \\rk{nm}TenZ{{}} \\\\\n")
    fh.write("\\bottomrule\n\\end{tabular}\n")
with open(PAP / "tab_s_pct.tex", "w", encoding="utf-8") as fh:
    fh.write("\\begin{tabular}{lllll}\n\\toprule\n & \\multicolumn{2}{l}{Analysis year} & \\multicolumn{2}{l}{Second period} \\\\\nChoice & Lower decile & Upper decile & Lower decile & Upper decile \\\\\n\\midrule\n")
    for lab, nm in ROWS_S:
        fh.write(f"{lab} & \\sh{nm}Pten{{}} & \\sh{nm}Pninety{{}} & \\sh{nm}PtenZ{{}} & \\sh{nm}PninetyZ{{}} \\\\\n")
    fh.write("\\bottomrule\n\\end{tabular}\n")
with open(PAP / "tab_s_audit.tex", "w", encoding="utf-8") as fh:
    fh.write("\\begin{tabular}{lll}\n\\toprule\nCheck & Analysis year (\\auN{} systems) & Second period (\\auNZ{} systems) \\\\\n\\midrule\n")
    for lab, nm in (("D1 heat vs flow and temperatures", "DOne"), ("\\quad of which unidentified flow unit", "Unit"), ("D2 heat at compressor off", "DTwo"), ("D3 no negative heat in winter", "DThree"), ("D4 step change in $k$", "DFour")):
        fh.write(f"{lab} & \\au{nm}{{}} & \\au{nm}Z{{}} \\\\\n")
    fh.write("Any flag (\\%) & \\auAny{} & \\auAnyZ{} \\\\\n\\bottomrule\n\\end{tabular}\n")
with open(PAP / "tab_s_budget.tex", "w", encoding="utf-8") as fh:
    fh.write("\\begin{tabular}{lllll}\n\\toprule\nScenario & Half-width & Rank interval (\\%) & Rank interval $\\geq$\\,\\cFivePctFleet{}\\,\\% & Pairs unresolved (\\%) \\\\\n\\midrule\n")
    fh.write("Legal limits & $\\pm$\\hwAmid{} & \\HthreeA{} & \\HfourA{} & -- \\\\\nLegal limits, electricity $\\pm$\\cElecIec{}\\,\\% & $\\pm$\\hwAone{} & -- & -- & -- \\\\\n")
    fh.write("Bench pooled & $\\pm$\\hwBpool{} & \\HthreePool{} & \\HfourPool{} & -- \\\\\nBench pooled, electricity $\\pm$\\cElecIec{}\\,\\% & $\\pm$\\hwBpoolOne{} & -- & -- & -- \\\\\n")
    fh.write("Bench community meters only & $\\pm$\\hwBoem{} & \\HthreeOem{} & \\HfourOem{} & -- \\\\\nBench BRE meters only & $\\pm$\\hwBbre{} & \\HthreeBbre{} & \\HfourBbre{} & -- \\\\\n")
    fh.write("Bench, residual fixed per system & $\\pm$\\eOneHwFull{} & \\eOneFracFull{} & -- & \\eOneUnresFull{} \\\\\nLegal limits doubled (in service) & $\\pm$\\inServHw{} & \\inServRank{} & -- & \\inServUnres{} \\\\\n\\bottomrule\n\\end{tabular}\n")

# ---- PLAN10 exploratory analyses (P11/p11_plan10.json) ----
X = J(P11 / "p11_plan10.json"); SX = "P11/p11_plan10.json"; LX = "exploratory (PLAN10)"
for coh, sfx in (("V1", ""), ("S0", "Z")):
    a = X["A1"][coh]
    put(f"coolGap{sfx}", a["gap_new_q"][1], 2, f"A1.{coh}.gap_new_q[1]", SX, LX)
    put(f"coolGapLo{sfx}", a["gap_new_q"][0], 2, f"A1.{coh}.gap_new_q[0]", SX, LX); put(f"coolGapHi{sfx}", a["gap_new_q"][2], 2, f"A1.{coh}.gap_new_q[2]", SX, LX)
    put(f"coolSerDiff{sfx}", a["series_vs_platform_heatspf_absdiff_median"], 3, f"A1.{coh}.series_vs_platform_heatspf_absdiff_median", SX, LX)
    put(f"coolNlow{sfx}", a["n_spf_heat_lt_1p5"], 0, f"A1.{coh}.n_spf_heat_lt_1p5", SX, LX)
    s2_ = X["A2"][coh]
    put(f"coolSeasC{sfx}", 100 * s2_["C_median_share_may_sep"], 0, f"A2.{coh}.C_median_share_may_sep x100", SX, LX)
    put(f"coolSeasB{sfx}", 100 * s2_["body_air_median_share_may_sep"], 0, f"A2.{coh}.body_air_median_share_may_sep x100", SX, LX)
    t = X["A3"][coh]
    for thr, nm in (("0.005", "Half"), ("0.02", "Two"), ("0.05", "Five")):
        put(f"sensN{nm}{sfx}", t[thr]["n_C"], 0, f"A3.{coh}.{thr}.n_C", SX, LX)
    regs = [t[k]["reg_median"] for k in t]; rgs = [t[k]["range_noD_median"] for k in t]; reps = [100 * t[k]["frac_le_0.001"] for k in t]
    put(f"sensRegMin{sfx}", min(regs), 3, f"A3.{coh}.*.reg_median min", SX, LX); put(f"sensRegMax{sfx}", max(regs), 3, f"A3.{coh}.*.reg_median max", SX, LX)
    put(f"sensRgMin{sfx}", min(rgs), 3, f"A3.{coh}.*.range_noD_median min", SX, LX); put(f"sensRgMax{sfx}", max(rgs), 3, f"A3.{coh}.*.range_noD_median max", SX, LX)
    put(f"sensRepMin{sfx}", min(reps), 0, f"A3.{coh}.*.frac_le_0.001 min x100", SX, LX); put(f"sensRepMax{sfx}", max(reps), 0, f"A3.{coh}.*.frac_le_0.001 max x100", SX, LX)
    b = X["B"][coh]
    put(f"rdN{sfx}", b["n"], 0, f"B.{coh}.n", SX, LX)
    put(f"rdHeat{sfx}", 100 * b["ln_heat_q"][1], 1, f"B.{coh}.ln_heat_q[1] x100", SX, LX); put(f"rdElec{sfx}", 100 * b["ln_elec_q"][1], 1, f"B.{coh}.ln_elec_q[1] x100", SX, LX)
    put(f"rdHeatLo{sfx}", 100 * b["ln_heat_q"][0], 1, f"B.{coh}.ln_heat_q[0] x100", SX, LX); put(f"rdHeatHi{sfx}", 100 * b["ln_heat_q"][2], 1, f"B.{coh}.ln_heat_q[2] x100", SX, LX)
    put(f"rdElecLo{sfx}", 100 * b["ln_elec_q"][0], 1, f"B.{coh}.ln_elec_q[0] x100", SX, LX); put(f"rdElecHi{sfx}", 100 * b["ln_elec_q"][2], 1, f"B.{coh}.ln_elec_q[2] x100", SX, LX)
    put(f"rdHeatClip{sfx}", 100 * b["ln_heat_reg_vs_clip_q"][1], 1, f"B.{coh}.ln_heat_reg_vs_clip_q[1] x100", SX, LX)
    put(f"rdElecScale{sfx}", 100 * b["ln_elec_reg_vs_scale_q"][1], 1, f"B.{coh}.ln_elec_reg_vs_scale_q[1] x100", SX, LX)
    put(f"rdNeg{sfx}", 100 * b["neg_heat_ratio_q"][1], 1, f"B.{coh}.neg_heat_ratio_q[1] x100", SX, LX)
    put(f"rdRho{sfx}", b["spearman_heatpart_vs_negratio"], 2, f"B.{coh}.spearman_heatpart_vs_negratio", SX, LX)
    put(f"rdRtwo{sfx}", b["ols_r2_heatpart_vs_negratio"], 2, f"B.{coh}.ols_r2_heatpart_vs_negratio", SX, LX)
    put(f"rdRhoGap{sfx}", b["spearman_spfgap_vs_heatpart"], 2, f"B.{coh}.spearman_spfgap_vs_heatpart", SX, LX)
    for br_, nm in (("Axioma", "Axi"), ("Kamstrup", "Kam"), ("Sontex", "Son")):
        put(f"rdN{nm}{sfx}", b["brands"][br_]["n"], 0, f"B.{coh}.brands.{br_}.n", SX, LX); put(f"rdGap{nm}{sfx}", b["brands"][br_]["gap"], 3, f"B.{coh}.brands.{br_}.gap", SX, LX)
        put(f"rdHeat{nm}{sfx}", 100 * b["brands"][br_]["heat"], 1, f"B.{coh}.brands.{br_}.heat x100", SX, LX)
    put(f"nRegExcl{sfx}", b["n_register_excluded_ratio"], 0, f"B.{coh}.n_register_excluded_ratio", SX, LX)
    put(f"nRegMiss{sfx}", b["n_body"] - b["n_register_present"], 0, f"B.{coh}.n_body - n_register_present", SX, LX)
    c = X["C"][coh]
    put(f"swN{sfx}", c["n_with_register"], 0, f"C.{coh}.n_with_register", SX, LX)
    put(f"swReg{sfx}", c["reg_gap_year_median"], 3, f"C.{coh}.reg_gap_year_median", SX, LX)
    put(f"swClipYr{sfx}", c["clip5_year_median"], 3, f"C.{coh}.clip5_year_median", SX, LX)
    put(f"swClipFw{sfx}", c["clip5_4w_median"], 3, f"C.{coh}.clip5_4w_median", SX, LX); put(f"swClipTw{sfx}", c["clip10_4w_median"], 3, f"C.{coh}.clip10_4w_median", SX, LX)
    put(f"swRatio{sfx}", c["ratio_10s_5min_median"], 1, f"C.{coh}.ratio_10s_5min_median", SX, LX)
    put(f"swEst{sfx}", c["clip10_year_est_median"], 3, f"C.{coh}.clip10_year_est_median", SX, LX)
    put(f"swRes{sfx}", c["residual_reg_minus_clip10y_median"], 3, f"C.{coh}.residual_reg_minus_clip10y_median", SX, LX)
    put(f"swResLo{sfx}", c["residual_q"][0], 3, f"C.{coh}.residual_q[0]", SX, LX); put(f"swResHi{sfx}", c["residual_q"][2], 3, f"C.{coh}.residual_q[2]", SX, LX)
    put(f"swRho{sfx}", c["spearman_reg_vs_clip10y"], 2, f"C.{coh}.spearman_reg_vs_clip10y", SX, LX)
    put(f"swResFive{sfx}", c["residual_reg_minus_clip5y_median"], 3, f"C.{coh}.residual_reg_minus_clip5y_median", SX, LX)
ex = X["A1"]["V1"]["ex163"]; put("exHeat", ex["spf_heat_platform"], 2, "A1.V1.ex163.spf_heat_platform", SX, LX)
put("uTenLin", X["D"]["uTen_linear"], 3, "D.uTen_linear", SX, LX); put("uFiveLin", X["D"]["uFive_linear"], 3, "D.uFive_linear", SX, LX)
for lab, nm in (("overlap", "Ovl"), ("new", "New")):
    e = X["E"][lab]; put(f"pd{nm}N", e["n"], 0, f"E.{lab}.n", SX, LX)
    for k, kk in (("reg", "Reg"), ("clip", "Clip"), ("stby", "Stby"), ("range_noD", "Rg")): put(f"pd{nm}{kk}", e[k], 3, f"E.{lab}.{k}", SX, LX)
tz = X["F"]["S0"]; neg = [r["diff"] for r in tz if r["diff"] < 0]; pos = [r["diff"] for r in tz if r["diff"] > 0]
put("tlNeg", len(neg), 0, "F.S0 count diff<0", SX, LX); put("tlNegLo", min(abs(x) for x in neg), 2, "F.S0 min |diff| (diff<0)", SX, LX)
put("tlNegHi", max(abs(x) for x in neg), 2, "F.S0 max |diff| (diff<0)", SX, LX); put("tlPos", len(pos), 0, "F.S0 count diff>0", SX, LX)
put("tlPosV", max(pos), 2, "F.S0 diff>0", SX, LX); put("tlMiss", 100 * max(r["missing_heat"] for r in tz), 1, "F.S0 max missing_heat x100", SX, LX)
put("tlV", X["F"]["V1"][0]["diff"], 2, "F.V1[0].diff", SX, LX)
Hh = X["H"]; put("heatMed", Hh["heat_kwh_median"], 0, "H.heat_kwh_median", SX, LX)
for k, nm in (("reg", "Reg"), ("clip", "Clip"), ("stby", "Stby")):
    put(f"rel{nm}", Hh[k]["pct_of_median_spf"], 1, f"H.{k}.pct_of_median_spf", SX, LX); put(f"dEl{nm}", Hh[k]["delta_elec_kwh"], 0, f"H.{k}.delta_elec_kwh", SX, LX)
put("litShareReg", 100 * Hh["share_of_lit_gap_reg"], 0, "H.share_of_lit_gap_reg x100", SX, LX)
put("litShareClip", 100 * Hh["share_of_lit_gap_clip"], 0, "H.share_of_lit_gap_clip x100", SX, LX)
put("HtwoBodyChk", X["G"]["body"]["share_lt3K_pct"], 1, "G.body.share_lt3K_pct", SX, LX)
put("binLtTwoBody", X["G"]["body"]["share_lt2K_pct"], 1, "G.body.share_lt2K_pct", SX, LX)
# ---- literature constants (values stated in cited sources) ----
for k, v, d, src in (("litHpm", "3.86", "platform mean SPF H4, Nov 2024-Nov 2025", "rosenow2026; oem_docs_intro"),
                     ("litHpmN", "169", "air-source systems in that mean", "oem_forum_paper_2025 (announcement of rosenow2026)"),
                     ("litEoh", "2.81", "EoH mean SPF H4", "oem_docs_eoh; rosenow2026"), ("litEohN", "428", "EoH air-source systems", "oem_docs_eoh"),
                     ("litEohAdj", "2.7", "EoH SPF estimated with defrost subtracted", "oem_docs_eoh"), ("litDocDef", "0.1", "typical SPF reduction from defrost losses", "oem_docs_eoh"),
                     ("litTwoMin", "2", "RHPP and EoH data interval (min)", "rhpp_final_2016; oem_docs_eoh"), ("litOneMin", "1", "WPsmart electricity resolution (min)", "guenther2020"),
                     ("litRhiFactor", "0.97", "defrost multiplier for heat output quoted from UK domestic RHI metering guidance", "oem_forum_defrost_2023"),
                     ("dCoolAuto", "September 2024", "platform cooling auto-detection enabled", "oem_forum_cooling_2024"), ("dNoCool", "August 2026", "date of platform listing", "oem_forum_provenance_2026"),
                     ("litNoCool", "229", "systems without active cooling in a platform listing (Aug 2026)", "oem_forum_provenance_2026")):
    put(k, v, 0, d, src, "literature value")

json.dump(NUM, open(P11 / "numbers_v11.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
with open(PAP / "numbers.tex", "w", encoding="utf-8") as fh:
    fh.write("% Generated by code/p11_v11_numbers.py from numbers_v11.json. Do not edit.\n")
    for k, v in NUM.items(): fh.write(f"\\newcommand{{\\{k}}}{{{v['text']}}}\n")
with open(P11 / "NUMBER_TRACE_v11.md", "w", encoding="utf-8") as fh:
    fh.write("# NUMBER TRACE v11 (generated by code/p11_v11_numbers.py)\n\n| Macro | Value | Key | File | Label |\n|---|---|---|---|---|\n")
    for r in TRACE: fh.write("| `\\" + r[0] + "` | " + " | ".join(str(x) for x in r[1:]) + " |\n")

# ---- macro-only tables ----
rows = [("Negative heat clipped to zero", "Clip"), ("Registers instead of integrated power", "Reg"),
        ("Gaps interpolated", "Interp"), ("Gaps scaled by coverage", "Scale"), ("Standby excluded (boundary)", "Stby"),
        ("Clipped and standby excluded", "ClipStby")]
with open(PAP / "tab_shifts.tex", "w", encoding="utf-8") as fh:
    fh.write("\\begin{tabular}{p{0.30\\linewidth}llll}\n\\toprule\n & \\multicolumn{2}{l}{Analysis year (\\nBody{})} & \\multicolumn{2}{l}{Second period (\\nBodyZero{})} \\\\\n")
    fh.write("Choice & Median [95\\,\\% CI] & $|\\Delta|\\geq$\\,\\cBigSpf{} & Median [95\\,\\% CI] & $|\\Delta|\\geq$\\,\\cBigSpf{} \\\\\n\\midrule\n")
    for lab, nm in rows:
        fh.write(f"{lab} & \\sh{nm}{{}} [\\sh{nm}Lo{{}}, \\sh{nm}Hi{{}}] & \\sh{nm}Big{{}}\\,\\% & \\sh{nm}Z{{}} [\\sh{nm}LoZ{{}}, \\sh{nm}HiZ{{}}] & \\sh{nm}BigZ{{}}\\,\\% \\\\\n")
    fh.write("\\bottomrule\n\\end{tabular}\n")
with open(PAP / "tab_budget.tex", "w", encoding="utf-8") as fh:
    fh.write("\\begin{tabular}{p{0.46\\linewidth}p{0.20\\linewidth}p{0.20\\linewidth}}\n\\toprule\nScenario & Half-width (SPF) & Rank interval (\\% of fleet) \\\\\n\\midrule\n")
    for lab, hw, rk in (("Bench-informed, BRE meters only", "hwBbre", "HthreeBbre"), ("Bench-informed, pooled", "hwBpool", "HthreePool"),
                        ("Bench-informed, community meters only", "hwBoem", "HthreeOem"), ("Bench-informed, residual fixed per system", "eOneHwFull", "eOneFracFull"),
                        ("Legal limits (verification)", "hwAmid", "HthreeA"), ("Legal limits doubled (in service)", "inServHw", "inServRank")):
        fh.write(f"{lab} & $\\pm$\\{hw}{{}} & \\{rk}{{}} \\\\\n")
    fh.write("\\bottomrule\n\\end{tabular}\n")

# ---- extra macro-only tables (Online Resource) ----
with open(PAP / "tab_s_sens.tex", "w", encoding="utf-8") as fh:
    fh.write("\\begin{tabular}{lllll}\n\\toprule\nThreshold (cooling-mode heat, \\% of platform heat) & \\cCoolPctHalf{} & \\cCoolPct{} & \\cCoolPctTwo{} & \\cCoolPctFive{} \\\\\n\\midrule\n")
    fh.write("Systems with cooling periods, analysis year & \\sensNHalf{} & \\nC{} & \\sensNTwo{} & \\sensNFive{} \\\\\n")
    fh.write("Systems with cooling periods, second period & \\sensNHalfZ{} & \\nCzero{} & \\sensNTwoZ{} & \\sensNFiveZ{} \\\\\n\\bottomrule\n\\end{tabular}\n")
with open(PAP / "tab_s_brand.tex", "w", encoding="utf-8") as fh:
    fh.write("\\begin{tabular}{lllllll}\n\\toprule\n & \\multicolumn{3}{l}{Analysis year} & \\multicolumn{3}{l}{Second period} \\\\\nHeat meter brand & $n$ & SPF gap & Heat part (\\%) & $n$ & SPF gap & Heat part (\\%) \\\\\n\\midrule\n")
    for b_, nm in (("Axioma", "Axi"), ("Kamstrup", "Kam"), ("Sontex", "Son")):
        fh.write(f"{b_} & \\rdN{nm}{{}} & \\rdGap{nm}{{}} & \\rdHeat{nm}{{}} & \\rdN{nm}Z{{}} & \\rdGap{nm}Z{{}} & \\rdHeat{nm}Z{{}} \\\\\n")
    fh.write("\\bottomrule\n\\end{tabular}\n")
with open(PAP / "tab_s_period.tex", "w", encoding="utf-8") as fh:
    fh.write("\\begin{tabular}{lll}\n\\toprule\nMedian & Systems also in the analysis year (\\pdOvlN{}) & New systems (\\pdNewN{}) \\\\\n\\midrule\n")
    for lab, k in (("Shift, registers", "Reg"), ("Shift, negative heat clipped", "Clip"), ("Shift, standby excluded", "Stby"), ("Range without the standby choice", "Rg")):
        fh.write(f"{lab} & \\pdOvl{k}{{}} & \\pdNew{k}{{}} \\\\\n")
    fh.write("\\bottomrule\n\\end{tabular}\n")

# ---- figures ----
plt.rcParams.update({"font.size": 9.5, "axes.labelsize": 9.5, "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 8.5, "pdf.fonttype": 42})
SC = pd.read_csv(P10 / "p10_spec_curve.csv")
fig, ax = plt.subplots(1, 2, figsize=(7.0, 3.3))
for coh, c in (("V1", "#1f5f8b"), ("S0", "#c8702a")):
    W = SC[(SC.cohort == coh) & SC.id.isin(body_ids[coh])].pivot(index="id", columns="spec", values="spf")
    cols = [k for k in W.columns if not k.endswith("|excl")]
    for cc, ls, lab in ((list(W.columns), ":", "all choices"), (cols, "-", "without standby")):
        r = np.sort((W[cc].max(axis=1) - W[cc].min(axis=1)).dropna()); ax[0].plot(r, 1 - np.arange(len(r)) / len(r), ls, color=c, label=f"{'analysis year' if coh == 'V1' else 'second period'}, {lab}")
ax[0].axvline(.10, color="grey", lw=.8); ax[0].set_xlim(0, 0.5); ax[0].set_xlabel("Within-system SPF range"); ax[0].set_ylabel("Share of systems with range ≥ x"); ax[0].legend(frameon=False)
W = SC[(SC.cohort == "V1") & SC.id.isin(body_ids["V1"])].pivot(index="id", columns="spec", values="spf")
labs = [("integ|clip|drop|incl", "clip negative heat"), ("register", "registers"), ("integ|signed|interp|incl", "interpolate gaps"),
        ("integ|signed|scale|incl", "scale by coverage"), ("integ|signed|drop|excl", "exclude standby")]
ax[1].boxplot([(W[k] - W[R0K]).dropna().to_numpy() for k, _ in labs], orientation="horizontal", showfliers=False)
ax[1].set_yticks(range(1, 6), [l for _, l in labs]); ax[1].axvline(0, color="grey", lw=.8); ax[1].set_xlabel("SPF shift against R0 (analysis year)")
for a in ax: a.spines[["top", "right"]].set_visible(False)
ax[0].set_title("(a)", loc="left"); ax[1].set_title("(b)", loc="left")
fig.tight_layout(); fig.savefig(FIG / "fig_conventions.pdf"); plt.close(fig)

CG = pd.read_csv(P11 / "p11_coolgroup.csv")
PLg = pd.read_csv(P10 / "p10_platform_vs_recomputed.csv").merge(GR[["cohort", "id", "group_C", "cooling_frac"]], on=["cohort", "id"]).merge(CG[["cohort", "id", "spf_heat_platform"]], on=["cohort", "id"])
fig, ax = plt.subplots(1, 2, figsize=(7.0, 3.4))
for coh, mk in (("V1", "o"), ("S0", "s")):
    g = PLg[PLg.cohort == coh]; d = g.spf_platform - g.spf_R0; dv = g.spf_platform - g.spf_heat_platform; yl = "analysis year" if coh == "V1" else "second period"
    m = ~g.group_C; ax[0].scatter(100 * g.cooling_frac[m], d[m], s=9, marker=mk, facecolors="none" if coh == "S0" else "#1f5f8b", edgecolors="#1f5f8b", lw=.6, label=f"{yl}, heating only: published − R0")
    m = g.group_C; ax[0].scatter(100 * g.cooling_frac[m], d[m], s=12, marker=mk, facecolors="none", edgecolors="#c0392b", lw=.7, label=f"{yl}, cooling: published − R0")
    ax[0].scatter(100 * g.cooling_frac[m], dv[m], s=12, marker=mk, color="#2e8b57", label=f"{yl}, cooling: published − heating SPF")
ax[0].set_xscale("symlog", linthresh=0.1); ax[0].set_xlabel("Cooling-mode heat (% of platform heat)"); ax[0].set_ylabel("Published minus recomputed SPF"); ax[0].legend(frameon=False, fontsize=7, loc="upper left", bbox_to_anchor=(0, 0.93)); ax[0].set_ylim(top=3.9)
R10 = pd.read_csv(P10 / "p10_resolution_10s.csv")
for coh, col in (("V1", "#1f5f8b"), ("S0", "#c8702a")):
    g = R10[(R10.cohort == coh) & R10.id.isin(body_ids[coh])]
    a = g.pivot(index="id", columns="spec", values="spf_10s"); b = g.pivot(index="id", columns="spec", values="spf_5min")
    x = (b["integ|clip|drop|incl"] - b[R0K]); y = (a["integ|clip|drop|incl"] - a[R0K])
    ax[1].scatter(x, y, s=14, color=col, label=f"{'analysis year' if coh == 'V1' else 'second period'} (n = {int(x.notna().sum())})")
mx = 0.2; ax[1].plot([0, mx], [0, mx], "k--", lw=.7); ax[1].set_xlim(0, mx); ax[1].set_ylim(0, mx)
ax[1].set_xlabel("Clipping effect, 5-min data"); ax[1].set_ylabel("Clipping effect, 10-s data"); ax[1].legend(frameon=False)
for a in ax: a.spines[["top", "right"]].set_visible(False)
ax[0].set_title("(a)", loc="left"); ax[1].set_title("(b)", loc="left")
fig.tight_layout(); fig.savefig(FIG / "fig_platform_resolution.pdf"); plt.close(fig)

D2 = pd.read_csv(P11 / "p11_dT_bins_body.csv"); m = (D2.bin_lo >= 0) & (D2.bin_hi <= 12)
fig, ax = plt.subplots(figsize=(6.0, 3.4))
ax.bar(D2.bin_lo[m] + .25, D2.heat_frac_body[m] * 100, width=.48, color="#1f5fa8", alpha=.8, label="Share of heat (running steps)")
ax.axvline(3, color="k", ls="--", lw=.8); ax.annotate("ΔΘmin = 3 K", (3, 0), xytext=(3.15, 1.0), textcoords=("data", "axes fraction"), va="top")
ax2 = ax.twinx(); x = np.linspace(1, 12, 200); ax2.plot(x, (0.5 + 3 / x) + (0.5 + 9 / x) + 2.0, color="#c0504d", lw=1.1, label="Class 2 MPE (ΔΘmin 3 K, q ≥ qp)")
ax2.set_ylabel("MPE of heat (%)", color="#c0504d"); ax2.set_ylim(0, 16)
ax.set_xlabel("Flow–return temperature difference ΔT (K)"); ax.set_ylabel("Share of annual heat (%)"); ax.spines["top"].set_visible(False); ax2.spines["top"].set_visible(False)
h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels(); ax.legend(h1 + h2, l1 + l2, loc="upper right", bbox_to_anchor=(1, .9), frameon=False)
fig.tight_layout(); fig.savefig(FIG / "fig_heat_by_dT_body.pdf"); plt.close(fig)
print(len(NUM), "macros")
