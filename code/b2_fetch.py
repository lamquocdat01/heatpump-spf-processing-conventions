"""B2b: download 300 s series (average=1) for the pre-specified system set, 365 days, 2 halves per system; raw cache in $HPM_DATA/ts_raw.
Also: resolution sensitivity check (10 systems x 7 days, 10 s) -> $HPM_DATA/ts_res/."""
import json, gzip, sys, calendar, random
import pandas as pd
from hpm_common import get_json, get_raw, DATA

START = calendar.timegm((2025, 11, 30, 0, 0, 0)); END = START + 365 * 86400
MID = START + 183 * 86400
FEEDS = "heatpump_flowT,heatpump_returnT,heatpump_heat,heatpump_elec,heatpump_flowrate,heatpump_dhw"
RAW = DATA / "ts_raw"; RAW.mkdir(exist_ok=True)
RES = DATA / "ts_res"; RES.mkdir(exist_ok=True)


def cohort():
    L = pd.DataFrame(json.load(open(DATA / "systems.json", encoding="utf-8"))).set_index("id")
    S = pd.DataFrame(json.load(open(DATA / "stats_last365.json", encoding="utf-8"))).T
    S.index = S.index.astype(int)
    D = L.join(S[["combined_data_length"]].astype(float))
    a = D.metering_boundary_code == 4; b = a & (D.mid_metering == 1); c = b & (D.combined_data_length >= 330 * 86400)
    return D, (len(D), int(a.sum()), int(b.sum()), int(c.sum())), sorted(D.index[c].tolist())


def fetch(sid, s, e, iv, dest):
    if dest.exists():
        return "cached"
    return get_raw("/timeseries/data", {"id": sid, "feeds": FEEDS, "start": s, "end": e, "interval": iv,
                                        "average": 1, "timeformat": "unix"}, dest)


if __name__ == "__main__":
    D, counts, ids = cohort()
    print("counts", counts, flush=True)
    mode = sys.argv[1] if len(sys.argv) > 1 else "main"
    if mode == "main":
        for n, sid in enumerate(ids):
            r1 = fetch(sid, START, MID, 300, RAW / f"{sid}_a.json.gz")
            r2 = fetch(sid, MID, END, 300, RAW / f"{sid}_b.json.gz")
            print(n, sid, r1, r2, flush=True)
    else:  # res: 10 random systems, 7 days in January 2026, 10 s and 300 s
        rng = random.Random(20261130); pick = sorted(rng.sample(ids, 10))
        s = calendar.timegm((2026, 1, 12, 0, 0, 0)); e = s + 7 * 86400
        for sid in pick:
            print(sid, fetch(sid, s, e, 10, RES / f"{sid}_10s.json.gz"), fetch(sid, s, e, 300, RES / f"{sid}_300s.json.gz"), flush=True)
