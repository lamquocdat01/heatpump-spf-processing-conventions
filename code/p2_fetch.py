"""P2 step 2: download V1 (PLAN §1, §7, §9). Single process; ≥ 1.2 s between requests (hpm_common); cache first, no re-download.
5 min: 207 systems × 2 halves; then 10 s: 30 systems × 4 weeks. 5xx / network error -> wait 300 s, at most 3 times. Cap of 900 new requests.
Log: $HPM_DATA/p2_fetch.log (one line per send, including network errors that do not reach fetch_log.tsv)."""
import calendar, time, sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from hpm_common import get_raw, DATA
FEEDS = "heatpump_flowT,heatpump_returnT,heatpump_heat,heatpump_elec,heatpump_flowrate,heatpump_dhw"
P2 = Path(__file__).resolve().parent.parent / "P2"
START = calendar.timegm((2024, 12, 1, 0, 0, 0)); END = calendar.timegm((2025, 12, 1, 0, 0, 0)); MID = START + 183 * 86400
WEEKS = [(2025, 1, 13), (2025, 4, 14), (2025, 7, 14), (2025, 10, 13)]
RAW = DATA / "ts_v1"; RAW.mkdir(exist_ok=True); R10 = DATA / "ts_v1_10s"; R10.mkdir(exist_ok=True)
LOG = DATA / "p2_fetch.log"; CAP = 900; n = [0]


def one(sid, s, e, iv, dest):
    if dest.exists(): return "cached"
    assert START <= s < e <= END
    for att in range(3):
        if n[0] >= CAP: return "cap"
        r = get_raw("/timeseries/data", {"id": sid, "feeds": FEEDS, "start": s, "end": e, "interval": iv, "average": 1, "timeformat": "unix"}, dest)
        n[0] += 1
        with open(LOG, "a", encoding="utf-8") as f: f.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S')}\t{sid}\t{s}\t{e}\t{iv}\t{r}\tattempt{att+1}\tn={n[0]}\n")
        if r.startswith("fail:5") or r.startswith("fail:") and not r[5:].isdigit():
            time.sleep(300); continue
        return r
    return r


if __name__ == "__main__":
    ids = pd.read_csv(P2 / "v1_ids.csv").id.tolist(); smp = pd.read_csv(P2 / "v1_sample10s.csv").id.tolist()
    for k, sid in enumerate(ids):
        print(k, sid, one(sid, START, MID, 300, RAW / f"{sid}_a.json.gz"), one(sid, MID, END, 300, RAW / f"{sid}_b.json.gz"), flush=True)
    for sid in smp:
        for w in WEEKS:
            s = calendar.timegm(w + (0, 0, 0))
            print(sid, w, one(sid, s, s + 7 * 86400, 10, R10 / f"{sid}_{w[0]}{w[1]:02d}{w[2]:02d}.json.gz"), flush=True)
    print("requests", n[0], flush=True)
