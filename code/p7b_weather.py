"""P7b: download hourly outdoor temperature from the Open-Meteo Historical Weather API for the 0.1° grid cells of the cached systems (PLAN7_N08.md).
Sends only coordinates rounded to 0.1° and the date range; no ID/name/email. ≤ 10 cells/request, wait ≥ 10 s. Cache: P7b/weather/."""
import json, os, time
from pathlib import Path
import numpy as np, pandas as pd, requests
DATA = Path(os.environ.get("HPM_DATA", "hpm_cache")); ROOT = Path(__file__).resolve().parent.parent; W = ROOT / "P7b" / "weather"; W.mkdir(parents=True, exist_ok=True)
UA = {"User-Agent": "hpm-research-fetch/0.1 (academic research)"}
URL = "https://archive-api.open-meteo.com/v1/archive"


def cells():
    M = pd.DataFrame(json.load(open(DATA / "systems.json", encoding="utf-8"))).set_index("id")
    ids = sorted({int(f.split(".")[0]) for d in ("ts_npz", "ts_v1_npz") for f in os.listdir(DATA / d)})
    S = M.loc[ids, ["latitude", "longitude"]].astype(float).round(1)
    return S, sorted(set(zip(S.latitude, S.longitude)))


def main():
    S, C = cells(); log = {"n_cells": len(C), "requests": 0, "status": [], "failed_cells": []}
    todo = [c for c in C if not (W / f"{c[0]:.1f}_{c[1]:.1f}.npz").exists()]
    for k in range(0, len(todo), 10):
        batch = todo[k:k + 10]
        params = {"latitude": ",".join(f"{a:.1f}" for a, _ in batch), "longitude": ",".join(f"{b:.1f}" for _, b in batch),
                  "start_date": "2024-11-30", "end_date": "2026-11-30", "hourly": "temperature_2m", "timezone": "GMT"}
        for attempt in range(4):
            time.sleep(10); r = requests.get(URL, params=params, headers=UA, timeout=120); log["requests"] += 1; log["status"].append(r.status_code)
            if r.status_code == 429: time.sleep(60); continue
            break
        if r.status_code != 200: log["failed_cells"] += [list(c) for c in batch]; print("fail", r.status_code, r.text[:200]); continue
        js = r.json(); js = js if isinstance(js, list) else [js]
        for c, d in zip(batch, js):
            t = pd.to_datetime(d["hourly"]["time"], utc=True).to_numpy().astype("datetime64[s]").astype(np.int64)
            v = np.array([np.nan if x is None else x for x in d["hourly"]["temperature_2m"]], float)
            np.savez_compressed(W / f"{c[0]:.1f}_{c[1]:.1f}.npz", t=np.asarray(t, np.int64), T=v)
        print(k + len(batch), "/", len(todo), flush=True)
    log["cached_cells"] = len(list(W.glob("*.npz")))
    prev = json.load(open(W / "fetch_log.json")) if (W / "fetch_log.json").exists() else {"requests": 0, "status": []}
    log["requests_total"] = prev.get("requests_total", prev.get("requests", 0)) + log["requests"]
    json.dump(log, open(W / "fetch_log.json", "w"), indent=1); print(log["n_cells"], log["cached_cells"], log["requests"], set(log["status"]))


if __name__ == "__main__":
    main()
