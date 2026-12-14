"""N08 S0 — polite access to heatpumpmonitor.org (honest UA, >= 1 s between requests, raw cache, no repeat calls).
Endpoints taken from the open-source code github.com/openenergymonitor/heatpumpmonitor.org (www/views/api.php,
www/Modules/timeseries/timeseries_controller.php). robots.txt of heatpumpmonitor.org: HTTP 200, empty (30-11-2026).
"""
import os
import hashlib, json, time, gzip
from pathlib import Path
import requests

BASE = "https://heatpumpmonitor.org"
UA = "hpm-research-fetch/0.1 (academic research)"
DATA = Path(os.environ.get("HPM_DATA", "hpm_cache"))
CACHE = DATA / "cache"; CACHE.mkdir(parents=True, exist_ok=True)
LOG = DATA / "fetch_log.tsv"
MIN_GAP = 1.2
_last = [0.0]
S = requests.Session(); S.headers.update({"User-Agent": UA})


def _key(path, params):
    s = path + "?" + "&".join(f"{k}={params[k]}" for k in sorted(params or {}))
    return hashlib.sha1(s.encode()).hexdigest(), s


def get_json(path, params=None, cache=True, timeout=120):
    """GET BASE/path?params -> JSON. Gzip cache keyed by URL hash; errors are not cached."""
    h, s = _key(path, params or {})
    f = CACHE / f"{h}.json.gz"
    if cache and f.exists():
        with gzip.open(f, "rt", encoding="utf-8") as fh:
            return json.load(fh)
    gap = time.time() - _last[0]
    if gap < MIN_GAP:
        time.sleep(MIN_GAP - gap)
    t0 = time.time()
    try:
        r = S.get(BASE + path, params=params, timeout=timeout)
        code = r.status_code
    except Exception as e:  # network
        _last[0] = time.time()
        with open(LOG, "a", encoding="utf-8") as lg:
            lg.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S')}\tERR\t{s}\t{type(e).__name__}\n")
        return None
    _last[0] = time.time()
    with open(LOG, "a", encoding="utf-8") as lg:
        lg.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S')}\t{code}\t{s}\t{len(r.content)}\t{time.time()-t0:.2f}s\n")
    if code != 200:
        return None
    try:
        js = r.json()
    except Exception:
        return None
    if cache:
        with gzip.open(f, "wt", encoding="utf-8") as fh:
            json.dump(js, fh)
    return js


def get_raw(path, params, dest, timeout=180):
    """GET -> write the raw response bytes verbatim (gzip level 1) to dest via a temp file, then rename (no partial files).
    Returns 'ok' / 'partial:<failed feeds>' / 'fail:<code>'."""
    h, s = _key(path, params)
    gap = time.time() - _last[0]
    if gap < MIN_GAP:
        time.sleep(MIN_GAP - gap)
    t0 = time.time()
    try:
        r = S.get(BASE + path, params=params, timeout=timeout); code = r.status_code
    except Exception as e:
        _last[0] = time.time(); return f"fail:{type(e).__name__}"
    _last[0] = time.time()
    with open(LOG, "a", encoding="utf-8") as lg:
        lg.write(chr(9).join([time.strftime("%Y-%m-%dT%H:%M:%S"), str(code), s, str(len(r.content)), "%.2fs" % (time.time()-t0)]) + chr(10))
    if code != 200 or not r.content.lstrip().startswith(b"{"):
        return f"fail:{code}"
    tmp = Path(str(dest) + ".tmp")
    with gzip.open(tmp, "wb", compresslevel=1) as fh:
        fh.write(r.content)
    tmp.replace(dest)
    return "partial:success_false" if b'"success":false' in r.content else "ok"
