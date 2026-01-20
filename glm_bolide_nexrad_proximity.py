#!/usr/bin/env python3
"""
glm_bolide_nexrad_proximity.py

A comprehensive extractor for NASA's neo-bolide (GLM-detected bolide/fireball) catalog that:

1) Downloads the GLM event catalog from the same JSON endpoint used by the neo-bolide webapp.
2) Loads a NEXRAD Doppler radar station list (default: ArcGIS feature layer; fallback: NOAA/NCEI text file).
3) Computes the nearest NEXRAD radar site to each GLM event (great-circle distance).
4) Optionally downloads and summarizes each event's per-event "curve" CSV (energy time series),
   including peak (maximum) GLM reported lightning energy in Joules, the UTC time of that peak,
   and additional curve summary metrics.
5) Writes:
   - Full catalog with nearest NEXRAD info (+ optional curve metrics)
   - Subset of events within a specified range of a NEXRAD radar

This version (v9) fixes the issues you hit:
- neo-bolide event list endpoint returns a JSON OBJECT with keys like {"success": true, "data": [...]},
  not a raw list. We now support both formats and extract the list from the "data" field.
- The per-event "csv" attachment field is commonly a *stringified Python list* with single-quotes
  (e.g. "['/csv/OR_GLM-L2-...csv']"). We now parse those robustly (json.loads OR ast.literal_eval),
  which is the main reason prior runs produced parse_ok=0 and no peak energies.
- Robust epoch parsing: event timestamps are often epoch milliseconds. We infer the correct unit
  to avoid 1970-era datetimes.
- NEXRAD loaders are normalized to a consistent schema and provide stable fallback behavior.

Typical usage
-------------
# 1) Events within 400 km of nearest NEXRAD (no curve downloads)
python glm_bolide_nexrad_proximity.py --max-km 400

# 2) Add curve metrics only for within-range events (recommended default workflow)
python glm_bolide_nexrad_proximity.py --max-km 400 --add-curve-metrics --curve-metrics-scope within

# 3) Limit to a date range (UTC) to keep downloads small
python glm_bolide_nexrad_proximity.py --max-km 400 --start 2025-09-01 --end 2025-09-08 --add-curve-metrics --curve-metrics-scope within

# 4) Compute curve metrics for all events (heavy)
python glm_bolide_nexrad_proximity.py --add-curve-metrics --curve-metrics-scope all --max-workers 12 --rps 2

Notes on speed / rate limiting
------------------------------
The per-event curve CSVs are fetched from the neo-bolide service. These endpoints can throttle
aggressive clients (HTTP 429). The script provides:
- --max-workers (parallelism)
- --rps (global request rate limit)
- Disk caching (--cache-dir) so you rarely need to re-download
Set --rps 0 to disable throttling, but be aware you may trigger upstream 429s, which can be slower overall.
"""

from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import math
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

# -----------------------------
# Defaults / endpoints
# -----------------------------

UA = "glm-bolide-nexrad-proximity/9.0 (contact: add-your-email@example.com)"
NEO_BOLIDE_BASE = "https://neo-bolide.ndc.nasa.gov"

DEFAULT_EVENTLIST_URL = f"{NEO_BOLIDE_BASE}/service/event/public"
DEFAULT_EVENTDETAIL_PREFIX = f"{NEO_BOLIDE_BASE}/service/event/"  # + {event_id}

# NEXRAD station sources
NCEI_NEXRAD_STATIONS_URL = "https://www.ncei.noaa.gov/access/homr/file/nexrad-stations.txt"

# ESRI feature layer used previously (commonly reliable). Keep as default because it returns clean lat/lon.
ARCGIS_NEXRAD_QUERY_URL = (
    "https://services9.arcgis.com/RHVPKKiFTONKtxq3/arcgis/rest/services/"
    "NEXRAD_Radar_Locations/FeatureServer/0/query"
)

EARTH_RADIUS_KM = 6371.0088  # spherical approximation


# -----------------------------
# Logging helpers
# -----------------------------

def log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)

def warn(msg: str) -> None:
    print(f"[WARN] {msg}", file=sys.stderr, flush=True)

def die(msg: str, code: int = 2) -> int:
    print(f"[ERROR] {msg}", file=sys.stderr, flush=True)
    return code


# -----------------------------
# HTTP + retries + thread-local sessions
# -----------------------------

_thread_local = threading.local()

def build_retrying_session(user_agent: str = UA) -> requests.Session:
    s = requests.Session()
    s.headers.update(
        {
            "User-Agent": user_agent,
            # IMPORTANT: avoid Brotli ("br") to prevent JSON decode failures if brotli isn't installed.
            "Accept-Encoding": "gzip, deflate",
        }
    )

    retry = Retry(
        total=6,
        connect=6,
        read=6,
        status=6,
        backoff_factor=0.6,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=frozenset(["GET", "HEAD"]),
        raise_on_status=False,
    )
    adapter = HTTPAdapter(max_retries=retry, pool_connections=32, pool_maxsize=32)
    s.mount("https://", adapter)
    s.mount("http://", adapter)
    return s

def get_thread_session() -> requests.Session:
    sess = getattr(_thread_local, "sess", None)
    if sess is None:
        sess = build_retrying_session()
        _thread_local.sess = sess
    return sess


# -----------------------------
# Simple global rate limiter
# -----------------------------

_rate_limiter = None

class RateLimiter:
    def __init__(self, requests_per_second: float):
        self._lock = threading.Lock()
        self._min_interval = 1.0 / max(float(requests_per_second), 1e-9)
        self._next_time = 0.0

    def wait(self) -> None:
        with self._lock:
            now = time.time()
            if now < self._next_time:
                time.sleep(self._next_time - now)
            now2 = time.time()
            self._next_time = max(self._next_time, now2) + self._min_interval

def configure_rate_limiter(rps: float) -> None:
    global _rate_limiter
    if rps is None or float(rps) <= 0:
        _rate_limiter = None
    else:
        _rate_limiter = RateLimiter(float(rps))


# -----------------------------
# Caching helpers
# -----------------------------

def sha16(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:16]

def cached_get_bytes(session: requests.Session, url: str, cache_path: Path, *, refresh: bool, timeout_s: int) -> bytes:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if cache_path.exists() and not refresh:
        return cache_path.read_bytes()

    if _rate_limiter is not None:
        _rate_limiter.wait()

    r = session.get(url, timeout=timeout_s)
    r.raise_for_status()
    cache_path.write_bytes(r.content)
    return r.content

def cached_get_json(session: requests.Session, url: str, cache_path: Path, *, refresh: bool, timeout_s: int) -> Any:
    raw = cached_get_bytes(session, url, cache_path, refresh=refresh, timeout_s=timeout_s)
    try:
        return json.loads(raw.decode("utf-8", errors="replace"))
    except Exception:
        # Surface a useful error snippet (helps diagnose HTML errors, WAF pages, etc.)
        snippet = raw[:500].decode("utf-8", errors="replace")
        raise RuntimeError(f"Failed to JSON-decode {url}. First 500 bytes:\n{snippet}")

def looks_like_html(raw: Union[str, bytes]) -> bool:
    if isinstance(raw, bytes):
        s = raw.lstrip()[:256].decode("utf-8", errors="replace").lower()
    else:
        s = str(raw).lstrip()[:256].lower()
    return s.startswith("<!doctype html") or s.startswith("<html") or "text/html" in s


# -----------------------------
# Datetime parsing (robust)
# -----------------------------

def parse_numeric_time_to_ms(x: float) -> Optional[int]:
    """
    Convert a numeric timestamp to epoch milliseconds by magnitude inference.
    Typical magnitudes:
      seconds ~ 1e9
      ms      ~ 1e12
      us      ~ 1e15
      ns      ~ 1e18
    """
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return None
    ax = abs(float(x))
    if ax >= 1e17:  # ns
        return int(round(float(x) / 1e6))
    if ax >= 1e14:  # us
        return int(round(float(x) / 1e3))
    if ax >= 1e11:  # ms
        return int(round(float(x)))
    # seconds (or small)
    return int(round(float(x) * 1000.0))

def epoch_ms_to_utc(ms: int) -> datetime:
    return datetime.fromtimestamp(ms / 1000.0, tz=timezone.utc)

def parse_any_datetime_utc(v: Any) -> Optional[datetime]:
    """
    Parse event 'datetime' values that may be:
      - epoch seconds/ms/us/ns (numeric)
      - ISO8601 strings
      - date strings
    """
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return None

    # Numeric epoch
    if isinstance(v, (int, float, np.integer, np.floating)):
        ms = parse_numeric_time_to_ms(float(v))
        if ms is None:
            return None
        return epoch_ms_to_utc(ms)

    s = str(v).strip()
    if not s:
        return None

    # numeric string?
    try:
        fx = float(s)
        ms = parse_numeric_time_to_ms(fx)
        if ms is not None:
            return epoch_ms_to_utc(ms)
    except Exception:
        pass

    # ISO parse
    try:
        ts = pd.to_datetime(s, utc=True, errors="coerce")
        if pd.isna(ts):
            return None
        return ts.to_pydatetime()
    except Exception:
        return None

def parse_utc_user_dt(s: Optional[str], *, is_end: bool = False) -> Optional[datetime]:
    """
    Parse --start/--end (YYYY-MM-DD or ISO). Treat as UTC.
    For --end given as a DATE (no time), interpret as inclusive end-of-day 23:59:59.999.
    """
    if not s:
        return None
    s = s.strip()
    if not s:
        return None

    # YYYY-MM-DD
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", s):
        y, m, d = map(int, s.split("-"))
        if is_end:
            return datetime(y, m, d, 23, 59, 59, 999000, tzinfo=timezone.utc)
        return datetime(y, m, d, 0, 0, 0, 0, tzinfo=timezone.utc)

    ts = pd.to_datetime(s, utc=True, errors="coerce")
    if pd.isna(ts):
        raise ValueError(f"Could not parse datetime: {s}")
    return ts.to_pydatetime()


# -----------------------------
# Geo utils
# -----------------------------

def wrap_lon_180(x: Union[float, pd.Series]) -> Union[float, pd.Series]:
    if isinstance(x, pd.Series):
        v = pd.to_numeric(x, errors="coerce")
        return ((v + 180.0) % 360.0) - 180.0
    return ((float(x) + 180.0) % 360.0) - 180.0

def haversine_km_matrix(lat1: np.ndarray, lon1: np.ndarray, lat2: np.ndarray, lon2: np.ndarray) -> np.ndarray:
    lat1r = np.radians(lat1).reshape(-1, 1)
    lon1r = np.radians(lon1).reshape(-1, 1)
    lat2r = np.radians(lat2).reshape(1, -1)
    lon2r = np.radians(lon2).reshape(1, -1)

    dlat = lat2r - lat1r
    dlon = lon2r - lon1r

    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1r) * np.cos(lat2r) * np.sin(dlon / 2.0) ** 2
    c = 2.0 * np.arctan2(np.sqrt(a), np.sqrt(1.0 - a))
    return EARTH_RADIUS_KM * c


# -----------------------------
# NEXRAD station loading
# -----------------------------

def load_nexrad_from_arcgis(session: requests.Session, *, timeout_s: int = 60) -> pd.DataFrame:
    """
    Query the ArcGIS feature layer and return station_id, station_name, lat, lon.
    """
    params = {
        "where": "1=1",
        "outFields": "*",
        "returnGeometry": "true",
        "f": "json",
    }
    if _rate_limiter is not None:
        _rate_limiter.wait()

    r = session.get(ARCGIS_NEXRAD_QUERY_URL, params=params, timeout=timeout_s)
    r.raise_for_status()
    data = r.json()

    feats = data.get("features", [])
    rows: List[Dict[str, Any]] = []
    for f in feats:
        attrs = f.get("attributes", {}) or {}
        geom = f.get("geometry", {}) or {}

        sid = attrs.get("ICAO") or attrs.get("SITE_ID") or attrs.get("ID") or attrs.get("Name") or attrs.get("NAME")
        name = attrs.get("SITE_NAME") or attrs.get("NAME") or attrs.get("Name") or sid

        # geometry may be x/y
        lon = geom.get("x", None)
        lat = geom.get("y", None)

        if lat is None or lon is None:
            # sometimes attrs contain lat/lon
            lat = attrs.get("LAT") or attrs.get("LATITUDE") or attrs.get("Lat")
            lon = attrs.get("LON") or attrs.get("LONGITUDE") or attrs.get("Lon") or attrs.get("LONG")

        try:
            latf = float(lat)
            lonf = float(lon)
        except Exception:
            continue

        if not sid:
            continue

        rows.append(
            {
                "station_id": str(sid).strip().upper(),
                "station_name": str(name).strip() if name is not None else str(sid).strip().upper(),
                "station_lat": latf,
                "station_lon": wrap_lon_180(lonf),
                "station_source": "arcgis",
            }
        )

    df = pd.DataFrame(rows).dropna(subset=["station_id", "station_lat", "station_lon"]).reset_index(drop=True)
    df = df.drop_duplicates(subset=["station_id"]).reset_index(drop=True)
    return df

def load_nexrad_from_ncei_txt(session: requests.Session, *, url: str = NCEI_NEXRAD_STATIONS_URL, timeout_s: int = 60) -> pd.DataFrame:
    """
    Parse the NOAA/NCEI nexrad-stations.txt file.

    The file is not strictly fixed-width and contains variable NAME fields. We parse with
    a right-tail approach for the numeric fields.
    """
    cache_path = Path(".") / ".cache_nexrad" / f"ncei_nexrad_{sha16(url)}.txt"
    raw = cached_get_bytes(session, url, cache_path, refresh=False, timeout_s=timeout_s)
    text = raw.decode("utf-8", errors="replace")

    rows: List[Dict[str, Any]] = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("NCDCID") or set(line) <= set("- "):
            continue

        toks = line.split()
        if len(toks) < 8:
            continue

        ncdcid, icao, wban = toks[0], toks[1], toks[2]
        stntype = toks[-1].upper()

        if stntype != "NEXRAD":
            continue

        try:
            lat = float(toks[-5])
            lon = float(toks[-4])
        except Exception:
            continue

        # Try to reconstruct station name from the middle; it includes COUNTRY and may include state/county.
        middle = toks[3:-5]
        # Heuristic: strip a trailing 2-letter state token if present
        station_state = None
        if middle and re.fullmatch(r"[A-Z]{2}", middle[-1]):
            station_state = middle[-1]
            middle = middle[:-1]
        station_name = " ".join(middle).strip() or icao

        rows.append(
            {
                "station_id": str(icao).strip().upper(),
                "station_name": station_name,
                "station_lat": float(lat),
                "station_lon": wrap_lon_180(float(lon)),
                "station_state": station_state,
                "station_source": "ncei_txt",
            }
        )

    df = pd.DataFrame(rows).dropna(subset=["station_id", "station_lat", "station_lon"]).reset_index(drop=True)
    df = df.drop_duplicates(subset=["station_id"]).reset_index(drop=True)
    return df

def load_nexrad_stations(session: requests.Session, source: str, *, timeout_s: int = 60) -> pd.DataFrame:
    """
    Load NEXRAD station metadata.

    source:
      - arcgis   (default; clean JSON geometry)
      - ncei_txt (fallback option)
    """
    src = (source or "arcgis").strip().lower()
    if src not in {"arcgis", "ncei_txt"}:
        raise ValueError(f"Unknown --nexrad-source: {source}")

    if src == "arcgis":
        try:
            df = load_nexrad_from_arcgis(session, timeout_s=timeout_s)
            if not df.empty:
                return df
        except Exception as e:
            warn(f"ArcGIS NEXRAD load failed ({e}); falling back to NCEI text file.")
        df2 = load_nexrad_from_ncei_txt(session, timeout_s=timeout_s)
        if df2.empty:
            raise RuntimeError("Loaded 0 NEXRAD stations from both ArcGIS and NCEI.")
        return df2

    # ncei_txt primary
    try:
        df = load_nexrad_from_ncei_txt(session, timeout_s=timeout_s)
        if not df.empty:
            return df
    except Exception as e:
        warn(f"NCEI NEXRAD load failed ({e}); falling back to ArcGIS.")
    df2 = load_nexrad_from_arcgis(session, timeout_s=timeout_s)
    if df2.empty:
        raise RuntimeError("Loaded 0 NEXRAD stations from both NCEI and ArcGIS.")
    return df2


# -----------------------------
# neo-bolide event list loading
# -----------------------------

def extract_event_list(payload: Any) -> List[Dict[str, Any]]:
    """
    neo-bolide event list endpoint currently returns something like:
      {"success": true, "data": [ ...events... ]}

    Some older/alternate endpoints may return a raw list of events.
    This function accepts either and returns a list[dict].
    """
    if isinstance(payload, list):
        return [x for x in payload if isinstance(x, dict)]
    if isinstance(payload, dict):
        # Most common structure: {"success": true, "data": [...]}
        for k in ("data", "events", "result", "rows"):
            v = payload.get(k)
            if isinstance(v, list):
                return [x for x in v if isinstance(x, dict)]
        # Sometimes nested: {"data": {"data": [...]}}
        v = payload.get("data")
        if isinstance(v, dict):
            for k in ("data", "events", "rows"):
                vv = v.get(k)
                if isinstance(vv, list):
                    return [x for x in vv if isinstance(x, dict)]
    raise RuntimeError(f"Event list endpoint returned unexpected JSON type/shape: {type(payload)}")

def fetch_eventlist(
    session: requests.Session,
    eventlist_url: str,
    *,
    cache_dir: Path,
    refresh: bool = False,
    timeout_s: int = 120,
) -> List[Dict[str, Any]]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"eventlist_{sha16(eventlist_url)}.json"

    payload = cached_get_json(session, eventlist_url, cache_path, refresh=refresh, timeout_s=timeout_s)

    # If the cache accidentally captured HTML, refetch once.
    if looks_like_html(json.dumps(payload)[:512]):
        warn("Cached event list looks like HTML; refetching.")
        payload = cached_get_json(session, eventlist_url, cache_path, refresh=True, timeout_s=timeout_s)

    return extract_event_list(payload)


def normalize_event_dataframe(events: List[Dict[str, Any]]) -> pd.DataFrame:
    df = pd.DataFrame(events).copy()

    # Normalize lat/lon
    if "latitude" in df.columns:
        df["latitude"] = pd.to_numeric(df["latitude"], errors="coerce")
    if "longitude" in df.columns:
        df["longitude"] = wrap_lon_180(df["longitude"])

    # Datetime
    if "datetime" in df.columns:
        df["datetime_raw"] = df["datetime"]
        dt = [parse_any_datetime_utc(v) for v in df["datetime_raw"].tolist()]
        df["datetime_utc"] = pd.to_datetime(dt, utc=True, errors="coerce")
        # Keep a friendly ISO string too
        df["datetime"] = df["datetime_utc"].dt.strftime("%Y-%m-%d %H:%M:%S.%f%z")

    # Drop rows without geo
    df = df.dropna(subset=["latitude", "longitude"]).reset_index(drop=True)
    return df


# -----------------------------
# Nearest NEXRAD computation
# -----------------------------

def add_nearest_nexrad(df_events: pd.DataFrame, stations: pd.DataFrame) -> pd.DataFrame:
    if df_events.empty:
        return df_events.copy()

    if stations.empty:
        raise RuntimeError("NEXRAD station list is empty; cannot compute nearest station.")

    ev_lat = df_events["latitude"].to_numpy(dtype=float)
    ev_lon = df_events["longitude"].to_numpy(dtype=float)

    st_lat = stations["station_lat"].to_numpy(dtype=float)
    st_lon = stations["station_lon"].to_numpy(dtype=float)

    dist = haversine_km_matrix(ev_lat, ev_lon, st_lat, st_lon)  # (N,M)
    idx = np.argmin(dist, axis=1)
    dmin = dist[np.arange(dist.shape[0]), idx]

    out = df_events.copy()
    out["nearest_station_id"] = stations["station_id"].to_numpy()[idx]
    out["nearest_station_name"] = stations["station_name"].to_numpy()[idx]
    out["nearest_station_lat"] = stations["station_lat"].to_numpy()[idx]
    out["nearest_station_lon"] = stations["station_lon"].to_numpy()[idx]
    out["nearest_station_distance_km"] = dmin
    return out


# -----------------------------
# Robust parsing of neo-bolide attachment fields
# -----------------------------

def iter_attachment_paths(value: Any) -> List[str]:
    """
    Robustly interpret neo-bolide attachment fields (commonly 'csv').

    Handles:
      - None/NaN
      - list/tuple/set of strings
      - dicts with href/url/path/csv/link fields
      - string paths like "/csv/....csv"
      - stringified lists like "['/csv/...']" or '["/csv/..."]'
    """
    out: List[str] = []

    def _walk(v: Any) -> None:
        if v is None:
            return
        if isinstance(v, float) and math.isnan(v):
            return

        if isinstance(v, (list, tuple, set)):
            for x in v:
                _walk(x)
            return

        if isinstance(v, dict):
            for k in ("href", "url", "path", "csv", "link", "value"):
                if k in v:
                    _walk(v[k])
            return

        if isinstance(v, str):
            s = v.strip()
            if not s:
                return

            # Try stringified list/dict
            if (s.startswith("[") and s.endswith("]")) or (s.startswith("{") and s.endswith("}")):
                obj = None
                try:
                    obj = json.loads(s)
                except Exception:
                    try:
                        obj = ast.literal_eval(s)
                    except Exception:
                        obj = None
                if obj is not None:
                    _walk(obj)
                    return

            out.append(s)
            return

        # Fallback
        out.append(str(v))

    _walk(value)

    # normalize / de-dup preserve order
    cleaned: List[str] = []
    seen = set()
    for p in out:
        p = str(p).strip()
        if not p:
            continue
        if p in seen:
            continue
        seen.add(p)
        cleaned.append(p)
    return cleaned


def candidate_curve_urls(event_id: str, rel_or_url: str) -> List[str]:
    """
    For a given csv attachment reference, produce plausible URLs.
    neo-bolide has historically used:
      /csv/<filename>
      /csv/<eventid>_<filename>

    We try both when we have an event_id.
    """
    s = str(rel_or_url).strip()
    if not s:
        return []

    # Absolute
    if s.startswith("http://") or s.startswith("https://"):
        return [s]

    # Relative path
    rel = s if s.startswith("/") else "/" + s
    base_url = f"{NEO_BOLIDE_BASE}{rel}"

    # event_id-prefixed variant
    if event_id and "/csv/" in rel and not rel.split("/csv/", 1)[1].startswith(str(event_id) + "_"):
        pref = rel.replace("/csv/", f"/csv/{event_id}_", 1)
        return [base_url, f"{NEO_BOLIDE_BASE}{pref}"]

    return [base_url]


# -----------------------------
# Curve CSV download + metrics
# -----------------------------

def cache_path_for_curve(url: str, cache_dir: Path) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    fname = url.split("/")[-1]
    fname = re.sub(r"[^A-Za-z0-9._-]+", "_", fname)
    return cache_dir / f"{fname}.{sha16(url)}.csv"

def fetch_curve_csv(session: requests.Session, url: str, cache_dir: Path, *, refresh: bool, timeout_s: int) -> str:
    path = cache_path_for_curve(url, cache_dir)

    if path.exists() and not refresh:
        raw = path.read_bytes()
        if not looks_like_html(raw):
            return raw.decode("utf-8", errors="replace")
        # cached HTML error page
        refresh = True

    raw = cached_get_bytes(session, url, path, refresh=refresh, timeout_s=timeout_s)
    if looks_like_html(raw):
        raise RuntimeError(f"Curve fetch returned HTML (likely an error page) for {url}")
    return raw.decode("utf-8", errors="replace")

def parse_curve_time_to_utc(v: Any) -> Optional[datetime]:
    if v is None:
        return None
    s = str(v).strip()
    if not s:
        return None
    # numeric?
    try:
        fx = float(s)
        ms = parse_numeric_time_to_ms(fx)
        if ms is not None:
            return epoch_ms_to_utc(ms)
    except Exception:
        pass
    # ISO
    try:
        ts = pd.to_datetime(s, utc=True, errors="coerce")
        if pd.isna(ts):
            return None
        return ts.to_pydatetime()
    except Exception:
        return None

def summarize_curve_csv_text(csv_text: str) -> Dict[str, Any]:
    """
    Parse a neo-bolide curve CSV and compute key metrics.

    IMPORTANT: neo-bolide /csv/*.csv files often begin with one or more metadata
    lines starting with '#', e.g. '#Platform:,G18'. If we feed those lines
    directly into csv.DictReader, it will treat '#Platform:' as the header row,
    and we will fail to find 'energy'/'time' columns. This function therefore:

      1) strips empty lines and leading BOMs
      2) skips comment/metadata lines that start with '#'
      3) tries to locate the *real* header row (containing 'energy' and typically 'time')
      4) computes metrics from the remaining rows

    Returns a dict that always includes:
      - curve_parse_ok (bool)
      - curve_parse_error (str|None)
    """
    out_fail: Dict[str, Any] = {"curve_parse_ok": False, "curve_parse_error": None}

    if not csv_text:
        out_fail["curve_parse_error"] = "empty_csv"
        return out_fail

    raw_lines = [ln.lstrip("\ufeff") for ln in csv_text.splitlines()]
    raw_lines = [ln for ln in raw_lines if ln.strip()]

    if not raw_lines:
        out_fail["curve_parse_error"] = "no_nonempty_lines"
        return out_fail

    header_idx: Optional[int] = None
    fallback_energy_idx: Optional[int] = None
    for i, ln in enumerate(raw_lines):
        s = ln.strip()
        if not s or s.startswith("#"):
            continue
        low = s.lower()
        if "," not in s and "\t" not in s:
            continue
        if "energy" in low and "time" in low:
            header_idx = i
            break
        if fallback_energy_idx is None and "energy" in low:
            fallback_energy_idx = i

    if header_idx is None:
        header_idx = fallback_energy_idx

    if header_idx is None:
        header_idx = next(
            (i for i, ln in enumerate(raw_lines) if ln.strip() and not ln.strip().startswith("#") and ("," in ln or "\t" in ln)),
            None,
        )

    if header_idx is None:
        out_fail["curve_parse_error"] = "no_header_candidate"
        return out_fail

    data_lines = [ln for ln in raw_lines[header_idx:] if ln.strip() and not ln.lstrip().startswith("#")]
    if not data_lines:
        out_fail["curve_parse_error"] = "no_data_after_header"
        return out_fail

    header_line = data_lines[0]
    delimiter = "\t" if ("\t" in header_line and "," not in header_line) else ","

    reader = csv.DictReader(data_lines, delimiter=delimiter)
    if reader.fieldnames is None:
        out_fail["curve_parse_error"] = "dictreader_no_fieldnames"
        return out_fail

    cols = [c.strip() for c in reader.fieldnames if c is not None]

    time_col = None
    energy_col = None
    for c in cols:
        cl = c.lower()
        if time_col is None and "time" in cl:
            time_col = c
        if energy_col is None and "energy" in cl:
            energy_col = c

    if energy_col is None:
        out_fail["curve_parse_error"] = f"no_energy_col_in_header: {cols}"
        return out_fail

    lat_col = next((c for c in cols if "lat" in c.lower()), None)
    lon_col = next((c for c in cols if ("lon" in c.lower() or "lng" in c.lower())), None)

    t_raw: List[Any] = []
    e_raw: List[float] = []
    lat_raw: List[Optional[float]] = []
    lon_raw: List[Optional[float]] = []

    for row in reader:
        try:
            e = float(row.get(energy_col, "nan"))
        except Exception:
            e = float("nan")
        e_raw.append(e)

        t_raw.append(row.get(time_col) if time_col else None)

        if lat_col:
            try:
                lat_raw.append(float(row.get(lat_col, "nan")))
            except Exception:
                lat_raw.append(None)
        if lon_col:
            try:
                lon_raw.append(float(row.get(lon_col, "nan")))
            except Exception:
                lon_raw.append(None)

    if not e_raw:
        out_fail["curve_parse_error"] = "no_rows_parsed"
        return out_fail

    e_arr = np.array(e_raw, dtype=float)
    finite = e_arr[np.isfinite(e_arr)]
    if finite.size == 0:
        out_fail["curve_parse_error"] = "all_energy_nan"
        return out_fail

    imax = int(np.nanargmax(e_arr))
    peak_e = float(e_arr[imax]) if np.isfinite(e_arr[imax]) else float("nan")

    t_utc: List[Optional[datetime]] = []
    peak_time: Optional[datetime] = None
    if time_col:
        for tv in t_raw:
            t_utc.append(parse_curve_time_to_utc(tv))
        if 0 <= imax < len(t_utc):
            peak_time = t_utc[imax]

    out: Dict[str, Any] = {
        "curve_parse_ok": True,
        "curve_parse_error": None,
        "curve_rows": int(len(e_arr)),
        "curve_time_col": time_col,
        "curve_energy_col": energy_col,
        "curve_lat_col": lat_col,
        "curve_lon_col": lon_col,
        "curve_energy_peak_j": peak_e,
        "curve_energy_sum_j": float(np.nansum(e_arr)),
        "curve_energy_mean_j": float(np.nanmean(e_arr)),
        "curve_energy_median_j": float(np.nanmedian(e_arr)),
        "curve_energy_p95_j": float(np.nanpercentile(finite, 95)) if finite.size else np.nan,
        "curve_time_peak_utc": peak_time,
    }

    if time_col and t_utc:
        t_valid = [t for t in t_utc if t is not None]
        if t_valid:
            t0 = min(t_valid)
            t1 = max(t_valid)
            out["curve_time_start_utc"] = t0
            out["curve_time_end_utc"] = t1
            out["curve_duration_s"] = (t1 - t0).total_seconds()
        else:
            out["curve_time_start_utc"] = None
            out["curve_time_end_utc"] = None
            out["curve_duration_s"] = np.nan
    else:
        out["curve_time_start_utc"] = None
        out["curve_time_end_utc"] = None
        out["curve_duration_s"] = np.nan

    if lat_col and lat_raw and imax < len(lat_raw):
        out["curve_lat_at_peak"] = lat_raw[imax]
    else:
        out["curve_lat_at_peak"] = None

    if lon_col and lon_raw and imax < len(lon_raw):
        out["curve_lon_at_peak"] = lon_raw[imax]
    else:
        out["curve_lon_at_peak"] = None

    return out

def compute_curve_metrics_for_event(
    session: requests.Session,
    event_row: pd.Series,
    *,
    cache_dir: Path,
    refresh: bool,
    timeout_s: int,
    csv_field: str = "csv",
) -> Dict[str, Any]:
    """
    For one event, fetch all candidate curve URLs and select the one with the largest peak energy.

    Returns:
      - peak_glm_energy_j
      - peak_glm_energy_time_utc
      - peak_glm_energy_src
      - curve_parse_ok
      - curve_urls_tried
      - curve_errors (list of {url, error})
    """
    event_id = str(event_row.get("_id") or event_row.get("id") or "").strip()
    refs = iter_attachment_paths(event_row.get(csv_field))
    errors: List[Dict[str, str]] = []
    urls_tried = 0

    if not refs:
        return {
            "peak_glm_energy_j": np.nan,
            "peak_glm_energy_time_utc": None,
            "peak_glm_energy_src": None,
            "curve_parse_ok": False,
            "curve_urls_tried": 0,
            "curve_errors": [{"url": "", "error": "no_csv_refs"}],
        }

    best: Optional[Dict[str, Any]] = None
    best_src: Optional[str] = None

    for ref in refs:
        for url in candidate_curve_urls(event_id, ref):
            urls_tried += 1
            try:
                txt = fetch_curve_csv(session, url, cache_dir, refresh=refresh, timeout_s=timeout_s)
                metrics = summarize_curve_csv_text(txt)

                if not metrics.get("curve_parse_ok", False):
                    err = str(metrics.get("curve_parse_error") or "parse_failed")
                    errors.append({"url": url, "error": err})
                    continue

                peak = float(metrics.get("curve_energy_peak_j", float("nan")))
                if not math.isfinite(peak):
                    errors.append({"url": url, "error": "non_finite_peak"})
                    continue

                if best is None or peak > float(best.get("curve_energy_peak_j", float("nan"))):
                    best = metrics
                    best_src = url
            except Exception as e:
                errors.append({"url": url, "error": f"{type(e).__name__}: {e}"})
                continue

    if best is None:
        return {
            "peak_glm_energy_j": np.nan,
            "peak_glm_energy_time_utc": None,
            "peak_glm_energy_src": None,
            "curve_parse_ok": False,
            "curve_urls_tried": urls_tried,
            "curve_errors": errors[:50],
        }

    out = dict(best)
    out["peak_glm_energy_j"] = out.get("curve_energy_peak_j", np.nan)
    out["peak_glm_energy_time_utc"] = out.get("curve_time_peak_utc", None)
    out["peak_glm_energy_src"] = best_src
    out["curve_parse_ok"] = True
    out["curve_urls_tried"] = urls_tried
    out["curve_errors"] = errors[:50]
    return out

def add_curve_metrics(
    df_events: pd.DataFrame,
    *,
    cache_dir: Path,
    max_workers: int,
    rps: float,
    refresh: bool,
    timeout_s: int,
    csv_field: str = "csv",
) -> Tuple[pd.DataFrame, Dict[str, int]]:
    if df_events.empty:
        return df_events.copy(), {"rows": 0, "parse_ok": 0}

    configure_rate_limiter(rps)

    out = df_events.copy()
    results: List[Optional[Dict[str, Any]]] = [None] * len(out)

    rows = [row for _, row in out.iterrows()]

    def _task(row: pd.Series) -> Dict[str, Any]:
        sess = get_thread_session()
        return compute_curve_metrics_for_event(
            sess,
            row,
            cache_dir=cache_dir,
            refresh=refresh,
            timeout_s=timeout_s,
            csv_field=csv_field,
        )

    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = {ex.submit(_task, row): i for i, row in enumerate(rows)}
        for fut in as_completed(futs):
            i = futs[fut]
            try:
                results[i] = fut.result()
            except Exception as e:
                results[i] = {"curve_parse_ok": False, "peak_glm_energy_j": np.nan, "peak_glm_energy_time_utc": None, "peak_glm_energy_src": None}

    # Determine keys
    keys: List[str] = []
    for d in results:
        if not d:
            continue
        for k in d.keys():
            if k not in keys:
                keys.append(k)

    for k in keys:
        out[k] = [d.get(k) if d else np.nan for d in results]

    # Normalize peak time to ISO string for CSV friendliness
    if "peak_glm_energy_time_utc" in out.columns:
        out["peak_glm_energy_time_utc"] = pd.to_datetime(out["peak_glm_energy_time_utc"], utc=True, errors="coerce")
        out["peak_glm_energy_time"] = out["peak_glm_energy_time_utc"].dt.strftime("%Y-%m-%d %H:%M:%S.%f%z")
    else:
        out["peak_glm_energy_time"] = np.nan

    parse_ok = int(pd.Series(out.get("curve_parse_ok", False)).fillna(False).astype(bool).sum())
    diag = {"rows": len(out), "parse_ok": parse_ok}
    return out, diag


# -----------------------------
# Output hygiene: stringify nested objects
# -----------------------------

def safe_json_dumps(obj: Any) -> str:
    try:
        return json.dumps(obj, ensure_ascii=False)
    except Exception:
        return str(obj)

def stringify_object_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in out.columns:
        if out[col].dtype == "object":
            # If any dict/list present, convert values to JSON strings for stable CSV output
            sample = out[col].dropna().head(50).tolist()
            if any(isinstance(v, (dict, list)) for v in sample):
                out[col] = out[col].map(lambda v: safe_json_dumps(v) if isinstance(v, (dict, list)) else v)
    return out


# -----------------------------
# Main
# -----------------------------

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-km", type=float, default=400.0, help="Range threshold in km (default: 400).")

    ap.add_argument("--start", default=None, help="UTC start date/time (YYYY-MM-DD or ISO).")
    ap.add_argument("--end", default=None, help="UTC end date/time (YYYY-MM-DD or ISO).")

    ap.add_argument("--eventlist-url", default=DEFAULT_EVENTLIST_URL, help="neo-bolide event list endpoint URL.")
    ap.add_argument("--cache-dir", default=".cache_neo_bolide", help="Cache directory (event list + curve CSVs).")
    ap.add_argument("--refresh-cache", action="store_true", help="Refetch event list + curve CSVs even if cached.")

    ap.add_argument("--nexrad-source", choices=["arcgis", "ncei_txt"], default="arcgis", help="NEXRAD station list source.")
    ap.add_argument("--timeout-s", type=int, default=60, help="Per-request timeout seconds.")

    ap.add_argument("--out-all", default="glm_catalog_with_nearest_nexrad.csv", help="Output CSV for full catalog.")
    ap.add_argument("--out-within", default="glm_catalog_within_range.csv", help="Output CSV for within-range subset.")

    ap.add_argument("--write-parquet", action="store_true", help="Also write Parquet (better typing).")

    ap.add_argument("--max-events", type=int, default=0, help="Debug: cap number of events after filtering (0 = no cap).")

    # Curve metrics
    ap.add_argument("--add-curve-metrics", action="store_true", help="Fetch per-event curve CSVs and compute curve/peak metrics.")
    ap.add_argument("--curve-metrics-scope", choices=["within", "all"], default="within", help="Compute curve metrics for 'within' only (default) or 'all'.")
    ap.add_argument("--max-workers", type=int, default=8, help="Concurrency for curve downloads/parsing.")
    ap.add_argument("--rps", type=float, default=2.0, help="Global requests/sec cap for curve downloads (0 disables).")

    args = ap.parse_args()

    sess = build_retrying_session()

    cache_root = Path(args.cache_dir)
    event_cache = cache_root / "eventlist"
    curve_cache = cache_root / "curve_csv"

    # 1) NEXRAD
    log("[INFO] Loading NEXRAD station list...")
    stations = load_nexrad_stations(sess, args.nexrad_source, timeout_s=int(args.timeout_s))
    log(f"[INFO] Loaded {len(stations)} NEXRAD sites (source={stations.get('station_source', pd.Series(['?'])).iloc[0] if not stations.empty else args.nexrad_source}).")

    # 2) Event list
    log(f"[INFO] Using event list endpoint: {args.eventlist_url}")
    log("[INFO] Loading GLM bolide catalog (neo-bolide)...")
    events = fetch_eventlist(sess, args.eventlist_url, cache_dir=event_cache, refresh=bool(args.refresh_cache), timeout_s=max(60, int(args.timeout_s) * 2))
    df = normalize_event_dataframe(events)

    # Date filtering
    start_dt = parse_utc_user_dt(args.start, is_end=False) if args.start else None
    end_dt = parse_utc_user_dt(args.end, is_end=True) if args.end else None

    if "datetime_utc" in df.columns:
        dtmin = df["datetime_utc"].min()
        dtmax = df["datetime_utc"].max()
        log(f"[INFO] Catalog datetime range (UTC): {dtmin} .. {dtmax}")
        if start_dt or end_dt:
            before = len(df)
            if start_dt:
                df = df[df["datetime_utc"] >= pd.Timestamp(start_dt)]
            if end_dt:
                df = df[df["datetime_utc"] <= pd.Timestamp(end_dt)]
            df = df.reset_index(drop=True)
            log(f"[INFO] Date filtering: kept {len(df)}/{before} events.")
    else:
        if start_dt or end_dt:
            warn("Date filtering requested, but catalog has no datetime_utc column after normalization.")

    if args.max_events and int(args.max_events) > 0 and len(df) > int(args.max_events):
        df = df.head(int(args.max_events)).copy()
        log(f"[INFO] max-events applied: using first {len(df)} events.")

    log(f"[INFO] Loaded {len(df)} GLM bolide events with lat/lon (after filtering).")

    # 3) Nearest station
    log("[INFO] Computing nearest NEXRAD site and distances...")
    df = add_nearest_nexrad(df, stations)

    # 4) Within-range subset
    within = df[df["nearest_station_distance_km"] < float(args.max_km)].copy()

    # 5) Optional curve metrics
    if args.add_curve_metrics:
        if args.curve_metrics_scope == "all":
            log("[INFO] Computing curve metrics for ALL events (this can be heavy)...")
            df2, diag = add_curve_metrics(
                df,
                cache_dir=curve_cache,
                max_workers=int(args.max_workers),
                rps=float(args.rps),
                refresh=bool(args.refresh_cache),
                timeout_s=int(args.timeout_s),
            )
            log(f"[INFO] Curve metrics done. parse_ok={diag.get('parse_ok')}/{diag.get('rows')}.")
            df = df2
            within = df[df["nearest_station_distance_km"] < float(args.max_km)].copy()
        else:
            log(f"[INFO] Computing curve metrics for WITHIN events only (count={len(within)})...")
            within2, diag = add_curve_metrics(
                within,
                cache_dir=curve_cache,
                max_workers=int(args.max_workers),
                rps=float(args.rps),
                refresh=bool(args.refresh_cache),
                timeout_s=int(args.timeout_s),
            )
            log(f"[INFO] Curve metrics done (within). parse_ok={diag.get('parse_ok')}/{diag.get('rows')}.")
            # Merge back into df for the within indices
            for col in within2.columns:
                if col not in df.columns:
                    df[col] = np.nan
                df.loc[within2.index, col] = within2[col]
            within = within2

    # 6) Final output (stringify nested objects)
    df_out = stringify_object_columns(df)
    within_out = stringify_object_columns(within)

    out_all = Path(args.out_all)
    out_within = Path(args.out_within)

    df_out.to_csv(out_all, index=False)
    log(f"[INFO] Wrote full catalog: {out_all.resolve()}")

    within_out.to_csv(out_within, index=False)
    log(f"[INFO] Wrote within-range catalog ({len(within_out)} events): {out_within.resolve()}")

    if args.write_parquet:
        df.to_parquet(out_all.with_suffix(".parquet"), index=False)
        within.to_parquet(out_within.with_suffix(".parquet"), index=False)
        log("[INFO] Wrote Parquet outputs (for better typing).")

    # Helpful sanity check summary
    if args.add_curve_metrics:
        n_ok = int(pd.to_numeric(df.get("curve_parse_ok"), errors="coerce").fillna(False).astype(bool).sum()) if "curve_parse_ok" in df.columns else 0
        n_peak = int(pd.to_numeric(df.get("peak_glm_energy_j"), errors="coerce").notna().sum()) if "peak_glm_energy_j" in df.columns else 0
        log(f"[INFO] Summary: curve_parse_ok={n_ok}/{len(df)}, peak_glm_energy_j non-null={n_peak}/{len(df)}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
