"""
Data scrapers for environmental health data sources.
Handles API interactions with AirNow, OpenAQ, and EPA Water Quality Portal.
"""

import os
import asyncio
import aiohttp
import httpx
import requests
from typing import List, Dict, Any, Optional
from datetime import datetime, timedelta
from pathlib import Path
import json
from urllib.parse import urlencode, urlsplit
import csv
from io import StringIO
from datetime import datetime, timedelta, timezone
from typing import Dict, Any, List, Optional, Tuple
import math

from loguru import logger


DEFAULT_HEADERS = {
    "Accept": "application/json",
    # Many.gov endpoints 403 without a browser-y UA:
    "User-Agent": (
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/127.0.0.0 Safari/537.36"
    ),
}
REQUEST_TIMEOUT = 20  # seconds

# Minimal FIPS mapping for what we need now; expand if you like.
STATE_ABBR_TO_FIPS = {
    "AL": "US:01",
    "AK": "US:02",
    "AZ": "US:04",
    "AR": "US:05",
    "CA": "US:06",
    "CO": "US:08",
    "CT": "US:09",
    "DC": "US:11",
    "DE": "US:10",
    "FL": "US:12",
    "GA": "US:13",
    "HI": "US:15",
    "IA": "US:19",
    "ID": "US:16",
    "IL": "US:17",
    "IN": "US:18",
    "KS": "US:20",
    "KY": "US:21",
    "LA": "US:22",
    "MA": "US:25",
    "MD": "US:24",
    "ME": "US:23",
    "MI": "US:26",
    "MN": "US:27",
    "MO": "US:29",
    "MS": "US:28",
    "MT": "US:30",
    "NC": "US:37",
    "ND": "US:38",
    "NE": "US:31",
    "NH": "US:33",
    "NJ": "US:34",
    "NM": "US:35",
    "NV": "US:32",
    "NY": "US:36",
    "OH": "US:39",
    "OK": "US:40",
    "OR": "US:41",
    "PA": "US:42",
    "RI": "US:44",
    "SC": "US:45",
    "SD": "US:46",
    "TN": "US:47",
    "TX": "US:48",
    "UT": "US:49",
    "VA": "US:51",
    "VT": "US:50",
    "WA": "US:53",
    "WI": "US:55",
    "WV": "US:54",
    "WY": "US:56",
}

FIPS_TO_ABBR = {v: k for k, v in STATE_ABBR_TO_FIPS.items()}

US_STATE_FULL = {
    "AL":"Alabama","AK":"Alaska","AZ":"Arizona","AR":"Arkansas","CA":"California","CO":"Colorado",
    "CT":"Connecticut","DE":"Delaware","DC":"District of Columbia","FL":"Florida","GA":"Georgia",
    "HI":"Hawaii","ID":"Idaho","IL":"Illinois","IN":"Indiana","IA":"Iowa","KS":"Kansas","KY":"Kentucky",
    "LA":"Louisiana","ME":"Maine","MD":"Maryland","MA":"Massachusetts","MI":"Michigan","MN":"Minnesota",
    "MS":"Mississippi","MO":"Missouri","MT":"Montana","NE":"Nebraska","NV":"Nevada","NH":"New Hampshire",
    "NJ":"New Jersey","NM":"New Mexico","NY":"New York","NC":"North Carolina","ND":"North Dakota",
    "OH":"Ohio","OK":"Oklahoma","OR":"Oregon","PA":"Pennsylvania","RI":"Rhode Island","SC":"South Carolina",
    "SD":"South Dakota","TN":"Tennessee","TX":"Texas","UT":"Utah","VT":"Vermont","VA":"Virginia",
    "WA":"Washington","WV":"West Virginia","WI":"Wisconsin","WY":"Wyoming"
}

STATE_NAME_TO_FIPS = {
    "MARYLAND": "US:24",
    "CALIFORNIA": "US:06",
    "NEW YORK": "US:36",
    "WASHINGTON": "US:53",
    # extend as needed
}

# Lo-fi mapping for a few names we’re using; add more as needed.
STATE_NAME_TO_ABBR = {
    "CALIFORNIA": "CA",
    "MARYLAND": "MD",
    "NEW YORK": "NY",
    "DISTRICT OF COLUMBIA": "DC",
    "WASHINGTON DC": "DC",
    "WASHINGTON, DC": "DC",
}

BROWSER_UA = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/127.0.0.0 Safari/537.36"
)

BASE_HEADERS = {
    "User-Agent": BROWSER_UA,
    "Accept": "*/*",
    "Accept-Language": "en-US,en;q=0.9",
    "Connection": "keep-alive",
}

WQP_BASE = "https://www.waterqualitydata.us"

def _looks_like_pdf(content_type: str) -> bool:
    ct = (content_type or "").lower()
    return ("application/pdf" in ct) or ("octet-stream" in ct)

def _site_headers(url: str) -> dict:
    """Tweak headers to look like a browser for stricter hosts."""
    h = dict(DEFAULT_HEADERS)
    host = urlsplit(url).netloc.lower()
    if "stacks.cdc.gov" in host:
        # Pretend we navigated from the site root and we want a PDF download
        base = urlsplit(url)._replace(path="/", query="", fragment="")
        h.update({
            "Accept": "application/pdf,application/octet-stream;q=0.9,*/*;q=0.1",
            "Referer": base.geturl(),
        })
    elif "epa.gov" in host:
        h.update({
            "Accept": "application/pdf,application/octet-stream;q=0.9,*/*;q=0.1",
            "Pragma": "no-cache",
            "Cache-Control": "no-cache",
        })
    elif "ordspub.epa.gov" in host or "cfpub.epa.gov" in host:
        h.update({
            "Accept": "application/pdf,application/octet-stream;q=0.9,*/*;q=0.1",
            "Referer": "https://ordspub.epa.gov/",
        })
    return h

def to_wqp_statecode(state_code_or_name: str) -> str:
    s = (state_code_or_name or "").strip()
    if s.upper().startswith("US:"):
        return s  # already in FIPS format
    if len(s) == 2:
        return STATE_ABBR_TO_FIPS.get(s.upper(), s)
    return STATE_NAME_TO_FIPS.get(s.upper(), s)


class AirNowScraper:
    """Scraper for AirNow API - US air quality data."""
    
    BASE_URL = "https://www.airnowapi.org/aq"
    
    def __init__(self, api_key: str):
        self.api_key = api_key
        if not api_key:
            logger.warning("AirNow API key not provided - scraper disabled")
    
    async def get_current_conditions(self, lat: str, lon: str):
        url = "https://www.airnowapi.org/aq/observation/latLong/current/"
        params = {
            "format": "application/json",
            "latitude": lat,
            "longitude": lon,
            "distance": "25",  # miles
            "API_KEY": self.api_key,
        }

        attempts = 3
        backoff = 1.5  # exponential backoff base
        timeout = aiohttp.ClientTimeout(total=REQUEST_TIMEOUT)

        last_exc = None
        async with aiohttp.ClientSession(timeout=timeout, headers=DEFAULT_HEADERS) as s:
            for i in range(1, attempts + 1):
                try:
                    async with s.get(url, params=params) as r:
                        if r.status == 200:
                            raw = await r.json()
                            return self._process_airnow_data(raw)
                        # capture a short body to help debug throttling, etc.
                        body = (await r.text())[:300]
                        # retry on 429/5xx; fail fast on others
                        if r.status in (429, 500, 502, 503, 504):
                            raise RuntimeError(f"AirNow {r.status}: {body}")
                        raise RuntimeError(f"AirNow {r.status}: {body}")
                except (asyncio.TimeoutError, aiohttp.ClientError, RuntimeError) as e:
                    last_exc = e
                    if i < attempts:
                        # jitterless exponential backoff
                        await asyncio.sleep(backoff ** i)
                        continue
                    # out of retries -> raise with useful type+message
                    err_name = type(e).__name__
                    raise RuntimeError(f"AirNow get_current_conditions failed: {err_name}: {e!s}") from e

    async def get_forecast(self, latitude: str, longitude: str) -> Optional[Dict[str, Any]]:
        """Get air quality forecast for a location, with simple retries."""
        if not self.api_key:
            return None

        endpoint = f"{self.BASE_URL}/forecast/latLong/"
        params = {
            "format": "application/json",
            "latitude": latitude,
            "longitude": longitude,
            "date": datetime.now().strftime("%Y-%m-%d"),
            "distance": "25",
            "API_KEY": self.api_key
        }

        attempts = 3
        backoff = 1.5
        timeout = aiohttp.ClientTimeout(total=REQUEST_TIMEOUT)

        async with aiohttp.ClientSession(timeout=timeout, headers=DEFAULT_HEADERS) as session:
            last_exc = None
            for i in range(1, attempts + 1):
                try:
                    async with session.get(endpoint, params=params) as response:
                        if response.status == 200:
                            return await response.json()
                        body = (await response.text())[:300]
                        if response.status in (429, 500, 502, 503, 504):
                            raise RuntimeError(f"AirNow {response.status}: {body}")
                        # non-retryable
                        logger.error(f"AirNow API error: {response.status} {body}")
                        return None
                except (asyncio.TimeoutError, aiohttp.ClientError, RuntimeError) as e:
                    last_exc = e
                    if i < attempts:
                        await asyncio.sleep(backoff ** i)
                        continue
                    err_name = type(e).__name__
                    logger.error(f"AirNow forecast failed: {err_name}: {e!s}")
                    return None

    
    def _process_airnow_data(self, data: List[Dict]) -> Dict[str, Any]:
        """Process AirNow data into structured format."""
        if not data:
            return {}
        
        result = {
            "timestamp": datetime.now().isoformat(),
            "measurements": []
        }
        
        for item in data:
            measurement = {
                "parameter": item.get("ParameterName"),
                "aqi": item.get("AQI"),
                "category": item.get("Category", {}).get("Name"),
                "category_number": item.get("Category", {}).get("Number"),
                "reporting_area": item.get("ReportingArea"),
                "state_code": item.get("StateCode"),
                "date_observed": item.get("DateObserved"),
                "hour_observed": item.get("HourObserved"),
            }
            result["measurements"].append(measurement)
        
        # Calculate overall AQI (max of all parameters)
        aqi_values = [m["aqi"] for m in result["measurements"] if m["aqi"]]
        if aqi_values:
            result["overall_aqi"] = max(aqi_values)
            result["overall_category"] = self._get_aqi_category(result["overall_aqi"])
        
        return result
    
    def _get_aqi_category(self, aqi: int) -> str:
        """Get AQI category from value."""
        if aqi <= 50:
            return "Good"
        elif aqi <= 100:
            return "Moderate"
        elif aqi <= 150:
            return "Unhealthy for Sensitive Groups"
        elif aqi <= 200:
            return "Unhealthy"
        elif aqi <= 300:
            return "Very Unhealthy"
        else:
            return "Hazardous"


class OpenAQScraper:
    BASE_URL = "https://api.openaq.org/v3"

    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or os.getenv("OPENAQ_API_KEY", "")

    async def get_locations(self, limit: int = 100) -> List[Dict[str, Any]]:
        url = f"{self.BASE_URL}/locations"
        headers = dict(DEFAULT_HEADERS)
        if self.api_key:
            headers["X-API-Key"] = self.api_key

        params = {
            "limit": str(limit),
            "page": "1",
            "order_by": "id",  # v3 is picky here
            # optionally: "country": "US"
        }

        timeout = aiohttp.ClientTimeout(total=REQUEST_TIMEOUT)
        async with aiohttp.ClientSession(timeout=timeout, headers=headers) as s:
            async with s.get(url, params=params) as r:
                if r.status != 200:
                    raise RuntimeError(f"OpenAQ error: {r.status} {await r.text()}")
                data = await r.json()
                return data.get("results", [])

    async def get_latest_measurements(self, location_id: int) -> List[Dict[str, Any]]:
        """
        OpenAQ v3 measurements. Safer to query /measurements with a filter than rely on nested path.
        """
        if not self.api_key:
            return []

        url = f"{self.BASE_URL}/measurements"
        headers = dict(DEFAULT_HEADERS)
        headers["X-API-Key"] = self.api_key
        params = {
            "location_id": str(location_id),
            "limit": "100",
            "page": "1",
            "order_by": "datetime",
            "sort": "desc",
        }

        timeout = aiohttp.ClientTimeout(total=REQUEST_TIMEOUT)
        async with aiohttp.ClientSession(timeout=timeout, headers=headers) as s:
            async with s.get(url, params=params) as r:
                if r.status != 200:
                    return []
                data = await r.json()
                return data.get("results", [])


class EPAWaterScraper:
    # Keep these explicit so we don’t concatenate wrong pieces
    STATION_URL = "https://www.waterqualitydata.us/data/Station/search"
    RESULT_URL = "https://www.waterqualitydata.us/data/Result/search"

    _PARAM_NORMALIZER = {
        "ph": "ph",
        "pH": "ph",
        "temperature, water": "temperature",
        "water temperature": "temperature",
        "dissolved oxygen": "dissolved_oxygen",
        "dissolved oxygen (do)": "dissolved_oxygen",
        "turbidity": "turbidity",
        "escherichia coli": "e_coli",
        "e. coli": "e_coli",
        "nitrate": "nitrate",
        "nitrate-nitrogen": "nitrate",
    }

    def _norm_param(self, raw: str) -> str | None:
        if not raw:
            return None
        key = raw.strip().lower()
        return self._PARAM_NORMALIZER.get(key)

    def _to_latest(self, results: list[dict]) -> dict:
        """
        Collapse recent WQP Result rows into a single 'latest' dict keyed by the
        normalized parameter name. Each entry: {"value": x, "unit": u, "date": iso}
        Prefer the most recent row for each parameter.
        """
        latest: dict[str, dict] = {}
        for r in results or []:
            raw_name = r.get("CharacteristicName") or r.get("Parameter") or ""
            pname = self._norm_param(raw_name)
            if not pname:
                continue
            try:
                value = r.get("ResultMeasureValue") or r.get("ResultValue")
                unit = (
                    (r.get("ResultMeasure") or {}).get("MeasureUnitCode")
                    or r.get("ResultUnit")
                )
                date = r.get("ActivityStartDate") or r.get("Date")
                # keep the most recent per-parameter
                prev_date = latest.get(pname, {}).get("date") or ""
                if not prev_date or (date and date > prev_date):
                    latest[pname] = {"value": value, "unit": unit, "date": date}
            except Exception:
                continue
        return latest

    async def get_sites_by_state(self, state_code: str, limit: int = 50) -> List[Dict[str, Any]]:
        """
        Returns a list of station dicts (MonitoringLocationIdentifier, coords, etc.).
        Accepts 'MD', 'Maryland', or 'US:24'.
        Handles GeoJSON primary; falls back to CSV.
        """
        state_fips = to_wqp_statecode(state_code)
        # best-effort normalized state abbrev/name for downstream filtering
        state_abbr = (state_code or "").strip().upper()
        if state_abbr not in STATE_ABBR_TO_FIPS:
            state_abbr = FIPS_TO_ABBR.get(state_fips, state_abbr)
        state_name = US_STATE_FULL.get(state_abbr)

        params = [
            ("countrycode", "US"),
            ("statecode", state_fips),
            ("mimeType", "geojson"),
            ("zip", "no"),
            ("sorted", "yes"),
            ("pageSize", str(limit)),
            ("providers", "NWIS"),
            ("providers", "STEWARDS"),
            ("providers", "STORET"),
        ]

        headers = {
            **DEFAULT_HEADERS,
            "Accept": "application/geo+json, application/json;q=0.9, text/csv;q=0.8, */*;q=0.1",
        }

        timeout = aiohttp.ClientTimeout(total=REQUEST_TIMEOUT)
        async with aiohttp.ClientSession(timeout=timeout, headers=headers) as s:
            async with s.get(self.STATION_URL, params=params) as r:
                txt = await r.text()
                if r.status != 200:
                    raise RuntimeError(f"WQP error {r.status}: {txt[:500]}")
                ctype = (r.headers.get("Content-Type") or "").lower()

        # Parse GeoJSON if possible
        if "json" in ctype or (txt[:1] in "{["):
            try:
                data = json.loads(txt)
                feats = data.get("features") or []
                out = []
                for f in feats:
                    props = f.get("properties") or {}
                    geom = f.get("geometry") or {}
                    coords = geom.get("coordinates") or [None, None]
                    sid = props.get("MonitoringLocationIdentifier")
                    sname = props.get("MonitoringLocationName")
                    out.append({
                        "MonitoringLocationIdentifier": sid,
                        "MonitoringLocationName": sname,
                        "MonitoringLocationTypeName": props.get("MonitoringLocationTypeName"),
                        "LatitudeMeasure": coords[1],
                        "LongitudeMeasure": coords[0],
                        # normalized helpers used by backend/UI:
                        "StateCode": state_abbr,
                        "StateName": state_name,
                        "site_id": sid,
                        "site_name": sname,
                        "Raw": props,
                    })
                return out[:limit]
            except Exception:
                # fall through to CSV parse
                pass

        # Parse CSV fallback
        buf = StringIO(txt)
        reader = csv.DictReader(buf)
        out = []
        for i, row in enumerate(reader):
            if i >= limit:
                break
            sid = row.get("MonitoringLocationIdentifier")
            sname = row.get("MonitoringLocationName")
            out.append({
                "MonitoringLocationIdentifier": sid,
                "MonitoringLocationName": sname,
                "MonitoringLocationTypeName": row.get("MonitoringLocationTypeName"),
                "LatitudeMeasure": row.get("LatitudeMeasure"),
                "LongitudeMeasure": row.get("LongitudeMeasure"),
                "StateCode": state_abbr,
                "StateName": state_name,
                "site_id": sid,
                "site_name": sname,
                "Raw": row,
            })
        return out

    async def get_recent_results_for_site(
        self,
        site_id: str,
        days: int = 14,
        max_records: int = 300
        ) -> Dict[str, Any]:
        """
        Fetch recent measurement results for a given WQP site.
        Returns a normalized summary with 'latest' values and basic stats.
        """
        start = (datetime.now(timezone.utc) - timedelta(days=days)).date().isoformat()
        url = f"{WQP_BASE}/Result/search"
        params = {
            "siteid": site_id,
            "mimeType": "json",
            "sorted": "desc",
            "startDateLo": start,
            # not restricting profile so we can get bacteria + phys/chem
        }

        async with aiohttp.ClientSession() as sess:
            async with sess.get(url, params=params, timeout=60) as r:
                r.raise_for_status()
                data = await r.json()

         # Keep only the most recent N (avoid huge payloads)
        if isinstance(data, list) and len(data) > max_records:
            data = data[:max_records]

        return self._summarize_wqp_results(site_id, data or [])

    def _summarize_wqp_results(self, site_id: str, results: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Normalize characteristic names and compute a simple 'latest' snapshot
        plus basic stats per characteristic.
        """
        def canon(name: str) -> str:
            if not name:
                return "unknown"
            name = name.strip()
            mapping = {
                "pH": "ph",
                "Temperature, water": "temperature",
                "Temperature": "temperature",
                "Dissolved oxygen": "dissolved_oxygen",
                "Dissolved oxygen (DO)": "dissolved_oxygen",
                "Turbidity": "turbidity",
                "Escherichia coli": "e_coli",
                "E. coli": "e_coli",
                "Specific conductance": "conductivity",
                "Nitrate": "nitrate",
                "Nitrate + nitrite": "nitrate_nitrite",
                "Lead": "lead",
                "Arsenic": "arsenic",
            }
            return mapping.get(name, name.lower().replace(",", "").replace(" ", "_"))

        buckets: Dict[str, List[Dict[str, Any]]] = {}

        for row in results:
            char_name = row.get("CharacteristicName") or row.get("characteristicName")
            key = canon(char_name)
            # value/unit fields appear under different keys in WQP responses
            val = row.get("ResultMeasureValue") or row.get("resultMeasureValue")
            if val is None:
                continue
            try:
                val = float(val)
            except Exception:
                 # Non-numeric result (e.g., Present/Absent); keep as-is in 'qualitative'
                 val = None

            unit = (
                (row.get("ResultMeasure") or {}).get("MeasureUnitCode")
                or row.get("ResultMeasure/MeasureUnitCode")
                or row.get("measureUnitCode")
            )
            date = (
                row.get("ActivityStartDate")
                or row.get("activityStartDate")
                or row.get("ActivityStartDateTime")
                or row.get("activityStartDateTime")
            )
            entry = {"value": val, "unit": unit, "date": date, "raw": row}
            buckets.setdefault(key, []).append(entry)

        def basic_stats(values: List[float]) -> Dict[str, Any]:
            vals = [v for v in values if isinstance(v, (int, float)) and not math.isnan(v)]
            if not vals:
                return {}
            vals_sorted = sorted(vals)
            n = len(vals_sorted)
            mid = n // 2
            median = vals_sorted[mid] if n % 2 == 1 else (vals_sorted[mid - 1] + vals_sorted[mid]) / 2.0
            return {"min": min(vals_sorted), "max": max(vals_sorted), "median": median, "count": n}

        latest: Dict[str, Dict[str, Any]] = {}
        stats: Dict[str, Dict[str, Any]] = {}
        for key, entries in buckets.items():
            # sort by date desc (strings sort fine in ISO format; WQP uses YYYY-MM-DD or date-time)
            entries_sorted = sorted(entries, key=lambda e: str(e.get("date") or ""), reverse=True)
            latest[key] = {k: entries_sorted[0].get(k) for k in ("value", "unit", "date")}
            stats[key] = basic_stats([e["value"] for e in entries_sorted if e["value"] is not None])

        return {
            "site_id": site_id,
            "samples_total": sum(s.get("count", 0) for s in stats.values()),
            "characteristics": sorted(buckets.keys()),
            "latest": latest,  # compact snapshot used by UI & generator
            "stats": stats,  # optional basic stats
        }


class DocumentDownloader:
    """
    Download PDFs with browser-like headers, EPA Akamai tweaks, and CDC Stacks fallbacks.
    """

    def __init__(self, base_path: Path, session: Optional[aiohttp.ClientSession] = None, timeout: int = 30):
        self.base_path = base_path
        self._external_session = session is not None
        self._session = session
        self.timeout = aiohttp.ClientTimeout(total=timeout)
        self.base_path.mkdir(parents=True, exist_ok=True)

    async def _ensure_session(self) -> aiohttp.ClientSession:
        if self._session is None:
            # trust_env=True so proxies (if present) are honored
            self._session = aiohttp.ClientSession(timeout=self.timeout, trust_env=True)
        return self._session

    async def close(self):
        if self._session and not self._external_session:
            await self._session.close()
            self._session = None

    def _candidate_urls(self, url: str, filename: str) -> list[str]:
        """
        Build a prioritized list of candidate URLs for known-doc quirks.
        """
        candidates = [url]
        low = filename.lower()

        # EQI technical report (EPA). The 'system/files' link often 403s, and the ORD link
        # occasionally 500s. Add multiple mirrors so we can succeed even if one is flaky.
        if "eqi" in low:
            if "p_download_id=" not in url.lower():
                # If primary isn't the ORD link, push the stable ORD first.
                candidates.append(
                    "https://ordspub.epa.gov/ords/eims/eimscomm.getfile?p_download_id=542015"
                )
            # Older CF PUB mirror sometimes works when ORD is flaky
            candidates.append(
                "https://cfpub.epa.gov/si/si_public_file_download.cfm?p_download_id=542015"
            )
            # Keep the www.epa.gov system link as a last resort (may 403)
            candidates.append(
                "https://www.epa.gov/system/files/documents/2020-08/eqi-technical-report-2020.pdf"
            )

        # CDC Stacks "view" links: also try explicit file endpoints
        if "stacks.cdc.gov/view/" in url and url.endswith(".pdf"):
            try:
                parts = url.split("/")
                pid_idx = parts.index("view") + 1  # after 'view' -> 'cdc'
                pid = f"{parts[pid_idx]}:{parts[pid_idx + 1]}"  # e.g. "cdc:75822"
                fname = parts[-1]
                candidates.extend([
                    f"https://stacks.cdc.gov/file?pid={pid}&filename={fname}",
                    f"https://stacks.cdc.gov/download?filename={fname}",
                    f"{url}?download=1",
                ])
            except Exception:
                pass
    
        # If our CDC environmental health PDF is blocked, try the regulations.gov mirror
        if "cdc_environmental_health" in low or "cdc_75822" in low:
            candidates.append(
                "https://downloads.regulations.gov/EPA-HQ-OW-2022-0114-1146/content.pdf"
            )

        # De-duplicate while preserving order
        seen = set()
        uniq = []
        for c in candidates:
            if c not in seen:
                seen.add(c)
                uniq.append(c)
        return uniq

    async def download_document(
        self,
        url: str,
        filename: str,
        extra_sources: list[str] | None = None,
        retries_per_source: int = 2,
        backoff_seconds: float = 1.0,
    ) -> Path:
        """
        Try candidate URLs (primary + generated + extras).
        Retry transient failures per source with a small backoff.
        """
        sources = self._candidate_urls(url, filename)
        if extra_sources:
            sources.extend(extra_sources)

        last_error: str | None = None

        for src in sources:
            for attempt in range(1, retries_per_source + 2):  # e.g., 1 try + 2 retries
                try:
                    path = await self._fetch_pdf(src, filename)
                    if path:
                        return path
                except Exception as e:
                    last_error = str(e)
                    if attempt <= retries_per_source:
                        await asyncio.sleep(backoff_seconds * attempt)
                        continue
                    # out of retries on this source -> try next source
                    break

        raise RuntimeError(
            f"All sources failed for {filename}. Last error: {last_error}"
        )

    async def _fetch_pdf(self, src_url: str, filename: str) -> Path:
        session = await self._ensure_session()
        headers = _site_headers(src_url)

        async with session.get(src_url, headers=headers, allow_redirects=True) as r:
            ct = r.headers.get("Content-Type", "")
            status = r.status

            if status == 200 and _looks_like_pdf(ct):
                out_path = self.base_path / filename
                with open(out_path, "wb") as f:
                    async for chunk in r.content.iter_chunked(8192):
                        if chunk:
                            f.write(chunk)
                logger.info(f"Downloaded {filename} from {src_url}")
                return out_path

            # Not a good response: capture a short body for diagnostics
            body = (await r.content.read(512)).decode("utf-8", errors="ignore")
            raise RuntimeError(
                f"HTTP {status} {ct or ''} from {src_url}; body: {json.dumps(body[:200])}"
            )

    async def download_all_documents(self) -> list[Path]:
        """
        Curated document list. Continues on individual failures.
        """
        docs = [
            {
                # Put CDC first (it has been the most reliable), downloader still tries file endpoints if needed.
                "url": "https://stacks.cdc.gov/view/cdc/75822/cdc_75822_DS1.pdf",
                "filename": "cdc_environmental_health.pdf",
                "extras": [],
            },
            {
                # Primary ORD URL for EQI; downloader will also try CF PUB and www.epa.gov fallbacks.
                "url": "https://ordspub.epa.gov/ords/eims/eimscomm.getfile?p_download_id=542015",
                "filename": "epa_eqi_technical_report_2020.pdf",
                "extras": [],
            },
        ]

        results: list[Path] = []
        for d in docs:
            try:
                p = await self.download_document(d["url"], d["filename"], extra_sources=d.get("extras"))
                results.append(p)
            except Exception as e:
                logger.warning(f"Skipping {d['filename']} after failures: {e}")
        return results
