"""Adzuna job search.

Endpoint (docs): GET https://api.adzuna.com/v1/api/jobs/{country}/search/{page}
app_id and app_key are required query params. results_per_page maxes out at 50,
so a target above 200 is several pages.

The public terms page (checked Dec 2026) no longer prints a numeric cap. It says
the limit is on the account and can change. Write-ups of those terms still cite
25 hits/minute, 250/day, 1,000/week, 2,500/month. We wait 3 seconds between
uncached calls (~20/minute), cache repeats, and back off on 429 and 5xx.
A failed page is recorded and the run keeps the pages it already has.
"""

import hashlib
import json
import threading
import time
from dataclasses import dataclass, field

import httpx

from talent_scout.config import get_settings

PAGE_SIZE = 50
API_ROOT = "https://api.adzuna.com/v1/api/jobs"
# ~20 requests/minute, under the commonly cited 25/minute account cap.
MIN_INTERVAL_SECONDS = 3.0

_pace_lock = threading.Lock()
_last_call = 0.0


class PageFailure(Exception):
    """One page failed after retries. The caller keeps earlier pages."""


@dataclass
class FetchResult:
    postings: list[dict] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


def flatten_posting(raw: dict, country: str) -> dict:
    """One flat dict so later code does not dig through Adzuna's nesting."""
    company = raw.get("company") or {}
    location = raw.get("location") or {}
    if isinstance(company, dict):
        company_name = company.get("display_name") or ""
    else:
        company_name = str(company or "")
    if isinstance(location, dict):
        location_name = location.get("display_name") or ""
    else:
        location_name = str(location or "")
    return {
        "id": str(raw.get("id") or ""),
        "title": raw.get("title") or "",
        "company": company_name,
        "location": location_name,
        "description": raw.get("description") or "",
        "created": raw.get("created") or "",
        "salary_min": raw.get("salary_min"),
        "salary_max": raw.get("salary_max"),
        "salary_is_predicted": raw.get("salary_is_predicted"),
        "url": raw.get("redirect_url") or "",
        # Stamped by us so pay can be converted from the local currency.
        "country": country,
    }


def _pace(min_interval: float, sleeper) -> None:
    global _last_call
    with _pace_lock:
        wait = min_interval - (time.monotonic() - _last_call)
        if wait > 0:
            sleeper(wait)
        _last_call = time.monotonic()


def _cache_file(country: str, page: int, params: dict):
    # The hash covers the query, never the API key, so the filename is not a secret.
    blob = json.dumps({"country": country, "page": page, "params": params}, sort_keys=True)
    digest = hashlib.sha256(blob.encode()).hexdigest()
    return get_settings().cache_dir / f"{digest}.json"


def _public_params(what, where, max_days_old, distance_km, what_or) -> dict:
    params = {"results_per_page": PAGE_SIZE, "what": what}
    if where:
        params["where"] = where
    if max_days_old:
        params["max_days_old"] = int(max_days_old)
    if distance_km:
        params["distance"] = int(distance_km)
    if what_or:
        params["what_or"] = what_or
    return params


def fetch_page(
    country: str,
    page: int,
    query: dict,
    *,
    client: httpx.Client,
    use_cache: bool = True,
    min_interval: float = MIN_INTERVAL_SECONDS,
    sleeper=time.sleep,
    max_retries: int = 3,
) -> list[dict]:
    """GET one page. Retries 429 and 5xx with exponential backoff. Raises PageFailure."""
    settings = get_settings()
    if not settings.adzuna_app_id or not settings.adzuna_app_key:
        raise PageFailure(
            "Set ADZUNA_APP_ID and ADZUNA_APP_KEY in .env. "
            "Register at https://developer.adzuna.com"
        )
    cache_path = _cache_file(country, page, query)
    if use_cache and cache_path.exists():
        return json.loads(cache_path.read_text(encoding="utf-8"))

    url = f"{API_ROOT}/{country}/search/{page}"
    params = {
        **query,
        "app_id": settings.adzuna_app_id,
        "app_key": settings.adzuna_app_key,
        "content-type": "application/json",
    }
    last_error = "unknown error"
    for attempt in range(max_retries):
        _pace(min_interval, sleeper)
        try:
            response = client.get(url, params=params)
        except httpx.TimeoutException as exc:
            last_error = f"timeout on page {page}: {exc}"
        except httpx.HTTPError as exc:
            last_error = f"network error on page {page}: {exc}"
        else:
            if response.status_code == 429 or response.status_code >= 500:
                last_error = f"HTTP {response.status_code} on page {page}"
            elif response.status_code >= 400:
                # 4xx other than 429 will not succeed if we retry (bad country, bad key).
                raise PageFailure(f"HTTP {response.status_code} on page {page}: {response.text[:200]}")
            else:
                try:
                    payload = response.json()
                except json.JSONDecodeError as exc:
                    raise PageFailure(f"Page {page} was not JSON: {exc}") from exc
                raw_results = payload.get("results") or []
                flat = [flatten_posting(item, country) for item in raw_results]
                if use_cache and flat:
                    cache_path.parent.mkdir(parents=True, exist_ok=True)
                    cache_path.write_text(json.dumps(flat), encoding="utf-8")
                return flat
        # 1s, 2s, 4s. The last attempt does not sleep; the caller records the error.
        if attempt < max_retries - 1:
            sleeper(2**attempt)
    raise PageFailure(last_error)


def search_pages(
    *,
    what: str,
    where: str,
    country: str,
    max_days_old: int,
    distance_km: int,
    what_or: str = "",
    target: int = 50,
    client: httpx.Client | None = None,
    use_cache: bool = True,
    min_interval: float = MIN_INTERVAL_SECONDS,
    sleeper=time.sleep,
    max_retries: int = 3,
) -> FetchResult:
    """Walk pages until `target` ads, a short page, or a page that will not load."""
    query = _public_params(what, where, max_days_old, distance_km, what_or)
    own_client = client is None
    client = client or httpx.Client(timeout=get_settings().request_timeout)
    collected: list[dict] = []
    errors: list[str] = []
    page = 1
    try:
        while len(collected) < target:
            try:
                batch = fetch_page(
                    country,
                    page,
                    query,
                    client=client,
                    use_cache=use_cache,
                    min_interval=min_interval,
                    sleeper=sleeper,
                    max_retries=max_retries,
                )
            except PageFailure as exc:
                errors.append(str(exc))
                break
            collected.extend(batch)
            # A short page is the end of the result set, not an error.
            if len(batch) < PAGE_SIZE:
                break
            page += 1
    finally:
        if own_client:
            client.close()
    return FetchResult(postings=collected[:target], errors=errors)
