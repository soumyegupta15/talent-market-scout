"""Adzuna paging, backoff and timeouts, with a fake HTTP transport."""

import httpx
import pytest

from talent_scout.adzuna import search_pages


@pytest.fixture
def keys(monkeypatch):
    monkeypatch.setenv("ADZUNA_APP_ID", "test-id")
    monkeypatch.setenv("ADZUNA_APP_KEY", "test-key")


def _job(job_id: str) -> dict:
    return {
        "id": job_id,
        "title": "Data Analyst",
        "company": {"display_name": "Acme"},
        "location": {"display_name": "Bangalore"},
        "description": "sql python",
        "created": "2026-12-01T00:00:00Z",
        "salary_min": 800000,
        "salary_max": 1200000,
        "salary_is_predicted": 0,
    }


def test_retries_429_then_reads_the_page(keys):
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] < 3:
            return httpx.Response(429, json={"error": "slow down"})
        return httpx.Response(200, json={"results": [_job("1")]})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    result = search_pages(
        what="Data Analyst",
        where="Bangalore",
        country="in",
        max_days_old=14,
        distance_km=25,
        target=10,
        client=client,
        use_cache=False,
        min_interval=0,
        sleeper=lambda _seconds: None,
    )
    assert calls["n"] == 3
    assert len(result.postings) == 1
    assert result.postings[0]["company"] == "Acme"
    assert result.errors == []


def test_timeout_does_not_raise(keys):
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.TimeoutException("timed out")

    client = httpx.Client(transport=httpx.MockTransport(handler))
    result = search_pages(
        what="Data Analyst",
        where="Bangalore",
        country="in",
        max_days_old=14,
        distance_km=25,
        target=10,
        client=client,
        use_cache=False,
        min_interval=0,
        sleeper=lambda _seconds: None,
        max_retries=2,
    )
    assert result.postings == []
    assert result.errors
    assert "timeout" in result.errors[0]


def test_target_above_200_walks_pages_of_50(keys):
    def handler(request: httpx.Request) -> httpx.Response:
        page = int(request.url.path.rstrip("/").split("/")[-1])
        results = [_job(f"{page}-{i}") for i in range(50)]
        return httpx.Response(200, json={"results": results})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    result = search_pages(
        what="Data Analyst",
        where="Bangalore",
        country="in",
        max_days_old=14,
        distance_km=25,
        target=220,
        client=client,
        use_cache=False,
        min_interval=0,
        sleeper=lambda _seconds: None,
    )
    assert len(result.postings) == 220


def test_failed_later_page_keeps_earlier_results(keys):
    def handler(request: httpx.Request) -> httpx.Response:
        page = request.url.path.rstrip("/").split("/")[-1]
        if page == "1":
            return httpx.Response(200, json={"results": [_job(str(i)) for i in range(50)]})
        raise httpx.TimeoutException("timed out")

    client = httpx.Client(transport=httpx.MockTransport(handler))
    result = search_pages(
        what="Data Analyst",
        where="Bangalore",
        country="in",
        max_days_old=14,
        distance_km=25,
        target=100,
        client=client,
        use_cache=False,
        min_interval=0,
        sleeper=lambda _seconds: None,
        max_retries=1,
    )
    assert len(result.postings) == 50
    assert result.errors
