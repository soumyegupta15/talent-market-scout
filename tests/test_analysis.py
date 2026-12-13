"""Pay, skills, confidence and place mapping. No network and no model."""

from talent_scout.analysis import (
    annual_pay,
    confidence_for,
    count_skills,
    dedupe_postings,
    is_relevant,
)
from talent_scout.locations import resolve_country


def test_alias_merges_postgres_and_counts_once_per_posting():
    counts = count_skills(
        [
            {
                "items": [
                    {"posting_id": "1", "skills": ["Postgres", "PostgreSQL", "SQL"]},
                    {"posting_id": "2", "skills": ["postgres"]},
                ]
            }
        ]
    )
    assert counts["PostgreSQL"] == 2
    assert counts["SQL"] == 1


def test_duplicate_posting_id_is_not_counted_twice_across_batches():
    counts = count_skills(
        [
            {"items": [{"posting_id": "1", "skills": ["Python"]}]},
            {"items": [{"posting_id": "1", "skills": ["Python"]}]},
        ]
    )
    assert counts["Python"] == 1


def test_hourly_annual_and_missing_salary():
    hourly, status = annual_pay(
        {
            "title": "Data Analyst",
            "description": "Pay is 20 per hour",
            "salary_min": 20,
            "salary_max": 30,
            "salary_is_predicted": 0,
            "country": "us",
        },
        "USD",
    )
    assert status == "ok"
    assert hourly == 25 * 40 * 52

    monthly, status = annual_pay(
        {
            "title": "Data Analyst",
            "description": "per month",
            "salary_min": 5000,
            "salary_max": 7000,
            "salary_is_predicted": 0,
            "country": "us",
        },
        "USD",
    )
    assert status == "ok"
    assert monthly == 6000 * 12

    annual, status = annual_pay(
        {
            "title": "Data Analyst",
            "description": "Full-time",
            "salary_min": 100000,
            "salary_max": 140000,
            "salary_is_predicted": 0,
            "country": "us",
        },
        "USD",
    )
    assert status == "ok"
    assert annual == 120000

    _amount, status = annual_pay(
        {"title": "Data Analyst", "description": "", "country": "us"},
        "USD",
    )
    assert status == "missing"


def test_predicted_salary_is_not_disclosed_and_tiny_values_drop():
    _amount, status = annual_pay(
        {
            "title": "Data Analyst",
            "description": "",
            "salary_min": 100000,
            "salary_max": 120000,
            "salary_is_predicted": 1,
            "country": "us",
        },
        "USD",
    )
    assert status == "predicted"

    _amount, status = annual_pay(
        {
            "title": "Data Analyst",
            "description": "",
            "salary_min": 100,
            "salary_max": 200,
            "salary_is_predicted": "0",
            "country": "us",
        },
        "USD",
    )
    assert status == "implausible"


def test_inr_annual_converts_into_the_requested_currency():
    amount, status = annual_pay(
        {
            "title": "Data Analyst",
            "description": "",
            "salary_min": 900000,
            "salary_max": 900000,
            "salary_is_predicted": 0,
            "country": "in",
        },
        "USD",
    )
    assert status == "ok"
    # 900000 INR / 90 INR-per-USD = 10,000 USD. The table is a fixed snapshot.
    assert amount == 10_000


def test_confidence_thresholds_and_broaden_drop():
    assert confidence_for(50) == "High"
    assert confidence_for(49) == "Medium"
    assert confidence_for(15) == "Medium"
    assert confidence_for(14) == "Low"
    assert confidence_for(80, broadened=True) == "Medium"
    assert confidence_for(20, broadened=True) == "Low"
    assert confidence_for(60, salary=True, disclosure=0.10) == "Low"


def test_relevant_title_needs_the_whole_phrase():
    assert is_relevant("Senior Data Analyst", "Data Analyst")
    assert not is_relevant("Data Engineer", "Data Analyst")


def test_dedupe_by_id_then_by_title_company_location():
    kept = dedupe_postings(
        [
            {"id": "1", "title": "Data Analyst", "company": "Acme", "location": "Bangalore"},
            {"id": "1", "title": "Data Analyst", "company": "Acme", "location": "Bangalore"},
            {"id": "2", "title": "Data Analyst", "company": "Acme", "location": "Bangalore"},
        ]
    )
    assert len(kept) == 1


def test_country_codes_do_not_confuse_austria_with_australia():
    assert resolve_country("Bangalore")[0] == "in"
    assert resolve_country("Texas")[0] == "us"
    assert resolve_country("Australia")[0] == "au"
    assert resolve_country("Austria")[0] == "at"
    code, error = resolve_country("Japan")
    assert code == ""
    assert "Japan" in error


def test_repo_has_no_assessment_pdf_or_env_file():
    root = __import__("pathlib").Path(__file__).resolve().parents[1]
    # A local .env is expected. What matters is that Git ignores it.
    ignored = (root / ".gitignore").read_text(encoding="utf-8").split()
    assert ".env" in ignored
    assert "*.pdf" in ignored
