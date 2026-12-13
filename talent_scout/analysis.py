"""Numbers for the brief. Python owns every count; the model only lists skills.

Pay normalisation uses a static FX table so a rerun does not change because a
live rate moved. The table is a rounded teaching snapshot dated 2026-12-13,
not a market quote. Replace it before any real compensation advice.
"""

import math
import re
from collections import Counter
from datetime import datetime, timedelta, timezone

# Units of local currency for 1 USD. Rounded on purpose; see the module note.
FX_PER_USD: dict[str, float] = {
    "USD": 1.0,
    "INR": 90.0,
    "GBP": 0.78,
    "EUR": 0.92,
    "AUD": 1.55,
    "CAD": 1.38,
    "SGD": 1.32,
    "ZAR": 17.5,
    "BRL": 5.6,
    "MXN": 18.5,
    "PLN": 3.8,
    "NZD": 1.70,
    "CHF": 0.88,
}

COUNTRY_CURRENCY = {
    "in": "INR",
    "us": "USD",
    "gb": "GBP",
    "au": "AUD",
    "ca": "CAD",
    "sg": "SGD",
    "za": "ZAR",
    "de": "EUR",
    "fr": "EUR",
    "nl": "EUR",
    "es": "EUR",
    "it": "EUR",
    "at": "EUR",
    "be": "EUR",
    "br": "BRL",
    "mx": "MXN",
    "pl": "PLN",
    "nz": "NZD",
    "ch": "CHF",
}

# Adzuna's salary_min / salary_max are annual unless the ad itself says otherwise.
HOURS_PER_YEAR = 40 * 52
# Below or above these annual USD amounts we treat the figure as junk, not pay.
MIN_ANNUAL_USD = 2_000
MAX_ANNUAL_USD = 750_000

# Snippets say "Postgres" and "PostgreSQL" for the same skill. Count it once.
SKILL_ALIASES = {
    "postgres": "PostgreSQL",
    "postgresql": "PostgreSQL",
    "postgre sql": "PostgreSQL",
    "js": "JavaScript",
    "javascript": "JavaScript",
    "react": "React",
    "react js": "React",
    "reactjs": "React",
    "node": "Node.js",
    "nodejs": "Node.js",
    "node js": "Node.js",
    "powerbi": "Power BI",
    "power bi": "Power BI",
    "ms excel": "Excel",
    "excel": "Excel",
    "google sheets": "Excel",
    "aws": "AWS",
    "amazon web services": "AWS",
    "k8s": "Kubernetes",
    "kubernetes": "Kubernetes",
    "py": "Python",
    "python": "Python",
    "sql": "SQL",
    "tableau": "Tableau",
    "pandas": "pandas",
}

# Used only when the skill model fails twice. Word-boundary match, so "java"
# does not count inside "javascript".
FALLBACK_SKILL_PATTERNS = [
    ("Python", r"\bpython\b"),
    ("SQL", r"\bsql\b"),
    ("Excel", r"\bexcel\b"),
    ("Tableau", r"\btableau\b"),
    ("Power BI", r"\bpower\s*bi\b"),
    ("pandas", r"\bpandas\b"),
    ("PostgreSQL", r"\bpostgres(?:ql)?\b"),
    ("JavaScript", r"\bjavascript\b|\bjs\b"),
    ("React", r"\breact(?:\.?js)?\b"),
    ("AWS", r"\baws\b|\bamazon web services\b"),
    ("Java", r"\bjava\b"),
    ("R", r"\br\b"),
]


def normalise_text(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]+", " ", (text or "").lower())).strip()


def dedupe_postings(postings: list[dict]) -> list[dict]:
    """First by Adzuna id, then by title + company + location.

    The second key catches the same ad reposted under a new id.
    """
    seen_ids: set[str] = set()
    seen_keys: set[tuple[str, str, str]] = set()
    kept: list[dict] = []
    for posting in postings:
        posting_id = str(posting.get("id") or "")
        if posting_id and posting_id in seen_ids:
            continue
        key = (
            normalise_text(posting.get("title") or ""),
            normalise_text(posting.get("company") or ""),
            normalise_text(posting.get("location") or ""),
        )
        if key in seen_keys and any(key):
            continue
        if posting_id:
            seen_ids.add(posting_id)
        seen_keys.add(key)
        kept.append(posting)
    return kept


def _role_tokens(role: str, variants: list[str]) -> list[list[str]]:
    """Each phrase must match as a whole (every word), not just one word."""
    phrases = [role, *variants]
    groups = []
    for phrase in phrases:
        tokens = [tok for tok in normalise_text(phrase).split() if len(tok) > 2]
        if tokens:
            groups.append(tokens)
    return groups


def is_relevant(title: str, role: str, variants: list[str] | None = None) -> bool:
    """Drop ads whose title shares no full phrase with the role we searched."""
    haystack = normalise_text(title)
    if not haystack:
        return False
    groups = _role_tokens(role, variants or [])
    if not groups:
        return True
    words = set(haystack.split())
    return any(all(tok in words for tok in group) for group in groups)


def filter_relevant(postings: list[dict], role: str, variants: list[str] | None = None) -> list[dict]:
    return [p for p in postings if is_relevant(p.get("title") or "", role, variants)]


def chunked(items: list, size: int) -> list[list]:
    size = max(1, size)
    return [items[i : i + size] for i in range(0, len(items), size)]


def canonical_skill(name: str) -> str:
    key = normalise_text(name)
    if not key:
        return ""
    return SKILL_ALIASES.get(key, name.strip())


def unique_skills(names: list[str]) -> list[str]:
    """One row per canonical skill, first spelling wins inside a single ad."""
    chosen: list[str] = []
    seen: set[str] = set()
    for name in names:
        skill = canonical_skill(name)
        marker = skill.lower()
        if skill and marker not in seen:
            seen.add(marker)
            chosen.append(skill)
    return chosen


def count_skills(batches: list[dict]) -> dict[str, int]:
    """Count a skill once per posting, even if several batches mention it."""
    counts: Counter[str] = Counter()
    seen_ids: set[str] = set()
    for batch in batches:
        for item in batch.get("items") or []:
            posting_id = str(item.get("posting_id") or "")
            if posting_id and posting_id in seen_ids:
                continue
            if posting_id:
                seen_ids.add(posting_id)
            for skill in unique_skills(item.get("skills") or []):
                counts[skill] += 1
    return dict(counts)


def fallback_skills(posting: dict) -> list[str]:
    text = f"{posting.get('title') or ''} {posting.get('description') or ''}".lower()
    found = [label for label, pattern in FALLBACK_SKILL_PATTERNS if re.search(pattern, text)]
    return unique_skills(found)


def _as_float(value) -> float | None:
    if value is None or value == "":
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(number) or math.isinf(number):
        return None
    return number


def is_predicted_salary(value) -> bool:
    """Adzuna uses 1 when it estimated the pay. Those are not disclosed."""
    return str(value).strip().lower() in {"1", "true", "yes"}


def detect_period(posting: dict) -> str:
    text = f"{posting.get('title') or ''} {posting.get('description') or ''}".lower()
    if any(token in text for token in ("per hour", "hourly", "/hr", "an hour", "p/h")):
        return "hour"
    if any(token in text for token in ("per month", "monthly", "/month", "a month", "p/m")):
        return "month"
    return "year"


def to_annual(amount: float, period: str) -> float:
    if period == "hour":
        return amount * HOURS_PER_YEAR
    if period == "month":
        return amount * 12
    return amount


def convert_currency(amount: float, source: str, target: str) -> float | None:
    source = (source or "").upper()
    target = (target or source).upper()
    if source not in FX_PER_USD or target not in FX_PER_USD:
        return None
    usd = amount / FX_PER_USD[source]
    return usd * FX_PER_USD[target]


def annual_pay(posting: dict, target_currency: str) -> tuple[float | None, str]:
    """Return (annual amount in target currency, status).

    Status is one of: ok, predicted, missing, implausible, no_fx.
    Predicted pay is excluded before any conversion so it cannot move the median.
    """
    if is_predicted_salary(posting.get("salary_is_predicted")):
        return None, "predicted"
    low = _as_float(posting.get("salary_min"))
    high = _as_float(posting.get("salary_max"))
    if low is None and high is None:
        return None, "missing"
    if low is None:
        mid = high
    elif high is None:
        mid = low
    else:
        mid = (low + high) / 2
    source = COUNTRY_CURRENCY.get((posting.get("country") or "").lower(), target_currency)
    annual_source = to_annual(mid, detect_period(posting))
    converted = convert_currency(annual_source, source, target_currency)
    if converted is None:
        return None, "no_fx"
    usd = convert_currency(converted, target_currency, "USD")
    if usd is None or usd < MIN_ANNUAL_USD or usd > MAX_ANNUAL_USD:
        return None, "implausible"
    return converted, "ok"


def percentile(values: list[float], fraction: float) -> float | None:
    """Linear interpolation between sorted values. fraction is 0..1."""
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * fraction
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def confidence_for(count: int, *, salary: bool = False, disclosure: float = 1.0, broadened: bool = False) -> str:
    """High is 50+ supporting ads, Medium 15-49, Low under 15.

    A salary finding with under 20% of ads disclosing pay is Low, because the
    median would describe a small volunteer subset. Any broadened search drops
    one level: the sample is no longer the market the user asked about.
    """
    if count >= 50:
        level = "High"
    elif count >= 15:
        level = "Medium"
    else:
        level = "Low"
    if salary and disclosure < 0.20:
        level = "Low"
    if broadened and level == "High":
        return "Medium"
    if broadened and level == "Medium":
        return "Low"
    return level


def parse_created(value: str) -> datetime | None:
    if not value:
        return None
    text = value.strip().replace("Z", "+00:00")
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed


def employer_share(postings: list[dict]) -> tuple[str, float]:
    """Share of ads from the most common named employer. Blank names are ignored."""
    names = [p.get("company") or "" for p in postings if (p.get("company") or "").strip()]
    if not names:
        return "", 0.0
    top, count = Counter(names).most_common(1)[0]
    return top, count / len(postings)


def recent_share(postings: list[dict], now: datetime | None = None, days: int = 14) -> float:
    """Fraction of ads with a created date inside the window. Undated ads are not recent."""
    if not postings:
        return 0.0
    moment = now or datetime.now(timezone.utc)
    cutoff = moment - timedelta(days=days)
    recent = 0
    for posting in postings:
        created = parse_created(posting.get("created") or "")
        if created is not None and created >= cutoff:
            recent += 1
    return recent / len(postings)


def hiring_outlook(count: int, top_share: float, fresh_share: float) -> tuple[str, str]:
    """A demand heuristic. Postings do not measure how many candidates exist.

    * Under 15 ads: Favourable. Competing demand looks thin.
    * 50+ ads, no employer above 25%, and 40%+ posted in 14 days: Hard to fill.
      Many employers are hiring at once.
    * One employer has half or more of the ads: Competitive. Demand is real
      but concentrated.
    * Otherwise Competitive.
    """
    caveat = " Job postings show employer demand only, not candidate supply."
    if count <= 0:
        return (
            "Competitive",
            "Not enough data to judge: no matching postings were found. "
            "This label is a neutral placeholder." + caveat,
        )
    if count < 15:
        return (
            "Favourable",
            "Fewer than 15 matching postings, so competing demand looks thin." + caveat,
        )
    if count >= 50 and top_share < 0.25 and fresh_share >= 0.40:
        return (
            "Hard to fill",
            "Many employers are hiring and a large share of the ads are from the last 14 days."
            + caveat,
        )
    if top_share >= 0.50:
        return (
            "Competitive",
            "Most of the ads come from one employer, so demand is real but concentrated."
            + caveat,
        )
    return (
        "Competitive",
        "Posting volume is moderate, without a single employer dominating." + caveat,
    )


def top_employers(postings: list[dict], limit: int = 5) -> list[tuple[str, int]]:
    names = [p.get("company") or "" for p in postings if (p.get("company") or "").strip()]
    return Counter(names).most_common(limit)


def format_money(amount: float, currency: str) -> str:
    return f"{currency.upper()} {amount:,.0f}"
