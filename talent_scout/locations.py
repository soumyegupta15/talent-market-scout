"""Map a place name to an Adzuna country code.

Adzuna puts the country in the URL path. A wrong code searches the wrong
market, so a known place wins over whatever country the model guessed.
Codes match the set published for the jobs API (gb, us, in, ...).
"""

import re

# Longer phrases are matched first via the token-window lookup below.
# Cities are listed because "Bangalore" never contains the word "India".
_PLACES: dict[str, str] = {
    "united kingdom": "gb",
    "great britain": "gb",
    "britain": "gb",
    "england": "gb",
    "scotland": "gb",
    "uk": "gb",
    "london": "gb",
    "manchester": "gb",
    "birmingham": "gb",
    "united states": "us",
    "united states of america": "us",
    "usa": "us",
    "us": "us",
    "texas": "us",
    "california": "us",
    "austin": "us",
    "dallas": "us",
    "houston": "us",
    "new york": "us",
    "seattle": "us",
    "chicago": "us",
    "india": "in",
    "bangalore": "in",
    "bengaluru": "in",
    "mumbai": "in",
    "delhi": "in",
    "new delhi": "in",
    "hyderabad": "in",
    "chennai": "in",
    "pune": "in",
    "kolkata": "in",
    "austria": "at",
    "australia": "au",
    "sydney": "au",
    "melbourne": "au",
    "belgium": "be",
    "brazil": "br",
    "canada": "ca",
    "toronto": "ca",
    "vancouver": "ca",
    "switzerland": "ch",
    "germany": "de",
    "berlin": "de",
    "spain": "es",
    "france": "fr",
    "paris": "fr",
    "italy": "it",
    "mexico": "mx",
    "netherlands": "nl",
    "holland": "nl",
    "amsterdam": "nl",
    "new zealand": "nz",
    "poland": "pl",
    "singapore": "sg",
    "south africa": "za",
}

SUPPORTED_COUNTRIES = tuple(sorted(set(_PLACES.values())))

# A single generic title plus a state or a whole country is the ambiguous case
# the brief calls out ("Engineer" + "Texas"). A city plus a specific title is not.
GENERIC_ROLES = {
    "engineer",
    "developer",
    "manager",
    "consultant",
    "designer",
    "analyst",
    "specialist",
}
BROAD_LOCATIONS = {
    "texas",
    "california",
    "usa",
    "us",
    "united states",
    "india",
    "uk",
    "united kingdom",
    "canada",
    "australia",
    "europe",
    "remote",
    "anywhere",
}
_SENIORITY = {"senior", "junior", "lead", "principal", "staff", "mid", "entry", "level"}


def normalise(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]+", " ", (text or "").lower())).strip()


def resolve_country(location: str, hinted: str = "") -> tuple[str, str]:
    """Return (country_code, error). Error is empty when the code is known."""
    text = normalise(location)
    tokens = text.split()
    # Try the full phrase, then smaller windows, so "austin texas" hits "texas"
    # and "australia" is not mistaken for "austria".
    for size in range(len(tokens), 0, -1):
        for start in range(len(tokens) - size + 1):
            phrase = " ".join(tokens[start : start + size])
            if phrase in _PLACES:
                return _PLACES[phrase], ""
    hint = normalise(hinted)
    if hint in SUPPORTED_COUNTRIES:
        return hint, ""
    supported = ", ".join(SUPPORTED_COUNTRIES)
    shown = location.strip() or "(empty)"
    return "", (
        f"Adzuna has no jobs feed for '{shown}'. "
        f"Supported country codes: {supported}."
    )


def role_is_generic(role: str) -> bool:
    tokens = [tok for tok in normalise(role).split() if tok not in _SENIORITY]
    return " ".join(tokens) in GENERIC_ROLES


def location_is_broad(location: str) -> bool:
    return normalise(location) in BROAD_LOCATIONS or not normalise(location)
