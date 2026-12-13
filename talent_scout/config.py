"""Read settings once, from the environment. Nothing here calls the network."""

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

# Project root is the parent of this package. Load .env without overriding
# variables the shell already set, so tests can inject keys.
ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env", override=False)


def _flag(name: str, default: bool = False) -> bool:
    return os.getenv(name, "true" if default else "false").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


@dataclass(frozen=True)
class Settings:
    # One model name so a demo can swap Gemini for another provider in llm.py only.
    gemini_model: str
    gemini_api_key: str
    adzuna_app_id: str
    adzuna_app_key: str
    # "Enough" stops the broaden loop. 30 is a small but usable market sample.
    enough_threshold: int
    # Raw ads to pull before title filtering. Pages are 50, so this can exceed 200.
    fetch_target: int
    max_broaden: int
    # The model picks arguments, but it must not keep calling the API.
    max_tool_calls: int
    batch_size: int
    # Parallel skill batches. Kept low because the Gemini free tier is small.
    max_concurrency: int
    approve_plan: bool
    # SQLite so the preferred currency is still there after a restart.
    store_path: Path
    cache_dir: Path
    request_timeout: float


def get_settings() -> Settings:
    """Read env on each call so a test can change a value without a reload."""
    return Settings(
        gemini_model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"),
        gemini_api_key=os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY", ""),
        adzuna_app_id=os.getenv("ADZUNA_APP_ID", ""),
        adzuna_app_key=os.getenv("ADZUNA_APP_KEY", ""),
        enough_threshold=int(os.getenv("ENOUGH_THRESHOLD", "30")),
        fetch_target=int(os.getenv("FETCH_TARGET", "80")),
        max_broaden=int(os.getenv("MAX_BROADEN", "2")),
        max_tool_calls=int(os.getenv("MAX_TOOL_CALLS", "2")),
        batch_size=int(os.getenv("BATCH_SIZE", "50")),
        max_concurrency=int(os.getenv("MAX_CONCURRENCY", "2")),
        approve_plan=_flag("APPROVE_PLAN", False),
        store_path=ROOT / "data" / "preferences.sqlite",
        cache_dir=ROOT / "data" / "adzuna_cache",
        request_timeout=float(os.getenv("ADZUNA_TIMEOUT", "20")),
    )
