"""Settings, read once from .env at the project root."""
from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

# List prices in USD per 1M tokens, from aistudio.google.com/docs/pricing (read 2026-12-11).
PRICE_DECISION_IN = 0.10
PRICE_GEN_IN = 1.50
PRICE_GEN_CACHED = 0.075
PRICE_GEN_OUT = 7.50  # includes thinking tokens


def _path(name: str, default: str) -> Path:
    p = Path(os.path.expanduser(os.getenv(name) or default))
    return p if p.is_absolute() else ROOT / p


def _int(name: str, default: int) -> int:
    return int(os.getenv(name) or default)


@dataclass(frozen=True)
class Settings:
    gemini_api_key: str
    decision_model: str
    gen_model: str
    gen_thinking_level: str
    metro: str
    db_path: Path
    yelp_raw_dir: Path
    yelp_photos_json: Path
    yelp_photos_zip: Path
    photos_dir: Path
    decider: str
    scan_shard_size: int
    verify_top_k: int
    final_top_k: int
    max_concurrency: int
    hedge_after_ms: int
    request_timeout_ms: int

    @property
    def use_gemini(self) -> bool:
        if self.decider == "gemini":
            return True
        if self.decider == "simulated":
            return False
        return bool(self.gemini_api_key)


@lru_cache(maxsize=1)
def settings() -> Settings:
    return Settings(
        gemini_api_key=(os.getenv("GEMINI_API_KEY") or "").strip(),
        decision_model=os.getenv("DECISION_MODEL") or "gemini-decision-1",
        gen_model=os.getenv("GEN_MODEL") or "gemini-4-hydrogen",
        gen_thinking_level=os.getenv("GEN_THINKING_LEVEL") or "low",
        metro=os.getenv("ASKCITY_METRO") or "New Orleans",
        db_path=_path("ASKCITY_DB", "data/askcity.duckdb"),
        yelp_raw_dir=_path("YELP_RAW_DIR", "data/yelp/raw"),
        yelp_photos_json=_path("YELP_PHOTOS_JSON", "data/yelp/photos_meta/photos.json"),
        yelp_photos_zip=_path("YELP_PHOTOS_ZIP", "~/Downloads/Yelp-Photos.zip"),
        photos_dir=_path("PHOTOS_DIR", "data/yelp/photos"),
        decider=(os.getenv("DECIDER") or "auto").lower(),
        scan_shard_size=_int("SCAN_SHARD_SIZE", 50),
        verify_top_k=_int("VERIFY_TOP_K", 24),
        final_top_k=_int("FINAL_TOP_K", 5),
        max_concurrency=_int("MAX_CONCURRENCY", 96),
        hedge_after_ms=_int("HEDGE_AFTER_MS", 600),
        request_timeout_ms=_int("REQUEST_TIMEOUT_MS", 5000),
    )
