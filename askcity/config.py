"""Settings, read once from .env at the project root."""
from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

# List prices in USD per 1M input tokens. Google: aistudio.google.com/docs/pricing (read 2026-12-11).
# Cloudflare: developers.cloudflare.com/workers-ai/platform/pricing (read 2026-12-12).
DECISION_PRICES = {"gemini-decision-1": 0.10, "clef-2": 0.24, "clef": 0.24, "clef-flash": 0.038}
DECISION_MODEL = (os.getenv("DECISION_MODEL") or "gemini-decision-1").strip()
if DECISION_MODEL not in DECISION_PRICES:
    raise SystemExit(f"DECISION_MODEL={DECISION_MODEL!r} is not one of {sorted(DECISION_PRICES)}")
# One decision model per process. DECISION_PRICE overrides the list price, for a self-hosted model
# whose cost is GPU time: set it to (GPU dollars spent / million input tokens served).
PRICE_DECISION_IN = float(os.getenv("DECISION_PRICE") or DECISION_PRICES[DECISION_MODEL])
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
    cloudflare_account_id: str
    cloudflare_api_token: str
    systemone_url: str
    systemone_token: str
    decision_model: str
    decision_rpm: int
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
    def decision_provider(self) -> str:
        """Who serves the decision model. The writer and the benchmark judge are always Google's."""
        if not self.decision_model.startswith("clef"):
            return "google"
        return "selfhost" if self.systemone_url else "cloudflare"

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
        cloudflare_account_id=(os.getenv("CLOUDFLARE_ACCOUNT_ID") or "").strip(),
        cloudflare_api_token=(os.getenv("CLOUDFLARE_API_TOKEN") or "").strip(),
        # A self-hosted open model (deploy/modal_clef.py) that answers POST {url}/v1/systemone.
        systemone_url=(os.getenv("SYSTEMONE_URL") or "").strip().rstrip("/"),
        systemone_token=(os.getenv("SYSTEMONE_TOKEN") or "").strip(),
        decision_model=DECISION_MODEL,
        # Requests a minute the decision client may start. 0 = no limit (Google caps tokens, not requests;
        # a self-hosted model has no cap).
        decision_rpm=_int(
            "DECISION_RPM", 280 if DECISION_MODEL.startswith("clef") and not os.getenv("SYSTEMONE_URL") else 0
        ),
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
