from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List

import pandas as pd

try:
    import feedparser
except Exception:  # pragma: no cover - optional dependency
    feedparser = None  # type: ignore[assignment]


def _ensure_feedparser() -> None:
    if feedparser is None:
        raise ImportError("feedparser is not installed. Install with: pip install feedparser")


def _safe_text(val: Any) -> str:
    if val is None:
        return ""
    return str(val).strip()


def _parse_datetime(entry: Dict[str, Any]) -> datetime:
    for key in ("published_parsed", "updated_parsed"):
        t = entry.get(key)
        if t:
            try:
                return datetime(*t[:6], tzinfo=timezone.utc)
            except Exception:
                pass
    return datetime.now(timezone.utc)


def scrape_rss_signals(cfg: Dict[str, Any], *, now: datetime) -> pd.DataFrame:
    _ensure_feedparser()
    feeds = [str(u).strip() for u in cfg.get("feeds", []) if str(u).strip()]
    if not feeds:
        return pd.DataFrame(columns=["signal_id", "trend_id", "platform", "text_snippet", "engagement_score", "timestamp", "country"])

    max_items = int(cfg.get("max_items_per_feed", 50))
    platform = cfg.get("platform", "fashion_rss")
    rows: List[Dict[str, Any]] = []

    for feed_url in feeds:
        parsed = feedparser.parse(feed_url)
        entries = parsed.entries or []
        for entry in entries[:max_items]:
            title = _safe_text(entry.get("title"))
            summary = _safe_text(entry.get("summary"))
            link = _safe_text(entry.get("link"))
            text = " ".join([t for t in [title, summary] if t])
            if not text:
                continue
            ts = _parse_datetime(entry)
            trend_id = f"rss:{title.lower().strip().replace(' ', '-')}" if title else f"rss:{hash(link)}"
            rows.append(
                {
                    "signal_id": f"rss_{hash(link or title)}",
                    "trend_id": trend_id,
                    "platform": platform,
                    "text_snippet": text,
                    "engagement_score": 1.0,
                    "timestamp": ts or now,
                    "country": None,
                }
            )

    return pd.DataFrame(rows)
