from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import requests
import pandas as pd

try:
    import spacy
    from spacy.language import Language
    from spacy.tokens import Doc
except Exception:  # pragma: no cover - optional dependency
    spacy = None  # type: ignore[assignment]
    Language = Any  # type: ignore[misc,assignment]
    Doc = Any  # type: ignore[misc,assignment]


YOUTUBE_SEARCH_URL = "https://www.googleapis.com/youtube/v3/search"
YOUTUBE_VIDEOS_URL = "https://www.googleapis.com/youtube/v3/videos"


def _require_api_key(cfg: Dict[str, Any]) -> str:
    api_key = cfg.get("api_key")
    if not api_key:
        raise ValueError("YouTube API key missing. Set sources.youtube.api_key in configs/pipeline.yaml.")
    return str(api_key).strip()


def _parse_dt(val: str | None) -> datetime:
    if not val:
        return datetime.now(timezone.utc)
    try:
        return datetime.fromisoformat(val.replace("Z", "+00:00"))
    except Exception:
        return datetime.now(timezone.utc)


_SPACY_CACHE: dict[str, Language] = {}


def _get_spacy(model: str) -> Optional[Language]:
    if spacy is None:
        return None
    if model not in _SPACY_CACHE:
        _SPACY_CACHE[model] = spacy.load(model)
    return _SPACY_CACHE[model]


def _normalize_phrase(text: str, max_words: int) -> str:
    tokens = [t for t in text.lower().split() if t.isalnum() or t.replace("-", "").isalnum()]
    tokens = [t.strip("-") for t in tokens if t.strip("-")]
    if max_words > 0:
        tokens = tokens[:max_words]
    return "-".join(tokens)


def _pick_trend_phrase(
    text: str,
    *,
    fashion_terms: set[str],
    spacy_model: str,
    max_words: int,
) -> Optional[str]:
    nlp = _get_spacy(spacy_model)
    if not nlp:
        return None
    doc: Doc = nlp(text)
    for chunk in doc.noun_chunks:
        phrase = chunk.text.strip()
        if not phrase:
            continue
        if fashion_terms:
            if not any(t in fashion_terms for t in phrase.lower().split()):
                continue
        normalized = _normalize_phrase(phrase, max_words=max_words)
        if normalized:
            return normalized
    return None


def _video_stats(api_key: str, video_ids: List[str]) -> Dict[str, Dict[str, Any]]:
    stats: Dict[str, Dict[str, Any]] = {}
    if not video_ids:
        return stats
    params = {
        "part": "statistics",
        "id": ",".join(video_ids),
        "key": api_key,
    }
    resp = requests.get(YOUTUBE_VIDEOS_URL, params=params, timeout=20)
    resp.raise_for_status()
    data = resp.json()
    for item in data.get("items", []):
        vid = item.get("id")
        stats[vid] = item.get("statistics", {})
    return stats


def scrape_youtube_signals(cfg: Dict[str, Any], *, now: datetime) -> pd.DataFrame:
    api_key = _require_api_key(cfg)
    queries = [str(q).strip() for q in cfg.get("queries", []) if str(q).strip()]
    if not queries:
        return pd.DataFrame(columns=["signal_id", "trend_id", "platform", "text_snippet", "engagement_score", "timestamp", "country"])

    region_code = cfg.get("region_code", "US")
    published_after = cfg.get("published_after")
    published_after_days = cfg.get("published_after_days")
    if not published_after and published_after_days:
        days = int(published_after_days)
        published_after = (now - pd.Timedelta(days=days)).strftime("%Y-%m-%dT%H:%M:%SZ")
    max_results = int(cfg.get("max_results_per_query", 20))
    order = cfg.get("order", "relevance")
    trend_id_mode = cfg.get("trend_id_mode", "fashion_phrase")
    max_phrase_words = int(cfg.get("max_phrase_words", 5))
    fashion_terms = set([str(t).strip().lower() for t in cfg.get("fashion_terms", []) if str(t).strip()])
    spacy_model = cfg.get("spacy_model", "en_core_web_md")
    rows: List[Dict[str, Any]] = []

    for q in queries:
        params = {
            "part": "snippet",
            "type": "video",
            "q": q,
            "regionCode": region_code,
            "maxResults": max_results,
            "order": order,
            "key": api_key,
        }
        if published_after:
            params["publishedAfter"] = published_after
        resp = requests.get(YOUTUBE_SEARCH_URL, params=params, timeout=20)
        resp.raise_for_status()
        data = resp.json()
        items = data.get("items", [])
        video_ids = [i.get("id", {}).get("videoId") for i in items if i.get("id", {}).get("videoId")]
        stats = _video_stats(api_key, video_ids)
        for item in items:
            vid = item.get("id", {}).get("videoId")
            snippet = item.get("snippet", {}) or {}
            title = str(snippet.get("title") or "").strip()
            desc = str(snippet.get("description") or "").strip()
            published_at = _parse_dt(snippet.get("publishedAt"))
            stat = stats.get(vid, {})
            views = float(stat.get("viewCount", 0) or 0)
            likes = float(stat.get("likeCount", 0) or 0)
            comments = float(stat.get("commentCount", 0) or 0)
            engagement = views + 2.0 * likes + 3.0 * comments
            if not title:
                continue
            trend_phrase = None
            if trend_id_mode == "fashion_phrase":
                trend_phrase = _pick_trend_phrase(
                    f"{title} {desc}",
                    fashion_terms=fashion_terms,
                    spacy_model=spacy_model,
                    max_words=max_phrase_words,
                )
            if not trend_phrase:
                trend_phrase = _normalize_phrase(title, max_words=max_phrase_words)
            rows.append(
                {
                    "signal_id": f"yt_{vid}",
                    "trend_id": f"yt:{trend_phrase}",
                    "platform": "youtube",
                    "text_snippet": " ".join([t for t in [title, desc] if t]),
                    "engagement_score": engagement,
                    "timestamp": published_at,
                    "country": region_code,
                }
            )

    return pd.DataFrame(rows)
