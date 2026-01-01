from __future__ import annotations

import hashlib
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import pandas as pd
import requests

try:
    import snscrape.modules.twitter as sntwitter
except Exception:  # pragma: no cover - optional dependency
    sntwitter = None  # type: ignore[assignment]
try:
    import feedparser
except Exception:  # pragma: no cover - optional dependency
    feedparser = None  # type: ignore[assignment]

from ftp.sources.image_folder import (
    _dedupe_labels,
    _encode_image,
    _encode_text,
    _ensure_vision_deps,
    _load_labels_from_path,
    _load_clip,
    _slugify,
)


STOPWORDS = {
    "a",
    "an",
    "the",
    "and",
    "or",
    "but",
    "for",
    "to",
    "of",
    "in",
    "on",
    "with",
    "without",
    "by",
    "from",
    "is",
    "are",
    "was",
    "were",
    "be",
    "been",
    "this",
    "that",
    "these",
    "those",
    "it",
    "its",
    "as",
    "at",
    "if",
    "not",
    "your",
    "my",
    "our",
    "their",
}


IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".webp")
NITTER_INSTANCES = [
    "https://nitter.net",
    "https://nitter.privacydev.net",
    "https://nitter.fdn.fr",
    "https://nitter.1d4.us",
    "https://nitter.cz",
]


def _apply_file_timestamp(path: Path, ts: datetime) -> None:
    try:
        epoch = ts.timestamp()
        os.utime(path, (epoch, epoch))
    except Exception:
        return


def _ensure_snscrape() -> None:
    if sntwitter is None:
        raise ImportError("snscrape is not installed. Install with: pip install snscrape")


def _ensure_feedparser() -> None:
    if feedparser is None:
        raise ImportError("feedparser is not installed. Install with: pip install feedparser")


def _extract_keywords(text: str, min_len: int, max_keywords: int) -> List[str]:
    tokens = re.findall(r"[A-Za-z]+", text.lower())
    seen = set()
    out = []
    for t in tokens:
        if t in STOPWORDS or len(t) < min_len:
            continue
        if t not in seen:
            seen.add(t)
            out.append(t)
        if len(out) >= max_keywords:
            break
    return out


def _extract_hashtags(text: str) -> List[str]:
    return [t.lower().lstrip("#") for t in re.findall(r"#\\w+", text or "")]


def _compose_query(
    base: str,
    *,
    since: Optional[str],
    lang: Optional[str],
    include_retweets: bool,
    include_replies: bool,
) -> str:
    parts = [base]
    if since:
        parts.append(f"since:{since}")
    if lang:
        parts.append(f"lang:{lang}")
    if not include_retweets:
        parts.append("-filter:retweets")
    if not include_replies:
        parts.append("-filter:replies")
    return " ".join([p for p in parts if p])


def _iter_tweets(query: str, limit: int) -> Iterable[Any]:
    _ensure_snscrape()
    scraper = sntwitter.TwitterSearchScraper(query)
    for idx, tweet in enumerate(scraper.get_items()):
        if limit > 0 and idx >= limit:
            break
        yield tweet


def _tweet_engagement(tweet: Any) -> float:
    likes = float(getattr(tweet, "likeCount", 0) or 0)
    rts = float(getattr(tweet, "retweetCount", 0) or 0)
    replies = float(getattr(tweet, "replyCount", 0) or 0)
    quotes = float(getattr(tweet, "quoteCount", 0) or 0)
    return likes + 2.0 * rts + 3.0 * replies + 1.5 * quotes


def _tweet_timestamp(tweet: Any) -> datetime:
    ts = getattr(tweet, "date", None)
    if isinstance(ts, datetime):
        return ts.astimezone(timezone.utc)
    return datetime.now(timezone.utc)


def _iter_media_urls(tweet: Any) -> List[str]:
    urls: List[str] = []
    media_items = getattr(tweet, "media", None)
    if not media_items:
        return urls
    for item in media_items:
        cls_name = getattr(item, "__class__", type("x", (), {})).__name__.lower()
        if "photo" not in cls_name:
            continue
        url = getattr(item, "fullUrl", None) or getattr(item, "url", None)
        if isinstance(url, str) and url:
            urls.append(url)
    return urls


def _download_image(session: requests.Session, url: str, out_dir: Path, timeout: int) -> Optional[Path]:
    ext = Path(url.split("?")[0]).suffix.lower()
    if ext not in IMAGE_EXTS:
        ext = ".jpg"
    name = hashlib.sha1(url.encode("utf-8")).hexdigest() + ext
    path = out_dir / name
    if path.exists():
        return path
    try:
        resp = session.get(url, timeout=timeout, stream=True)
        resp.raise_for_status()
        content_type = resp.headers.get("Content-Type", "").lower()
        if "image" not in content_type:
            return None
        out_dir.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as f:
            for chunk in resp.iter_content(chunk_size=65536):
                if chunk:
                    f.write(chunk)
        return path
    except Exception:
        return None


def _parse_nitter_datetime(entry: Any) -> datetime:
    for key in ("published_parsed", "updated_parsed"):
        t = getattr(entry, key, None) or entry.get(key)
        if t:
            try:
                return datetime(*t[:6], tzinfo=timezone.utc)
            except Exception:
                pass
    return datetime.now(timezone.utc)


def _extract_image_urls_from_html(html: str) -> List[str]:
    if not html:
        return []
    return [m.group(0) for m in re.finditer(r"https?://[^\s\"']+\.(?:jpg|jpeg|png|webp)", html, re.I)]


def _fetch_nitter_entries(path: str) -> List[Any]:
    _ensure_feedparser()
    for base in NITTER_INSTANCES:
        url = f"{base}{path}"
        try:
            parsed = feedparser.parse(url)
        except Exception:
            continue
        entries = parsed.entries or []
        if entries:
            return entries
    return []


def scrape_twitter_signals(cfg: Dict[str, Any], *, now: datetime) -> pd.DataFrame:
    use_nitter = bool(cfg.get("use_nitter", True))
    use_snscrape = bool(cfg.get("use_snscrape", True))
    accounts = [str(a).strip().lstrip("@") for a in cfg.get("accounts", []) if str(a).strip()]
    queries = [str(q).strip() for q in cfg.get("queries", []) if str(q).strip()]
    max_per_account = int(cfg.get("max_tweets_per_account", 50))
    max_per_query = int(cfg.get("max_tweets_per_query", 50))
    since_days = cfg.get("since_days")
    lang = cfg.get("lang", "en")
    include_retweets = bool(cfg.get("include_retweets", False))
    include_replies = bool(cfg.get("include_replies", False))
    trend_id_mode = cfg.get("trend_id_mode", "keywords")
    keyword_min_len = int(cfg.get("keyword_min_len", 4))
    keyword_max = int(cfg.get("keyword_max", 2))
    platform = cfg.get("platform", "twitter")

    since = None
    if since_days:
        since = (now - pd.Timedelta(days=int(since_days))).strftime("%Y-%m-%d")

    rows: List[Dict[str, Any]] = []
    seen_ids = set()
    snscrape_failed = False

    if use_snscrape and sntwitter is not None:
        try:
            for account in accounts:
                query = _compose_query(
                    f"from:{account}",
                    since=since,
                    lang=lang,
                    include_retweets=include_retweets,
                    include_replies=include_replies,
                )
                for tweet in _iter_tweets(query, max_per_account):
                    tweet_id = getattr(tweet, "id", None)
                    if tweet_id in seen_ids:
                        continue
                    seen_ids.add(tweet_id)
                    content = str(getattr(tweet, "content", "") or "").strip()
                    if not content:
                        continue
                    hashtags = _extract_hashtags(content)
                    if trend_id_mode == "hashtags" and hashtags:
                        trend_label = "-".join(hashtags[:keyword_max])
                    else:
                        keywords = _extract_keywords(content, min_len=keyword_min_len, max_keywords=keyword_max)
                        trend_label = "-".join(keywords) if keywords else "general"
                    rows.append(
                        {
                            "signal_id": f"tw_{tweet_id}",
                            "trend_id": f"tw:{trend_label}",
                            "platform": platform,
                            "text_snippet": content,
                            "engagement_score": _tweet_engagement(tweet),
                            "timestamp": _tweet_timestamp(tweet),
                            "country": None,
                        }
                    )

            for q in queries:
                query = _compose_query(
                    q,
                    since=since,
                    lang=lang,
                    include_retweets=include_retweets,
                    include_replies=include_replies,
                )
                for tweet in _iter_tweets(query, max_per_query):
                    tweet_id = getattr(tweet, "id", None)
                    if tweet_id in seen_ids:
                        continue
                    seen_ids.add(tweet_id)
                    content = str(getattr(tweet, "content", "") or "").strip()
                    if not content:
                        continue
                    hashtags = _extract_hashtags(content)
                    if trend_id_mode == "hashtags" and hashtags:
                        trend_label = "-".join(hashtags[:keyword_max])
                    else:
                        keywords = _extract_keywords(content, min_len=keyword_min_len, max_keywords=keyword_max)
                        trend_label = "-".join(keywords) if keywords else "general"
                    rows.append(
                        {
                            "signal_id": f"tw_{tweet_id}",
                            "trend_id": f"tw:{trend_label}",
                            "platform": platform,
                            "text_snippet": content,
                            "engagement_score": _tweet_engagement(tweet),
                            "timestamp": _tweet_timestamp(tweet),
                            "country": None,
                        }
                    )
        except Exception:
            snscrape_failed = True
    else:
        snscrape_failed = True

    if snscrape_failed and use_nitter:
        for account in accounts:
            entries = _fetch_nitter_entries(f"/{account}/rss")
            for entry in entries[:max_per_account]:
                link = entry.get("link") or ""
                content = str(entry.get("title") or entry.get("summary") or "").strip()
                if not content:
                    continue
                hashtags = _extract_hashtags(content)
                if trend_id_mode == "hashtags" and hashtags:
                    trend_label = "-".join(hashtags[:keyword_max])
                else:
                    keywords = _extract_keywords(content, min_len=keyword_min_len, max_keywords=keyword_max)
                    trend_label = "-".join(keywords) if keywords else "general"
                rows.append(
                    {
                        "signal_id": f"tw_{hash(link or content)}",
                        "trend_id": f"tw:{trend_label}",
                        "platform": platform,
                        "text_snippet": content,
                        "engagement_score": 1.0,
                        "timestamp": _parse_nitter_datetime(entry),
                        "country": None,
                    }
                )

        for q in queries:
            q_encoded = requests.utils.quote(q, safe="")
            entries = _fetch_nitter_entries(f"/search/rss?f=tweets&q={q_encoded}")
            for entry in entries[:max_per_query]:
                link = entry.get("link") or ""
                content = str(entry.get("title") or entry.get("summary") or "").strip()
                if not content:
                    continue
                hashtags = _extract_hashtags(content)
                if trend_id_mode == "hashtags" and hashtags:
                    trend_label = "-".join(hashtags[:keyword_max])
                else:
                    keywords = _extract_keywords(content, min_len=keyword_min_len, max_keywords=keyword_max)
                    trend_label = "-".join(keywords) if keywords else "general"
                rows.append(
                    {
                        "signal_id": f"tw_{hash(link or content)}",
                        "trend_id": f"tw:{trend_label}",
                        "platform": platform,
                        "text_snippet": content,
                        "engagement_score": 1.0,
                        "timestamp": _parse_nitter_datetime(entry),
                        "country": None,
                    }
                )

    if not rows:
        return pd.DataFrame(
            columns=["signal_id", "trend_id", "platform", "text_snippet", "engagement_score", "timestamp", "country"]
        )
    return pd.DataFrame(rows)


def scrape_twitter_image_signals(cfg: Dict[str, Any], *, now: datetime) -> pd.DataFrame:
    _ensure_vision_deps()
    use_nitter = bool(cfg.get("use_nitter", True))
    use_snscrape = bool(cfg.get("use_snscrape", True))
    accounts = [str(a).strip().lstrip("@") for a in cfg.get("accounts", []) if str(a).strip()]
    queries = [str(q).strip() for q in cfg.get("queries", []) if str(q).strip()]
    max_per_account = int(cfg.get("max_tweets_per_account", 50))
    max_per_query = int(cfg.get("max_tweets_per_query", 50))
    since_days = cfg.get("since_days")
    lang = cfg.get("lang", "en")
    include_retweets = bool(cfg.get("include_retweets", False))
    include_replies = bool(cfg.get("include_replies", False))
    download_dir = Path(cfg.get("download_dir", "data/aux/twitter_images"))
    max_images = int(cfg.get("max_images", 200))
    image_timeout = int(cfg.get("image_timeout", 20))
    platform = cfg.get("platform", "twitter_images")
    country = cfg.get("country")
    model_name = cfg.get("clip_model", "ViT-B-32")
    pretrained = cfg.get("clip_pretrained", "openai")
    top_k = int(cfg.get("clip_top_k", 3))
    labels = _dedupe_labels([str(l) for l in cfg.get("labels", [])])
    labels_path = cfg.get("labels_path")
    if labels_path:
        labels = _dedupe_labels(labels + _load_labels_from_path(labels_path))

    if not labels:
        raise ValueError("No image labels provided. Set sources.twitter_images.labels in configs/pipeline.yaml.")

    since = None
    if since_days:
        since = (now - pd.Timedelta(days=int(since_days))).strftime("%Y-%m-%d")

    model, preprocess, tokenizer = _load_clip(model_name, pretrained)
    text_feats = _encode_text(model, tokenizer, labels)

    session = requests.Session()
    rows: List[Dict[str, Any]] = []
    seen_ids = set()
    seen_urls = set()
    snscrape_failed = False

    def _handle_tweet(tweet: Any) -> None:
        nonlocal rows
        if len(rows) >= max_images:
            return
        tweet_id = getattr(tweet, "id", None)
        if tweet_id in seen_ids:
            return
        seen_ids.add(tweet_id)
        content = str(getattr(tweet, "content", "") or "").strip()
        ts = _tweet_timestamp(tweet)
        engagement = _tweet_engagement(tweet)
        for url in _iter_media_urls(tweet):
            if len(rows) >= max_images:
                break
            if url in seen_urls:
                continue
            seen_urls.add(url)
            img_path = _download_image(session, url, out_dir=download_dir, timeout=image_timeout)
            if img_path is None:
                continue
            _apply_file_timestamp(img_path, ts)
            img_feat = _encode_image(model, preprocess, img_path)
            if img_feat is None:
                continue
            sims = (img_feat @ text_feats.T).squeeze(0)
            topk = sims.topk(k=min(top_k, len(labels)))
            top_labels = [labels[i] for i in topk.indices.tolist()]
            top_score = float(topk.values[0].item()) if len(topk.values) > 0 else 0.0
            trend_label = top_labels[0] if top_labels else "unknown"
            rows.append(
                {
                    "signal_id": f"twimg_{tweet_id}",
                    "trend_id": f"twimg:{_slugify(trend_label)}",
                    "platform": platform,
                    "text_snippet": " | ".join([t for t in [content, "; ".join(top_labels)] if t]),
                    "engagement_score": max(0.0, engagement) + max(0.0, top_score),
                    "timestamp": ts,
                    "country": country,
                }
            )

    if use_snscrape and sntwitter is not None:
        try:
            for account in accounts:
                query = _compose_query(
                    f"from:{account}",
                    since=since,
                    lang=lang,
                    include_retweets=include_retweets,
                    include_replies=include_replies,
                )
                for tweet in _iter_tweets(query, max_per_account):
                    _handle_tweet(tweet)
                    if len(rows) >= max_images:
                        break

            for q in queries:
                query = _compose_query(
                    q,
                    since=since,
                    lang=lang,
                    include_retweets=include_retweets,
                    include_replies=include_replies,
                )
                for tweet in _iter_tweets(query, max_per_query):
                    _handle_tweet(tweet)
                    if len(rows) >= max_images:
                        break
        except Exception:
            snscrape_failed = True
    else:
        snscrape_failed = True

    if snscrape_failed and use_nitter:
        for account in accounts:
            entries = _fetch_nitter_entries(f"/{account}/rss")
            for entry in entries[:max_per_account]:
                if len(rows) >= max_images:
                    break
                content = str(entry.get("title") or entry.get("summary") or "").strip()
                if not content:
                    continue
                html = str(entry.get("summary") or "")
                for url in _extract_image_urls_from_html(html):
                    if len(rows) >= max_images:
                        break
                    if url in seen_urls:
                        continue
                    seen_urls.add(url)
                    img_path = _download_image(session, url, out_dir=download_dir, timeout=image_timeout)
                    if img_path is None:
                        continue
                    _apply_file_timestamp(img_path, _parse_nitter_datetime(entry))
                    img_feat = _encode_image(model, preprocess, img_path)
                    if img_feat is None:
                        continue
                    sims = (img_feat @ text_feats.T).squeeze(0)
                    topk = sims.topk(k=min(top_k, len(labels)))
                    top_labels = [labels[i] for i in topk.indices.tolist()]
                    top_score = float(topk.values[0].item()) if len(topk.values) > 0 else 0.0
                    trend_label = top_labels[0] if top_labels else "unknown"
                    rows.append(
                        {
                            "signal_id": f"twimg_{hash(url)}",
                            "trend_id": f"twimg:{_slugify(trend_label)}",
                            "platform": platform,
                            "text_snippet": " | ".join([t for t in [content, "; ".join(top_labels)] if t]),
                            "engagement_score": max(0.0, top_score),
                            "timestamp": _parse_nitter_datetime(entry),
                            "country": country,
                        }
                    )

        for q in queries:
            q_encoded = requests.utils.quote(q, safe="")
            entries = _fetch_nitter_entries(f"/search/rss?f=tweets&q={q_encoded}")
            for entry in entries[:max_per_query]:
                if len(rows) >= max_images:
                    break
                content = str(entry.get("title") or entry.get("summary") or "").strip()
                if not content:
                    continue
                html = str(entry.get("summary") or "")
                for url in _extract_image_urls_from_html(html):
                    if len(rows) >= max_images:
                        break
                    if url in seen_urls:
                        continue
                    seen_urls.add(url)
                    img_path = _download_image(session, url, out_dir=download_dir, timeout=image_timeout)
                    if img_path is None:
                        continue
                    _apply_file_timestamp(img_path, _parse_nitter_datetime(entry))
                    img_feat = _encode_image(model, preprocess, img_path)
                    if img_feat is None:
                        continue
                    sims = (img_feat @ text_feats.T).squeeze(0)
                    topk = sims.topk(k=min(top_k, len(labels)))
                    top_labels = [labels[i] for i in topk.indices.tolist()]
                    top_score = float(topk.values[0].item()) if len(topk.values) > 0 else 0.0
                    trend_label = top_labels[0] if top_labels else "unknown"
                    rows.append(
                        {
                            "signal_id": f"twimg_{hash(url)}",
                            "trend_id": f"twimg:{_slugify(trend_label)}",
                            "platform": platform,
                            "text_snippet": " | ".join([t for t in [content, "; ".join(top_labels)] if t]),
                            "engagement_score": max(0.0, top_score),
                            "timestamp": _parse_nitter_datetime(entry),
                            "country": country,
                        }
                    )

    if not rows:
        return pd.DataFrame(
            columns=["signal_id", "trend_id", "platform", "text_snippet", "engagement_score", "timestamp", "country"]
        )
    return pd.DataFrame(rows)
