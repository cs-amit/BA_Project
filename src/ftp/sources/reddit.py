from __future__ import annotations

from datetime import datetime, timezone
import re
import time
from typing import Any, Dict, List, Optional

import requests
import pandas as pd


DEFAULT_USER_AGENT = "fashion-trend-predictor/0.1 (by u/your-username)"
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


def _extract_keywords(title: str, min_len: int, max_keywords: int) -> List[str]:
    tokens = re.findall(r"[A-Za-z]+", title.lower())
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


def _fetch_top_comments(
    session: requests.Session,
    post_id: str,
    *,
    limit: int,
) -> List[str]:
    url = f"https://www.reddit.com/comments/{post_id}.json"
    params = {"limit": max(1, int(limit))}
    resp = session.get(url, params=params, timeout=20)
    resp.raise_for_status()
    data = resp.json()
    if not isinstance(data, list) or len(data) < 2:
        return []
    comments = data[1].get("data", {}).get("children", [])
    out = []
    for c in comments:
        body = c.get("data", {}).get("body")
        if body:
            out.append(body)
    return out


def _build_keyword_source_text(
    *,
    title: str,
    body: Optional[str],
    comments: List[str],
    keyword_source: str,
) -> str:
    if keyword_source == "title_body_comments":
        parts = [title, body or ""]
        parts.extend(comments)
        return " ".join(p for p in parts if p)
    if keyword_source == "title_body":
        return " ".join(p for p in [title, body or ""] if p)
    return title


def _build_rows(
    posts: List[Dict[str, Any]],
    trend_id_mode: str,
    keyword_min_len: int,
    keyword_max: int,
    keyword_source: str,
    include_body: bool,
    include_top_comments: bool,
    top_comments_limit: int,
    session: requests.Session,
) -> List[Dict[str, Any]]:
    rows = []
    for p in posts:
        title = p.get("title") or ""
        body = p.get("selftext") or ""
        subreddit = p.get("subreddit") or "unknown"
        post_id = p.get("id") or ""
        comments: List[str] = []
        if include_top_comments and post_id:
            try:
                comments = _fetch_top_comments(session, post_id, limit=top_comments_limit)
            except Exception:
                comments = []
        keyword_text = _build_keyword_source_text(
            title=title,
            body=body if include_body else "",
            comments=comments if include_top_comments else [],
            keyword_source=keyword_source,
        )
        if trend_id_mode == "keywords":
            keywords = _extract_keywords(keyword_text, min_len=keyword_min_len, max_keywords=keyword_max)
            trend_id = "kw:" + "-".join(keywords) if keywords else f"subreddit:{subreddit.lower()}"
        else:
            trend_id = f"subreddit:{subreddit.lower()}"

        created = p.get("created_utc")
        ts = datetime.fromtimestamp(created, tz=timezone.utc) if created else None

        snippet_parts = [title]
        if include_body and body:
            snippet_parts.append(body)
        if include_top_comments and comments:
            snippet_parts.extend(comments)
        text_snippet = "\n\n".join([s for s in snippet_parts if s])

        rows.append(
            {
                "signal_id": f"reddit_{p.get('id')}",
                "trend_id": trend_id,
                "platform": "reddit",
                "text_snippet": text_snippet,
                "engagement_score": float(p.get("score", 0)) + 0.2 * float(p.get("num_comments", 0)),
                "timestamp": ts,
                "country": None,
            }
        )
    return rows


def scrape_reddit_signals(cfg: Dict[str, Any], *, now: datetime) -> pd.DataFrame:
    subreddits = cfg.get("subreddits", ["fashion", "streetwear"])
    limit = int(cfg.get("limit_per_subreddit", 100))
    max_pages = int(cfg.get("max_pages", 1))
    sort = cfg.get("sort", "new")
    time_filter = cfg.get("time_filter", "week")
    include_nsfw = bool(cfg.get("include_nsfw", False))
    trend_id_mode = cfg.get("trend_id_mode", "subreddit")
    keyword_min_len = int(cfg.get("keyword_min_len", 4))
    keyword_max = int(cfg.get("keyword_max", 2))
    user_agent = cfg.get("user_agent", DEFAULT_USER_AGENT)
    keyword_source = cfg.get("keyword_source", "title")
    include_body = bool(cfg.get("include_body", False))
    include_top_comments = bool(cfg.get("include_top_comments", False))
    top_comments_limit = int(cfg.get("top_comments_limit", 5))
    request_sleep_seconds = float(cfg.get("request_sleep_seconds", 1))
    max_retries = int(cfg.get("max_retries", 2))
    retry_wait_seconds = float(cfg.get("retry_wait_seconds", 5))
    skip_on_error = bool(cfg.get("skip_on_error", True))
    request_timeout = float(cfg.get("request_timeout", 20))

    session = requests.Session()
    session.headers.update({"User-Agent": user_agent})

    all_posts: List[Dict[str, Any]] = []
    for sub in subreddits:
        after = None
        for _ in range(max_pages):
            url = f"https://www.reddit.com/r/{sub}/{sort}.json"
            params = {"limit": limit, "t": time_filter}
            if after:
                params["after"] = after
            resp = None
            for attempt in range(max_retries + 1):
                try:
                    resp = session.get(url, params=params, timeout=request_timeout)
                except requests.RequestException:
                    if attempt < max_retries:
                        time.sleep(retry_wait_seconds * (2**attempt))
                        continue
                    if skip_on_error:
                        resp = None
                        break
                    raise
                if resp.status_code == 429:
                    if attempt < max_retries:
                        time.sleep(retry_wait_seconds * (2**attempt))
                        continue
                    if skip_on_error:
                        resp = None
                        break
                resp.raise_for_status()
                break
            if resp is None:
                break
            if request_sleep_seconds > 0:
                time.sleep(request_sleep_seconds)
            data = resp.json().get("data", {})
            children = data.get("children", [])
            posts = [c.get("data", {}) for c in children]
            if not include_nsfw:
                posts = [p for p in posts if not p.get("over_18")]
            all_posts.extend(posts)
            after = data.get("after")
        if not after:
            break

    rows = _build_rows(
        all_posts,
        trend_id_mode=trend_id_mode,
        keyword_min_len=keyword_min_len,
        keyword_max=keyword_max,
        keyword_source=keyword_source,
        include_body=include_body,
        include_top_comments=include_top_comments,
        top_comments_limit=top_comments_limit,
        session=session,
    )
    if not rows:
        return pd.DataFrame(
            columns=["signal_id", "trend_id", "platform", "text_snippet", "engagement_score", "timestamp", "country"]
        )
    return pd.DataFrame(rows)
