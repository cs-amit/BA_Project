from __future__ import annotations

import hashlib
import html
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
import requests

from ftp.sources.image_folder import (
    _dedupe_labels,
    _encode_image,
    _encode_text,
    _ensure_vision_deps,
    _load_labels_from_path,
    _load_clip,
    _slugify,
)


DEFAULT_USER_AGENT = "fashion-trend-predictor/0.1 (by u/your-username)"
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".webp")


def _apply_file_timestamp(path: Path, ts: datetime) -> None:
    try:
        epoch = ts.timestamp()
        os.utime(path, (epoch, epoch))
    except Exception:
        return


def _extract_image_url(post: Dict[str, Any]) -> Optional[str]:
    url = post.get("url_overridden_by_dest") or post.get("url")
    if isinstance(url, str) and url.lower().endswith(IMAGE_EXTS):
        return url
    preview = post.get("preview", {}).get("images", [])
    if preview:
        source = preview[0].get("source", {}).get("url")
        if isinstance(source, str):
            return html.unescape(source)
    return None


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


def scrape_reddit_image_signals(cfg: Dict[str, Any], *, now: datetime) -> pd.DataFrame:
    _ensure_vision_deps()
    subreddits = cfg.get("subreddits", ["streetwear", "femalefashionadvice"])
    limit = int(cfg.get("limit_per_subreddit", 50))
    max_pages = int(cfg.get("max_pages", 1))
    sort = cfg.get("sort", "hot")
    time_filter = cfg.get("time_filter", "week")
    include_nsfw = bool(cfg.get("include_nsfw", False))
    user_agent = cfg.get("user_agent", DEFAULT_USER_AGENT)
    download_dir = Path(cfg.get("download_dir", "data/aux/reddit_images"))
    max_images = int(cfg.get("max_images", 200))
    image_timeout = int(cfg.get("image_timeout", 20))
    country = cfg.get("country")
    platform = cfg.get("platform", "reddit_images")
    model_name = cfg.get("clip_model", "ViT-B-32")
    pretrained = cfg.get("clip_pretrained", "openai")
    top_k = int(cfg.get("clip_top_k", 3))
    labels = _dedupe_labels([str(l) for l in cfg.get("labels", [])])
    labels_path = cfg.get("labels_path")
    if labels_path:
        labels = _dedupe_labels(labels + _load_labels_from_path(labels_path))
    request_sleep_seconds = float(cfg.get("request_sleep_seconds", 1))
    max_retries = int(cfg.get("max_retries", 2))
    retry_wait_seconds = float(cfg.get("retry_wait_seconds", 5))
    skip_on_error = bool(cfg.get("skip_on_error", True))
    request_timeout = float(cfg.get("request_timeout", 20))

    if not labels:
        raise ValueError("No image labels provided. Set sources.reddit_images.labels in configs/pipeline.yaml.")

    model, preprocess, tokenizer = _load_clip(model_name, pretrained)
    text_feats = _encode_text(model, tokenizer, labels)

    session = requests.Session()
    session.headers.update({"User-Agent": user_agent})
    rows: List[Dict[str, Any]] = []
    seen_urls = set()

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

            for p in posts:
                if len(rows) >= max_images:
                    break
                img_url = _extract_image_url(p)
                if not img_url or img_url in seen_urls:
                    continue
                seen_urls.add(img_url)
                created = p.get("created_utc")
                ts = datetime.fromtimestamp(created, tz=timezone.utc) if created else now
                img_path = _download_image(session, img_url, out_dir=download_dir, timeout=image_timeout)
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
                title = str(p.get("title") or "").strip()
                engagement = float(p.get("score", 0)) + 0.2 * float(p.get("num_comments", 0))
                trend_label = top_labels[0] if top_labels else "unknown"
                rows.append(
                    {
                        "signal_id": f"ri_{p.get('id')}",
                        "trend_id": f"ri:{_slugify(trend_label)}",
                        "platform": platform,
                        "text_snippet": " | ".join([t for t in [title, "; ".join(top_labels)] if t]),
                        "engagement_score": max(0.0, engagement) + max(0.0, top_score),
                        "timestamp": ts,
                        "country": country,
                    }
                )
            after = data.get("after")
            if not after or len(rows) >= max_images:
                break

    if not rows:
        return pd.DataFrame(
            columns=["signal_id", "trend_id", "platform", "text_snippet", "engagement_score", "timestamp", "country"]
        )
    return pd.DataFrame(rows)
