from __future__ import annotations

import hashlib
import os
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


def _download_image(session: requests.Session, url: str, out_dir: Path, timeout: int) -> Optional[Path]:
    ext = Path(url.split("?")[0]).suffix.lower()
    if not ext:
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


def _apply_file_timestamp(path: Path, ts: datetime) -> None:
    try:
        epoch = ts.timestamp()
        os.utime(path, (epoch, epoch))
    except Exception:
        return


def scrape_flickr_public_signals(cfg: Dict[str, Any], *, now: datetime) -> pd.DataFrame:
    _ensure_vision_deps()
    tags = cfg.get("tags", ["fashion"])
    tagmode = cfg.get("tagmode", "all")
    lang = cfg.get("lang", "en-us")
    max_images = int(cfg.get("max_images", 200))
    download_dir = Path(cfg.get("download_dir", "data/aux/flickr_images"))
    image_timeout = int(cfg.get("image_timeout", 20))
    country = cfg.get("country")
    platform = cfg.get("platform", "flickr_public")
    model_name = cfg.get("clip_model", "ViT-B-32")
    pretrained = cfg.get("clip_pretrained", "openai")
    top_k = int(cfg.get("clip_top_k", 3))
    labels = _dedupe_labels([str(l) for l in cfg.get("labels", [])])
    labels_path = cfg.get("labels_path")
    if labels_path:
        labels = _dedupe_labels(labels + _load_labels_from_path(labels_path))

    if not labels:
        raise ValueError("No image labels provided. Set sources.flickr_public.labels in configs/pipeline.yaml.")

    model, preprocess, tokenizer = _load_clip(model_name, pretrained)
    text_feats = _encode_text(model, tokenizer, labels)

    params = {
        "tags": ",".join([str(t).strip() for t in tags]),
        "tagmode": tagmode,
        "format": "json",
        "nojsoncallback": 1,
        "lang": lang,
    }
    feed_url = cfg.get("url", "https://www.flickr.com/services/feeds/photos_public.gne")

    session = requests.Session()
    try:
        resp = session.get(feed_url, params=params, timeout=20)
        resp.raise_for_status()
        data = resp.json()
        items = data.get("items", [])
    except Exception:
        return pd.DataFrame(
            columns=[
                "signal_id",
                "trend_id",
                "platform",
                "text_snippet",
                "engagement_score",
                "timestamp",
                "country",
            ]
        )

    rows: List[Dict[str, Any]] = []
    for item in items[:max_images]:
        media = item.get("media", {}) or {}
        img_url = media.get("m")
        if not img_url:
            continue
        published = item.get("published")
        ts = datetime.fromisoformat(published.replace("Z", "+00:00")) if published else now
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
        title = str(item.get("title") or "").strip()
        trend_label = top_labels[0] if top_labels else "unknown"
        rows.append(
            {
                "signal_id": f"fl_{hash(img_url)}",
                "trend_id": f"fl:{_slugify(trend_label)}",
                "platform": platform,
                "text_snippet": " | ".join([t for t in [title, "; ".join(top_labels)] if t]),
                "engagement_score": max(0.0, top_score),
                "timestamp": ts,
                "country": country,
            }
        )

    if not rows:
        return pd.DataFrame(
            columns=[
                "signal_id",
                "trend_id",
                "platform",
                "text_snippet",
                "engagement_score",
                "timestamp",
                "country",
            ]
        )
    return pd.DataFrame(rows)
