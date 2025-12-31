from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

try:
    import torch
    import open_clip
    from PIL import Image
except Exception:  # pragma: no cover - optional dependency
    torch = None  # type: ignore[assignment]
    open_clip = None  # type: ignore[assignment]
    Image = None  # type: ignore[assignment]


def _ensure_vision_deps() -> None:
    if torch is None or open_clip is None or Image is None:
        raise ImportError(
            "Image tagging deps missing. Install with: pip install torch torchvision open_clip_torch pillow"
        )


def _slugify(s: str) -> str:
    return "-".join([t for t in s.lower().split() if t])


def _dedupe_labels(labels: List[str]) -> List[str]:
    seen = set()
    out = []
    for lbl in labels:
        t = lbl.strip()
        if not t:
            continue
        low = t.lower()
        if low in seen:
            continue
        seen.add(low)
        out.append(t)
    return out


def _load_labels_from_path(path: str | None) -> List[str]:
    if not path:
        return []
    p = Path(path)
    if not p.exists():
        return []
    return [line.strip() for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def _load_clip(model_name: str, pretrained: str):
    model, _, preprocess = open_clip.create_model_and_transforms(model_name, pretrained=pretrained)
    tokenizer = open_clip.get_tokenizer(model_name)
    model.eval()
    return model, preprocess, tokenizer


def _encode_text(model, tokenizer, labels: List[str]) -> torch.Tensor:
    tokens = tokenizer(labels)
    with torch.no_grad():
        feats = model.encode_text(tokens)
    feats = feats / feats.norm(dim=-1, keepdim=True)
    return feats


def _encode_image(model, preprocess, img_path: Path) -> Optional[torch.Tensor]:
    try:
        img = Image.open(img_path).convert("RGB")
    except Exception:
        return None
    with torch.no_grad():
        img_t = preprocess(img).unsqueeze(0)
        feats = model.encode_image(img_t)
    feats = feats / feats.norm(dim=-1, keepdim=True)
    return feats


def scrape_image_folder_signals(cfg: Dict[str, Any], *, now: datetime) -> pd.DataFrame:
    _ensure_vision_deps()
    root = Path(cfg.get("root_dir", "data/images"))
    pattern = cfg.get("glob", "**/*.jpg")
    max_images = int(cfg.get("max_images", 200))
    country = cfg.get("country")
    platform = cfg.get("platform", "image_folder")
    model_name = cfg.get("clip_model", "ViT-B-32")
    pretrained = cfg.get("clip_pretrained", "openai")
    top_k = int(cfg.get("clip_top_k", 3))
    labels = _dedupe_labels([str(l) for l in cfg.get("labels", [])])
    labels_path = cfg.get("labels_path")
    if labels_path:
        labels = _dedupe_labels(labels + _load_labels_from_path(labels_path))

    if not root.exists():
        return pd.DataFrame(columns=["signal_id", "trend_id", "platform", "text_snippet", "engagement_score", "timestamp", "country"])
    if not labels:
        raise ValueError("No image labels provided. Set sources.image_folder.labels in configs/pipeline.yaml.")

    model, preprocess, tokenizer = _load_clip(model_name, pretrained)
    text_feats = _encode_text(model, tokenizer, labels)

    rows: List[Dict[str, Any]] = []
    images = list(root.glob(pattern))
    for img_path in images[:max_images]:
        img_feat = _encode_image(model, preprocess, img_path)
        if img_feat is None:
            continue
        sims = (img_feat @ text_feats.T).squeeze(0)
        topk = torch.topk(sims, k=min(top_k, len(labels)))
        top_labels = [labels[i] for i in topk.indices.tolist()]
        top_score = float(topk.values[0].item()) if len(topk.values) > 0 else 0.0
        trend_label = top_labels[0] if top_labels else "unknown"
        ts = datetime.fromtimestamp(img_path.stat().st_mtime, tz=timezone.utc)
        rows.append(
            {
                "signal_id": f"img_{img_path.name}",
                "trend_id": f"img:{_slugify(trend_label)}",
                "platform": platform,
                "text_snippet": "; ".join(top_labels),
                "engagement_score": max(0.0, top_score),
                "timestamp": ts,
                "country": country,
            }
        )

    return pd.DataFrame(rows)
