from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

try:
    import cv2
    import numpy as np
except Exception:  # pragma: no cover - optional dependency
    cv2 = None  # type: ignore[assignment]
    np = None  # type: ignore[assignment]

from ftp.sources.image_folder import (
    _dedupe_labels,
    _encode_image,
    _encode_text,
    _ensure_vision_deps,
    _load_labels_from_path,
    _load_clip,
)
from ftp.sources.mmfashion import load_mmfashion_predictor, predict_mmfashion


COLOR_PALETTE = {
    "black": (0, 0, 0),
    "white": (255, 255, 255),
    "gray": (128, 128, 128),
    "red": (220, 20, 60),
    "orange": (255, 140, 0),
    "yellow": (255, 215, 0),
    "green": (34, 139, 34),
    "blue": (30, 144, 255),
    "purple": (128, 0, 128),
    "pink": (255, 105, 180),
    "brown": (139, 69, 19),
    "beige": (245, 245, 220),
}

DEFAULT_PATTERN_KEYWORDS = [
    "stripe",
    "striped",
    "plaid",
    "check",
    "checked",
    "gingham",
    "polka",
    "dot",
    "floral",
    "animal",
    "leopard",
    "zebra",
    "camo",
    "camouflage",
    "paisley",
    "print",
    "printed",
]


def _ensure_opencv() -> None:
    if cv2 is None or np is None:
        raise ImportError("OpenCV not installed. Install with: pip install opencv-python")


def _dominant_color_name(img_path: Path, k: int = 3) -> Optional[str]:
    _ensure_opencv()
    img = cv2.imread(str(img_path))
    if img is None:
        return None
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    pixels = img.reshape((-1, 3)).astype(np.float32)
    if pixels.size == 0:
        return None
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)
    k = max(1, min(k, 5))
    _ret, labels, centers = cv2.kmeans(pixels, k, None, criteria, 3, cv2.KMEANS_PP_CENTERS)
    counts = np.bincount(labels.flatten())
    dominant = centers[int(counts.argmax())]
    return _nearest_palette_color(tuple(dominant))


def _nearest_palette_color(rgb: tuple[float, float, float]) -> str:
    best = None
    best_dist = None
    for name, ref in COLOR_PALETTE.items():
        dist = sum((rgb[i] - ref[i]) ** 2 for i in range(3))
        if best_dist is None or dist < best_dist:
            best_dist = dist
            best = name
    return best or "unknown"


def _pick_pattern(tags: List[str], keywords: List[str]) -> str:
    joined = " ".join(tags).lower()
    for kw in keywords:
        if kw in joined:
            return kw
    return "solid"


def _match_group(tags: List[str], group_terms: List[str]) -> str:
    tags_lower = [t.lower() for t in tags if t]
    for term in group_terms:
        t = term.lower()
        for tag in tags_lower:
            if t in tag:
                return term
    return "unknown"


def _select_attribute(
    grouped: Dict[str, str],
    tags: List[str],
    base_category: str,
    category_terms: List[str],
    *,
    priority: Optional[List[str]] = None,
) -> str:
    base_norm = base_category.lower().strip() if base_category else ""
    category_set = {t.lower().strip() for t in category_terms if t}
    for key in priority or []:
        val = grouped.get(key)
        if val and val != "unknown":
            val_norm = val.lower().strip()
            if val_norm == base_norm:
                continue
            if base_norm and (base_norm in val_norm or val_norm in base_norm):
                continue
            return val
    for tag in tags:
        t = str(tag).strip()
        t_norm = t.lower()
        if not t or t_norm == base_norm or t_norm in category_set:
            continue
        if base_norm and (base_norm in t_norm or t_norm in base_norm):
            continue
        return t
    return "unknown"


def build_image_features(cfg: Dict[str, Any], *, now: datetime) -> Tuple[pd.DataFrame, List[Any]]:
    root_cfg = cfg.get("root_dir", "data/aux/reddit_images")
    if isinstance(root_cfg, (list, tuple)):
        roots = [Path(p) for p in root_cfg]
    else:
        roots = [Path(root_cfg)]
    pattern = cfg.get("glob", ["**/*.jpg", "**/*.jpeg", "**/*.png"])
    max_images = int(cfg.get("max_images", 500))
    source_name = cfg.get("source_name", "image_source")

    if not any(root.exists() for root in roots):
        return pd.DataFrame(), []

    use_mmfashion = bool(cfg.get("use_mmfashion", True))
    use_clip = bool(cfg.get("use_clip", True))
    use_opencv = bool(cfg.get("use_opencv", True))
    save_embeddings = bool(cfg.get("save_clip_embeddings", False))
    if save_embeddings and np is None:
        raise ImportError("NumPy not available; cannot save clip embeddings.")
    pattern_keywords = cfg.get("pattern_keywords", DEFAULT_PATTERN_KEYWORDS)
    mmfashion_max_images = int(cfg.get("mmfashion_max_images", max_images))
    clean_unknown_features = bool(cfg.get("clean_unknown_features", True))
    clean_unknown_fields = cfg.get(
        "clean_unknown_fields",
        [
            "style",
            "category",
            "category_attr",
            "attribute",
            "pattern",
            "color",
            "fabric",
            "fit",
            "length",
            "neckline",
            "sleeve",
            "detail",
            "occasion",
            "aesthetic",
        ],
    )

    mm_cfg = cfg.get("mmfashion", {})
    clip_cfg = cfg.get("clip", {})
    color_k = int(cfg.get("color_k", 3))

    mm_model = None
    mm_attr_labels: List[str] = []
    mm_cate_labels: List[str] = []
    mm_use_cuda = False
    if use_mmfashion and mmfashion_max_images != 0:
        mm_model, mm_attr_labels, mm_cate_labels, mm_use_cuda = load_mmfashion_predictor(
            mm_cfg["config_path"],
            mm_cfg["checkpoint_path"],
            mm_cfg.get("device", "cuda:0"),
            attr_label_path=mm_cfg.get("attr_label_path") or mm_cfg.get("label_path"),
            cate_label_path=mm_cfg.get("cate_label_path"),
            backbone_pretrained_path=mm_cfg.get("backbone_pretrained_path"),
            allow_missing_pretrained=bool(mm_cfg.get("allow_missing_pretrained", True)),
        )

    clip_model = None
    clip_preprocess = None
    clip_labels: List[str] = []
    clip_text_feats = None
    if use_clip:
        _ensure_vision_deps()
        clip_labels = _dedupe_labels([str(l) for l in clip_cfg.get("labels", [])])
        labels_path = clip_cfg.get("labels_path")
        if labels_path:
            clip_labels = _dedupe_labels(clip_labels + _load_labels_from_path(labels_path))
        if not clip_labels:
            raise ValueError("No CLIP labels provided for image_trends.")
        clip_model, clip_preprocess, clip_tokenizer = _load_clip(
            clip_cfg.get("clip_model", "ViT-B-32"),
            clip_cfg.get("clip_pretrained", "openai"),
        )
        clip_text_feats = _encode_text(clip_model, clip_tokenizer, clip_labels)

    patterns = [pattern] if isinstance(pattern, str) else list(pattern)
    images: List[Path] = []
    for root in roots:
        if not root.exists():
            continue
        root_images: List[Path] = []
        for pat in patterns:
            root_images.extend(root.glob(pat))
        if not root_images and len(patterns) == 1 and isinstance(patterns[0], str) and patterns[0].lower().endswith("*.jpg"):
            for pat in ("**/*.jpeg", "**/*.png"):
                root_images.extend(root.glob(pat))
        images.extend(root_images)
    if images:
        images = sorted({str(p): p for p in images}.values(), key=lambda p: str(p))
    if max_images > 0:
        images = images[:max_images]

    rows = []
    embeddings: List[Any] = []
    mmfashion_count = 0
    for img_path in images:
        ts = datetime.fromtimestamp(img_path.stat().st_mtime, tz=timezone.utc)
        attrs: List[str] = []
        cate = None
        attr_score = 0.0
        cate_score = 0.0
        if use_mmfashion and mmfashion_count < mmfashion_max_images:
            attrs_scored, cates_scored = predict_mmfashion(
                mm_model,
                img_path,
                use_cuda=mm_use_cuda,
                attr_labels=mm_attr_labels,
                cate_labels=mm_cate_labels,
                top_attr_k=int(mm_cfg.get("top_attr_k", 5)),
                top_cate_k=int(mm_cfg.get("top_cate_k", 1)),
            )
            attrs = [a for a, _ in attrs_scored]
            if attrs_scored:
                attr_score = float(attrs_scored[0][1])
            if cates_scored:
                cate = cates_scored[0][0]
                cate_score = float(cates_scored[0][1])
            mmfashion_count += 1

        clip_top = []
        clip_score = 0.0
        embed_idx = None
        if use_clip and clip_model is not None and clip_preprocess is not None and clip_text_feats is not None:
            img_feat = _encode_image(clip_model, clip_preprocess, img_path)
            if img_feat is not None:
                if save_embeddings:
                    emb = img_feat.squeeze(0).detach().cpu().numpy()
                    embeddings.append(emb)
                    embed_idx = len(embeddings) - 1
                sims = (img_feat @ clip_text_feats.T).squeeze(0)
                topk = sims.topk(k=min(int(clip_cfg.get("clip_top_k", 3)), len(clip_labels)))
                clip_top = [clip_labels[i] for i in topk.indices.tolist()]
                if len(topk.values) > 0:
                    clip_score = float(topk.values[0].item())

        color = None
        if use_opencv:
            color = _dominant_color_name(img_path, k=color_k)

        tags = attrs + clip_top
        pattern = _pick_pattern(tags, pattern_keywords)
        label_groups = cfg.get("label_groups", {}) if isinstance(cfg.get("label_groups"), dict) else {}
        grouped: Dict[str, str] = {}
        if label_groups:
            for group_name, terms in label_groups.items():
                if not isinstance(terms, list):
                    continue
                grouped[group_name] = _match_group(tags, [str(t) for t in terms])
        category_terms = [str(t) for t in label_groups.get("category", [])] if label_groups else []
        base_category = grouped.get("category") or "unknown"
        if base_category == "unknown" and cate and cate != "unknown":
            base_category = cate
        if base_category == "unknown" and clip_top:
            for label in clip_top:
                if label.lower() in {t.lower() for t in category_terms}:
                    base_category = label
                    break
        if base_category == "unknown" and clip_top:
            base_category = clip_top[0]
        attr_priority = ["fit", "fabric", "detail", "length", "neckline", "sleeve", "occasion", "aesthetic", "pattern"]
        attribute = _select_attribute(grouped, tags, base_category, category_terms, priority=attr_priority)
        if attribute == "unknown":
            category_attr = "unknown"
        elif base_category == "unknown":
            category_attr = attribute
        else:
            category_attr = f"{attribute} {base_category}"

        row = {
            "image_path": str(img_path),
            "timestamp": ts,
            "source": source_name,
            "style": cate or "unknown",
            "attributes": ";".join(attrs),
            "attribute": attribute,
            "category_attr": category_attr,
            "pattern": pattern,
            "color": color or "unknown",
            "clip_labels": ";".join(clip_top),
            "mm_attr_score": attr_score,
            "mm_cate_score": cate_score,
            "clip_score": clip_score,
            "clip_embedding_idx": embed_idx,
            "signal_score": max(1.0, attr_score, cate_score, clip_score),
            **grouped,
        }
        if clean_unknown_features:
            for field in clean_unknown_fields:
                if field in row and str(row[field]).strip().lower() == "unknown":
                    row[field] = ""
        rows.append(row)

    return pd.DataFrame(rows), embeddings


def build_trend_index(
    df: pd.DataFrame,
    *,
    week_freq: str = "W-MON",
    dimensions: Optional[List[str]] = None,
    drop_unknown_dimensions: Optional[List[str]] = None,
) -> pd.DataFrame:
    if df.empty:
        return df
    ts = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
    df = df.assign(period_start=ts.dt.to_period(week_freq).dt.start_time)
    records = []
    dims = dimensions or ["style", "color", "pattern"]
    drop_set = {d for d in (drop_unknown_dimensions or [])}
    for dim in dims:
        if dim not in df.columns:
            continue
        sub = df
        if dim in drop_set:
            sub = sub[sub[dim].notna() & (sub[dim] != "unknown") & (sub[dim] != "")]
        elif dim == "category_attr":
            sub = sub[sub[dim] != "unknown"]
        grp = sub.groupby(["period_start", dim], dropna=False).agg(
            image_count=("image_path", "count"),
            trend_score=("signal_score", "sum"),
        ).reset_index()
        grp = grp.rename(columns={dim: "value"})
        grp["dimension"] = dim
        records.append(grp)
    return pd.concat(records, ignore_index=True)


def run_image_trend_index(cfg: Dict[str, Any], *, now: datetime) -> Path:
    out_root = Path("data/processed")
    run_id = cfg.get("project", {}).get("run_id") or now.strftime("%Y%m%d_%H%M%S")
    out_dir = out_root / f"{run_id}_image_trends"
    out_dir.mkdir(parents=True, exist_ok=True)

    img_cfg = cfg.get("image_trends", {})
    features, embeddings = build_image_features(img_cfg, now=now)
    trend_index = build_trend_index(
        features,
        week_freq=img_cfg.get("week_freq", "W-MON"),
        dimensions=img_cfg.get("trend_dimensions"),
        drop_unknown_dimensions=img_cfg.get("drop_unknown_dimensions"),
    )

    features.to_csv(out_dir / "image_features.csv", index=False)
    trend_index.to_csv(out_dir / "image_trend_index.csv", index=False)
    if embeddings and np is not None:
        emb_array = np.stack(embeddings)
        np.save(out_dir / "image_embeddings.npy", emb_array)
        emb_index_cols = [
            "clip_embedding_idx",
            "image_path",
            "style",
            "category",
            "category_attr",
            "color",
            "pattern",
            "timestamp",
        ]
        emb_index = features[[c for c in emb_index_cols if c in features.columns]].copy()
        if "clip_embedding_idx" in emb_index.columns:
            emb_index = emb_index.dropna(subset=["clip_embedding_idx"])
            emb_index["clip_embedding_idx"] = emb_index["clip_embedding_idx"].astype(int)
            emb_index.to_csv(out_dir / "image_embeddings_index.csv", index=False)
    return out_dir
