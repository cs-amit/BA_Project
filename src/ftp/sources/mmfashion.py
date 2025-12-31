from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import ModuleType
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

try:
    import torch
except Exception:  # pragma: no cover - optional dependency
    torch = None  # type: ignore[assignment]


def _install_mmcv_runner_shim() -> None:
    if "mmcv.runner" in sys.modules:
        return
    try:
        import mmcv.runner  # type: ignore  # noqa: F401
        return
    except Exception:
        pass
    try:
        from mmengine.runner.checkpoint import load_checkpoint as mmengine_load_checkpoint  # type: ignore
    except Exception:
        return
    runner = ModuleType("mmcv.runner")
    runner.load_checkpoint = mmengine_load_checkpoint  # type: ignore[attr-defined]
    sys.modules["mmcv.runner"] = runner
    try:
        import mmcv  # type: ignore
        setattr(mmcv, "runner", runner)
    except Exception:
        pass


def _install_mmcv_is_str_shim() -> None:
    try:
        import mmcv  # type: ignore
    except Exception:
        return
    if hasattr(mmcv, "is_str"):
        return
    try:
        from mmengine.utils import is_str as _is_str  # type: ignore
    except Exception:
        def _is_str(x: Any) -> bool:  # type: ignore[no-redef]
            return isinstance(x, str)
    setattr(mmcv, "is_str", _is_str)

try:
    from mmcv import Config as MMCVConfig  # type: ignore
except Exception:  # pragma: no cover - optional dependency
    MMCVConfig = None  # type: ignore[assignment]

try:
    from mmcv.runner import load_checkpoint as mmcv_load_checkpoint  # type: ignore
except Exception:  # pragma: no cover - optional dependency
    mmcv_load_checkpoint = None  # type: ignore[assignment]

try:
    from mmengine import Config as MMEngineConfig  # type: ignore
    from mmengine.runner.checkpoint import load_checkpoint as mmengine_load_checkpoint  # type: ignore
except Exception:  # pragma: no cover - optional dependency
    MMEngineConfig = None  # type: ignore[assignment]
    mmengine_load_checkpoint = None  # type: ignore[assignment]

_install_mmcv_runner_shim()
_install_mmcv_is_str_shim()
try:
    from mmfashion.models import build_predictor  # type: ignore
    from mmfashion.utils import get_img_tensor  # type: ignore
except Exception:  # pragma: no cover - optional dependency
    try:
        from mmfashion.mmfashion.models import build_predictor  # type: ignore
        from mmfashion.mmfashion.utils import get_img_tensor  # type: ignore
    except Exception:
        build_predictor = None  # type: ignore[assignment]
        get_img_tensor = None  # type: ignore[assignment]


def _ensure_mmfashion() -> None:
    if torch is None or build_predictor is None or get_img_tensor is None:
        raise ImportError("MMFashion not installed. See https://github.com/open-mmlab/mmfashion for setup.")
    if MMCVConfig is None and MMEngineConfig is None:
        raise ImportError("MMFashion config loader not available (mmcv or mmengine missing).")
    if mmcv_load_checkpoint is None and mmengine_load_checkpoint is None:
        raise ImportError("Checkpoint loader not available (mmcv or mmengine missing).")


def _slugify(s: str) -> str:
    return "-".join([t for t in s.lower().split() if t])


def _load_label_list(path: str | None) -> List[str]:
    if not path:
        return []
    p = Path(path)
    if not p.exists():
        return []
    lines = [line.strip() for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(lines) >= 3:
        lines = lines[2:]
    out = []
    for line in lines:
        out.append(line.split()[0])
    return out


def _find_mmfashion_root(config_path: Path) -> Optional[Path]:
    for parent in [config_path] + list(config_path.parents):
        if parent.name == "mmfashion":
            return parent
    return None


def _get_cfg_value(cfg: Any, key: str) -> Any:
    if cfg is None:
        return None
    if isinstance(cfg, dict):
        return cfg.get(key)
    try:
        return cfg.get(key)
    except Exception:
        return getattr(cfg, key, None)


def _set_cfg_value(cfg: Any, key: str, value: Any) -> None:
    if cfg is None:
        return
    try:
        cfg[key] = value
        return
    except Exception:
        pass
    try:
        setattr(cfg, key, value)
    except Exception:
        return


def _del_cfg_key(cfg: Any, key: str) -> None:
    if cfg is None:
        return
    if isinstance(cfg, dict):
        cfg.pop(key, None)
        return
    try:
        del cfg[key]
        return
    except Exception:
        pass
    try:
        if hasattr(cfg, key):
            delattr(cfg, key)
    except Exception:
        return


def _resolve_pretrained_path(config_path: str, pretrained: str) -> Optional[str]:
    path = Path(pretrained)
    if path.is_absolute():
        return str(path) if path.exists() else None
    config_file = Path(config_path).resolve()
    config_dir = config_file.parent
    candidates = [config_dir / path]
    mmfashion_root = _find_mmfashion_root(config_dir)
    if mmfashion_root is not None:
        candidates.append(mmfashion_root / path)
    candidates.append(Path.cwd() / path)
    for candidate in candidates:
        if candidate.exists():
            return str(candidate)
    return None


def _topk_labels(scores: torch.Tensor, labels: List[str], k: int) -> List[Tuple[str, float]]:
    if k <= 0 or scores.numel() == 0:
        return []
    vals, idx = scores.topk(k)
    out = []
    for v, i in zip(vals.tolist(), idx.tolist()):
        if 0 <= i < len(labels):
            out.append((labels[i], float(v)))
    return out


def load_mmfashion_predictor(
    config_path: str,
    checkpoint_path: str,
    device: str,
    *,
    attr_label_path: str | None = None,
    cate_label_path: str | None = None,
    backbone_pretrained_path: str | None = None,
    allow_missing_pretrained: bool = True,
) -> Tuple[Any, List[str], List[str], bool]:
    _ensure_mmfashion()
    if MMCVConfig is not None:
        cfg = MMCVConfig.fromfile(config_path)
    else:
        try:
            cfg = MMEngineConfig.fromfile(config_path, lazy_import=False)  # type: ignore[union-attr]
        except TypeError:
            cfg = MMEngineConfig.fromfile(config_path)  # type: ignore[union-attr]
    attr_labels = _load_label_list(attr_label_path or getattr(cfg.data.test, "attr_cloth_file", None))
    cate_labels = _load_label_list(cate_label_path or getattr(cfg.data.test, "cate_cloth_file", None))
    model_cfg = cfg.model
    pretrained = backbone_pretrained_path or _get_cfg_value(model_cfg, "pretrained")
    if not pretrained:
        backbone_cfg = _get_cfg_value(model_cfg, "backbone")
        pretrained = _get_cfg_value(backbone_cfg, "pretrained")
    if pretrained:
        resolved = _resolve_pretrained_path(config_path, str(pretrained))
        if resolved is None:
            if backbone_pretrained_path and not allow_missing_pretrained:
                raise FileNotFoundError(f"Backbone pretrained path not found: {backbone_pretrained_path}")
            if not allow_missing_pretrained:
                raise FileNotFoundError(f"Backbone pretrained path not found: {pretrained}")
        _set_cfg_value(model_cfg, "pretrained", resolved)
    backbone_cfg = _get_cfg_value(model_cfg, "backbone")
    if backbone_cfg is not None:
        _del_cfg_key(backbone_cfg, "pretrained")

    model = build_predictor(cfg.model)
    if mmcv_load_checkpoint is not None:
        mmcv_load_checkpoint(model, checkpoint_path, map_location="cpu")
    else:
        mmengine_load_checkpoint(model, checkpoint_path, map_location="cpu")  # type: ignore[misc]
    use_cuda = device.startswith("cuda") and torch.cuda.is_available()
    if use_cuda:
        model.cuda()
    model.eval()
    return model, attr_labels, cate_labels, use_cuda


def predict_mmfashion(
    model: Any,
    img_path: Path,
    *,
    use_cuda: bool,
    attr_labels: List[str],
    cate_labels: List[str],
    top_attr_k: int = 5,
    top_cate_k: int = 1,
) -> Tuple[List[Tuple[str, float]], List[Tuple[str, float]]]:
    img_tensor = get_img_tensor(str(img_path), use_cuda)
    landmark_tensor = torch.zeros(8)
    if use_cuda:
        landmark_tensor = landmark_tensor.cuda()
    with torch.no_grad():
        attr_prob, cate_prob = model(
            img_tensor, attr=None, landmark=landmark_tensor, return_loss=False
        )
    attr_prob = attr_prob.squeeze(0).detach().cpu()
    cate_prob = cate_prob.squeeze(0).detach().cpu()
    attrs = _topk_labels(attr_prob, attr_labels, k=top_attr_k)
    cates = _topk_labels(cate_prob, cate_labels, k=top_cate_k)
    return attrs, cates


def scrape_mmfashion_signals(cfg: Dict[str, Any], *, now: datetime) -> pd.DataFrame:
    _ensure_mmfashion()
    root = Path(cfg.get("root_dir", "data/images"))
    pattern = cfg.get("glob", ["**/*.jpg", "**/*.jpeg", "**/*.png"])
    max_images = int(cfg.get("max_images", 200))
    country = cfg.get("country")
    platform = cfg.get("platform", "mmfashion")
    config_path = cfg.get("config_path")
    checkpoint_path = cfg.get("checkpoint_path")
    device = cfg.get("device", "cuda:0")
    attr_label_path = cfg.get("label_path") or cfg.get("attr_label_path")
    cate_label_path = cfg.get("cate_label_path")
    backbone_pretrained_path = cfg.get("backbone_pretrained_path")
    allow_missing_pretrained = bool(cfg.get("allow_missing_pretrained", True))
    top_attr_k = int(cfg.get("top_attr_k", 5))
    top_cate_k = int(cfg.get("top_cate_k", 1))

    if not config_path or not checkpoint_path:
        raise ValueError("MMFashion requires config_path and checkpoint_path in configs/pipeline.yaml.")
    if not root.exists():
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

    model, attr_labels, cate_labels, use_cuda = load_mmfashion_predictor(
        config_path,
        checkpoint_path,
        device,
        attr_label_path=attr_label_path,
        cate_label_path=cate_label_path,
        backbone_pretrained_path=backbone_pretrained_path,
        allow_missing_pretrained=allow_missing_pretrained,
    )

    patterns = [pattern] if isinstance(pattern, str) else list(pattern)
    images: List[Path] = []
    for pat in patterns:
        images.extend(root.glob(pat))
    if not images and len(patterns) == 1 and isinstance(patterns[0], str) and patterns[0].lower().endswith("*.jpg"):
        for pat in ("**/*.jpeg", "**/*.png"):
            images.extend(root.glob(pat))
    if images:
        images = sorted({str(p): p for p in images}.values(), key=lambda p: str(p))
    if max_images > 0:
        images = images[:max_images]

    rows: List[Dict[str, Any]] = []
    for img_path in images:
        attrs, cates = predict_mmfashion(
            model,
            img_path,
            use_cuda=use_cuda,
            attr_labels=attr_labels,
            cate_labels=cate_labels,
            top_attr_k=top_attr_k,
            top_cate_k=top_cate_k,
        )
        cate_label = cates[0][0] if cates else "unknown"
        cate_score = cates[0][1] if cates else 0.0
        attr_labels_out = [a for a, _ in attrs]
        attr_score = attrs[0][1] if attrs else 0.0
        trend_id = f"mm:{_slugify(cate_label)}"
        ts = datetime.fromtimestamp(img_path.stat().st_mtime, tz=timezone.utc)
        rows.append(
            {
                "signal_id": f"mm_{img_path.name}",
                "trend_id": trend_id,
                "platform": platform,
                "text_snippet": json.dumps(
                    {
                        "category": cate_label,
                        "attributes": attr_labels_out,
                        "scores": {"category": cate_score, "attribute": attr_score},
                    },
                    ensure_ascii=True,
                ),
                "engagement_score": float(max(cate_score, attr_score)) if isinstance(cate_score, float) else 1.0,
                "timestamp": ts,
                "country": country,
            }
        )

    return pd.DataFrame(rows)
