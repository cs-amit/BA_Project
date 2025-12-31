from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from ftp.cluster import cluster_trend_ids
from ftp.config import load_yaml
from ftp.demo_data import make_demo_signals
from ftp.ingest import validate_and_normalize_signals
from ftp.sources.reddit import scrape_reddit_signals
from ftp.sources.google_trends import scrape_google_trends_signals
from ftp.sources.pinterest_trends import scrape_pinterest_trends_signals
from ftp.sources.rss import scrape_rss_signals
from ftp.sources.youtube import scrape_youtube_signals
from ftp.sources.image_folder import scrape_image_folder_signals
from ftp.sources.reddit_images import scrape_reddit_image_signals
from ftp.sources.flickr_public import scrape_flickr_public_signals
from ftp.sources.mmfashion import scrape_mmfashion_signals
from ftp.sources.twitter import scrape_twitter_image_signals, scrape_twitter_signals
from ftp.image_trends import run_image_trend_index
from ftp.modeling import run_models
from ftp.reporting import run_report
from ftp.scoring import score_trends


DEFAULT_SIGNAL_COLUMNS = [
    "signal_id",
    "trend_id",
    "platform",
    "text_snippet",
    "engagement_score",
    "timestamp",
    "country",
]
DEFAULT_PIPELINE_SOURCES = ["reddit", "google_trends", "reddit_images", "flickr_public"]


def _platform_weights_from_cfg(cfg: Dict[str, Any]) -> Dict[str, float]:
    weights: Dict[str, float] = {}
    for item in cfg.get("platforms", []) or []:
        if not isinstance(item, dict):
            continue
        name = item.get("name")
        if not name:
            continue
        try:
            weight = float(item.get("weight", 1.0))
        except Exception:
            weight = 1.0
        weights[str(name).lower()] = weight
    return weights


def _ensure_source_labels(cfg: Dict[str, Any], img_cfg: Dict[str, Any]) -> Dict[str, Any]:
    if img_cfg.get("labels") or img_cfg.get("labels_path"):
        return img_cfg
    labels = []
    labels.extend(cfg.get("trend_filter", {}).get("fashion_terms", []) or [])
    labels.extend(cfg.get("sources", {}).get("google_trends", {}).get("keywords", []) or [])
    if labels:
        return {**img_cfg, "labels": labels}
    return img_cfg


def _load_source_with_ingest(
    cfg: Dict[str, Any],
    *,
    now: datetime,
    source: str,
) -> tuple[pd.DataFrame, Dict[str, Any]]:
    signals = _load_signals(cfg, now=now, source=source)
    trend_filter = cfg.get("trend_filter")
    overrides = cfg.get("trend_filter_overrides", {})
    if isinstance(overrides, dict) and source in overrides:
        trend_filter = {**(trend_filter or {}), **overrides.get(source, {})}
    return validate_and_normalize_signals(signals, trend_filter=trend_filter)


def _aggregate_ingest_reports(reports: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    total_in = sum(int(r.get("rows_in", 0)) for r in reports.values())
    total_out = sum(int(r.get("rows_out", 0)) for r in reports.values())
    total_invalid = sum(int(r.get("rows_dropped_invalid", 0)) for r in reports.values())
    total_trend = sum(int(r.get("rows_dropped_trend_filter", 0)) for r in reports.values())
    trend_enabled = any(
        bool(r.get("trend_filter", {}).get("enabled")) for r in reports.values()
    )
    return {
        "rows_in": total_in,
        "rows_out": total_out,
        "rows_dropped_invalid": total_invalid,
        "rows_dropped_trend_filter": total_trend,
        "trend_filter": {
            "enabled": trend_enabled,
            "rows_in": total_in,
            "rows_out": total_out,
            "rows_dropped": total_trend,
            "sources": {k: v.get("trend_filter", {}) for k, v in reports.items()},
        },
    }


def _safe_float(x: Any) -> float | None:
    try:
        if pd.isna(x):
            return None
        return float(x)
    except Exception:
        return None


def _quantiles(s: pd.Series, qs=(0.0, 0.1, 0.5, 0.9, 1.0)) -> Dict[str, float | None]:
    s = pd.to_numeric(s, errors="coerce").dropna()
    if s.empty:
        return {f"p{int(q*100):02d}": None for q in qs}
    out = {}
    for q in qs:
        out[f"p{int(q*100):02d}"] = _safe_float(s.quantile(q))
    return out


def _write_run_summary(
    out_dir: Path,
    cfg: Dict,
    now: datetime,
    signals: pd.DataFrame,
    scored: pd.DataFrame,
    global_scored: pd.DataFrame,
    ingest_report: Dict[str, Any],
) -> None:
    # ----- signals health -----
    sig_ts = pd.to_datetime(signals.get("timestamp"), errors="coerce")
    future_ts = int((sig_ts > pd.to_datetime(now)).sum()) if "timestamp" in signals.columns else None
    null_ts = int(sig_ts.isna().sum()) if "timestamp" in signals.columns else None

    required_cols = ["trend_id", "platform", "country", "timestamp", "engagement_score"]
    missing_required = [c for c in required_cols if c not in signals.columns]

    # ----- scored health -----
    pres_min_plats = cfg["thresholds"]["min_platforms_for_breadth_bonus"]
    pres_threshold = cfg["thresholds"]["platform_presence_min_volume"]

    low_presence = None
    if "platform_presence" in scored.columns:
        low_presence = int((pd.to_numeric(scored["platform_presence"], errors="coerce").fillna(0) < pres_min_plats).sum())

    stage_counts = {}
    if "local_stage" in scored.columns:
        stage_counts = scored["local_stage"].astype(str).value_counts(dropna=False).to_dict()

    # top rows (global + a few country rows)
    top_global = []
    if not global_scored.empty:
        gtmp = global_scored.head(10).copy()
        for _, r in gtmp.iterrows():
            top_global.append(
                {
                    "trend_id": str(r.get("trend_id")),
                    "global_momentum": _safe_float(r.get("global_momentum")),
                    "countries_active": int(r.get("countries_active")) if not pd.isna(r.get("countries_active")) else None,
                }
            )

    top_country = []
    if not scored.empty:
        ctmp = scored.sort_values("momentum_score", ascending=False).head(10).copy()
        for _, r in ctmp.iterrows():
            top_country.append(
                {
                    "trend_id": str(r.get("trend_id")),
                    "country": str(r.get("country")),
                    "momentum_score": _safe_float(r.get("momentum_score")),
                    "vol_cur": _safe_float(r.get("vol_cur")),
                    "g": _safe_float(r.get("g")),
                    "platform_presence": int(r.get("platform_presence")) if "platform_presence" in r and not pd.isna(r.get("platform_presence")) else None,
                    "local_stage": str(r.get("local_stage")) if "local_stage" in r else None,
                }
            )

    summary = {
        "run_id": out_dir.name,
        "generated_at_utc": pd.to_datetime(now).isoformat(),
        "config_snapshot": {
            "windows": cfg.get("windows", {}),
            "decay": cfg.get("decay", {}),
            "thresholds": cfg.get("thresholds", {}),
            "staging": cfg.get("staging", {}),
        },
        "signals": {
            "rows": int(len(signals)),
            "cols": int(signals.shape[1]),
            "unique_trends": int(signals["trend_id"].nunique(dropna=False)) if "trend_id" in signals.columns else None,
            "unique_platforms": int(signals["platform"].nunique(dropna=False)) if "platform" in signals.columns else None,
            "unique_countries": int(signals["country"].nunique(dropna=False)) if "country" in signals.columns else None,
            "missing_required_cols": missing_required,
            "timestamp_nulls": null_ts,
            "timestamp_in_future": future_ts,
            "engagement_score_quantiles": _quantiles(signals["engagement_score"]) if "engagement_score" in signals.columns else None,
            "trend_filter": ingest_report.get("trend_filter"),
            "trend_cluster": ingest_report.get("trend_cluster"),
        },
        "scored": {
            "rows": int(len(scored)),
            "cols": int(scored.shape[1]),
            "trend_country_pairs": int(scored[["trend_id", "country"]].drop_duplicates().shape[0]) if all(c in scored.columns for c in ["trend_id", "country"]) else None,
            "platform_presence_threshold_vol": float(pres_threshold),
            "min_platforms_for_breadth_bonus": int(pres_min_plats),
            "low_platform_presence_pairs": low_presence,
            "vol_cur_quantiles": _quantiles(scored["vol_cur"]) if "vol_cur" in scored.columns else None,
            "g_quantiles": _quantiles(scored["g"]) if "g" in scored.columns else None,
            "momentum_score_quantiles": _quantiles(scored["momentum_score"]) if "momentum_score" in scored.columns else None,
            "stage_counts": stage_counts,
        },
        "global": {
            "rows": int(len(global_scored)),
            "cols": int(global_scored.shape[1]),
            "top10": top_global,
        },
        "top10_trend_country": top_country,
        "notes": [
            "signals.parquet is raw signals (no w_fresh/signal_score). Those are computed inside scoring.",
            "If timestamp_in_future > 0, check source clocks; freshness will clip ages at 0 in scoring.",
        ],
    }

    # write JSON
    (out_dir / "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # write a friendly text version
    lines = []
    lines.append(f"RUN SUMMARY: {out_dir.name}")
    lines.append(f"Generated (UTC): {summary['generated_at_utc']}")
    lines.append("")
    lines.append("Signals")
    lines.append(f"  rows: {summary['signals']['rows']}, cols: {summary['signals']['cols']}")
    lines.append(f"  unique trends/platforms/countries: {summary['signals']['unique_trends']}/{summary['signals']['unique_platforms']}/{summary['signals']['unique_countries']}")
    lines.append(f"  timestamp nulls: {summary['signals']['timestamp_nulls']}, future timestamps: {summary['signals']['timestamp_in_future']}")
    if summary["signals"].get("trend_filter", {}).get("enabled"):
        tf = summary["signals"]["trend_filter"]
        lines.append(f"  trend filter: dropped {tf.get('rows_dropped')} of {tf.get('rows_in')}")
    if summary["signals"].get("trend_cluster", {}).get("enabled"):
        tc = summary["signals"]["trend_cluster"]
        lines.append(
            f"  trend clustering: clusters={tc.get('clusters')} unique_in={tc.get('unique_trends_in')} unique_out={tc.get('unique_trends_out')}"
        )
    if missing_required:
        lines.append(f"  MISSING REQUIRED COLS: {missing_required}")
    lines.append("")
    lines.append("Scored (trend-country)")
    lines.append(f"  rows: {summary['scored']['rows']}, cols: {summary['scored']['cols']}")
    lines.append(f"  low platform presence (<{pres_min_plats}): {summary['scored']['low_platform_presence_pairs']}")
    if stage_counts:
        lines.append(f"  stages: {stage_counts}")
    lines.append("")
    lines.append("Top 10 Global Trends")
    for i, t in enumerate(top_global, 1):
        lines.append(f"  {i:02d}. {t['trend_id']} | momentum={t['global_momentum']} | countries={t['countries_active']}")
    lines.append("")
    lines.append("Top 10 Trend-Country")
    for i, t in enumerate(top_country, 1):
        lines.append(f"  {i:02d}. {t['trend_id']} @ {t['country']} | m={t['momentum_score']} | vol={t['vol_cur']} | g={t['g']} | stage={t['local_stage']}")
    (out_dir / "run_summary.txt").write_text("\n".join(lines), encoding="utf-8")


def _write_trend_examples(out_dir: Path, signals: pd.DataFrame, max_examples: int) -> None:
    if "trend_id" not in signals.columns or "text_snippet" not in signals.columns:
        return
    tmp = signals[["trend_id", "text_snippet"]].copy()
    tmp["text_snippet"] = tmp["text_snippet"].astype(str)

    def _collect(snippets: pd.Series) -> list[str]:
        seen: list[str] = []
        for s in snippets:
            if s and s not in seen:
                seen.append(s)
            if len(seen) >= max_examples:
                break
        return seen

    grouped = tmp.groupby("trend_id", dropna=False)["text_snippet"].apply(_collect)
    rows = []
    for trend_id, snippets in grouped.items():
        for idx, s in enumerate(snippets, 1):
            rows.append({"trend_id": str(trend_id), "example_rank": idx, "text_snippet": s})
    if rows:
        pd.DataFrame(rows).to_csv(out_dir / "trend_id_examples.csv", index=False)


def _load_signals(cfg: Dict, now: datetime, source: str) -> pd.DataFrame:
    if source == "reddit":
        reddit_cfg = cfg.get("sources", {}).get("reddit", {})
        return scrape_reddit_signals(reddit_cfg, now=now)
    if source == "google_trends":
        gt_cfg = cfg.get("sources", {}).get("google_trends", {})
        return scrape_google_trends_signals(gt_cfg, now=now)
    if source == "pinterest_trends":
        pt_cfg = cfg.get("sources", {}).get("pinterest_trends", {})
        if not pt_cfg.get("fallback_terms"):
            gt_terms = cfg.get("sources", {}).get("google_trends", {}).get("keywords", [])
            if gt_terms:
                pt_cfg = {**pt_cfg, "fallback_terms": gt_terms}
        return scrape_pinterest_trends_signals(pt_cfg, now=now)
    if source == "fashion_rss":
        rss_cfg = cfg.get("sources", {}).get("fashion_rss", {})
        return scrape_rss_signals(rss_cfg, now=now)
    if source == "youtube":
        yt_cfg = cfg.get("sources", {}).get("youtube", {})
        if not yt_cfg.get("fashion_terms"):
            fashion_terms = cfg.get("trend_filter", {}).get("fashion_terms", [])
            if fashion_terms:
                yt_cfg = {**yt_cfg, "fashion_terms": fashion_terms}
        return scrape_youtube_signals(yt_cfg, now=now)
    if source == "image_folder":
        img_cfg = cfg.get("sources", {}).get("image_folder", {})
        img_cfg = _ensure_source_labels(cfg, img_cfg)
        return scrape_image_folder_signals(img_cfg, now=now)
    if source == "reddit_images":
        img_cfg = cfg.get("sources", {}).get("reddit_images", {})
        img_cfg = _ensure_source_labels(cfg, img_cfg)
        return scrape_reddit_image_signals(img_cfg, now=now)
    if source == "twitter":
        tw_cfg = cfg.get("sources", {}).get("twitter", {})
        return scrape_twitter_signals(tw_cfg, now=now)
    if source == "twitter_images":
        img_cfg = cfg.get("sources", {}).get("twitter_images", {})
        img_cfg = _ensure_source_labels(cfg, img_cfg)
        return scrape_twitter_image_signals(img_cfg, now=now)
    if source == "flickr_public":
        img_cfg = cfg.get("sources", {}).get("flickr_public", {})
        img_cfg = _ensure_source_labels(cfg, img_cfg)
        return scrape_flickr_public_signals(img_cfg, now=now)
    if source == "mmfashion":
        mm_cfg = cfg.get("sources", {}).get("mmfashion", {})
        return scrape_mmfashion_signals(mm_cfg, now=now)
    return make_demo_signals(now=now)


def run_pipeline(config_path: str, source: str) -> Path:
    cfg = load_yaml(config_path)

    now = datetime.now(timezone.utc)
    run_id = cfg["project"].get("run_id") or now.strftime("%Y%m%d_%H%M%S")
    out_dir = Path("data/processed") / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    signals, _ingest_report = _load_source_with_ingest(cfg, now=now, source=source)
    cluster_cfg = cfg.get("trend_clustering", {}) if isinstance(cfg.get("trend_clustering"), dict) else {}
    cluster_report = {"enabled": False}
    if cluster_cfg.get("enabled"):
        signals, cluster_map, cluster_report = cluster_trend_ids(signals, cfg_dict=cluster_cfg)
        if not cluster_map.empty:
            cluster_map.to_csv(out_dir / "trend_cluster_map.csv", index=False)
    _ingest_report["trend_cluster"] = cluster_report
    signals.to_parquet(out_dir / "signals.parquet", index=False)
    max_examples = int(cfg.get("outputs", {}).get("trend_example_max", 3))
    _write_trend_examples(out_dir, signals=signals, max_examples=max_examples)

    windows = dict(cfg.get("windows", {}))
    source_overrides = cfg.get("source_overrides", {})
    if isinstance(source_overrides, dict) and source in source_overrides:
        win_override = source_overrides.get(source, {}).get("windows", {})
        if isinstance(win_override, dict):
            windows.update(win_override)

    scored = score_trends(
        signals=signals,
        now=now,
        current_days=windows["current_days"],
        previous_days=windows["previous_days"],
        half_life_days=cfg["decay"]["half_life_days"],
        presence_threshold=cfg["thresholds"]["platform_presence_min_volume"],
        min_platforms_for_bonus=cfg["thresholds"]["min_platforms_for_breadth_bonus"],
        staging=cfg["staging"],
        platform_weights=_platform_weights_from_cfg(cfg),
    )
    scored.to_csv(out_dir / "trend_country_scores.csv", index=False)

    # Basic global aggregation
    global_scored = (
        scored.groupby("trend_id", dropna=False)
        .agg(global_momentum=("momentum_score", "mean"), countries_active=("country", "nunique"))
        .reset_index()
        .sort_values("global_momentum", ascending=False)
    )
    global_scored.to_csv(out_dir / "trend_global_scores.csv", index=False)

    # NEW: write a run health report
    _write_run_summary(out_dir, cfg=cfg, now=now, signals=signals, scored=scored, global_scored=global_scored, ingest_report=_ingest_report)

    return out_dir


def run_full_pipeline(config_path: str) -> Path:
    cfg = load_yaml(config_path)
    now = datetime.now(timezone.utc)
    run_id = cfg["project"].get("run_id") or now.strftime("%Y%m%d_%H%M%S")
    out_dir = Path("data/processed") / f"{run_id}_full"
    run_id_full = out_dir.name
    out_dir.mkdir(parents=True, exist_ok=True)

    pipeline_cfg = cfg.get("pipeline", {}) if isinstance(cfg.get("pipeline"), dict) else {}
    sources = pipeline_cfg.get("sources") or DEFAULT_PIPELINE_SOURCES
    sources = [str(s) for s in sources if s]

    source_reports: Dict[str, Dict[str, Any]] = {}
    source_rows: Dict[str, int] = {}
    source_errors: Dict[str, str] = {}
    frames: List[pd.DataFrame] = []

    for source in sources:
        try:
            signals, report = _load_source_with_ingest(cfg, now=now, source=source)
        except Exception as exc:
            source_errors[source] = str(exc)
            continue
        source_reports[source] = report
        source_rows[source] = int(len(signals))
        if not signals.empty:
            frames.append(signals)
            signals.to_parquet(out_dir / f"signals_{source}.parquet", index=False)

    if frames:
        signals = pd.concat(frames, ignore_index=True)
    else:
        signals = pd.DataFrame(columns=DEFAULT_SIGNAL_COLUMNS)

    cluster_cfg = cfg.get("trend_clustering", {}) if isinstance(cfg.get("trend_clustering"), dict) else {}
    cluster_report = {"enabled": False}
    if cluster_cfg.get("enabled") and not signals.empty:
        signals, cluster_map, cluster_report = cluster_trend_ids(signals, cfg_dict=cluster_cfg)
        if not cluster_map.empty:
            cluster_map.to_csv(out_dir / "trend_cluster_map.csv", index=False)

    signals.to_parquet(out_dir / "signals.parquet", index=False)
    max_examples = int(cfg.get("outputs", {}).get("trend_example_max", 3))
    _write_trend_examples(out_dir, signals=signals, max_examples=max_examples)

    windows = dict(cfg.get("windows", {}))
    scored = score_trends(
        signals=signals,
        now=now,
        current_days=windows["current_days"],
        previous_days=windows["previous_days"],
        half_life_days=cfg["decay"]["half_life_days"],
        presence_threshold=cfg["thresholds"]["platform_presence_min_volume"],
        min_platforms_for_bonus=cfg["thresholds"]["min_platforms_for_breadth_bonus"],
        staging=cfg["staging"],
        platform_weights=_platform_weights_from_cfg(cfg),
    )
    scored.to_csv(out_dir / "trend_country_scores.csv", index=False)

    global_scored = (
        scored.groupby("trend_id", dropna=False)
        .agg(global_momentum=("momentum_score", "mean"), countries_active=("country", "nunique"))
        .reset_index()
        .sort_values("global_momentum", ascending=False)
    )
    global_scored.to_csv(out_dir / "trend_global_scores.csv", index=False)

    ingest_report = _aggregate_ingest_reports(source_reports)
    ingest_report["trend_cluster"] = cluster_report
    _write_run_summary(
        out_dir,
        cfg=cfg,
        now=now,
        signals=signals,
        scored=scored,
        global_scored=global_scored,
        ingest_report=ingest_report,
    )

    run_image_trends = bool(pipeline_cfg.get("run_image_trends", True))
    image_trends_dir = None
    if run_image_trends:
        cfg.setdefault("project", {})["run_id"] = run_id_full
        image_trends_dir = run_image_trend_index(cfg, now=now)

    meta = {
        "run_id": out_dir.name,
        "sources": sources,
        "source_rows": source_rows,
        "source_errors": source_errors,
    }
    if image_trends_dir is not None:
        meta["image_trends_dir"] = str(image_trends_dir)
    (out_dir / "pipeline_outputs.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    return out_dir


def main():
    p = argparse.ArgumentParser(prog="fashion-trend-predictor")
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="Run demo pipeline end-to-end")
    r.add_argument("--config", default="configs/pipeline.yaml")
    r.add_argument(
        "--source",
        default="demo",
        choices=[
            "demo",
            "reddit",
            "google_trends",
            "pinterest_trends",
            "fashion_rss",
            "youtube",
            "image_folder",
            "reddit_images",
            "twitter",
            "twitter_images",
            "flickr_public",
            "mmfashion",
            "all",
        ],
    )

    it = sub.add_parser("image-trends", help="Build image trend index table")
    it.add_argument("--config", default="configs/pipeline.yaml")
    it.add_argument("--root", default=None, help="Override image root dir")

    rep = sub.add_parser("report", help="Build decision report from one or more runs")
    rep.add_argument("--config", default="configs/pipeline.yaml")
    rep.add_argument("--runs", nargs="*", default=[], help="Run directories with signals.parquet")
    rep.add_argument("--image-run", default=None, help="Image trends run directory")
    rep.add_argument("--out", default=None, help="Output report directory")

    mod = sub.add_parser("models", help="Train classification + forecasting + clustering models")
    mod.add_argument("--config", default="configs/pipeline.yaml")
    mod.add_argument("--image-run", default=None, help="Image trends run directory")
    mod.add_argument("--out", default=None, help="Output models directory")

    args = p.parse_args()

    if args.cmd == "run":
        if args.source == "all":
            out_dir = run_full_pipeline(args.config)
        else:
            out_dir = run_pipeline(args.config, source=args.source)
        print(f"Done. Outputs in: {out_dir.resolve()}")
    if args.cmd == "image-trends":
        cfg = load_yaml(args.config)
        img_cfg = dict(cfg.get("image_trends", {}))
        if args.root:
            img_cfg["root_dir"] = args.root
        if "mmfashion" not in img_cfg:
            img_cfg["mmfashion"] = cfg.get("sources", {}).get("mmfashion", {})
        if "clip" not in img_cfg:
            clip_cfg = cfg.get("sources", {}).get("image_folder", {})
            img_cfg["clip"] = {
                "clip_model": clip_cfg.get("clip_model", "ViT-B-32"),
                "clip_pretrained": clip_cfg.get("clip_pretrained", "openai"),
                "clip_top_k": clip_cfg.get("clip_top_k", 3),
                "labels": clip_cfg.get("labels", [])
                or cfg.get("trend_filter", {}).get("fashion_terms", [])
                or cfg.get("sources", {}).get("google_trends", {}).get("keywords", []),
                "labels_path": clip_cfg.get("labels_path"),
            }
        if "root_dir" not in img_cfg:
            img_cfg["root_dir"] = cfg.get("sources", {}).get("reddit_images", {}).get(
                "download_dir", "data/aux/reddit_images"
            )
        cfg["image_trends"] = img_cfg
        out_dir = run_image_trend_index(cfg, now=datetime.now(timezone.utc))
        print(f"Done. Image trend outputs in: {out_dir.resolve()}")
    if args.cmd == "report":
        cfg = load_yaml(args.config)
        run_dirs = [Path(p) for p in args.runs] if args.runs else []
        image_run = Path(args.image_run) if args.image_run else None
        out_dir = Path(args.out) if args.out else None
        report_dir = run_report(cfg=cfg, run_dirs=run_dirs, image_run=image_run, out_dir=out_dir)
        print(f"Done. Report outputs in: {report_dir.resolve()}")
    if args.cmd == "models":
        cfg = load_yaml(args.config)
        image_run = Path(args.image_run) if args.image_run else None
        out_dir = Path(args.out) if args.out else None
        models_dir = run_models(cfg=cfg, image_run=image_run, out_dir=out_dir)
        print(f"Done. Model outputs in: {models_dir.resolve()}")


if __name__ == "__main__":
    main()
