from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from ftp.scoring import compute_volume, score_trends


REQUIRED_SIGNAL_COLS = [
    "signal_id",
    "trend_id",
    "platform",
    "text_snippet",
    "engagement_score",
    "timestamp",
    "country",
]


@dataclass(frozen=True)
class ReportConfig:
    max_keywords: int = 5
    max_features: int = 5000
    ngram_min: int = 1
    ngram_max: int = 2
    forecast_periods: int = 4
    forecast_min_points: int = 3
    week_freq: str = "W-MON"


def _ensure_signal_schema(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in REQUIRED_SIGNAL_COLS:
        if col not in out.columns:
            out[col] = None
    return out[REQUIRED_SIGNAL_COLS]


def _load_signals(run_dirs: Iterable[Path]) -> pd.DataFrame:
    frames = []
    for run_dir in run_dirs:
        path = run_dir / "signals.parquet"
        if not path.exists():
            continue
        try:
            frames.append(pd.read_parquet(path))
        except Exception:
            continue
    if not frames:
        return pd.DataFrame(columns=REQUIRED_SIGNAL_COLS)
    out = pd.concat(frames, ignore_index=True)
    return _ensure_signal_schema(out)


def _mode(values: pd.Series) -> Optional[str]:
    if values.empty:
        return None
    counts = values.astype(str).value_counts()
    return str(counts.index[0]) if not counts.empty else None


def build_text_insights(
    signals: pd.DataFrame,
    scored: pd.DataFrame,
    *,
    cfg: ReportConfig,
) -> pd.DataFrame:
    if signals.empty:
        return pd.DataFrame()
    signals = signals.copy()
    signals["text_snippet"] = signals["text_snippet"].fillna("").astype(str)

    grouped = signals.groupby("trend_id")["text_snippet"].apply(lambda s: " ".join(s.tolist()))
    if grouped.empty:
        return pd.DataFrame()

    vectorizer = TfidfVectorizer(
        max_features=cfg.max_features,
        ngram_range=(cfg.ngram_min, cfg.ngram_max),
        stop_words="english",
    )
    tfidf = vectorizer.fit_transform(grouped.values)
    feature_names = np.array(vectorizer.get_feature_names_out())

    top_terms = []
    for idx in range(tfidf.shape[0]):
        row = tfidf.getrow(idx)
        if row.nnz == 0:
            top_terms.append("")
            continue
        top_idx = np.argsort(row.data)[::-1][: cfg.max_keywords]
        terms = feature_names[row.indices[top_idx]].tolist()
        top_terms.append("; ".join(terms))

    insights = pd.DataFrame(
        {
            "trend_id": grouped.index.astype(str),
            "top_keywords": top_terms,
        }
    )

    sample_text = signals.groupby("trend_id")["text_snippet"].first().reset_index()
    insights = insights.merge(sample_text, on="trend_id", how="left")

    platforms = (
        signals.groupby("trend_id")["platform"]
        .apply(lambda s: "; ".join(sorted(set([str(v) for v in s if v]))))
        .reset_index()
    )
    insights = insights.merge(platforms, on="trend_id", how="left")

    if not scored.empty:
        global_scored = (
            scored.groupby("trend_id", dropna=False)
            .agg(
                momentum_score=("momentum_score", "mean"),
                vol_cur=("vol_cur", "sum"),
                vol_prev=("vol_prev", "sum"),
                g=("g", "mean"),
                platform_presence=("platform_presence", "max"),
                stage_mode=("local_stage", _mode),
            )
            .reset_index()
        )
        global_scored["growth_ratio"] = np.expm1(global_scored["g"].fillna(0.0))
        insights = insights.merge(global_scored, on="trend_id", how="left")

    return insights.sort_values("momentum_score", ascending=False, na_position="last")


def build_feature_matrix(scored: pd.DataFrame) -> pd.DataFrame:
    if scored.empty:
        return pd.DataFrame()
    features = (
        scored.groupby("trend_id", dropna=False)
        .agg(
            momentum_score=("momentum_score", "mean"),
            vol_cur=("vol_cur", "sum"),
            vol_prev=("vol_prev", "sum"),
            g=("g", "mean"),
            platform_presence=("platform_presence", "max"),
            signal_density=("signal_density", "sum"),
            stage_mode=("local_stage", _mode),
        )
        .reset_index()
    )
    features["growth_ratio"] = np.expm1(features["g"].fillna(0.0))
    return features


def train_models_if_labels(
    features: pd.DataFrame,
    *,
    labels_path: Optional[Path],
    out_dir: Path,
) -> None:
    if not labels_path or not labels_path.exists() or features.empty:
        return
    labels = pd.read_csv(labels_path)
    if "trend_id" not in labels.columns or "label" not in labels.columns:
        return
    data = features.merge(labels[["trend_id", "label"]], on="trend_id", how="inner")
    if data.empty:
        return
    X = data[["momentum_score", "vol_cur", "vol_prev", "g", "platform_presence", "signal_density", "growth_ratio"]]
    y = data["label"].astype(str)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    results = []
    lr = LogisticRegression(max_iter=1000)
    lr.fit(X_train, y_train)
    pred = lr.predict(X_test)
    results.append(
        {
            "model": "logreg",
            "accuracy": accuracy_score(y_test, pred),
            "f1_macro": f1_score(y_test, pred, average="macro"),
        }
    )

    rf = RandomForestClassifier(n_estimators=200, random_state=42)
    rf.fit(X_train, y_train)
    pred = rf.predict(X_test)
    results.append(
        {
            "model": "random_forest",
            "accuracy": accuracy_score(y_test, pred),
            "f1_macro": f1_score(y_test, pred, average="macro"),
        }
    )

    pd.DataFrame(results).to_csv(out_dir / "model_metrics.csv", index=False)


def build_forecasts(
    signals: pd.DataFrame,
    *,
    now: datetime,
    half_life_days: float,
    cfg: ReportConfig,
    platform_weights: Optional[Dict[str, float]] = None,
) -> pd.DataFrame:
    if signals.empty:
        return pd.DataFrame()
    scored = compute_volume(
        signals,
        now=now,
        half_life_days=half_life_days,
        platform_weights=platform_weights,
    )
    ts = pd.to_datetime(scored["timestamp"], utc=True, errors="coerce")
    scored = scored.assign(period_start=ts.dt.to_period(cfg.week_freq).dt.start_time)
    series = (
        scored.groupby(["trend_id", "period_start"], dropna=False)["signal_score"].sum().reset_index()
    )
    rows: List[Dict[str, object]] = []
    for trend_id, group in series.groupby("trend_id"):
        group = group.sort_values("period_start")
        if len(group) < cfg.forecast_min_points:
            continue
        y = group["signal_score"].values
        x = np.arange(len(y))
        slope, intercept = np.polyfit(x, y, 1)
        for i in range(1, cfg.forecast_periods + 1):
            forecast_x = len(y) + i - 1
            forecast_val = max(0.0, slope * forecast_x + intercept)
            rows.append(
                {
                    "trend_id": trend_id,
                    "forecast_period": i,
                    "forecast_score": float(forecast_val),
                    "slope": float(slope),
                }
            )
    return pd.DataFrame(rows)


def build_image_insights(image_index: pd.DataFrame) -> pd.DataFrame:
    if image_index.empty:
        return pd.DataFrame()
    latest = image_index.copy()
    latest["period_start"] = pd.to_datetime(latest["period_start"], errors="coerce")
    latest_period = latest["period_start"].max()
    latest = latest[latest["period_start"] == latest_period]
    if "value" in latest.columns:
        vals = latest["value"].astype(str).str.strip().str.lower()
        latest = latest[~vals.isin(["unknown", "nan", "none", ""])]
    return latest.sort_values("trend_score", ascending=False)


def run_report(
    *,
    cfg: Dict,
    run_dirs: List[Path],
    image_run: Optional[Path] = None,
    out_dir: Optional[Path] = None,
) -> Path:
    now = datetime.now(timezone.utc)
    run_id = cfg.get("project", {}).get("run_id") or now.strftime("%Y%m%d_%H%M%S")
    if out_dir is None:
        out_dir = Path("data/processed") / f"{run_id}_report"
    out_dir.mkdir(parents=True, exist_ok=True)

    signals = _load_signals(run_dirs)
    platform_weights = {}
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
        platform_weights[str(name).lower()] = weight
    windows = dict(cfg.get("windows", {}))
    scored = score_trends(
        signals=signals,
        now=now,
        current_days=windows.get("current_days", 7),
        previous_days=windows.get("previous_days", 7),
        half_life_days=cfg.get("decay", {}).get("half_life_days", 14),
        presence_threshold=cfg.get("thresholds", {}).get("platform_presence_min_volume", 10.0),
        min_platforms_for_bonus=cfg.get("thresholds", {}).get("min_platforms_for_breadth_bonus", 2),
        staging=cfg.get("staging", {}),
        platform_weights=platform_weights,
    )

    report_cfg = ReportConfig()
    insights = build_text_insights(signals, scored, cfg=report_cfg)
    features = build_feature_matrix(scored)
    forecasts = build_forecasts(
        signals,
        now=now,
        half_life_days=cfg.get("decay", {}).get("half_life_days", 14),
        cfg=report_cfg,
        platform_weights=platform_weights,
    )

    insights.to_csv(out_dir / "trend_insights.csv", index=False)
    features.to_csv(out_dir / "trend_features.csv", index=False)
    forecasts.to_csv(out_dir / "trend_forecasts.csv", index=False)

    image_insights = pd.DataFrame()
    if image_run:
        image_index_path = image_run / "image_trend_index.csv"
        if image_index_path.exists():
            image_index = pd.read_csv(image_index_path)
            image_insights = build_image_insights(image_index)
            image_insights.to_csv(out_dir / "image_trend_insights.csv", index=False)

    labels_path = None
    reporting_cfg = cfg.get("reporting", {}) if isinstance(cfg.get("reporting"), dict) else {}
    if reporting_cfg.get("labels_path"):
        labels_path = Path(reporting_cfg.get("labels_path"))
    train_models_if_labels(features, labels_path=labels_path, out_dir=out_dir)

    lines = []
    lines.append("DECISION REPORT")
    lines.append(f"Generated (UTC): {now.isoformat()}")
    lines.append("")
    lines.append("Top Trends (text)")
    for _, row in insights.head(15).iterrows():
        trend_id = row.get("trend_id")
        momentum = row.get("momentum_score")
        stage = row.get("stage_mode")
        growth = row.get("growth_ratio")
        keywords = row.get("top_keywords")
        platforms = row.get("platform")
        lines.append(f"- {trend_id} | stage={stage} | momentum={momentum} | growth_ratio={growth}")
        lines.append(f"  keywords: {keywords}")
        lines.append(f"  platforms: {platforms}")
    if not image_insights.empty:
        lines.append("")
        lines.append("Top Image Trends (latest period)")
        for _, row in image_insights.head(15).iterrows():
            lines.append(
                f"- {row.get('dimension')}={row.get('value')} | score={row.get('trend_score')} | count={row.get('image_count')}"
            )

    (out_dir / "decision_report.txt").write_text("\n".join(lines), encoding="utf-8")
    return out_dir
