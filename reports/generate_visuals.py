from __future__ import annotations

from pathlib import Path
from typing import Iterable, Optional
import textwrap

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    import seaborn as sns
except Exception:
    sns = None


ROOT = Path(__file__).resolve().parents[1]
FINAL_DIR = ROOT / "final"
IMAGE_TRENDS = FINAL_DIR / "image_trends" / "image_trend_index.csv"
IMAGE_FEATURES = FINAL_DIR / "image_trends" / "image_features.csv"
FORECASTS = FINAL_DIR / "models" / "category_forecasts_prophet.csv"
FORECAST_METRICS = FINAL_DIR / "models" / "forecast_metrics.csv"
CLUSTERS = FINAL_DIR / "models" / "trend_embedding_clusters.csv"
OUT_DIR = FINAL_DIR / "visuals"


def _setup_style() -> None:
    if sns is not None:
        sns.set_theme(style="whitegrid", font_scale=1.05)
    plt.rcParams.update(
        {
            "figure.dpi": 140,
            "savefig.dpi": 140,
            "axes.titlesize": 13,
            "axes.labelsize": 11,
            "legend.fontsize": 9,
        }
    )


def _safe_read(path: Path) -> Optional[pd.DataFrame]:
    if not path.exists():
        return None
    return pd.read_csv(path)


def _top_values(series: pd.Series, n: int) -> Iterable[str]:
    return series.value_counts().head(n).index.tolist()


def _save(fig: plt.Figure, name: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(OUT_DIR / name, bbox_inches="tight")
    plt.close(fig)


def _wrap_label(label: str, width: int = 18) -> str:
    return "\n".join(textwrap.wrap(label, width=width)) if label else ""


def _short_label(label: str, max_len: int = 28) -> str:
    if not label or len(label) <= max_len:
        return label
    return label[: max_len - 1].rstrip() + "…"


def trend_index_timeseries(df: pd.DataFrame) -> None:
    sub = df[df["dimension"] == "category_attr"].copy()
    if sub.empty:
        return
    sub["period_start"] = pd.to_datetime(sub["period_start"], errors="coerce")
    weeks = sorted(sub["period_start"].dropna().unique().tolist())
    if len(weeks) > 6:
        sub = sub[sub["period_start"].isin(weeks[-6:])]
    latest = sub["period_start"].max()
    top = (
        sub[sub["period_start"] == latest]
        .sort_values("trend_score", ascending=False)
        .head(8)["value"]
        .tolist()
    )
    plot_df = sub[sub["value"].isin(top)]
    fig, ax = plt.subplots(figsize=(12, 6))
    for value, grp in plot_df.groupby("value"):
        grp = grp.sort_values("period_start")
        ax.plot(
            grp["period_start"],
            grp["trend_score"],
            marker="o",
            markersize=4,
            linewidth=2,
            label=_short_label(str(value)),
        )
    ax.set_title("Top Category+Attribute Trends Over Time")
    ax.set_xlabel("Week")
    ax.set_ylabel("Trend Score")
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", frameon=False)
    ax.tick_params(axis="x", rotation=30)
    ax.margins(x=0.02)
    _save(fig, "trend_timeseries_top10.png")


def trend_heatmap(df: pd.DataFrame) -> None:
    sub = df[df["dimension"] == "category_attr"].copy()
    if sub.empty:
        return
    sub["period_start"] = pd.to_datetime(sub["period_start"], errors="coerce")
    top_values = (
        sub.groupby("value")["trend_score"].sum().sort_values(ascending=False).head(15).index
    )
    sub = sub[sub["value"].isin(top_values)]
    pivot = (
        sub.pivot_table(
            index="value", columns="period_start", values="trend_score", aggfunc="sum", fill_value=0.0
        )
        .sort_index()
    )
    fig, ax = plt.subplots(figsize=(12, 8))
    if sns is not None:
        sns.heatmap(
            pivot,
            cmap="YlGnBu",
            ax=ax,
            linewidths=0.3,
            linecolor="white",
            cbar_kws={"label": "Trend Score"},
        )
    else:
        ax.imshow(pivot.values, aspect="auto", cmap="YlGnBu")
        ax.set_yticks(range(len(pivot.index)))
        ax.set_yticklabels([_wrap_label(str(v)) for v in pivot.index])
        ax.set_xticks(range(len(pivot.columns)))
        ax.set_xticklabels([c.strftime("%Y-%m-%d") for c in pivot.columns], rotation=45, ha="right")
    ax.set_yticklabels([_wrap_label(str(v)) for v in pivot.index], rotation=0)
    ax.set_title("Trend Score Heatmap (Top 15 Category+Attribute)")
    ax.set_xlabel("Week")
    ax.set_ylabel("Category+Attribute")
    _save(fig, "trend_heatmap_top20.png")


def top_movers(df: pd.DataFrame) -> None:
    sub = df[df["dimension"] == "category_attr"].copy()
    if sub.empty:
        return
    sub["period_start"] = pd.to_datetime(sub["period_start"], errors="coerce")
    weeks = sorted(sub["period_start"].dropna().unique().tolist())
    if len(weeks) < 2:
        return
    current, prev = weeks[-1], weeks[-2]
    cur_df = sub[sub["period_start"] == current][["value", "trend_score"]]
    prev_df = sub[sub["period_start"] == prev][["value", "trend_score"]]
    merged = cur_df.merge(prev_df, on="value", how="left", suffixes=("_cur", "_prev")).fillna(0.0)
    merged["growth"] = merged["trend_score_cur"] - merged["trend_score_prev"]
    merged = merged.sort_values("growth", ascending=False).head(10)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.barh(merged["value"], merged["growth"], color="#2a9d8f")
    ax.invert_yaxis()
    ax.set_title("Top 10 Weekly Movers (Category+Attribute)")
    ax.set_xlabel("Growth (Current - Previous Week)")
    _save(fig, "top_movers.png")


def attribute_breakdown(df: pd.DataFrame) -> None:
    if "category" not in df.columns or "attribute" not in df.columns:
        return
    sub = df[(df["category"] != "") & (df["attribute"] != "")]
    if sub.empty:
        return
    top_categories = sub["category"].value_counts().head(6).index
    table = pd.crosstab(sub["category"], sub["attribute"])
    table = table.loc[top_categories]
    top_attrs = table.sum(axis=0).sort_values(ascending=False).head(8).index
    table = table[top_attrs]
    fig, ax = plt.subplots(figsize=(10, 5))
    table.plot(kind="bar", stacked=True, ax=ax, colormap="tab20")
    ax.set_title("Category vs Attribute Breakdown")
    ax.set_xlabel("Category")
    ax.set_ylabel("Image Count")
    ax.legend(title="Attribute", bbox_to_anchor=(1.02, 1), loc="upper left", frameon=False)
    _save(fig, "category_attribute_stacked.png")


def color_pattern_distribution(df: pd.DataFrame) -> None:
    if "color" in df.columns:
        colors = df[df["color"] != ""]["color"]
        if not colors.empty:
            top = colors.value_counts().head(10)
            fig, ax = plt.subplots(figsize=(8, 4))
            ax.bar(top.index, top.values, color="#457b9d")
            ax.set_title("Top Colors")
            ax.set_xlabel("Color")
            ax.set_ylabel("Count")
            ax.tick_params(axis="x", rotation=30)
            _save(fig, "colors_top10.png")
    if "pattern" in df.columns:
        patterns = df[df["pattern"] != ""]["pattern"]
        if not patterns.empty:
            top = patterns.value_counts().head(10)
            fig, ax = plt.subplots(figsize=(8, 4))
            ax.bar(top.index, top.values, color="#f4a261")
            ax.set_title("Top Patterns")
            ax.set_xlabel("Pattern")
            ax.set_ylabel("Count")
            ax.tick_params(axis="x", rotation=30)
            _save(fig, "patterns_top10.png")


def forecast_plot(trend_df: pd.DataFrame, forecast_df: pd.DataFrame) -> None:
    if trend_df.empty or forecast_df.empty:
        return
    trend_df = trend_df[trend_df["dimension"] == "category_attr"].copy()
    if trend_df.empty:
        return
    trend_df["period_start"] = pd.to_datetime(trend_df["period_start"], errors="coerce")
    forecast_df["ds"] = pd.to_datetime(forecast_df["ds"], errors="coerce")
    latest = trend_df["period_start"].max()
    top = (
        trend_df[trend_df["period_start"] == latest]
        .sort_values("trend_score", ascending=False)
        .head(3)["value"]
        .tolist()
    )
    fig, axes = plt.subplots(nrows=len(top), ncols=1, figsize=(10, 9), sharex=True)
    if len(top) == 1:
        axes = [axes]
    for ax, value in zip(axes, top):
        hist = trend_df[trend_df["value"] == value].sort_values("period_start")
        fc = forecast_df[forecast_df["value"] == value].sort_values("ds")
        ax.plot(hist["period_start"], hist["trend_score"], marker="o", label="actual")
        ax.plot(fc["ds"], fc["yhat"], linestyle="--", label="forecast")
        if "yhat_lower" in fc.columns and "yhat_upper" in fc.columns:
            ax.fill_between(fc["ds"], fc["yhat_lower"], fc["yhat_upper"], alpha=0.15)
        ax.set_title(_short_label(str(value), max_len=40))
        ax.set_ylabel("Trend Score")
        ax.legend(frameon=False, loc="upper left")
    axes[-1].set_xlabel("Week")
    fig.suptitle("Forecasts vs Actuals (Top 3 Category+Attribute)", y=1.02)
    _save(fig, "forecast_top3.png")


def forecast_metrics_table(df: pd.DataFrame) -> None:
    if df.empty:
        return
    view = df.copy()
    cols = ["model", "value", "mae", "rmse", "mape", "smape"]
    view = view[cols]
    view["model"] = pd.Categorical(view["model"], categories=["prophet", "arima"], ordered=True)
    view = view.sort_values(["value", "model"])
    for col in ["mae", "rmse", "mape", "smape"]:
        view[col] = view[col].map(lambda v: f"{v:.2f}" if pd.notna(v) else "")
    fig, ax = plt.subplots(figsize=(10, 0.5 * len(view) + 1.5))
    ax.axis("off")
    tbl = ax.table(cellText=view.values, colLabels=view.columns, loc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9)
    tbl.scale(1, 1.25)
    try:
        tbl.auto_set_column_width(col=list(range(len(view.columns))))
    except Exception:
        pass
    ax.set_title("Forecast Backtest Metrics (Holdout)")
    _save(fig, "forecast_metrics_table.png")


def forecast_mae_comparison(df: pd.DataFrame) -> None:
    if df.empty:
        return
    view = df.copy()
    if not {"model", "value", "mae"}.issubset(view.columns):
        return
    view = view.dropna(subset=["mae"])
    if view.empty:
        return
    view["model"] = view["model"].str.lower()
    view = view[view["model"].isin(["prophet", "arima"])]
    pivot = view.pivot_table(index="value", columns="model", values="mae", aggfunc="mean")
    if pivot.empty:
        return
    pivot = pivot.sort_values(by=pivot.columns.min(), ascending=False)
    fig, ax = plt.subplots(figsize=(9, 5))
    pivot.plot(kind="bar", ax=ax, color=["#457b9d", "#e76f51"])
    ax.set_title("MAE Comparison (Prophet vs ARIMA)")
    ax.set_xlabel("Category")
    ax.set_ylabel("MAE")
    ax.legend(frameon=False, title="Model")
    ax.tick_params(axis="x", rotation=30)
    _save(fig, "forecast_mae_comparison.png")


def cluster_summary(df: pd.DataFrame) -> None:
    if df.empty:
        return
    counts = df.groupby("cluster_id")["trend_key"].count().sort_index()
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(counts.index.astype(str), counts.values, color="#6c757d")
    ax.set_title("Cluster Sizes (KMeans on CLIP Embeddings)")
    ax.set_xlabel("Cluster ID")
    ax.set_ylabel("Trend Count")
    _save(fig, "cluster_sizes.png")


def main() -> None:
    _setup_style()
    trend_df = _safe_read(IMAGE_TRENDS)
    feat_df = _safe_read(IMAGE_FEATURES)
    forecast_df = _safe_read(FORECASTS)
    metrics_df = _safe_read(FORECAST_METRICS)
    cluster_df = _safe_read(CLUSTERS)

    if trend_df is not None:
        trend_index_timeseries(trend_df)
        trend_heatmap(trend_df)
        top_movers(trend_df)
        if forecast_df is not None:
            forecast_plot(trend_df, forecast_df)
    if feat_df is not None:
        attribute_breakdown(feat_df)
        color_pattern_distribution(feat_df)
    if metrics_df is not None:
        forecast_metrics_table(metrics_df)
        forecast_mae_comparison(metrics_df)
    if cluster_df is not None:
        cluster_summary(cluster_df)


if __name__ == "__main__":
    main()
