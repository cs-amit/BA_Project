from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Dict, Tuple

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class DecayConfig:
    half_life_days: float = 14.0


def freshness_weight(ts: pd.Series, now: datetime, half_life_days: float) -> pd.Series:
    """
    Exponential decay: w = 0.5^(age/half_life) = exp(-ln(2)*age/half_life)
    """
    age_days = (pd.to_datetime(now) - pd.to_datetime(ts)).dt.total_seconds() / (3600 * 24)
    # guard against future timestamps producing w > 1
    age_days = age_days.clip(lower=0)
    return np.exp(-np.log(2) * age_days / half_life_days)


def compute_volume(
    df_signals: pd.DataFrame,
    now: datetime,
    half_life_days: float,
    platform_weights: Dict[str, float] | None = None,
) -> pd.DataFrame:
    """
    Row-level signal scoring: engagement adjusted by freshness.
    Adds:
      - w_fresh
      - signal_score
    """
    df = df_signals.copy()
    df["w_fresh"] = freshness_weight(df["timestamp"], now=now, half_life_days=half_life_days)
    df["signal_score"] = df["engagement_score"] * df["w_fresh"]
    if platform_weights:
        weights = df["platform"].astype(str).str.lower().map(platform_weights).fillna(1.0)
        df["platform_weight"] = weights
        df["signal_score"] = df["signal_score"] * weights
    return df


def window_sums(
    df: pd.DataFrame,
    now: datetime,
    current_days: int,
    previous_days: int
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Returns per (trend_id, platform, country):
      - vol_cur, n_cur
      - vol_prev, n_prev
    """
    ts = pd.to_datetime(df["timestamp"], errors="coerce")
    current_start = pd.to_datetime(now) - pd.Timedelta(days=current_days)
    prev_start = current_start - pd.Timedelta(days=previous_days)

    cur = df[ts >= current_start]
    prev = df[(ts >= prev_start) & (ts < current_start)]

    gcols = ["trend_id", "platform", "country"]

    cur_sum = cur.groupby(gcols, dropna=False).agg(
        vol_cur=("signal_score", "sum"),
        n_cur=("signal_score", "size"),
    ).reset_index()

    prev_sum = prev.groupby(gcols, dropna=False).agg(
        vol_prev=("signal_score", "sum"),
        n_prev=("signal_score", "size"),
    ).reset_index()

    return cur_sum, prev_sum


def growth(vol_cur: pd.Series, vol_prev: pd.Series) -> pd.Series:
    """
    log-diff reduces scale bias and rewards proportional growth
    """
    return np.log1p(vol_cur) - np.log1p(vol_prev)


def consistency_proxy(df_hist: pd.DataFrame, gcols: list[str], k_periods: int = 4) -> pd.DataFrame:
    """
    Simple proxy: variance of weekly growth over lookback; lower variance => higher consistency.
    df_hist must contain: trend_id, platform, country, period_idx, volume
    """
    df = df_hist.copy()
    df = df.sort_values(gcols + ["period_idx"])
    df["vol_prev"] = df.groupby(gcols)["volume"].shift(1).fillna(0.0)
    df["g"] = growth(df["volume"], df["vol_prev"])
    var = df.groupby(gcols)["g"].var().fillna(0.0).reset_index(name="var_g")
    var["consistency"] = 1.0 / (1.0 + var["var_g"])
    return var[gcols + ["consistency"]]


def breadth_bonus(platform_presence: int, min_platforms: int = 2) -> float:
    """
    Diminishing returns: 1.0 at min_platforms, then slowly increases.
    """
    if platform_presence < min_platforms:
        return 0.85  # penalize single-source "trend"
    return 1.0 + 0.15 * np.log1p(platform_presence - min_platforms + 1)


def classify_stage(vol_cur: float, g: float, staging: Dict) -> str:
    """
    Simple rule-based staging (tunable later)
    """
    if vol_cur <= 0.0:
        return "Declining"

    if vol_cur >= staging.get("peaking", {}).get("min_volume", 200.0) and g <= staging.get("peaking", {}).get("max_growth", 0.06):
        return "Peaking"
    if vol_cur >= staging.get("rising", {}).get("min_volume", 80.0) and g >= staging.get("rising", {}).get("min_growth", 0.12):
        return "Rising"
    if vol_cur >= staging.get("emerging", {}).get("min_volume", 20.0) and g >= staging.get("emerging", {}).get("min_growth", 0.05):
        return "Emerging"

    return "Rising" if g > 0 else "Declining"


def score_trends(
    signals: pd.DataFrame,
    now: datetime,
    current_days: int,
    previous_days: int,
    half_life_days: float,
    presence_threshold: float,
    min_platforms_for_bonus: int,
    staging: Dict,
    platform_weights: Dict[str, float] | None = None,
) -> pd.DataFrame:
    # row-level: add w_fresh + signal_score
    df = compute_volume(
        signals,
        now=now,
        half_life_days=half_life_days,
        platform_weights=platform_weights,
    )

    # platform-level window sums (+ counts)
    cur_sum, prev_sum = window_sums(df, now=now, current_days=current_days, previous_days=previous_days)

    merged = cur_sum.merge(prev_sum, on=["trend_id", "platform", "country"], how="outer").fillna(0.0)
    merged["g"] = growth(merged["vol_cur"], merged["vol_prev"])

    # platform presence at trend-country level (based on vol_cur threshold)
    pres = merged.assign(present=(merged["vol_cur"] >= presence_threshold)).groupby(
        ["trend_id", "country"], dropna=False
    )["present"].sum().reset_index(name="platform_presence")

    # momentum per platform (placeholder weight = 1.0)
    merged["momentum_platform"] = merged["g"] * 1.0

    # aggregate to trend-country
    agg = merged.groupby(["trend_id", "country"], dropna=False).agg(
        vol_cur=("vol_cur", "sum"),
        vol_prev=("vol_prev", "sum"),
        g=("g", "mean"),
        momentum=("momentum_platform", "mean"),
        signal_density=("n_cur", "sum"),  # total #signals in current window across platforms
    ).reset_index()

    out = agg.merge(pres, on=["trend_id", "country"], how="left").fillna({"platform_presence": 0})

    out["breadth_multiplier"] = out["platform_presence"].apply(
        lambda x: breadth_bonus(int(x), min_platforms_for_bonus)
    )
    out["momentum_score"] = out["momentum"] * out["breadth_multiplier"]

    out["local_stage"] = out.apply(lambda r: classify_stage(r["vol_cur"], r["g"], staging), axis=1)
    out["adoption_velocity"] = out["g"]  # interpretable proxy for now

    return out.sort_values("momentum_score", ascending=False)
