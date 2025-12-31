import pandas as pd
from datetime import datetime, timezone

from ftp.scoring import compute_volume  # uses freshness_weight internally

base = r"E:\BA_Project\fashion-trend-predictor\data\processed\20251224_210008"

signals = pd.read_parquet(base + r"\signals.parquet")
country = pd.read_csv(base + r"\trend_country_scores.csv")
global_ = pd.read_csv(base + r"\trend_global_scores.csv")

print("FILES LOADED:")
print("signals:", signals.shape)
print("trend_country_scores:", country.shape)
print("trend_global_scores:", global_.shape)

print("\nTOP 10 GLOBAL TRENDS:")
print(global_.head(10))

print("\nSIGNAL FRESHNESS CHECK (most recent 5):")
# recompute scores for inspection (use same half-life as pipeline config default or read from yaml)
now = datetime.now(timezone.utc)
signals_scored = compute_volume(signals, now=now, half_life_days=14.0)

print(
    signals_scored[["timestamp", "w_fresh", "engagement_score", "signal_score"]]
    .sort_values("timestamp", ascending=False)
    .head(5)
)
