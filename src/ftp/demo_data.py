from __future__ import annotations

import random
from datetime import datetime, timedelta

import numpy as np
import pandas as pd


def make_demo_signals(now: datetime, n_trends: int = 12, n_signals: int = 4000) -> pd.DataFrame:
    random.seed(7)
    np.random.seed(7)

    trends = [f"T{str(i).zfill(3)}" for i in range(1, n_trends + 1)]
    platforms = ["reddit", "google_trends", "instagram", "pinterest"]
    countries = ["US", "IN", "FR", "JP", "KR", "GB", "DE", "BR", "AE", "AU"]

    # assign each trend a hidden "true momentum"
    base = np.random.uniform(0.2, 1.5, size=n_trends)
    accel = np.random.uniform(-0.05, 0.18, size=n_trends)

    rows = []
    for i in range(n_signals):
        t_idx = np.random.randint(0, n_trends)
        trend_id = trends[t_idx]
        platform = random.choice(platforms)
        country = random.choice(countries)

        # timestamps across last 35 days
        age = np.random.randint(0, 35)
        ts = now - timedelta(days=int(age), hours=int(np.random.randint(0, 24)))

        # engagement: platform scale differences simulated, but later we'll normalize
        plat_scale = {"reddit": 1.0, "google_trends": 0.8, "instagram": 1.6, "pinterest": 1.1}[platform]
        # create a gentle upward or downward pattern with noise
        time_factor = max(0.1, base[t_idx] + accel[t_idx] * (35 - age) / 35.0)
        engagement = np.random.gamma(shape=2.0, scale=12.0) * plat_scale * time_factor

        rows.append(
            {
                "signal_id": f"S{i+1:06d}",
                "trend_id": trend_id,
                "platform": platform,
                "text_snippet": f"demo mention for {trend_id}",
                "engagement_score": float(engagement),
                "timestamp": ts,
                "country": country,
            }
        )

    return pd.DataFrame(rows)
