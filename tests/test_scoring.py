import pandas as pd
from datetime import datetime, timezone

from ftp.demo_data import make_demo_signals
from ftp.scoring import score_trends


def test_score_runs():
    now = datetime.now(timezone.utc)
    signals = make_demo_signals(now, n_trends=5, n_signals=500)

    out = score_trends(
        signals=signals,
        now=now,
        current_days=7,
        previous_days=7,
        half_life_days=14,
        presence_threshold=10.0,
        min_platforms_for_bonus=2,
        staging={
            "emerging": {"min_growth": 0.05, "min_volume": 20.0},
            "rising": {"min_growth": 0.12, "min_volume": 80.0},
            "peaking": {"max_growth": 0.06, "min_volume": 200.0},
        },
    )
    assert isinstance(out, pd.DataFrame)
    assert "momentum_score" in out.columns
