import pandas as pd

from ftp.ingest import validate_and_normalize_signals


def test_validate_and_normalize_signals_drops_invalid():
    df = pd.DataFrame(
        [
            {"trend_id": "T1", "platform": "Reddit", "timestamp": "2025-01-01", "engagement_score": 10.0, "country": "us"},
            {"trend_id": "T2", "platform": "Instagram", "timestamp": "not-a-date", "engagement_score": 5.0, "country": "gb"},
        ]
    )

    out, report = validate_and_normalize_signals(df)

    assert report["rows_in"] == 2
    assert report["rows_out"] == 1
    assert report["rows_dropped"] == 1
    assert out.iloc[0]["platform"] == "reddit"
    assert out.iloc[0]["country"] == "US"
