from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import json
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.cluster import KMeans

try:
    from statsmodels.tsa.arima.model import ARIMA  # type: ignore
except Exception:  # pragma: no cover - optional dependency
    ARIMA = None  # type: ignore[assignment]

try:
    from prophet import Prophet  # type: ignore
except Exception:  # pragma: no cover - optional dependency
    Prophet = None  # type: ignore[assignment]

try:
    import xgboost as xgb  # type: ignore
except Exception:  # pragma: no cover - optional dependency
    xgb = None  # type: ignore[assignment]


@dataclass(frozen=True)
class ModelingConfig:
    label_quantile: float = 0.8
    min_points: int = 2
    horizon_weeks: int = 4
    kmeans_k: int = 8
    series_dimension: str = "style"
    classification_dimension: str = "category"
    forecast_dimension: str = "category_attr"
    forecast_metric_dimension: Optional[str] = None
    cluster_trend_key: str = "style"
    random_state: int = 42
    enable_classification: bool = True
    enable_forecast: bool = True
    forecast_holdout_weeks: int = 2


def _ensure_datetime(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, utc=True, errors="coerce")


def build_category_timeseries(image_trend_index: pd.DataFrame, *, dimension: str) -> pd.DataFrame:
    if image_trend_index.empty:
        return pd.DataFrame()
    df = image_trend_index.copy()
    df = df[df["dimension"] == dimension].copy()
    if df.empty:
        return pd.DataFrame()
    df["period_start"] = _ensure_datetime(df["period_start"])
    df = df.sort_values(["value", "period_start"])
    return df[["period_start", "value", "trend_score", "image_count"]]


def _dimension_stats(df: pd.DataFrame, dimension: str) -> Tuple[int, int]:
    subset = df[df["dimension"] == dimension]
    if subset.empty:
        return 0, 0
    return subset["value"].nunique(), subset["period_start"].nunique()


def _select_dimension(image_trend_index: pd.DataFrame, preferred: str) -> str:
    if image_trend_index.empty or "dimension" not in image_trend_index.columns:
        return preferred
    dims = [str(d) for d in image_trend_index["dimension"].dropna().unique().tolist()]
    candidates = [preferred] + [
        d for d in ("category_attr", "category", "style", "pattern", "color") if d != preferred
    ]
    for dim in candidates:
        if dim not in dims:
            continue
        values, periods = _dimension_stats(image_trend_index, dim)
        if values >= 2 and periods >= 2:
            return dim
    if preferred in dims:
        return preferred
    return dims[0] if dims else preferred


def _add_lag_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["trend_score_lag1"] = df.groupby("value")["trend_score"].shift(1).fillna(0.0)
    df["trend_score_roll4"] = df.groupby("value")["trend_score"].transform(lambda s: s.rolling(4, min_periods=1).mean())
    df["trend_score_std4"] = df.groupby("value")["trend_score"].transform(lambda s: s.rolling(4, min_periods=1).std()).fillna(0.0)
    df["trend_score_roll4"] = df["trend_score_roll4"].fillna(df["trend_score"])
    df["growth_log"] = np.log1p(df["trend_score"]) - np.log1p(df["trend_score_lag1"])
    return df


def build_classification_dataset(
    series_df: pd.DataFrame,
    *,
    label_quantile: float,
) -> pd.DataFrame:
    if series_df.empty:
        return pd.DataFrame()
    df = series_df.copy()
    df = _add_lag_features(df)
    df["next_period"] = df.groupby("value")["period_start"].shift(-1)
    df["next_trend_score"] = df.groupby("value")["trend_score"].shift(-1)
    df = df.dropna(subset=["next_period", "next_trend_score"])
    if df.empty:
        return pd.DataFrame()
    thresholds = (
        df.groupby("next_period")["next_trend_score"]
        .quantile(label_quantile)
        .reset_index()
        .rename(columns={"next_trend_score": "next_threshold"})
    )
    df = df.merge(thresholds, on="next_period", how="left")
    df["is_trending"] = (df["next_trend_score"] >= df["next_threshold"]).astype(int)
    return df


def _time_split(df: pd.DataFrame, test_frac: float = 0.2) -> Tuple[pd.DataFrame, pd.DataFrame]:
    weeks = sorted(df["period_start"].dropna().unique().tolist())
    if not weeks:
        return df.iloc[0:0], df
    if len(weeks) < 2:
        shuffled = df.sample(frac=1.0, random_state=42)
        split_idx = max(1, int(len(shuffled) * (1 - test_frac)))
        train = shuffled.iloc[:split_idx]
        test = shuffled.iloc[split_idx:]
        return train, test
    split_idx = max(1, int(len(weeks) * (1 - test_frac)))
    train_weeks = set(weeks[:split_idx])
    train = df[df["period_start"].isin(train_weeks)]
    test = df[~df["period_start"].isin(train_weeks)]
    return train, test


def train_classifiers(
    dataset: pd.DataFrame,
    *,
    out_dir: Path,
    cfg: ModelingConfig,
) -> None:
    if dataset.empty:
        return
    feature_cols = [
        "trend_score",
        "image_count",
        "trend_score_lag1",
        "trend_score_roll4",
        "trend_score_std4",
        "growth_log",
    ]
    dataset = dataset.dropna(subset=feature_cols + ["is_trending"])
    if dataset.empty:
        return
    train, test = _time_split(dataset)
    if train.empty or test.empty:
        return
    X_train = train[feature_cols]
    y_train = train["is_trending"]
    X_test = test[feature_cols]
    y_test = test["is_trending"]

    metrics_rows: List[Dict[str, object]] = []
    pred_rows: List[Dict[str, object]] = []
    fi_rows: List[Dict[str, object]] = []

    lr = LogisticRegression(max_iter=1000, random_state=cfg.random_state)
    lr.fit(X_train, y_train)
    lr_pred = lr.predict(X_test)
    lr_prob = lr.predict_proba(X_test)[:, 1] if hasattr(lr, "predict_proba") else None
    metrics_rows.append(
        {
            "model": "logreg",
            "accuracy": accuracy_score(y_test, lr_pred),
            "f1": f1_score(y_test, lr_pred),
            "roc_auc": roc_auc_score(y_test, lr_prob) if lr_prob is not None else None,
        }
    )
    for col, coef in zip(feature_cols, lr.coef_[0]):
        fi_rows.append({"model": "logreg", "feature": col, "importance": float(coef)})

    rf = RandomForestClassifier(n_estimators=200, random_state=cfg.random_state)
    rf.fit(X_train, y_train)
    rf_pred = rf.predict(X_test)
    rf_prob = rf.predict_proba(X_test)[:, 1] if hasattr(rf, "predict_proba") else None
    metrics_rows.append(
        {
            "model": "random_forest",
            "accuracy": accuracy_score(y_test, rf_pred),
            "f1": f1_score(y_test, rf_pred),
            "roc_auc": roc_auc_score(y_test, rf_prob) if rf_prob is not None else None,
        }
    )
    for col, imp in zip(feature_cols, rf.feature_importances_):
        fi_rows.append({"model": "random_forest", "feature": col, "importance": float(imp)})

    if xgb is not None:
        xgb_model = xgb.XGBClassifier(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.1,
            subsample=0.9,
            colsample_bytree=0.9,
            random_state=cfg.random_state,
            eval_metric="logloss",
        )
        xgb_model.fit(X_train, y_train)
        xgb_pred = xgb_model.predict(X_test)
        xgb_prob = xgb_model.predict_proba(X_test)[:, 1]
        metrics_rows.append(
            {
                "model": "xgboost",
                "accuracy": accuracy_score(y_test, xgb_pred),
                "f1": f1_score(y_test, xgb_pred),
                "roc_auc": roc_auc_score(y_test, xgb_prob),
            }
        )
        for col, imp in zip(feature_cols, xgb_model.feature_importances_):
            fi_rows.append({"model": "xgboost", "feature": col, "importance": float(imp)})

    for idx, row in test.iterrows():
        pred_rows.append(
            {
                "period_start": row["period_start"],
                "value": row["value"],
                "is_trending": int(row["is_trending"]),
                "logreg_pred": int(lr_pred[list(test.index).index(idx)]),
                "rf_pred": int(rf_pred[list(test.index).index(idx)]),
            }
        )

    pd.DataFrame(metrics_rows).to_csv(out_dir / "classification_metrics.csv", index=False)
    pd.DataFrame(fi_rows).to_csv(out_dir / "classification_feature_importance.csv", index=False)
    pd.DataFrame(pred_rows).to_csv(out_dir / "classification_predictions.csv", index=False)


def _forecast_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, Optional[float]]:
    if y_true.size == 0:
        return {"mae": None, "rmse": None, "mape": None, "smape": None}
    err = y_true - y_pred
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err**2)))
    mask = y_true != 0
    if np.any(mask):
        mape = float(np.mean(np.abs(err[mask] / y_true[mask])) * 100.0)
    else:
        mape = None
    denom = (np.abs(y_true) + np.abs(y_pred)) / 2.0
    smape = float(np.mean(np.where(denom == 0, 0.0, np.abs(err) / denom)) * 100.0)
    return {"mae": mae, "rmse": rmse, "mape": mape, "smape": smape}


def forecast_categories(
    series_df: pd.DataFrame,
    *,
    out_dir: Path,
    cfg: ModelingConfig,
    metric_series_df: Optional[pd.DataFrame] = None,
    metric_dimension: Optional[str] = None,
) -> None:
    if series_df.empty:
        return
    series_df = series_df.copy()
    series_df = series_df.sort_values(["value", "period_start"])
    metrics_df = metric_series_df.copy() if metric_series_df is not None else series_df
    metrics_df = metrics_df.sort_values(["value", "period_start"])
    prophet_rows: List[Dict[str, object]] = []
    arima_rows: List[Dict[str, object]] = []
    metric_rows: List[Dict[str, object]] = []
    errors: List[str] = []
    holdout = max(0, int(cfg.forecast_holdout_weeks))

    for value, group in series_df.groupby("value"):
        group = group.dropna(subset=["period_start", "trend_score"])
        if len(group) < cfg.min_points:
            continue
        group = group.sort_values("period_start")
        ds = group["period_start"].dt.tz_convert(None)
        y = group["trend_score"].astype(float)

        if Prophet is not None:
            try:
                model = Prophet()
                data = pd.DataFrame({"ds": ds, "y": y})
                model.fit(data)
                future = model.make_future_dataframe(periods=cfg.horizon_weeks, freq="W-MON")
                forecast = model.predict(future).tail(cfg.horizon_weeks)
                for _, row in forecast.iterrows():
                    prophet_rows.append(
                        {
                            "value": value,
                            "ds": row["ds"],
                            "yhat": float(row["yhat"]),
                            "yhat_lower": float(row["yhat_lower"]),
                            "yhat_upper": float(row["yhat_upper"]),
                        }
                    )
            except Exception as exc:
                errors.append(f"prophet:{value}:{exc}")

        if ARIMA is not None and len(y) >= 3:
            try:
                model = ARIMA(y.values, order=(1, 1, 1)).fit()
                preds = model.forecast(steps=cfg.horizon_weeks)
                last_date = ds.iloc[-1]
                for i, pred in enumerate(preds, 1):
                    arima_rows.append(
                        {
                            "value": value,
                            "ds": last_date + pd.Timedelta(weeks=i),
                            "yhat": float(pred),
                        }
                    )
            except Exception as exc:
                errors.append(f"arima:{value}:{exc}")
                continue

    if holdout > 0:
        for value, metric_group in metrics_df.groupby("value"):
            metric_group = metric_group.dropna(subset=["period_start", "trend_score"]).sort_values("period_start")
            if len(metric_group) <= holdout + 1:
                continue
            metric_ds = metric_group["period_start"].dt.tz_convert(None)
            metric_y = metric_group["trend_score"].astype(float)
            train_y = metric_y.iloc[:-holdout]
            train_ds = metric_ds.iloc[:-holdout]
            test_y = metric_y.iloc[-holdout:]
            if Prophet is not None:
                try:
                    model = Prophet()
                    train_data = pd.DataFrame({"ds": train_ds, "y": train_y})
                    model.fit(train_data)
                    future = model.make_future_dataframe(periods=holdout, freq="W-MON")
                    forecast = model.predict(future).tail(holdout)
                    preds = forecast["yhat"].astype(float).to_numpy()
                    metrics = _forecast_metrics(test_y.to_numpy(), preds)
                    metric_rows.append(
                        {
                            "model": "prophet",
                            "value": value,
                            "dimension": metric_dimension,
                            "horizon_weeks": holdout,
                            "n": int(len(test_y)),
                            **metrics,
                        }
                    )
                except Exception as exc:
                    errors.append(f"prophet_backtest:{value}:{exc}")
            if ARIMA is not None and len(train_y) >= 3:
                try:
                    model = ARIMA(train_y.values, order=(1, 1, 1)).fit()
                    preds = model.forecast(steps=holdout).astype(float)
                    metrics = _forecast_metrics(test_y.to_numpy(), preds)
                    metric_rows.append(
                        {
                            "model": "arima",
                            "value": value,
                            "dimension": metric_dimension,
                            "horizon_weeks": holdout,
                            "n": int(len(test_y)),
                            **metrics,
                        }
                    )
                except Exception as exc:
                    errors.append(f"arima_backtest:{value}:{exc}")

    if prophet_rows:
        pd.DataFrame(prophet_rows).to_csv(out_dir / "category_forecasts_prophet.csv", index=False)
    if arima_rows:
        pd.DataFrame(arima_rows).to_csv(out_dir / "category_forecasts_arima.csv", index=False)
    if metric_rows:
        pd.DataFrame(metric_rows).to_csv(out_dir / "forecast_metrics.csv", index=False)
    if errors:
        (out_dir / "forecast_errors.txt").write_text("\n".join(errors), encoding="utf-8")


def cluster_trend_embeddings(
    image_run: Path,
    *,
    out_dir: Path,
    cfg: ModelingConfig,
) -> None:
    emb_path = image_run / "image_embeddings.npy"
    idx_path = image_run / "image_embeddings_index.csv"
    if not emb_path.exists() or not idx_path.exists():
        return
    embeddings = np.load(emb_path)
    idx = pd.read_csv(idx_path)
    if idx.empty:
        return
    key = cfg.cluster_trend_key
    if key not in idx.columns:
        for fallback in ("category", "style", "pattern", "color"):
            if fallback in idx.columns:
                key = fallback
                break
    idx = idx.dropna(subset=["clip_embedding_idx", key])
    if idx.empty:
        return
    idx["clip_embedding_idx"] = idx["clip_embedding_idx"].astype(int)
    idx = idx[idx["clip_embedding_idx"] < len(embeddings)]
    if idx.empty:
        return
    grouped = idx.groupby(key)["clip_embedding_idx"].apply(list)
    trend_vectors: List[np.ndarray] = []
    trend_keys: List[str] = []
    for trend_key, indices in grouped.items():
        vecs = embeddings[indices]
        trend_vectors.append(vecs.mean(axis=0))
        trend_keys.append(str(trend_key))
    if len(trend_vectors) < cfg.kmeans_k:
        return
    km = KMeans(n_clusters=cfg.kmeans_k, random_state=cfg.random_state, n_init=10)
    labels = km.fit_predict(np.stack(trend_vectors))
    rows = []
    for key, label, vec in zip(trend_keys, labels, trend_vectors):
        rows.append(
            {
                "trend_key": key,
                "cluster_id": int(label),
                "cluster_size": int((labels == label).sum()),
            }
        )
    pd.DataFrame(rows).to_csv(out_dir / "trend_embedding_clusters.csv", index=False)


def run_models(
    *,
    cfg: Dict[str, object],
    image_run: Optional[Path],
    out_dir: Optional[Path] = None,
) -> Path:
    now = datetime.now(timezone.utc)
    run_id = cfg.get("project", {}).get("run_id") or now.strftime("%Y%m%d_%H%M%S")
    if out_dir is None:
        out_dir = Path("data/processed") / f"{run_id}_models"
    out_dir.mkdir(parents=True, exist_ok=True)
    series_dimension: Optional[str] = None
    classification_dimension: Optional[str] = None
    forecast_dimension: Optional[str] = None

    model_cfg = ModelingConfig()
    modeling_cfg = cfg.get("modeling", {}) if isinstance(cfg.get("modeling"), dict) else {}
    model_cfg = ModelingConfig(**{**model_cfg.__dict__, **modeling_cfg})

    if image_run is None:
        candidates = sorted(Path("data/processed").glob("*_image_trends"))
        image_run = candidates[-1] if candidates else None

    if image_run is not None and image_run.exists():
        image_index_path = image_run / "image_trend_index.csv"
        if image_index_path.exists():
            image_index = pd.read_csv(image_index_path)
            forecast_dimension = _select_dimension(
                image_index,
                model_cfg.forecast_dimension or model_cfg.series_dimension,
            )
            metric_dimension = _select_dimension(
                image_index,
                model_cfg.forecast_metric_dimension
                or model_cfg.forecast_dimension
                or model_cfg.series_dimension,
            )
            series_dimension = forecast_dimension
            forecast_series = build_category_timeseries(image_index, dimension=forecast_dimension)
            metric_series = build_category_timeseries(image_index, dimension=metric_dimension)
            if model_cfg.enable_classification:
                classification_dimension = _select_dimension(
                    image_index,
                    model_cfg.classification_dimension or model_cfg.series_dimension,
                )
                classification_series = build_category_timeseries(image_index, dimension=classification_dimension)
                dataset = build_classification_dataset(classification_series, label_quantile=model_cfg.label_quantile)
                train_classifiers(dataset, out_dir=out_dir, cfg=model_cfg)
                series_dimension = classification_dimension
            if model_cfg.enable_forecast:
                forecast_categories(
                    forecast_series,
                    out_dir=out_dir,
                    cfg=model_cfg,
                    metric_series_df=metric_series,
                    metric_dimension=metric_dimension,
                )
        cluster_trend_embeddings(image_run, out_dir=out_dir, cfg=model_cfg)

    meta = {
        "run_id": out_dir.name,
        "image_run": str(image_run) if image_run is not None else None,
        "series_dimension": series_dimension if image_run is not None else None,
        "classification_dimension": classification_dimension if image_run is not None else None,
        "forecast_dimension": forecast_dimension if image_run is not None else None,
        "forecast_metric_dimension": metric_dimension if image_run is not None else None,
        "classification_enabled": bool(model_cfg.enable_classification),
        "forecast_enabled": bool(model_cfg.enable_forecast),
        "generated_at_utc": now.isoformat(),
    }
    (out_dir / "modeling_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return out_dir
