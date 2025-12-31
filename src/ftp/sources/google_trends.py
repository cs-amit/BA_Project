from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List
import re
import time

import pandas as pd

try:
    from pytrends.request import TrendReq
except Exception:  # pragma: no cover - optional dependency
    TrendReq = None  # type: ignore[assignment]


def _slugify_keyword(s: str) -> str:
    return "-".join([t for t in s.lower().strip().split() if t])


def _chunk_list(items: list[str], size: int) -> list[list[str]]:
    if size <= 0:
        return [items]
    return [items[i : i + size] for i in range(0, len(items), size)]


def _ensure_pytrends() -> None:
    if TrendReq is None:
        raise ImportError("pytrends is not installed. Install with: pip install pytrends")


def _dedupe_terms(terms: list[str]) -> list[str]:
    seen = set()
    out = []
    for t in terms:
        tt = t.strip()
        if not tt:
            continue
        low = tt.lower()
        if low in seen:
            continue
        seen.add(low)
        out.append(tt)
    return out


def _filter_terms_by_lexicon(terms: list[str], lexicon: list[str]) -> list[str]:
    if not lexicon:
        return terms
    lex = {t.strip().lower() for t in lexicon if t.strip()}
    if not lex:
        return terms
    out = []
    for term in terms:
        words = re.findall(r"[A-Za-z]+", term.lower())
        if any(w in lex for w in words):
            out.append(term)
    return out


def _read_seed_terms(path: Path) -> list[str]:
    if not path.exists():
        return []
    terms = []
    for line in path.read_text(encoding="utf-8").splitlines():
        term = line.strip()
        if term:
            terms.append(term)
    return _dedupe_terms(terms)


def _write_seed_terms(path: Path, terms: list[str], max_terms: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    deduped = _dedupe_terms(terms)
    if max_terms > 0:
        deduped = deduped[:max_terms]
    path.write_text("\n".join(deduped) + "\n", encoding="utf-8")


def _build_payload_with_retry(
    pytrends: TrendReq,
    *,
    max_retries: int,
    retry_wait_seconds: float,
    request_sleep_seconds: float,
    skip_on_error: bool,
    **kwargs: Any,
) -> bool:
    for attempt in range(max_retries + 1):
        try:
            pytrends.build_payload(**kwargs)
            if request_sleep_seconds > 0:
                time.sleep(request_sleep_seconds)
            return True
        except Exception:
            if attempt >= max_retries:
                if skip_on_error:
                    return False
                raise
            if retry_wait_seconds > 0:
                time.sleep(retry_wait_seconds * (2**attempt))
    return False


def scrape_google_trends_signals(cfg: Dict[str, Any], *, now: datetime) -> pd.DataFrame:
    _ensure_pytrends()
    pd.set_option("future.no_silent_downcasting", True)
    keywords = [str(k).strip() for k in cfg.get("keywords", []) if str(k).strip()]
    if not keywords:
        return pd.DataFrame(columns=["signal_id", "trend_id", "platform", "text_snippet", "engagement_score", "timestamp", "country"])

    hl = cfg.get("hl", "en-US")
    tz = int(cfg.get("tz", 0))
    cat = int(cfg.get("category", 0))
    timeframe = cfg.get("timeframe", "today 12-m")
    geos = cfg.get("geo", [""]) or [""]
    max_keywords = int(cfg.get("max_keywords", 5))
    expand_related = bool(cfg.get("expand_related", False))
    related_top_n = int(cfg.get("related_top_n", 10))
    related_max_total = int(cfg.get("related_max_total", 200))
    related_use_rising = bool(cfg.get("related_use_rising", True))
    use_trending_searches = bool(cfg.get("use_trending_searches", False))
    trending_pn = cfg.get("trending_pn", "united_states")
    trending_max = int(cfg.get("trending_max", 50))
    trending_require_fashion_term = bool(cfg.get("trending_require_fashion_term", False))
    fashion_terms = list(cfg.get("fashion_terms", []))
    fashion_terms_path = cfg.get("fashion_terms_path")
    if fashion_terms_path:
        try:
            fashion_terms.extend(
                [
                    line.strip()
                    for line in Path(fashion_terms_path).read_text(encoding="utf-8").splitlines()
                    if line.strip()
                ]
            )
        except Exception:
            pass
    request_sleep_seconds = float(cfg.get("request_sleep_seconds", 0))
    max_retries = int(cfg.get("max_retries", 0))
    retry_wait_seconds = float(cfg.get("retry_wait_seconds", 0))
    skip_on_error = bool(cfg.get("skip_on_error", True))
    max_batches = int(cfg.get("max_batches", 0))
    seed_cache_path = cfg.get("seed_cache_path")
    seed_cache_use = bool(cfg.get("seed_cache_use", False))
    seed_cache_add = bool(cfg.get("seed_cache_add", False))
    seed_cache_max = int(cfg.get("seed_cache_max", 500))

    pytrends = TrendReq(hl=hl, tz=tz)
    rows: List[Dict[str, Any]] = []

    if seed_cache_use and seed_cache_path:
        seed_terms = _read_seed_terms(Path(seed_cache_path))
        keywords = _dedupe_terms(keywords + seed_terms)

    if use_trending_searches:
        try:
            trending_df = pytrends.trending_searches(pn=str(trending_pn))
            if trending_df is not None and not trending_df.empty:
                trending_terms = [str(t).strip() for t in trending_df.iloc[:, 0].tolist() if str(t).strip()]
                if trending_max > 0:
                    trending_terms = trending_terms[:trending_max]
                if trending_require_fashion_term:
                    trending_terms = _filter_terms_by_lexicon(trending_terms, fashion_terms)
                keywords = _dedupe_terms(keywords + trending_terms)
        except Exception:
            pass

    if expand_related:
        related_terms: List[str] = []
        for kw_batch in _chunk_list(keywords, max_keywords):
            ok = _build_payload_with_retry(
                pytrends,
                max_retries=max_retries,
                retry_wait_seconds=retry_wait_seconds,
                request_sleep_seconds=request_sleep_seconds,
                skip_on_error=skip_on_error,
                kw_list=kw_batch,
                cat=cat,
                timeframe=timeframe,
                geo="",
                gprop="",
            )
            if not ok:
                continue
            related = pytrends.related_queries() or {}
            for kw in kw_batch:
                item = related.get(kw) or {}
                top_df = item.get("top")
                if top_df is not None and not top_df.empty:
                    related_terms.extend([str(q) for q in top_df["query"].head(related_top_n)])
                if related_use_rising:
                    rising_df = item.get("rising")
                    if rising_df is not None and not rising_df.empty:
                        related_terms.extend([str(q) for q in rising_df["query"].head(related_top_n)])
            if len(related_terms) >= related_max_total:
                break
        expanded = _dedupe_terms(related_terms)
        if related_max_total > 0:
            expanded = expanded[:related_max_total]
        keywords = _dedupe_terms(keywords + expanded)
        if seed_cache_add and seed_cache_path:
            _write_seed_terms(Path(seed_cache_path), keywords, max_terms=seed_cache_max)

    for geo in geos:
        geo = str(geo or "").upper()
        batch_count = 0
        for kw_batch in _chunk_list(keywords, max_keywords):
            if max_batches > 0 and batch_count >= max_batches:
                break
            ok = _build_payload_with_retry(
                pytrends,
                max_retries=max_retries,
                retry_wait_seconds=retry_wait_seconds,
                request_sleep_seconds=request_sleep_seconds,
                skip_on_error=skip_on_error,
                kw_list=kw_batch,
                cat=cat,
                timeframe=timeframe,
                geo=geo,
                gprop="",
            )
            if not ok:
                batch_count += 1
                continue
            iot = None
            for attempt in range(max_retries + 1):
                try:
                    iot = pytrends.interest_over_time()
                    break
                except Exception:
                    if attempt >= max_retries:
                        if skip_on_error:
                            iot = None
                            break
                        raise
                    if retry_wait_seconds > 0:
                        time.sleep(retry_wait_seconds * (2**attempt))
            batch_count += 1
            if iot is None or iot.empty:
                continue
            iot = iot.drop(columns=["isPartial"], errors="ignore")
            for ts, row in iot.iterrows():
                ts = pd.to_datetime(ts)
                if ts.tzinfo is None:
                    ts = ts.tz_localize(timezone.utc)
                for kw in kw_batch:
                    val = row.get(kw)
                    if pd.isna(val):
                        continue
                    trend_id = f"gt:{_slugify_keyword(kw)}"
                    rows.append(
                        {
                            "signal_id": f"gt_{trend_id}_{ts.date().isoformat()}_{geo or 'GLOBAL'}",
                            "trend_id": trend_id,
                            "platform": "google_trends",
                            "text_snippet": kw,
                            "engagement_score": float(val),
                            "timestamp": ts,
                            "country": geo or None,
                        }
                    )

    return pd.DataFrame(rows)
