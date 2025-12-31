from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import pandas as pd
import requests


def _slugify(s: str) -> str:
    return "-".join([t for t in re.findall(r"[A-Za-z0-9]+", s.lower()) if t])


def _find_next_data(html: str) -> Dict[str, Any] | None:
    match = re.search(r'<script id="__NEXT_DATA__" type="application/json">(.+?)</script>', html, re.DOTALL)
    if not match:
        return None
    try:
        return json.loads(match.group(1))
    except json.JSONDecodeError:
        return None


def _extract_json_objects(html: str) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for match in re.finditer(r"<script[^>]*>(.*?)</script>", html, re.DOTALL | re.IGNORECASE):
        content = match.group(1).strip()
        if not content or not (content.startswith("{") or content.startswith("[")):
            continue
        try:
            obj = json.loads(content)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            out.append(obj)
    return out


def _extract_terms_from_item(item: Dict[str, Any]) -> Tuple[str | None, float | None]:
    for key in ("term", "trend", "keyword", "query", "title", "name"):
        val = item.get(key)
        if isinstance(val, str) and val.strip():
            score = None
            for skey in ("volume", "score", "value", "rank"):
                sval = item.get(skey)
                if isinstance(sval, (int, float)):
                    score = float(sval)
                    break
            return val.strip(), score
    return None, None


def _collect_terms(obj: Any, max_terms: int) -> List[Tuple[str, float | None]]:
    out: List[Tuple[str, float | None]] = []

    def _visit(o: Any) -> None:
        nonlocal out
        if len(out) >= max_terms:
            return
        if isinstance(o, dict):
            if "trends" in o and isinstance(o["trends"], list):
                for item in o["trends"]:
                    if isinstance(item, dict):
                        term, score = _extract_terms_from_item(item)
                        if term:
                            out.append((term, score))
                            if len(out) >= max_terms:
                                return
            for v in o.values():
                _visit(v)
        elif isinstance(o, list):
            for v in o:
                _visit(v)

    _visit(obj)
    return out


def _dedupe_terms(terms: Iterable[Tuple[str, float | None]]) -> List[Tuple[str, float | None]]:
    seen = set()
    out = []
    for term, score in terms:
        low = term.lower()
        if low in seen:
            continue
        seen.add(low)
        out.append((term, score))
    return out


def _read_term_file(path: Path) -> List[str]:
    if not path.exists():
        return []
    terms = []
    for line in path.read_text(encoding="utf-8").splitlines():
        term = line.strip()
        if term:
            terms.append(term)
    return terms


def scrape_pinterest_trends_signals(cfg: Dict[str, Any], *, now: datetime) -> pd.DataFrame:
    url = cfg.get("url", "https://trends.pinterest.com/")
    urls = cfg.get("urls") or [url]
    max_terms = int(cfg.get("max_terms", 100))
    country = cfg.get("country")
    terms = [str(t).strip() for t in cfg.get("terms", []) if str(t).strip()]
    user_agent = cfg.get("user_agent", "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36")
    accept_language = cfg.get("accept_language", "en-US,en;q=0.9")
    debug_html_path = cfg.get("debug_html_path")
    debug_json_path = cfg.get("debug_json_path")
    fallback_terms_path = cfg.get("fallback_terms_path")
    fallback_terms = [str(t).strip() for t in cfg.get("fallback_terms", []) if str(t).strip()]
    fallback_terms_max = int(cfg.get("fallback_terms_max", 100))
    allow_empty = bool(cfg.get("allow_empty", False))

    rows: List[Dict[str, Any]] = []
    ts = now.astimezone(timezone.utc)

    if terms:
        for term in terms[:max_terms]:
            rows.append(
                {
                    "signal_id": f"pt_{_slugify(term)}_{ts.date().isoformat()}",
                    "trend_id": f"pt:{_slugify(term)}",
                    "platform": "pinterest",
                    "text_snippet": term,
                    "engagement_score": 1.0,
                    "timestamp": ts,
                    "country": country,
                }
            )
        return pd.DataFrame(rows)

    headers = {
        "User-Agent": user_agent,
        "Accept-Language": accept_language,
    }
    terms_with_scores: List[Tuple[str, float | None]] = []
    last_html = ""
    for url in urls:
        try:
            resp = requests.get(str(url), headers=headers, timeout=20)
            resp.raise_for_status()
        except requests.RequestException:
            continue
        last_html = resp.text
        data = _find_next_data(resp.text)
        if data is not None:
            terms_with_scores = _dedupe_terms(_collect_terms(data, max_terms=max_terms))
        if not terms_with_scores:
            for obj in _extract_json_objects(resp.text):
                terms_with_scores = _dedupe_terms(_collect_terms(obj, max_terms=max_terms))
                if terms_with_scores:
                    break
        if terms_with_scores:
            break
    if debug_html_path and last_html:
        debug_path = Path(debug_html_path)
        debug_path.parent.mkdir(parents=True, exist_ok=True)
        debug_path.write_text(last_html, encoding="utf-8")
    if debug_json_path and terms_with_scores:
        debug_path = Path(debug_json_path)
        debug_path.parent.mkdir(parents=True, exist_ok=True)
        debug_path.write_text(json.dumps({"terms": terms_with_scores}, indent=2), encoding="utf-8")
    if not terms_with_scores:
        if fallback_terms_path:
            fallback_terms = _read_term_file(Path(fallback_terms_path))[:fallback_terms_max]
            if fallback_terms:
                terms_with_scores = [(t, None) for t in fallback_terms]
        if not terms_with_scores and fallback_terms:
            terms_with_scores = [(t, None) for t in fallback_terms[:fallback_terms_max]]
        if not terms_with_scores:
            if allow_empty:
                return pd.DataFrame(columns=["signal_id", "trend_id", "platform", "text_snippet", "engagement_score", "timestamp", "country"])
            raise ValueError("Could not find Pinterest Trends data. Provide terms in config or update the parser.")

    for term, score in terms_with_scores:
        rows.append(
            {
                "signal_id": f"pt_{_slugify(term)}_{ts.date().isoformat()}",
                "trend_id": f"pt:{_slugify(term)}",
                "platform": "pinterest",
                "text_snippet": term,
                "engagement_score": float(score) if score is not None else 1.0,
                "timestamp": ts,
                "country": country,
            }
        )

    return pd.DataFrame(rows)
