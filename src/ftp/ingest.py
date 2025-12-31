from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, Iterable, Tuple

import pandas as pd

try:
    import spacy
    from spacy.language import Language
    from spacy.tokens import Doc, Token
except Exception:  # pragma: no cover - optional dependency
    spacy = None  # type: ignore[assignment]
    Language = Any  # type: ignore[misc,assignment]
    Doc = Any  # type: ignore[misc,assignment]
    Token = Any  # type: ignore[misc,assignment]


REQUIRED_COLS = ("trend_id", "platform", "timestamp", "engagement_score")
OPTIONAL_COLS = ("signal_id", "text_snippet", "country")
DEFAULT_TREND_STOPWORDS = {
    "a",
    "an",
    "the",
    "and",
    "or",
    "but",
    "for",
    "to",
    "of",
    "in",
    "on",
    "with",
    "without",
    "by",
    "from",
    "is",
    "are",
    "was",
    "were",
    "be",
    "been",
    "this",
    "that",
    "these",
    "those",
    "it",
    "its",
    "as",
    "at",
    "if",
    "not",
    "your",
    "my",
    "our",
    "their",
    "kw",
    "subreddit",
}


def _normalize_strings(s: pd.Series) -> pd.Series:
    return s.astype(str).str.strip()


def _extract_tokens(text: str, *, min_token_len: int, stopwords: set[str]) -> list[str]:
    tokens = re.findall(r"[A-Za-z]+", text.lower())
    return [t for t in tokens if len(t) >= min_token_len and t not in stopwords]


_SPACY_CACHE: dict[str, Language] = {}
_SEED_CACHE: dict[tuple[str, tuple[str, ...]], list[Doc]] = {}


def _get_spacy(model: str) -> Language:
    if spacy is None:
        raise ImportError("spaCy is not installed. Install with: pip install spacy")
    if model not in _SPACY_CACHE:
        _SPACY_CACHE[model] = spacy.load(model)
    return _SPACY_CACHE[model]


def _get_seed_docs(nlp: Language, model: str, seed_terms: list[str]) -> list[Doc]:
    key = (model, tuple(seed_terms))
    if key not in _SEED_CACHE:
        _SEED_CACHE[key] = [nlp(t) for t in seed_terms]
    return _SEED_CACHE[key]


def _semantic_fashion_match(
    text: str,
    *,
    model: str,
    seed_terms: list[str],
    similarity_threshold: float,
    max_terms: int,
) -> bool:
    nlp = _get_spacy(model)
    doc = nlp(text)
    seed_docs = _get_seed_docs(nlp, model, seed_terms)

    candidates: list[Token] = []
    seen = set()
    for chunk in doc.noun_chunks:
        if chunk.root.i not in seen:
            seen.add(chunk.root.i)
            candidates.append(chunk.root)
    for tok in doc:
        if tok.pos_ in {"NOUN", "PROPN", "ADJ"} and tok.i not in seen:
            seen.add(tok.i)
            candidates.append(tok)

    if max_terms > 0:
        candidates = candidates[:max_terms]

    for tok in candidates:
        if not tok.has_vector:
            continue
        for seed in seed_docs:
            if seed.has_vector and tok.similarity(seed) >= similarity_threshold:
                return True
    return False


def filter_trend_ids(
    df: pd.DataFrame,
    *,
    cfg: Dict[str, Any] | None = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    if not cfg or not bool(cfg.get("enabled", False)):
        return df, {"enabled": False, "rows_in": int(len(df)), "rows_out": int(len(df)), "rows_dropped": 0}

    min_token_len = int(cfg.get("min_token_len", 3))
    min_tokens = int(cfg.get("min_tokens", 1))
    max_tokens = int(cfg.get("max_tokens", 4))
    max_length = int(cfg.get("max_length", 64))
    fallback_to_text = bool(cfg.get("fallback_to_text_snippet", True))
    stopwords = set(cfg.get("stopwords", DEFAULT_TREND_STOPWORDS))
    require_fashion_term = bool(cfg.get("require_fashion_term", False))
    fashion_terms = set(cfg.get("fashion_terms", []))
    fashion_terms_path = cfg.get("fashion_terms_path")
    if fashion_terms_path:
        try:
            terms = [
                line.strip()
                for line in Path(fashion_terms_path).read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            fashion_terms.update(terms)
        except Exception:
            pass
    semantic_cfg = cfg.get("semantic", {}) if isinstance(cfg.get("semantic"), dict) else {}
    semantic_enabled = bool(semantic_cfg.get("enabled", False))
    if semantic_enabled and spacy is None:
        semantic_enabled = False
    semantic_model = str(semantic_cfg.get("model", "en_core_web_md"))
    semantic_threshold = float(semantic_cfg.get("similarity_threshold", 0.55))
    semantic_max_terms = int(semantic_cfg.get("max_terms", 12))
    semantic_seed_terms = list(semantic_cfg.get("seed_terms", []))

    def _passes(text: str) -> bool:
        tokens = _extract_tokens(text, min_token_len=min_token_len, stopwords=stopwords)
        if len(tokens) < min_tokens:
            return False
        if max_tokens > 0 and len(tokens) > max_tokens:
            return False
        fashion_hit = bool(set(tokens).intersection(fashion_terms)) if fashion_terms else False
        semantic_hit = False
        if semantic_enabled and semantic_seed_terms:
            semantic_hit = _semantic_fashion_match(
                text,
                model=semantic_model,
                seed_terms=semantic_seed_terms,
                similarity_threshold=semantic_threshold,
                max_terms=semantic_max_terms,
            )
        if require_fashion_term and not (fashion_hit or semantic_hit):
            return False
        return True

    def _keep_row(row: pd.Series) -> bool:
        trend_val = row.get("trend_id")
        trend_id = "" if pd.isna(trend_val) else str(trend_val)
        if not trend_id or len(trend_id) > max_length:
            return False
        if _passes(trend_id):
            return True
        if fallback_to_text and "text_snippet" in row:
            snippet_val = row.get("text_snippet")
            snippet = "" if pd.isna(snippet_val) else str(snippet_val)
            return _passes(snippet)
        return False

    keep_mask = df.apply(_keep_row, axis=1)
    out = df.loc[keep_mask].copy()
    report = {
        "enabled": True,
        "rows_in": int(len(df)),
        "rows_out": int(len(out)),
        "rows_dropped": int(len(df) - len(out)),
        "min_token_len": min_token_len,
        "min_tokens": min_tokens,
        "max_tokens": max_tokens,
        "max_length": max_length,
        "fallback_to_text_snippet": fallback_to_text,
        "require_fashion_term": require_fashion_term,
        "semantic_enabled": semantic_enabled,
    }
    return out, report


def validate_and_normalize_signals(
    df: pd.DataFrame,
    *,
    column_map: Dict[str, str] | None = None,
    drop_invalid: bool = True,
    trend_filter: Dict[str, Any] | None = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Normalize scraped signal data into the expected schema.
    Returns (clean_df, report).
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("signals must be a pandas DataFrame")

    out = df.copy()
    if column_map:
        out = out.rename(columns=column_map)

    missing = [c for c in REQUIRED_COLS if c not in out.columns]
    if missing:
        raise ValueError(f"signals missing required columns: {missing}")

    # Normalize text-ish columns
    for col in ("trend_id", "platform", "country", "text_snippet", "signal_id"):
        if col in out.columns:
            out[col] = _normalize_strings(out[col])

    # Standardize platform and country
    out["platform"] = out["platform"].str.lower()
    if "country" in out.columns:
        out["country"] = out["country"].str.upper()

    # Coerce types
    out["timestamp"] = pd.to_datetime(out["timestamp"], errors="coerce", utc=True)
    out["engagement_score"] = pd.to_numeric(out["engagement_score"], errors="coerce")
    out["engagement_score"] = out["engagement_score"].clip(lower=0.0)

    # Drop rows missing required values
    invalid_mask = out[list(REQUIRED_COLS)].isna().any(axis=1)
    dropped = int(invalid_mask.sum())
    if drop_invalid and dropped > 0:
        out = out.loc[~invalid_mask].copy()

    report = {
        "rows_in": int(len(df)),
        "rows_out": int(len(out)),
        "rows_dropped_invalid": dropped,
        "missing_required_cols": missing,
    }

    if trend_filter:
        out, trend_report = filter_trend_ids(out, cfg=trend_filter)
        report["trend_filter"] = trend_report
        report["rows_out"] = int(len(out))
        report["rows_dropped_trend_filter"] = int(trend_report.get("rows_dropped", 0))
    return out, report
