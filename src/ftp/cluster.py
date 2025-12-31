from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


@dataclass(frozen=True)
class ClusterConfig:
    enabled: bool = False
    similarity_threshold: float = 0.78
    min_cluster_size: int = 2
    max_features: int = 3000
    ngram_min: int = 1
    ngram_max: int = 2
    use_text_snippet: bool = True
    max_snippets_per_trend: int = 3


class _UnionFind:
    def __init__(self, size: int) -> None:
        self.parent = list(range(size))
        self.rank = [0] * size

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra = self.find(a)
        rb = self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            self.parent[ra] = rb
        elif self.rank[ra] > self.rank[rb]:
            self.parent[rb] = ra
        else:
            self.parent[rb] = ra
            self.rank[ra] += 1


def _build_documents(
    signals: pd.DataFrame, cfg: ClusterConfig
) -> Tuple[List[str], List[str]]:
    trend_ids = signals["trend_id"].dropna().astype(str).unique().tolist()
    if not trend_ids:
        return [], []
    grouped = signals.groupby("trend_id", dropna=False)
    docs: List[str] = []
    for trend_id in trend_ids:
        parts = [str(trend_id)]
        if cfg.use_text_snippet and "text_snippet" in signals.columns:
            snippets = (
                grouped.get_group(trend_id)["text_snippet"]
                .dropna()
                .astype(str)
                .head(cfg.max_snippets_per_trend)
                .tolist()
            )
            parts.extend(snippets)
        docs.append(" ".join(parts))
    return trend_ids, docs


def _pick_representative(
    cluster_members: List[str],
    counts: pd.DataFrame,
) -> str:
    stats = counts[counts["trend_id"].isin(cluster_members)].copy()
    if stats.empty:
        return sorted(cluster_members)[0]
    stats = stats.sort_values(["signal_count", "engagement_sum", "trend_id"], ascending=[False, False, True])
    return str(stats.iloc[0]["trend_id"])


def cluster_trend_ids(
    signals: pd.DataFrame,
    *,
    cfg_dict: Dict[str, object] | None = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, object]]:
    if signals.empty or "trend_id" not in signals.columns:
        return signals, pd.DataFrame(), {"enabled": False, "clusters": 0, "rows_out": 0}

    cfg = ClusterConfig(**(cfg_dict or {}))
    if not cfg.enabled:
        return signals, pd.DataFrame(), {"enabled": False, "clusters": 0, "rows_out": int(len(signals))}

    clustered = signals.copy()
    if "trend_id_raw" not in clustered.columns:
        clustered["trend_id_raw"] = clustered["trend_id"]
    trend_series = clustered["trend_id"]
    mask = trend_series.notna()
    clustered.loc[mask, "trend_id"] = trend_series.loc[mask].astype(str)
    trend_ids, docs = _build_documents(clustered, cfg)
    if not trend_ids or not docs:
        return clustered, pd.DataFrame(), {"enabled": True, "clusters": 0, "rows_out": int(len(clustered))}

    vectorizer = TfidfVectorizer(
        max_features=cfg.max_features,
        ngram_range=(cfg.ngram_min, cfg.ngram_max),
        stop_words="english",
    )
    try:
        tfidf = vectorizer.fit_transform(docs)
    except ValueError:
        return clustered, pd.DataFrame(), {"enabled": True, "clusters": 0, "rows_out": int(len(clustered))}
    if tfidf.shape[0] == 0:
        return signals, pd.DataFrame(), {"enabled": True, "clusters": 0, "rows_out": int(len(signals))}

    similarity = cosine_similarity(tfidf)
    n = len(trend_ids)
    uf = _UnionFind(n)
    threshold = float(cfg.similarity_threshold)
    for i in range(n):
        for j in range(i + 1, n):
            if similarity[i, j] >= threshold:
                uf.union(i, j)

    clusters: Dict[int, List[str]] = {}
    for idx, trend_id in enumerate(trend_ids):
        root = uf.find(idx)
        clusters.setdefault(root, []).append(trend_id)

    stats = (
        clustered.groupby("trend_id", dropna=False)
        .agg(signal_count=("trend_id", "size"), engagement_sum=("engagement_score", "sum"))
        .reset_index()
    )

    mapping_rows: List[Dict[str, object]] = []
    trend_to_cluster: Dict[str, str] = {}
    total_clusters = 0
    for members in clusters.values():
        if len(members) < cfg.min_cluster_size:
            for member in members:
                trend_to_cluster[member] = member
                mapping_rows.append(
                    {
                        "trend_id": member,
                        "cluster_id": member,
                        "cluster_size": 1,
                        "cluster_members": member,
                        "representative": member,
                        "similarity_threshold": threshold,
                    }
                )
            continue
        total_clusters += 1
        representative = _pick_representative(members, stats)
        member_list = ";".join(sorted(members))
        for member in members:
            trend_to_cluster[member] = representative
            mapping_rows.append(
                {
                    "trend_id": member,
                    "cluster_id": representative,
                    "cluster_size": len(members),
                    "cluster_members": member_list,
                    "representative": representative,
                    "similarity_threshold": threshold,
                }
            )

    clustered["trend_id"] = clustered["trend_id"].map(trend_to_cluster).fillna(clustered["trend_id"])

    mapping_df = pd.DataFrame(mapping_rows)
    report = {
        "enabled": True,
        "clusters": total_clusters,
        "rows_out": int(len(clustered)),
        "unique_trends_in": int(len(trend_ids)),
        "unique_trends_out": int(clustered["trend_id"].nunique(dropna=False)),
        "similarity_threshold": threshold,
        "min_cluster_size": cfg.min_cluster_size,
    }
    return clustered, mapping_df, report
