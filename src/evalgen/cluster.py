"""Step 02 - cluster logged prompts and rank which cases matter.

Prompts are embedded with TF-IDF and grouped with k-means. Each cluster gets an
importance score, and the eval-set budget is spent on clusters in proportion to it:

    importance = 0.4 * relative volume + 0.4 * negative-feedback rate + 0.2 * error rate

so a small cluster where users are unhappy can outrank a large one that works fine.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import silhouette_score

from .db import connect, insert_df

W_VOLUME, W_FEEDBACK, W_ERROR = 0.4, 0.4, 0.2
MIN_LOGS = 6
NEAR_DUPLICATE = 0.6  # word-overlap (Jaccard) above which two prompts count as the same case


def _pick_k(X, max_k: int, seed: int) -> int:
    """Choose the k with the best silhouette score."""
    n = X.shape[0]
    best_k, best_score = 2, -1.0
    for k in range(2, min(max_k, n - 1) + 1):
        labels = KMeans(n_clusters=k, n_init=5, random_state=seed).fit_predict(X)
        if len(set(labels)) < 2:
            continue
        score = silhouette_score(X, labels, sample_size=min(n, 2000), random_state=seed)
        if score > best_score:
            best_k, best_score = k, score
    return best_k


def cluster_logs(
    db_path: str | Path, k: int | None = None, max_k: int = 12, seed: int = 0
) -> pd.DataFrame:
    """Cluster every logged prompt and replace the stored clustering. Returns the cluster table."""
    with connect(db_path) as con:
        logs = con.execute(
            "SELECT log_id, prompt, feedback, error FROM logs ORDER BY log_id"
        ).df()
    n = len(logs)
    if n < MIN_LOGS:
        raise ValueError(f"need at least {MIN_LOGS} logs to cluster, found {n}")
    if k is not None and not 2 <= k < n:
        raise ValueError(f"k must be between 2 and {n - 1}")

    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        min_df=2 if n >= 50 else 1,
        max_features=5000,
        sublinear_tf=True,
    )
    X = vectorizer.fit_transform(logs["prompt"])
    if k is None:
        k = _pick_k(X, max_k, seed)
    km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(X)

    logs["cluster_id"] = km.labels_
    logs["distance"] = km.transform(X)[np.arange(n), km.labels_]
    logs["negative"] = logs["feedback"].fillna(0).astype(int) == -1
    logs["error"] = logs["error"].astype(bool)

    terms = np.asarray(vectorizer.get_feature_names_out())
    stats = logs.groupby("cluster_id").agg(
        size=("log_id", "count"),
        neg_feedback_rate=("negative", "mean"),
        error_rate=("error", "mean"),
    )
    stats["label"] = [
        ", ".join(terms[np.argsort(km.cluster_centers_[cid])[::-1][:3]]) for cid in stats.index
    ]
    stats["importance"] = (
        W_VOLUME * stats["size"] / stats["size"].max()
        + W_FEEDBACK * stats["neg_feedback_rate"]
        + W_ERROR * stats["error_rate"]
    )
    clusters = stats.reset_index()[
        ["cluster_id", "label", "size", "neg_feedback_rate", "error_rate", "importance"]
    ]

    with connect(db_path) as con:
        con.execute("DELETE FROM clusters")
        con.execute("DELETE FROM log_clusters")
        insert_df(con, "clusters", clusters)
        insert_df(con, "log_clusters", logs[["log_id", "cluster_id", "distance"]])
    return clusters.sort_values("importance", ascending=False).reset_index(drop=True)


def _take_distinct(rows: pd.DataFrame, n: int, seen: list[set[str]]) -> pd.DataFrame:
    """Take up to n rows in order, skipping prompts that nearly repeat one already taken."""
    keep = []
    for idx, prompt in rows["prompt"].items():
        if len(keep) >= n:
            break
        words = set(prompt.lower().split())
        if any(len(words & s) / len(words | s) > NEAR_DUPLICATE for s in seen):
            continue
        seen.append(words)
        keep.append(idx)
    return rows.loc[keep]


def select_candidates(db_path: str | Path, limit: int) -> pd.DataFrame:
    """Pick up to `limit` logs to turn into eval cases.

    Each cluster gets a share of the budget proportional to its importance (at
    least one case). Within a cluster, half the picks are problem cases (negative
    feedback or an error) and the rest are the most typical prompts, both ordered
    by closeness to the cluster centre. Logs that already have an eval case and
    repeated or near-identical prompts are skipped.
    """
    with connect(db_path) as con:
        pool = con.execute(
            """
            SELECT l.log_id, l.prompt, l.response, lc.distance,
                   c.cluster_id, c.label AS cluster_label, c.importance,
                   (coalesce(l.feedback, 0) = -1 OR l.error) AS problem
            FROM logs l
            JOIN log_clusters lc USING (log_id)
            JOIN clusters c USING (cluster_id)
            WHERE l.log_id NOT IN (SELECT log_id FROM eval_cases)
            """
        ).df()
        # Prompts that already have a case (any status) also block near-repeats.
        existing = [
            set(p.lower().split())
            for (p,) in con.execute("SELECT prompt FROM eval_cases").fetchall()
        ]
    if pool.empty or limit <= 0:
        return pool.head(0)

    pool["_norm"] = pool["prompt"].str.lower().str.split().str.join(" ")
    pool = (
        pool.sort_values(["problem", "distance", "log_id"], ascending=[False, True, True])
        .drop_duplicates("_norm")
        .drop(columns="_norm")
    )

    importance = pool.groupby("cluster_id")["importance"].first()
    picks = [pool.head(0).assign(_rank=[])]
    for cid, group in pool.groupby("cluster_id"):
        quota = max(1, round(limit * importance[cid] / importance.sum()))
        seen = list(existing)
        problems = _take_distinct(group[group["problem"]], math.ceil(quota / 2), seen)
        rest = group[~group["log_id"].isin(problems["log_id"])].sort_values("distance")
        chosen = pd.concat([problems, _take_distinct(rest, quota - len(problems), seen)])
        picks.append(chosen.assign(_rank=range(len(chosen))))
    selected = pd.concat(picks).sort_values(["_rank", "importance"], ascending=[True, False])
    return selected.head(limit).drop(columns="_rank").reset_index(drop=True)
