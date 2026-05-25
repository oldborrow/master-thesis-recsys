from collections import defaultdict
from typing import Callable, List, Set, Tuple

import numpy as np
import pandas as pd

def time_based_split(
    interactions: pd.DataFrame,
    user_col: str = "userId",
    item_col: str = "movieId",
    time_col: str = "timestamp",
    test_size: float = 0.1,
    val_size: float = 0.1,
    min_user_interactions: int = 5,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    df = interactions.copy()

    user_counts = df[user_col].value_counts()
    valid_users = user_counts[user_counts >= min_user_interactions].index
    df = df[df[user_col].isin(valid_users)]

    df = df.sort_values([user_col, time_col])
    df["_rank"] = df.groupby(user_col).cumcount(ascending=False)
    df["_user_size"] = df.groupby(user_col)[time_col].transform("size")
    df["_rank_pct"] = df["_rank"] / df["_user_size"]

    test_mask = df["_rank_pct"] < test_size
    val_mask = (df["_rank_pct"] >= test_size) & (df["_rank_pct"] < test_size + val_size)
    train_mask = ~(test_mask | val_mask)

    drop_cols = ["_rank", "_user_size", "_rank_pct"]
    return (
        df[train_mask].drop(columns=drop_cols).reset_index(drop=True),
        df[val_mask].drop(columns=drop_cols).reset_index(drop=True),
        df[test_mask].drop(columns=drop_cols).reset_index(drop=True),
    )


def leave_last_out_split(
    interactions: pd.DataFrame,
    user_col: str = "userId",
    item_col: str = "movieId",
    time_col: str = "timestamp",
    n_test: int = 1,
    min_user_interactions: int = 5,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    df = interactions.copy()
    user_counts = df[user_col].value_counts()
    valid_users = user_counts[user_counts >= min_user_interactions + n_test].index
    df = df[df[user_col].isin(valid_users)]

    df = df.sort_values([user_col, time_col])
    df["_rank"] = df.groupby(user_col).cumcount(ascending=False)

    test = df[df["_rank"] < n_test].drop(columns=["_rank"]).reset_index(drop=True)
    train = df[df["_rank"] >= n_test].drop(columns=["_rank"]).reset_index(drop=True)
    return train, test

def recall_at_k(recommended: List, relevant: Set, k: int) -> float:
    if not relevant:
        return 0.0
    rec_k = recommended[:k]
    hits = sum(1 for r in rec_k if r in relevant)
    return hits / len(relevant)


def precision_at_k(recommended: List, relevant: Set, k: int) -> float:
    rec_k = recommended[:k]
    if not rec_k:
        return 0.0
    hits = sum(1 for r in rec_k if r in relevant)
    return hits / k


def hit_rate_at_k(recommended: List, relevant: Set, k: int) -> float:
    rec_k = recommended[:k]
    return float(any(r in relevant for r in rec_k))


def ndcg_at_k(recommended: List, relevant: Set, k: int) -> float:
    if not relevant:
        return 0.0
    rec_k = recommended[:k]
    dcg = sum(
        1.0 / np.log2(i + 2)
        for i, item in enumerate(rec_k)
        if item in relevant
    )
    idcg = sum(1.0 / np.log2(i + 2) for i in range(min(len(relevant), k)))
    return dcg / idcg if idcg > 0 else 0.0


def average_precision_at_k(recommended: List, relevant: Set, k: int) -> float:
    if not relevant:
        return 0.0
    rec_k = recommended[:k]
    hits = 0
    score = 0.0
    for i, item in enumerate(rec_k):
        if item in relevant:
            hits += 1
            score += hits / (i + 1)
    return score / min(len(relevant), k)


def coverage(all_recommendations: List[List], total_items: int) -> float:
    recommended_items = set()
    for recs in all_recommendations:
        recommended_items.update(recs)
    return len(recommended_items) / total_items if total_items > 0 else 0.0

def evaluate_recommender(
    recommend_fn: Callable[[int, int], List],
    test_interactions: pd.DataFrame,
    train_interactions: pd.DataFrame,
    k_values: List[int] = [5, 10, 20, 50],
    user_col: str = "userId",
    item_col: str = "movieId",
    rating_col: str = "rating",
    rating_threshold: float = 4.0,
    max_users: int = None,
    verbose: bool = True,
) -> pd.DataFrame:
    max_k = max(k_values)

    test_relevant = (
        test_interactions[test_interactions[rating_col] >= rating_threshold]
        .groupby(user_col)[item_col]
        .apply(set)
        .to_dict()
    )

    all_items = set(train_interactions[item_col].unique()) | set(
        test_interactions[item_col].unique()
    )
    total_items = len(all_items)

    metrics_per_k = {k: defaultdict(list) for k in k_values}
    all_recs_per_k = {k: [] for k in k_values}

    test_users = list(test_relevant.keys())
    if max_users is not None:
        test_users = test_users[:max_users]

    n_failed = 0
    for i, uid in enumerate(test_users):
        if verbose and i > 0 and i % 1000 == 0:
            print(f"  evaluated {i}/{len(test_users)} users")

        relevant = test_relevant[uid]
        if not relevant:
            continue

        try:
            recs = list(recommend_fn(uid, max_k))
        except Exception:
            n_failed += 1
            continue

        for k in k_values:
            metrics_per_k[k]["recall"].append(recall_at_k(recs, relevant, k))
            metrics_per_k[k]["precision"].append(precision_at_k(recs, relevant, k))
            metrics_per_k[k]["hitrate"].append(hit_rate_at_k(recs, relevant, k))
            metrics_per_k[k]["ndcg"].append(ndcg_at_k(recs, relevant, k))
            metrics_per_k[k]["map"].append(average_precision_at_k(recs, relevant, k))
            all_recs_per_k[k].append(recs[:k])

    if verbose and n_failed > 0:
        print(f"  warning: recommend_fn raised on {n_failed} users")

    rows = []
    for k in k_values:
        row = {"K": k}
        for metric_name, values in metrics_per_k[k].items():
            row[metric_name] = float(np.mean(values)) if values else 0.0
        row["coverage"] = coverage(all_recs_per_k[k], total_items)
        rows.append(row)

    return pd.DataFrame(rows).set_index("K")

class PopularityRecommender:

    def __init__(
        self,
        interactions: pd.DataFrame,
        user_col: str = "userId",
        item_col: str = "movieId",
    ):
        self.user_col = user_col
        self.item_col = item_col
        self.popularity = interactions[item_col].value_counts()
        self.user_seen = (
            interactions.groupby(user_col)[item_col].apply(set).to_dict()
        )

    def recommend(self, user_id, top_k: int) -> List:
        seen = self.user_seen.get(user_id, set())
        recs = []
        for item_id in self.popularity.index:
            if item_id in seen:
                continue
            recs.append(item_id)
            if len(recs) >= top_k:
                break
        return recs


class RandomRecommender:

    def __init__(
        self,
        interactions: pd.DataFrame,
        user_col: str = "userId",
        item_col: str = "movieId",
        seed: int = 42,
    ):
        self.user_col = user_col
        self.item_col = item_col
        self.all_items = np.array(interactions[item_col].unique())
        self.user_seen = (
            interactions.groupby(user_col)[item_col].apply(set).to_dict()
        )
        self.rng = np.random.default_rng(seed)

    def recommend(self, user_id, top_k: int) -> List:
        seen = self.user_seen.get(user_id, set())
        candidates = self.all_items[~np.isin(self.all_items, list(seen))]
        if len(candidates) <= top_k:
            return list(candidates)
        return list(self.rng.choice(candidates, size=top_k, replace=False))
