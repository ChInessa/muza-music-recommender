"""Двухэтапная схема рекомендаций на небольшом синтетическом каталоге."""

import numpy as np
import pandas as pd
from implicit.als import AlternatingLeastSquares
from scipy.sparse import csr_matrix
from threadpoolctl import threadpool_limits

SOURCES = ("popular", "als", "content", "itemknn")
LIMIT = 35
TOP_K = 20
KEYS = ["uid", "item_id"]
FEATURES = [column for source in SOURCES for column in (f"score_{source}", f"rank_{source}")] + [
    "sources_count", "activity_30d", "popularity_30d", "track_age",
]


def eligible_users(users: pd.DataFrame, cutoff: int) -> np.ndarray:
    return users.loc[users["joined_day"] <= cutoff, "uid"].to_numpy()


def observed_pairs(events: pd.DataFrame, cutoff: int) -> pd.MultiIndex:
    return pd.MultiIndex.from_frame(events.loc[events["day"] < cutoff, KEYS].drop_duplicates())


def generate_pool(
    catalog: pd.DataFrame, users: pd.DataFrame, events: pd.DataFrame, cutoff: int,
) -> pd.DataFrame:
    """Объединяет источники и сохраняет исходный скор и позицию каждого кандидата."""
    past = events.loc[events["day"] < cutoff]
    shape = (len(users), len(catalog))
    counts = np.zeros(shape, dtype=np.float32)
    np.add.at(counts, (past["uid"], past["item_id"]), 1)
    positive = past.loc[(past["completion"] >= 0.5) & ~past["dislike"]]
    feedback = np.zeros(shape, dtype=np.float32)
    np.add.at(feedback, (positive["uid"], positive["item_id"]), 1)
    active = feedback.sum(axis=1) > 0

    with threadpool_limits(limits=1, user_api="blas"):
        als = AlternatingLeastSquares(
            factors=16, regularization=0.1, iterations=20, num_threads=1, random_state=42,
        )
        als.fit(csr_matrix(feedback), show_progress=False)
        latent_scores = als.user_factors @ als.item_factors.T

    attributes = pd.get_dummies(catalog[["genre_id", "artist_id", "album_id"]].astype(str))
    item_attributes = attributes.to_numpy(dtype=np.float32)
    affinity = (feedback @ item_attributes) @ item_attributes.T

    listeners = (feedback > 0).astype(np.float32)
    norms = np.linalg.norm(listeners, axis=0)
    denominator = np.maximum(norms[:, None] * norms[None, :], 1)
    neighbors = (listeners.T @ listeners) / denominator
    np.fill_diagonal(neighbors, 0)
    nearest = np.argsort(-neighbors, axis=1, kind="stable")[:, :15]
    similarity = np.zeros_like(neighbors)
    np.put_along_axis(similarity, nearest, np.take_along_axis(neighbors, nearest, axis=1), axis=1)

    scores = {
        "popular": np.broadcast_to(np.log1p(counts.sum(axis=0)), shape),
        "als": latent_scores,
        "content": affinity,
        "itemknn": feedback @ similarity,
    }
    released = catalog["release_day"].to_numpy() < cutoff
    candidates = []
    for source, values in scores.items():
        rows = []
        for user in eligible_users(users, cutoff):
            if source != "popular" and not active[user]:
                continue
            eligible = np.flatnonzero(released & (counts[user] == 0))
            ordered = eligible[np.argsort(-values[user, eligible], kind="stable")[:LIMIT]]
            rows.extend(
                (user, item, float(values[user, item]), rank)
                for rank, item in enumerate(ordered, start=1)
                if source in ("popular", "als") or values[user, item] > 0
            )
        candidates.append(pd.DataFrame(rows, columns=[*KEYS, "score", "rank"]).assign(source=source))

    candidates = pd.concat(candidates, ignore_index=True)
    pool = candidates.pivot(index=KEYS, columns="source", values=["score", "rank"])
    pool.columns = [f"{metric}_{source}" for metric, source in pool.columns]
    pool["sources_count"] = pool.filter(like="rank_").notna().sum(axis=1)
    for source in SOURCES:
        pool[f"score_{source}"] = pool.get(f"score_{source}", pd.Series(index=pool.index, dtype=float)).fillna(0)
        pool[f"rank_{source}"] = pool.get(f"rank_{source}", pd.Series(index=pool.index, dtype=float)).fillna(LIMIT + 1)
    return pool.reset_index()


def add_features(
    pool: pd.DataFrame, catalog: pd.DataFrame, events: pd.DataFrame, cutoff: int,
) -> pd.DataFrame:
    """Использует только историю, доступную перед моментом расчёта."""
    recent = events.loc[events["day"].between(cutoff - 30, cutoff - 1)]
    return pool.assign(
        activity_30d=pool["uid"].map(recent.groupby("uid").size()).fillna(0),
        popularity_30d=pool["item_id"].map(recent.groupby("item_id").size()).fillna(0),
        track_age=cutoff - pool["item_id"].map(catalog.set_index("item_id")["release_day"]),
    )


def relevance(
    catalog: pd.DataFrame, users: pd.DataFrame, events: pd.DataFrame, cutoff: int, window: int,
) -> pd.DataFrame:
    """Отбирает релевантные пары для оценки с учётом правил выдачи на дату среза."""
    future = events.loc[
        events["day"].between(cutoff, cutoff + window - 1)
        & (events["completion"] >= 0.5)
        & ~events["dislike"]
        & events["uid"].isin(eligible_users(users, cutoff))
        & events["item_id"].isin(catalog.loc[catalog["release_day"] < cutoff, "item_id"]),
        KEYS,
    ].drop_duplicates()
    return future.loc[~pd.MultiIndex.from_frame(future).isin(observed_pairs(events, cutoff))]


def map_at_k(recommendations: pd.DataFrame, truth: pd.DataFrame, k: int = TOP_K) -> float:
    """Средний AP@K по пользователям с релевантными треками, включая пустые выдачи."""
    if truth.empty:
        raise ValueError("В периоде оценки нет релевантных пар.")
    recommended = recommendations.sort_values(["uid", "rank"]).groupby("uid")["item_id"].agg(list)
    average_precisions = []
    for uid, relevant_items in truth.groupby("uid")["item_id"]:
        relevant = set(relevant_items)
        hits = 0
        precision_sum = 0.0
        for rank, item in enumerate(recommended.get(uid, [])[:k], start=1):
            if item in relevant:
                hits += 1
                precision_sum += hits / rank
        average_precisions.append(precision_sum / min(k, len(relevant)))
    return float(np.mean(average_precisions))


def rank_top(pool: pd.DataFrame, scores: np.ndarray, k: int = TOP_K) -> pd.DataFrame:
    ranked = pool[KEYS].assign(ranker_score=scores).sort_values(
        ["uid", "ranker_score", "item_id"], ascending=[True, False, True],
    )
    ranked["rank"] = ranked.groupby("uid").cumcount() + 1
    return ranked.loc[ranked["rank"] <= k, [*KEYS, "rank", "ranker_score"]].reset_index(drop=True)
