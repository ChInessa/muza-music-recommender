"""Расчёт рекомендаций и метрик на временных срезах."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRanker, Pool

from muza.data import FIRST_CUTOFF, TEST_CUTOFF, VALIDATION_CUTOFF, WINDOW_DAYS, generate_demo
from muza.recommender import (
    FEATURES, KEYS, LIMIT, add_features, eligible_users, generate_pool, map_at_k,
    observed_pairs, rank_top, relevance,
)

CUTOFFS = (FIRST_CUTOFF, VALIDATION_CUTOFF, TEST_CUTOFF)


def prepare_data(workdir: Path) -> None:
    workdir.mkdir(parents=True, exist_ok=True)
    catalog, users, events = generate_demo()
    catalog.to_parquet(workdir / "catalog.parquet", index=False)
    users.to_parquet(workdir / "users.parquet", index=False)
    events.to_parquet(workdir / "events.parquet", index=False)


def _read_inputs(workdir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    return (
        pd.read_parquet(workdir / "catalog.parquet"),
        pd.read_parquet(workdir / "users.parquet"),
        pd.read_parquet(workdir / "events.parquet"),
    )


def make_candidates(workdir: Path) -> None:
    catalog, users, events = _read_inputs(workdir)
    for cutoff in CUTOFFS:
        pool = generate_pool(catalog, users, events, cutoff)
        pool.to_parquet(workdir / f"candidates-{cutoff}.parquet", index=False)


def build_features(workdir: Path) -> None:
    catalog, users, events = _read_inputs(workdir)
    samples = []
    for cutoff in CUTOFFS:
        pool = pd.read_parquet(workdir / f"candidates-{cutoff}.parquet")
        features = add_features(pool, catalog, events, cutoff)
        features.to_parquet(workdir / f"features-{cutoff}.parquet", index=False)
        if cutoff < TEST_CUTOFF:
            truth = relevance(catalog, users, events, cutoff, WINDOW_DAYS)
            labeled = features.merge(truth.assign(relevant=1), on=KEYS, how="left")
            labeled["relevant"] = labeled["relevant"].fillna(0)
            samples.append(labeled.assign(cutoff=cutoff))

    training = pd.concat(samples).sort_values(["cutoff", "uid", "item_id"])
    groups = training.groupby(["cutoff", "uid"], sort=False).ngroup()
    ranker = CatBoostRanker(
        loss_function="YetiRank", iterations=75, depth=4, learning_rate=0.1,
        verbose=False, random_seed=42, thread_count=1, allow_writing_files=False,
    )
    ranker.fit(Pool(training[FEATURES], label=training["relevant"], group_id=groups))
    ranker.save_model(workdir / "demo-ranker.cbm")


def publish_recommendations(workdir: Path) -> dict:
    catalog, users, events = _read_inputs(workdir)
    features = pd.read_parquet(workdir / f"features-{TEST_CUTOFF}.parquet")
    truth = relevance(catalog, users, events, TEST_CUTOFF, WINDOW_DAYS)

    ranker = CatBoostRanker()
    ranker.load_model(workdir / "demo-ranker.cbm")
    if ranker.feature_names_ != FEATURES:
        raise ValueError("Порядок признаков не совпадает с сохранённой моделью.")
    recommendations = rank_top(features, ranker.predict(features[FEATURES], thread_count=1))
    eligible_pop = features.loc[features["rank_popular"] <= LIMIT]
    popular = rank_top(eligible_pop, -eligible_pop["rank_popular"].to_numpy())
    eligible_als = features.loc[(features["rank_als"] <= LIMIT) | (features["rank_popular"] <= LIMIT)]
    als_order = np.where(
        eligible_als["rank_als"] <= LIMIT, eligible_als["rank_als"], LIMIT + eligible_als["rank_popular"],
    )
    als = rank_top(eligible_als, -als_order)

    if recommendations.duplicated(KEYS).any():
        raise ValueError("Обнаружены повторяющиеся пары пользователь–трек.")
    blocked = pd.MultiIndex.from_frame(recommendations[KEYS]).intersection(observed_pairs(events, TEST_CUTOFF))
    if len(blocked):
        raise ValueError("Исторические взаимодействия попали в выдачу.")
    if set(recommendations["uid"]) != set(eligible_users(users, TEST_CUTOFF)):
        raise ValueError("Как минимум один слушатель не получил рекомендаций.")

    metrics = {
        "dataset": "synthetic",
        "test_cutoff_day": TEST_CUTOFF,
        "test_window_days": WINDOW_DAYS,
        "evaluated_users": int(truth["uid"].nunique()),
        "recommended_users": int(recommendations["uid"].nunique()),
        "recommendations": len(recommendations),
        "map_at_20": {
            "popular": map_at_k(popular, truth),
            "als_with_popular_fallback": map_at_k(als, truth),
            "catboost_ranker": map_at_k(recommendations, truth),
        },
    }
    recommendations.to_parquet(workdir / "recommendations.parquet", index=False)
    (workdir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n")
    return metrics
