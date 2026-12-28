"""Генерация каталога и событий для демонстрационного запуска."""

import numpy as np
import pandas as pd

FIRST_CUTOFF = 28
VALIDATION_CUTOFF = 46
TEST_CUTOFF = 64
WINDOW_DAYS = 18
LAST_DAY = TEST_CUTOFF + WINDOW_DAYS - 1


def generate_demo(seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Создаёт воспроизводимый набор вымышленных треков и слушателей."""
    rng = np.random.default_rng(seed)
    track_ids = np.arange(240)
    catalog = pd.DataFrame({
        "item_id": track_ids,
        "genre_id": track_ids // 40,
        "artist_id": track_ids // 4,
        "album_id": track_ids // 2,
        "release_day": np.where(track_ids % 8 == 0, rng.integers(12, 73, 240), 0),
    })
    listener_ids = np.arange(160)
    preferred_genres = rng.integers(0, 6, len(listener_ids))
    users = pd.DataFrame({
        "uid": listener_ids,
        "joined_day": np.where(listener_ids < 136, 0, rng.integers(22, 75, len(listener_ids))),
    })

    events = []
    for user, genre in zip(users.itertuples(index=False), preferred_genres):
        favorites = rng.choice(track_ids[track_ids // 40 == genre], size=12, replace=False)
        for day in range(user.joined_day, LAST_DAY + 1):
            if rng.random() > 0.62:
                continue
            available = catalog["release_day"].to_numpy() <= day
            weights = np.where(track_ids // 40 == genre, 5.0, 1.0)
            weights[favorites] *= 4
            weights[~available] = 0
            chosen = rng.choice(track_ids, size=3, replace=False, p=weights / weights.sum())
            for item in chosen:
                completion = float(rng.beta(4, 2) if item // 40 == genre else rng.beta(2, 4))
                dislike = bool(completion < 0.3 and rng.random() < 0.18)
                events.append((user.uid, item, day, round(completion, 4), dislike))

    listens = pd.DataFrame(events, columns=["uid", "item_id", "day", "completion", "dislike"])
    return catalog, users, listens
