"""Локальный пример оркестрации с общим каталогом для всех задач."""

import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from airflow.decorators import dag, task

from muza import pipeline


@dag(
    dag_id="muza_music_recommender_demo",
    schedule="@weekly",
    start_date=datetime(2026, 1, 1, tzinfo=timezone.utc),
    catchup=False,
    max_active_runs=1,
    tags=["recsys", "demo"],
)
def muza_demo():
    @task
    def prepare_data() -> str:
        output_root = Path(os.getenv("MUZA_DEMO_ROOT", "demo-output")).resolve()
        output_root.mkdir(parents=True, exist_ok=True)
        workdir = Path(tempfile.mkdtemp(prefix="run-", dir=output_root))
        pipeline.prepare_data(workdir)
        return str(workdir)

    @task
    def generate_candidates(location: str) -> str:
        pipeline.make_candidates(Path(location))
        return location

    @task
    def build_features(location: str) -> str:
        pipeline.build_features(Path(location))
        return location

    @task
    def publish_recommendations(location: str) -> str:
        pipeline.publish_recommendations(Path(location))
        return str(Path(location) / "recommendations.parquet")

    publish_recommendations(build_features(generate_candidates(prepare_data())))


muza_demo()
