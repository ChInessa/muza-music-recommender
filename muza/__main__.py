"""Локальный запуск без Airflow и облачных сервисов."""

import argparse
import json
from pathlib import Path

from muza.pipeline import build_features, make_candidates, prepare_data, publish_recommendations


def main() -> None:
    parser = argparse.ArgumentParser(description="Демо музыкальных рекомендаций на синтетических данных.")
    parser.add_argument("--output", type=Path, default=Path("demo-output"), help="Каталог результатов.")
    options = parser.parse_args()

    prepare_data(options.output)
    make_candidates(options.output)
    build_features(options.output)
    metrics = publish_recommendations(options.output)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
