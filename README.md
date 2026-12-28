# «Муза» — рекомендации музыки

Двухэтапная система рекомендаций для стриминга. Четыре генератора отбирают кандидатов, CatBoostRanker составляет персональный топ-20. Проект выполнен как выпускная работа по Data Science.

> **English summary.** Two-stage music recommendations with popularity, ALS, artist/album affinity and ItemKNN. On a held-out period of the original study, CatBoostRanker achieved MAP@20 of 0.025886 versus 0.012828 for popularity. The repository includes an offline demo with generated data and an Airflow DAG.

## Результаты исследования

На одном отложенном периоде CatBoostRanker дал **2,02× MAP@20** относительно популярности. В оценку вошли 8 726 пользователей с релевантными треками, которые могли попасть в выдачу.

| Модель | MAP@20 | Precision@20 | Recall@20 |
|---|---:|---:|---:|
| **CatBoostRanker** | **0,025886** | **0,061678** | **0,019795** |
| ALS с резервом по популярности | 0,018716 | 0,049547 | 0,015938 |
| Популярность | 0,012828 | 0,029876 | 0,010625 |

В исходном проекте четыре задачи еженедельного DAG прошли локально в Airflow. Результат — 165 900 уникальных пар для 8 295 слушателей, по 20 рекомендаций на человека. Это отдельный прогон с другим временным окном. [Методика оценки и ограничения](docs/experiment.md)

## Как устроен расчёт

~~~mermaid
flowchart LR
  H[История и каталог] --> C[Кандидаты]
  C --> P[Популярность]
  C --> A[ALS]
  C --> T[Альбомы и исполнители]
  C --> K[ItemKNN]
  P --> R[Признаки и CatBoostRanker]
  A --> R
  T --> R
  K --> R
  R --> O[Топ-20 в Parquet]
~~~

Доли прослушивания, идентификаторы и треки публичного демо сгенерированы. Код демо реализует те же два этапа, а числа в таблице выше относятся к исходному исследованию. Их можно изучить по агрегированным результатам в тетрадях.

## Запуск демо

Из корня репозитория, Python 3.11.

~~~bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m muza --output demo-output
~~~

Появятся `demo-output/recommendations.parquet` с полями `uid`, `item_id`, `rank`, `ranker_score` и `demo-output/metrics.json` с MAP@20 на синтетическом тесте. Каталог и события генерируются локально. Учётные записи, облачное хранилище и Airflow для этой команды не нужны.

### Airflow

[Демонстрационный DAG](dags/muza_demo.py) запускает четыре этапа той же программы. XCom передаёт путь к рабочему каталогу. Для локального выполнения с Airflow 2.10.5 используйте общий файловый каталог для всех задач.

~~~bash
python -m pip install 'apache-airflow==2.10.5'
export PYTHONPATH="$PWD"
export AIRFLOW_HOME="$PWD/.airflow"
export AIRFLOW__CORE__DAGS_FOLDER="$PWD/dags"
export AIRFLOW__CORE__LOAD_EXAMPLES=false
export MUZA_DEMO_ROOT="$PWD/demo-output"
airflow db migrate
airflow dags test muza_music_recommender_demo
~~~

Результат прогона Airflow появится в `demo-output/run-*/recommendations.parquet`.

## Материалы

| Файл | Содержание |
|---|---|
| [Исследование данных](notebooks/01_eda.ipynb) | Агрегаты выпускного исследования и обзор синтетического набора |
| [Эксперименты](notebooks/02_experiments.ipynb) | Результаты на отложенном периоде и запуск демо |
| [Методика](docs/experiment.md) | Временная оценка, выбор модели и ограничения |
| [Код расчёта](muza/) | Данные, генераторы, ранжирование и метрики |
