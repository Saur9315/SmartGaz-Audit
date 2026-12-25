"""Адаптер реальных данных КБП — результата ``scripts/convert_kbp.py``.

Читает обезличенную ведомость ``readings.parquet`` (форма 310: потребление по месяцам)
и, если рядом лежит, реестр ``subscribers.parquet`` (форма 501). Тип абонента — вид
деятельности из реестра; редкие виды (меньше ``MIN_GROUP`` абонентов) сводятся в
«Прочее», чтобы сравнение с похожими абонентами (признак peer_deviation) было устойчивым.

Результатов проверок в выгрузке нет: работают модели без учителя (baseline, Isolation
Forest), а XGBoost и метрики Precision@K недоступны, пока не появятся проверки.
"""

from __future__ import annotations

import pandas as pd

from src.config import DataConfig
from src.data import schema as S
from src.data.adapters.base import RawData, read_table

SUBSCRIBERS_FILE = "subscribers.parquet"
MIN_GROUP = 30
OTHER = "Прочее"
REQUIRED = ("subscriber_id", "period", "consumption_m3")


def activity_types(subscribers: pd.DataFrame, min_group: int = MIN_GROUP) -> pd.Series:
    """Последний известный вид деятельности абонента; редкие виды → «Прочее»."""
    known = subscribers.dropna(subset=["activity_type"]).sort_values("period")
    latest = known.groupby("subscriber_id")["activity_type"].last()
    counts = latest.value_counts()
    rare = counts[counts < min_group].index
    return latest.where(~latest.isin(rare), OTHER)


def load(cfg: DataConfig) -> RawData:
    table = read_table(cfg.readings_path)
    missing = [c for c in REQUIRED if c not in table.columns]
    if missing:
        raise ValueError(
            f"Это не похоже на readings.parquet из scripts/convert_kbp.py: нет колонок {missing}."
        )
    readings = pd.DataFrame(
        {
            S.SUBSCRIBER_ID: table["subscriber_id"].astype(str),
            S.READING_DATE: pd.to_datetime(table["period"]),
            S.CONSUMPTION: table["consumption_m3"].astype(float),
        }
    )
    if "region" in table.columns:
        readings[S.REGION] = table["region"].astype(str)

    subscribers_path = cfg.readings_path.with_name(SUBSCRIBERS_FILE)
    if subscribers_path.exists():
        subscribers = pd.read_parquet(
            subscribers_path, columns=["subscriber_id", "period", "activity_type"]
        )
        readings[S.SUBSCRIBER_TYPE] = readings[S.SUBSCRIBER_ID].map(activity_types(subscribers))
    return RawData(name="КБП (реальные данные, обезличены)", readings=readings)
