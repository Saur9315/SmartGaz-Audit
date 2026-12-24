"""Предобработка: канонические показания → месячная матрица «абонент × месяц».

Одна и та же функция ``prepare`` используется при обучении (scripts/train.py) и в
приложении. Так preprocessing-логика при обучении и при inference совпадает.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from src.data import schema as S
from src.data.loader import Dataset

UNKNOWN = "Не указан"


@dataclass
class PreparedData:
    monthly: pd.DataFrame  # длинная: subscriber_id, period, consumption
    wide: pd.DataFrame  # index = subscriber_id, columns = периоды (начало месяца)
    attributes: pd.DataFrame  # index = subscriber_id: region, subscriber_type

    @property
    def periods(self) -> pd.DatetimeIndex:
        return pd.DatetimeIndex(self.wide.columns)

    @property
    def last_period(self) -> pd.Timestamp:
        return self.periods.max()


def derive_consumption(readings: pd.DataFrame) -> pd.DataFrame:
    """Если есть только накопительные показания, вычислить потребление как их разность.

    Отрицательная разность (замена или сброс счётчика) превращается в пропуск.
    """
    if S.CONSUMPTION in readings.columns and readings[S.CONSUMPTION].notna().any():
        return readings
    if S.METER_READING not in readings.columns:
        raise ValueError("Нет ни 'consumption', ни 'meter_reading'.")
    out = readings.copy()
    group = [S.SUBSCRIBER_ID] + ([S.METER_ID] if S.METER_ID in out.columns else [])
    out = out.sort_values([*group, S.READING_DATE])
    diff = out.groupby(group, sort=False)[S.METER_READING].diff()
    out[S.CONSUMPTION] = diff.where(diff >= 0)
    return out


def to_monthly(readings: pd.DataFrame) -> pd.DataFrame:
    """Агрегировать показания по календарным месяцам.

    * Помесячные данные (≈1 показание в месяц): сумма.
    * Более частые (например, дневные): среднее × число дней в месяце.
      Так неполные месяцы и пропущенные дни не выглядят как падение потребления.
    """
    df = derive_consumption(readings)
    df = df.assign(**{S.PERIOD: df[S.READING_DATE].dt.to_period("M").dt.to_timestamp()})
    grouped = df.groupby([S.SUBSCRIBER_ID, S.PERIOD])[S.CONSUMPTION]
    agg = grouped.agg(["sum", "mean", "count"]).reset_index()

    is_frequent = agg["count"].median() > 1.5
    value = agg["mean"] * agg[S.PERIOD].dt.days_in_month if is_frequent else agg["sum"]
    value = value.where(agg["count"] > 0)
    return pd.DataFrame(
        {
            S.SUBSCRIBER_ID: agg[S.SUBSCRIBER_ID],
            S.PERIOD: agg[S.PERIOD],
            S.CONSUMPTION: value.astype(float),
        }
    )


def to_wide(monthly: pd.DataFrame) -> pd.DataFrame:
    """Матрица «абонент × месяц» по полному диапазону месяцев; пропуски — NaN."""
    # После to_monthly пары (абонент, месяц) уникальны, поэтому достаточно pivot.
    wide = monthly.pivot(index=S.SUBSCRIBER_ID, columns=S.PERIOD, values=S.CONSUMPTION)
    full_range = pd.date_range(monthly[S.PERIOD].min(), monthly[S.PERIOD].max(), freq="MS")
    wide = wide.reindex(columns=full_range).astype(float)
    wide.columns.name = S.PERIOD
    return wide.sort_index()


def subscriber_attributes(readings: pd.DataFrame, index: pd.Index) -> pd.DataFrame:
    """Статичные атрибуты абонента (последнее известное значение)."""
    attrs = pd.DataFrame(index=index)
    for col in S.SUBSCRIBER_ATTRIBUTES:
        if col in readings.columns:
            last = readings.dropna(subset=[col]).groupby(S.SUBSCRIBER_ID)[col].last()
            attrs[col] = last.reindex(index).fillna(UNKNOWN).astype(str)
        else:
            attrs[col] = UNKNOWN
    return attrs


def prepare(dataset: Dataset) -> PreparedData:
    monthly = to_monthly(dataset.readings)
    wide = to_wide(monthly)
    attributes = subscriber_attributes(dataset.readings, wide.index)
    return PreparedData(monthly=monthly, wide=wide, attributes=attributes)
