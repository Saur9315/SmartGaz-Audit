"""Адаптер открытого датасета SGCC (State Grid Corporation of China, хищения электроэнергии).

Формат исходника (data.csv): одна строка = один потребитель;
колонки ``CONS_NO`` (id), ``FLAG`` (1 = хищение) и по колонке на каждый день
(например ``2014/1/1``) с дневным потреблением.

Адаптер сразу агрегирует дни в месяцы: среднее за наблюдённые дни × число дней
в месяце. Так длинная таблица получается в ~30 раз меньше (иначе ~40 млн строк).
Дат проверок в SGCC нет, поэтому метки FLAG становятся проверками без даты, и
train/test делится по абонентам.
"""

from __future__ import annotations

import pandas as pd

from src.config import DataConfig
from src.data import schema as S
from src.data.adapters.base import RawData, read_table

ID_COLUMN = "CONS_NO"
LABEL_COLUMN = "FLAG"


def wide_daily_to_monthly(wide: pd.DataFrame) -> pd.DataFrame:
    """Широкая таблица «потребитель × день» → длинная месячная таблица показаний."""
    day_columns = [c for c in wide.columns if c not in (ID_COLUMN, LABEL_COLUMN)]
    dates = pd.to_datetime(pd.Index(day_columns), format="mixed", errors="coerce")
    valid = ~dates.isna()
    days = wide[[c for c, ok in zip(day_columns, valid, strict=True) if ok]].apply(
        pd.to_numeric, errors="coerce"
    )
    days.index = wide[ID_COLUMN].astype(str)
    days.columns = dates[valid]

    months = days.columns.to_period("M")
    daily_mean = days.T.groupby(months).mean().T  # среднее за наблюдённые дни месяца
    days_in_month = pd.Series(daily_mean.columns.days_in_month, index=daily_mean.columns)
    monthly = daily_mean * days_in_month

    long = monthly.stack(future_stack=True).rename(S.CONSUMPTION).reset_index()
    long.columns = [S.SUBSCRIBER_ID, S.READING_DATE, S.CONSUMPTION]
    long[S.READING_DATE] = long[S.READING_DATE].dt.to_timestamp()
    return long


def load(cfg: DataConfig) -> RawData:
    wide = read_table(cfg.readings_path)
    missing = [c for c in (ID_COLUMN, LABEL_COLUMN) if c not in wide.columns]
    if missing:
        raise ValueError(f"Это не похоже на SGCC data.csv: нет колонок {missing}.")
    readings = wide_daily_to_monthly(wide)
    inspections = pd.DataFrame(
        {
            S.SUBSCRIBER_ID: wide[ID_COLUMN].astype(str),
            S.VIOLATION_LABEL: wide[LABEL_COLUMN],
        }
    )
    return RawData(name="SGCC (электроэнергия)", readings=readings, inspections=inspections)
