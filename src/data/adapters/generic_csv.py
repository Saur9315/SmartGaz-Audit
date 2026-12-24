"""Адаптер для произвольных CSV/Parquet: переименовывает колонки по маппингу из конфига.

Подходит для реальных данных газопотребления, если они уже в «длинном» формате
(одна строка = одно показание). Пример маппинга см. в configs/default.toml.
"""

from __future__ import annotations

from src.config import DataConfig
from src.data.adapters.base import RawData, read_table


def load(cfg: DataConfig) -> RawData:
    readings = read_table(cfg.readings_path).rename(columns=cfg.column_mapping)
    inspections = None
    if cfg.inspections_path is not None:
        inspections = read_table(cfg.inspections_path).rename(
            columns=cfg.inspections_column_mapping
        )
    return RawData(name=cfg.readings_path.stem, readings=readings, inspections=inspections)
