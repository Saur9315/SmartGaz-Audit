"""Общие типы и утилиты адаптеров источников данных."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd


@dataclass
class RawData:
    """Результат адаптера: таблицы уже в канонической схеме, но ещё не провалидированы."""

    name: str
    readings: pd.DataFrame
    inspections: pd.DataFrame | None = None


def read_table(path: Path, **kwargs) -> pd.DataFrame:
    """Прочитать CSV (в т.ч. .csv.gz) или Parquet с понятной ошибкой, если файла нет."""
    if not path.exists():
        hint = ""
        if "sample" in path.parts:
            hint = " Сгенерируйте демо-данные: python scripts/make_demo_data.py"
        raise FileNotFoundError(f"Файл данных не найден: {path}.{hint}")
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path, **kwargs)
