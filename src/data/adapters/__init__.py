"""Реестр адаптеров источников данных.

Чтобы подключить новый источник:
1. создайте модуль ``src/data/adapters/<name>.py`` с функцией ``load(cfg) -> RawData``,
   которая приводит данные к канонической схеме (src/data/schema.py);
2. зарегистрируйте её в ``ADAPTERS`` ниже;
3. укажите ``source = "<name>"`` в конфиге.
"""

from __future__ import annotations

from collections.abc import Callable

from src.config import DataConfig
from src.data.adapters import demo, generic_csv, kbp, sgcc
from src.data.adapters.base import RawData

Adapter = Callable[[DataConfig], RawData]

ADAPTERS: dict[str, Adapter] = {
    "demo": demo.load,
    "csv": generic_csv.load,
    "sgcc": sgcc.load,
    "kbp": kbp.load,
}


def get_adapter(source: str) -> Adapter:
    try:
        return ADAPTERS[source]
    except KeyError:
        raise ValueError(
            f"Неизвестный источник данных '{source}'. Доступны: {sorted(ADAPTERS)}."
        ) from None


__all__ = ["ADAPTERS", "RawData", "get_adapter"]
