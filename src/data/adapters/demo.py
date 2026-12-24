"""Адаптер синтетического демо-датасета (DEMO DATA) из data/sample/.

Файлы создаёт ``python scripts/make_demo_data.py``; генератор: src/data/synthetic.py.
Данные уже в канонической схеме, поэтому адаптер просто читает два CSV.
"""

from __future__ import annotations

from src.config import DataConfig
from src.data.adapters.base import RawData, read_table


def load(cfg: DataConfig) -> RawData:
    readings = read_table(cfg.readings_path)
    inspections = read_table(cfg.inspections_path) if cfg.inspections_path else None
    return RawData(name="DEMO DATA (синтетика)", readings=readings, inspections=inspections)
