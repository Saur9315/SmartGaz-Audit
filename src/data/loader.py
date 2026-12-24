"""Загрузка датасета: адаптер источника → валидация → объект ``Dataset``."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import pandas as pd

from src.config import DataConfig
from src.data import schema as S
from src.data.adapters import get_adapter
from src.data.validator import ValidationReport, validate_inspections, validate_readings


@dataclass
class Dataset:
    name: str
    readings: pd.DataFrame
    inspections: pd.DataFrame | None
    is_demo: bool
    readings_report: ValidationReport
    inspections_report: ValidationReport | None = None

    @property
    def has_labels(self) -> bool:
        """Есть ли результаты проверок с обоими классами (нужно для supervised-модели)."""
        if self.inspections is None or self.inspections.empty:
            return False
        return self.inspections[S.VIOLATION_LABEL].nunique() == 2

    @property
    def has_inspection_dates(self) -> bool:
        return (
            self.inspections is not None
            and not self.inspections.empty
            and self.inspections[S.INSPECTION_DATE].notna().all()
        )

    @property
    def n_subscribers(self) -> int:
        return int(self.readings[S.SUBSCRIBER_ID].nunique())

    def fingerprint(self) -> str:
        """Короткий sha256-отпечаток содержимого. Пишется в метаданные модели."""
        h = hashlib.sha256()
        for df in (self.readings, self.inspections):
            if df is not None:
                h.update(pd.util.hash_pandas_object(df, index=False).to_numpy().tobytes())
        return h.hexdigest()[:16]


def load_dataset(cfg: DataConfig) -> Dataset:
    raw = get_adapter(cfg.source)(cfg)
    readings, readings_report = validate_readings(raw.readings)

    inspections, inspections_report = None, None
    if raw.inspections is not None:
        inspections, inspections_report = validate_inspections(raw.inspections)
        unknown = ~inspections[S.SUBSCRIBER_ID].isin(readings[S.SUBSCRIBER_ID])
        if unknown.any():
            inspections_report.add(
                "warning",
                f"{int(unknown.sum())} проверок относятся к абонентам без показаний; удалены.",
            )
            inspections = inspections.loc[~unknown].reset_index(drop=True)

    return Dataset(
        name=raw.name,
        readings=readings,
        inspections=inspections,
        is_demo=cfg.is_demo,
        readings_report=readings_report,
        inspections_report=inspections_report,
    )
