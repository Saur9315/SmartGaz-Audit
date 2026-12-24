"""Валидация и очистка данных в канонической схеме.

Ошибки уровня ``error`` останавливают загрузку (``DataValidationError``) с понятным
сообщением. Остальные проблемы исправляются, если это безопасно, и попадают в отчёт
``ValidationReport``. Его показывает приложение и использует мониторинг.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import pandas as pd

from src.data import schema as S

Level = Literal["error", "warning", "info"]


class DataValidationError(ValueError):
    """Данные нельзя использовать: нет обязательных колонок или не осталось строк."""


@dataclass
class Issue:
    level: Level
    message: str


@dataclass
class ValidationReport:
    table: str
    n_rows_in: int = 0
    n_rows_out: int = 0
    issues: list[Issue] = field(default_factory=list)
    stats: dict[str, Any] = field(default_factory=dict)

    def add(self, level: Level, message: str) -> None:
        self.issues.append(Issue(level, message))

    @property
    def n_warnings(self) -> int:
        return sum(1 for i in self.issues if i.level == "warning")

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame(
            [{"Уровень": i.level, "Сообщение": i.message} for i in self.issues],
            columns=["Уровень", "Сообщение"],
        )


def parse_dates(values: pd.Series) -> pd.Series:
    """Разобрать даты: сначала ISO 8601, затем остальные форматы (день первым, 31.12.2024)."""
    if pd.api.types.is_datetime64_any_dtype(values):
        parsed = values
    else:
        parsed = pd.to_datetime(values, format="ISO8601", errors="coerce")
        rest = parsed.isna() & values.notna()
        if rest.any():
            parsed = parsed.astype("datetime64[ns]")
            parsed.loc[rest] = pd.to_datetime(
                values[rest].astype(str), format="mixed", dayfirst=True, errors="coerce"
            )
    if getattr(parsed.dt, "tz", None) is not None:
        parsed = parsed.dt.tz_localize(None)
    return parsed.astype("datetime64[ns]")


def _to_numeric(values: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(values):
        return values.astype(float)
    # Поддержка десятичной запятой: "12,5" → 12.5
    cleaned = values.astype(str).str.replace(",", ".", regex=False).str.strip()
    return pd.to_numeric(cleaned, errors="coerce")


def _to_id(values: pd.Series) -> pd.Series:
    ids = values.astype("string").str.strip()
    ids = ids.mask(ids == "")
    return ids.astype(str).where(ids.notna(), None)


def _missing_shares(df: pd.DataFrame) -> dict[str, float]:
    return {col: round(float(df[col].isna().mean()), 4) for col in df.columns}


def validate_readings(df: pd.DataFrame) -> tuple[pd.DataFrame, ValidationReport]:
    """Проверить и очистить таблицу показаний."""
    report = ValidationReport(table="readings", n_rows_in=len(df))

    missing = [c for c in S.READINGS_REQUIRED if c not in df.columns]
    if missing:
        raise DataValidationError(
            f"В таблице показаний нет обязательных колонок: {missing}. "
            f"Найдены колонки: {list(df.columns)}. Если в источнике они называются иначе, "
            "задайте сопоставление в [data.column_mapping] конфига."
        )
    if not any(c in df.columns for c in S.READINGS_VALUE_COLUMNS):
        raise DataValidationError(
            "В таблице показаний нужна колонка 'consumption' (потребление за период) "
            "или 'meter_reading' (накопительное показание счётчика)."
        )

    known = [*S.READINGS_REQUIRED, *S.READINGS_VALUE_COLUMNS, *S.READINGS_OPTIONAL]
    ignored = [c for c in df.columns if c not in known]
    if ignored:
        report.add("info", f"Колонки вне схемы проигнорированы: {ignored}")
    out = df[[c for c in known if c in df.columns]].copy()

    out[S.SUBSCRIBER_ID] = _to_id(out[S.SUBSCRIBER_ID])
    raw_dates = out[S.READING_DATE]
    out[S.READING_DATE] = parse_dates(raw_dates)
    bad_dates = int((out[S.READING_DATE].isna() & raw_dates.notna()).sum())
    if bad_dates:
        report.add("warning", f"Не удалось разобрать дату в {bad_dates} строках; строки удалены.")

    no_key = out[S.SUBSCRIBER_ID].isna() | out[S.READING_DATE].isna()
    if no_key.any():
        report.add(
            "warning",
            f"Удалено {int(no_key.sum())} строк без subscriber_id или даты показания.",
        )
        out = out.loc[~no_key]

    for col in S.READINGS_VALUE_COLUMNS:
        if col in out.columns:
            before_na = out[col].isna().sum()
            out[col] = _to_numeric(out[col])
            coerced = int(out[col].isna().sum() - before_na)
            if coerced:
                report.add(
                    "warning", f"{coerced} нечисловых значений в '{col}' заменены на пропуск."
                )

    if S.CONSUMPTION in out.columns:
        negative = out[S.CONSUMPTION] < 0
        if negative.any():
            report.add(
                "warning",
                f"{int(negative.sum())} отрицательных значений потребления заменены на пропуск.",
            )
            out.loc[negative, S.CONSUMPTION] = np.nan

    key = [S.SUBSCRIBER_ID, S.READING_DATE] + ([S.METER_ID] if S.METER_ID in out.columns else [])
    duplicated = out.duplicated(subset=key, keep="last")
    n_dup = int(duplicated.sum())
    if n_dup:
        report.add("warning", f"Найдено {n_dup} дубликатов показаний; оставлена последняя запись.")
        out = out.loc[~duplicated]

    value_col = S.CONSUMPTION if S.CONSUMPTION in out.columns else S.METER_READING
    na_share = float(out[value_col].isna().mean()) if len(out) else 0.0
    if na_share > 0:
        level: Level = "warning" if na_share > 0.05 else "info"
        report.add(level, f"Пропуски в '{value_col}': {na_share:.1%} показаний.")

    for col in S.READINGS_OPTIONAL:
        if col not in out.columns:
            report.add("info", f"Необязательная колонка '{col}' отсутствует.")

    if out.empty:
        raise DataValidationError("После очистки в таблице показаний не осталось строк.")

    out = out.sort_values([S.SUBSCRIBER_ID, S.READING_DATE]).reset_index(drop=True)
    report.n_rows_out = len(out)
    report.stats = {
        "n_subscribers": int(out[S.SUBSCRIBER_ID].nunique()),
        "date_min": out[S.READING_DATE].min().date().isoformat(),
        "date_max": out[S.READING_DATE].max().date().isoformat(),
        "n_duplicates": n_dup,
        "missing_share": _missing_shares(out),
    }
    return out, report


_LABEL_MAP = {
    "1": 1,
    "0": 0,
    "1.0": 1,
    "0.0": 0,
    "true": 1,
    "false": 0,
    "yes": 1,
    "no": 0,
    "да": 1,
    "нет": 0,
}


def validate_inspections(df: pd.DataFrame) -> tuple[pd.DataFrame, ValidationReport]:
    """Проверить и очистить таблицу результатов проверок."""
    report = ValidationReport(table="inspections", n_rows_in=len(df))

    missing = [c for c in S.INSPECTIONS_REQUIRED if c not in df.columns]
    if missing:
        raise DataValidationError(
            f"В таблице проверок нет обязательных колонок: {missing}. "
            f"Найдены колонки: {list(df.columns)}."
        )

    known = [*S.INSPECTIONS_REQUIRED, *S.INSPECTIONS_OPTIONAL]
    out = df[[c for c in known if c in df.columns]].copy()
    out[S.SUBSCRIBER_ID] = _to_id(out[S.SUBSCRIBER_ID])

    labels = out[S.VIOLATION_LABEL].astype(str).str.strip().str.lower().map(_LABEL_MAP)
    bad = labels.isna() | out[S.SUBSCRIBER_ID].isna()
    if bad.any():
        report.add(
            "warning",
            f"Удалено {int(bad.sum())} проверок без абонента или с некорректной меткой "
            "(ожидается 0/1, true/false, да/нет).",
        )
    out[S.VIOLATION_LABEL] = labels
    out = out.loc[~bad].copy()
    out[S.VIOLATION_LABEL] = out[S.VIOLATION_LABEL].astype(int)

    if S.INSPECTION_DATE in out.columns:
        out[S.INSPECTION_DATE] = parse_dates(out[S.INSPECTION_DATE])
        n_no_date = int(out[S.INSPECTION_DATE].isna().sum())
        if n_no_date == len(out):
            report.add("info", "Даты проверок не заданы: разделение train/test будет по абонентам.")
        elif n_no_date:
            report.add("warning", f"У {n_no_date} проверок нет даты; они удалены.")
            out = out.loc[out[S.INSPECTION_DATE].notna()]
        dup_key = [S.SUBSCRIBER_ID, S.INSPECTION_DATE]
    else:
        out[S.INSPECTION_DATE] = pd.Series(pd.NaT, index=out.index, dtype="datetime64[ns]")
        report.add("info", "Колонки inspection_date нет: разделение train/test будет по абонентам.")
        dup_key = [S.SUBSCRIBER_ID]

    duplicated = out.duplicated(subset=dup_key, keep="last")
    if duplicated.any():
        report.add("warning", f"Удалено {int(duplicated.sum())} повторных проверок.")
        out = out.loc[~duplicated]

    n_pos = int(out[S.VIOLATION_LABEL].sum())
    if n_pos == 0 or n_pos == len(out):
        report.add(
            "warning",
            "В метках только один класс: supervised-модель (XGBoost) обучить нельзя.",
        )

    out = out.reset_index(drop=True)
    report.n_rows_out = len(out)
    dates = out[S.INSPECTION_DATE].dropna()
    report.stats = {
        "n_inspections": len(out),
        "n_subscribers": int(out[S.SUBSCRIBER_ID].nunique()),
        "n_violations": n_pos,
        "violation_rate": round(n_pos / len(out), 4) if len(out) else None,
        "date_min": dates.min().date().isoformat() if len(dates) else None,
        "date_max": dates.max().date().isoformat() if len(dates) else None,
    }
    return out, report
