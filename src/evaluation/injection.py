"""Оценка без меток: внедрённые синтетические аномалии.

На реальных данных может не быть результатов проверок, и тогда Precision@K посчитать нечем.
Чтобы всё же сравнить модели, у случайной доли активных абонентов в последние месяцы
искусственно «врезаются» шаблоны хищения (те же, что в генераторе DEMO DATA), а затем
считается, сколько таких абонентов модель поднимает в TOP-K.

Это не реальные хищения. Результат показывает, насколько модель чувствительна к заданным
шаблонам, а не долю нарушителей в списке, и подписывать его нужно именно так. Настоящие
нарушители, которые уже есть в данных, здесь считаются «чистыми», поэтому оценка скорее
занижена, чем завышена.

Шаблоны начинаются с первого месяца окна; окно по умолчанию 12 месяцев, чтобы в него
попадала зима и срезанный зимний пик был виден.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.data.synthetic import THEFT_PATTERNS

HISTORY_MONTHS = 12  # сколько месяцев до окна нужно для «нормального уровня» абонента
PATTERN_TITLES = {
    "drop": "Резкое падение",
    "winter_cap": "Срезанный зимний пик",
    "flat": "Плоское занижение",
}


@dataclass(frozen=True)
class Injection:
    """Матрица «абонент × месяц» с внедрёнными аномалиями и разметка."""

    wide: pd.DataFrame
    labels: pd.Series  # 1 — аномалия внедрена, 0 — ряд не менялся
    patterns: pd.Series  # шаблон у внедрённых, пустая строка у остальных
    start: pd.Timestamp  # первый месяц окна


def eligible(wide: pd.DataFrame, months: int) -> pd.Index:
    """Абоненты, которым можно внедрить аномалию.

    Нужны все месяцы окна и ``HISTORY_MONTHS`` месяцев до него, а среднее потребление до окна
    должно быть больше нуля: у абонента без потребления занижать нечего.
    """
    span = wide.iloc[:, -(months + HISTORY_MONTHS) :]
    before = span.iloc[:, :HISTORY_MONTHS]
    mask = span.notna().all(axis=1) & (before.mean(axis=1) > 0)
    return wide.index[mask.to_numpy()]


def inject_anomalies(
    wide: pd.DataFrame, share: float = 0.01, months: int = 12, seed: int = 42
) -> Injection:
    """Внедрить шаблоны хищения доле ``share`` подходящих абонентов в последние ``months`` месяцев."""
    if not 0 < share < 1:
        raise ValueError(f"Доля внедрённых аномалий должна быть в (0, 1), получено {share}.")
    if months < 1 or wide.shape[1] < months + HISTORY_MONTHS:
        raise ValueError(
            f"Для внедрения нужно не меньше {months + HISTORY_MONTHS} месяцев данных, "
            f"есть {wide.shape[1]}."
        )
    pool = np.sort(eligible(wide, months).to_numpy())
    if len(pool) == 0:
        raise ValueError("Нет абонентов с полной историей за нужные месяцы.")

    rng = np.random.default_rng(seed)
    n = max(1, round(share * len(pool)))
    chosen = rng.choice(pool, size=n, replace=False)
    kinds = rng.choice(THEFT_PATTERNS, size=n)

    values = wide.to_numpy(dtype=float, copy=True)
    total = values.shape[1]
    window = slice(total - months, total)
    rows = wide.index.get_indexer(chosen)
    level = values[rows, total - months - HISTORY_MONTHS : total - months].mean(axis=1)
    for row, kind, base in zip(rows, kinds, level, strict=True):
        segment = values[row, window]
        if kind == "drop":
            segment = segment * rng.uniform(0.35, 0.6)
        elif kind == "winter_cap":
            segment = np.minimum(segment, base * rng.uniform(0.6, 1.0))
        else:  # flat
            segment = base * rng.uniform(0.25, 0.45) * np.exp(rng.normal(0, 0.03, months))
        values[row, window] = segment

    labels = pd.Series(0, index=wide.index, name="injected")
    labels.loc[chosen] = 1
    patterns = pd.Series("", index=wide.index, name="pattern", dtype=object)
    patterns.loc[chosen] = kinds
    return Injection(
        wide=pd.DataFrame(values, index=wide.index, columns=wide.columns),
        labels=labels,
        patterns=patterns,
        start=pd.Timestamp(wide.columns[total - months]),
    )


def recall_by_pattern(injection: Injection, scores: pd.Series, k: int) -> dict[str, float]:
    """Какая доля внедрённых аномалий каждого шаблона попала в TOP-``k``."""
    top = scores.sort_values(ascending=False, kind="stable").index[:k]
    in_top = injection.labels.index.isin(top)
    out = {}
    for kind in THEFT_PATTERNS:
        mask = (injection.patterns == kind).to_numpy()
        if mask.any():
            out[kind] = float(in_top[mask].mean())
    return out
