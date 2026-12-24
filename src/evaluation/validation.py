"""Формирование размеченных примеров и разбиение train/test без утечки из будущего.

Пример = одна проверка контролёра. Признаки считаются на дату среза ``as_of`` =
начало месяца проверки, то есть только по показаниям ДО проверки. Метка — её
результат.

Разбиение:
* ``time`` (по умолчанию, если у проверок есть даты): самые поздние
  ``test_fraction`` проверок уходят в test. Модель оценивается на «будущем».
* ``subscriber`` (если дат нет, как в SGCC): случайное разбиение по абонентам
  со стратификацией по метке; один абонент не попадает и в train, и в test.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, train_test_split

from src.data import schema as S
from src.data.preprocessing import PreparedData
from src.features.engineering import build_features_asof


@dataclass
class LabeledExamples:
    meta: pd.DataFrame  # subscriber_id, inspection_date, as_of, violation_label
    X: pd.DataFrame
    y: pd.Series


@dataclass
class Split:
    strategy: str  # "time" | "subscriber"
    train_idx: pd.Index
    test_idx: pd.Index
    split_date: pd.Timestamp | None = None

    def describe(self) -> dict:
        return {
            "strategy": self.strategy,
            "split_date": self.split_date.date().isoformat()
            if self.split_date is not None
            else None,
            "n_train": len(self.train_idx),
            "n_test": len(self.test_idx),
        }


def make_examples(prepared: PreparedData, inspections: pd.DataFrame) -> LabeledExamples:
    meta = inspections[[S.SUBSCRIBER_ID, S.INSPECTION_DATE, S.VIOLATION_LABEL]].copy()
    dates = meta[S.INSPECTION_DATE]
    # Начало месяца проверки: признаки строятся по месяцам строго до него.
    meta[S.AS_OF] = dates.dt.to_period("M").dt.to_timestamp()
    meta = meta.reset_index(drop=True)
    X = build_features_asof(prepared.wide, prepared.attributes, meta)
    y = meta[S.VIOLATION_LABEL].astype(int).rename("y")
    return LabeledExamples(meta=meta, X=X, y=y)


def split_examples(examples: LabeledExamples, test_fraction: float, seed: int) -> Split:
    meta = examples.meta
    has_dates = meta[S.INSPECTION_DATE].notna().all()
    if has_dates:
        split_date = meta[S.AS_OF].quantile(1 - test_fraction, interpolation="higher")
        test_mask = meta[S.AS_OF] >= split_date
        if test_mask.all() or not test_mask.any():
            raise ValueError("Не удалось разделить проверки по времени: все в одном периоде.")
        return Split("time", meta.index[~test_mask], meta.index[test_mask], split_date)

    groups = meta[S.SUBSCRIBER_ID]
    if groups.is_unique:
        train_idx, test_idx = train_test_split(
            meta.index, test_size=test_fraction, random_state=seed, stratify=examples.y
        )
    else:
        splitter = GroupShuffleSplit(n_splits=1, test_size=test_fraction, random_state=seed)
        tr, te = next(splitter.split(meta, groups=groups))
        train_idx, test_idx = meta.index[tr], meta.index[te]
    return Split("subscriber", pd.Index(np.sort(train_idx)), pd.Index(np.sort(test_idx)))
