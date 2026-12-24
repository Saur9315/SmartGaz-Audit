"""Генерация признаков абонента по месячной истории потребления.

Признаки описаны в реестре ``FEATURES``. Каждый признак — функция от истории
(матрица «абонент × месяц» только за месяцы ДО даты среза ``as_of``) с указанием
минимальной длины истории. Если истории не хватает, признак заполняется NaN.
Модели умеют работать с такими пропусками, так что не все признаки обязаны быть
доступны сразу.

Добавить признак: написать функцию ``(ctx: FeatureContext) -> np.ndarray`` и
зарегистрировать её через ``FeatureSpec`` в ``FEATURES``. Обучение моделей сюда
не заглядывает: оно получает готовую таблицу признаков.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.data import schema as S

EPS = 1e-6
WINTER_MONTHS = (12, 1, 2)
SUMMER_MONTHS = (6, 7, 8)


@dataclass
class FeatureContext:
    values: np.ndarray  # (n_subscribers, n_months) — история до as_of
    months: np.ndarray  # (n_months,) номер месяца 1..12
    index: pd.Index  # subscriber_id
    attributes: pd.DataFrame  # region, subscriber_type (выровнено по index)

    @property
    def n_months(self) -> int:
        return self.values.shape[1]


@dataclass(frozen=True)
class FeatureSpec:
    name: str
    description: str
    min_months: int
    func: Callable[[FeatureContext], np.ndarray]


def _quiet(fn: Callable[..., np.ndarray], *args, **kwargs) -> np.ndarray:
    """numpy nan-функции без предупреждений «Mean of empty slice» (полностью пустые строки → NaN)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return fn(*args, **kwargs)


def _mean(a: np.ndarray) -> np.ndarray:
    return _quiet(np.nanmean, a, axis=1)


def _relative_change(current: np.ndarray, reference: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(reference > EPS, (current - reference) / reference, np.nan)


# --- функции признаков ---


def _mean_last(n: int) -> Callable[[FeatureContext], np.ndarray]:
    return lambda ctx: _mean(ctx.values[:, -n:])


def _min_12m(ctx: FeatureContext) -> np.ndarray:
    return _quiet(np.nanmin, ctx.values[:, -12:], axis=1)


def _max_12m(ctx: FeatureContext) -> np.ndarray:
    return _quiet(np.nanmax, ctx.values[:, -12:], axis=1)


def _std_12m(ctx: FeatureContext) -> np.ndarray:
    return _quiet(np.nanstd, ctx.values[:, -12:], axis=1)


def _pct_change_prev_3m(ctx: FeatureContext) -> np.ndarray:
    v = ctx.values
    return _relative_change(_mean(v[:, -3:]), _mean(v[:, -6:-3]))


def _dev_hist_mean(ctx: FeatureContext) -> np.ndarray:
    # Последние 12 месяцев (полный год, поэтому сезонность сокращается) против всей более ранней истории.
    v = ctx.values
    return _relative_change(_mean(v[:, -12:]), _mean(v[:, :-12]))


def _dev_seasonal_mean(ctx: FeatureContext) -> np.ndarray:
    # Последние 3 месяца против тех же календарных месяцев прошлых лет.
    T = ctx.n_months
    ref_idx = [
        t - 12 * k for t in range(T - 3, T) for k in range(1, T // 12 + 1) if t - 12 * k >= 0
    ]
    return _relative_change(_mean(ctx.values[:, -3:]), _mean(ctx.values[:, ref_idx]))


def _n_anomalous_months_12m(ctx: FeatureContext) -> np.ndarray:
    # Месяцы, где потребление < 50% или > 200% того же месяца год назад.
    T = ctx.n_months
    cur_idx = [t for t in range(max(T - 12, 12), T)]
    cur, prev = ctx.values[:, cur_idx], ctx.values[:, [t - 12 for t in cur_idx]]
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(prev > EPS, cur / prev, np.nan)
    anomalous = (ratio < 0.5) | (ratio > 2.0)
    count = anomalous.sum(axis=1).astype(float)
    count[np.isnan(ratio).all(axis=1)] = np.nan
    return count


def _peer_deviation(ctx: FeatureContext) -> np.ndarray:
    # Среднее за 12 мес. против медианы похожих абонентов (тот же регион и тип).
    m12 = pd.Series(_mean(ctx.values[:, -12:]), index=ctx.index)
    groups = [ctx.attributes[c] for c in S.SUBSCRIBER_ATTRIBUTES if c in ctx.attributes]
    peer_median = m12.groupby(groups).transform("median") if groups else m12.median()
    return _relative_change(m12.to_numpy(), np.asarray(peer_median, dtype=float))


def _zero_months_12m(ctx: FeatureContext) -> np.ndarray:
    # Месяцы с почти нулевым потреблением (< 5% от собственного среднего).
    own_mean = _mean(ctx.values)
    last = ctx.values[:, -12:]
    with np.errstate(invalid="ignore"):
        near_zero = last < 0.05 * own_mean[:, None]
    count = near_zero.sum(axis=1).astype(float)
    count[np.isnan(own_mean)] = np.nan
    return count


def _seasonal_amplitude(values: np.ndarray, months: np.ndarray) -> np.ndarray:
    winter = _mean(values[:, np.isin(months, WINTER_MONTHS)])
    summer = _mean(values[:, np.isin(months, SUMMER_MONTHS)])
    with np.errstate(divide="ignore", invalid="ignore"):
        return (winter - summer) / _mean(values)


def _seasonal_amplitude_change(ctx: FeatureContext) -> np.ndarray:
    # Амплитуда «зима − лето» за последний год против предыдущего. Срезанный зимний
    # пик или плоское потребление дают сильно отрицательное значение. Смена числа
    # жильцов (умножение на константу) амплитуду почти не меняет.
    cur = _seasonal_amplitude(ctx.values[:, -12:], ctx.months[-12:])
    prev = _seasonal_amplitude(ctx.values[:, -24:-12], ctx.months[-24:-12])
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(np.abs(prev) > 0.05, cur / prev - 1, np.nan)


FEATURES: dict[str, FeatureSpec] = {
    spec.name: spec
    for spec in [
        FeatureSpec("mean_3m", "Среднее потребление за 3 месяца", 3, _mean_last(3)),
        FeatureSpec("mean_6m", "Среднее потребление за 6 месяцев", 6, _mean_last(6)),
        FeatureSpec("mean_12m", "Среднее потребление за 12 месяцев", 12, _mean_last(12)),
        FeatureSpec("min_12m", "Минимальное месячное потребление за 12 месяцев", 12, _min_12m),
        FeatureSpec("max_12m", "Максимальное месячное потребление за 12 месяцев", 12, _max_12m),
        FeatureSpec("std_12m", "Стандартное отклонение потребления за 12 месяцев", 12, _std_12m),
        FeatureSpec(
            "pct_change_prev_3m",
            "Изменение последних 3 мес. относительно предыдущих 3 мес.",
            6,
            _pct_change_prev_3m,
        ),
        FeatureSpec(
            "dev_hist_mean",
            "Отклонение последних 12 мес. от исторического среднего",
            24,
            _dev_hist_mean,
        ),
        FeatureSpec(
            "dev_seasonal_mean",
            "Отклонение последних 3 мес. от тех же месяцев прошлых лет",
            15,
            _dev_seasonal_mean,
        ),
        FeatureSpec(
            "n_anomalous_months_12m",
            "Число месяцев за год с потреблением <50% или >200% к прошлому году",
            13,
            _n_anomalous_months_12m,
        ),
        FeatureSpec(
            "peer_deviation",
            "Отклонение от медианы похожих абонентов (регион + тип)",
            12,
            _peer_deviation,
        ),
        FeatureSpec(
            "zero_months_12m",
            "Число месяцев за год с почти нулевым потреблением",
            12,
            _zero_months_12m,
        ),
        FeatureSpec(
            "seasonal_amplitude_change",
            "Изменение сезонной амплитуды (зима − лето) к прошлому году",
            24,
            _seasonal_amplitude_change,
        ),
    ]
}


def feature_descriptions() -> dict[str, str]:
    return {name: spec.description for name, spec in FEATURES.items()}


def build_features(
    wide: pd.DataFrame,
    attributes: pd.DataFrame,
    as_of: pd.Timestamp | None = None,
    names: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Признаки всех абонентов на дату среза ``as_of``.

    Используются только месяцы строго раньше ``as_of`` (без утечки из будущего).
    ``as_of=None`` означает всю доступную историю (для скоринга «на сегодня»).
    """
    selected = [FEATURES[n] for n in (names or FEATURES)]
    columns = wide.columns if as_of is None else wide.columns[wide.columns < as_of]
    history = wide[columns]
    ctx = FeatureContext(
        values=history.to_numpy(dtype=float),
        months=pd.DatetimeIndex(columns).month.to_numpy(),
        index=wide.index,
        attributes=attributes.reindex(wide.index),
    )
    data = {}
    for spec in selected:
        if ctx.n_months < spec.min_months:
            data[spec.name] = np.full(len(wide), np.nan)
        else:
            data[spec.name] = np.asarray(spec.func(ctx), dtype=float)
    features = pd.DataFrame(data, index=wide.index)
    return features.replace([np.inf, -np.inf], np.nan)


def build_features_asof(
    wide: pd.DataFrame, attributes: pd.DataFrame, rows: pd.DataFrame
) -> pd.DataFrame:
    """Признаки для набора пар (subscriber_id, as_of), например по одной на каждую проверку.

    Возвращает таблицу с тем же индексом, что у ``rows``.
    """
    parts = []
    for as_of, group in rows.groupby(S.AS_OF, sort=True, dropna=False):
        snapshot = build_features(wide, attributes, as_of=None if pd.isna(as_of) else as_of)
        part = snapshot.reindex(group[S.SUBSCRIBER_ID].to_numpy())
        part.index = group.index
        parts.append(part)
    if not parts:
        return pd.DataFrame(columns=list(FEATURES), index=rows.index, dtype=float)
    return pd.concat(parts).loc[rows.index]
