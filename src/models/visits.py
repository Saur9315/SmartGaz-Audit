"""Список на выезд: оценка недоучтённого газа, причина риска, отбор по списку и случайно.

Требования продукта: docs/business_case.md, Т1 (порядок по м³, сумма в тенге, причина) и Т2
(10% случайных выездов). Модели риска не меняются: модуль работает поверх готового рейтинга
(``rank_subscribers``), месячной матрицы и признаков.

Оценка недоучтённого газа — ориентир для порядка выездов, а не доказанный объём. Ожидаемое
потребление берётся из тех же месяцев прошлых лет, поэтому тёплая зима или законное сокращение
работы объекта тоже дают «недоучёт». Нарушение подтверждает только проверка на месте.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from src.config import RankingConfig
from src.data import schema as S

# Пороги причины риска: падение к тем же месяцам прошлых лет от 30%,
# потребление вдвое ниже медианы похожих абонентов (тот же регион и тип).
DROP_THRESHOLD = -0.3
PEER_THRESHOLD = -0.5
FALLBACK_REASON = "Необычный профиль потребления"
EXCLUDED_CATEGORIES = (S.NEW_ZERO_CATEGORY, S.STOPPED_CATEGORY)


def expected_consumption(wide: pd.DataFrame, months: int) -> pd.DataFrame:
    """Ожидаемое потребление за последние ``months`` месяцев: среднее тех же месяцев прошлых лет.

    Месяц без истории год и более назад получает NaN.
    """
    values = wide.to_numpy(dtype=float)
    n_months = values.shape[1]
    start = max(n_months - months, 0)
    out = np.full((len(wide), n_months - start), np.nan)
    for j, t in enumerate(range(start, n_months)):
        ref = [t - 12 * y for y in range(1, t // 12 + 1)]
        if ref:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)  # все годы пустые → NaN
                out[:, j] = np.nanmean(values[:, ref], axis=1)
    return pd.DataFrame(out, index=wide.index, columns=wide.columns[start:])


def shortfall_m3(wide: pd.DataFrame, months: int = 12) -> pd.Series:
    """Оценка недоучтённого газа за последние ``months`` месяцев, м³.

    Ожидаемое минус фактическое потребление в сумме по месяцам, где известны оба
    (чистая разница: случайные колебания вверх и вниз взаимно гасятся), не меньше нуля.
    NaN, если сравнить не с чем: истории меньше года или нет данных в окне.
    """
    expected = expected_consumption(wide, months)
    actual = wide.loc[:, expected.columns]
    comparable = expected.notna() & actual.notna()
    gap = (expected - actual).where(comparable).sum(axis=1, min_count=1)
    return gap.clip(lower=0).rename(S.SHORTFALL_M3)


def _percent(value: float) -> str:
    return f"{value:+.0%}".replace("-", "−")


def risk_reasons(features: pd.DataFrame) -> pd.Series:
    """Почему абонент подозрителен, по признакам ``dev_seasonal_mean`` и ``peer_deviation``.

    «Падение к прошлым годам» — последние 3 месяца против тех же месяцев прошлых лет,
    «ниже похожих» — среднее за 12 месяцев против медианы абонентов того же региона и типа.
    Если ни одно правило не сработало, сигнал дала форма ряда (например, плоское потребление).
    """
    nan = pd.Series(np.nan, index=features.index)
    drop = features.get("dev_seasonal_mean", nan).to_numpy(dtype=float)
    peer = features.get("peer_deviation", nan).to_numpy(dtype=float)
    reasons = []
    for d, p in zip(drop, peer, strict=True):
        parts = []
        if d <= DROP_THRESHOLD:
            parts.append(f"падение к прошлым годам {_percent(d)}")
        if p <= PEER_THRESHOLD:
            parts.append(f"ниже похожих {_percent(p)}")
        text = "; ".join(parts)
        reasons.append(text[:1].upper() + text[1:] if text else FALLBACK_REASON)
    return pd.Series(reasons, index=features.index, name=S.RISK_REASON)


def annotate(
    ranked: pd.DataFrame, wide: pd.DataFrame, features: pd.DataFrame, ranking: RankingConfig
) -> pd.DataFrame:
    """Добавить к рейтингу оценку недоучтённого газа в м³ и тенге и причину риска (копия).

    Без цены газа в конфиге (``gas_price_tenge_per_m3``) сумма в тенге — NaN.
    """
    out = ranked.copy()
    shortfall = shortfall_m3(wide, ranking.shortfall_months).reindex(out.index)
    price = ranking.gas_price_tenge_per_m3
    out[S.SHORTFALL_M3] = shortfall
    out[S.SHORTFALL_TENGE] = shortfall * price if price is not None else np.nan
    out[S.RISK_REASON] = risk_reasons(features).reindex(out.index)
    return out


def visit_rng(seed: int, as_of: pd.Timestamp) -> np.random.Generator:
    """Генератор случайных выездов: один и тот же для одного месяца данных и seed.

    Повторный расчёт за тот же месяц даёт тех же случайных абонентов (Т2: после выбора замен нет).
    """
    return np.random.default_rng([seed, as_of.year, as_of.month])


def recently_inspected(
    inspections: pd.DataFrame | None, as_of: pd.Timestamp, months: int
) -> pd.Index:
    """Абоненты, проверенные за последние ``months`` месяцев до ``as_of`` включительно."""
    if inspections is None or S.INSPECTION_DATE not in inspections or months <= 0:
        return pd.Index([], name=S.SUBSCRIBER_ID)
    cutoff = as_of.to_period("M").to_timestamp() - pd.DateOffset(months=months - 1)
    recent = inspections[inspections[S.INSPECTION_DATE] >= cutoff]
    return pd.Index(recent[S.SUBSCRIBER_ID].unique(), name=S.SUBSCRIBER_ID)


def visit_list(
    ranked: pd.DataFrame,
    k: int,
    random_share: float,
    rng: np.random.Generator,
    exclude_random: pd.Index | None = None,
) -> pd.DataFrame:
    """Список на выезд из ``k`` абонентов: по списку и случайные (Т1–Т2).

    ``ranked`` — рейтинг в порядке приоритета (``rank_subscribers``, можно с фильтрами),
    желательно с колонкой ``S.SHORTFALL_M3`` (``annotate``).

    По списку (``k`` − случайные): из абонентов с высоким риском (категория «Высокий», но не
    меньше нужного числа по приоритету) берутся те, у кого больше оценка недоучтённого газа;
    без оценки — в конце, при равенстве выше тот, у кого выше риск.

    Случайные (``round(k × random_share)``): из остальных активных абонентов, кроме
    ``exclude_random`` (например, проверенных недавно). Новые нули и «Нет потребления» в список
    не входят. Их результаты считаются отдельно: это контрольная группа для оценки модели.
    """
    active = ranked[~ranked[S.RISK_CATEGORY].isin(EXCLUDED_CATEGORIES)]
    k = max(0, min(k, len(active)))
    n_random = round(k * random_share) if k > 1 else 0
    n_list = k - n_random
    n_pool = max(int((active[S.RISK_CATEGORY] == "Высокий").sum()), n_list)
    pool = active.head(n_pool)
    if S.SHORTFALL_M3 in pool:
        volume = pool[S.SHORTFALL_M3].fillna(-1.0).to_numpy()
        order = np.lexsort((pool[S.PRIORITY].to_numpy(), -volume))
        by_list = pool.iloc[order[:n_list]]
    else:
        by_list = pool.head(n_list)

    rest = active.drop(by_list.index)
    if exclude_random is not None:
        rest = rest[~rest.index.isin(exclude_random)]
    n_random = min(n_random, len(rest))
    picked = rng.choice(len(rest), size=n_random, replace=False) if n_random else np.empty(0, int)
    random_rows = rest.iloc[np.sort(picked)]

    out = pd.concat([by_list, random_rows])
    out[S.VISIT_TYPE] = [S.VISIT_BY_LIST] * len(by_list) + [S.VISIT_RANDOM] * len(random_rows)
    out[S.VISIT_ORDER] = np.arange(1, len(out) + 1)
    return out
