"""Диагностика зафиксированной модели по сохранённым прогнозам отложенных проверок."""

import numpy as np
import pandas as pd

from src.data import schema as S
from src.evaluation.metrics import pr_auc


def peer_deviations(values: pd.Series, peers: pd.DataFrame) -> pd.DataFrame:
    """Упорядочить признаки по удалённости от 50-го перцентиля среди других абонентов."""
    peers = peers.reindex(columns=values.index)
    counts = peers.count()
    below = peers.lt(values).sum()
    tied = peers.eq(values).sum()
    percentile = 100 * (below + 0.5 * tied) / counts.replace(0, np.nan)
    result = pd.DataFrame(
        {
            "Абонент": values,
            "Медиана похожих": peers.median(),
            "Перцентиль": percentile,
            "Для сравнения": counts,
        }
    ).dropna()
    return result.sort_values("Перцентиль", key=lambda p: (p - 50).abs(), ascending=False)


def ranked_checks(predictions: pd.DataFrame) -> pd.DataFrame:
    """Сохранить порядок проверок с одинаковым баллом."""
    ranked = predictions.sort_values(S.RISK_SCORE, ascending=False, kind="stable").copy()
    ranked.index = pd.RangeIndex(1, len(ranked) + 1, name="Место")
    return ranked


def monthly_metrics(predictions: pd.DataFrame, k: int) -> pd.DataFrame:
    """Отдельно применить бюджет проверок к каждому месяцу теста."""
    ranked = ranked_checks(predictions)
    dates = pd.to_datetime(ranked[S.INSPECTION_DATE])
    rows = []
    for month, group in ranked.groupby(dates.dt.to_period("M")):
        labels = group[S.VIOLATION_LABEL]
        top = labels.head(k)
        rows.append(
            {
                "Месяц": str(month),
                "Проверок": len(group),
                "Нарушений": int(labels.sum()),
                "В списке": len(top),
                "Найдено": int(top.sum()),
                "Precision@K": top.mean(),
                "Recall@K": top.sum() / labels.sum() if labels.sum() else np.nan,
                "PR-AUC": pr_auc(labels, group[S.RISK_SCORE]),
            }
        )
    return pd.DataFrame(rows)


def bootstrap_intervals(predictions: pd.DataFrame, k: int) -> pd.DataFrame:
    """Процентильный кластерный bootstrap, модель фиксирована, рейтинг строится в каждой реплике."""
    ranked = ranked_checks(predictions)
    groups, ids = pd.factorize(ranked[S.SUBSCRIBER_ID])
    y = ranked[S.VIOLATION_LABEL].to_numpy(dtype=int)
    estimates = []
    if len(ids) >= 2:
        rng = np.random.default_rng(42)
        for _ in range(2000):
            counts = np.bincount(rng.integers(len(ids), size=len(ids)), minlength=len(ids))
            weights = counts[groups]
            # Повторяем абонента вместе со всеми его проверками, сохраняя порядок при равном score.
            top = np.minimum(weights, np.maximum(0, k - (weights.cumsum() - weights)))
            hits = top @ y
            positives = weights @ y
            estimates.append((hits / top.sum(), hits / positives if positives else np.nan))
    rows = []
    for i, name in enumerate(("Precision", "Recall")):
        values = [pair[i] for pair in estimates if np.isfinite(pair[i])]
        bounds = np.quantile(values, [0.025, 0.975]) if values else (np.nan, np.nan)
        hits = y[:k].sum()
        point = y[:k].mean() if i == 0 else (hits / y.sum() if y.sum() else np.nan)
        rows.append(
            {
                "Метрика": f"{name}@{k}",
                "Оценка": point,
                "2,5%": bounds[0],
                "97,5%": bounds[1],
                "Реплик с оценкой": len(values),
            }
        )
    return pd.DataFrame(rows).set_index("Метрика")
