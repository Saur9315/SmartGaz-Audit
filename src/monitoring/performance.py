"""Фактическое качество модели во времени по результатам проверок.

Каркас считает, насколько хорошо модель ранжировала проверенных абонентов в
каждом периоде: Precision в верхней доле score против средней доли нарушений.
Сейчас источник — отложенная выборка (test_predictions.csv артефакта).

Владелец модуля: специалист по мониторингу.
TODO(monitoring): брать данные из журнала «выданный список → результат проверки»,
когда он появится; считать Precision@K именно по выданным спискам.
"""

from __future__ import annotations

import math

import pandas as pd

from src.data import schema as S
from src.evaluation.metrics import precision_at_k

MIN_INSPECTIONS_PER_PERIOD = 5


def performance_over_time(
    predictions: pd.DataFrame,
    top_fraction: float = 0.2,
    freq: str = "QS",
) -> pd.DataFrame:
    """Precision в верхних ``top_fraction`` по score среди проверок каждого периода.

    ``predictions``: колонки inspection_date, risk_score, violation_label.
    """
    columns = ["period", "n_inspections", "n_violations", "base_rate", "precision_top", "lift"]
    if predictions is None or predictions.empty or S.INSPECTION_DATE not in predictions:
        return pd.DataFrame(columns=columns)
    df = predictions.dropna(subset=[S.INSPECTION_DATE]).copy()
    if df.empty:
        return pd.DataFrame(columns=columns)
    df[S.INSPECTION_DATE] = pd.to_datetime(df[S.INSPECTION_DATE])
    rows = []
    for period, group in df.groupby(pd.Grouper(key=S.INSPECTION_DATE, freq=freq)):
        n = len(group)
        if n < MIN_INSPECTIONS_PER_PERIOD:
            continue
        k = max(1, math.ceil(top_fraction * n))
        y, s = group[S.VIOLATION_LABEL], group[S.RISK_SCORE]
        base = float(y.mean())
        prec = precision_at_k(y, s, k)
        rows.append(
            {
                "period": period,
                "n_inspections": n,
                "n_violations": int(y.sum()),
                "base_rate": base,
                "precision_top": prec,
                "lift": prec / base if base > 0 else float("nan"),
            }
        )
    return pd.DataFrame(rows, columns=columns)
