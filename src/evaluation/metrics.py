"""Метрики ранжирования для приоритизации проверок.

Главная бизнес-метрика: Precision@K, доля подтверждённых нарушений среди K
абонентов, которых модель рекомендовала проверить. Классы сильно несбалансированы,
поэтому вместо accuracy используем PR-AUC и метрики @K.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


def _arrays(y_true: Iterable, scores: Iterable) -> tuple[np.ndarray, np.ndarray]:
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(scores, dtype=float)
    if y.shape != s.shape:
        raise ValueError(f"Размеры y_true {y.shape} и scores {s.shape} не совпадают.")
    return y, s


def top_k_mask(scores: Iterable, k: int) -> np.ndarray:
    """Булева маска K объектов с наибольшим score (стабильно при равных значениях)."""
    s = np.asarray(scores, dtype=float)
    k = max(0, min(int(k), len(s)))
    order = np.argsort(-np.nan_to_num(s, nan=-np.inf), kind="stable")
    mask = np.zeros(len(s), dtype=bool)
    mask[order[:k]] = True
    return mask


def precision_at_k(y_true: Iterable, scores: Iterable, k: int) -> float:
    y, s = _arrays(y_true, scores)
    mask = top_k_mask(s, k)
    return float(y[mask].mean()) if mask.any() else float("nan")


def recall_at_k(y_true: Iterable, scores: Iterable, k: int) -> float:
    y, s = _arrays(y_true, scores)
    total = y.sum()
    if total == 0:
        return float("nan")
    return float(y[top_k_mask(s, k)].sum() / total)


def lift_at_k(y_true: Iterable, scores: Iterable, k: int) -> float:
    """Во сколько раз Precision@K выше доли нарушений при случайном выборе абонентов."""
    y, s = _arrays(y_true, scores)
    base_rate = y.mean() if len(y) else 0.0
    if base_rate == 0:
        return float("nan")
    return precision_at_k(y, s, k) / base_rate


def pr_auc(y_true: Iterable, scores: Iterable) -> float:
    y, s = _arrays(y_true, scores)
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(average_precision_score(y, s))


def roc_auc(y_true: Iterable, scores: Iterable) -> float:
    y, s = _arrays(y_true, scores)
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, s))


def confusion_at_k(y_true: Iterable, scores: Iterable, k: int) -> np.ndarray:
    """Матрица ошибок, если «проверить» = попасть в top-K: [[TN, FP], [FN, TP]]."""
    y, s = _arrays(y_true, scores)
    pred = top_k_mask(s, k).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    return np.array([[tn, fp], [fn, tp]])


def evaluate_ranking(y_true: Iterable, scores: Iterable, k_values: Iterable[int]) -> dict[str, Any]:
    """Сводка метрик для одной модели на одной выборке (JSON-совместимая)."""
    y, s = _arrays(y_true, scores)
    at_k = {}
    for k in k_values:
        at_k[str(k)] = {
            "k_effective": int(min(k, len(y))),
            "precision": precision_at_k(y, s, k),
            "recall": recall_at_k(y, s, k),
            "lift": lift_at_k(y, s, k),
        }
    return {
        "n": len(y),
        "n_positive": int(y.sum()),
        "base_rate": float(y.mean()) if len(y) else float("nan"),
        "pr_auc": pr_auc(y, s),
        "roc_auc": roc_auc(y, s),
        "at_k": at_k,
    }


def metrics_table(metrics_by_model: dict[str, dict[str, Any]]) -> pd.DataFrame:
    """Плоская таблица для сравнения моделей: строка = модель."""
    rows = []
    for name, m in metrics_by_model.items():
        if not m:
            continue
        row: dict[str, Any] = {
            "model": name,
            "PR-AUC": m.get("pr_auc"),
            "ROC-AUC": m.get("roc_auc"),
        }
        for k, vals in m.get("at_k", {}).items():
            row[f"Precision@{k}"] = vals["precision"]
            row[f"Recall@{k}"] = vals["recall"]
            row[f"Lift@{k}"] = vals["lift"]
        rows.append(row)
    return pd.DataFrame(rows).set_index("model") if rows else pd.DataFrame()
