"""Дрейф данных и прогнозов: PSI (Population Stability Index).

При обучении ``build_profile`` сохраняет в метаданные модели эталон (reference):
границы бинов и доли по каждому признаку и по Risk Score. Мониторинг сравнивает с
ним текущий срез данных (``drift_report``).

Пороги PSI (общепринятые): < 0.1 стабильно, 0.1–0.25 умеренный дрейф,
> 0.25 значимый дрейф, стоит разобраться и, возможно, переобучить модель.

Важно: абсолютные признаки (mean_3m и т.п.) сезонны. Срез в июле и срез в
январе будут различаться и без всякого дрейфа. Относительные признаки
(dev_seasonal_mean, peer_deviation, …) к сезону устойчивее.

Владелец модуля: специалист по мониторингу.
TODO(monitoring): журнал выданных списков проверок и их фактических результатов;
TODO(monitoring): алерты (например, issue в GitHub) при значимом дрейфе.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

PSI_MODERATE = 0.1
PSI_SIGNIFICANT = 0.25
DEFAULT_BINS = 10
_EPS = 1e-4
SCORE_KEY = "__risk_score__"


def _edges(reference: np.ndarray, bins: int) -> np.ndarray:
    """Внутренние границы бинов по квантилям эталона (уникальные, для дискретных признаков)."""
    ref = reference[np.isfinite(reference)]
    if len(ref) == 0:
        return np.array([])
    quantiles = np.quantile(ref, np.linspace(0, 1, bins + 1)[1:-1])
    return np.unique(quantiles)


def bin_proportions(values: np.ndarray, edges: np.ndarray) -> np.ndarray:
    finite = values[np.isfinite(values)]
    counts = np.bincount(np.searchsorted(edges, finite, side="right"), minlength=len(edges) + 1)
    total = counts.sum()
    return counts / total if total else np.full(len(edges) + 1, np.nan)


def psi_from_proportions(expected: np.ndarray, actual: np.ndarray) -> float:
    e = np.clip(np.asarray(expected, dtype=float), _EPS, None)
    a = np.clip(np.asarray(actual, dtype=float), _EPS, None)
    if np.isnan(e).any() or np.isnan(a).any():
        return float("nan")
    return float(np.sum((a - e) * np.log(a / e)))


def psi(reference: np.ndarray, current: np.ndarray, bins: int = DEFAULT_BINS) -> float:
    reference, current = np.asarray(reference, float), np.asarray(current, float)
    edges = _edges(reference, bins)
    return psi_from_proportions(bin_proportions(reference, edges), bin_proportions(current, edges))


def _column_profile(values: np.ndarray, bins: int) -> dict[str, Any]:
    edges = _edges(values, bins)
    return {
        "edges": edges.tolist(),
        "proportions": bin_proportions(values, edges).tolist(),
        "missing_share": float(np.mean(~np.isfinite(values))) if len(values) else None,
        "mean": float(np.nanmean(values)) if np.isfinite(values).any() else None,
    }


def build_profile(
    X: pd.DataFrame, scores: pd.Series | None = None, bins: int = DEFAULT_BINS
) -> dict[str, Any]:
    """Эталонный профиль распределений (JSON-совместимый) для metadata.json."""
    profile: dict[str, Any] = {"n": len(X), "bins": bins, "features": {}}
    for col in X.columns:
        profile["features"][col] = _column_profile(X[col].to_numpy(dtype=float), bins)
    if scores is not None:
        profile["features"][SCORE_KEY] = _column_profile(scores.to_numpy(dtype=float), bins)
    return profile


def status(value: float) -> str:
    if not np.isfinite(value):
        return "нет данных"
    if value >= PSI_SIGNIFICANT:
        return "значимый дрейф"
    if value >= PSI_MODERATE:
        return "умеренный дрейф"
    return "стабильно"


def drift_report(
    profile: dict[str, Any], X_current: pd.DataFrame, scores_current: pd.Series | None = None
) -> pd.DataFrame:
    """PSI по каждому признаку из эталона (и по Risk Score) для текущего среза."""
    rows = []
    current = X_current.copy()
    if scores_current is not None:
        current[SCORE_KEY] = scores_current
    for name, ref in profile.get("features", {}).items():
        if name not in current:
            continue
        values = current[name].to_numpy(dtype=float)
        edges = np.asarray(ref["edges"], dtype=float)
        value = psi_from_proportions(ref["proportions"], bin_proportions(values, edges))
        rows.append(
            {
                "feature": "Risk Score" if name == SCORE_KEY else name,
                "psi": value,
                "status": status(value),
                "missing_ref": ref.get("missing_share"),
                "missing_current": float(np.mean(~np.isfinite(values))),
                "mean_ref": ref.get("mean"),
                "mean_current": float(np.nanmean(values)) if np.isfinite(values).any() else None,
            }
        )
    return pd.DataFrame(rows)


def retraining_recommendation(report: pd.DataFrame) -> tuple[bool, str]:
    """Простое правило: значимый дрейф Risk Score или ≥ 30% признаков → рекомендуем переобучение."""
    if report.empty:
        return False, "Нет эталона для сравнения: модель обучена без профиля мониторинга."
    score_row = report[report["feature"] == "Risk Score"]
    features = report[report["feature"] != "Risk Score"]
    share = float((features["psi"] >= PSI_SIGNIFICANT).mean()) if len(features) else 0.0
    score_drift = bool(len(score_row) and score_row["psi"].iloc[0] >= PSI_SIGNIFICANT)
    if score_drift or share >= 0.3:
        return True, (
            f"Рекомендуется переобучение: значимый дрейф у {share:.0%} признаков"
            + (" и у распределения Risk Score." if score_drift else ".")
        )
    return False, f"Переобучение не требуется: значимый дрейф у {share:.0%} признаков."
