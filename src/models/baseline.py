"""Baseline на правилах: точка отсчёта для сравнения с ML-моделями.

Три правила из ТЗ, у каждого вклад от 0 до 1:
1. Падение потребления: последние 3 мес. против тех же месяцев прошлых лет.
2. Отклонение от исторического среднего: последние 12 мес. против более ранней истории.
3. Нетипичная сезонность: сжатие амплитуды «зима − лето» к прошлому году.

Risk Score = взвешенная сумма вкладов. Обучения нет, поэтому модель работает
и без меток, и без артефакта (DEMO MODE).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.models.base import RiskModel

RULES = {
    # правило: (признак, параметр веса, подпись в интерфейсе)
    "drop": ("dev_seasonal_mean", "weight_drop", "Падение к тем же месяцам прошлых лет"),
    "hist": ("dev_hist_mean", "weight_hist_deviation", "Снижение относительно истории"),
    "seasonal": (
        "seasonal_amplitude_change",
        "weight_seasonal",
        "Сжатие сезонной амплитуды",
    ),
}


class RuleBasedModel(RiskModel):
    name = "baseline"
    display_name = "Baseline (правила)"
    explanation_kind = "rules"

    @classmethod
    def default_params(cls) -> dict[str, Any]:
        return {"weight_drop": 0.4, "weight_hist_deviation": 0.3, "weight_seasonal": 0.3}

    def _select_features(self, X: pd.DataFrame) -> list[str]:
        return [feature for feature, _, _ in RULES.values()]

    def _weights(self) -> np.ndarray:
        w = np.array([float(self.params[param]) for _, param, _ in RULES.values()])
        return w / w.sum()

    def _fit(self, X: pd.DataFrame, y: np.ndarray | None) -> None:
        pass  # правилам обучение не нужно

    def _contributions(self, X: pd.DataFrame) -> pd.DataFrame:
        # Падение на 100% и больше даёт вклад 1; рост и отсутствие данных — 0.
        drops = (-X[self.feature_names_]).clip(lower=0, upper=1).fillna(0.0)
        contrib = drops * self._weights()
        contrib.columns = [label for _, _, label in RULES.values()]
        return contrib

    def _score(self, X: pd.DataFrame) -> np.ndarray:
        return self._contributions(X).sum(axis=1).to_numpy()

    def explain(self, X: pd.DataFrame) -> pd.DataFrame:
        return self._contributions(self._align(X))

    def feature_importance(self) -> pd.Series:
        labels = [label for _, _, label in RULES.values()]
        return pd.Series(self._weights(), index=labels, name="weight")

    @classmethod
    def untrained(cls, params: dict[str, Any] | None = None) -> RuleBasedModel:
        """Готовая к скорингу модель без fit: используется в DEMO MODE."""
        model = cls(params)
        model.feature_names_ = model._select_features(pd.DataFrame())
        model.is_fitted_ = True
        return model
