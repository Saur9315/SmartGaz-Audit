"""Isolation Forest: поиск аномалий без меток.

Работает, даже если подтверждённых нарушений нет совсем. Ищет необычное
поведение, а не хищения, поэтому доброкачественные аномалии (отъезд, смена
жильцов) тоже окажутся в топе. На странице Model Performance это видно в
сравнении с XGBoost.

Risk Score = доля обучающих абонентов, которые «нормальнее» данного (перцентиль
аномальности). Шкала стабильна между запусками и не зависит от размера батча.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from src.models.base import RiskModel


class IsolationForestModel(RiskModel):
    name = "isolation_forest"
    display_name = "Isolation Forest"

    @classmethod
    def default_params(cls) -> dict[str, Any]:
        return {"n_estimators": 300, "max_samples": 256, "contamination": "auto", "features": None}

    def _fit(self, X: pd.DataFrame, y: np.ndarray | None) -> None:
        max_samples = self.params["max_samples"]
        if isinstance(max_samples, int):
            max_samples = min(max_samples, len(X))  # на маленьких выборках без предупреждений
        self.pipeline_ = Pipeline(
            [
                ("impute", SimpleImputer(strategy="median")),
                (
                    "iforest",
                    IsolationForest(
                        n_estimators=int(self.params["n_estimators"]),
                        max_samples=max_samples,
                        contamination=self.params["contamination"],
                        random_state=self.seed,
                        n_jobs=1,
                    ),
                ),
            ]
        )
        self.pipeline_.fit(X)
        self.reference_anomaly_ = np.sort(self._anomaly(X))

    def _anomaly(self, X: pd.DataFrame) -> np.ndarray:
        return -self.pipeline_.score_samples(X)  # больше = аномальнее

    def _score(self, X: pd.DataFrame) -> np.ndarray:
        anomaly = self._anomaly(X)
        ref = self.reference_anomaly_
        return np.searchsorted(ref, anomaly, side="right") / len(ref)
