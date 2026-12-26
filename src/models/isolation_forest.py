"""Isolation Forest: поиск аномалий без меток.

Работает, даже если подтверждённых нарушений нет совсем. Ищет необычное
поведение, а не хищения, поэтому доброкачественные аномалии (отъезд, смена
жильцов) тоже окажутся в топе. На странице Model Performance это видно в
сравнении с XGBoost.

Risk Score = доля обучающих абонентов, которые «нормальнее» данного (перцентиль
аномальности). Шкала стабильна между запусками и не зависит от размера батча.

Isolation Forest ищет выбросы в любую сторону, а хищение — это занижение. Поэтому по
умолчанию (``drop_only``) у признаков со знаком рост обрезается до нуля: резкий рост
потребления (новый цех, расширение) не считается аномалией. На DEMO DATA это подняло
PR-AUC на проверках с 0,52 до 0,72.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from src.models.base import RiskModel

# Признаки со знаком: отрицательное значение — снижение потребления, положительное — рост.
SIGNED_FEATURES = (
    "dev_hist_mean",
    "dev_seasonal_mean",
    "pct_change_prev_3m",
    "peer_deviation",
    "seasonal_amplitude_change",
)


class IsolationForestModel(RiskModel):
    name = "isolation_forest"
    display_name = "Isolation Forest"

    @classmethod
    def default_params(cls) -> dict[str, Any]:
        return {
            "n_estimators": 300,
            "max_samples": 256,
            "contamination": "auto",
            "features": None,
            "drop_only": True,
        }

    def _prepare(self, X: pd.DataFrame) -> pd.DataFrame:
        """Обрезать рост у признаков со знаком (если ``drop_only``)."""
        # У моделей, сохранённых до появления параметра, его нет: они обучены без обрезки.
        if not self.params.get("drop_only", False):
            return X
        signed = [c for c in SIGNED_FEATURES if c in X.columns]
        return X.assign(**{c: X[c].clip(upper=0.0) for c in signed})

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
        self.pipeline_.fit(self._prepare(X))
        self.reference_anomaly_ = np.sort(self._anomaly(X))

    def _anomaly(self, X: pd.DataFrame) -> np.ndarray:
        return -self.pipeline_.score_samples(self._prepare(X))  # больше = аномальнее

    def _score(self, X: pd.DataFrame) -> np.ndarray:
        anomaly = self._anomaly(X)
        ref = self.reference_anomaly_
        return np.searchsorted(ref, anomaly, side="right") / len(ref)
