"""Общий интерфейс моделей риска.

Все модели (правила, Isolation Forest, XGBoost) реализуют ``RiskModel``:
приложение, оценка и мониторинг работают с любой из них одинаково.

* ``fit(X, y=None)``: обучение (y нужен только supervised-моделям);
* ``score(X)``: Risk Score от 0 до 1, чем больше, тем выше приоритет проверки;
* ``explain(X)``: вклад признаков в score по абонентам или ``None``, если модель
  честных объяснений не даёт (фиктивных объяснений не создаём);
* ``feature_importance()``: глобальная важность признаков или ``None``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, ClassVar, Self

import numpy as np
import pandas as pd

from src.data import schema as S


class ModelNotTrainableError(RuntimeError):
    """Модель нельзя обучить на этих данных (например, нет меток для XGBoost)."""


class RiskModel(ABC):
    name: ClassVar[str]
    display_name: ClassVar[str]
    requires_labels: ClassVar[bool] = False
    # "shap" | "rules" | None: как интерпретировать результат explain()
    explanation_kind: ClassVar[str | None] = None

    def __init__(self, params: dict[str, Any] | None = None, seed: int = 42) -> None:
        self.params: dict[str, Any] = {**self.default_params(), **(params or {})}
        self.seed = seed
        self.feature_names_: list[str] = []
        self.is_fitted_ = False

    @classmethod
    def default_params(cls) -> dict[str, Any]:
        return {}

    # --- публичный API ---

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> Self:
        if self.requires_labels and (y is None or pd.Series(y).nunique() < 2):
            raise ModelNotTrainableError(
                f"{self.display_name}: нужны метки обоих классов (результаты проверок)."
            )
        self.feature_names_ = self._select_features(X)
        if not self.feature_names_:
            raise ModelNotTrainableError(f"{self.display_name}: нет доступных признаков.")
        self._fit(X[self.feature_names_], None if y is None else np.asarray(y, dtype=int))
        self.is_fitted_ = True
        return self

    def score(self, X: pd.DataFrame) -> pd.Series:
        if not self.is_fitted_:
            raise RuntimeError(f"{self.display_name}: модель не обучена.")
        raw = self._score(self._align(X))
        return pd.Series(np.clip(raw, 0.0, 1.0), index=X.index, name=S.RISK_SCORE)

    def explain(self, X: pd.DataFrame) -> pd.DataFrame | None:
        return None

    def feature_importance(self) -> pd.Series | None:
        return None

    # --- для наследников ---

    def _select_features(self, X: pd.DataFrame) -> list[str]:
        """По умолчанию: признаки из params['features'] или все не полностью пустые."""
        wanted = self.params.get("features") or list(X.columns)
        missing = [f for f in wanted if f not in X.columns]
        if missing:
            raise ValueError(f"{self.display_name}: в данных нет признаков {missing}.")
        return [f for f in wanted if X[f].notna().any()]

    def _align(self, X: pd.DataFrame) -> pd.DataFrame:
        return X.reindex(columns=self.feature_names_)

    @abstractmethod
    def _fit(self, X: pd.DataFrame, y: np.ndarray | None) -> None: ...

    @abstractmethod
    def _score(self, X: pd.DataFrame) -> np.ndarray: ...
