"""XGBoost: supervised-оценка P(confirmed_violation | признаки абонента).

Обучается только на проверенных абонентах с известным результатом. Если меток
нет или в них один класс, ``fit`` выбрасывает ``ModelNotTrainableError``, и модель
не обучается.

Дисбаланс классов учитывается через ``scale_pos_weight`` ("auto" = neg/pos).
С весами score лучше ранжирует, но перестаёт быть калиброванной вероятностью,
поэтому в интерфейсе он называется Risk Score, а не «вероятность».
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import shap
from xgboost import XGBClassifier

from src.models.base import RiskModel


class XGBoostModel(RiskModel):
    name = "xgboost"
    display_name = "XGBoost"
    requires_labels = True
    explanation_kind = "shap"

    @classmethod
    def default_params(cls) -> dict[str, Any]:
        return {
            "n_estimators": 300,
            "max_depth": 3,
            "learning_rate": 0.05,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "min_child_weight": 2,
            "scale_pos_weight": "auto",
            "features": None,
        }

    def _fit(self, X: pd.DataFrame, y: np.ndarray | None) -> None:
        assert y is not None
        params = {k: v for k, v in self.params.items() if k != "features"}
        if params.get("scale_pos_weight") == "auto":
            n_pos = int(y.sum())
            params["scale_pos_weight"] = (len(y) - n_pos) / max(n_pos, 1)
        self.scale_pos_weight_ = float(params["scale_pos_weight"])
        self.model_ = XGBClassifier(
            **params,
            objective="binary:logistic",
            eval_metric="aucpr",
            tree_method="hist",
            random_state=self.seed,
            n_jobs=1,
        )
        self.model_.fit(X, y)

    def _score(self, X: pd.DataFrame) -> np.ndarray:
        return self.model_.predict_proba(X)[:, 1]

    def explain(self, X: pd.DataFrame) -> pd.DataFrame:
        """SHAP-значения (TreeExplainer) в лог-шансах: вклад признака в score абонента."""
        Xa = self._align(X)
        values = shap.TreeExplainer(self.model_).shap_values(Xa)
        return pd.DataFrame(values, index=X.index, columns=self.feature_names_)

    def feature_importance(self) -> pd.Series:
        booster = self.model_.get_booster()
        gain = booster.get_score(importance_type="total_gain")
        imp = pd.Series({f: gain.get(f, 0.0) for f in self.feature_names_}, name="total_gain")
        total = imp.sum()
        return (imp / total if total > 0 else imp).sort_values(ascending=False)
