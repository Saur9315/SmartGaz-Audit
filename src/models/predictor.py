"""Реестр моделей, загрузка обученных артефактов и ранжирование абонентов.

Единая точка входа для приложения и скриптов: они не импортируют конкретные
классы моделей напрямую.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from src.config import AppConfig, RankingConfig
from src.data import schema as S
from src.models.artifacts import TrainedArtifact, list_artifacts, load_artifact
from src.models.base import RiskModel
from src.models.baseline import RuleBasedModel
from src.models.isolation_forest import IsolationForestModel
from src.models.xgboost_model import XGBoostModel

MODEL_REGISTRY: dict[str, type[RiskModel]] = {
    RuleBasedModel.name: RuleBasedModel,
    IsolationForestModel.name: IsolationForestModel,
    XGBoostModel.name: XGBoostModel,
}


def display_name(name: str) -> str:
    cls = MODEL_REGISTRY.get(name)
    return cls.display_name if cls else name


def create_model(name: str, config: AppConfig) -> RiskModel:
    if name not in MODEL_REGISTRY:
        raise ValueError(f"Неизвестная модель '{name}'. Доступны: {list(MODEL_REGISTRY)}.")
    return MODEL_REGISTRY[name](config.model_params(name), seed=config.seed)


def load_trained(config: AppConfig, name: str) -> TrainedArtifact | None:
    directory = config.artifacts.scope_dir / name
    if not (directory / "model.joblib").exists():
        return None
    return load_artifact(directory)


def load_all_trained(config: AppConfig) -> dict[str, TrainedArtifact]:
    """Все обученные модели текущего scope в порядке реестра."""
    available = set(list_artifacts(config.artifacts.scope_dir))
    result = {}
    for name in MODEL_REGISTRY:
        if name in available:
            artifact = load_trained(config, name)
            if artifact is not None:
                result[name] = artifact
    return result


def rank_subscribers(scores: pd.Series, ranking: RankingConfig) -> pd.DataFrame:
    """Отсортировать абонентов по риску и присвоить категорию и приоритет проверки.

    Категории по рангу: верхние (1 − high_risk_quantile) абонентов получают «Высокий»,
    следующие до (1 − medium_risk_quantile) — «Средний». Абонент с нулевым score
    всегда «Низкий»: для него нет ни одного сигнала риска.
    """
    df = scores.rename(S.RISK_SCORE).to_frame().sort_index()
    df = df.sort_values(S.RISK_SCORE, ascending=False, kind="stable")
    n = len(df)
    priority = np.arange(1, n + 1)
    n_high = math.ceil((1 - ranking.high_risk_quantile) * n)
    n_medium = math.ceil((1 - ranking.medium_risk_quantile) * n)
    category = np.where(
        priority <= n_high, "Высокий", np.where(priority <= n_medium, "Средний", "Низкий")
    )
    category = np.where(df[S.RISK_SCORE].to_numpy() <= 0, "Низкий", category)
    df[S.RISK_CATEGORY] = category
    df[S.PRIORITY] = priority
    df.index.name = S.SUBSCRIBER_ID
    return df
