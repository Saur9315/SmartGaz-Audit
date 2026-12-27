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


def stopped_mask(wide: pd.DataFrame, months: int) -> pd.Series:
    """Абоненты, прекратившие потребление: ноль или нет данных все последние ``months`` месяцев.

    Обычно это закрытый объект или отключение, реже полный обход счётчика. Такие абоненты
    вытесняют из начала рейтинга умеренные занижения, поэтому идут отдельным списком.

    Сезонные абоненты в список не попадают: если за последний год потребление было, а в те же
    месяцы год назад тоже был ноль, то ноль сейчас — их обычный режим (например, только отопление).
    """
    if months <= 0 or wide.shape[1] < months:
        return pd.Series(False, index=wide.index, name="stopped")
    recent = wide.iloc[:, -months:]
    no_use = (recent.fillna(0.0) <= 0).all(axis=1)
    if wide.shape[1] >= months + 12:
        absent = recent.isna().all(axis=1)
        used_last_year = (wide.iloc[:, -12:] > 0).any(axis=1)
        used_same_months = (wide.iloc[:, -(months + 12) : -12] > 0).any(axis=1)
        seasonal = ~absent & used_last_year & ~used_same_months
        no_use &= ~seasonal
    return no_use.rename("stopped")


def new_zero_mask(wide: pd.DataFrame) -> pd.Series:
    """Абоненты с новым нулём: в последнем месяце записан ноль, а в предыдущем был расход.

    Такой ноль показывают начальнику ДВК сразу отдельным списком (docs/business_case.md, Т4):
    показание пропустили, объект закрылся или счётчик обходят. Ноль второй месяц подряд
    уже не новый, а после ``stopped_months`` месяцев абонент уходит в «Нет потребления».

    Сезонные абоненты в список не попадают: если в тот же месяц год назад тоже был ноль,
    то ноль сейчас — их обычный режим.
    """
    if wide.shape[1] < 2:
        return pd.Series(False, index=wide.index, name="new_zero")
    last, prev = wide.iloc[:, -1], wide.iloc[:, -2]
    new_zero = (last <= 0) & (prev > 0)  # NaN (нет в ведомости) — не ноль
    if wide.shape[1] >= 13:
        new_zero &= ~(wide.iloc[:, -13] <= 0)
    return new_zero.rename("new_zero")


def rank_subscribers(
    scores: pd.Series,
    ranking: RankingConfig,
    stopped: pd.Series | None = None,
    new_zero: pd.Series | None = None,
) -> pd.DataFrame:
    """Отсортировать абонентов по риску и присвоить категорию и приоритет проверки.

    Категории по рангу: верхние (1 − high_risk_quantile) абонентов получают «Высокий»,
    следующие до (1 − medium_risk_quantile) — «Средний». Абонент с нулевым score
    всегда «Низкий»: для него нет ни одного сигнала риска.

    Абоненты из ``new_zero`` (см. ``new_zero_mask``) и ``stopped`` (см. ``stopped_mask``)
    идут в конце, в этом порядке, с категориями ``S.NEW_ZERO_CATEGORY`` и
    ``S.STOPPED_CATEGORY``, и в доли категорий риска не входят.
    """
    df = scores.rename(S.RISK_SCORE).to_frame().sort_index()
    df = df.sort_values(S.RISK_SCORE, ascending=False, kind="stable")

    def flags(mask: pd.Series | None) -> np.ndarray:
        if mask is None:
            return np.zeros(len(df), dtype=bool)
        return mask.reindex(df.index, fill_value=False).to_numpy(dtype=bool)

    is_stopped = flags(stopped)
    is_new_zero = flags(new_zero) & ~is_stopped
    # 0 — активные, 1 — новые нули, 2 — без потребления
    group = np.where(is_stopped, 2, np.where(is_new_zero, 1, 0))
    df = df.iloc[np.argsort(group, kind="stable")]
    group = np.sort(group)
    n = len(df)
    n_active = int((group == 0).sum())
    priority = np.arange(1, n + 1)
    n_high = math.ceil((1 - ranking.high_risk_quantile) * n_active)
    n_medium = math.ceil((1 - ranking.medium_risk_quantile) * n_active)
    category = np.where(
        priority <= n_high, "Высокий", np.where(priority <= n_medium, "Средний", "Низкий")
    )
    category = np.where(df[S.RISK_SCORE].to_numpy() <= 0, "Низкий", category)
    category = np.where(group == 1, S.NEW_ZERO_CATEGORY, category)
    category = np.where(group == 2, S.STOPPED_CATEGORY, category)
    df[S.RISK_CATEGORY] = category
    df[S.PRIORITY] = priority
    df.index.name = S.SUBSCRIBER_ID
    return df
