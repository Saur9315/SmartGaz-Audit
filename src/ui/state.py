"""Общий код страниц Streamlit: кэшированная загрузка, выбор модели и K, плашки DEMO.

Единственное место (вместе с app.py и app_pages/), где импортируется Streamlit.
Тяжёлые объекты кэшируются один раз на процесс (``st.cache_resource``) и
считаются read-only: изменять их на страницах нельзя, только копировать.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.config import AppConfig, load_config
from src.data import schema as S
from src.data.loader import Dataset, load_dataset
from src.data.preprocessing import PreparedData, prepare
from src.features.engineering import build_features
from src.models.artifacts import TrainedArtifact
from src.models.base import RiskModel
from src.models.baseline import RuleBasedModel
from src.models.predictor import MODEL_REGISTRY, display_name, load_all_trained, rank_subscribers

MODEL_KEY = "model_name"
K_KEY = "k"


@st.cache_resource
def get_config() -> AppConfig:
    return load_config()


@st.cache_resource(show_spinner="Загрузка и проверка данных…")
def get_dataset() -> Dataset:
    return load_dataset(get_config().data)


@st.cache_resource(show_spinner="Подготовка месячных рядов…")
def get_prepared() -> PreparedData:
    return prepare(get_dataset())


@st.cache_resource(show_spinner="Расчёт признаков…")
def get_snapshot() -> pd.DataFrame:
    """Признаки всех абонентов по всей истории: на них строится текущий рейтинг."""
    prepared = get_prepared()
    return build_features(prepared.wide, prepared.attributes)


@st.cache_resource(show_spinner="Загрузка моделей…")
def _load_artifacts() -> tuple[dict[str, TrainedArtifact], str | None]:
    try:
        return load_all_trained(get_config()), None
    except Exception as exc:  # битый или несовместимый артефакт не должен ронять приложение
        return {}, f"{type(exc).__name__}: {exc}"


def get_artifacts() -> dict[str, TrainedArtifact]:
    return _load_artifacts()[0]


@dataclass
class ActiveModel:
    name: str
    model: RiskModel
    artifact: TrainedArtifact | None

    @property
    def demo_mode(self) -> bool:
        """DEMO MODE: обученной модели нет, работают правила без артефакта."""
        return self.artifact is None

    @property
    def title(self) -> str:
        return self.model.display_name


def model_options() -> list[str]:
    artifacts = get_artifacts()
    return [n for n in MODEL_REGISTRY if n in artifacts] or [RuleBasedModel.name]


def selected_model_name() -> str:
    options = model_options()
    name = st.session_state.get(MODEL_KEY)
    return name if name in options else options[0]


def budget_k() -> int:
    return int(st.session_state.get(K_KEY, get_config().ranking.k))


def get_active_model(name: str | None = None) -> ActiveModel:
    name = name or selected_model_name()
    artifact = get_artifacts().get(name)
    if artifact is not None:
        return ActiveModel(name, artifact.model, artifact)
    return ActiveModel(
        RuleBasedModel.name, RuleBasedModel.untrained(get_config().model_params("baseline")), None
    )


@st.cache_data(show_spinner="Ранжирование абонентов…")
def get_ranking(model_name: str) -> pd.DataFrame:
    """Рейтинг всех абонентов: score, категория, приоритет и поля для таблиц."""
    active = get_active_model(model_name)
    snapshot = get_snapshot()
    ranked = rank_subscribers(active.model.score(snapshot), get_config().ranking)
    attrs = get_prepared().attributes
    ranked[S.REGION] = attrs[S.REGION].reindex(ranked.index)
    ranked[S.SUBSCRIBER_TYPE] = attrs[S.SUBSCRIBER_TYPE].reindex(ranked.index)
    ranked["consumption_change"] = snapshot["dev_seasonal_mean"].reindex(ranked.index)
    ranked["mean_12m"] = snapshot["mean_12m"].reindex(ranked.index)
    return ranked


# --- элементы интерфейса ---


def render_sidebar() -> None:
    config, dataset = get_config(), get_dataset()
    with st.sidebar:
        st.markdown("### Параметры")
        options = model_options()
        if st.session_state.get(MODEL_KEY) not in options:
            st.session_state[MODEL_KEY] = options[0]
        st.selectbox("Модель", options, key=MODEL_KEY, format_func=display_name)
        n = dataset.n_subscribers
        max_k = max(10, min(1000, n))
        if K_KEY not in st.session_state:
            st.session_state[K_KEY] = min(config.ranking.k, max_k)
        st.slider(
            "Бюджет проверок K",
            min_value=10,
            max_value=max_k,
            step=10,
            key=K_KEY,
            help="Сколько абонентов контролёры успеют проверить за период.",
        )
        st.divider()
        st.caption(f"**Данные:** {dataset.name}")
        stats = dataset.readings_report.stats
        st.caption(f"{n:,} абонентов · {stats['date_min']} — {stats['date_max']}".replace(",", " "))
        if config.path is not None:
            st.caption(f"Конфиг: `{config.path.name}`")


def render_banners() -> None:
    dataset = get_dataset()
    active = get_active_model()
    if dataset.is_demo:
        st.info(
            "**DEMO DATA.** Показаны синтетические данные, сгенерированные для демонстрации. "
            "Это не реальные наблюдения абонентов.",
            icon="🧪",
        )
    if active.demo_mode:
        st.warning(
            "**DEMO MODE.** Обученных моделей нет, ранжирование выполняется правилами baseline. "
            "Обучите модели: `python scripts/train.py --model all`.",
            icon="⚠️",
        )
    elif active.artifact is not None:
        for message in active.artifact.warnings:
            st.warning(message, icon="⚠️")
    if err := _load_artifacts()[1]:
        st.error(f"Не удалось загрузить модели: {err}")


def show_chart(fig: go.Figure, table: pd.DataFrame | None = None, key: str | None = None) -> None:
    """График и табличное представление тех же данных (в раскрывающемся блоке)."""
    st.plotly_chart(fig, theme=None, width="stretch", key=key, config={"displaylogo": False})
    if table is not None:
        with st.expander("Таблица данных"):
            st.dataframe(table, width="stretch")
