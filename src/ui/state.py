"""Общий код страниц Streamlit: кэшированная загрузка, выбор данных, модели и K, плашки DEMO.

Единственное место (вместе с app.py и app_pages/), где импортируется Streamlit.
Тяжёлые объекты кэшируются один раз на процесс для каждого источника данных
(``st.cache_resource`` с путём конфига в ключе) и считаются read-only: изменять их на
страницах нельзя, только копировать.

Источник данных: если задан ``SMARTGAS_CONFIG``, используется только он. Иначе в боковой
панели можно выбрать любой конфиг, чьи данные есть на компьютере (реальные — первыми).
На Streamlit Cloud реальных файлов нет, поэтому там всегда демо.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.config import (
    CONFIG_ENV_VAR,
    DEFAULT_CONFIG_PATH,
    AppConfig,
    available_configs,
    load_config,
    resolve_config_path,
)
from src.data import schema as S
from src.data.loader import Dataset, load_dataset
from src.data.preprocessing import PreparedData, prepare
from src.features.engineering import build_features
from src.models.artifacts import TrainedArtifact
from src.models.base import RiskModel
from src.models.baseline import RuleBasedModel
from src.models.predictor import (
    MODEL_REGISTRY,
    display_name,
    load_all_trained,
    new_zero_mask,
    rank_subscribers,
    stopped_mask,
)
from src.models.visits import annotate, recently_inspected, visit_list, visit_rng

MODEL_KEY = "model_name"
K_KEY = "k"
DATA_KEY = "data_source"


def config_options() -> list[str]:
    """Пути конфигов, между которыми можно переключаться (первый — по умолчанию)."""
    if os.environ.get(CONFIG_ENV_VAR):
        return [str(resolve_config_path())]
    return [str(p) for p in available_configs()] or [str(DEFAULT_CONFIG_PATH)]


def selected_config_path() -> str:
    options = config_options()
    chosen = st.session_state.get(DATA_KEY)
    return chosen if chosen in options else options[0]


@st.cache_resource
def _config(path: str) -> AppConfig:
    return load_config(path)


def get_config() -> AppConfig:
    return _config(selected_config_path())


@st.cache_resource(show_spinner="Загрузка и проверка данных…")
def _dataset(path: str) -> Dataset:
    return load_dataset(_config(path).data)


def get_dataset() -> Dataset:
    return _dataset(selected_config_path())


@st.cache_resource(show_spinner="Подготовка месячных рядов…")
def _prepared(path: str) -> PreparedData:
    return prepare(_dataset(path))


def get_prepared() -> PreparedData:
    return _prepared(selected_config_path())


@st.cache_resource(show_spinner="Расчёт признаков…")
def _snapshot(path: str) -> pd.DataFrame:
    prepared = _prepared(path)
    return build_features(prepared.wide, prepared.attributes)


def get_snapshot() -> pd.DataFrame:
    """Признаки всех абонентов по всей истории: на них строится текущий рейтинг."""
    return _snapshot(selected_config_path())


@st.cache_resource(show_spinner="Загрузка моделей…")
def _artifacts(path: str) -> tuple[dict[str, TrainedArtifact], str | None]:
    try:
        return load_all_trained(_config(path)), None
    except Exception as exc:  # битый или несовместимый артефакт не должен ронять приложение
        return {}, f"{type(exc).__name__}: {exc}"


def _load_artifacts() -> tuple[dict[str, TrainedArtifact], str | None]:
    return _artifacts(selected_config_path())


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


def get_ranking(model_name: str) -> pd.DataFrame:
    """Рейтинг всех абонентов: score, категория, приоритет и поля для таблиц."""
    return _ranking(selected_config_path(), model_name)


@st.cache_data(show_spinner="Ранжирование абонентов…")
def _ranking(config_path: str, model_name: str) -> pd.DataFrame:
    active = get_active_model(model_name)
    snapshot = get_snapshot()
    cfg = get_config().ranking
    prepared = get_prepared()
    stopped = stopped_mask(prepared.wide, cfg.stopped_months)
    new_zero = new_zero_mask(prepared.wide)
    ranked = rank_subscribers(active.model.score(snapshot), cfg, stopped, new_zero)
    ranked = annotate(ranked, prepared.wide, snapshot, cfg)
    attrs = prepared.attributes
    ranked[S.REGION] = attrs[S.REGION].reindex(ranked.index)
    ranked[S.SUBSCRIBER_TYPE] = attrs[S.SUBSCRIBER_TYPE].reindex(ranked.index)
    ranked["consumption_change"] = snapshot["dev_seasonal_mean"].reindex(ranked.index)
    ranked["mean_12m"] = snapshot["mean_12m"].reindex(ranked.index)
    return ranked


def get_visit_list(ranking: pd.DataFrame, k: int) -> pd.DataFrame:
    """Список на выезд из K абонентов по рейтингу (можно отфильтрованному): по м³ и случайные.

    Случайные выбираются воспроизводимо для месяца данных; проверенных за последние
    ``recheck_months`` месяцев среди них нет (docs/business_case.md, Т2).
    """
    cfg, prepared = get_config(), get_prepared()
    as_of = prepared.wide.columns[-1]
    exclude = recently_inspected(get_dataset().inspections, as_of, cfg.ranking.recheck_months)
    rng = visit_rng(cfg.seed, as_of)
    return visit_list(ranking, k, cfg.ranking.random_share, rng, exclude)


# --- элементы интерфейса ---


def _source_title(path: str) -> str:
    return _config(path).data.title or Path(path).stem


def render_sidebar() -> None:
    config, dataset = get_config(), get_dataset()
    with st.sidebar:
        st.markdown("### Параметры")
        sources = config_options()
        if len(sources) > 1:
            if st.session_state.get(DATA_KEY) not in sources:
                st.session_state[DATA_KEY] = sources[0]
            st.selectbox(
                "Данные",
                sources,
                key=DATA_KEY,
                format_func=_source_title,
                help="Реальные данные доступны только при запуске на своём компьютере.",
            )
        options = model_options()
        if st.session_state.get(MODEL_KEY) not in options:
            st.session_state[MODEL_KEY] = options[0]
        st.selectbox("Модель", options, key=MODEL_KEY, format_func=display_name)
        n = dataset.n_subscribers
        max_k = max(10, min(1000, n))
        if K_KEY not in st.session_state:
            st.session_state[K_KEY] = min(config.ranking.k, max_k)
        # после смены источника прежний K может не влезать в новый диапазон
        st.session_state[K_KEY] = int(min(max(st.session_state[K_KEY], 10), max_k))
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
    if get_config().data.confidential:
        st.info(
            "**Реальные данные (обезличены).** Только для работы на своём компьютере: "
            "не публикуйте скриншоты и выгрузки и не вставляйте их в чаты с ИИ.",
            icon="🔒",
        )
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
