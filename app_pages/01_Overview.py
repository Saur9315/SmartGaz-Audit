"""Страница 1. Обзор: общая картина риска по всем абонентам."""

import pandas as pd
import streamlit as st

from src.data import schema as S
from src.ui import state
from src.visualization import charts

PAGE_TITLE = "Обзор"
PAGE_ICON = ":material/dashboard:"

st.title(PAGE_TITLE)

k = state.budget_k()
active = state.get_active_model()
ranking = state.get_ranking(active.name)
dataset = state.get_dataset()
k = min(k, len(ranking))
st.caption(f"Модель: **{active.title}** · бюджет проверок K = {k}")

counts = ranking[S.RISK_CATEGORY].value_counts()
cols = st.columns(4)
cols[0].metric("Всего абонентов", f"{len(ranking):,}".replace(",", " "))
cols[1].metric("С высоким риском", int(counts.get("Высокий", 0)))
cols[2].metric("Рекомендовано проверить", k)
if dataset.inspections is not None:
    cols[3].metric(
        "Нарушений подтверждено ранее", int(dataset.inspections[S.VIOLATION_LABEL].sum())
    )

left, right = st.columns(2)
with left:
    st.subheader("Уровни риска")
    state.show_chart(
        charts.risk_category_bar(counts),
        counts.rename_axis("Категория").rename("Абонентов").to_frame(),
        key="risk_levels",
    )
with right:
    st.subheader("Распределение Risk Score")
    threshold = float(ranking[S.RISK_SCORE].iloc[k - 1])
    hist = pd.cut(ranking[S.RISK_SCORE], bins=[i / 20 for i in range(21)], include_lowest=True)
    state.show_chart(
        charts.score_histogram(ranking[S.RISK_SCORE], threshold, k),
        hist.value_counts().sort_index().rename_axis("Интервал").rename("Абонентов").to_frame(),
        key="score_hist",
    )

st.subheader("Динамика потребления")
st.caption(
    "Среднее потребление на абонента; индекс = 100 в среднем за первые 12 месяцев. "
    "Сравнение рекомендованных к проверке (TOP-K) с остальными показывает, чем выделяется список."
)
wide = state.get_prepared().wide
top_ids = ranking.index[:k]
groups = {
    f"Рекомендованы к проверке (TOP-{k})": wide.loc[wide.index.isin(top_ids)],
    "Остальные абоненты": wide.loc[~wide.index.isin(top_ids)],
}
trend = pd.DataFrame({name: g.mean(axis=0) for name, g in groups.items()})
trend = trend / trend.iloc[:12].mean() * 100
trend.index.name = "Месяц"
state.show_chart(charts.indexed_trend(trend), trend.round(1), key="trend")

left, right = st.columns(2)
top = ranking.head(k)
with left:
    st.subheader(f"TOP-{k} по регионам")
    by_region = top[S.REGION].value_counts()
    state.show_chart(
        charts.count_bar(by_region), by_region.rename("Абонентов").to_frame(), key="by_region"
    )
with right:
    st.subheader(f"TOP-{k} по типам абонентов")
    by_type = top[S.SUBSCRIBER_TYPE].value_counts()
    state.show_chart(
        charts.count_bar(by_type), by_type.rename("Абонентов").to_frame(), key="by_type"
    )
