"""Страница 3. Карточка абонента: история, отклонения, факторы риска."""

import pandas as pd
import streamlit as st

from src.data import schema as S
from src.features.engineering import feature_descriptions
from src.ui import state
from src.visualization import charts

PAGE_TITLE = "Карточка абонента"
PAGE_ICON = ":material/person_search:"

st.title(PAGE_TITLE)

active = state.get_active_model()
ranking = state.get_ranking(active.name)
prepared = state.get_prepared()
snapshot = state.get_snapshot()
dataset = state.get_dataset()

ids = ranking.index.tolist()
default = st.query_params.get("subscriber")
sid = st.selectbox(
    "Абонент (по убыванию риска)",
    ids,
    index=ids.index(default) if default in ids else 0,
    format_func=lambda s: (
        f"{s} · приоритет {ranking.at[s, S.PRIORITY]} · {ranking.at[s, S.RISK_CATEGORY]}"
    ),
)
row = ranking.loc[sid]

cols = st.columns(4)
cols[0].metric("Risk Score", f"{row[S.RISK_SCORE]:.3f}")
cols[1].metric("Приоритет проверки", int(row[S.PRIORITY]))
cols[2].metric("Категория риска", row[S.RISK_CATEGORY])
cols[3].metric("Регион · тип", f"{row[S.REGION]} · {row[S.SUBSCRIBER_TYPE]}")

if S.SHORTFALL_M3 in row:
    months = state.get_config().ranking.shortfall_months
    shortfall = row[S.SHORTFALL_M3]
    value = "—" if pd.isna(shortfall) else f"{shortfall:,.0f} м³".replace(",", " ")
    c1, c2 = st.columns([1, 3])
    c1.metric(
        f"Недоучёт за {months} мес.",
        value,
        help="Ожидаемое потребление (те же месяцы прошлых лет) минус фактическое. Ориентир.",
    )
    c2.markdown(f"**Причина риска:** {row[S.RISK_REASON]}")

attrs = prepared.attributes
peers = attrs.index[
    (attrs[S.REGION] == row[S.REGION]) & (attrs[S.SUBSCRIBER_TYPE] == row[S.SUBSCRIBER_TYPE])
]
history = prepared.wide.loc[sid]
peer_median = prepared.wide.loc[peers].median()

st.subheader("История потребления")
state.show_chart(
    charts.subscriber_history(history, peer_median),
    pd.DataFrame({"Абонент, м³": history, "Медиана похожих, м³": peer_median})
    .rename_axis("Месяц")
    .round(1),
    key="history",
)

st.subheader("Отклонение от того же месяца прошлого года")
yoy = (history / history.shift(12) - 1).dropna()
if yoy.empty:
    st.info("Для сравнения с прошлым годом нужно больше 12 месяцев истории.")
else:
    state.show_chart(
        charts.yoy_deviation_bar(yoy),
        (yoy * 100).round(1).rename("Изменение, %").rename_axis("Месяц").to_frame(),
        key="yoy",
    )

st.subheader("Факторы риска")
features = snapshot.loc[[sid]]
explanation = active.model.explain(features)
if explanation is None:
    st.info(
        f"{active.title} не даёт объяснений для отдельного абонента, а придумывать их мы не будем. "
        "Ниже показаны значения признаков абонента рядом с медианой похожих абонентов."
    )
else:
    contrib = explanation.loc[sid]
    if active.model.explanation_kind == "shap":
        st.caption(
            "SHAP-значения XGBoost: вклад признака в score (лог-шансы). Вправо — повышает риск."
        )
        axis_title = "SHAP-вклад"
    else:
        st.caption("Вклад каждого правила baseline в Risk Score (сумма вкладов = score).")
        axis_title = "Вклад в Risk Score"
    state.show_chart(
        charts.contributions_bar(contrib, axis_title),
        contrib.rename("Вклад").rename_axis("Фактор").to_frame().round(4),
        key="contrib",
    )

descriptions = feature_descriptions()
peer_values = snapshot.loc[snapshot.index.isin(peers)].median()
feature_table = pd.DataFrame(
    {
        "Признак": features.columns,
        "Описание": [descriptions.get(c, "") for c in features.columns],
        "Абонент": features.iloc[0].to_numpy(),
        "Медиана похожих": peer_values.reindex(features.columns).to_numpy(),
    }
)
with st.expander("Все признаки абонента", expanded=explanation is None):
    st.dataframe(feature_table.round(3), hide_index=True, width="stretch")

if dataset.inspections is not None:
    insp = dataset.inspections[dataset.inspections[S.SUBSCRIBER_ID] == sid]
    st.subheader("История проверок")
    if insp.empty:
        st.caption("Абонент не проверялся.")
    else:
        st.dataframe(
            insp.assign(
                Результат=insp[S.VIOLATION_LABEL].map({1: "нарушение", 0: "без нарушений"}),
                Дата=insp[S.INSPECTION_DATE].dt.date,
            )[["Дата", "Результат"]],
            hide_index=True,
        )
