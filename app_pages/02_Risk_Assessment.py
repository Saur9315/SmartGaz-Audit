"""Страница 2. Оценка риска: TOP-K абонентов для контролёров."""

import streamlit as st

from src.data import schema as S
from src.ui import state

PAGE_TITLE = "Оценка риска"
PAGE_ICON = ":material/format_list_numbered:"

st.title(PAGE_TITLE)

k = state.budget_k()
active = state.get_active_model()
ranking = state.get_ranking(active.name)
dataset = state.get_dataset()
# Абоненты без потребления идут отдельным списком внизу страницы, в рейтинг хищений не входят.
is_stopped = ranking[S.RISK_CATEGORY] == S.STOPPED_CATEGORY
stopped, ranking = ranking[is_stopped], ranking[~is_stopped]

st.caption(
    f"Модель: **{active.title}**. Абоненты отсортированы по Risk Score; приоритет 1 — проверить первым. "
    "Бюджет K меняется в боковой панели."
)

f1, f2, f3 = st.columns(3)
regions = f1.multiselect("Регион", sorted(ranking[S.REGION].unique()), placeholder="Все регионы")
types = f2.multiselect(
    "Тип абонента", sorted(ranking[S.SUBSCRIBER_TYPE].unique()), placeholder="Все типы"
)
categories = f3.multiselect(
    "Категория риска", ["Высокий", "Средний", "Низкий"], placeholder="Все категории"
)

filtered = ranking
if regions:
    filtered = filtered[filtered[S.REGION].isin(regions)]
if types:
    filtered = filtered[filtered[S.SUBSCRIBER_TYPE].isin(types)]
if categories:
    filtered = filtered[filtered[S.RISK_CATEGORY].isin(categories)]
top = filtered.head(k).reset_index()

if dataset.inspections is not None:
    last = (
        dataset.inspections.sort_values(S.INSPECTION_DATE)
        .groupby(S.SUBSCRIBER_ID)
        .last()[[S.INSPECTION_DATE, S.VIOLATION_LABEL]]
    )
    top = top.join(last, on=S.SUBSCRIBER_ID)
    top["last_inspection"] = top[S.INSPECTION_DATE].dt.date
    top["last_result"] = top[S.VIOLATION_LABEL].map({1: "нарушение", 0: "без нарушений"})

columns = {
    S.PRIORITY: "Приоритет",
    S.SUBSCRIBER_ID: "Subscriber ID",
    S.REGION: "Регион",
    S.SUBSCRIBER_TYPE: "Тип",
    S.RISK_SCORE: "Risk Score",
    "consumption_change": "Изменение потребления",
    S.RISK_CATEGORY: "Категория риска",
    "last_inspection": "Последняя проверка",
    "last_result": "Результат",
}
table = top[[c for c in columns if c in top.columns]].rename(columns=columns)
table["Изменение потребления"] = table["Изменение потребления"] * 100

st.subheader(
    f"TOP-{len(table)} для проверки" + (" (с фильтрами)" if len(filtered) < len(ranking) else "")
)
st.dataframe(
    table,
    hide_index=True,
    width="stretch",
    height=min(38 * (len(table) + 1), 640),
    column_config={
        "Risk Score": st.column_config.ProgressColumn(format="%.3f", min_value=0.0, max_value=1.0),
        "Изменение потребления": st.column_config.NumberColumn(
            format="%+.0f%%",
            help="Последние 3 месяца против тех же месяцев прошлых лет",
        ),
    },
)
st.download_button(
    "Скачать список (CSV)",
    table.to_csv(index=False).encode("utf-8-sig"),
    file_name=f"smartgas_top{len(table)}_{active.name}.csv",
    mime="text/csv",
)
st.caption(
    "Risk Score — приоритет проверки, а не вероятность хищения. Падение потребления может "
    "иметь законные причины (отъезд, смена жильцов): итоговое решение принимает контролёр."
)

if regions:
    stopped = stopped[stopped[S.REGION].isin(regions)]
if types:
    stopped = stopped[stopped[S.SUBSCRIBER_TYPE].isin(types)]
if len(stopped):
    months = state.get_config().ranking.stopped_months
    st.subheader(f"{S.STOPPED_CATEGORY}: {len(stopped):,}".replace(",", " "))
    st.caption(
        f"Абоненты без потребления последние {months} мес. подряд (ноль или нет в ведомости). "
        "Обычно это закрытый объект или отключение, реже полный обход счётчика. В рейтинг "
        "хищений они не входят, чтобы не вытеснять умеренные занижения: проверьте статус договора."
    )
    stopped_table = (
        stopped.reset_index()[[S.SUBSCRIBER_ID, S.REGION, S.SUBSCRIBER_TYPE, "mean_12m"]]
        .rename(
            columns={
                S.SUBSCRIBER_ID: "Subscriber ID",
                S.REGION: "Регион",
                S.SUBSCRIBER_TYPE: "Тип",
                "mean_12m": "Среднее за 12 мес.",
            }
        )
        .sort_values("Среднее за 12 мес.", ascending=False)
    )
    with st.expander("Список абонентов без потребления"):
        st.dataframe(
            stopped_table,
            hide_index=True,
            width="stretch",
            column_config={"Среднее за 12 мес.": st.column_config.NumberColumn(format="%.1f")},
        )
        st.download_button(
            "Скачать список (CSV)",
            stopped_table.to_csv(index=False).encode("utf-8-sig"),
            file_name="smartgas_no_consumption.csv",
            mime="text/csv",
            key="download_stopped",
        )
