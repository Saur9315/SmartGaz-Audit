"""Страница 2. Оценка риска: список на выезд, рейтинг по риску и отдельные списки нулей."""

import pandas as pd
import streamlit as st

from src.data import schema as S
from src.ui import state

PAGE_TITLE = "Оценка риска"
PAGE_ICON = ":material/format_list_numbered:"
VIEW_VISITS = "Список на выезд"
VIEW_RISK = "Рейтинг по риску"

st.title(PAGE_TITLE)

k = state.budget_k()
active = state.get_active_model()
ranking = state.get_ranking(active.name)
dataset = state.get_dataset()
cfg = state.get_config().ranking
# Новые нули и абоненты без потребления идут отдельными списками внизу страницы,
# в рейтинг хищений и список на выезд не входят.
is_new_zero = ranking[S.RISK_CATEGORY] == S.NEW_ZERO_CATEGORY
is_stopped = ranking[S.RISK_CATEGORY] == S.STOPPED_CATEGORY
new_zero, stopped = ranking[is_new_zero], ranking[is_stopped]
ranking = ranking[~is_new_zero & ~is_stopped]

st.caption(
    f"Модель: **{active.title}**. Бюджет выездов K меняется в боковой панели. "
    "Список не доказывает нарушение: его подтверждает только проверка на месте."
)

f1, f2, f3 = st.columns(3)
regions = f1.multiselect("Регион", sorted(ranking[S.REGION].unique()), placeholder="Все регионы")
types = f2.multiselect(
    "Тип абонента", sorted(ranking[S.SUBSCRIBER_TYPE].unique()), placeholder="Все типы"
)
categories = f3.multiselect(
    "Категория риска", ["Высокий", "Средний", "Низкий"], placeholder="Все категории"
)


def apply_filters(df: pd.DataFrame, with_category: bool = True) -> pd.DataFrame:
    if regions:
        df = df[df[S.REGION].isin(regions)]
    if types:
        df = df[df[S.SUBSCRIBER_TYPE].isin(types)]
    if with_category and categories:
        df = df[df[S.RISK_CATEGORY].isin(categories)]
    return df


filtered = apply_filters(ranking)
is_filtered = len(filtered) < len(ranking)

view = st.radio(
    "Что показать",
    [VIEW_VISITS, VIEW_RISK],
    horizontal=True,
    key="risk_view",
    help=(
        "Список на выезд: абоненты с высоким риском по убыванию недоучтённого газа "
        "и случайные выезды. Рейтинг по риску: первые K по Risk Score."
    ),
)

if view == VIEW_VISITS:
    top = state.get_visit_list(filtered, k).reset_index()
    n_random = int((top[S.VISIT_TYPE] == S.VISIT_RANDOM).sum())
    st.subheader(
        f"Список на выезд: {len(top)} ({len(top) - n_random} по списку + {n_random} случайных)"
        + (" (с фильтрами)" if is_filtered else "")
    )
    total_m3 = top.loc[top[S.VISIT_TYPE] == S.VISIT_BY_LIST, S.SHORTFALL_M3].sum()
    m3 = f"{total_m3:,.0f}".replace(",", " ")
    price = cfg.gas_price_tenge_per_m3
    tenge = "" if price is None else f" ≈ {total_m3 * price:,.0f} тенге".replace(",", " ")
    st.caption(
        f"По списку: абоненты категории «Высокий» с наибольшей оценкой недоучтённого газа, "
        f"всего около {m3} м³{tenge} за {cfg.shortfall_months} мес. "
        f"Случайные: {cfg.random_share:.0%} выездов, их результаты считаются отдельно "
        "(контрольная группа для оценки модели)."
    )
else:
    top = filtered.head(k).reset_index()
    st.subheader(f"TOP-{len(top)} по риску" + (" (с фильтрами)" if is_filtered else ""))
    st.caption("Абоненты отсортированы по Risk Score; приоритет 1 — самый высокий риск.")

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
    S.VISIT_ORDER: "№",
    S.VISIT_TYPE: "Выезд",
    S.PRIORITY: "Приоритет",
    S.SUBSCRIBER_ID: "Subscriber ID",
    S.REGION: "Регион",
    S.SUBSCRIBER_TYPE: "Тип",
    S.SHORTFALL_M3: "Недоучёт, м³",
    S.SHORTFALL_TENGE: "Недоучёт, тенге",
    S.RISK_REASON: "Причина",
    S.RISK_SCORE: "Risk Score",
    "consumption_change": "Изменение потребления",
    S.RISK_CATEGORY: "Категория риска",
    "last_inspection": "Последняя проверка",
    "last_result": "Результат",
}
if cfg.gas_price_tenge_per_m3 is None:  # тариф не задан в конфиге: суммы в тенге не показываем
    columns.pop(S.SHORTFALL_TENGE)
table = top[[c for c in columns if c in top.columns]].rename(columns=columns)
table["Изменение потребления"] = table["Изменение потребления"] * 100

st.dataframe(
    table,
    hide_index=True,
    width="stretch",
    height=min(38 * (len(table) + 1), 640),
    column_config={
        "Risk Score": st.column_config.ProgressColumn(format="%.3f", min_value=0.0, max_value=1.0),
        "Недоучёт, м³": st.column_config.NumberColumn(
            format="%.0f",
            help=(
                f"Оценка за последние {cfg.shortfall_months} мес.: ожидаемое потребление "
                "(те же месяцы прошлых лет) минус фактическое. Ориентир, а не доказанный объём."
            ),
        ),
        "Недоучёт, тенге": st.column_config.NumberColumn(
            format="%.0f",
            help=f"Недоучёт, м³ × {cfg.gas_price_tenge_per_m3} тенге за м³ (предположение)",
        ),
        "Изменение потребления": st.column_config.NumberColumn(
            format="%+.0f%%",
            help="Последние 3 месяца против тех же месяцев прошлых лет",
        ),
    },
)
prefix = "visits" if view == VIEW_VISITS else "top"
st.download_button(
    "Скачать список (CSV)",
    table.to_csv(index=False).encode("utf-8-sig"),
    file_name=f"smartgas_{prefix}{len(table)}_{active.name}.csv",
    mime="text/csv",
)
st.caption(
    "Risk Score — приоритет проверки, а не вероятность хищения. Падение потребления может "
    "иметь законные причины (тёплая зима, отъезд, закрытие объекта): решение принимает контролёр."
)


def side_list(df: pd.DataFrame, title: str, caption: str, file_name: str, key: str) -> None:
    """Отдельный список абонентов вне рейтинга: заголовок, пояснение, таблица и CSV."""
    df = apply_filters(df, with_category=False)
    if df.empty:
        return
    st.subheader(f"{title}: {len(df):,}".replace(",", " "))
    st.caption(caption)
    side = (
        df.reset_index()[[S.SUBSCRIBER_ID, S.REGION, S.SUBSCRIBER_TYPE, "mean_12m"]]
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
    with st.expander(f"Список: {title.lower()}"):
        st.dataframe(
            side,
            hide_index=True,
            width="stretch",
            column_config={"Среднее за 12 мес.": st.column_config.NumberColumn(format="%.1f")},
        )
        st.download_button(
            "Скачать список (CSV)",
            side.to_csv(index=False).encode("utf-8-sig"),
            file_name=file_name,
            mime="text/csv",
            key=key,
        )


side_list(
    new_zero,
    S.NEW_ZERO_CATEGORY,
    "В последнем месяце записан ноль, а месяцем раньше расход был. Отправьте контролёра: "
    "нужны фото счётчика и причина нуля. Через месяц сравните расход с ожидаемым за два месяца.",
    "smartgas_new_zero.csv",
    "download_new_zero",
)
side_list(
    stopped,
    S.STOPPED_CATEGORY,
    f"Абоненты без потребления последние {cfg.stopped_months} мес. подряд (ноль или нет в "
    "ведомости). Обычно это закрытый объект или отключение, реже полный обход счётчика. "
    "Давние нули разбираются один раз отдельно: проверьте статус договора.",
    "smartgas_no_consumption.csv",
    "download_stopped",
)
