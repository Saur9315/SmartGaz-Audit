"""Страница 4. Качество моделей: сравнение на отложенной выборке.

Владелец: специалист по оценке и интерпретации моделей.
Все значения здесь вычислены scripts/train.py и прочитаны из metadata.json.
"""

import pandas as pd
import streamlit as st
from sklearn.metrics import precision_recall_curve

from src.data import schema as S
from src.evaluation.metrics import confusion_at_k, metrics_table
from src.ui import state
from src.visualization import charts

PAGE_TITLE = "Качество моделей"
PAGE_ICON = ":material/insights:"

st.title(PAGE_TITLE)

artifacts = state.get_artifacts()
evaluated = {name: a for name, a in artifacts.items() if a.metrics}
if not evaluated:
    st.info(
        "Метрик нет: модели не обучены или в данных нет результатов проверок. "
        "Запустите `python scripts/train.py --model all`. Придуманных значений здесь не показываем."
    )
    st.stop()

first = next(iter(evaluated.values()))
md, m = first.metadata, first.metrics
training = md["training"]
is_demo = md["dataset"]["is_demo"]
split_text = (
    f"по времени: проверки с {training['split_date']} — test"
    if training["strategy"] == "time"
    else "по абонентам (у проверок нет дат)"
)
st.markdown(
    f"Метрики **реально вычислены** на отложенной выборке: {m['n']} проверок, из них "
    f"{m['n_positive']} нарушений (доля {m['base_rate']:.1%}). Разбиение {split_text}."
)
if is_demo:
    st.warning(
        "Модели обучены и оценены на **DEMO DATA** (синтетика). Метрики показывают, что пайплайн "
        "работает, но ничего не говорят о качестве на реальных абонентах.",
        icon="🧪",
    )

names = {a.model.display_name: n for n, a in evaluated.items()}
table = metrics_table({a.model.display_name: a.metrics for a in evaluated.values()})
k_values = list(evaluated[next(iter(evaluated))].metrics["at_k"])

st.subheader("Сравнение моделей")
k_sel = st.segmented_control("K для метрик @K", k_values, default=k_values[len(k_values) // 2])
k_sel = k_sel or k_values[0]
cols = ["PR-AUC", f"Precision@{k_sel}", f"Recall@{k_sel}"]
state.show_chart(charts.metric_comparison(table[cols], names), table.T.round(3), key="compare")
st.caption(
    f"Lift@{k_sel}: во сколько раз Precision@{k_sel} выше доли нарушений при случайном выборе. "
    "Тестовая выборка небольшая, поэтому различия в несколько сотых между моделями могут быть шумом."
)

left, right = st.columns(2)
with left:
    st.subheader("Precision–Recall")
    curves, rows = {}, []
    for disp, n in names.items():
        preds = evaluated[n].test_predictions
        if preds is None or preds.empty:
            continue
        precision, recall, _ = precision_recall_curve(preds[S.VIOLATION_LABEL], preds[S.RISK_SCORE])
        curves[disp] = (recall, precision)
        rows.append(pd.DataFrame({"model": disp, "recall": recall, "precision": precision}))
    if curves:
        state.show_chart(
            charts.pr_curves(curves, m["base_rate"], names),
            pd.concat(rows).round(3),
            key="pr",
        )
with right:
    selected = st.selectbox("Модель для матрицы ошибок и важности признаков", list(names))
    art = evaluated[names[selected]]
    st.subheader(f"Матрица ошибок при K = {k_sel}")
    preds = art.test_predictions
    if preds is not None and not preds.empty:
        cm = confusion_at_k(preds[S.VIOLATION_LABEL], preds[S.RISK_SCORE], int(k_sel))
        st.plotly_chart(charts.confusion_heatmap(cm, int(k_sel)), theme=None, width="stretch")
        st.caption(
            f"«Проверить» = попасть в TOP-{k_sel} по score среди {len(preds)} проверок test."
        )

st.subheader(f"Важность признаков: {selected}")
importance = art.model.feature_importance()
if importance is None:
    st.info(f"{selected} не даёт встроенной важности признаков.")
else:
    title = "Доля total gain" if art.model.name == "xgboost" else "Вес правила"
    state.show_chart(
        charts.importance_bar(importance, title), importance.round(4).to_frame(), key="imp"
    )

with st.expander("Метаданные обучения (metadata.json)"):
    st.json({k: v for k, v in art.metadata.items() if k != "reference"}, expanded=False)
