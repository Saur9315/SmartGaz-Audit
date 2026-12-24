"""Страница 5. Мониторинг: дрейф данных и прогнозов, качество данных, качество модели во времени.

Владелец: специалист по мониторингу (логика в src/monitoring/).
"""

import pandas as pd
import streamlit as st

from src.monitoring.drift import SCORE_KEY, bin_proportions, drift_report, retraining_recommendation
from src.monitoring.performance import performance_over_time
from src.ui import state
from src.visualization import charts

PAGE_TITLE = "Мониторинг"
PAGE_ICON = ":material/monitor_heart:"

st.title(PAGE_TITLE)

active = state.get_active_model()
dataset = state.get_dataset()
prepared = state.get_prepared()

if active.demo_mode or not active.artifact.metadata.get("reference"):
    st.info(
        "Мониторинг сравнивает текущие данные с эталоном, сохранённым при обучении модели. "
        "Обученной модели нет, поэтому сравнивать не с чем."
    )
    st.stop()

metadata = active.artifact.metadata
profile = metadata["reference"]
snapshot = state.get_snapshot()
features = snapshot[active.model.feature_names_]
scores = active.model.score(snapshot)
report = drift_report(profile, features, scores)
retrain, message = retraining_recommendation(report)

ref_as_of = (metadata.get("reference_as_of") or metadata["dataset"]["period_end"])[:10]
cols = st.columns(4)
cols[0].metric("Эталон: срез на", ref_as_of)
cols[1].metric("Текущие данные: по", prepared.last_period.strftime("%Y-%m"))
feature_rows = report[report["feature"] != "Risk Score"]
cols[2].metric(
    "Признаков со значимым дрейфом",
    f"{int((feature_rows['status'] == 'значимый дрейф').sum())} из {len(feature_rows)}",
)
score_psi = report.loc[report["feature"] == "Risk Score", "psi"]
cols[3].metric("PSI Risk Score", f"{score_psi.iloc[0]:.3f}" if len(score_psi) else "—")

if retrain:
    st.warning(message, icon="⚠️")
else:
    st.success(message, icon="✅")

st.subheader("Дрейф признаков и прогнозов (PSI)")
st.caption(
    "PSI < 0.1 — стабильно, 0.1–0.25 — умеренный дрейф, > 0.25 — значимый. Абсолютные признаки "
    "(mean_3m и т.п.) сезонны: срезы в разные месяцы различаются и без настоящего дрейфа."
)
state.show_chart(
    charts.psi_bar(report),
    report.rename(columns={"feature": "Признак", "psi": "PSI", "status": "Статус"}).round(3),
    key="psi",
)

st.subheader("Распределение Risk Score: эталон и текущие данные")
ref_scores = profile["features"].get(SCORE_KEY)
if ref_scores:
    edges = pd.Series(ref_scores["edges"], dtype=float).to_numpy()
    current_props = bin_proportions(scores.to_numpy(dtype=float), edges)
    dist = pd.DataFrame({"Эталон, %": ref_scores["proportions"], "Текущие, %": current_props}) * 100
    state.show_chart(
        charts.distribution_compare(ref_scores["edges"], ref_scores["proportions"], current_props),
        dist.round(1),
        key="dist",
    )

st.subheader("Фактическое качество во времени")
perf = performance_over_time(active.artifact.test_predictions)
if perf.empty:
    st.info("Нет проверок с датами в отложенной выборке: динамику качества построить нельзя.")
else:
    st.caption(
        "По проверкам отложенной выборки, поквартально: доля нарушений среди 20% проверок "
        "с наибольшим score против средней доли нарушений."
    )
    state.show_chart(charts.performance_lines(perf), perf.set_index("period").round(3), key="perf")

st.subheader("Качество данных")
for report_ in (dataset.readings_report, dataset.inspections_report):
    if report_ is None:
        continue
    st.markdown(
        f"**{report_.table}**: {report_.n_rows_in} строк на входе → {report_.n_rows_out} после очистки"
    )
    if report_.issues:
        st.dataframe(report_.to_frame(), hide_index=True, width="stretch")
missing = pd.Series(dataset.readings_report.stats.get("missing_share", {}), name="Доля пропусков")
st.dataframe(missing.rename_axis("Колонка").to_frame(), width="stretch")

with st.expander("Что дальше (TODO для специалиста по мониторингу)"):
    st.markdown(
        "- Журнал выданных списков TOP-K и результатов проверок по ним → Precision@K по реальным спискам.\n"
        "- Мониторинг на сезонно-сопоставимых срезах (тот же месяц прошлого года).\n"
        "- Алерты при значимом дрейфе (например, issue в GitHub из GitHub Actions).\n"
        "- Регламент переобучения: когда и на каких данных."
    )
