"""Главная страница: о проекте, состояние данных и моделей, словарь данных."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.data import schema as S
from src.models.predictor import MODEL_REGISTRY
from src.ui import state


def _fmt(value: float | None) -> str:
    return "—" if value is None or value != value else f"{value:.3f}"


def render() -> None:
    config, dataset = state.get_config(), state.get_dataset()
    artifacts = state.get_artifacts()

    st.title("SmartGas Audit")
    st.markdown(
        "ML-приоритизация проверок абонентов газоснабжения. Контролёров мало, и проверить "
        "всех абонентов невозможно. Система ранжирует абонентов по риску, чтобы в "
        "ограниченный список из **K проверок** попало как можно больше подтверждённых нарушений "
        "(главная метрика: **Precision@K**)."
    )
    st.caption(
        "Аномальное потребление ≠ хищение. Risk Score означает приоритет проверки, а не "
        "доказательство нарушения; решение принимает человек по результатам выезда."
    )

    cols = st.columns(4)
    cols[0].metric("Абонентов", f"{dataset.n_subscribers:,}".replace(",", " "))
    if dataset.inspections_report is not None:
        insp = dataset.inspections_report.stats
        cols[1].metric("Проверок в истории", insp["n_inspections"])
        cols[2].metric("Подтверждённых нарушений", insp["n_violations"])
    else:
        cols[1].metric("Проверок в истории", "нет данных")
    cols[3].metric("Обученных моделей", f"{len(artifacts)} из {len(MODEL_REGISTRY)}")

    st.subheader("Три подхода")
    st.markdown(
        "- **Baseline (правила):** падение потребления, отклонение от истории, нетипичная "
        "сезонность. Работает без обучения.\n"
        "- **Isolation Forest:** поиск аномалий без меток. Подходит, когда результатов "
        "проверок ещё нет.\n"
        "- **XGBoost:** обучение на результатах прошлых проверок, P(нарушение | признаки). "
        "Обучается только при наличии меток; объясняется через SHAP."
    )

    st.subheader("Обученные модели")
    if artifacts:
        rows = []
        k_main = str(config.evaluation.k_values[len(config.evaluation.k_values) // 2])
        for art in artifacts.values():
            md, m = art.metadata, art.metrics
            rows.append(
                {
                    "Модель": md["display_name"],
                    "Обучена (UTC)": md["trained_at"].replace("T", " ")[:16],
                    "Данные": md["dataset"]["name"],
                    "Отпечаток данных": md["dataset"]["fingerprint"],
                    "PR-AUC (test)": _fmt(m.get("pr_auc")),
                    f"Precision@{k_main} (test)": _fmt(
                        m.get("at_k", {}).get(k_main, {}).get("precision")
                    ),
                }
            )
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        current = dataset.fingerprint()
        stale = [
            a.metadata["display_name"]
            for a in artifacts.values()
            if a.metadata["dataset"]["fingerprint"] != current
        ]
        if stale:
            st.warning(
                f"Модели {', '.join(stale)} обучены на другой версии данных (отпечаток не совпадает). "
                "Переобучите: `python scripts/train.py --model all`."
            )
    else:
        st.info("Обученных моделей нет: приложение работает в DEMO MODE на правилах baseline.")

    st.subheader("Как пользоваться")
    st.markdown(
        "1. Слева выберите модель и бюджет проверок **K**.\n"
        "2. **Обзор**: общая картина риска.\n"
        "3. **Оценка риска**: список TOP-K абонентов для контролёров (можно выгрузить в CSV).\n"
        "4. **Карточка абонента**: история потребления и факторы риска.\n"
        "5. **Качество моделей**: сравнение подходов на отложенной выборке.\n"
        "6. **Мониторинг**: дрейф данных и прогнозов, качество данных."
    )

    with st.expander("Качество загруженных данных"):
        for report in (dataset.readings_report, dataset.inspections_report):
            if report is None:
                continue
            st.markdown(
                f"**{report.table}**: {report.n_rows_in} строк на входе → {report.n_rows_out} после очистки"
            )
            if report.issues:
                st.dataframe(report.to_frame(), hide_index=True, width="stretch")

    with st.expander("Словарь данных (каноническая схема)"):
        st.dataframe(
            pd.DataFrame(
                {"Поле": list(S.DATA_DICTIONARY), "Описание": list(S.DATA_DICTIONARY.values())}
            ),
            hide_index=True,
            width="stretch",
        )
