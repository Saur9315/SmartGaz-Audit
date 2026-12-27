"""Страница 4. Качество моделей: результаты проверок и синтетических экспериментов.

Владелец: специалист по оценке и интерпретации моделей.
Метрики берутся из артефактов. Текущие рейтинги вычисляются по исходным показаниям.
"""

from itertools import combinations

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import precision_recall_curve

from src.config import PROJECT_ROOT
from src.data import schema as S
from src.evaluation.diagnostics import (
    bootstrap_intervals,
    monthly_metrics,
    peer_deviations,
    ranked_checks,
)
from src.evaluation.injection import PATTERN_TITLES
from src.evaluation.metrics import confusion_at_k, metrics_table
from src.features.engineering import build_features_asof
from src.models.artifacts import TrainedArtifact
from src.ui import state
from src.visualization import charts

PAGE_TITLE = "Качество моделей"
PAGE_ICON = ":material/insights:"


def show_precision_curve(table: pd.DataFrame, names: dict[str, str]) -> None:
    """Показать Precision для сохранённых бюджетов, без экстраполяции."""
    precision = table.filter(regex=r"^Precision@\d+$").T
    if precision.empty:
        return
    precision.index = precision.index.str.removeprefix("Precision@").astype(int)
    precision = precision.sort_index().rename_axis("K")
    with st.expander("Как меняется Precision@K с бюджетом проверок"):
        colors = [charts.MODEL_COLORS.get(names[name], charts.SERIES[3]) for name in precision]
        st.line_chart(precision, color=colors, x_label="Размер списка K", y_label="Precision@K")
        st.dataframe(precision, width="stretch")
        st.caption(
            "Точки соответствуют рассчитанным бюджетам. Для выбора K нужны также стоимость выезда и ожидаемый объём недоучёта."
        )


def show_rankings(models: dict[str, TrainedArtifact]) -> None:
    """Сравнить списки до искусственного изменения показаний."""
    if len(models) < 2:
        return
    scores = {}
    for name, artifact in models.items():
        ranking = state.get_ranking(name)
        active = ranking[S.RISK_CATEGORY] != S.STOPPED_CATEGORY
        scores[artifact.model.display_name] = ranking.loc[active, S.RISK_SCORE]
    k = min(state.budget_k(), min(map(len, scores.values())))
    st.subheader("Сравнение на исходных показаниях")
    if not k:
        st.info("Нет активных абонентов для сравнения.")
        return
    for left, right in combinations(scores, 2):
        common = scores[left].index[:k].intersection(scores[right].index[:k])
        st.markdown(
            f"**{left} и {right}** · В TOP-{k} совпадают **{len(common)} из {k}** абонентов ({len(common) / k:.1%})."
        )
    st.caption(
        "Размер списка задаётся в боковой панели. Абоненты из списка «Нет потребления» исключены. Совпадение показывает согласие моделей, а не точность."
    )
    edges = np.linspace(0, 1, 21)
    counts = pd.DataFrame(
        {name: np.histogram(values, bins=edges)[0] for name, values in scores.items()},
        index=pd.Index((edges[1:] + edges[:-1]) / 2, name="Середина интервала"),
    )
    colors = [charts.MODEL_COLORS.get(name, charts.SERIES[3]) for name in models]
    st.bar_chart(
        counts, color=colors, stack=False, x_label="Risk Score · шаг 0,05", y_label="Абонентов"
    )
    with st.expander("Число абонентов по интервалам Risk Score"):
        st.dataframe(counts, width="stretch")
    st.caption(
        "У Baseline балл равен сумме вкладов правил, у Isolation Forest — перцентилю аномальности. Одинаковые баллы могут иметь разный смысл."
    )


def show_deviations(artifact: TrainedArtifact) -> None:
    """Сравнить признаки выбранного места в рейтинге с группой того же региона и типа."""
    ranking = state.get_ranking(artifact.model.name)
    active = ranking.loc[ranking[S.RISK_CATEGORY] != S.STOPPED_CATEGORY]
    if active.empty:
        return
    st.markdown("**Отклонения признаков**")
    rank = st.number_input(
        "Место в текущем рейтинге Isolation Forest",
        min_value=1,
        max_value=len(active),
        value=None,
        step=1,
        key="deviation_rank",
        placeholder="Введите номер позиции",
    )
    if rank is None:
        return
    subscriber = active.index[rank - 1]
    attrs = state.get_prepared().attributes
    group = attrs[[S.REGION, S.SUBSCRIBER_TYPE]]
    peers = group.eq(group.loc[subscriber]).all(axis=1) & (group.index != subscriber)
    snapshot = state.get_snapshot()
    deviations = peer_deviations(
        snapshot.loc[subscriber, artifact.model.feature_names_], snapshot.loc[peers]
    )
    if deviations.empty:
        st.info("Для этой позиции недостаточно данных о похожих абонентах.")
        return
    st.caption(
        "Сверху признаки, наиболее удалённые от 50-го перцентиля среди других абонентов "
        "того же региона и типа. Вклад этих признаков в балл Isolation Forest неизвестен."
    )
    titles = artifact.metadata.get("feature_descriptions", {})
    st.dataframe(deviations.rename(index=titles).rename_axis("Признак").round(3), width="stretch")


def show_injected(models: dict[str, TrainedArtifact]) -> None:
    """Сравнить модели на синтетических внедрениях из сохранённых метаданных."""
    names = {a.model.display_name: name for name, a in models.items()}
    results = {a.model.display_name: a.injected for a in models.values()}
    first = next(iter(results.values()))
    st.warning(
        "**Синтетические аномалии, не реальные хищения.** Метрика показывает, насколько модель "
        "чувствительна к шаблонам хищения, а не долю нарушителей в списке."
    )
    st.markdown(
        (
            f"Шаблоны внедрены у **{first['n_positive']:,} из {first['n']:,}** абонентов · "
            f"окно **{first['months']} мес.** с **{first['start']}**"
        ).replace(",", " ")
    )
    st.caption(
        f"Для эксперимента выбрали {first['share']:.1%} подходящих абонентов. "
        "Precision@K — доля внедрённых случаев в списке. Recall@K — доля всех внедрённых случаев, попавших в список."
    )
    if first["n_stopped"]:
        count = f"{first['n_stopped']:,}".replace(",", " ")
        st.caption(
            f"В эксперименте {count} абонентов без потребления исключены из списка проверок. Для расчёта Lift используется вся база."
        )

    table = metrics_table(results)
    ks = [k for k in first["at_k"] if all(k in m["at_k"] for m in results.values())]
    if ks:
        default = str(first["recall_by_pattern_k"])
        if default not in ks:
            default = ks[0]
        k = (
            st.segmented_control("K для эксперимента", ks, default=default, key="injected_k")
            or default
        )
        columns = [f"Precision@{k}", f"Recall@{k}", f"Lift@{k}", "PR-AUC", "ROC-AUC"]
        comparison = table[columns].round(3).rename_axis("Модель")
        comparison.insert(
            0,
            "Найдено",
            [
                round(result["at_k"][k]["recall"] * result["n_positive"])
                for result in results.values()
            ],
        )
        st.dataframe(comparison, width="stretch")
        st.caption(
            f"Lift@{k} показывает, во сколько раз чаще внедрённые случаи встречаются "
            f"в TOP-{k}, чем во всём рейтинге ({first['base_rate']:.2%})."
        )

        state.show_chart(
            charts.metric_comparison(table[columns[:2]], names), key="compare_injected"
        )
    show_precision_curve(table, names)

    st.markdown("**Доля найденных аномалий по сценариям**")
    rows = []
    for name, result in results.items():
        row = {"Модель": name, "TOP-K": result["recall_by_pattern_k"]}
        for pattern, title in PATTERN_TITLES.items():
            recall = result["recall_by_pattern"].get(pattern)
            row[title] = "—" if recall is None else f"{recall:.1%}"
        rows.append(row)
    st.table(pd.DataFrame(rows).set_index("Модель"))
    st.caption(
        "Для сценариев используется размер списка, сохранённый при обучении. "
        "Прочерк означает, что сценарий отсутствовал в эксперименте."
    )


cached_intervals = st.cache_data(show_spinner=False)(bootstrap_intervals)


def show_diagnostics(art: TrainedArtifact, preds: pd.DataFrame, k: int) -> None:
    """Объяснить рекомендации без подтверждения и показать неопределённость оценки."""
    st.subheader(f"Ошибки в TOP-{k} · {art.model.display_name}")
    top = ranked_checks(preds).head(k)
    errors = top.loc[top[S.VIOLATION_LABEL] == 0].copy()
    st.markdown(
        f"Из **{len(top)}** рекомендованных проверок в **{len(errors)}** нарушение не подтвердилось."
    )
    if not errors.empty:
        columns = [S.SUBSCRIBER_ID, S.INSPECTION_DATE, S.RISK_SCORE]
        view = errors[columns].rename(
            columns={
                S.SUBSCRIBER_ID: "Абонент",
                S.INSPECTION_DATE: "Дата проверки",
                S.RISK_SCORE: "Risk Score",
            }
        )
        if art.metadata["dataset"].get("fingerprint") == state.get_dataset().fingerprint():
            prepared = state.get_prepared()
            errors[S.AS_OF] = (
                pd.to_datetime(errors[S.INSPECTION_DATE]).dt.to_period("M").dt.to_timestamp()
            )
            features = build_features_asof(prepared.wide, prepared.attributes, errors)
            if np.allclose(art.model.score(features), errors[S.RISK_SCORE], atol=1e-6):
                contributions = art.model.explain(features)
                if contributions is not None:
                    positive = contributions.where(contributions > 0)
                    titles = art.metadata.get("feature_descriptions", {})
                    factors = positive.rename(columns=titles)
                    view["Главный повышающий фактор"] = factors.apply(
                        lambda row: row.dropna().idxmax() if row.notna().any() else "—", axis=1
                    )
                    unit = (
                        "SHAP (лог-шансы)"
                        if art.model.explanation_kind == "shap"
                        else "Вклад правила"
                    )
                    view[unit] = positive.max(axis=1)
                else:
                    st.caption(
                        "Isolation Forest не выдаёт индивидуальные вклады. Справа показаны наблюдавшиеся признаки."
                    )
                    context = ["dev_hist_mean", "dev_seasonal_mean"]
                    view = view.join(
                        features.reindex(columns=context).rename(
                            columns={
                                "dev_hist_mean": "Отклонение от истории",
                                "dev_seasonal_mean": "Отклонение от сезона",
                            }
                        )
                    )
            else:
                st.caption("Пересчитанные баллы отличаются от сохранённых. Объяснения недоступны.")
        else:
            st.caption("Версия исходных данных изменилась. Исторические объяснения недоступны.")
        st.dataframe(view, width="stretch")
        st.caption(
            "Строка соответствует одной проверке. Фактор объясняет балл модели. Причина изменения потребления требует данных с объекта."
        )

    st.subheader("Надёжность оценки")
    st.dataframe(cached_intervals(preds, k).round(3), width="stretch")
    st.caption(
        "95% процентильный интервал по 2000 повторным выборкам абонентов. Все проверки одного абонента отбираются вместе. Модель зафиксирована. Интервал учитывает состав проверенной выборки, но не смещение отбора и не смену сезона."
    )
    if art.metadata["training"]["strategy"] == "time":
        st.markdown("**Результаты по месяцам отложенной выборки**")
        st.caption(
            f"В каждом месяце заново выбираем до {k} проверок той же моделью. Колонка «В списке» показывает фактический размер. Пустая метрика означает, что в месяце недостаточно классов для расчёта."
        )
        st.dataframe(monthly_metrics(preds, k).round(3), hide_index=True, width="stretch")


def show_inspections(evaluated: dict[str, TrainedArtifact]) -> None:
    """Сравнить прогнозы на отложенных проверках."""
    first = next(iter(evaluated.values()))
    md, m = first.metadata, first.metrics
    training = md["training"]
    split_text = (
        f"по времени: проверки с {training['split_date']} — test"
        if training["strategy"] == "time"
        else "по абонентам (у проверок нет дат)"
    )
    st.markdown(
        f"В отложенной выборке {m['n']} проверок, из них "
        f"{m['n_positive']} нарушений (доля {m['base_rate']:.1%}). Разбиение {split_text}."
    )

    names = {a.model.display_name: n for n, a in evaluated.items()}
    table = metrics_table({a.model.display_name: a.metrics for a in evaluated.values()})
    k_values = list(m["at_k"])

    st.subheader("Сравнение моделей")
    k_sel = st.segmented_control("K для метрик @K", k_values, default=k_values[len(k_values) // 2])
    k_sel = k_sel or k_values[0]
    cols = ["PR-AUC", f"Precision@{k_sel}", f"Recall@{k_sel}"]
    state.show_chart(charts.metric_comparison(table[cols], names), table.T.round(3), key="compare")
    st.caption(
        f"Lift@{k_sel}: во сколько раз Precision@{k_sel} выше доли нарушений при случайном выборе. "
        "Тестовая выборка небольшая, поэтому различия в несколько сотых между моделями могут быть шумом."
    )

    show_precision_curve(table, names)
    left, right = st.columns(2)
    with left:
        st.subheader("Precision–Recall")
        curves, rows = {}, []
        for disp, n in names.items():
            preds = evaluated[n].test_predictions
            if preds is None or preds.empty:
                continue
            precision, recall, _ = precision_recall_curve(
                preds[S.VIOLATION_LABEL], preds[S.RISK_SCORE]
            )
            curves[disp] = (recall, precision)
            rows.append(pd.DataFrame({"model": disp, "recall": recall, "precision": precision}))
        if curves:
            state.show_chart(
                charts.pr_curves(curves, m["base_rate"], names),
                pd.concat(rows).round(3),
                key="pr",
            )
    with right:
        selected = st.selectbox("Модель для разбора ошибок", list(names))
        art = evaluated[names[selected]]
        st.subheader(f"Матрица ошибок при K = {k_sel}")
        preds = art.test_predictions
        if preds is not None and not preds.empty:
            cm = confusion_at_k(preds[S.VIOLATION_LABEL], preds[S.RISK_SCORE], int(k_sel))
            counts = pd.DataFrame(
                cm,
                index=pd.Index(["Нет нарушения", "Нарушение"], name="Факт"),
                columns=["Вне TOP-K", f"В TOP-{k_sel}"],
            )
            state.show_chart(charts.confusion_heatmap(cm, int(k_sel)), counts, key="confusion")
            st.caption(
                f"«Проверить» = попасть в TOP-{k_sel} по score среди {len(preds)} проверок test."
            )

    if preds is not None and not preds.empty:
        show_diagnostics(art, preds, int(k_sel))


st.title(PAGE_TITLE)
artifacts = state.get_artifacts()
if not artifacts:
    st.info("Для оценки обучите модели: `python scripts/train.py --model all`.")
    st.stop()

evaluated = {name: a for name, a in artifacts.items() if a.metrics}
injected = {name: a for name, a in artifacts.items() if a.injected}
if next(iter(artifacts.values())).metadata["dataset"]["is_demo"]:
    st.warning("**DEMO DATA**. Потребление и результаты проверок смоделированы.", icon="🧪")

if evaluated and injected:
    inspections_tab, experiment_tab = st.tabs(["На проверках", "На внедрённых аномалиях"])
    with inspections_tab:
        show_inspections(evaluated)
    with experiment_tab:
        show_injected(injected)
elif evaluated:
    st.subheader("На проверках")
    show_inspections(evaluated)
else:
    st.info("В данных нет результатов проверок, метрики на проверках недоступны.")
    if injected:
        st.subheader("На внедрённых аномалиях")
        show_injected(injected)
    else:
        st.info("В метаданных моделей нет результатов эксперимента с внедрёнными аномалиями.")

    show_rankings(artifacts)

by_name = {a.model.display_name: a for a in artifacts.values()}
selected = st.selectbox("Модель для анализа признаков", list(by_name))
art = by_name[selected]
st.subheader(f"Анализ признаков · {selected}")
importance = art.model.feature_importance()
if art.model.name == "isolation_forest":
    show_deviations(art)
elif importance is None:
    st.info(f"{selected} не даёт встроенной важности признаков.")
else:
    title = "Доля total gain" if art.model.name == "xgboost" else "Вес правила"
    state.show_chart(
        charts.importance_bar(importance, title), importance.round(4).to_frame(), key="imp"
    )

if state.get_config().data.source == "kbp":
    with st.expander("Карточка моделей КБП и ограничения"):
        st.markdown((PROJECT_ROOT / "docs" / "model_card.md").read_text(encoding="utf-8"))

with st.expander("Метаданные обучения (metadata.json)"):
    st.json({k: v for k, v in art.metadata.items() if k != "reference"}, expanded=False)
