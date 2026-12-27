"""Тесты общего стиля графиков: подписи осей не должны обрезаться."""

import pandas as pd
import plotly.graph_objects as go
import pytest

from src.visualization import charts


def _assert_automargin(fig: go.Figure) -> None:
    assert fig.layout.xaxis.automargin is True
    assert fig.layout.yaxis.automargin is True


def test_style_enables_automargin():
    fig = charts.style(go.Figure(go.Bar(x=["Precision@10"], y=[0.8])))
    _assert_automargin(fig)


@pytest.mark.parametrize(
    "build",
    [
        lambda: charts.metric_comparison(
            pd.DataFrame(
                {"Precision@K": [0.8, 0.7], "PR-AUC": [0.84, 0.72]},
                index=["Baseline (правила)", "Isolation Forest"],
            ),
            {"Baseline (правила)": "baseline", "Isolation Forest": "isolation_forest"},
        ),
        lambda: charts.contributions_bar(
            pd.Series({"Падение к тем же месяцам прошлых лет": 0.4, "Ниже похожих": -0.1}),
            x_title="Вклад",
        ),
    ],
    ids=["metric_comparison", "contributions_bar"],
)
def test_charts_keep_axis_labels_visible(build):
    _assert_automargin(build())
