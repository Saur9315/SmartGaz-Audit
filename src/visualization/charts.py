"""Plotly-графики приложения: функции получают данные и возвращают ``go.Figure``.

Единый стиль:
* цвета моделей фиксированы и не зависят от порядка: baseline / IF / XGBoost =
  слоты 1–3 проверенной категориальной палитры;
* категории риска и статусы дрейфа окрашены статусными цветами и всегда
  подписаны текстом, поэтому смысл не передаётся одним цветом;
* тонкие маркеры, тонкая сплошная сетка, одна ось Y, справочные линии пунктиром
  вторичного цвета.

В Streamlit выводить с ``st.plotly_chart(fig, theme=None)``, чтобы тема Streamlit
не перекрашивала графики. Данные каждого графика страница показывает и таблицей.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd
import plotly.graph_objects as go

# --- палитра ---
SURFACE = "#ffffff"
INK = "#191919"
INK_SECONDARY = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
SERIES = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
MODEL_COLORS = {"baseline": SERIES[0], "isolation_forest": SERIES[1], "xgboost": SERIES[2]}
RISK_COLORS = {"Высокий": "#dc3c3d", "Средний": "#f18a59", "Низкий": AXIS}
STATUS_COLORS = {
    "стабильно": "#0aac23",
    "умеренный дрейф": "#fbb315",
    "значимый дрейф": "#dc3c3d",
    "нет данных": AXIS,
}
DIVERGING = {"up": "#ec4647", "down": "#257de0"}  # повышает / понижает риск
SEQUENTIAL_BLUE = ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]
FONT = "system-ui, -apple-system, 'Segoe UI', sans-serif"


def style(fig: go.Figure, height: int = 340, x_title: str = "", y_title: str = "") -> go.Figure:
    fig.update_layout(
        height=height,
        font={"family": FONT, "color": INK, "size": 13},
        paper_bgcolor=SURFACE,
        plot_bgcolor=SURFACE,
        # t: место под панелью кнопок Plotly, чтобы легенда не заходила под неё.
        margin={"l": 8, "r": 16, "t": 64, "b": 8},
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "x": 0,
            "font": {"color": INK_SECONDARY},
            "title": None,
        },
        hoverlabel={
            "bgcolor": SURFACE,
            "font": {"color": INK, "family": FONT},
            "bordercolor": AXIS,
        },
        barcornerradius=4,
        bargap=0.45,
    )
    # automargin: поля растут под подписи. Шаблон Streamlit его не включает, и при узких
    # полях подписи обрезались («0.8» превращалось в «8», подписи категорий пропадали).
    fig.update_xaxes(
        title=x_title or None,
        automargin=True,
        showgrid=False,
        zeroline=False,
        linecolor=AXIS,
        ticks="",
        tickfont={"color": INK_SECONDARY},
        title_font={"color": INK_SECONDARY},
    )
    fig.update_yaxes(
        title=y_title or None,
        automargin=True,
        gridcolor=GRID,
        gridwidth=1,
        zeroline=False,
        linecolor=AXIS,
        showline=False,
        tickfont={"color": INK_SECONDARY},
        title_font={"color": INK_SECONDARY},
    )
    return fig


def _reference_line(fig: go.Figure, value: float, label: str, axis: str = "x") -> None:
    kwargs = {"line_width": 1.5, "line_dash": "dash", "line_color": INK_SECONDARY}
    annotation = {"text": label, "font": {"color": INK_SECONDARY, "size": 12}}
    if axis == "x":
        fig.add_vline(x=value, annotation=annotation, annotation_position="top right", **kwargs)
    else:
        fig.add_hline(y=value, annotation=annotation, annotation_position="top left", **kwargs)


def _hbar_height(n_bars: int) -> int:
    return max(160, 40 * n_bars + 80)


# --- Overview ---


def risk_category_bar(counts: pd.Series) -> go.Figure:
    """Число абонентов по категориям риска (горизонтальные столбцы с подписью значения)."""
    order = [c for c in RISK_COLORS if c in counts.index][::-1]
    values = counts.reindex(order).fillna(0).astype(int)
    fig = go.Figure(
        go.Bar(
            x=values.to_numpy(),
            y=order,
            orientation="h",
            marker_color=[RISK_COLORS[c] for c in order],
            text=[f"{v:,}".replace(",", " ") for v in values],
            textposition="outside",
            textfont={"color": INK},
            cliponaxis=False,
            hovertemplate="%{y}: %{x} абонентов<extra></extra>",
        )
    )
    return style(fig, height=_hbar_height(len(order)), x_title="Абонентов")


def score_histogram(
    scores: pd.Series, threshold: float | None = None, k: int | None = None
) -> go.Figure:
    fig = go.Figure(
        go.Histogram(
            x=scores.to_numpy(),
            xbins={"start": 0, "end": 1.0001, "size": 0.05},
            marker_color=SERIES[0],
            marker_line={"color": SURFACE, "width": 2},
            hovertemplate="Score %{x}: %{y} абонентов<extra></extra>",
        )
    )
    if threshold is not None and k is not None:
        _reference_line(fig, threshold, f"порог top-{k}: {threshold:.2f}")
    return style(fig, x_title="Risk Score", y_title="Абонентов")


def indexed_trend(trend: pd.DataFrame) -> go.Figure:
    """Индекс потребления (база = 100) для нескольких групп; ``trend``: index = месяц, колонки = группы."""
    fig = go.Figure()
    for i, col in enumerate(trend.columns):
        fig.add_trace(
            go.Scatter(
                x=trend.index,
                y=trend[col],
                name=col,
                mode="lines",
                line={"color": SERIES[i], "width": 2},
                hovertemplate=f"{col}: %{{y:.0f}}<extra></extra>",
            )
        )
    _reference_line(fig, 100, "база = 100", axis="y")
    fig.update_layout(hovermode="x unified")
    return style(fig, y_title="Индекс потребления")


def count_bar(counts: pd.Series, x_title: str = "Абонентов") -> go.Figure:
    """Один ряд: горизонтальные столбцы по категориям, отсортированы по убыванию."""
    values = counts.sort_values()
    fig = go.Figure(
        go.Bar(
            x=values.to_numpy(),
            y=values.index.astype(str),
            orientation="h",
            marker_color=SERIES[0],
            text=values.to_numpy(),
            textposition="outside",
            textfont={"color": INK},
            cliponaxis=False,
            hovertemplate="%{y}: %{x}<extra></extra>",
        )
    )
    return style(fig, height=_hbar_height(len(values)), x_title=x_title)


# --- Subscriber Details ---


def subscriber_history(history: pd.Series, peer_median: pd.Series | None = None) -> go.Figure:
    fig = go.Figure()
    if peer_median is not None:
        fig.add_trace(
            go.Scatter(
                x=peer_median.index,
                y=peer_median.to_numpy(),
                name="Медиана похожих абонентов",
                mode="lines",
                line={"color": INK_SECONDARY, "width": 1.5, "dash": "dash"},
                hovertemplate="Медиана похожих: %{y:.1f} м³<extra></extra>",
            )
        )
    fig.add_trace(
        go.Scatter(
            x=history.index,
            y=history.to_numpy(),
            name="Абонент",
            mode="lines+markers",
            line={"color": SERIES[0], "width": 2},
            marker={"size": 6, "line": {"color": SURFACE, "width": 2}},
            hovertemplate="Абонент: %{y:.1f} м³<extra></extra>",
        )
    )
    fig.update_layout(hovermode="x unified")
    return style(fig, y_title="Потребление, м³/мес")


def yoy_deviation_bar(deviation: pd.Series) -> go.Figure:
    """Изменение к тому же месяцу прошлого года, %: падение (сигнал риска) красным, рост синим."""
    values = deviation.to_numpy(dtype=float) * 100
    colors = [DIVERGING["up"] if v < 0 else DIVERGING["down"] for v in np.nan_to_num(values)]
    fig = go.Figure(
        go.Bar(
            x=deviation.index,
            y=values,
            marker_color=colors,
            hovertemplate="%{x|%b %Y}: %{y:+.0f}%<extra></extra>",
        )
    )
    fig.add_hline(y=0, line_color=AXIS, line_width=1)
    return style(fig, height=280, y_title="% к прошлому году")


def contributions_bar(contrib: pd.Series, x_title: str) -> go.Figure:
    """Вклад факторов в риск абонента: вправо (красный) повышает, влево (синий) понижает."""
    values = contrib.sort_values(key=np.abs).tail(10)
    colors = [DIVERGING["up"] if v > 0 else DIVERGING["down"] for v in values]
    fig = go.Figure(
        go.Bar(
            x=values.to_numpy(),
            y=values.index.astype(str),
            orientation="h",
            marker_color=colors,
            hovertemplate="%{y}: %{x:+.3f}<extra></extra>",
        )
    )
    fig.add_vline(x=0, line_color=AXIS, line_width=1)
    return style(fig, height=_hbar_height(len(values)), x_title=x_title)


# --- Model Performance ---


def metric_comparison(table: pd.DataFrame, model_keys: Mapping[str, str]) -> go.Figure:
    """Сгруппированные столбцы: метрики (ось X) × модели (цвет). ``table``: index = модель."""
    fig = go.Figure()
    for model in table.index:
        fig.add_trace(
            go.Bar(
                x=table.columns,
                y=table.loc[model].to_numpy(dtype=float),
                name=model,
                marker_color=MODEL_COLORS.get(model_keys.get(model, ""), SERIES[3]),
                hovertemplate=f"{model}<br>%{{x}}: %{{y:.3f}}<extra></extra>",
            )
        )
    fig.update_layout(barmode="group", bargroupgap=0.08)
    fig.update_yaxes(range=[0, 1.05])
    return style(fig, height=360)


def pr_curves(
    curves: Mapping[str, tuple[np.ndarray, np.ndarray]],
    base_rate: float | None,
    model_keys: Mapping[str, str],
) -> go.Figure:
    fig = go.Figure()
    for name, (recall, precision) in curves.items():
        fig.add_trace(
            go.Scatter(
                x=recall,
                y=precision,
                name=name,
                mode="lines",
                line={
                    "color": MODEL_COLORS.get(model_keys.get(name, ""), SERIES[3]),
                    "width": 2,
                    "shape": "hv",
                },
                hovertemplate=f"{name}<br>Recall %{{x:.2f}}, Precision %{{y:.2f}}<extra></extra>",
            )
        )
    if base_rate is not None:
        _reference_line(fig, base_rate, f"случайный выбор: {base_rate:.2f}", axis="y")
    fig.update_xaxes(range=[0, 1.02])
    fig.update_yaxes(range=[0, 1.05])
    return style(fig, height=380, x_title="Recall", y_title="Precision")


def confusion_heatmap(cm: np.ndarray, k: int) -> go.Figure:
    labels_true = ["Нет нарушения", "Нарушение"]
    labels_pred = ["Вне top-K", f"В top-{k}"]
    fig = go.Figure(
        go.Heatmap(
            z=cm,
            x=labels_pred,
            y=labels_true,
            colorscale=[[0, SEQUENTIAL_BLUE[0]], [1, SEQUENTIAL_BLUE[3]]],
            showscale=False,
            xgap=2,
            ygap=2,
            text=cm,
            texttemplate="%{text}",
            textfont={"size": 16},
            hovertemplate="Факт: %{y}<br>Модель: %{x}<br>%{z} проверок<extra></extra>",
        )
    )
    fig.update_yaxes(autorange="reversed", showgrid=False)
    return style(fig, height=280, x_title="Решение модели", y_title="Результат проверки")


def importance_bar(importance: pd.Series, x_title: str) -> go.Figure:
    values = importance.sort_values().tail(12)
    fig = go.Figure(
        go.Bar(
            x=values.to_numpy(),
            y=values.index.astype(str),
            orientation="h",
            marker_color=SERIES[0],
            hovertemplate="%{y}: %{x:.3f}<extra></extra>",
        )
    )
    return style(fig, height=_hbar_height(len(values)), x_title=x_title)


# --- Monitoring ---


def psi_bar(report: pd.DataFrame) -> go.Figure:
    df = report.sort_values("psi")
    fig = go.Figure(
        go.Bar(
            x=df["psi"].to_numpy(),
            y=df["feature"],
            orientation="h",
            marker_color=[STATUS_COLORS.get(s, AXIS) for s in df["status"]],
            customdata=df["status"],
            hovertemplate="%{y}: PSI %{x:.3f} (%{customdata})<extra></extra>",
        )
    )
    _reference_line(fig, 0.1, "0.1")
    _reference_line(fig, 0.25, "0.25")
    return style(fig, height=_hbar_height(len(df)), x_title="PSI")


def distribution_compare(
    edges: Sequence[float], reference: Sequence[float], current: Sequence[float]
) -> go.Figure:
    """Доли по бинам эталона: обучение против текущего среза."""
    edges = list(edges)
    bounds = [-np.inf, *edges, np.inf]
    labels = []
    for lo, hi in zip(bounds[:-1], bounds[1:], strict=True):
        if np.isinf(lo):
            labels.append(f"< {hi:.2f}")
        elif np.isinf(hi):
            labels.append(f"≥ {lo:.2f}")
        else:
            labels.append(f"{lo:.2f}–{hi:.2f}")
    fig = go.Figure()
    for name, props, color in (
        ("Обучение (эталон)", reference, SERIES[0]),
        ("Текущие данные", current, SERIES[1]),
    ):
        fig.add_trace(
            go.Bar(
                x=labels,
                y=np.asarray(props, dtype=float) * 100,
                name=name,
                marker_color=color,
                hovertemplate=f"{name}<br>%{{x}}: %{{y:.1f}}%<extra></extra>",
            )
        )
    fig.update_layout(barmode="group", bargroupgap=0.08)
    return style(fig, height=320, x_title="Интервал Risk Score", y_title="% абонентов")


def performance_lines(perf: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    series = (
        ("precision_top", "Precision в верхних 20% по score", SERIES[0]),
        ("base_rate", "Доля нарушений среди всех проверок", SERIES[1]),
    )
    for col, name, color in series:
        fig.add_trace(
            go.Scatter(
                x=perf["period"],
                y=perf[col],
                name=name,
                mode="lines+markers",
                line={"color": color, "width": 2},
                marker={"size": 8, "line": {"color": SURFACE, "width": 2}},
                hovertemplate=f"{name}: %{{y:.2f}}<extra></extra>",
            )
        )
    fig.update_layout(hovermode="x unified")
    fig.update_yaxes(range=[0, 1.05])
    return style(fig, height=320, y_title="Доля")
