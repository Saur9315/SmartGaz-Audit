"""Оценка на внедрённых синтетических аномалиях: внедрение и метрики в пайплайне обучения."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from src.evaluation.injection import HISTORY_MONTHS, eligible, inject_anomalies, recall_by_pattern
from src.models.training import evaluate_injected, injected_set, load_pipeline_data, train_model


def seasonal_wide(n: int = 200, months: int = 36, seed: int = 0) -> pd.DataFrame:
    """Синтетическая матрица «абонент × месяц» с зимним пиком."""
    rng = np.random.default_rng(seed)
    periods = pd.date_range("2023-01-01", periods=months, freq="MS")
    season = 1 + 0.8 * np.cos(2 * np.pi * (periods.month.to_numpy() - 1) / 12)
    level = rng.uniform(50, 500, size=(n, 1))
    values = level * season * rng.lognormal(0, 0.05, size=(n, months))
    return pd.DataFrame(values, index=[f"S{i:04d}" for i in range(n)], columns=periods)


def test_injection_changes_only_chosen_rows_inside_window():
    wide = seasonal_wide()
    inj = inject_anomalies(wide, share=0.1, months=12, seed=1)
    chosen = inj.labels[inj.labels == 1].index
    assert len(chosen) == 20
    others = wide.index.difference(chosen)
    pd.testing.assert_frame_equal(inj.wide.loc[others], wide.loc[others])
    pd.testing.assert_frame_equal(
        inj.wide.loc[chosen].iloc[:, :-12], wide.loc[chosen].iloc[:, :-12]
    )
    assert not np.allclose(inj.wide.loc[chosen].iloc[:, -12:], wide.loc[chosen].iloc[:, -12:])
    assert inj.start == wide.columns[-12]
    assert set(inj.patterns[chosen]) <= {"drop", "winter_cap", "flat"}
    assert (inj.patterns[others] == "").all()


def test_injection_is_reproducible():
    wide = seasonal_wide()
    a = inject_anomalies(wide, share=0.1, seed=3)
    b = inject_anomalies(wide, share=0.1, seed=3)
    c = inject_anomalies(wide, share=0.1, seed=4)
    pd.testing.assert_frame_equal(a.wide, b.wide)
    pd.testing.assert_series_equal(a.labels, b.labels)
    assert not a.labels.equals(c.labels)


def test_patterns_reduce_or_flatten_consumption():
    wide = seasonal_wide(n=300)
    inj = inject_anomalies(wide, share=0.3, months=12, seed=5)
    before = wide.iloc[:, -12 - HISTORY_MONTHS : -12].mean(axis=1)
    for sid, kind in inj.patterns[inj.patterns != ""].items():
        old, new = wide.loc[sid].iloc[-12:], inj.wide.loc[sid].iloc[-12:]
        if kind == "drop":
            assert (new < old).all()
        elif kind == "winter_cap":
            assert new.max() <= before[sid] + 1e-9 and (new <= old + 1e-9).all()
        else:  # flat: почти постоянный уровень ниже прежнего среднего
            assert new.std() / new.mean() < 0.15 and new.mean() < before[sid]


def test_only_subscribers_with_full_active_history_are_eligible():
    wide = seasonal_wide(n=50)
    wide.iloc[0, -5] = np.nan  # пропуск в окне
    wide.iloc[1, -20:-12] = 0.0
    wide.iloc[1, -24:-20] = 0.0  # ноль весь год до окна
    pool = eligible(wide, months=12)
    assert wide.index[0] not in pool and wide.index[1] not in pool
    inj = inject_anomalies(wide, share=0.9, months=12, seed=0)
    assert inj.labels.iloc[:2].sum() == 0


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [({"share": 0.0}, "Доля"), ({"share": 1.0}, "Доля"), ({"months": 30}, "месяцев")],
)
def test_invalid_injection_settings(kwargs, message):
    with pytest.raises(ValueError, match=message):
        inject_anomalies(seasonal_wide(months=36), **kwargs)


def test_recall_by_pattern_with_perfect_scores():
    inj = inject_anomalies(seasonal_wide(), share=0.1, seed=2)
    perfect = inj.labels.astype(float)
    recall = recall_by_pattern(inj, perfect, k=int(inj.labels.sum()))
    assert recall and all(v == 1.0 for v in recall.values())


def test_training_stores_injected_metrics(pipeline_data):
    md = train_model("isolation_forest", pipeline_data).metadata
    inj = md["injected"]
    assert inj["n"] == pipeline_data.prepared.wide.shape[0]
    assert inj["n_positive"] >= 1
    assert list(inj["at_k"]) == [str(k) for k in pipeline_data.config.evaluation.k_values]
    assert set(inj["recall_by_pattern"]) <= {"drop", "winter_cap", "flat"}
    assert inj["n_stopped"] >= 0
    again = train_model("isolation_forest", pipeline_data).metadata["injected"]
    assert again == inj


def test_injected_metrics_work_without_labels(unlabeled_config):
    data = load_pipeline_data(unlabeled_config)
    md = train_model("baseline", data).metadata
    assert md["metrics"] == {} and md["injected"]["n_positive"] >= 1


def test_injection_skipped_when_history_is_too_short(config):
    short = replace(config, evaluation=replace(config.evaluation, injected_months=40))
    data = load_pipeline_data(short)
    model = train_model("baseline", data).model
    assert evaluate_injected(model, data) == {}
    assert "месяцев" in injected_set(data).reason
