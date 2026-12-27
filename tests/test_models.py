import json

import numpy as np
import pandas as pd
import pytest

from src.config import RankingConfig
from src.data import schema as S
from src.features.engineering import build_features
from src.models.artifacts import load_artifact, save_artifact
from src.models.base import ModelNotTrainableError
from src.models.baseline import RuleBasedModel
from src.models.isolation_forest import IsolationForestModel
from src.models.predictor import (
    MODEL_REGISTRY,
    create_model,
    load_all_trained,
    new_zero_mask,
    rank_subscribers,
    stopped_mask,
)
from src.models.training import load_pipeline_data, train_model


@pytest.fixture(scope="module")
def snapshot(prepared):
    return build_features(prepared.wide, prepared.attributes)


@pytest.mark.parametrize("name", list(MODEL_REGISTRY))
def test_models_score_between_0_and_1(name, pipeline_data):
    result = train_model(name, pipeline_data)
    snapshot = build_features(pipeline_data.prepared.wide, pipeline_data.prepared.attributes)
    scores = result.model.score(snapshot)
    assert scores.index.equals(snapshot.index)
    assert scores.between(0, 1).all()
    assert result.metadata["metrics"]["n"] == len(pipeline_data.split.test_idx)


def test_xgboost_requires_labels(unlabeled_config):
    data = load_pipeline_data(unlabeled_config)
    assert data.examples is None
    with pytest.raises(ModelNotTrainableError):
        train_model("xgboost", data)
    # модели без учителя работают и без меток
    result = train_model("isolation_forest", data)
    assert result.metadata["metrics"] == {}


def test_untrained_baseline_works_in_demo_mode(snapshot):
    scores = RuleBasedModel.untrained().score(snapshot)
    assert scores.between(0, 1).all()


def test_explanations(pipeline_data, snapshot):
    xgb = train_model("xgboost", pipeline_data).model
    shap_values = xgb.explain(snapshot.head(3))
    assert shap_values.shape == (3, len(xgb.feature_names_))
    rules = train_model("baseline", pipeline_data).model.explain(snapshot.head(3))
    np.testing.assert_allclose(
        rules.sum(axis=1), train_model("baseline", pipeline_data).model.score(snapshot.head(3))
    )
    iforest = train_model("isolation_forest", pipeline_data).model
    assert iforest.explain(snapshot.head(3)) is None  # без фиктивных объяснений


def test_artifact_roundtrip(tmp_path, pipeline_data, snapshot):
    result = train_model("xgboost", pipeline_data)
    save_artifact(tmp_path / "xgboost", result.model, result.metadata, result.test_predictions)
    loaded = load_artifact(tmp_path / "xgboost")
    pd.testing.assert_series_equal(loaded.model.score(snapshot), result.model.score(snapshot))
    raw = (tmp_path / "xgboost" / "metadata.json").read_text(encoding="utf-8")
    assert "NaN" not in raw
    meta = json.loads(raw)
    for key in (
        "model_name",
        "trained_at",
        "dataset",
        "features",
        "params",
        "metrics",
        "seed",
        "library_versions",
    ):
        assert key in meta
    assert loaded.warnings == []


def test_training_is_reproducible(pipeline_data):
    a = train_model("xgboost", pipeline_data).metadata["metrics"]
    b = train_model("xgboost", pipeline_data).metadata["metrics"]
    assert a == b


def test_load_all_trained(config, pipeline_data):
    for name in MODEL_REGISTRY:
        result = train_model(name, pipeline_data)
        save_artifact(
            config.artifacts.scope_dir / name,
            result.model,
            result.metadata,
            result.test_predictions,
        )
    assert list(load_all_trained(config)) == list(MODEL_REGISTRY)


def test_rank_subscribers():
    scores = pd.Series([0.9, 0.1, 0.5, 0.0, 0.7], index=list("abcde"))
    ranked = rank_subscribers(
        scores, RankingConfig(high_risk_quantile=0.8, medium_risk_quantile=0.6)
    )
    assert ranked.index.tolist() == ["a", "e", "c", "b", "d"]
    assert ranked[S.PRIORITY].tolist() == [1, 2, 3, 4, 5]
    assert ranked[S.RISK_CATEGORY].tolist() == ["Высокий", "Средний", "Низкий", "Низкий", "Низкий"]


def test_stopped_subscribers_go_to_separate_list():
    scores = pd.Series([0.9, 0.1, 0.5, 0.0, 0.7, 0.95], index=list("abcdef"))
    stopped = pd.Series([False, False, False, False, False, True], index=list("abcdef"))
    ranked = rank_subscribers(
        scores, RankingConfig(high_risk_quantile=0.8, medium_risk_quantile=0.6), stopped
    )
    # f с самым высоким score уходит в конец; доли категорий считаются по 5 активным.
    assert ranked.index.tolist() == ["a", "e", "c", "b", "d", "f"]
    assert ranked[S.PRIORITY].tolist() == [1, 2, 3, 4, 5, 6]
    assert ranked[S.RISK_CATEGORY].tolist() == [
        "Высокий",
        "Средний",
        "Низкий",
        "Низкий",
        "Низкий",
        S.STOPPED_CATEGORY,
    ]


def test_stopped_mask():
    periods = pd.date_range("2025-01-01", periods=6, freq="MS")
    wide = pd.DataFrame(
        [
            [5, 5, 5, 0, 0, 0],  # ноль три месяца подряд
            [5, 5, 5, np.nan, np.nan, np.nan],  # нет в ведомостях
            [5, 5, 5, 0, np.nan, 0],  # смешанно: тоже без потребления
            [5, 5, 5, 0, 0, 1],  # в последнем месяце потребление есть
        ],
        index=list("abcd"),
        columns=periods,
        dtype=float,
    )
    # Истории меньше 15 месяцев: сезонность проверить нельзя, хватает трёх нулевых месяцев.
    assert stopped_mask(wide, 3).tolist() == [True, True, True, False]
    assert not stopped_mask(wide, 0).any()  # правило выключено
    assert not stopped_mask(wide, 10).any()  # месяцев меньше, чем нужно


def test_seasonal_zero_is_not_stopped():
    periods = pd.date_range("2024-01-01", periods=24, freq="MS")
    winter = [9.0 if p.month in (1, 2, 3, 11, 12) else 0.0 for p in periods]
    stopped = [9.0] * 21 + [0.0] * 3
    gone = [9.0] * 6 + [0.0] * 18  # без газа весь последний год
    absent = [9.0] * 21 + [np.nan] * 3
    wide = pd.DataFrame([winter, stopped, gone, absent], index=list("wsga"), columns=periods)
    wide.iloc[0, -3:] = 0.0  # последние 3 месяца ноль, и те же месяцы год назад тоже ноль
    wide.iloc[0, -15:-12] = 0.0
    assert stopped_mask(wide, 3).tolist() == [False, True, True, True]


def test_new_zero_mask():
    periods = pd.date_range("2024-01-01", periods=14, freq="MS")
    rows = {
        "new": [5.0] * 13 + [0.0],  # ноль впервые
        "second": [5.0] * 12 + [0.0, 0.0],  # ноль второй месяц: уже не новый
        "absent": [5.0] * 13 + [np.nan],  # нет в ведомости — не ноль
        "season": [5.0] + [0.0] + [5.0] * 11 + [0.0],  # год назад в этот месяц тоже ноль
        "active": [5.0] * 14,
    }
    wide = pd.DataFrame(rows, index=periods).T
    assert new_zero_mask(wide).tolist() == [True, False, False, False, False]
    assert not new_zero_mask(wide.iloc[:, :1]).any()  # одного месяца мало


def test_new_zero_goes_before_stopped_and_out_of_categories():
    scores = pd.Series([0.9, 0.1, 0.5, 0.95, 0.8], index=list("abcde"))
    stopped = pd.Series([False, False, False, False, True], index=list("abcde"))
    new_zero = pd.Series([False, False, False, True, True], index=list("abcde"))
    ranked = rank_subscribers(
        scores, RankingConfig(high_risk_quantile=0.67, medium_risk_quantile=0.34), stopped, new_zero
    )
    # d — новый ноль, e — без потребления (это правило сильнее); доли категорий по 3 активным.
    assert ranked.index.tolist() == ["a", "c", "b", "d", "e"]
    assert ranked[S.RISK_CATEGORY].tolist() == [
        "Высокий",
        "Средний",
        "Низкий",
        S.NEW_ZERO_CATEGORY,
        S.STOPPED_CATEGORY,
    ]


def test_isolation_forest_ignores_growth_by_default():
    X = pd.DataFrame({"dev_seasonal_mean": [-0.5, 0.0, 3.0], "zero_months_12m": [1.0, 0.0, 0.0]})
    prepared = IsolationForestModel()._prepare(X)
    assert prepared["dev_seasonal_mean"].tolist() == [-0.5, 0.0, 0.0]
    assert prepared["zero_months_12m"].tolist() == [1.0, 0.0, 0.0]  # счётчик не трогаем
    # Модели, сохранённые до появления параметра, обучены без обрезки: её не включаем.
    old = IsolationForestModel()
    del old.params["drop_only"]
    pd.testing.assert_frame_equal(old._prepare(X), X)


def test_isolation_forest_growth_is_not_top_anomaly():
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"dev_seasonal_mean": rng.normal(0, 0.1, 500)})
    X.iloc[0, 0], X.iloc[1, 0] = 5.0, -0.9  # резкий рост и резкое падение
    one_sided = IsolationForestModel().fit(X).score(X)
    both = IsolationForestModel({"drop_only": False}).fit(X).score(X)
    assert both.iloc[0] > 0.99  # без обрезки рост — главная аномалия
    assert one_sided.iloc[0] < 0.9 and one_sided.iloc[1] > 0.99


def test_unknown_model_name(config):
    with pytest.raises(ValueError, match="Неизвестная модель"):
        create_model("nope", config)
