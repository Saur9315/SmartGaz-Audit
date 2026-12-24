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
from src.models.predictor import MODEL_REGISTRY, create_model, load_all_trained, rank_subscribers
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


def test_unknown_model_name(config):
    with pytest.raises(ValueError, match="Неизвестная модель"):
        create_model("nope", config)
