"""Контрактные тесты: автоматически проверяют ВСЁ, что зарегистрировано в реестрах.

Добавили признак в FEATURES, модель в MODEL_REGISTRY, адаптер в ADAPTERS или
страницу в app_pages/? Эти тесты сами начнут проверять новое, ничего дописывать
не нужно (для адаптера только пример данных в ADAPTER_SAMPLES ниже).

Если тест упал, в сообщении написано, какое правило нарушено и что исправить.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from src.config import PROJECT_ROOT, DataConfig
from src.data import schema as S
from src.data.adapters import ADAPTERS
from src.data.adapters.base import RawData
from src.data.loader import load_dataset
from src.data.preprocessing import prepare
from src.data.validator import validate_inspections, validate_readings
from src.evaluation.validation import make_examples
from src.features.engineering import FEATURES, build_features
from src.models.base import ModelNotTrainableError
from src.models.predictor import MODEL_REGISTRY
from src.ui.navigation import discover_pages

# ---------------------------------------------------------------- признаки


@pytest.mark.parametrize("name", list(FEATURES))
def test_feature_contract(name, prepared):
    spec = FEATURES[name]
    assert spec.name == name, "Ключ в FEATURES должен совпадать с FeatureSpec.name"
    assert re.fullmatch(r"[a-z][a-z0-9_]*", name), "Имя признака: snake_case латиницей"
    assert spec.description.strip(), "Добавьте описание признака (показывается в приложении)"
    if spec.min_months >= len(prepared.periods):
        pytest.skip(f"min_months={spec.min_months} больше длины тестовой истории")

    # Ровно min_months месяцев истории: признак уже должен считаться.
    as_of = prepared.periods[spec.min_months]
    values = build_features(prepared.wide, prepared.attributes, as_of=as_of, names=[name])[name]
    assert len(values) == len(prepared.wide)
    assert values.notna().any(), (
        f"При истории в min_months={spec.min_months} мес. признак полностью пустой: "
        "увеличьте min_months или проверьте расчёт"
    )

    # Нет утечки из будущего: изменение данных после as_of не влияет на признак.
    future = prepared.wide.copy()
    future.loc[:, future.columns >= as_of] = future.loc[:, future.columns >= as_of] * 7 + 13
    again = build_features(future, prepared.attributes, as_of=as_of, names=[name])[name]
    pd.testing.assert_series_equal(values, again, obj=f"признак {name}: утечка из будущего")


# ---------------------------------------------------------------- модели


@pytest.fixture(scope="module")
def labeled(prepared, dataset):
    examples = make_examples(prepared, dataset.inspections)
    return examples.X, examples.y


@pytest.mark.parametrize("name", list(MODEL_REGISTRY))
def test_model_contract(name, labeled, tmp_path):
    cls = MODEL_REGISTRY[name]
    assert cls.name == name, "Ключ в MODEL_REGISTRY должен совпадать с RiskModel.name"
    assert cls.display_name, "Задайте display_name (показывается в приложении)"
    X, y = labeled

    def fit():
        return cls(seed=0).fit(X, y if cls.requires_labels else None)

    model = fit()
    scores = model.score(X)
    assert scores.index.equals(X.index), "score() должен сохранять индекс входной таблицы"
    assert scores.notna().all() and scores.between(0, 1).all(), "Risk Score должен быть в [0, 1]"

    pd.testing.assert_series_equal(scores, fit().score(X), obj="воспроизводимость при том же seed")
    pd.testing.assert_series_equal(
        scores,
        model.score(X[X.columns[::-1]]),
        obj="результат не должен зависеть от порядка колонок",
    )

    with_gaps = X.copy()
    with_gaps.iloc[::5, :] = np.nan
    assert model.score(with_gaps).between(0, 1).all(), "Модель должна выдерживать пропуски (NaN)"

    joblib.dump(model, tmp_path / "model.joblib")
    reloaded = joblib.load(tmp_path / "model.joblib")
    pd.testing.assert_series_equal(scores, reloaded.score(X), obj="сохранение/загрузка joblib")

    explanation = model.explain(X.head(5))
    assert explanation is None or explanation.index.equals(X.head(5).index)
    assert cls.explanation_kind in (None, "shap", "rules")

    if cls.requires_labels:
        with pytest.raises(ModelNotTrainableError):
            cls().fit(X, None)


# ---------------------------------------------------------------- адаптеры


def _sample_demo(tmp_path: Path) -> DataConfig:
    pd.DataFrame(
        {
            S.SUBSCRIBER_ID: ["A"] * 14 + ["B"] * 14,
            S.READING_DATE: list(pd.date_range("2023-01-25", periods=14, freq="MS")) * 2,
            S.CONSUMPTION: np.linspace(10, 50, 28),
            S.REGION: "R",
        }
    ).to_csv(tmp_path / "r.csv", index=False)
    pd.DataFrame(
        {
            S.SUBSCRIBER_ID: ["A", "B"],
            S.INSPECTION_DATE: ["2024-02-10"] * 2,
            S.VIOLATION_LABEL: [1, 0],
        }
    ).to_csv(tmp_path / "i.csv", index=False)
    return DataConfig(
        source="demo", readings_path=tmp_path / "r.csv", inspections_path=tmp_path / "i.csv"
    )


def _sample_csv(tmp_path: Path) -> DataConfig:
    pd.DataFrame(
        {
            "ABONENT": ["A"] * 14,
            "DATE": [
                d.strftime("%d.%m.%Y") for d in pd.date_range("2023-01-01", periods=14, freq="MS")
            ],
            "M3": np.arange(14) + 1.0,
        }
    ).to_csv(tmp_path / "raw.csv", index=False)
    return DataConfig(
        source="csv",
        readings_path=tmp_path / "raw.csv",
        column_mapping={"ABONENT": S.SUBSCRIBER_ID, "DATE": S.READING_DATE, "M3": S.CONSUMPTION},
    )


def _sample_sgcc(tmp_path: Path) -> DataConfig:
    days = pd.date_range("2014-01-01", periods=400, freq="D")
    rows = {"CONS_NO": ["X1", "X2"], "FLAG": [1, 0]}
    rows.update({f"{d.year}/{d.month}/{d.day}": [1.0, 2.0] for d in days})
    pd.DataFrame(rows).to_csv(tmp_path / "data.csv", index=False)
    return DataConfig(source="sgcc", readings_path=tmp_path / "data.csv", is_demo=False)


# Для нового адаптера добавьте сюда функцию, создающую маленький пример исходных данных.
def _sample_kbp(tmp_path: Path) -> DataConfig:
    periods = pd.date_range("2024-01-01", periods=14, freq="MS")
    pd.DataFrame(
        {
            "subscriber_id": ["KBP-000001"] * 14 + ["KBP-000002"] * 14,
            "region": ["Актау"] * 28,
            "period": list(periods) * 2,
            "consumption_m3": [100.0] * 28,
        }
    ).to_parquet(tmp_path / "readings.parquet", index=False)
    pd.DataFrame(
        {"subscriber_id": ["KBP-000001"], "period": [periods[-1]], "activity_type": ["Магазин"]}
    ).to_parquet(tmp_path / "subscribers.parquet", index=False)
    return DataConfig(source="kbp", readings_path=tmp_path / "readings.parquet", is_demo=False)


ADAPTER_SAMPLES: dict[str, Callable[[Path], DataConfig]] = {
    "demo": _sample_demo,
    "csv": _sample_csv,
    "sgcc": _sample_sgcc,
    "kbp": _sample_kbp,
}


def test_every_adapter_has_a_sample():
    missing = set(ADAPTERS) - set(ADAPTER_SAMPLES)
    assert not missing, f"Добавьте пример данных для адаптеров {missing} в ADAPTER_SAMPLES"


@pytest.mark.parametrize("name", list(ADAPTERS))
def test_adapter_contract(name, tmp_path):
    cfg = ADAPTER_SAMPLES[name](tmp_path)
    raw = ADAPTERS[name](cfg)
    assert isinstance(raw, RawData), "Адаптер должен возвращать RawData"
    validate_readings(raw.readings)  # не должно падать: колонки в канонической схеме
    if raw.inspections is not None:
        validate_inspections(raw.inspections)
    prepared = prepare(load_dataset(cfg))
    assert not build_features(prepared.wide, prepared.attributes).empty


# ---------------------------------------------------------------- страницы и архитектура

PAGES = discover_pages(PROJECT_ROOT / "app_pages")


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.path.name)
def test_page_contract(page):
    assert page.declared, f"{page.path.name}: объявите PAGE_TITLE и PAGE_ICON после импортов"
    source = page.path.read_text(encoding="utf-8")
    assert "set_page_config" not in source, "st.set_page_config вызывается только в app.py"


def test_page_numbers_are_unique():
    prefixes = [p.path.name.split("_", 1)[0] for p in PAGES]
    assert len(prefixes) == len(set(prefixes)), f"Номера страниц повторяются: {prefixes}"


CORE_PACKAGES = ("data", "features", "models", "evaluation", "monitoring", "visualization")


@pytest.mark.parametrize("package", CORE_PACKAGES)
def test_core_does_not_import_streamlit(package):
    offenders = [
        p.relative_to(PROJECT_ROOT).as_posix()
        for p in (PROJECT_ROOT / "src" / package).rglob("*.py")
        if re.search(r"^\s*(import|from)\s+streamlit", p.read_text(encoding="utf-8"), re.M)
    ]
    assert not offenders, f"Streamlit разрешён только в src/ui/, app.py и app_pages/: {offenders}"
