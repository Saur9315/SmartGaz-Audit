"""Общие фикстуры: маленький синтетический датасет в памяти (быстро и без файлов)."""

from __future__ import annotations

from dataclasses import replace

import pytest

from src.config import AppConfig, ArtifactsConfig, DataConfig, EvaluationConfig
from src.data.loader import Dataset
from src.data.preprocessing import PreparedData, prepare
from src.data.synthetic import DemoData, generate_demo_data
from src.data.validator import validate_inspections, validate_readings
from src.models.training import PipelineData, load_pipeline_data


@pytest.fixture(scope="session")
def demo() -> DemoData:
    return generate_demo_data(
        n_subscribers=400, n_months=36, inspection_start_month=18, theft_rate=0.15, seed=7
    )


@pytest.fixture(scope="session")
def dataset(demo: DemoData) -> Dataset:
    readings, readings_report = validate_readings(demo.readings)
    inspections, inspections_report = validate_inspections(demo.inspections)
    return Dataset(
        name="test",
        readings=readings,
        inspections=inspections,
        is_demo=True,
        readings_report=readings_report,
        inspections_report=inspections_report,
    )


@pytest.fixture(scope="session")
def prepared(dataset: Dataset) -> PreparedData:
    return prepare(dataset)


@pytest.fixture
def config(tmp_path, demo: DemoData) -> AppConfig:
    """Конфиг на CSV во временной папке; артефакты тоже пишутся туда."""
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    demo.readings.to_csv(data_dir / "readings.csv", index=False)
    demo.inspections.to_csv(data_dir / "inspections.csv", index=False)
    return AppConfig(
        seed=42,
        data=DataConfig(
            source="demo",
            readings_path=data_dir / "readings.csv",
            inspections_path=data_dir / "inspections.csv",
            is_demo=True,
        ),
        evaluation=EvaluationConfig(k_values=(5, 10), test_fraction=0.3),
        artifacts=ArtifactsConfig(dir=tmp_path / "models", scope="test"),
        models={"xgboost": {"n_estimators": 50}, "isolation_forest": {"n_estimators": 50}},
    )


@pytest.fixture
def pipeline_data(config: AppConfig) -> PipelineData:
    return load_pipeline_data(config)


@pytest.fixture
def unlabeled_config(config: AppConfig) -> AppConfig:
    return replace(config, data=replace(config.data, inspections_path=None))
