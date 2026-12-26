"""Сохранение и загрузка обученных моделей вместе с метаданными.

Структура артефакта::

    models/<scope>/<model_name>/
        model.joblib          # объект RiskModel (вместе с sklearn/xgboost-моделью внутри)
        metadata.json         # тип, дата, датасет, признаки, гиперпараметры, метрики, seed,
                              # метрики на внедрённых аномалиях (injected),
                              # версии библиотек, эталон для мониторинга
        test_predictions.csv  # score и метки на отложенной выборке (для графиков)

``scope``: ``demo`` для DEMO DATA (коммитится, нужен публичному приложению),
``local`` для реальных данных (в .gitignore).
"""

from __future__ import annotations

import json
import math
import platform
from dataclasses import dataclass, field
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.models.base import RiskModel

MODEL_FILE = "model.joblib"
METADATA_FILE = "metadata.json"
PREDICTIONS_FILE = "test_predictions.csv"

TRACKED_LIBRARIES = ("numpy", "pandas", "scikit-learn", "xgboost", "shap", "joblib")
# Пакеты, от которых зависит формат joblib-файла: при несовпадении версий предупреждаем.
CRITICAL_LIBRARIES = ("scikit-learn", "xgboost")


@dataclass
class TrainedArtifact:
    model: RiskModel
    metadata: dict[str, Any]
    path: Path
    test_predictions: pd.DataFrame | None = None
    warnings: list[str] = field(default_factory=list)

    @property
    def metrics(self) -> dict[str, Any]:
        return self.metadata.get("metrics") or {}

    @property
    def injected(self) -> dict[str, Any]:
        """Метрики на внедрённых синтетических аномалиях; пусто у артефактов старых версий."""
        return self.metadata.get("injected") or {}


def _package_version(name: str) -> str | None:
    # На Linux XGBoost ставится пакетом xgboost-cpu.
    candidates = (name, "xgboost-cpu") if name == "xgboost" else (name,)
    for candidate in candidates:
        try:
            return version(candidate)
        except PackageNotFoundError:
            continue
    return None


def library_versions() -> dict[str, str | None]:
    versions: dict[str, str | None] = {"python": platform.python_version()}
    versions.update({lib: _package_version(lib) for lib in TRACKED_LIBRARIES})
    return versions


def to_jsonable(obj: Any) -> Any:
    """Привести numpy/pandas-типы к JSON; NaN и inf превращаются в null."""
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [to_jsonable(v) for v in obj.tolist()]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, float | np.floating):
        return None if not math.isfinite(float(obj)) else float(obj)
    if isinstance(obj, pd.Timestamp | datetime):
        return obj.isoformat()
    if isinstance(obj, Path):
        return obj.as_posix()
    return obj


def utc_now() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat()


def save_artifact(
    directory: Path,
    model: RiskModel,
    metadata: dict[str, Any],
    test_predictions: pd.DataFrame | None = None,
) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, directory / MODEL_FILE, compress=3)
    with (directory / METADATA_FILE).open("w", encoding="utf-8") as f:
        json.dump(to_jsonable(metadata), f, ensure_ascii=False, indent=2)
    predictions_path = directory / PREDICTIONS_FILE
    if test_predictions is not None:
        test_predictions.to_csv(predictions_path, index=False, date_format="%Y-%m-%d")
    elif predictions_path.exists():
        predictions_path.unlink()
    return directory


def load_artifact(directory: Path) -> TrainedArtifact:
    with (directory / METADATA_FILE).open(encoding="utf-8") as f:
        metadata = json.load(f)

    warnings: list[str] = []
    saved = metadata.get("library_versions", {})
    for lib in CRITICAL_LIBRARIES:
        current = _package_version(lib)
        if saved.get(lib) and saved.get(lib) != current:
            warnings.append(
                f"Модель сохранена с {lib}=={saved[lib]}, установлено {current}. "
                "Переобучите модель: python scripts/train.py --model all"
            )

    model = joblib.load(directory / MODEL_FILE)
    predictions = None
    if (directory / PREDICTIONS_FILE).exists():
        predictions = pd.read_csv(directory / PREDICTIONS_FILE)
    return TrainedArtifact(
        model=model,
        metadata=metadata,
        path=directory,
        test_predictions=predictions,
        warnings=warnings,
    )


def list_artifacts(scope_dir: Path) -> list[str]:
    if not scope_dir.exists():
        return []
    return sorted(p.parent.name for p in scope_dir.glob(f"*/{MODEL_FILE}"))
