"""Загрузка конфигурации проекта из TOML (configs/*.toml).

Конфиг выбирается так (по приоритету):
1. явный путь в ``load_config(path)`` (флаг ``--config`` у скриптов);
2. переменная окружения ``SMARTGAS_CONFIG``;
3. ``configs/default.toml``.

Приложение Streamlit без ``SMARTGAS_CONFIG`` предлагает выбрать любой конфиг, чьи данные
есть на этом компьютере (``available_configs``): локально с реальными данными они
выбираются по умолчанию, а на Streamlit Cloud их файлов нет и остаётся демо.

Относительные пути внутри конфига считаются от корня репозитория.
"""

from __future__ import annotations

import math
import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = PROJECT_ROOT / "configs"
DEFAULT_CONFIG_PATH = CONFIG_DIR / "default.toml"
CONFIG_ENV_VAR = "SMARTGAS_CONFIG"


@dataclass(frozen=True)
class DataConfig:
    source: str = "demo"
    readings_path: Path = PROJECT_ROOT / "data" / "sample" / "demo_readings.csv"
    inspections_path: Path | None = None
    is_demo: bool = True
    column_mapping: dict[str, str] = field(default_factory=dict)
    inspections_column_mapping: dict[str, str] = field(default_factory=dict)
    title: str = ""  # название источника в интерфейсе («Демо», «КБП (реальные данные)»)
    confidential: bool = False  # реальные данные: приложение напоминает о конфиденциальности


@dataclass(frozen=True)
class RankingConfig:
    k: int = 60  # выездов в месяц (docs/business_case.md)
    high_risk_quantile: float = 0.95
    medium_risk_quantile: float = 0.80
    # Абоненты без потребления (ноль или нет данных) столько последних месяцев подряд уходят из
    # рейтинга хищений в отдельный список «Нет потребления». 0 — правило выключено.
    stopped_months: int = 3
    # Список на выезд (src/models/visits.py, docs/business_case.md, Т1–Т2).
    # Доля случайных выездов в бюджете K: при K = 60 это 54 по списку и 6 случайных.
    random_share: float = 0.1
    # Проверенных за столько последних месяцев случайно не выбираем.
    recheck_months: int = 6
    # Окно оценки недоучтённого газа, месяцев.
    shortfall_months: int = 12
    # Цена газа, тенге за м³ без НДС. None — тариф не подтверждён, суммы в тенге не показываются.
    gas_price_tenge_per_m3: float | None = None

    def __post_init__(self) -> None:
        if self.gas_price_tenge_per_m3 is not None and (
            not math.isfinite(self.gas_price_tenge_per_m3) or self.gas_price_tenge_per_m3 <= 0
        ):
            raise ValueError("gas_price_tenge_per_m3 must be positive and finite")


@dataclass(frozen=True)
class EvaluationConfig:
    k_values: tuple[int, ...] = (10, 25, 50)
    test_fraction: float = 0.3
    # Оценка на внедрённых аномалиях (src/evaluation/injection.py): доля абонентов и окно в месяцах.
    injected_share: float = 0.01
    injected_months: int = 12
    # Historical benchmark cutoff; None follows the operational ranking budget.
    injected_pattern_k: int | None = None

    def __post_init__(self) -> None:
        if self.injected_pattern_k is not None and self.injected_pattern_k <= 0:
            raise ValueError("injected_pattern_k must be positive")


@dataclass(frozen=True)
class ArtifactsConfig:
    dir: Path = PROJECT_ROOT / "models"
    scope: str = "demo"

    @property
    def scope_dir(self) -> Path:
        return self.dir / self.scope


@dataclass(frozen=True)
class AppConfig:
    seed: int = 42
    data: DataConfig = field(default_factory=DataConfig)
    ranking: RankingConfig = field(default_factory=RankingConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    artifacts: ArtifactsConfig = field(default_factory=ArtifactsConfig)
    models: dict[str, dict[str, Any]] = field(default_factory=dict)
    path: Path | None = None

    def model_params(self, name: str) -> dict[str, Any]:
        """Гиперпараметры модели из секции ``[models.<name>]`` (копия)."""
        return dict(self.models.get(name, {}))


def _resolve(path: str | None) -> Path | None:
    if path is None:
        return None
    p = Path(path)
    return p if p.is_absolute() else PROJECT_ROOT / p


def resolve_config_path(path: str | Path | None = None) -> Path:
    if path is None:
        path = os.environ.get(CONFIG_ENV_VAR) or DEFAULT_CONFIG_PATH
    p = Path(path)
    return p if p.is_absolute() else PROJECT_ROOT / p


def load_config(path: str | Path | None = None) -> AppConfig:
    """Прочитать конфиг и вернуть неизменяемый ``AppConfig``."""
    config_path = resolve_config_path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"Конфиг не найден: {config_path}")
    with config_path.open("rb") as f:
        raw = tomllib.load(f)

    data_raw = raw.get("data", {})
    readings_path = _resolve(data_raw.get("readings_path"))
    data = DataConfig(
        source=data_raw.get("source", "demo"),
        readings_path=readings_path or DataConfig().readings_path,
        inspections_path=_resolve(data_raw.get("inspections_path")),
        is_demo=bool(data_raw.get("is_demo", False)),
        column_mapping=dict(data_raw.get("column_mapping", {})),
        inspections_column_mapping=dict(data_raw.get("inspections_column_mapping", {})),
        title=str(data_raw.get("title", "")),
        confidential=bool(data_raw.get("confidential", False)),
    )

    ranking = RankingConfig(**raw.get("ranking", {}))

    eval_raw = dict(raw.get("evaluation", {}))
    if "k_values" in eval_raw:
        eval_raw["k_values"] = tuple(int(k) for k in eval_raw["k_values"])
    evaluation = EvaluationConfig(**eval_raw)

    art_raw = raw.get("artifacts", {})
    artifacts = ArtifactsConfig(
        dir=_resolve(art_raw.get("dir")) or ArtifactsConfig().dir,
        scope=art_raw.get("scope", "demo"),
    )

    return AppConfig(
        seed=int(raw.get("seed", 42)),
        data=data,
        ranking=ranking,
        evaluation=evaluation,
        artifacts=artifacts,
        models={name: dict(params) for name, params in raw.get("models", {}).items()},
        path=config_path,
    )


def available_configs(config_dir: Path | None = None) -> list[Path]:
    """Конфиги, чьи данные есть на этом компьютере: сначала реальные, затем демо.

    Битые конфиги и конфиги без файла данных пропускаются.
    """
    directory = config_dir or CONFIG_DIR
    found: list[tuple[bool, str, Path]] = []
    for path in sorted(directory.glob("*.toml")):
        try:
            cfg = load_config(path)
        except (OSError, ValueError, TypeError, tomllib.TOMLDecodeError):
            continue
        if cfg.data.readings_path.exists():
            found.append((cfg.data.is_demo, path.name, path))
    return [path for *_, path in sorted(found)]
