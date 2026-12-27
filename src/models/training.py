"""Пайплайн обучения и оценки, общий для scripts/train.py и scripts/evaluate.py.

    данные → предобработка → признаки → (метки и разбиение) → fit → метрики → артефакт

Что на чём обучается:
* supervised (XGBoost): проверки из train; признаки на дату каждой проверки;
* unsupervised (Isolation Forest) и правила: срез ВСЕХ абонентов на дату разбиения
  (при разбиении по времени), то есть без данных тестового периода.

Оценка всегда на test-проверках, одинаковая для всех моделей, поэтому их можно сравнивать.
Дополнительно, с метками или без, каждая модель оценивается на внедрённых синтетических
аномалиях (``evaluate_injected``, ключ ``injected`` в metadata.json): это единственная
возможная оценка на реальных данных без результатов проверок.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import PROJECT_ROOT, AppConfig
from src.data import schema as S
from src.data.loader import Dataset, load_dataset
from src.data.preprocessing import PreparedData, prepare
from src.evaluation.injection import Injection, inject_anomalies, recall_by_pattern
from src.evaluation.metrics import evaluate_ranking
from src.evaluation.validation import LabeledExamples, Split, make_examples, split_examples
from src.features.engineering import build_features, feature_descriptions
from src.models.artifacts import library_versions, utc_now
from src.models.base import ModelNotTrainableError, RiskModel
from src.models.predictor import create_model, new_zero_mask, stopped_mask
from src.monitoring.drift import build_profile


def _relative(path: Path | None) -> Path | None:
    if path is None:
        return None
    try:
        return path.relative_to(PROJECT_ROOT)
    except ValueError:
        return path


@dataclass
class InjectedSet:
    """Внедрённые аномалии и признаки на конец данных; общие для всех моделей одного запуска."""

    injection: Injection | None
    snapshot: pd.DataFrame | None
    reason: str = ""  # почему внедрить нельзя (мало месяцев и т. п.)


@dataclass
class PipelineData:
    config: AppConfig
    dataset: Dataset
    prepared: PreparedData
    examples: LabeledExamples | None
    split: Split | None
    test_fraction: float
    injected: InjectedSet | None = field(default=None, repr=False)  # кэш injected_set()

    @property
    def reference_as_of(self) -> pd.Timestamp | None:
        """Дата среза для unsupervised-обучения и эталона мониторинга."""
        return self.split.split_date if self.split is not None else None


@dataclass
class TrainResult:
    model: RiskModel
    metadata: dict[str, Any]
    test_predictions: pd.DataFrame | None


def load_pipeline_data(config: AppConfig, test_fraction: float | None = None) -> PipelineData:
    dataset = load_dataset(config.data)
    prepared = prepare(dataset)
    fraction = config.evaluation.test_fraction if test_fraction is None else test_fraction
    examples, split = None, None
    if dataset.has_labels:
        examples = make_examples(prepared, dataset.inspections)
        split = split_examples(examples, fraction, config.seed)
    return PipelineData(config, dataset, prepared, examples, split, fraction)


def reference_snapshot(data: PipelineData) -> pd.DataFrame:
    """Признаки всех абонентов на дату разбиения (или на конец данных, если меток нет)."""
    snapshot = build_features(
        data.prepared.wide, data.prepared.attributes, as_of=data.reference_as_of
    )
    if data.split is not None and data.examples is not None and data.split.strategy == "subscriber":
        test_subs = set(data.examples.meta.loc[data.split.test_idx, S.SUBSCRIBER_ID])
        snapshot = snapshot.loc[~snapshot.index.isin(test_subs)]
    return snapshot


def training_frame(model: RiskModel, data: PipelineData) -> tuple[pd.DataFrame, pd.Series | None]:
    if model.requires_labels:
        if data.examples is None or data.split is None:
            raise ModelNotTrainableError(
                f"{model.display_name}: в датасете нет результатов проверок с обоими классами."
            )
        idx = data.split.train_idx
        return data.examples.X.loc[idx], data.examples.y.loc[idx]
    return reference_snapshot(data), None


def evaluate_on_test(model: RiskModel, data: PipelineData) -> tuple[dict, pd.DataFrame | None]:
    if data.examples is None or data.split is None:
        return {}, None
    idx = data.split.test_idx
    scores = model.score(data.examples.X.loc[idx])
    y = data.examples.y.loc[idx]
    metrics = evaluate_ranking(y, scores, data.config.evaluation.k_values)
    predictions = data.examples.meta.loc[
        idx, [S.SUBSCRIBER_ID, S.INSPECTION_DATE, S.VIOLATION_LABEL]
    ]
    predictions = predictions.assign(**{S.RISK_SCORE: scores.to_numpy()})
    return metrics, predictions.reset_index(drop=True)


def injected_set(data: PipelineData) -> InjectedSet:
    """Внедрить аномалии (один раз на запуск) и посчитать признаки на конец данных."""
    if data.injected is None:
        ev = data.config.evaluation
        try:
            injection = inject_anomalies(
                data.prepared.wide, ev.injected_share, ev.injected_months, data.config.seed
            )
        except ValueError as exc:
            data.injected = InjectedSet(None, None, str(exc))
        else:
            snapshot = build_features(injection.wide, data.prepared.attributes)
            data.injected = InjectedSet(injection, snapshot)
    return data.injected


def evaluate_injected(model: RiskModel, data: PipelineData) -> dict[str, Any]:
    """Метрики на внедрённых синтетических аномалиях (не на реальных хищениях).

    Оценивается итоговый рейтинг, как в приложении: абоненты без потребления
    (``stopped_mask``) и с новым нулём (``new_zero_mask``) в него не входят и ставятся в конец.
    Пустой словарь, если внедрить нельзя (причина в ``injected_set(data).reason``).
    """
    injected = injected_set(data)
    if injected.injection is None or injected.snapshot is None:
        return {}
    ev, ranking = data.config.evaluation, data.config.ranking
    wide = injected.injection.wide
    stopped = stopped_mask(wide, ranking.stopped_months)
    excluded = stopped | new_zero_mask(wide)
    scores = model.score(injected.snapshot).where(~excluded.reindex(injected.snapshot.index), -1.0)
    labels = injected.injection.labels.reindex(scores.index)
    k = ev.injected_pattern_k if ev.injected_pattern_k is not None else ranking.k
    return {
        "share": ev.injected_share,
        "months": ev.injected_months,
        "start": injected.injection.start.strftime("%Y-%m"),
        "n_stopped": int(stopped.sum()),
        "n_new_zero": int((excluded & ~stopped).sum()),
        **evaluate_ranking(labels, scores, ev.k_values),
        "recall_by_pattern_k": k,
        "recall_by_pattern": recall_by_pattern(injected.injection, scores, k),
    }


def train_model(name: str, data: PipelineData) -> TrainResult:
    config = data.config
    model = create_model(name, config)
    X_train, y_train = training_frame(model, data)
    model.fit(X_train, y_train)

    metrics, test_predictions = evaluate_on_test(model, data)

    snapshot = reference_snapshot(data)
    reference = build_profile(snapshot[model.feature_names_], model.score(snapshot))

    ds = data.dataset
    params = dict(model.params)
    if hasattr(model, "scale_pos_weight_"):
        params["scale_pos_weight_effective"] = model.scale_pos_weight_
    metadata: dict[str, Any] = {
        "model_name": model.name,
        "display_name": model.display_name,
        "model_class": type(model).__name__,
        "trained_at": utc_now(),
        "seed": config.seed,
        "dataset": {
            "name": ds.name,
            "source": config.data.source,
            "is_demo": ds.is_demo,
            "fingerprint": ds.fingerprint(),
            "n_subscribers": ds.n_subscribers,
            "period_start": data.prepared.periods.min(),
            "period_end": data.prepared.last_period,
            "n_inspections": 0 if ds.inspections is None else len(ds.inspections),
            "n_violations": 0
            if ds.inspections is None
            else int(ds.inspections[S.VIOLATION_LABEL].sum()),
        },
        "features": model.feature_names_,
        "feature_descriptions": {
            f: d for f, d in feature_descriptions().items() if f in model.feature_names_
        },
        "params": params,
        "training": {
            "kind": "labeled_inspections" if model.requires_labels else "subscriber_snapshot",
            "n_rows": len(X_train),
            "n_positive": None if y_train is None else int(y_train.sum()),
            "test_fraction": data.test_fraction,
            **(data.split.describe() if data.split is not None else {"strategy": None}),
        },
        "metrics": metrics,
        "injected": evaluate_injected(model, data),
        "reference": reference,
        "reference_as_of": data.reference_as_of,
        "library_versions": library_versions(),
        "config_path": _relative(config.path),
    }
    return TrainResult(model=model, metadata=metadata, test_predictions=test_predictions)
