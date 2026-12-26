"""Оценить сохранённые модели на отложенной выборке и проверить воспроизводимость.

    python scripts/evaluate.py --model xgboost
    python scripts/evaluate.py --model all

Скрипт заново строит признаки и разбиение (с теми же test_fraction и seed, что при
обучении), считает метрики и сверяет их с metadata.json. Если всё совпадает,
эксперимент воспроизводим.

Метрики на внедрённых синтетических аномалиях (src/evaluation/injection.py) считаются
и сверяются для всех моделей, в том числе на данных без меток.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd

from src.config import load_config
from src.evaluation.metrics import metrics_table
from src.models.artifacts import to_jsonable
from src.models.predictor import MODEL_REGISTRY, load_trained
from src.models.training import evaluate_injected, evaluate_on_test, load_pipeline_data


def _same(a: object, b: object) -> bool:
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, int | float) and isinstance(b, int | float):
        return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12)
    a = None if isinstance(a, float) and math.isnan(a) else a
    b = None if isinstance(b, float) and math.isnan(b) else b
    return a == b


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--model", required=True, choices=[*MODEL_REGISTRY, "all"])
    parser.add_argument("--config", default=None)
    args = parser.parse_args()

    config = load_config(args.config)
    names = list(MODEL_REGISTRY) if args.model == "all" else [args.model]
    artifacts = {n: a for n in names if (a := load_trained(config, n)) is not None}
    if not artifacts:
        print(
            f"Нет обученных моделей в {config.artifacts.scope_dir}. Сначала: python scripts/train.py --model all"
        )
        return 1

    fractions = {a.metadata["training"].get("test_fraction") for a in artifacts.values()}
    data = load_pipeline_data(
        config, test_fraction=fractions.pop() if len(fractions) == 1 else None
    )
    fingerprint = data.dataset.fingerprint()

    results, injected, ok = {}, {}, True
    for name, artifact in artifacts.items():
        for w in artifact.warnings:
            print(f"[внимание] {w}")
        if artifact.metadata["dataset"]["fingerprint"] != fingerprint:
            print(
                f"[внимание] {name}: обучена на другой версии данных ({artifact.metadata['dataset']['fingerprint']} ≠ {fingerprint})."
            )
        inj = to_jsonable(evaluate_injected(artifact.model, data))
        if inj and not artifact.injected:
            print(
                f"{name}: в metadata.json нет оценки на внедрённых аномалиях — переобучите модель."
            )
        elif inj:
            injected[artifact.model.display_name] = inj
            same = _same(inj, artifact.injected)
            ok = ok and same
            print(
                f"{name}: внедрённые аномалии {'совпадают с metadata.json ✓' if same else 'НЕ совпадают с metadata.json ✗'}"
            )
        metrics, _ = evaluate_on_test(artifact.model, data)
        if not metrics:
            print(f"{name}: нет меток, оценка на проверках невозможна.")
            continue
        results[artifact.model.display_name] = metrics
        same = _same(metrics, artifact.metrics)
        ok = ok and same
        print(
            f"{name}: метрики {'совпадают с metadata.json ✓' if same else 'НЕ совпадают с metadata.json ✗'}"
        )

    if results:
        first = next(iter(results.values()))
        print(
            f"\nTest: {first['n']} проверок, нарушений {first['n_positive']} (доля {first['base_rate']:.1%})\n"
        )
        with pd.option_context("display.float_format", "{:.3f}".format, "display.width", 200):
            print(metrics_table(results).T.to_string())
    if injected:
        first = next(iter(injected.values()))
        print(
            f"\nВнедрённые аномалии (синтетические, не реальные хищения): {first['n_positive']} "
            f"из {first['n']} абонентов, окно {first['months']} мес. с {first['start']}\n"
        )
        with pd.option_context("display.float_format", "{:.3f}".format, "display.width", 200):
            print(metrics_table(injected).T.to_string())
    return 0 if ok else 2


if __name__ == "__main__":
    sys.exit(main())
