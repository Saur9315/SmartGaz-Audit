"""Обучить модель(и) и сохранить артефакты в models/<scope>/<model>/.

    python scripts/train.py --model xgboost
    python scripts/train.py --model isolation_forest
    python scripts/train.py --model all
    python scripts/train.py --model all --config configs/sgcc.toml

Streamlit-приложение модели не обучает, только загружает готовые артефакты.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_config
from src.models.artifacts import save_artifact
from src.models.base import ModelNotTrainableError
from src.models.predictor import MODEL_REGISTRY
from src.models.training import injected_set, load_pipeline_data, train_model


def _fmt(value: float | None) -> str:
    return "—" if value is None or value != value else f"{value:.3f}"


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--model", required=True, choices=[*MODEL_REGISTRY, "all"])
    parser.add_argument(
        "--config",
        default=None,
        help="путь к TOML (по умолчанию $SMARTGAS_CONFIG или configs/default.toml)",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    names = list(MODEL_REGISTRY) if args.model == "all" else [args.model]

    print(f"Конфиг: {config.path}")
    data = load_pipeline_data(config)
    ds = data.dataset
    print(
        f"Данные: {ds.name}{' [DEMO DATA]' if ds.is_demo else ''}, абонентов: {ds.n_subscribers}, "
        f"месяцев: {data.prepared.wide.shape[1]}, отпечаток: {ds.fingerprint()}"
    )
    if data.split is not None:
        info = data.split.describe()
        print(
            f"Разбиение: {info['strategy']}, train={info['n_train']}, test={info['n_test']}"
            + (f", граница {info['split_date']}" if info["split_date"] else "")
        )
    else:
        print(
            "Меток нет: обучаются только модели без учителя; метрик на проверках нет, "
            "только на внедрённых аномалиях."
        )

    failed = False
    for name in names:
        try:
            result = train_model(name, data)
        except ModelNotTrainableError as exc:
            print(f"[пропуск] {exc}")
            failed = failed or args.model != "all"
            continue
        out_dir = config.artifacts.scope_dir / name
        save_artifact(out_dir, result.model, result.metadata, result.test_predictions)
        m = result.metadata["metrics"]
        summary = ""
        if m:
            at_k = ", ".join(f"P@{k}={_fmt(v['precision'])}" for k, v in m["at_k"].items())
            summary = f" | PR-AUC={_fmt(m['pr_auc'])}, {at_k}"
        print(f"[ok] {result.model.display_name} → {out_dir.relative_to(ROOT)}{summary}")
        inj = result.metadata["injected"]
        if inj:
            at_k = ", ".join(f"P@{k}={_fmt(v['precision'])}" for k, v in inj["at_k"].items())
            print(f"     на внедрённых аномалиях (не реальные хищения): {at_k}")
    reason = injected_set(data).reason
    if reason:
        print(f"Оценка на внедрённых аномалиях пропущена: {reason}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
