"""Сгенерировать синтетический датасет DEMO DATA в data/sample/.

    python scripts/make_demo_data.py [--subscribers 2000] [--months 48] [--seed 42]

Генерация детерминирована: при одинаковых параметрах файлы получаются одинаковыми.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import schema as S
from src.data.synthetic import generate_demo_data


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--subscribers", type=int, default=2000)
    parser.add_argument("--months", type=int, default=48)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "sample")
    args = parser.parse_args()

    demo = generate_demo_data(n_subscribers=args.subscribers, n_months=args.months, seed=args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    readings_path = args.out / "demo_readings.csv"
    inspections_path = args.out / "demo_inspections.csv"
    demo.readings.to_csv(readings_path, index=False, date_format="%Y-%m-%d")
    demo.inspections.to_csv(inspections_path, index=False, date_format="%Y-%m-%d")

    n_insp = len(demo.inspections)
    n_viol = int(demo.inspections[S.VIOLATION_LABEL].sum())
    print("DEMO DATA сгенерированы (синтетика, не реальные наблюдения):")
    print(
        f"  {readings_path.relative_to(ROOT)}: {len(demo.readings):,} показаний, {args.subscribers} абонентов"
    )
    print(
        f"  {inspections_path.relative_to(ROOT)}: {n_insp} проверок, подтверждено нарушений: {n_viol}"
    )
    print("  Сценарии:", demo.truth["scenario"].value_counts().to_dict())


if __name__ == "__main__":
    main()
