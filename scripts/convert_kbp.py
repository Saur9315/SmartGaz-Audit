"""Сконвертировать выгрузку КБП (Excel, формы 310 и 501) в обезличенный Parquet.

    python scripts/convert_kbp.py
    python scripts/convert_kbp.py --source "/путь/к/папке с 310 КБП и 501 КБП"

По умолчанию:
- исходники: data/raw/kbp/ (внутри папки «310 КБП» и «501 КБП», как в архивах);
- результат: data/processed/kbp/ — readings.parquet, subscribers.parquet, files.csv, report.md;
- таблица соответствий «лицевой счёт → код»: data/raw/kbp/id_map.csv.

Раздавать команде можно только папку data/processed/kbp/. Таблица соответствий и
исходники остаются у владельца данных: обе папки в .gitignore.
Нужен пакет python-calamine (есть в requirements-dev.txt).
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.kbp.convert import ConversionError, convert


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--source", type=Path, default=ROOT / "data" / "raw" / "kbp")
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "processed" / "kbp")
    parser.add_argument("--id-map", type=Path, default=ROOT / "data" / "raw" / "kbp" / "id_map.csv")
    parser.add_argument(
        "--jobs", type=int, default=min(4, os.cpu_count() or 1), help="параллельных процессов"
    )
    args = parser.parse_args()

    started = time.monotonic()

    def progress(done: int, total: int) -> None:
        if done % 50 == 0 or done == total:
            print(f"  прочитано файлов: {done}/{total}", flush=True)

    print(f"Исходники: {args.source}")
    try:
        result = convert(args.source, args.out, args.id_map, jobs=args.jobs, progress=progress)
    except (FileNotFoundError, ConversionError) as exc:
        print(f"Ошибка: {exc}", file=sys.stderr)
        return 1

    files = result.files
    excluded = int((files["status"] == "исключён").sum())

    def n(value: int) -> str:
        return f"{value:,}".replace(",", " ")

    readings, subscribers = result.readings, result.subscribers
    print(
        f"Готово за {time.monotonic() - started:.0f} с: файлов {len(files)}, исключено {excluded}."
    )
    print(
        f"  readings.parquet:    {n(len(readings)):>10} строк, "
        f"{n(readings['subscriber_id'].nunique())} абонентов"
    )
    print(
        f"  subscribers.parquet: {n(len(subscribers)):>10} строк, "
        f"{n(subscribers['subscriber_id'].nunique())} абонентов"
    )
    print(f"Отчёт: {args.out / 'report.md'}")
    print(f"Таблица соответствий (не раздавать): {args.id_map}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
