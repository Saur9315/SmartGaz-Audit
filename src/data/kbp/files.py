"""Файлы выгрузки КБП: форма, регион и месяц по пути, даты из шапки отчёта.

Названиям файлов доверять нельзя (в них встречаются чужой год, опечатки, казахские
буквы), поэтому:

- месяц берётся из папки (``310 2024/Январь 2024``, ``501 КБП/2026/Январь``), а в
  папках городов (``310 Астана/2024``) — из имени файла;
- регион — из имени файла, с учётом сокращений («КЗО», «Талдык», «КРГ»);
- в шапке ищутся только даты (период ведомости, дата отчёта, дата формирования).
  Прочий текст шапки (там бывают ФИО сотрудников) не сохраняется.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from src.data.kbp.layout import cell_text, norm

FORMS = ("310", "501")
EXCEL_SUFFIXES = {".xls", ".xlsx"}

_KAZ = str.maketrans("әғқңөұүһі", "агкноуухи")
# Подстрока в нормализованном имени файла → регион. Порядок важен: первое совпадение.
REGION_KEYS = (
    ("актау", "Актау"),
    ("актоб", "Актобе"),
    ("алмат", "Алматы"),
    ("астан", "Астана"),
    ("атыра", "Атырау"),
    ("караг", "Караганда"),
    ("крг", "Караганда"),
    ("кар.", "Караганда"),
    ("кар ", "Караганда"),
    ("костан", "Костанай"),
    ("кызыл", "Кызылорда"),
    ("кзо", "Кызылорда"),
    ("орал", "Орал"),
    ("уральск", "Орал"),
    ("зко", "Орал"),
    ("талд", "Талдыкорган"),
    ("тадык", "Талдыкорган"),
    ("тараз", "Тараз"),
    ("турк", "Туркестан"),
    ("шымк", "Шымкент"),
    ("зайс", "Зайсан"),
)
MONTH_KEYS = (
    ("янв", 1),
    ("фев", 2),
    ("мар", 3),
    ("апр", 4),
    ("май", 5),
    ("мая", 5),
    ("июн", 6),
    ("июл", 7),
    ("авг", 8),
    ("сен", 9),
    ("окт", 10),
    ("ктяб", 10),
    ("ноя", 11),
    ("дек", 12),
)
_DATE_RE = re.compile(r"(\d{2})\.(\d{2})\.(\d{4})")


def _plain(text: str) -> str:
    return norm(text).translate(_KAZ)


def region_from_name(name: str) -> str | None:
    """Регион по имени файла (казахские буквы, сокращения и частые опечатки)."""
    text = _plain(Path(name).stem) + " "
    return next((region for key, region in REGION_KEYS if key in text), None)


def month_from_text(text: str) -> int | None:
    t = _plain(text)
    return next((m for key, m in MONTH_KEYS if key in t), None)


def year_from_parts(parts: tuple[str, ...]) -> int | None:
    year = None
    for part in parts:
        found = re.findall(r"20\d{2}", part)
        if found:
            year = int(found[-1])
    return year


@dataclass(frozen=True)
class SourceFile:
    path: Path
    relative: str  # путь от корня выгрузки: только папки и имя файла, без данных
    form: str  # "310" | "501"
    region: str | None
    folder_period: pd.Period | None  # месяц по папке


def describe(path: Path, root: Path) -> SourceFile:
    rel = path.relative_to(root)
    top = rel.parts[0]
    form = next((f for f in FORMS if top.startswith(f)), "")
    folders = rel.parts[:-1]
    year = year_from_parts(folders)
    month = month_from_text(folders[-1]) if folders else None
    if month is None:  # папки городов: 310 Астана/2024/Астана январь 2024.xlsx
        month = month_from_text(rel.name)
    period = pd.Period(year=year, month=month, freq="M") if year and month else None
    return SourceFile(path, rel.as_posix(), form, region_from_name(rel.name), period)


def discover(root: Path) -> list[SourceFile]:
    """Все Excel-файлы форм 310 и 501 под ``root`` (папки «310 КБП», «501 КБП»)."""
    if not root.exists():
        raise FileNotFoundError(f"Папка с выгрузкой не найдена: {root}")
    files = [
        describe(p, root)
        for p in sorted(root.rglob("*"))
        if p.suffix.lower() in EXCEL_SUFFIXES and not p.name.startswith("~$")
    ]
    files = [f for f in files if f.form]
    if not files:
        raise FileNotFoundError(
            f"В {root} нет Excel-файлов в папках форм {', '.join(FORMS)} "
            "(ожидаются папки вида «310 КБП» и «501 КБП»)."
        )
    return files


@dataclass(frozen=True)
class HeaderDates:
    """Даты из шапки отчёта (верхние строки до таблицы)."""

    period_start: pd.Timestamp | None = None  # «… от 01.01.2024 по 31.01.2024»
    report_date: pd.Timestamp | None = None  # «Дата отчета: 31.01.2024»
    generated: pd.Timestamp | None = None  # «Отчёт сформирован: …, в 12.02.2024 …»


def header_dates(raw: pd.DataFrame, max_rows: int = 8) -> HeaderDates:
    found: dict[str, pd.Timestamp] = {}
    for row in raw.head(max_rows).itertuples(index=False):
        for value in row:
            text = cell_text(value)
            match = _DATE_RE.search(text)
            if not match:
                continue
            day, month, year = (int(x) for x in match.groups())
            try:
                date = pd.Timestamp(year=year, month=month, day=day)
            except ValueError:
                continue
            low = text.lower()
            if " от " in f" {low}" and " по " in low:
                found.setdefault("period_start", date)
            elif "дата отчета" in low or "дата отчёта" in low:
                found.setdefault("report_date", date)
            elif "сформирован" in low or low.startswith("("):
                found.setdefault("generated", date)
    return HeaderDates(**found)


def snapshot_period(report_date: pd.Timestamp) -> pd.Period:
    """Месяц, на конец которого снят реестр: «01.02» и «31.01» — это состояние на конец января."""
    period = report_date.to_period("M")
    return period - 1 if report_date.day < 15 else period
