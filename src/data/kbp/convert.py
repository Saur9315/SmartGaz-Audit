"""Конвейер конвертации КБП: Excel → обезличенный Parquet и отчёт о качестве выгрузки.

Шаги:

1. найти файлы и определить форму, регион и месяц (``files``);
2. разобрать каждый лист (``forms``) и прочитать даты из шапки;
3. исключить проблемные файлы: незаконченный месяц, данные другого региона, копии и
   второй файл за тот же месяц;
4. свернуть строки до «абонент × месяц»;
5. заменить лицевые счета кодами ``KBP-000001``. Таблица соответствий пишется отдельно
   (по умолчанию в ``data/raw/kbp/``) и в выходную папку не попадает;
6. записать ``readings.parquet`` (форма 310), ``subscribers.parquet`` (форма 501),
   ``files.csv`` (судьба каждого файла) и ``report.md`` (сводка без персональных данных).
"""

from __future__ import annotations

import hashlib
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import pandas as pd

from src.data.kbp.files import SourceFile, discover, header_dates, snapshot_period
from src.data.kbp.forms import (
    DATES_501,
    NUMERIC_310,
    NUMERIC_501,
    SEALS_501,
    TEXT_310,
    TEXT_501,
    parse_310,
    parse_501,
)

ID_PREFIX = "KBP-"
# Реестр 501, датированный дальше месяца от своей папки, считаем выгрузкой не за тот период.
MAX_SNAPSHOT_SHIFT = 1
# Файл с числом строк меньше этой доли от медианы региона помечается в отчёте.
SMALL_FILE_SHARE = 0.5
# Ведомость считается выгруженной за длинный период, если потребление тех же абонентов
# в INFLATION_RATIO раз выше, чем в этот месяц других лет (по медиане, от INFLATION_MIN_N пар).
INFLATION_RATIO = 5.0
INFLATION_MIN_N = 50
READINGS_FILE = "readings.parquet"
SUBSCRIBERS_FILE = "subscribers.parquet"
KEY = ["region", "account", "period"]

# Описание выходных столбцов (для отчёта и для специалиста по данным).
COLUMN_DESCRIPTIONS = {
    "subscriber_id": "Обезличенный код абонента (лицевой счёт заменён)",
    "region": "Регион (по имени файла выгрузки)",
    "period": "Месяц (первое число)",
    "consumption_m3": "Поставка газа / начислено за месяц, м³",
    "charged_tenge": "Начислено за газ, тенге",
    "recalc_m3": "Перерасчёт, м³ (только шаблон Алматы)",
    "recalc_tenge": "Перерасчёт, тенге (только шаблон Алматы)",
    "paid_tenge": "Оплата за месяц, тенге",
    "prepayment_tenge": "Предоплата, тенге",
    "payment_correction_tenge": "Корректировки в оплате, тенге (смысл уточняется)",
    "saldo_correction_tenge": "Корректировка сальдо (списания), тенге",
    "penalty_tenge": "Пеня, тенге",
    "state_duty_tenge": "Госпошлина, тенге",
    "saldo_start_tenge": "Сальдо на начало месяца, тенге (плюс = долг)",
    "saldo_end_tenge": "Сальдо на конец месяца, тенге (плюс = долг)",
    "funding_source": "Источник финансирования",
    "n_meters": "Сколько строк (приборов учёта) у счёта в реестре",
    "activity_type": "Вид деятельности",
    "account_opened": "Дата открытия лицевого счёта (самая ранняя)",
    "last_disconnection": "Дата последнего отключения",
    "meter_manufactured": "Дата изготовления прибора учёта (самая ранняя)",
    "kp_date": "Дата КП (смысл уточняется; самая поздняя)",
    "meter_installed": "Дата установки/снятия прибора учёта (самая поздняя)",
    "mpu_date": "Дата МПУ (смысл уточняется; самая поздняя)",
    "itd_date": "Дата ИТД (самая поздняя)",
    "meter_location": "Место установки прибора учёта",
    "meter_type": "Тип прибора учёта",
    "thermo_compensator": "Термокомпенсатор",
    "meter_state": "Состояние прибора учёта",
    "heating": "Отопительные приборы, шт. (сумма по строкам счёта)",
    "stove": "Плиты, шт.",
    "water_heater": "Колонки, шт.",
    "last_kp": "Последнее контрольное показание (по первому прибору)",
    "seal_pipes": "Доля приборов с пломбой между патрубками",
    "seal_screen": "Доля приборов с пломбой на экране",
    "seal_counter": "Доля приборов с пломбой табло счётного механизма",
    "seal_kro": "Доля приборов с пломбой-лейблом КРО",
}


class ConversionError(ValueError):
    """Ошибка настройки конвертации (понятная пользователю, без трассировки)."""


@dataclass
class FileResult:
    """Итог по одному файлу: строки абонентов, месяц и судьба файла."""

    file: SourceFile
    period: pd.Period | None
    rows: pd.DataFrame
    notes: list[str] = field(default_factory=list)  # замечания; файл при этом используется
    excluded: str | None = None  # причина исключения; None = файл используется
    fingerprint: str = ""

    @property
    def used(self) -> bool:
        return self.excluded is None


def read_sheet(path: Path) -> pd.DataFrame:
    """Первый лист Excel как есть, без шапки (xls и xlsx читаются одним движком calamine)."""
    return pd.read_excel(path, header=None, engine="calamine")


def fingerprint(rows: pd.DataFrame) -> str:
    """Отпечаток содержимого: одинаковый у файлов-копий."""
    if rows.empty:
        return ""
    hashed = pd.util.hash_pandas_object(rows.reset_index(drop=True), index=False)
    return hashlib.sha1(hashed.to_numpy().tobytes()).hexdigest()[:16]


def assess(sf: SourceFile, raw: pd.DataFrame) -> FileResult:
    """Разобрать лист, определить месяц и отметить очевидные проблемы файла."""
    parsed = (parse_310 if sf.form == "310" else parse_501)(raw)
    result = FileResult(sf, sf.folder_period, parsed.rows)
    if parsed.rows.empty:
        result.excluded = parsed.issues[0] if parsed.issues else "нет строк абонентов"
        return result
    result.fingerprint = fingerprint(parsed.rows)
    result.notes.extend(parsed.issues)

    dates = header_dates(raw)
    folder = sf.folder_period
    if sf.form == "310":
        if dates.period_start is not None:
            inner = dates.period_start.to_period("M")
            if folder is not None and inner != folder:
                result.notes.append(f"в шапке период {inner}, папка {folder}: взят период из шапки")
            result.period = inner
        if dates.generated is not None and result.period is not None:
            last_day = result.period.end_time.normalize()
            if dates.generated < last_day:
                result.excluded = (
                    f"выгружен {dates.generated:%d.%m.%Y}, до конца месяца {result.period}: "
                    "месяц неполный"
                )
    elif dates.report_date is not None:
        inner = snapshot_period(dates.report_date)
        shift = (inner - folder).n if folder is not None else 0
        if abs(shift) > MAX_SNAPSHOT_SHIFT:
            result.excluded = (
                f"реестр на {dates.report_date:%d.%m.%Y}, а папка {folder}: "
                "похоже на выгрузку не за тот период"
            )
        elif shift:
            result.notes.append(
                f"реестр на {dates.report_date:%d.%m.%Y} отнесён к {inner} (папка {folder})"
            )
        result.period = inner

    if result.excluded is None and sf.region is None:
        result.excluded = "регион не определён по имени файла"
    if result.excluded is None and result.period is None:
        result.excluded = "месяц не определён ни по папке, ни по имени файла"
    return result


def process_file(sf: SourceFile) -> FileResult:
    try:
        raw = read_sheet(sf.path)
    except Exception as exc:  # битый файл не должен останавливать конвертацию
        return FileResult(sf, sf.folder_period, pd.DataFrame(), excluded=f"не читается: {exc}")
    return assess(sf, raw)


def check_regions(results: Sequence[FileResult]) -> None:
    """Исключить файлы, в которых лежат данные другого региона (по пересечению счетов)."""
    index: dict[str, dict[str, Counter]] = defaultdict(lambda: defaultdict(Counter))
    used = [r for r in results if r.used]
    for r in used:
        for account in set(r.rows["account"]):
            index[r.file.form][account][r.file.region] += 1
    for r in used:
        accounts = set(r.rows["account"])
        own, others = 0, Counter[str]()
        for account in accounts:
            regions = index[r.file.form][account]
            own += regions[r.file.region] > 1  # счёт встречается и в других файлах региона
            others.update(reg for reg in regions if reg != r.file.region)
        if not others:
            continue
        region, count = others.most_common(1)[0]
        own_share, other_share = own / len(accounts), count / len(accounts)
        if other_share >= 0.5 and other_share > own_share + 0.2:
            r.excluded = f"похоже на данные региона {region} ({other_share:.0%} счетов оттуда)"


def flag_small_files(results: Sequence[FileResult]) -> None:
    """Пометить файлы, где строк сильно меньше, чем в соседних месяцах (неполная выгрузка?)."""
    by_region: dict[tuple, list[FileResult]] = defaultdict(list)
    for r in results:
        if r.used and r.period is not None:
            by_region[(r.file.form, r.file.region)].append(r)
    for group in by_region.values():
        for r in group:
            assert r.period is not None
            near = [
                len(o.rows)
                for o in group
                if o is not r and o.period is not None and abs((o.period - r.period).n) <= 2
            ]
            if not near:
                continue
            reference = float(pd.Series(near).median())
            if len(r.rows) < SMALL_FILE_SHARE * reference:
                r.notes.append(
                    f"строк абонентов {len(r.rows)}, в соседних месяцах около {reference:.0f}: "
                    "возможно, выгрузка неполная"
                )


def _preference(r: FileResult) -> tuple:
    # Лучше файл, чей месяц совпал с папкой; затем — где больше строк.
    return (r.period == r.file.folder_period, len(r.rows), r.file.relative)


def resolve_duplicates(results: Sequence[FileResult]) -> None:
    """Копии одного файла и несколько файлов за один регион и месяц: оставить один."""
    by_print: dict[str, list[FileResult]] = defaultdict(list)
    for r in results:
        if r.used and r.fingerprint:
            by_print[r.fingerprint].append(r)
    for group in by_print.values():
        keeper = max(group, key=_preference)
        for r in group:
            if r is not keeper:
                r.excluded = f"копия файла {keeper.file.relative}"

    by_month: dict[tuple, list[FileResult]] = defaultdict(list)
    for r in results:
        if r.used:
            by_month[(r.file.form, r.file.region, r.period)].append(r)
    for group in by_month.values():
        keeper = max(group, key=_preference)
        for r in group:
            if r is not keeper:
                r.excluded = f"второй файл за тот же регион и месяц ({keeper.file.relative})"


def _stack(results: Sequence[FileResult], form: str) -> pd.DataFrame:
    parts = []
    for r in results:
        if r.used and r.file.form == form:
            assert r.period is not None
            parts.append(r.rows.assign(region=r.file.region, period=r.period.to_timestamp()))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=KEY)


def aggregate_310(results: Sequence[FileResult]) -> pd.DataFrame:
    """Ведомость: одна строка на абонента и месяц (несколько договоров суммируются)."""
    rows = _stack(results, "310")
    agg: dict[str, tuple[str, str] | str] = {c: "sum" for c in NUMERIC_310 if c in rows}
    agg.update({c: "first" for c in TEXT_310 if c in rows})
    grouped = rows.groupby(KEY, sort=True)
    out = grouped.agg({c: f for c, f in agg.items()})
    # sum по одним NaN даёт 0: возвращаем NaN, если столбца не было в шаблоне
    present = grouped[[c for c in NUMERIC_310 if c in rows]].count()
    out[present.columns] = out[present.columns].where(present > 0)
    # Неполный расход по договорам нельзя выдавать за полный месячный итог.
    if "consumption_m3" in present:
        out["consumption_m3"] = out["consumption_m3"].where(
            present["consumption_m3"].eq(grouped.size())
        )
    return out.reset_index()


def aggregate_501(results: Sequence[FileResult]) -> pd.DataFrame:
    """Реестр: одна строка на абонента и месяц; несколько приборов учёта сворачиваются."""
    rows = _stack(results, "501")
    if rows.empty:
        return rows
    earliest = {"account_opened", "meter_manufactured"}
    spec: dict[str, tuple[str, str]] = {"n_meters": ("account", "size")}
    for c in DATES_501:
        spec[c] = (c, "min" if c in earliest else "max")
    for c in TEXT_501:
        spec[c] = (c, "first")
    for c in NUMERIC_501:
        spec[c] = (c, "first" if c == "last_kp" else "sum")
    for c in SEALS_501:
        rows[c] = rows[c].astype(float)
        spec[c] = (c, "mean")
    out = rows.groupby(KEY, sort=True).agg(**spec)
    present = rows.groupby(KEY, sort=True)[[c for c in NUMERIC_501 if c != "last_kp"]].count()
    out[present.columns] = out[present.columns].where(present > 0)
    return out.reset_index()


def assign_ids(keys: pd.DataFrame, id_map_path: Path) -> pd.DataFrame:
    """Коды абонентов: прежние из таблицы соответствий, новым — следующие номера."""
    columns = ["region", "account", "subscriber_id"]
    if id_map_path.exists():
        existing = pd.read_csv(id_map_path, dtype=str)[columns]
    else:
        existing = pd.DataFrame(columns=columns, dtype=str)
    unique = keys[["region", "account"]].drop_duplicates()
    merged = unique.merge(existing, on=["region", "account"], how="left")
    new = merged[merged["subscriber_id"].isna()].sort_values(["region", "account"])
    numbers = existing["subscriber_id"].str.removeprefix(ID_PREFIX).astype(int)
    start = int(numbers.max()) + 1 if len(numbers) else 1
    new = new.assign(subscriber_id=[f"{ID_PREFIX}{n:06d}" for n in range(start, start + len(new))])
    mapping = pd.concat([existing, new], ignore_index=True).astype(str)
    id_map_path.parent.mkdir(parents=True, exist_ok=True)
    mapping.to_csv(id_map_path, index=False)
    return mapping


def anonymize(table: pd.DataFrame, mapping: pd.DataFrame) -> pd.DataFrame:
    out = table.merge(mapping, on=["region", "account"], how="left", validate="many_to_one")
    assert out["subscriber_id"].notna().all(), "у каждого счёта должен быть код"
    first = ["subscriber_id", "region", "period"]
    return out[first + [c for c in out.columns if c not in (*first, "account")]]


def saldo_continuity(readings: pd.DataFrame, id_col: str = "subscriber_id") -> pd.DataFrame:
    """Доля абонентов, у которых сальдо на конец месяца = сальдо на начало следующего.

    Низкая доля значит, что файл лежит не в своём месяце или выгружен за другой период.
    """
    columns = ["region", "period", "share", "n"]
    cols = [id_col, "region", "period", "saldo_start_tenge", "saldo_end_tenge"]
    df = readings[cols].dropna(subset=["saldo_start_tenge", "saldo_end_tenge"])
    if df.empty:
        return pd.DataFrame(columns=columns)
    prev = df.assign(period=df["period"] + pd.offsets.MonthBegin(1))
    pair = prev.merge(df, on=[id_col, "region", "period"], suffixes=("_prev", ""))
    pair["match"] = (pair["saldo_end_tenge_prev"] - pair["saldo_start_tenge"]).abs() <= 1.0
    return pair.groupby(["region", "period"])["match"].agg(share="mean", n="size").reset_index()


def year_over_year(readings: pd.DataFrame, id_col: str = "subscriber_id") -> pd.DataFrame:
    """Медиана отношения потребления абонента к нему же в тот же месяц других лет.

    Около 1 — норма. Если все абоненты месяца вдруг потребляют в десятки раз больше,
    скорее всего, отчёт выгружен за длинный период, а не за месяц.
    """
    active = readings.loc[readings["consumption_m3"] > 0, [id_col, "region", "period"]]
    active = active.assign(value=readings.loc[active.index, "consumption_m3"])
    parts = []
    for years in (-2, -1, 1, 2):
        other = active[[id_col, "region", "period", "value"]].assign(
            period=active["period"] + pd.DateOffset(years=years)
        )
        parts.append(active.merge(other, on=[id_col, "region", "period"], suffixes=("", "_other")))
    pair = pd.concat(parts, ignore_index=True)
    pair["ratio"] = pair["value"] / pair["value_other"]
    return pair.groupby(["region", "period"])["ratio"].agg(ratio="median", n="size").reset_index()


def check_inflated_months(results: Sequence[FileResult], agg310: pd.DataFrame) -> pd.DataFrame:
    """Исключить ведомости, выгруженные, судя по данным, за длинный период вместо месяца.

    Нужны оба признака: обороты у тех же абонентов в разы выше, чем в этот месяц других
    лет, и сальдо на начало не сходится с концом прошлого месяца. Если только первый —
    месяц остаётся (это может быть реальное событие, например доначисления), с пометкой.
    """
    if agg310.empty:
        return agg310
    yoy = year_over_year(agg310, id_col="account")
    continuity = saldo_continuity(agg310, id_col="account").set_index(["region", "period"])
    files = {
        (r.file.region, r.period.to_timestamp()): r
        for r in results
        if r.used and r.file.form == "310" and r.period is not None
    }
    drop = []
    for row in yoy[(yoy["ratio"] > INFLATION_RATIO) & (yoy["n"] >= INFLATION_MIN_N)].itertuples():
        r = files.get((row.region, row.period))
        if r is None:
            continue
        share = (
            continuity["share"].get((row.region, row.period))
            if (row.region, row.period) in continuity.index
            else None
        )
        text = (
            f"потребление тех же абонентов в {row.ratio:.0f} раз выше, чем в этот месяц других лет"
        )
        if share is not None and share < 0.5:
            r.excluded = (
                f"{text}, а сальдо на начало сошлось с прошлым месяцем лишь у {share:.0%}: "
                "похоже на отчёт за длинный период"
            )
            drop.append((row.region, row.period))
        else:
            r.notes.append(f"{text}; сальдо сходится, проверить (возможно, доначисления)")
    if not drop:
        return agg310
    keys = pd.MultiIndex.from_frame(agg310[["region", "period"]])
    return agg310[~keys.isin(drop)].reset_index(drop=True)


@dataclass
class ConversionResult:
    readings: pd.DataFrame
    subscribers: pd.DataFrame
    files: pd.DataFrame  # судьба каждого файла
    continuity: pd.DataFrame
    report: str


def _files_table(results: Sequence[FileResult]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "file": [r.file.relative for r in results],
            "form": [r.file.form for r in results],
            "region": [r.file.region or "" for r in results],
            "folder_month": [str(r.file.folder_period or "") for r in results],
            "month": [str(r.period or "") for r in results],
            "rows": [len(r.rows) for r in results],
            "status": ["используется" if r.used else "исключён" for r in results],
            "reason": [r.excluded or "" for r in results],
            "notes": ["; ".join(r.notes) for r in results],
        }
    ).sort_values(["form", "region", "month", "file"], ignore_index=True)


def build_report(
    source_name: str,
    files: pd.DataFrame,
    readings: pd.DataFrame,
    subscribers: pd.DataFrame,
    continuity: pd.DataFrame,
) -> str:
    """Сводка в Markdown. Без персональных данных: только папки, имена файлов и агрегаты."""
    lines = [
        "# Конвертация выгрузки КБП",
        "",
        f"Дата конвертации: {datetime.now():%d.%m.%Y %H:%M}. Источник: папка «{source_name}».",
        "",
        "Лицевые счета заменены кодами `KBP-…`; наименования, БИН/ИИН, телефоны, email, адреса,",
        "номера договоров и приборов учёта в выходные таблицы не попадают.",
        "",
        "## Итог",
        "",
        "| Форма | Файлов | Использовано | Исключено | Строк (абонент × месяц) | Абонентов | Период |",
        "|---|---|---|---|---|---|---|",
    ]
    for form, table in (("310", readings), ("501", subscribers)):
        f = files[files["form"] == form]
        used = int((f["status"] == "используется").sum())
        period = (
            f"{table['period'].min():%Y-%m} … {table['period'].max():%Y-%m}" if len(table) else "—"
        )
        n_subs = table["subscriber_id"].nunique() if len(table) else 0
        lines.append(
            f"| {form} | {len(f)} | {used} | {len(f) - used} | {len(table):,} | {n_subs:,} | "
            f"{period} |".replace(",", " ")
        )

    lines += ["", "## Пропуски: регион × месяц без данных", ""]
    for form, table in (("310", readings), ("501", subscribers)):
        if table.empty:
            continue
        months = pd.period_range(table["period"].min(), table["period"].max(), freq="M")
        have = table.groupby("region")["period"].apply(lambda s: set(s.dt.to_period("M")))
        gaps = {
            reg: [str(m) for m in months if m not in have.get(reg, set())]
            for reg in sorted(have.index)
        }
        gaps = {reg: g for reg, g in gaps.items() if g}
        lines.append(f"**Форма {form}:** " + ("нет" if not gaps else ""))
        lines += [f"- {reg}: {', '.join(g)}" for reg, g in gaps.items()]
        lines.append("")

    if len(readings) and len(subscribers):
        lines += ["## Связь форм 310 и 501", "", "| Регион | Абонентов 310 | Из них есть в 501 |"]
        lines.append("|---|---|---|")
        subs = subscribers.groupby("region")["subscriber_id"].apply(set)
        for reg, ids in readings.groupby("region")["subscriber_id"].apply(set).items():
            share = len(ids & subs.get(reg, set())) / max(1, len(ids))
            lines.append(f"| {reg} | {len(ids):,} | {share:.0%} |".replace(",", " "))
        lines.append("")

    weak = continuity[(continuity["share"] < 0.9) & (continuity["n"] >= 100)]
    lines += [
        "## Проверка порядка месяцев (форма 310)",
        "",
        "Сальдо на конец месяца должно совпадать с сальдо на начало следующего. Ниже — пары",
        "месяцев, где совпало меньше 90% абонентов (учтены пары, где сравнивалось от 100",
        "абонентов). Возможно, файл лежит не в своём месяце или выгрузка неполная:",
        "",
    ]
    if weak.empty:
        lines.append("Расхождений нет.")
    else:
        lines += ["| Регион | Месяц | Совпало | Абонентов |", "|---|---|---|---|"]
        for row in weak.itertuples():
            lines.append(f"| {row.region} | {row.period:%Y-%m} | {row.share:.0%} | {row.n} |")
    lines.append("")

    excluded = files[files["status"] == "исключён"]
    lines += ["## Исключённые файлы", ""]
    lines += [f"- `{r.file}`: {r.reason}" for r in excluded.itertuples()] or ["Нет."]
    noted = files[(files["status"] == "используется") & (files["notes"] != "")]
    lines += ["", "## Замечания по использованным файлам", ""]
    lines += [f"- `{r.file}`: {r.notes}" for r in noted.itertuples()] or ["Нет."]

    lines += ["", "## Столбцы выходных таблиц", "", "| Столбец | Описание |", "|---|---|"]
    for col in dict.fromkeys([*readings.columns, *subscribers.columns]):
        lines.append(f"| `{col}` | {COLUMN_DESCRIPTIONS.get(col, '')} |")
    return "\n".join(lines) + "\n"


def convert(
    source: Path,
    out_dir: Path,
    id_map_path: Path,
    jobs: int = 4,
    progress: Callable[[int, int], None] | None = None,
) -> ConversionResult:
    """Сконвертировать выгрузку из ``source`` и записать результат в ``out_dir``."""
    if id_map_path.resolve().is_relative_to(out_dir.resolve()):
        raise ConversionError(
            "Таблицу соответствий нельзя класть в выходную папку: эту папку раздают команде."
        )
    sources = discover(source)
    results: list[FileResult] = []
    if jobs > 1:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            for i, r in enumerate(pool.map(process_file, sources, chunksize=4), 1):
                results.append(r)
                if progress:
                    progress(i, len(sources))
    else:
        for i, sf in enumerate(sources, 1):
            results.append(process_file(sf))
            if progress:
                progress(i, len(sources))

    check_regions(results)
    resolve_duplicates(results)
    flag_small_files(results)

    agg310, agg501 = aggregate_310(results), aggregate_501(results)
    agg310 = check_inflated_months(results, agg310)
    mapping = assign_ids(pd.concat([agg310[KEY[:2]], agg501[KEY[:2]]]), id_map_path)
    readings, subscribers = anonymize(agg310, mapping), anonymize(agg501, mapping)
    continuity = saldo_continuity(readings)

    files = _files_table(results)
    report = build_report(source.name, files, readings, subscribers, continuity)
    out_dir.mkdir(parents=True, exist_ok=True)
    readings.to_parquet(out_dir / READINGS_FILE, index=False)
    subscribers.to_parquet(out_dir / SUBSCRIBERS_FILE, index=False)
    files.to_csv(out_dir / "files.csv", index=False)
    (out_dir / "report.md").write_text(report, encoding="utf-8")
    return ConversionResult(readings, subscribers, files, continuity, report)
