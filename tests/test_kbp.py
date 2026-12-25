"""Тесты конвертера КБП на синтетических листах, повторяющих устройство реальных шаблонов.

Все наименования, телефоны и адреса здесь выдуманы. Тесты проверяют, что такие поля
не доходят до выходных таблиц и отчёта.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data.kbp import convert as conv
from src.data.kbp.files import (
    SourceFile,
    describe,
    header_dates,
    region_from_name,
    snapshot_period,
)
from src.data.kbp.forms import COLUMNS_310, COLUMNS_501, parse_310, parse_501
from src.data.kbp.layout import find_header, normalize_account

# Выдуманные персональные данные: ни одно из этих значений не должно попасть в выход.
PII = [
    "ТОО Ромашка",
    "ИП Сидоров",
    "Иванов И.",
    "Петров Петр",
    "+7 701 000 00 00",
    "romashka@example.kz",
    "ул. Первая",
    "SN-778899",
    "123456789012",
    "Пломба №123",
]


def sheet(rows: list[list], width: int) -> pd.DataFrame:
    """Лист «как прочитан из Excel»: object-ячейки, пустые — NaN."""
    padded = [row + [np.nan] * (width - len(row)) for row in rows]
    return pd.DataFrame(padded, dtype=object)


def row_at(width: int, cells: dict[str, object]) -> list:
    """Строка по адресам столбцов: {"A": ..., "P": ...}."""
    out: list = [np.nan] * width
    for col, value in cells.items():
        out[ord(col) - 65] = value
    return out


def sheet_310_1c(generated: str = "05.02.2024", m3: float = 50.0) -> pd.DataFrame:
    """Основной шаблон 1С (25 столбцов): группы, счёт с двумя договорами, итог."""
    w = 25
    return sheet(
        [
            [],
            [f"Отчёт сформирован: Иванов И., в {generated} 10:40:52"],
            [],
            ["Параметры:", np.nan, "Период:"],
            [],
            ["Не расторгнутые"],
            [],
            [],
            row_at(w, {"A": "Регион", "K": "Итого"}),
            row_at(
                w,
                {
                    "A": "Статус договора",
                    "K": "Сальдо на начало периода",
                    "N": "Обороты за период",
                    "P": "Поставка газа",
                    "R": "Гос. пошлина",
                    "S": "Пеня",
                    "T": "Оплата",
                    "W": "Сальдо на конец периода",
                },
            ),
            row_at(
                w,
                {
                    "A": "Лицевой счет",
                    "D": "Договор контрагента, Вид услуги",
                    "G": "Наименование",
                    "I": "БИН",
                    "J": "Источники финансирования",
                    "K": "ДТ",
                    "L": "КТ",
                    "M": "Итого на начало",
                    "N": "Сумма приход",
                    "O": "Сумма расход",
                    "P": "м3",
                    "Q": "Сумма",
                    "T": "Сумма",
                    "U": "Предоплата",
                    "V": "в т.ч. корректировки",
                    "W": "ДТ",
                    "X": "КТ",
                    "Y": "Итого на конец",
                },
            ),
            row_at(w, {"A": "Тестовая область", "M": 50.0, "P": 9999.0, "Y": 1335.0}),
            row_at(w, {"A": "Не расторгнутые", "M": 50.0, "P": 9999.0, "Y": 1335.0}),
            row_at(
                w,
                {
                    "A": "АБВ0000001",
                    "D": "1-0001-К-Г, Газ",
                    "G": "ТОО Ромашка",
                    "I": 123456789012,
                    "J": "Собственные",
                    "M": 100.0,
                    "P": m3,
                    "Q": m3 * 38,
                    "S": 5.0,
                    "T": 1000.0,
                    "Y": 1005.0,
                },
            ),
            row_at(w, {"A": "АБВ0000001", "D": "1-0002-К-Г, Газ", "G": "ТОО Ромашка", "P": 10.0}),
            # латинские A, B, B в номере: должны совпасть с кириллическими
            row_at(w, {"A": "ABB0000002", "D": "1-0003-К-Г, Газ", "M": -50.0, "Y": -50.0}),
            row_at(w, {"A": "Итого", "M": 50.0, "P": 9999.0, "Y": 1335.0}),
        ],
        w,
    )


def sheet_310_almaty() -> pd.DataFrame:
    """Шаблон Алматы: «Код» вместо лицевого счёта, сальдо как долг и переплата."""
    w = 14
    return sheet(
        [
            [],
            ["(15.05.2024, Петров Петр)"],
            ["Расчетная ведомость по потребителям от 01.01.2024 по 31.01.2024"],
            [],
            ["Отраслевая группа: Комбыт"],
            [],
            [],
            [],
            row_at(
                w,
                {
                    "A": "Потребитель",
                    "D": "Сальдо на начало месяца (тенге)",
                    "F": "Начислено",
                    "H": "Перерасчеты",
                    "J": "Оплата (тенге)",
                    "M": "Сальдо на конец месяца (тенге)",
                },
            ),
            row_at(
                w,
                {
                    "A": "№ п/п",
                    "B": "Код",
                    "C": "Наименование",
                    "D": "Долг",
                    "E": "Переплата",
                    "F": "м3",
                    "G": "тенге",
                    "H": "м3",
                    "I": "тенге",
                    "J": "тенге",
                    "K": "Предоплата",
                    "L": "Корректировки",
                    "M": "Долг",
                    "N": "Переплата",
                },
            ),
            row_at(w, {"E": 40.0, "F": 30.0, "G": 1140.0}),  # итог без подписи
            row_at(
                w,
                {
                    "A": 1,
                    "B": "ГДЕ000001",
                    "C": "ИП Сидоров",
                    "D": 200.0,
                    "F": 30.0,
                    "G": 1140.0,
                    "H": 5.0,
                    "I": 190.0,
                    "J": 500.0,
                    "M": 840.0,
                },
            ),
            row_at(w, {"A": "Подгруппа", "D": 200.0, "F": 30.0}),
            row_at(w, {"A": 2, "B": "ГДЕ000002", "C": "ТОО Ромашка", "E": 40.0, "N": 40.0}),
        ],
        w,
    )


def sheet_310_hierarchy() -> pd.DataFrame:
    """Иерархический шаблон: строка счёта, под ней строки его договоров в том же столбце."""
    w = 16
    return sheet(
        [
            [],
            ["Отчёт сформирован: Иванов И., в 05.02.2024 10:40:52"],
            [],
            [],
            [],
            row_at(
                w,
                {
                    "A": "Лицевой счет",
                    "B": "Сальдо на начало периода",
                    "G": "Поставка газа",
                    "I": "Гос. пошлина",
                    "J": "Пеня",
                    "K": "Оплата",
                    "N": "Сальдо на конец периода",
                },
            ),
            row_at(
                w,
                {
                    "A": "Договор контрагента, Вид услуги",
                    "B": "ДТ",
                    "C": "КТ",
                    "D": "Итого на начало",
                    "G": "м3",
                    "H": "Сумма",
                    "K": "Сумма",
                    "P": "Итого на конец",
                },
            ),
            row_at(w, {"A": "Итого", "D": 10.0, "G": 70.0}),
            row_at(w, {"A": "КЛМ1234567", "D": 10.0, "G": 70.0, "H": 2660.0, "P": 2670.0}),
            row_at(w, {"A": "1-0001-К-Г, Газ", "D": 10.0, "G": 70.0, "H": 2660.0, "P": 2670.0}),
            row_at(w, {"A": "КЛМ7654321", "D": 0.0}),
            row_at(w, {"A": "1-0009-К-Г, Газ", "D": 0.0}),
        ],
        w,
    )


def sheet_501(report_date: str = "31.01.2024") -> pd.DataFrame:
    """Реестр: персональные поля, два прибора на одном счёте, пломбы с номерами."""
    w = 17
    header = {
        "A": "ГРПШРП",
        "C": "Лицевой счет",
        "D": "БИН",
        "E": "Контрагент",
        "F": "Телефон",
        "G": "email",
        "H": "Адрес",
        "I": "Вид деятельности",
        "J": "Дата открытия ЛС",
        "K": "Номер ИПУ",
        "L": "Тип ПУ",
        "M": "Дата изготовления",
        "N": "Состояние ИПУ",
        "O": "Отопление",
        "P": "Пломба между патрубками",
        "Q": "Пломба табло счетного механизма",
    }
    person = {
        "D": 123456789012,
        "E": "ТОО Ромашка",
        "F": "+7 701 000 00 00",
        "G": "romashka@example.kz",
        "H": "г. Тест, ул. Первая, 1",
        "K": "SN-778899",
    }
    return sheet(
        [
            [],
            ["Параметры:", np.nan, f"Дата отчета: {report_date} 0:00:00"],
            [],
            row_at(w, {"A": "Регион", "Q": "Итого"}),
            ["Район"],
            ["Участок"],
            ["Микроучасток"],
            row_at(w, header),
            ["Тестовая область"],
            row_at(
                w,
                {
                    **person,
                    "C": "АБВ0000001",
                    "I": "Магазин",
                    "J": datetime(2015, 3, 1),
                    "L": "СГК G4",
                    "M": "2014",
                    "N": "Исправен",
                    "O": 2,
                    "P": "Пломба №123",
                },
            ),
            row_at(w, {**person, "C": "АБВ0000001", "M": "01.05.2016", "O": 1}),
            row_at(w, {**person, "C": "ГДЕ000002", "I": "Кафе", "O": "нет"}),
        ],
        w,
    )


# --- разбор листа ---


def test_normalize_account():
    assert normalize_account("АБВ 0000001") == "АБВ0000001"
    assert normalize_account("abc1234567") == "АВС1234567"  # латиница → кириллица
    for text in ("Итого", "1-0001-К-Г, Газ", "Не расторгнутые", "12345", ""):
        assert normalize_account(text) is None


def test_find_header_multirow():
    header = find_header(sheet_310_1c())
    assert header is not None and header.leaf_row == 10
    p = ord("P") - 65
    assert header.labels[p] == "м3" and "поставка газа" in header.parents[p]
    assert header.labels[ord("S") - 65] == "пеня"  # объединённая по вертикали ячейка


def test_parse_310_1c_template():
    parsed = parse_310(sheet_310_1c())
    rows = parsed.rows
    assert list(rows.columns) == list(COLUMNS_310)
    assert rows["account"].tolist() == ["АБВ0000001", "АБВ0000001", "АВВ0000002"]
    assert rows["consumption_m3"].tolist() == [50.0, 10.0, 0.0]  # пустая ячейка = 0
    assert rows["saldo_start_tenge"].tolist() == [100.0, 0.0, -50.0]
    assert rows["paid_tenge"].iloc[0] == 1000.0 and rows["penalty_tenge"].iloc[0] == 5.0
    assert rows["recalc_m3"].isna().all()  # такого столбца в шаблоне нет: NaN, а не 0
    assert not parsed.hierarchical


def test_parse_310_almaty_template():
    rows = parse_310(sheet_310_almaty()).rows
    assert rows["account"].tolist() == ["ГДЕ000001", "ГДЕ000002"]
    first = rows.iloc[0]
    assert first["consumption_m3"] == 30.0 and first["charged_tenge"] == 1140.0
    assert first["recalc_m3"] == 5.0 and first["paid_tenge"] == 500.0
    assert rows["saldo_start_tenge"].tolist() == [200.0, -40.0]  # долг минус переплата


def test_parse_310_hierarchy_takes_account_rows_only():
    parsed = parse_310(sheet_310_hierarchy())
    assert parsed.hierarchical
    assert parsed.rows["account"].tolist() == ["КЛМ1234567", "КЛМ7654321"]
    assert parsed.rows["consumption_m3"].tolist() == [70.0, 0.0]


def test_parse_310_rejects_registry():
    parsed = parse_310(sheet_501())
    assert parsed.rows.empty and "501" in parsed.issues[0]


def test_parse_501_whitelist_and_values():
    rows = parse_501(sheet_501()).rows
    assert list(rows.columns) == list(COLUMNS_501)
    assert rows["account"].tolist() == ["АБВ0000001", "АБВ0000001", "ГДЕ000002"]
    text = rows.astype(str).to_string()
    for value in PII:
        assert value not in text, f"в выход попало персональное поле: {value}"
    assert rows["seal_pipes"].tolist() == [True, False, False]  # номер пломбы → есть/нет
    assert rows["meter_manufactured"].tolist()[:2] == [
        pd.Timestamp("2014-01-01"),
        pd.Timestamp("2016-05-01"),
    ]
    assert rows["account_opened"].iloc[0] == pd.Timestamp("2015-03-01")
    assert rows["heating"].tolist()[:2] == [2.0, 1.0] and np.isnan(rows["heating"].iloc[2])


# --- файлы и даты ---


@pytest.mark.parametrize(
    ("name", "region"),
    [
        ("Ақтөбе 310 КБП Октябрь 2024.xls", "Актобе"),
        ("Тадыкорган 310 КБП Декабрь 2024.xlsx", "Талдыкорган"),
        ("Талдыкорған 310 КБП Ноябрь 2024.xlsx", "Талдыкорган"),
        ("ФОРМА 501 на 01.06.26 КЗО.xlsx", "Кызылорда"),
        ("501 комбыт Кар.xlsx", "Караганда"),
        ("501 КОМБЫТ КРГ,ТЕМИРТАУ.ЖЕЗКАЗГАН.xls", "Караганда"),
        ("Зайсн июль 2026.xlsx", "Зайсан"),
        ("501 на 31.01.2024 ЗКО УРАЛЬСК.xlsx", "Орал"),
        ("что-то непонятное.xlsx", None),
    ],
)
def test_region_from_name(name, region):
    assert region_from_name(name) == region


def test_describe_takes_month_from_folder_not_file_name(tmp_path):
    f = tmp_path / "310 КБП" / "310 2024" / "Январь 2024" / "310 Алматы январь 2026.xlsx"
    assert describe(f, tmp_path).folder_period == pd.Period("2024-01", freq="M")
    city = tmp_path / "310 КБП" / "310 Астана" / "2025" / "Астана оектябрь 2025.xlsx"
    info = describe(city, tmp_path)
    assert info.folder_period == pd.Period("2025-10", freq="M") and info.region == "Астана"
    new = tmp_path / "501 КБП" / "2026" / "Январь" / "Актау КБП 501.xlsx"
    assert describe(new, tmp_path).folder_period == pd.Period("2026-01", freq="M")


def test_header_dates_keep_only_dates():
    dates = header_dates(sheet_310_almaty())
    assert dates.period_start == pd.Timestamp("2024-01-01")
    assert dates.generated == pd.Timestamp("2024-05-15")
    assert header_dates(sheet_501("01.02.2024")).report_date == pd.Timestamp("2024-02-01")


@pytest.mark.parametrize(
    ("date", "period"),
    [("2024-01-31", "2024-01"), ("2024-02-01", "2024-01"), ("2026-11-16", "2026-11")],
)
def test_snapshot_period(date, period):
    assert snapshot_period(pd.Timestamp(date)) == pd.Period(period, freq="M")


# --- конвейер целиком ---


def _layout(tmp_path: Path) -> dict[str, pd.DataFrame]:
    """Папки как в архивах; содержимое листов подставляется вместо чтения Excel."""
    sheets = {
        "310 КБП/310 2024/Январь 2024/Актау 310 КБП январь 2026.xlsx": sheet_310_1c("05.02.2024"),
        "310 КБП/310 2024/Февраль 2024/Актау 310 КБП февраль 2024.xlsx": sheet_310_1c(
            "04.03.2024", m3=55.0
        ),
        # выгружен до конца месяца: месяц неполный, файл исключается
        "310 КБП/310 Астана/2024/Астана декабрь 2024.xlsx": sheet_310_1c("23.12.2024"),
        "501 КБП/2024/Январь 2024/Актау январь 24.xlsx": sheet_501("31.01.2024"),
        # копия январского реестра в папке февраля
        "501 КБП/2024/Февраль 2024/Актау февраль 24.xlsx": sheet_501("31.01.2024"),
    }
    for rel in sheets:
        path = tmp_path / "src" / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    return sheets


@pytest.fixture
def converted(tmp_path, monkeypatch):
    sheets = _layout(tmp_path)
    source = tmp_path / "src"

    def fake_read(path: Path) -> pd.DataFrame:
        return sheets[path.relative_to(source).as_posix()]

    monkeypatch.setattr(conv, "read_sheet", fake_read)
    out, id_map = tmp_path / "out", tmp_path / "private" / "id_map.csv"
    result = conv.convert(source, out, id_map, jobs=1)
    return result, out, id_map, source


def test_convert_end_to_end(converted):
    result, out, id_map, _ = converted
    readings, subscribers, files = result.readings, result.subscribers, result.files

    assert (out / "readings.parquet").exists() and (out / "subscribers.parquet").exists()
    assert "account" not in readings.columns and "account" not in subscribers.columns
    assert readings["subscriber_id"].str.fullmatch(r"KBP-\d{6}").all()
    # два договора одного счёта сложены; январь и февраль у одного кода
    first = readings[readings["consumption_m3"] == 60.0]
    assert len(first) == 1
    feb = readings[readings["period"] == pd.Timestamp("2024-02-01")]
    assert sorted(feb["consumption_m3"]) == [0.0, 65.0]
    # реестр: два прибора одного счёта свёрнуты в строку
    one = subscribers[subscribers["n_meters"] == 2].iloc[0]
    assert one["heating"] == 3.0 and one["seal_pipes"] == 0.5

    status = dict(zip(files["file"], files["reason"], strict=True))
    assert "месяц неполный" in status["310 КБП/310 Астана/2024/Астана декабрь 2024.xlsx"]
    assert "копия файла" in status["501 КБП/2024/Февраль 2024/Актау февраль 24.xlsx"]

    report = (out / "report.md").read_text(encoding="utf-8")
    everything = report + (out / "files.csv").read_text(encoding="utf-8")
    everything += readings.astype(str).to_string() + subscribers.astype(str).to_string()
    for value in [*PII, "АБВ0000001", "ГДЕ000002"]:
        assert value not in everything, f"в выход попало: {value}"
    assert id_map.exists() and not (out / id_map.name).exists()


def test_convert_keeps_codes_stable(converted, monkeypatch):
    result, out, id_map, source = converted
    again = conv.convert(source, out, id_map, jobs=1)
    pd.testing.assert_frame_equal(result.readings, again.readings)


def test_id_map_must_not_be_shared(tmp_path):
    with pytest.raises(conv.ConversionError):
        conv.convert(tmp_path, tmp_path / "out", tmp_path / "out" / "id_map.csv")


def test_assign_ids_appends_new_codes(tmp_path):
    path = tmp_path / "ids.csv"
    first = conv.assign_ids(pd.DataFrame({"region": ["A", "A"], "account": ["X1", "X2"]}), path)
    second = conv.assign_ids(pd.DataFrame({"region": ["A", "B"], "account": ["X2", "X9"]}), path)
    codes = dict(zip(second["account"], second["subscriber_id"], strict=True))
    assert codes["X1"] == first.set_index("account").loc["X1", "subscriber_id"]
    assert codes["X9"] == "KBP-000003"


def _monthly(ratio: float, broken_saldo: bool) -> pd.DataFrame:
    periods = pd.date_range("2024-01-01", "2026-12-01", freq="MS")
    rows = []
    for i in range(60):
        for p in periods:
            value = 100.0 * (ratio if p == pd.Timestamp("2025-04-01") else 1.0)
            start = 999.0 if broken_saldo and p == pd.Timestamp("2025-04-01") else 0.0
            rows.append(("R", f"АБВ{i:07d}", p, value, start, 0.0))
    return pd.DataFrame(
        rows,
        columns=[
            "region",
            "account",
            "period",
            "consumption_m3",
            "saldo_start_tenge",
            "saldo_end_tenge",
        ],
    )


def _file_for(period: str) -> conv.FileResult:
    sf = SourceFile(Path("x.xlsx"), "310 КБП/x.xlsx", "310", "R", pd.Period(period, freq="M"))
    return conv.FileResult(sf, pd.Period(period, freq="M"), pd.DataFrame())


def test_long_period_report_is_excluded():
    agg, f = _monthly(ratio=50, broken_saldo=True), _file_for("2025-04")
    kept = conv.check_inflated_months([f], agg)
    assert f.excluded and "длинный период" in f.excluded
    assert pd.Timestamp("2025-04-01") not in set(kept["period"])


def test_spike_with_consistent_saldo_is_only_noted():
    agg, f = _monthly(ratio=50, broken_saldo=False), _file_for("2025-04")
    kept = conv.check_inflated_months([f], agg)
    assert f.used and any("доначисления" in n for n in f.notes)
    assert len(kept) == len(agg)


def test_parse_310_preserves_invalid_consumption_and_withholds_partial_total():
    """Ноль/пусто допустимы; ошибочное значение не превращается в расход."""
    raw = sheet_310_1c().iloc[:13].copy()
    values = [0.0, np.nan, "pending", "1 234,56", 80.0, "pending", float("inf")]
    accounts = [f"АБВ{i:07d}" for i in (1, 2, 3, 4, 5, 5, 6)]
    raw = pd.concat(
        [
            raw,
            sheet(
                [row_at(25, {"A": a, "P": v}) for a, v in zip(accounts, values, strict=True)], 25
            ),
        ],
        ignore_index=True,
    )
    parsed = parse_310(raw)
    assert parsed.rows["consumption_m3"].iloc[:2].tolist() == [0.0, 0.0]
    assert pd.isna(parsed.rows["consumption_m3"].iloc[2])
    assert parsed.rows["consumption_m3"].iloc[3] == 1234.56
    assert pd.isna(parsed.rows["consumption_m3"].iloc[6])
    assert any("3 строках" in issue for issue in parsed.issues)
    month = pd.Period("2024-01", freq="M")
    sf = SourceFile(Path("fiction.xlsx"), "fiction.xlsx", "310", "FICTION", month)
    result = conv.assess(sf, raw)
    assert any("3 строках" in note for note in result.notes)
    monthly = conv.aggregate_310([result]).set_index("account")["consumption_m3"]
    assert monthly.loc["АБВ0000001"] == 0.0
    assert pd.isna(monthly.loc["АБВ0000005"])  # 80 + invalid не равно полному расходу 80.


def test_year_over_year_scopes_account_to_region():
    df = pd.DataFrame(
        [
            (region, "АБВ9999999", pd.Timestamp(year, 1, 1), volume)
            for region, volume in [("A", 100.0), ("B", 10.0)]
            for year in [2024, 2025]
        ],
        columns=["region", "account", "period", "consumption_m3"],
    )
    out = conv.year_over_year(df, id_col="account")
    assert len(out) == 4 and out["ratio"].eq(1).all() and out["n"].eq(1).all()


def test_stable_regional_consumption_is_not_excluded_by_other_regions():
    rows = [
        (
            region,
            f"АБВ{i:07d}",
            pd.Timestamp(year, month, 1),
            volume,
            999.0 if region == "A" and year == 2025 else 0.0,
            0.0,
        )
        for i in range(25)
        for region, volume in [("A", 100.0), ("B", 10.0)]
        for year, month in [(2024, 1), (2024, 12), (2025, 1)]
    ]
    df = pd.DataFrame(
        rows,
        columns=[
            "region",
            "account",
            "period",
            "consumption_m3",
            "saldo_start_tenge",
            "saldo_end_tenge",
        ],
    )
    period = pd.Period("2025-01", freq="M")
    sf = SourceFile(Path("fiction.xlsx"), "fiction.xlsx", "310", "A", period)
    result = conv.FileResult(sf, period, pd.DataFrame())
    out = conv.check_inflated_months([result], df)
    assert result.used
    pd.testing.assert_frame_equal(out, df)
