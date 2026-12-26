"""Формы 310 и 501: какие столбцы берём и как приводим значения.

Берутся только поля из белого списка ниже. Всё остальное (наименование, БИН/ИИН,
телефоны, email, адреса, номера договоров и приборов учёта) до выходных таблиц
не доходит: так персональные данные не утекут, даже если в шаблоне появится новый столбец.
"""

from __future__ import annotations

import pandas as pd

from src.data.kbp.layout import (
    Field,
    ParsedSheet,
    account_column,
    find_header,
    map_columns,
    subscriber_rows,
    to_date,
    to_number,
    to_text,
)

# --- Форма 310: расчётная ведомость за месяц ---

FIELDS_310 = (
    Field("consumption_m3", ("м3",), ("поставка газа", "начислено")),
    Field("charged_tenge", ("сумма",), ("поставка газа",)),
    Field("charged_tenge_alt", ("тенге",), ("начислено",)),
    Field("recalc_m3", ("м3",), ("перерасчет",)),
    Field("recalc_tenge", ("тенге",), ("перерасчет",)),
    Field("paid_tenge", ("сумма", "тенге"), ("оплата",)),
    Field("prepayment_tenge", ("предоплата",)),
    Field("payment_correction_tenge", ("в т.ч. корректировки", "корректировки"), ("оплата",)),
    Field("saldo_correction_tenge", ("корректировка сальдо",), startswith=True),
    Field("penalty_tenge", ("пеня",)),
    Field("state_duty_tenge", ("гос. пошлина", "гос.пошлина"), startswith=True),
    Field("saldo_start_total", ("итого на начало",)),
    Field("saldo_start_debit", ("дт", "долг"), ("сальдо на начало",)),
    Field("saldo_start_credit", ("кт", "переплата"), ("сальдо на начало",)),
    Field("saldo_end_total", ("итого на конец",)),
    Field("saldo_end_debit", ("дт", "долг"), ("сальдо на конец",)),
    Field("saldo_end_credit", ("кт", "переплата"), ("сальдо на конец",)),
    Field("funding_source", ("источники финансирования",)),
)

NUMERIC_310 = (
    "consumption_m3",
    "charged_tenge",
    "recalc_m3",
    "recalc_tenge",
    "paid_tenge",
    "prepayment_tenge",
    "payment_correction_tenge",
    "saldo_correction_tenge",
    "penalty_tenge",
    "state_duty_tenge",
    "saldo_start_tenge",
    "saldo_end_tenge",
)
TEXT_310 = ("funding_source",)
COLUMNS_310 = ("account", *NUMERIC_310, *TEXT_310)

# --- Форма 501: реестр абонентов на конец месяца ---

FIELDS_501 = (
    Field("activity_type", ("вид деятельности",)),
    Field("account_opened", ("дата открытия лс", "дата подключения")),
    Field("last_disconnection", ("дата последнего отключения",)),
    Field("meter_location", ("место установки ипу", "место установки счетчика")),
    Field("meter_type", ("тип пу", "тип счетчика")),
    Field("meter_manufactured", ("дата изготовления", "год выпуска ипу")),
    Field("thermo_compensator", ("термокомпенсатор",)),
    Field("kp_date", ("дата кп",)),
    Field("last_kp", ("последние кп",)),
    Field("meter_installed", ("дата установки/сняти ипу", "дата установки ипу")),
    Field("mpu_date", ("дата мпу",)),
    Field("itd_date", ("дата итд",)),
    Field("meter_state", ("состояние ипу",)),
    Field("heating", ("отопление",)),
    Field("stove", ("плита", "газ плита")),
    Field("water_heater", ("колонка",)),
    Field("seal_pipes", ("пломба между патрубками",)),
    Field("seal_screen", ("пломба на экране",)),
    Field("seal_counter", ("пломба табло счетного механизма",)),
    Field("seal_kro", ("пломба лейбл кро",)),
)

DATES_501 = (
    "account_opened",
    "last_disconnection",
    "meter_manufactured",
    "kp_date",
    "meter_installed",
    "mpu_date",
    "itd_date",
)
TEXT_501 = (
    "activity_type",
    "meter_location",
    "meter_type",
    "thermo_compensator",
    "meter_state",
)
# Число отопительных приборов, плит, колонок; «Последние КП» — последнее контрольное показание.
NUMERIC_501 = ("heating", "stove", "water_heater", "last_kp")
# Пломбы храним как «есть / нет»: в ячейке может стоять номер пломбы, он не нужен.
SEALS_501 = ("seal_pipes", "seal_screen", "seal_counter", "seal_kro")
COLUMNS_501 = ("account", *DATES_501, *TEXT_501, *NUMERIC_501, *SEALS_501)


def _balance(
    rows: pd.DataFrame, cols: dict[str, int], total: str, debit: str, credit: str
) -> pd.Series:
    """Сальдо: столбец «Итого», иначе дебет минус кредит (долг минус переплата)."""
    if total in cols:
        return to_number(rows.iloc[:, cols[total]]).fillna(0.0)
    if debit in cols or credit in cols:
        zero = pd.Series(0.0, index=rows.index)
        d = to_number(rows.iloc[:, cols[debit]]).fillna(0.0) if debit in cols else zero
        c = to_number(rows.iloc[:, cols[credit]]).fillna(0.0) if credit in cols else zero
        return d - c
    return pd.Series(float("nan"), index=rows.index)


def parse_310(raw: pd.DataFrame) -> ParsedSheet:
    """Расчётная ведомость: строки абонентов с потреблением, начислениями и сальдо."""
    empty = pd.DataFrame(columns=list(COLUMNS_310))
    header = find_header(raw)
    if header is None:
        return ParsedSheet(empty, ["шапка таблицы не найдена"])
    found = account_column(header)
    cols = map_columns(header, FIELDS_310)
    if "consumption_m3" not in cols:
        if "вид деятельности" in header.labels:
            return ParsedSheet(empty, ["это реестр абонентов (форма 501), а не ведомость 310"])
        return ParsedSheet(empty, ["не найден столбец потребления (м3)"])
    if found is None:
        return ParsedSheet(empty, ["не найден столбец лицевого счёта"])
    account_col, hierarchical = found

    rows, accounts = subscriber_rows(raw, header, account_col)
    out = pd.DataFrame({"account": accounts})
    invalid_consumption_count = 0
    for name in NUMERIC_310:
        if name in cols:  # в ведомостях 1С пустая ячейка означает 0
            values = rows.iloc[:, cols[name]]
            numbers = to_number(values)
            if name == "consumption_m3":
                # Ноль, пустая ячейка и ошибочный непустой расход — разные случаи.
                blank = values.isna() | values.astype("string").str.strip().eq("").fillna(False)
                numbers = numbers.replace([float("inf"), float("-inf")], float("nan"))
                invalid = ~blank & numbers.isna()
                invalid_consumption_count = int(invalid.sum())
                out[name] = numbers.mask(blank, 0.0)
            else:
                out[name] = numbers.fillna(0.0)
    if "charged_tenge" not in out and "charged_tenge_alt" in cols:
        out["charged_tenge"] = to_number(rows.iloc[:, cols["charged_tenge_alt"]]).fillna(0.0)
    out["saldo_start_tenge"] = _balance(
        rows, cols, "saldo_start_total", "saldo_start_debit", "saldo_start_credit"
    )
    out["saldo_end_tenge"] = _balance(
        rows, cols, "saldo_end_total", "saldo_end_debit", "saldo_end_credit"
    )
    if "funding_source" in cols:
        out["funding_source"] = to_text(rows.iloc[:, cols["funding_source"]])
    issues = [] if len(out) else ["не найдено ни одной строки с лицевым счётом"]
    if invalid_consumption_count:
        issues.append(
            f"нечисловой расход в {invalid_consumption_count} строках; итог такого счёта за месяц неизвестен"
        )
    return ParsedSheet(out.reindex(columns=list(COLUMNS_310)), issues, hierarchical)


def parse_501(raw: pd.DataFrame) -> ParsedSheet:
    """Реестр абонентов: атрибуты из белого списка, пломбы как «есть / нет»."""
    empty = pd.DataFrame(columns=list(COLUMNS_501))
    header = find_header(raw)
    if header is None:
        return ParsedSheet(empty, ["шапка таблицы не найдена"])
    found = account_column(header)
    if found is None or found[1]:
        return ParsedSheet(empty, ["не найден столбец лицевого счёта"])
    cols = map_columns(header, FIELDS_501)
    if "consumption_m3" in map_columns(header, FIELDS_310[:1]):
        return ParsedSheet(empty, ["это ведомость (форма 310), а не реестр 501"])

    rows, accounts = subscriber_rows(raw, header, found[0])
    out = pd.DataFrame({"account": accounts})
    for name in DATES_501:
        if name in cols:
            out[name] = to_date(rows.iloc[:, cols[name]])
    for name in TEXT_501:
        if name in cols:
            out[name] = to_text(rows.iloc[:, cols[name]])
    for name in NUMERIC_501:
        if name in cols:
            out[name] = to_number(rows.iloc[:, cols[name]])
    for name in SEALS_501:
        if name in cols:
            out[name] = to_text(rows.iloc[:, cols[name]]).notna()
    issues = [] if len(out) else ["не найдено ни одной строки с лицевым счётом"]
    return ParsedSheet(out.reindex(columns=list(COLUMNS_501)), issues)
