"""Каноническая схема данных SmartGas Audit.

Любой источник (демо, SGCC, реальные данные) приводится адаптером
(``src/data/adapters``) к двум таблицам с этими колонками. Дальше весь пайплайн
работает только с канонической схемой и о формате источника ничего не знает.
"""

from __future__ import annotations

# --- Таблица показаний (readings): одна строка = одно показание/период ---
SUBSCRIBER_ID = "subscriber_id"
METER_ID = "meter_id"
READING_DATE = "reading_date"
METER_READING = "meter_reading"  # накопительное показание счётчика
CONSUMPTION = "consumption"  # потребление за период (м³)
SUBSCRIBER_TYPE = "subscriber_type"
REGION = "region"

# --- Таблица проверок (inspections): одна строка = одна проверка контролёра ---
INSPECTION_DATE = "inspection_date"
VIOLATION_LABEL = "violation_label"  # 1 = нарушение подтверждено, 0 = нет

# --- Производные колонки пайплайна ---
PERIOD = "period"  # начало месяца после агрегации
AS_OF = "as_of"  # дата среза: признаки считаются только по данным до неё
RISK_SCORE = "risk_score"
RISK_CATEGORY = "risk_category"
PRIORITY = "inspection_priority"

READINGS_REQUIRED = (SUBSCRIBER_ID, READING_DATE)
# Нужна хотя бы одна из колонок: потребление или накопительное показание.
READINGS_VALUE_COLUMNS = (CONSUMPTION, METER_READING)
READINGS_OPTIONAL = (METER_ID, SUBSCRIBER_TYPE, REGION)
SUBSCRIBER_ATTRIBUTES = (REGION, SUBSCRIBER_TYPE)

INSPECTIONS_REQUIRED = (SUBSCRIBER_ID, VIOLATION_LABEL)
INSPECTIONS_OPTIONAL = (INSPECTION_DATE,)

RISK_CATEGORIES = ("Высокий", "Средний", "Низкий")
# Абоненты без потребления последние месяцы: отдельный список «проверить статус договора»,
# в рейтинг хищений не входят (см. stopped_mask в src/models/predictor.py).
STOPPED_CATEGORY = "Нет потребления"
# Ноль в последнем месяце после ненулевого: отдельный список «выяснить причину нуля» сразу,
# в рейтинг хищений не входят (см. new_zero_mask в src/models/predictor.py).
NEW_ZERO_CATEGORY = "Новый ноль"

# --- Список на выезд (src/models/visits.py) ---
SHORTFALL_M3 = "shortfall_m3"  # оценка недоучтённого газа за окно, м³
SHORTFALL_TENGE = "shortfall_tenge"  # то же в тенге по цене газа из конфига
RISK_REASON = "risk_reason"  # почему абонент подозрителен: падение к прошлым годам, ниже похожих
VISIT_TYPE = "visit_type"  # VISIT_BY_LIST или VISIT_RANDOM
VISIT_ORDER = "visit_order"  # порядок в списке на выезд, с 1
VISIT_BY_LIST = "по списку"
VISIT_RANDOM = "случайный"

# Словарь данных: показывается в приложении и README.
DATA_DICTIONARY: dict[str, str] = {
    SUBSCRIBER_ID: "Идентификатор абонента (обязательно; в реальных данных обезличенный)",
    READING_DATE: "Дата показания (обязательно)",
    CONSUMPTION: "Потребление за период, м³ (нужно это поле или meter_reading)",
    METER_READING: "Накопительное показание счётчика (из него вычисляется потребление)",
    METER_ID: "Идентификатор счётчика (необязательно)",
    SUBSCRIBER_TYPE: "Тип абонента: частный дом, квартира, коммерческий (необязательно)",
    REGION: "Регион (необязательно; используется для сравнения с похожими абонентами)",
    INSPECTION_DATE: "Дата проверки контролёром (таблица проверок; необязательно)",
    VIOLATION_LABEL: "Результат проверки: 1 = нарушение подтверждено, 0 = нет",
}
