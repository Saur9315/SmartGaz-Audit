"""Генератор синтетического датасета газопотребления (DEMO DATA).

ВАЖНО: это не реальные наблюдения. Данные нужны только для разработки,
тестов и демонстрации и везде помечаются как DEMO DATA.

Что заложено в генератор:
* сильная зимняя сезонность (отопление); у частных домов она выше, чем у квартир;
* различия по регионам (климат) и годам (мягкая или суровая зима);
* «нарушители» (по умолчанию 10%, как ~8.5% в SGCC) с тремя паттернами: резкое падение,
  срезанный зимний пик (обход счётчика в отопительный сезон), плоское занижение;
* «доброкачественные аномалии» (по умолчанию 6%): отъезд, смена жильцов, рост
  потребления. Они выглядят подозрительно, но нарушением не являются:
  аномалия ≠ хищение;
* проверки контролёров: часть плановые, часть по подозрению. Как и в реальности,
  проверяют чаще тех, у кого упало потребление, поэтому выборка смещена;
* шум: ~1% пропущенных показаний, немного выпавших строк и дубликатов.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.data import schema as S

REGIONS = ("Регион A", "Регион B", "Регион C", "Регион D", "Регион E")
REGION_CLIMATE = (1.15, 1.05, 1.0, 0.92, 0.85)  # множитель «силы» отопительного сезона

# Тип абонента: доля, типичное потребление (м³/мес), разброс (lognormal sigma), амплитуда сезонности
SUBSCRIBER_TYPES = {
    "Частный дом": (0.60, 250.0, 0.35, 0.85),
    "Квартира": (0.30, 25.0, 0.30, 0.25),
    "Коммерческий": (0.10, 600.0, 0.50, 0.50),
}
THEFT_PATTERNS = ("drop", "winter_cap", "flat")
BENIGN_PATTERNS = ("vacancy", "occupancy_change", "increase")
DETECTION_RATE = 0.9  # доля нарушений, которые контролёр подтверждает при проверке


@dataclass
class DemoData:
    readings: pd.DataFrame
    inspections: pd.DataFrame
    truth: pd.DataFrame  # скрытая «правда» генератора; в CSV не пишется, нужна тестам


def generate_demo_data(
    n_subscribers: int = 2000,
    n_months: int = 48,
    start: str = "2022-01-01",
    theft_rate: float = 0.10,
    benign_rate: float = 0.06,
    inspection_start_month: int = 24,
    seed: int = 42,
) -> DemoData:
    if n_months < inspection_start_month + 3 or inspection_start_month < 15:
        raise ValueError(
            "Нужно n_months ≥ inspection_start_month + 3 и inspection_start_month ≥ 15."
        )
    rng = np.random.default_rng(seed)
    n, T = n_subscribers, n_months
    periods = pd.date_range(start, periods=T, freq="MS")
    ids = np.array([f"DEMO-{i:05d}" for i in range(1, n + 1)])

    # --- абоненты ---
    type_names = list(SUBSCRIBER_TYPES)
    shares = np.array([SUBSCRIBER_TYPES[t][0] for t in type_names])
    type_idx = rng.choice(len(type_names), size=n, p=shares / shares.sum())
    region_idx = rng.integers(0, len(REGIONS), size=n)
    typical = np.array([SUBSCRIBER_TYPES[t][1] for t in type_names])[type_idx]
    sigma = np.array([SUBSCRIBER_TYPES[t][2] for t in type_names])[type_idx]
    amplitude = np.array([SUBSCRIBER_TYPES[t][3] for t in type_names])[type_idx]
    level = typical * np.exp(rng.normal(0.0, sigma))
    amplitude = amplitude * np.array(REGION_CLIMATE)[region_idx] * rng.uniform(0.9, 1.1, n)

    # --- нормальное потребление: уровень × сезонность × суровость зимы × шум ---
    years = periods.year.to_numpy()
    severity = dict(
        zip(np.unique(years), rng.normal(1.0, 0.06, len(np.unique(years))), strict=True)
    )
    year_severity = np.array([severity[y] for y in years])
    season = np.cos(2 * np.pi * (periods.month.to_numpy() - 1) / 12)  # пик в январе
    seasonal = 1 + amplitude[:, None] * season[None, :] * year_severity[None, :]
    values = level[:, None] * np.clip(seasonal, 0.05, None) * np.exp(rng.normal(0, 0.08, (n, T)))

    # --- сценарии ---
    scenario = np.full(n, "normal", dtype=object)
    onset = np.full(n, -1)
    order = rng.permutation(n)
    n_theft, n_benign = round(n * theft_rate), round(n * benign_rate)
    for i in order[:n_theft]:
        pattern = rng.choice(THEFT_PATTERNS)
        t0 = int(rng.integers(18, T - 3))
        scenario[i], onset[i] = f"theft:{pattern}", t0
        if pattern == "drop":
            values[i, t0:] *= rng.uniform(0.35, 0.6)
        elif pattern == "winter_cap":
            cap = level[i] * rng.uniform(0.6, 1.0)
            values[i, t0:] = np.minimum(values[i, t0:], cap * np.exp(rng.normal(0, 0.05, T - t0)))
        else:  # flat
            values[i, t0:] = (
                level[i] * rng.uniform(0.25, 0.45) * np.exp(rng.normal(0, 0.03, T - t0))
            )
    for i in order[n_theft : n_theft + n_benign]:
        pattern = rng.choice(BENIGN_PATTERNS)
        t0 = int(rng.integers(18, T - 3))
        scenario[i], onset[i] = f"benign:{pattern}", t0
        if pattern == "vacancy":
            values[i, t0 : t0 + int(rng.integers(3, 9))] *= rng.uniform(0.03, 0.1)
        elif pattern == "occupancy_change":
            values[i, t0:] *= rng.uniform(0.5, 0.75)
        else:  # increase
            values[i, t0:] *= rng.uniform(1.3, 1.8)

    # --- проверки: плановые + по подозрению (на основе наблюдаемого падения) ---
    is_theft = np.array([s.startswith("theft") for s in scenario])
    last_inspection = np.full(n, -100)
    records = []
    for t in range(inspection_start_month, T):
        recent = values[:, t - 3 : t].mean(axis=1)
        year_ago = values[:, t - 15 : t - 12].mean(axis=1)
        suspicion = np.clip(1 - recent / year_ago, 0, 1)
        p_inspect = 0.006 + 0.12 * suspicion
        chosen = (rng.random(n) < p_inspect) & (t - last_inspection >= 12)
        for i in np.flatnonzero(chosen):
            violating = is_theft[i] and t >= onset[i]
            label = int(violating and rng.random() < DETECTION_RATE)
            day = pd.Timedelta(days=int(rng.integers(0, 28)))
            records.append((ids[i], periods[t] + day, label))
            last_inspection[i] = t
    inspections = pd.DataFrame(
        records, columns=[S.SUBSCRIBER_ID, S.INSPECTION_DATE, S.VIOLATION_LABEL]
    )

    # --- длинная таблица показаний + шум данных ---
    values = np.round(values, 1)
    values[rng.random((n, T)) < 0.01] = np.nan  # пропущенные показания
    billing_day = rng.integers(20, 29, n)
    sub = np.repeat(np.arange(n), T)  # индекс абонента для каждой строки
    tt = np.tile(np.arange(T), n)  # индекс месяца для каждой строки
    readings = pd.DataFrame(
        {
            S.SUBSCRIBER_ID: ids[sub],
            S.READING_DATE: periods[tt] + pd.to_timedelta(billing_day[sub] - 1, unit="D"),
            S.CONSUMPTION: values[sub, tt],
            S.REGION: np.array(REGIONS)[region_idx][sub],
            S.SUBSCRIBER_TYPE: np.array(type_names)[type_idx][sub],
        }
    )
    readings = readings.loc[rng.random(len(readings)) >= 0.003]  # выпавшие строки
    duplicates = readings.sample(n=min(20, len(readings)), random_state=seed)
    readings = pd.concat([readings, duplicates]).sort_values([S.SUBSCRIBER_ID, S.READING_DATE])

    truth = pd.DataFrame(
        {
            S.SUBSCRIBER_ID: ids,
            "scenario": scenario.astype(str),
            "onset_period": [periods[t] if t >= 0 else pd.NaT for t in onset],
        }
    )
    return DemoData(
        readings=readings.reset_index(drop=True),
        inspections=inspections.sort_values(S.INSPECTION_DATE).reset_index(drop=True),
        truth=truth,
    )
