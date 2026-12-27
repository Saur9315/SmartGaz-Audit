"""Тесты списка на выезд: оценка недоучтённого газа, причина риска, отбор по списку и случайно."""

import numpy as np
import pandas as pd
import pytest

from src.config import RankingConfig
from src.data import schema as S
from src.models.predictor import rank_subscribers
from src.models.visits import (
    FALLBACK_REASON,
    annotate,
    expected_consumption,
    recently_inspected,
    risk_reasons,
    shortfall_m3,
    visit_list,
    visit_rng,
)

PERIODS = pd.date_range("2023-01-01", periods=24, freq="MS")


def _wide(rows: dict[str, list[float]]) -> pd.DataFrame:
    return pd.DataFrame(rows, index=PERIODS).T


def test_expected_consumption_uses_same_months_of_previous_years():
    wide = _wide({"a": list(range(1, 13)) + [0.0] * 12})
    expected = expected_consumption(wide, 12)
    assert expected.columns.tolist() == PERIODS[12:].tolist()
    assert expected.loc["a"].tolist() == [float(m) for m in range(1, 13)]
    # без истории год назад ожидание неизвестно
    assert expected_consumption(wide.iloc[:, :12], 12).isna().all().all()


def test_shortfall_is_net_gap_and_never_negative():
    wide = _wide(
        {
            "drop": [10.0] * 12 + [4.0] * 12,  # минус 6 м³ каждый месяц
            "noise": [10.0] * 12 + [12.0, 8.0] * 6,  # колебания гасятся
            "growth": [10.0] * 12 + [15.0] * 12,
            "new": [np.nan] * 12 + [10.0] * 12,  # не с чем сравнить
        }
    )
    result = shortfall_m3(wide, 12)
    assert result["drop"] == pytest.approx(72.0)
    assert result["noise"] == pytest.approx(0.0)
    assert result["growth"] == 0.0
    assert np.isnan(result["new"])
    assert result.name == S.SHORTFALL_M3


def test_shortfall_skips_months_without_data():
    values = [10.0] * 12 + [4.0] * 12
    values[-1] = np.nan  # нет в ведомости: не считаем ни ожидание, ни факт
    assert shortfall_m3(_wide({"a": values}), 12)["a"] == pytest.approx(66.0)


def test_risk_reasons():
    features = pd.DataFrame(
        {
            "dev_seasonal_mean": [-0.45, 0.0, -0.6, np.nan],
            "peer_deviation": [0.1, -0.7, -0.8, np.nan],
        },
        index=list("abcd"),
    )
    reasons = risk_reasons(features)
    assert reasons["a"] == "Падение к прошлым годам −45%"
    assert reasons["b"] == "Ниже похожих −70%"
    assert reasons["c"] == "Падение к прошлым годам −60%; ниже похожих −80%"
    assert reasons["d"] == FALLBACK_REASON


def _ranked(n: int = 40, n_high: int = 10) -> pd.DataFrame:
    """Рейтинг из n абонентов: s00 — самый рискованный, недоучёт растёт к концу «Высоких»."""
    ids = [f"s{i:02d}" for i in range(n)]
    scores = pd.Series(np.linspace(1.0, 0.01, n), index=ids)
    cfg = RankingConfig(high_risk_quantile=1 - n_high / n, medium_risk_quantile=0.5)
    ranked = rank_subscribers(scores, cfg)
    ranked[S.SHORTFALL_M3] = np.arange(n, dtype=float)
    return ranked


def test_visit_list_takes_high_risk_by_volume_and_random_rest():
    ranked = _ranked()
    visits = visit_list(ranked, k=10, random_share=0.2, rng=visit_rng(42, PERIODS[-1]))
    by_list = visits[visits[S.VISIT_TYPE] == S.VISIT_BY_LIST]
    random_rows = visits[visits[S.VISIT_TYPE] == S.VISIT_RANDOM]
    assert len(by_list) == 8 and len(random_rows) == 2
    # из 10 «Высоких» по убыванию недоучёта: s09 … s02
    assert by_list.index.tolist() == [f"s{i:02d}" for i in range(9, 1, -1)]
    assert not set(random_rows.index) & set(by_list.index)
    assert visits[S.VISIT_ORDER].tolist() == list(range(1, 11))


def test_visit_list_random_is_reproducible_and_respects_exclusions():
    ranked = _ranked()
    ranked.loc[["s30", "s31"], S.RISK_CATEGORY] = [S.NEW_ZERO_CATEGORY, S.STOPPED_CATEGORY]
    exclude = pd.Index([f"s{i:02d}" for i in range(10, 30)])  # проверены недавно
    picks = [
        visit_list(ranked, 12, 0.5, visit_rng(7, PERIODS[-1]), exclude).index.tolist()
        for _ in range(2)
    ]
    assert picks[0] == picks[1]  # тот же месяц и seed — те же случайные
    random_ids = set(picks[0][6:])
    assert random_ids <= {"s00", "s01", "s02", "s03"} | {f"s{i}" for i in range(32, 40)}
    other_month = visit_list(ranked, 12, 0.5, visit_rng(7, PERIODS[-2]), exclude)
    assert len(other_month) == 12


def test_visit_list_without_volume_follows_risk_and_handles_small_k():
    ranked = _ranked().drop(columns=S.SHORTFALL_M3)
    visits = visit_list(ranked, k=5, random_share=0.0, rng=visit_rng(1, PERIODS[-1]))
    assert visits.index.tolist() == ["s00", "s01", "s02", "s03", "s04"]
    one = visit_list(_ranked(), k=1, random_share=0.1, rng=visit_rng(1, PERIODS[-1]))
    assert one[S.VISIT_TYPE].tolist() == [S.VISIT_BY_LIST]


def test_recently_inspected():
    inspections = pd.DataFrame(
        {
            S.SUBSCRIBER_ID: ["a", "b", "c"],
            S.INSPECTION_DATE: pd.to_datetime(["2024-12-15", "2024-07-01", "2024-06-30"]),
            S.VIOLATION_LABEL: [0, 1, 0],
        }
    )
    recent = recently_inspected(inspections, pd.Timestamp("2024-12-01"), 6)
    assert sorted(recent) == ["a", "b"]  # июль–декабрь
    assert recently_inspected(None, pd.Timestamp("2024-12-01"), 6).empty


def test_annotate_adds_volume_tenge_and_reason():
    wide = _wide({"a": [10.0] * 12 + [4.0] * 12, "b": [10.0] * 24})
    features = pd.DataFrame(
        {"dev_seasonal_mean": [-0.6, 0.0], "peer_deviation": [0.0, 0.0]}, index=["a", "b"]
    )
    ranked = rank_subscribers(pd.Series([0.9, 0.1], index=["a", "b"]), RankingConfig())
    out = annotate(ranked, wide, features, RankingConfig(gas_price_tenge_per_m3=100.0))
    assert out.loc["a", S.SHORTFALL_M3] == pytest.approx(72.0)
    assert out.loc["a", S.SHORTFALL_TENGE] == pytest.approx(7200.0)
    assert out.loc["a", S.RISK_REASON].startswith("Падение")
    assert S.SHORTFALL_M3 not in ranked  # исходный рейтинг не меняется
    # цена не задана: м³ есть, тенге нет
    no_price = annotate(ranked, wide, features, RankingConfig())
    assert no_price.loc["a", S.SHORTFALL_M3] == pytest.approx(72.0)
    assert no_price[S.SHORTFALL_TENGE].isna().all()
