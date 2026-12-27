import numpy as np
import pandas as pd

from src.data import schema as S
from src.evaluation.diagnostics import (
    bootstrap_intervals,
    monthly_metrics,
    peer_deviations,
    ranked_checks,
)


def test_peer_deviations_ignore_missing_values_and_handle_ties():
    peers = pd.DataFrame({"same": [1, 1, 1], "low": [2, 3, np.nan], "missing": [np.nan] * 3})
    values = pd.Series({"same": 1, "low": 0, "missing": 1, "unknown": np.nan})
    result = peer_deviations(values, peers)
    assert result.index.tolist() == ["low", "same"]
    assert result["Перцентиль"].tolist() == [0, 50]
    assert result.loc["low", "Для сравнения"] == 2
    assert peer_deviations(values, peers.iloc[:0]).empty


def test_monthly_ranking_uses_local_budget_and_stable_ties():
    predictions = pd.DataFrame(
        {
            S.SUBSCRIBER_ID: ["a", "b", "a"],
            S.INSPECTION_DATE: ["2025-01-01", "2025-01-05", "2025-02-01"],
            S.VIOLATION_LABEL: [0, 1, 0],
            S.RISK_SCORE: [0.8, 0.8, 0.2],
        }
    )
    assert ranked_checks(predictions).iloc[0][S.SUBSCRIBER_ID] == "a"
    months = monthly_metrics(predictions, 3)
    assert list(months["В списке"]) == [2, 1]
    assert np.isnan(months["Recall@K"].iloc[1])
    stats = bootstrap_intervals(predictions, 1)
    assert stats.loc["Precision@1", "Оценка"] == 0
    assert stats.loc["Recall@1", "Реплик с оценкой"] < 2000
    same_subscriber = predictions.loc[predictions[S.SUBSCRIBER_ID] == "a"]
    assert bootstrap_intervals(same_subscriber, 1)["2,5%"].isna().all()
