import numpy as np
import pandas as pd
import pytest

from src.data import schema as S
from src.monitoring.drift import (
    PSI_SIGNIFICANT,
    build_profile,
    drift_report,
    psi,
    retraining_recommendation,
)
from src.monitoring.performance import performance_over_time

rng = np.random.default_rng(0)


def test_psi_same_distribution_is_small():
    a, b = rng.normal(size=5000), rng.normal(size=5000)
    assert psi(a, b) < 0.02


def test_psi_shifted_distribution_is_large():
    a, b = rng.normal(size=5000), rng.normal(loc=1.0, size=5000)
    assert psi(a, b) > PSI_SIGNIFICANT


def test_psi_handles_discrete_and_missing_values():
    a = np.array([0, 0, 0, 1, 1, 2, np.nan] * 50, dtype=float)
    assert psi(a, a) == pytest.approx(0.0, abs=1e-9)


def test_drift_report_and_recommendation():
    X_ref = pd.DataFrame({"f1": rng.normal(size=2000), "f2": rng.normal(size=2000)})
    scores_ref = pd.Series(rng.uniform(size=2000))
    profile = build_profile(X_ref, scores_ref)

    stable = drift_report(profile, X_ref, scores_ref)
    assert set(stable["feature"]) == {"f1", "f2", "Risk Score"}
    assert not retraining_recommendation(stable)[0]

    X_cur = X_ref.assign(f1=X_ref["f1"] + 2)
    drifted = drift_report(profile, X_cur, scores_ref.pow(4))
    assert drifted.set_index("feature").at["f1", "status"] == "значимый дрейф"
    assert retraining_recommendation(drifted)[0]


def test_profile_is_json_compatible():
    import json

    X = pd.DataFrame({"f": [1.0, 2.0, np.nan]})
    json.dumps(build_profile(X, pd.Series([0.1, 0.2, 0.3])))


def test_performance_over_time():
    n = 200
    df = pd.DataFrame(
        {
            S.INSPECTION_DATE: pd.date_range("2024-01-01", periods=n, freq="D"),
            S.RISK_SCORE: rng.uniform(size=n),
        }
    )
    df[S.VIOLATION_LABEL] = (df[S.RISK_SCORE] > 0.8).astype(int)  # идеальная модель
    perf = performance_over_time(df, top_fraction=0.2)
    assert len(perf) >= 2
    assert (perf["precision_top"] >= perf["base_rate"]).all()
    assert performance_over_time(pd.DataFrame()).empty
