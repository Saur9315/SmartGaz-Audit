import numpy as np
import pandas as pd
import pytest

from src.data import schema as S
from src.features.engineering import FEATURES, build_features, build_features_asof


def _wide(values: dict[str, list[float]], start: str = "2022-01-01") -> pd.DataFrame:
    n = len(next(iter(values.values())))
    columns = pd.date_range(start, periods=n, freq="MS")
    return pd.DataFrame(values, index=columns).T.rename_axis(S.SUBSCRIBER_ID)


def _attrs(index) -> pd.DataFrame:
    return pd.DataFrame({S.REGION: "R", S.SUBSCRIBER_TYPE: "T"}, index=index)


def test_all_registered_features_are_built(prepared):
    features = build_features(prepared.wide, prepared.attributes)
    assert list(features.columns) == list(FEATURES)
    assert features.index.equals(prepared.wide.index)
    assert not np.isinf(features.to_numpy()).any()


def test_no_future_leakage(prepared):
    as_of = prepared.periods[24]
    before = build_features(prepared.wide, prepared.attributes, as_of=as_of)
    changed = prepared.wide.copy()
    changed.loc[:, changed.columns >= as_of] *= 100  # «будущее» меняется кардинально
    after = build_features(changed, prepared.attributes, as_of=as_of)
    pd.testing.assert_frame_equal(before, after)


def test_short_history_gives_nan_not_error():
    wide = _wide({"A": [10.0] * 8})
    features = build_features(wide, _attrs(wide.index))
    assert features.loc["A", "mean_3m"] == pytest.approx(10.0)
    assert np.isnan(features.loc["A", "dev_hist_mean"])  # нужно 24 месяца
    assert np.isnan(features.loc["A", "seasonal_amplitude_change"])


def test_drop_is_detected_by_seasonal_deviation():
    season = [100, 90, 70, 50, 30, 20, 20, 20, 30, 50, 70, 90]
    normal = season * 3
    theft = season * 2 + [v * 0.5 for v in season]
    wide = _wide({"normal": normal, "theft": theft})
    f = build_features(wide, _attrs(wide.index))
    assert f.loc["normal", "dev_seasonal_mean"] == pytest.approx(0.0, abs=1e-9)
    assert f.loc["theft", "dev_seasonal_mean"] == pytest.approx(-0.5)
    assert f.loc["theft", "dev_hist_mean"] == pytest.approx(-0.5)
    assert f.loc["theft", "n_anomalous_months_12m"] == 0  # ровно 50% — ещё не «аномалия»


def test_flat_consumption_shrinks_seasonal_amplitude():
    season = [100, 90, 70, 50, 30, 20, 20, 20, 30, 50, 70, 90]
    wide = _wide({"flat": season * 2 + [40.0] * 12})
    f = build_features(wide, _attrs(wide.index))
    assert f.loc["flat", "seasonal_amplitude_change"] == pytest.approx(-1.0)


def test_build_features_asof_aligns_rows(prepared):
    rows = pd.DataFrame(
        {
            S.SUBSCRIBER_ID: [prepared.wide.index[0], prepared.wide.index[1]],
            S.AS_OF: [prepared.periods[20], prepared.periods[30]],
        },
        index=[10, 11],
    )
    out = build_features_asof(prepared.wide, prepared.attributes, rows)
    assert list(out.index) == [10, 11]
    expected = build_features(prepared.wide, prepared.attributes, as_of=prepared.periods[30])
    pd.testing.assert_series_equal(
        out.loc[11], expected.loc[prepared.wide.index[1]], check_names=False
    )
