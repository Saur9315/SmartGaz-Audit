import numpy as np
import pandas as pd
import pytest

from src.data import schema as S
from src.data.adapters.sgcc import wide_daily_to_monthly
from src.data.loader import load_dataset
from src.data.preprocessing import derive_consumption, to_monthly, to_wide
from src.data.synthetic import generate_demo_data
from src.data.validator import DataValidationError, validate_inspections, validate_readings


def _readings(**overrides):
    df = pd.DataFrame(
        {
            S.SUBSCRIBER_ID: ["A", "A", "B"],
            S.READING_DATE: ["2024-01-25", "2024-02-25", "2024-01-25"],
            S.CONSUMPTION: [10.0, 12.0, 5.0],
        }
    )
    return df.assign(**overrides)


def test_missing_required_column_gives_clear_error():
    with pytest.raises(DataValidationError, match="subscriber_id"):
        validate_readings(pd.DataFrame({"date": ["2024-01-01"], "consumption": [1]}))


def test_value_column_required():
    with pytest.raises(DataValidationError, match="consumption"):
        validate_readings(pd.DataFrame({S.SUBSCRIBER_ID: ["A"], S.READING_DATE: ["2024-01-01"]}))


def test_dates_iso_and_day_first():
    df = _readings(**{S.READING_DATE: ["2024-01-25", "25.02.2024", "not a date"]})
    out, report = validate_readings(df)
    assert out[S.READING_DATE].tolist() == [pd.Timestamp("2024-01-25"), pd.Timestamp("2024-02-25")]
    assert any("дату" in i.message for i in report.issues)


def test_duplicates_negative_and_decimal_comma():
    df = pd.concat([_readings(), _readings().iloc[[0]]])
    df[S.CONSUMPTION] = ["10,5", "-3", "5", "10,5"]
    out, report = validate_readings(df)
    assert len(out) == 3
    assert out[S.CONSUMPTION].tolist()[0] == 10.5
    assert np.isnan(out[S.CONSUMPTION].tolist()[1])
    assert report.stats["n_duplicates"] == 1


def test_inspection_labels_are_normalized():
    df = pd.DataFrame(
        {
            S.SUBSCRIBER_ID: ["A", "B", "C", "D"],
            S.INSPECTION_DATE: ["2024-01-01"] * 4,
            S.VIOLATION_LABEL: ["да", "0", "True", "maybe"],
        }
    )
    out, report = validate_inspections(df)
    assert out[S.VIOLATION_LABEL].tolist() == [1, 0, 1]
    assert report.stats["n_violations"] == 2


def test_consumption_from_meter_readings():
    df = pd.DataFrame(
        {
            S.SUBSCRIBER_ID: ["A"] * 4,
            S.READING_DATE: pd.to_datetime(
                ["2024-01-01", "2024-02-01", "2024-03-01", "2024-04-01"]
            ),
            S.METER_READING: [100.0, 130.0, 150.0, 10.0],  # последняя — замена счётчика
        }
    )
    out = derive_consumption(df)
    assert out[S.CONSUMPTION].tolist()[1:3] == [30.0, 20.0]
    assert np.isnan(out[S.CONSUMPTION].iloc[3])


def test_daily_data_scaled_to_month():
    dates = pd.date_range("2024-01-01", "2024-02-29", freq="D")
    df = pd.DataFrame({S.SUBSCRIBER_ID: "A", S.READING_DATE: dates, S.CONSUMPTION: 2.0})
    df = df.drop(index=range(5, 15))  # пропущенные дни не должны выглядеть как падение
    monthly = to_monthly(df)
    assert monthly[S.CONSUMPTION].tolist() == pytest.approx([62.0, 58.0])


def test_wide_matrix_keeps_gaps_as_nan():
    monthly = pd.DataFrame(
        {
            S.SUBSCRIBER_ID: ["A", "A", "B"],
            S.PERIOD: pd.to_datetime(["2024-01-01", "2024-03-01", "2024-02-01"]),
            S.CONSUMPTION: [1.0, 3.0, 2.0],
        }
    )
    wide = to_wide(monthly)
    assert wide.shape == (2, 3)
    assert np.isnan(wide.loc["A", pd.Timestamp("2024-02-01")])


def test_sgcc_wide_to_monthly():
    wide = pd.DataFrame(
        {"CONS_NO": ["X1"], "FLAG": [1], "2014/1/1": [1.0], "2014/1/2": [3.0], "2014/2/1": [4.0]}
    )
    long = wide_daily_to_monthly(wide)
    jan = long.loc[long[S.READING_DATE] == pd.Timestamp("2014-01-01"), S.CONSUMPTION].item()
    assert jan == pytest.approx(2.0 * 31)


def test_generic_csv_with_column_mapping(tmp_path, config):
    src = pd.DataFrame({"ABONENT": ["A", "A"], "DATE": ["2024-01-01", "2024-02-01"], "M3": [1, 2]})
    src.to_csv(tmp_path / "raw.csv", index=False)
    from dataclasses import replace

    cfg = replace(
        config.data,
        source="csv",
        readings_path=tmp_path / "raw.csv",
        inspections_path=None,
        column_mapping={"ABONENT": S.SUBSCRIBER_ID, "DATE": S.READING_DATE, "M3": S.CONSUMPTION},
    )
    ds = load_dataset(cfg)
    assert ds.n_subscribers == 1
    assert not ds.has_labels


def test_demo_generator_is_deterministic():
    a = generate_demo_data(n_subscribers=50, n_months=30, inspection_start_month=18, seed=1)
    b = generate_demo_data(n_subscribers=50, n_months=30, inspection_start_month=18, seed=1)
    pd.testing.assert_frame_equal(a.readings, b.readings)
    pd.testing.assert_frame_equal(a.inspections, b.inspections)


def test_dataset_fingerprint_is_stable(dataset):
    assert dataset.fingerprint() == dataset.fingerprint()
    assert len(dataset.fingerprint()) == 16
