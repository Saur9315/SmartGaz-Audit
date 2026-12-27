"""Draft interfaces for business-case data quality and activity sectors.

No actual KBP records or raw strings are embedded here. Integrate with ranking
only after team review. The gate never generates a risk score or theft label.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Mapping

import numpy as np
import pandas as pd

SECTORS = (
    "agriculture",
    "manufacturing",
    "energy_utilities",
    "construction",
    "retail_wholesale",
    "food_hospitality",
    "transport_logistics",
    "education",
    "health_social",
    "public_services",
    "office_services",
    "other_services",
    "unknown",
)
UNKNOWN = "unknown"


def normalize_activity(value: object) -> str:
    if pd.isna(value):
        return ""
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", str(value)).casefold()).strip()


def map_sectors(activity: pd.Series, dictionary: Mapping[str, str]) -> pd.Series:
    """Exact, normalized vocabulary only; ambiguous mappings fail closed."""
    lookup: dict[str, str] = {}
    for label, sector in dictionary.items():
        key = normalize_activity(label)
        if not key or sector not in SECTORS:
            raise ValueError("empty activity or unknown sector")
        if key in lookup and lookup[key] != sector:
            raise ValueError("conflicting normalized activity keys")
        lookup[key] = sector
    return activity.map(normalize_activity).map(lookup).fillna(UNKNOWN).rename("sector")


def sector_snapshot(
    registry: pd.DataFrame, dictionary: Mapping[str, str], as_of: pd.Timestamp
) -> pd.Series:
    """Use only snapshots strictly before cutoff; conflicting latest values unknown.

    The 501 period is an observation proxy, not a guaranteed ingestion timestamp.
    A production historical evaluation needs the actual availability timestamp.
    """
    known = registry.loc[:, ["subscriber_id", "period", "activity_type"]].copy()
    known["period"] = pd.to_datetime(known["period"], errors="raise")
    known = known.loc[known["period"] < as_of]
    known["sector"] = map_sectors(known["activity_type"], dictionary)
    latest_period = known.groupby("subscriber_id")["period"].transform("max")
    latest = known.loc[known["period"].eq(latest_period)]
    return latest.groupby("subscriber_id")["sector"].agg(
        lambda values: values.iloc[0] if values.nunique() == 1 else UNKNOWN
    )


def peer_deviation_by_sector(
    mean_12m: pd.Series, regions: pd.Series, sectors: pd.Series, min_group: int = 30
) -> pd.Series:
    """Use region+reviewed sector; unknown and sparse groups produce NaN."""
    if min_group < 2:
        raise ValueError("min_group must be >= 2")
    table = pd.DataFrame({"value": mean_12m, "region": regions, "sector": sectors})
    eligible = (
        table["region"].notna()
        & table["region"].ne("")
        & table["sector"].isin(set(SECTORS) - {UNKNOWN})
        & np.isfinite(table["value"])
        & table["value"].ge(0)
    )
    group = table.loc[eligible].groupby(["region", "sector"])["value"]
    median = group.transform("median")
    count = group.transform("count")
    result = (table.loc[eligible, "value"] - median) / median.where(median > 0)
    return result.where(count >= min_group).reindex(table.index).rename("peer_deviation")


def quality_gate(
    readings: pd.DataFrame,
    expected: pd.DataFrame,
    accepted_files: pd.DataFrame,
    as_of: pd.Timestamp,
    lookback_months: int = 1,
) -> tuple[pd.DataFrame, pd.Index]:
    """Return review errors and eligible IDs for one cohort, never score errors.

    Inputs: 310 aggregates with subscriber_id, region, period, consumption_m3;
    expected active subscriber IDs/regions supplied by data owner; accepted_files
    region/period pairs from accepted 310 export manifest (not just file existence).
    as_of is exclusive, so it is the first day after the last complete month.
    """
    if lookback_months < 1 or as_of != as_of.to_period("M").start_time:
        raise ValueError("positive lookback and month-start cutoff required")
    cohort = expected.loc[:, ["subscriber_id", "region"]].copy()
    if cohort.isna().any().any() or cohort["subscriber_id"].duplicated().any():
        raise ValueError("expected cohort must contain unique non-null IDs and regions")
    periods = pd.date_range(end=as_of - pd.offsets.MonthBegin(), periods=lookback_months, freq="MS")
    grid = cohort.merge(pd.DataFrame({"period": periods}), how="cross")
    files = accepted_files.loc[:, ["region", "period"]].copy()
    files["period"] = (
        pd.to_datetime(files["period"], errors="raise").dt.to_period("M").dt.start_time
    )
    files = files.drop_duplicates().assign(file_ok=True)
    data = readings.loc[:, ["subscriber_id", "region", "period", "consumption_m3"]].copy()
    data["period"] = pd.to_datetime(data["period"], errors="raise").dt.to_period("M").dt.start_time
    keys = ["subscriber_id", "region", "period"]
    data = data.loc[data["period"].isin(periods)]
    data["value"] = pd.to_numeric(data["consumption_m3"], errors="coerce").astype(float)
    data["invalid"] = ~np.isfinite(data["value"])
    data["negative"] = data["value"] < 0
    row = data.groupby(keys, as_index=False).agg(
        n_rows=("value", "size"), negative=("negative", "any"), invalid=("invalid", "any")
    )
    joined = grid.merge(files, on=["region", "period"], how="left").merge(row, on=keys, how="left")
    conditions = {
        "missing_accepted_310": joined["file_ok"].ne(True),
        "missing_subscriber_month": joined["n_rows"].isna(),
        "duplicate_month": joined["n_rows"].gt(1),
        "negative_consumption": joined["negative"].eq(True),
        "invalid_consumption": joined["invalid"].eq(True),
    }
    errors = pd.concat(
        [joined.loc[mask, keys].assign(reason=reason) for reason, mask in conditions.items()],
        ignore_index=True,
    ).drop_duplicates()
    eligible = pd.Index(
        cohort.loc[~cohort["subscriber_id"].isin(errors["subscriber_id"]), "subscriber_id"]
    )
    return errors, eligible


def confirmed_volume_from_recalc(_recalc_m3: pd.Series) -> pd.Series:
    """Do not infer confirmed theft from accounting adjustments."""
    return pd.Series(np.nan, index=_recalc_m3.index, name="confirmed_m3")
