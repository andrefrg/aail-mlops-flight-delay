"""Explicit feature allowlist: outcomes and identifiers never enter the estimator."""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from flight_delay.data.audit import BASE_FEATURES, numeric, valid_hhmm


LEADERBOARD_INPUT_NAMES = {
    "FlightDate": "FL_DATE",
    "Reporting_Airline": "OP_UNIQUE_CARRIER",
    "Origin": "ORIGIN",
    "Dest": "DEST",
    "CRSDepTime": "CRS_DEP_TIME",
    "CRSArrTime": "CRS_ARR_TIME",
    "CRSElapsedTime": "CRS_ELAPSED_TIME",
    "Distance": "DISTANCE",
}


def canonical_inputs(records):
    frame = records.copy() if isinstance(records, pd.DataFrame) else pd.DataFrame(records)
    for field, leaderboard_name in LEADERBOARD_INPUT_NAMES.items():
        if leaderboard_name not in frame:
            continue
        alternative = frame[leaderboard_name]
        if field not in frame:
            frame[field] = alternative
            continue
        primary = frame[field]
        present = primary.notna() & primary.astype(str).str.strip().ne("")
        if field == "FlightDate":
            overlap = present & alternative.notna() & alternative.astype(str).str.strip().ne("")
            if (primary.loc[overlap].astype(str) != alternative.loc[overlap].astype(str)).any():
                raise ValueError("Conflicting FlightDate and FL_DATE fields")
        frame[field] = primary.where(present, alternative)
    missing = sorted(set(BASE_FEATURES) - set(frame.columns))
    if missing:
        raise ValueError(f"Missing required fields: {missing}")
    # Selection is explicit, even if a historical row contains ArrDelay or other outcomes.
    return frame[BASE_FEATURES].copy()


class FlightFeatures(TransformerMixin, BaseEstimator):
    """Prepare the eight raw inputs used by the baseline models."""

    def fit(self, X, y=None):
        self.transform(X)
        return self

    def transform(self, X):
        frame = canonical_inputs(X)
        dates = pd.to_datetime(frame["FlightDate"], format="%Y-%m-%d", errors="coerce")
        if dates.isna().any():
            raise ValueError("FlightDate must be a valid YYYY-MM-DD date")
        output = pd.DataFrame(index=frame.index)
        for field in ["Reporting_Airline", "Origin", "Dest"]:
            output[field] = (
                frame[field].fillna("").astype(str).str.strip().replace("", "__missing__")
            )
        output["month"] = dates.dt.month.astype(str)
        output["weekday"] = dates.dt.dayofweek.astype(str)
        output["day_of_month"] = dates.dt.day.astype(float)
        for field, destination in [
            ("CRSDepTime", "departure_hour"),
            ("CRSArrTime", "arrival_hour"),
        ]:
            strings = frame[field].fillna("").astype(str).str.strip()
            valid = valid_hhmm(strings)
            if (strings.ne("") & ~valid).any():
                raise ValueError(f"{field} must be HHMM (0000..2359, or 2400)")
            hours = (numeric(strings).floordiv(100) % 24).astype("Int64").astype(str)
            output[destination] = hours.where(valid, "__missing__")
        for field in ["CRSElapsedTime", "Distance"]:
            values = numeric(frame[field])
            output[field] = values.where(values.gt(0), np.nan).astype(float)
        return output


def categorical_columns():
    return [
        "Reporting_Airline",
        "Origin",
        "Dest",
        "month",
        "weekday",
        "departure_hour",
        "arrival_hour",
    ]


def numeric_columns():
    return ["day_of_month", "CRSElapsedTime", "Distance"]


def serving_frame(records):
    """Canonical raw schema for sklearn and MLflow's typed pyfunc input signature."""
    frame = canonical_inputs(records)
    for field in ["FlightDate", "Reporting_Airline", "Origin", "Dest", "CRSDepTime", "CRSArrTime"]:
        frame[field] = frame[field].fillna("").astype(str)
    for field in ["CRSElapsedTime", "Distance"]:
        frame[field] = numeric(frame[field]).astype("float64")
    return frame
