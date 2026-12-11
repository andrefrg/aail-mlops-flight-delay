"""Flight features available at prediction time."""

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
    """Prepare the original flight inputs."""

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


def _hhmm_to_minutes(series):
    strings = series.fillna("").astype(str).str.strip()
    valid = valid_hhmm(strings)
    values = numeric(strings)
    minutes = (values.floordiv(100) % 24) * 60 + values.mod(100)
    return minutes.where(valid, np.nan).astype(float)


SCHEDULE_NUMERIC_COLUMNS = ("dep_minutes", "arr_minutes", "scheduled_speed")
ROUTE_CATEGORICAL_COLUMNS = ("route", "carrier_route")


class ScheduleFlightFeatures(FlightFeatures):
    """Add continuous departure/arrival minutes and scheduled speed from the 8 base inputs."""

    def transform(self, X):
        frame = canonical_inputs(X)
        output = super().transform(frame)
        output["dep_minutes"] = _hhmm_to_minutes(frame["CRSDepTime"])
        output["arr_minutes"] = _hhmm_to_minutes(frame["CRSArrTime"])
        output["scheduled_speed"] = (output["Distance"] / output["CRSElapsedTime"]).astype(float)
        return output


class RouteFlightFeatures(ScheduleFlightFeatures):
    """Derive directed route and operating carrier by route from scheduled inputs."""

    def transform(self, X):
        output = super().transform(X)
        route = output["Origin"].astype("string").str.cat(output["Dest"].astype("string"), sep="|")
        carrier_route = output["Reporting_Airline"].astype("string").str.cat(route, sep="|")
        for column, values in zip(ROUTE_CATEGORICAL_COLUMNS, (route, carrier_route)):
            output[column] = values.astype(object).where(values.notna(), np.nan)
        return output


# Aliases for the published manifest and models that only stored column names.
LEGACY_RAW_ALIASES = {
    "Flight_Number_Reporting_Airline": "OP_CARRIER_FL_NUM",
    "OriginState": "ORIGIN_STATE_ABR",
    "DestState": "DEST_STATE_ABR",
    "OriginCityMarketID": "ORIGIN_CITY_MARKET_ID",
    "DestCityMarketID": "DEST_CITY_MARKET_ID",
}


def legacy_feature_schema(names):
    return [
        {"name": name, "type": "categorical", "request_field": LEGACY_RAW_ALIASES.get(name, name)}
        for name in names
    ]


class ExtendedRawFlightFeatures(FlightFeatures):
    """Apply the baseline transformer and the schema saved with the model."""

    feature_schema = None  # Older serialized models only have additional_features.

    def __init__(self, additional_features=None, feature_schema=None):
        self.additional_features = additional_features
        self.feature_schema = feature_schema

    def raw_inputs(self, records):
        frame = pd.DataFrame(records)
        schema = self.feature_schema or legacy_feature_schema(self.additional_features or ())
        inputs = frame.reindex(columns=[field["name"] for field in schema])
        for field in schema:
            name, alias = field["name"], field["request_field"]
            values = inputs[name].astype("string").str.strip().replace("", pd.NA)
            if alias in frame and alias != name:
                values = values.fillna(frame[alias].astype("string").str.strip().replace("", pd.NA))
            inputs[name] = numeric(values).astype(float) if field["type"] == "numeric" else values
        return inputs

    def transform(self, X):
        output = super().transform(X)
        inputs = self.raw_inputs(X)
        for column in inputs.select_dtypes(include="string"):
            inputs[column] = inputs[column].fillna("__missing__").astype(str)
        return pd.concat([output, inputs], axis=1)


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
