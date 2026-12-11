"""Historical schedule and delay context, built from dated monthly snapshots."""

from collections import Counter, defaultdict
from functools import lru_cache

import numpy as np
import pandas as pd
from sklearn.utils.validation import check_is_fitted

from flight_delay.data.audit import eligible_mask, numeric, sha256, valid_hhmm
from flight_delay.features.build import FlightFeatures, canonical_inputs

PRESSURE_COLUMNS = ("origin_scheduled_departures", "dest_scheduled_arrivals")
SERVICE_RISK_COLUMNS = (
    "historical_moderate_rate", "historical_severe_rate", "historical_service_count",
)
RISK_GROUPS = ("airline", "route", "origin", "dest")
GROUP_RISK_COLUMNS = {
    group: (f"historical_{group}_moderate_rate", f"historical_{group}_severe_rate")
    for group in RISK_GROUPS
}
RISK_COLUMNS = SERVICE_RISK_COLUMNS + tuple(
    column for columns in GROUP_RISK_COLUMNS.values() for column in columns
)
SCHEDULE_FIELDS = {
    PRESSURE_COLUMNS[0]: ("Origin", "CRSDepTime"),
    PRESSURE_COLUMNS[1]: ("Dest", "CRSArrTime"),
}
RISK_FIELDS = ("Reporting_Airline", "Origin", "Dest")
KEY_SEPARATOR = "\x1f"


def identifier(values):
    values = values.astype("string").str.strip()
    return values.mask(values.eq("") | values.str.contains(KEY_SEPARATOR, regex=False))


def schedule_keys(frame, dates, airport_field, time_field):
    airport = identifier(frame[airport_field])
    times = numeric(frame[time_field]).where(valid_hhmm(frame[time_field]))
    # Both profiles use the origin service date. The arrival date is unavailable.
    weekday = dates.dt.dayofweek.astype("Int8").astype("string")
    keys = weekday.str.cat(airport, sep=KEY_SEPARATOR)
    hour = (times // 100 % 24).astype("Int8").astype("string")
    return keys.str.cat(hour, sep=KEY_SEPARATOR), airport


def read_monthly_history(data_dir, sources, end, chunksize, *, pressure=True):
    """Reduce original BTS rows to counts. Only complete service months are retained."""
    end = pd.Timestamp(end).replace(day=1)
    history = {}
    usecols = ["FlightDate", *RISK_FIELDS, "Cancelled", "Diverted", "ArrDelay"]
    schedule_fields = SCHEDULE_FIELDS if pressure else {}
    usecols += [time for _, time in schedule_fields.values()]
    for source in sources:
        path = data_dir / source["file"]
        before = path.stat()
        if before.st_size != source["bytes"] or sha256(path) != source["sha256"]:
            raise ValueError(f"{path.name} differs from the prepared dataset manifest")
        print(f"Reading historical context from {path.name}", flush=True)
        with pd.read_csv(path, usecols=usecols, dtype=str, chunksize=chunksize,
                         keep_default_na=False) as reader:
            for frame in reader:
                dates = pd.to_datetime(frame["FlightDate"].str.strip(), format="%Y-%m-%d",
                                       errors="coerce")
                dates = dates.where(dates.lt(end)).dropna()
                for month, month_dates in dates.groupby(dates.dt.to_period("M")):
                    summary = history.setdefault(month, {
                        "traffic": {column: Counter() for column in PRESSURE_COLUMNS},
                        "airports": {column: set() for column in PRESSURE_COLUMNS},
                        "dates": set(),
                        "risk": {field: Counter() for field in ("all", "moderate", "severe")},
                    })
                    rows = frame.loc[month_dates.index]
                    if pressure:
                        summary["dates"].update(month_dates.unique())
                    for column, (airport, time) in schedule_fields.items():
                        keys, airports = schedule_keys(rows, month_dates, airport, time)
                        summary["traffic"][column].update(keys.value_counts().to_dict())
                        summary["airports"][column].update(airports[keys.notna()].unique())
                    eligible = rows.loc[eligible_mask(rows)]
                    delay = numeric(eligible["ArrDelay"])
                    airline, origin, dest = (
                        identifier(eligible[field]).fillna("") for field in RISK_FIELDS
                    )
                    keys = airline.str.cat([origin, dest], sep=KEY_SEPARATOR)
                    summary["risk"]["all"].update(keys.value_counts().to_dict())
                    summary["risk"]["moderate"].update(
                        keys[delay.ge(15) & delay.lt(60)].value_counts().to_dict()
                    )
                    summary["risk"]["severe"].update(keys[delay.ge(60)].value_counts().to_dict())
        after = path.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise RuntimeError(f"History source changed during reading: {path}")
    return history


def risk_snapshot(counts, prior_strength):
    totals = [sum(counts[field].values()) for field in ("all", "moderate", "severe")]
    groups = {name: {} for name in RISK_GROUPS}
    if not totals[0]:
        return ({}, {}, {}, [np.nan, np.nan, 0]), groups
    global_rates = [totals[1] / totals[0], totals[2] / totals[0], 0]
    services = {}
    for key, count in counts["all"].items():
        airline, origin, dest = key.split(KEY_SEPARATOR)
        route = f"{origin}{KEY_SEPARATOR}{dest}" if origin and dest else ""
        values = [count, counts["moderate"][key], counts["severe"][key]]
        if airline and route:
            services[key] = values
        for name, group in zip(RISK_GROUPS, (airline, route, origin, dest)):
            if group:
                group_total = groups[name].setdefault(group, [0, 0, 0])
                for index, value in enumerate(values):
                    group_total[index] += value

    def smooth(values, prior):
        count, moderate, severe = values
        return [
            (moderate + prior_strength * prior[0]) / (count + prior_strength),
            (severe + prior_strength * prior[1]) / (count + prior_strength),
            int(count),
        ]

    groups = {
        name: {key: smooth(values, global_rates) for key, values in table.items()}
        for name, table in groups.items()
    }
    services = {
        key: smooth(values, groups["route"][key.split(KEY_SEPARATOR, 1)[1]])
        for key, values in services.items()
    }
    risk = services, groups["route"], groups["airline"], global_rates
    airports = {name: groups[name] for name in ("origin", "dest")}
    return risk, airports


class HistoricalFlightFeatures(FlightFeatures):
    """Train in monthly cohorts and serve from the final frozen reference tables."""

    def __init__(self, pressure=False, risk=False, label_lag_days=90,
                 label_release_dates=None, prior_strength=100):
        self.pressure = pressure
        self.risk = risk
        self.label_lag_days = label_lag_days
        self.label_release_dates = label_release_dates
        self.prior_strength = prior_strength

    def _snapshot(self, history, cutoff):
        snapshot = {}
        months = [(month, values) for month, values in history.items()
                  if (month + 1).start_time <= cutoff]
        if self.pressure:
            days = Counter(pd.Timestamp(date).dayofweek for _, values in months
                           for date in values["dates"])
            snapshot["weekdays"] = sorted(days)
            for column in PRESSURE_COLUMNS:
                counts, airports = Counter(), set()
                for _, values in months:
                    counts.update(values["traffic"][column])
                    airports.update(values["airports"][column])
                averages = {key: count / days[int(key.split(KEY_SEPARATOR, 1)[0])]
                            for key, count in counts.items()}
                snapshot[column] = (averages, sorted(airports))
        if self.risk:
            counts = {field: Counter() for field in ("all", "moderate", "severe")}
            for month, values in months:
                released = (self.label_release_dates or {}).get(str(month))
                if released:
                    available = pd.Timestamp(released)
                elif self.label_lag_days is not None:
                    available = (month + 1).start_time + pd.Timedelta(days=self.label_lag_days)
                else:
                    continue
                if available <= cutoff:
                    for field in counts:
                        counts[field].update(values["risk"][field])
            snapshot["risk"], snapshot["risk_airports"] = risk_snapshot(counts, self.prior_strength)
        return snapshot

    def _values(self, frame, dates, snapshot):
        output = pd.DataFrame(index=frame.index)
        if self.pressure:
            has_coverage = dates.dt.dayofweek.isin(snapshot["weekdays"])
            for column, (airport, time) in SCHEDULE_FIELDS.items():
                keys, airports = schedule_keys(frame, dates, airport, time)
                averages, known_airports = snapshot[column]
                output[column] = keys.map(averages).fillna(0.0).where(
                    has_coverage & keys.notna() & airports.isin(known_airports)
                )
        if self.risk:
            airline, origin, dest = (identifier(frame[field]) for field in RISK_FIELDS)
            route = origin.str.cat(dest, sep=KEY_SEPARATOR)
            service = airline.str.cat(route, sep=KEY_SEPARATOR)
            services, routes, airlines, global_rates = snapshot["risk"]
            service_values = service.map(services)
            route_values, airline_values = route.map(routes), airline.map(airlines)
            values = service_values.combine_first(route_values).combine_first(airline_values)
            rate_rows = [value if isinstance(value, list) else global_rates for value in values]
            output[list(SERVICE_RISK_COLUMNS)] = np.asarray(rate_rows, dtype=float).reshape(-1, 3)
            output[SERVICE_RISK_COLUMNS[-1]] = [
                rates[-1] if isinstance(rates, list) else 0 for rates in service_values
            ]
            # Previously fitted pipelines only expect the three service features.
            if "risk_airports" in snapshot:
                airports = snapshot["risk_airports"]
                profiles = (airline_values, route_values, origin.map(airports["origin"]),
                            dest.map(airports["dest"]))
                for columns, profile in zip(GROUP_RISK_COLUMNS.values(), profiles):
                    rates = [value[:2] if isinstance(value, list) else global_rates[:2]
                             for value in profile]
                    output[list(columns)] = np.asarray(rates, dtype=float).reshape(-1, 2)
        return output

    def fit(self, X, y=None, *, history, cutoff):
        if history is None or cutoff is None:
            raise ValueError("Historical features require reference data and a training cutoff")
        if self.risk:
            if not np.isfinite(self.prior_strength) or self.prior_strength <= 0:
                raise ValueError("The historical risk prior must be positive and finite")
            lag = self.label_lag_days
            if lag is not None and (type(lag) is not int or lag < 0):
                raise ValueError("The label lag must be a nonnegative integer or null")
            for month, released in (self.label_release_dates or {}).items():
                if not pd.Timestamp(released) >= (pd.Period(month, freq="M") + 1).start_time:
                    raise ValueError(f"Release date for {month} must follow the service month")
        self.cutoff_ = pd.Timestamp(cutoff).strftime("%Y-%m-%d")
        self.snapshot_ = self._snapshot(history, pd.Timestamp(cutoff))
        return self

    def fit_transform(self, X, y=None, *, history, cutoff):
        frame = canonical_inputs(X)
        original_index = frame.index
        frame = frame.reset_index(drop=True)
        dates = pd.to_datetime(frame["FlightDate"], format="%Y-%m-%d")
        if dates.empty or dates.isna().any() or dates.ge(pd.Timestamp(cutoff)).any():
            raise ValueError("Historical feature training requires valid dates before the cutoff")
        base = super().transform(X)
        self.fit(X, y, history=history, cutoff=cutoff)
        parts = [
            self._values(frame.loc[month_dates.index], month_dates,
                         self._snapshot(history, month.start_time))
            for month, month_dates in dates.groupby(dates.dt.to_period("M"))
        ]
        context = pd.concat(parts).reindex(frame.index)
        context.index = original_index
        return pd.concat([base, context], axis=1)

    def transform(self, X):
        check_is_fitted(self, "snapshot_")
        frame = canonical_inputs(X)
        base = super().transform(X)
        dates = pd.to_datetime(frame["FlightDate"], format="%Y-%m-%d")
        context = self._values(frame, dates, self.snapshot_)
        return pd.concat([base, context.where(dates.ge(self.cutoff_), axis=0)], axis=1)


class DailyDelayHistory:
    """Prepared flight outcomes for offline replay. Instances are never exported with a model."""

    def __init__(self, partitions):
        self.partitions = defaultdict(list)
        for path in partitions:
            month = path.parent.name.split("=", 1)[1]
            self.partitions[month].append(path)
        self.months = {}
        self.snapshot = lru_cache(maxsize=32)(self._snapshot)

    def _read_month(self, month):
        counts = []
        for path in self.partitions.get(month, []):
            rows = pd.read_parquet(path, columns=["FlightDate", *RISK_FIELDS, "target"])
            airline, origin, dest = (identifier(rows[field]).fillna("") for field in RISK_FIELDS)
            service = airline.str.cat([origin, dest], sep=KEY_SEPARATOR)
            grouped = rows.assign(service=service).groupby(["FlightDate", "service", "target"])
            counts.append(grouped.size())
        if not counts:
            return {}
        totals = pd.concat(counts).groupby(level=[0, 1, 2]).sum()
        totals = totals.unstack(fill_value=0).reindex(
            columns=["on_time", "moderate_delay", "severe_delay"], fill_value=0
        ).astype("int32")
        return {
            day: values.droplevel("FlightDate")
            for day, values in totals.groupby(level="FlightDate", sort=False)
        }

    def _snapshot(self, day, prior_strength):
        month = day[:7]
        if month not in self.months:
            self.months[month] = self._read_month(month)
        counts = self.months[month].get(day)
        if counts is None:
            return empty_daily_snapshot(prior_strength)
        return daily_risk_snapshot({
            "all": counts.sum(axis=1).to_dict(),
            "moderate": counts["moderate_delay"].to_dict(),
            "severe": counts["severe_delay"].to_dict(),
        }, prior_strength)


def daily_risk_snapshot(counts, prior_strength):
    risk, airports = risk_snapshot(counts, prior_strength)
    return {"risk": risk, "risk_airports": airports}


def empty_daily_snapshot(prior_strength):
    return daily_risk_snapshot(
        {field: Counter() for field in ("all", "moderate", "severe")}, prior_strength
    )


class PreviousDayRiskFeatures(HistoricalFlightFeatures):
    """Use exactly the previous service date when a daily reference is provided."""

    def __init__(self, prior_strength=100):
        super().__init__(risk=True, prior_strength=prior_strength)

    def fit(self, X, y=None, *, history, cutoff):
        if not isinstance(history, DailyDelayHistory) or cutoff is None:
            raise ValueError("Previous-day risk requires a daily history and a training cutoff")
        if not np.isfinite(self.prior_strength) or self.prior_strength <= 0:
            raise ValueError("The previous-day risk prior must be positive and finite")
        self.snapshot_ = empty_daily_snapshot(self.prior_strength)
        return self

    def fit_transform(self, X, y=None, *, history, cutoff):
        self.fit(X, y, history=history, cutoff=cutoff)
        dates = pd.to_datetime(canonical_inputs(X)["FlightDate"], format="%Y-%m-%d")
        if dates.empty or dates.isna().any() or dates.ge(pd.Timestamp(cutoff)).any():
            raise ValueError("Previous-day risk training requires valid dates before the cutoff")
        return self.transform_with_history(X, history)

    def transform_with_history(self, X, history):
        check_is_fitted(self, "snapshot_")
        base = FlightFeatures.transform(self, X)
        frame = canonical_inputs(X).reset_index(drop=True)
        dates = pd.to_datetime(frame["FlightDate"], format="%Y-%m-%d")
        if history is None or frame.empty:
            context = self._values(frame, dates, self.snapshot_)
        else:
            context = pd.concat([
                self._values(
                    frame.loc[day_dates.index], day_dates,
                    history.snapshot((day - pd.Timedelta(days=1)).date().isoformat(),
                                     self.prior_strength),
                )
                for day, day_dates in dates.groupby(dates)
            ]).reindex(frame.index)
        context.index = base.index
        return pd.concat([base, context], axis=1)

    def transform(self, X):
        return self.transform_with_history(X, None)
