"""Small, pure-Python helpers for flight monitoring quality metrics."""

from bisect import bisect_right
import json
import math
import os
import random
import sqlite3
import time
from datetime import datetime
from contextlib import closing
from pathlib import Path
from urllib.parse import quote

from .store import connect


CLASSES = ("on_time", "moderate_delay", "severe_delay")
BIN_RETENTION_SECONDS = 14 * 24 * 3600


class Reference:
    def __init__(self, profile):
        self.profile = profile or {}
        self.numeric = self.profile.get("numeric", {})
        self.categorical = self.profile.get("categorical", {})
        self.subgroups = self.profile.get("subgroups", {})

    @staticmethod
    def _missing(value):
        if value is None:
            return True
        if value.__class__.__name__ == "NAType":
            return True
        if isinstance(value, float) and not math.isfinite(value):
            return True
        if isinstance(value, str) and not value.strip():
            return True
        try:
            import math as _math
            number = float(value)
            if not _math.isfinite(number):
                return True
        except (TypeError, ValueError, OverflowError):
            pass
        return False

    def bin_value(self, name, value):
        if name in self.numeric:
            if self._missing(value):
                return "__missing__"
            try:
                number = float(value)
            except (TypeError, ValueError, OverflowError):
                return "__missing__"
            if not math.isfinite(number):
                return "__missing__"
            edges = self.numeric[name].get("edges", [])
            index = bisect_right(edges, number)
            return f"b{index:02d}"

        spec = self.categorical.get(name)
        if spec is None:
            return "__missing__" if self._missing(value) else str(value).strip()
        if self._missing(value):
            return "__missing__"
        text = str(value).strip()
        known = set(spec.get("known", []))
        top = set(spec.get("top", []))
        if text not in known:
            return "__unseen__"
        if text not in top:
            return "other"
        return text

    def subgroup(self, dimension, value):
        if dimension == "all":
            return "all"
        if value is None:
            return "unknown"
        if isinstance(value, float) and not math.isfinite(value):
            return "unknown"
        text = str(value).strip()
        if not text:
            return "unknown"
        top = set(self.subgroups.get(dimension, []))
        return text if text in top else "other"

    def column_for(self, dimension, columns):
        names = set(columns)
        if dimension == "airline":
            for name in ("Reporting_Airline", "OP_UNIQUE_CARRIER"):
                if name in names:
                    return name
        if dimension == "origin":
            for name in ("Origin", "ORIGIN"):
                if name in names:
                    return name
        return None


_REFERENCE_CACHE = {}


def load_reference(path=None):
    path = Path(path or os.environ.get("REFERENCE_PROFILE_PATH", "/app/data/monitoring/reference.json"))
    try:
        stat = path.stat()
        key = (str(path), stat.st_mtime_ns, stat.st_size)
        if key in _REFERENCE_CACHE:
            return _REFERENCE_CACHE[key]
        profile = json.loads(path.read_text(encoding="utf-8"))
        result = Reference(profile)
        _REFERENCE_CACHE[key] = result
        return result
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        key = (str(path), -1, -1)
        _REFERENCE_CACHE[key] = None
        return None


def build_reference(frame, numeric, categorical, bins=10, top_k=30):
    import numpy as np
    import pandas as pd

    numeric_profile = {}
    for name in numeric:
        if name not in frame:
            continue
        values = pd.to_numeric(frame[name], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
        if values.empty:
            edges = []
        else:
            quantiles = np.linspace(0, 1, bins + 1)[1:-1]
            edges = sorted(
                {float(value) for value in values.quantile(quantiles).to_numpy()}
            )
        centers = pd.to_numeric(frame[name], errors="coerce").replace([np.inf, -np.inf], np.nan)
        binned = np.full(len(centers), "__missing__", dtype=object)
        finite = centers.notna().to_numpy()
        binned[finite] = np.array([
            f"b{bisect_right(edges, float(value)):02d}" for value in centers.to_numpy()[finite]
        ], dtype=object)
        counts = pd.Series(binned).value_counts()
        total = len(frame)
        numeric_profile[name] = {
            "edges": edges,
            "reference": {str(key): float(count) / total for key, count in counts.items()} if total else {},
        }

    categorical_profile = {}
    for name in categorical:
        if name not in frame:
            continue
        values = frame[name]
        cleaned = values.map(
            lambda value: "" if value is None else str(value).strip()
        )
        cleaned = cleaned.mask(values.isna() | cleaned.eq(""), "__missing__")
        known_values = cleaned[cleaned.ne("__missing__")].value_counts()
        known = sorted(str(value) for value in known_values.index)
        top = [str(value) for value in known_values.head(top_k).index]
        known_set = set(known)
        top_set = set(top)
        binned = cleaned.map(
            lambda value: (
                "__missing__" if value == "__missing__"
                else value if value in top_set
                else "other" if value in known_set
                else "__unseen__"
            )
        )
        counts = binned.value_counts()
        total = len(frame)
        categorical_profile[name] = {
            "known": known,
            "top": top,
            "reference": {str(key): float(count) / total for key, count in counts.items()} if total else {},
        }

    subgroup_profile = {}
    for dimension, name in (("airline", "Reporting_Airline"), ("origin", "Origin")):
        if name not in frame:
            continue
        values = frame[name].map(lambda value: "__missing__" if value is None or str(value).strip() == "" else str(value).strip())
        subgroup_profile[dimension] = [
            str(value) for value in values[values.ne("__missing__")].value_counts().head(top_k).index
        ]

    profile = {
        "numeric": numeric_profile,
        "categorical": categorical_profile,
        "subgroups": subgroup_profile,
        "bins": bins,
        "top_k": top_k,
    }
    return Reference(profile)


def _first_name(frame_columns, names):
    columns = set(frame_columns)
    for name in names:
        if name in columns:
            return name
    return None


def record_batch(path, mode, frame, predictions, reference, now=None):
    now = time.time() if now is None else float(now)
    hour = int(now // 3600)
    if hasattr(frame, "columns"):
        columns = list(frame.columns)
        rows = frame.to_dict("records")
    else:
        columns = list(frame[0].keys()) if frame else []
        rows = list(frame)
    prediction_list = list(predictions)
    if len(rows) != len(prediction_list):
        raise ValueError("predictions length must match frame length")

    airline_column = reference.column_for("airline", columns)
    origin_column = reference.column_for("origin", columns)
    feature_counts = {}
    prediction_counts = {}
    for index, row in enumerate(rows):
        prediction = str(prediction_list[index])
        prediction_counts[("all", "all", prediction)] = prediction_counts.get(("all", "all", prediction), 0) + 1
        if airline_column:
            subgroup = reference.subgroup("airline", row.get(airline_column))
            key = ("airline", subgroup, prediction)
            prediction_counts[key] = prediction_counts.get(key, 0) + 1
        if origin_column:
            subgroup = reference.subgroup("origin", row.get(origin_column))
            key = ("origin", subgroup, prediction)
            prediction_counts[key] = prediction_counts.get(key, 0) + 1

        for name in list(reference.numeric) + list(reference.categorical):
            value = row.get(name)
            if name in ("Month", "DayOfWeek") and name not in row:
                flight_date = row.get("FlightDate")
                if flight_date is None or not str(flight_date).strip():
                    flight_date = row.get("FL_DATE")
                try:
                    parsed = datetime.strptime(str(flight_date).strip(), "%Y-%m-%d")
                    value = parsed.month if name == "Month" else parsed.weekday()
                except (TypeError, ValueError):
                    value = None
            elif name not in row:
                continue
            binned = reference.bin_value(name, value)
            key = (str(mode), name, hour, binned)
            feature_counts[key] = feature_counts.get(key, 0) + 1

    with connect(path) as db:
        db.execute("BEGIN IMMEDIATE")
        for (dimension, subgroup, predicted), flights in prediction_counts.items():
            db.execute(
                """INSERT INTO monitor_predictions(mode,dimension,subgroup,predicted,flights)
                   VALUES (?,?,?,?,?)
                   ON CONFLICT(mode,dimension,subgroup,predicted)
                   DO UPDATE SET flights=flights+excluded.flights""",
                (str(mode), dimension, subgroup, predicted, flights),
            )
        for (feature_mode, feature, feature_hour, binned), flights in feature_counts.items():
            db.execute(
                """INSERT INTO monitor_feature_bins(mode,feature,hour,bin,flights)
                   VALUES (?,?,?,?,?)
                   ON CONFLICT(mode,feature,hour,bin)
                   DO UPDATE SET flights=flights+excluded.flights""",
                (feature_mode, feature, feature_hour, binned, flights),
            )
        if random.randrange(50) == 0:
            db.execute(
                "DELETE FROM monitor_feature_bins WHERE hour < ?",
                (int((now - BIN_RETENTION_SECONDS) // 3600),),
            )


def load_batch(leaderboard_path, mode, request_id):
    path = Path(leaderboard_path).resolve()
    uri = path.as_uri() + "?mode=ro"
    try:
        with closing(sqlite3.connect(uri, uri=True, timeout=5)) as db:
            row = db.execute(
                "SELECT instances,predictions FROM leaderboard_batches WHERE mode=? AND request_id=?",
                (str(mode), str(request_id)),
            ).fetchone()
        if row is None:
            return None
        instances = json.loads(row[0]) if row[0] is not None else None
        predictions = json.loads(row[1]) if row[1] is not None else None
        if not isinstance(instances, list) or not isinstance(predictions, list):
            return None
        return instances, predictions
    except (OSError, sqlite3.Error, json.JSONDecodeError, TypeError, ValueError):
        return None


def record_labels(path, mode, request_id, instances, predictions, labels, reference):
    if (
        not isinstance(instances, list)
        or not isinstance(predictions, list)
        or not isinstance(labels, list)
        or len(instances) != len(predictions)
        or len(instances) != len(labels)
    ):
        with connect(path) as db:
            db.execute("BEGIN IMMEDIATE")
            db.execute(
                """INSERT INTO monitor_label_batches(mode,result,batches)
                   VALUES (?,?,1) ON CONFLICT(mode,result)
                   DO UPDATE SET batches=batches+excluded.batches""",
                (str(mode), "mismatch"),
            )
        return "mismatch"

    with connect(path) as db:
        db.execute("BEGIN IMMEDIATE")
        cursor = db.execute(
            "INSERT OR IGNORE INTO monitor_labeled(mode,request_id) VALUES (?,?)",
            (str(mode), str(request_id)),
        )
        if cursor.rowcount == 0:
            db.execute(
                """INSERT INTO monitor_label_batches(mode,result,batches)
                   VALUES (?,?,1) ON CONFLICT(mode,result)
                   DO UPDATE SET batches=batches+excluded.batches""",
                (str(mode), "duplicate"),
            )
            return "duplicate"

        confusion = {}
        for instance, actual, predicted in zip(instances, labels, predictions):
            if not isinstance(instance, dict):
                continue
            actual_text = str(actual)
            predicted_text = str(predicted)
            key = ("all", "all", actual_text, predicted_text)
            confusion[key] = confusion.get(key, 0) + 1
            if reference is None:
                continue

            columns = set(instance)
            airline_column = reference.column_for("airline", columns)
            if airline_column:
                subgroup = reference.subgroup("airline", instance.get(airline_column))
                key = ("airline", subgroup, actual_text, predicted_text)
                confusion[key] = confusion.get(key, 0) + 1
            origin_column = reference.column_for("origin", columns)
            if origin_column:
                subgroup = reference.subgroup("origin", instance.get(origin_column))
                key = ("origin", subgroup, actual_text, predicted_text)
                confusion[key] = confusion.get(key, 0) + 1
        for (dimension, subgroup, actual, predicted), flights in confusion.items():
            db.execute(
                """INSERT INTO monitor_confusion(mode,dimension,subgroup,actual,predicted,flights)
                   VALUES (?,?,?,?,?,?)
                   ON CONFLICT(mode,dimension,subgroup,actual,predicted)
                   DO UPDATE SET flights=flights+excluded.flights""",
                (str(mode), dimension, subgroup, actual, predicted, flights),
            )
        db.execute(
            """INSERT INTO monitor_label_batches(mode,result,batches)
               VALUES (?,?,1) ON CONFLICT(mode,result)
               DO UPDATE SET batches=batches+excluded.batches""",
            (str(mode), "matched"),
        )
    return "matched"


def process_labels(path, leaderboard_path, mode, request_id, labels, reference):
    batch = load_batch(leaderboard_path, mode, request_id)
    if batch is None:
        with connect(path) as db:
            db.execute("BEGIN IMMEDIATE")
            db.execute(
                """INSERT INTO monitor_label_batches(mode,result,batches)
                   VALUES (?,?,1) ON CONFLICT(mode,result)
                   DO UPDATE SET batches=batches+excluded.batches""",
                (str(mode), "unmatched"),
            )
        return "unmatched"
    instances, predictions = batch
    return record_labels(path, mode, request_id, instances, predictions, labels, reference)


def psi(reference_props, observed_counts, floor=1e-4):
    total = sum(int(value) for value in observed_counts.values())
    if total <= 0:
        return 0.0
    result = 0.0
    bins = set(reference_props) | set(observed_counts)
    for binned in bins:
        reference = max(float(reference_props.get(binned, 0.0)), floor)
        observed = max(float(observed_counts.get(binned, 0)) / total, floor)
        result += (observed - reference) * math.log(observed / reference)
    return float(result)


def _prom_label(name, value):
    return f'{name}={json.dumps(str(value), ensure_ascii=False)}'


def exposition_lines(path, reference=None, window_hours=None, now=None):
    now = time.time() if now is None else float(now)
    if window_hours is None:
        try:
            window_hours = int(os.environ.get("DRIFT_WINDOW_HOURS", "24"))
        except ValueError:
            window_hours = 24
    start_hour = int((now - window_hours * 3600) // 3600)
    now_hour = int(now // 3600)
    lines = [
        "# TYPE flight_predictions_total counter",
        "# TYPE flight_label_confusion_total counter",
        "# TYPE flight_label_batches_total counter",
        "# TYPE flight_reference_loaded gauge",
        "# TYPE flight_feature_psi gauge",
        "# TYPE flight_feature_window_flights gauge",
        "# TYPE flight_feature_unseen_ratio gauge",
        "# TYPE flight_feature_missing_ratio gauge",
    ]
    lines.append(f"flight_reference_loaded {1 if reference is not None else 0}")
    try:
        with connect(path) as db:
            for row in db.execute(
                "SELECT mode,dimension,subgroup,predicted,flights FROM monitor_predictions"
            ):
                labels = ",".join([
                    _prom_label("mode", row["mode"]),
                    _prom_label("dimension", row["dimension"]),
                    _prom_label("subgroup", row["subgroup"]),
                    _prom_label("predicted", row["predicted"]),
                ])
                lines.append(f"flight_predictions_total{{{labels}}} {row['flights']}")
            for row in db.execute(
                "SELECT mode,dimension,subgroup,actual,predicted,flights FROM monitor_confusion"
            ):
                labels = ",".join([
                    _prom_label("mode", row["mode"]),
                    _prom_label("dimension", row["dimension"]),
                    _prom_label("subgroup", row["subgroup"]),
                    _prom_label("actual", row["actual"]),
                    _prom_label("predicted", row["predicted"]),
                ])
                lines.append(f"flight_label_confusion_total{{{labels}}} {row['flights']}")
            for row in db.execute("SELECT mode,result,batches FROM monitor_label_batches"):
                labels = ",".join([
                    _prom_label("mode", row["mode"]),
                    _prom_label("result", row["result"]),
                ])
                lines.append(f"flight_label_batches_total{{{labels}}} {row['batches']}")

            if reference is not None:
                modes = [
                    row["mode"] for row in db.execute(
                        "SELECT DISTINCT mode FROM monitor_feature_bins"
                    )
                ]
                features = set(reference.numeric) | set(reference.categorical)
                for mode in modes:
                    for feature in sorted(features):
                        rows = db.execute(
                            """SELECT bin,flights FROM monitor_feature_bins
                               WHERE mode=? AND feature=? AND hour>=? AND hour<=?
                               ORDER BY hour,bin""",
                            (mode, feature, start_hour, now_hour),
                        ).fetchall()
                        observed = {}
                        for row in rows:
                            observed[str(row["bin"])] = observed.get(str(row["bin"]), 0) + int(row["flights"])
                        total = sum(observed.values())
                        spec = reference.numeric.get(feature)
                        if spec is None:
                            spec = reference.categorical.get(feature)
                        props = spec.get("reference", {}) if spec else {}
                        value = psi(props, observed) if total else 0.0
                        unseen = observed.get("__unseen__", 0) / total if total else 0.0
                        missing = observed.get("__missing__", 0) / total if total else 0.0
                        labels = ",".join([_prom_label("mode", mode), _prom_label("feature", feature)])
                        lines.extend([
                            f"flight_feature_psi{{{labels}}} {value:.12g}",
                            f"flight_feature_window_flights{{{labels}}} {total}",
                            f"flight_feature_unseen_ratio{{{labels}}} {unseen:.12g}",
                            f"flight_feature_missing_ratio{{{labels}}} {missing:.12g}",
                        ])
    except (OSError, sqlite3.Error):
        raise
    return lines
