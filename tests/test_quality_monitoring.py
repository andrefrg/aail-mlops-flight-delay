from bisect import bisect_right
from collections import Counter
import json
import math
import multiprocessing
import sqlite3
import threading
import time
from contextlib import contextmanager

import pandas as pd
import pytest

from flight_delay.monitoring import exporter, quality, store


@pytest.fixture
def db(tmp_path):
    return str(tmp_path / "quality.sqlite3")


def reference_frame():
    return pd.DataFrame({
        "Distance": [100, 200, 300, 400, 500, 600, 700, 800, 900, 1000],
        "Reporting_Airline": ["AA", "AA", "DL", "UA", "B6", "DL", "AA", "UA", "ZZ", "AA"],
        "Origin": ["JFK", "JFK", "LAX", "ORD", "JFK", "ORD", "SFO", "LAX", "JFK", "BOS"],
    })


def test_scalar_vectorized_bins_match(db):
    frame = reference_frame()
    frame.loc[len(frame)] = [float("nan"), "", ""]
    frame.loc[len(frame)] = ["not numeric", "AA", "JFK"]
    reference = quality.build_reference(
        frame,
        numeric=["Distance"],
        categorical=["Reporting_Airline"],
        bins=10,
        top_k=3,
    )
    edges = reference.numeric["Distance"]["edges"]
    scalar_bins = []
    for value in frame["Distance"]:
        try:
            number = float(value)
            expected = (
                "__missing__"
                if not math.isfinite(number)
                else f"b{bisect_right(edges, number):02d}"
            )
        except (TypeError, ValueError, OverflowError):
            expected = "__missing__"
        assert reference.bin_value("Distance", value) == expected
        scalar_bins.append(expected)
    scalar_counts = Counter(scalar_bins)
    expected_props = {name: count / len(frame) for name, count in scalar_counts.items()}
    assert reference.numeric["Distance"]["reference"] == pytest.approx(expected_props)

    categorical_bins = [
        reference.bin_value("Reporting_Airline", value)
        for value in frame["Reporting_Airline"]
    ]
    categorical_counts = Counter(categorical_bins)
    expected_categorical_props = {
        name: count / len(frame) for name, count in categorical_counts.items()
    }
    assert reference.categorical["Reporting_Airline"]["reference"] == pytest.approx(
        expected_categorical_props
    )

    month_reference = quality.build_reference(
        pd.DataFrame({"Month": [6]}),
        numeric=["Month"],
        categorical=[],
        bins=10,
    )
    month_edges = month_reference.numeric["Month"]["edges"]
    expected_june_bin = f"b{bisect_right(month_edges, 6):02d}"
    assert month_reference.bin_value("Month", 6) == expected_june_bin

    assert reference.bin_value("Reporting_Airline", "B6") == "other"
    assert reference.bin_value("Reporting_Airline", "ZZZ") == "__unseen__"
    assert reference.bin_value("Reporting_Airline", None) == "__missing__"
    assert reference.bin_value("Reporting_Airline", "") == "__missing__"


def test_numeric_edges_deduplicated_for_low_cardinality_feature():
    frame = pd.DataFrame({"LowCardinality": [6] * 7})
    reference = quality.build_reference(
        frame,
        numeric=["LowCardinality"],
        categorical=[],
        bins=10,
    )

    edges = reference.numeric["LowCardinality"]["edges"]
    scalar_bins = [
        reference.bin_value("LowCardinality", value)
        for value in frame["LowCardinality"]
    ]
    scalar_counts = Counter(scalar_bins)
    scalar_props = {
        name: count / len(frame) for name, count in scalar_counts.items()
    }

    assert edges == [6.0]
    assert edges == sorted(set(edges))
    assert scalar_bins == ["b01"] * 7
    assert max(int(name[1:]) for name in scalar_counts) <= len(edges)
    assert reference.numeric["LowCardinality"]["reference"] == pytest.approx(
        scalar_props
    )


def test_record_batch_records_calendar_profile_features(db):
    profile = quality.build_reference(
        pd.DataFrame({"Month": [6], "DayOfWeek": [4]}),
        numeric=["Month", "DayOfWeek"],
        categorical=[],
    )
    quality.record_batch(
        db,
        "live",
        [{"FlightDate": "2023-06-22"}],
        ["on_time"],
        profile,
        now=100000,
    )
    with sqlite3.connect(db) as connection:
        rows = dict(
            connection.execute(
                "SELECT feature,bin FROM monitor_feature_bins ORDER BY feature"
            ).fetchall()
        )
    for feature, value in (("Month", 6), ("DayOfWeek", 3)):
        edges = profile.numeric[feature]["edges"]
        expected = f"b{bisect_right(edges, value):02d}"
        assert rows[feature] == expected


def test_psi_low_and_high(db):
    reference = quality.build_reference(
        reference_frame(),
        numeric=["Distance"],
        categorical=[],
        bins=10,
    )
    props = reference.numeric["Distance"]["reference"]
    low = {b: 1 for b in props}
    assert quality.psi(props, low) < 0.05
    drift = {"b09": 100}
    assert quality.psi(props, drift) > 0.25


def test_other_is_distinct_from_unseen():
    reference = quality.build_reference(
        reference_frame(),
        numeric=[],
        categorical=["Reporting_Airline"],
        top_k=2,
    )
    assert reference.bin_value("Reporting_Airline", "B6") == "other"
    assert reference.bin_value("Reporting_Airline", "NEW") == "__unseen__"


def test_load_reference_missing_and_invalid(tmp_path):
    missing = tmp_path / "missing.json"
    assert quality.load_reference(missing) is None
    invalid = tmp_path / "invalid.json"
    invalid.write_text("{not json", encoding="utf-8")
    assert quality.load_reference(invalid) is None


def test_record_batch_totals_and_cardinality(db):
    frame = reference_frame()
    reference = quality.build_reference(
        frame,
        numeric=["Distance"],
        categorical=["Reporting_Airline", "Origin"],
        top_k=3,
    )
    quality.record_batch(db, "live", frame, ["severe_delay"] * len(frame), reference, now=100000)
    with sqlite3.connect(db) as connection:
        total = connection.execute(
            "SELECT COALESCE(SUM(flights),0) FROM monitor_predictions WHERE mode='live' AND dimension='all'"
        ).fetchone()[0]
        assert total == len(frame)
        groups = connection.execute(
            "SELECT COUNT(*) FROM monitor_predictions WHERE mode='live' AND dimension='airline'"
        ).fetchone()[0]
        assert groups <= 4


def test_record_labels_duplicate_and_mismatch(db):
    frame = reference_frame()
    reference = quality.build_reference(
        frame,
        numeric=["Distance"],
        categorical=["Reporting_Airline", "Origin"],
        top_k=3,
    )
    instances = [
        {"Reporting_Airline": "AA", "Origin": "JFK"},
        {"OP_UNIQUE_CARRIER": "NEW", "ORIGIN": "NEW"},
    ]
    predictions = ["on_time", "severe_delay"]
    labels = ["on_time", "severe_delay"]
    assert quality.record_labels(db, "live", "req", instances, predictions, labels, reference) == "matched"
    assert quality.record_labels(db, "live", "req", instances, predictions, labels, reference) == "duplicate"
    assert quality.record_labels(db, "live", "bad", instances, predictions, ["on_time"], reference) == "mismatch"


def test_deterministic_labeled_lock(db, monkeypatch):
    reference = quality.build_reference(
        reference_frame(),
        numeric=[],
        categorical=["Reporting_Airline", "Origin"],
        top_k=3,
    )
    ready = threading.Event()
    release = threading.Event()
    result = []
    statements = []
    original_connect = quality.connect

    @contextmanager
    def traced_connect(path):
        with original_connect(path) as connection:
            connection.set_trace_callback(statements.append)
            yield connection

    monkeypatch.setattr(quality, "connect", traced_connect)

    def holder():
        connection = sqlite3.connect(db, timeout=5)
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute("BEGIN IMMEDIATE")
        connection.execute(
            "CREATE TABLE IF NOT EXISTS monitor_labeled(mode TEXT,request_id TEXT,PRIMARY KEY(mode,request_id))"
        )
        connection.execute("INSERT OR IGNORE INTO monitor_labeled VALUES (?,?)", ("live", "locked"))
        ready.set()
        release.wait(5)
        connection.commit()
        connection.close()

    thread = threading.Thread(target=holder)
    thread.start()
    assert ready.wait(2)
    worker = threading.Thread(
        target=lambda: result.append(
            quality.record_labels(
                db, "live", "locked",
                [{"Reporting_Airline": "AA", "Origin": "JFK"}],
                ["on_time"], ["on_time"], reference,
            )
        )
    )
    worker.start()
    time.sleep(0.2)
    release.set()
    thread.join()
    worker.join()
    assert result == ["duplicate"]
    assert any(statement.strip().upper() == "BEGIN IMMEDIATE" for statement in statements)


def test_exporter_prometheus_text(db):
    store.record_http(db, "/classify", 200, 0.1)
    text = exporter.exposition(db)
    assert "flight_api_up " in text
    assert "flight_http_requests_total" in text
    assert "flight_reference_loaded " in text


def test_drift_window(db):
    reference = quality.build_reference(
        reference_frame(),
        numeric=["Distance"],
        categorical=[],
    )
    quality.record_batch(db, "live", pd.DataFrame({"Distance": [100]}), ["on_time"], reference, now=3600)
    lines_24 = quality.exposition_lines(db, reference, window_hours=24, now=7200)
    assert any("flight_feature_window_flights" in line and line.endswith(" 1") for line in lines_24)
    lines_96 = quality.exposition_lines(db, reference, window_hours=96, now=100 * 3600)
    assert any("flight_feature_window_flights" in line for line in lines_96)
