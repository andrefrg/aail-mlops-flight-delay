import json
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
    reference = quality.build_reference(
        frame,
        numeric=["Distance"],
        categorical=["Reporting_Airline"],
        bins=10,
        top_k=3,
    )
    for value in [None, float("nan"), "abc", 100, 550, 1000]:
        assert reference.bin_value("Distance", value) == reference.bin_value("Distance", value)
    assert reference.bin_value("Reporting_Airline", "B6") == "other"
    assert reference.bin_value("Reporting_Airline", "ZZZ") == "__unseen__"
    assert reference.bin_value("Reporting_Airline", None) == "__missing__"
    assert reference.bin_value("Reporting_Airline", "") == "__missing__"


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
