"""Operational monitoring: persistence, worker concurrency and failure isolation."""

from concurrent.futures import ThreadPoolExecutor
import io
import json
import sqlite3
from unittest.mock import patch

import pytest
from prometheus_client.parser import text_string_to_metric_families

from flight_delay.monitoring import exporter, store
from scripts.app import create_app
from scripts.monitor import create_monitor
from tests.test_api import FakeModel, flight


@pytest.fixture
def database(tmp_path):
    return str(tmp_path / "metrics.sqlite3")


def test_persistent_counters_and_histogram(database):
    store.record_http(database, "/classify", 200, 0.1)
    store.record_http(database, "/classify", 200, 0.3)
    row = store.snapshot(database)[0]
    assert row["requests"] == 2
    assert row["seconds"] == pytest.approx(0.4)
    assert row["buckets"] == sorted(row["buckets"])
    assert row["buckets"][-1] == 2
    metrics = list(text_string_to_metric_families(exporter.exposition(database)))
    assert any(m.type == "histogram" for m in metrics)


def test_concurrent_workers(database):
    store.snapshot(database)
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda _: store.record_http(database, "/classify", 200, 0.01), range(40)))
    assert store.snapshot(database)[0]["requests"] == 40


def test_unknown_routes_are_bounded(database):
    for path in ("/random/1", "/random/2"):
        store.record_http(database, path, 404, 0.1)
    assert [(r["route"], r["requests"]) for r in store.snapshot(database)] == [("other", 2)]


def test_stores_only_aggregates(database):
    store.record_http(database, "/classify", 200, 0.01)
    with sqlite3.connect(database) as db:
        assert db.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall() == [
            ("monitor_http",)
        ]
    assert set(store.snapshot(database)[0]) == {"route", "status", "requests", "seconds", "buckets"}


def test_disabled_by_default(database, monkeypatch):
    monkeypatch.delenv("MONITORING_ENABLED", raising=False)
    monkeypatch.setenv("MONITORING_DB_PATH", database)
    from pathlib import Path

    assert create_app(model=FakeModel()).test_client().get("/health").status_code == 200
    assert not Path(database).exists()


def test_enabled_preserves_prediction_response(database, monkeypatch):
    monkeypatch.setenv("MONITORING_ENABLED", "true")
    monkeypatch.setenv("MONITORING_DB_PATH", database)
    client = create_app(model=FakeModel()).test_client()
    result = client.post("/classify", json={"instances": [flight()]})
    assert result.json == {"classifications": ["severe_delay"]}
    assert store.snapshot(database)[0]["route"] == "/classify"


def test_storage_failure_does_not_break_predictions(database, monkeypatch):
    monkeypatch.setenv("MONITORING_ENABLED", "true")
    monkeypatch.setenv("MONITORING_DB_PATH", database)
    client = create_app(model=FakeModel()).test_client()
    with patch("scripts.app.monitoring.record_http", side_effect=sqlite3.OperationalError("full")):
        assert client.post("/classify", json={"instances": [flight()]}).status_code == 200
        assert client.get("/health").json["monitoring_write_ok"] is False


def test_monitor_healthy_api(database):
    app = create_monitor(database, "http://api/health")
    with patch(
        "scripts.monitor.urlopen",
        return_value=io.BytesIO(json.dumps({"status": "ok", "monitoring_write_ok": True}).encode()),
    ):
        app.refresh_monitoring()
    client = app.test_client()
    assert client.get("/health").status_code == 200
    assert "flight_api_up 1" in client.get("/metrics").text
    assert client.get("/report").status_code == 404


def test_api_down_is_reported(database):
    app = create_monitor(database, "http://api/health")
    with patch("scripts.monitor.urlopen", side_effect=OSError("unreachable")):
        app.refresh_monitoring()
    assert app.test_client().get("/health").status_code == 200
    assert "flight_api_up 0" in app.test_client().get("/metrics").text


def test_unreadable_storage_returns_503(database):
    app = create_monitor(database, "http://api/health")
    with patch("scripts.monitor.store.snapshot", side_effect=sqlite3.OperationalError("bad db")):
        app.refresh_monitoring()
    assert app.test_client().get("/metrics").status_code == 503
    assert app.test_client().get("/health").status_code == 503
