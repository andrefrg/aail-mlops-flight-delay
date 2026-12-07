"""Operational monitoring: persistence, worker concurrency and failure isolation."""

from concurrent.futures import ThreadPoolExecutor
import io
import json
import sqlite3
import sys
from pathlib import Path
import pandas as pd
from unittest.mock import patch
from types import SimpleNamespace

import pytest
from prometheus_client.parser import text_string_to_metric_families

from flight_delay.monitoring import exporter, store
from flight_delay.leaderboard import store_batch
from scripts.app import create_app
from scripts.monitor import create_monitor
from scripts import download_reference_profile
from scripts.build_reference_profile import build_profile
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
        names = {
            row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
    assert "monitor_http" in names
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


@pytest.mark.parametrize("endpoint", ["classify", "labels"])
@pytest.mark.parametrize("failure", ["missing_profile", "invalid_profile", "metrics_sqlite"])
def test_quality_hooks_preserve_http_response(
    tmp_path, monkeypatch, endpoint, failure
):
    profile = tmp_path / "reference.json"
    if failure == "invalid_profile":
        profile.write_text("{invalid", encoding="utf-8")
    elif failure == "metrics_sqlite":
        profile.write_text(
            json.dumps({"numeric": {}, "categorical": {}, "subgroups": {}}),
            encoding="utf-8",
        )
    else:
        profile = tmp_path / "missing-reference.json"

    def request_result(enabled, suffix):
        leaderboard = str(tmp_path / f"leaderboard-{suffix}.sqlite3")
        metrics = tmp_path / f"metrics-{suffix}.sqlite3"
        if enabled and failure == "metrics_sqlite":
            metrics.mkdir()
        monkeypatch.setenv("MONITORING_ENABLED", "true" if enabled else "false")
        monkeypatch.setenv("MONITORING_DB_PATH", str(metrics))
        monkeypatch.setenv("LEADERBOARD_DB_PATH", leaderboard)
        monkeypatch.setenv("REFERENCE_PROFILE_PATH", str(profile))
        app = create_app(model=FakeModel())
        client = app.test_client()
        if endpoint == "classify":
            response = client.post(
                "/classify",
                json={
                    "mode": "live",
                    "request_id": "batch",
                    "instances": [flight()],
                },
            )
        else:
            store_batch(
                leaderboard,
                ("live", "batch"),
                instances=[flight()],
                predictions=["severe_delay"],
            )
            response = client.post(
                "/labels",
                json={
                    "mode": "live",
                    "request_id": "batch",
                    "labels": ["severe_delay"],
                    "outcomes": [{"ArrDelay": 80}],
                },
            )
        return response.status_code, response.get_data()

    expected = request_result(False, "baseline")
    actual = request_result(True, "monitored")
    assert actual == expected


def test_classify_records_every_profile_feature(tmp_path, monkeypatch):
    sample = tmp_path / "training.parquet"
    pd.DataFrame(
        {
            "FlightDate": ["2022-01-03", "2022-06-15", "2023-06-20"],
            "Distance": [100, 500, 1000],
            "CRSDepTime": [800, 900, 1000],
            "CRSArrTime": [1100, 1200, 1300],
            "CRSElapsedTime": [120, 180, 240],
            "Reporting_Airline": ["AA", "DL", "UA"],
            "Origin": ["JFK", "LAX", "SFO"],
            "Dest": ["LAX", "SFO", "JFK"],
        }
    ).to_parquet(sample)
    profile = build_profile(
        sample,
        Path(__file__).resolve().parents[1] / "configs" / "baseline.json",
    )
    profile_path = tmp_path / "reference.json"
    profile_path.write_text(json.dumps(profile), encoding="utf-8")
    metrics_path = str(tmp_path / "metrics.sqlite3")

    monkeypatch.setenv("MONITORING_ENABLED", "true")
    monkeypatch.setenv("MONITORING_DB_PATH", metrics_path)
    monkeypatch.setenv("REFERENCE_PROFILE_PATH", str(profile_path))
    monkeypatch.setenv("LEADERBOARD_DB_PATH", str(tmp_path / "leaderboard.sqlite3"))

    response = create_app(model=FakeModel()).test_client().post(
        "/classify",
        json={"instances": [flight()]},
    )

    assert response.status_code == 200
    with sqlite3.connect(metrics_path) as connection:
        recorded = {
            row[0]
            for row in connection.execute(
                "SELECT DISTINCT feature FROM monitor_feature_bins"
            )
        }
    expected = set(profile["numeric"]) | set(profile["categorical"])
    assert recorded == expected


def test_missing_mlflow_profile_clears_stale_profile_and_continues(
    tmp_path, monkeypatch, capsys
):
    profile = tmp_path / "reference.json"
    profile.write_text('{"old": true}', encoding="utf-8")
    client = SimpleNamespace(
        get_model_version_by_alias=lambda *_: (_ for _ in ()).throw(LookupError("missing alias"))
    )
    mlflow = SimpleNamespace(
        set_tracking_uri=lambda *_: None,
        MlflowClient=lambda: client,
    )
    monkeypatch.setitem(sys.modules, "mlflow", mlflow)
    monkeypatch.setenv("MLFLOW_MODEL_NAME", "flight-model")
    monkeypatch.setenv("MODEL_ALIAS", "unavailable-sha")
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://mlflow")
    monkeypatch.setenv("REFERENCE_PROFILE_PATH", str(profile))

    download_reference_profile.main()

    assert not profile.exists()
    assert "serving and monitoring will continue" in capsys.readouterr().out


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
