"""Expose HTTP counters and periodically check the API health endpoint."""

import json
import logging
import os
from pathlib import Path
import sys
import threading
import time
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from flight_delay.monitoring import exporter, store


def create_monitor(database, api_health_url):
    from flask import Flask, Response, jsonify

    app = Flask(__name__)
    lock = threading.Lock()
    state = dict(api_up=False, api_monitoring_ok=False, collected_at=0, error="not ready")

    def refresh():
        try:
            store.snapshot(database)
            up, write_ok = False, False
            try:
                with urlopen(api_health_url, timeout=3) as response:
                    health = json.load(response)
                up = health.get("status") == "ok"
                write_ok = health.get("monitoring_write_ok") is True
            except (OSError, ValueError):
                pass
            with lock:
                state.update(
                    api_up=up, api_monitoring_ok=write_ok, collected_at=time.time(), error=None
                )
        except Exception as exc:
            logging.exception("Monitoring refresh failed")
            with lock:
                state["error"] = str(exc)

    @app.get("/health")
    def health():
        with lock:
            ok = state["error"] is None
        return jsonify(status="ok" if ok else "not_ready"), 200 if ok else 503

    @app.get("/metrics")
    def metrics():
        with lock:
            current = dict(state)
        if current.pop("error") is not None:
            return Response("monitor storage unavailable\n", status=503)
        try:
            return Response(
                exporter.exposition(database, **current),
                content_type="text/plain; version=0.0.4; charset=utf-8",
            )
        except Exception:
            return Response("monitor storage unavailable\n", status=503)

    app.refresh_monitoring = refresh
    return app


def configured_app():
    interval = float(os.environ.get("MONITOR_REFRESH_SECONDS", "30"))
    if interval <= 0:
        raise ValueError("MONITOR_REFRESH_SECONDS must be positive")
    app = create_monitor(
        os.environ.get("MONITORING_DB_PATH", "/app/data/monitoring/metrics.sqlite3"),
        os.environ.get("API_HEALTH_URL", "http://host.docker.internal:9000/health"),
    )
    app.refresh_monitoring()

    def loop():
        while True:
            time.sleep(interval)
            app.refresh_monitoring()

    threading.Thread(target=loop, daemon=True).start()
    return app


if __name__ == "__main__":
    os.execvp(
        "gunicorn",
        [
            "gunicorn",
            "--bind",
            "0.0.0.0:9101",
            "--workers",
            "1",
            "--threads",
            "2",
            "scripts.monitor:configured_app()",
        ],
    )
