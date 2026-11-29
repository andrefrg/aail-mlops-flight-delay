"""Aggregate HTTP counters shared by Gunicorn workers through SQLite WAL."""

from contextlib import contextmanager
import json
import os
from pathlib import Path
import sqlite3

BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60)


@contextmanager
def connect(path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path, timeout=5)
    db.row_factory = sqlite3.Row
    try:
        db.execute("PRAGMA journal_mode=WAL")
        limit = max(1, int(os.environ.get("MONITORING_MAX_DB_MB", "16")))
        page_size = db.execute("PRAGMA page_size").fetchone()[0]
        db.execute(f"PRAGMA max_page_count={limit * 1024 * 1024 // page_size}")
        db.execute("""CREATE TABLE IF NOT EXISTS monitor_http (
            route TEXT, status INTEGER, requests INTEGER, seconds REAL, buckets TEXT,
            PRIMARY KEY (route, status))""")
        with db:
            yield db
    finally:
        db.close()


def record_http(path, route, status, seconds):
    route = route if route in ("/classify", "/labels", "/health") else "other"
    with connect(path) as db:
        db.execute("BEGIN IMMEDIATE")
        row = db.execute(
            "SELECT * FROM monitor_http WHERE route=? AND status=?", (route, status)
        ).fetchone()
        buckets = json.loads(row["buckets"]) if row else [0] * len(BUCKETS)
        buckets = [value + int(seconds <= bound) for value, bound in zip(buckets, BUCKETS)]
        db.execute(
            "INSERT OR REPLACE INTO monitor_http VALUES (?,?,?,?,?)",
            (
                route,
                status,
                (row["requests"] if row else 0) + 1,
                (row["seconds"] if row else 0) + seconds,
                json.dumps(buckets),
            ),
        )


def snapshot(path):
    with connect(path) as db:
        return [
            {**dict(row), "buckets": json.loads(row["buckets"])}
            for row in db.execute("SELECT * FROM monitor_http ORDER BY route,status")
        ]
