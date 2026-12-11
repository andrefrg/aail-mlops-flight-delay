"""Store leaderboard predictions and outcomes by mode and request ID."""

import json
import sqlite3
import time
from collections import Counter
from contextlib import closing
from datetime import date, timedelta
from hashlib import sha256
from pathlib import Path

from flight_delay.features.build import LEADERBOARD_INPUT_NAMES
from flight_delay.features.history import KEY_SEPARATOR, RISK_FIELDS, daily_risk_snapshot


RESULT_LABELS = {"on_time", "moderate_delay", "severe_delay"}
DELAY_COUNTS = {"moderate_delay": "moderate", "severe_delay": "severe"}


def batch_key(payload):
    if not isinstance(payload, dict):
        return None
    mode = payload.get("mode")
    request_id = payload.get("request_id")
    if (
        mode not in ("sandbox", "live")
        or not isinstance(request_id, str)
        or not request_id.strip()
    ):
        return None
    return mode, request_id


def store_batch(database, key, *, instances=None, predictions=None, labels=None, outcomes=None,
                received_at_ns=None):
    database = Path(database)
    database.parent.mkdir(parents=True, exist_ok=True)
    values = [
        json.dumps(value) if value is not None else None
        for value in (instances, predictions, labels, outcomes)
    ]

    with closing(sqlite3.connect(database)) as connection, connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS leaderboard_batches (
                mode TEXT NOT NULL,
                request_id TEXT NOT NULL,
                instances TEXT,
                predictions TEXT,
                labels TEXT,
                outcomes TEXT,
                PRIMARY KEY (mode, request_id)
            )
        """)
        connection.execute("""
            INSERT INTO leaderboard_batches (mode, request_id, instances, predictions, labels, outcomes)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT (mode, request_id) DO UPDATE SET
                instances = COALESCE(excluded.instances, leaderboard_batches.instances),
                predictions = COALESCE(excluded.predictions, leaderboard_batches.predictions),
                labels = COALESCE(excluded.labels, leaderboard_batches.labels),
                outcomes = COALESCE(excluded.outcomes, leaderboard_batches.outcomes)
        """, (*key, *values))
        if instances is not None or labels is not None:
            record_matched_outcomes(connection, key, labels, received_at_ns)


def record_matched_outcomes(connection, key, labels, received_at_ns):
    # Keep the new history tables separate so old batch databases need no migration.
    connection.execute("""
        CREATE TABLE IF NOT EXISTS leaderboard_label_receipts (
            mode TEXT NOT NULL, request_id TEXT NOT NULL, received_at_ns INTEGER NOT NULL,
            PRIMARY KEY (mode, request_id)
        )
    """)
    if labels is not None:
        connection.execute("""
            INSERT INTO leaderboard_label_receipts VALUES (?, ?, ?)
            ON CONFLICT (mode, request_id) DO UPDATE SET
                received_at_ns = excluded.received_at_ns
        """, (*key, received_at_ns if received_at_ns is not None else time.time_ns()))

    batch = connection.execute("""
        SELECT b.instances, b.labels, b.outcomes, r.received_at_ns
        FROM leaderboard_batches AS b
        JOIN leaderboard_label_receipts AS r USING (mode, request_id)
        WHERE b.mode = ? AND b.request_id = ? AND b.instances IS NOT NULL
    """, key).fetchone()
    if batch is None:
        return
    instances, actual, outcomes = (json.loads(value) if value else None for value in batch[:3])
    if not isinstance(actual, list) or not isinstance(outcomes, list):
        return
    if len(instances) != len(actual) or len(actual) != len(outcomes):
        return
    flights = [
        result
        for position, (flight, label, outcome) in enumerate(zip(instances, actual, outcomes))
        if (result := result_flight(position, flight, label, outcome)) is not None
    ]
    signature = sha256(json.dumps(flights).encode()).hexdigest()

    connection.execute("""
        CREATE TABLE IF NOT EXISTS leaderboard_result_events (
            event_id INTEGER PRIMARY KEY, mode TEXT NOT NULL, request_id TEXT NOT NULL,
            label_received_at_ns INTEGER NOT NULL, available_at_ns INTEGER NOT NULL,
            signature TEXT NOT NULL
        )
    """)
    connection.execute("""
        CREATE INDEX IF NOT EXISTS leaderboard_result_batch
        ON leaderboard_result_events (mode, request_id, event_id DESC)
    """)
    previous = connection.execute("""
        SELECT signature FROM leaderboard_result_events
        WHERE mode = ? AND request_id = ? ORDER BY event_id DESC LIMIT 1
    """, key).fetchone()
    if previous is not None and (labels is None or previous[0] == signature):
        return

    connection.execute("""
        CREATE TABLE IF NOT EXISTS leaderboard_result_flights (
            event_id INTEGER NOT NULL, position INTEGER NOT NULL, flight_date TEXT NOT NULL,
            service TEXT NOT NULL, label TEXT NOT NULL, PRIMARY KEY (event_id, position)
        )
    """)
    connection.execute("""
        CREATE INDEX IF NOT EXISTS leaderboard_result_date
        ON leaderboard_result_flights (flight_date, event_id)
    """)
    event = connection.execute("""
        INSERT INTO leaderboard_result_events
            (mode, request_id, label_received_at_ns, available_at_ns, signature)
        VALUES (?, ?, ?, ?, ?)
    """, (*key, batch[3], time.time_ns(), signature))
    connection.executemany("""
        INSERT INTO leaderboard_result_flights VALUES (?, ?, ?, ?, ?)
    """, ((event.lastrowid, *flight) for flight in flights))


def result_flight(position, flight, label, outcome):
    if not isinstance(flight, dict) or not isinstance(label, str) or label not in RESULT_LABELS:
        return None
    if isinstance(outcome, dict) and any(
        outcome.get(field) in (1, "1", "1.0")
        for field in ("Cancelled", "CANCELLED", "Diverted", "DIVERTED")
    ):
        return None
    values = {}
    for field in ("FlightDate", *RISK_FIELDS):
        raw = flight.get(field)
        if raw is None or not str(raw).strip():
            raw = flight.get(LEADERBOARD_INPUT_NAMES[field])
        values[field] = str(raw).strip() if raw is not None else ""
    try:
        flown_on = date.fromisoformat(values["FlightDate"]).isoformat()
    except ValueError:
        return None
    service = KEY_SEPARATOR.join(
        values[field] if KEY_SEPARATOR not in values[field] else "" for field in RISK_FIELDS
    )
    return position, flown_on, service, label


class LeaderboardDelayHistory:
    """Request-scoped snapshots of received, matched outcomes for previous service dates."""

    def __init__(self, database, mode, flight_dates, cutoff_ns):
        self.counts = {}
        database = Path(database)
        if not database.is_file():
            return
        days = {date.fromisoformat(value) - timedelta(days=1) for value in flight_dates}
        with closing(sqlite3.connect(f"{database.resolve().as_uri()}?mode=ro", uri=True)) as db:
            db.execute("BEGIN")
            if not db.execute("""
                SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'leaderboard_result_flights'
            """).fetchone():
                return
            for day in days:
                iso_day = day.isoformat()
                counts = {name: Counter() for name in ("all", "moderate", "severe")}
                for service, label, number in db.execute("""
                    SELECT f.service, f.label, COUNT(*)
                    FROM leaderboard_result_flights AS f
                    JOIN leaderboard_result_events AS e USING (event_id)
                    WHERE f.flight_date = ? AND e.mode = ? AND e.event_id = (
                        SELECT last.event_id FROM leaderboard_result_events AS last
                        WHERE last.mode = e.mode AND last.request_id = e.request_id
                            AND last.available_at_ns <= ?
                        ORDER BY last.event_id DESC LIMIT 1
                    )
                    GROUP BY f.service, f.label
                """, (iso_day, mode, cutoff_ns)):
                    counts["all"][service] += number
                    if label in DELAY_COUNTS:
                        counts[DELAY_COUNTS[label]][service] += number
                self.counts[iso_day] = counts

    def snapshot(self, day, prior_strength):
        counts = self.counts.get(day)
        if counts is None:
            counts = {name: Counter() for name in ("all", "moderate", "severe")}
        return daily_risk_snapshot(counts, prior_strength)
