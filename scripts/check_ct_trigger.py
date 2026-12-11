"""Check Prometheus drift/degradation alerts and export labeled live flights for CT."""

import argparse
import json
import os
import sqlite3
from contextlib import closing
from pathlib import Path
import sys
from urllib.error import URLError
from urllib.request import urlopen

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from flight_delay.data.audit import BASE_FEATURES
from flight_delay.features.build import serving_frame
from flight_delay.leaderboard import RESULT_LABELS

DRIFT_ALERTS = frozenset(
    {
        "FlightFeatureDriftHigh",
        "FlightGlobalSevereRecallLow",
        "FlightSubgroupDegraded",
        "FlightSubgroupSevereRecallDegraded",
        "FlightUnseenCategories",
    }
)


def firing_drift_alerts(prometheus_url):
    try:
        with urlopen(f"{prometheus_url.rstrip('/')}/api/v1/alerts", timeout=5) as response:
            payload = json.load(response)
    except (URLError, TimeoutError, OSError, ValueError) as exc:
        print(f"Não foi possível consultar alertas do Prometheus: {exc}", flush=True)
        return []
    alerts = payload.get("data", {}).get("alerts", [])
    return sorted(
        {
            alert.get("labels", {}).get("alertname", "")
            for alert in alerts
            if alert.get("state") == "firing"
            and alert.get("labels", {}).get("alertname") in DRIFT_ALERTS
        }
    )


def export_live_labeled(db_path, output_path):
    db_file = Path(db_path)
    if not db_file.is_file():
        return 0
    rows, targets = [], []
    with closing(
        sqlite3.connect(f"{db_file.resolve().as_uri()}?mode=ro&immutable=1", uri=True)
    ) as db:
        has_table = db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='leaderboard_batches'"
        ).fetchone()
        if not has_table:
            return 0
        query = """
            SELECT instances, labels, outcomes
            FROM leaderboard_batches
            WHERE mode = 'live' AND instances IS NOT NULL AND labels IS NOT NULL
        """
        for instances_json, labels_json, outcomes_json in db.execute(query):
            instances = json.loads(instances_json)
            labels = json.loads(labels_json)
            outcomes = json.loads(outcomes_json) if outcomes_json else [{}] * len(labels)
            if not (len(instances) == len(labels) == len(outcomes)):
                continue
            for flight, label, outcome in zip(instances, labels, outcomes):
                if not isinstance(flight, dict) or label not in RESULT_LABELS:
                    continue
                if isinstance(outcome, dict) and any(
                    outcome.get(field) in (1, "1", "1.0")
                    for field in ("Cancelled", "CANCELLED", "Diverted", "DIVERTED")
                ):
                    continue
                rows.append(flight)
                targets.append(label)
    if not rows:
        return 0
    frame = serving_frame(pd.DataFrame(rows, dtype=object))
    frame["target"] = targets
    dates = pd.to_datetime(frame["FlightDate"], format="%Y-%m-%d", errors="coerce")
    frame = frame.loc[dates.notna(), [*BASE_FEATURES, "target"]].reset_index(drop=True)
    if frame.empty:
        return 0
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(output, index=False)
    return len(frame)


def write_outputs(values):
    output_file = os.environ.get("GITHUB_OUTPUT")
    if not output_file:
        return
    with Path(output_file).open("a", encoding="utf-8") as handle:
        for key, value in values.items():
            handle.write(f"{key}={value}\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prometheus-url", default="http://prometheus:9090")
    parser.add_argument("--db", default="/app/data/leaderboard/batches.sqlite3")
    parser.add_argument("--output", required=True)
    parser.add_argument("--min-rows", type=int, default=500)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    alerts = firing_drift_alerts(args.prometheus_url)
    live_rows = export_live_labeled(args.db, args.output)
    triggered = bool(alerts) or args.force
    should_retrain = triggered and live_rows >= args.min_rows
    reason = ",".join(alerts) if alerts else ("manual_force" if args.force else "none")
    print(
        f"CT check: alerts={reason}; live_rows={live_rows}; "
        f"min_rows={args.min_rows}; should_retrain={should_retrain}",
        flush=True,
    )
    write_outputs(
        {
            "should_retrain": "true" if should_retrain else "false",
            "trigger_alerts": reason,
            "live_rows": str(live_rows),
        }
    )


if __name__ == "__main__":
    main()
