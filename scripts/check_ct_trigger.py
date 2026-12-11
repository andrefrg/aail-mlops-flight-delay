"""Check Prometheus drift/degradation alerts and export labeled live flights for CT."""

import argparse
from hashlib import sha256
import json
import math
import os
import sqlite3
from contextlib import closing
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from urllib.error import URLError
from urllib.request import urlopen
import warnings

import pandas as pd

warnings.filterwarnings("ignore", category=FutureWarning, module="flight_delay.features.build")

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


def read_live_labeled(db_path):
    """Read complete batches from a consistent SQLite snapshot."""
    db_file = Path(db_path)
    if not db_file.is_file():
        return pd.DataFrame()
    frames = []
    with closing(sqlite3.connect(f"{db_file.resolve().as_uri()}?mode=ro", uri=True)) as db:
        db.execute("BEGIN")
        if not db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='leaderboard_batches'"
        ).fetchone():
            return pd.DataFrame()
        query = """
            SELECT request_id, instances, labels, outcomes
            FROM leaderboard_batches
            WHERE mode='live' AND instances IS NOT NULL AND labels IS NOT NULL
            ORDER BY request_id
        """
        for request_id, instances_json, labels_json, outcomes_json in db.execute(query):
            instances, labels = json.loads(instances_json), json.loads(labels_json)
            if not isinstance(instances, list) or not isinstance(labels, list):
                continue
            outcomes = json.loads(outcomes_json) if outcomes_json else [{}] * len(labels)
            if not isinstance(outcomes, list) or not len(instances) == len(labels) == len(outcomes):
                continue
            if not instances or any(not isinstance(flight, dict) for flight in instances):
                continue
            if any(not isinstance(label, str) or label not in RESULT_LABELS for label in labels):
                continue
            if any(isinstance(outcome, dict) and any(
                outcome.get(field) in (1, "1", "1.0")
                for field in ("Cancelled", "CANCELLED", "Diverted", "DIVERTED")
            ) for outcome in outcomes):
                continue
            try:
                frame = serving_frame(pd.DataFrame(instances, dtype=object))
            except ValueError:
                continue
            dates = pd.to_datetime(frame["FlightDate"], format="%Y-%m-%d", errors="coerce")
            if dates.isna().any():
                continue
            frame["FlightDate"] = dates.dt.strftime("%Y-%m-%d")
            frame["target"] = labels
            frame["request_id"] = request_id
            content = json.dumps([instances, labels], sort_keys=True, separators=(",", ":"))
            frame["batch_signature"] = sha256(content.encode()).hexdigest()
            frames.append(frame[[*BASE_FEATURES, "target", "request_id", "batch_signature"]])
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def split_live_batches(frame, fraction=0.2):
    """Keep flight days and complete requests separate across the outer split."""
    dates = sorted(frame["FlightDate"].unique()) if not frame.empty else []
    if not 0 < fraction < 1:
        raise ValueError("Validation fraction must be between zero and one")
    if len(dates) < 3:
        raise ValueError("At least three live flight dates are required for CT")
    cutoff = dates[-math.ceil(len(dates) * fraction)]
    batch_dates = frame.groupby("request_id")["FlightDate"].agg(["min", "max"])
    train = frame.loc[frame["request_id"].isin(batch_dates.index[batch_dates["max"].lt(cutoff)])]
    val = frame.loc[frame["request_id"].isin(batch_dates.index[batch_dates["min"].ge(cutoff)])]
    if train["FlightDate"].nunique() < 2 or set(val["target"]) != RESULT_LABELS:
        raise ValueError("CT requires two training dates and complete validation batches with all classes")
    return train.copy(), val.copy()


CHECKPOINT_ARTIFACT = "ct-batches.json"


def checkpoint_key(model_name):
    return sha256(model_name.encode()).hexdigest()


def completed_batches(client, experiment_name, model_name):
    """Read the latest successful training snapshot, including rejected candidates."""
    experiment = client.get_experiment_by_name(experiment_name)
    if experiment is None:
        return {}
    runs = client.search_runs(
        [experiment.experiment_id],
        filter_string=f"attributes.status = 'FINISHED' AND tags.ct_checkpoint = '{checkpoint_key(model_name)}'",
        order_by=["attributes.end_time DESC"],
        max_results=1,
    )
    if not runs:
        return {}
    with TemporaryDirectory() as directory:
        path = client.download_artifacts(runs[0].info.run_id, CHECKPOINT_ARTIFACT, directory)
        return json.loads(Path(path).read_text(encoding="utf-8"))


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

    if args.min_rows < 1:
        parser.error("--min-rows must be positive")
    alerts = firing_drift_alerts(args.prometheus_url)
    reason = ",".join(alerts) if alerts else ("manual_force" if args.force else "none")
    live_rows = new_rows = 0
    should_retrain = False
    if alerts or args.force:
        frame = read_live_labeled(args.db)
        live_rows = len(frame)
        try:
            train, val = split_live_batches(frame)
        except ValueError as exc:
            print(f"CT não iniciado: {exc}", flush=True)
        else:
            import mlflow

            client = mlflow.MlflowClient(tracking_uri=os.environ["MLFLOW_TRACKING_URI"])
            completed = completed_batches(
                client, os.environ.get("MLFLOW_EXPERIMENT_NAME") or "voos-classification",
                os.environ["MLFLOW_MODEL_NAME"],
            )
            usable = pd.concat([train, val], ignore_index=True)
            new_rows = int(usable["batch_signature"].ne(usable["request_id"].map(completed)).sum())
            should_retrain = new_rows >= args.min_rows
            if should_retrain:
                output = Path(args.output)
                output.parent.mkdir(parents=True, exist_ok=True)
                frame.to_parquet(output, index=False)
    print(
        f"CT check: alerts={reason}; live_rows={live_rows}; new_live_rows={new_rows}; "
        f"min_rows={args.min_rows}; should_retrain={should_retrain}",
        flush=True,
    )
    write_outputs({
        "should_retrain": str(should_retrain).lower(),
        "trigger_alerts": reason,
        "live_rows": str(live_rows),
        "new_live_rows": str(new_rows),
    })


if __name__ == "__main__":
    main()
