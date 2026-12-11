"""Build the monitoring reference from the prepared training sample."""

import argparse
import json
import os
import sys
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from flight_delay.data.audit import sha256
from flight_delay.monitoring.quality import build_reference


NUMERIC = ["Distance", "CRSDepTime", "CRSArrTime", "CRSElapsedTime"]
CATEGORICAL = ["Reporting_Airline", "Origin", "Dest"]


def backfill_production(client, model_name, sample, config, profile_path):
    production = client.get_registered_model(model_name).aliases.get("production")
    if production is None:
        return

    version = client.get_model_version(model_name, production)
    if not version.run_id:
        return
    artifacts = client.list_artifacts(version.run_id, "selection")
    if any(item.path == "selection/reference.json" for item in artifacts):
        return

    tags = client.get_run(version.run_id).data.tags
    if (
        tags.get("data_manifest_sha256") == sha256(sample.with_name("manifest.json"))
        and tags.get("config_sha256") == sha256(config)
    ):
        client.log_artifact(version.run_id, str(profile_path), artifact_path="selection")
        print(f"Attached missing reference profile to production v{production}")


def build_profile(sample_path, config_path):
    config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    frame = pd.read_parquet(sample_path)
    cutoff = (
        pd.Timestamp(config["holdout_start"])
        - pd.Timedelta(days=config["gap_days"])
    ).strftime("%Y-%m-%d")
    frame = frame.loc[frame["FlightDate"].lt(cutoff)].copy()
    dates = pd.to_datetime(frame["FlightDate"], format="%Y-%m-%d", errors="coerce")
    frame["Month"] = dates.dt.month
    frame["DayOfWeek"] = dates.dt.dayofweek
    numeric = NUMERIC + [
        name for name in ("Month", "DayOfWeek") if name in frame
    ]
    reference = build_reference(
        frame,
        numeric=numeric,
        categorical=CATEGORICAL,
        bins=10,
        top_k=30,
    )
    return reference.profile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sample",
        type=Path,
        default=ROOT / "data" / "processed" / "monthly_sample.parquet",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs" / "baseline.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "data" / "monitoring" / "reference.json",
    )
    parser.add_argument(
        "--model-alias",
        help="Also attach the profile to the MLflow run behind this registered-model alias.",
    )
    parser.add_argument("--backfill-production", action="store_true")
    parser.add_argument(
        "--model-name",
        default=os.environ.get("MLFLOW_MODEL_NAME"),
        help="Registered MLflow model name (defaults to MLFLOW_MODEL_NAME).",
    )
    args = parser.parse_args()
    load_dotenv(ROOT / ".env", override=False)
    profile = build_profile(args.sample, args.config)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(profile, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"{args.output}: {args.output.stat().st_size:,} bytes")
    if args.model_alias:
        model_name = args.model_name or os.environ.get("MLFLOW_MODEL_NAME")
        tracking_uri = os.environ.get("MLFLOW_TRACKING_URI")
        if not model_name or not tracking_uri:
            parser.error("--model-alias requires MLFLOW_MODEL_NAME and MLFLOW_TRACKING_URI")
        import mlflow

        mlflow.set_tracking_uri(tracking_uri)
        client = mlflow.MlflowClient()
        version = client.get_model_version_by_alias(model_name, args.model_alias)
        client.log_artifact(version.run_id, str(args.output), artifact_path="selection")
        print(
            f"Attached profile to {model_name}@{args.model_alias} "
            f"(run {version.run_id}, artifact selection/reference.json)"
        )
        if args.backfill_production:
            backfill_production(client, model_name, args.sample, args.config, args.output)


if __name__ == "__main__":
    main()
