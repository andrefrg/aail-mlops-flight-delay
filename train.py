"""Prepare, train, evaluate and register the flight-delay model in MLflow."""

import argparse
from contextlib import nullcontext
import json
import os
from pathlib import Path
import re
import sys

import joblib
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from flight_delay.data.prepare import prepare
from flight_delay.data.audit import BASE_FEATURES, sha256
from flight_delay.models.training import (
    config_fingerprint,
    evaluate_model,
    input_columns,
    read_config,
    train,
    training_paths,
)
from flight_delay.models.tracking import log_candidate_runs, log_selected_model
from flight_delay.models.tracking import tracking_metrics as validation_metrics


def recorded_evaluation(config_path, paths=None):
    """Verify saved artifacts before explicitly publishing a historical training result."""
    data, models, reports = paths or training_paths(read_config(config_path))
    selection = json.loads((models / "selection.json").read_text())
    report = json.loads((reports / "holdout.json").read_text())
    model_hash = sha256(models / "model.joblib")
    if model_hash != selection["model_sha256"] or model_hash != report["model_sha256"]:
        raise ValueError("Saved model and evaluation do not match; registration cancelled")
    context = selection["execution_context"]
    if context["config_sha256"] != config_fingerprint(config_path):
        raise ValueError("Configuration changed; registration cancelled")
    if context["data_manifest_sha256"] != sha256(data / "manifest.json"):
        raise ValueError("Data manifest changed; registration cancelled")
    return selection, report["models"]["baseline"]


def register_model(mlflow, model_uri, model_name, commit_sha=None):
    """Register the logged model and identify its exact version by commit."""
    if commit_sha and not re.fullmatch(r"[0-9a-f]{40}", commit_sha):
        raise ValueError("COMMIT_SHA must be a full Git commit SHA")
    version = mlflow.register_model(model_uri, model_name)
    if commit_sha:
        mlflow.MlflowClient().set_registered_model_alias(model_name, commit_sha, version.version)
    return version


def main():
    load_dotenv(ROOT / ".env", override=False)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--phase", choices=["all", "prepare", "train", "evaluate", "register"], default="all"
    )
    parser.add_argument("--data-dir", type=Path, default=ROOT / "dataset")
    parser.add_argument("--prepared-dir", type=Path, help="Override the prepared DVC dataset path")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/short.json")
    parser.add_argument("--force-prepare", action="store_true")
    parser.add_argument(
        "--no-tracking", action="store_true", help="Run locally without contacting MLflow"
    )
    parser.add_argument(
        "--retrain",
        action="store_true",
        help="Explicitly repeat training and overwrite local model/results",
    )
    args = parser.parse_args()
    config = read_config(args.config)
    paths = training_paths(config, args.prepared_dir)
    data, models, reports = paths
    extended = input_columns(config) != BASE_FEATURES
    has_manifest = (data / "manifest.json").is_file()
    if extended and (args.force_prepare or not has_manifest):
        parser.error(
            "Prepare the extended dataset with 'dvc repro --single-item prepare_extended_raw' "
            "or obtain the published version with 'dvc pull data/processed_extended_raw'."
        )
    if args.phase in ["all", "prepare"]:
        if has_manifest and not args.force_prepare:
            print("Using existing prepared data.", flush=True)
        else:
            prepare(args.data_dir, data, args.config, force=args.force_prepare)
    if args.phase == "prepare":
        return

    mlflow = None
    if not args.no_tracking:
        import mlflow
        import mlflow.sklearn

        mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "http://10.17.0.234:8080"))
        mlflow.set_experiment(os.environ.get("MLFLOW_EXPERIMENT_NAME", "voos-classification"))

    reused = (models / "selection.json").exists() and not args.retrain
    execution_type = (
        "register_existing"
        if args.phase == "register"
        else "evaluate_existing"
        if args.phase == "evaluate"
        else "reuse_existing"
        if reused
        else "train"
    )
    with (
        mlflow.start_run(run_name=f"selection-{execution_type}")
        if mlflow is not None
        else nullcontext()
    ):
        if mlflow is not None:
            mlflow.log_params(
                {
                    "selection_metric": config.get("selection_metric", "mean_validation_accuracy"),
                    "candidate_count": len(config["variants"]),
                    "gap_days": config["gap_days"],
                    "sample_per_month": config["sample_per_month"],
                }
            )
            mlflow.set_tags({"role": "selection", "execution_type": execution_type})
        if args.phase == "register":
            selection, result = recorded_evaluation(args.config, paths)
            print("Registering the saved model and recorded evaluation; no retraining.", flush=True)
            if mlflow is not None:
                mlflow.set_tags(
                    {
                        "execution_type": "register_existing",
                        "trained_code_sha256": selection["execution_context"]["code_sha256"],
                    }
                )
        elif args.phase in ["all", "train"]:
            selection = train(args.config, retrain=args.retrain, prepared_dir=data)
        else:
            selection = json.loads((models / "selection.json").read_text())
        if mlflow is not None:
            mlflow.log_params(
                {
                    "estimator": selection["estimator"],
                    "selected_variant": selection["variant"]["name"],
                    "selection_metric": selection["selection_metric"],
                    **{
                        key: value
                        for key, value in selection["variant"].items()
                        if key not in ["name", "estimator"] and value is not None
                    },
                }
            )
            mlflow.set_tags(
                {
                    "execution_type": execution_type,
                    "role": "selection",
                    "data_manifest_sha256": selection["provenance"]["data_manifest_sha256"],
                    "config_sha256": selection["provenance"]["config_sha256"],
                    "trained_git_commit": selection["provenance"]["git_commit"],
                    "trained_git_dirty": str(selection["provenance"]["git_dirty"]).lower(),
                }
            )
        if args.phase in ["all", "evaluate"]:
            evaluated = evaluate_model(args.config, prepared_dir=data)
            result = evaluated["baseline"]
            print(
                f"model.joblib: accuracy={result['accuracy']:.6f}; macro-F1={result['macro_f1']:.6f}"
            )
        if mlflow is not None:
            mlflow.log_metrics(
                validation_metrics(
                    reports, selection,
                    result if args.phase in ["all", "evaluate", "register"] else None,
                )
            )
            log_candidate_runs(mlflow, reports, config, selection, execution_type)
            if extended:
                mlflow.log_dict(config, "selection/resolved_config.json")
            for path in [
                args.config,
                models / "selection.json",
                models / "model_metadata.json",
                data / "manifest.json",
                reports / "cross_validation.csv",
                reports / "validation_details.json",
                reports / "holdout.json",
                reports / "holdout_subgroups.csv",
            ]:
                if path.exists():
                    mlflow.log_artifact(str(path), artifact_path="selection")
            model_info = log_selected_model(
                mlflow, joblib.load(models / "model.joblib"), ROOT / "src/flight_delay"
            )
            model_name = os.environ.get("MLFLOW_MODEL_NAME", "voos-model")
            if extended:
                model_name = os.environ.get("MLFLOW_EXTENDED_RAW_MODEL_NAME", f"{model_name}-extended-raw")
            version = register_model(
                mlflow, model_info.model_uri, model_name, os.environ.get("COMMIT_SHA")
            )
            client = mlflow.MlflowClient()
            for key, value in {
                "estimator": selection["estimator"],
                "selected_variant": selection["variant"]["name"],
                "selection_metric": selection["selection_metric"],
                "feature_set": selection["feature_set"],
                "data_manifest_sha256": selection["provenance"]["data_manifest_sha256"],
            }.items():
                client.set_model_version_tag(model_name, version.version, key, value)
            print(
                f"Selected: {selection['variant']['name']} ({selection['selection_metric']})",
                flush=True,
            )
            print(f"MLflow run: {mlflow.active_run().info.run_id}", flush=True)
            print(f"MLflow model: {model_info.model_uri}", flush=True)
            print(f"MLflow registered model: {model_name}, version {version.version}", flush=True)


if __name__ == "__main__":
    main()
