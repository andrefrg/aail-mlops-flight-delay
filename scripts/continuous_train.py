"""Retrain the current production pipeline with recent live labels and compare fairly."""

import argparse
import math
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from flight_delay.data.audit import BASE_FEATURES
from flight_delay.features.history import HistoricalFlightFeatures
from flight_delay.models.evaluation import evaluate, metrics
from flight_delay.models.mlp import RegularizedTorchMLPClassifier
from flight_delay.models.pipeline import CLASSES
from flight_delay.models.tracking import log_selected_model
from flight_delay.models.training import stopping_split
from scripts.check_ct_trigger import (
    CHECKPOINT_ARTIFACT,
    checkpoint_key,
    completed_batches,
    split_live_batches,
)


def temporal_split(frame, fraction):
    if not 0 < fraction < 1:
        raise ValueError("Validation fraction must be between zero and one")
    ordered = frame.sort_values("FlightDate", kind="mergesort").reset_index(drop=True)
    dates = ordered["FlightDate"].unique()
    val_days = math.ceil(len(dates) * fraction)
    if len(dates) <= val_days:
        raise ValueError("CT requires distinct training and stopping dates")
    cutoff = dates[-val_days]
    return (ordered.loc[ordered["FlightDate"].lt(cutoff)].copy(),
            ordered.loc[ordered["FlightDate"].ge(cutoff)].copy())


def mean_batch_macro_f1(frame, predictions):
    truth = frame["target"].to_numpy()
    predictions = np.asarray(predictions)
    return float(np.mean([
        metrics(confusion_matrix(truth[indices], predictions[indices], labels=CLASSES))["macro_f1"]
        for indices in frame.groupby("request_id").indices.values()
    ]))


def fit_retrained(model, historical, live_train):
    classifier = model[-1]
    needs_validation = isinstance(classifier, RegularizedTorchMLPClassifier) or (
        getattr(classifier, "early_stopping_rounds", None) is not None
        or getattr(classifier, "tune_thresholds", False)
    )
    if needs_validation:
        hist_inner, hist_stop, _ = stopping_split(
            historical, classifier.validation_fraction, classifier.validation_gap_days
        )
        live_inner, live_stop = temporal_split(live_train, 0.25)
        inner = pd.concat([hist_inner, live_inner], ignore_index=True)
        stopping = pd.concat([hist_stop, live_stop], ignore_index=True)
        preprocessing = model[:-1]
        train_inputs = preprocessing.fit_transform(inner[BASE_FEATURES], inner["target"])
        stopping_inputs = preprocessing.transform(stopping[BASE_FEATURES])
        classifier.fit(
            train_inputs,
            inner["target"].astype(str),
            validation_data=(stopping_inputs, stopping["target"].astype(str)),
        )
    else:
        combined = pd.concat([historical, live_train], ignore_index=True)
        model.fit(combined[BASE_FEATURES], combined["target"].astype(str))
    return model


def write_outputs(values):
    output_file = os.environ.get("GITHUB_OUTPUT")
    if not output_file:
        return
    with Path(output_file).open("a", encoding="utf-8") as handle:
        for key, value in values.items():
            handle.write(f"{key}={value}\n")


def main():
    import mlflow
    import mlflow.sklearn

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared-dir", type=Path, default=ROOT / "data/processed")
    parser.add_argument("--live-data", type=Path, required=True)
    parser.add_argument("--trigger-alerts", default="unknown")
    parser.add_argument("--val-fraction", type=float, default=0.2)
    args = parser.parse_args()

    tracking_uri = os.environ["MLFLOW_TRACKING_URI"]
    experiment_name = os.environ.get("MLFLOW_EXPERIMENT_NAME") or "voos-classification"
    model_name = os.environ["MLFLOW_MODEL_NAME"]
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)
    client = mlflow.MlflowClient()

    prod_mv = client.get_model_version_by_alias(model_name, "production")
    prod_model = mlflow.sklearn.load_model(f"models:/{model_name}/{prod_mv.version}")
    if isinstance(getattr(prod_model, "named_steps", {}).get("features"), HistoricalFlightFeatures):
        print("Modelo em produção usa historical features; CT automático ignorado.", flush=True)
        write_outputs({"approved": "false"})
        return

    historical = pd.read_parquet(args.prepared_dir / "monthly_sample.parquet")
    historical = historical.loc[historical["FlightDate"].lt("2023-06-24"), [*BASE_FEATURES, "target"]].copy()
    live = pd.read_parquet(args.live_data)
    live_train, live_val = split_live_batches(live, args.val_fraction)
    snapshot = completed_batches(client, experiment_name, model_name)
    for part in (live_train, live_val):
        batches = part[["request_id", "batch_signature"]].drop_duplicates()
        snapshot.update(batches.set_index("request_id")["batch_signature"].to_dict())

    prod_preds = prod_model.predict(live_val[BASE_FEATURES])
    prod_res = metrics(confusion_matrix(live_val["target"], prod_preds, labels=CLASSES))

    retrained = fit_retrained(clone(prod_model), historical, live_train)
    new_preds = retrained.predict(live_val[BASE_FEATURES])
    new_res = metrics(confusion_matrix(live_val["target"], new_preds, labels=CLASSES))

    prod_batch_f1 = mean_batch_macro_f1(live_val, prod_preds)
    new_batch_f1 = mean_batch_macro_f1(live_val, new_preds)
    approved = new_batch_f1 > prod_batch_f1
    val_batches = live_val["request_id"].nunique()
    print(
        f"CT mean macro-F1 by batch ({val_batches} batches, {len(live_val):,} rows): "
        f"prod v{prod_mv.version}={prod_batch_f1:.6f} vs "
        f"retrained={new_batch_f1:.6f} -> approved={approved}",
        flush=True,
    )

    with mlflow.start_run(run_name="continuous-training"):
        mlflow.log_params(
            {
                "trigger_alerts": args.trigger_alerts,
                "production_version": str(prod_mv.version),
                "estimator": type(retrained[-1]).__name__,
                "feature_set": prod_mv.tags.get("feature_set", "baseline"),
                "live_total_rows": len(live),
                "live_train_rows": len(live_train),
                "live_val_rows": len(live_val),
                "live_val_batches": val_batches,
            }
        )
        logged_metrics = {
            "production_live_macro_f1": prod_res["macro_f1"],
            "retrained_live_macro_f1": new_res["macro_f1"],
            "macro_f1_delta": new_res["macro_f1"] - prod_res["macro_f1"],
            "production_live_batch_macro_f1_mean": prod_batch_f1,
            "retrained_live_batch_macro_f1_mean": new_batch_f1,
            "batch_macro_f1_mean_delta": new_batch_f1 - prod_batch_f1,
            "retrained_live_accuracy": new_res["accuracy"],
            "production_live_severe_recall": prod_res["classes"]["severe_delay"]["recall"],
            "retrained_live_severe_recall": new_res["classes"]["severe_delay"]["recall"],
        }
        mlflow.set_tags(
            {
                "role": "continuous_training",
                "execution_type": "continuous_training",
                "approved": str(approved).lower(),
                "trigger_alerts": args.trigger_alerts,
            }
        )
        candidate_version = ""
        if approved:
            holdout, _ = evaluate(
                {"baseline": retrained},
                args.prepared_dir,
                "2023-07-01",
                "2024-01-01",
                feature_columns=BASE_FEATURES,
            )
            logged_metrics["test_macro_f1"] = holdout["baseline"]["macro_f1"]
            logged_metrics["test_accuracy"] = holdout["baseline"]["accuracy"]
            model_info = log_selected_model(mlflow, retrained, ROOT / "src/flight_delay")
            mv = mlflow.register_model(model_info.model_uri, model_name)
            candidate_version = str(mv.version)
            for key in ("estimator", "selected_variant", "selection_metric", "feature_set"):
                if prod_mv.tags.get(key):
                    client.set_model_version_tag(model_name, candidate_version, key, prod_mv.tags[key])
            client.set_model_version_tag(model_name, candidate_version, "execution_type", "continuous_training")
            client.set_model_version_tag(model_name, candidate_version, "parent_production_version", str(prod_mv.version))
            client.set_registered_model_alias(model_name, "ct-candidate", candidate_version)
            print(f"Registada versão CT v{candidate_version} (alias ct-candidate).", flush=True)
        mlflow.log_metrics(logged_metrics)
        mlflow.log_dict(snapshot, CHECKPOINT_ARTIFACT)
        mlflow.set_tag("ct_checkpoint", checkpoint_key(model_name))

    write_outputs(
        {
            "approved": "true" if approved else "false",
            "candidate_version": candidate_version,
        }
    )


if __name__ == "__main__":
    main()
