"""Part 1: temporal model selection, evaluation and a portable joblib export."""

from datetime import datetime, timezone
from importlib.metadata import version
import hashlib
import json
from pathlib import Path
import subprocess
import time
import warnings
from typing import NamedTuple

import joblib
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning

from flight_delay.data.audit import BASE_FEATURES, PROJECT_ROOT, sha256
from flight_delay.data.prepare import ROOT, preparation_signature, write_json
from flight_delay.features.build import LEADERBOARD_INPUT_NAMES, legacy_feature_schema
from flight_delay.features.history import (
    HistoricalFlightFeatures, PreviousDayRiskFeatures, read_monthly_history,
)
from flight_delay.models.evaluation import daily_delay_history, evaluate, subgroup_table
from flight_delay.models.pipeline import CLASSES, make_pipeline
from flight_delay.models.xgboost import XGBOOST_PACKAGE

DATA = ROOT / "data/processed"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports/generated/baseline"


class TrainingPaths(NamedTuple):
    data: Path
    models: Path
    reports: Path


def input_columns(config):
    return config["features"] + [field["name"] for field in config.get("feature_schema", [])]


def validate_feature_schema(schema):
    policy = pd.read_csv(PROJECT_ROOT / "configs/feature_policy.csv")
    allowed = set(policy.loc[policy["role"].eq("candidate"), "feature"]) - set(BASE_FEATURES)
    names = [field["name"] for field in schema]
    if not names or len(names) != len(set(names)) or set(names) - allowed:
        raise ValueError("Additional features must be unique pre-departure fields")
    aliases = [*LEADERBOARD_INPUT_NAMES.values(), *(field["request_field"] for field in schema)]
    if any(field["type"] not in ("categorical", "numeric") for field in schema):
        raise ValueError("Additional features must be categorical or numeric")
    if not all(isinstance(alias, str) and alias.isidentifier() for alias in aliases):
        raise ValueError("Each additional feature needs a valid request field name")
    if len(aliases) != len(set(aliases)):
        raise ValueError("Request field names must be unique")


def training_paths(config, prepared_dir=None):
    if prepared_dir is None:
        prepared_dir = ROOT / config["prepared_dir"] if "prepared_dir" in config else DATA
    if "output_namespace" in config:
        namespace = config["output_namespace"]
        if not isinstance(namespace, str) or not namespace.isidentifier():
            raise ValueError("output_namespace must be a valid identifier")
        return TrainingPaths(prepared_dir, MODELS / namespace, REPORTS.with_name(namespace))
    if config.get("feature_set") == "extended_raw":
        return TrainingPaths(
            prepared_dir,
            MODELS / "extended_raw",
            REPORTS.with_name("extended_raw"),
        )
    if "history" in config:
        return TrainingPaths(
            prepared_dir,
            MODELS / "historical_context",
            REPORTS.with_name("historical_context"),
        )
    return TrainingPaths(prepared_dir, MODELS, REPORTS)


def read_config(config_path):
    config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    if config.get("feature_set") == "extended_raw" or config.get("additional_features"):
        config["feature_set"] = "extended_raw"
        config["variants"] = [
            {**variant, "feature_set": "extended_raw"} for variant in config["variants"]
        ]
    return config


def code_fingerprint():
    digest = hashlib.sha256()
    files = sorted((ROOT / "src").rglob("*.py")) + sorted((ROOT / "scripts").glob("*.py"))
    files += [ROOT / "train.py"]
    for path in files:
        digest.update(str(path.relative_to(ROOT)).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def provenance(config_path, variants, data):
    def git(*args):
        try:
            return subprocess.check_output(
                ["git", "-C", str(ROOT), *args], text=True, stderr=subprocess.DEVNULL
            ).strip()
        except (subprocess.CalledProcessError, OSError):
            return "unavailable"

    packages = ["numpy", "pandas", "scikit-learn", "scipy", "pyarrow", "joblib"]
    estimators = {variant.get("estimator") for variant in variants}
    if "CatBoostClassifier" in estimators:
        packages.append("catboost")
    if "FlightXGBClassifier" in estimators:
        packages.append(XGBOOST_PACKAGE)
    if "ExplainableBoostingClassifier" in estimators:
        packages.append("interpret-core")
    if estimators.intersection(
        {"TorchMLPClassifier", "TorchAutoencoderClassifier", "RegularizedTorchMLPClassifier"}
    ):
        packages.append("torch")
    if estimators.intersection({"LGBMClassifier", "OrdinalLGBMClassifier", "TunedLGBMClassifier"}):
        packages.append("lightgbm")
    return {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": git("rev-parse", "HEAD"),
        "git_dirty": git("status", "--porcelain") != "",
        "code_sha256": code_fingerprint(),
        "config_sha256": sha256(config_path),
        "data_manifest_sha256": sha256(data / "manifest.json"),
        "versions": {name: version(name) for name in packages},
    }


def load_config(config_path, prepared_dir=None):
    config = read_config(config_path)
    if config["features"] != BASE_FEATURES:
        raise ValueError("Feature configuration does not match the implemented allowlist")
    if config.get("selection_metric", "mean_validation_accuracy") not in [
        "mean_validation_accuracy",
        "mean_validation_macro_f1",
    ]:
        raise ValueError("Unsupported selection metric")
    names = [variant["name"] for variant in config["variants"]]
    if not names or len(names) != len(set(names)) or "majority" in names:
        raise ValueError("Candidate names must be unique and exclude the majority reference")
    data = training_paths(config, prepared_dir).data
    manifest = json.loads((data / "manifest.json").read_text())
    if config.get("feature_set") == "extended_raw":
        schema = manifest.get("feature_schema")
        if schema is None:
            # The published dataset predates typed features and only lists column names.
            available = manifest.get("additional_raw_features", [])
            additional = config.get("additional_features", available)
            if not isinstance(additional, list) or any(
                not isinstance(name, str) or name not in available for name in additional
            ):
                raise ValueError("The prepared dataset does not declare all requested features")
            schema = legacy_feature_schema(additional)
        validate_feature_schema(schema)
        config["feature_schema"] = schema
    for variant in config["variants"]:
        make_pipeline(variant, config)
    expected = (
        preparation_signature(config)
        if "preparation_config_sha256" in manifest
        else sha256(config_path)
    )
    actual = manifest.get("preparation_config_sha256") or manifest["config_sha256"]
    if actual != expected:
        raise ValueError("Preparation settings changed; rebuild the prepared data")
    for fold in config["folds"]:
        if not fold["validation_start"] < fold["validation_end"] <= config["holdout_start"]:
            raise ValueError("Invalid temporal fold or overlap with the test period")
    return config


def stopping_split(frame, fraction, gap_days):
    """Reserve the last fraction of distinct dates, never splitting a day.

    Called on the already truncated outer-fold training frame. The outer
    validation and holdout are neither consulted nor passed to the optimizer.
    """
    if not np.isfinite(fraction) or not 0 < fraction < 1:
        raise ValueError("validation_fraction must be between zero and one")
    if isinstance(gap_days, bool) or not isinstance(gap_days, int) or gap_days < 0:
        raise ValueError("validation_gap_days must be a nonnegative integer")
    dates = pd.to_datetime(frame["FlightDate"], format="%Y-%m-%d", errors="coerce")
    if dates.isna().any():
        raise ValueError("Stopping split requires valid FlightDate values")
    unique = np.sort(dates.unique())
    count = int(np.ceil(len(unique) * fraction))
    if count < 1 or count >= len(unique):
        raise ValueError("Not enough distinct dates for temporal early stopping")
    start = pd.Timestamp(unique[-count])
    cutoff = start - pd.Timedelta(days=gap_days)
    inner = frame.loc[dates.lt(cutoff)].copy()
    stopping = frame.loc[dates.ge(start)].copy()
    if inner.empty or stopping.empty:
        raise ValueError("Temporal early-stopping split is empty after applying its gap")
    return (
        inner,
        stopping,
        {
            "inner_train_end_exclusive": cutoff.strftime("%Y-%m-%d"),
            "stopping_start": start.strftime("%Y-%m-%d"),
            "early_stopping_train_rows": len(inner),
            "early_stopping_validation_rows": len(stopping),
            "early_stopping_gap_rows": len(frame) - len(inner) - len(stopping),
        },
    )


def fit(model, frame, feature_columns=BASE_FEATURES, *, history=None, cutoff=None):
    from flight_delay.models.mlp import RegularizedTorchMLPClassifier

    started = time.monotonic()
    stopping_info = {}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        classifier = model[-1]
        feature_options = {}
        if isinstance(model["features"], HistoricalFlightFeatures):
            feature_options = {"history": history, "cutoff": cutoff}
        needs_validation = hasattr(classifier, "validation_fraction") and (
            isinstance(classifier, RegularizedTorchMLPClassifier)
            or getattr(classifier, "early_stopping_rounds", None) is not None
            or getattr(classifier, "tune_thresholds", False)
        )
        if needs_validation:
            inner, stopping, stopping_info = stopping_split(
                frame, classifier.validation_fraction, classifier.validation_gap_days
            )
            preprocessing = model[:-1]
            if feature_options:
                feature_options["cutoff"] = stopping_info["inner_train_end_exclusive"]
            train_inputs = preprocessing.fit_transform(
                inner[feature_columns], inner["target"],
                **{f"features__{key}": value for key, value in feature_options.items()},
            )
            features = model["features"]
            if isinstance(features, PreviousDayRiskFeatures):
                context = features.transform_with_history(stopping[feature_columns], history)
                stopping_inputs = (
                    preprocessing[1:].transform(context) if len(preprocessing) > 1 else context
                )
            else:
                stopping_inputs = preprocessing.transform(stopping[feature_columns])
            classifier.fit(
                train_inputs,
                inner["target"].astype(str),
                validation_data=(stopping_inputs, stopping["target"].astype(str)),
            )
            if hasattr(classifier, "best_epoch_"):
                stopping_info["best_epoch"] = classifier.best_epoch_
            if hasattr(classifier, "best_validation_macro_f1_"):
                stopping_info["early_stopping_macro_f1"] = classifier.best_validation_macro_f1_
            if hasattr(classifier, "stopped_early_"):
                stopping_info["stopped_early"] = classifier.stopped_early_
        else:
            model.fit(
                frame[feature_columns], frame["target"].astype(str),
                **{f"features__{key}": value for key, value in feature_options.items()},
            )
    iterations = getattr(model[-1], "n_iter_", None)
    return {
        "train_rows": len(frame),
        "fit_seconds": round(time.monotonic() - started, 3),
        "convergence_warnings": [
            str(item.message) for item in caught if issubclass(item.category, ConvergenceWarning)
        ],
        "iterations": int(np.max(np.atleast_1d(iterations))) if iterations is not None else None,
        "trees": getattr(model[-1], "n_estimators", None),
        **stopping_info,
    }


def before(frame, cutoff, gap_days):
    end = (pd.Timestamp(cutoff) - pd.Timedelta(days=gap_days)).strftime("%Y-%m-%d")
    return frame.loc[frame["FlightDate"].lt(end)].copy(), end


def choose_variant(results, variants, metric="accuracy", expected_folds=None):
    """Select by mean development score; exact ties follow configuration order."""
    if metric not in ["accuracy", "macro_f1"]:
        raise ValueError("Unsupported selection metric")
    names = [item["name"] for item in variants]
    table = results.loc[results["model"].isin(names)]
    if set(table["model"]) != set(names) or not np.isfinite(table[metric]).all():
        raise ValueError("Missing or nonfinite candidate validation scores")
    if expected_folds is not None:
        counts = table.groupby("model")["fold"].nunique()
        if not counts.eq(expected_folds).all() or table.duplicated(["model", "fold"]).any():
            raise ValueError("Every candidate must have one result for every fold")
    means = table.groupby("model")[metric].mean().reindex(names)
    means = means.sort_values(ascending=False, kind="stable")
    selected = next(item for item in variants if item["name"] == means.index[0])
    return selected, means.to_dict()


def execution_context(config_path, data=None):
    if data is None:
        data = training_paths(read_config(config_path)).data
    return {
        "code_sha256": code_fingerprint(),
        "config_sha256": sha256(config_path),
        "data_manifest_sha256": sha256(data / "manifest.json"),
    }


def train(config_path, retrain=False, *, prepared_dir=None, data_dir=ROOT / "dataset"):
    config = load_config(config_path, prepared_dir)
    data, models_dir, reports = training_paths(config, prepared_dir)
    feature_columns = input_columns(config)
    context = execution_context(config_path, data)
    selection_path = models_dir / "selection.json"
    if selection_path.exists() and not retrain:
        previous = json.loads(selection_path.read_text())
        if (
            previous.get("execution_context") == context
            and (models_dir / "model.joblib").exists()
            and previous["model_sha256"] == sha256(models_dir / "model.joblib")
        ):
            print(
                "Using the existing verified model; --retrain explicitly repeats training.",
                flush=True,
            )
            return previous
        raise ValueError(
            "Code/configuration/data changed. Review the protocol and use --retrain to create a new recorded run."
        )
    if retrain:
        (reports / "holdout.json").unlink(missing_ok=True)
        (reports / "holdout_subgroups.csv").unlink(missing_ok=True)
    sample = pd.read_parquet(data / "monthly_sample.parquet")
    missing = sorted(set(feature_columns) - set(sample.columns))
    if missing:
        raise ValueError(f"The prepared training sample is missing columns: {missing}")
    sample = sample.loc[sample["FlightDate"].lt(config["holdout_start"])].copy()
    history = None
    use_previous_day = config.get("history", {}).get("risk_window") == "previous_day"
    if use_previous_day:
        history = daily_delay_history(data, sample["FlightDate"].min(), config["holdout_start"])
    elif "history" in config:
        manifest = json.loads((data / "manifest.json").read_text())
        _, history_end = before(sample, config["holdout_start"], config["gap_days"])
        pressure = any(
            variant.get("feature_set") in ("schedule_pressure", "historical_context")
            for variant in config["variants"]
        )
        history = read_monthly_history(
            Path(data_dir), manifest["sources"], history_end, config["chunksize"], pressure=pressure
        )
    variants = [{"name": "majority"}] + config["variants"]
    reports.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)
    result_rows = []
    validation_details = {}
    origin = provenance(config_path, variants, data)
    for fold in config["folds"]:
        training, train_end = before(sample, fold["validation_start"], config["gap_days"])
        if training.empty:
            raise ValueError("Empty training fold")
        models, information = {}, {}
        for variant in variants:
            name = variant["name"]
            models[name] = make_pipeline(variant, config)
            if isinstance(models[name]["features"], HistoricalFlightFeatures):
                information[name] = fit(
                    models[name], training, feature_columns, history=history, cutoff=train_end
                )
            else:
                information[name] = fit(models[name], training, feature_columns)
            print(f"Fit {fold['name']} / {name}: {len(training):,} sampled rows", flush=True)
        evaluated, _ = evaluate(
            models,
            data,
            fold["validation_start"],
            fold["validation_end"],
            feature_columns=feature_columns,
            previous_day_history=history if use_previous_day else None,
        )
        validation_details[fold["name"]] = {
            "train_end_exclusive": train_end,
            "train_rows_sha256": hashlib.sha256(training.row_id.to_numpy().tobytes()).hexdigest(),
            "models": evaluated,
            "training_history": {
                name: fitted[-1].history_
                for name, fitted in models.items()
                if hasattr(fitted[-1], "history_")
            },
        }
        for variant in variants:
            name = variant["name"]
            result = evaluated[name]
            result_rows.append(
                {
                    "fold": fold["name"],
                    "model": name,
                    "feature_set": variant.get("feature_set", "baseline"),
                    "C": variant.get("C"),
                    "train_end_exclusive": train_end,
                    "validation_start": fold["validation_start"],
                    "validation_end_exclusive": fold["validation_end"],
                    "validation_rows": result["rows"],
                    "accuracy": result["accuracy"],
                    "macro_f1": result["macro_f1"],
                    "balanced_accuracy": result["balanced_accuracy"],
                    "moderate_recall": result["classes"]["moderate_delay"]["recall"],
                    "severe_precision": result["classes"]["severe_delay"]["precision"],
                    "severe_recall": result["classes"]["severe_delay"]["recall"],
                    **information[name],
                }
            )
            print(
                f"Validation {name}: accuracy={result['accuracy']:.6f}; macro-F1={result['macro_f1']:.6f}",
                flush=True,
            )
    results = pd.DataFrame(result_rows)
    selection_metric = config.get("selection_metric", "mean_validation_accuracy")
    metric = selection_metric.removeprefix("mean_validation_")
    variant, scores = choose_variant(results, config["variants"], metric, len(config["folds"]))
    write_json(reports / "validation_details.json", validation_details)
    training, cutoff = before(sample, config["holdout_start"], config["gap_days"])
    model = make_pipeline(variant, config)
    if isinstance(model["features"], HistoricalFlightFeatures):
        fit_info = fit(model, training, feature_columns, history=history, cutoff=cutoff)
    else:
        fit_info = fit(model, training, feature_columns)
    majority = make_pipeline({"name": "majority"}, config)
    fit(majority, training)
    joblib.dump(model, models_dir / "model.joblib", compress=3)
    joblib.dump(majority, models_dir / "majority.joblib", compress=3)
    results.to_csv(reports / "cross_validation.csv", index=False)
    selection = {
        "variant": variant,
        "estimator": type(model[-1]).__name__,
        "feature_set": variant.get("feature_set", "baseline"),
        "selection_metric": selection_metric,
        "selection_scores": scores,
        "fit": fit_info,
        "train_end_exclusive": cutoff,
        "provenance": origin,
        "execution_context": context,
        "model_sha256": sha256(models_dir / "model.joblib"),
    }
    write_json(selection_path, selection)
    print(
        f"Selected {variant['name']} by {selection_metric}; exported {models_dir / 'model.joblib'}",
        flush=True,
    )
    return selection


def evaluate_model(config_path, *, prepared_dir=None):
    config = load_config(config_path, prepared_dir)
    paths = training_paths(config, prepared_dir)
    data, models_dir, reports = paths
    feature_columns = input_columns(config)
    selection = json.loads((models_dir / "selection.json").read_text())
    if selection["execution_context"] != execution_context(config_path, data):
        raise ValueError("Execution context changed after selection")
    if selection["model_sha256"] != sha256(models_dir / "model.joblib"):
        raise ValueError("Model bytes changed after selection")
    report_path = reports / "holdout.json"
    if report_path.exists():
        report = json.loads(report_path.read_text())
        if report["model_sha256"] != selection["model_sha256"]:
            raise ValueError("Test report belongs to another model")
        evaluated = report["models"]
        print("Using the recorded evaluation of this exact model.", flush=True)
    else:
        models = {
            "baseline": joblib.load(models_dir / "model.joblib"),
            "majority": joblib.load(models_dir / "majority.joblib"),
        }
        evaluated, groups = evaluate(
            models,
            data,
            config["holdout_start"],
            config["end_exclusive"],
            subgroup=True,
            feature_columns=feature_columns,
        )
        subgroup_table(groups).to_csv(reports / "holdout_subgroups.csv", index=False)
        write_json(
            report_path,
            {
                "period_start": config["holdout_start"],
                "period_end_exclusive": config["end_exclusive"],
                "model_sha256": selection["model_sha256"],
                "models": evaluated,
                "note": "This period was already inspected in earlier project experiments; it is not a new unseen test.",
            },
        )
    metadata = {
        "name": "model",
        "file": "model.joblib",
        "format": "joblib",
        "estimator": selection["estimator"],
        "feature_set": selection["variant"].get("feature_set", "baseline"),
        "variant": selection["variant"],
        "selection_metric": selection["selection_metric"],
        "C": selection["variant"].get("C"),
        "max_iter": joblib.load(models_dir / "model.joblib")[-1].get_params().get("max_iter"),
        "fit": selection["fit"],
        "trained_before_exclusive": selection["train_end_exclusive"],
        "raw_features": feature_columns
        if selection["feature_set"] == "extended_raw"
        else BASE_FEATURES,
        "classes": CLASSES,
        "sha256": selection["model_sha256"],
        "provenance": selection["provenance"],
        "scope_cleanup": selection.get("scope_cleanup"),
        "purpose": "Complete preprocessing + evaluated classifier, handed off to the API/infrastructure owners. No post-test refit.",
    }
    write_json(models_dir / "model_metadata.json", metadata)
    write_results(config, selection, evaluated, paths)
    return evaluated


def write_results(config, selection, evaluated, paths=None):
    data, models_dir, reports = paths or training_paths(config)
    separate = models_dir != MODELS or input_columns(config) != BASE_FEATURES
    tables = reports / "tables" if separate else ROOT / "reports/tables"
    prefix = reports.name if separate else "baseline"
    tables.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [
            {
                "model": name,
                "period": "2023-07_to_2023-12",
                "rows": result["rows"],
                "macro_f1": result["macro_f1"],
                "accuracy": result["accuracy"],
                "severe_recall": result["classes"]["severe_delay"]["recall"],
            }
            for name, result in evaluated.items()
        ]
    ).to_csv(tables / f"{prefix}_test_metrics.csv", index=False)
    pd.read_csv(reports / "cross_validation.csv").drop(columns="convergence_warnings").to_csv(
        tables / f"{prefix}_cross_validation.csv", index=False
    )
    manifest = json.loads((data / "manifest.json").read_text())
    pd.DataFrame(manifest["monthly_counts"])[["month", "rows"]].to_csv(
        tables / "prepared_monthly_counts.csv", index=False
    )
    cv = pd.read_csv(reports / "cross_validation.csv")
    splits = []
    for fold in config["folds"]:
        cutoff = (
            pd.Timestamp(fold["validation_start"]) - pd.Timedelta(days=config["gap_days"])
        ).strftime("%Y-%m-%d")
        row = cv.loc[cv["fold"].eq(fold["name"])].iloc[0]
        splits.append(
            {
                "fold": fold["name"],
                "train_start": "2022-01-01",
                "train_end_exclusive": cutoff,
                "evaluation_start": fold["validation_start"],
                "evaluation_end_exclusive": fold["validation_end"],
                "sample_train_rows": int(row["train_rows"]),
                "evaluation_rows": int(row["validation_rows"]),
            }
        )
    splits.append(
        {
            "fold": "final_test",
            "train_start": "2022-01-01",
            "train_end_exclusive": selection["train_end_exclusive"],
            "evaluation_start": config["holdout_start"],
            "evaluation_end_exclusive": config["end_exclusive"],
            "sample_train_rows": selection["fit"]["train_rows"],
            "evaluation_rows": evaluated["baseline"]["rows"],
        }
    )
    pd.DataFrame(splits).to_csv(tables / "temporal_splits.csv", index=False)
    result = evaluated["baseline"]
    model_path = models_dir / "model.joblib"
    if model_path.is_relative_to(ROOT):
        model_path = model_path.relative_to(ROOT)
    text = f"""# Seleção automática — resultados

Candidato selecionado: {selection["variant"]["name"]} ({selection["estimator"]}).
Critério: {selection["selection_metric"]}; média aritmética dos folds, empate pela
ordem da configuração. A referência maioritária não é candidata à promoção.

Preparados {manifest["counts"]["prepared"]:,} voos elegíveis; treino com até
{config["sample_per_month"]:,} por mês. Seleção pelos folds de desenvolvimento;
o teste final não escolhe o modelo. Pré-processamento ajustado só no treino.

O vencedor foi ajustado em {selection["fit"]["train_rows"]:,} exemplos anteriores
a {selection["train_end_exclusive"]} (exclusivo), sem refit posterior no teste.

## Avaliação no teste histórico

- Período: {config["holdout_start"]} até {config["end_exclusive"]} (exclusivo).
- Voos: {result["rows"]:,}.
- Accuracy: {result["accuracy"]:.6f}; maioria: {evaluated["majority"]["accuracy"]:.6f}.
- Macro-F1: {result["macro_f1"]:.6f}; maioria: {evaluated["majority"]["macro_f1"]:.6f}.
- Recall severo: {100 * result["classes"]["severe_delay"]["recall"]:.4f}%.
- Precision severa: {100 * result["classes"]["severe_delay"]["precision"]:.4f}%.

O teste já foi observado em experiências anteriores: não é um novo teste nunca
visto. Não existem timestamps de publicação dos rótulos BTS; a avaliação é
cronológica retrospetiva. Maior macro-F1 não garante utilidade operacional.

O pipeline completo está em `{model_path.as_posix()}`. A configuração e os resultados
por fold permitem auditar a escolha. A publicação no MLflow identifica os
candidatos, o critério e a versão vencedora; staging/production seguem a pipeline
de testes existente. Não se compara automaticamente com execuções históricas
que usem outros dados ou protocolos de validação.
"""
    if not separate:
        (ROOT / "docs").mkdir(exist_ok=True)
        (ROOT / "docs/baseline-results.md").write_text(text, encoding="utf-8")
    (reports / "summary.md").write_text(text, encoding="utf-8")
