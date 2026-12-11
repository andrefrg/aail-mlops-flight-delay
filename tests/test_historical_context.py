import json
import pickle
from pathlib import Path
from unittest.mock import Mock

import joblib
import numpy as np
import pandas as pd
import skops.io as sio

from flight_delay.data.audit import sha256
from flight_delay.data.prepare import prepare
from flight_delay.features.history import (
    HistoricalFlightFeatures, PreviousDayRiskFeatures, read_monthly_history,
)
from flight_delay.models import training
from flight_delay.models.evaluation import daily_delay_history
from flight_delay.models.inference import classify_payload
from flight_delay.models.pipeline import CLASSES, make_pipeline
from flight_delay.models.tracking import log_selected_model
from test_baseline import fixture


def flight(date):
    return {
        "FlightDate": date, "Reporting_Airline": "AA", "Origin": "JFK", "Dest": "LAX",
        "CRSDepTime": "2400", "CRSArrTime": "0325", "CRSElapsedTime": 385, "Distance": 2475,
    }


def make_history(tmp_path):
    cancelled = dict(flight("2022-01-03"), Cancelled=1, Diverted=0, ArrDelay=60)
    diverted = dict(flight("2022-01-10"), Cancelled=0, Diverted=1, ArrDelay=60)
    known = dict(flight("2022-01-10"), Cancelled=0, Diverted=0, ArrDelay=15)
    later = dict(flight("2022-02-07"), Cancelled=0, Diverted=0, ArrDelay=60)
    source = tmp_path / "flights_2022.csv"
    pd.DataFrame([cancelled, diverted, known, later]).to_csv(source, index=False)
    manifest = [{"file": source.name, "bytes": source.stat().st_size, "sha256": sha256(source)}]
    return read_monthly_history(tmp_path, manifest, "2022-04-01", chunksize=2)


def test_training_cohorts_and_frozen_lookup(tmp_path):
    history = make_history(tmp_path)
    transformer = HistoricalFlightFeatures(
        pressure=True, risk=True, label_lag_days=None,
        label_release_dates={"2022-01": "2022-02-15"},
    )
    train = pd.DataFrame([flight("2022-03-07"), flight("2022-02-07")], index=[4, 1])
    output = transformer.fit_transform(train, history=history, cutoff="2022-04-01")
    assert output.index.tolist() == [4, 1]
    assert output.loc[1, "origin_scheduled_departures"] == 1.5
    assert np.isnan(output.loc[1, "historical_moderate_rate"])
    assert output.loc[4, "origin_scheduled_departures"] == 4 / 3
    assert output.loc[4, "dest_scheduled_arrivals"] == 4 / 3
    assert output.loc[4, "historical_moderate_rate"] == 1.0
    assert output.loc[4, "historical_severe_rate"] == 0.0
    assert output.loc[4, "historical_service_count"] == 1

    queries = pd.DataFrame([
        flight("2022-04-04"),
        dict(flight("2022-04-04"), Origin="UNKNOWN"),
        dict(flight("2022-04-04"), CRSDepTime="1200"),
        flight("2022-03-07"),
    ])
    served = transformer.transform(queries)
    assert served["historical_service_count"].iloc[:3].tolist() == [1, 0, 1]
    assert np.isnan(served.loc[1, "origin_scheduled_departures"])
    assert served.loc[2, "origin_scheduled_departures"] == 0.0
    assert np.isnan(served.loc[3, "historical_moderate_rate"])


def test_delay_rate_groups_are_independent(tmp_path):
    base = dict(flight("2022-01-03"), Cancelled=0, Diverted=0)
    rows = [
        dict(base, ArrDelay=15),
        dict(base, Dest="SFO", ArrDelay=0),
        dict(base, Reporting_Airline="UA", ArrDelay=60),
        dict(base, Origin="ORD", ArrDelay=60),
        dict(base, Origin="LAX", Dest="JFK", ArrDelay=15),
        dict(base, Reporting_Airline="UA", Dest="", ArrDelay=0),
    ]
    source = tmp_path / "flights_2022.csv"
    pd.DataFrame(rows).to_csv(source, index=False)
    manifest = [{"file": source.name, "bytes": source.stat().st_size, "sha256": sha256(source)}]
    history = read_monthly_history(tmp_path, manifest, "2022-04-01", chunksize=2)
    transformer = HistoricalFlightFeatures(risk=True, label_lag_days=0, prior_strength=1)
    frame = pd.DataFrame([flight("2022-04-04"), dict(flight("2022-04-04"), Origin="UNKNOWN")])
    transformer.fit(frame, history=history, cutoff="2022-04-01")
    output = transformer.transform(frame)
    global_rate = 1 / 3
    expected = {"airline": (4, 2, 1), "route": (2, 1, 1),
                "origin": (4, 1, 1), "dest": (3, 1, 2)}
    for group, (count, moderate, severe) in expected.items():
        columns = [f"historical_{group}_moderate_rate", f"historical_{group}_severe_rate"]
        np.testing.assert_allclose(
            output.loc[0, columns].to_numpy(dtype=float),
            [(moderate + global_rate) / (count + 1), (severe + global_rate) / (count + 1)],
        )
    assert output.loc[1, "historical_origin_moderate_rate"] == global_rate
    assert output.loc[1, "historical_dest_moderate_rate"] == output.loc[0, "historical_dest_moderate_rate"]


def test_previous_day_lookup_handles_cold_start_and_month_boundary(tmp_path):
    rows = pd.DataFrame([
        dict(flight("2022-01-30"), target="moderate_delay"),
        dict(flight("2022-01-31"), target="severe_delay"),
        dict(flight("2022-02-01"), target="on_time"),
    ])
    for month, frame in rows.groupby(rows["FlightDate"].str[:7]):
        partition = tmp_path / "monthly" / f"month={month}"
        partition.mkdir(parents=True)
        frame.to_parquet(partition / "part.parquet", index=False)
    history = daily_delay_history(tmp_path, "2022-01-30", "2022-02-05")
    frame = pd.DataFrame([flight(day) for day in [
        "2022-01-30", "2022-01-31", "2022-02-01", "2022-02-02", "2022-02-03",
    ]])
    transformer = PreviousDayRiskFeatures()
    result = transformer.fit_transform(frame, history=history, cutoff="2022-02-04")
    np.testing.assert_allclose(result["historical_moderate_rate"], [np.nan, 1, 0, 0, np.nan])
    np.testing.assert_allclose(result["historical_severe_rate"], [np.nan, 0, 1, 0, np.nan])
    assert result["historical_service_count"].tolist() == [0, 1, 1, 1, 0]
    np.testing.assert_allclose(
        result["historical_origin_severe_rate"], [np.nan, 0, 1, 0, np.nan]
    )
    served = transformer.transform(frame)
    assert served["historical_moderate_rate"].isna().all()
    assert served["historical_service_count"].eq(0).all()


def test_context_candidates_fit_and_serve_after_serialization(tmp_path):
    history = make_history(tmp_path)
    frame = pd.DataFrame([
        dict(flight(f"2022-03-{index % 28 + 1:02}"), Distance=1300 + index * 10)
        for index in range(75)
    ])
    labels = CLASSES * 25
    payload = {"instances": [flight("2022-04-04"), dict(flight("2022-04-04"), Origin="NEW")]}
    for estimator in ("OrdinalLGBMClassifier", "LGBMClassifier", "CatBoostClassifier",
                      "RandomForestClassifier"):
        variant = {
            "name": estimator, "estimator": estimator, "feature_set": "historical_context",
            "n_estimators": 3, "iterations": 3, "n_jobs": 1, "thread_count": 1,
        }
        model = make_pipeline(variant, {"history": {"label_lag_days": 0}})
        model.fit(frame, labels, features__history=history, features__cutoff="2022-04-01")
        expected = classify_payload(model, payload)
        assert classify_payload(pickle.loads(pickle.dumps(model)), payload) == expected

        mlflow = Mock()
        log_selected_model(mlflow, model, tmp_path)
        trusted = mlflow.sklearn.log_model.call_args.kwargs["skops_trusted_types"]
        loaded = sio.loads(sio.dumps(model), trusted=trusted)
        assert classify_payload(loaded, payload) == expected

        if estimator == "OrdinalLGBMClassifier":
            probabilities = model.predict_proba(pd.DataFrame(payload["instances"]))
            assert model.classes_.tolist() == CLASSES
            assert np.all(probabilities >= 0)
            np.testing.assert_allclose(probabilities.sum(axis=1), 1)


def test_experiment_trains_and_exports_from_prepared_data(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[1]
    config = json.loads((root / "configs/historical_context.json").read_text())
    assert {v.get("feature_set", "baseline") for v in config["variants"]} == {
        "baseline", "historical_risk",
    }
    config["folds"] = [config["folds"][1]]
    ordinal = next(v for v in config["variants"] if v["name"] == "ordinal_lightgbm_risk")
    config["variants"] = [dict(ordinal, n_estimators=3)]
    settings = tmp_path / "historical.json"
    settings.write_text(json.dumps(config), encoding="utf-8")
    raw = tmp_path / "raw"
    raw.mkdir()
    for year in config["years"]:
        fixture(year).to_csv(raw / f"flights_{year}.csv", index=False)
    prepared = tmp_path / "data"
    prepare(raw, prepared, settings)
    monkeypatch.setattr(training, "MODELS", tmp_path / "models")
    monkeypatch.setattr(training, "REPORTS", tmp_path / "reports" / "baseline")

    selection = training.train(settings, prepared_dir=prepared, data_dir=raw)
    assert selection["estimator"] == "OrdinalLGBMClassifier"
    model = joblib.load(tmp_path / "models/historical_context/model.joblib")
    assert isinstance(model["features"], PreviousDayRiskFeatures)
    payload = {"instances": [flight("2023-02-01")]}
    mlflow = Mock()
    log_selected_model(mlflow, model, tmp_path)
    trusted = mlflow.sklearn.log_model.call_args.kwargs["skops_trusted_types"]
    restored = sio.loads(sio.dumps(model), trusted=trusted)
    assert classify_payload(restored, payload) == classify_payload(model, payload)
    report = pd.read_csv(tmp_path / "reports/historical_context/cross_validation.csv")
    assert report["model"].tolist() == ["majority", "ordinal_lightgbm_risk"]
