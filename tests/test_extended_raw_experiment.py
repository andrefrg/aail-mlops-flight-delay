"""Exercise the training entry point with the extended dataset."""

import json
from pathlib import Path

import pandas as pd
import joblib

from test_baseline import fixture
from flight_delay.data.prepare import prepare
from flight_delay.data.prepare_extended_raw import prepare_extended_raw
from flight_delay.models import training


ROOT = Path(__file__).resolve().parents[1]


def test_extended_raw_dataset_and_training(tmp_path, monkeypatch):
    config = training.read_config(ROOT / "configs/shortv2.json")
    short = training.read_config(ROOT / "configs/short.json")
    assert {v["name"] for v in short["variants"]}.issubset({v["name"] for v in config["variants"]})
    assert all(v["feature_set"] == "extended_raw" for v in config["variants"])
    config["folds"] = [
        {"name": "validation", "validation_start": "2023-01-01", "validation_end": "2023-02-01"}
    ]
    config["variants"] = [
        v
        for v in config["variants"]
        if v["name"] in ("extended_raw_dnn", "extended_raw_autoencoder")
    ]
    for variant in config["variants"]:
        variant.update(epochs=1, batch_size=8, hidden_sizes=[16, 8])
    config["variants"][-1]["pretrain_epochs"] = 1
    config["chunksize"] = 7
    schema = [
        *config["feature_schema"],
        {"name": "DistanceGroup", "type": "numeric", "request_field": "DISTANCE_GROUP"},
    ]
    columns = [field["name"] for field in schema]

    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    expected = []
    for year in config["years"]:
        raw = fixture(year)
        for column in reversed(columns):
            raw[column] = [f"{year}-{column}-{row}" for row in raw.index]
        raw["DistanceGroup"] = "4"
        raw.loc[1, "Cancelled"] = "1"
        if year == 2023:
            raw.loc[12:, "FlightDate"] = [f"2023-07-{day:02d}" for day in range(1, 7)]
        raw.to_csv(raw_dir / f"flights_{year}.csv", index=False)
        raw["row_id"] = year * 100_000_000 + raw.index
        expected.append(raw.loc[raw.Cancelled.eq("0"), ["row_id", *columns]])

    settings = tmp_path / "config.json"
    settings.write_text(json.dumps(config), encoding="utf-8")
    source = tmp_path / "processed"
    prepare(raw_dir, source, settings)
    data = tmp_path / "processed_extended_raw"
    prepare_extended_raw(source, data, raw_dir, chunksize=5, feature_schema=schema)

    sample = pd.read_parquet(source / "monthly_sample.parquet")
    extended = pd.read_parquet(data / "monthly_sample.parquet")
    pd.testing.assert_frame_equal(extended[sample.columns], sample)
    assert set(extended.columns) == set(sample.columns) | set(columns)
    raw_by_id = pd.concat(expected).astype({"row_id": "uint64"}).set_index("row_id")
    pd.testing.assert_frame_equal(
        extended.set_index("row_id")[columns],
        raw_by_id.reindex(extended.row_id),
    )

    monkeypatch.setattr(training, "MODELS", tmp_path / "models")
    monkeypatch.setattr(training, "REPORTS", tmp_path / "reports" / "baseline")
    selection = training.train(settings, prepared_dir=data)
    held_out = training.evaluate_model(settings, prepared_dir=data)
    assert held_out["baseline"]["rows"] == 6
    _, models, reports = training.training_paths(config, data)
    scores = pd.read_csv(reports / "cross_validation.csv")
    assert set(scores.model) == {"majority", "extended_raw_dnn", "extended_raw_autoencoder"}
    assert scores.train_rows.eq(17).all()
    assert scores.validation_rows.eq(11).all()
    assert selection["feature_set"] == "extended_raw"
    model = joblib.load(models / "model.joblib")
    assert len(model.predict(extended.iloc[:2])) == 2
    assert model.named_steps["features"].feature_schema == schema
    assert model.named_steps["features"].transform(extended)["DistanceGroup"].eq(4.0).all()
