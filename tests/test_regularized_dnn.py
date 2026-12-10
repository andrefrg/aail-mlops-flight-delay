"""Temporal isolation, restored checkpoints and deployable regularized networks."""

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.metrics import f1_score
from scipy.sparse import csr_matrix

from flight_delay.data.audit import BASE_FEATURES
from flight_delay.models.inference import prepare_instances
from flight_delay.models.mlp import RegularizedTorchMLPClassifier
from flight_delay.models.pipeline import make_pipeline
from flight_delay.models.tracking import log_candidate_runs, log_selected_model
from flight_delay.models import training
from scripts.app import create_app

ROOT = Path(__file__).resolve().parents[1]


def flights():
    n = 120
    frame = pd.DataFrame(
        {
            "FlightDate": pd.date_range("2022-01-01", periods=n).strftime("%Y-%m-%d"),
            "Reporting_Airline": ["AA", "UA", "DL"] * 40,
            "Origin": ["JFK", "LAX", "SFO"] * 40,
            "Dest": ["LAX"] * n,
            "CRSDepTime": ["0900"] * n,
            "CRSArrTime": ["1200"] * n,
            "CRSElapsedTime": [180.0] * n,
            "Distance": [1000.0] * n,
            "target": ["on_time", "moderate_delay", "severe_delay"] * 40,
        }
    )
    return frame


def variant(**overrides):
    return {
        "name": "test_regularized",
        "estimator": "RegularizedTorchMLPClassifier",
        "hidden_sizes": [12, 6],
        "epochs": 8,
        "batch_size": 16,
        "learning_rate": 0.01,
        "dropout": 0.25,
        "weight_decay": 0.001,
        "patience": 2,
        "min_delta": 2.0,
        "validation_fraction": 0.15,
        "validation_gap_days": 7,
        "class_weight": "balanced",
        **overrides,
    }


def test_temporal_split_keeps_days_together_and_applies_gap():
    frame = pd.concat([flights(), flights()], ignore_index=True).sample(frac=1, random_state=4)
    inner, stopping, info = training.stopping_split(frame, 0.15, 7)
    assert len(inner) + len(stopping) + info["early_stopping_gap_rows"] == len(frame)
    assert inner.FlightDate.max() < info["inner_train_end_exclusive"]
    assert stopping.FlightDate.min() == info["stopping_start"]
    assert set(inner.FlightDate).isdisjoint(stopping.FlightDate)
    assert info["early_stopping_gap_rows"] == 14
    assert set(stopping.FlightDate) == set(sorted(frame.FlightDate.unique())[-18:])


@pytest.mark.parametrize("fraction,gap", [(0, 7), (1, 7), (0.2, -1), (0.2, True)])
def test_invalid_temporal_protocol_is_rejected(fraction, gap):
    with pytest.raises(ValueError):
        training.stopping_split(flights(), fraction, gap)


def test_preprocessing_never_learns_from_stopping_set():
    frame = flights()
    frame.loc[102:, "Origin"] = "STOPPING_ONLY"
    frame.loc[102:, "Distance"] = 1e9
    frame.loc[:94:2, "Distance"] = np.nan
    model = make_pipeline(variant(), {"seed": 42})
    info = training.fit(model, frame)
    encoder = model["encode"].named_transformers_["categorical"]
    assert all("STOPPING_ONLY" not in values for values in encoder.categories_)
    numeric = model["encode"].named_transformers_["numeric"]
    assert numeric["imputer"].statistics_[-1] == 1000
    assert info["early_stopping_validation_rows"] == 18
    assert info["early_stopping_train_rows"] == 95
    assert info["iterations"] == 3


def test_early_stopping_restores_best_weights_and_is_repeatable():
    rng = np.random.default_rng(42)
    inputs = csr_matrix(rng.normal(size=(90, 6)).astype("float32"))
    labels = np.array(["on_time", "moderate_delay", "severe_delay"] * 30)
    params = {k: v for k, v in variant().items() if k not in ("name", "estimator")}
    params["epochs"] = 20
    network = RegularizedTorchMLPClassifier(**params)
    network.fit(inputs[:60], labels[:60], validation_data=(inputs[60:], labels[60:]))
    assert network.stopped_early_ and network.n_iter_ == 3
    assert network.best_validation_macro_f1_ == max(
        h["stopping_macro_f1"] for h in network.history_
    )
    restored_score = f1_score(
        labels[60:],
        network.predict(inputs[60:]),
        labels=network.classes_,
        average="macro",
        zero_division=0,
    )
    assert restored_score == pytest.approx(network.best_validation_macro_f1_)
    repeat = clone(network).fit(
        inputs[:60], labels[:60], validation_data=(inputs[60:], labels[60:])
    )
    np.testing.assert_array_equal(network.predict(inputs), repeat.predict(inputs))
    assert repeat.history_ == network.history_
    for key in network.__dict__:
        assert "torch" not in type(getattr(network, key)).__module__


def test_requires_explicit_stopping_data_and_all_classes():
    model = RegularizedTorchMLPClassifier(epochs=1)
    with pytest.raises(ValueError, match="temporal validation_data"):
        model.fit(np.ones((6, 2)), ["on_time"] * 6)
    with pytest.raises(ValueError, match="all three"):
        model.fit(
            np.ones((6, 2)), ["on_time"] * 6, validation_data=(np.ones((3, 2)), ["on_time"] * 3)
        )


@pytest.mark.parametrize(
    "parameter,value", [("dropout", 1), ("weight_decay", -1), ("learning_rate", 0), ("patience", 0)]
)
def test_invalid_network_parameters(parameter, value):
    model = RegularizedTorchMLPClassifier(**{parameter: value})
    with pytest.raises(ValueError, match="Invalid DNN"):
        model.fit(
            np.ones((6, 2)),
            ["on_time", "moderate_delay", "severe_delay"] * 2,
            validation_data=(np.ones((3, 2)), ["on_time"] * 3),
        )


@pytest.mark.parametrize("class_weight", ["balanced", "sqrt_balanced", None])
def test_network_serialization_and_existing_api_contract(tmp_path, class_weight):
    import skops.io as sio

    frame = flights()
    config = {"seed": 42}
    v = variant(class_weight=class_weight)
    model = make_pipeline(v, config)
    training.fit(model, frame)
    future = frame.drop(columns="target").iloc[:3].copy()
    future["Origin"] = "UNSEEN_AIRPORT"
    future["Distance"] = np.nan
    records = json.loads(future.to_json(orient="records"))
    records[0]["ArrDelay"] = 99999
    prepared = prepare_instances(records)
    assert "ArrDelay" not in prepared
    assert set(prepared.columns) == set(BASE_FEATURES)
    expected = model.predict(prepared).tolist()
    trusted = [
        "flight_delay.features.build.FlightFeatures",
        "numpy.dtype",
        "flight_delay.models.mlp.RegularizedTorchMLPClassifier",
    ]
    restored = sio.loads(sio.dumps(model), trusted=trusted)
    joblib.dump(model, tmp_path / "model.joblib")
    for loaded in (restored, joblib.load(tmp_path / "model.joblib")):
        np.testing.assert_array_equal(loaded.predict(prepared), expected)
        client = create_app(model=loaded).test_client()
        assert client.post("/classify", json={"instances": records}).json == {
            "classifications": expected
        }
        single = [
            client.post("/classify", json={"instances": [r]}).json["classifications"][0]
            for r in records
        ]
        assert single == expected
        # Check the existing eight-field API contract without changing serving code.
        baseline = [
            {key: value for key, value in r.items() if key in BASE_FEATURES} for r in records
        ]
        assert client.post("/classify", json={"instances": baseline}).status_code == 200
    fake = type(
        "MLflow", (), {"sklearn": type("Sklearn", (), {"log_model": staticmethod(lambda **kw: kw)})}
    )
    with patch("flight_delay.models.tracking.version", return_value="test"):
        logged = log_selected_model(fake, model, ROOT / "src/flight_delay")
    assert trusted[-1] in logged["skops_trusted_types"]


def test_configs_include_controlled_compact_experiments():
    config = training.read_config(ROOT / "configs/short.json")
    new = [v for v in config["variants"] if v["estimator"] == "RegularizedTorchMLPClassifier"]
    assert len(new) == 11
    assert len({v["name"] for v in config["variants"]}) == 18
    assert all(v["epochs"] == 60 and v["patience"] == 8 for v in new)
    compact = [v for v in new if tuple(v["hidden_sizes"]) == (128, 64, 32)]
    small = [v for v in new if tuple(v["hidden_sizes"]) == (64, 32)]
    assert {v["class_weight"] for v in compact} == {"balanced", "sqrt_balanced", None}
    assert {(v["class_weight"], v["weight_decay"]) for v in small} == {
        (weight, decay)
        for weight in ("balanced", "sqrt_balanced", None)
        for decay in (0.0001, 0.001)
    }
    for v in compact + small:
        assert v["learning_rate"] == 0.0003
        assert v["dropout"] == 0.2
        assert v["batch_size"] == 512
    for v in new:
        model = make_pipeline(v, config)
        assert model[-1].dropout == v["dropout"]
        assert model[-1].weight_decay == v["weight_decay"]
        assert model[-1].class_weight == v["class_weight"]


@pytest.mark.parametrize("class_weight", ["balanced", "sqrt_balanced", None])
def test_class_weights_use_inner_training_counts_only(class_weight):
    frame = flights()
    frame["target"] = ["on_time"] * 60 + ["moderate_delay"] * 20 + ["severe_delay"] * 40
    model = make_pipeline(variant(class_weight=class_weight, epochs=2), {"seed": 42})
    training.fit(model, frame)
    classifier = model[-1]
    counts = {"on_time": 60, "moderate_delay": 20, "severe_delay": 15}
    expected = np.array([95 / (3 * counts[c]) for c in classifier.classes_])
    if class_weight == "sqrt_balanced":
        expected = np.sqrt(expected)
    elif class_weight is None:
        expected = np.ones(3)
    np.testing.assert_allclose(classifier.class_weights_, expected)
    # Changing stopping/gap labels must never alter training class weights.
    frame.loc[95:, "target"] = "on_time"
    repeat = clone(model)
    training.fit(repeat, frame)
    np.testing.assert_array_equal(repeat[-1].class_weights_, classifier.class_weights_)


def test_dnn_seed_override_keeps_preparation_seed_unchanged():
    config = {"seed": 42}
    original = make_pipeline(variant(), config)
    changed = make_pipeline(variant(random_state=17), config)
    assert original[-1].random_state == 42
    assert changed[-1].random_state == 17
    assert config["seed"] == 42
    frame = flights()
    training.fit(changed, frame)
    repeat = clone(changed)
    training.fit(repeat, frame)
    assert changed[-1].history_ == repeat[-1].history_
    for a, b in zip(changed[-1].weights_, repeat[-1].weights_):
        np.testing.assert_array_equal(a, b)


def test_training_entrypoint_keeps_outer_validation_separate_and_exports_curves(
    tmp_path, monkeypatch
):
    from test_baseline import fixture
    from flight_delay.data.prepare import prepare

    config = training.read_config(ROOT / "configs/short.json")
    config["variants"] = [variant(epochs=4, patience=1, class_weight="sqrt_balanced")]
    config["folds"] = [
        {"name": "outer", "validation_start": "2023-01-01", "validation_end": "2023-02-01"}
    ]
    config["chunksize"] = 7
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    for year in config["years"]:
        raw = fixture(year)
        if year == 2023:
            raw.loc[12:, "FlightDate"] = [f"2023-07-{day:02d}" for day in range(1, 7)]
        raw.to_csv(raw_dir / f"flights_{year}.csv", index=False)
    settings = tmp_path / "config.json"
    settings.write_text(json.dumps(config))
    data = tmp_path / "processed"
    prepare(raw_dir, data, settings)
    monkeypatch.setattr(training, "MODELS", tmp_path / "models")
    monkeypatch.setattr(training, "REPORTS", tmp_path / "reports" / "baseline")
    selection = training.train(settings, prepared_dir=data)
    assert selection["fit"]["best_epoch"] <= selection["fit"]["iterations"] <= 4
    _, models, reports = training.training_paths(config, data)
    details = json.loads((reports / "validation_details.json").read_text())
    assert len(details["outer"]["training_history"]["test_regularized"]) == 2
    scores = pd.read_csv(reports / "cross_validation.csv")
    candidate = scores.loc[scores.model.eq("test_regularized")].iloc[0]
    assert candidate.train_rows == 18
    assert candidate.validation_rows == 12
    assert candidate.stopping_start < "2023-01-01"
    assert candidate.early_stopping_train_rows + candidate.early_stopping_validation_rows < 18
    original_writer = training.write_results

    def write_isolated_results(*args, **kwargs):
        # The baseline writer normally exports tracked project tables/docs.
        # This synthetic integration test must keep every output temporary.
        with monkeypatch.context() as isolated:
            isolated.setattr(training, "ROOT", tmp_path)
            original_writer(*args, **kwargs)

    monkeypatch.setattr(training, "write_results", write_isolated_results)
    result = training.evaluate_model(settings, prepared_dir=data)
    assert result["baseline"]["rows"] == 6
    assert (tmp_path / "docs/baseline-results.md").is_file()
    assert joblib.load(models / "model.joblib")[-1].best_epoch_ >= 1
    # Curves must be queryable in MLflow, not just silently left in a local model.
    tracking = MagicMock()
    log_candidate_runs(tracking, reports, config, selection, "train")
    recorded = {key for call in tracking.log_metrics.call_args_list for key in call.args[0]}
    assert "inner_outer_stopping_macro_f1" in recorded
    assert "fit_best_epoch" in recorded
