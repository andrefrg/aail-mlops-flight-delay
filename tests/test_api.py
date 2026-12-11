import json
import os
import sqlite3
import sys
import unittest
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from scripts.app import create_app, load_model
from flight_delay.data.audit import BASE_FEATURES
from flight_delay.features.history import DailyDelayHistory, KEY_SEPARATOR, PreviousDayRiskFeatures
from flight_delay.leaderboard import LeaderboardDelayHistory, store_batch
from flight_delay.models.pipeline import make_pipeline

TRAIN_DATA_PATH = ROOT / "data" / "processed" / "monthly_sample.parquet"
TRAINED_MODEL_PATH = ROOT / "models" / "model.joblib"
TRAIN_CONFIG_PATH = ROOT / "configs" / "baseline.json"


def flight(**overrides):
    record = {
        "FlightDate": "2025-05-15",
        "Reporting_Airline": "AA",
        "Origin": "JFK",
        "Dest": "LAX",
        "CRSDepTime": "0800",
        "CRSArrTime": "1200",
        "CRSElapsedTime": 240,
        "Distance": 2475,
    }
    record.update(overrides)
    return record


class FakeModel:
    """Classifica pela distância; permite verificar a ordem do batch."""

    feature_names_in_ = np.array(["Origin", "Distance"])

    def predict(self, frame):
        def label(distance):
            if distance >= 2000:
                return "severe_delay"
            if distance >= 500:
                return "moderate_delay"
            return "on_time"

        return [label(d) for d in frame["Distance"]]


class RecordingModel(FakeModel):
    def predict(self, frame):
        self.frame = frame
        return ["on_time"] * len(frame)


class IntegerOutputModel(FakeModel):
    def predict(self, frame):
        return np.array([0, 1, 2][: len(frame)] + [0] * max(0, len(frame) - 3))


class FailingModel(FakeModel):
    def predict(self, frame):
        raise ValueError("internal detail")


class WrongLengthModel(FakeModel):
    def predict(self, frame):
        return ["on_time", "on_time"]


class InvalidLabelModel(FakeModel):
    def predict(self, frame):
        return ["setosa"] * len(frame)


class ClassifyApiTests(unittest.TestCase):
    def setUp(self):
        self.client = create_app(FakeModel()).test_client()

    def post(self, payload, client=None):
        return (client or self.client).post("/classify", json=payload)

    def test_batch_preserves_order_and_size(self):
        instances = [
            flight(Distance=2500),
            flight(Distance=100),
            flight(Distance=900),
            flight(Distance=3000),
        ]
        response = self.post({"instances": instances})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.get_json(),
            {"classifications": ["severe_delay", "on_time", "moderate_delay", "severe_delay"]},
        )

    def test_single_instance_returns_list_with_one_item(self):
        response = self.post({"instances": [flight(Distance=900)]})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json(), {"classifications": ["moderate_delay"]})

    def test_extended_model_accepts_base_and_extended_requests(self):
        import skops.io as sio

        schema = [
            {"name": "OriginState", "type": "categorical", "request_field": "ORIGIN_STATE_ABR"},
            {"name": "DistanceGroup", "type": "numeric", "request_field": "DISTANCE_GROUP"},
        ]
        complete = flight(ORIGIN_STATE_ABR="NY", DISTANCE_GROUP=4)
        base_only = flight(Distance=900)
        columns = [field["name"] for field in schema]
        historical = flight(OriginState="NY", DistanceGroup="4")
        training = pd.DataFrame([
            historical, {**historical, "Distance": 900}, {**historical, "Distance": 200},
        ])
        model = make_pipeline(
            {"name": "extended", "estimator": "LinearSVC", "feature_set": "extended_raw"},
            {"feature_schema": schema},
        ).fit(training[BASE_FEATURES + columns], ["severe_delay", "moderate_delay", "on_time"])
        model = sio.loads(sio.dumps(model), trusted=[
            "flight_delay.features.build.ExtendedRawFlightFeatures", "numpy.dtype",
        ])
        client = create_app(model).test_client()

        with mock.patch.object(model, "predict", wraps=model.predict) as predict:
            response = self.post({"instances": [base_only, complete]}, client)
            self.assertEqual(response.status_code, 200)
            inputs = predict.call_args.args[0]
            self.assertTrue(inputs.loc[0, columns].isna().all())
            self.assertEqual(inputs.loc[1, "OriginState"], "NY")
            self.assertEqual(inputs.loc[1, "DistanceGroup"], 4.0)

        individual = [self.post({"instances": [item]}, client) for item in (base_only, complete)]
        self.assertTrue(all(item.status_code == 200 for item in individual))
        self.assertEqual(
            response.get_json()["classifications"],
            [item.get_json()["classifications"][0] for item in individual],
        )

    def test_integer_model_output_is_mapped_to_categories(self):
        client = create_app(IntegerOutputModel()).test_client()
        response = self.post({"instances": [flight(), flight(), flight()]}, client)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.get_json()["classifications"],
            ["on_time", "moderate_delay", "severe_delay"],
        )

    def test_extra_and_null_fields_are_handled(self):
        model = RecordingModel()
        client = create_app(model).test_client()
        response = self.post(
            {
                "instances": [
                    flight(Origin="JFK", Distance=None, DEP_DELAY=55, CAMPO_NOVO=1),
                    flight(Origin="ATL", Distance=None),
                ]
            },
            client,
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(list(model.frame.columns), ["Origin", "Distance"])
        self.assertTrue(model.frame["Distance"].isna().all())
        self.assertEqual(len(response.get_json()["classifications"]), 2)

    def test_rejects_missing_fields_and_invalid_date(self):
        for record in ({"Origin": "JFK"}, flight(FlightDate="data-invalida")):
            with self.subTest(record=record):
                response = self.post({"instances": [record]})
                self.assertEqual(response.status_code, 400)
                self.assertIn("error", response.get_json())

    def test_real_pipeline_accepts_leaderboard_names_and_unknown_categories(self):
        training = pd.DataFrame([flight(), flight(Distance=800), flight(Distance=100)])
        model = make_pipeline({"name": "logistic_C1.0", "C": 1.0}, {})
        model.fit(training, ["on_time", "moderate_delay", "severe_delay"])
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        app = create_app(model)
        app.config["LEADERBOARD_DB_PATH"] = Path(directory.name) / "batches.sqlite3"
        client = app.test_client()
        leaderboard_record = {
            "FL_DATE": "2025-05-15",
            "OP_UNIQUE_CARRIER": "NEW",
            "ORIGIN": "UNKNOWN",
            "DEST": "LAX",
            "CRS_DEP_TIME": 800,
            "CRS_ARR_TIME": 1200,
            "CRS_ELAPSED_TIME": 240,
            "DISTANCE": 2475,
        }
        response = self.post(
            {"request_id": "test-1", "mode": "sandbox", "instances": [flight(), leaderboard_record]},
            client,
        )
        self.assertEqual(response.status_code, 200)
        canonical_response = self.post(
            {"instances": [flight(), flight(Origin="UNKNOWN", Reporting_Airline="NEW")]}, client
        )
        self.assertEqual(canonical_response.status_code, 200)
        self.assertEqual(response.get_json(), canonical_response.get_json())

    def test_rejects_invalid_payloads(self):
        invalid_payloads = [
            {},
            [],
            "texto",
            {"instances": []},
            {"instances": "x"},
            {"instances": [1, 2]},
            {"instances": [{}]},
            {"instances": [flight(), "nao-e-objeto"]},
            {"instances": [{"Origin": {"nested": 1}}]},
            {"instances": [{"Origin": ["JFK"]}]},
            {"features": [1, 2]},  # formato antigo
        ]
        for payload in invalid_payloads:
            with self.subTest(payload=payload):
                response = self.post(payload)
                self.assertEqual(response.status_code, 400)
                self.assertIn("error", response.get_json())

    def test_rejects_batch_above_maximum_size(self):
        client = create_app(FakeModel(), max_batch_size=2).test_client()
        response = self.post({"instances": [flight(), flight(), flight()]}, client)
        self.assertEqual(response.status_code, 400)
        self.assertIn("maximum batch size", response.get_json()["error"])

    def test_rejects_malformed_json(self):
        response = self.client.post("/classify", data="{", content_type="application/json")
        self.assertEqual(response.status_code, 400)
        self.assertIn("error", response.get_json())

    def test_old_routes_are_gone(self):
        for route in ("/predict", "/prediction-batch"):
            with self.subTest(route=route):
                response = self.client.post(route, json={"instances": [flight()]})
                self.assertEqual(response.status_code, 404)
                self.assertIn("error", response.get_json())

    def test_wrong_method_returns_json_error(self):
        response = self.client.get("/classify")
        self.assertEqual(response.status_code, 405)
        self.assertIn("error", response.get_json())

    def test_prediction_error_is_reported_without_internal_details(self):
        client = create_app(FailingModel()).test_client()
        response = self.post({"instances": [flight()]}, client)
        self.assertEqual(response.status_code, 500)
        self.assertEqual(response.get_json(), {"error": "Model prediction failed."})

    def test_wrong_number_of_predictions_is_reported(self):
        client = create_app(WrongLengthModel()).test_client()
        response = self.post({"instances": [flight()]}, client)
        self.assertEqual(response.status_code, 500)
        self.assertEqual(
            response.get_json(),
            {"error": "Model returned an invalid number of predictions."},
        )

    def test_invalid_category_is_never_returned(self):
        client = create_app(InvalidLabelModel()).test_client()
        response = self.post({"instances": [flight()]}, client)
        self.assertEqual(response.status_code, 500)
        self.assertEqual(response.get_json(), {"error": "Model returned an invalid category."})

    def test_response_has_request_id_header(self):
        response = self.post({"instances": [flight()]})
        self.assertTrue(response.headers.get("X-Request-ID"))


class LeaderboardLabelsTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.database = Path(directory.name) / "leaderboard" / "batches.sqlite3"
        self.client = self.make_client()
        self.payload = {
            "request_id": "batch-1",
            "mode": "sandbox",
            "labels": ["on_time", "moderate_delay"],
            "outcomes": [{"ARR_DELAY": -2, "CARRIER_DELAY": None}, {"ARR_DELAY": 21}],
        }

    def make_client(self):
        with mock.patch.dict(os.environ, {"LEADERBOARD_DB_PATH": str(self.database)}):
            return create_app(FakeModel()).test_client()

    def test_feedback_persists_across_restarts_and_separates_modes(self):
        instances = [flight(Distance=400), flight(Distance=900)]
        metadata = {"request_id": "batch-1", "mode": "sandbox"}
        response = self.client.post("/classify", json={**metadata, "instances": instances})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json(), {"classifications": ["on_time", "moderate_delay"]})

        client = self.make_client()
        for payload in (self.payload, self.payload, {**self.payload, "mode": "live"}):
            reply = client.post("/labels", json=payload)
            self.assertEqual(reply.status_code, 200)
            self.assertEqual(reply.get_json(), {"status": "received"})

        with closing(sqlite3.connect(self.database)) as db:
            rows = db.execute(
                "SELECT mode, request_id, instances, predictions, labels, outcomes "
                "FROM leaderboard_batches ORDER BY mode"
            ).fetchall()
        self.assertEqual(len(rows), 2)
        live, sandbox = rows
        self.assertEqual(live[:4], ("live", "batch-1", None, None))
        self.assertEqual(sandbox[:2], ("sandbox", "batch-1"))
        self.assertEqual(json.loads(sandbox[2]), instances)
        self.assertEqual(json.loads(sandbox[3]), ["on_time", "moderate_delay"])
        self.assertEqual(json.loads(sandbox[4]), self.payload["labels"])
        self.assertEqual(json.loads(sandbox[5]), self.payload["outcomes"])

    def test_rejects_invalid_feedback(self):
        for changes in (
            {"request_id": " "}, {"mode": "other"}, {"labels": ["unknown"]},
            {"outcomes": [{}, "invalid"]}, {"outcomes": []},
        ):
            with self.subTest(changes=changes):
                reply = self.client.post("/labels", json={**self.payload, **changes})
                self.assertEqual(reply.status_code, 400)
        self.assertFalse(self.database.exists())

    def test_classify_uses_only_received_outcomes_from_yesterday_and_same_mode(self):
        source = flight(FlightDate="2025-05-14")
        # Training starts with missing history. Production receives it via /labels.
        inputs = pd.DataFrame([source])
        features = PreviousDayRiskFeatures()
        features.fit(inputs, history=DailyDelayHistory([]), cutoff="2025-05-15")
        classifier = DummyClassifier().fit(features.transform(inputs), ["on_time"])

        def classify_by_history(context):
            severe = context["historical_severe_rate"].eq(1)
            support = context["historical_service_count"].eq(1)
            return np.where(severe & support, "severe_delay", "on_time")

        classifier.predict = mock.Mock(side_effect=classify_by_history)
        model = Pipeline([("features", features), ("classifier", classifier)])
        with mock.patch.dict(os.environ, {"LEADERBOARD_DB_PATH": str(self.database)}):
            client = create_app(model).test_client()

        feedback = {
            "mode": "sandbox", "request_id": "previous-day", "labels": ["severe_delay"],
            "outcomes": [{"ARR_DELAY": 60}],
        }
        query = {"mode": "sandbox", "request_id": "query", "instances": [flight()]}
        # Feedback can arrive before the flight batch, but neither counts alone.
        self.assertEqual(client.post("/labels", json=feedback).status_code, 200)
        self.assertEqual(client.post("/classify", json=query).json["classifications"], ["on_time"])
        yesterday = {
            "FL_DATE": source["FlightDate"], "OP_UNIQUE_CARRIER": "AA", "ORIGIN": "JFK",
            "DEST": "LAX", "CRS_DEP_TIME": 800, "CRS_ARR_TIME": 1200,
            "CRS_ELAPSED_TIME": 240, "DISTANCE": 2475,
        }
        batch = {"mode": "sandbox", "request_id": "previous-day", "instances": [yesterday]}
        self.assertEqual(client.post("/classify", json=batch).status_code, 200)
        self.assertEqual(client.post("/labels", json=feedback).status_code, 200)
        self.assertEqual(client.post("/classify", json=query).json["classifications"], ["severe_delay"])
        self.assertEqual(
            client.post("/classify", json={**query, "mode": "live"}).json["classifications"],
            ["on_time"],
        )
        self.assertEqual(
            client.post("/classify", json={"instances": [flight()]}).json["classifications"],
            ["on_time"],
        )
        mixed = {**query, "instances": [source, flight(), flight(FlightDate="2025-05-16")]}
        result = client.post("/classify", json=mixed)
        self.assertEqual(result.status_code, 200)
        self.assertEqual(result.json["classifications"], ["on_time", "severe_delay", "on_time"])

    def test_revisions_are_idempotent_and_respect_the_request_cutoff(self):
        key = ("sandbox", "timed-batch")
        store_batch(self.database, key, instances=[flight(FlightDate="2025-05-14")])
        with mock.patch("flight_delay.leaderboard.time.time_ns", side_effect=[110, 130]):
            store_batch(self.database, key, labels=["severe_delay"], outcomes=[{}], received_at_ns=100)
            store_batch(self.database, key, labels=["severe_delay"], outcomes=[{}], received_at_ns=105)
            store_batch(self.database, key, labels=["moderate_delay"], outcomes=[{}], received_at_ns=120)

        service = KEY_SEPARATOR.join(["AA", "JFK", "LAX"])
        for cutoff, expected in [(109, None), (120, [0.0, 1.0, 1]), (130, [1.0, 0.0, 1])]:
            history = LeaderboardDelayHistory(self.database, "sandbox", ["2025-05-15"], cutoff)
            snapshot = history.snapshot("2025-05-14", 100)
            self.assertEqual(snapshot["risk"][0].get(service), expected)


class UnknownCategoriesTests(unittest.TestCase):
    """Exercise the API with the model and prepared sample produced by train.py."""

    @classmethod
    def setUpClass(cls):
        if TRAINED_MODEL_PATH.is_file():
            model = joblib.load(TRAINED_MODEL_PATH)
        elif TRAIN_DATA_PATH.is_file():
            sample = pd.read_parquet(TRAIN_DATA_PATH)
            training = sample.loc[sample["FlightDate"].lt("2023-01-01")]
            if training.empty:
                raise unittest.SkipTest("Prepared training sample has no training rows.")
            config = json.loads(TRAIN_CONFIG_PATH.read_text(encoding="utf-8"))
            model = make_pipeline(config["variants"][0], config)
            model.fit(training[BASE_FEATURES], training["target"].astype(str))
        else:
            raise unittest.SkipTest(
                "Run train.py to create the trained model or prepared training sample."
            )
        cls.client = create_app(model).test_client()

    def test_unseen_airline_and_airports_do_not_fail(self):
        response = self.client.post(
            "/classify",
            json={
                "instances": [
                    flight(),
                    flight(Reporting_Airline="ZZ", Origin="XXX", Dest="???"),
                ]
            },
        )
        self.assertEqual(response.status_code, 200)
        classifications = response.get_json()["classifications"]
        self.assertEqual(len(classifications), 2)
        self.assertTrue(set(classifications) <= {"on_time", "moderate_delay", "severe_delay"})

    def test_missing_required_fields_are_rejected(self):
        response = self.client.post("/classify", json={"instances": [{"Origin": "JFK"}]})
        self.assertEqual(response.status_code, 400)


class ModelAvailabilityTests(unittest.TestCase):
    def test_health_reports_model_version(self):
        with mock.patch.dict(os.environ, {"MODEL_VERSION": "v7"}):
            client = create_app(FakeModel()).test_client()
        response = client.get("/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json(), {"status": "ok", "model_version": "v7"})

    def test_app_starts_without_model_and_reports_503(self):
        with mock.patch.dict(os.environ, {"MODEL_PATH": "missing-model-for-test.pkl"}):
            client = create_app().test_client()
        health = client.get("/health")
        self.assertEqual(health.status_code, 503)
        self.assertEqual(health.get_json(), {"status": "model_not_loaded"})
        response = client.post("/classify", json={"instances": [flight()]})
        self.assertEqual(response.status_code, 503)
        self.assertIn("error", response.get_json())

    def test_missing_model_file_fails_with_a_clear_error(self):
        with self.assertRaisesRegex(RuntimeError, "Unable to load model"):
            load_model(Path("missing-model-for-test.pkl"))


if __name__ == "__main__":
    unittest.main()
