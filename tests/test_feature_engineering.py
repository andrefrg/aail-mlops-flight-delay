"""Train and serve parity for the baseline flight inputs."""

from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tests")]
from flight_delay.data.audit import BASE_FEATURES
from flight_delay.models.inference import classify_payload
from flight_delay.models.pipeline import make_pipeline
from test_baseline import fixture


class FlightFeaturesTests(unittest.TestCase):
    def test_baseline_model_serving_serialization_and_unknowns(self):
        import skops.io as sio
        from scripts.app import create_app

        frame = fixture()
        for estimator in ["LinearSVC", "ExtraTreesClassifier", "RandomForestClassifier"]:
            with self.subTest(estimator=estimator):
                variant = {
                    "name": "baseline",
                    "estimator": estimator,
                    "C": 0.1,
                    "n_estimators": 3,
                    "n_jobs": 1,
                    "min_samples_leaf": 1,
                }
                model = make_pipeline(variant, {"seed": 42}).fit(frame[BASE_FEATURES], frame.target)
                future = frame[BASE_FEATURES].iloc[:2].copy()
                future["Origin"] = "NEW"
                future["FlightDate"] = "2025-05-15"
                payload = {"instances": future.to_dict("records")}
                expected = classify_payload(model, payload)
                trusted = ["flight_delay.features.build.FlightFeatures", "numpy.dtype"]
                if estimator != "LinearSVC":
                    trusted.append("sklearn.tree._tree.Tree")
                restored = sio.loads(sio.dumps(model), trusted=trusted)
                self.assertEqual(classify_payload(restored, payload), expected)
                self.assertEqual(
                    classify_payload(restored, {"instances": payload["instances"][:1]})[
                        "classifications"
                    ],
                    expected["classifications"][:1],
                )
                response = create_app(model=restored).test_client().post("/classify", json=payload)
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.get_json(), expected)
                alias_payload = {
                    "instances": [
                        {
                            **{k: v for k, v in row.items() if k != "FlightDate"},
                            "FL_DATE": row["FlightDate"],
                        }
                        for row in payload["instances"]
                    ]
                }
                self.assertEqual(classify_payload(restored, alias_payload), expected)

    def test_missing_numeric_inputs_are_imputable(self):
        frame = fixture()
        model = make_pipeline({"name": "baseline", "estimator": "LinearSVC"}, {})
        model.fit(frame[BASE_FEATURES], frame.target)
        query = frame[BASE_FEATURES].iloc[:1].copy()
        query["Distance"] = ""
        query["CRSElapsedTime"] = "0"
        query["CRSDepTime"] = ""
        query["CRSArrTime"] = ""
        self.assertEqual(len(model.predict(query)), 1)


if __name__ == "__main__":
    unittest.main()
