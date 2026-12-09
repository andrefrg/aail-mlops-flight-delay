"""Batch contract for the teammate implementing /classify."""

import pandas as pd

from flight_delay.data.audit import BASE_FEATURES
from flight_delay.features.build import LEADERBOARD_INPUT_NAMES, FlightFeatures, serving_frame
from flight_delay.models.pipeline import CLASSES


def prepare_instances(instances, model=None):
    """Validate flight records using the same rules as the model."""
    for index, record in enumerate(instances):
        if not isinstance(record, dict):
            raise ValueError("Each instance must be a flight record object")
        available = set(record)
        available.update(
            field for field, leaderboard_name in LEADERBOARD_INPUT_NAMES.items()
            if leaderboard_name in record
        )
        missing = sorted(set(BASE_FEATURES) - available)
        if missing:
            raise ValueError(f"Instance {index} is missing required fields: {missing}")
    records = pd.DataFrame(instances, dtype=object)
    frame = serving_frame(records)
    FlightFeatures().transform(frame)
    transformer = getattr(model, "named_steps", {}).get("features")
    additional = list(getattr(transformer, "additional_features", ()))
    if additional:
        # Keep provided raw values and let the fitted transformer handle missing categories.
        frame[additional] = records.reindex(columns=additional).astype("string")
    return frame


def classify_payload(model, payload):
    if not isinstance(payload, dict) or not isinstance(payload.get("instances"), list):
        raise ValueError("Expected a JSON object with an instances array")
    instances = payload["instances"]
    if not instances:
        return {"classifications": []}
    frame = prepare_instances(instances, model)
    predictions = model.predict(frame).tolist()
    if any(prediction not in CLASSES for prediction in predictions):
        raise ValueError("Model returned an unsupported prediction category")
    return {"classifications": predictions}
