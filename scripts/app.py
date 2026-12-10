import logging
import os
import pickle
import sqlite3
import time
import uuid
from pathlib import Path

import joblib
import numpy as np
from flask import Flask, g, jsonify, request
from werkzeug.exceptions import HTTPException
from flight_delay.leaderboard import LeaderboardDelayHistory, batch_key, store_batch
from flight_delay.models.inference import predict_instances, prepare_instances, previous_day_transformer
from flight_delay.monitoring import quality, store as monitoring


LOGGER = logging.getLogger(__name__)
DEFAULT_MODEL_PATH = Path(__file__).resolve().parent / "data" / "model.pkl"
DEFAULT_LEADERBOARD_DB_PATH = (
    Path(__file__).resolve().parents[1] / "data" / "leaderboard" / "batches.sqlite3"
)
DEFAULT_MAX_BATCH_SIZE = 10000

# Se o modelo devolver inteiros (0/1/2) em vez de texto, este é o mapeamento.
# Tem de coincidir com o usado no treino.
LABEL_BY_INDEX = {0: "on_time", 1: "moderate_delay", 2: "severe_delay"}
VALID_LABELS = frozenset(LABEL_BY_INDEX.values())


def _configure_logging():
    # Sob Gunicorn o logger raiz não tem handlers: sem isto, os INFO não aparecem.
    if not logging.getLogger().handlers:
        logging.basicConfig(
            level=os.environ.get("LOG_LEVEL", "INFO"),
            format="%(asctime)s %(levelname)s %(name)s %(message)s",
        )


def load_model(model_path=None):
    model_alias = os.environ.get("MODEL_ALIAS")
    registry_version = os.environ.get("MLFLOW_MODEL_VERSION")

    if model_path is None and (model_alias or registry_version):
        model_name = os.environ.get("MLFLOW_MODEL_NAME")
        if not model_name:
            raise RuntimeError("MLFLOW_MODEL_NAME is required to load a registered model.")

        reference = f"/{registry_version}" if registry_version else f"@{model_alias}"
        source = f"models:/{model_name}{reference}"
        try:
            import mlflow.sklearn

            model = mlflow.sklearn.load_model(source)
        except Exception as exc:
            LOGGER.exception("Unable to load model from %s", source)
            raise RuntimeError(f"Unable to load model from {source}") from exc
    else:
        source = Path(
            model_path
            if model_path is not None
            else os.environ.get("MODEL_PATH", DEFAULT_MODEL_PATH)
        )
        try:
            model = joblib.load(source)
        except (OSError, EOFError, ValueError, ImportError, pickle.UnpicklingError) as exc:
            LOGGER.exception("Unable to load model from %s", source)
            raise RuntimeError(f"Unable to load model from {source}") from exc

    if not callable(getattr(model, "predict", None)):
        raise RuntimeError(f"Model loaded from {source} does not provide predict().")

    return model


def _normalize_value(value):
    """None e floats não finitos passam a NaN (valor em falta, imputado no Pipeline)."""
    if value is None:
        return float("nan")
    if isinstance(value, float) and not np.isfinite(value):
        return float("nan")
    return value


def _parse_instances(payload, max_batch_size):
    if not isinstance(payload, dict) or "instances" not in payload:
        return None, "JSON body must be an object containing an 'instances' array."

    instances = payload["instances"]
    if not isinstance(instances, list) or not instances:
        return None, "'instances' must be a non-empty array."
    if len(instances) > max_batch_size:
        return None, f"'instances' exceeds the maximum batch size of {max_batch_size}."

    cleaned = []
    for index, record in enumerate(instances):
        if not isinstance(record, dict) or not record:
            return None, f"instances[{index}] must be a non-empty object."
        row = {}
        for name, value in record.items():
            if isinstance(value, (dict, list)):
                return None, f"instances[{index}].{name} must be a scalar value."
            row[name] = _normalize_value(value)
        cleaned.append(row)
    return cleaned, None


def _build_frame(frame, model):
    expected = getattr(model, "feature_names_in_", None)
    if expected is not None:
        # Colunas em falta -> NaN; colunas extra (ex.: DEP_DELAY) -> ignoradas.
        frame = frame.reindex(columns=list(expected))
    # Coluna totalmente em falta fica float64; passa a object para que imputers e
    # encoders categóricos (strings) não falhem. Os numéricos convertem-se de volta.
    for column in frame.columns[frame.isna().all()]:
        frame[column] = frame[column].astype(object)
    return frame


def _json_value(value):
    if isinstance(value, np.generic):
        return value.item()
    return value


def _to_label(value):
    value = _json_value(value)
    if isinstance(value, str) and value in VALID_LABELS:
        return value
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if value in LABEL_BY_INDEX:
            return LABEL_BY_INDEX[value]
    raise ValueError(f"unsupported model output: {value!r}")


def create_app(model=None, max_batch_size=None):
    _configure_logging()
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 32 * 1024 * 1024
    app.config["MAX_BATCH_SIZE"] = int(
        max_batch_size or os.environ.get("MAX_BATCH_SIZE", DEFAULT_MAX_BATCH_SIZE)
    )
    app.config["MODEL_VERSION"] = os.environ.get("MODEL_VERSION", "unknown")
    app.config["LEADERBOARD_DB_PATH"] = os.environ.get(
        "LEADERBOARD_DB_PATH", DEFAULT_LEADERBOARD_DB_PATH
    )

    if model is None:
        try:
            model = load_model()
        except RuntimeError:
            # A API arranca na mesma: /health e /classify devolvem 503.
            LOGGER.error("Starting without a model; /health and /classify return 503.")
            model = None
    app.config["MODEL"] = model
    app.config["MONITORING_ENABLED"] = (
        os.environ.get("MONITORING_ENABLED", "false").lower() == "true"
    )
    app.config["MONITORING_DB_PATH"] = os.environ.get(
        "MONITORING_DB_PATH", "/app/data/monitoring/metrics.sqlite3"
    )
    app.config["MONITORING_WRITE_OK"] = True
    app.config["REFERENCE_PROFILE_PATH"] = os.environ.get(
        "REFERENCE_PROFILE_PATH", "/app/data/monitoring/reference.json"
    )

    @app.before_request
    def _start_timer():
        g.start = time.perf_counter()
        g.received_at_ns = time.time_ns()
        g.request_id = uuid.uuid4().hex[:8]

    @app.after_request
    def _log_request(response):
        elapsed_ms = (time.perf_counter() - getattr(g, "start", time.perf_counter())) * 1000
        level = logging.DEBUG if request.path == "/health" else logging.INFO
        LOGGER.log(
            level,
            "rid=%s %s %s status=%d instances=%s ms=%.1f",
            getattr(g, "request_id", "-"),
            request.method,
            request.path,
            response.status_code,
            getattr(g, "n_instances", "-"),
            elapsed_ms,
        )
        response.headers["X-Request-ID"] = getattr(g, "request_id", "-")
        if app.config["MONITORING_ENABLED"]:
            try:
                monitoring.record_http(
                    app.config["MONITORING_DB_PATH"],
                    request.url_rule.rule if request.url_rule else "other",
                    response.status_code,
                    elapsed_ms / 1000,
                )
                app.config["MONITORING_WRITE_OK"] = True
            except (OSError, sqlite3.Error):
                app.config["MONITORING_WRITE_OK"] = False
                LOGGER.exception("Unable to persist HTTP monitoring")
        return response

    @app.errorhandler(Exception)
    def _handle_error(exc):
        if isinstance(exc, HTTPException):  # 404, 405, 413, ...
            return jsonify({"error": exc.description}), exc.code
        LOGGER.exception("Unhandled error")
        return jsonify({"error": "Internal server error."}), 500

    @app.get("/health")
    def health():
        if app.config["MODEL"] is None:
            return jsonify({"status": "model_not_loaded"}), 503
        status = {"status": "ok", "model_version": app.config["MODEL_VERSION"]}
        if app.config["MONITORING_ENABLED"]:
            status["monitoring_write_ok"] = app.config["MONITORING_WRITE_OK"]
        return jsonify(status)

    @app.post("/classify")
    def classify():
        current_model = app.config["MODEL"]
        if current_model is None:
            return jsonify({"error": "Model is not available."}), 503

        payload = request.get_json(silent=True, force=True)
        instances, error = _parse_instances(payload, app.config["MAX_BATCH_SIZE"])
        if error:
            return jsonify({"error": error}), 400
        g.n_instances = len(instances)

        try:
            frame = prepare_instances(instances, current_model)
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        canonical_frame = frame
        key = batch_key(payload)
        history = None
        if key is not None and previous_day_transformer(current_model) is not None:
            try:
                history = LeaderboardDelayHistory(
                    app.config["LEADERBOARD_DB_PATH"], key[0],
                    canonical_frame["FlightDate"].unique(), g.received_at_ns,
                )
            except (OSError, sqlite3.Error):
                LOGGER.exception("Unable to read previous-day outcomes; predicting without history")

        try:
            frame = _build_frame(frame, current_model)
            raw = np.asarray(predict_instances(current_model, frame, history))
        except Exception:
            LOGGER.exception("Model prediction failed (n=%d)", len(instances))
            return jsonify({"error": "Model prediction failed."}), 500

        if raw.ndim != 1 or len(raw) != len(instances):
            LOGGER.error(
                "Model returned an invalid prediction shape %s for %d instances",
                raw.shape,
                len(instances),
            )
            return jsonify({"error": "Model returned an invalid number of predictions."}), 500

        try:
            classifications = [_to_label(value) for value in raw]
        except ValueError:
            LOGGER.error(
                "Model returned labels outside the valid categories: %s",
                sorted({str(value) for value in raw})[:5],
            )
            return jsonify({"error": "Model returned an invalid category."}), 500

        if key is not None:
            try:
                store_batch(
                    app.config["LEADERBOARD_DB_PATH"],
                    key,
                    instances=payload["instances"],
                    predictions=classifications,
                )
            except (OSError, sqlite3.Error):
                LOGGER.exception("Unable to store leaderboard predictions")

        if app.config["MONITORING_ENABLED"]:
            try:
                reference = quality.load_reference(app.config["REFERENCE_PROFILE_PATH"])
                if reference is not None:
                    quality.record_batch(
                        app.config["MONITORING_DB_PATH"],
                        key[0] if key is not None else "unkeyed",
                        canonical_frame,
                        classifications,
                        reference,
                    )
                    app.config["MONITORING_WRITE_OK"] = True
            except (OSError, sqlite3.Error):
                app.config["MONITORING_WRITE_OK"] = False
                LOGGER.exception("Unable to persist prediction quality monitoring")
            except Exception:
                LOGGER.exception("Prediction quality monitoring failed")

        return jsonify({"classifications": classifications})

    @app.post("/labels")
    def receive_labels():
        payload = request.get_json(silent=True)
        key = batch_key(payload)
        if key is None:
            return jsonify({"error": "Expected a request_id and mode (sandbox or live)."}), 400

        labels = payload.get("labels")
        outcomes = payload.get("outcomes")
        if not isinstance(labels, list) or any(
            not isinstance(label, str) or label not in VALID_LABELS for label in labels
        ):
            return jsonify({"error": "Expected a list of valid flight delay labels."}), 400
        if (
            not isinstance(outcomes, list)
            or len(outcomes) != len(labels)
            or any(not isinstance(outcome, dict) for outcome in outcomes)
        ):
            return jsonify({"error": "Expected one outcome object per label."}), 400

        try:
            store_batch(
                app.config["LEADERBOARD_DB_PATH"], key, labels=labels, outcomes=outcomes,
                received_at_ns=g.received_at_ns,
            )
        except (OSError, sqlite3.Error):
            LOGGER.exception("Unable to store leaderboard labels")

        if app.config["MONITORING_ENABLED"]:
            try:
                reference = quality.load_reference(app.config["REFERENCE_PROFILE_PATH"])
                if reference is not None:
                    quality.process_labels(
                        app.config["MONITORING_DB_PATH"],
                        app.config["LEADERBOARD_DB_PATH"],
                        key[0],
                        key[1],
                        labels,
                        reference,
                    )
                    app.config["MONITORING_WRITE_OK"] = True
            except (OSError, sqlite3.Error):
                app.config["MONITORING_WRITE_OK"] = False
                LOGGER.exception("Unable to persist label quality monitoring")
            except Exception:
                LOGGER.exception("Label quality monitoring failed")
        return jsonify({"status": "received"})

    return app


app = create_app()


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", "8000")))
