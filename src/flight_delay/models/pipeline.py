"""Configured classifiers sharing the same train-only flight preprocessing."""

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    ExtraTreesClassifier,
    RandomForestClassifier,
    HistGradientBoostingClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, OrdinalEncoder
from sklearn.svm import LinearSVC
from lightgbm import LGBMClassifier

from flight_delay.features.build import (
    ExtendedRawFlightFeatures,
    FlightFeatures,
    LEGACY_RAW_ALIASES,
    SCHEDULE_NUMERIC_COLUMNS,
    ScheduleFlightFeatures,
    categorical_columns,
    legacy_feature_schema,
    numeric_columns,
)
from flight_delay.features.history import (
    HistoricalFlightFeatures, PRESSURE_COLUMNS, PreviousDayRiskFeatures, RISK_COLUMNS,
)
from flight_delay.models.catboost import CatBoostClassifier
from flight_delay.models.lgbm import TunedLGBMClassifier
from flight_delay.models.mlp import (
    RegularizedTorchMLPClassifier,
    TorchAutoencoderClassifier,
    TorchMLPClassifier,
)
from flight_delay.models.ordinal import OrdinalLGBMClassifier
from flight_delay.models.xgboost import FlightXGBClassifier

CLASSES = ["on_time", "moderate_delay", "severe_delay"]
HISTORY_FEATURE_SETS = ("schedule_pressure", "historical_risk", "historical_context")


def make_pipeline(variant, config):
    feature_set = variant.get("feature_set", "baseline")
    if feature_set not in (
        "baseline",
        "schedule_enriched",
        "extended_raw",
        *HISTORY_FEATURE_SETS,
    ):
        raise ValueError(f"Unsupported feature set: {feature_set}")
    if variant["name"] == "majority":
        return Pipeline(
            [
                ("features", FlightFeatures()),
                ("classifier", DummyClassifier(strategy="most_frequent")),
            ]
        )
    estimator = variant.get("estimator", "LogisticRegression")
    categories = categorical_columns()
    numerics = numeric_columns()
    historical_numerics = []
    features = FlightFeatures()
    if feature_set == "schedule_enriched":
        features = ScheduleFlightFeatures()
        numerics += list(SCHEDULE_NUMERIC_COLUMNS)
    if feature_set in HISTORY_FEATURE_SETS:
        pressure = feature_set != "historical_risk"
        risk = feature_set != "schedule_pressure"
        history_options = dict(config["history"])
        risk_window = history_options.pop("risk_window", "monthly")
        if risk_window == "previous_day" and feature_set == "historical_risk":
            features = PreviousDayRiskFeatures(**history_options)
        elif risk_window == "monthly":
            features = HistoricalFlightFeatures(pressure=pressure, risk=risk, **history_options)
        else:
            raise ValueError(f"Unsupported risk window {risk_window!r} for {feature_set}")
        historical_numerics = list(PRESSURE_COLUMNS if pressure else ()) + list(
            RISK_COLUMNS if risk else ()
        )
    if feature_set == "extended_raw":
        schema = config.get("feature_schema")
        if schema is None:
            schema = legacy_feature_schema(config.get("additional_features", LEGACY_RAW_ALIASES))
        features = ExtendedRawFlightFeatures(feature_schema=schema)
        categories += [field["name"] for field in schema if field["type"] == "categorical"]
        numerics += [field["name"] for field in schema if field["type"] == "numeric"]
    if estimator == "CatBoostClassifier":
        model = CatBoostClassifier(
            cat_features=categories,
            iterations=variant.get("iterations", 250),
            depth=variant.get("depth", 6),
            learning_rate=variant.get("learning_rate", 0.1),
            auto_class_weights=variant.get("auto_class_weights"),
            thread_count=variant.get("thread_count", 2),
            random_seed=config.get("seed", 42),
            early_stopping_rounds=variant.get("early_stopping_rounds"),
            tune_thresholds=variant.get("tune_thresholds", False),
            validation_fraction=variant.get("validation_fraction", 0.15),
            validation_gap_days=variant.get("validation_gap_days", config.get("gap_days", 7)),
        )
        return Pipeline([("features", features), ("classifier", model)])
    if estimator in (
        "TorchMLPClassifier",
        "TorchAutoencoderClassifier",
        "RegularizedTorchMLPClassifier",
    ):
        model_class = TorchMLPClassifier
        options = {}
        if estimator == "RegularizedTorchMLPClassifier":
            model_class = RegularizedTorchMLPClassifier
            options = {
                key: variant.get(key, default)
                for key, default in {
                    "dropout": 0.25,
                    "weight_decay": 0.0001,
                    "patience": 8,
                    "min_delta": 0.001,
                    "validation_fraction": 0.15,
                    "validation_gap_days": config.get("gap_days", 7),
                }.items()
            }
        if estimator == "TorchAutoencoderClassifier":
            model_class = TorchAutoencoderClassifier
            options = {
                "pretrain_epochs": variant.get("pretrain_epochs", 5),
                "numeric_features": len(numerics) + len(historical_numerics),
            }
        model = model_class(
            hidden_sizes=tuple(variant.get("hidden_sizes", [64, 32])),
            epochs=variant.get("epochs", 10),
            batch_size=variant.get("batch_size", 1024),
            learning_rate=variant.get("learning_rate", 0.001),
            class_weight=variant.get("class_weight"),
            random_state=variant.get("random_state", config.get("seed", 42)),
            **options,
        )
    elif estimator == "LogisticRegression":
        C = float(variant["C"])
        if C not in [0.1, 1.0, 10.0]:
            raise ValueError("Use the classroom C grid: [0.1, 1.0, 10.0]")
        if variant.get("class_weight") not in [None, "balanced"]:
            raise ValueError("Unsupported logistic class_weight")
        parameters = {"max_iter": 200, "C": C}
        if variant.get("class_weight") is not None:
            parameters["class_weight"] = variant["class_weight"]
        model = LogisticRegression(**parameters)
    elif estimator in ["RandomForestClassifier", "ExtraTreesClassifier"]:
        forest_class = (
            RandomForestClassifier
            if estimator == "RandomForestClassifier"
            else ExtraTreesClassifier
        )
        model = forest_class(
            n_estimators=variant.get("n_estimators", 60),
            max_depth=variant.get("max_depth", 16),
            min_samples_leaf=variant.get("min_samples_leaf", 30),
            class_weight=variant.get("class_weight", "balanced_subsample"),
            n_jobs=variant.get("n_jobs", 2),
            random_state=config.get("seed", 42),
        )
    elif estimator == "LinearSVC":
        model = LinearSVC(
            C=variant.get("C", 0.1),
            class_weight=variant.get("class_weight", "balanced"),
            dual="auto",
            max_iter=variant.get("max_iter", 5000),
            random_state=config.get("seed", 42),
        )
    elif estimator == "HistGradientBoostingClassifier":
        categorical_mask = [True] * len(categories) + [False] * (
            len(numerics) + len(historical_numerics)
        )
        model = HistGradientBoostingClassifier(
            max_iter=variant.get("max_iter", 200),
            max_depth=variant.get("max_depth", 8),
            learning_rate=variant.get("learning_rate", 0.1),
            class_weight=variant.get("class_weight"),
            categorical_features=categorical_mask,
            early_stopping=False,
            random_state=config.get("seed", 42),
        )
    elif estimator in ("LGBMClassifier", "OrdinalLGBMClassifier"):
        model_class = OrdinalLGBMClassifier if estimator == "OrdinalLGBMClassifier" else LGBMClassifier
        model = model_class(
            n_estimators=variant.get("n_estimators", 300),
            num_leaves=variant.get("num_leaves", 31),
            learning_rate=variant.get("learning_rate", 0.05),
            class_weight=variant.get("class_weight"),
            n_jobs=variant.get("n_jobs", 2),
            random_state=config.get("seed", 42),
            verbose=-1,
        )
    elif estimator == "TunedLGBMClassifier":
        model = TunedLGBMClassifier(
            n_estimators=variant.get("n_estimators", 500),
            num_leaves=variant.get("num_leaves", 63),
            learning_rate=variant.get("learning_rate", 0.05),
            min_child_samples=variant.get("min_child_samples", 50),
            subsample=variant.get("subsample", 0.8),
            colsample_bytree=variant.get("colsample_bytree", 0.8),
            class_weight=variant.get("class_weight"),
            categorical_feature=list(range(len(categories))),
            early_stopping_rounds=variant.get("early_stopping_rounds"),
            tune_thresholds=variant.get("tune_thresholds", False),
            validation_fraction=variant.get("validation_fraction", 0.15),
            validation_gap_days=variant.get("validation_gap_days", config.get("gap_days", 7)),
            n_jobs=variant.get("n_jobs", 2),
            random_state=config.get("seed", 42),
            verbose=-1,
        )
    elif estimator == "FlightXGBClassifier":
        model = FlightXGBClassifier(
            feature_types=("c",) * len(categories) + ("q",) * (
                len(numerics) + len(historical_numerics)
            ),
            n_estimators=variant.get("n_estimators", 300),
            max_depth=variant.get("max_depth", 6),
            learning_rate=variant.get("learning_rate", 0.05),
            class_weight=variant.get("class_weight"),
            n_jobs=variant.get("n_jobs", 2),
            random_state=config.get("seed", 42),
        )
    elif estimator == "ExplainableBoostingClassifier":
        from interpret.glassbox import ExplainableBoostingClassifier

        model = ExplainableBoostingClassifier(
            feature_types=["nominal"] * len(categories) + ["continuous"] * (
                len(numerics) + len(historical_numerics)
            ),
            max_rounds=variant.get("max_rounds", 500),
            learning_rate=variant.get("learning_rate", 0.04),
            interactions=0,
            validation_size=0,
            outer_bags=1,
            n_jobs=variant.get("n_jobs", 2),
            random_state=config.get("seed", 42),
        )
    else:
        raise ValueError(f"Unsupported estimator: {estimator}")
    if estimator == "ExplainableBoostingClassifier":
        encoding = ColumnTransformer(
            [("categorical", "passthrough", categories),
             ("numeric", "passthrough", numerics + historical_numerics)],
            verbose_feature_names_out=False,
        ).set_output(transform="pandas")
    elif estimator in ("HistGradientBoostingClassifier", "TunedLGBMClassifier", "FlightXGBClassifier"):
        encoder_kwargs = {
            "handle_unknown": "use_encoded_value",
            "unknown_value": np.nan,  # valores nunca vistos tratados como em falta
            "encoded_missing_value": np.nan,
            "dtype": np.float64,
        }
        if estimator == "HistGradientBoostingClassifier":
            encoder_kwargs["max_categories"] = 254  # HistGB aceita no máximo 255 categorias
        encoding = ColumnTransformer(
            [
                ("categorical", OrdinalEncoder(**encoder_kwargs), categories),
                ("numeric", "passthrough", numerics + historical_numerics),
            ],
            remainder="drop",
        )
    else:
        transforms = [
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore", sparse_output=True, dtype=np.float64),
                categories,
            ),
            (
                "numeric",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
                        ("scale", StandardScaler()),
                    ]
                ),
                numerics,
            ),
        ]
        if historical_numerics:
            transforms.append((
                "history",
                SimpleImputer(strategy="constant", fill_value=-1, keep_empty_features=True),
                historical_numerics,
            ))
        encoding = ColumnTransformer(transforms, sparse_threshold=1.0, remainder="drop")
    return Pipeline(
        [
            ("features", features),
            ("encode", encoding),
            ("classifier", model),
        ]
    )
