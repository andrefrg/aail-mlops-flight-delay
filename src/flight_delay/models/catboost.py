"""Keep the native CatBoost model in a portable sklearn pipeline."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_is_fitted

from flight_delay.models.thresholds import tune_macro_f1_multipliers


class CatBoostClassifier(ClassifierMixin, BaseEstimator):
    def __init__(
        self,
        cat_features,
        iterations=250,
        depth=6,
        learning_rate=0.1,
        auto_class_weights=None,
        thread_count=2,
        random_seed=42,
        early_stopping_rounds=None,
        tune_thresholds=False,
        validation_fraction=0.15,
        validation_gap_days=7,
    ):
        self.cat_features = cat_features
        self.iterations = iterations
        self.depth = depth
        self.learning_rate = learning_rate
        self.auto_class_weights = auto_class_weights
        self.thread_count = thread_count
        self.random_seed = random_seed
        self.early_stopping_rounds = early_stopping_rounds
        self.tune_thresholds = tune_thresholds
        self.validation_fraction = validation_fraction
        self.validation_gap_days = validation_gap_days

    def fit(self, X, y, *, validation_data=None):
        from catboost import CatBoostClassifier as NativeCatBoost

        params = {
            "cat_features": self.cat_features,
            "iterations": self.iterations,
            "depth": self.depth,
            "learning_rate": self.learning_rate,
            "auto_class_weights": self.auto_class_weights,
            "thread_count": self.thread_count,
            "random_seed": self.random_seed,
            "loss_function": "MultiClass",
            "verbose": False,
            "allow_writing_files": False,
        }
        if validation_data is not None and self.early_stopping_rounds:
            params["early_stopping_rounds"] = self.early_stopping_rounds
        model = NativeCatBoost(**params)
        if validation_data is not None:
            model.fit(
                X,
                y,
                eval_set=validation_data,
                use_best_model=bool(self.early_stopping_rounds),
            )
            best = model.get_best_iteration()
            self.n_iter_ = int(best + 1 if best is not None else model.tree_count_)
        else:
            model.fit(X, y)
            self.n_iter_ = int(model.tree_count_)

        self.classes_ = np.asarray(model.classes_)
        if self.tune_thresholds and validation_data is not None:
            probs = model.predict_proba(validation_data[0], thread_count=self.thread_count)
            self.class_multipliers_, self.best_validation_macro_f1_ = tune_macro_f1_multipliers(
                probs, validation_data[1], self.classes_
            )
        else:
            self.class_multipliers_ = None

        with TemporaryDirectory() as directory:
            path = Path(directory) / "model.cbm"
            model.save_model(str(path))
            self.model_bytes_ = np.frombuffer(path.read_bytes(), dtype=np.uint8).copy()
        return self

    def _load_native(self):
        from catboost import CatBoostClassifier as NativeCatBoost

        check_is_fitted(self, "model_bytes_")
        return NativeCatBoost().load_model(blob=self.model_bytes_.tobytes())

    def predict_proba(self, X):
        model = self._load_native()
        return np.asarray(model.predict_proba(X, thread_count=self.thread_count), dtype=np.float64)

    def predict(self, X):
        multipliers = getattr(self, "class_multipliers_", None)
        if multipliers is not None:
            probs = self.predict_proba(X)
            return np.asarray(self.classes_[(probs * multipliers).argmax(axis=1)])
        model = self._load_native()
        return np.asarray(model.predict(X, thread_count=self.thread_count)).ravel()
