"""XGBoost multiclass estimator with the API's string labels."""

import sys

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.utils.validation import check_is_fitted


XGBOOST_PACKAGE = "xgboost-cpu" if sys.platform in ("linux", "win32") else "xgboost"


class FlightXGBClassifier(ClassifierMixin, BaseEstimator):
    def __init__(self, feature_types, n_estimators=300, max_depth=6, learning_rate=0.05,
                 class_weight=None, n_jobs=2, random_state=42):
        self.feature_types = feature_types
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.class_weight = class_weight
        self.n_jobs = n_jobs
        self.random_state = random_state

    def fit(self, X, y):
        from xgboost import XGBClassifier

        labels = np.asarray(y)
        classes, targets = np.unique(labels, return_inverse=True)
        if len(classes) != 3:
            raise ValueError("FlightXGBClassifier requires all three delay classes")
        weights = None
        if self.class_weight is not None:
            weights = compute_sample_weight(self.class_weight, labels)
        model = XGBClassifier(
            n_estimators=self.n_estimators, max_depth=self.max_depth,
            learning_rate=self.learning_rate, n_jobs=self.n_jobs, random_state=self.random_state,
            tree_method="hist", objective="multi:softprob", enable_categorical=True,
            feature_types=list(self.feature_types),
        )
        model.fit(X, targets, sample_weight=weights)
        self.booster_bytes_ = bytes(model.get_booster().save_raw())
        self.classes_ = classes
        return self

    def predict_proba(self, X):
        from xgboost import Booster

        check_is_fitted(self, "booster_bytes_")
        booster = Booster(model_file=bytearray(self.booster_bytes_), params={"nthread": self.n_jobs})
        return booster.inplace_predict(X)

    def predict(self, X):
        probabilities = self.predict_proba(X)
        return self.classes_[probabilities.argmax(axis=1)]
