"""Cumulative binary LightGBM models for the two delay boundaries."""

import numpy as np
from lightgbm import LGBMClassifier
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.utils.validation import check_is_fitted


class OrdinalLGBMClassifier(ClassifierMixin, BaseEstimator):
    def __init__(self, n_estimators=300, num_leaves=31, learning_rate=0.05,
                 class_weight=None, n_jobs=2, random_state=42, verbose=-1):
        self.n_estimators = n_estimators
        self.num_leaves = num_leaves
        self.learning_rate = learning_rate
        self.class_weight = class_weight
        self.n_jobs = n_jobs
        self.random_state = random_state
        self.verbose = verbose

    def fit(self, X, y):
        from flight_delay.models.pipeline import CLASSES

        labels = np.asarray(y)
        if set(labels) != set(CLASSES):
            raise ValueError("Ordinal delay classification requires all three delay classes")
        weights = compute_sample_weight(self.class_weight, labels)
        params = self.get_params()
        del params["class_weight"]
        self.delayed_ = LGBMClassifier(**params).fit(X, labels != CLASSES[0], sample_weight=weights)
        self.severe_ = LGBMClassifier(**params).fit(X, labels == CLASSES[2], sample_weight=weights)
        self.classes_ = np.asarray(CLASSES)
        return self

    def predict_proba(self, X):
        check_is_fitted(self, "classes_")
        delayed = self.delayed_.predict_proba(X)[:, 1]
        severe = self.severe_.predict_proba(X)[:, 1]
        crossing = severe > delayed
        # Equalise crossed cumulative probabilities using their mean.
        severe[crossing] = delayed[crossing] = (delayed[crossing] + severe[crossing]) / 2
        return np.column_stack((1 - delayed, delayed - severe, severe))

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]
