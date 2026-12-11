"""LightGBM classifier with native categorical support, early stopping and Macro-F1 tuning."""

import numpy as np
from lightgbm import LGBMClassifier, early_stopping
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_is_fitted

from flight_delay.models.thresholds import tune_macro_f1_multipliers


class TunedLGBMClassifier(ClassifierMixin, BaseEstimator):
    def __init__(
        self,
        n_estimators=500,
        num_leaves=63,
        learning_rate=0.05,
        min_child_samples=50,
        subsample=0.8,
        colsample_bytree=0.8,
        class_weight=None,
        categorical_feature="auto",
        early_stopping_rounds=None,
        tune_thresholds=False,
        validation_fraction=0.15,
        validation_gap_days=7,
        n_jobs=2,
        random_state=42,
        verbose=-1,
    ):
        self.n_estimators = n_estimators
        self.num_leaves = num_leaves
        self.learning_rate = learning_rate
        self.min_child_samples = min_child_samples
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.class_weight = class_weight
        self.categorical_feature = categorical_feature
        self.early_stopping_rounds = early_stopping_rounds
        self.tune_thresholds = tune_thresholds
        self.validation_fraction = validation_fraction
        self.validation_gap_days = validation_gap_days
        self.n_jobs = n_jobs
        self.random_state = random_state
        self.verbose = verbose

    def fit(self, X, y, *, validation_data=None):
        model = LGBMClassifier(
            n_estimators=self.n_estimators,
            num_leaves=self.num_leaves,
            learning_rate=self.learning_rate,
            min_child_samples=self.min_child_samples,
            subsample=self.subsample,
            subsample_freq=1 if self.subsample < 1.0 else 0,
            colsample_bytree=self.colsample_bytree,
            class_weight=self.class_weight,
            n_jobs=self.n_jobs,
            random_state=self.random_state,
            verbose=self.verbose,
        )
        fit_kwargs = {"categorical_feature": self.categorical_feature}
        if validation_data is not None and self.early_stopping_rounds:
            fit_kwargs["eval_set"] = [validation_data]
            fit_kwargs["callbacks"] = [early_stopping(self.early_stopping_rounds, verbose=False)]
        model.fit(X, y, **fit_kwargs)
        self.model_ = model
        self.classes_ = np.asarray(model.classes_)
        self.n_iter_ = int(getattr(model, "best_iteration_", 0) or self.n_estimators)
        if self.tune_thresholds and validation_data is not None:
            probs = model.predict_proba(validation_data[0])
            self.class_multipliers_, self.best_validation_macro_f1_ = tune_macro_f1_multipliers(
                probs, validation_data[1], self.classes_
            )
        else:
            self.class_multipliers_ = None
        return self

    def predict_proba(self, X):
        check_is_fitted(self, "model_")
        return np.asarray(self.model_.predict_proba(X), dtype=np.float64)

    def predict(self, X):
        check_is_fitted(self, "model_")
        if self.class_multipliers_ is not None:
            probs = self.predict_proba(X)
            return np.asarray(self.classes_[(probs * self.class_multipliers_).argmax(axis=1)])
        return np.asarray(self.model_.predict(X))
