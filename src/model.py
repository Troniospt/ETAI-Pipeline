"""Model and full preprocessing/model pipeline construction."""
import numpy as np
from sklearn.base import BaseEstimator
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.dummy import DummyClassifier
from sklearn.feature_selection import SelectorMixin
from sklearn.ensemble import (
    AdaBoostClassifier, BaggingClassifier, GradientBoostingClassifier,
    HistGradientBoostingClassifier, RandomForestClassifier,
)
from sklearn.naive_bayes import GaussianNB
from sklearn.random_projection import SparseRandomProjection
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted, validate_data
from xgboost import XGBClassifier

from src.preprocessing import AnomalyScore, build_preprocessor


def oblique_random_forest(n_estimators: int = 100, n_components: int = 10, density="auto",
                          random_state=None, n_jobs=None, **tree_params):
    """Build a bagged forest whose trees split random linear projections."""
    tree_params.setdefault("max_features", "sqrt")
    oblique_tree = Pipeline([
        ("project", SparseRandomProjection(
            n_components=n_components, density=density, random_state=random_state
        )),
        ("tree", DecisionTreeClassifier(random_state=random_state, **tree_params)),
    ])
    return BaggingClassifier(
        estimator=oblique_tree,
        n_estimators=n_estimators,
        random_state=random_state,
        n_jobs=n_jobs,
    )


def adaboost(max_depth: int = 1, random_state=None, **params):
    """Build AdaBoost with decision trees of configurable depth."""
    estimator = DecisionTreeClassifier(max_depth=max_depth, random_state=random_state)
    return AdaBoostClassifier(estimator=estimator, random_state=random_state, **params)


class VoteSelector(SelectorMixin, BaseEstimator):
    """Keep features selected by at least ``min_votes`` of three fitted voters."""

    def __init__(self, min_votes: int = 2, random_state=None):
        self.min_votes = min_votes
        self.random_state = random_state

    def fit(self, X, y):
        if self.min_votes not in (1, 2, 3):
            raise ValueError("min_votes must be 1, 2, or 3.")
        X, y = validate_data(self, X, y, reset=True, accept_sparse=False)
        forest = RandomForestClassifier(
            n_estimators=200,
            min_samples_leaf=20,
            random_state=self.random_state,
            n_jobs=-1,
        ).fit(X, y)
        booster = GradientBoostingClassifier(random_state=self.random_state).fit(X, y)
        lasso = LogisticRegression(
            l1_ratio=1.0,
            C=0.01,
            solver="liblinear",
            random_state=self.random_state,
        ).fit(X, y)
        self.votes_ = (
            (forest.feature_importances_ > forest.feature_importances_.mean()).astype(int)
            + (booster.feature_importances_ > booster.feature_importances_.mean()).astype(int)
            + (np.abs(lasso.coef_[0]) > 1e-8).astype(int)
        )
        self.support_ = self.votes_ >= self.min_votes
        return self

    def _get_support_mask(self):
        check_is_fitted(self, "support_")
        return self.support_


_MODELS = {
    # always predicts the most frequent class -- the floor every real model must beat
    "dummy": DummyClassifier,
    "logistic_regression": LogisticRegression,
    "decision_tree": DecisionTreeClassifier,
    "random_forest": RandomForestClassifier,
    "oblique_random_forest": oblique_random_forest,
    "adaboost": adaboost,
    "gradient_boosting": GradientBoostingClassifier,
    "hist_gradient_boosting": HistGradientBoostingClassifier,
    "naive_bayes": GaussianNB,
    "xgboost": XGBClassifier,
}


def build_model(model_config: dict):
    model_type = model_config["type"]
    params = model_config.get("params", {})

    if model_type not in _MODELS:
        raise ValueError(f"Unknown model type: {model_type}. Options: {list(_MODELS)}")

    return _MODELS[model_type](**params)


def build_pipeline(
    preprocessing_config: dict,
    model_config: dict,
    selection_config: dict = None,
    memory=None,
    anomaly_config: dict = None,
) -> Pipeline:
    """Build a leak-safe preprocessing, anomaly scoring, selection, and model pipeline."""
    steps = [("prep", build_preprocessor(preprocessing_config))]
    anomaly_method = (anomaly_config or {}).get("method", "none")
    if anomaly_method not in {"none", "isolation_forest", "lof"}:
        raise ValueError(
            f"Unknown anomaly method: {anomaly_method}. "
            "Options: none, isolation_forest, lof"
        )
    if anomaly_method != "none":
        steps.append((
            "anomaly",
            AnomalyScore(
                method=anomaly_method,
                n_neighbors=(anomaly_config or {}).get("n_neighbors", 20),
                random_state=(anomaly_config or {}).get("random_state"),
            ),
        ))
    if selection_config and selection_config.get("enabled", False):
        steps.append((
            "select",
            VoteSelector(
                min_votes=selection_config.get("min_votes", 2),
                random_state=selection_config.get("random_state"),
            ),
        ))
    steps.append(("model", build_model(model_config)))
    return Pipeline(steps, memory=memory)
