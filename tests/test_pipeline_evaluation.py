import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

from src.evaluate import (
    build_scorers,
    corrected_paired_test,
    cross_validate_pipeline,
    cv_report,
    fairness_report,
    risk_ranking_report,
)
from src.model import VoteSelector, build_model, build_pipeline
from src.preprocessing import clean_dataset, split_features_target
from src.results import save_scores
from src.tuning import nested_cross_validate
from main import _predict_new_data


class PipelineEvaluationTests(unittest.TestCase):
    def setUp(self):
        features, labels = make_classification(
            n_samples=120,
            n_features=6,
            n_informative=4,
            random_state=17,
        )
        self.X = pd.DataFrame(features, columns=[f"feature_{i}" for i in range(6)])
        self.y = pd.Series(labels)
        self.cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=29)
        self.scorers = build_scorers(
            ["accuracy", "fbeta_2", "roc_auc", "average_precision"]
        )
        self.pipeline = Pipeline([("model", LogisticRegression(max_iter=1000))])

    def test_cv_returns_all_metrics_and_out_of_fold_probabilities(self):
        scores, probabilities = cross_validate_pipeline(
            self.pipeline, self.X, self.y, self.cv, self.scorers, "roc_auc"
        )

        self.assertEqual(len(probabilities), len(self.y))
        self.assertTrue(np.all((probabilities >= 0) & (probabilities <= 1)))
        self.assertIn("validation_fbeta_2", scores)
        self.assertIn("gap_roc_auc", scores)
        self.assertEqual(len(scores), 3)
        self.assertIn("average_precision", cv_report(scores, "roc_auc"))

    def test_nested_cv_tunes_and_reports_every_metric(self):
        scores, probabilities = nested_cross_validate(
            self.pipeline,
            self.X,
            self.y,
            self.cv,
            StratifiedKFold(n_splits=2, shuffle=True, random_state=31),
            self.scorers,
            "roc_auc",
            {"model__C": {"type": "float", "low": 0.1, "high": 2.0}},
            n_trials=2,
            random_state=37,
        )

        self.assertEqual(len(scores), 3)
        self.assertIn("validation_average_precision", scores)
        self.assertTrue(np.all((probabilities >= 0) & (probabilities <= 1)))

    def test_fairness_and_ranking_audits_use_probability_scores(self):
        extras = pd.DataFrame({
            "race": ["Group A", "Group A", "Group B", "Group B"],
            "score_text": ["Low", "High", "Medium", None],
            "decile_score": [2, 8, 6, np.nan],
        })
        labels = np.array([0, 1, 0, 1])
        probabilities = np.array([0.2, 0.8, 0.7, 0.4])

        fairness = fairness_report(labels, probabilities, extras)
        ranking = risk_ranking_report(labels, probabilities, extras)

        self.assertIn("FNR=", fairness)
        self.assertIn("actual negatives n=", fairness)
        self.assertIn("Rates for very small groups are unstable", fairness)
        self.assertIn("ROC-AUC", ranking)
        self.assertIn("same 3 development rows", ranking)

    def test_fairness_audit_works_without_compas_reference_scores(self):
        extras = pd.DataFrame({"sex": ["Female", "Male", "Female", "Male"]})
        report = fairness_report(
            np.array([0, 1, 0, 1]),
            np.array([0.2, 0.8, 0.7, 0.4]),
            extras,
            sensitive_attr="sex",
        )

        self.assertIn("by sex", report)
        self.assertIn("FPR=", report)
        self.assertNotIn("COMPAS score_text", report)

    def test_configured_placeholders_become_missing_without_compas_columns(self):
        data = pd.DataFrame({
            "age": [17, 16],
            "workclass": ["Private", "?"],
        })
        cleaned = clean_dataset(
            data,
            {
                "placeholder_tokens": ["?", "nan"],
                "canonical_categories": {"workclass": {}},
                "validity_rules": {"age": {"min": 17, "max": 90}},
                "redundant_columns": [],
            },
        )

        self.assertEqual(cleaned.loc[0, "age"], 17)
        self.assertTrue(pd.isna(cleaned.loc[1, "age"]))
        self.assertTrue(pd.isna(cleaned.loc[1, "workclass"]))

    def test_label_free_predictions_preserve_every_input_id(self):
        with tempfile.TemporaryDirectory() as directory:
            input_path = Path(directory) / "new.csv"
            output_path = Path(directory) / "predictions.csv"
            pd.DataFrame({
                "id": [101, 102, 103],
                "feature": [0.1, 0.8, 0.5],
                "sex": ["Female", "Male", "Female"],
            }).to_csv(input_path, index=False)
            pipeline = LogisticRegression().fit(
                pd.DataFrame({"feature": [0.0, 0.2, 0.8, 1.0]}),
                [0, 0, 1, 1],
            )
            config = {
                "diagnostics": {
                    "id_column": "id",
                    "placeholder_tokens": [],
                    "canonical_categories": {},
                    "validity_rules": {},
                    "redundant_columns": [],
                },
                "data": {
                    "target": "label",
                    "sensitive_attr": "sex",
                    "drop_columns": ["id"],
                },
                "preprocessing": {"mnar_indicator_sources": []},
                "prediction": {"path": str(input_path)},
                "output": {"predictions_path": str(output_path)},
                "evaluation": {"threshold": 0.5},
            }

            message = _predict_new_data(pipeline, config)
            predictions = pd.read_csv(output_path)

        self.assertIn("3 rows", message)
        self.assertEqual(predictions["id"].tolist(), [101, 102, 103])
        self.assertEqual(list(predictions.columns), ["id", "probability", "prediction"])

    def test_corrected_paired_test_validates_and_returns_probability(self):
        result = corrected_paired_test([0.8, 0.82, 0.79], [0.7, 0.75, 0.77], 0.5)

        self.assertGreater(result["mean_difference"], 0)
        self.assertGreaterEqual(result["p_value"], 0)
        self.assertLessEqual(result["p_value"], 1)
        with self.assertRaises(ValueError):
            corrected_paired_test([0.8], [0.7], 0.5)

    def test_new_model_types_are_constructible(self):
        self.assertEqual(
            build_model({"type": "gradient_boosting", "params": {"random_state": 42}})
            .__class__.__name__,
            "GradientBoostingClassifier",
        )
        self.assertEqual(
            build_model({"type": "hist_gradient_boosting", "params": {"random_state": 42}})
            .__class__.__name__,
            "HistGradientBoostingClassifier",
        )
        self.assertEqual(
            build_model({"type": "naive_bayes", "params": {"var_smoothing": 1e-9}})
            .__class__.__name__,
            "GaussianNB",
        )
        self.assertEqual(
            build_model({
                "type": "xgboost",
                "params": {"n_estimators": 2, "n_jobs": 1},
            }).__class__.__name__,
            "XGBClassifier",
        )

    def test_vote_selector_validates_votes_and_reduces_features(self):
        selector = VoteSelector(min_votes=2, random_state=41).fit(self.X, self.y)

        self.assertGreater(int(selector.get_support().sum()), 0)
        self.assertLessEqual(int(selector.get_support().sum()), self.X.shape[1])
        self.assertEqual(selector.transform(self.X).shape[1], selector.get_support().sum())
        with self.assertRaises(ValueError):
            VoteSelector(min_votes=0).fit(self.X, self.y)

    def test_feature_selection_is_inside_pipeline(self):
        pipeline = build_pipeline(
            {
                "encoder": "onehot",
                "scaler": "none",
                "numeric_features": list(self.X.columns),
                "categorical_features": [],
                "imputation": {"numeric_strategy": "median"},
            },
            {"type": "logistic_regression", "params": {"max_iter": 1000}},
            {"enabled": True, "min_votes": 2, "random_state": 43},
        )

        self.assertEqual([name for name, _ in pipeline.steps], ["prep", "select", "model"])

    def test_nested_cv_tunes_selector_and_xgboost_together(self):
        preprocessing = {
            "encoder": "onehot",
            "scaler": "none",
            "numeric_features": list(self.X.columns),
            "categorical_features": [],
            "imputation": {"numeric_strategy": "median"},
        }
        pipeline = build_pipeline(
            preprocessing,
            {
                "type": "xgboost",
                "params": {
                    "n_estimators": 5,
                    "max_depth": 2,
                    "n_jobs": 1,
                    "random_state": 47,
                    "eval_metric": "logloss",
                },
            },
            {"enabled": True, "min_votes": 2, "random_state": 47},
        )
        scorers = build_scorers(["roc_auc"])
        scores, probabilities = nested_cross_validate(
            pipeline,
            self.X,
            self.y,
            StratifiedKFold(n_splits=2, shuffle=True, random_state=43),
            StratifiedKFold(n_splits=2, shuffle=True, random_state=45),
            scorers,
            "roc_auc",
            {
                "select__min_votes": {"type": "int", "low": 1, "high": 2},
                "model__max_depth": {"type": "int", "low": 1, "high": 2},
            },
            n_trials=1,
            random_state=47,
        )

        self.assertIn("select__min_votes", scores)
        self.assertEqual(len(probabilities), len(self.y))
        self.assertTrue(np.all((probabilities >= 0) & (probabilities <= 1)))

    def test_split_keeps_compas_decile_for_audit_not_as_a_feature(self):
        data = pd.DataFrame({
            "target": [0, 1],
            "race": ["A", "B"],
            "score_text": ["Low", "High"],
            "decile_score": [2, 8],
            "feature": [10, 20],
        })
        config = {
            "target": "target",
            "sensitive_attr": "race",
            "drop_columns": ["decile_score", "score_text"],
        }

        X, _, extras = split_features_target(data, config, [])

        self.assertEqual(list(X.columns), ["feature"])
        self.assertIn("decile_score", extras.columns)

    def test_scoreboard_keeps_only_comparable_runs(self):
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "runs.csv")
            first = {
                "run_id": "first",
                "model": "a",
                "selection_metric": "roc_auc",
                "score_mean": 0.7,
                "comparison_key": "same",
            }
            second = {**first, "run_id": "second", "score_mean": 0.8}
            other = {**first, "run_id": "other", "comparison_key": "different"}

            save_scores(path, first)
            comparable = save_scores(path, second)
            separate = save_scores(path, other)

            self.assertEqual(list(comparable["run_id"]), ["second", "first"])
            self.assertEqual(list(separate["run_id"]), ["other"])


if __name__ == "__main__":
    unittest.main()
