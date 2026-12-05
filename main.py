"""Run model comparison using development-set cross-validation only."""
import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import pandas as pd
import yaml
from sklearn.model_selection import StratifiedKFold

from src.data import load_data
from src.evaluate import (
    build_scorers,
    cross_validate_pipeline,
    corrected_paired_test,
    cv_report,
    fairness_report,
    oof_classification_report,
    risk_ranking_report,
    _positive_class_probability,
)
from src.model import build_pipeline
from src.preprocessing import (
    clean_dataset,
    drop_duplicate_rows,
    split_dev_test,
    split_features_target,
)
from src.results import save_run, save_scores
from src.tuning import nested_cross_validate, tune_pipeline, tuning_report


def load_config(path: str = "config.yaml") -> dict:
    with open(path, "r", encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def make_cv(config: dict) -> StratifiedKFold:
    values = config["cv"]
    shuffle = values.get("shuffle", True)
    return StratifiedKFold(
        n_splits=values["n_splits"],
        shuffle=shuffle,
        random_state=values.get("random_state") if shuffle else None,
    )


def _comparison_key(config: dict) -> str:
    """Identify runs that match apart from the imputer or anomaly method."""
    data_path = Path(config["data"]["path"])
    dataset_hash = hashlib.sha256(data_path.read_bytes()).hexdigest()
    preprocessing = dict(config["preprocessing"])
    preprocessing.pop("imputation", None)
    identity = {
        "dataset_sha256": dataset_hash,
        "data": config["data"],
        "test_set": config["test_set"],
        "diagnostics": config["diagnostics"],
        "preprocessing": preprocessing,
        "cv": {
            key: config["cv"].get(key)
            for key in ("n_splits", "shuffle", "random_state")
        },
    }
    encoded = json.dumps(identity, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def main(config_path: str = "config.yaml"):
    config = load_config(config_path)
    with TemporaryDirectory(prefix="pipeline_cache_") as cache_dir:
        _run(config, cache_dir)


def _run(config: dict, cache_dir: str):
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    df = clean_dataset(load_data(config["data"]["path"]), config["diagnostics"])
    df = drop_duplicate_rows(df, config["diagnostics"].get("id_column"))
    X, y, extras = split_features_target(
        df, config["data"], config["preprocessing"].get("mnar_indicator_sources", [])
    )
    X_dev, X_locked, y_dev, _, extras_dev, _ = split_dev_test(
        X,
        y,
        extras,
        test_size=config["test_set"]["size"],
        random_state=config["test_set"]["random_state"],
    )

    model_config = config["model"]
    model_name = model_config["type"]
    selection_config = config.get("feature_selection", {})
    anomaly_config = config.get("anomaly", {})
    pipeline = build_pipeline(
        config["preprocessing"],
        model_config,
        selection_config,
        memory=cache_dir,
        anomaly_config=anomaly_config,
    )
    outer_cv = make_cv(config)
    cv_config = config["cv"]
    metrics = cv_config["metrics"]
    selection_metric = cv_config["selection_metric"]
    if selection_metric not in metrics:
        raise ValueError(
            f"Selection metric {selection_metric!r} must be listed in cv.metrics."
        )
    scorers = build_scorers(metrics)
    n_jobs = cv_config.get("n_jobs", 1)
    threshold = config.get("evaluation", {}).get("threshold", 0.5)
    if not 0 <= threshold <= 1:
        raise ValueError(f"Evaluation threshold must be between 0 and 1; got {threshold}.")

    default_scores, default_oof_proba = cross_validate_pipeline(
        pipeline, X_dev, y_dev, outer_cv, scorers, selection_metric, n_jobs=n_jobs
    )
    report_parts = [
        f"MODEL: {model_name}\n" + "=" * 60,
        f"Anomaly method: {anomaly_config.get('method', 'none')}",
        "DEFAULT CROSS-VALIDATION",
        cv_report(default_scores, selection_metric),
    ]
    evaluation_scores = default_scores
    evaluation_oof_proba = default_oof_proba
    tuned = False
    selected_params = model_config.get("params", {})
    final_pipeline = pipeline

    tuning = config.get("tuning", {})
    search_space = tuning.get("search_spaces", {}).get(model_name)
    if tuning.get("enabled", False) and selection_config.get("enabled", False):
        search_space = {
            **(search_space or {}),
            **selection_config.get("search_space", {}),
        }
    if tuning.get("enabled", False):
        if not search_space:
            options = list((tuning.get("search_spaces") or {}).keys())
            raise ValueError(
                f"No tuning search space for model type {model_name!r}. "
                f"Available search spaces: {options}"
            )
        inner_cv = StratifiedKFold(
            n_splits=tuning["n_splits"],
            shuffle=True,
            random_state=tuning.get("random_state"),
        )
        nested_scores, nested_oof_proba = nested_cross_validate(
            pipeline,
            X_dev,
            y_dev,
            outer_cv,
            inner_cv,
            scorers,
            selection_metric,
            search_space,
            tuning["n_trials"],
            tuning.get("random_state", 42),
            n_jobs,
        )
        final_pipeline, study = tune_pipeline(
            pipeline,
            X_dev,
            y_dev,
            inner_cv,
            scorers[selection_metric],
            search_space,
            tuning["n_trials"],
            tuning.get("random_state", 42),
            n_jobs,
        )
        evaluation_scores = nested_scores
        evaluation_oof_proba = nested_oof_proba
        tuned = True
        selected_params = study.best_params
        report_parts.extend([
            "TUNED NESTED CROSS-VALIDATION",
            cv_report(nested_scores, selection_metric),
            tuning_report(study, nested_scores, selection_metric),
        ])

    if tuned:
        final_pipeline.set_params(**study.best_params)
    final_pipeline.fit(X_dev, y_dev)
    model_path = config.get("output", {}).get("model_path")
    if model_path:
        saved_path = _save_pipeline(final_pipeline, model_path)
        report_parts.append(f"Fitted pipeline saved to {saved_path}.")
    preprocessed_names = final_pipeline.named_steps["prep"].get_feature_names_out()
    if "anomaly" in final_pipeline.named_steps:
        preprocessed_names = final_pipeline.named_steps[
            "anomaly"
        ].get_feature_names_out(preprocessed_names)
    if selection_config.get("enabled", False):
        selector = final_pipeline.named_steps["select"]
        kept_names = preprocessed_names[selector.get_support()]
    else:
        kept_names = preprocessed_names
    report_parts.extend([
        f"Features kept ({len(kept_names)} of {len(preprocessed_names)}): "
        + ", ".join(kept_names.astype(str)),
        "Final feature selector/model fit on development data only; the locked test set was not used.",
    ])
    report_parts.extend([
        oof_classification_report(y_dev, evaluation_oof_proba, threshold),
        fairness_report(
            y_dev,
            evaluation_oof_proba,
            extras_dev,
            config["data"]["sensitive_attr"],
            threshold,
        ),
        (
            f"Development rows used for CV: {len(X_dev)}. "
            f"Locked test rows held aside: {len(X_locked)}; not used for fitting, "
            "selection, reporting, or scoreboard comparisons."
        ),
    ])
    if extras_dev is not None and "decile_score" in extras_dev.columns:
        report_parts.append(risk_ranking_report(y_dev, evaluation_oof_proba, extras_dev))
    prediction_report = _predict_new_data(final_pipeline, config)
    if prediction_report:
        report_parts.append(prediction_report)
    report = "\n\n".join(report_parts) + "\n"

    validation_scores = evaluation_scores[f"validation_{selection_metric}"]
    row = {
        "run_id": run_id,
        "model": model_name,
        "model_params": json.dumps(model_config.get("params", {}), sort_keys=True),
        "selected_params": json.dumps(selected_params, sort_keys=True),
        "preprocessing": (
            f"encoder={config['preprocessing']['encoder']};"
            f"scaler={config['preprocessing']['scaler']};"
            f"numeric_imputer={config['preprocessing'].get('imputation', {}).get('numeric_strategy', 'median')};"
            f"categorical_imputer={config['preprocessing'].get('imputation', {}).get('categorical_strategy', 'most_frequent')}"
        ),
        "anomaly": anomaly_config.get("method", "none"),
        "selection_metric": selection_metric,
        "threshold": threshold,
        "feature_selection": json.dumps({
            "enabled": selection_config.get("enabled", False),
            "min_votes": (
                selected_params.get(
                    "select__min_votes", selection_config.get("min_votes")
                )
                if selection_config.get("enabled", False)
                else None
            ),
        }, sort_keys=True),
        "score_mean": float(validation_scores.mean()),
        "score_std": float(validation_scores.std(ddof=1)),
        "fold_scores": json.dumps([float(value) for value in validation_scores]),
        "dummy_mean": float(
            cross_validate_pipeline(
                build_pipeline(
                    config["preprocessing"],
                    {"type": "dummy"},
                    memory=cache_dir,
                    anomaly_config=anomaly_config,
                ),
                X_dev,
                y_dev,
                outer_cv,
                {selection_metric: scorers[selection_metric]},
                selection_metric,
                n_jobs=n_jobs,
            )[0][f"validation_{selection_metric}"].mean()
        ),
        "untuned_mean": float(default_scores[f"validation_{selection_metric}"].mean()),
        "tuned": tuned,
        "comparison_key": _comparison_key(config),
    }
    scoreboard = save_scores(
        config.get("output", {}).get("scoreboard", "results/runs.csv"), row
    )
    report_parts.append("COMPARABLE RUNS SCOREBOARD")
    report_parts.append(
        scoreboard[
            ["run_id", "model", "anomaly", "preprocessing", "feature_selection", "selection_metric",
             "score_mean", "score_std",
             "dummy_mean", "untuned_mean", "tuned"]
        ].to_string(index=False, float_format=lambda value: f"{value:.3f}")
    )
    if len(scoreboard) > 1:
        best = scoreboard.iloc[0]
        best_folds = json.loads(best["fold_scores"])
        ratio = 1 / (cv_config["n_splits"] - 1)
        comparisons = ["Corrected paired t-tests vs. the highest-scoring run:"]
        for _, candidate in scoreboard.iloc[1:].iterrows():
            result = corrected_paired_test(
                best_folds, json.loads(candidate["fold_scores"]), ratio
            )
            best_selection = json.loads(best["feature_selection"])["enabled"]
            candidate_selection = json.loads(candidate["feature_selection"])["enabled"]
            comparisons.append(
                f"  {best['model']} (selection {'on' if best_selection else 'off'}, "
                f"{best['run_id']}) vs {candidate['model']} "
                f"(selection {'on' if candidate_selection else 'off'}, "
                f"{candidate['run_id']}): "
                f"mean difference={result['mean_difference']:+.3f}, "
                f"p={result['p_value']:.3f}"
            )
        comparisons.append(
            "Exploratory, unadjusted p-values; models must share the same data and folds."
        )
        report_parts.append("\n".join(comparisons))
    report = "\n\n".join(report_parts) + "\n"

    results_path = save_run(
        config.get("output", {}).get("results_dir", "results"), config, report, run_id
    )
    print(report)
    print(f"Full results saved to {results_path}")


def _predict_new_data(pipeline, config: dict):
    """Generate configured label-free predictions without dropping input rows."""
    prediction_config = config.get("prediction")
    if not prediction_config:
        return None

    raw = load_data(prediction_config["path"])
    id_column = config["diagnostics"].get("id_column")
    if not id_column or id_column not in raw.columns:
        raise KeyError(
            f"Prediction data must include the configured id column {id_column!r}."
        )
    ids = raw[id_column].copy()
    cleaned = clean_dataset(raw, config["diagnostics"])
    X_new, y_new, _ = split_features_target(
        cleaned,
        config["data"],
        config["preprocessing"].get("mnar_indicator_sources", []),
    )
    if y_new is not None:
        raise ValueError("Prediction data must not contain the configured target column.")
    if len(X_new) != len(ids):
        raise RuntimeError("Preprocessing changed the number of prediction rows.")

    probabilities = _positive_class_probability(pipeline, X_new)
    threshold = config.get("evaluation", {}).get("threshold", 0.5)
    predictions = (probabilities >= threshold).astype(int)
    output = Path(config["output"]["predictions_path"])
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({
        id_column: ids.to_numpy(),
        "probability": probabilities,
        "prediction": predictions,
    }).to_csv(output, index=False)
    return f"New-data predictions: {len(ids)} rows saved to {output}."


def _save_pipeline(pipeline, model_path: str) -> str:
    """Persist the fitted pipeline without retaining a temporary preprocessing cache."""
    path = Path(model_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pipeline.set_params(memory=None)
    joblib.dump(pipeline, path)
    return str(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "config",
        nargs="?",
        default="config.yaml",
        help="YAML config path (default: config.yaml)",
    )
    main(parser.parse_args().config)
