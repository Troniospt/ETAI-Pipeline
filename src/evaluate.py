"""Cross-validation, probability-based metrics, and group-level audit reports."""
import numpy as np
import pandas as pd
from scipy.stats import t as student_t
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    fbeta_score,
    get_scorer,
    make_scorer,
    roc_auc_score,
)
from sklearn.model_selection import cross_validate


def corrected_paired_test(
    reference_scores, comparison_scores, validation_train_ratio: float
) -> dict:
    """Nadeau-Bengio corrected paired t-test for scores on identical CV folds."""
    reference = np.asarray(reference_scores, dtype=float)
    comparison = np.asarray(comparison_scores, dtype=float)
    if reference.ndim != 1 or comparison.ndim != 1 or reference.shape != comparison.shape:
        raise ValueError("Both score arrays must be one-dimensional and have equal length.")
    if len(reference) < 2:
        raise ValueError("At least two paired folds are required.")
    if validation_train_ratio < 0:
        raise ValueError("validation_train_ratio must be non-negative.")

    differences = reference - comparison
    mean_difference = float(differences.mean())
    variance = float(differences.var(ddof=1))
    correction = 1 / len(differences) + validation_train_ratio
    standard_error = float(np.sqrt(correction * variance))
    if standard_error == 0:
        statistic = 0.0 if mean_difference == 0 else float(np.sign(mean_difference) * np.inf)
        p_value = 1.0 if mean_difference == 0 else 0.0
    else:
        statistic = mean_difference / standard_error
        p_value = float(2 * student_t.sf(abs(statistic), df=len(differences) - 1))
    return {
        "mean_difference": mean_difference,
        "t_statistic": float(statistic),
        "p_value": p_value,
        "degrees_of_freedom": len(differences) - 1,
    }


def build_scorers(metrics: list) -> dict:
    """Create sklearn scorers, including configurable F-beta metrics."""
    scorers = {}
    for name in metrics:
        if name.startswith("fbeta_"):
            try:
                beta = float(name.split("_", 1)[1])
            except ValueError as exc:
                raise ValueError(f"Invalid F-beta metric name: {name!r}") from exc
            if beta <= 0:
                raise ValueError(f"F-beta must have beta > 0: {name!r}")
            scorers[name] = make_scorer(fbeta_score, beta=beta, zero_division=0)
        else:
            scorers[name] = get_scorer(name)
    if not scorers:
        raise ValueError("At least one cross-validation metric must be configured.")
    return scorers


def _positive_class_probability(estimator, X) -> np.ndarray:
    """Return P(y=1), rejecting estimators that cannot provide the requested score."""
    if not hasattr(estimator, "predict_proba"):
        raise TypeError(
            f"{type(estimator).__name__} must implement predict_proba for probability metrics."
        )
    classes = np.asarray(estimator.classes_)
    positive = np.flatnonzero(classes == 1)
    if len(positive) != 1:
        raise ValueError(f"Expected exactly one positive class labeled 1; got {classes!r}.")
    return estimator.predict_proba(X)[:, positive[0]]


def _metric_columns(scores: dict, metrics: dict, n_folds: int) -> pd.DataFrame:
    rows = {"fold": np.arange(1, n_folds + 1)}
    for metric in metrics:
        rows[f"train_{metric}"] = scores[f"train_{metric}"]
        rows[f"validation_{metric}"] = scores[f"test_{metric}"]
        rows[f"gap_{metric}"] = (
            scores[f"train_{metric}"] - scores[f"test_{metric}"]
        )
    return pd.DataFrame(rows)


def cross_validate_pipeline(
    pipeline, X, y, cv, scorers: dict, selection_metric: str, n_jobs: int = 1
):
    """Evaluate every configured metric and return leakage-safe OOF probabilities."""
    if selection_metric not in scorers:
        raise ValueError(
            f"Selection metric {selection_metric!r} is not in configured metrics "
            f"{list(scorers)}."
        )
    scores = cross_validate(
        pipeline,
        X,
        y,
        cv=cv,
        scoring=scorers,
        return_train_score=True,
        return_estimator=True,
        return_indices=True,
        n_jobs=n_jobs,
    )
    fold_scores = _metric_columns(scores, scorers, len(scores[f"test_{selection_metric}"]))

    y_oof_proba = np.empty(len(X), dtype=float)
    for estimator, val_idx in zip(scores["estimator"], scores["indices"]["test"]):
        y_oof_proba[val_idx] = _positive_class_probability(estimator, X.iloc[val_idx])
    return fold_scores, y_oof_proba


def cv_report(fold_scores: pd.DataFrame, selection_metric: str) -> str:
    """Format fold metrics and their means and standard deviations."""
    metric_names = [
        column[len("validation_"):]
        for column in fold_scores.columns
        if column.startswith("validation_")
    ]
    columns = ["fold", f"train_{selection_metric}", f"validation_{selection_metric}",
               f"gap_{selection_metric}"]
    lines = [
        f"Cross-validation ({len(fold_scores)} stratified folds; "
        f"selection metric: {selection_metric})",
        "",
        fold_scores[columns].to_string(index=False, float_format=lambda value: f"{value:.3f}"),
        "",
        f"Selection metric ({selection_metric}): "
        f"train mean = {fold_scores[f'train_{selection_metric}'].mean():.3f} "
        f"± {fold_scores[f'train_{selection_metric}'].std(ddof=1):.3f}; "
        f"validation mean = {fold_scores[f'validation_{selection_metric}'].mean():.3f} "
        f"± {fold_scores[f'validation_{selection_metric}'].std(ddof=1):.3f}; "
        f"gap mean = {fold_scores[f'gap_{selection_metric}'].mean():+.3f}",
        "",
        "Validation metrics (mean ± fold standard deviation):",
    ]
    for metric in metric_names:
        lines.append(
            f"  {metric:<20s} "
            f"{fold_scores[f'validation_{metric}'].mean():.3f} "
            f"± {fold_scores[f'validation_{metric}'].std(ddof=1):.3f}"
        )
    return "\n".join(lines)


def oof_classification_report(y_true, y_oof_proba, threshold: float = 0.5) -> str:
    """Report OOF confusion counts, thresholded metrics, and ranking metrics."""
    y_true = np.asarray(y_true)
    y_oof_proba = np.asarray(y_oof_proba)
    y_pred = (y_oof_proba >= threshold).astype(int)
    matrix = pd.DataFrame(
        confusion_matrix(y_true, y_pred, labels=[0, 1]),
        index=["true 0", "true 1"],
        columns=["predicted 0", "predicted 1"],
    )
    return (
        f"Out-of-fold predictions, development set (threshold {threshold:.2f}):\n\n"
        f"{matrix.to_string()}\n\n"
        f"{classification_report(y_true, y_pred, zero_division=0)}\n"
        f"ROC-AUC: {roc_auc_score(y_true, y_oof_proba):.3f}\n"
        f"Average precision: {average_precision_score(y_true, y_oof_proba):.3f}"
    )


def test_classification_report(y_true, y_pred) -> str:
    """Format the final locked-test classification report when explicitly used."""
    return "Classification report (locked test set):\n" + classification_report(
        y_true, y_pred, zero_division=0
    )


def risk_ranking_report(y_true, y_model_score, extras: pd.DataFrame) -> str:
    """Compare model and COMPAS ranking metrics on the same rows with a decile score."""
    if "decile_score" not in extras:
        raise KeyError("The COMPAS decile_score is required for the ranking comparison.")
    decile = pd.to_numeric(extras["decile_score"], errors="coerce")
    known = decile.notna().to_numpy()
    labels = np.asarray(y_true)[known]
    if len(np.unique(labels)) < 2:
        return (
            "Risk-ranking comparison unavailable: rows with a COMPAS decile score "
            "contain only one outcome class."
        )
    model_score = np.asarray(y_model_score)[known]
    compas_score = decile.to_numpy()[known]
    lines = [
        f"Risk-ranking comparison (same {int(known.sum())} development rows with a known COMPAS decile):",
    ]
    for name, score in [("Our model (OOF probability)", model_score),
                        ("COMPAS decile score", compas_score)]:
        lines.append(
            f"  {name}: ROC-AUC = {roc_auc_score(labels, score):.3f}; "
            f"average precision = {average_precision_score(labels, score):.3f}"
        )
    return "\n".join(lines)


def fairness_report(
    y_true,
    y_score,
    extras: pd.DataFrame,
    sensitive_attr: str = "race",
    threshold: float = 0.5,
    evaluation_label: str = "development set, out-of-fold",
) -> str:
    """Report FPR/FNR by group, plus COMPAS rates when its score is available."""
    required = {sensitive_attr}
    missing = required.difference(extras.columns)
    if missing:
        raise KeyError(f"Fairness audit is missing required columns: {sorted(missing)}")
    has_compas_score = "score_text" in extras.columns

    y_true = np.asarray(y_true)
    y_pred_model = (np.asarray(y_score) >= threshold).astype(int)
    df = extras.reset_index(drop=True).copy()
    df["y_true"] = y_true
    df["y_pred_model"] = y_pred_model
    if has_compas_score:
        df["compas_known"] = df["score_text"].notna()
        df["y_pred_compas"] = df["score_text"].isin(["Medium", "High"]).astype(int)

    def rates(group: pd.DataFrame, prediction: str) -> str:
        known = (
            group if prediction == "y_pred_model"
            else group[group["compas_known"]]
        )
        negatives = known[known["y_true"] == 0]
        positives = known[known["y_true"] == 1]
        fpr = f"{(negatives[prediction] == 1).mean():.3f}" if len(negatives) else "n/a"
        fnr = f"{(positives[prediction] == 0).mean():.3f}" if len(positives) else "n/a"
        return (
            f"FPR={fpr} (actual negatives n={len(negatives)}), "
            f"FNR={fnr} (actual positives n={len(positives)}), "
            f"audited rows n={len(known)}"
        )

    lines = [
        f"False-positive and false-negative rates by {sensitive_attr} ({evaluation_label})",
        f"(model threshold={threshold:.2f}; group rates are descriptive, not proof of fairness)",
        "",
    ]
    for group, group_rows in df.groupby(sensitive_attr, dropna=False, sort=True):
        label = "<missing>" if pd.isna(group) else str(group)
        lines.append(f"  {label} (all rows n={len(group_rows)}):")
        lines.append(f"    Our model: {rates(group_rows, 'y_pred_model')}")
        if has_compas_score:
            lines.append(f"    COMPAS score_text: {rates(group_rows, 'y_pred_compas')}")
    lines.extend([
        "",
        "Rates for very small groups are unstable; inspect the denominators before comparing groups.",
    ])
    return "\n".join(lines)
