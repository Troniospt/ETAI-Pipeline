"""Optuna tuning and nested cross-validation."""
import numpy as np
import optuna
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import cross_val_score

from src.evaluate import _positive_class_probability


def tune_pipeline(
    pipeline, X, y, cv, scorer, search_space: dict, n_trials: int,
    random_state: int, n_jobs: int = 1,
):
    """Tune a complete pipeline on one development partition."""
    def objective(trial):
        params = {}
        for name, spec in search_space.items():
            if spec["type"] == "int":
                params[name] = trial.suggest_int(
                    name, spec["low"], spec["high"], log=spec.get("log", False)
                )
            elif spec["type"] == "float":
                params[name] = trial.suggest_float(
                    name, spec["low"], spec["high"], log=spec.get("log", False)
                )
            elif spec["type"] == "categorical":
                params[name] = trial.suggest_categorical(name, spec["choices"])
            else:
                raise ValueError(f"Unknown search-space type for {name}: {spec['type']}")
        scores = cross_val_score(
            clone(pipeline).set_params(**params),
            X,
            y,
            cv=cv,
            scoring=scorer,
            n_jobs=n_jobs,
        )
        trial.set_user_attr("std", float(scores.std(ddof=1)))
        return float(scores.mean())

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=random_state),
    )
    study.optimize(objective, n_trials=n_trials)
    return clone(pipeline).set_params(**study.best_params), study


def nested_cross_validate(
    pipeline, X, y, outer_cv, inner_cv, scorers: dict, selection_metric: str,
    search_space: dict, n_trials: int, random_state: int, n_jobs: int = 1,
):
    """Estimate tuning on outer folds and return metrics plus OOF probabilities."""
    if selection_metric not in scorers:
        raise ValueError(f"Selection metric {selection_metric!r} is not configured.")
    rows = []
    y_oof_proba = np.empty(len(X), dtype=float)
    for fold, (train_idx, val_idx) in enumerate(outer_cv.split(X, y), start=1):
        X_train, y_train = X.iloc[train_idx], y.iloc[train_idx]
        X_val, y_val = X.iloc[val_idx], y.iloc[val_idx]
        best, study = tune_pipeline(
            pipeline,
            X_train,
            y_train,
            inner_cv,
            scorers[selection_metric],
            search_space,
            n_trials,
            random_state,
            n_jobs,
        )
        best.fit(X_train, y_train)
        row = {"fold": fold, "inner_best": study.best_value, **study.best_params}
        for name, scorer in scorers.items():
            train_score = float(scorer(best, X_train, y_train))
            validation_score = float(scorer(best, X_val, y_val))
            row[f"train_{name}"] = train_score
            row[f"validation_{name}"] = validation_score
            row[f"gap_{name}"] = train_score - validation_score
        y_oof_proba[val_idx] = _positive_class_probability(best, X_val)
        rows.append(row)
    return pd.DataFrame(rows), y_oof_proba


def tuning_report(
    study, nested_scores: pd.DataFrame, selection_metric: str, top: int = 5
) -> str:
    """Contrast the best inner-CV tuning score with nested outer-fold performance."""
    trials = study.trials_dataframe(attrs=("number", "value", "params", "user_attrs"))
    trials = trials.rename(
        columns=lambda column: column.replace("params_", "").replace("user_attrs_", "")
    )
    trials = trials.rename(columns={"number": "trial", "value": f"mean {selection_metric}"})
    inner = nested_scores["inner_best"].mean()
    outer = nested_scores[f"validation_{selection_metric}"].mean()
    lines = [
        f"Tuning on the full development set ({len(study.trials)} Optuna trials; "
        f"selection metric: {selection_metric})",
        f"Best hyperparameters: {study.best_params}",
        f"Best mean CV score:   {study.best_value:.3f} (optimistic maximum over trials)",
        "",
        f"Top {top} trials:",
        trials.sort_values(f"mean {selection_metric}", ascending=False).head(top)
              .to_string(index=False, float_format=lambda value: f"{value:.3f}"),
        "",
        "Optimism check (nested CV):",
        f"  inner tuning score mean = {inner:.3f}",
        f"  honest outer score mean = {outer:.3f}",
        f"  optimism = {inner - outer:+.3f}",
    ]
    return "\n".join(lines)
