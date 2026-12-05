"""Persist run reports and an apples-to-apples model scoreboard."""
import os
from datetime import datetime
from typing import Optional

import pandas as pd


def save_run(
    results_dir: str, config: dict, report_text: str, run_id: Optional[str] = None
) -> str:
    """Save a human-readable report for one run."""
    os.makedirs(results_dir, exist_ok=True)
    timestamp = run_id or datetime.now().strftime("%Y%m%d_%H%M%S")
    path = os.path.join(results_dir, f"run_{timestamp}.txt")

    cv = config["cv"]
    model = config["model"]
    tuning = config.get("tuning", {})
    header = (
        f"Run: {timestamp}\n"
        f"Model: {model['type']} params={model.get('params', {})}\n"
        f"Anomaly method: {config.get('anomaly', {}).get('method', 'none')}\n"
        f"Feature selection: {config.get('feature_selection', {'enabled': False})}\n"
        f"Preprocessing: encoder={config['preprocessing']['encoder']}  "
        f"scaler={config['preprocessing']['scaler']}  "
        f"numeric_imputer={config['preprocessing'].get('imputation', {}).get('numeric_strategy', 'median')}  "
        f"categorical_imputer={config['preprocessing'].get('imputation', {}).get('categorical_strategy', 'most_frequent')}\n"
        f"CV: {cv['n_splits']} stratified folds  shuffle={cv.get('shuffle', True)}  "
        f"random_state={cv.get('random_state')}  "
        f"selection_metric={cv['selection_metric']}  metrics={cv['metrics']}\n"
        f"Tuning: enabled={tuning.get('enabled', False)}  "
        f"n_trials={tuning.get('n_trials', 'n/a')}  "
        f"n_splits={tuning.get('n_splits', 'n/a')}  "
        f"random_state={tuning.get('random_state', 'n/a')}\n"
        f"Locked test set: size={config['test_set']['size']}  "
        f"random_state={config['test_set']['random_state']}  "
        "(not evaluated by this run)\n"
        + "=" * 60 + "\n\n"
    )
    with open(path, "w", encoding="utf-8") as stream:
        stream.write(header + report_text)
    return path


def save_scores(scoreboard_path: str, row: dict) -> pd.DataFrame:
    """Append a run and return the comparable scoreboard subset, best score first."""
    parent = os.path.dirname(scoreboard_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    pd.DataFrame([row]).to_csv(
        scoreboard_path,
        mode="a",
        header=not os.path.exists(scoreboard_path),
        index=False,
        encoding="utf-8",
    )
    board = pd.read_csv(scoreboard_path)
    comparable = board[
        (board["comparison_key"] == row["comparison_key"])
        & (board["selection_metric"] == row["selection_metric"])
    ].copy()
    return comparable.sort_values("score_mean", ascending=False)
