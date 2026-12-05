"""Predict a CSV with a fitted pipeline saved by ``main.py``."""
import argparse
from pathlib import Path

import joblib
import pandas as pd
import yaml

from src.evaluate import _positive_class_probability
from src.preprocessing import clean_dataset, split_features_target


def predict(df: pd.DataFrame, pipeline, config: dict) -> pd.DataFrame:
    """Return one id, probability, and thresholded prediction per input row."""
    id_column = config["diagnostics"]["id_column"]
    if id_column not in df.columns:
        raise KeyError(f"Prediction data must include the id column {id_column!r}.")

    target = config["data"]["target"]
    if target in df.columns:
        raise ValueError(f"Prediction data must not include the target column {target!r}.")

    preprocessing = config["preprocessing"]
    required_features = (
        preprocessing["numeric_features"]
        + preprocessing["categorical_features"]
        + preprocessing.get("mnar_indicator_sources", [])
    )
    missing_columns = sorted(set(required_features).difference(df.columns))
    if missing_columns:
        raise ValueError(
            f"Prediction data is missing required feature columns: {missing_columns}"
        )

    clean = clean_dataset(df, config["diagnostics"])
    features, labels, _ = split_features_target(
        clean,
        config["data"],
        preprocessing.get("mnar_indicator_sources", []),
    )
    if labels is not None:
        raise ValueError(f"Prediction data must not include the target column {target!r}.")
    if len(features) != len(df):
        raise RuntimeError("Preprocessing changed the number of prediction rows.")

    probabilities = _positive_class_probability(pipeline, features)
    threshold = config.get("evaluation", {}).get("threshold", 0.5)
    if not 0 <= threshold <= 1:
        raise ValueError(f"Prediction threshold must be between 0 and 1; got {threshold}.")
    return pd.DataFrame({
        id_column: df[id_column].to_numpy(),
        "probability": probabilities,
        "prediction": (probabilities >= threshold).astype(int),
    })


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Predict a CSV with the model saved by main.py."
    )
    parser.add_argument(
        "input", help="CSV with the training feature columns and no target column"
    )
    parser.add_argument(
        "output",
        nargs="?",
        help="where to write predictions (defaults to config or predictions.csv)",
    )
    parser.add_argument(
        "--config", default="config.yaml", help="YAML config used to train the model"
    )
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    model_path = config.get("output", {}).get("model_path", "models/model.joblib")
    pipeline = joblib.load(model_path)
    predictions = predict(pd.read_csv(args.input), pipeline, config)

    configured_output = config.get("output", {}).get(
        "predictions_path", "predictions.csv"
    )
    output_path = Path(args.output or configured_output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(output_path, index=False)
    print(f"{len(predictions)} rows predicted -> {output_path}")


if __name__ == "__main__":
    main()
