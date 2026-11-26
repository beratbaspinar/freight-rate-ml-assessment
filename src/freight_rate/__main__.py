"""Command line: `python -m freight_rate select|backtest|predict|all`."""

from __future__ import annotations

import argparse
import warnings

import pandas as pd

from . import pipeline


def _print_summary(summary: pd.DataFrame) -> None:
    with pd.option_context("display.width", 220, "display.max_columns", 20):
        print("\nMean over the three forward folds, every test row:")
        print(summary.round(3).to_string())
    print("\nFold 3 was not used to choose the model. It was part of the exploratory plots,")
    print("so it is not an untouched test. diag_* columns drop a post-hoc tail and are not the score.")


def main() -> None:
    warnings.filterwarnings("ignore", category=UserWarning)
    parser = argparse.ArgumentParser(prog="python -m freight_rate")
    parser.add_argument("command", choices=["select", "backtest", "predict", "all"])
    command = parser.parse_args().command

    if command in ("select", "all"):
        pipeline.run_selection()
    if command in ("backtest", "all"):
        _print_summary(pipeline.run_backtests()["summary"])
    if command in ("predict", "all"):
        model, state, info = pipeline.train_final_model()
        huber = info["huber"]
        print(
            f"Fit on {info['training_rows_fit']:,} labelled rows "
            f"({info['training_rows_not_fit']} far training labels not used in the fit)."
        )
        print(
            f"Huber epsilon={huber['epsilon']}, scale={huber['scale']:.4f}, "
            f"linear-region threshold={huber['linear_region_threshold']:.4f}, "
            f"{huber['n_in_linear_region']:.0f} of {huber['n_training_rows']:.0f} fit rows "
            f"({100 * huber['share_in_linear_region']:.1f}%) are in the linear-loss region."
        )
        predictions = pipeline.predict_validation(model, state)
        print(f"Wrote {len(predictions):,} predictions to validation_predictions.csv")
        december = pipeline.predict_december(model, state)
        held = december["predicted_rate"]
        other = december["sensitivity_predicted_rate"]
        print(
            f"December chart uses market_index={info['recent_market_level']:.3f} "
            f"from the last 28 training days. Range ${held.min():,.2f}-${held.max():,.2f}."
        )
        print(
            f"Sensitivity (validation-day market, not submitted): "
            f"${other.min():,.2f}-${other.max():,.2f}."
        )


if __name__ == "__main__":
    main()
