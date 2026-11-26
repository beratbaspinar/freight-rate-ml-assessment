"""Paths and constants shared across the pipeline."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
ARTIFACTS_DIR = ROOT / "artifacts"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

TRAIN_PATH = DATA_DIR / "train_test.csv"
VALIDATION_PATH = DATA_DIR / "validation.csv"
TEMPLATE_PATH = DATA_DIR / "validation_predictions_template.csv"
DECEMBER_PATH = DATA_DIR / "december_chart_inputs.csv"
PREDICTIONS_PATH = ROOT / "validation_predictions.csv"

TARGET = "posted_rate"
SEED = 42

# The dataset starts on this date; the linear trend term is measured in months from it.
TREND_ORIGIN = "2025-01-01"
DAYS_PER_MONTH = 30.4375

# |log(actual / structural prediction)| above this value marks a training row
# whose label sits in a separate cluster from ordinary residuals. Used only to
# decide which training rows to fit on. Not an evaluation filter.
LABEL_GAP_LOG_THRESHOLD = 0.4

SELECTION_PATH = ARTIFACTS_DIR / "model_selection.json"

# Weights are clipped at this value in the source data (2% of rows sit exactly on it).
WEIGHT_CAP = 47_500.0
# Distances are floored at this value in the source data.
DISTANCE_FLOOR = 70.0
